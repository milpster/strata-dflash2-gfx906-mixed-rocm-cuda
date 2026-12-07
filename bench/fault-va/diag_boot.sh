#!/usr/bin/env bash
# diag_boot.sh - ONE diagnostic boot of the STRATA_PTR_GUARD engine build.
#
# Why: the guard build in /mnt/srcds/Strata-wt-helper-ipc (branch helper-ipc-diet, commit
# 7deaf47b86) cannot boot through the pinned path. port_ab_boot_plan.py refuses any engine
# sha or exe outside the frozen manifest, and re-pinning is forbidden (87 measurement
# configs depend on it).
#
# Route (bench/fault-va/out/unpinned-boot-path.md section 4): port_ab_boot.sh --pair-child
# with a hand-written plan. Child mode takes P_ENGINE from the plan, never consults ARMS or
# the manifest, and passes the caller's environment. Every path this script writes lives
# under bench/fault-va/out/diag/, so no window artefact, manifest or --check input moves.
#
# What it does, in order:
#   1. derive the W8/<arm>/pp/r0 config with port_ab_configs.py's own CLI into out/diag,
#      then patch ONLY exe -> the worktree binary, env += STRATA_PTR_GUARD=1 (every existing
#      env entry kept), args += the allowlisted --set-arg appends (append-only, never
#      replaces; an arg already in the tuple's argv is refused) and trial_note -> a
#      DIAGNOSTIC marker. The patch asserts that nothing else moved and prints a unified diff.
#   2. write the shell-sourceable plan with port_ab_boot_plan.plan_text from a hand-built
#      plan dict: P_CONFIG, P_CACHE, P_SOCK/P_SOCK2, P_ELOG, P_HLOG, P_BLOG, P_WORK all under
#      out/diag, P_ENGINE = the worktree binary. The plan builder refuses any written path
#      that escapes out/diag, and any socket/cache/log path that disagrees with the config.
#   3. runtime env: LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib,
#      HSA_OVERRIDE_GFX_VERSION=9.0.6, HSA_USERPTR_FOR_PAGED_MEM=0. The memory path reaches
#      the engine through the W8 config's env (child mode unsets the caller's copy).
#   4. preflight: binary exists and is executable; ldd under that LD_LIBRARY_PATH must
#      resolve libhipblas.so.2 and libamdhip64.so.6 to /opt/rocm-6.1.0/lib and
#      librocblas.so.4 to /home/srcds/rocm-gfx906-xnack/lib; port 8009 free; no engine or
#      helper serving; no stale sockets; cache dir empty; the engine log empty (it is
#      append-only, so a leftover would be read as this boot's evidence); no
#      STRATA_PTR_GUARD_ABORT in the caller; port_ab_prereq0.py with --out/--cache-dir under
#      out/diag (child mode skips it) must not refuse.
#   5. boot: PORT_AB_PLAN=<abs> env -u STRATA_PTR_GUARD_ABORT setsid nohup bash
#      port_ab_boot.sh --pair-child; wait for http://127.0.0.1:8009/health with a bounded
#      timeout that ENDS EARLY on a REFUSING / Missing / readiness line in the child log or a
#      dead child (a refused argv must not burn 30 minutes); then apply the box's stage
#      pinning with tools/mixed_gpu/staging_affinity.py apply --pid <engine>
#      --cpus 3,5,7,9,11,13,15 --snapshot <out/diag/run/...> (child mode does not pin).
#   6. prove the guard arrived: read /proc/<engine>/environ. STRATA_PTR_GUARD absent (or
#      empty/0) aborts with exit 4 before any read, because an unguarded run would look like
#      a clean result. With --guard off the proof is skipped (and a stray guard is refused);
#      a requested STRATA_REFILL_BLOCKING must be present or the run stops. Every diagnostic
#      variable the engine holds is printed by name, and requested-but-absent ones are named.
#      A --set-arg override is proven the same way, from /proc/<engine>/cmdline: the appended
#      pair must appear exactly once, at the tail of the config's arg block (a boot with no
#      --set-arg skips that assertion).
#   7. fire N cold reads (default 4) through ab9_driver.py --kind prefill --ctx 323200
#      (an opt-in --corpus-dir/--corpus-name selects a long-response corpus per read seed; the
#      default is the frozen alt58k corpus and nothing else moves)
#      --max-tokens 16 on the seed-varied alt58k corpora, checking the engine log after every
#      read and stopping early ONLY on a kernel fault in this boot's segment.  Guard lines are
#      recorded, never acted on: a guarded read emits thousands of them, so treating their
#      presence as a fault ended every guarded run after read 1.
#   8. collect: every "strata ptr-guard:" line (the guard's exact wording, src/core/
#      ptr_guard.cpp) and a NUL-stripped copy of the engine log named ptrguard-*, which
#      cannot parse as a window boot key.
#   9. stop: kill -TERM the server, engine and helper by pids found from /proc by exe/argv
#      identity, wait, then KILL whatever is left (a fault-hung engine ignores TERM), and
#      verify quiet. A "NOT QUIET" after KILL does NOT turn a fault's exit 3 into exit 1.
#      Never pkill/pgrep -f: their pattern sits in the caller's own cmdline (four incidents).
#      What is left on disk (cache dir, sockets, run/, records) is printed, never guessed.
#
# Every line is also written to out/diag/logs/<key>-runner.log, which is what guard_verdict.py
# takes as --runner-log: the arming proof lives there, so a cleanly armed run is never analysed
# as GUARD ABSENT.
#
# Modes: --dry-run (default) writes the config and plan under out/diag, runs every preflight
# gate, prints the config diff, the plan and every command it would run, then exits 0
# without booting. --run performs the run.
#
# Exit: 0 ok, 3 fault observed (guard lines printed), 4 guard absent, 5 a knob requested
#       with --set-env is absent from the engine's environment (the boot worked; the question
#       was not asked), 2 usage, 1 preflight/boot/read/stop failure.
set -uo pipefail

# Saved before the parse loop shifts: a fixture re-exec (below) must carry the same arguments.
ORIG_ARGS=("$@")

ROOT=/mnt/srcds/Strata
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# The whole diagnostic tree is redirectable.  A fixture (or a second diagnostic run) sets
# FAULT_VA_DIAG_ROOT and every log, socket, cache, config and plan under it moves with it, so no test
# can ever write into the live ${HERE}/out/diag/logs - where the real boot's append-only engine log
# lives.  Default: the live tree.
DIAG=${FAULT_VA_DIAG_ROOT:-${FAULT_VA_ROOT:-$HERE/out/diag}}
PY=$ROOT/.venv/bin/python
CFG_CLI=$ROOT/bench/ab-v0210/rpcprof/port_ab_configs.py
PREREQ0=$ROOT/bench/ab-v0210/rpcprof/port_ab_prereq0.py
DRIVER=$ROOT/bench/ab-v0210/rpcprof/ab9_driver.py
BOOT_SH=$ROOT/bench/ab-v0210/rpcprof/port_ab_boot.sh
AFFINITY=$ROOT/tools/mixed_gpu/staging_affinity.py
CORPUS=$HERE/out/corpus
# Opt-in long-response corpus: a directory and a name prefix, selected per read by its own seed
# (seed_for), never a different shape. Empty by default, so the ordinary diagnostic read stays the
# frozen alt58k corpus and no default behaviour moves.
CORPUS_DIR=''
CORPUS_NAME=''
# Corpus size in BYTES. It must match the file the read actually loads and the --ctx the driver
# records; the default keeps the frozen 58k diagnostic shape byte-identical.
CORPUS_CTX=323200
PLAN_PY=$DIAG/run/diag_plan.py

DEFAULT_ENGINE=/mnt/srcds/Strata-wt-helper-ipc/build-906/strata
ROCM_LIB=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
WINDOW=W8
GROUP=pp
REP=0
# The serving-shape variant this diagnostic derives its config with (port_ab_configs.VARIANTS).
# Empty = the window's own shape. A named variant is the ONLY way a diagnostic boot carries a
# serving shape that differs from the window's (W6's helperoff: the prompt helper and the CPU
# share off, so P4a's Dm-group fold can run at all). It is not a --set-env key: the variant moves
# a SET of config envs at once and its trial_note says so, while --set-env moves one key visibly.
VARIANT=
PORT=8009
STAGE_CPUS=3,5,7,9,11,13,15

MODE=dry
ARM=A
ENGINE=$DEFAULT_ENGINE
READS=4
MAXTOK=16
FRESH=0
GUARD=on
SELFTEST=0
HEALTH_TIMEOUT=1800
SETENV=()
SETENV_ALLOWED="STRATA_RAM_BUDGET_MIB AMD_SERIALIZE_KERNEL AMD_SERIALIZE_COPY STRATA_REFILL_BLOCKING STRATA_PREFILL_TIMING STRATA_ENGINE_SPANS STRATA_GEN_ANCHOR STRATA_DISK_BEST_TRACE STRATA_STATE_HASH STRATA_CKPT_REREAD"
# --set-arg: the engine ARGV override, the same narrow auditable discipline as --set-env
# (append-only; the W2 parity tuple needs --adapt-swaps=0, the engine default is 96).
SETARG=()
SETARG_ALLOWED="--adapt-swaps"
# Every engine knob this harness may set.  The launch strips ALL of them, so the caller's
# environment can never supply one; the config's env (what --set-env writes) is the only route.
KNOB_LIST="STRATA_REFILL_BLOCKING AMD_SERIALIZE_KERNEL AMD_SERIALIZE_COPY STRATA_RAM_BUDGET_MIB STRATA_POOL_NOHUGEPAGE STRATA_GEN_ANCHOR STRATA_DISK_BEST_TRACE STRATA_STATE_HASH STRATA_CKPT_REREAD"
SANCTIONED=""
CHECK_LOGS=0
FIXTURE_EXIT=''
FIXTURE_READS=''

BOOTED=0
STOPPED=0
environ=''
P_CONFIG=''
P_CACHE=''
P_SOCK=''
P_SOCK2=''
P_ELOG=''
P_HLOG=''
P_WORK=''
P_PORT=$PORT
P_ENGINE=''
P_HELPER=''

say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { local rc=$1; shift; printf 'REFUSING: %s\n' "$*" >&2; exit "$rc"; }
show_cmd() { printf '+'; printf ' %q' "$@"; printf '\n'; }

seed_for() {
  case $1 in
    1) printf '1730' ;;
    2) printf '1731' ;;
    3) printf '1732' ;;
    4) printf '1733' ;;
    5) printf '1740' ;;
    6) printf '1741' ;;
    7) printf '1742' ;;
    *) printf '1730' ;;
  esac
}

usage() {
  cat <<'USAGE'
usage: diag_boot.sh [--dry-run|--run] [--arm A|B] [--engine PATH] [--reads N]
                    [--max-tokens N] [--health-timeout S] [--fresh]

  --dry-run            (default) derive the config and plan under out/diag, run every
                       preflight gate, print the config diff, the plan and the commands.
                       Boots nothing.
  --run                perform the diagnostic boot, the cold reads and the stop.
  --arm A|B            config arm (default A). A is the tuple this build's parser accepts:
                       it carries no --conversation-spill-mib (checked in the binary).
  --engine PATH        diagnostic engine binary (default: the helper-ipc-diet worktree).
  --reads N            cold 323,200-byte reads in the one boot (default 4, 1..7).
  --max-tokens N       generated tokens per read, 1..2048 (default 16). The long-decode knob:
                       the prefill is unchanged, so 256+ prices TG on the same 58k shape.
  --health-timeout S   health wait bound (default 1800 s).
  --fresh              remove this key's stale cache dir, sockets and engine log under out/diag
                       first (the engine log is append-only; a non-empty one is refused).
  --corpus-dir DIR     opt-in long-response corpora root (with --corpus-name). Read i uses its
                       own seed: <DIR>/<NAME>-seed<seed>.ctx323200.bin. Never one shared file, so
                       reads 2..N cannot be served warm. Default: the frozen alt58k corpus.
  --corpus-name NAME   corpus name prefix for --corpus-dir ([A-Za-z0-9_-]+).
  --corpus-ctx N       corpus size in bytes, used in the file name and the driver's --ctx
                       (default 323200: the frozen 58k diagnostic shape).
  --variant NAME       derive the config with a named serving-shape variant from
                       port_ab_configs.VARIANTS (W6's Dm-group bit-check legs: helperoff = the
                       prompt helper and the CPU share BOTH off; NOT prod-comparable). Today:
                       helperoff, prodshape, notrim. Empty = the window's own shape.
  --set-env KEY=VALUE  allowlisted engine env override for the config, repeatable. Allowlist:
                       STRATA_RAM_BUDGET_MIB (integer MiB), AMD_SERIALIZE_KERNEL and
                       AMD_SERIALIZE_COPY (0..3), STRATA_REFILL_BLOCKING (only 1: the engine
                       reads it by presence), STRATA_PREFILL_TIMING, STRATA_ENGINE_SPANS,
                       STRATA_GEN_ANCHOR / STRATA_DISK_BEST_TRACE / STRATA_STATE_HASH /
                       STRATA_CKPT_REREAD (the W2 route-C parity keys; STATE_HASH and
                       CKPT_REREAD are presence-parsed in the engine - the arm accepts
                       only 1, a set 0 binds silently ON; the control leg does NOT set
                       them). Recorded in trial_note. (Usage text synced to the enforced
                       SETENV_ALLOWED list at :124, which commits efc8065dc7/75a36f4b97
                       extended; stale text fixed 2026-12-07.)
  --set-arg KEY=VALUE  allowlisted engine ARGV override, APPENDED to the derived tuple's
                       args (append-only: an arg already present, or the same flag twice, is
                       refused, so a boot never silently differs from the tuple). Allowlist:
                       --adapt-swaps (integer 0..1024, no leading zero). The W2 parity tuple
                       needs --adapt-swaps=0: the engine default is 96 (generate.cpp:1048)
                       and the derived tuple carries no such flag. Recorded in trial_note,
                       and proven after the boot from /proc/<engine>/cmdline.
  --guard on|off       default on. off = no STRATA_PTR_GUARD in the config or the boot env, no
                       arming proof, kernel faults only (validation runs: the guard writes
                       ~100k lines per read and costs about a third of the read time).
  --selftest           fixture only: exercise the health wait, --fresh clear and the live-log
                       rule with synthetic children/trees, then exit. Boots nothing.
  --check-logs         validate the live logs/ naming rule (preserved ptrguard-* / <key>-* only,
                       no stale <key>.engine.log append target) and exit. Boots nothing.
  --fixture-reads CASE fixture only: ok|fault2|oldfault drive the real read loop with a stub
                       driver and assert the cadence (3 reads, stop at a fault, ignore an
                       earlier boot's fault). Boots nothing.

Exit: 0 ok, 3 fault observed, 4 guard absent, 5 a requested knob (--set-env) absent from
      the engine's environment, 2 usage, 1 preflight/boot failure.
USAGE
}

while (($#)); do
  case $1 in
    --dry-run) MODE=dry; shift ;;
    --run) MODE=run; shift ;;
    --arm)
      (($# >= 2)) || { printf '%s\n' '--arm needs A or B' >&2; exit 2; }
      ARM=$2; shift 2 ;;
    --engine)
      (($# >= 2)) || { printf '%s\n' '--engine needs a path' >&2; exit 2; }
      ENGINE=$2; shift 2 ;;
    --reads)
      (($# >= 2)) || { printf '%s\n' '--reads needs a count' >&2; exit 2; }
      READS=$2; shift 2 ;;
    --max-tokens)
      (($# >= 2)) || { printf '%s\n' '--max-tokens needs a count' >&2; exit 2; }
      MAXTOK=$2; shift 2 ;;
    --health-timeout)
      (($# >= 2)) || { printf '%s\n' '--health-timeout needs seconds' >&2; exit 2; }
      HEALTH_TIMEOUT=$2; shift 2 ;;
    --fresh) FRESH=1; shift ;;
    # Opt-in long-response corpora: <dir>/<name>-seed<seed>.ctx323200.bin, one file per read seed.
    --corpus-dir)
      (($# >= 2)) || { printf '%s\n' '--corpus-dir needs a path' >&2; exit 2; }
      CORPUS_DIR=$2; shift 2 ;;
    --corpus-name)
      (($# >= 2)) || { printf '%s\n' '--corpus-name needs a name' >&2; exit 2; }
      CORPUS_NAME=$2; shift 2 ;;
    --corpus-ctx)
      (($# >= 2)) || { printf '%s\n' '--corpus-ctx needs a byte count' >&2; exit 2; }
      CORPUS_CTX=$2; shift 2 ;;
    # Validating with the guard off: no STRATA_PTR_GUARD in the config or the boot env, no arming
    # proof, kernel faults only.  Timing runs need it (the guard is ~100k lines/read).
    --guard)
      (($# >= 2)) || { printf '%s\n' '--guard needs on|off' >&2; exit 2; }
      GUARD=$2; shift 2 ;;
    --set-env)
      (($# >= 2)) || { printf '%s\n' '--set-env needs KEY=VALUE' >&2; exit 2; }
      SETENV+=("$2"); shift 2 ;;
    --set-arg)
      (($# >= 2)) || { printf '%s\n' '--set-arg needs KEY=VALUE' >&2; exit 2; }
      SETARG+=("$2"); shift 2 ;;
    --set-arg=*)
      # the = form, for callers that already hold the pair as one token; same append path
      SETARG+=("${1#--set-arg=}"); shift ;;
    --variant)
      (($# >= 2)) || { printf '%s\n' '--variant needs a name from port_ab_configs.VARIANTS' >&2; exit 2; }
      VARIANT=$2; shift 2 ;;
    --selftest) SELFTEST=1; shift ;;
    --check-logs) CHECK_LOGS=1; shift ;;
    --fixture-exit)
      (($# >= 2)) || { printf '%s\n' '--fixture-exit needs a case' >&2; exit 2; }
      FIXTURE_EXIT=$2; shift 2 ;;
    --fixture-reads)
      (($# >= 2)) || { printf '%s\n' '--fixture-reads needs ok|fault2|oldfault' >&2; exit 2; }
      FIXTURE_READS=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ $ARM == A || $ARM == B ]] || { printf 'bad or missing --arm %s (A or B)\n' "$ARM" >&2; exit 2; }
[[ $GUARD == on || $GUARD == off ]] || { printf 'bad --guard %s (on|off)\n' "$GUARD" >&2; exit 2; }
[[ $READS =~ ^[1-7]$ ]] || { printf 'bad --reads %s (1..7)\n' "$READS" >&2; exit 2; }
if ! [[ $MAXTOK =~ ^[1-9][0-9]*$ ]] || (( MAXTOK < 1 || MAXTOK > 2048 )); then
  printf 'REFUSING: --max-tokens %s is outside the accepted range 1..2048\n' "$MAXTOK" >&2
  exit 2
fi
[[ $HEALTH_TIMEOUT =~ ^[1-9][0-9]*$ ]] || { printf 'bad --health-timeout\n' >&2; exit 2; }
if [[ -n $CORPUS_DIR || -n $CORPUS_NAME ]]; then
  [[ -n $CORPUS_DIR && -n $CORPUS_NAME ]] || {
    printf 'REFUSING: --corpus-dir and --corpus-name go together (or neither)\n' >&2; exit 2; }
  [[ $CORPUS_DIR == /* ]] || {
    printf 'REFUSING: --corpus-dir must be absolute (%s)\n' "$CORPUS_DIR" >&2; exit 2; }
  [[ $CORPUS_NAME =~ ^[A-Za-z0-9_-]+$ ]] || {
    printf 'REFUSING: --corpus-name %s is not [A-Za-z0-9_-]+\n' "$CORPUS_NAME" >&2; exit 2; }
fi
if [[ ! $CORPUS_CTX =~ ^[1-9][0-9]*$ ]] || ((CORPUS_CTX < 1024 || CORPUS_CTX > 4194304)); then
  printf 'REFUSING: --corpus-ctx %s is outside 1024..4194304 bytes\n' "$CORPUS_CTX" >&2
  exit 2
fi

# One corpus per read POSITION: every read has its own seed (seed_for), so a multi-read boot never
# sends identical bytes twice and cannot be served from another read's prompt cache. A fixed
# single-file corpus mode is deliberately not offered, because it would make reads 2..N warm.
corpus_path() {  # $1 read seed
  local seed=$1 name=alt58k dir=$CORPUS
  if [[ -n $CORPUS_NAME ]]; then
    name=$CORPUS_NAME
    dir=$CORPUS_DIR
  fi
  printf '%s/%s-seed%s.ctx%s.bin' "$dir" "$name" "$1" "$CORPUS_CTX"
}

# --set-env is a narrow, auditable knob for ONE diagnostic question (the pool-size sweep), not an
# environment-injection path: an explicit allowlist and a per-key value shape, refused with the
# allowlist named.  Anything else would let a boot differ from the frozen tuple invisibly.
for kv in "${SETENV[@]}"; do
  [[ $kv == *=* ]] || {
    printf 'REFUSING: --set-env %s is not KEY=VALUE. Allowlist: %s\n' "$kv" "$SETENV_ALLOWED" >&2
    exit 2; }
  skey=${kv%%=*}
  sval=${kv#*=}
  case $skey in
    STRATA_RAM_BUDGET_MIB)
      if ! [[ $sval =~ ^[0-9]+$ ]] || (( sval < 1024 || sval > 65536 )); then
        printf 'REFUSING: --set-env %s=%s needs an integer MiB value in 1024..65536\n' "$skey" "$sval" >&2
        exit 2
      fi ;;
    AMD_SERIALIZE_KERNEL|AMD_SERIALIZE_COPY)
      if ! [[ $sval =~ ^[0-3]$ ]]; then
        printf 'REFUSING: --set-env %s=%s needs a small integer 0..3\n' "$skey" "$sval" >&2
        exit 2
      fi ;;
    # Both are read BY PRESENCE (std::getenv != nullptr: prefill.cpp:3229 and :3482), so =0 would
    # turn them on. Only =1 is accepted, exactly like STRATA_REFILL_BLOCKING.
    STRATA_PREFILL_TIMING|STRATA_ENGINE_SPANS)
      if [[ $sval != 1 ]]; then
        printf 'REFUSING: --set-env %s=%s is not accepted: the engine reads %s BY PRESENCE (std::getenv != nullptr, src/prefill/prefill.cpp), so 0 would turn it on too. Use exactly =1, or omit it.\n'           "$skey" "$sval" "$skey" >&2
        exit 2
      fi ;;
    # The P1 gen-end anchor (conv_cache.hpp gen_anchor_on) is TRUTHY-ONLY: unset/empty/0/garbage
    # are off and any truthy value binds, so both 0 and 1 are accepted here - 0 is how a control
    # boot proves the window is the anchor's and not another env's. Anything else is refused
    # rather than passed through, because "STRATA_GEN_ANCHOR=yes" would bind silently.
    # STRATA_DISK_BEST_TRACE shares that shape exactly: DiskCache::best() reads it with atoi() != 0
    # (include/strata/core/conversation_disk_cache.hpp disk_best_trace_on), so unset/empty/0 is off and
    # any truthy value is on - 1 arms the trace, 0 is the control leg.
    # STRATA_STATE_HASH and STRATA_CKPT_REREAD are PRESENCE-parsed, not atoi-truthy:
    # generate.cpp reads getenv(...) != nullptr (state_hash at :23226, reread at :19857),
    # so ANY set value - including 0 - ARMS them. The control leg is to NOT set them at all
    # (the launch strips them from the caller env), so the only accepted value is 1; a set 0
    # is refused because it would bind silently ON - the exact hazard this harness prevents.
    STRATA_STATE_HASH|STRATA_CKPT_REREAD)
      if [[ $sval != 1 ]]; then
        printf 'REFUSING: --set-env %s=%s is not accepted: the knob is presence-parsed (generate.cpp reads getenv(...) != nullptr), so any set value - including 0 - turns it ON; use exactly 1 (on) or do not set it (the control leg).
' "$skey" "$sval" >&2
        exit 2
      fi
      ;;
    STRATA_GEN_ANCHOR|STRATA_DISK_BEST_TRACE)
      if [[ $sval != 0 && $sval != 1 ]]; then
        printf 'REFUSING: --set-env %s=%s is not accepted: the knob is truthy-only (unset/empty/0 off, any truthy value on), so use exactly 1 (anchor on) or 0 (anchor off as the control), never a word.\n' "$skey" "$sval" >&2
        exit 2
      fi ;;
    STRATA_REFILL_BLOCKING)
      if [[ $sval != 1 ]]; then
        printf 'REFUSING: --set-env STRATA_REFILL_BLOCKING=%s is not accepted: the engine reads this variable BY PRESENCE (std::getenv != nullptr, generate.cpp:549), so 0 would turn it on too. Use exactly =1, or omit it.\n' "$sval" >&2
        exit 2
      fi ;;
    *)
      printf 'REFUSING: --set-env %s is not allowlisted. Allowlist: %s\n' "$skey" "$SETENV_ALLOWED" >&2
      exit 2 ;;
  esac
done
if ((${#SETENV[@]})); then
  say "env overrides (--set-env): ${SETENV[*]}"
fi

# --set-arg is the same narrow, auditable knob for the engine's COMMAND LINE, not env:
# an explicit allowlist and a value shape, refused with the allowlist named. The override
# is APPEND-ONLY (the patcher refuses an arg already in the tuple's argv). The W2 parity
# tuple needs --adapt-swaps=0: the derived tuple carries no --adapt-swaps flag and the
# engine default is 96 (generate.cpp:1048) - both arms MUST append it or neither boot
# is the tuple's shape.
# The value is checked as a STRING first and only then as a number. Bash arithmetic on a raw
# string has two holes the oracle measured: "08" is read as octal (bash prints "value too great
# for base" and the old test still passed), and a value past 2^64 wraps (18446744073709551617
# becomes 1), so the literal would reach std::atoi as undefined behaviour.  The shape gate admits
# only 0 or 1..4 digits with no leading zero, so 10# has nothing to misread and nothing to wrap.
SETARG_SEEN=' '
for kv in "${SETARG[@]}"; do
  [[ $kv == *=* ]] || {
    printf 'REFUSING: --set-arg %s is not KEY=VALUE. Allowlist: %s\n' "$kv" "$SETARG_ALLOWED" >&2
    exit 2; }
  skey=${kv%%=*}
  sval=${kv#*=}
  # Append-only means ONCE: two identical --set-arg pairs would put the flag in argv twice, and
  # a reader of that argv could not tell which value the engine took.
  case "$SETARG_SEEN" in
    *" $skey "*) printf 'REFUSING: --set-arg %s is given twice; the override is append-only and may be given once\n' "$skey" >&2
                 exit 2 ;;
  esac
  SETARG_SEEN="$SETARG_SEEN$skey "
  case $skey in
    --adapt-swaps)
      if ! [[ $sval =~ ^(0|[1-9][0-9]{0,3})$ ]] || (( 10#$sval > 1024 )); then
        printf 'REFUSING: --set-arg %s=%s needs an integer 0..1024 with no leading zero (the W2 parity tuple uses 0; the engine default is 96)\n' "$skey" "$sval" >&2
        exit 2
      fi ;;
    *)
      printf 'REFUSING: --set-arg %s is not allowlisted. Allowlist: %s\n' "$skey" "$SETARG_ALLOWED" >&2
      exit 2 ;;
  esac
done
if ((${#SETARG[@]})); then
  say "engine-arg overrides (--set-arg): ${SETARG[*]}"
fi

# A selftest is a fixture: it must never write into the live diag tree (whose logs/ holds the
# real boot's append-only engine log).  Re-exec once under a fixture root when none was given.
if ((SELFTEST == 1)) && [[ -z ${FAULT_VA_DIAG_ROOT:-} && -z ${FAULT_VA_ROOT:-} ]]; then
  export FAULT_VA_DIAG_ROOT=$HERE/out/diag-selftest
  exec bash "$0" "${ORIG_ARGS[@]}"
fi

KEY=$WINDOW-$ARM-$GROUP-r$REP

# The live logs/ rule is NOT "no engine logs": a real run deliberately keeps its preserved
# ptrguard-<key>-<stamp>.engine.log and its per-key side logs (<key>-runner.log, -helper.log,
# -child.log, -boot.log, -driver.log, -affinity.log).  What must never be there is <key>.engine.log,
# the append target a boot opens with "a" - the harness itself refuses a non-empty one, and a stale
# one is the artefact that could be mistaken for this boot's evidence.  Anything else is unexpected.
# Prints one violation per line; empty means the tree is valid.
live_log_violations() {  # $1 logs dir
  local dir=$1 f b bad='' append_target='' preserved=''
  [[ -d $dir ]] || return 0
  for f in "$dir"/*; do
    [[ -e $f || -L $f ]] || continue
    b=$(basename -- "$f")
    case $b in
      ptrguard-*)
        [[ $b == ptrguard-*.engine.log ]] && preserved=1
        continue ;;
      "$KEY".engine.log) append_target=1; continue ;;
      "$KEY"-*.log|diag-"$KEY"-*.log|run*.log|validate*.log) continue ;;
      *.engine.log)
        bad="$bad
  $b: UNEXPECTED ENGINE LOG (only ptrguard-*.engine.log is a preserved engine log)" ;;
      *)
        bad="$bad
  $b: UNEXPECTED (preserved logs are ptrguard-*, $KEY-*.log, diag-$KEY-*.log, run*.log and validate*.log)" ;;
    esac
  done
  # The append target is fine only as the tail of a run that DID preserve its copy: a lone
  # <key>.engine.log is the stale artefact a fixture (or a truncated attempt) leaves behind, and
  # it is what the next boot would append to.  A preserved pair still needs --fresh before the
  # next boot; the preflight refuses it, which is the point.
  if [[ -n $append_target && -z $preserved ]]; then
    bad="$bad
  $KEY.engine.log: STALE APPEND TARGET (no ptrguard-$KEY-*.engine.log preserved copy; --fresh removes it)"
  fi
  printf '%s' "$bad"
}

# --check-logs: validate a logs directory against the naming rule above, then exit.  Used before a
# run (and by test_diag_boot.sh) so a stale append target is caught without booting.
if ((CHECK_LOGS == 1)); then
  logs_dir=${FAULT_VA_LIVE_DIAG:-$HERE/out/diag}/logs
  violations=$(live_log_violations "$logs_dir")
  if [[ -z $violations ]]; then
    say "logs OK: $logs_dir holds only preserved logs; any $KEY.engine.log has its ptrguard-* copy"
    exit 0
  fi
  say "logs BAD: $logs_dir"
  printf '%s\n' "$violations"
  exit 1
fi

CFG=$DIAG/configs/$KEY.json
DERIVED=$DIAG/configs/$KEY.derived.json
PLAN=$DIAG/run/diag-$KEY.env
CHILD_LOG=$DIAG/logs/diag-$KEY-child.log
DRIVER_LOG=$DIAG/logs/diag-$KEY-driver.log
AFFINITY_LOG=$DIAG/logs/diag-$KEY-affinity.log
STAMP=$(date +%Y%m%d-%H%M%S)
GUARD_LOG=$DIAG/logs/ptrguard-$KEY-$STAMP.engine.log
GUARD_BASE=$DIAG/logs/ptrguard-$KEY-$STAMP
# A dry run must not clobber the previous real run's proof file, so only --run writes the canonical
# <key>-runner.log; dry runs and selftests write a suffixed transcript (both match --check-logs).
if [[ $MODE == run ]]; then
  RUNNER_LOG=$DIAG/logs/$KEY-runner.log
else
  RUNNER_LOG=$DIAG/logs/$KEY-runner-dryrun.log
fi

# Every line this script prints also lands in $RUNNER_LOG.  guard_verdict.py is given that file as
# --runner-log: the arming proof ("guard arrived: STRATA_PTR_GUARD=1 ...") is the only evidence that
# a log with no guard line is an armed clean run rather than an unarmed one, and a proof printed to
# a terminal cannot be analysed after the fact.  Re-exec once under tee; the child is marked so it
# does not recurse.  The log is truncated first, so it describes THIS attempt only - like P_ELOG.
mkdir -p "$DIAG/logs"
if [[ ${DIAG_BOOT_TEE:-0} != 1 ]]; then
  : > "$RUNNER_LOG"
  DIAG_BOOT_TEE=1 exec > >(tee -a "$RUNNER_LOG") 2>&1
fi

# ------------------------------------------------------------------- generated helper on disk
write_plan_helper() {
  cat > "$PLAN_PY" <<'PYHELPER'
#!/usr/bin/env python3
"""diag_plan.py - config patch and boot plan for bench/fault-va/diag_boot.sh.

Generated by diag_boot.sh and kept on disk so a dry run and a real run build identical
objects. Two subcommands:

  patch  assert the derived config moved in exe/env/trial_note only, write the patched
         config, and print a unified diff.
  plan   build the hand-written plan dict and emit port_ab_boot_plan.plan_text, refusing
         any written path outside --out (out/diag) and any path that disagrees with the
         config the engine will actually be started from.
"""
import argparse
import difflib
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path("/mnt/srcds/Strata")
sys.path.insert(0, str(ROOT / "bench/ab-v0210/rpcprof"))
import port_ab_configs as pc
import port_ab_boot_plan as bp

NOTE = ("DIAGNOSTIC (NOT A MEASUREMENT): the rebuilt diagnostic engine, booted through "
        "port_ab_boot.sh --pair-child from a hand-written plan outside the frozen manifest; "
        "nothing from this boot is comparable to a window")


def load(path):
    if path == "-":
        return sys.stdin.read()
    return pathlib.Path(path).read_text()


def sha_file(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def arg_value(args, flag):
    try:
        return args[args.index(flag) + 1]
    except (ValueError, IndexError):
        return None


def parse_set_env(pairs, flag="--set-env"):
    """KEY=VALUE pairs, already allowlisted and shape-checked by the caller.

    flag names the option the pairs came from, so a refusal says --set-arg when that is what the
    caller typed; reusing --set-env's wording made the message point at the wrong knob."""
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit("REFUSING: " + flag + " " + repr(pair) + " is not KEY=VALUE")
        key, value = pair.split("=", 1)
        if key in out and out[key] != value:
            raise SystemExit("REFUSING: " + flag + " " + key + " given twice with different values")
        out[key] = value
    return out


def pool_expectation(cfg):
    """(budget_mib, kv_resident_mib, pool_bytes) or None.

    The engine computes pool_bytes = (STRATA_RAM_BUDGET_MIB << 20) - (--kv-resident-mib << 20),
    page-aligned down (src/core/ram_pool.cpp pool_capacity_bytes, src/program/generate.cpp
    ~8335).  The boot's own 'pool_bytes=' line is authoritative; this is the pre-boot expectation.
    """
    env = cfg.get("env") or {}
    budget = str(env.get("STRATA_RAM_BUDGET_MIB") or "")
    if not budget.isdigit():
        return None
    kv = arg_value(cfg.get("args") or [], "--kv-resident-mib") or "0"
    kv_mib = int(kv) if str(kv).isdigit() else 0
    total = int(budget) << 20
    outside = kv_mib << 20 if kv_mib > 0 else 0
    if outside > total:
        return None
    return int(budget), kv_mib, (total - outside) & ~4095


def cmd_patch(a):
    base = json.loads(load(a.derived))
    new = json.loads(json.dumps(base))
    overrides = parse_set_env(a.set_env)
    if "STRATA_PTR_GUARD" in overrides or "STRATA_PTR_GUARD_ABORT" in overrides:
        raise SystemExit("REFUSING: the guard and the abort are not --set-env knobs")
    arg_overrides = parse_set_env(a.set_arg, flag="--set-arg")

    new["exe"] = a.engine
    env = dict(new.get("env") or {})
    if a.guard == "on":
        env["STRATA_PTR_GUARD"] = "1"
    else:
        env.pop("STRATA_PTR_GUARD", None)   # a '--guard off' run must not inherit the switch
    env.update(overrides)
    new["env"] = env
    # --set-arg: APPEND-ONLY. An arg already in the tuple's argv is refused: a replace
    # would differ from the frozen tuple invisibly (the same discipline the env patch keeps).
    base_args = list(base.get("args") or [])
    for k in arg_overrides:
        if k in base_args:
            raise SystemExit("REFUSING: --set-arg " + k + " is already in the derived "
                             "config's argv; the override is append-only")
    new["args"] = base_args + [item for k in sorted(arg_overrides) for item in (k, arg_overrides[k])]
    note = str(base.get("trial_note") or "")
    guard_note = ("; STRATA_PTR_GUARD=1 (guard armed)" if a.guard == "on" else
                  "; GUARD OFF (diagnostic): the guard is not set; only kernel fault lines "
                  "are counted, and reads run at validation speed")
    override_note = ""
    if overrides:
        shown = ", ".join(k + "=" + v for k, v in sorted(overrides.items()))
        override_note = "; ENV OVERRIDE (diagnostic, --set-env): " + shown
        exp = pool_expectation(new)
        if exp is not None:
            override_note += (" (expected pool_bytes %d, %.0f MiB after --kv-resident-mib %d)"
                              % (exp[2], exp[2] / (1 << 20), exp[1]))
    decode_note = ("; DECODE (--max-tokens %d): up to %d generated tokens per read on the same "
                   "prefill, for TG pricing" % (a.max_tokens, a.max_tokens))
    arg_note = ""
    if arg_overrides:
        shown_args = ", ".join(k + "=" + arg_overrides[k] for k in sorted(arg_overrides))
        arg_note = ("; ARG OVERRIDE (diagnostic, --set-arg, APPENDED to the derived tuple's "
                    "argv): " + shown_args)
    new["trial_note"] = NOTE + guard_note + decode_note + override_note + arg_note + ("; " + note if note else "")

    changed = sorted(k for k in set(base) | set(new) if base.get(k) != new.get(k))
    # env is in the diff only when it actually moved: a --guard off run with no --set-env changes
    # exe and trial_note only, and that is correct.
    expected = ["exe", "trial_note"]
    if new.get("env") != (base.get("env") or {}):
        expected = ["env", "exe", "trial_note"]
    if new.get("args") != base.get("args"):
        expected = sorted(expected + ["args"])
    if changed != expected:
        raise SystemExit("REFUSING: the patch moved fields " + repr(changed)
                         + ", not exactly " + repr(expected))
    allowed = sorted(({"STRATA_PTR_GUARD"} if a.guard == "on" else set()) | set(overrides))
    ebase, enew = base.get("env") or {}, env
    ekeys = sorted(k for k in set(ebase) | set(enew) if ebase.get(k) != enew.get(k))
    if ekeys != allowed:
        raise SystemExit("REFUSING: the patch moved env keys " + repr(ekeys)
                         + ", not exactly " + repr(allowed))
    # Compare everything the patch did NOT name.  The overridden keys leave BOTH sides: comparing
    # the base's old value with the new one is exactly what the override asks for.
    unchanged = {k: v for k, v in enew.items()
                 if k != "STRATA_PTR_GUARD" and k not in overrides}
    baseline = {k: v for k, v in ebase.items() if k not in overrides}
    if unchanged != baseline:
        raise SystemExit("REFUSING: the patch dropped or rewrote an existing env entry")
    if arg_overrides:
        appended = [item for k in sorted(arg_overrides) for item in (k, arg_overrides[k])]
        if new["args"] != list(base.get("args") or []) + appended:
            raise SystemExit("REFUSING: the patch moved the engine arguments beyond --set-arg")
    elif new["args"] != base["args"]:
        raise SystemExit("REFUSING: the patch moved the engine arguments")
    # STRATA_PTR_GUARD_ABORT=1 ends the process at the first in-range VA, which on this box can be a
    # coincidental device address; the abort line would then be read as a caught leak.  The config's
    # env map is copied into the engine's environment (serve/server.py child_env), so it is a second
    # route beside the boot's environment.  Refuse it here, in both places.
    if "STRATA_PTR_GUARD_ABORT" in enew:
        raise SystemExit("REFUSING: the derived config's env carries STRATA_PTR_GUARD_ABORT; the "
                         "diagnostic boot must run with the abort OFF (an abort at a coincidental "
                         "in-range VA would look like a caught leak)")

    if a.show_diff:
        before = json.dumps(base, indent=1, sort_keys=True).splitlines()
        after = json.dumps(new, indent=1, sort_keys=True).splitlines()
        sys.stderr.write("".join(line.rstrip("\n") + "\n" for line in difflib.unified_diff(
            before, after, "derived", "patched", n=1)))

    out = json.dumps(new, indent=1, sort_keys=True) + "\n"
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(out)
    print("wrote " + a.out)
    print("check_field exe               -> " + a.engine)
    print("check_field env               -> "
          + ("+ STRATA_PTR_GUARD=1" if a.guard == "on" else "guard OFF (no STRATA_PTR_GUARD)")
          + (", --set-env " + ", ".join(sorted(overrides)) if overrides else "")
          + ", " + str(len(ebase)) + " existing entries kept")
    print("check_field args              -> "
          + ("appended " + ", ".join(k + " " + arg_overrides[k] for k in sorted(arg_overrides))
             if arg_overrides else "unchanged"))
    print("check_field trial_note        -> DIAGNOSTIC marker"
          + (" + ENV OVERRIDE" if overrides else "")
          + (" + ARG OVERRIDE" if arg_overrides else "") + " + the derived note kept")
    exp = pool_expectation(new)
    if exp is None:
        print("pool_bytes expected           -> n/a (no integer STRATA_RAM_BUDGET_MIB in env)")
    else:
        budget, kv_mib, pool_bytes = exp
        print("pool_bytes expected           -> %d bytes (0x%x, %.0f MiB) = "
              "(STRATA_RAM_BUDGET_MIB=%d - --kv-resident-mib %d) << 20, page-aligned"
              % (pool_bytes, pool_bytes, pool_bytes / (1 << 20), budget, kv_mib))
        print("                                 the boot's own 'pool_bytes=' line is authoritative")
    return 0


def cmd_plan(a):
    out = pathlib.Path(a.out)
    cfg = json.loads(load(a.config))
    _, _, paths = pc.derive(a.arm, window=a.window, rep=a.rep, out=out,
                            boot=a.boot or None)
    paths = dict(paths)
    paths["config"] = str(out / "configs" / (paths["key"] + ".json"))

    if cfg.get("exe") != a.engine:
        raise SystemExit("REFUSING: the config's exe is " + repr(cfg.get("exe"))
                         + ", not the diagnostic engine " + a.engine)
    if a.guard == "on" and (cfg.get("env") or {}).get("STRATA_PTR_GUARD") != "1":
        raise SystemExit("REFUSING: the config does not carry STRATA_PTR_GUARD=1 (guard on)")
    if a.guard == "off" and "STRATA_PTR_GUARD" in (cfg.get("env") or {}):
        raise SystemExit("REFUSING: --guard off but the config still carries STRATA_PTR_GUARD")
    if int(cfg.get("port") or 0) != a.port:
        raise SystemExit("REFUSING: the config's port is " + repr(cfg.get("port"))
                         + ", the diagnostic boots on " + str(a.port))
    # the engine reads its sockets and cache dir from the CONFIG, so the plan must not
    # disagree with it: a plan-only path would boot a pair whose helper listens elsewhere.
    for label, cfg_value, plan_value in (
            ("expert_helper_socket", cfg.get("expert_helper_socket"), paths["socket"]),
            ("expert_helper_socket2", cfg.get("expert_helper_socket2"), paths["socket2"]),
            ("log", cfg.get("log"), paths["engine_log"]),
            ("--conversation-cache-dir",
             arg_value(cfg.get("args") or [], "--conversation-cache-dir"),
             paths["cache_dir"])):
        if cfg_value != plan_value:
            raise SystemExit("REFUSING: config " + label + " is " + repr(cfg_value)
                             + ", the plan says " + repr(plan_value))

    written = {
        "config": paths["config"],
        "engine log": str(cfg.get("log") or ""),
        "helper log": paths["helper_log"],
        "boot log": paths["boot_log"],
        "socket": paths["socket"],
        "socket2": paths["socket2"],
        "cache dir": paths["cache_dir"],
        "work dir": a.work,
    }
    prefix = str(out) + "/"
    for label, value in written.items():
        if not str(value).startswith(prefix):
            raise SystemExit("REFUSING: plan " + label + " = " + str(value)
                             + " is outside " + str(out))

    plan = {
        "key": paths["key"],
        "cfg": cfg,
        "paths": paths,
        "engine": pathlib.Path(a.engine),
        "helper": ROOT / pc.ARMS[a.arm]["helper"],
        "work": pathlib.Path(a.work),
        "helper_argv": pc.helper_argv(a.arm, paths),
        "helper_env": pc.helper_env(),
        "config_sha": sha_file(a.config),
        "engine_sha": sha_file(a.engine),
        "helper_sha": pc.ARMS[a.arm]["helper_sha256"],
    }
    text = bp.plan_text(plan, None)
    if a.write:
        pathlib.Path(a.write).write_text(text)
        print("wrote " + a.write)
    else:
        sys.stdout.write(text)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("patch")
    p.add_argument("--derived", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--show-diff", action="store_true")
    p.add_argument("--set-env", action="append", default=[], metavar="KEY=VALUE",
                   help="allowlisted environment override for the engine (repeatable)")
    p.add_argument("--set-arg", action="append", default=[], metavar="KEY=VALUE",
                   help="allowlisted engine-argv override, appended to the tuple's args (repeatable)")
    p.add_argument("--guard", choices=["on", "off"], default="on")
    p.add_argument("--max-tokens", type=int, default=16)
    p.set_defaults(func=cmd_patch)
    q = sub.add_parser("plan")
    q.add_argument("--config", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--engine", required=True)
    q.add_argument("--work", required=True)
    q.add_argument("--arm", required=True)
    q.add_argument("--window", required=True)
    q.add_argument("--boot", default=None)
    q.add_argument("--rep", type=int, required=True)
    q.add_argument("--port", type=int, required=True)
    q.add_argument("--write", default=None)
    q.add_argument("--guard", choices=["on", "off"], default="on")
    q.set_defaults(func=cmd_plan)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
PYHELPER
  chmod +x "$PLAN_PY"
}

# ------------------------------------------------------- /proc identity lookups, never a sweep
pids_by_exe() {  # $1 = fully resolved exe path
  local want=$1 d p exe
  for d in /proc/[0-9]*; do
    [[ -d $d ]] || continue
    p=$(basename -- "$d")
    [[ $p == "$$" || $p == "$PPID" ]] && continue
    [[ -e $d/exe ]] || continue
    exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
    [[ $exe == "$want" ]] && printf '%s\n' "$p"
  done
  return 0
}

pids_by_argv_token() {  # $1 = an exact argv element
  local token=$1 d p a hit
  for d in /proc/[0-9]*; do
    [[ -d $d ]] || continue
    p=$(basename -- "$d")
    [[ $p == "$$" || $p == "$PPID" ]] && continue
    [[ -r $d/cmdline ]] || continue
    hit=0
    while IFS= read -r -d '' a; do
      [[ $a == "$token" ]] && { hit=1; break; }
    done < "$d/cmdline" 2>/dev/null
    ((hit == 1)) && printf '%s\n' "$p"
  done
  return 0
}

argv_has() {  # $1 = pid, $2 = exact argv element
  local pid=$1 token=$2 a
  [[ -r /proc/$pid/cmdline ]] || return 1
  while IFS= read -r -d '' a; do
    [[ $a == "$token" ]] && return 0
  done < "/proc/$pid/cmdline" 2>/dev/null
  return 1
}

serving_pids() {
  local d p exe base
  for d in /proc/[0-9]*; do
    [[ -d $d ]] || continue
    p=$(basename -- "$d")
    [[ $p == "$$" || $p == "$PPID" ]] && continue
    [[ -e $d/exe ]] || continue
    exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
    base=$(basename -- "$exe")
    case $base in
      strata|strata-*) printf '%s %s\n' "$p" "$exe" ;;
    esac
  done
  return 0
}

wait_gone_list() {  # $1 seconds, $2 newline-separated pids; 0 when every pid is gone
  local secs=$1 list=$2 i alive p
  for ((i = 0; i < secs; i++)); do
    alive=0
    while IFS= read -r p; do
      [[ -n $p ]] || continue
      kill -0 "$p" 2>/dev/null && alive=1
    done <<< "$list"
    ((alive == 0)) && return 0
    sleep 1
  done
  return 1
}

# --fresh's destructive half, in one place: the cache dir, this key's sockets and the append-only
# engine log.  It is a function so the fixture self-test can exercise it on a redirected root
# without touching the live tree, and so main and selftest can never drift apart.
fresh_clear() {  # $1 engine log, $2 cache dir, $3 socket, $4 socket2
  local p
  # A destructive helper must never be able to reach outside the diagnostic tree, whatever a
  # caller passes.  Every path is checked against $DIAG before anything is removed.
  for p in "$1" "$2" "$3" "$4"; do
    case $p in
      "$DIAG"/*) ;;
      *) say "  REFUSING: --fresh path is outside $DIAG: $p"
         return 1 ;;
    esac
  done
  rm -rf -- "$2"
  rm -f -- "$3" "$4" "$1"
  say "  --fresh: removed the cache dir, this key's sockets and the engine log"
  return 0
}

collect_logs() {
  [[ -f $P_ELOG ]] && tr -d '\000' < "$P_ELOG" > "$GUARD_LOG"
  [[ -f $GUARD_LOG ]] || : > "$GUARD_LOG"
  [[ -f $P_HLOG ]] && cp -f "$P_HLOG" "$GUARD_BASE-helper.log"
  [[ -f $CHILD_LOG ]] && cp -f "$CHILD_LOG" "$GUARD_BASE-child.log"
  return 0
}

# One escalation step over a set of pids: TERM, bounded wait, then KILL for what is left.
# A fault-hung engine ignores the TERM (its ring never drains), and a "NOT QUIET" that turned the
# fault's own exit 3 into exit 1 would lose the very result the boot was spent on.  Pids are always
# exact (from /proc by exe/argv identity): never pkill/pgrep -f, whose pattern sits in the caller's
# own cmdline.
term_then_kill() {  # $1 label, $2 seconds to wait after TERM, $3 newline-separated pids
  local label=$1 secs=$2 list=$3 p left=''
  [[ -n $list ]] || return 0
  while IFS= read -r p; do
    [[ -n $p ]] || continue
    kill -TERM "$p" 2>/dev/null && say "  TERM $label $p"
  done <<< "$list"
  wait_gone_list "$secs" "$list" && return 0
  while IFS= read -r p; do
    [[ -n $p ]] || continue
    if kill -0 "$p" 2>/dev/null; then
      left="$left $p"
      kill -KILL "$p" 2>/dev/null && say "  KILL $label $p (still alive $secs s after TERM)"
    fi
  done <<< "$list"
  [[ -n $left ]] || return 0
  wait_gone_list 10 "$left" || return 1
  return 0
}

stop_all() {
  local p pids rc=0 alive=''
  say "stopping: server, engine, helper by exact pid (TERM, then KILL)"
  pids=$(pids_by_argv_token "$P_CONFIG")
  while IFS= read -r p; do
    [[ -n $p ]] || continue
    if argv_has "$p" "$P_WORK/serve/server.py"; then
      term_then_kill server 30 "$p" || rc=1
      break
    fi
  done <<< "$pids"
  sleep 2

  term_then_kill engine 20 "$(pids_by_exe "$(readlink -f "$P_ENGINE")")" || rc=1
  term_then_kill helper 20 "$(pids_by_exe "$(readlink -f "$P_HELPER")")" || rc=1

  pids=$(pids_by_exe "$(readlink -f "$P_ENGINE")")
  pids="$pids
$(pids_by_exe "$(readlink -f "$P_HELPER")")"
  while IFS= read -r p; do
    [[ -n $p ]] || continue
    kill -0 "$p" 2>/dev/null && alive="$alive $p"
  done <<< "$pids"
  while IFS= read -r p; do
    [[ -n $p ]] || continue
    argv_has "$p" "$P_WORK/serve/server.py" && kill -0 "$p" 2>/dev/null && alive="$alive $p"
  done < <(pids_by_argv_token "$P_CONFIG")
  if [[ -n $alive ]]; then
    say "  NOT QUIET after KILL: still alive:$alive"
    rc=1
  fi
  if [[ -n $(ss -H -ltn "sport = :$PORT" 2>/dev/null) ]]; then
    say "  NOT QUIET after KILL: port $PORT still bound"
    rc=1
  fi
  ((rc == 0)) && say "  quiet: no engine, helper or server process; port $PORT free"
  return "$rc"
}

# What a run leaves on disk, said plainly so the next attempt is not a guess.
say_leftovers() {
  local f
  say "left behind under $DIAG (all gitignored; remove with --fresh or by hand):"
  [[ -d $P_CACHE ]] && say "  cache dir   $P_CACHE ($(du -sh "$P_CACHE" 2>/dev/null | cut -f1))"
  for f in "$P_SOCK" "$P_SOCK2"; do
    [[ -e $f || -S $f ]] && say "  socket      $f (stale after a stop; --fresh removes it)"
  done
  [[ -e $GUARD_LOG ]] && say "  engine log  $GUARD_LOG (the verdict's input)"
  [[ -e $RUNNER_LOG ]] && say "  runner log  $RUNNER_LOG (--runner-log for guard_verdict.py)"
  [[ -d $DIAG/run ]] && say "  run/        $DIAG/run (plan, diag_plan.py, affinity snapshot)"
  [[ -d $DIAG/records ]] && say "  records/    $DIAG/records (ab9_driver records)"
  return 0
}

# shellcheck disable=SC2329  # invoked by the EXIT/INT/TERM traps below
on_exit() {
  local rc=$?
  trap - EXIT INT TERM
  if ((BOOTED == 1 && STOPPED == 0)); then
    stop_all || true
    collect_logs
    say_leftovers
  fi
  exit "$rc"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# --------------------------------------------------------------------------- health wait
# A refused argv, a helper that never listens or a missing model must not burn the whole 1800 s
# wait.  Poll the child every second and read its own log: the first REFUSING / Missing / readiness
# line, or a dead child with no /health, ends the wait at once with that line in EARLY_WHY.
# Arguments: $1 child pid, $2 child log, $3 bound in seconds.
EARLY_FAIL_RE="REFUSING|^Missing:|Helper readiness timed out|second channel socket missing|Helper exited|Missing: "
wait_health() {  # $1 child pid, $2 child log, $3 bound seconds, $4 port (default $PORT)
  local child_pid=$1 child_log=$2 bound=$3 port=${4:-$PORT} i j early='' healthy=0 ticks
  EARLY_WHY=""
  ticks=$((bound / 5))
  ((ticks > 0)) || ticks=1
  for ((i = 0; i < ticks; i++)); do
    if curl -fsS -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      healthy=1
      break
    fi
    for ((j = 0; j < 4; j++)); do
      if [[ -f $child_log ]]; then
        early=$(grep -a -m1 -E "$EARLY_FAIL_RE" "$child_log" 2>/dev/null || true)
        [[ -n $early ]] && break
      fi
      if ! kill -0 "$child_pid" 2>/dev/null; then
        early="the boot child exited before the engine answered /health"
        break
      fi
      sleep 1
    done
    [[ -n $early ]] && break
  done
  if ((healthy == 1)); then
    say "  healthy after ~$((i * 5))s"
    return 0
  fi
  if [[ -n $early ]]; then
    EARLY_WHY=$early
    say "  BOOT FAILED EARLY (after ~$((i * 5 + 1))s): $early"
    say "  not waiting out the ${bound}s bound; the child log is $child_log"
  else
    EARLY_WHY="no answer within ${bound}s"
    say "  no /health within ${bound}s"
  fi
  return 1
}

check_engine_knobs() {  # 0 ok, 5 a requested knob is absent, 1 an unrequested one is present
  local k line v rc=0
  for k in $KNOB_LIST; do
    line=$(printf '%s\n' "$environ" | grep "^$k=" | head -1 || true)
    if [ -n "$line" ]; then
      v=${line#*=}
      case " $SANCTIONED " in
        *" $k "*) say "    $k=$v present" ;;
        *) say "  UNREQUESTED KNOB IN THE ENGINE ENVIRONMENT: $k=$v"
           say "       the launch strips every knob, so this came in through the config or a code path"
           say "       outside --set-env; this leg is not the baseline/mitigated pair it claims"
           rc=1 ;;
      esac
    else
      case " $SANCTIONED " in
        *" $k "*) say "  REQUESTED KNOB ABSENT FROM THE ENGINE ENVIRONMENT: $k"
                  [ "$rc" = 0 ] && rc=5 ;;
        *) say "    $k absent (not requested)" ;;
      esac
    fi
  done
  return "$rc"
}

describe_env() {  # prints every diagnostic variable the engine holds, then requested absences
  say "  engine env (diagnostic variables present in /proc/${EP:-?}/environ):"
  env_dump=$(printf '%s\n' "$environ" | grep -E '^(STRATA_PTR_GUARD[^=]*|STRATA_REFILL_[^=]*|STRATA_POOL_NOHUGEPAGE|STRATA_RAM_BUDGET_MIB|HSA_USERPTR_FOR_PAGED_MEM|AMD_SERIALIZE_[^=]*)=' | sort || true)
  if [[ -n $env_dump ]]; then
    printf '%s\n' "$env_dump" | sed 's/^/    /'
  else
    say "    (none of the diagnostic variables are present)"
  fi
  for kv in "${SETENV[@]-}"; do
    [[ -n $kv ]] || continue
    k=${kv%%=*}
    if ! printf '%s\n' "$environ" | grep -q "^$k="; then
      say "  ABSENT: $k was requested via --set-env but is not in the engine environment"
    fi
  done
  return 0
}

# --set-arg is proven from the engine's OWN argv, never from trial_note alone: the appended pair
# IS the override, and the harness's own rule is that a proof printed to a terminal cannot be
# analysed after the fact.  The engine's cmdline is [exe, --serve, <the config's args>, <the flags
# serve/server.py appends>] (serve/server.py:1302, expert_helper_args/layer_split), so the pair is
# the tail of the CONFIG's arg block, not of the whole cmdline: a literal "last two elements of
# /proc/<pid>/cmdline" test would fail on this very tuple, whose --layer-split and
# --expert-helper-socket* come after it.  Proven here: the pair appears EXACTLY ONCE in argv, it
# follows the config's last original argument, and the patched config itself ends with it.
prove_engine_argv() {  # 0 ok, 1 the appended pair is missing, duplicated or misplaced
  local i n count key val before
  local -a argv=() cfg_args=()
  ((${#SETARG[@]})) || { say "  argv proof skipped: this boot used no --set-arg"; return 0; }
  mapfile -d '' -t argv < "/proc/$EP/cmdline" 2>/dev/null || true
  if ((${#argv[@]} == 0)); then
    say "ABORT: /proc/$EP/cmdline is empty, so the --set-arg pair cannot be proven in the argv"
    return 1
  fi
  mapfile -t cfg_args < <(jq -r '.args[]' "$CFG" 2>/dev/null || true)
  if ((${#cfg_args[@]} < 3)); then
    say "ABORT: the patched config $CFG has no readable args, so the argv proof cannot be made"
    return 1
  fi
  for kv in "${SETARG[@]}"; do
    key=${kv%%=*}
    val=${kv#*=}
    count=0
    n=-1
    for ((i = 0; i + 1 < ${#argv[@]}; i++)); do
      if [[ ${argv[i]} == "$key" && ${argv[i+1]} == "$val" ]]; then
        count=$((count + 1))
        n=$i
      fi
    done
    if ((count != 1)); then
      say "ABORT: '$key $val' appears $count time(s) in /proc/$EP/cmdline; --set-arg appends it exactly once"
      return 1
    fi
    before=${cfg_args[-3]}
    if [[ ${argv[n-1]} != "$before" ]]; then
      say "ABORT: '$key $val' is not at the tail of the config's arg block: it follows '${argv[n-1]}', not the config's last original arg '$before'"
      return 1
    fi
    if [[ ${cfg_args[-2]} != "$key" || ${cfg_args[-1]} != "$val" ]]; then
      say "ABORT: the patched config's args do not end with '$key $val' (they end with '${cfg_args[-2]} ${cfg_args[-1]}')"
      return 1
    fi
    say "  argv proof: '$key $val' at argv[$n] of ${#argv[@]}, exactly once, at the config block tail (after '${argv[n-1]}'; read from /proc/$EP/cmdline)"
  done
  return 0
}

finish_run() {  # decides the exit code from the collected evidence, then exits
  say "engine log kept at $GUARD_LOG"
  say "reads fired: $fired; guard lines: $total_guard; kernel fault lines: $total_fault"
  if ((total_guard > 0)); then
    say "guard output:"
    grep -a -F 'strata ptr-guard:' "$GUARD_LOG" | sed 's/^/  /'
  fi
  say "records: $DIAG/records"

  # The verdict first, the cleanliness second: a fault-hung engine that needed a KILL leaves a
  # "NOT QUIET" note, and turning that into exit 1 would throw away the result the boot was spent on.
  #
  # The trigger is a FAULT, never the guard count: with STRATA_PTR_GUARD=1 every guarded read emits
  # tens of thousands of 'strata ptr-guard:' lines, so total_guard > 0 is true on every armed boot
  # and keying on it made clean guarded boots exit 3 (observed: 315,858 guard lines, 0 faults,
  # a normal atexit, exit 3).  Guard lines are printed as evidence below; only FAULT (a per-read
  # kernel fault in this boot's segment) or total_fault (the same, counted in the kept log) decides.
  if ((FAULT == 1 || total_fault > 0)); then
    if ((total_guard == 0)); then
      say "a kernel fault fired with NO guard line: the pointer left the registered pool range,"
      say "or the guard call sites do not cover this path (see $GUARD_LOG)"
    fi
    if ((stop_rc != 0)); then
      say "WARNING: the pair did not stop quietly even after KILL (see above); a fault WAS observed,"
      say "         so this still exits 3. The pids are listed above for a person to clear."
    fi
    say_leftovers
    exit 3
  fi
  if ((stop_rc != 0)); then
    say_leftovers
    die 1 "the pair did not stop quietly; see the lines above"
  fi
  if ((READ_FAIL == 1)); then
    die 1 "a read failed without a fault line; see $DRIVER_LOG"
  fi
  say "no fault observed in $fired cold read(s) (guard $GUARD)"
  say "verdict input: $GUARD_LOG --runner-log $RUNNER_LOG"
  say_leftovers
  exit 0
}

# ------------------------------------------------------------------------------ selftest
# Fixture only: exercise the health-wait early-failure path with synthetic children, then stop.
# No engine, no GPU, no port, no boot.  Uses the redirected diag root, never the live logs.
if ((SELFTEST == 1)); then
  st=$DIAG/selftest
  rm -rf -- "$st"
  mkdir -p "$st"
  pass=0
  fail=0
  t0=$(date +%s)

  # (1) a child that prints REFUSING must end the wait at once, quoting the line
  cat > "$st/refusing.sh" <<'SH'
#!/bin/sh
echo "REFUSING: synthetic refusal for the health-loop fixture"
sleep 120
SH
  chmod +x "$st/refusing.sh"
  : > "$st/refusing.log"
  setsid "$st/refusing.sh" > "$st/refusing.log" 2>&1 &
  cpid=$!
  disown "$cpid" 2>/dev/null || true
  EARLY_WHY=''
  start=$(date +%s)
  if wait_health "$cpid" "$st/refusing.log" 60 65533; then
    ok=no
  else
    ok=yes
  fi
  elapsed=$(( $(date +%s) - start ))
  kill -KILL "$cpid" 2>/dev/null || true
  if [[ $ok == yes && $EARLY_WHY == *REFUSING* && $elapsed -lt 10 ]]; then
    say "selftest: REFUSING child ended the wait in ${elapsed}s with the line quoted: PASS"
    pass=$((pass + 1))
  else
    say "selftest: REFUSING child: FAIL (ok=$ok elapsed=${elapsed}s why=$EARLY_WHY)"
    fail=$((fail + 1))
  fi

  # (2) a child that dies silently must also end the wait (no 60 s burn)
  cat > "$st/dies.sh" <<'SH'
#!/bin/sh
exit 1
SH
  chmod +x "$st/dies.sh"
  : > "$st/dies.log"
  setsid "$st/dies.sh" > "$st/dies.log" 2>&1 &
  cpid=$!
  sleep 1
  EARLY_WHY=''
  start=$(date +%s)
  if wait_health "$cpid" "$st/dies.log" 60 65533; then ok=no; else ok=yes; fi
  elapsed=$(( $(date +%s) - start ))
  if [[ $ok == yes && $elapsed -lt 10 ]]; then
    say "selftest: dead child ended the wait in ${elapsed}s: PASS"
    pass=$((pass + 1))
  else
    say "selftest: dead child: FAIL (ok=$ok elapsed=${elapsed}s)"
    fail=$((fail + 1))
  fi

  # (3) the live-log rule: preserved logs are allowed; a stale append target is not, and a
  #     fixture root must hold no *.engine.log at all.  Both states are constructed, so the rule is
  #     proven in both directions instead of asserted only on today's tree.
  mkdir -p "$st/live-ok/logs" "$st/live-stale/logs"
  : > "$st/live-ok/logs/ptrguard-$KEY-20260101-000000.engine.log"
  : > "$st/live-ok/logs/$KEY-runner.log"
  : > "$st/live-stale/logs/$KEY.engine.log"
  if [[ -z $(live_log_violations "$st/live-ok/logs") ]]; then
    say "selftest: a preserved ptrguard-*.engine.log is accepted: PASS"
    pass=$((pass + 1))
  else
    say "selftest: preserved ptrguard-*.engine.log was rejected: FAIL"
    fail=$((fail + 1))
  fi
  stale_bad=$(live_log_violations "$st/live-stale/logs")
  if [[ $stale_bad == *STALE* && $stale_bad == *"$KEY.engine.log"* ]]; then
    say "selftest: a stale $KEY.engine.log is rejected with an actionable message: PASS"
    pass=$((pass + 1))
  else
    say "selftest: stale append target was not rejected: FAIL ($stale_bad)"
    fail=$((fail + 1))
  fi
  live_dir=${FAULT_VA_LIVE_DIAG:-$HERE/out/diag}/logs
  live_bad=$(live_log_violations "$live_dir")
  if [[ -z $live_bad ]]; then
    say "selftest: live logs hold only preserved logs, no $KEY.engine.log: PASS ($live_dir)"
    pass=$((pass + 1))
  else
    say "selftest: live logs FAIL ($live_dir):$live_bad"
    fail=$((fail + 1))
  fi
  fixture_engine_logs=$(find "$st" -name '*.engine.log' -not -path '*/live-*/*' | wc -l)
  if [[ $fixture_engine_logs -eq 0 ]]; then
    say "selftest: fixture root clean of *.engine.log (the live path was never written): PASS"
    pass=$((pass + 1))
  else
    say "selftest: fixture root holds $fixture_engine_logs unexpected *.engine.log: FAIL"
    fail=$((fail + 1))
  fi

  # (4) --fresh's clear removes the append-only engine log, the cache dir and both sockets
  mkdir -p "$st/fresh/logs" "$st/fresh/cache/k" "$st/fresh/run"
  printf 'stale\n' > "$st/fresh/logs/$KEY.engine.log"
  mkdir -p "$st/fresh/cache/$KEY"
  : > "$st/fresh/run/pa-$KEY.sock"
  : > "$st/fresh/run/pa-$KEY-2.sock"
  fresh_clear "$st/fresh/logs/$KEY.engine.log" "$st/fresh/cache/$KEY" \
    "$st/fresh/run/pa-$KEY.sock" "$st/fresh/run/pa-$KEY-2.sock" >/dev/null
  if [[ ! -e $st/fresh/logs/$KEY.engine.log && ! -e $st/fresh/cache/$KEY \
        && ! -e $st/fresh/run/pa-$KEY.sock && ! -e $st/fresh/run/pa-$KEY-2.sock ]]; then
    say "selftest: --fresh's clear removed the engine log, cache dir and sockets: PASS"
    pass=$((pass + 1))
  else
    say "selftest: --fresh's clear: FAIL"
    fail=$((fail + 1))
  fi

  # (3b) the env report names what the engine holds and what a requested key is missing from
  saved_environ=$environ
  saved_setenv=("${SETENV[@]-}")
  environ=$(printf '%s
' 'STRATA_PTR_GUARD=1' 'STRATA_RAM_BUDGET_MIB=8192' \
    'HSA_USERPTR_FOR_PAGED_MEM=0' 'PATH=/usr/bin')
  SETENV=(AMD_SERIALIZE_KERNEL=1 STRATA_PTR_GUARD=1)
  env_report=$(describe_env)
  if [[ $env_report == *"STRATA_PTR_GUARD=1"* && $env_report == *"STRATA_RAM_BUDGET_MIB=8192"* \
        && $env_report == *"ABSENT: AMD_SERIALIZE_KERNEL"* && $env_report != *"PATH="* ]]; then
    say "selftest: env report lists present diagnostics and names absent requested keys: PASS"
    pass=$((pass + 1))
  else
    say "selftest: env report: FAIL"
    fail=$((fail + 1))
  fi
  environ=$saved_environ
  SETENV=("${saved_setenv[@]}")

  # (3c) an UNREQUESTED knob present in the engine stops the run (rc 1), naming the value
  saved_sanctioned=$SANCTIONED
  environ=$(printf '%s\n' 'STRATA_REFILL_BLOCKING=0' 'PATH=/usr/bin')
  SANCTIONED=" "
  knob_out=$(check_engine_knobs 2>&1)
  knob_rc=$?
  if [ "$knob_rc" = 1 ] && [[ "$knob_out" == *"UNREQUESTED KNOB IN THE ENGINE ENVIRONMENT: STRATA_REFILL_BLOCKING=0"* ]]; then
    say "selftest: an unrequested knob in the engine stops the run with its value: PASS"
    pass=$((pass + 1))
  else
    say "selftest: unrequested knob: FAIL (rc=$knob_rc)"
    fail=$((fail + 1))
  fi

  # (3d) a REQUESTED knob missing from the engine exits 5 with the named line
  environ=$(printf '%s\n' 'PATH=/usr/bin')
  SANCTIONED=" STRATA_REFILL_BLOCKING "
  knob_out=$(check_engine_knobs 2>&1)
  knob_rc=$?
  if [ "$knob_rc" = 5 ] && [[ "$knob_out" == *"REQUESTED KNOB ABSENT FROM THE ENGINE ENVIRONMENT: STRATA_REFILL_BLOCKING"* ]]; then
    say "selftest: a requested knob absent from the engine exits 5 and names it: PASS"
    pass=$((pass + 1))
  else
    say "selftest: requested knob absent: FAIL (rc=$knob_rc)"
    fail=$((fail + 1))
  fi

  # (3e) the same knob present and sanctioned is accepted and printed with its value
  environ=$(printf '%s\n' 'STRATA_REFILL_BLOCKING=1')
  knob_out=$(check_engine_knobs 2>&1)
  knob_rc=$?
  if [ "$knob_rc" = 0 ] && [[ "$knob_out" == *"STRATA_REFILL_BLOCKING=1 present"* ]]; then
    say "selftest: a sanctioned knob present is reported with its value: PASS"
    pass=$((pass + 1))
  else
    say "selftest: sanctioned knob present: FAIL (rc=$knob_rc)"
    fail=$((fail + 1))
  fi
  environ=$saved_environ
  SANCTIONED=$saved_sanctioned

  # (4b) --fresh's clear REFUSES any path outside the diagnostic tree
  if ! fresh_clear /tmp/opencode/fresh-outside.engine.log /tmp/opencode/fresh-outside-cache \
        /tmp/opencode/a.sock /tmp/opencode/b.sock >/dev/null 2>&1 \
      && [[ ! -e /tmp/opencode/fresh-outside.engine.log ]]; then
    say "selftest: --fresh refuses paths outside the diag tree: PASS"
    pass=$((pass + 1))
  else
    say "selftest: --fresh outside-tree refusal: FAIL"
    fail=$((fail + 1))
  fi

  # (5) a TERM-ignoring child (a fault-hung engine) is KILLed after the bounded wait.
  cat > "$st/hung.sh" <<'SH'
#!/bin/sh
trap '' TERM
sleep 120
SH
  chmod +x "$st/hung.sh"
  setsid "$st/hung.sh" >/dev/null 2>&1 &
  hpid=$!
  disown "$hpid" 2>/dev/null || true
  sleep 1
  start=$(date +%s)
  if term_then_kill fixture 2 "$hpid" >/dev/null 2>&1 && ! kill -0 "$hpid" 2>/dev/null; then
    say "selftest: TERM-ignoring child KILLed after the bound ($(( $(date +%s) - start ))s): PASS"
    pass=$((pass + 1))
  else
    say "selftest: TERM-ignoring child: FAIL"
    fail=$((fail + 1))
  fi

  # (6) this run's runner log holds the arming-proof channel (the tee works)
  if [[ -s $RUNNER_LOG ]] && grep -q 'selftest: REFUSING child ended' "$RUNNER_LOG"; then
    say "selftest: runner log written and readable at $RUNNER_LOG: PASS"
    pass=$((pass + 1))
  else
    say "selftest: runner log: FAIL ($RUNNER_LOG)"
    fail=$((fail + 1))
  fi

  say "selftest: ${pass} pass, ${fail} fail (diag root $DIAG, $(( $(date +%s) - t0 ))s)"
  ((fail == 0)) && exit 0
  exit 1
fi


# ------------------------------------------------------------------------------- cold reads
# This boot's slice of the engine log: everything after the LAST 'engine started:' line.  The log
# is append-only, so a restarted engine (or a preserved segment) leaves an earlier boot's lines
# above the current marker; its fault must never stop this run.  No marker: the whole file.
boot_slice() {
  [[ -f $P_ELOG ]] || return 0
  tr -d '\000' < "$P_ELOG" 2>/dev/null | awk '
    /engine started:/ { buf = ""; next }
    { buf = buf $0 "\n" }
    END { printf "%s", buf }'
  return 0
}

# Guard output is EVIDENCE, never a stop condition: with STRATA_PTR_GUARD=1 a guarded read emits
# thousands of these lines, so counting them and breaking on "g > 0" ended every guarded run after
# read 1.  Only a kernel fault in this boot's segment ends the loop.
guard_count() {
  local n
  n=$(boot_slice | grep -a -c -F 'strata ptr-guard:')
  printf '%s' "${n:-0}"
}
fault_count() {
  local n
  n=$(boot_slice | grep -a -c -E 'Memory access fault|Page not present or supervisor privilege|GPU reset')
  printf '%s' "${n:-0}"
}

# The read loop, in one function so the fixture can drive it with a stub driver through the same
# code path the real run uses.  $1 = interpreter, $2 = driver script.
fire_reads() {
  local py=$1 drv=$2 i seed corp corp_sha read_rc g f
  FAULT=0
  READ_FAIL=0
  fired=0
  for ((i = 1; i <= READS; i++)); do
    seed=$(seed_for "$i")
    corp=$(corpus_path "$seed")
    [[ -f $corp ]] || die 1 "corpus missing: $corp"
    corp_sha=$(sha256sum "$corp" | cut -d' ' -f1)
    say "  read $i/$READS: seed $seed (max_tokens $MAXTOK)"
    "$py" "$drv" --arm "$ARM" --leg "cold$i-$STAMP" --kind prefill --ctx "$CORPUS_CTX" \
      --prompt-file "$corp" --prompt-sha256 "$corp_sha" --max-tokens "$MAXTOK" \
      --out "$DIAG/records" --elog "$P_ELOG" --hlog "$P_HLOG" \
      --url "http://127.0.0.1:$PORT/v1/chat/completions" --engine-pid "$EP" \
      >>"$DRIVER_LOG" 2>&1
    read_rc=$?
    fired=$i
    g=$(guard_count)
    f=$(fault_count)
    say "  after read $i: guard lines $g, kernel fault lines $f (driver rc $read_rc)"
    # ONLY a kernel fault in this boot's segment stops the cadence.  Guard lines are recorded.
    if ((f > 0)); then FAULT=1; break; fi
    if ! kill -0 "$EP" 2>/dev/null; then
      say "  the engine pid $EP is gone after read $i (see $P_ELOG)"
      FAULT=1
      break
    fi
    if ((read_rc != 0)); then
      READ_FAIL=1
      break
    fi
  done
  return 0
}

# ------------------------------------------------------------------------ fixture-reads
# Fixture only: drive the REAL read loop with a stub driver, so the cadence bug that stopped every
# guarded run after read 1 is proven fixed without a boot.  Three cases:
#   ok       guard lines on every read, no fault          -> 3 reads fired
#   fault2   a kernel fault appended during read 2        -> stops at read 2
#   oldfault a fault that belongs to an EARLIER boot's segment -> 3 reads fired
if [[ -n ${FIXTURE_READS:-} ]]; then
  case_name=$FIXTURE_READS
  froot=$DIAG/fixture-reads/$case_name
  rm -rf -- "$froot"
  mkdir -p "$froot/records"
  P_ELOG=$froot/engine.log
  : > "$P_ELOG"
  P_HLOG=$froot/helper.log
  DRIVER_LOG=$froot/driver.log
  EP=$$
  READS=3
  STAMP=fixture
  export STUB_COUNTER=$froot/counter STUB_ELOG=$P_ELOG
  case $case_name in
    ok|fault2|oldfault) ;;
    *) say "fixture-reads: unknown case $case_name (ok|fault2|oldfault)"; exit 2 ;;
  esac
  if [[ $case_name == oldfault ]]; then
    # an appended log: boot 1 faulted, boot 2 is the one this run is in
    {
      echo "engine started: old --serve"
      echo "Memory access fault by GPU node-2 (Agent handle: 0x1) on address 0x7f4ca2dc0000. Reason: Page not present or supervisor privilege."
      echo "engine started: new --serve"
    } > "$P_ELOG"
    STUB_FAULT_ON=0
  elif [[ $case_name == fault2 ]]; then
    STUB_FAULT_ON=2
  else
    STUB_FAULT_ON=0
  fi
  export STUB_FAULT_ON
  cat > "$froot/stub.sh" <<'STUB'
#!/bin/sh
n=0
[ -f "$STUB_COUNTER" ] && n=$(cat "$STUB_COUNTER")
n=$((n + 1))
echo "$n" > "$STUB_COUNTER"
i=0
while [ $i -lt 25 ]; do
  printf 'strata ptr-guard: HOST POINTER IN DEVICE PATH: where=fixture:read.%s ptr=0x7f4c90000010 offset=16 pool_base=0x7f4c90000000 pool_bytes=34359738368 detail=-\n' "$n" >> "$STUB_ELOG"
  i=$((i + 1))
done
if [ "$STUB_FAULT_ON" = "$n" ]; then
  printf 'Memory access fault by GPU node-2 (Agent handle: 0x1) on address 0x7f4ca2dc0000. Reason: Page not present or supervisor privilege.\n' >> "$STUB_ELOG"
fi
exit 0
STUB
  chmod +x "$froot/stub.sh"
  fire_reads /bin/sh "$froot/stub.sh"
  fg=$(guard_count)
  ff=$(fault_count)
  say "fixture-reads $case_name: reads fired $fired, guard lines $fg, faults $ff, FAULT=$FAULT"
  rc=1
  case $case_name in
    ok)       [[ $fired == 3 && $FAULT == 0 && $fg -gt 0 && $ff == 0 ]] && rc=0 ;;
    fault2)   [[ $fired == 2 && $FAULT == 1 && $ff == 1 ]] && rc=0 ;;
    oldfault) [[ $fired == 3 && $FAULT == 0 && $ff == 0 ]] && rc=0 ;;
  esac
  if ((rc == 0)); then
    say "fixture-reads $case_name: PASS"
  else
    say "fixture-reads $case_name: FAIL"
  fi
  exit "$rc"
fi

# ------------------------------------------------------------------------- fixture-exit
# Fixture only: drive the REAL exit decision with a synthetic kept log, so the guard-count
# regression (a clean guarded boot exiting 3) is proven fixed without a boot.  The case is
# checked by test_diag_boot.sh on the exit code and the printed lines.
if [ -n "$FIXTURE_EXIT" ]; then
  froot=$DIAG/fixture-exit/$FIXTURE_EXIT
  rm -rf "$froot"
  mkdir -p "$froot"
  GUARD_LOG=$froot/engine.log
  : > "$GUARD_LOG"
  case $FIXTURE_EXIT in
    ok-guarded|fault-guarded)
      i=0; while [ $i -lt 40 ]; do
        printf 'strata ptr-guard: HOST POINTER IN DEVICE PATH: where=fixture:seam.%s ptr=0x7f4c90000010 offset=16 pool_base=0x7f4c90000000 pool_bytes=34359738368 detail=-\n' "$i" >> "$GUARD_LOG"
        i=$((i + 1))
      done ;;
  esac
  case $FIXTURE_EXIT in
    fault-guarded|fault-guardoff|fault-noguard)
      printf 'Memory access fault by GPU node-2 (Agent handle: 0x1) on address 0x7f4ca2dc0000. Reason: Page not present or supervisor privilege.\n' >> "$GUARD_LOG" ;;
  esac
  case $FIXTURE_EXIT in
    ok-guarded|fault-guarded|clean-guardoff|fault-guardoff|fault-noguard) ;;
    *) say "fixture-exit: unknown case $FIXTURE_EXIT"; exit 2 ;;
  esac
  case $FIXTURE_EXIT in
    clean-guardoff|fault-guardoff) GUARD=off ;;
    *) GUARD=on ;;
  esac
  total_guard=$(grep -a -c -F 'strata ptr-guard:' "$GUARD_LOG" 2>/dev/null)
  total_fault=$(grep -a -c -E 'Memory access fault|Page not present or supervisor privilege|GPU reset' "$GUARD_LOG" 2>/dev/null)
  FAULT=0
  [ "$total_fault" -gt 0 ] && FAULT=1
  stop_rc=0
  READ_FAIL=0
  fired=3
  finish_run
fi

# ------------------------------------------------------- preflight 0: the binary, before writes
[[ $DIAG == /* ]] || die 1 "internal: out/diag is not an absolute path ($DIAG)"
[[ -e $ENGINE ]] || die 1 "diagnostic engine not found: $ENGINE (pass --engine PATH)"
[[ -f $ENGINE ]] || die 1 "diagnostic engine is not a regular file: $ENGINE"
[[ -x $ENGINE ]] || die 1 "diagnostic engine is not executable: $ENGINE"
ENGINE_SHA=$(sha256sum "$ENGINE" | cut -d' ' -f1)
say "engine: $ENGINE"
say "  sha256 $(printf '%s' "$ENGINE_SHA" | cut -c1-16)"

ldd_out=$(LD_LIBRARY_PATH=$ROCM_LIB ldd "$ENGINE" 2>&1) || die 1 "ldd failed on $ENGINE"
if printf '%s\n' "$ldd_out" | grep -q 'not found'; then
  printf '%s\n' "$ldd_out" | grep 'not found' >&2
  die 1 "ldd reports unresolved libraries under LD_LIBRARY_PATH=$ROCM_LIB"
fi
expect_lib() {  # $1 library, $2 required resolved path
  local got
  got=$(printf '%s\n' "$ldd_out" | awk -v lib="$1" '$1 == lib && $2 == "=>" {print $3; exit}')
  if [[ $got != "$2" ]]; then
    [[ -n $got ]] || got='<missing>'
    die 1 "ldd: $1 resolves to '$got', expected $2 (wrong ROCm userspace: this box links and runs against 6.1.0, never /opt/rocm)"
  fi
  say "  ldd $1 -> $got"
}
expect_lib libhipblas.so.2 /opt/rocm-6.1.0/lib/libhipblas.so.2
expect_lib libamdhip64.so.6 /opt/rocm-6.1.0/lib/libamdhip64.so.6
expect_lib librocblas.so.4 /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4

mkdir -p "$DIAG/configs" "$DIAG/logs" "$DIAG/run" "$DIAG/records"
write_plan_helper || die 1 "could not write $PLAN_PY"

# ---------------------------------------------------------------- config: derive, then patch
say "deriving $KEY into $DIAG/configs"
variant_args=()
[ -n "$VARIANT" ] && variant_args=(--variant "$VARIANT")
"$PY" "$CFG_CLI" --arm "$ARM" --window "$WINDOW" --rep "$REP" --out-dir "$DIAG" --write \
  "${variant_args[@]}" \
  || die 1 "port_ab_configs.py refused the derivation of $KEY"
cp -f "$CFG" "$DERIVED" || die 1 "could not keep the derived config at $DERIVED"
say "config diff (derived -> patched):"
patch_args=(--derived "$DERIVED" --out "$CFG" --engine "$ENGINE" --show-diff --guard "$GUARD"
  --max-tokens "$MAXTOK")
for kv in "${SETENV[@]}"; do patch_args+=(--set-env "$kv"); done
# the = form: argparse refuses a VALUE token starting with - in the space form
for kv in "${SETARG[@]}"; do patch_args+=("--set-arg=$kv"); done
show_cmd "$PY" "$PLAN_PY" patch "${patch_args[@]}"
"$PY" "$PLAN_PY" patch "${patch_args[@]}" \
  || die 1 "config patch failed"
say "  patched config: $CFG"

# --------------------------------------------------------------------------------------- plan
PINNED_TREE=$(jq -r '.cwd' "$CFG")
[[ -n $PINNED_TREE && $PINNED_TREE != null ]] || die 1 "the derived config carries no cwd"
[[ -f $PINNED_TREE/serve/server.py ]] || die 1 "pinned server tree missing: $PINNED_TREE/serve/server.py"
"$PY" "$PLAN_PY" plan --config "$CFG" --out "$DIAG" --engine "$ENGINE" \
  --work "$DIAG/work" --arm "$ARM" --window "$WINDOW" --rep "$REP" --port "$PORT" \
  --guard "$GUARD" --write "$PLAN" || die 1 "plan generation failed"
# shellcheck disable=SC1090  # the plan is generated at run time by the helper above
source "$PLAN"
# Knobs this boot is ALLOWED to have in the engine: the ones --set-env requested plus the ones
# the config itself carries (the tuple's STRATA_RAM_BUDGET_MIB, arm B's STRATA_POOL_NOHUGEPAGE).
# Anything else of KNOB_LIST present in the engine came from the inherited environment.
SANCTIONED=" "
for _k in $KNOB_LIST; do
  case " ${SETENV[*]-} " in *" $_k="*) SANCTIONED="$SANCTIONED$_k " ;; esac
done
while IFS= read -r _k; do
  case " $SANCTIONED " in *" $_k "*) ;; *) SANCTIONED="$SANCTIONED$_k " ;; esac
done < <(jq -r '.env // {} | keys[]' "$CFG" 2>/dev/null || true)

# The launch strips every knob (boot_env), so an exported one cannot reach the engine; but a leg
# that LOOKS like a baseline while the caller's shell names the mitigation is not auditable.
# Refuse before booting, naming the variable, exactly as for the abort switch.
for _k in $KNOB_LIST; do
  [ -z "${!_k:-}" ] && continue
  case " ${SETENV[*]-} " in
    *" $_k="*) ;;   # requested: the exported value is stripped and the config supplies the real one
    *) die 1 "$_k is exported in this shell (${!_k}) but was not requested with --set-env, so this boot would not be the leg it claims. unset $_k, or pass --set-env $_k=VALUE" ;;
  esac
done
[[ $P_ENGINE == "$ENGINE" ]] || die 1 "plan P_ENGINE ($P_ENGINE) is not the diagnostic engine"
[[ $P_PORT == "$PORT" ]] || die 1 "plan P_PORT ($P_PORT) is not $PORT"
say "plan: $PLAN"

# -------------------------------------------------------------- preflight: the box (live state)
# The abort switch is refused twice: here for the caller's exported value (it would ride the boot's
# inherited environment into the engine), and again from /proc/<engine>/environ after the boot, where
# a config env key could still have put it there.  With ABORT on, the first in-range VA - and on this
# box a legitimate device address can be in range - ends the decode and prints a line that would be
# mistaken for a caught leak.
if [[ -n ${STRATA_PTR_GUARD_ABORT:-} ]]; then
  die 1 "STRATA_PTR_GUARD_ABORT is set in this shell ('$STRATA_PTR_GUARD_ABORT'). This boot must run with the abort OFF: an abort at a coincidental in-range device VA would look like a caught leak. Run: unset STRATA_PTR_GUARD_ABORT"
fi
say "  STRATA_PTR_GUARD_ABORT is unset in the caller (the child gets env -u for it anyway)"

# P_ELOG is APPEND-ONLY and its path is fixed per key (port_ab_configs.leg_paths): port_ab_boot.sh
# opens the engine log with "a" and nothing here truncates it.  guard_count()/fault_count() read the
# WHOLE file, so a leftover log would let attempt 1's fault stop attempt 2 after its first read, and
# collect_logs() would copy evidence from two boots as one.  Either the file is empty (offset 0) or
# the run refuses; --fresh removes it too, so a retry is one flag away.
if ((FRESH)); then
  if [[ $MODE == run ]]; then
    fresh_clear "$P_ELOG" "$P_CACHE" "$P_SOCK" "$P_SOCK2" \
      || die 1 "--fresh refused to remove a path outside $DIAG"
  else
    say "  --fresh (dry run): a real run would remove the cache dir, this key's sockets and"
    say "                    $P_ELOG (the engine log is append-only; a stale one is refused)"
  fi
fi
if [[ $FRESH == 1 && $MODE == dry ]]; then
  say "  --fresh (dry run): a real run would remove the sockets, cache and engine log first"
else
  if [[ -e $P_SOCK || -L $P_SOCK || -e $P_SOCK2 || -L $P_SOCK2 ]]; then
    die 1 "stale socket $P_SOCK or $P_SOCK2 exists (child mode refuses it); rerun with --fresh"
  fi
  if [[ -d $P_CACHE ]] && [[ -n $(ls -A "$P_CACHE" 2>/dev/null) ]]; then
    die 1 "cache dir not empty: $P_CACHE (a stale checkpoint would make the first read warm); rerun with --fresh"
  fi
  if [[ -s $P_ELOG ]]; then
    die 1 "engine log is not empty: $P_ELOG ($(wc -c < "$P_ELOG") bytes). port_ab_boot.sh appends to it, and the guard/fault counts read the whole file, so a previous attempt's fault would stop this one early and be copied as this boot's evidence. Rerun with --fresh"
  fi
  say "  sockets absent; cache dir empty; engine log empty or absent"
fi

# Box-state gates.  A fixture root (FAULT_VA_SKIP_PREREQ0=1, never the live root) skips them so the
# harness's own logic can be tested while a window is running; a live-root run always takes them.
if [[ $DIAG != "$HERE/out/diag" && ${FAULT_VA_SKIP_PREREQ0:-0} == 1 ]]; then
  say "  box-state gates skipped (fixture root $DIAG)"
else
  if [[ -n $(ss -H -ltn "sport = :$PORT" 2>/dev/null) ]]; then
    die 1 "port $PORT is already bound: stop the serving pair before a diagnostic boot"
  fi
  if pids=$(serving_pids) && [[ -n $pids ]]; then
    printf '%s\n' "$pids" >&2
    die 1 "a stratum engine or helper is already serving: pre-boot state is not clean"
  fi
  say "  port $PORT free; no stratum engine or helper serving"
fi

if [[ $DIAG != "$HERE/out/diag" && ${FAULT_VA_SKIP_PREREQ0:-0} == 1 ]]; then
  # Fixture roots only: the gate inspects the BOX (free RAM, hot cores, serving processes), so a
  # fixture must be able to test the harness's own logic while a window is running.
  say "prerequisite 0 skipped (fixture root $DIAG, FAULT_VA_SKIP_PREREQ0=1)"
else
  say "prerequisite 0 (child mode skips it, so it runs here by hand)"
  show_cmd "$PY" "$PREREQ0" --out "$DIAG" --cache-dir "$DIAG"
  "$PY" "$PREREQ0" --out "$DIAG" --cache-dir "$DIAG" \
    || die 1 "prerequisite 0 refused; the diagnostic boot is not started"
fi

# The child's environment, built once so the dry run and the real boot cannot diverge.
# STRATA_PTR_GUARD is present only with --guard on; the abort is always unset.
boot_env=(env -u STRATA_PTR_GUARD_ABORT -u STRATA_PTR_GUARD \
  -u STRATA_REFILL_BLOCKING -u AMD_SERIALIZE_KERNEL -u AMD_SERIALIZE_COPY \
  -u STRATA_RAM_BUDGET_MIB -u STRATA_POOL_NOHUGEPAGE \
  "LD_LIBRARY_PATH=$ROCM_LIB" HSA_OVERRIDE_GFX_VERSION=9.0.6 HSA_USERPTR_FOR_PAGED_MEM=0 \
  "PORT_AB_PLAN=$PLAN")
[[ $GUARD == on ]] && boot_env+=(STRATA_PTR_GUARD=1)

# ------------------------------------------------------------------------------------ dry run
if [[ $MODE == dry ]]; then
  say "plan ($PLAN):"
  sed 's/^/  /' "$PLAN"
  say "commands --run would execute:"
  printf '+ rm -f -- %q   # engine log is append-only: refuse or clear, never append to\n' "$P_ELOG"
  show_cmd mkdir -p "$P_WORK"
  show_cmd ln -sfn "$PINNED_TREE/serve" "$P_WORK/serve"
  show_cmd "${boot_env[@]}" setsid nohup bash "$BOOT_SH" --pair-child
  printf '  (STRATA_PTR_GUARD_ABORT is unset for the child and refused again from /proc/<engine>/environ)\n'
  printf '  (stdout/stderr -> %q)\n' "$CHILD_LOG"
  printf '+ curl -fsS -m 2 http://127.0.0.1:%s/health   # bounded %ss, 5 s poll\n' "$PORT" "$HEALTH_TIMEOUT"
  show_cmd "$PY" "$AFFINITY" apply --pid "<engine pid>" --cpus "$STAGE_CPUS" \
    --snapshot "$DIAG/run/affinity-<engine>.json"
  printf '+ tr %s %s < /proc/<engine>/environ   # arming proof (guard on only)\n' \
    "'\0'" "'\n'"
  if ((${#SETARG[@]})); then
    printf '+ tr %s %s < /proc/<engine>/cmdline   # --set-arg proof: the pair, exactly once, at the config block tail\n' \
      "'\0'" "'\n'"
  fi
  for ((i = 1; i <= READS; i++)); do
    seed=$(seed_for "$i")
    show_cmd "$PY" "$DRIVER" --arm "$ARM" --leg "cold$i-$STAMP" --kind prefill --ctx "$CORPUS_CTX" \
      --prompt-file "$(corpus_path "$seed")" --max-tokens "$MAXTOK" \
      --out "$DIAG/records" --elog "$P_ELOG" --hlog "$P_HLOG" \
      --url "http://127.0.0.1:$PORT/v1/chat/completions" --engine-pid "<engine pid>"
  done
  printf '+ grep -aF %s %s   # guard output, copied to %s\n' \
    "'strata ptr-guard:'" "$P_ELOG" "$GUARD_LOG"
  printf '+ kill -TERM <server pid> <engine pid> <helper pid>   # pids from /proc by exe/argv; never pgrep/pkill\n'
  say "dry run: every preflight gate passed; nothing was booted"
  exit 0
fi

# ---------------------------------------------------------------------------------------- boot
mkdir -p "$P_CACHE" "$P_WORK"
ln -sfn "$PINNED_TREE/serve" "$P_WORK/serve"
if [[ $(readlink -f "$P_WORK/serve/server.py") != "$(readlink -f "$PINNED_TREE/serve/server.py")" ]]; then
  die 1 "work mirror does not resolve to the pinned server tree: $P_WORK/serve/server.py"
fi
say "work mirror: $P_WORK/serve -> $PINNED_TREE/serve"

cd "$ROOT" || die 1 "cannot cd to $ROOT"
BOOTED=1
say "booting the pair through port_ab_boot.sh --pair-child"
show_cmd "${boot_env[@]}" setsid nohup bash "$BOOT_SH" --pair-child
"${boot_env[@]}" setsid nohup bash "$BOOT_SH" --pair-child >>"$CHILD_LOG" 2>&1 </dev/null &
child_pid=$!
say "  boot child pid $child_pid (log $CHILD_LOG)"

say "waiting for http://127.0.0.1:$PORT/health (bounded $HEALTH_TIMEOUT s; early-failure watch on)"
if ! wait_health "$child_pid" "$CHILD_LOG" "$HEALTH_TIMEOUT"; then
  tail -20 "$CHILD_LOG" >&2 2>/dev/null || true
  tail -20 "$P_ELOG" >&2 2>/dev/null || true
  die 1 "the engine did not answer /health (${EARLY_WHY:-no answer within ${HEALTH_TIMEOUT}s})"
fi

EP=''
for _ in $(seq 1 60); do
  EP=$(pids_by_exe "$(readlink -f "$P_ENGINE")" | head -1)
  [[ -n $EP ]] && break
  sleep 1
done
[[ -n $EP ]] || die 1 "could not find the engine process by exe $P_ENGINE"
engine_pids=$(pids_by_exe "$(readlink -f "$P_ENGINE")")
if [[ $(printf '%s\n' "$engine_pids" | grep -c .) -gt 1 ]]; then
  printf '%s\n' "$engine_pids" >&2
  die 1 "more than one process runs $P_ENGINE; refusing to guess which is the engine"
fi
say "  engine pid $EP"

say "applying stage pinning $STAGE_CPUS (child mode does not pin)"
snap=$DIAG/run/affinity-$EP-$STAMP.json
stage_ok=0
for _ in $(seq 1 30); do
  rm -f -- "$snap"
  if "$PY" "$AFFINITY" apply --pid "$EP" --cpus "$STAGE_CPUS" --snapshot "$snap" \
      >>"$AFFINITY_LOG" 2>&1; then
    stage_ok=1
    break
  fi
  sleep 5
done
if ((stage_ok)); then
  say "  stage pinning applied (snapshot $snap)"
else
  say "  WARNING: stage pinning NOT applied after 30 attempts; the stage threads are still on"
  say "           CPU 0. Fault evidence is unaffected, but treat any timing from this boot as"
  say "           off-rig. See $AFFINITY_LOG"
fi

# ------------------------------------------------- prove the guard / requested env arrived
environ=$(tr '\000' '\n' < "/proc/$EP/environ" 2>/dev/null || true)
if [[ $GUARD == on ]]; then
  guard_line=$(printf '%s\n' "$environ" | grep '^STRATA_PTR_GUARD=' | head -1 || true)
  guard_value=$(printf '%s' "$guard_line" | sed 's/^STRATA_PTR_GUARD=//')
  if [[ -z $guard_line ]]; then
    say "ABORT: STRATA_PTR_GUARD is ABSENT from /proc/$EP/environ"
    say "       an unguarded run would look like a clean result; no read was fired"
    collect_logs
    STOPPED=1
    stop_all || true
    exit 4
  fi
  case $guard_value in
    ''|0)
      say "ABORT: STRATA_PTR_GUARD is present but '$guard_value' (guard off); no read was fired"
      collect_logs
      STOPPED=1
      stop_all || true
      exit 4
      ;;
  esac
  say "  guard arrived: STRATA_PTR_GUARD=$guard_value (read from /proc/$EP/environ)"
else
  say "  guard OFF (--guard off): arming proof skipped; kernel fault lines are the only stop"
  if printf '%s\n' "$environ" | grep -q '^STRATA_PTR_GUARD='; then
    say "ABORT: STRATA_PTR_GUARD reached the engine although --guard off was requested;"
    say "       a guarded run would add ~100k lines per read and change the timing. No read was fired."
    collect_logs
    STOPPED=1
    stop_all || true
    exit 1
  fi
fi
# ABORT must be OFF: with it on, the guard ends the process at the first in-range VA, and on this box
# a legitimate device address can be in range - the abort line would then read as a caught leak.
abort_line=$(printf '%s\n' "$environ" | grep '^STRATA_PTR_GUARD_ABORT=' | head -1 || true)
if [[ -n $abort_line ]]; then
  say "ABORT: '$abort_line' reached the engine, but this boot must run with the abort OFF."
  say "       With it on, a coincidental in-range device VA ends the decode and its 'strata"
  say "       ptr-guard: aborting' line would be scored as a caught leak. No read was fired."
  collect_logs
  STOPPED=1
  stop_all || true
  exit 1
fi
say "  STRATA_PTR_GUARD_ABORT is not in the engine environment (abort off, as required)"

# The --set-arg proof: the pair must be in the engine's OWN argv, not only in trial_note.  Skipped
# when this boot used no --set-arg, so existing boots behave exactly as before.
argv_rc=0
prove_engine_argv || argv_rc=$?
if ((argv_rc != 0)); then
  say "       the --set-arg override is not proven in the engine argv; no read was fired"
  collect_logs
  STOPPED=1
  stop_all || true
  exit 1
fi

# Every knob is now decided: sanctioned ones (--set-env or the config) must be present, the rest
# must be absent.  A requested-but-absent knob is not a boot failure (exit 1): the boot worked and
# the question was not asked, so it exits 5.
knob_rc=0
check_engine_knobs || knob_rc=$?
if [ "$knob_rc" != 0 ]; then
  collect_logs
  STOPPED=1
  stop_all || true
  exit "$knob_rc"
fi

# Self-describing: name every diagnostic variable the engine actually holds, then say plainly which
# requested ones are missing (the guard/refill cases above abort; the others are reported).
describe_env

if printf '%s\n' "$environ" | grep -q '^HSA_USERPTR_FOR_PAGED_MEM=0$'; then
  say "  HSA_USERPTR_FOR_PAGED_MEM=0 present (the production memory path)"
else
  say "  WARNING: HSA_USERPTR_FOR_PAGED_MEM=0 is MISSING from the engine environment"
  say "           this is not the production memory path; a fault here is not comparable"
fi
say "firing $READS cold 323,200-byte read(s) on the guard build (diagnostic)"
fire_reads "$PY" "$DRIVER"

# ---------------------------------------------------------- collect the guard, then stop
collect_logs
STOPPED=1
stop_rc=0
stop_all || stop_rc=1
# a fault line can be flushed by the TERM itself: re-copy once the pids are quiet so the
# kept log is the whole boot, not the boot up to the moment of the copy.
collect_logs

total_guard=$(grep -a -c -F 'strata ptr-guard:' "$GUARD_LOG" 2>/dev/null)
total_fault=$(grep -a -c -E 'Memory access fault|Page not present or supervisor privilege|GPU reset' \
  "$GUARD_LOG" 2>/dev/null)


finish_run
