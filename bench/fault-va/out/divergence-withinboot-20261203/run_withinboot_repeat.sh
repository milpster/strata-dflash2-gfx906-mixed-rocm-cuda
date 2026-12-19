#!/usr/bin/env bash
# run_withinboot_repeat.sh [--dry-run] [--arm-config PATH] [--key NAME] [--sends N] [--aux-dumps on|off|auto]
#                           [--pin DIR] [--want-sha SHA]
#
# THE DIVERGENCE LANE'S WITHIN-BOOT REPEAT - ONE pinned boot, EIGHT identical sends, greedy temp 0.
# The unit of the open defect is the REQUEST, not the boot: records/TESTPREFAULT holds one boot,
# four identical sends and three different warm replies (oracle review sections 3, 8, 9). This
# window repeats exactly that on the pinned binary all 14 castagna legs measured, and prints the
# per-chunk prefill counters, the first-window logits and the spec trace that localise the flip.
#
# EIGHT sends, not four: the measured per-request flip rate at temp 0 is 1/8-2/8
# (bench/fault-va/out/greedy-divergence-20261129), so three warm sends detect a 1/4 rate with
# ~58% probability and seven detect it with ~87%. Warm sends cost 14-27 s each; the boot and the
# single cold send dominate the window, so four driver calls add ~2 min to ~12.
#
# Basis: bench/fault-va/out/castagna-ab-window-2026-12-03/oracle-review-arms-divergence-map-2026-12-03.md
# sections 4 (the divergence is measured in prefill), 8 (candidate order) and 9 (the experiment).
# The arm config is that window's A1.json, which already carries STRATA_PREFILL_TIMING=1 (the
# primary detector) and STRATA_DECODE_TIMING=1. This runner changes ONLY .log, the
# --conversation-cache-dir arg, .exe, and adds two env keys:
#   STRATA_SPEC_TRACE         per-round committed token ids
#   STRATA_DUMP_FIRST_LOGITS  the first window's logits
# so "does the first decode step already differ" is answered without a text diff.
#
# usage: bash run_withinboot_repeat.sh [--dry-run] [--arm-config PATH] [--key NAME]
#        [--sends N] [--aux-dumps on|off|auto]
#   --dry-run  print the full command sequence (trace clear, config rewrite, boot, identity reads,
#              the driver calls, the analysis, the stop) and exit; nothing is created, cleared,
#              started or stopped. The read-only probes DO run: the :8009 quiet check, the pin
#              sha256, the strings check, the env-leak check and the config/prompt digests - a dry
#              run that could not pass them is not a rehearsal.
#   --arm-config PATH  boot another arm config instead of the default A1.json; WITH NO FLAG THIS
#              SCRIPT BEHAVES EXACTLY AS BEFORE (the default path is byte-identical). When given:
#              the config path and its sha256 are printed with the pin shas; every env key whose
#              value differs from A1.json's must exist in the pinned binary (strings, same pattern
#              as the SPEC_TRACE check) and an absent one ABORTS before any boot, because a config
#              key the engine never reads is an inert flip and a wasted window; and one armconfig
#              row (path + sha) is written to window-progress.tsv before the trace clear.
#   --key NAME  name this boot's artifacts instead of the default DIV-A1; WITH NO FLAG NOTHING
#              CHANGES (byte-identical paths and output). When given, every derived path follows
#              the name: the conversation cache (/home/.../strata-window-caches/NAME, so the boot's
#              send 1 is a true cold prefill and never resumes another boot's parked cache), the
#              logits dump, the spec trace, the first-logits base, the engine log, the boot config
#              (configs/NAME.json) and the records dir (records/NAME/run1..4). This is what makes
#              the two-boot window (boot 1 DIV-A1, boot 2 with --arm-config) safe: neither boot
#              clears or overwrites the other's records, traces or dumps.
#   --sends N  how many DRIVER CALLS the send loop makes; N=4 is the default (the eight-send
#              window) and with no flag the printed call list and the run are byte-identical to
#              before. One call sends two identical bodies (ab9_driver.py:352,:364), so N=1 is the
#              shortest boot the driver can do (the 1-send rehearsal: two bodies). Allowed 1-8.
#   --aux-dumps on|off|auto  whether the four runner-injected aux env keys (STRATA_LOGITS_DUMP,
#              STRATA_SPEC_TRACE, STRATA_DUMP_FIRST_LOGITS, STRATA_ROUTE_STATS=1) are injected.
#              auto (the default) turns them OFF when the arm config already carries
#              STRATA_DBG_FEAT (the ids-dump window reads none of them: ~5 GB per window saved)
#              and ON otherwise, so every existing arm keeps all four. on/off force either way.
#   --pin DIR  re-point the pin this boot uses; --want-sha SHA is its expected engine sha256.
#              BOTH must be given together (one alone is refused: a pin without its sha is a half
#              identity). They override the PIN/WANT_SHA constants, which stay the old pin, so
#              the default invocation is byte-identical. Every pin-checked step follows them: the
#              pre-boot engine sha, the pair-rule helper check, the strings checks, the boot
#              config's .exe, the diag_boot positional args, and the post-boot /proc/<pid>/exe
#              re-identity. Relative DIR is resolved against the repo root (this script cds there).
#   --want-helper-sha SHA  the expected sha256 of the pin's rpcw-cuda/strata-expert-helper, and
#              the one pin check the runner otherwise only PRINTS. Optional, and only with
#              --pin/--want-sha (a helper sha without its pin is a half identity, refused). When
#              it is absent the helper's build is NOT verified by this script: only the pair rule
#              runs (the file exists and is executable) and the observed helper sha is printed
#              next to the engine sha so a report can check it by hand. Pins built to the s2
#              layout also ship a SHA256SUMS listing rpcw-cuda/strata-expert-helper for that hand
#              check, but the runner NEVER reads it, and pins built to the older layout list
#              other names (castagna-ab-pin-20261203-fix1 lists path-prefixed strata-engine and
#              strata-expert-helper-patient, no rpcw-cuda/ entry), so the fallback is a MANUAL
#              comparison, not a verification. With it given, a stale helper copy in an override
#              pin is refused before any side effect instead of passing the pair rule silently.
#
# THE QUIET CHECK: this script refuses unless :8009 answers health code 000 (nothing listening).
# The PARENT stops prod before invoking it; this script never stops or starts anything except
# through diag_boot.sh and diag_stop.sh, each in its own invocation (the serving-lane rules).
#
# THE EIGHT SENDS: ab9_driver.py:352 sets runs = 2 for kind=tg and :364 loops post() over them, so
# one driver call sends exactly two identical bodies. Four calls therefore send eight:
#   run1 = send 1 (cold, full prefill) + send 2 (warm)
#   run2 = send 3 + send 4    run3 = send 5 + send 6    run4 = send 7 + send 8
# The arms are DIV1..DIV4 only so the persisted texts name cleanly; the request body is identical.
# --sends N runs N calls instead (N=4 is the default; the rehearsal uses 1, i.e. two bodies, the
# minimum the driver can send), and --aux-dumps off drops the four aux env keys this boot does not
# read. Neither flag changes anything when absent.
#
# THE TRACE ARTIFACTS ARE CLEARED BEFORE THE BOOT: the engine opens STRATA_SPEC_TRACE with
# fopen(tf, "a") (generate.cpp:21500), so a re-run of the same KEY would append a second boot's
# rounds to the first boot's file and nothing would say so. The logits dumps are <path>.<n>,
# overwritten from n=0 per process, and are removed for the same reason (a stale .N from a longer
# previous boot would be mapped to a send it does not belong to). With the aux dumps off none of
# these files is written, so the clear is skipped and the progress row says so.
#
# set -uo pipefail and NOT -e: a failed driver call skips the remaining sends but the analysis
# still runs on whatever records exist, and the stop always runs.
set -uo pipefail

ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1

W=bench/fault-va/out/divergence-withinboot-20261203
ABS_W=/mnt/srcds/Strata/$W
# THE PIN: the engine + helper pair this boot runs, and the engine sha every identity check
# asserts. PIN_DEFAULT/WANT_SHA_DEFAULT are the constants every existing window used, and they
# stay the defaults so a no-flag invocation is byte-identical. --pin/--want-sha re-point them
# together (the S2 rebuild gets a new pin dir and a new engine sha; the pair rule still holds).
PIN_DEFAULT=/mnt/srcds/Strata/run/castagna-ab-pin-20261203-fix1
WANT_SHA_DEFAULT=28c318602f3461a583a5aeaa1acbd01aa78d230742720743ff0dc842ef079db4
PIN=$PIN_DEFAULT
WANT_SHA=$WANT_SHA_DEFAULT
PIN_GIVEN=0
WANT_SHA_GIVEN=0
# THE HELPER SHA is the one pin identity the runner only PRINTS (the pair rule proves the helper
# EXISTS and is executable, not that it is the right build). It is optional: absent, nothing about
# the helper's build is checked and the observed sha is printed for a report to compare by hand.
# A SHA256SUMS in the pin dir is a MANUAL aid only - this script never reads it, and the layout
# differs between pins (the s2 pin lists rpcw-cuda/strata-expert-helper; the old default pin lists
# path-prefixed strata-engine and strata-expert-helper-patient). Given, it is asserted before any
# side effect, so a stale helper copy in an override pin is refused rather than passing the pair
# rule silently.
WANT_HELPER_SHA=
WANT_HELPER_SHA_GIVEN=0
EXE=$PIN/rpcw-hip/strata
# the arm config: A1.json unless --arm-config says otherwise. ARM_CONFIG_DEFAULT is the diff
# basis for the override check, so it is a constant even when the override is used.
ARM_CONFIG_DEFAULT=bench/fault-va/out/castagna-ab-window-2026-12-03/configs/A1.json
ARM_CONFIG=$ARM_CONFIG_DEFAULT
ARM_CONFIG_GIVEN=0
ARM_CONFIG_SHA=
ARM_DIFFER_KEYS=()   # env keys the override changes against A1.json (all must be in the binary)
DIAG=bench/fault-va/out/diagnostic-2026-11-28
DIAG_BOOT=$DIAG/diag_boot.sh
DIAG_STOP=$DIAG/diag_stop.sh
S=run/trial-spill40-supervisor.json
PORT=8009
PY=$ROOT/.venv/bin/python
DRIVER=bench/ab-v0210/rpcprof/ab9_driver.py
TEMPLATE=bench/ab-v0210/rpcprof/out/port-ab-20261123/request-template.json
PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/tg120k.ctx663838.bin
PROMPT_SHA256=c773f0e412ebdc8b3815b59cf9a4f8601c6c2c6757d717d2c1f2c1a101919b36
CTX=663838
MAXTOK=1024
SHAPE=tg120k
# THE KEY NAMES THE BOOT, and every artifact path derives from it. A two-boot window (boot 1
# instrumented A1, boot 2 the causal arm) MUST NOT share a conversation cache - boot 2's send 1
# has to be a true cold prefill - and must not overwrite boot 1's records, traces, dump or elog.
# --key NAME gives that separation; with no flag the key is DIV-A1 and every path is exactly
# what it was before (the standing byte-identity rule).
KEY_DEFAULT=DIV-A1
KEY=$KEY_DEFAULT
KEY_GIVEN=0
# THE SEND COUNT: driver CALLS, two identical bodies each (ab9_driver.py:352,:364). Four calls =
# the eight-send window and is the default, so with no --sends the loop, the printed call list and
# every artifact name are exactly what they were before. --sends 1 is the rehearsal (two bodies,
# the shortest boot the driver can do).
SENDS_DEFAULT=4
SENDS=$SENDS_DEFAULT
SENDS_GIVEN=0
# THE AUX DUMPS: the four env keys this runner injects on top of the arm config. The ids-dump
# window (STRATA_DBG_FEAT in the config) reads none of them and they cost ~5 GB per window, so
# 'auto' turns them off for that arm only. Every other arm keeps all four (the default path).
AUX_DUMPS=auto
AUX_GIVEN=0
AUX_INJECT=1   # resolved after the flags and the arm config: 1 = inject the four keys
RECORDS=$W/records
BOOTCFG=$W/configs/$KEY.json
ELOG=$ABS_W/logs/$KEY-engine.log
# THE CACHE AND THE BIG DUMPS GO TO /home, NOT /mnt: /mnt is 100% used with ~8 GB free while
# A1 asks a 24 GiB conversation-cache disk park, and the logits dump is ~0.5-0.8 GB per send
# (~5 GB per window). Both would fail or truncate on /mnt and would silently change the tuple.
HOME_WIN=/home/srcds
CACHE_BASE=$HOME_WIN/strata-window-caches
DUMP_BASE=$HOME_WIN/strata-window-dumps
CACHE=$CACHE_BASE/$KEY
LOGITS_DUMP=$DUMP_BASE/$KEY-logits.bin
SPEC_TRACE=$ABS_W/logs/$KEY-spectrace.txt
FIRST_LOGITS=$ABS_W/logs/$KEY-firstlogits.txt
ANALYZER=$W/analyze_withinboot.py
PROGRESS=$W/window-progress.tsv
# the cold-vs-cold baselines already on disk: same arm (A1), same pin, same prompt, same config.
# A1-r1 was clean and A1-r2 dirty in the castagna window, so the pair brackets the defect.
BASE_R1=bench/fault-va/out/castagna-ab-window-2026-12-03/records/A1-r1
BASE_R2=bench/fault-va/out/castagna-ab-window-2026-12-03/records/A1-r2

usage(){
  sed -n '2,93p' "$0" | sed 's/^# \{0,1\}//'
}

say(){ echo "[$(date -Is)] $*"; }
die(){ echo "REFUSING: $*" >&2; exit 2; }

DRY=0
GATE=0
while (($#)); do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --gate) GATE=1; shift ;;
    --arm-config)
      (($# >= 2)) || die "--arm-config needs a path"
      ARM_CONFIG=$2; ARM_CONFIG_GIVEN=1; shift 2 ;;
    --arm-config=*)
      ARM_CONFIG=${1#*=}; ARM_CONFIG_GIVEN=1; shift ;;
    --key)
      (($# >= 2)) || die "--key needs a name"
      KEY=$2; KEY_GIVEN=1; shift 2 ;;
    --key=*)
      KEY=${1#*=}; KEY_GIVEN=1; shift ;;
    --sends)
      (($# >= 2)) || die "--sends needs a number of driver calls"
      SENDS=$2; SENDS_GIVEN=1; shift 2 ;;
    --sends=*)
      SENDS=${1#*=}; SENDS_GIVEN=1; shift ;;
    --aux-dumps)
      (($# >= 2)) || die "--aux-dumps needs on, off or auto"
      AUX_DUMPS=$2; AUX_GIVEN=1; shift 2 ;;
    --aux-dumps=*)
      AUX_DUMPS=${1#*=}; AUX_GIVEN=1; shift ;;
    --pin)
      (($# >= 2)) || die "--pin needs a pin directory"
      PIN=$2; PIN_GIVEN=1; shift 2 ;;
    --pin=*)
      PIN=${1#*=}; PIN_GIVEN=1; shift ;;
    --want-sha)
      (($# >= 2)) || die "--want-sha needs a 64-character sha256"
      WANT_SHA=$2; WANT_SHA_GIVEN=1; shift 2 ;;
    --want-sha=*)
      WANT_SHA=${1#*=}; WANT_SHA_GIVEN=1; shift ;;
    --want-helper-sha)
      (($# >= 2)) || die "--want-helper-sha needs a 64-character sha256"
      WANT_HELPER_SHA=$2; WANT_HELPER_SHA_GIVEN=1; shift 2 ;;
    --want-helper-sha=*)
      WANT_HELPER_SHA=${1#*=}; WANT_HELPER_SHA_GIVEN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument '$1' (this runner knows --dry-run, --arm-config PATH, --key NAME, --sends N, --aux-dumps on|off|auto, --pin DIR, --want-sha SHA, --want-helper-sha SHA and --gate)" ;;
  esac
done

# ---- --gate HONOURS NO OTHER FLAG, so it refuses every one of them by name. It execs a different
#      experiment (six boots, its own pin, config and keys); --sends/--aux-dumps/--key/--arm-config/
#      --pin/--want-sha/--want-helper-sha would all be silently dropped, and a flag this path
#      cannot honour is a caller mistake, never a no-op. Placed before the format checks so the
#      message names the flags rather than complaining about one of their values. With no extra
#      flag this block prints nothing and the handover is exactly what it always was.
if ((GATE)); then
  dropped=()
  ((SENDS_GIVEN)) && dropped+=(--sends)
  ((AUX_GIVEN)) && dropped+=(--aux-dumps)
  ((KEY_GIVEN)) && dropped+=(--key)
  ((ARM_CONFIG_GIVEN)) && dropped+=(--arm-config)
  ((PIN_GIVEN)) && dropped+=(--pin)
  ((WANT_SHA_GIVEN)) && dropped+=(--want-sha)
  ((WANT_HELPER_SHA_GIVEN)) && dropped+=(--want-helper-sha)
  if ((${#dropped[@]})); then
    die "--gate takes no other flags: ${dropped[*]} would be silently dropped (its six legs carry their own pin, config and keys); drop ${dropped[*]}"
  fi
fi

# ---- the new flags are validated before anything is read or printed, so a bad value
#      never reaches a boot. --sends is DRIVER CALLS (two bodies each); 1-8 keeps the arms' names
#      and the artifact layout unchanged (DIV1..DIVn, run1..runn).
if ((SENDS_GIVEN)); then
  [[ $SENDS =~ ^[0-9]+$ ]] || die "--sends needs a whole number of driver calls; got '$SENDS'"
  ((SENDS >= 1 && SENDS <= 8)) || die "--sends must be 1..8 driver calls (two bodies each); got $SENDS"
fi
if ((AUX_GIVEN)); then
  case "$AUX_DUMPS" in
    on|off|auto) ;;
    *) die "--aux-dumps takes on, off or auto; got '$AUX_DUMPS'" ;;
  esac
fi
# ---- --pin/--want-sha: a PIN AND ITS SHA ARE ONE IDENTITY, so they move together. One alone is
#      a half identity (the old sha against a new engine, or a new sha nobody checked) and is
#      refused before any check runs. The sha must be 64 lowercase hex, the same shape diag_boot
#      enforces; a relative DIR is resolved against the repo root, which is the cwd here, so the
#      boot config's .exe and the diag_boot positional are always absolute.
if ((PIN_GIVEN != WANT_SHA_GIVEN)); then
  die "--pin DIR and --want-sha SHA must be given together (a pin without its sha is a half identity)"
fi
# --want-helper-sha names one component OF THAT PIN, so it is a half identity on its own.
if ((WANT_HELPER_SHA_GIVEN)) && ((!PIN_GIVEN)); then
  die "--want-helper-sha needs --pin DIR and --want-sha SHA (a helper sha without its pin is a half identity)"
fi
if ((PIN_GIVEN)); then
  [[ -n $PIN ]] || die "--pin needs a non-empty directory"
  [[ $WANT_SHA =~ ^[0-9a-f]{64}$ ]] || die "--want-sha must be 64 lowercase hex characters; got '$WANT_SHA'"
  case "$PIN" in /*) ;; *) PIN="$ROOT/$PIN" ;; esac
  PIN=${PIN%/}
  EXE=$PIN/rpcw-hip/strata
fi
if ((WANT_HELPER_SHA_GIVEN)); then
  [[ $WANT_HELPER_SHA =~ ^[0-9a-f]{64}$ ]] || die "--want-helper-sha must be 64 lowercase hex characters; got '$WANT_HELPER_SHA'"
fi

# ---- --gate: the oracle's gate-leg window (B0/F1/F2 x 2 legs, SIX boots) -------------------
# It is a different experiment from this runner's (eight identical sends in one boot), so it
# lives in its own script and this flag only hands over. With no --gate nothing below changes,
# so the default invocation is byte-identical; --dry-run is passed through so the six-leg
# rehearsal is one command.
if ((GATE)); then
  # --gate is a different experiment (six boots, its own pin handling), so an explicit --pin/--want-sha
  # here would be silently dropped. That refusal is NOT repeated here: the flagless-gate block above
  # already dies on --pin/--want-sha (and every other droppable flag) before this point is reached,
  # so no unreachable dead branch lives here.
  gate_args=()
  ((DRY)) && gate_args+=(--dry-run)
  # STRATA_GATE_SCRIPT is a TEST SEAM only: the CPU self-test points it at a copy whose quiet
  # check is stubbed, because prod is live on :8009 in the lane the test runs in. Unset, this is
  # exactly "$W/gate_legs.sh" and the behaviour is unchanged.
  exec bash "${STRATA_GATE_SCRIPT:-$W/gate_legs.sh}" "${gate_args[@]}"
fi

# ---- the keyed paths. With --key every artifact of this boot moves under the name; with no
#      flag the assignments above stand unchanged, so the default invocation is byte-identical.
if ((KEY_GIVEN)); then
  [[ -n $KEY ]] || die "--key needs a non-empty name"
  [[ $KEY != */* ]] || die "--key '$KEY' must not contain '/' (it names files, not paths)"
  RECORDS=$W/records/$KEY
  BOOTCFG=$W/configs/$KEY.json
  ELOG=$ABS_W/logs/$KEY-engine.log
  CACHE=$CACHE_BASE/$KEY
  LOGITS_DUMP=$DUMP_BASE/$KEY-logits.bin
  SPEC_TRACE=$ABS_W/logs/$KEY-spectrace.txt
  FIRST_LOGITS=$ABS_W/logs/$KEY-firstlogits.txt
fi

# ---- static pre-flight. Nothing is created, cleared or started by this section.
for f in "$ARM_CONFIG" "$DIAG_BOOT" "$DIAG_STOP" "$DRIVER" "$TEMPLATE" "$PROMPT" "$ANALYZER"; do
  [[ -f $f ]] || die "missing $f"
done
for d in "$BASE_R1" "$BASE_R2"; do
  [[ -d $d ]] || die "missing baseline record dir $d (the cold-vs-cold comparator)"
done
[[ -x $PY ]] || die "missing python $PY"
[[ $PORT == 8009 ]] || die "the engine serves on :8009 only; got PORT=$PORT"
# ---- THE KEY/ARM-CONFIG COLLISION GUARD: a --key equal to an arm config's basename makes
#      BOOTCFG=configs/<KEY>.json the SAME FILE as the arm config, and section 5's jq redirect then
#      truncates it to 0 bytes before jq reads it. -ef compares the files themselves (symlinks and
#      relative/absolute spellings alike); it is false when BOOTCFG does not exist yet (the normal
#      case), so the default path is untouched. Pre-flight, so before the write it protects.
#      Incidents: RACEIDS1 2026-12-04 21:06 (5502 -> 0 bytes); RACEIDS2 2026-12-05 00:35:16 (same refusal).
[[ $ARM_CONFIG -ef $BOOTCFG ]] && die "--key collides with the arm config: the arm config $ARM_CONFIG and the boot config $BOOTCFG are the same file (the key equals the arm config's basename), so the jq rewrite would truncate it to 0 bytes before reading it. Choose a --key that is not an arm config's basename."

want_template_sha=$(sha256sum "$TEMPLATE" | cut -d' ' -f1)
want_prompt_sha=$(sha256sum "$PROMPT" | cut -d' ' -f1)
[[ $want_prompt_sha == "$PROMPT_SHA256" ]] || die "prompt file digest $want_prompt_sha != $PROMPT_SHA256 ($PROMPT)"
say "template sha256 $want_template_sha (temperature $(jq -r '.temperature' "$TEMPLATE"))"
say "greedy from the request TEMPLATE (temperature $(jq -r '.temperature' "$TEMPLATE")); the config's .sampling.temperature is $(jq -r '.sampling.temperature' "$ARM_CONFIG") and is not what a request carries"
say "prompt   $PROMPT ctx=$CTX sha256=$want_prompt_sha"

# ---- 1. the quiet check: the parent has stopped prod, so nothing may answer on :8009.
# curl prints 000 (and exits non-zero) when the connection is refused; any other code means a
# server is live and the boot would collide with it.
qcode=$(curl -s -o /dev/null -m 3 -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
[[ $qcode == 000 ]] || die ":$PORT answers health code $qcode, not 000: a server is live. The parent stops prod BEFORE invoking this script; this runner boots and stops nothing outside diag_boot/diag_stop."
say "quiet check: :$PORT health code 000 (nothing listening)"

# ---- 2. pin identity: the engine sha all 14 castagna legs measured, and the pin's helper.
# diag_boot's PAIR RULE refuses a pin without rpcw-cuda/strata-expert-helper (the launcher would
# silently run the LIVE PROD helper); this check names the same condition before any side effect.
[[ -f $PIN/rpcw-hip/strata ]] || die "missing pinned engine $PIN/rpcw-hip/strata"
got_pin=$(sha256sum "$PIN/rpcw-hip/strata" | cut -d' ' -f1)
[[ $got_pin == "$WANT_SHA" ]] || die "pin engine sha256 $got_pin != $WANT_SHA"
[[ -x $PIN/rpcw-cuda/strata-expert-helper ]] \
  || die "pin $PIN ships no executable rpcw-cuda/strata-expert-helper (diag_boot's pair rule; the launcher would run the LIVE PROD helper)"
helper_sha=$(sha256sum "$PIN/rpcw-cuda/strata-expert-helper" | cut -d' ' -f1)
say "pin engine $PIN/rpcw-hip/strata sha256=$got_pin MATCHES"
say "pin helper sha256=$helper_sha"
# THE HELPER SHA ASSERT: the pair rule above proves the helper EXISTS and is executable, not that
# it is the build the pin intends. --want-helper-sha closes that here, before any side effect. With
# no flag this block prints NOTHING (the two lines above are the old output, unchanged) and the
# helper's build is left to the printed sha (a report checks it by hand against the pin's
# SHA256SUMS, which this script never reads).
if ((WANT_HELPER_SHA_GIVEN)); then
  [[ $helper_sha == "$WANT_HELPER_SHA" ]] \
    || die "pin helper sha256 $helper_sha != --want-helper-sha $WANT_HELPER_SHA ($PIN/rpcw-cuda/strata-expert-helper is not the helper this pin intends)"
  say "pin helper sha256=$helper_sha MATCHES --want-helper-sha"
fi
# preconditions A1/A4: /mnt is full, so the 24 GiB conversation-cache park and the ~5 GB dump go to
# /home. Printed before anything is created so the operator sees both paths and the free space.
say "cache dir  $CACHE   (/home, not /mnt: /mnt had ~8 GB free and A1 asks a 24 GiB disk park)"
# the dump path is named only when the four aux keys are injected; with them off (the ids arm)
# the only big artifact is the config's own STRATA_DBG_FEAT file.
if ((AUX_INJECT)); then
  say "logits dump $LOGITS_DUMP   (expect ~0.5-0.8 GB per send, ~5 GB per window)"
else
  say "logits dump: none (aux dumps off); the ids dump is the config's STRATA_DBG_FEAT=$(jq -r '.env.STRATA_DBG_FEAT // "unset"' "$ARM_CONFIG")"
fi
say "free space: /home $(df -h --output=avail /home 2>/dev/null | tail -1 | tr -d ' ') available; /mnt $(df -h --output=avail /mnt 2>/dev/null | tail -1 | tr -d ' ') available"

# ---- 2b. the arm-config override (only with --arm-config; the default path prints nothing new).
#         Its sha goes next to the pin shas, and every env key whose value differs from A1.json's
#         must be a name the pinned binary reads. A key that only exists in the config is an
#         inert flip: the boot costs 5-6 min and the window would answer nothing, so this
#         ABORTS here, before the trace clear and before any process is started.
if ((ARM_CONFIG_GIVEN)); then
  [[ -f $ARM_CONFIG ]] || die "missing arm config $ARM_CONFIG"
  [[ -f $ARM_CONFIG_DEFAULT ]] || die "missing default arm config $ARM_CONFIG_DEFAULT (it is the diff basis for the override)"
  ARM_CONFIG_SHA=$(sha256sum "$ARM_CONFIG" | cut -d' ' -f1)
  default_sha=$(sha256sum "$ARM_CONFIG_DEFAULT" | cut -d' ' -f1)
  while IFS= read -r k; do
    [[ -n $k ]] || continue
    dv=$(jq -r --arg k "$k" '.env[$k] // empty' "$ARM_CONFIG_DEFAULT")
    cv=$(jq -r --arg k "$k" '.env[$k] // empty' "$ARM_CONFIG")
    [[ $cv == "$dv" ]] || ARM_DIFFER_KEYS+=("$k")
  done < <(jq -r '.env // {} | keys[]' "$ARM_CONFIG")
  say "arm config $ARM_CONFIG sha256=$ARM_CONFIG_SHA (default A1.json sha256=$default_sha; ${#ARM_DIFFER_KEYS[@]} env key(s) differ)"
  if ((${#ARM_DIFFER_KEYS[@]})); then
    diff_args=()
    for k in "${ARM_DIFFER_KEYS[@]}"; do diff_args+=(-e "$k"); done
    diff_present=$(strings "$PIN/rpcw-hip/strata" | grep -xF "${diff_args[@]}" || true)
    dead=()
    for k in "${ARM_DIFFER_KEYS[@]}"; do
      if grep -qxF "$k" <<<"$diff_present"; then
        say "strings: $k PRESENT in the pinned engine (differs from A1.json)"
      else
        dead+=("$k")
      fi
    done
    if ((${#dead[@]})); then
      say "ABORT: arm config $ARM_CONFIG names env key(s) the pinned engine does not read: ${dead[*]}"
      say "ABORT: absent from strings $PIN/rpcw-hip/strata - the flip would be inert and the boot wasted."
      die "arm config $ARM_CONFIG has dead env key(s): ${dead[*]} (absent from the pinned binary; a config-only key changes nothing)"
    fi
  else
    say "arm config differs from A1.json in no env key; the strings check has nothing to add"
  fi
fi
# the boot-config proof asserts the config's OWN PREFILL_TIMING survives the rewrite, whatever
# it is: the override may legitimately carry a different value, but the rewrite must not move it.
# With no flag this is the constant 1, i.e. exactly the old proof.
if ((ARM_CONFIG_GIVEN)); then
  want_prefill=$(jq -r '.env.STRATA_PREFILL_TIMING // empty' "$ARM_CONFIG")
else
  want_prefill=1
fi

# ---- 2c. the aux-dump decision. The runner injects four env keys on top of the arm config:
# STRATA_LOGITS_DUMP, STRATA_SPEC_TRACE, STRATA_DUMP_FIRST_LOGITS and STRATA_ROUTE_STATS=1. The
# ids-dump window reads NONE of them (its evidence is STRATA_DBG_FEAT, which the arm config
# carries) and they cost ~5 GB per window, so 'auto' turns them off exactly for an arm config
# that already names STRATA_DBG_FEAT. Every other arm - A1.json, DC-DC1, all the rest - keeps all
# four, which is the unchanged default path.
if [[ $AUX_DUMPS == auto ]]; then
  if jq -e '.env | has("STRATA_DBG_FEAT")' "$ARM_CONFIG" >/dev/null 2>&1; then
    AUX_INJECT=0
  else
    AUX_INJECT=1
  fi
elif [[ $AUX_DUMPS == off ]]; then
  AUX_INJECT=0
else
  AUX_INJECT=1
fi
# With no flag on an ordinary arm the decision is ON and NOTHING is printed: that path is
# byte-identical to before. The narration exists only where the behaviour differs.
if ((AUX_INJECT)); then
  if ((AUX_GIVEN)); then
    say "aux dumps: ON (--aux-dumps $AUX_DUMPS) - the four runner keys are injected (LOGITS_DUMP, SPEC_TRACE, DUMP_FIRST_LOGITS, ROUTE_STATS=1)"
    if jq -e '.env | has("STRATA_DBG_FEAT")' "$ARM_CONFIG" >/dev/null 2>&1; then
      say "WARNING: --aux-dumps on with an ids-dump arm (STRATA_DBG_FEAT set): the four aux keys are injected (~5 GB) and this window reads none of them"
    fi
  fi
else
  say "aux dumps: OFF (--aux-dumps $AUX_DUMPS$(jq -e '.env | has("STRATA_DBG_FEAT")' "$ARM_CONFIG" >/dev/null 2>&1 && printf ', the arm config carries STRATA_DBG_FEAT')) - none of the four runner keys is injected; the ids dump comes from the config"
fi

# ---- 3. the two env names must exist in the binary; the oracle read them from strings.
# Absent = WARN, not refuse: the counter detector (PREFILL_TIMING) does not depend on them.
# Skipped entirely when the aux keys are not injected (the ids arm): checking names this boot
# never sets would only print four irrelevant warnings.
if ((AUX_INJECT)); then
  present=$(strings "$PIN/rpcw-hip/strata" | grep -xF -e STRATA_SPEC_TRACE -e STRATA_DUMP_FIRST_LOGITS \
    -e STRATA_LOGITS_DUMP -e STRATA_ROUTE_STATS || true)
  for sym in STRATA_SPEC_TRACE STRATA_DUMP_FIRST_LOGITS STRATA_LOGITS_DUMP STRATA_ROUTE_STATS; do
    if grep -qxF "$sym" <<<"$present"; then
      say "strings: $sym PRESENT in the pinned engine"
    else
      say "WARNING: strings: $sym ABSENT from the pinned engine (its file will be empty/absent; the counter detector is unaffected)"
    fi
  done
else
  say "strings: aux keys not injected, so their presence is not checked; the arm config's own keys were checked in 2b"
fi

# ---- 4. env leak: child_env (serve/server.py) copies os.environ and then applies the config's
# .env, so any STRATA_* variable this shell exports and the config does not name reaches the
# engine. The launcher unsets only STRATA_DF_*/DFLASH_*/DUMP_*/WINDOW_*/PREFILL_HELPER. Warn; do
# not refuse (a caller may know what it is doing), but never let it pass silently.
leaks=()
while IFS= read -r k; do
  [[ -n $k ]] || continue
  jq -e --arg k "$k" '.env | has($k)' "$ARM_CONFIG" >/dev/null 2>&1 || leaks+=("$k")
done < <(compgen -e | grep -E '^STRATA_' || true)
if ((${#leaks[@]})); then
  say "WARNING: env leak - these STRATA_* vars are in this shell but NOT in the config, so they reach the engine: ${leaks[*]}"
  say "WARNING: unset them before the boot unless they are intended (config-named keys are safe: cfg env is applied last)"
else
  say "env leak check: no STRATA_* variable in this shell is absent from the config"
fi

# the key names every artifact of this boot. With --key they are separate from a default DIV-A1
# run's: its own conversation cache (so send 1 is a true cold prefill), dump, traces, elog, boot
# config and records dir. With no flag this says nothing and every path is unchanged.
if ((KEY_GIVEN)); then
  say "window key $KEY (default $KEY_DEFAULT): own cache $CACHE, dump $LOGITS_DUMP, traces, elog, boot config $BOOTCFG, records $RECORDS; a $KEY_DEFAULT run's artifacts are untouched"
fi

# ---- the dry run: print the whole sequence, then exit before the first side effect.
if ((DRY)); then
  if ((SENDS == SENDS_DEFAULT)); then
    say "DRY RUN: one boot $KEY, EIGHT identical sends (DIV1..DIV4), pin=$PIN sha=$WANT_SHA"
  else
    say "DRY RUN: one boot $KEY, $((SENDS * 2)) sends (DIV1..DIV$SENDS; --sends $SENDS driver calls of two bodies), pin=$PIN sha=$WANT_SHA"
  fi
  if ((ARM_CONFIG_GIVEN)); then
    printf 'DRY # arm config override: %s sha256=%s | basis %s; differ keys present in the binary: %s\n' \
      "$ARM_CONFIG" "$ARM_CONFIG_SHA" "$ARM_CONFIG_DEFAULT" "${ARM_DIFFER_KEYS[*]:-none}"
    printf 'DRY step armconfig 0 "path=%s sha256=%s"   # window-progress.tsv: first row of the boot\n' \
      "$ARM_CONFIG" "$ARM_CONFIG_SHA"
  fi
  if ((AUX_INJECT)); then
    printf "DRY jq --arg log %q --arg cache %q --arg exe %q --arg spectrace %q --arg firstlogits %q --arg logitsdump %q '%s' %q > %q\n" \
      "$ELOG" "$CACHE" "$PIN/rpcw-hip/strata" "$SPEC_TRACE" "$FIRST_LOGITS" "$LOGITS_DUMP" \
      '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe | .env.STRATA_SPEC_TRACE=$spectrace | .env.STRATA_DUMP_FIRST_LOGITS=$firstlogits | .env.STRATA_LOGITS_DUMP=$logitsdump | .env.STRATA_ROUTE_STATS="1"' \
      "$ARM_CONFIG" "$BOOTCFG"
  else
    printf "DRY jq --arg log %q --arg cache %q --arg exe %q '%s' %q > %q   # aux dumps OFF: none of the four runner keys is injected\n" \
      "$ELOG" "$CACHE" "$PIN/rpcw-hip/strata" \
      '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe' \
      "$ARM_CONFIG" "$BOOTCFG"
  fi
  printf 'DRY mkdir -p %q %q %q %q   # /home: the 24 GiB cache park and the ~5 GB dump cannot live on /mnt\n' \
    "$ABS_W/configs" "$ABS_W/logs" "$ABS_W/records" "$CACHE"
  if ((KEY_GIVEN)); then
    printf 'DRY mkdir -p %q   # this boot own records dir; a %s run keeps %q/run1..4\n' \
      "$RECORDS" "$KEY_DEFAULT" "$W/records"
  fi
  if ((AUX_INJECT)); then
    printf 'DRY mkdir -p %q %q\n' "$CACHE_BASE" "$DUMP_BASE"
    printf 'DRY rm -f %q %q %q   # the trace is O_APPEND and the dump is opened wb once per process; stale files would mix boots\n' \
      "$SPEC_TRACE" "$FIRST_LOGITS.*" "$LOGITS_DUMP"
  fi
  printf 'DRY DIAG_W=%s bash %s --dry-run %q %q %q %q\n' "$W" "$DIAG_BOOT" "$KEY" "$BOOTCFG" "$PIN" "$WANT_SHA"
  printf 'DRY DIAG_W=%s bash %s %q %q %q %q\n' "$W" "$DIAG_BOOT" "$KEY" "$BOOTCFG" "$PIN" "$WANT_SHA"
  printf 'DRY EPID=$(jq -r ".engine_pid // empty" %s); HLOG=$(jq -r ".helper_log // empty" %s)\n' "$S" "$S"
  printf 'DRY test "$(sha256sum /proc/$EPID/exe | cut -d" " -f1)" = %q   # abort via diag_stop on mismatch\n' "$WANT_SHA"
  for ((c = 1; c <= SENDS; c++)); do
    printf 'DRY %q %q --arm %q --leg %q --kind tg --ctx %q --max-tokens %q --prompt-file %q --prompt-sha256 %q --out %q --texts-dir %q --elog %q --hlog "$HLOG" --engine-pid "$EPID" --request-template %q --request-template-sha256 %q | tee %q\n' \
      "$PY" "$DRIVER" "DIV$c" "$SHAPE" "$CTX" "$MAXTOK" "$PROMPT" "$PROMPT_SHA256" \
      "$RECORDS/run$c" "$RECORDS/run$c" "$ELOG" "$TEMPLATE" "$want_template_sha" "$ABS_W/logs/$KEY-run$c-driver.log"
  done
  # the --run list, one pair per driver call, built as text so the printed line reads exactly as
  # the old hardcoded one when SENDS is the default 4
  run_str=
  for ((c = 1; c <= SENDS; c++)); do run_str+=" --run $(printf '%q' "$RECORDS/run$c")"; done
  if ((AUX_INJECT)); then
    printf 'DRY %q %q --elog %q%s --spec-trace %q --first-logits %q --logits-dump %q --baseline-run %q --baseline-run %q | tee %q\n' \
      "$PY" "$ANALYZER" "$ELOG" "$run_str" \
      "$SPEC_TRACE" "$FIRST_LOGITS" "$LOGITS_DUMP" "$BASE_R1" "$BASE_R2" "$ABS_W/logs/$KEY-analysis.txt"
    printf 'DRY du -sh %q %q   # the dump cost, reported after the analysis; nothing is deleted\n' "$DUMP_BASE" "$LOGITS_DUMP"
  else
    printf 'DRY %q %q --elog %q%s --aux-off --baseline-run %q --baseline-run %q | tee %q   # aux dumps OFF: no spec-trace, first-logits or logits-dump flags, and --aux-off makes the analysis SKIP those sections (never read a stale file)\n' \
      "$PY" "$ANALYZER" "$ELOG" "$run_str" \
      "$BASE_R1" "$BASE_R2" "$ABS_W/logs/$KEY-analysis.txt"
  fi
  printf 'DRY bash %s %q\n' "$DIAG_STOP" "$KEY"
  say "DRY RUN complete: nothing was created, cleared, started or stopped"
  exit 0
fi

# ---- real run ------------------------------------------------------------------------------
mkdir -p "$ABS_W/configs" "$ABS_W/logs" "$ABS_W/records" "$RECORDS" "$ABS_W/cache"
# the cache and the dump live on /home (A1: /mnt is full; A2: the dump is ~5 GB). With the aux
# dumps off there is no dump dir to make, and the cache is the only big path.
mkdir -p "$CACHE" || die "cannot create $CACHE"
((AUX_INJECT)) && { mkdir -p "$DUMP_BASE" || die "cannot create $DUMP_BASE"; }
# the progress file and its writer come FIRST: every later step() call appends to it, including
# the trace clear below (a function is only callable after its definition has been read).
[[ -f $PROGRESS ]] || printf 'ts\tstep\trc\tnotes\n' > "$PROGRESS"
step(){ printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" "$3" >> "$PROGRESS"; }
# C4: the spec trace is opened with fopen(tf, "a") (generate.cpp:21500), so a re-run of the same
# KEY would append a second boot's rounds to the first boot's file. The logits dumps are
# <path>.<n> and are rewritten from n=0 per process, but a stale higher .N from a longer previous
# boot would be mapped to a send it does not belong to. Both are cleared here, before the boot.
# the arm config the boot uses, first row of this boot: path + sha, so a report can prove which
# config the window ran under. Only with --arm-config; the default path adds no row.
if ((ARM_CONFIG_GIVEN)); then
  step armconfig 0 "path=$ARM_CONFIG sha256=$ARM_CONFIG_SHA"
fi
# A3: the dump is opened "wb" once per process (verify.cpp:3678, static FILE*), so a stale file
# from an earlier boot would be read as this boot's records. Removed with the traces. With the aux
# dumps off nothing of this kind is written, so there is nothing to clear (and the ids dump is
# cleared by the W6 parser's own rules, not here: it is evidence, not a runner artifact).
if ((AUX_INJECT)); then
  rm -f "$SPEC_TRACE" "$FIRST_LOGITS".* "$LOGITS_DUMP"
  say "cleared trace artifacts: $SPEC_TRACE $FIRST_LOGITS.* $LOGITS_DUMP"
  step traces 0 "cleared"
else
  step traces 0 "skipped: aux dumps off"
fi

rc_all=0
say "window start: key=$KEY pin=$PIN sha=$WANT_SHA shape=$SHAPE max_tokens=$MAXTOK"

# --- 5. the boot config: the arm config with .log, the cache dir, .exe and (aux dumps on) the
#        four runner env keys changed. With the aux dumps off exactly the same rewrite runs minus
#        those four keys, so the arm config's own env (STRATA_DBG_FEAT etc.) is untouched.
rewrite='.log=$log
       | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache
       | .exe=$exe'
if ((AUX_INJECT)); then
  rewrite+=' | .env.STRATA_SPEC_TRACE=$spectrace
       | .env.STRATA_DUMP_FIRST_LOGITS=$firstlogits
       | .env.STRATA_LOGITS_DUMP=$logitsdump
       | .env.STRATA_ROUTE_STATS="1"'
fi
if jq --arg log "$ELOG" --arg cache "$CACHE" --arg exe "$EXE" \
      --arg spectrace "$SPEC_TRACE" --arg firstlogits "$FIRST_LOGITS" \
      --arg logitsdump "$LOGITS_DUMP" "$rewrite" \
      "$ARM_CONFIG" > "$BOOTCFG"; then
  :
else
  step config 1 "jq failed"
  die "could not write $BOOTCFG from $ARM_CONFIG"
fi
# the boot config proof: nothing else moved (PREFILL_TIMING is the primary detector and stays 1)
proof='((.env.STRATA_PREFILL_TIMING // "") == $pt)
      and (.exe == $exe) and (.log == $log)
      and (.args[(.args|index("--conversation-cache-dir"))+1] == $cache)'
if ((AUX_INJECT)); then
  proof+=' and (.env.STRATA_SPEC_TRACE != null) and (.env.STRATA_DUMP_FIRST_LOGITS != null)
      and (.env.STRATA_LOGITS_DUMP == $logitsdump) and (.env.STRATA_ROUTE_STATS == "1")'
else
  proof+=' and (([.env.STRATA_SPEC_TRACE, .env.STRATA_DUMP_FIRST_LOGITS, .env.STRATA_LOGITS_DUMP, .env.STRATA_ROUTE_STATS] | map(select(. != null)) | length) == 0)'
fi
if jq -e --arg cache "$CACHE" --arg exe "$EXE" --arg log "$ELOG" --arg pt "$want_prefill" \
      --arg logitsdump "$LOGITS_DUMP" "$proof" "$BOOTCFG" >/dev/null; then
  say "boot config $BOOTCFG: log=$ELOG cache=$CACHE exe=$EXE"
  if ((AUX_INJECT)); then
    say "boot config env: PREFILL_TIMING=$(jq -r '.env.STRATA_PREFILL_TIMING' "$BOOTCFG") SPEC_TRACE=$(jq -r '.env.STRATA_SPEC_TRACE' "$BOOTCFG") FIRST_LOGITS=$(jq -r '.env.STRATA_DUMP_FIRST_LOGITS' "$BOOTCFG")"
    say "boot config env: LOGITS_DUMP=$(jq -r '.env.STRATA_LOGITS_DUMP' "$BOOTCFG") ROUTE_STATS=$(jq -r '.env.STRATA_ROUTE_STATS' "$BOOTCFG")"
  else
    say "boot config env: PREFILL_TIMING=$(jq -r '.env.STRATA_PREFILL_TIMING' "$BOOTCFG") and none of the four aux keys (SPEC_TRACE, DUMP_FIRST_LOGITS, LOGITS_DUMP, ROUTE_STATS); DBG_FEAT=$(jq -r '.env.STRATA_DBG_FEAT // "unset"' "$BOOTCFG")"
  fi
  step config 0 "ok"
else
  step config 1 "proof failed"
  die "$BOOTCFG does not carry the required rewrite"
fi

# --- 6. the boot (its own invocation). diag_boot refuses a pin without the helper, clears the
#        cache dir's .sess files, starts the sampler, waits for health and asserts the engine sha.
DIAG_W=$W bash "$DIAG_BOOT" "$KEY" "$BOOTCFG" "$PIN" "$WANT_SHA"
boot_rc=$?
step boot "$boot_rc" "diag_boot"
if ((boot_rc != 0)); then
  say "boot $KEY returned $boot_rc; no sends. Stopping what the boot started."
  bash "$DIAG_STOP" "$KEY"
  step stop "$?" "after failed boot"
  exit 1
fi

# --- 7. identity after the boot: pid and helper log from the supervisor state file, engine sha
#        from /proc/<pid>/exe. A mismatch is not measured data; stop and leave.
EPID=$(jq -r '.engine_pid // empty' "$S" 2>/dev/null)
HLOG=$(jq -r '.helper_log // empty' "$S" 2>/dev/null)
if [[ ! $EPID =~ ^[0-9]+$ ]] || [[ ! -e /proc/$EPID/exe ]]; then
  say "no live engine pid in $S (state=$(jq -r '.state // "?"' "$S" 2>/dev/null)); stopping."
  bash "$DIAG_STOP" "$KEY"
  step identity 1 "no-engine-pid"
  exit 1
fi
GOT=$(sha256sum "/proc/$EPID/exe" | cut -d' ' -f1)
if [[ $GOT != "$WANT_SHA" ]]; then
  say "engine sha256 $GOT != $WANT_SHA; stopping."
  bash "$DIAG_STOP" "$KEY"
  step identity 1 "sha-mismatch"
  exit 1
fi
if [[ -z $HLOG ]] || [[ ! -f $HLOG ]]; then
  say "helper log '$HLOG' from $S is not a file; the driver cannot size it. Stopping."
  bash "$DIAG_STOP" "$KEY"
  step identity 1 "no-helper-log"
  exit 1
fi
say "identity: engine_pid=$EPID sha256=$GOT helper_log=$HLOG"
step identity 0 "engine_pid=$EPID"

# --- 8. the eight sends: four driver calls, two identical bodies each (ab9_driver.py:352,364).
#        Send 1 of run1 is the cold one; sends 2-8 are warm. The arms DIV1..DIV4 differ only in
#        the name the persisted texts carry; the request body is identical.
run_driver(){  # run_driver ARM RUNNAME
  local arm=$1 run=$2 out="$RECORDS/$2" log="$ABS_W/logs/$KEY-$2-driver.log" rc
  say "sends for $run (arm $arm): two identical bodies, kind=tg"
  "$PY" "$DRIVER" \
    --arm "$arm" --leg "$SHAPE" --kind tg --ctx "$CTX" --max-tokens "$MAXTOK" \
    --prompt-file "$PROMPT" --prompt-sha256 "$PROMPT_SHA256" \
    --out "$out" --texts-dir "$out" \
    --elog "$ELOG" --hlog "$HLOG" --engine-pid "$EPID" \
    --request-template "$TEMPLATE" --request-template-sha256 "$want_template_sha" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  return "$rc"
}

sends_ok=0
sends_attempted=0
for ((i = 1; i <= SENDS; i++)); do
  run_driver "DIV$i" "run$i"
  rc=$?
  step "run$i" "$rc" "DIV$i"
  sends_attempted=$((sends_attempted + 1))
  if ((rc != 0)); then
    say "driver run$i returned $rc; remaining calls skipped, the analysis still runs on what exists"
    for ((j = i + 1; j <= SENDS; j++)); do step "run$j" SKIP "run$i failed"; done
    break
  fi
  if ((i == SENDS)); then sends_ok=1; fi
done
say "sends attempted: $sends_attempted of $SENDS driver calls ($((SENDS * 2)) requests)"

# --- 9. the analysis: the primary detector (per-chunk prefill counters) and the sha grouping.
#        Always runs, even after a failed send, so a partial window still yields its evidence.
#        The run list follows --sends; the aux inputs (spec trace, first-logits, logits dump) are
#        passed only when they were injected, so an ids window is analysed on its counters and
#        reply shas alone (its routing evidence is the STRATA_DBG_FEAT dump, read by W6).
analysis_args=(--elog "$ELOG")
for ((i = 1; i <= SENDS; i++)); do analysis_args+=(--run "$RECORDS/run$i"); done
if ((AUX_INJECT)); then
  analysis_args+=(--spec-trace "$SPEC_TRACE" --first-logits "$FIRST_LOGITS" --logits-dump "$LOGITS_DUMP")
else
  # --aux-off TELLS THE ANALYZER THE KEYS WERE NOT INJECTED, so it SKIPS the first-logits and
  # spec-trace sections instead of falling back to a path and reading an EARLIER window's files.
  # Without this the 2026-12-04 ids window printed the 2026-12-03 DIV-A1 artifacts as its own
  # ("10 dumps vs 9 prompt lines", journal eea0fbfa7c). Nothing is deleted; those files stay.
  analysis_args+=(--aux-off)
fi
analysis_args+=(--baseline-run "$BASE_R1" --baseline-run "$BASE_R2")
"$PY" "$ANALYZER" "${analysis_args[@]}" \
  2>&1 | tee "$ABS_W/logs/$KEY-analysis.txt"
arc=${PIPESTATUS[0]}
step analysis "$arc" "see $ABS_W/logs/$KEY-analysis.txt"
((arc == 0)) || rc_all=1

# --- 9b. the dump size report (B4): the operator sees what the window cost and where. Nothing is
#         deleted here - a dump is evidence until the operator says otherwise. With the aux dumps
#         off there is no logits dump to size; the ids dump (config STRATA_DBG_FEAT) is sized.
if ((AUX_INJECT)); then
  if [[ -e $LOGITS_DUMP ]]; then
    say "dump size: $(du -h "$LOGITS_DUMP" 2>/dev/null | cut -f1) ($LOGITS_DUMP); $DUMP_BASE total $(du -sh "$DUMP_BASE" 2>/dev/null | cut -f1)"
    say "free space after: /home $(df -h --output=avail /home 2>/dev/null | tail -1 | tr -d ' ') available"
    step dump-size 0 "$(du -h "$LOGITS_DUMP" 2>/dev/null | cut -f1) $LOGITS_DUMP"
  else
    say "dump size: no $LOGITS_DUMP was written (STRATA_LOGITS_DUMP may not have been read; see the elog)"
    step dump-size 1 "absent"
  fi
else
  feat=$(jq -r '.env.STRATA_DBG_FEAT // empty' "$BOOTCFG")
  if [[ -n $feat ]] && compgen -G "$feat*" >/dev/null; then
    say "dump size (ids, STRATA_DBG_FEAT): $(du -ch "$feat"* 2>/dev/null | tail -1 | cut -f1) across $(compgen -G "$feat*" | wc -l) file(s) $feat*"
    say "free space after: /home $(df -h --output=avail /home 2>/dev/null | tail -1 | tr -d ' ') available"
    step dump-size 0 "ids $feat*"
  else
    say "dump size: no ids dump at '$feat'* (STRATA_DBG_FEAT may not have been read; see the elog)"
    step dump-size 1 "absent"
  fi
fi

# --- 10. the stop (its own invocation): sampler stop file -> stop-all.sh -> check-quiet.sh.
bash "$DIAG_STOP" "$KEY"
s_rc=$?
step stop "$s_rc" "diag_stop"
((s_rc == 0)) || rc_all=1

((sends_ok == 1)) || rc_all=1
if ((rc_all == 0)); then
  say "window complete: boot + eight sends + analysis + stop, all clean"
else
  say "window finished with failures; rows in $PROGRESS"
fi
column -t -s $'\t' "$PROGRESS" 2>/dev/null || cat "$PROGRESS"
exit "$rc_all"
