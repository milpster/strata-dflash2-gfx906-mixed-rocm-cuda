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
#      env entry kept) and trial_note -> a DIAGNOSTIC marker. The patch asserts that nothing
#      else moved and prints a unified diff.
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
#      helper serving; no stale sockets; cache dir empty; port_ab_prereq0.py with
#      --out/--cache-dir under out/diag (child mode skips it) must not refuse.
#   5. boot: PORT_AB_PLAN=<abs> setsid nohup bash port_ab_boot.sh --pair-child, wait for
#      http://127.0.0.1:8009/health with a bounded timeout, then apply the box's stage
#      pinning with tools/mixed_gpu/staging_affinity.py apply --pid <engine>
#      --cpus 3,5,7,9,11,13,15 --snapshot <out/diag/run/...> (child mode does not pin).
#   6. prove the guard arrived: read /proc/<engine>/environ. STRATA_PTR_GUARD absent (or
#      empty/0) aborts with exit 4 before any read, because an unguarded run would look like
#      a clean result. HSA_USERPTR_FOR_PAGED_MEM=0 is reported, plain, when it is missing.
#   7. fire N cold reads (default 4) through ab9_driver.py --kind prefill --ctx 323200
#      --max-tokens 16 on the seed-varied alt58k corpora, checking the engine log after every
#      read and stopping early when a fault or a guard line fired.
#   8. collect: every "strata ptr-guard:" line (the guard's exact wording, src/core/
#      ptr_guard.cpp) and a NUL-stripped copy of the engine log named ptrguard-*, which
#      cannot parse as a window boot key.
#   9. stop: kill -TERM the server, engine and helper by pids found from /proc by exe/argv
#      identity, then verify quiet. Never pkill/pgrep -f: their pattern sits in the caller's
#      own cmdline (four incidents on this box).
#
# Modes: --dry-run (default) writes the config and plan under out/diag, runs every preflight
# gate, prints the config diff, the plan and every command it would run, then exits 0
# without booting. --run performs the run.
#
# Exit: 0 ok, 3 fault observed (guard lines printed), 4 guard absent, 2 usage,
#       1 preflight/boot/read/stop failure.
set -uo pipefail

ROOT=/mnt/srcds/Strata
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DIAG=$HERE/out/diag
PY=$ROOT/.venv/bin/python
CFG_CLI=$ROOT/bench/ab-v0210/rpcprof/port_ab_configs.py
PREREQ0=$ROOT/bench/ab-v0210/rpcprof/port_ab_prereq0.py
DRIVER=$ROOT/bench/ab-v0210/rpcprof/ab9_driver.py
BOOT_SH=$ROOT/bench/ab-v0210/rpcprof/port_ab_boot.sh
AFFINITY=$ROOT/tools/mixed_gpu/staging_affinity.py
CORPUS=$HERE/out/corpus
PLAN_PY=$DIAG/run/diag_plan.py

DEFAULT_ENGINE=/mnt/srcds/Strata-wt-helper-ipc/build-906/strata
ROCM_LIB=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
WINDOW=W8
GROUP=pp
REP=0
PORT=8009
STAGE_CPUS=3,5,7,9,11,13,15

MODE=dry
ARM=A
ENGINE=$DEFAULT_ENGINE
READS=4
MAXTOK=16
FRESH=0
HEALTH_TIMEOUT=1800

BOOTED=0
STOPPED=0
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
  --max-tokens N       generation cap per read (default 16).
  --health-timeout S   health wait bound (default 1800 s).
  --fresh              remove this key's stale cache dir and sockets under out/diag first.

Exit: 0 ok, 3 fault observed, 4 guard absent, 2 usage, 1 preflight/boot failure.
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
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ $ARM == A || $ARM == B ]] || { printf 'bad or missing --arm %s (A or B)\n' "$ARM" >&2; exit 2; }
[[ $READS =~ ^[1-7]$ ]] || { printf 'bad --reads %s (1..7)\n' "$READS" >&2; exit 2; }
[[ $MAXTOK =~ ^[1-9][0-9]*$ ]] || { printf 'bad --max-tokens %s\n' "$MAXTOK" >&2; exit 2; }
[[ $HEALTH_TIMEOUT =~ ^[1-9][0-9]*$ ]] || { printf 'bad --health-timeout\n' >&2; exit 2; }

KEY=$WINDOW-$ARM-$GROUP-r$REP
CFG=$DIAG/configs/$KEY.json
DERIVED=$DIAG/configs/$KEY.derived.json
PLAN=$DIAG/run/diag-$KEY.env
CHILD_LOG=$DIAG/logs/diag-$KEY-child.log
DRIVER_LOG=$DIAG/logs/diag-$KEY-driver.log
AFFINITY_LOG=$DIAG/logs/diag-$KEY-affinity.log
STAMP=$(date +%Y%m%d-%H%M%S)
GUARD_LOG=$DIAG/logs/ptrguard-$KEY-$STAMP.engine.log
GUARD_BASE=$DIAG/logs/ptrguard-$KEY-$STAMP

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

NOTE = ("DIAGNOSTIC (NOT A MEASUREMENT): STRATA_PTR_GUARD=1 on the rebuilt diagnostic "
        "engine, booted through port_ab_boot.sh --pair-child from a hand-written plan "
        "outside the frozen manifest; nothing from this boot is comparable to a window")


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


def cmd_patch(a):
    base = json.loads(load(a.derived))
    new = json.loads(json.dumps(base))

    new["exe"] = a.engine
    env = dict(new.get("env") or {})
    env["STRATA_PTR_GUARD"] = "1"
    new["env"] = env
    note = str(base.get("trial_note") or "")
    new["trial_note"] = NOTE + "; " + note if note else NOTE

    changed = sorted(k for k in set(base) | set(new) if base.get(k) != new.get(k))
    if changed != ["env", "exe", "trial_note"]:
        raise SystemExit("REFUSING: the patch moved fields " + repr(changed)
                         + ", not exactly exe/env/trial_note")
    ebase, enew = base.get("env") or {}, env
    ekeys = sorted(k for k in set(ebase) | set(enew) if ebase.get(k) != enew.get(k))
    if ekeys != ["STRATA_PTR_GUARD"]:
        raise SystemExit("REFUSING: the patch moved env keys " + repr(ekeys)
                         + ", not exactly STRATA_PTR_GUARD")
    if {k: v for k, v in enew.items() if k != "STRATA_PTR_GUARD"} != ebase:
        raise SystemExit("REFUSING: the patch dropped or rewrote an existing env entry")
    if new["args"] != base["args"]:
        raise SystemExit("REFUSING: the patch moved the engine arguments")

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
    print("check_field env               -> + STRATA_PTR_GUARD=1, "
          + str(len(ebase)) + " existing entries kept")
    print("check_field args              -> unchanged")
    print("check_field trial_note        -> DIAGNOSTIC marker + the derived note kept")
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
    if (cfg.get("env") or {}).get("STRATA_PTR_GUARD") != "1":
        raise SystemExit("REFUSING: the config does not carry STRATA_PTR_GUARD=1")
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

collect_logs() {
  [[ -f $P_ELOG ]] && tr -d '\000' < "$P_ELOG" > "$GUARD_LOG"
  [[ -f $GUARD_LOG ]] || : > "$GUARD_LOG"
  [[ -f $P_HLOG ]] && cp -f "$P_HLOG" "$GUARD_BASE-helper.log"
  [[ -f $CHILD_LOG ]] && cp -f "$CHILD_LOG" "$GUARD_BASE-child.log"
  return 0
}

stop_all() {
  local p pids rc=0 alive=''
  say "stopping: server, engine, helper by exact pid (TERM, then quiet)"
  pids=$(pids_by_argv_token "$P_CONFIG")
  while IFS= read -r p; do
    [[ -n $p ]] || continue
    if argv_has "$p" "$P_WORK/serve/server.py"; then
      kill -TERM "$p" 2>/dev/null && say "  TERM server $p"
      wait_gone_list 30 "$p" || say "  server $p still alive after 30 s"
      break
    fi
  done <<< "$pids"
  sleep 2

  pids=$(pids_by_exe "$(readlink -f "$P_ENGINE")")
  while IFS= read -r p; do
    [[ -n $p ]] || continue
    kill -TERM "$p" 2>/dev/null && say "  TERM engine $p"
  done <<< "$pids"
  [[ -n $pids ]] && { wait_gone_list 20 "$pids" || true; }

  pids=$(pids_by_exe "$(readlink -f "$P_HELPER")")
  while IFS= read -r p; do
    [[ -n $p ]] || continue
    kill -TERM "$p" 2>/dev/null && say "  TERM helper $p"
  done <<< "$pids"
  [[ -n $pids ]] && { wait_gone_list 20 "$pids" || true; }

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
    say "  NOT QUIET: still alive:$alive"
    rc=1
  fi
  if [[ -n $(ss -H -ltn "sport = :$PORT" 2>/dev/null) ]]; then
    say "  NOT QUIET: port $PORT still bound"
    rc=1
  fi
  ((rc == 0)) && say "  quiet: no engine, helper or server process; port $PORT free"
  return "$rc"
}

# shellcheck disable=SC2329  # invoked by the EXIT/INT/TERM traps below
on_exit() {
  local rc=$?
  trap - EXIT INT TERM
  if ((BOOTED == 1 && STOPPED == 0)); then
    stop_all || true
  fi
  exit "$rc"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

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
"$PY" "$CFG_CLI" --arm "$ARM" --window "$WINDOW" --rep "$REP" --out-dir "$DIAG" --write \
  || die 1 "port_ab_configs.py refused the derivation of $KEY"
cp -f "$CFG" "$DERIVED" || die 1 "could not keep the derived config at $DERIVED"
say "config diff (derived -> patched):"
"$PY" "$PLAN_PY" patch --derived "$DERIVED" --out "$CFG" --engine "$ENGINE" --show-diff \
  || die 1 "config patch failed"
say "  patched config: $CFG"

# --------------------------------------------------------------------------------------- plan
PINNED_TREE=$(jq -r '.cwd' "$CFG")
[[ -n $PINNED_TREE && $PINNED_TREE != null ]] || die 1 "the derived config carries no cwd"
[[ -f $PINNED_TREE/serve/server.py ]] || die 1 "pinned server tree missing: $PINNED_TREE/serve/server.py"
"$PY" "$PLAN_PY" plan --config "$CFG" --out "$DIAG" --engine "$ENGINE" \
  --work "$DIAG/work" --arm "$ARM" --window "$WINDOW" --rep "$REP" --port "$PORT" \
  --write "$PLAN" || die 1 "plan generation failed"
# shellcheck disable=SC1090  # the plan is generated at run time by the helper above
source "$PLAN"
[[ $P_ENGINE == "$ENGINE" ]] || die 1 "plan P_ENGINE ($P_ENGINE) is not the diagnostic engine"
[[ $P_PORT == "$PORT" ]] || die 1 "plan P_PORT ($P_PORT) is not $PORT"
say "plan: $PLAN"

# -------------------------------------------------------------- preflight: the box (live state)
if [[ -n $(ss -H -ltn "sport = :$PORT" 2>/dev/null) ]]; then
  die 1 "port $PORT is already bound: stop the serving pair before a diagnostic boot"
fi
if pids=$(serving_pids) && [[ -n $pids ]]; then
  printf '%s\n' "$pids" >&2
  die 1 "a stratum engine or helper is already serving: pre-boot state is not clean"
fi
say "  port $PORT free; no stratum engine or helper serving"

if ((FRESH)); then
  if [[ $MODE == run ]]; then
    rm -rf -- "$P_CACHE"
    rm -f -- "$P_SOCK" "$P_SOCK2"
    say "  --fresh: removed $P_CACHE and this key's sockets"
  else
    say "  --fresh (dry run): would remove $P_CACHE and this key's sockets"
  fi
fi
if [[ $FRESH == 1 && $MODE == dry ]]; then
  say "  --fresh (dry run): a real run would remove the sockets and cache before these checks"
else
  if [[ -e $P_SOCK || -L $P_SOCK || -e $P_SOCK2 || -L $P_SOCK2 ]]; then
    die 1 "stale socket $P_SOCK or $P_SOCK2 exists (child mode refuses it); rerun with --fresh"
  fi
  if [[ -d $P_CACHE ]] && [[ -n $(ls -A "$P_CACHE" 2>/dev/null) ]]; then
    die 1 "cache dir not empty: $P_CACHE (a stale checkpoint would make the first read warm); rerun with --fresh"
  fi
  say "  sockets absent; cache dir empty"
fi

say "prerequisite 0 (child mode skips it, so it runs here by hand)"
show_cmd "$PY" "$PREREQ0" --out "$DIAG" --cache-dir "$DIAG"
"$PY" "$PREREQ0" --out "$DIAG" --cache-dir "$DIAG" \
  || die 1 "prerequisite 0 refused; the diagnostic boot is not started"

# ------------------------------------------------------------------------------------ dry run
if [[ $MODE == dry ]]; then
  say "plan ($PLAN):"
  sed 's/^/  /' "$PLAN"
  say "commands --run would execute:"
  show_cmd mkdir -p "$P_WORK"
  show_cmd ln -sfn "$PINNED_TREE/serve" "$P_WORK/serve"
  show_cmd env "LD_LIBRARY_PATH=$ROCM_LIB" HSA_OVERRIDE_GFX_VERSION=9.0.6 \
    HSA_USERPTR_FOR_PAGED_MEM=0 STRATA_PTR_GUARD=1 "PORT_AB_PLAN=$PLAN" \
    setsid nohup bash "$BOOT_SH" --pair-child
  printf '  (stdout/stderr -> %q)\n' "$CHILD_LOG"
  printf '+ curl -fsS -m 2 http://127.0.0.1:%s/health   # bounded %ss, 5 s poll\n' "$PORT" "$HEALTH_TIMEOUT"
  show_cmd "$PY" "$AFFINITY" apply --pid "<engine pid>" --cpus "$STAGE_CPUS" \
    --snapshot "$DIAG/run/affinity-<engine>.json"
  printf '+ tr %s %s < /proc/<engine>/environ   # guard proof; exit 4 when STRATA_PTR_GUARD is absent\n' \
    "'\0'" "'\n'"
  for ((i = 1; i <= READS; i++)); do
    seed=$(seed_for "$i")
    show_cmd "$PY" "$DRIVER" --arm "$ARM" --leg "cold$i-$STAMP" --kind prefill --ctx 323200 \
      --prompt-file "$CORPUS/alt58k-seed$seed.ctx323200.bin" --max-tokens "$MAXTOK" \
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
show_cmd env "LD_LIBRARY_PATH=$ROCM_LIB" HSA_OVERRIDE_GFX_VERSION=9.0.6 \
  HSA_USERPTR_FOR_PAGED_MEM=0 STRATA_PTR_GUARD=1 "PORT_AB_PLAN=$PLAN" \
  setsid nohup bash "$BOOT_SH" --pair-child
env "LD_LIBRARY_PATH=$ROCM_LIB" HSA_OVERRIDE_GFX_VERSION=9.0.6 \
  HSA_USERPTR_FOR_PAGED_MEM=0 STRATA_PTR_GUARD=1 "PORT_AB_PLAN=$PLAN" \
  setsid nohup bash "$BOOT_SH" --pair-child >>"$CHILD_LOG" 2>&1 </dev/null &

say "waiting for http://127.0.0.1:$PORT/health (bounded $HEALTH_TIMEOUT s)"
healthy=0
ticks=$((HEALTH_TIMEOUT / 5))
for ((i = 0; i < ticks; i++)); do
  if curl -fsS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    healthy=1
    break
  fi
  sleep 5
done
if ((healthy == 0)); then
  tail -20 "$CHILD_LOG" >&2 2>/dev/null || true
  tail -20 "$P_ELOG" >&2 2>/dev/null || true
  die 1 "the engine did not answer /health within $HEALTH_TIMEOUT s"
fi
say "  healthy after ~$((i * 5))s"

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

# ----------------------------------------------------------------- prove the guard arrived
environ=$(tr '\000' '\n' < "/proc/$EP/environ" 2>/dev/null || true)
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
if printf '%s\n' "$environ" | grep -q '^HSA_USERPTR_FOR_PAGED_MEM=0$'; then
  say "  HSA_USERPTR_FOR_PAGED_MEM=0 present (the production memory path)"
else
  say "  WARNING: HSA_USERPTR_FOR_PAGED_MEM=0 is MISSING from the engine environment"
  say "           this is not the production memory path; a fault here is not comparable"
fi

# ------------------------------------------------------------------------------- cold reads
guard_count() {
  local n
  n=$(grep -a -c -F 'strata ptr-guard:' "$P_ELOG" 2>/dev/null)
  printf '%s' "$n"
}
fault_count() {
  local n
  n=$(grep -a -c -E 'Memory access fault|Page not present or supervisor privilege|GPU reset' \
        "$P_ELOG" 2>/dev/null)
  printf '%s' "$n"
}

say "firing $READS cold 323,200-byte read(s) on the guard build (diagnostic)"
FAULT=0
READ_FAIL=0
fired=0
for ((i = 1; i <= READS; i++)); do
  seed=$(seed_for "$i")
  corp=$CORPUS/alt58k-seed$seed.ctx323200.bin
  [[ -f $corp ]] || die 1 "corpus missing: $corp"
  corp_sha=$(sha256sum "$corp" | cut -d' ' -f1)
  say "  read $i/$READS: seed $seed"
  "$PY" "$DRIVER" --arm "$ARM" --leg "cold$i-$STAMP" --kind prefill --ctx 323200 \
    --prompt-file "$corp" --prompt-sha256 "$corp_sha" --max-tokens "$MAXTOK" \
    --out "$DIAG/records" --elog "$P_ELOG" --hlog "$P_HLOG" \
    --url "http://127.0.0.1:$PORT/v1/chat/completions" --engine-pid "$EP" \
    >>"$DRIVER_LOG" 2>&1
  read_rc=$?
  fired=$i
  g=$(guard_count)
  f=$(fault_count)
  say "  after read $i: guard lines $g, kernel fault lines $f (driver rc $read_rc)"
  if ((g > 0 || f > 0)); then FAULT=1; break; fi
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

say "engine log kept at $GUARD_LOG"
say "reads fired: $fired; guard lines: $total_guard; kernel fault lines: $total_fault"
if ((total_guard > 0)); then
  say "guard output:"
  grep -a -F 'strata ptr-guard:' "$GUARD_LOG" | sed 's/^/  /'
fi
say "records: $DIAG/records"

if ((stop_rc != 0)); then
  die 1 "the pair did not stop quietly; see the lines above"
fi
if ((FAULT == 1 || total_guard > 0)); then
  if ((total_guard == 0)); then
    say "a kernel fault fired with NO guard line: the pointer left the registered pool range,"
    say "or the guard call sites do not cover this path (see $GUARD_LOG)"
  fi
  exit 3
fi
if ((READ_FAIL == 1)); then
  die 1 "a read failed without a fault line; see $DRIVER_LOG"
fi
say "no fault observed in $fired cold read(s) under STRATA_PTR_GUARD=1"
exit 0
