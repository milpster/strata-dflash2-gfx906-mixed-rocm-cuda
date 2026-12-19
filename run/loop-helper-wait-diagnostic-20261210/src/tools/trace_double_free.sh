#!/usr/bin/env bash
# trace_double_free.sh - name BOTH frees of the startup 'free(): double free detected in tcache 2'
# abort, in ONE boot, for whoever owns the boot window (operator/parent).
#
# WHY THIS EXISTS: the fault is bisected into 6ca510b9f2..158502f821 by records alone, yet every
# delta line that runs at the abort point performs no glibc free at all (see
# docs/work/helper-ipc-diet-double-free-attribution-20261206.md). The two chunks can only be named
# by a tracer on a real boot. A fixer may not boot, so this hands the window the trace, not a guess.
#
# MODES
#   MODE=gdb       (default) run the engine under gdb, trap SIGABRT, dump bt full + all-thread bt.
#                        Gives FREE #2: the aborting free, its stack, and the pointer value.
#   MODE=valgrind  memcheck. Gives BOTH frees at once: 'invalid/double free' + 'previously freed by
#                        a call inside ...' + the allocation site. Prefer this one if you can afford
#                        the slowdown (startup only, so it is affordable here).
#
# SAFETY - this is a wrapper around YOUR launcher, it adds no boot path of its own:
#   * REFUSES to run unless the token TRACE-I-OWN-THIS-BOOT-WINDOW is given twice;
#   * never types a process pattern on a command line, so it cannot match its own cmdline and kill
#     itself (four self-kills on 2026-11-12); teardown is by PID, or by your own on-disk stop
#     script via STOP_SCRIPT;
#   * stop the pair supervisor through its run/*-supervisor.json state file FIRST, or it respawns
#     the engine the moment gdb detaches;
#   * kernel.yama.ptrace_scope=1 on this box: attaching to a foreign pid is denied, so gdb must be
#     the parent (run mode). Do not convert this to -p PID.
#
# Usage
#   MODE=valgrind tools/trace_double_free.sh --token --token -- <the exact launcher command>
#   WAIT_SECONDS=180 OUT=build-906/vg-out STOP_SCRIPT=/mnt/srcds/Strata/stop-all.sh ...
# The abort is deterministic and happens at startup, so a short wait is enough.
set -uo pipefail

MODE=${MODE:-gdb}
OUT=${OUT:-build-906/vg-out}
WAIT_SECONDS=${WAIT_SECONDS:-240}
STOP_SCRIPT=${STOP_SCRIPT:-}

args=(); confirm=0
while [ $# -gt 0 ]; do
  case "$1" in
    --) shift; break ;;
    --token) confirm=$((confirm+1)) ;;
    *) args+=("$1") ;;
  esac
  shift
done
if [ "$confirm" -lt 2 ]; then
  echo 'REFUSED: this script starts an engine. Pass --token twice, and only once you own the boot'
  echo 'window and have stopped the pair supervisor via its state file. Nothing was run.' >&2
  exit 2
fi
if [ ${#args[@]} -eq 0 ]; then echo 'REFUSED: no launcher command after --.' >&2; exit 2; fi
case "$MODE" in
  gdb|valgrind) ;;
  *) echo "REFUSED: MODE must be gdb or valgrind, got $MODE" >&2; exit 2 ;;
esac

mkdir -p "$OUT" || exit 2
RUN="$OUT/dblfree-$(date +%Y%m%d-%H%M%S)"
echo "trace_double_free: MODE=$MODE out=$RUN wait=${WAIT_SECONDS}s"
echo "  command: ${args[*]}"

if [ "$MODE" = valgrind ]; then
  timeout -k 30 $((WAIT_SECONDS + 120)) valgrind -q --error-limit=no --track-origins=yes \
      --num-callers=40 --log-file="$RUN.memcheck" \
      "${args[@]}" > "$RUN.stdout" 2> "$RUN.stderr"
  ec=$?
  echo "valgrind exit=$ec  log=$RUN.memcheck"
  echo '--- the two frees of one chunk:'
  grep -nE 'double free|invalid free|previously freed|was allocated' "$RUN.memcheck" | head -40
else
  gdbcmds="$RUN.gdb"
  printf '%s\n' \
    'set pagination off' \
    'set confirm off' \
    'handle SIGPIPE nostop noprint pass' \
    'catch signal SIGABRT SIGSEGV' \
    'commands' \
    '  silent' \
    '  echo \n===== TRAPPED at startup =====\n' \
    '  echo ----- faulting thread -----\n' \
    '  bt full' \
    '  info args' \
    '  info locals' \
    '  info registers' \
    '  echo \n----- all threads -----\n' \
    '  thread apply all bt' \
    '  echo \n===== END TRACE =====\n' \
    '  detach' \
    '  quit' \
    'end' \
    'run' \
    'continue' > "$gdbcmds"
  timeout -k 30 $((WAIT_SECONDS + 120)) gdb -q -batch -x "$gdbcmds" --args "${args[@]}" \
      > "$RUN.gdblog" 2>&1
  ec=$?
  echo "gdb exit=$ec  log=$RUN.gdblog"
  echo '--- abort line + first frames:'
  grep -nE 'double free|SIGABRT|Program received|TRAPPED|^#[0-9]' "$RUN.gdblog" | head -40
fi

if [ -n "$STOP_SCRIPT" ] && [ -f "$STOP_SCRIPT" ]; then
  echo "teardown: running $STOP_SCRIPT"
  bash "$STOP_SCRIPT" || true
else
  echo 'teardown: NOT performed here. Stop the lane with your own on-disk stop script'
  echo '          (STOP_SCRIPT=...), and stop the pair supervisor via its state file first.'
fi
exit $ec
