#!/usr/bin/env bash
# w_arena.sh - the rank-1 test from the optimisation report: is the fork engine's ~15% decode
# loss under the port server caused by MALLOC_ARENA_MAX?
#
# WHY THIS TEST EXISTS. The port server pins the engine child to MALLOC_ARENA_MAX=2
# (run/port0218-server/strata_control/childenv.py:22-28, applied by arena_env() and
# limit_own_arenas(), runtime.py:1657). The fork side never sets it anywhere (strata_control/
# and v0215/ contain no reference), so its engine runs with glibc's per-core default of up to 8
# arenas per core. The same file records that an EXPLICIT value always wins. So the hypothesis
# is testable by exporting MALLOC_ARENA_MAX=8 for one boot - no build, no contract change.
#
# THE MEASUREMENT. A engine + port server, 144k cold prefill, decode read from the engine's own
# judge lines. The baseline to beat is DECODE 25.5 tok/s on request 0 and 21.1-21.8 on request 1
# (two boots that agreed exactly despite 11.7 GiB of swap between them). If the arena cap is the
# cause, decode should move toward the 30.0/24.7 the same engine gets with its own server.
#
# Deliberately reads DECODE, not prefill: this same cell's prefill read 279.2 and 234.7 tok/s on
# two boots (19 % apart) while decode was identical, so prefill is not a usable signal here.
#
# Usage: w_arena.sh [ARENA] [--dry-run] [--waive-nonengine]
#   ARENA defaults to 8 (the fork side's effective default). Use 2 to reproduce the port
#   server's own setting as a control, which should give ~25.5 decode again.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
ROOT=/mnt/srcds/Strata
PY=python3
LEGS=bench/ab-v0210/rpcprof/port_ab_legs.py
BOOT=bench/ab-v0210/rpcprof/port_ab_boot.sh
STOP=bench/ab-v0210/rpcprof/port_ab_stop.sh
PREREQ0=bench/ab-v0210/rpcprof/port_ab_prereq0.py
OUT=bench/ab-v0210/rpcprof/out/port-ab-20261123
LOGD=bench/fault-va/out/logs
LOCK=bench/fault-va/out/port-ab-runner.lock

# The cell: W4 rep 2 for arm A is engine A + server B (the port server), which is the pairing
# that costs decode. It is derived from the schedule below, never assumed.
WINDOW=W4; ARM=A; BOOT_GROUP=dec; REP=2; SHAPE=dec144k
ARENA=8
DRY=0
WAIVE=()

say() { echo "[$(date +%H:%M:%S)] $*"; }
mkdir -p "$LOGD"

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --waive-nonengine) WAIVE=(--waive-nonengine) ;;
    ''|*[!0-9]*) echo "unknown argument: $arg (usage: w_arena.sh [ARENA] [--dry-run] [--waive-nonengine])" >&2; exit 2 ;;
    *) ARENA=$arg ;;
  esac
done

server_arm=$($PY - "$ROOT" "$WINDOW" "$ARM" "$BOOT_GROUP" "$REP" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_legs as L
win, arm, boot, rep = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
for row in L.schedule(win):
    if row["arm"] == arm and row["boot"] == boot and int(row["rep"]) == rep:
        print(row.get("server_arm") or arm)
        raise SystemExit(0)
raise SystemExit("no schedule row for %s %s %s r%d" % (win, arm, boot, rep))
PY
) || { echo "could not read the schedule for $WINDOW" >&2; exit 1; }

KEY="$WINDOW-$ARM-$BOOT_GROUP-r$REP"
say "arena test: engine $ARM + server $server_arm, MALLOC_ARENA_MAX=$ARENA, cell $KEY"
say "  baseline to beat: decode 25.5 (req 0) / 21.1-21.8 (req 1) at the port server's default of 2"

if [ "$DRY" -eq 1 ]; then
  say "DRY RUN: nothing booted, nothing fired."
  say "  would export MALLOC_ARENA_MAX=$ARENA for the boot and its engine child"
  say "  would run: $PREREQ0 (once) -> $BOOT $WINDOW $ARM $BOOT_GROUP $REP --server-arm $server_arm -> fire $SHAPE -> $STOP"
  say "  would read the engine judge lines and print decode for request 0 and request 1"
  exit 0
fi

# one run at a time
exec 9>>"$LOCK" || { say "cannot open lock $LOCK"; exit 2; }
if ! flock -n 9; then
  say "LOCK HELD: $LOCK - another window runner is live"; exit 2
fi
printf 'pid %s start %s script %s\n' "$$" "$(date -Is)" "$0" > "$LOCK"
trap 'exec 9>&-' EXIT

say "prerequisite 0 (once)"
$PY "$PREREQ0" --out bench/fault-va/out/prereq-arena --cache-dir "$OUT" "${WAIVE[@]}" > "$LOGD/arena-prereq.log" 2>&1
gate=$?
verdict=$(grep -aE '^[[:space:]]*VERDICT:' "$LOGD/arena-prereq.log" | tail -1 | sed 's/^[[:space:]]*//')
say "  gate: ${verdict:-no verdict} (exit $gate)"
[ "$gate" -eq 0 ] || { grep -aE 'FAIL:' "$LOGD/arena-prereq.log" | sed 's/^ */    /' | cut -c1-130; exit 3; }

# The one thing this test changes, exported so the server's childenv keeps it rather than
# overwriting it, and so the engine child inherits it.
export MALLOC_ARENA_MAX="$ARENA"
say "exported MALLOC_ARENA_MAX=$ARENA (an explicit value beats the server's default)"

say "booting $KEY"
setsid nohup "$BOOT" "$WINDOW" "$ARM" "$BOOT_GROUP" "$REP" --server-arm "$server_arm" "${WAIVE[@]}" \
  > "$LOGD/$KEY-arena-boot.log" 2>&1 < /dev/null &
healthy=0
for i in $(seq 1 60); do
  if curl -fsS -m 2 http://127.0.0.1:8009/health >/dev/null 2>&1; then healthy=1; say "  healthy after ~$((i*5))s"; break; fi
  sleep 5
done
[ "$healthy" -eq 1 ] || { say "  NOT HEALTHY - see $LOGD/$KEY-arena-boot.log"; tail -3 "$LOGD/$KEY-arena-boot.log" | sed 's/^/    /'; exit 4; }

# Prove the env reached the engine before trusting any number.
# ps -eo pid=,args= puts pid in $1 and the exe in $2, so the exe test is $2 and --serve is $3.
# The first version tested $3/$4, matched nothing, and reported "the env is unproven" on a run
# whose environ was in fact correct - a false alarm that would have condemned a good test.
ep=$(ps -eo pid=,args= | awk '$2 ~ /rpcw-hip\/strata$/ && $3=="--serve" {print $1}' | head -1)
if [ -n "${ep:-}" ] && [ -r "/proc/$ep/environ" ]; then
  got=$(tr '\000' '\n' < "/proc/$ep/environ" | grep -a '^MALLOC_ARENA_MAX=' || true)
  say "  engine environ: ${got:-MALLOC_ARENA_MAX ABSENT}"
  case "$got" in
    "MALLOC_ARENA_MAX=$ARENA") say "  env reached the engine: yes" ;;
    *) say "  WARNING: the engine's MALLOC_ARENA_MAX is not $ARENA; the test would measure the wrong thing" ;;
  esac
else
  say "  WARNING: could not read /proc/<pid>/environ for the engine; the env is unproven"
fi

say "firing $SHAPE"
timeout 3600 "$PY" "$LEGS" --window "$WINDOW" --arm "$ARM" --boot "$BOOT_GROUP" --rep "$REP" --shape "$SHAPE" --run \
  > "$LOGD/$KEY-arena-leg.log" 2>&1
rc=$?
tail -2 "$LOGD/$KEY-arena-leg.log" | sed 's/^/    /'

say "stopping $KEY"
bash "$STOP" "$WINDOW" "$ARM" "$BOOT_GROUP" "$REP" 2>&1 | tail -2 | sed 's/^/    /'

echo
say "decode from the engine's own judge lines (request 0 = thinking, request 1 = the metric):"
tr -d '\000' < "$OUT/logs/$KEY.engine.log" 2>/dev/null | grep -a 'prompt [0-9]* tokens' | sed 's/^/    /' | cut -c1-150
echo
say "compare against: 25.5 / 21.1-21.8 at the port server's default of 2; 30.0 / 24.7 with v0215"
[ "$rc" -eq 0 ] || { say "leg exited $rc"; exit "$rc"; }
exit 0