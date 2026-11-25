#!/usr/bin/env bash
# wait_for_window.sh - actively wait for prerequisite 0 to open, reporting progress.
#
# Why a script: waiting here is not idling on an event. The blockers on this box are other
# people's processes (a root-owned backup, the agent host's own MCP server) and nothing
# notifies the parent when they end. This waits in the foreground, prints a live progress line
# per interval, and stops the moment the gate opens - so the window is never launched late onto
# a box that changed, nor early onto a refused one.
#
# Read-only: it runs w4_preflight.sh (itself read-only) and reads /proc, df and ps.
#
# Usage: wait_for_window.sh [MAX_MINUTES] [INTERVAL_SECONDS]
#   exit 0 = the window is READY (it prints the command to run)
#   exit 1 = the deadline passed with the gate still refusing
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
MAX_MIN=${1:-120}
INTERVAL=${2:-60}
PRE=bench/fault-va/w4_preflight.sh
LOGD=bench/fault-va/out/logs
mkdir -p "$LOGD"

say() { echo "[$(date +%H:%M:%S)] $*"; }

# The two things a reader can actually watch change while a root-owned backup runs.
# /proc/<pid>/io is root-only on this box, so backup-filesystem usage is the honest proxy.
biggest() {
  ps -eo pid=,user=,rss=,args= | awk '$3 >= 2097152 {printf "%s %.2fGiB %s", $2, $3/1048576, substr($0, index($0,$4), 30); exit}'
}

start=$(date +%s)
deadline=$(( start + MAX_MIN * 60 ))
say "waiting up to ${MAX_MIN} min for the gate (interval ${INTERVAL}s); a line per check"
say "columns: elapsed | gate verdict | largest >=2 GiB process | backup fs free"

while :; do
  now=$(date +%s)
  elapsed=$(( now - start ))
  out=$("$PRE" 2>&1)
  rc=$?
  verdict=$(printf '%s\n' "$out" | grep -aoE 'VERDICT: [A-Z()a-z ]+' | head -1)
  mnt2=$(df -BG --output=avail /mnt2 2>/dev/null | tail -1 | tr -dc '0-9')
  printf '[%s] +%03ds | %s | biggest: %s | /mnt2 free %sG\n' \
    "$(date +%H:%M:%S)" "$elapsed" "${verdict:-no-verdict}" "$(biggest)" "${mnt2:-?}"
  if [ "$rc" -eq 0 ]; then
    say "READY after ${elapsed}s. Open the window with:"
    printf '%s\n' "$out" | grep -aA2 'the window command' | sed 's/^/  /'
    exit 0
  fi
  if [ "$now" -ge "$deadline" ]; then
    say "DEADLINE: ${MAX_MIN} min elapsed, still refused. Its reasons:"
    printf '%s\n' "$out" | grep -aE 'FAIL:' | sed 's/^ */  /' | cut -c1-130
    exit 1
  fi
  sleep "$INTERVAL"
done