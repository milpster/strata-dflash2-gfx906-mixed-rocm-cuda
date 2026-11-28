#!/usr/bin/env bash
# engine_stderr_path.sh - print the file the current prod engine writes its serve lines to.
# Why: the supervisor names it (engine_stderr_log in run/prod-swift15-f16kv-mixed-supervisor.json)
# and the name changes per launcher: logs/engine-prod-staged-fix.log for the staged-fix launcher,
# logs/engine-prod-port0218.log for launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh. A monitor pinned
# to one path logs no serve lines after a boot on the other launcher.
# Fallback when the state file is unreadable: the newest logs/engine-prod*.log.
set -u
ROOT=/mnt/srcds/Strata
p=$(python3 -c 'import json;print(json.load(open("'"$ROOT"'/run/prod-swift15-f16kv-mixed-supervisor.json")).get("engine_stderr_log") or "")' 2>/dev/null)
if [ -n "$p" ] && [ -e "$p" ]; then printf '%s\n' "$p"; exit 0; fi
ls -t "$ROOT"/logs/engine-prod*.log 2>/dev/null | head -1
