#!/usr/bin/env bash
# reval-phase0.sh - pre-flight for the SMALL gate-2 re-validation window (3 boots).
# Read-only: /proc, ps, sha256sum, ldd, df, curl. Starts nothing, stops nothing, touches no GPU.
#   usage: bash bench/fault-va/reval-phase0.sh
# Base runbook: bench/fault-va/out/fault-validation-runbook-2026-11-28.md Phase 0.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
W=bench/fault-va/out/fault-val
mkdir -p "$W/logs"
OUT="$W/logs/reval-phase0.txt"
BIN=/mnt/srcds/Strata-wt-helper-ipc/build-906/strata
PID_SHA=20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db
WORK_SHA=f7cd2f81b2721a2d8dc0905fe31041cafe8d2d9b94e8f544bbb1382cd666d36e
HELPER_SHA=9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2
S=run/prod-swift15-f16kv-mixed-supervisor.json
RC=0
say(){ echo "$*" | tee -a "$OUT"; }
chk(){ # name expected actual
  if [ "$2" = "$3" ]; then say "  OK   $1 = $3"; else say "  FAIL $1 = $3 (want $2)"; RC=1; fi
}
: > "$OUT"
say "=== reval phase0 $(date -Is) ==="

say "--- 0. prod is up, serving and verified (health AND one real completion) ---"
EPID=$(jq -r .engine_pid "$S" 2>/dev/null); HPID=$(jq -r .helper_pid "$S" 2>/dev/null)
GEN=$(jq -r .generation "$S" 2>/dev/null)
curl -fsS -m 5 http://127.0.0.1:8009/health | head -c 200 | tee -a "$OUT"; echo | tee -a "$OUT"
COMP=$(curl -fsS -m 120 -X POST http://127.0.0.1:8009/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"swift-1.5-ud-iq3xxs-managed","messages":[{"role":"user","content":"Reply with the single word: ready"}],"max_tokens":16}' 2>&1)
say "  completion: $(printf '%s' "$COMP" | head -c 300)"
chk "prod engine exe sha" "$PID_SHA" "$(sha256sum /proc/$EPID/exe 2>/dev/null | cut -d' ' -f1)"
chk "prod helper exe sha" "$HELPER_SHA" "$(sha256sum /proc/$HPID/exe 2>/dev/null | cut -d' ' -f1)"
say "  prod exe: $(readlink -f /proc/$EPID/exe 2>/dev/null)  generation=$GEN"
say "  prod engine log: $(jq -r .engine_stderr_log "$S")"

say "--- 1. the arm binary: sha, git HEAD, gates, argv strings ---"
chk "worktree binary sha" "$WORK_SHA" "$(sha256sum "$BIN" | cut -d' ' -f1)"
say "  worktree HEAD: $(git -C /mnt/srcds/Strata-wt-helper-ipc log --oneline -1)"
say "  worktree src/include/tests changes: $(git -C /mnt/srcds/Strata-wt-helper-ipc status --porcelain -- src include tests | wc -l)"
say "  gate strings: REFILL_STAGE_ALL $(strings -a "$BIN" | grep -c STRATA_REFILL_STAGE_ALL), SESSION_RESTORE_PINNED $(strings -a "$BIN" | grep -c STRATA_SESSION_RESTORE_PINNED), PTR_GUARD $(strings -a "$BIN" | grep -c STRATA_PTR_GUARD), HSA_USERPTR_FOR_PAGED_MEM $(strings -a "$BIN" | grep -c HSA_USERPTR_FOR_PAGED_MEM)"

say "--- 2. G5 ldd under the launcher's LD_LIBRARY_PATH ---"
LDD=$(LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib ldd "$BIN")
printf '%s\n' "$LDD" | grep -E 'hipblas|amdhip64|rocblas|rocsolver|comgr|hsa-runtime64' | tee -a "$OUT"
BAD=$(printf '%s\n' "$LDD" | grep -E 'hipblas|amdhip64|rocblas' | grep -vE '/opt/rocm-6.1.0/lib|/home/srcds/rocm-gfx906-xnack/lib' | wc -l)
if [ "$BAD" -eq 0 ]; then say "  OK   G5: every hip lib resolves to 6.1.0/xnack"; else say "  FAIL G5: $BAD lib(s) resolve elsewhere"; RC=1; fi
for want in 'libhipblas.so.2 => /opt/rocm-6.1.0/lib' 'libamdhip64.so.6 => /opt/rocm-6.1.0/lib' 'librocblas.so.4 => /home/srcds/rocm-gfx906-xnack/lib'; do
  printf '%s\n' "$LDD" | grep -q "$want" && say "  OK   $want" || { say "  FAIL $want"; RC=1; }
done

say "--- 3. derived configs (D1 included) ---"
for f in prod-config-staged-fix-faultval-work.json prod-config-staged-fix-faultval-pin.json prod-config-staged-fix-20261127.json; do
  say "  $(sha256sum "$f")"
done
say "  work exe: $(jq -r .exe prod-config-staged-fix-faultval-work.json)"
chk "work config exe" "$BIN" "$(jq -r .exe prod-config-staged-fix-faultval-work.json)"
say "  work cache dir: $(jq -r '.args as $a | $a[($a|index("--conversation-cache-dir"))+1]' prod-config-staged-fix-faultval-work.json)  disk_mib=$(jq -r '.args as $a | $a[($a|index("--conversation-cache-disk-mib"))+1]' prod-config-staged-fix-faultval-work.json)  slots=$(jq -r '.args as $a | $a[($a|index("--conversation-cache-slots"))+1]' prod-config-staged-fix-faultval-work.json)"
say "  config env HSA_USERPTR_FOR_PAGED_MEM=$(jq -r '.env.HSA_USERPTR_FOR_PAGED_MEM // "ABSENT"' prod-config-staged-fix-faultval-work.json)"

say "--- 4. corpora (pinned inputs) ---"
sha256sum bench/fault-va/out/fault-val/corpus/fv-seed-*.bin bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin 2>&1 | tee -a "$OUT"

say "--- 5. the primed cache (the seeds must already be here) ---"
CACHE=$(jq -r '.args as $a | $a[($a|index("--conversation-cache-dir"))+1]' prod-config-staged-fix-faultval-work.json)
say "  cache=$CACHE files=$(ls -1 "$CACHE" 2>/dev/null | wc -l) size=$(du -sh "$CACHE" 2>/dev/null | cut -f1)"
ls -la --time-style=+%m-%d_%H:%M "$CACHE" 2>/dev/null | sed 's/^/    /' | tee -a "$OUT"

say "--- 6. disk + memory baseline ---"
df -h /mnt/srcds/Strata | tail -1 | tee -a "$OUT"
bash bench/ab-v0210/rpcprof/mem-baseline.sh faultval-reval-pre >/dev/null 2>&1
say "  mem-baseline: $(ls -t bench/ab-v0210/rpcprof/out/mem-faultval-reval-pre-*.txt | head -1)"
grep -aE '^(MemAvailable|SwapFree|Cached):' "$(ls -t bench/ab-v0210/rpcprof/out/mem-faultval-reval-pre-*.txt | head -1)" | sed 's/^/    /' | tee -a "$OUT"

say "--- 7. samplers, game, load, window log sizes ---"
say "  swap-sampler stop file: $([ -e run/swap-sampler.stop ] && echo present || echo ABSENT)"
say "  prod-monitor stop file: $([ -e run/prod-monitor.stop ] && echo present || echo ABSENT)"
ps -eo pid,rss,args | grep -E '[s]wap-sampler|[m]onitor-prod|[p]rod-harness-monitor' | cut -c1-140 | sed 's/^/    /' | tee -a "$OUT"
say "  game: $(ps -eo args | grep -icE 'steam|wine|vkcube' ) matching processes"
say "  loadavg: $(cat /proc/loadavg)"
say "  elog work: $(stat -c '%s bytes' logs/engine-prod-faultval-work.log 2>/dev/null)"
say "  card2 -> $(readlink -f /sys/class/card2 2>/dev/null || readlink -f /sys/class/drm/card2/device)"
say "  card3 -> $(readlink -f /sys/class/drm/card3/device)"
say "=== phase0 rc=$RC ==="
exit $RC
