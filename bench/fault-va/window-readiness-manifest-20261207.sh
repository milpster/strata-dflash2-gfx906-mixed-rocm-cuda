#!/usr/bin/env bash
# window-readiness-manifest-20261207.sh - the one-pass go/no-go check the window opener runs.
# Verifies every pinned artifact the consolidated prod-down window needs (consolidated-window-order-20261207.md):
# existence + the three digest gates + prod health. Read-only; boots nothing; touches nothing.
set -u
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ok=0; bad=0
chk(){ if [ -e "$2" ]; then ok=$((ok+1)); echo "  OK  $1"; else bad=$((bad+1)); echo "  MISS $1 -> $2"; fi; }
echo "=== THE WINDOW-READINESS MANIFEST CHECK ==="
# stop/restore
chk "stop-prod.sh" stop-prod.sh
chk "stop-all.sh" stop-all.sh
chk "the pair-supervisor state file" run/prod-swift15-f16kv-mixed-supervisor.json
chk "the anchor-armed restore launcher" launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh
# P8 legs
chk "the fused_gr bench binary" /mnt/srcds/Strata-wt-helper-ipc/build-906/fused_gr_bench
chk "the p8ab pin dir (engine)" run/candidate-pin-20261207-p8ab/rpcw-hip/strata
chk "the p8ab pin dir (helper)" run/candidate-pin-20261207-p8ab/rpcw-cuda/strata-expert-helper
chk "the P8-5 soak script" bench/fault-va/out/p8-hc-persist-soak-20261207.py
chk "the P8-4 arm bootcfg (on)" bench/fault-va/out/gpu-window-20261207/bootcfg/p8ab-hc-persist-on-boot.json
chk "the P8-4 arm bootcfg (off)" bench/fault-va/out/gpu-window-20261207/bootcfg/p8ab-hc-persist-off-boot.json
# P3 leg
chk "the router_chain_bench binary" /mnt/srcds/Strata-wt-helper-ipc/build-906/router_chain_bench
# W2 legs
chk "the W2 corpus (pp239k)" bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/pp239k.ctx323200.bin
chk "the W2 arm-1 config (W8-A-pp-r0.json)" bench/fault-va/out/diag/configs/W8-A-pp-r0.json
chk "the W2 leg-2 body builder" bench/fault-va/w2_leg2_body_20261207.py
chk "the diag_boot harness" bench/fault-va/diag_boot.sh
chk "the argv-proof logiccheck (tracked)" bench/fault-va/diag-logiccheck-argv-proof-20261207.sh
# F5 legs
chk "the 20-prompt set (set.ids.json)" data/quant_quality/v1/set.ids.json
chk "the F5 arm config spec1" bench/fault-va/out/f5-s0spine-configs/f5-arm-spec1.json
chk "the F5 arm config spec4" bench/fault-va/out/f5-s0spine-configs/f5-arm-spec4.json
chk "the F5 arm config spec8" bench/fault-va/out/f5-s0spine-configs/f5-arm-spec8.json
chk "quant_quality.py (the firing vehicle)" tools/quant_quality.py
# the digest gates
echo "=== the digest gates ==="
fail=0
e=$(sha256sum run/candidate-pin-20261207-p8ab/rpcw-hip/strata | awk '{print substr($1,1,16)}')
h=$(sha256sum run/candidate-pin-20261207-p8ab/rpcw-cuda/strata-expert-helper | awk '{print substr($1,1,16)}')
c=$(sha256sum bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/pp239k.ctx323200.bin | awk '{print substr($1,1,8)}')
[ "$e" = "37963ec2d8584560" ] && echo "  OK  pin engine $e" || { echo "  MISMATCH pin engine $e (want 37963ec2d8584560)"; fail=1; }
[ "$h" = "9d16742d5f30e9c1" ] && echo "  OK  pin helper $h" || { echo "  MISMATCH pin helper $h (want 9d16742d5f30e9c1)"; fail=1; }
[ "$c" = "210b16b3" ] && echo "  OK  W2 corpus $c" || { echo "  MISMATCH W2 corpus $c (want 210b16b3)"; fail=1; }
# prod health
echo "=== prod health ==="
code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8009/health || echo 000)
echo "  health: $code"
echo
echo "MANIFEST: $ok present, $bad missing, digest failures $fail, health $code"
[ "$bad" -eq 0 ] && [ "$fail" -eq 0 ] && echo "VERDICT: READY" || echo "VERDICT: NOT READY"
exit $(( bad + fail ))
