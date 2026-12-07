# The anchorfix-k1 promotion (2026-12-09, ~19:37Z boot, promoted on the PASS battery)

Operator pre-decision 2026-12-09 (verbatim): "yes run that one last item, but already mark
lent1 for promotion to champion/prod". Executed as pre-decided on the PASS verification
battery (bench/fault-va/out/apply-window-20261209-battery/ - 5a-5f all behavioral gates
PASS; the two honest 5e measurement notes are recorded there and in CHAMPION.md).

The promoted tuple:
- Engine 76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba,
  run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata (the worktree build-906-k1; one
  binary: the anchor-mount fix + STRATA_COLD_FILL_LEND_K=1).
- Helper 9d16742d (byte-identical copy), run/candidate-pin-20261209-anchorfix-k1/rpcw-cuda/.
- Config prod-config-20261208-park-gain-60000-ram-2048-armed.json (park-gain 60000,
  ram-mib 2048, exe -> the pin; env STRATA_GEN_ANCHOR=1 + MIN_TOKENS=16384).
- Boot: the sha-guarded armed launcher (the booted path); the standing launcher's
  BIN/CONFIG defaults repointed at promotion so a bare boot lands on this tuple.

Chain of record: the plan bench/fault-va/out/apply-window-plan-20261208.md -> the parent
verification + the fix's own oracle review APPROVED (journaled 04:5x) -> the window boot +
identity + real completion (boot-identity.txt) -> the battery + adjudication
(battery-results.md) -> this promotion (CHAMPION.md, CHAMPION.json, the launcher).

Rollback (one boot, absolute paths): stop-prod.sh then
STRATA_PROD_BIN=/mnt/srcds/Strata/run/candidate-pin-20261201-upstream-ports
STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261201-ports.json
STRATA_PROD_HELPER_FILL_MIB=7500 setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
