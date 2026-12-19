# Candidate pin - 2026-12-07 P8 A/B arms (helper-ipc-diet fresh build, NOT a promotion)

Created 2026-12-07 (pre-window, CPU-only) for the P8-4 A/B legs of the consolidated
prod-down window (consolidated-window-order-20261207.md): the fresh hc_persist build +
the champion helper. The window's arms boot it through the proven tps-leg route (own
boot, /proc identity assertion, response-sha exact match) - never the prod launcher,
never a promotion; the operator decides every promotion.

| sha256 | file | source |
|---|---|---|
| 37963ec2d8584560... | rpcw-hip/strata | /mnt/srcds/Strata-wt-helper-ipc/build-906/strata (helper-ipc-diet fresh build) |
| 9d16742d5f30e9c1... | rpcw-cuda/strata-expert-helper | run/candidate-pin-20261201-upstream-ports (the champion helper) |
