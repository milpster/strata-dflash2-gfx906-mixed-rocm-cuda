# Staged-fill fix pin

Frozen copies of the engine and helper promoted on 2026-11-27.

- `strata-engine` = /mnt/srcds/Strata-wt-helper-ipc/build-906/strata, sha256 20b86c87...
- `strata-expert-helper-patient` = run/fsclamp-bin/rpcw-cuda/strata-expert-helper-patient, 9d16742d...
- `rpcw-hip/strata` and `rpcw-cuda/strata-expert-helper` are relative symlinks so
  `STRATA_PROD_BIN=run/staged-fix-pin` satisfies the launcher's layout.

Not committed: these are runtime binaries under run/ (~100 MB). The armed config and this note's
counterpart live at `run/staged-fix-pin/PROMOTION-PLAN.md`; the config is
`prod-config-staged-fix-20261127.json` in the repo root.

Boot instructions, identity checks and evidence: see PROMOTION-PLAN.md.
