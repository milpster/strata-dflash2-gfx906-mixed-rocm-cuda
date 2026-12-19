# seam re-pin, 2026-11-29 - prepared materials (CPU only, no boots)

Prepared by the fixer lane. Nothing here was booted; :8009 kept serving the champion
(champion-pin-20261129, engine pid 811706, sha 6bb8a506) the whole time.

## Files

| file | what |
|---|---|
| run/champion-pin-20261129-seam/rpcw-hip/strata | engine 4eac3718 (copy of the built branch binary) |
| run/champion-pin-20261129-seam/rpcw-cuda/strata-expert-helper | champion patient helper symlink, 9d16742d |
| run/champion-pin-20261129-seam/SHA256 | the engine sha (the pin's pattern) |
| run/champion-pin-20261129-seam/SHA256SUMS | engine + helper, `sha256sum -c` clean |
| run/champion-pin-20261129-seam/ROLLBACK.txt | the two one-boot ways back |
| prod-config-champion-20261129-seam.json | champion config with ONLY `exe` repointed |
| make_prod_config_seam.py | writes and asserts that config (single allowed delta) |
| sanity_row_seam.sh | the standing dec144k cold+warm sanity row, in place, for the parent window |

## Boot (parent window; not run here)

```sh
STRATA_PROD_TREE=/mnt/srcds/Strata \
STRATA_PROD_WORK=/mnt/srcds/Strata/run/port0218-server \
STRATA_PROD_BIN=/mnt/srcds/Strata/run/champion-pin-20261129-seam \
STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261129-seam.json \
STRATA_PROD_HELPER_FILL_MIB=7500 \
bash /mnt/srcds/Strata/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
```

Then verify the engine sha from `/proc/<pid>/exe` (must be 4eac3718...), the helper fill cap
(7500) and health, then run the row:

```sh
bash /mnt/srcds/Strata/bench/fault-va/out/seam-repin-2026-11-29/sanity_row_seam.sh seam1
```

The row refuses unless the serving engine is the pinned 4eac3718 and the config points at the
seam pin. Judge it against the round-3 band (read 537-586 tok/s, event-free wall 266-306 s).

## Config delta

`diff prod-config-champion-20261129.json prod-config-champion-20261129-seam.json` is one line:
`exe` champion-pin-20261129 -> champion-pin-20261129-seam. Env, args, port, sampling, log,
helper sockets, budget all byte-identical (COLD_FILL=3, POOL_READ_WINDOW=8, RAM_BUDGET_MIB 36864).
