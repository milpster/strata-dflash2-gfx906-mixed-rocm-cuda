# Champion pin — 2026-11-28 (batch-4 fault fix, approved commit)

Frozen copies of the engine and helper for the champion promotion prepared on 2026-11-28.

| file | sha256 | source |
|---|---|---|
| `strata-engine` | `87d267784ae66fb444bc6fe12efa782219fd27560e995d7989aa40ce84b576b4` | /mnt/srcds/Strata-wt-batch4/build-906/strata |
| `strata-expert-helper-patient` | `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2` | run/staged-fix-pin/strata-expert-helper-patient (unchanged; the helper serving prod and used by every 2026-11-28 window) |

`rpcw-hip/strata` and `rpcw-cuda/strata-expert-helper` are relative symlinks so
`STRATA_PROD_BIN=run/champion-pin-20261128` satisfies the launcher's layout (line 42 and its
existence loop).

## Provenance of the engine

- Worktree `/mnt/srcds/Strata-wt-batch4` (git worktree, detached), HEAD
  `ef5c885ef08b8d1682da5a3ab2cd95d24c27d178` — "[Engine] repair batch 4 F1: the layer-major
  group is bounded by the P4a Dm cap".
- `git status --porcelain -- src include serve` = 0 lines at build time.
- Built 2026-11-28 16:46-16:51 with `bench/fault-va/out/champion-build-batch4.sh`
  (log: `bench/fault-va/out/logs/champion-build-batch4.log`): machine-facts configure
  (`-DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906
  -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0
  -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF -DSTRATA_BUILD_TESTS=ON
  -DCMAKE_BUILD_TYPE=Release`), plus `-DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15
  -isystem /opt/rocm-6.1.0/include"` (without it clang picks gcc-16 libstdc++ and dies on
  `__normal_iterator`) and `-DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP` = the pinned llama.cpp
  checkout already in `Strata-wt-helper-ipc/build-906/_deps` (the sandbox cannot clone;
  the source is at the CMakeLists tag `3cf03257f219afbe7334045ff7c6a06ac68c627d`).
- `ldd` under `LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib`:
  `libhipblas.so.2` and `libamdhip64.so.6` -> /opt/rocm-6.1.0/lib,
  `librocblas.so.4` -> /home/srcds/rocm-gfx906-xnack/lib, 0 `not found`.
- Strings: `STRATA_STAGE_TRIM` 3, `STRATA_REFILL_STAGE_ALL` 1,
  `STRATA_SESSION_RESTORE_PINNED` 3, `STRATA_GEN_ANCHOR` 7, `STATE_HASH at=` present;
  batch-5's `decode_timing_on` **absent** (0) — the binary is the batch-4 tree, not the
  16:22 build-906 artifact.

## Not committed

The two binaries are runtime artifacts under `run/` (~100 MB); as with `run/staged-fix-pin`, only
this README and `SHA256SUMS` are committed. `sha256sum -c SHA256SUMS` in this directory is the
check that the on-disk copies are the pinned ones.

## Why this copy exists (the dispatched artifact was gone)

The dispatch named `2cede6a2c204ea3a…` at `Strata-wt-helper-ipc/build-906/strata` with HEAD
`ef5c885ef0`. At execution time that path held
`df78f580f92763e287e61b99ec50fee93f6581b55c0077df3cad5d3ba02a6178`, rebuilt 16:22:21 from
`ef5c885e` **plus the then-uncommitted batch-5 decode-timing code** (lake HEAD moved to
`4336e9bded` at 16:30:16; the file contains batch-5 strings). The sibling lane reached the same
finding (`bench/fault-va/out/combined-2026-11-28/build-batch4.sh` header). No copy of
`2cede6a2` exists anywhere on this box (searched /mnt, /home, /opt, /var/tmp).

So the engine here is a **fresh build of the approved commit** whose provenance is exactly
`ef5c885e` and nothing after it. Its sha differs from `2cede6a2` by construction: a rebuild is not
byte-reproducible across build directories. **The approval record must therefore name this sha
(`87d26778…`) before the promotion boots it** — the runbook's gate 0 refuses until it does.
