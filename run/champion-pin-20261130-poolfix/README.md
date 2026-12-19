# Champion pin - 2026-11-30-poolfix (validation window, NOT a promotion)

Frozen copy of the XDMA-fault fix for the **2026-11-30 validation window** (operator grant 20:1x).

| file | sha256 | source |
|---|---|---|
| `rpcw-hip/strata` | `b118f63c450853f29ab4ec32b2011bfecafab573285e498c36ef3e9b1a0d988e` | /mnt/srcds/Strata-wt-helper-ipc/build-poolfix/strata |
| `rpcw-cuda/strata-expert-helper` | `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2` | symlink, same target as the seam pin |

## Provenance

- Worktree /mnt/srcds/Strata-wt-helper-ipc, branch `fixer/pool-zap-vs-copy-20261130` @ `7f68dd9db7`
  (base afb8a50553 = the seam-only carrier on champion source 0c6b2dde97).
- The fix: always-on `ptr_guard_in_pool()` at the three copy boundaries (generate.cpp a_in_one
  + the two batched copy_blobs sites); pool sources staged through the pinned queued ring;
  non-pool sources byte-identical (pool-only staging, the oracle-reviewed narrowing).
- Root cause: bench/fault-va/out/seam-gpu-fault-diagnosis-2026-11-30.md (capture #8, the pool
  VMA, STABLE/locked/THP - no zap; a stale userptr translation on an unregistered pool range).
- Built 2026-11-30 20:27, ninja exit 0 in build-poolfix, ROCm 6.1.0 userspace per machine facts.
  ldd: hipblas/amdhip64 -> /opt/rocm-6.1.0/lib, rocblas -> rocm-gfx906-xnack/lib. 202 checks pass.
- PROVENANCE CORRECTION: the original 20:08 build (da0749c7adf8385554fd8c67e6cb0983fe629f330bd982aaed8366ee25ee657f)
  was UNBOOTABLE - its configure omitted `-DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF` (the box's
  DFlash runtime flags per AGENTS.md), so the engine aborted with "dflash2: rebuild with
  -DSTRATA_ENABLE_DFLASH2=ON". The rebuild from the same branch HEAD 7f68dd9db7 added those flags and is
  the pinned sha above. See bench/fault-va/out/seam-gpu-fault-diagnosis-2026-11-30.md section 10.
