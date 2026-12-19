# STOCK pin - 2026-12-01 - upstream base 54828c7efb

STOCK — never served; the A/B reference only. This binary is NEVER started: prod owns :8009 and
the engine always serves :8009, so a stock engine has no port here. It exists to be measured
against, in a window the operator opens.

| file | sha256 |
|---|---|
| `rpcw-hip/strata` | `c159f56b56dbee365004e99dda8a97584940df770755b84ac094b3279ed858ad` |
| `patches/stock-compat-alignas.patch` | `11cd75baef31a855db59a10969edae7a7bf596aecaeb9b2e5a73a9243068c92d` |
| `patches/stock-compat-gfx906.patch` | `ea29f1dd38d86b2ce652a2a740db0f1145c3f0b04f4e427283b216a2b5ce65ba` |
| `configure_stock_engine.sh` | `34b91a1f989bbf02cd2ae2786c8bc1538d96e275a054137f7a9d03ba163f4fff` |

## Provenance

- Stock source: upstream base `54828c7efbcdf9474697e70922d851f6707f4b32` (2026-11-06) =
  `git merge-base origin/main 7f68dd9db7` (our promoted engine's source commit; the promoted
  lineage is fork-based, so it is NOT an ancestor of origin/main).
  Upstream tip at build time: `8db8753d55850a1e36cf61db19faf8f08fa90f30` (release prep 0.1.71).
- Built in the scratch detached worktree `/mnt/srcds/Strata-wt-stock-54828c7e` (removed after the
  pin), build dir `build-stock-hip`, 2026-12-01 20:39:48 +01:00, ninja exit 0, `-j6`
  (16 cores, ~37 GiB held by the serving prod engine: -j8 was not safe on RAM, see the record).
- Configure (build_stock_engine/configure_stock_engine.sh): `-C tools/mixed_gpu/golden/rpcw-hip.cmake`
  (the frozen champion cache) + machine facts:
  `PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S . -B build-stock-hip -G Ninja
  -C /mnt/srcds/Strata/tools/mixed_gpu/golden/rpcw-hip.cmake -DCMAKE_BUILD_TYPE=Release
  -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906
  -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0
  -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include"
  -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF`
  (the last two are inert on this source: at 54828c7efb DFlash2 is unconditional in CUDA/HIP
  builds, `STRATA_ENABLE_DFLASH2` does not exist yet; both are passed for record only).
- ldd with the runtime env (`LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib`):
  libhipblas.so.2 + libamdhip64.so.6 -> /opt/rocm-6.1.0/lib, librocblas.so.4 ->
  /home/srcds/rocm-gfx906-xnack/lib. Machine-facts identity, byte for byte the same resolution as
  the champion pin. (Without that env both binaries resolve to /opt/rocm-6.4.4: no rpath is
  embedded, same as the champion - the env is the contract, not the pin.)
- Guards (same as tools/mixed_gpu/build_pin.sh): `.hip_fatbin` present, 141 gfx906 strings,
  "prefill mmq:" state line present.

## The two compat patches, and why this is "stock + upstream build fixes"

The base commit does NOT compile with the box's mandatory ROCm 6.1.0 clang 17. Two upstream
commits (both by the upstream maintainer, both landed AFTER the base, both layout-neutral) are
applied to the working tree so the pin is the stock engine it should have been:

1. `80400395096f214a6431f9a3bdaeedf89796be8b` (2026-11-16) "HIP: the expdec int4 staging arrays
   take the aligned-after-declarator form": `__shared__ alignas(16) int4 s_u[...]` is rejected by
   this clang ("'alignas' attribute cannot be applied to types"); same layout, macro form.
2. `65207788706` (2026-11-19) "gfx906 build: the HIP compat layer maps the two stream-priority
   CUDA names": `cudaDeviceGetStreamPriorityRange`/`cudaStreamCreateWithPriority` were unmapped in
   `include/strata/platform/hip_compat/strata_hip.h`.

No engine logic, no kernel, no default is touched by either patch. They are in `patches/` so the
pin is reproducible: apply both to a 54828c7efb worktree and run `configure_stock_engine.sh`.

## NO STOCK HELPER (deviation from the champion pair layout)

Upstream has no `strata-expert-helper`: `git grep strata-expert-helper` is empty at 54828c7efb AND
at the upstream tip 8db8753d55; the CUDA expert-helper sidecar is a feature of our fork only
(present at 7f68dd9db7). There is therefore no `rpcw-cuda/` directory here: a stock helper cannot
be built because it does not exist upstream. Any mixed-tuple A/B leg must pair this stock engine
with the champion helper binary by its own sha (champion-pin-20261130-poolfix
`rpcw-cuda/strata-expert-helper`, sha256 `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2`),
and the stock engine does not know that sidecar's protocol - see the limits in
bench/fault-va/out/stock-build-2026-12-01.md.

## Use

Same driver protocol, same-day window, the sha-guarded ledger
(`bench/ab-v21.../rpcwprof/records.py`, `records.json`) arbitrates. Every leg records tps AND the
memory cost (max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib). This binary is
never promoted and never served.
