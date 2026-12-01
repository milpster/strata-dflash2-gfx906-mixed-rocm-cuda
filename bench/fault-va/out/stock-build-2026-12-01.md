# Stock reference engine build, 2026-12-01 (build + pin + record only)

Operator order: a STOCK (unmodified upstream) engine binary, pinned and recorded, so benchmark
results can be compared against stock with maximum comparability. Nothing was booted, no leg was
run, nothing was pushed, prod (:8009) was not touched, and no tracked file of the live tree or of
the port worktree was edited.

| item | value |
|---|---|
| stock source sha | `54828c7efbcdf9474697e70922d851f6707f4b32` (2026-11-06) |
| upstream tip at build time | `8db8753d55850a1e36cf61db19faf8f08fa90f30` (release prep 0.1.71) |
| how the stock sha was chosen | `git merge-base origin/main 7f68dd9db7`; 7f68dd9db7 (our promoted engine's source) is NOT an ancestor of origin/main, so the merge-base is the upstream commit our lineage sits on |
| build worktree | `/mnt/srcds/Strata-wt-stock-54828c7e` (detached, removed after pinning) |
| build dir | `build-stock-hip` (Ninja, Release) |
| ninja | exit 0, 2026-12-01T20:39:48+01:00, `-j6` |
| binary | `rpcw-hip/strata`, 45.8 MiB, sha256 `c159f56b56dbee365004e99dda8a97584940df770755b84ac094b3279ed858ad` |
| pin | `run/stock-pin-20261201-54828c7e/` |
| build log | `run/stock-pin-20261201-54828c7e/logs/build-stock-hip-build.log` (gitignored, kept on disk) |

## Configure

Golden champion cache + the AGENTS.md machine-facts line:

```
PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S . -B build-stock-hip -G Ninja \
  -C /mnt/srcds/Strata/tools/mixed_gpu/golden/rpcw-hip.cmake \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
  -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include" \
  -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF
```

Two additions to the literal machine-facts line, both taken from the champion build's own
CMakeCache and required here:

- `CMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include"`
  - without it ROCm 6.1 clang 17 picks the host GCC 16 headers and the HIP compiler check itself
    fails (`'alignas' attribute cannot be applied to types` inside libstdc++), configure exit 1.
- `-C tools/mixed_gpu/golden/rpcw-hip.cmake` - the frozen champion option set (GGML_NATIVE=ON,
  GGML_AVX* already forced OFF by CMakeLists in the gfx906 path, STRATA_MMQ_KQUANTS=ON,
  STRATA_Q6K_EXPERTS=ON, STRATA_NATIVE_EXPERTS=ON, STRATA_AMD_COMMUNITY_TUNING=ON,
  STRATA_WINDOW_MAX_T=auto, STRATA_ENABLE_CUDA=ON / STRATA_ENABLE_HIP=OFF - the gfx906 HIP build
  takes the CUDA branch, per the golden file's own note).
- `-DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF` are INERT at this source sha:
  `STRATA_ENABLE_DFLASH2` does not exist yet (no option, no "not used" warning via -C) and DFlash2
  is compiled unconditionally (`target_compile_definitions(strata_core PUBLIC STRATA_HAVE_DFLASH2=1)`).
  Passed anyway because the machine facts name them and the record should match the champion line.

## Two upstream compat patches were required (the base does not compile as-is)

The base commit fails to build with the box's mandated ROCm 6.1.0 clang 17. Both failures are
fixed by upstream commits that landed after the base; both are layout-neutral and touch no engine
logic. They are applied to the worktree (HEAD stayed at the stock sha, no commit) and kept in the
pin as `patches/`:

| patch | what | failure without it |
|---|---|---|
| `80400395096f214a6431f9a3bdaeedf89796be8b` (2026-11-16) | expdec int4 staging arrays take the aligned-after-declarator macro form | `__shared__ alignas(16) int4 s_u[...]` -> "'alignas' attribute cannot be applied to types" (iq_kernels.cu:2591, :2778) |
| `65207788706` (2026-11-19) | hip_compat maps `cudaDeviceGetStreamPriorityRange` / `cudaStreamCreateWithPriority` | dflash2.cpp:222/:223 undeclared in the HIP shim |

So the pin is "stock 54828c7efb + two upstream build fixes". Nothing else differs.

## Verification

- `ninja` exit 0, `[335/335] Linking HIP executable strata`.
- Guards from tools/mixed_gpu/build_pin.sh: `.hip_fatbin` present, 141 `gfx906` strings,
  `prefill mmq:` state line present.
- ldd with the runtime env `LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib`
  (machine facts): `libhipblas.so.2` + `libamdhip64.so.6` -> `/opt/rocm-6.1.0/lib`,
  `librocblas.so.4` -> `/home/srcds/rocm-gfx906-xnack/lib`, `libhsa-runtime64.so.1` ->
  `/opt/rocm-6.1.0/lib`. Identical resolution to `run/champion-pin-20261130-poolfix/rpcw-hip/strata`
  under the same env. Without the env both binaries resolve to /opt/rocm-6.4.4 (no rpath in either);
  the env is the contract, not the pin.
- The pin's own sha256 was re-checked after the copy: `c159f56b...958ad`.

## Limits and deviations (read before using it in a leg)

1. NO STOCK HELPER. `strata-expert-helper` does not exist upstream: `git grep` is empty at the base
   AND at the upstream tip; the CUDA expert-helper sidecar is a fork feature (present at
   7f68dd9db7). The pin therefore has `rpcw-hip/strata` only - there is nothing to put in
   `rpcw-cuda/`. A stock helper cannot be built because it does not exist.
2. Consequence: the stock engine does not know the champion helper's protocol and was never built
   with the layer-split expert path. A mixed-tuple leg (2x Radeon VII engine + RTX 3080 helper)
   CANNOT be run with this binary. The stock pin is comparable for engine-only HIP legs
   (both Radeon VIIs, no helper) and for any tuple a pure upstream 54828c7efb binary can serve.
   The operator decides whether such a tuple is worth a window.
3. `-j6`, not `-j8`: the serving prod engine holds ~37 GiB RSS and the game ~6 GiB, leaving ~4-6 GiB
   available on 64 GiB. The build ran inside a systemd `MemoryMax=16G` scope with `-j6` so a runaway
   compile could never OOM-kill prod. Wall clock 20:23 configure -> 20:39 exit.
4. The binary was NEVER run. No boot, no health probe, no leg. Booting a stock engine is the
   operator's call and would collide with the :8009 rule.
5. The golden `-C` cache belongs to the live tree's tooling (`tools/mixed_gpu/golden/rpcw-hip.cmake`);
   it is not part of the stock commit. It sets `STRATA_PLE_FIXTURE_DIR` to a worktree path, which is
   inert here (STRATA_BUILD_TESTS=OFF, no tests were built or run).

## How future A/B legs use it

- Same driver protocol as every other leg (`ab9_driver.py` / the rpcwprof harness), same-day
  window, one arm per boot; the sha-guarded ledger (`bench/ab-v21.../rpcwprof/records.py`,
  `records.json`) arbitrates - a leg that does not carry this sha256 does not compare.
- The ledger arbitrates on tps; walls and boot-state confounds (swap residue, page cache, game
  running) are named in every report, and every leg tracks its memory cost (max_rss_mib,
  min_avail_mib, max_swap_used_mib, per-card max_vram_mib).
- Pin path for the driver: `run/stock-pin-20261201-54828c7e/rpcw-hip/strata`.
- Nothing about this pin is promotable. It is the reference, not a candidate.
