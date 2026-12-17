# Candidate pin - 2026-12-01-upstream-ports (G0 build of the port branch, NOT a promotion)

Build of the upstream-port campaign branch, frozen as a candidate pin for the parent's
validation windows (G0 only here: CPU compile + identity checks; no boots, no GPU,
no :8009, no trial config - the R2 config is the parent's window).

| file | sha256 | source |
|---|---|---|
| `rpcw-hip/strata` | `6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c` | /mnt/srcds/Strata-wt-helper-ipc/build-ports/strata (built 2026-12-01 00:29) |
| `rpcw-cuda/strata-expert-helper` | `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2` | symlink, same target as the champion pin (NOT rebuilt - the port branch touches no CUDA file) |

## Provenance

- Worktree /mnt/srcds/Strata-wt-helper-ipc, branch `fixer/upstream-ports-20261130` @
  `dcc35064f4`, based on the carrier `7f68dd9db7` (= afb8a50553 + the 5 poolfix commits =
  the promoted champion's source). Engine files (src/, include/, metal/, sycl/) are
  byte-identical to the carrier - the port legs touch only serve/, setup.py, tools/.
- Commits (old..new): f16b07b3cd P0 seam server.py (bc168f6c31 delta, 4 files);
  9d86385127 #4759 stalled peer (99b1b27b18); 65979ff786 #7060 READY wait (89ef8456aa,
  after 99b1); 547469c031 #5573 early-end STOP proc0 guard (cb275901bb, hand-union blk 3370);
  7d2b228192 #5924 fit_max_tokens (33cfc83aa8, fit_floor hand-insert);
  041d636a64 6520778870 #6246 verified-equivalent (note-only, defines already live via
  669c9283cc on our lineage); d4d2d2f301 #4153 gfx906 in setup AMD lists (3b8355b4b4,
  lists hand-unioned pre-gfx1032); dcc35064f4 rollup.
- Build: new dir `build-ports`, machine-facts configure per AGENTS.md + the DFlash2 pair
  `-DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF` (the da0749c7 lesson), ninja exit 0
  for the strata target (79/79), ROCm 6.1.0 userspace. build-poolfix untouched.
- CONFIGURE DEVIATION (recorded, matches the champion cache exactly): the parent's command
  as given dies in CMake's HIP compiler-ID step - clang (ROCm 6.1.0) autodetects the newest
  GCC (16, present since 2026-11-20) whose libstdc++ it cannot parse in HIP mode
  (stl_iterator.h incomplete-type error). The champion build-poolfix cache carries the pin
  `CMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem
  /opt/rocm-6.1.0/include`; adding that one -D line made all cache keys identical to the
  champion's (CMAKE_C*/HIP/EXE/SHARED flags, arch, build type, DFLASH switches, ccache).
- ldd identity (machine facts): with the runtime env
  LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib -
  libhipblas.so.2 and libamdhip64.so.6 -> /opt/rocm-6.1.0/lib, librocblas.so.4 ->
  /home/srcds/rocm-gfx906-xnack/lib. Without that env both this binary and the champion's
  build-poolfix/strata fall back to /opt/rocm-6.4.4 (no RPATH in either binary) - identical
  behavior, the env is the gate.
- Build-graph note (not a regression): `ninja -k 0` over all 379 edges fails on exactly two
  CUDA-API test targets - tests/core/dflash_head_bf16_test.cpp, tests/core/dflash_tap_collect_test.cpp
  (raw <cuda_runtime.h> under the HIP compiler; byte-identical to the carrier, and
  build-poolfix never compiled them either - their .dir holds no objects). The engine binary,
  all libs, and every other target compile clean.
- NOT included: any boot, health probe, token completion, gate run, or prod touch. Promotion
  and the trial config (copy of prod-config-champion-20261130-poolfix.json per plan R2) stay
  with the operator/parent.
