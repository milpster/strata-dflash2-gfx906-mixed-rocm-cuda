# Castagna P1 + P5 lane report — 2026-12-02

Branch `fixer/castagna-p1-p5-20261202` (from `fixer/residual-separating-20261128`). Two commits, not pushed.
Plan: `bench/fault-va/out/castagna-adoption-plan-2026-12-02.md` §3 P1 (lines 98-145) and §3 P5 (lines 146-175).
Code + parity guards + CPU-only builds only: no boots, no GPU work, no `:8009` touch.

## Verdict in one table

| item | outcome | why |
|---|---|---|
| P1 deltas 1-3 (act-in-smem, flat grid, LPR/RG) | **LANDED**, gated, default off | four gates, each independent; the release path is untouched by construction |
| P1 delta 4 (DEDUP) | **BLOCKED** | needs `moe-vec.cu`; not on disk (`find /` finds nothing) |
| P1 delta 5 (DEC_KS) | **BLOCKED** | same; also changes the reduction order, so its bound is not derivable from the plan text alone |
| P1 parity guard | **BUILT on CUDA and HIP**, not run | running it launches kernels: GPU work the operator's occupancy forbids |
| P5 last-verify chunk | **NOT LANDED — premise does not hold in this tree** | no prefill graph capture exists to reuse (§P5 below) |
| **P1 reachability into prod** | **BLOCKER FOR THE A/B AS WRITTEN** | prod's live binary carries **0** `ds4::gguf::iq` symbols (§Scope) |

## Scope: P1's kernels are not in the prod binary

This decides what the parent's A/B window can even measure, so it is first.

| evidence | finding |
|---|---|
| `ps -o args -p 4092553` (engine_pid in `run/prod-swift15-f16kv-mixed-supervisor.json`) | prod runs `run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata --serve --pack /mnt/srcds/ai/iq3xxs-ud --native /mnt/srcds/ai/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf` — **Qwen3.8-Flash-Next**, not DeepSeek-V4.1 |
| `nm -C <that binary> | grep -c 'ds4::gguf::iq'` | **0** |
| `nm -C <that binary> | grep -c native_expert_grouped` | **12** (the Qwen expert path) |
| `CMakeLists.txt:1356` | `if(STRATA_BUILD_DSV41 AND NOT STRATA_HIP_GFX906)` — the dsv41 target is **excluded from the gfx906 backend** |
| `tools/mixed_gpu/golden/rpcw-hip.cmake:135,145` | the box's frozen serving config is `STRATA_BUILD_DSV41=OFF` with `STRATA_HIP_GFX906=ON` |

Consequence: P1 edits `src/dsv41/ds4_iq.cu`, which only the `strata-dsv41` executable compiles, and that executable is
not built by the serving configuration and is not what prod runs. **A P1 A/B on the prod tuple cannot move TG**, so the
plan's keep rule (`>= +2.0% TG at n>=3 same-day`) is not measurable as written. This needs a parent decision; it is not
something this lane may resolve by changing the build.

Two ways forward, both the parent's call: (a) measure P1 on the `strata-dsv41` path in a DeepSeek-V4.1 boot, which is a
different tuple from prod and so not the campaign's comparable legs; or (b) re-scope S1 to the Qwen expert kernels
(`src/kernels/cuda/iq_kernels.cu`, `native_expert_grouped`, which **is** in prod) and re-derive the deltas there.

## P1 — what landed

File `src/dsv41/ds4_iq.cu` (+ `ds4_iq.cuh` for the declarations). The four landed deltas are one experimental kernel pair,
`moe_x_gu_kernel<T,NE>` / `moe_x_dn_kernel<T,NE>`, behind `STRATA_DS4_MOE_EXP=1` (configure option, **OFF**).

| gate | effect | default |
|---|---|---|
| `STRATA_DS4_MOE_ACT_SMEM` | the pass's activation row (int8 codes + F32 scales) staged once a block in shared memory instead of re-read from global by every warp (delta 1) | 0 |
| `STRATA_DS4_MOE_FLAT` | 1-D item grid (blockIdx.x an item, resident-block loop) instead of the 2-D (tile, group) grid (delta 2) | 0 |
| `STRATA_DS4_MOE_LPR=N` | rows a warp; 0 = the type's own `kGuRW`/`kDnRW` (delta 3) | 0 |
| `STRATA_DS4_MOE_RG=N` | warps a block; 0 = `kWarps` (delta 3) | 0 |
| `STRATA_DS4_MOE_DEDUP` | read, reported once, **ignored** — not landed | 0 |
| `STRATA_DS4_MOE_DEC_KS` | read, reported once, **ignored** — not landed | 0 |

Default path byte-identical, by construction and not by measurement: without `STRATA_DS4_MOE_EXP` the device code is the
release's (the whole block is `#if`-ed out); with it and every gate zero, `moe_x_launch` returns false and the release
`gate_up_kernel`/`down_kernel` run. The not-landed gates report and are zeroed, so an A/B cannot read a silently dropped
gate as a measured zero.

Where the plan's delta text was not enough, I did not guess. ACT_SMEM is taken only for a pass of one entry (`NE == 1`,
the decode case it targets): the shared staging is per (block, pass), so a window pass of several entries would restage
per entry and the entry's activation row differs, which the plan text does not describe. A window keeps the release
kernel and says so once.

## P1 — the parity guard

New `src/kernels/iq_moe_decode_parity.cpp`, on the `native_expert_parity` / `hc_persist_parity` pattern: the **same
`Args` and the same bytes** to the release kernels and then to each delta, real decode geometry (n_embd 5120, n_ff 2304),
plan-routed and group-routed sets, a pass of one entry and of four, twelve expert types.

| delta | contract | why |
|---|---|---|
| flat | **bitwise** h and part | moves (group, tile) between grid dimensions; the reduction tree is unchanged |
| act_smem | **bitwise** h and part | moves the same bytes from global to shared; same lanes, same tree |
| flat+act_smem | **bitwise** | the two together |
| lpr=2, lpr=4, rg=4, rg=2 | **1e-4** relative to the reference tensor's largest magnitude | lanes a row spans change, so the tree and its rounding change (the plan's F4) |

The run is deferred: it launches kernels, which is GPU work. Build evidence only, below.

## P5 — why nothing landed

The plan's premise ("the last prompt chunk gets the shape of a verify batch, so the first speculative step reuses a ready
graph") does not hold in this tree. Three independent checks:

| check | result |
|---|---|
| `grep -c 'cudaStreamBeginCapture\|cudaGraphExec_t' src/prefill/prefill.cpp` | **0** |
| `grep -rl 'cudaStreamBeginCapture' src/prefill/` | **no file** |
| graph capture exists only in `verify.cpp`, `mtp.cpp`, `dflash2.cpp`, `dflash_runtime.cpp`, `session.cpp`, `graph.cpp`, `q36_engine.cu`, `split/src/engine_common.cu` | the prompt path captures no graph, so there is no chunk-shaped graph key to reuse |
| also referencing `cudaStreamBeginCapture`: 13 in `src/kernels/` (`decode_cluster`, `dflash2`, `elementwise`, `gr`, `kv_window`, `mmvf_rows`, `native_grouped`, `pdl`, `ple`, `qsa`, `sampler`, `shared_expert` `_parity.cpp` and `router_chain_bench.cpp`) plus `src/core/dflash2_launch_bench.cu` = 14 parity/bench files, and `tests/core/host_graph_launch_test.cu` | none is in the prompt path, so the conclusion is unaffected |

The keep-whole rule that exists is narrower than P5, and it is inert on the default path. `equal_chunk`
(`src/program/generate.cpp:10917-10924`) is gated on `STRATA_PREFILL_EQUAL` — opt-in, PR #693, off by default — so with
the gate unset the lambda returns `request_chunk`'s plain value. Where it is armed it is a **keep-whole** rule: it
returns `plain` when the last chunk is below `stream_all_min_tokens()` (1024), i.e. it declines to equalise a short tail.
It does **not** reshape the last chunk to a verify-batch shape, which is what P5 asks for, and **no path in this tree
reshapes the last chunk to a verify batch.** So the premise's graph half is structurally absent (the prompt path captures
no graphs), and a last-chunk reshape would carry the arithmetic-changing risk with none of the graph saving: P5 not
landed was the right call. Per the plan's own rule (a point that proves infeasible is reported with the exact lines,
never forced into a different design), no code was written and no gate was added.

Also corrected: the plan cites `generate.cpp:1859 / 3056 / 11156` as "the last-chunk rules". Those lines are
`file_tier_activity`'s `/proc/self/io` reader, `pcie_frac_for_gbps`, and the VRAM-option builder. The real sites are
`generate.cpp:10910` (`request_chunk`), `10925` (`equal_chunk`), `10938` (`planned_chunk`), `23836`.

## Build evidence

Every command CPU-only. No engine binary was linked, so there is no `ldd` to report (see the note under the table).

| # | command | exit | what it establishes |
|---|---|---|---|
| 1 | `cmake -S . -B build-cast-cuda -G Ninja -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_DS4_MOE_EXP=ON -DCMAKE_BUILD_TYPE=Release` | **0** | CUDA configure of the dsv41 path |
| 2 | `ninja -C build-cast-cuda ds4_iq_test` | **0** | `ds4_iq.cu` compiles with the experimental block on CUDA |
| 3 | `ninja -C build-cast-cuda iq_moe_decode_parity` | **0** | the guard compiles and links on CUDA |
| 4 | `PATH=/opt/rocm-6.1.0/bin:$PATH CC=gcc-15 CXX=g++-15 cmake -S . -B build-cast-hip -G Ninja -DSTRATA_ENABLE_HIP=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_DS4_MOE_EXP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_FLAGS="-I<overlay> --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -Xcompiler -fPIC"` | **0** | HIP configure of the dsv41 path |
| 5 | `ninja -C build-cast-hip ds4_iq_test` | **0** | the **HIP branch** of `ds4_iq.cu` compiles; artifact `build-cast-hip/CMakeFiles/ds4_iq_test.dir/src/dsv41/ds4_iq.cu.o`, 14,861,312 bytes |
| 6 | `ninja -C build-cast-hip iq_moe_decode_parity` | **0** | the guard compiles and links on HIP |
| 7 | `PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S . -B build-cast-906 -G Ninja -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0` | **0** | the recorded gfx906 configure (with `CC/CXX=gcc-15`) succeeds — but it has **no dsv41 target**, so it compiles none of my code |

Three build-environment findings the parent should carry:

1. **ROCm 6.1.0's clang 17 cannot parse this box's GCC 16 libstdc++.** Any HIP configure fails at
   `enable_language(HIP)` with `stl_iterator.h` / `__normal_iterator` errors. Fixed with
   `CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15` and `--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15`. The collision is
   **clang 17's own toolchain selection**: with no `--gcc-install-dir` it takes the newest installed GCC, which is GCC 16
   (`/usr/include/c++/16`, `/usr/lib/gcc/x86_64-linux-gnu/16`), and cannot parse that libstdc++. It is not the `c++`
   alternative — `/usr/bin/c++` resolves to `x86_64-linux-gnu-g++-15` (15.2.0) here, so the frozen
   `golden/rpcw-hip.cmake`'s `/usr/bin/c++` is not the cause; any configure needs `--gcc-install-dir` to keep clang 17
   off GCC 16's headers.
2. **`/usr/include/hip` is HIP 7.1 (`libamdhip64-dev`), and clang 17 picks it over ROCm 6.1.0's.** A 3-line HIP file
   fails identically, so the HIP backend is unbuildable here until the 6.1.0 headers win. `-I/opt/rocm-6.1.0/include` does
   not work (deduplicated against clang's own late-added entry); copying the headers to a fresh path and passing that
   `-I` first does (0 errors).
3. **gfx906 HIP cannot build `ds4_iq.cu` through CMake at all.** `CMakeLists.txt:1356` excludes the dsv41 target when
   `STRATA_HIP_GFX906=ON`, and the standard HIP backend (`cmake/hip_backend.cmake:31`) refuses gfx906. So the HIP build in
   row 5 is gfx1100: it validates the `#if defined(STRATA_USE_HIP)` branch of my code, **not** a gfx906 code object.
   **No gfx906 HIP build of these kernels exists on this branch**, and none can without a CMake change the lane may not make.
   No engine binary was linked, so the expected `ldd` (`libhipblas.so.2`, `libamdhip64.so.6` -> `/opt/rocm-6.1.0/lib`;
   `librocblas.so.4` -> `/home/srcds/rocm-gfx906-xnack/lib`) is **not** verified for this branch.

## What the parent's A/B window must cover

| item | keep rule | note |
|---|---|---|
| P1 (as written) | `>= +2.0%` TG at n>=3 same-day, greedy sha identical (thinking-on soak rows + one cold dec144k row) | **not measurable on the prod tuple**: the binary has no `ds4::gguf::iq` symbols and serves Qwen3.8. Needs the scope decision above first. |
| P1 parity guard | must pass before any leg | build with `-DSTRATA_DS4_MOE_EXP=ON`, run `iq_moe_decode_parity` on a card: flat and act_smem bitwise, lpr/rg within 1e-4 |
| P1 gfx906 evidence | must exist before a gfx906 leg | currently absent (finding 3); the leg would be measuring a build that cannot be produced |
| P5 | TTFT `>= 1%` down, pp2048 within `-0.5%` on the cold row | **no code to measure**; the premise does not hold |

## Limits of this report

Everything above is static or build evidence. No kernel was executed, no leg was run, no `ldd` was taken from a linked
engine, and the 80k-infill sha was not computed — the operator occupies the GPUs. The parity contracts (bitwise for
flat/act_smem, 1e-4 for lpr/rg) are the plan's claims about summation order, argued from the code, **not yet observed**.

## Provenance

Oracle review of this report: verdict **SOUND** — the landed work and the escalation's facts were verified. Two wording
corrections were folded by this commit: finding 1 now names clang 17's newest-installed-GCC selection as the collision
(`/usr/bin/c++` resolves to `x86_64-linux-gnu-g++-15` 15.2.0 here, GCC 16 is separately installed, and the "drift since
11-06" framing is dropped as unverifiable), and the P5 paragraph no longer claims the second half is implemented —
`equal_chunk` is `STRATA_PREFILL_EQUAL`-gated (inert by default) and keeps a short tail whole without reshaping it to a
verify batch, which no path in this tree does. Two nits also folded: the parity test's skip message now names
`STRATA_DS4_MOE_EXP`, and the capture-files list notes the 14 parity/bench files (none in the prompt path). No code
behaviour changed.
