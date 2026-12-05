# Porting the serving lane onto upstream v0.2.18

Branch `port-0218` in `/mnt/srcds/Strata-wt-0218`, started at the tag `v0.2.18` (commit `7d14a9ab10`).
Source of the fork's content: `/mnt/srcds/Strata-wt-merge-ipc`, branch `merge-helper-ipc-diet`, commit
`564e1dbbea`, read-only. Plan: `docs/PLAN-UPSTREAM-0218.md` (Phases 1 and 2). Nothing here was run on a
GPU; the engine was compiled for gfx906 only, and no process on port 8009 was touched.

## What was ported

| Group | Files | How |
| --- | --- | --- |
| Files only the fork has | 140 (`PORT-MANIFEST.txt`) | copied straight in, `src/` to `engine/src/`, `include/` to `engine/include/`, `sycl/` to `engine/sycl/`, `serve/` to `terminal/serve/` |
| Expert helper's own sources | 3 (`PORT-MANIFEST-HELPER.txt`) | copied to `engine/tools/mixed_gpu/sidecar/`; the plan's 140 did not count them, but the engine needs one of them and the helper target needs two |
| The lane's own test programs | 49 (`PORT-MANIFEST-TESTS.txt`) | copied to `engine/tests/`; `tools-port/lane-tests.py` prints that list from the two trees. Wired in `engine/cmake/strata_lane_tests.cmake` and run (item 3 and Verification) |
| What those programs need but no `add_executable` names | 5 (`PORT-MANIFEST-TESTSUP.txt`) | `tests/core/cuda_runtime.h` (the CPU-only shim `pin_budget.hpp`'s unconditional CUDA include needs) and the four sources of the lane's own deviation harness under `tools/mixed_gpu/p2_measure/` |
| DeepSeek V4.1's remaining pieces | 6 (`PORT-MANIFEST-DSV41.txt`) | its two `.cu` test programs and the two vendored attribution trees (Project Maya, antirez-ds4) |
| Headers both trees have | 30 | 24 applied cleanly with a three-way merge of the fork's difference against v0.2.18; 6 decided by hand |
| Sources both trees have | 37 | 29 applied cleanly; 8 by hand (mtp.cpp, peer_experts.cpp, pinned.cu, q36_engine.cu, iq_kernels.cu, remote_experts.cpp, conversation_cache_test.cpp, verify.hpp side) |
| `engine/src/core/expert_source.cpp` | 1 | hand merge: the fork's difference replayed with a three-way merge (52 of 57 pieces clean, 5 by hand) |
| The server | 10 behaviors | replayed by `tools-port/port-server.py` onto upstream's split server (`server_parts/base.py`, `server_parts/engines.py`, `server.py`) |

Checklist gate: `tools-port/apply-manifest.sh` copies from the manifest and stops if a file is missing in
the fork tree. Re-running it refreshes the copies.

## What is NOT carried, and why

1. **`engine/src/prefill/prefill.cpp` and `engine/src/program/generate.cpp` were left as upstream
   v0.2.18's from 2026-11-22 until the same day's evening.** They are no longer: both files are now a
   three-way merge that carries the lane's behaviour beside upstream's, and the section
   "The decode loop is merged" below replaces this item. The reason the first pass left them - and the
   measurement behind it - is kept there, because it explains why the merge is a merge and not a patch.
2. **The DeepSeek V4.1 engine (`engine/src/dsv41/`, 51 files in the manifest) is now in the build, under
   the fork's own switch and the fork's own guard.** `option(STRATA_BUILD_DSV41 ... OFF)`, and the whole
   block is inside `if(STRATA_BUILD_DSV41 AND NOT STRATA_HIP_GFX906)` - which is how the fork builds it:
   the family needs the vendored EXL3 decode kernels, and a gfx906 card does not get them. Its tests and
   the two vendored attribution trees (`third_party/project-maya`, `third_party/antirez-ds4`) came across
   with `PORT-MANIFEST-DSV41.txt`. One path is this tree's: the fork's `third_party/ggml` include is
   `STRATA_GGML_DIR` here, which is what v0.2.18 uses for the vendored ggml. One file belongs to none of
   the manifests: the two `ds4_tq_test` programs compile `tools/trellis/tqenc.cpp` (the trellis encoder
   and its double reference), so `engine/tools/trellis/tqenc.cpp` and `tqenc.hpp` came across too - the
   plan's 140 does not count them and neither does the DSV41 group.
   *What this means for verification:* a gfx906 build compiles none of it, exactly as the fork's build on
   this card, so nothing in it is proven by this port - it needs a CUDA build, and this box cannot make
   one today (item 5).
3. **The lane's own test programs are wired and run.** `PORT-MANIFEST.txt` covers `src/`, `include/`,
   `sycl/` and `serve/` - the plan's count - so the lane's tests under `tests/` were nobody's: 49
   fork-only `.cpp` files under `tests/` (programs, fixtures and stubs), copied as
   `PORT-MANIFEST-TESTS.txt`. Copying their build blocks wholesale is wrong: the blocks name different
   libraries, and some link with
   `-Wl,--wrap=mmap,mlock,munmap,munlock` (plus `--wrap=pread`) with a `STRATA_RAM_POOL_TEST` define - the
   shims *are* the test, since they answer the syscalls and count them. So each was transplanted with its
   own fork block read, into `engine/cmake/strata_lane_tests.cmake` (included from `CMakeLists.txt` under
   `STRATA_BUILD_TESTS`). `tools-port/lane-test-blocks.py` prints, for every fork test target, the sources
   it compiles and whether this tree has them, its libraries / link options / defines, the option that
   guards it, and whether this tree already builds that name - which matters because a duplicate
   `add_executable` fails the whole configure (CMP0002), not just that program.

   `engine/cmake/strata_lane_tests.cmake` now registers **34 of the lane's test programs**, 25 of them
   added in this pass. With the two opt-ins ON, 33 compile and link (`dflash_head_bf16_test` does not -
   item 7); those 33 make **43 ctest cases** (`native_mlock_test` runs as ten, `ram_pool_test` as two),
   and **39 passed, 2 skipped themselves for want of a device, 2 failed** (that pass's numbers; see the note above).
   The exceptions, with the reason each:

   * `dflash_head_bf16_test` - wired but `EXCLUDE_FROM_ALL`; it does not compile, for a reason that is a
     defect in the **fork**, not in this port (item 7).
   * `dflash_taps_test`, `dflash_rope_parity`, `dflash_load_test`, `dflash_inco_parity` - these compile
     the lane's device-side tap kernels (`src/kernels/cuda/dflash_inco.cu`), and this tree compiles that
     only under `STRATA_ENABLE_DFLASH2`, which is OFF here because the serve path that drives it is in the
     two un-carried files (item 1). The fork reaches them because the lane's runtime is always in its build.
   * the `ds4_*` rule tests (7 programs) - the fork keeps them inside `STRATA_BUILD_DSV41`, and a gfx906
     build of this port keeps that guard off, as the fork's build on this card does. They are ordinary
     host programs that need no DSV41 kernel, so they could be moved out of that guard - a fork-side
     choice, not a port change, so it is left to the operator (Open decisions).
   * the CUDA MMQ tests (`tests/cuda/prefill_mmq_*.cpp`, `tests/hip/prefill_mmq_parity.cpp`) - they test
     the MMQ libraries this port does not wire (item 4).
   * `conversation_snapshot_test`, `conversation_validation_test`, `conversation_transfer_test`,
     `pool_plan_test`, `window_rule_test` - **never owed**: upstream v0.2.18 wires all five itself
     (`cmake/strata_gpu_engine.cmake:485-520` and `cmake/backends/cpu.cmake`), block for block the same as
     the fork's. Adding any of them a second time fails the configure on the duplicate target name, which
     is how this was found - the earlier note here claimed those three were owed, and it was wrong.
4. **The CUDA-only MMQ libraries are not wired** (`strata_mmq`, `strata_mmq_w4a4`, `strata_kq`: the
   `mmq_*.cu`, `moe_mmq.cu`, `moe_ws*.cu`, `ggml_cuda_host.cu` sources). The fork does not build them for
   a HIP card either (`moe_mmq.cu` drops its symbols when `GGML_USE_HIP` is defined), so the gfx906 engine
   is complete without them. On a CUDA build of this port they would be missing.
5. **The expert helper binary was not built here.** The target is wired (see below) and refused under
   `STRATA_HIP_GFX906` with a named reason, exactly as the fork's build does, because the sidecar is
   CUDA-only. It also could not be built in a CUDA configure on this box: `nvcc` 13.1 fails on this
   machine's own headers - `rsqrt` and `rsqrtf` declared in `/usr/include/x86_64-linux-gnu/bits/mathcalls.h`
   (glibc 2.43) clash with CUDA's `crt/math_functions.h`, so even a one-line `.cu` does not compile
   (2026-11-22; no CUDA toolkit other than 13.1 is installed). This is a machine problem, not a port
   problem, and it is worth reporting to whoever maintains the CUDA lane on this box.
6. **Four `engine/sycl/` files were returned to upstream's version.** An earlier merge script of this port
   had edited them by accident (it inserted an `import os` line into the comments of
   `engine/sycl/tools/gpustat.py` and `engine/sycl/tools/migrate.sh`, and touched two of its sources).
   SYCL is not part of this port; upstream's files now stand untouched.
7. **One fork program does not build, and the cause is a defect in the fork, found by this port.**
   `engine/tests/core/cuda_runtime.h` - a 37-line shim added in the fork's `7baf1501c3` on 2026-11-19 so
   the CPU-only `native_mlock_test` can parse `include/strata/core/pin_budget.hpp`, which includes
   `<cuda_runtime.h>` unconditionally - sits in the same directory as `gguf_fixture.hpp`, and the fork's
   blocks for `dflash_head_bf16_test` and `dflash_tap_collect_test` put that directory on the include
   path. A `-I` directory is searched before an `-isystem` one, so the shim shadows
   `include/strata/platform/hip_compat/cuda_runtime.h` - the header that maps the CUDA runtime names onto
   HIP on this card - and `cudaMalloc`, `cudaStream_t` and `cudaMemcpy` are never declared: 37 errors.
   Measured on the fork's tree with the fork's own include order: 37 errors with `-I tests/core`, 0
   without it. And the shim, not this port, is what broke it: the fork's own last gfx906 build of that
   file (`build-mixed-gpu/rpcw-hip-fix16b`, object dated 2026-11-13) records
   `hip_compat/cuda_runtime.h` in its dep file, six days before the shim landed. It is not visible in the
   fork's lane builds because the lane builds the engine, not the test suite.
   *What this port does about it:* `dflash_tap_collect_test` drops `tests/core` from its include path -
   provably nothing to that translation unit (its includes are `strata/core/dflash_tap_collect.hpp`,
   `strata/core/on_device.hpp` and `<cuda_runtime.h>`, and the fork's own gfx906 object lists no file from
   `tests/core`). `dflash_head_bf16_test` genuinely needs `gguf_fixture.hpp` from there, so it is wired as
   the fork wires it and marked `EXCLUDE_FROM_ALL`: the default build stays green, `ninja
   dflash_head_bf16_test` fails visibly, and the two possible repairs - move the shim out of `tests/core`,
   or keep `tests/core` off those two blocks - are the fork maintainer's call, not one to make inside a
   port branch.
8. **Two of upstream v0.2.18's own test targets do not link on a gfx906 configure: `native_moe_gated_test`
   and `prefill_decode_golden`.** Both come from upstream (`cmake/strata_gpu_engine.cmake:1352` and
   `cmake/backends/cuda.cmake:135`) over upstream-only sources (`tests/cuda/native_moe_gated_test.cu`,
   `tests/cuda/prefill_decode_golden.cu`), neither is in the fork, and this port changes nothing near
   them. Their link lines carry no object at all, so the link fails with `undefined symbol: main`: on this
   configure no `.cu` under `tests/cuda/` gets a compile rule (the engine's own `.cu` sources do).
   *Proved inherited, not caused here:* clean tag `v0.2.18` was checked out into a scratch worktree and
   configured on this same card with the same options - its `build.ninja` shows the same two link lines
   with no objects and the same zero rules for `tests/cuda/*.cu` (scratch tree and its build log are
   deleted; this port's build log is `logs-port/default-all-build-1.log`). Consequence for the default
   build claim: `ninja` reaches 566 of 566 targets and fails on these two, and would fail the same way on
   the unmodified tag.

## Deliberate drops

* The fork's stop-race guard and its per-request `_last_done` tracking were **not** re-added to the
  server: upstream 0.2.18 fixed both its own way (the `proc0` guard from #5573, and `_RequestOwned`).
* `STRATA_MTP_BATCH_F16`: upstream 0.2.18 changed the default from the MMQ path to FP16. Upstream's
  default was kept. Anyone comparing a decode number against the fork's production build should know the
  default differs.
* `include/strata/kernels/iq_kernels.hpp` upstream declares `native_expert_i8_*` (a path the fork never
  had); the fork's header declares `native_expert_grouped_q8k` and `native_expert_q8k_supported`. Both
  are now present: upstream's file plus the fork's two declarations.

## Build changes this port makes to upstream's CMake (all default-preserving)

* `STRATA_HAVE_DFLASH2` (upstream's DFlash2 drafter, `src/core/dflash2.cpp` + `src/kernels/cuda/dflash2.cu`)
  was an unconditional definition in v0.2.18. It is an option now, **default ON**, so a default build
  compiles exactly what v0.2.18 compiled. The two sources move into it with `target_sources`, as the
  fork's build does.
* `STRATA_ENABLE_DFLASH2` (the lane's own drafter, `src/kernels/cuda/dflash_inco.cu`,
  `src/core/dflash.{cpp,hpp}`) is a new option, **default OFF**. Turning both ON is refused at configure
  time by name, because a verifier may have exactly one tap producer. Every configure prints
  `DFlash2 runtimes compiled: ...` so the built runtime is never guessed from a flag file.
* `STRATA_BUILD_EXPERT_HELPER` (default OFF) builds the CUDA-only `strata-expert-helper` sidecar; refused
  under `STRATA_HIP_GFX906` with a reason.
* The 14 lane sources the engine needs went into `strata_core` (the RAM arena and the CPU expert pool on
  it) and `strata_engine` (helper client, fallback and eligibility, per-card memory guard, conversation
  cache stream state and disk tier, the lane's drafter, and the helper's frame transport). Before that the
  link of `strata` failed with 20 unresolved names; `tools-port/cmake-lists.py` compares a target's source
  list between the fork's `CMakeLists.txt` and upstream's `engine/cmake/strata_gpu_engine.cmake`.
* `cmake/strata_lane_tests.cmake` is new, included from `CMakeLists.txt` inside the existing
  `if(STRATA_BUILD_TESTS)` - it adds targets, it changes nothing that was already built. Inside it the
  fork's own two opt-ins are kept as the fork has them: `STRATA_BUILD_RAM_POOL_TEST` (**default OFF**, so
  the RAM pool group and its `--wrap` link blocks are compiled only when asked for) and the already
  existing `STRATA_BUILD_CONVERSATION_TESTS` (**default OFF**), which upstream uses for its own
  conversation tests and the fork extends with two more programs. A default configure compiles none of
  those six. One line is this tree's: `find_package(Threads QUIET)`, because here the thread package is
  found under the CPU backends and the conversation block, and the RAM pool blocks link it.

## Configuring on this box (2 x Radeon VII, gfx906)

`sh tools-port/configure-906.sh build-906` - and read its header comment. Two pins are needed and are not
in `AGENTS.md`'s recipe; both are environment adaptations, not port changes:

* `--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15` - clang 17 picks the newest libstdc++ it finds and
  this box has a stray `/usr/include/c++/16` tree with no matching compiler; libstdc++ 16 does not build
  under clang 17.
* `-isystem /opt/rocm-6.1.0/include` - the distro package `libamdhip64-dev` put a newer ROCm's headers in
  `/usr/include/hip`, and they want `__builtin_amdgcn_wavefrontsize`, which clang 17 does not have.

The source directory is `engine/`, not the tree root (v0.2.18 moved the engine build).

## Verification

> The runs in this section are the ones taken **before** the decode loop was merged. They are kept
> as measured. The current numbers - lane suite 47 cases, 100% passed, both DFlash2 pairs - are in
> "The decode loop is merged" below, and the two failures named here are closed.

Run:

* `sh tools-port/configure-906.sh build-906` - clean configure; prints
  `DFlash2 runtimes compiled: upstream (src/core/dflash2.cpp, src/kernels/cuda/dflash2.cu)`.
* `ninja -C build-906 strata` - succeeds. Engine `build-906/strata`, 29.2 MB.
* `ninja -C build-906` (the whole default build, lane options OFF) - 566 targets, and it stops on two of
  **upstream's**: `native_moe_gated_test` and `prefill_decode_golden`, item 8. Everything else, including
  every target this port adds, builds and links (`logs-port/default-all-build-1.log`).
* **The engine's hash is not a content hash.** v0.2.18 stamps the build with the commit it was
  configured from (`git rev-parse --short=9 HEAD`, run at configure time in `cmake/strata_gpu_engine.cmake`),
  so committing and reconfiguring changes the bytes of every binary with no source change. Quote a build
  as the pair (commit, sha256). This port's builds: at `43ff7f30b` the engine was
  `36f8a503b79c19fc66cf88bd6aa3eb6c54e0a61f35d85fb259791bad2aad2848`, then
  `aa3c67a3154c93a33a5466ebf26e0d719a86af54da23876f76b96627c4499375`; reconfigured and rebuilt at
  `84d066665` it is `7d6873e5e435960399dbd5853e62e4e9feb8056ce20a17c5dd0f0f6877a8035c`; at `520532ca5`
  `40c5018813740097a66a1042f4457fea4a185fdae5b587a627c6988c6b7ccdf4`; at `ac71c8dab` (the lane's test
  programs wired, default options) `b634e1471017005c4ff5fe5657487cdd43663675c47bbe41e44dde8a7fa2c076`;
  at `e5651d66b` (the state this branch rests in: default options, everything above wired)
  `4149966aea6c100a5dbbcd3486eb408008b4bbbc7a2bb05af537e36e55a46a9e`.
  `strings` finds the stamped commit inside the binary.
* `ldd build-906/strata` with `LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib`:
  `libhipblas.so.2` and `libamdhip64.so.6` from `/opt/rocm-6.1.0/lib`, `librocblas.so.4` from
  `/home/srcds/rocm-gfx906-xnack/lib` - what `AGENTS.md` says a correct gfx906 link looks like.
* The lane's own tests - reproduce with `sh tools-port/lane-tests.sh build-906` (it configures the two
  opt-ins, builds the lane's programs with `-k 0`, and runs them under `HIP_VISIBLE_DEVICES=-1`). Recorded
  run (`logs-port/lane-tests-build-3.log`, `logs-port/lane-tests-run-3.log`,
  `logs-port/lane-tests-fail-1.log`; `logs-port/` is gitignored by upstream's `*.log` rule, so these are
  on this box, not in the branch). Nothing in the run may touch the cards the serving engine holds, so
  every program runs with both `HIP_VISIBLE_DEVICES=-1` and `CUDA_VISIBLE_DEVICES=-1` set. The result:
  **43 test cases - 39 passed, 2 skipped by the test itself for want of a device, 2 failed** (this pass's numbers; see the note above). The
  two failures are the static text contracts on `src/program/generate.cpp`, the un-carried file (item 1);
  nothing failed that indicates a wrong algorithm or a bad merge.

  | Program | Result | Program | Result |
  | --- | --- | --- | --- |
  | `vram_guard_test` | passed | `ram_pool_test_mock` | passed |
  | `expert_helper_reserve_test` | passed | `ram_pool_test_real_mock` | passed |
  | `expert_helper_arena_cap_test` | passed | `ram_pool_nonlinux_probe` | passed |
  | `arena_pin_ranges_test` | passed | `pool_expert_cache_test` | passed |
  | `conv_cache_knobs_test` | passed | `pool_expert_store_test` | passed |
  | `swapin_depth_test` | passed | `pool_expert_source_adapter_test` | passed |
  | `tail_skip_guard_test` | passed | `bounded_direct_reader_test` | passed |
  | `read_once_test` | passed | `native_mlock_test_*` (10 cases) | passed |
  | `pipeline_chunks_test` | passed | `native_mlock_nonlinux_probe` | passed |
  | `cache_spill_test` | passed | `expert_helper_socket_test` | passed |
  | `dflash_tap_plan_test` | passed | `expert_helper_f32_window_test` | passed |
  | `dflash_policy_test` | passed | `expert_helper_fallback_test` | passed |
  | `dflash_ring_test` | passed | `expert_helper_ownership_test` | passed |
  | `conversation_disk_cache_test` | passed | `helper_microbench` | passed |
  | `dflash_tap_slot_test` | passed | `p2_measure_test` | passed |
  | `expert_helper_candidates_test` | **failed** (below) | `dflash_refusal_test` | **failed** (below) |
  | `dflash_tap_collect_test` | skipped - no device | `dflash_owned_kv_test` | skipped - no device |

  `expert_helper_candidates_test`: its six executed sections - 100 checks over the aligned slot arithmetic,
  the eligibility window, the owner and Hadamard exclusions, the byte budget and its strict CLI parsing,
  and the `STRATA_DISJOINT_ADAPT` precedence - pass, and its 14 checks on the helper's own source pass. Its
  seventh section is a *static text contract*, and 12 of its checks look in `src/program/generate.cpp` for
  the calls that hand rows to the helper (the candidate builder, the budget planner, the MiB-to-bytes
  conversion, the strict `--expert-helper-mib` parse, the socket opt-in). That file is still upstream's, so
  the calls are not there.

  `dflash_refusal_test`: 96 of 112 checks pass - 64 of them call the production predicate, classification
  and host handoff in `dflash_refusal.hpp`, and 19 walk the latch model. The 16 failures are all
  `STATIC` source-text pins on the serve and CLI call sites in `generate.cpp` (the request-scope latch, the
  recovery branch that latches and restores `drafted`, the `ctx_ok` short-circuit, the shared
  `dflash_refusal_is_fatal()` classification). The test prints its own evidence split and labels those
  checks "NOT executed behaviour", so the result is: the rules are right, the call sites are missing.

  Both failures therefore say the same thing as item 1, in the two programs that check for it - which makes
  them the acceptance test for porting `generate.cpp`: `expert_helper_candidates_test`'s 12 and
  `dflash_refusal_test`'s 16 are the count of what that file still owes. **They went green when the file
  was merged (2026-11-22, same day) - that is the closure of this item, not a still-open count.**
* The server's own tests (`terminal/serve`): **the "94 passed, 6 failed" pair this line used to carry is not
  reproducible and only half of it holds.** The 6 is real: `test_dflash_engine_args.py`'s six tests fail on
  every tree because they mock `server.drafting.suggest`, a name no tree defines. The 94 is not:
  `terminal/serve` collected **2218** tests at this note's own commit
  (`43ff7f30bd`) and collects **2198/186 files** today, so 94 cannot be a count of the directory. Nor is it a
  count of the three modules the 2026-12-04 journal attributes to "server tests"
  (`test_server.py` + `test_gpu_roles_server.py` + `test_server_script_mode.py`): those collect 456 and pass
  **456/456** on both the pre-merge baseline and the merged tree today. No invocation on record reproduces
  94 + 6 = 100. Treated as unverified until a log shows the command.
* Measured today, the same command on both trees (`cd terminal && python3 -m pytest serve/`, pytest 9.0.2,
  `--tb=no`): merged **14 failed, 2161 passed, 23 skipped**; pre-merge baseline `db5bc3ab10` **55 failed,
  2157 passed, 23 skipped** (needs `--ignore=serve/test_ds4_restore_points.py`, which no longer imports at
  baseline). Read the two headlines apart: the baseline's 55 = **38 distinct test ids** plus **17 SUBFAILED
  entries**, every one of the 17 in `test_dsv41.py` (a module the merge removed). Every one of the merged tree's
  14 failures is one of the baseline's 38, so the merge drops **24** baseline test ids and introduces **none**.
  The 14 are all pre-existing: `test_ds_parallel.py` 7, `test_dflash_engine_args.py` 6, `test_telemetry_adl.py` 1.
* Not run: any boot, any model, any GPU work, any bench. Those are the operator's windows. Two lane
  programs (`dflash_tap_collect_test`, `dflash_owned_kv_test`) would run on a device if one were visible;
  under `HIP_VISIBLE_DEVICES=-1` they exit with the fork's own skip code 77, which is why they are recorded
  as skipped rather than passed.

## The decode loop is merged (2026-11-22): `generate.cpp` and `prefill.cpp`

Both files now carry the lane's behaviour and upstream's, in one file each. The fork's content is not
pasted over upstream's and upstream's is not trimmed to make room: each file is a three-way merge of

  * **ours** - upstream v0.2.18's file,
  * **base** - the same file at the fork's branch point `54828c7efb` (21139 lines),
  * **theirs** - the fork's file at `564e1dbbea`,

run with `git merge-file --diff3`. That is the only method that could tell "the fork changed this line"
apart from "upstream wrote this line after the fork left", and it is the reason `git merge-base` of the
two trees (also `54828c7efb`, pre-layout-split) was finally used as the file's base rather than ignored.

| file | upstream's | the fork's | merged | conflicts |
| --- | --- | --- | --- | --- |
| `engine/src/program/generate.cpp` | 24627 | 26165 | 29633 | 41 |
| `engine/src/prefill/prefill.cpp` | 9549 | 8787 | 10525 | 16 |

### Why the hunk patch was thrown away

The first attempt applied the fork's hunks onto upstream's file with `patch(1)`, filtered by feature. It
applied - and it was wrong. Applied with fuzz, the lane's own hunks deleted upstream code the fork never
had: `BSlot`'s members (`hold`, `w_n`, `w_lk`, `lk_n`, `lk_m`, `lk_at`, `caps`, `rounds`, `t_round`,
`drafts_off`, `drafts_acc`), five of upstream's includes (`prefill/equal_cut_rule.hpp`,
`prefill/fit_out_rule.hpp`, `prefill/loan_rules.hpp`, `program/bdone_drafts.hpp`,
`program/reply_branch.hpp`), the park-pool block, the SSD conversation tier and the `STRATA_FOLLOW`
token-forcing block. The file got smaller in exactly the places upstream had grown. Nothing but the
compiler caught it, and only some of it. So the method changed, and everything the patch had done was
discarded (the 33 add-only hunks it applied safely are inside the merged result too - the merge produced
the same content there).

### How the 57 conflicts were resolved

Sixteen in `generate.cpp` and six in `prefill.cpp` were plain add/add (both sides wrote new lines in the
same place); both sides were kept. The rest were read. Where both sides changed the same line, upstream's
newer decision wins and the lane's behaviour is added beside it, not instead of it:

| the line both sides wrote | what stands |
| --- | --- |
| `STRATA_ROUTE_TAIL_SKIP` default (fork: rank 7 on CUDA/gfx1200; upstream: off, owner decision 2026-11-19) | upstream's - the fork's is the older default |
| `STRATA_MTP_BATCH_F16` default (fork: MMQ unless `=1`; upstream: FP16 unless `=0`) | upstream's |
| the conversation spill tier (fork: `--conversation-cache-dir` DISK tier; upstream: the SSD tier) | **both**, side by side: upstream's SSD tier, plus the fork's disk tier with its `disk_start` / `disk_wins` lookup restored and its own condition. The two are now asked the same question; the RAM entry is only taken when neither wins. Interaction untested - see the risks below. **Decided 2026-11-22 (operator): in configs the spill tier is OFF (`--conversation-spill-mib 0`), the fork's DISK tier stays this rig's only disk tier** - journal/pool-admission-fix-2026-11-21.md (fork tree), `configs-port/trial-8019-spill-off.json` |
| the free-VRAM note, the GPU-pause lines, the `kfd_quiet` warm-up, `kv_grow_start` / `kv_grow_target`, `lm_streamed_experts`, `serve_stop_bound` with the GEN hold, `mmq_resident_sort_eligible`, `g_gpu_pause_idle`, the `READY ... stop hold holdb` protocol line | upstream's, unchanged - the lane's block is inserted around them (the register-last arena pin now runs just before upstream's READY print) |
| the elastic-KV ceiling (fork adds the drafter's scratch chunks; upstream wraps the rule in `kv_grow_*`) | upstream's rule, plus the drafter's terms guarded by `!o.dflash.empty()` so a run without `--dflash` asks the same question as before |
| the drafter latch in the decode condition (fork `!(draft_on || (has_dflash && req_dflash && dflash_ready))`, upstream `!draft_on`) | the fork's condition - the lane's drafter needs it |
| the CPU expert share's blob test (fork: `!transient`; upstream: `pinned || !transient`) | **the fork's `!transient`** - see the one default-path change below. **Ratified 2026-11-22 (operator): kept** - journal/pool-admission-fix-2026-11-21.md (fork tree) |

The merged `generate.cpp` parses the lane's options again: `--dflash`, `--dflash-head`,
`--dflash-vocab`, `--dflash-mask-token`, `--dflash-block`, `--dflash-remote-only`,
`--prompt-window-retry`, `--conversation-cache-dir`, `--conversation-cache-disk-mib`,
`--conversation-cache-disk-ram-mib`, `--conversation-cache-disk-io`, `--conversation-cache-ram-mib`.
They were not in upstream 0.2.18 at all, so this is new CLI surface, all of it inert until asked for.

### The one thing that changes the default path

`prefill.cpp`'s CPU-share test: upstream admits a blob the CPU can read from RAM when
`pinned || !transient`; the merged file admits it when `!transient` (the lane's CS-T rule,
`prefill.cpp:6443`). The difference is a source that is BOTH mlocked and assembles on demand - which is
what the managed RAM pool answers - and upstream has no such source today, so today the two tests pick
the same experts. It is kept because the lane's managed pool would otherwise hand a pool loan to a share
that holds it for a whole layer. Recorded here because it is the only default-path behaviour this merge
changes.

### The four DFlash programs, and two corrections that came with them

`dflash_taps_test`, `dflash_rope_parity`, `dflash_inco_parity` and `dflash_load_test` are wired in
`engine/cmake/strata_lane_tests.cmake` under `if(STRATA_ENABLE_DFLASH2)` - the fork's own blocks, which
are the first place this port had to fix two things the fork assumes:

1. `_strata_gpu_runtime_target` and `_strata_gpu_include_directories` come out of this box's configure
   as `CUDA::cudart` and `include/strata/platform/hip_compat`, while the engine this box builds is the
   HIP backend. `CUDA::cudart` carries no include directory, so `dflash.cpp`'s `#include
   <cuda_runtime.h>` found `tests/core`'s CPU-only stub, which has no `cudaStream_t`. The lane's blocks
   resolve to `strata_hip_runtime` and `include/strata/hip_compat` - the pair `strata_kernels` itself
   compiles with.
2. `tests/core/gguf_fixture.hpp` could not write what `dflash_load_test` asks for: GGUF types 10 / 11 /
   12 were missing, and its array branch hardcoded `elem = 4` while the test writes an F32 array
   (`elem = 6`). Both widened so the caller states the type; every caller that worked before writes the
   same bytes. The throw now names the type it refused.

`tools-port/lane-tests.sh` takes `PAIR=lane` now: it configures the pair this box serves with and adds
those four to the case set. Without it the script still configures upstream's pair and asks for the same
32 programs as before, because the four are not built there.

### Verification, both pairs, this box (2 x Radeon VII, gfx906), no device touched

| | the lane's pair | the default pair |
| --- | --- | --- |
| configure prints | `DFlash2 runtimes compiled: the serving lane's (dflash_inco: src/kernels/cuda/dflash_inco.cu, include/strata/kernels/dflash_inco.hpp)` | `DFlash2 runtimes compiled: upstream (src/core/dflash2.cpp, src/kernels/cuda/dflash2.cu)` |
| `strata` compiles and links | yes | yes |
| sha256 | `936efcc798aab3952551281f2f328c1b8b19311fee9d0298142e702809a58394` (30555416 B) | `17f643054bf42e44714658971b2a1fe9b0855efbc9c0ef37b5ff8012df5065a7` (31528984 B) |
| `ldd` (with the launcher's `LD_LIBRARY_PATH`) | `libhipblas.so.2` and `libamdhip64.so.6` -> `/opt/rocm-6.1.0/lib`, `librocblas.so.4` -> `/home/srcds/rocm-gfx906-xnack/lib` | same three sonames, same three paths |
| lane suite, devices hidden | **47 cases, 100% passed, 0 failed**, 5 SKIPPED at exit 77 (`dflash_tap_collect_test`, `dflash_owned_kv_test`, `dflash_inco_parity`, `dflash_taps_test`, `dflash_rope_parity`) | **43 cases, 100% passed, 0 failed**, 2 SKIPPED at exit 77 |
| the suite's build step | nothing failed to build | nothing failed to build |

Before this merge the same suite was 43 cases with 2 failures: `expert_helper_candidates_test` (its 12
static checks on `generate.cpp`) and `dflash_refusal_test` (16). Both pass now, and 4 programs joined the
run. The 5 skips are the honest kind: they need a device, they exit 77, and the box hides its devices
from them (`HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1`) so they cannot take VRAM from the engine
this box serves from.

Both binaries above were configured and built at commit `f4f024749`, and a sha256 of a `strata`
binary is not a content hash on this engine: `v0.2.18` stamps `git rev-parse --short=9 HEAD` into it at
configure time, so the same source hashes differently after any commit. Quote a build as (commit,
sha256), never as a hash alone. The two earlier hashes of this session - `a37933fa9c...` and
`fde1f5ff49...` - are the same source at earlier commits, kept here so the logs still read true.

Logs: `logs-port/lane-tests-run.log` (the lane pair, `PAIR=lane`) and the same path after the default
run, with `logs-port/configure-lane-pair-2.log` and `logs-port/configure-default-2.log` beside them.

### The default-pair engine after the guard trio (2026-11-22)

Reconfigured with `tools-port/configure-906.sh` (the resting pair, `STRATA_ENABLE_DFLASH2=OFF` /
`STRATA_HAVE_DFLASH2=ON`) and rebuilt at the branch tip, after the three gfx906 guard commits
(`de422ee1f5` / `d63ff871f1` / `ef61c81bd8`) and the config/notes commits:

| | |
| --- | --- |
| commit | `4fde0cf2b6` |
| sha256 | `572284db0f107cb470dfaf0a76a5f592fb1a9bf81e84c23d84e84a7e716331ee` (31528984 B, `ninja -C build-906 strata` exit 0; the resting build after the lane suite re-run, cache restored with the opt-ins OFF) |
| `ldd` (launcher's `LD_LIBRARY_PATH`) | `libhipblas.so.2` and `libamdhip64.so.6` -> `/opt/rocm-6.1.0/lib`, `librocblas.so.4` -> `/home/srcds/rocm-gfx906-xnack/lib`; nothing `not found` |
| lane suite after the guards | default pair **43/43 passed, 0 failed** (2 honest device skips); `PAIR=lane` **47/47 passed, 0 failed** (5 honest device skips) - `logs-port/lane-suite-default-3.log`, `logs-port/lane-suite-lane-3.log` |

A correction to the paragraph above it: the `strata` binary DOES carry a configure-time git stamp - through the vendored ggml: `engine/third_party/strata-ggml/ggml/CMakeLists.txt` runs
`git rev-parse --short HEAD` (this repo abbreviates to 10 hex) and writes it into
`build-906/ggml/src/ggml-version.h` as `GGML_COMMIT`, compiled into `ggml.c` (verified in
`build-906/strata` at file offset 380498; oracle review 2026-11-22). The `DS4_BUILD_ID` stamp is separate
and lands in `strata-dsv41` alone (never built on gfx906). `--version` prints `strata 0.1.64`.

The two shas recorded above differ for that reason, not link nondeterminism: the mid-sequence build
(sha `e6ce1720f4`, recorded in `3e83be2b71`'s own tree, 23:12:18) was configured at HEAD `4fde0cf2b6`
(stamp `4fde0cf2b6`); the resting binary's configure ran 16 s after commit `3e83be2b71`
(`ggml-version.h` 23:12:34, stamp `3e83be2b71`), and the 23:15:44 restore kept it (content-identical,
not rewritten). Engine SOURCE is identical across
`4fde0cf2b6`/`3e83be2b71`/`e0d35839f6` (only this file differs), so (commit, sha) provenance stands - but
the diagnostic for any future same-source-different-sha question is the `GGML_COMMIT` string: read it
before blaming the linker. Configure-time commit of the resting binary: `3e83be2b71`.

### What is NOT verified

**The merged decode loop has never run.** No boot, no prompt, no GPU work went into this - it is static
analysis and a compiler. Specifically unproven:

* that the merged loop answers like the fork's build (the boot-and-compare on :8019 is still the next
  step, and it is the only thing that can show it);
* the two conversation tiers living together (SSD and DISK) - each was tested alone, never as a pair (config-side this rig never asks the pair now: the port's 8019 base runs `--conversation-spill-mib 0`, so the spill tier is off and the DISK tier is the only one; the engine path itself stays untested);
* that upstream's `--batch`, GEN `hold`, the checkpoint pool and the piped-lookup path still behave,
  now that the fork's decode-loop hunks sit among them (they compile, and the static pins hold);
* the lane's `--dflash` request path, which upstream 0.2.18 does not contain at all, so nothing of it is
  covered by an upstream test - the three device-parity programs skip without a device.


## The port's own :8019 base config (2026-11-22, commit `07a407d1a8`)

`configs-port/trial-8019-spill-off.json`: the champion measurement config
(`bench/ab-v0210/rpcprof/trial-managed-pool-38g-230k.json`, named by the fork's `CHAMPION.json`) with the
engine, cwd, helper sockets, log and the WRITTEN `--conversation-cache-dir` repointed at this tree, port
8019, and `--conversation-spill-mib 0` added (the operator's spill-tier decision above). The engine gate
that honours the 0 is `generate.cpp:15259` - the whole spill block runs only when `conversation_spill_mib
!= 0`, so 0 turns it off without touching the DISK tier.

**Key reach, verified device-free:** the ported server's arg path is `serve.engine_args` (`server.py:3589`,
consumed at `:8151` by `StrataEngine(exe, engine_args(cfg, exe) + ...)`). Called directly in Python with
this config (`announce=False`, `exe=None`, so nothing starts and nothing probes a device): all **9 of 9**
`--conversation-cache-*` keys of the base reach the built engine argv unchanged, `--conversation-spill-mib
0` lands in it, and the shaping layers (`user_args.merge`, `drafting.apply`, `vram_fit.fit_start`) add
their own flags without dropping ours. The server also parses the engine's conversation-cache log lines
(`server.py:631-639`), so the tier's own emissions are expected surface.

## The expert helper builds: `strata-expert-helper` from the CUDA tree (2026-11-22, commit `8dd40c9a98`)

The sidecar that owns the RTX 3080 in this box's mixed-GPU lane. `engine/cmake/strata_gpu_engine.cmake:610`
refuses it under `STRATA_HIP_GFX906` by design ("the sidecar is CUDA-only (NVIDIA). Build it in a CUDA
tree; the HIP engine runs its proxy client unchanged"), so it was never buildable in `build-906` or
`build-lane`. It now builds in its own tree.

**A separate configure, scripted:** `tools-port/configure-cuda-helper.sh` (new), run as

```
sh tools-port/configure-cuda-helper.sh build-cuda-helper        # exit 0
ninja -C build-cuda-helper strata-expert-helper                 # exit 0
```

| option | why |
| --- | --- |
| `STRATA_ENABLE_CUDA=ON`, `STRATA_HIP_GFX906=OFF`, `STRATA_ENABLE_HIP=OFF` | the NVIDIA toolchain, no ROCm; nothing here touches the gfx906 engine or its cards |
| `CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc` (13.1.115), `CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++`, `CMAKE_CXX_COMPILER=/usr/bin/g++` | g++ as nvcc's host, always - clang-as-nvcc-host is separately broken on this box (unrelated to this port) |
| `CMAKE_CUDA_ARCHITECTURES=86` | the RTX 3080. CMake's own CUDA 13 default is sm_75, so it is named |
| `STRATA_NATIVE_EXPERTS=ON` | CMake refuses the helper without it (the helper computes native IQ blobs) |
| `STRATA_BUILD_EXPERT_HELPER=ON` | the opt-in itself |
| `STRATA_ENABLE_DFLASH2=ON`, `STRATA_HAVE_DFLASH2=OFF` | **the lane's pair**, the same one `build-lane` and this box's serving engine use, so the libraries the helper links are configured as they are in the process it talks to. Both ON is a `FATAL_ERROR` by design (one verifier, one tap producer), and neither is not what the lane runs |
| `STRATA_BUILD_TESTS=ON` | **not** for the tests - for ggml. See below |

### The one thing that had to change, and why

The first configure asked for the release shape (`STRATA_BUILD_TESTS=OFF`, Strata's own CPU pool). That
shape makes upstream's own rule drop ggml entirely - `if(STRATA_BUILD_TESTS OR NOT
STRATA_OWN_CPU_QUANT)`, `engine/CMakeLists.txt:681`, printing "Strata: no ggml in this build (own CPU
pool, no MMQ, tests off)" - and the build died three times on `fatal error: ggml.h: No such file or
directory`:

```
src/core/remote_experts.cpp:6                 GGML_TYPE_Q8_K (the Q8_K wire's per-layer pack-format gate)
src/core/expert_helper_socket.cpp:9           the fp16 contract of the q8_1 activation blocks
tools/mixed_gpu/sidecar/helper_main.cpp:62    the same q8_1 contract
```

The CMake rule is upstream's; those three `#include "ggml.h"` lines are not (upstream's copies of these
files include ggml nowhere) - they came with the lane's files. So it is the lane's code that needs
ggml's headers, and the fix is to configure ggml in, exactly as `build-906` and `build-lane` already do
(`STRATA_BUILD_TESTS=ON`). The alternative `-DSTRATA_OWN_CPU_QUANT=OFF` would move the CPU
quantisation path this box serves with, so it was not used. With that, the target compiled with **no
port-side source change at all** - the three sidecar files are byte-identical to the fork's
(`helper_main.cpp`, `helper_frame.cpp`, `helper_microbench.cpp`; `diff -q` clean).

The CUDA precondition was the operator's: `/usr/local/cuda-13.1/targets/x86_64-linux/include/crt/math_functions.h`
patched for glibc 2.43 (`rsqrt` / `rsqrtf` colliding with the C++ standard's names). Checked before
configuring, not assumed: a one-line `.cu` through the real nvcc with `-ccbin /usr/bin/g++` compiled,
exit 0. Before that patch this configure died in `enable_language(CUDA)`'s own compiler-id test (the
half-written `build-cuda/` cache is that earlier attempt).

### The binary

| | |
| --- | --- |
| path | `build-cuda-helper/strata-expert-helper` |
| built at commit | `03600590f` (a `strata`-family hash is not a content hash: the engine stamps `git rev-parse --short=9 HEAD` at configure time) |
| sha256 | `58c3ae020a7479a13c622627544507f5b43f284f9be4b5222ac90c3421b88bb2` |
| size | 55541552 bytes |
| device code | 38 cubins, all `sm_86` (`cuobjdump -lelf`) |
| `NEEDED` | `libcudart.so.13`, `libstdc++`, `libm`, `libgcc_s`, `libc` - no BLAS, no HIP |
| `ldd` | `libcudart.so.13 => /usr/local/cuda/lib64/libcudart.so.13` (that symlink chain is `/usr/local/cuda` -> `/etc/alternatives/cuda` -> `/usr/local/cuda-13.1`) |
| `RUNPATH` | `/usr/local/cuda-13.1/targets/x86_64-linux/lib` - the versioned toolkit path, so the binary follows `cuda-13.1` itself, not the `/etc/alternatives` symlink. Worth knowing if the box's toolkit default is ever repointed |
| `libcuda.so.1` (the driver) | not in `NEEDED` and not in `ldd`. That is normal, not a defect: cudart dlopens the driver on the first CUDA call, so `ldd` cannot show it |

**What was run:** `strata-expert-helper --help` with `CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1` -
it prints its usage and exits 0. It is the first statement of `main` (`helper_main.cpp:2141`, before
`parse()` and before any CUDA call), so nothing was attached. There is no `--version` or `--info`
switch in this binary; `--help` is the only informational output it has.

**What was NOT done, on purpose:** no socket bind, no attach, no `--pack`, no fill, no window, no
draft, no `--persist`, no device work of any kind, nothing on `:8009`. What is therefore still
unproven: that this binary starts on the 3080, that its fill fits the card's budget with this box's
`--reserve-mib`, and that the `sm_86` device code runs (it was compiled, never executed).

Logs: `logs-port/configure-cuda-helper-1.log` (the release-shape configure that printed "no ggml"),
`logs-port/build-cuda-helper-1.log` (the three `ggml.h` failures),
`logs-port/configure-cuda-helper-2.log` and `logs-port/build-cuda-helper-3.log` (the good pair, both
exit 0).


## Open decisions for the operator

1. ~~`prefill.cpp` and `generate.cpp`: port the fork's pieces by hand ... or accept a port without
   helper serving.~~ **Decided and done 2026-11-22**: the two files are merged (see "The decode loop is
   merged"). Both tests it named are green: `expert_helper_candidates_test` and `dflash_refusal_test`.
   What is still the operator's call is the one thing a merge cannot give - a boot on :8019 to compare
   the merged decode loop against the fork's build, since everything below is static analysis.
2. Wire the DeepSeek V4.1 engine target, or record the family as out of this port. *The target is wired
   (item 2 of "What is NOT carried") and a gfx906 build compiles none of it; the decision left is whether
   to open a CUDA configure to build and run it, which this box cannot do today (item 3 below).*
3. ~~Fix or replace this box's CUDA 13.1 toolkit so the expert helper can be built here at all.~~
   **Decided 2026-11-22**: the operator patched the toolkit's `crt/math_functions.h` for glibc 2.43, and the
   helper builds from this tree - see "The expert helper builds" below (commit `8dd40c9a98`).
4. ~~Two upstream v0.2.18 test targets do not link on a gfx906 configure (`native_moe_gated_test`,
   `prefill_decode_golden` - item 8, reproduced on the clean tag). They make `ninja` fail on both the port
   and the untouched tag. Decide whether the port should carry a local guard that skips them on this card
   (a build change this port does not want to make silently), or whether this goes to the upstream
   maintainers as a bug report - the evidence for the second is already written.~~
   **Decided 2026-11-22 (operator): local guards, no upstream filing** - journal/pool-admission-fix-2026-11-21.md
   (fork tree). Landed as the guard trio `de422ee1f5` / `d63ff871f1` / `ef61c81bd8` (the third target of the
   same class, `conversation_transfer_test`, is gated by `de422ee1f5`); the default `ninja -k 0` build is
   green with all three out of the graph, and no test source was touched.

   **A third target of the same class (measured 2026-11-22, after the decode-loop merge).** With
   `STRATA_BUILD_CONVERSATION_TESTS=ON`, a gfx906 configure also builds upstream's
   `conversation_transfer_test` and it does not compile: `src/core/conversation_validation_test.cpp`
   asks for `cudaErrorInvalidValue` and `cudaErrorUnknown`, which the HIP layer spells
   `hipErrorInvalidValue` / `hipErrorUnknown`. The cause is an option, not the merge: upstream guards
   that target `if(NOT STRATA_ENABLE_HIP AND UNIX ...)` (`cmake/strata_gpu_engine.cmake:511`), and this
   box's documented configure sets `STRATA_HIP_GFX906=ON` without `STRATA_ENABLE_HIP`, which stays
   `OFF` - so a CUDA-only test (it links with `-Wl,--wrap=cudaMemcpy`) is admitted on the HIP backend.
   Proved inherited, not caused here: `conversation_validation_test.cpp` is byte-identical to upstream
   v0.2.18, and the lane suite does not ask for this target (its 43 / 47 cases are unaffected). It
   surfaced only because `tools-port/lane-tests.sh` leaves the conversation opt-in `ON` in the build
   directory's cache. ~~Same decision as item 4: local guard here, or upstream report.~~
   **Decided with item 4 above: local guard** (`de422ee1f5`).
5. The fork's `tests/core/cuda_runtime.h` shadows the HIP compatibility header for every test target whose
   include path contains `tests/core` (item 7). One lane program (`dflash_head_bf16_test`) does not compile
   because of it and is `EXCLUDE_FROM_ALL` here. Decide the repair in the fork - move the shim out of
   `tests/core`, or take that directory off the two `dflash` blocks - and this port will follow it.
6. The seven `ds4_*` rule tests are pure host programs that the fork happens to keep inside
   `STRATA_BUILD_DSV41`, so a gfx906 build never builds them. Moving them out of that guard would give this
   card their coverage; it changes which features a given configure compiles, so it is not this port's call.

## The night window's "first-window defect": the diagnosis (2026-11-23, fixer lane, no device touched)

The night window (journal/pool-admission-fix-2026-11-21.md, "The night window's verdict") blocked the port's
quality arm because its FIRST decode/verify window never completed. The lane hunted a lost wait/init/call in
the merged decode loop and found none; the actual discriminator: **the two engines never ran the same arena
path.** The fork arm's config carried STRATA_RAM_BUDGET_MIB=36864 (managed pool store, no pin); the port arms
did not (buffered arena + whole-arena cudaHostRegister pin, 46.8 GiB / 4480 ranges) - exactly the kernel path
(svm_range_set_attr) this machine stalls on tonight. Config fix, one env line, no code change:
configs-port/trial-8019-spill-off.json env now holds STRATA_RAM_BUDGET_MIB=36864 (both port binaries carry
the pool store; 36864 is the known-good budget, 40960 the raised one the XDMA faults were first blamed on).
Empirical vindication: arm P re-ran with the budget, printed "store open", skipped the pin, completed its
first window, scored all 5 segments - and the full quality gate passed (top-1 100%, KL 0.00000, PPL
3.924=3.924 vs the fork over 4,995 positions). The managed_budget_mib key in the JSONs is dead (no runner
reads it); the fork arm qq0218F.json carries the working env value. Re-validation path for any port boot:
the engine must print "store open" and must NOT print register-last / strata pin lines.

## The v0.2.20 rename: the three call-sites (2026-12-05, fixer lane, no device touched)

Merge `8acce7a252` took upstream `v0.2.20` (`a34979fc94`) onto `port-0218` @ `db5bc3ab10`. Upstream had
already moved `src/`→`engine/src`, `include/`→`engine/include`, `serve/`→`terminal/serve` at v0.2.18, so the
0.2.20 merge adds no new rename; what it does is move the `serve` tree once more in the launcher's terms. The three
call-sites the plan names, each checked against the merged tree:

| Call-site | Where | Outcome |
| --- | --- | --- |
| Static root | `terminal/serve/server.py:67` `ROOT = Path(__file__).resolve().parents[1]`, then `ROOT / "serve" / "web"` (:7102, :7134, :7377) | **No edit needed.** `parents[1]` of `terminal/serve/server.py` is `terminal/`, and `terminal/serve/web` exists with `index.html`. Upstream's own v0.2.20 file has the same `parents[1]` + `ROOT/"serve"/"web"` pair, so this is upstream's design and it resolves correctly. Verified by resolving every ROOT-relative path: `tools`→`terminal/tools` (exists), `serve/web`→`terminal/serve/web` (exists), `serve/chat_template.jinja` (exists); `pack/full/tokenizer` is absent in this worktree in both layouts (no `pack/` here at all), and `tmp` is created on demand. |
| Build/config scripts | `tools-port/configure-906.sh` (`-S "$PORT/engine"`), `tools-port/configure-cuda-helper.sh` (`-S "$PORT/engine"`, `-B "$PORT/$BUILD"`), `tools-port/lane-tests.sh` (`ninja -C "$PORT/$BUILD"`) | **No edit needed**; all three already target `engine/` and a build dir at the tree root. `terminal/setup.py:82` `ROOT = Path(__file__).resolve().parent` makes `ROOT/"serve"/"server.py"` (:8489, :9123) resolve to `terminal/serve/server.py`; `terminal/strata_cli/cli.py:1854` passes `serve_dir=parents[1]` = `terminal/`. |
| Prod launcher | `/mnt/srcds/Strata/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` | **Main checkout — reported, not edited** (see below). |

### The prod launcher edit (for the parent / operator, NOT applied here)

The launcher resolves the server from `WORK`, a *pinned copy*, not from a source tree:

```
line 21:  WORK=${STRATA_PROD_WORK:-"$ROOT/run/port0218-server"}   # the ported 0.2.18 server (pinned copy)
line 82:  [[ -f "$WORK/serve/server.py" && -f .../inco-dflash2-q4_0.gguf ]]
line 142: "$PY" "$WORK/serve/server.py" --engine strata --config "$CONFIG" --port 8009
```

`run/port0218-server` is a 0.2.18-layout copy (`serve/` at its root, no `terminal/`), so lines 82 and 142 are
**correct today** and must not be changed while that pin is in place. The edit is needed only when `WORK` is
re-pointed at the v0.2.20 tree, and then it is exactly:

| Line | Now | When `WORK` is a v0.2.20 tree |
| --- | --- | --- |
| 82 | `"$WORK/serve/server.py"` | `"$WORK/terminal/serve/server.py"` |
| 142 | `"$PY" "$WORK/serve/server.py"` | `"$PY" "$WORK/terminal/serve/server.py"` |

Two things that do **not** need the edit: line 146 `"$ROOT/tools/mixed_gpu/pair_supervisor.py"` uses `ROOT` (the
main checkout, where `tools/mixed_gpu/pair_supervisor.py` exists), not `WORK`; and the A/B harness
`bench/ab-v0210/rpcprof/run-ws2-port-ab-window.sh` boots arm B through `diag_boot` with `PORT_BIN` as the pin, so
it does not read the launcher's `WORK` at all. A single guarded change covers both layouts if wanted:
`WORK_SRV="$WORK/terminal/serve/server.py"; [ -f "$WORK_SRV" ] || WORK_SRV="$WORK/serve/server.py"`.

Note for the port tree itself: it does **not** carry `tools/mixed_gpu/` (only `engine/tools/mixed_gpu/{sidecar,p2_measure}`,
which are the helper's own sources). Any launcher variant pointed at the worktree with `STRATA_PAIR_RECORD` set must
still read `pair_supervisor.py` from the main checkout's `tools/`, which is what line 146 already does.

## The v0.2.20 port: guard re-apply, DSV41 drop, build and static verification (2026-12-05, fixer lane, no device touched)

Branch `port-0220` in `/mnt/srcds/Strata-wt-0218`. Merge of upstream `v0.2.20` (`a34979fc94`) onto
`port-0218` @ `db5bc3ab10`. No boot, no GPU work, no process on `:8009` touched. Nothing pushed.

| Commit | What |
| --- | --- |
| `8acce7a252` | merge upstream v0.2.20 (540 modified, 230 added, 10 UU) + two merge-defect fixes |
| `2b6bd2f9f7` | PORT-NOTES: the rename's three call-sites, the launcher edit the parent must apply |
| `27af4629ed` | re-apply the XDMA pool-staging guard (oracle §4, option b) |
| `e1765101b0` | drop DeepSeek-V4.1 (DSV41) |
| `52704aa187` | configure-906.sh: default to the serving lane's DFlash2 pair |
| `62e328ccb1` | the four build defects the merge left (first compile of the merged tree) |

### The 10 conflicts

All resolved keeping both stacks. `strata_gpu_engine.cmake` (fork DFlash2 sources + upstream `if(STRATA_ENABLE_HIP)`
block, shared `endif()` emitted twice); `expert_source.hpp` (fork swap/read-once + upstream `direct_sector_`);
`native_head.{hpp,cpp}` (`load()` gained `allow_bf16` + `peer_device`, `run()` keeps the bf16 branch then
`is_split()` then type 13); `expert_source.cpp` x3 (fork swap/read-once + upstream `set_unbuffered(force)`,
upstream's paced `reg_step` with the fork's `arena_mlock_span`, fork `STRATA_FS_SLOTS` + upstream
`STRATA_VERIFY_DEVICE_HITS`); `verify.cpp` (`std::max(kGpuProgressTimeout, verify_timeout)` keeps the 40 s floor
and adopts #5718); `native_mmvq.cu`; `qsa_decode_attn.cu` (upstream body/wrapper split carrying the fork's 4th
template param); `generate.cpp` x6; `terminal/serve/server.py` (`expert_helper_args` + `conversation_cache_min_tokens_args`).

### XDMA pool-staging guard (oracle §4, option b: re-applied, not skipped)

**Correction (oracle ruling on `27af4629ed`).** The first re-apply claimed completeness. It was not complete:
the mechanism was present, but the paths that actually hand a pool pointer to a copy engine were not all routed,
and four of its guards could not compile in on this rig. The honest split follows.

**Ported by `27af4629ed` (verified, and still what the tree has):** `ptr_guard.{hpp,cpp}` verbatim from
champion `dcc35064f4`; in `expert_cache` the queued staging ring (ensure/take/record/poison/release +
`queued_ring_pick`), `refill_stage_all_on()`, `queued_ring_depth()`, `dma_from_host()`, and
`fill_slot_queued` taking a 5th `void* stream` (D5) plus `fill_slot_queued_parts`; in `pool_expert_store`
`host_range()` and the `ptr_guard_set_pool_range` publication at `open()`; in `generate.cpp`
`adapt_copy_h2d_pool_safe()` and its three seams (async adaptive copy-in `a_in_one`, serve batch exclusion,
generate-side refill). CMake adds `ptr_guard.cpp` to `strata_core` and the two lane test targets.

**Not ported by `27af4629ed`, fixed afterwards (commits `b74fbed5ff` M1-M3, `4b46d0e2dc` M4-M7):**

| Seam | State before the fix | Now |
| --- | --- | --- |
| `ExpertCache::fill_slot` (the **hit-admit** path, every admit on the prod tuple) | raw `cudaMemcpyAsync` from a pool lease — a copy engine source in the pool | `dma_from_host` (M1) |
| the four guards: `open`, `open_sized`, `close`, `fill_slot_blocking` | bare `#if defined(STRATA_USE_HIP)` — **dead** on this rig | `|| defined(STRATA_HIP_GFX906)` (M2) |
| `close()` | never released the ring's pinned host slots | `queued_ring_release()` (M3) |
| `generate.cpp` `ptr_guard_check_fill` seams | **zero** `ptr_guard_check` calls in the file | vram_refill, refill, lent_refill + adapt device_alias (M4) |
| `peer_experts` swap fill | raw `cudaMemcpyAsync` from `src_->blob()` | `cache_.dma_from_host` + `open.fill`/`swap.fill` seams (M5) |
| `kvg_trim` (the elastic K/V's refill, every long decode) | raw `cudaMemcpyAsync` | `xcache.dma_from_host` (M6) |
| `tests/core/expert_cache_ring_pick_test.cpp` | absent | added verbatim, wired (M7) |

Consequence, stated once: **the pool-source fault seam is closed on the refill, batch and adaptive paths, and —
after this fix — on the hit-admit path too.**

Caveat on which refill path is live: `refill_blocking()` is **false** on the prod tuple
(`STRATA_REFILL_BLOCKING` is unset there), so `fill_slot_queued_staged` is the refill path that runs, not
`fill_slot_blocking`.

Two edits the port needed beyond the champion text:

- **The staging guards test `STRATA_USE_HIP || STRATA_HIP_GFX906`.** Not cosmetic: `build-906/build.ninja`
  defines only `STRATA_HIP_GFX906` and has **0** occurrences of `STRATA_USE_HIP`, so the port's
  `blocking_staging_` was dead code on this rig. `27af4629ed` applied this to five of the nine sites and
  missed the four listed above; `b74fbed5ff` completes it (no bare `STRATA_USE_HIP` guard remains in
  `expert_cache.cpp`).
- **`#define cudaErrorInvalidValue hipErrorInvalidValue`** in the port's hip_compat shim (the champion has it,
  the port lacked it).

Verified in the built binary (`nm -C`), after the fix: `ptr_guard_in_pool`, `ptr_guard_check_copy`,
`ptr_guard_check`, `ptr_guard_check_fill`, `ptr_guard_set_pool_range`, `queued_ring_depth`,
`queued_ring_release`, `dma_from_host`, `host_range`, `fill_slot_queued` all present; the string
"HIP staging buffer is too small" is in the binary (proof the M2 guards compiled in), and `fill_slot`'s
disassembly calls `dma_from_host` with no `hipMemcpyAsync` left in its body. `STRATA_PTR_GUARD`/`_ABORT`/
`_CEILING` present in `ptr_guard.cpp` exactly as the champion has them (6 there, 0 in `expert_cache.cpp`).
`refill_stage_all_on` is an `inline` header function, so it appears inlined into `dma_from_host`'s
`static ...::stage_all` guard variable, not as its own symbol.

One deliberate divergence (**M8, benign, not a defect**): the port's `fill_slot` sizes its copy with
`cap = slot_capacity(slot)`, the champion with `blob_`. On a sized cache the port's form is the more correct
one (a per-slot capacity, not one blob size for every slot), so it was kept rather than replaced; the pad-tail
memset follows from it and is kept too.

### Two merge defects fixed inside the merge commit

Both were in `8acce7a252` and only surfaced at the first compile; neither is from the guard work.

- `generate.cpp` `vram_command`: one spurious `}` closed the lambda early, stranding `relend(); res_upload(); ...
  return true;` outside it. **759 compile errors**; removing that one brace took it to 1.
- `generate.cpp` `STRATA_WINDOW_POPULATE` (fork-only block): the no-arg `adapt()` met the merged
  `adapt(const std::vector<float>&)` signature. Now passes `drive.d.usage`, exactly what the fork's own
  `adapt()` read.

### DSV41 dropped entirely

Upstream removed DeepSeek-V4.1 at v0.2.14; all 84 files are fork-manifest additions and this rig never built it
(`STRATA_BUILD_DSV41` OFF and `NOT STRATA_HIP_GFX906`). `e1765101b0`: 89 files, +2/-48,613 — `engine/src/dsv41/`,
`engine/include/strata/dsv41/`, `engine/tests/dsv41/`, `third_party/project-maya`, `third_party/antirez-ds4`,
`tools/trellis/tqenc.{cpp,hpp}`, `terminal/serve/{ds_pictures,dsml,test_dsv41,test_ds_pictures}.py` and its
fixtures, `PORT-MANIFEST-DSV41.txt`, and `terminal/serve/test_ds4_restore_points.py` (fork-only, already orphaned:
it imports the deleted `serve.test_dsv41`, and `deepseek_restore_points` exists nowhere in the tree, not at
`port-0218` tip either). The whole DSV41 block is gone from `strata_gpu_engine.cmake` (if/endif 91/91, was 109/109).

**Kept on purpose:** `terminal/tools/trellis/` (upstream's own tqenc + build.sh), `terminal/tools/tqenc.py`,
`tq_cpu.{hpp,cpp}` (upstream, the Gyro CPU lane), `toolformat.py`'s `dsml` format name, `retired.py`, the frozen
`dsv41` feed member in `tools/packaging/feed_tool.py`, and `terminal/tests/terminal/test_feed_carry_dsv41.py`
(upstream ships it). Checked: no code reference to a deleted path, no import of a deleted module, no
`STRATA_BUILD_DSV41` left, `py_compile` clean over `terminal/serve/*.py`.

### GEMM guard verdict: it does NOT activate on ROCm 6.1.0

`engine/src/prefill/gemm.cu:441` (`HIPBLASLT_VERSION_MAJOR * 100000 + ... >= 100500`, the `getKernelNameFromAlgo`
"V2 expected kernel" check) cannot compile here, for two independent reasons either of which suffices:

1. It sits inside `:189 #if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)` (closes at `:540`).
   `STRATA_HIPBLASLT_AVAILABLE` is set only by `strata_gpu_engine.cmake:562-563` under
   `(STRATA_ENABLE_HIP AND STRATA_HIPBLASLT_AVAILABLE)`; the gfx906 cache has `STRATA_ENABLE_HIP:BOOL=OFF` and
   `build-906/build.ninja` has 0 occurrences. The block is preprocessed away.
2. hipBLASLt is not installed under `/opt/rocm-6.1.0` at all (no `lib/cmake/hipblaslt`, no `include/hipblaslt`,
   no `libhipblaslt*`), so `find_package(hipblaslt CONFIG QUIET)` cannot set `roc::hipblaslt`.

The `:441` text is byte-identical to upstream v0.2.20's (diff of 430-455 empty), so the merge changed nothing there.
Note `/opt/rocm` 7.x **does** ship hipblaslt — which is exactly why this rig must not build against it.

### Four build defects the merge left (`62e328ccb1`)

Enumerated in one pass with `ninja -k 0` rather than one build at a time.

| Target | Defect |
| --- | --- |
| `pinned.cu:1358` (ReserveOnly ctor) | called `reserve()` with 7 args; the merge took upstream's 8-arg signature (new `numa_placeable`). The Deferred ctor at `:1304` got its 8th arg during the merge, this one was missed. Passed `false`: this ctor takes no bounds, runs no slice placement, is not a shared file, so `false` reproduces the fork's pre-merge behaviour exactly |
| `peer_experts.cpp:64` | upstream's CUDA-only P2P probe guarded by `#if !defined(STRATA_USE_HIP)`; gfx906 defines `STRATA_HIP_GFX906` only, so the CUDA branch compiled and `cudaDeviceGetP2PAttribute`/`cudaDevP2PAttrNativeAtomicSupported`/`cudaDeviceGetPCIBusId` (none hip_compat-mapped) failed. Now tests both macros, the convention `prefill.cpp`, `mtp.cpp`, `verify.cpp` already use |
| `strata-load`, `strata-concurrent`, `strata-overlap`, `pinned_shared_test` | link `strata_core` alone, but upstream's NUMA slice placement in `pinned.cu` calls `strata::kernels::cpu::expert_layout()` (a `strata_kernels_cpu` source) → `undefined symbol: expert_layout()`. Added `strata_kernels_cpu` to those four link lines only; **not** a `strata_core` PUBLIC dependency, which would drag ggml into every consumer |
| `inkling2` CUDA plug-in | `STRATA_HIP_GFX906` force-sets `STRATA_ENABLE_CUDA=ON`, so the NVIDIA-only inkling CUDA plug-in configured under nvcc. `ink_moe_fp4_sm120.cu` includes `<cuda_fp4.h>`/`<cuda_fp8.h>` (no hip_compat mapping) → `cuda_runtime.h` → compat layer redirects to `<hip/hip_runtime.h>` → `<hip/nvidia_detail/nvidia_hip_runtime.h>` missing. Both CUDA blocks now carry `AND NOT STRATA_HIP_GFX906`, the exclusion the tree already applies to its other NVIDIA-only blocks |

`pinned_alias_test` linked fine because its body is `VirtualAlloc`-gated (Windows content, stub on Linux), so it
never pulls `pinned.cu.o`.

### Configure

`tools-port/configure-906.sh` default flipped to `-DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF`
(`52704aa187`): the pair the serving lane runs, and the two are mutually exclusive (`engine/CMakeLists.txt:122-125`
refuses both). The old default rested on the opposite pair and built the engine **without** the drafter the prod
launcher drives. New build dirs, never clobbering `build-906`/`build-lane`:

```
sh tools-port/configure-906.sh build-0220-dflash -- -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF
sh tools-port/configure-cuda-helper.sh build-0220-helper
```

Cache confirms `ENABLE_DFLASH2=ON`, `HAVE_DFLASH2=OFF`, `HIP_GFX906=ON`, `ENABLE_HIP=OFF`, 0 `dsv41` in
`build.ninja`, `ptr_guard.cpp` wired (3).

**That cache line is true of the build, not of the directory as it stands now. Read this before rebuilding.**
The shipped `build-0220-dflash/strata` was built with the pair above, and was **not relinked afterwards**. The
lane-test default run **reconfigured this same directory to the resting pair** (`STRATA_ENABLE_DFLASH2=OFF`,
`STRATA_HAVE_DFLASH2=ON`) at 14:03 on 2026-12-05 (the directory's `strata` keeps its 13:59 build time and its
`ee39d518…` sha, so it was not rebuilt). **A rebuild in that directory therefore yields a different binary**,
with the dflash2 selector path compiled out — `engine/src/core/dflash_runtime.cpp:1515` sits under
`#ifdef STRATA_ENABLE_DFLASH2`, so a `HAVE_DFLASH2=ON` rebuild drops it. **The only boot source is the pinned
`run/port-0220-pin-20261205/rpcw-hip/strata`, sha256 `ee39d5182b126be73f331d5d3382ffab14f0ac8f9abec426e08393af22aa573d`**
(the helper directory `build-0220-helper` was **not** reconfigured — its cache still reads
`ENABLE_DFLASH2=ON`/`HAVE_DFLASH2=OFF` and its binary is unchanged at `fb123098…`, built 13:05). To rebuild
the engine on purpose, reconfigure back to `ENABLE=ON/HAVE=OFF` into a fresh directory first, never into this one.

### Build

Two engine builds, because the oracle ruling changed the tree after the first one:

| Build | When | Result |
| --- | --- | --- |
| engine `build-0220-dflash` | first pass, before the oracle fix | **unverified** — the target count that was written here (129/129) survives in no log: the newest build log in `logs-port/` ends `[107/107]`. Do not cite a pass count for this build until a log is found. Sizes: 32,932,944 bytes |
| engine `build-0220-dflash` | after M1-M7, the shipped binary | **unverified** — same: no surviving log carries 190/190 (newest build log ends `[107/107]`). What *is* measured: 32,934,928 bytes, sha `ee39d518…` below, and the strings/link evidence in the next sections |
| helper `build-0220-helper` | unchanged by the fix, not rebuilt | 168/168, 0 FAILED, 0 errors — 62,134,480 bytes |

The two engine pass counts are marked **unverified**, not retracted-and-replaced: nobody can recount them, because
no pre-fix build directory survives. The shipped binary's identity is solid regardless: its sha, its size, its `ldd`
trio, its `DT_NEEDED` set and the M2 string probe are all measured on the file itself (next sections).

```
5fd68f2ce121d0da305bfd552b039f6e2add284be8f05eb123b216a61ec59820  build-0220-dflash/strata   (stale: pre-oracle-fix)
ee39d5182b126be73f331d5d3382ffab14f0ac8f9abec426e08393af22aa573d  build-0220-dflash/strata   (shipped)
fb123098516225d5c2f1cb9eabd53c1a64881562ccadc3e701c876668dda432e  build-0220-helper/strata-expert-helper   (unchanged)
```

The helper's sha is unchanged by the fix, as expected: M1-M7 touch only `expert_cache.cpp`, `peer_experts.cpp`,
`generate.cpp`, one test and one CMake file, none of which the helper links. The engine grew by 1,984 bytes, the
four new test/target lines and the six new call sites.

### ldd: read this before judging the binary

A bare `ldd` on this box resolves the trio to `/opt/rocm-6.4.4/lib` (ldconfig's entry), **not** 6.1.0 — and the
known-good `build-906` binary does the same. Neither binary carries a RUNPATH (0 for both), so resolution is
entirely the runtime environment's job. Under the documented env both resolve exactly as required:

```
LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib ldd build-0220-dflash/strata
  libhipblas.so.2 => /opt/rocm-6.1.0/lib/libhipblas.so.2
  libamdhip64.so.6 => /opt/rocm-6.1.0/lib/libamdhip64.so.6
  librocblas.so.4 => /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4
```

`readelf -d` shows the port's `DT_NEEDED` sonames are **byte-identical** to `build-906`'s (`libhipblas.so.2`,
`libamdhip64.so.6`), so this is the lane's established shape, not a misbuild. The launcher must set the env; a bare
`ldd` is not the check.

### Strings keep-set

| Probe | Result |
| --- | --- |
| dflash markers | present (`dflash2` 38, `STRATA_DFLASH` 13, `dflash_inco` 1) |
| `STRATA_PREFILL_ATOMICS` | **absent** (0) — that pin belongs to `helper-ipc-diet`, not this port |
| ptr_guard markers | present (`STRATA_PTR_GUARD` 4, `ptr_guard` 14, `ptr_guard_set_pool_range` 1) |
| **"HIP staging buffer is too small"** | **present** — the M2 proof: before the fix the four guards preprocessed away and the string was absent |

`STRATA_XDMA` reads 0, but it was never a real marker: the champion has 0 occurrences too. The guard's actual env
surface is `STRATA_PTR_GUARD`, `_ABORT`, `_CEILING`, `STRATA_REFILL_RING`, `STRATA_REFILL_STAGE_ALL`,
`STRATA_REFILL_FALLBACK` — all present.

### Device-free suite collection

`ctest --test-dir build-0220-dflash -N` collects **434** tests after M7. The four targets that used to
fail the link (`strata-load`, `strata-concurrent`, `strata-overlap`, `pinned_shared_test`) all exist now, and
`build-0220-dflash/expert_cache_ring_pick_test` is built (14,624 bytes).

**434 is the count for the pinned configuration and is correct — do not "correct" it.** It counts the tree with
`ENABLE_DFLASH2=ON`, which is the configuration the shipped binary came from. A collection run in this directory
today has four fewer names, because the directory was since reconfigured to the resting pair
(`ENABLE=OFF/HAVE=ON`, see §"Configure" above) and those four are exactly the `ENABLE`-gated lane tests. So a
count taken today is not a correction of 434: it is a count of a different configuration, and 434 stands on the
pinned collection itself.

The "**408 before it**" half of that sentence is **unverified**: no pre-fix build directory survives, so nothing
can be recounted, and no log carries the number. What is verified is the *after* state (434 collected, the four
former link failures present, `expert_cache_ring_pick_test` built at 14,624 bytes). Treat 408 as a figure
somebody wrote down at the time, not as a measurement on record.

### Never run here

No test was executed (collection only), no boot, no GPU work, no process on `:8009` touched, no A/B arm run.
Speed, memory and correctness on the card are entirely unmeasured in this note; the validation ladder is the
parent's. The prod launcher's two-line `WORK` edit (PORT-NOTES §"The v0.2.20 rename") is still unapplied by design.
