2026-12-23 DFlash2 full-vocabulary linear selector composition (runtime-unwired, no CMake edits)

Scope: standalone composition of the pinned linear selector only (Top-32 part -> Top-32 join ->
greedy bilinear walk) for the published full-vocabulary head: 15 slots, vocab 262144, top_k 32,
rank 256, 128 chunks. No shortlist (has_lut forced false), no tree selector, no engine/runtime
caller, no allocations, no CMake registration, no config/loader/weight-file change.

New files (untracked, uncommitted, for parent/Oracle review):
- engine/include/strata/nemochonk/nc_dflash2_selector_launch.hpp (CUDA-free validation/adapter)
- engine/src/nemochonk/nc_dflash2_selector_device.cuh
- engine/src/nemochonk/nc_dflash2_selector_device.cu
- engine/tests/nemochonk/test_dflash2_selector_launch.cpp

Reuse instead of duplication:
- kernels stay in nc_dflash2_draft_device.cu/.cuh; composition calls the existing
  nc_dflash2_draft_topk32_part_bf16 / _topk32_join_f32 / _walk_bf16 launchers;
- buffer geometry, categories, ownership and declared access alignment come from the caller's own
  dflash2_buffer_plan() (nc_dflash2_buffers.hpp);
- published config geometry from dflash2_buffer_detail::validate_published_geometry();
- codebook shape/extent/manifest offset from dflash2_weight_plan_build();
- hid extent from nc_dflash2_hproj_plan.hpp (15x256 BF16 = 7680 B, the hproj producer);
- the three host predicates topk32_part_geometry_ok / topk32_join_geometry_ok / walk_geometry_ok
  from nc_dflash2_draft.hpp are re-run in the adapter; the device TU keeps its own file-static
  copies plus grid bounds, so the adapter applies those same grid bounds too (corrected 2026-12-24).

Pinned arguments derived and pinned by static_assert: logits 7,864,320 B; pval/pid 245,760 B each;
tval/tid 1,920 B each; hid 7,680 B; seq 64 B (read seq[0], write seq[1..15]); probs 60 B;
codebooks 67,108,864 elements / 134,217,728 B each; part grid (128,15) block 256; join grid (15,1)
block 256; walk grid (1,1,1) block (32,32); softcap comes from cfg.final_logit_softcapping (pinned
0.0) and inv_t is a caller argument (finite > 0; subnormal inv_t accepted as pinned).

Prelaunch validation, all before the first launch request: published geometry + block_size 16;
selector rank/top_k/vocab; caller plan is the full-vocab published plan (head_vocab 262144,
chunks 128, absorb batch 256) with the 8 expected entries present and matching category,
ownership, byte size, declared minimum alignment and satisfiable allocation alignment; per-buffer
non-null, alignment, declared capacity >= required extent, pointer/range overflow; both codebooks
[262144,256] BF16 16-byte aligned, inside the passed slab at exactly their manifest byte offset
(95,944,704 and 230,162,432 in the published layout), extents overflow-checked; pairwise disjoint
accessed ranges over logits, pval, pid, tval, tid, hid, both codebooks, seq and probs (seq treated
as one in-place range); seq write extent equals the pinned 1+15 u32 layout; kernel grid limits;
overflow-checked products. Rejection leaves the output argument set untouched and issues nothing.

Documented caller-owned contract (header + .cuh): mapped-memory visibility for the host-mapped seq
and probs (flush staged seq[0] before, wait then invalidate after, as pinned decode does); stream
completion ordering across the three dispatches on one stream and the caller's stream-boundary
error check; a true return means validation passed and three launch requests were issued, never
that they ran or succeeded; after a stream error every selector output is poisoned with no
rollback and no atomicity; no GPU-bit parity claimed (pinned OpExp/OpFMax/OpTanh live in the
missing spv.zig, and nemochonk_core builds with fast-math/FTZ).

Focused validation (evidence probes/nc_dflash2_selector_launch_20261223; run_checks.sh, logs,
statuses.txt, source_sha256.txt, artifacts_sha256.txt, tool_versions.txt, probe_trivial.cpp;
all 17 statuses reproducible from that one script):
- host compile g++-15 -std=c++20 -O2 -Wall -Wextra -Werror status 0; direct run status 0,
  PASS 1/6..6/6; wall 1.56 s, max RSS 274 MB.
- host test also builds and passes at -std=c++17 (status 0/0) and under
  -fsanitize=address,undefined (compile 0, run 0, clean).
- PASS 5/6 additionally runs the existing host reference primitives with exactly the validated
  arguments: in-place seq semantics (seq[0] preserved), determinism across two runs, and the
  out-of-vocabulary staged token propagating 0xFFFFFFFF with zero probability.
- nvcc 13.1.115 offline: selector device TU -arch=sm_75 status 0, sm_80 status 0.
- hipcc ROCm 6.1.0 with --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13 and the hip_compat
  includes: gfx906 status 0; hipcc ROCm 7.15.0 default: gfx906 status 0.
- Link-level composition check: nvcc sm_80 draft TU status 0, g++-15 partial link of both objects
  status 0, 0 unresolved strata::nemochonk symbols, the 3 reused launchers resolved, 0 new
  __global__ kernels defined by the selector TU (counts in unresolved_project_symbols.txt,
  reused_launchers_defined.txt, new_kernels_defined.txt).
- Published manifest offsets for the two codebooks asserted in the host test.
Toolchain defect, not this change: hipcc ROCm 6.1.0 default gcc picks libstdc++ 16 and fails with
"member access into incomplete type '__normal_iterator'" (status 1) for the selector TU, for the
untouched nc_dflash2_draft_device.cu control TU (status 1) and for a trivial std::vector<std::string>
TU (status 1); the same trivial TU with --gcc-install-dir gcc-13 passes (status 0).

Hashes (sha256): launch hpp 65cb8ead138fef847c0d6b643b072054019500112e99732e7cdf995b02730c13;
device cuh 21d14442944a0750d4c14643cacf1b0b1b2df00bee8abdcf77c9211ec4f30f2e;
device cu 453a748403fb0bc9a18b9bc7a125982896d757f8db3882a62609ac9c19d8e494;
host test f07572fd6de89793e25ddbe13e7876aa392ed3df09d929b70c5d76893e69e801.
Reused files unchanged: nc_dflash2_draft.hpp ac950362..., nc_dflash2_draft_device.cu ccb8367b...,
nc_dflash2_buffers.hpp e755574b..., nc_dflash2_hproj_plan.hpp 49ea5691....
No CMake edit in this slice: grep 'nc_dflash2_selector' across engine/CMakeLists.txt,
engine/src/nemochonk/CMakeLists.txt, pack/CMakeLists.txt and hip/CMakeLists.txt returns 0, so the
host test and device TU are not built by any target yet; other lanes own CMake.

Skips / not verified: no GPU or device execution, no engine runtime caller, no allocation or
wiring, no shortlist/tree path, no CMake target, no ctest run (no registered target), no
pack build, no prod, no network, no staging, no commit.


Audit round 2026-12-24 (probes/nc_dflash2_selector_audit_20261224)
Three independent-audit findings closed without changing selector arithmetic.

1. final_logit_softcapping is now parsed, not silently ignored.
   Pinned semantics (tensorfold_pin/engines/vulkan_tf/src/nemochonk_dflash2_config.zig:140-142):
   the key is read from dflash_config only; absent, explicit null or any non-numeric value keeps
   the 0.0 default, while a .float/.integer is used as the cap with no range or finiteness check.
   Real fixtures confirm the published shape: /mnt/srcds/dflash2/checkpoint/config.json and
   /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2/config.json omit the key; radixark_qwen4_pin and
   pin-lines publish explicit "final_logit_softcapping": null nested in dflash_config.
   The engine's logit path applies no softcap (src/core/dflash.cpp:341 pins
   dflash.final_logit_softcapping == 0; tools/dflash2_pack.py:276 refuses a non-zero value), so
   0.0 is the only faithful value. Dflash2Config gains final_logit_softcapping (default 0.0);
   dflash2_config_parse accepts absent/null and finite 0.0 (float or integer) and rejects any
   other number or type with a named message; a flattened root-level key is held to the same
   rule so a non-zero cap is never dropped in silence. dflash2_buffer_detail::
   validate_published_geometry also pins it to 0.0 for hand-built configs. No range or finiteness
   semantics were invented for values the engine does not implement.

2. The selector adapter takes softcap from the config, not from the caller.
   dflash2_selector_launch_args(cfg, plan, codebooks, buffers, inv_t, out, err) reads
   cfg.final_logit_softcapping; inv_t stays a caller argument (pinned callers pass 1.0). The
   device wrapper nc_dflash2_selector_linear_bf16 lost its softcap parameter to match.

3. The shared-predicate claim was wrong and is corrected.
   nc_dflash2_draft_device.cu keeps its own file-static copies
   (nc_dflash2_draft_topk32_part_geometry_ok at 1223, ..._join_ at 1246, ..._walk_ at 1268) and
   does not include nc_dflash2_draft.hpp, so it is not sharing dflash2_draft_detail::*_geometry_ok
   (nc_dflash2_draft.hpp:430/446/458). The device copies are stricter by grid limits (part:
   rows <= 65535, chunks <= 2^31-1; join: rows <= 2^31-1). The adapter's grid_limits_ok repeats
   those exact bounds, and the host test asserts the boundary of that predicate plus the fixed
   launch grids (part (128,15) block 256; join (15,1) block 256; walk (1,1,1) block (32,32),
   block <= 1024 threads). Header comments, the device .cu comment and this journal are corrected.

4. CMake registration, after re-checking no concurrent writer (same hashes/mtimes as 2026-12-23
   22:25; no cmake/ninja/make running):
   engine/src/nemochonk/CMakeLists.txt adds nc_dflash2_selector_device.cu to _nc_core_srcs and to
   the NEMOCHONK_HIP LANGUAGE HIP list; hip/CMakeLists.txt adds it to _nc_cu;
   pack/CMakeLists.txt adds nemochonk_add_test(test_dflash2_selector_launch); engine/CMakeLists.txt
   adds the matching host-test block. The diff contains only these additions.

Validation (probes/nc_dflash2_selector_audit_20261224/run_checks.sh, statuses.txt,
source_sha256.txt, source_mtimes.txt, artifacts_sha256.txt, logs, tool_versions.txt; all 19
statuses are 0):
   host selector test g++-15 -std=c++20 -O2 -Wall -Wextra -Werror compile 0, run 0, PASS 1/6..6/6;
   host config test same flags compile 0, run 0, PASS 1/5..5/5 (fixture dir under the probe);
   nvcc 13.1.115 selector TU -arch=sm_75 0, sm_80 0;
   hipcc ROCm 6.1.0 --gcc-install-dir gcc-13 gfx906 0; hipcc ROCm 7.15.0 default gfx906 0;
   cpu-check configure 0, build of both targets 0, ctest 2/2 pass;
   pack configure (CUDA/HIP/SYCL OFF) 0, build of both targets 0, ctest 3/3 pass;
   dependent DFlash2 host tests test_dflash2_buffers and test_dflash2_taps build 0, ctest 2/2.
   Hashes: selector_launch.hpp f6decaa6..., selector_device.cuh 4392baf8..., selector_device.cu
   4a32a55b..., config.hpp a54366b1..., buffers.hpp 8f0992e2..., selector test 8458ac75...,
   config test faed6b99....

Still unresolved, explicitly: mapped-memory coherence and the "no runtime caller" fact. There is
still no engine runtime caller, no allocation or stream wiring, and no GPU execution; the
mapped seq/probs flush/invalidate obligation remains a caller contract the code cannot enforce.

Skips: no GPU/device run, no prod, no network, no staging, no commit.
