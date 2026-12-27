2026-12-24 DFlash2 embed + five-block composition (runtime-unwired, host + device wrapper + host test)

New files, untracked (registration status corrected in the C1-C4 round, below):
- engine/include/strata/nemochonk/nc_dflash2_compose.hpp
- engine/src/nemochonk/nc_dflash2_compose_device.cuh
- engine/src/nemochonk/nc_dflash2_compose_device.cu
- engine/tests/nemochonk/nc_dflash2_compose_test.cpp

Scope: standalone composition of the pinned embed_norm prelude plus all five
per-layer encodeBlock layers (tensorfold_pin/engines/vulkan_tf/src/nemochonk_dflash2.zig:
323-473). Runtime unwired: no engine caller, no allocation, no ring reset, no
absorb, no head/hproj/selector/taps/target views, no GPU runtime, no prod, no
network, no staging, no commit. CORRECTED: the tree does register the work (test
plus device source); the earlier "no CMake registration because concurrent lanes
own the CMakeLists files" statement is retracted.

Reuse, no duplicated kernels or per-layer rules:
- per-layer geometry/weights/slab/alignment/buffer checks: dflash2_block_validate()
  (nc_dflash2_block_wrapper.hpp) run once per layer inside the composition
  validation; each layer validated against the same shared buffer set.
- per-layer launches: existing dflash2_block_forward() (nc_dflash2_block_device.cu)
  called five times, unchanged.
- embed prelude: existing nc_dflash2_draft_embed_norm_bf16() unchanged, gated by the
  same predicates it applies (embed_norm geometry + its four-way overlap rule),
  extended to the shared scratch it writes.
- published geometry: dflash2_buffer_detail::validate_published_geometry() via the
  per-layer validator; config extra pins (eps/theta/max_positions/no_rope/mask)
  come from dflash2_block_validate as well.

Contract highlights:
- Embed weight is exactly weights.layers[0].input_layernorm. Pointer identity plus
  16-byte alignment plus slab containment are required. hidden_norm is not
  representable in Dflash2BlockWeightsActuals and is never used; a caller-supplied
  embed weight that differs is rejected. A manifest byte-offset rule was tried and
  removed: it rejected legitimately shared read-only norm identities without adding
  a reachable guarantee, since the checkpoint loader already builds views from plan
  offsets.
- Five DISTINCT per-layer K/V ring pairs: the shared Dflash2BlockBufferActuals must
  carry null k_ring/v_ring, rings arrive per layer, and all ten ring ranges are
  pairwise disjoint. Each ring is disjoint from every accessed weight of every layer,
  from the embed weight and from emb_rows. Ring-versus-shared-scratch pairs are
  already covered per layer and are covered against the embed operands explicitly
  (embed weight and emb_rows versus xc/dyn/qkv/q/attn/y/gu/act, plus pm/pl/po when
  any layer has blocks>1).
- Weights are never forced pairwise disjoint across layers, so intentionally shared
  norm identities (one input_layernorm as another layer's next_norm, a post norm
  equal to a next norm, layer0 input_layernorm shared with its own post norm) are
  accepted. Within-layer weight rules stay exactly as the block wrapper defines them
  (that wrapper's own q_norm/k_norm sweep still applies).
- Shared scratch/resid: one resid/x/xc/dyn/qkv/q/attn/y/gu/act/pm/pl/po set for all
  five layers; only rings are per layer.
- Caller-provided device emb_rows is required (no staging path is called); 8-byte
  aligned has the primitive minimum, capacity >= nc_dflash2_draft_embed_bytes.
- One stream (ctx.stream, null accepted as default) and one device: ctx.device must
  be a real id and must equal the draft slab device.
- anchor and from are copied into the plan and passed through unchanged; the
  caller's opts are never mutated, so from is preserved.
- Preflight is complete before the first launch: config, all five layers, the embed
  prelude, cross-layer ring distinctness and cross-layer aliasing. Validation
  rejection issues nothing and leaves the output plan untouched.
- Async contract: true means validation passed and every launch was requested,
  never that a kernel ran. No sync, no error query, no rollback. A false return
  after the first launch, an async fault or a stream error poisons the composition:
  Dflash2ComposeState moves to Poisoned with the failing step recorded, and every
  ring of every requested layer plus the shared scratch/resid are indeterminate and
  must be rebuilt. No runtime or GPU parity with pinned TensorFold is claimed.

Plan facts reported: rows 16, layers 5, hidden 3072, eps 1e-06, per-layer blocks,
per-layer k/v ring bytes, ring total 136,839,168 B, launch_count = 1 + 5*13 (+1 per
layer with blocks>1), merge_count, ring_count 10, weight_alias_checks.

Verification (offline host + compile-only, no GPU runtime):
- g++-15 15.2.0 c++20 -O2 -Wall -Wextra -Werror build 0, run 0, PASS 1/6..6/6
- g++-15 c++17 -O2 same flags build 0, run 0, PASS
- g++-15 c++20 -O3 build 0, run 0, PASS
- g++-15 c++20 -O1 -g -fsanitize=address,undefined build 0, run 0, PASS
- clang++ 21.1.8 c++20 -O2 -Wall -Wextra -Werror build 0, run 0, PASS
- header standalone -fsyntax-only -Woverflow exit 0
- nvcc 13.1.115 sm_80 exit 0, sm_75 exit 0
- hipcc ROCm 7.15.0 gfx906 exit 0; hipcc ROCm 6.1.0 gfx906 exit 0 only with
  --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13 (known environment defect:
  clang 17 driver + libstdc++ 16 headers, same for untouched TUs)
- full link sm_80: compose object + block object + draft object +
  build-nemochonk-cuda-wiring/libnemochonk_core.a with -lcublas -lcudart exit 0;
  resolved dflash2_compose_forward, dflash2_block_forward, embed_norm_bf16
- regression: RETRACTED. The 13/13 figure came from
  /mnt/srcds/land-nemochonk/verify_st/build-cpu-check, a stale sibling tree with no
  engine/ source beside it and no compose target registered, so it never exercised
  this change. The real registered set in the merge worktree is 17/17 (below).
- reused sources verified unchanged: block wrapper 4663de8a, block device cu
  6c0b1726, block device cuh 9792c47f, draft hpp ac950362, draft device cu
  ccb8367b, weights a0455c92. CORRECTED: buffers and config were recorded stale as
  5c1adaa8 / 39584398; current values are 8f0992e2 / a54366b1. CMakeLists values
  below are retracted as unstable, see the C1-C4 section.

Source hashes at the FIRST pass (SUPERSEDED by the two later blocks below; values
kept unchanged as history, do not quote as current):
- engine/include/strata/nemochonk/nc_dflash2_compose.hpp
  49a9718fbdcd8593a2f6c622e832cb06705ecba34f0a200bd4fc6f4a297eecf4
- engine/src/nemochonk/nc_dflash2_compose_device.cuh
  407dbe7c934978e00693abb4a43ef3f13bd2a2266b225f7618da2da201b0308c
- engine/src/nemochonk/nc_dflash2_compose_device.cu
  4b5d0ace7234571b9affc9b27d7ad96587692fbaa332b0a0bb20886f71582d1e
- engine/tests/nemochonk/nc_dflash2_compose_test.cpp
  3cda8511e60df23e49fb7159ef66b38221ad05b86fe577724460a4fa5e9b80fd

Not verified / skips: device execution of any kind; runtime wiring, allocations, ring
reset/absorb sequencing, stream error handling and poison recovery in a live engine;
head/hproj/selector/taps; tree mode/shortlists/snapshots; GPU-bit parity.
CORRECTED: "the host test is not CMake-registered" is retracted; it is registered.
Temporary objects and build products are removed, logs retained.

Test sections: 1 composed five-layer plan/per-layer rings/layer4 global/multi-block
merge counting/null shared partials; 2 anchor and from preserved, from>anchor rejected;
3 ten rings pairwise disjoint, shared set must not carry rings, adjacency accepted,
ring-weight aliasing rejected; 4 embed binding (hidden_norm and global norm rejected,
null/misaligned/short/aliased emb_rows, slab escapes, misaligned embed weight, shared
dyn aliasing a weight); 5 shared read-only norm identities accepted across layers
while within-layer rules stay per-layer; 6 compose state machine and per-layer
rejections including the last layer, always with an untouched output plan.

AUDIT ROUND 2026-12-24 (independent audit ses_d5acec715ffeiT7PxDe1EScCW6)

Corrected:
- layer-index diagnostics: dflash2_block_validate names the rule, not the layer, so
  compose prefixes "compose wrapper: layer N: " on every per-layer rejection
  (preflight and device wrapper). The prior header text claiming the per-layer
  report names the layer was wrong and is corrected.
- poison breadth: poison now sets rings_indeterminate, marking all ten rings of all
  five layers plus the shared scratch/resid indeterminate regardless of how far the
  sequence got. State counter renamed requested_layers, incremented before the
  launcher call so a failing layer is counted; embed_requested likewise set before
  the prelude call. Poison never narrows to the counted prefix.
- used vs declared ranges: embed-operand versus shared-scratch checks use the
  largest range the five layers actually access, not the caller's declared pm/pl/po
  capacity. Unused slack no longer rejects; accessed overlap still does.
  plan.resid_bytes/x_bytes follow the used-size rule.
- parity wording: explicit that no numerical parity is claimed, with the reason
  (reduction order differs between tensor-core/WMMA tiles and 4-row GEMV chunks).

Tests added: embed weight range crossing the slab end, embed weight aliased by
scratch q and by scratch act (both composition-only, since layers[0].input_layernorm
is not any layer's accessed weight), oversized pm capacity accepted while used pm
bytes overlapping is rejected, layer-index prefix assertions for layer 3 and layer 1,
and poison-with-zero-requested-layers marking all rings indeterminate.

Checks: g++-15 c++20 O2 / c++17 O2 / c++20 O3 / ASan+UBSan, clang++ 21.1.8 c++20, all
-Wall -Wextra -Werror: build 0, run 0, PASS 1/6..6/6. Header standalone -fsyntax-only
-Woverflow 0 (via probe TU). nvcc 13.1.115 sm_80 0, sm_75 0. hipcc ROCm 7.15.0 gfx906
0; ROCm 6.1.0 gfx906 0 with gcc-13 headers. Full link against
libnemochonk_core.a with -lcublas -lcudart 0, three reused symbols resolved. ctest
-R 'dflash2|nc_dflash2|SI_SECRET' 13/13 passed, RETRACTED for the reason above.

source_sha256 after the FIRST AUDIT ROUND (SUPERSEDED by the R1-R3 block at the end
of this file; values kept unchanged as history, do not quote as current):
  539f0f4c5854f4e1cedb20ae0e37d0cc4777847d378185205e096ba2f5f12813  nc_dflash2_compose.hpp
  27fc79aac7fa0c5a8e39cf19de7490f75098c6e34cc9871aaed595e9b115e8c9  nc_dflash2_compose_device.cuh
  1ccc7f6440cf52efa25b1f84ad23ea89d40e0e6d01f401b9952a89d8b0d02323  nc_dflash2_compose_device.cu
  900937528cf490a51f5399444e5098ce9675aaa59b69976c230ea84551530eaf  nc_dflash2_compose_test.cpp

CMake: this work authored no CMakeLists hunk. CORRECTED: the diff does contain
compose hunks, added by another lane during the session and not attributable to
this work: engine/CMakeLists.txt:1612-1620 (nc_dflash2_compose_test executable and
CTest test), engine/src/nemochonk/CMakeLists.txt:109 and :135
(nc_dflash2_compose_device.cu in _nc_core_srcs and in the HIP language list),
engine/src/nemochonk/pack/CMakeLists.txt:338 (nemochonk_add_test). Those files also
carry other lanes' unstaged work and drift.

AUDIT ROUND C1-C4 (independent audit ses_d5acec715ffeiT7PxDe1EScCW6)

Retractions (all replaced by current facts elsewhere in this journal and in
out/nc_dflash2_compose_validation.log):
1. Shared header hashes were stale: config 39584398 and buffers 5c1adaa8. Current
   are a54366b1 and 8f0992e2. Those headers are untracked in this worktree and are
   edited by other lanes, so any hash here is only valid for the pass that recorded
   it. weights a0455c92, draft ac950362 and block_wrapper 4663de8a were correct.
2. "No compose entry in the CMake diff" and "the host test is not CMake-registered"
   were false at the time of writing. The tree registers the test
   (engine/CMakeLists.txt:1612-1620) and the device source
   (engine/src/nemochonk/CMakeLists.txt:109 and :135, plus the pack suite at :338).
   This work authored none of those hunks; they are other lanes' tree state.
3. The 13/13 regression came from /mnt/srcds/land-nemochonk/verify_st/build-cpu-check,
   a stale sibling tree with no engine/ source beside it and no compose target
   registered. It is not evidence for this change and is withdrawn. The real
   registered set in this worktree is 17/17.

The inherited nonzero softcap gate:
- A nonzero final_logit_softcapping is refused by
  dflash2_buffer_detail::validate_published_geometry (nc_dflash2_buffers.hpp:188,
  "unsupported final_logit_softcapping") because the draft walk implements no cap.
  compose inherits it through dflash2_block_validate
  (nc_dflash2_block_wrapper.hpp:285) and adds no config gate of its own. The header
  says this explicitly now.
- A focused test pins both the inheritance and the diagnostic shape: softcap 30.0
  rejects as "compose wrapper: layer 0: block wrapper: unsupported
  final_logit_softcapping", i.e. the inherited message surfaces unchanged under the
  layer index the composition adds.

Device path, stated rather than implied:
- The launchers under a successful preflight are the existing block and embed
  launchers, unchanged. Their device behavior, the post-launch poison transition and
  the launch order rest on inspection of those sources plus compile-only checks
  (nvcc sm_80/sm_75, hipcc ROCm 7.15.0 and 6.1.0, gfx906). Nothing from this
  composition has run, so neither the launch path nor the poison path carries
  runtime, GPU or numerical evidence. Poison remains a host-state contract.

Evidence this round (all exit 0):
- fresh configure of this worktree's own tree engine/build/nc_dflash2_compose_check
  (cmake 4.2.1, Ninja, Release, CMAKE_HOME_DIRECTORY=.../merge/engine); ctest -N
  shows Test #309 nc_dflash2_compose_test
- cmake --build <tree> --target nc_dflash2_compose_test -> builds and links
- ctest -R '^nc_dflash2_compose_test$' -> 1/1 passed
- cmake --build <tree> with 17 dflash2 targets -> 32 steps, all linked
- ctest -R 'dflash2|nc_dflash2|SI_SECRET' -> 17/17 passed (1.39 s), the real
  registered count for this tree, including nc_dflash2_compose_test
- g++-15 c++20 O2 / c++17 O2 / c++20 O3 / ASan+UBSan and clang++ 21.1.8 c++20, all
  -Wall -Wextra -Werror: build 0, run 0, all checks passed
- header standalone -fsyntax-only -Woverflow 0 via a probe TU
- nvcc sm_80 0, sm_75 0, hipcc ROCm 7.15.0 gfx906 0, ROCm 6.1.0 gfx906 0 with
  --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13
- hash stability sampled around a compose ctest run: unchanged

source_sha256 after the C1-C4 ROUND (SUPERSEDED for nc_dflash2_compose_device.cuh
only, by the R1-R3 block at the end of this file: that file gained a comment fix.
The other three values are still current):
  51cadb6e4f9b7eb509f6be8d706444404273286ab99be77af1d989608388b0ca  nc_dflash2_compose.hpp
  27fc79aac7fa0c5a8e39cf19de7490f75098c6e34cc9871aaed595e9b115e8c9  nc_dflash2_compose_device.cuh
  1ccc7f6440cf52efa25b1f84ad23ea89d40e0e6d01f401b9952a89d8b0d02323  nc_dflash2_compose_device.cu
  bedb9a6a94f1a7b58e83c71824cf6eeae2438a82336df9a33c9332016b463160  nc_dflash2_compose_test.cpp

Still not verified: any device execution, runtime wiring, live poison recovery, and
GPU/numerical parity. No GPU, prod, network, staging or commit. No brainfile edit
(owned by a separate recovery worker).

AUDIT ROUND R1-R3 (independent re-review ses_d5acec715ffeiT7PxDe1EScCW6)

Documentation only: one comment line moved, two labels added. No behaviour,
validation, kernel, launch, ring or poison change.

R1 nc_dflash2_compose_device.cuh said "Not called by engine runtime and not
build-wired here". The first half still holds; the second does not, because the
tree lists the source at engine/src/nemochonk/CMakeLists.txt:109 (_nc_core_srcs)
and :135 (PROPERTIES LANGUAGE HIP). The comment now says exactly that, states that
those hunks are not this work's authorship, and keeps the historic note that the
sentence was accurate when the file was written. Only this comment changed:
27fc79aa -> 7be123d5.

R2 The journal had three hash blocks and two of them read as current. Each is now
labelled by pass and marked superseded, and every old value is left in place:
first pass 49a9718f / 407dbe7c / 4b5d0ace / 3cda8511; after the first audit round
539f0f4c / 27fc79aa / 1ccc7f64 / 90093752; after C1-C4 51cadb6e / 27fc79aa /
1ccc7f64 / bedb9a6a (superseded for the .cuh only). History stays readable in
order; nothing was rewritten or dropped.

R3 The validation log claimed 215 tests for the compose tree. Measured: ctest -N
reports "Total Tests: 314" and CTestTestfile.cmake holds 314 add_test entries with
314 unique names. The 215 was a count of printed "Test #" lines; this bare tree
emits 272 "Could not find executable" notices and prints only Test #100..#314, so
line counting under-reports. Corrected in place with the explanation.

Evidence this round, all exit 0: nvcc sm_80 and sm_75 on compose_device.cu (it
includes the changed .cuh); hipcc ROCm 7.15.0 and 6.1.0 gfx906; host test
g++-15 c++20 O2 -Wall -Wextra -Werror build and run; registered target build (no
work to do, the .cuh is not a host-test input); ctest -R
'dflash2|nc_dflash2|SI_SECRET' 17/17 passed in 1.47 s.

source_sha256 after R1-R3:
  51cadb6e4f9b7eb509f6be8d706444404273286ab99be77af1d989608388b0ca  nc_dflash2_compose.hpp
  7be123d59ef026dc4cc45bd6d434d8db81e5a5720bef86f86bf8e0292ce0c181  nc_dflash2_compose_device.cuh
  1ccc7f6440cf52efa25b1f84ad23ea89d40e0e6d01f401b9952a89d8b0d02323  nc_dflash2_compose_device.cu
  bedb9a6a94f1a7b58e83c71824cf6eeae2438a82336df9a33c9332016b463160  nc_dflash2_compose_test.cpp

Unchanged limits: no device execution, no runtime wiring, no live poison recovery,
no GPU or numerical parity. No GPU, prod, network, staging or commit. No brainfile
edit.
