# DFlash2 target-bind facts retention and head/hproj/embedding actuals (2026-12-24)

Scope: checkpoint headers/source and one existing focused host test. No owner, buffer, CMake,
nc_main or brainfile edit. No GPU execution, no device allocation, no prod, no network, no staging,
no commit. Workdir /mnt/srcds/land-nemochonk/merge, HEAD 1da5a9015d (branch nemochonk-merge);
the four touched files are untracked in this tree, so no baseline blob exists to diff against.

## Problem this closes

`Dflash2DraftWeights::load()` observed the target views, gated them with
`dflash2_target_bind_ok()` and then dropped the accepted `Dflash2TargetBindFacts` at the end of the
function. Any runtime reaching the approved head or hidden-projection entry points had to re-derive
those facts from the target or re-run the gate, and nothing tied the head/hproj/embedding actuals it
built to the bind that was validated.

Pre-existing shape facts, source-read: no caller of `nc_dflash2_head_project_bf16()` or
`nc_dflash2_hproj_project_bf16()` exists; `nc_engine.cu` only calls preflight/load/reset. The head
storage classification lived once in `dflash2_head_projection_contract()` (facts) and again inside
`dflash2_head_projection_validate()` (actuals), plus a third copy in the loader.

## Changes

| file | change |
|---|---|
| engine/include/strata/nemochonk/nc_dflash2_weights.hpp | `namespace dflash2_detail`: `head_kind_of(qtype,is_fp8)`, `head_storage_ptr(kind,bf16,raw)`, `head_storage_ok(kind,bf16,raw,e8m0)`, `head_storage_aligned(kind,bf16,raw)`, `head_matches_facts(facts,qtype,is_fp8,rows,cols,bf16,raw,e8m0)`, `embedding_matches_facts(facts,src)`. CUDA-free; pointers as `const void*`. |
| engine/src/nemochonk/nc_dflash2_checkpoint.hpp | `Dflash2DraftWeights::target_bind_facts` member; `head_actuals()`, `head_buffer_actuals()`, `hproj_actuals()`, `embedding_actuals()`; includes `nc_dflash2_head_wrapper.hpp` + `nc_dflash2_hproj_plan.hpp`; docs for load/reset/facts lifetime. |
| engine/src/nemochonk/nc_dflash2_checkpoint.cu | loader's local `head_kind_of`/`head_storage_ok`/`head_storage_aligned` now delegate to the shared CUDA-free rules (third copy removed); `target_bind_facts = facts;` committed with `ownership.bind_loaded()`; `reset()` clears it; four builder definitions. |
| engine/tests/nemochonk/test_dflash2_weights.cpp | new `test_bind_fact_helpers()` (PASS 8/8); existing labels renumbered 1..7 from /7 to /8 so the printed total stays true. |

## Semantics kept

| rule | behaviour |
|---|---|
| one gate | facts are still computed and validated exactly once, by `dflash2_target_bind_ok()` in `load()`. The builders translate; they do not plan or re-validate. |
| retain only when bound | `target_bind_facts = facts` runs immediately before `ownership.bind_loaded()` (noexcept), so facts exist only while `is_loaded()`. |
| unload clears | `reset()` sets `target_bind_facts = Dflash2TargetBindFacts{}` together with the other borrowed pointers, before the slab path, so a failed release retains slab/bookkeeping but no facts. |
| failed load | every failure path after the gate returns before the assignment (all of them end in `reset()` when a slab exists); a draft that was never bound exposes default facts. |
| rebind | `load()` still refuses while a slab is owned; after `reset()` a new `load()` accepts and retains the new facts. |
| stale borrow | `head_actuals()`/`embedding_actuals()` reclassify the observed view and refuse when it no longer matches the retained facts, naming reload as the fix. |
| device ids | unchanged: no literal GPU 0, `selected_device`/`stream_device`/`head_device`/`taps_device` still compared by the gate. |
| head scratch | `head_buffer_actuals()` hands back the retained `act_scratch`/byte count (const view cast to writable, K-quant writes the image through it); the head wrapper still decides whether a scratch is required. |
| hproj | `hproj_actuals()` returns slab + `hidden_projection_weight` view only; `dflash2_hproj_launch_args()`/`dflash2_hproj_plan()` keep shape, alignment, containment and null-scratch validation. |

## Validation (all offline, this box)

Evidence directory: `out/nc_dflash2_bind_facts_validation/` (`validation.log`, per-step logs, `run_mutants.sh`, probe sources).

| check | command | result |
|---|---|---|
| host test build | `g++-15 -std=c++20 -O2 -Wall -Wextra -Werror -I engine/include -DNEMOCHONK_TEST_FIXTURE_DIR=\"nc_test_fixtures\" engine/tests/nemochonk/test_dflash2_weights.cpp` | 0, then run 0 (8/8 PASS) |
| ASan+UBSan | same test `-O1 -g -fsanitize=address,undefined` | build 0, run 0 |
| clang | `clang++ -std=c++20 -O2 -Wall -Wextra -Werror ...` | build 0, run 0 |
| header order | `g++-15 -Woverflow -fsyntax-only` on weights→head-wrapper→hproj-plan TU | 0 |
| CUDA checkpoint TU | `nvcc -std=c++17 -O2 -arch=sm_75|sm_80|sm_90 -I engine/include -I engine/src/nemochonk -c nc_dflash2_checkpoint.cu` | 0 in all three |
| CUDA host warnings | `nvcc -arch=sm_80 -Xcompiler \"-Wall -Wextra -Werror\" -c nc_dflash2_checkpoint.cu` | 0 |
| dependent device TUs | `nvcc -arch=sm_80 -c` on block/absorb/compose `_device.cu` (all include the changed header) | 0, 0, 0 |
| HIP ROCm 6.1.0 gfx906 | `hipcc --offload-arch=gfx906 --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13 -c` on checkpoint.cu + the three device TUs | 0, 0, 0, 0 |
| HIP ROCm 7.15.0 gfx906 | same command on checkpoint.cu | 0 |
| registered ctest, narrow | `cmake --build /mnt/srcds/land-nemochonk/build-cpu-check --target test_dflash2_weights` then `ctest -R '^(test_dflash2_weights|test_dflash2_.*)$'` | build 0, ctest 11/11 passed (1.8 s) |
| registered ctest, whole dflash2 set | same tree, targets `nc_dflash2_head_test`, `nc_dflash2_absorb_test`, `nc_dflash2_block_test`, `nc_dflash2_compose_test` (all include the changed header), then `ctest -R 'dflash2|SI_SECRET'` | build 0 for all four; 17/17 passed (1.6 s) after `dflash2_attention_mode_test` was built as well |
| unloaded-actuals probe | `nvcc -arch=sm_80` probe + `checkpoint_sm80.o`, run as `CUDA_VISIBLE_DEVICES= ./probe_unloaded_actuals` | 0: "unloaded DFlash2DraftWeights serves no bind facts and no actuals" — all four builders refuse, defaults carry no facts, `reset()` of an empty draft reports a clean release and no ownership state, with no device visible |

Tool versions: nvcc CUDA 13.1.115, HIP 6.1.40091-a8dbc0c19 (`/opt/rocm-6.1.0`) and 7.15.0
(`/opt/rocm`), g++ 15.2.0, clang 21, cmake 4.2.1, 16 cores.

## Mutation check of the new host checks

Each mutant is a one-line edit of the CUDA-free rules applied to a copy of the header under the
evidence directory; the unchanged test file must fail.

| mutant | edit | outcome |
|---|---|---|
| mutA | drop `qtype != facts.head_qtype` | 4 FAIL lines, exit 1 |
| mutB | drop `if (!facts.head_present) return false;` | 2 FAIL lines, exit 1 |
| mutC | `head_storage_aligned(...) == facts.head_storage_aligned` → `return true` | 3 FAIL lines, exit 1 |
| mutD | drop `src.row_bytes == facts.embedding_row_bytes` | 2 FAIL lines, exit 1 |
| mutE | FP8 storage check accepts a null `e8m0` | 3 FAIL lines, exit 1 |
| mutF | `BF16` classification drops `!is_fp8` | 3 FAIL lines, exit 1 |

mutA first exposed a real gap: the K-quant same-kind/different-qtype case was not covered. The test
now also pins Q4_K vs Q5_K/Q6_K/Q8_0 and BF16+is_fp8 against FP8_B32 facts, which is what mutA now
catches.

## Source hashes after the first round (superseded by the F1/F2/F5 hashes at the end)

```
9f9c7b33e3a4206f9560d9158f7f2380baeddbe9d6bca3d7cac041a6a08b3a11  engine/include/strata/nemochonk/nc_dflash2_weights.hpp
f366ecc1402dbe968590b87cee14ea5f58261c33fd46a23efb2ca7be7b59671a  engine/src/nemochonk/nc_dflash2_checkpoint.hpp
fa7b64fea8c1261ff3a5b4257a07ee2c7220479e0eade037f1a5de7ff43984ac  engine/src/nemochonk/nc_dflash2_checkpoint.cu
e5958cc90cc56b5424511e9d83c9ff3a62236678fe08d8eec61990fb7a79422d  engine/tests/nemochonk/test_dflash2_weights.cpp
```

Sizes: 39498 B / 938 lines, 8211 B / 174 lines, 21356 B / 544 lines, 51817 B / 1176 lines.

## Limits and skips

- No GPU execution: no device was selected, no allocation, no kernel, no `load()` success path. The
  retention assignment inside `load()` is compile- and source-verified only; the builder happy paths
  now run on the host with synthetic state (see F5 below), which is not a device run.
- The probe runs with an empty device list on purpose; it proves the fail-closed branch, not the bound one.
- `nc_engine.cu` is buildable here; my first standalone attempt failed only because that command
  omitted `-I engine`. Correction of an earlier claim in this journal (see the correction section at
  the end): `engine/third_party/stb/stb_image.h` is tracked and present, and the CMake target
  `nemochonk_core` puts the engine root on the include path (`target_include_directories` with
  `${_engine_root}`), so the real build compiles the TU. It is not edited by this slice and its use
  sites (`preflight`/`load`/`reset`) are untouched.
- No numerical or GPU-bit parity claim. No perf claim.
- No caller is wired: `nc_engine.cu` and the head/hproj device launchers still take their own view
  mappings; switching them to `head_actuals()`/`hproj_actuals()` belongs to the runtime lane.
- Not touched, other lanes own them: `nc_dflash2_buffer_owner.hpp`, `nc_dflash2_buffers.hpp`,
  CMakeLists, `nc_main.cpp`, `brainfile.txt`.
- No commit and no staging: the merge index already carries thousands of staged entries from the
  parent merge, so a scoped commit would either sweep them or need a pathspec commit the operator has
  not authorized.
## Concurrent change during validation

Another lane edited `engine/include/strata/nemochonk/nc_dflash2_taps.hpp` (8977 B, mtime 03:15:30)
while this slice was validating; `nc_dflash2_weights.hpp` includes it, so the registered targets
rebuilt at 03:17. The four files of this slice were byte-identical before and after (hashes above,
measured 03:18:01), and the focused suite was re-run on the rebuilt objects: 11/11 passed, 1.41 s.
No file of this slice was touched by that lane.


## Correction: nc_engine.cu buildability (2026-12-24)

An earlier version of the limits list above said this tree has no `third_party/stb/stb_image.h` and that
`nc_engine.cu` is unbuildable here for any lane. Both statements were wrong and are corrected here.

| claim | reality | source |
|---|---|---|
| `third_party/stb/stb_image.h` is missing | present and tracked: `engine/third_party/stb/stb_image.h` (276.4K), with `git ls-files engine/third_party/stb` listing `LICENSE`, `UPSTREAM.md`, `stb_image.h` | direct `ls -l` and `git ls-files` |
| `nc_engine.cu` cannot build | builds: `nemochonk_core` puts the engine root on its include path (`target_include_directories(nemochonk_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${_engine_root}/include ${_engine_root} ...)`), which is what resolves the quoted `third_party/stb/stb_image.h` from `nc_mmproj.hpp:24` | `engine/src/nemochonk/CMakeLists.txt:127-135` |
| — | the real CMake build compiled the TU: `[11/31] Building HIP object CMakeFiles/nemochonk_core.dir/nc_engine.cu.o` | `out/nc_hip_fix_20261224/build_standalone_after.log:10575` |

The failure I recorded came from my own standalone invocation, which passed `-I engine/include
-I engine/src/nemochonk` but not `-I engine`, so the quoted include could not resolve. Re-run with the
engine root on the include path, compile-only, no device:

```
nvcc -std=c++17 -O2 -arch=sm_80 -I engine -I engine/include -I engine/src/nemochonk \
     -c engine/src/nemochonk/nc_engine.cu -o out/nc_dflash2_bind_facts_validation/obj/nc_engine_sm80.o
  -> exit 0, 1330312 B object; only warning is stb's own "delays_size was set but never used"

/opt/rocm-6.1.0/bin/hipcc -std=c++17 -O2 --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
     -I engine -I engine/include -I engine/src/nemochonk -I engine/include/strata/hip_compat \
     -include engine/include/strata/hip_compat/cuda_runtime.h \
     --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13 \
     -c engine/src/nemochonk/nc_engine.cu -o out/nc_dflash2_bind_facts_validation/obj/nc_engine_gfx906.o
  -> exit 0, 1370136 B object; 231 host warnings, all from the pre-existing HIP shim/engine code
```

Attribution of the mistake: I looked for `third_party/stb` at the repository root (where `third_party/`
holds other vendored trees) and generalised from that listing. The include is relative to the engine
root, not the repository root. No source, staging, brainfile or other-lane file was touched by this
correction; only this journal and the evidence notes below.

## Audit follow-up F1, F2, F5 (2026-12-24)

Source of the rules cited below: `nc_dflash2_head_plan.hpp:131` and `:236-260` (plan measures
chunk byte offsets from the activation base and adds `nc_dflash2_draft_head_input_row_start = 1`
itself), `nc_dflash2_hproj_launch.hpp:6-9` (`A = input + 6144 bytes (x_draft = x[row 1])`), and the
existing pinned-offset tests `test_dflash2_head_plan.cpp:178-186` and `nc_dflash2_head_test.cpp:224-232`
(6144 / 43008 / 79872 at K=3072).

### F1 — activation base contract documented

The builders hand the caller's pointers straight to the approved plans, and those plans add the pinned
row-1 offset themselves. Nothing in the new API said so, so a caller could pass a pointer already
advanced by one row and silently project rows 2..16.

| file | change |
|---|---|
| `nc_dflash2_checkpoint.hpp` | file header now states both projections consume the base of the pinned 16-row block and add the row-1 offset themselves; `head_buffer_actuals()` documents activation = block base (row 0 first), logits = base of the 15-row output, both passed through unchanged; `hproj_actuals()` documents `Dflash2HprojBufferActuals.input` = same block base with the 6144 B offset added by the adapter |
| `nc_dflash2_checkpoint.cu` | builder comments repeat the same contract at the assignment site (activation not advanced here; hproj activation never touched here) |

No behaviour changed: the code already passed the pointers through unchanged, which is correct.

### F2 — is_fp8 versus head kind, evaluated

Finding: `head_kind_of()` gives `is_fp8` precedence, so `is_fp8=true` on F16, F32 or a K-quant
classifies as `FP8_B32`, while `dflash2_head_projection_validate()` refuses exactly that combination
("F16/F32/K-quant head has is_fp8 set"). Retained facts could therefore name `FP8_B32` for a view the
head wrapper can never project, and a runtime would learn that only at projection time.

Decision: classification stays exactly as it is — it is the loader's pre-existing rule and it drives
`dflash2_head_projection_contract()`, so changing it would change which checkpoints load, which is
semantic drift the audit asked to avoid. Instead one new CUDA-free rule,
`dflash2_detail::head_fp8_flag_ok(qtype, is_fp8)` (true only for BF16 or FP8_B32 when the flag is set),
is checked in two places: first in `head_matches_facts()` and first in `head_actuals()`, the latter
with its own message naming the wrapper. Effect:

| (qtype, is_fp8) | kind | load() acceptance | head_actuals() |
|---|---|---|---|
| BF16, false | BF16 | unchanged | served |
| BF16, true | FP8_B32 | unchanged | served |
| FP8_B32, either flag | FP8_B32 | unchanged | served |
| F16 / F32 / K-quant, false | F16 / F32 / KQuant | unchanged | served |
| F16 / F32 / K-quant, true | FP8_B32 | unchanged | refused, "is_fp8 set on a qtype the head projection routes by qtype alone" |
| UNKNOWN / unrouteable, true | FP8_B32 | unchanged | refused |

Every type the wrapper projects is still served; nothing that used to load stops loading. The only
change is that the impossible combination fails at the actuals boundary with a precise reason instead
of later inside the wrapper. Stated plainly: this is a deliberate fail-closed narrowing at the builder,
not at the load gate, and the asymmetry (load accepts, actuals refuse) is intended and documented.

### F5 — host-only happy path for the builders

`out/nc_dflash2_bind_facts_validation/probe_loaded_actuals.cpp` (sha256
9b93634ca11233ecf82599440dedbc3a61eb18b47a5649a0b830a84cfcb328e6, 209 lines) builds the state
`load()` would leave behind out of plain host memory — facts assembled with the same helpers `load()`
uses, a borrowed BF16 head view, an embedding table, a hidden-projection view into a slab buffer and a
K-quant scratch — sets `ownership.bind_loaded()` and drives every builder. It runs with
`CUDA_VISIBLE_DEVICES=` and touches no CUDA runtime call.

Covered: BF16 head mapping (bf16 set, raw/e8m0 null, rows/cols/qtype/flag), FP8_B32 head (raw + e8m0),
BF16-uploaded-as-FP8 head, the F16+is_fp8 refusal with an untouched output object, head dimension
drift, embedding `row_bytes` drift, empty hproj view, activation/logits pass-through, the retained
scratch being served writable (a write through `activation_scratch` lands in the bound buffer), and
`reset()` clearing the facts, the scratch pointer and every builder.

Honest limits of that probe, stated rather than papered over: it is synthetic state. No cudaMalloc, no
device memory, no `load()`, no kernel. `is_loaded()` is ownership flags, so a host test can reach the
builders without a device, and the builders are pure field translation, which is exactly what the probe
pins. The probe clears the synthetic slab pointer before destruction so
`~Dflash2DraftWeights()` → `reset()` cannot call `cudaFree` on host memory. Still untested: the
retention assignment inside `load()` (needs a device and a checkpoint), and any real `cudaMalloc`ed
slab.

### Checks, round 2 (all exit 0 unless marked)

Evidence: `out/nc_dflash2_bind_facts_validation/validation_round2.log`, per-step logs beside it,
`round2_validation.sh`, `run_mutants_round2.sh`.

| check | result |
|---|---|
| gcc15 `-O2 -Wall -Wextra -Werror` host test build + run | 0 / 0, 8/8 PASS |
| gcc15 `-O1 -g -fsanitize=address,undefined` build + run | 0 / 0 |
| clang++ `-O2 -Wall -Wextra -Werror` build + run | 0 / 0 |
| header-order `-fsyntax-only -Woverflow` | 0 |
| nvcc sm_75 / sm_80 / sm_90 `nc_dflash2_checkpoint.cu` | 0 / 0 / 0 |
| nvcc sm_80 `-Xcompiler "-Wall -Wextra -Werror"` same TU | 0 |
| nvcc sm_80 block/absorb/compose `_device.cu` (include the changed header) | 0 / 0 / 0 |
| hipcc 6.1.0 gfx906 checkpoint + three device TUs | 0 / 0 / 0 / 0 |
| hipcc 7.15.0 gfx906 checkpoint | 0 |
| unloaded-actuals probe, `CUDA_VISIBLE_DEVICES=` | 0 |
| loaded-actuals probe, `CUDA_VISIBLE_DEVICES=` | 0 |
| `ctest -R 'dflash2\|SI_SECRET'` on `build-cpu-check` | 17/17 passed, 1.42 s |
| `nc_engine.cu` nvcc sm_80 and hipcc 6.1.0 gfx906 compile-only | 0 / 0 (see the correction section) |

### Mutation checks for the new rules

| mutant | edit | outcome |
|---|---|---|
| mutG | drop `if (!head_fp8_flag_ok(qtype, is_fp8)) return false;` from `head_matches_facts` | host test exit 1, 2 FAIL lines |
| mutN | builder-level flag guard `if (false)` | loaded probe exit 1: the facts guard still refuses, only the message changes, so both layers are exercised |
| mutO | `w.cols = head->K + 1;` in `head_actuals` | loaded probe exit 1 (`head_out.cols == kCols`) |
| mutP | advance the activation pointer by 6144 B in `head_buffer_actuals` | loaded probe exit 1 (`buf_out.activation == g_activation`) |
| mutA-mutF (earlier) | classification/guard edits in the CUDA-free rules | each 2-4 FAIL lines, exit 1 |

### Source hashes after the F1/F2/F5 follow-up

```
b6bea477db875bd890e1a21494ade31a529c72cf2f3207808002a54ed3499ecb  engine/include/strata/nemochonk/nc_dflash2_weights.hpp
7e64b2909787cf2b104aab9f00310afed1164eceba0126dd445843ef3c0d6cbd  engine/src/nemochonk/nc_dflash2_checkpoint.hpp
6665d4899a47edb19e23970ef34454a44138188a83ce3d44bc979647035deebc  engine/src/nemochonk/nc_dflash2_checkpoint.cu
76693a67179a37045f07544e78f4b71614ffe5fe536dc7b7c1e492c905610808  engine/tests/nemochonk/test_dflash2_weights.cpp
```

Sizes: 40734 B / 963 lines, 9255 B / 188 lines, 22327 B / 558 lines, 54176 B / 1216 lines.
No commit, no staging, no source outside the four files above and the evidence directory.
