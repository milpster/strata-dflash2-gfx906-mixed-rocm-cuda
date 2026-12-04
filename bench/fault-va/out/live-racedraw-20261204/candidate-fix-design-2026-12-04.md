# Candidate fix design: the per-prefill race (2026-12-04)

Scope: one design document. Read-only over the pin. No builds, no GPU, nothing on :8009.
All source claims are at helper-ipc-diet @ 321023f602 ("the pin"). Every citation is `file:line` at that commit.

Basis: `JOURNAL-live-racedraw-20261204.md`, `divergence-withinboot-20261203/double-cold-result-2026-12-04.md`,
`divergence-withinboot-20261203/logs/DC-DC1-analysis.txt`.

Status: proposal for the operator. The agent promotes nothing.

---

## 0. What is measured, in one table

| fact | value | source |
|---|---|---|
| 8 identical cold prefills, one boot | 4 distinct reply shas (5 copies of one) | double-cold-result s3 |
| counter grouping vs sha grouping | agree on all 28 pairs | double-cold-result s4 |
| first differing counter key | chunk 2 gpu 0 | DC-DC1-analysis.txt |
| signature | per-(chunk,gpu) expert group split wobbles | double-cold-result s4 |
| chunk shapes | identical across all 8 sends | double-cold-result s4 |
| router | deterministic given its input | double-cold-result s7 |
| so | the router's INPUT differed | double-cold-result s7 |

The open question is only **which input** differed. Three candidates, one discriminator each.

---

## 1. The code chain at the pin, verified line by line

### 1.1 The counters

| item | site |
|---|---|
| accumulate (FP16 expert arm, gate/up) | `src/prefill/prefill.cpp:6746` |
| accumulate (FP16 expert arm, down) | `src/prefill/prefill.cpp:6759` |
| reset per chunk | `src/prefill/prefill.cpp:3861-3862` |
| print ("MMQ groups gate/up ... down ...") | `src/prefill/prefill.cpp:7219-7222` |
| print called at chunk exit | `src/prefill/prefill.cpp:7302`, `:7365` |

The label says "MMQ" but this is the FP16 arm: `m.gemm.f16(...)` at `prefill.cpp:6745` and `:6758`.
`STRATA_PREFILL_MMQ=0` in the DC boot config (`configs/DC-DC1.json:105`), and `mmq_plan()` reads it at
`prefill.cpp:1627`. The MMQ accumulate sites (`:6619`, `:6636`, `:6679`, `:6707`) did not run.

### 1.2 How the expert GEMM is reached, and the gate that decides it

| step | site |
|---|---|
| `Gemm::f16` entry | `src/prefill/gemm.cu:1171` |
| the gate: only `f16_io_` takes the FP16-out path | `src/prefill/gemm.cu:1187` |
| `f16_io_` set once per stage | `src/prefill/prefill.cpp:2187-2189` |
| `prompt_f16()` requires `STRATA_HIP_PROMPT_F16=1` | `src/prefill/gemm.cu:588-598` |

**This gate is ON in the measured boot.** `configs/DC-DC1.json:99` sets `STRATA_HIP_PROMPT_F16=1`, and the engine
logged the confirmation line (`logs/DC-DC1-engine.log:63`: "STRATA_HIP_PROMPT_F16=1: the prompt's 16-bit GEMMs run
FP16 in and out"). So every expert GEMM in the DC window did take `f16_inplace`.

### 1.3 The non-deterministic candidate: `Gemm::f16_inplace`

| item | site |
|---|---|
| `Gemm::f16_inplace` | `src/prefill/gemm.cu:1324` |
| rocBLAS table attempt (compile-gated) | `src/prefill/gemm.cu:1328-1330` |
| the call that actually runs | `src/prefill/gemm.cu:1332-1336` |

The call is `cublasGemmEx(..., CUBLAS_GEMM_DEFAULT)`. **Correction to the working assumption:** on this box the
shim does not map it to `rocblas_gemm_ex(algo, solution 0, flags 0)`. The shim has two branches:

| branch | condition | what `cublasGemmEx` is |
|---|---|---|
| hipBLAS 0.54 | `#if hipblasVersionMajor == 0` (`include/strata/hip_compat/cublas_v2.h:5`) | `rocblas_gemm_ex(..., algo, 0, 0)` (`:32-41`) |
| hipBLAS >= 1 | `#else` (`:42`) | `hipblasGemmEx` (`:54`) |

The installed hipBLAS is 2.1 (`/opt/rocm-6.1.0/include/hipblas/hipblas-version.h:30,32`). So the build takes the
`#else` branch: the call is **`hipblasGemmEx` with `HIPBLAS_GEMM_DEFAULT`** (`cublas_v2.h:45,54`), which hipBLAS
2.1 forwards to rocBLAS. The substance of the candidate is unchanged — hipBLAS 2.1 documents that its rocBLAS
backend **allows atomics by default**: "By default, the rocBLAS backend will allow atomic operations while the
cuBLAS backend will disallow atomic operations" (`/opt/rocm-6.1.0/include/hipblas/hipblas.h:582-584`). The exact
call layer differs from the earlier note; the exposure does not.

### 1.4 The handle, and the missing determinism pin

| item | site |
|---|---|
| the live path: `Prefill::init` calls `init_external` | `src/prefill/prefill.cpp:2182` |
| `Gemm::init_external` | `src/prefill/gemm.cu:673` |
| **`cublasCreate` (the handle that serves every expert GEMM)** | **`src/prefill/gemm.cu:676`** |
| stream, workspace, math mode | `gemm.cu:683`, `:685`, `:686` |
| test-only path: `Gemm::init` | `gemm.cu:744`, create at `:747` |

There is **no atomics-mode call anywhere** in `src` or `include` at the pin (grep for
`rocblas_set_atomics_mode|hipblasSetAtomicsMode|atomics_not_allowed|ATOMICS_NOT_ALLOWED`: no hits). The handle is
created with the library default, which is atomics-allowed (`hipblas.h:582-584`;
`rocblas-types.h:236-245`). **`gemm.cu:676` is the fix site.**

### 1.5 The rocBLAS table is compiled OUT of the pinned binary

| item | site |
|---|---|
| `RocBlasState`, created only when the env is set | `src/prefill/gemm.cu:453`, `:470-473` |
| table file format and loader | `src/prefill/rocblas_tuning.hpp:41-80` |
| `closest(n,k,ldy,t)` picks the nearest token bucket | `src/prefill/rocblas_tuning.hpp:113-125` |
| the solution-index call | `src/prefill/gemm.cu:563` |
| compile gate | `cmake/hip_backend.cmake:85-87` (`TARGET roc::rocblas`) |

The shipped pin was built **without** `STRATA_ROCBLAS_AVAILABLE`. Measured on the pin binary
(`run/castagna-ab-pin-20261203-fix1/strata-engine`, sha256 `28c31860...79db4`):
`STRATA_ROCBLAS_TUNING` 0 occurrences, "rocBLAS tuning enabled" 0, "rocBLAS solution" 0, "hipBLASLt" 0. Compare
`STRATA_DBG_FEAT` 1, `STRATA_HIP_PROMPT_F16` 1. So option 1.4(ii) below **needs a rebuild**, and the tuner
(`tools/hip/tune_rocblas.cpp`, a CMake target at `CMakeLists.txt:1316`) is not in the shipped tree either.

---

## 2. The discriminating-experiment sequence

All three boot through the established pattern, which already exists and must be reused:
`bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh` + `diag_stop.sh`, driven by
`divergence-withinboot-20261203/run_withinboot_repeat.sh` (one boot, N sends, `--key NAME`, `--arm-config PATH`),
sends by `bench/ab-v0210/rpcprof/ab9_driver.py` (one call = two identical bodies), analysis by
`analyze_withinboot.py`. Fixed tuple: template `1367e0c0...`, prompt `c773f0e4...`, ctx 663838, max_tokens 1024,
port 8009, greedy temp 0.

**Cost baseline (measured):** DC-DC1's 8 cold sends spanned 00:28:29-01:09:26, about 41 min
(double-cold-result s1, "order" row). That is ~5.1 min per send. Boot and teardown add an estimated ~5 min
(not measured separately).

### (a) `STRATA_DBG_FEAT` ids dump. No rebuild. The only test that localizes a layer.

| item | detail |
|---|---|
| gate | `prefill.cpp:5022` reads `STRATA_DBG_FEAT`; strings present in the pin binary (1 occurrence) |
| record | 4 x int32 header `{layer, pos, T, has_router_input}`, then `T*K` ids, then `T*K` bf16 weights (`prefill.cpp:5061-5064`) |
| `pos` | per-layer running row offset, `posl[l & 63] += T` (`prefill.cpp:5052-5053`) |
| layer filter | `STRATA_DBG_FEAT_LAYERS`, default `3,4,15,16,27,28,39,40` (`prefill.cpp:5028-5032`) |
| router-input rows | only for a selected layer: extra `T*N` bf16 (`prefill.cpp:5065-5070`) |
| side effect | a `cudaStreamSynchronize` per layer per chunk (`prefill.cpp:5054`); walls get longer, shas do not change |
| path preserved | `lm_prepare` refuses when `STRATA_DBG_FEAT` is set (`prefill.cpp:7650-7653`), so the boot stays on `run_impl` (`:3604`), the same path the counters live in |

Size control: with `STRATA_DBG_FEAT_LAYERS=-1` (selects nothing; `prefill.cpp:5031` accepts 0..63 only) the dump is
ids and weights only, about 640 KiB per layer per chunk: 48 layers x 8 chunks = ~246 MB per send. With the default
8 layers it adds `T*N*2` = 84 MB per selected layer per chunk, about 5.4 GB per send. **Use `-1`.**

Boot shape:

```
run_withinboot_repeat.sh --key RACEIDS1 --arm-config <DC arm config>
  + env STRATA_DBG_FEAT=/home/srcds/strata-window-dumps/RACEIDS1-feat.bin
  + env STRATA_DBG_FEAT_LAYERS=-1
  sends: 4 (two driver calls), not 8
```

Decision rule. The dump has three observables per (layer, chunk): **ids**, **weights**, and optionally the router
input. Compare send A against send B, chunk 1 first, all 48 layers:

| outcome | reading | consequence |
|---|---|---|
| chunk-1 ids differ for some layer L | the divergence is already upstream of the router in chunk 1 | **candidate 3 confirms**; L is the first layer to differ, and the next step is one layer upstream (s4) |
| chunk-1 ids identical, weights differ | the router's own logits differ (the `bf16_proj` gate GEMM, `prefill.cpp:5015`), not the expert GEMMs | a **fourth** candidate: non-determinism in the BF16 router projection; still a GEMM, a different one |
| chunk-1 ids and weights identical, first ids difference at chunk 2 layer L | chunk 1's own routing was stable, the values it wrote were not | **candidate 1 strengthens**, and the dump brackets the first routing boundary crossed |
| all 4 sends identical | no divergence drawn | inconclusive; repeat. With p = (5,1,1,1)/8, 4 sends agree by chance ~15% of the time (double-cold-result s7.3) |

Limit to state up front: weights are stored as bf16 truncation of the float (`prefill.cpp:5060`), so a difference
below bf16 resolution is invisible in this dump. A tie in "weights" is therefore a coarse tie, not a bit-exact one.

Cost: 4 sends ~21 min + boot ~5 min = **~26 min prod-down** (2 sends would be ~16 min but agree by chance 44% of
the time).

### (b) `STRATA_HIP_PROMPT_F16=0`, same window shape. No rebuild. NOT a cross-arm comparison.

What the env actually gates, at the pin:

| effect | site |
|---|---|
| `prompt_f16()` returns false | `gemm.cu:598` |
| `f16_io_` false, so `f16_inplace` is never entered | `gemm.cu:1187` |
| the expert GEMM falls to the FP32-out `cublasGemmEx` | `gemm.cu:1250-1253` |
| `bf16()` leaves its `f16_io_` branch | `gemm.cu:1059` |
| the activation image becomes BF16, not FP16 | `prefill.cpp:2189`, `kernels.cu:2761` |
| BF16X2's low part comes back on | `prefill.cpp:466-473` |

**Is the test clean?** No, not as a value comparison: it changes the router's own input dtype (BF16 instead of the
FP16 image), so the ids legitimately differ from the F16=1 arm. **It is clean as a within-arm repeatability test.**
The question it answers is: does send-to-send identity collapse when the FP16-out GEMM is removed? That is the
right question, and it does not need cross-arm equality.

| outcome | reading |
|---|---|
| F16=0 sends are all identical | the non-determinism is in the FP16-out path; candidate 1 confirmed |
| F16=0 sends still differ | candidate 1 weakened; look at candidate 2 and at the BF16 projections |

Expected speed cost: **unmeasured on gfx906.** The documented 2x prompt gain is gfx103x only
(`docs/AMD_HIP.md:515,780`; the engine's own tip prints only for `gfx103*`, `gemm.cu:604-607`). On this box the cost
is a number the validation window has to produce, not a claim this document can make.

Cost: same shape as (a), ~26 min for 4 sends.

### (c) `STRATA_PREFILL_HELPER=0`. Candidate 2.

| item | site |
|---|---|
| the prompt tier is armed only when the env is 1 | `src/program/generate.cpp:12902-12909` |
| the value-return path | `expert_helper_socket.cpp:642-687` |
| row validation (the only value check) | `expert_helper_socket.cpp:60-101` |
| quantisation acceptance rules the helper's rows must meet | `expert_helper_socket.cpp:108-171` |

Boot: the same 4-send window with `STRATA_PREFILL_HELPER=0` (and drop `STRATA_PREFILL_HELPER_PIPE`). Decision:

| outcome | reading |
|---|---|
| still diverges | **candidate 2 excluded** |
| becomes identical | candidate 2 confirmed; then the next probe is a per-row sha of the helper reply for identical claims, which does not exist yet and would be new code |

Prior evidence already argues against candidate 2: the helper counters follow the routing (identical on the five
matching sends), and every helper window is accounted with zero timeouts and zero fallbacks
(double-cold-result L3, D4). Treat (c) as the cheapest confirmation of a weak candidate, and run it **after** (a),
not before.

Cost: ~26 min, but it also removes the helper's speed contribution, so its walls are not comparable.

### Recommended order

| # | boot | prod-down | why here |
|---|---|---|---|
| 1 | (a) DBG_FEAT, 4 sends | ~26 min | only test that localizes a layer, no rebuild, splits all candidates |
| 2 | (b) F16=0, 4 sends | ~26 min | decisive on candidate 1 vs everything else, no rebuild |
| 3 | (c) helper=0, 4 sends | ~26 min | closes the weakest candidate cheaply |

---

## 3. The fix design per outcome

### 3.1 If candidate 1 (the FP16-out expert GEMM is not bit-reproducible)

Three options, in the order to try them. Option (i) is the design; (ii) and (iii) are the fallbacks.

**(i) Pin the handle to atomics-not-allowed.** The design.

| item | detail |
|---|---|
| call site | immediately after `cublasCreate` in `Gemm::init_external`, i.e. after `src/prefill/gemm.cu:676`; and the same after `gemm.cu:747` for the test path |
| the API to call | `hipblasSetAtomicsMode(handle, HIPBLAS_ATOMICS_NOT_ALLOWED)` |
| declaration | `/opt/rocm-6.1.0/include/hipblas/hipblas.h:847-848` |
| the enum | `HIPBLAS_ATOMICS_NOT_ALLOWED = 0`, `hipblas.h:588` |
| handle type | `typedef void* hipblasHandle_t`, `hipblas.h:100` — the same object `cublasCreate` returned |

**Why not `rocblas_set_atomics_mode`:** it exists (`/opt/rocm-6.1.0/include/rocblas/internal/rocblas-auxiliary.h:89-90`,
enum `rocblas_atomics_not_allowed = 0` at `rocblas/internal/rocblas-types.h:238-245`) but the declaration carries
`ROCBLAS_DEPRECATED_MSG` (`rocblas-auxiliary.h:85-88`), and this tree builds HIP and CXX with `-Werror`
(`CMakeLists.txt:424-425`). A deprecated call is a build break. `hipblasSetAtomicsMode` is not deprecated and takes
the exact handle type. **So: yes, the enum exists in /opt/rocm-6.1.0 — both spellings — and the hipBLAS one is the
usable one.**

Shape of the change, to respect the repo's "new feature is opt-in, default path byte-identical" rule:

1. Add a shim helper beside `cublasSetMathMode` in `include/strata/hip_compat/cublas_v2.h`, e.g.
   `cublasSetAtomicsMode`, which is a no-op on CUDA and calls `hipblasSetAtomicsMode` on HIP.
2. Call it in `init_external` next to the existing `note(cublasSetMathMode(...))` at `gemm.cu:686`, gated by
   `STRATA_PREFILL_ATOMICS=not_allowed` (default: unchanged, atomics allowed).
3. Report the effective mode once in the engine log, so the boot proves what it ran.

Open item to verify at implementation, not assumable here: whether hipBLAS 2.1 forwards the atomics mode to the
rocBLAS handle it holds. The hipBLAS source is not on this box. If it does not, the fallback is a direct
`rocblas_set_atomics_mode` with a cast, wrapped so the deprecation attribute does not meet `-Werror`.

**(ii) Pin the solution via `STRATA_ROCBLAS_TUNING`.** Complementary, and it **needs a rebuild** (s1.5).

Format, at `src/prefill/rocblas_tuning.hpp:41-80`: a header line `STRATA_ROCBLAS_TUNING_V1 <arch> <rocblas version>`,
then rows `f16o <n> <k> <ldy> <t_bucket> <solution|default>`. The loader refuses any arch or version that differs
from the running library (`rocblas_tuning.hpp:52-70`), which is exactly the property a determinism pin wants: a
solution index is only meaningful against one library build. `closest()` picks the nearest token bucket
(`:113-125`), so the expert shapes need one row per bucket, not per T.

The expert shapes to cover (from the engine log, `DC-DC1-engine.log:67` and `:69`): gate/up `n=1280 k=2560 ldy=2560`,
down `n=2560 k=640 ldy=2560`. Because the path is per-expert (`groups_gu == ngx_gu`, double-cold-result s4), T
varies per launch; a bucket table of a handful of rows per shape covers the observed range.

Cost: a rebuild of the pin, plus a tuner run (`tools/hip/tune_rocblas.cpp`). Two prod-down windows, not one.

**(iii) Fallback if neither yields bit-reproducibility on gfx906.** Two forms, both behaviour changes that need
operator sign-off:

| form | what | cost |
|---|---|---|
| narrow | keep `STRATA_HIP_PROMPT_F16=1` everywhere except the expert GEMMs, i.e. force `f16_inplace`'s default branch to the FP32-out call (`gemm.cu:1250`) | unmeasured on gfx906; the FP16 path exists for prompt speed |
| wide | `STRATA_HIP_PROMPT_F16=0` for the whole prompt path | larger, and it also changes the router's input dtype (s2b) |
| custom kernel | a deterministic F16 GEMM for these two shapes | a new kernel and its parity test; largest effort |

**A fix that costs the measured speed is not acceptable without operator sign-off.** The validation window
measures both halves, speed and memory, beside the sha gate.

### 3.2 If candidate 3 (chunk 1 already differs)

No fix yet. The dump localizes the first differing layer L, and the next recon step is one layer upstream of L's
router input: the attention output or the residual add that feeds it, for chunk 1. The design names only the
target; the investigation continues there.

The pin already contains a causal tool for exactly this split, and it should be the second probe:
`STRATA_DBG_ROUTE_OVERRIDE` (`prefill.cpp:5023`, reader `:5036-5049`, application `:5071-5074`). It replaces the
routing of the listed layers with ids and weights read from a file. Forcing every layer's routing to be identical
across sends separates the two halves cleanly:

| result with routing pinned | reading |
|---|---|
| sends become identical | the divergence is routing-mediated (a near-tie amplified), and the values alone are stable |
| sends still differ | the values alone diverge, independently of routing |

Note: the override file is not the dump file. The reader expects `{layer, pos, n}` then `n*10` ids then `n*10` weights
(`prefill.cpp:5036-5048`), while the dump writes a 4-int header (`:5061`). A small converter is needed; it is CPU
work, no build.

### 3.3 If candidate 2 (the helper's returned rows differ)

The value path is `ExpertHelperClient::finish` (`expert_helper_socket.cpp:642`) ->
`window_reply_take` (`:669`) -> `validate_rows_payload` (`:60-101`). The protocol already pins the pairing
(stage-4 window slots, `:653-668`) and the length exactly (`:69`). Where non-determinism could still enter:

| place | note |
|---|---|
| the helper's own quantise/dequantise of the activation | the acceptance rules at `expert_helper_socket.cpp:108-171` define what "same input, same bits" means |
| the helper's row set for a claim set | `select_prompt_rows` (`:214-280`) is a host scan; deterministic given `cnt` |
| the helper's GPU GEMM | the same class of exposure as 3.1, on the 3080 |

The pin would be the same kind of handle-level pin on the helper side, plus a per-row sha dump of the reply for
identical claims (new code). Do not build this until (c) shows divergence persists with the helper off.

---

## 4. Risks and limits

| # | risk or limit | consequence |
|---|---|---|
| R1 | the default path must not regress (the operator's rule, `AGENTS.md`) | every fix lands opt-in behind an env; with the env unset the bytes are unchanged, and the change says how it checked that |
| R2 | any behaviour change is gated by the validation window | pass signal is temp-0 sha equality on greedy sends, template `1367e0c0`, port 8009, memory fields recorded beside speed; the operator's regime, unchanged |
| R3 | prod-down windows are operator-authorized | the agent schedules none and promotes nothing |
| R4 | the atomics pin may cost speed | measured in the same window; no speed claim without its memory cost |
| R5 | the F16=0 cost is unmeasured on gfx906 | the documented 2x is gfx103x only (`docs/AMD_HIP.md:515,780`) |
| R6 | the dump's weights are bf16-truncated (`prefill.cpp:5060`) | a sub-bf16 difference is invisible; a "weights equal" tie is coarse |
| R7 | the dump syncs per layer per chunk (`prefill.cpp:5054`) | walls are inflated; shas and ids are unaffected |
| R8 | a 4-send window agrees by chance ~15% | an identical outcome is inconclusive, not a negative |
| R9 | the pin binary has no `STRATA_ROCBLAS_AVAILABLE` (s1.5) | option 3.1(ii) costs a rebuild, not an env flip |
| R10 | the helper's internal state between requests is unmeasured | candidate 2 can be excluded, not fully explained, by (c) alone |

---

## 5. The recommended first window

One boot: **the `STRATA_DBG_FEAT` ids window, 4 sends, `STRATA_DBG_FEAT_LAYERS=-1`, on the DC arm config**
(`--prompt-cache 0`, `--adapt-every 0`, `STRATA_ROUTE_STATS=1`, `STRATA_PREFILL_HELPER=1`), through
`run_withinboot_repeat.sh --key RACEIDS1`, about 26 prod-down minutes. It is first because it is the only test
that needs no rebuild, keeps the exact measured path (`lm_prepare` refuses, so `run_impl` runs, `prefill.cpp:7650`),
and returns a three-way answer from one boot: chunk-1 ids differing localizes candidate 3 to a layer, weights
differing with ids equal names the router's own projection as a fourth candidate, and ids equal with the first
difference at chunk 2 confirms candidate 1 and brackets the boundary it crossed. The two alternatives each cost
the same window and answer less: F16=0 needs a second boot to localize anything, and the helper probe is aimed at
the candidate the existing evidence already disfavours. Highest information per prod-down minute.

Every number in this document is from the file named beside it, read at the pin or from the DC-DC1 artifacts.
No measurement was taken for this document.
