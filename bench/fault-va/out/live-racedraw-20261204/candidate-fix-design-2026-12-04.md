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
| the other live path: `Gemm::init` (the Qwen3.6 engine's prompt GEMM handle) | `gemm.cu:744`, create at `:747`; called by `src/qwen35/q36_engine.cu:1410` |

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
| compile gate | `cmake/hip_backend.cmake:84-87` (`if(TARGET roc::rocblas)` sets `STRATA_ROCBLAS_AVAILABLE`) |

The shipped pin was built **without** `STRATA_ROCBLAS_AVAILABLE`. Measured on the pin binary
(`run/castagna-ab-pin-20261203-fix1/strata-engine`, sha256 `28c31860...79db4`):
`STRATA_ROCBLAS_TUNING` 0 occurrences, "rocBLAS tuning enabled" 0, "rocBLAS solution" 0, "hipBLASLt" 0. Compare
`STRATA_DBG_FEAT` 1, `STRATA_HIP_PROMPT_F16` 1. So option 3.1(ii) below **needs a rebuild**. The tuner source IS at
the pin (`tools/hip/tune_rocblas.cpp`, a CMake target at `CMakeLists.txt:1316`); what is absent is the compiled
target and `STRATA_ROCBLAS_AVAILABLE` in the shipped binary.

---

## 2. The discriminating-experiment sequence

All three boot through the established pattern, which already exists and must be reused:
`bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh` + `diag_stop.sh`, driven by
`divergence-withinboot-20261203/run_withinboot_repeat.sh` (one boot, N sends, `--key NAME`, `--arm-config PATH`),
sends by `bench/ab-v0210/rpcprof/ab9_driver.py` (one call = two identical bodies), analysis by
`analyze_withinboot.py`. Fixed tuple: template `1367e0c0...`, prompt `c773f0e4...`, ctx 663838, max_tokens 1024,
port 8009, greedy temp 0.

**Cost baseline (measured):** the DC-DC1 window did 8 cold sends in 41.7 min end to end, 00:28:29 (armconfig) to
01:10:12 (stop), including boot and teardown (`window-progress.tsv:35`, `:46`). 8 sends therefore fit one window
of that size, and 8 is the sample size every arm below uses.

### (a) `STRATA_DBG_FEAT` ids dump. The only test that localizes a layer. Not runnable on the two-stage split as it stands.

**Blocker: the dump file cannot be parsed on a two-stage boot.**

| item | site |
|---|---|
| the file object is a function-static `std::FILE*`, opened once from `STRATA_DBG_FEAT` | `prefill.cpp:5022`, `:5025` |
| one path for the whole process, no stage suffix | `prefill.cpp:5025` |
| three `fwrite` calls per record, no lock, no `flockfile` | `prefill.cpp:5062-5064` |
| both stage threads run this block | `configs/DC-adapt0-promptcache0.json` sets `layer_split: 30` and `gpu: [0,1]`; `logs/DC-DC1-engine.log:72` (layers 0-29 / 30-47, one hand-off per window) |
| the repo already fixed this exact bug class, for `STRATA_PREFILL_DUMP_R` | `prefill.cpp:7305-7311`: one file per stage, `{dump}.{stage_lb_}` |

The DUMP_R comment gives the reason in the repo's own words: a layer split runs two stage threads that used to
fopen the same path, so the dump "interleaved both stages' rows and could not be checked (W6 report §4)"
(`prefill.cpp:7307-7310`). The DBG_FEAT hook never received that fix. On the DC shape both stages' records land in
one file, interleaved at `fwrite` granularity, and a parser cannot attribute a record to a stage.

So "no rebuild" and "two-stage parseable" are incompatible. The operator chooses:

| option | cost | keeps | gives up |
|---|---|---|---|
| **S1** single-stage ids window | one boot on one card | no rebuild | the two-stage shape. The DC boot was 2-GPU with the split at 30 (`DC-DC1-engine.log:72`), and the first differing counter key was per-gpu (chunk 2 gpu 0, `DC-DC1-analysis.txt`). Single-stage removes the hand-off and the second card, so the race may not reproduce; and 48 layers on one card may not fit at all |
| **S2** rebuild: per-stage dump storage, mirroring DUMP_R | a build of the engine, then a 1-send rehearsal, then the window | the exact measured shape, and one parseable file per stage | nothing on the default path: the change sits inside a block already gated by `STRATA_DBG_FEAT` (`prefill.cpp:5022`), which the default boot never sets |
| **S3** 1-send rehearsal on the current binary | one send and a boot | no rebuild | it cannot make a two-stage dump parseable. On the **current** binary it is the negative control that proves the blocker exists; on the **rebuilt** binary it is S2's gate |

**What S2 must actually change.** A suffix alone is not the fix. The file object is a function-static
(`prefill.cpp:5025`), initialized once by whichever stage thread reaches it first, so appending `.{stage_lb_}` to that
initializer still yields **one** file that both stages write, named for the first stage to win. `STRATA_PREFILL_DUMP_R`
works because its `fopen` is **per call** (`prefill.cpp:7311`), not static. So the static must be replaced by
per-stage storage: a member, or a map keyed by `stage_lb_`, opened on first use per stage. The layer-offset array
`posl[64]` (`prefill.cpp:5034`) **may stay static**: the stages' layer sets are disjoint and `l` is the global layer
index, so the per-layer `pos -> pos + T` chain still holds across both stages' records.

**Recommendation: S2, ordered build -> 1-send rehearsal on the rebuilt binary -> the 8-send window.** S1 changes the
object being measured at the one place the race may live, and it may not boot. A rehearsal **before** the rebuild (S3
on the current binary) cannot gate the fix; it only re-demonstrates the blocker, so it is worth at most one cheap run
and is not a step in the sequence. The gate that matters is the rehearsal **after** the build: it checks two things
at once, that each stage's file parses and that the `pos` chain is intact, and it is what catches a naive
suffix-only patch. S2 is the only option that keeps the DC shape and yields a parseable file, and it is a change
inside an already opt-in research hook, so the default path stays byte-identical by construction rather than by
argument. It is a code change and follows the operator's rule as such: env-gated, default unchanged, and the change
says how it checked that.

**S2 also changes the engine identity of the window.** A rebuild produces a **new pin sha**, and the runner refuses
any other engine: `PIN` and `WANT_SHA` are constants (`run_withinboot_repeat.sh:71-73`), the pin check dies on a
mismatch (`:206-207`), and the running process is re-checked after boot (`:424-425`); the live refusal is
`diag_boot.sh:164-166` (the `:92-94` lines sit in the dry-run branch at `:86` and only print, they never refuse).
`PIN` is a directory, and the edit is more than the sha: the new pin dir must also contain
`rpcw-cuda/strata-expert-helper` (the pair rule, `run_withinboot_repeat.sh:208-211`), or the runner still refuses.
So S2 costs a harness edit as well as a build. The consequence for the evidence: the ids window then runs a
**different engine from DC-DC1**, so its counters and shas are comparable **within that boot only**, never against
DC-DC1's records. That is sufficient for the question the window asks (does send A differ from send B in the same
boot), but it does not extend DC's 8-send result.

#### The hook, line by line

| item | detail |
|---|---|
| gate | `prefill.cpp:5022` reads `STRATA_DBG_FEAT`; strings present in the pin binary (1 occurrence) |
| record | 4 x int32 header `{layer, pos, T, has_router_input}`, then `T*K` ids, then `T*K` bf16 weights (`prefill.cpp:5061-5064`) |
| `K` | the engine's routing topk = the served model's `n_expert_used` (`src/program/generate.cpp:5585` `int64_t K = g.n_expert_used`): **10 for this model**. 16 was an unvalidated assumption: a K=16 stride reads record 2 of a clean dump as a corrupt header (false TORN, 2026-12-04; the real stride is 16 + 16384x40 = 655,376 bytes). The parser's `--topk` default is 10 (erratum amended 2026-12-04) |
| `pos` | per-layer running row offset, `posl[l & 63] += T` (`prefill.cpp:5052-5053`) |
| layer filter | `STRATA_DBG_FEAT_LAYERS`, default `3,4,15,16,27,28,39,40` (`prefill.cpp:5028-5032`) |
| router-input rows | only for a selected layer: extra `T*N` bf16 (`prefill.cpp:5065-5069`) |
| side effect | a `cudaStreamSynchronize` per layer per chunk (`prefill.cpp:5054`), inside the very path whose race is timing-sensitive; see R7 |
| path preserved | `lm_prepare` refuses when `STRATA_DBG_FEAT` is set (`prefill.cpp:7649`), so the boot stays on `run_impl` (`:3604`), the same path the counters live in |

Size control: with `STRATA_DBG_FEAT_LAYERS=-1` (selects nothing; `prefill.cpp:5031` accepts 0..63 only) the dump is
ids and weights only, about 640 KiB per layer per chunk: 48 layers x 8 chunks = ~246 MB per send. With the default
8 layers it adds `T*N*2` = 84 MB per selected layer per chunk, about 5.4 GB per send. **Use `-1`.**

Boot shape:

```
run_withinboot_repeat.sh --key RACEIDS1 --arm-config configs/RACEIDS1.json
  configs/RACEIDS1.json = DC-adapt0-promptcache0.json plus two .env keys:
    STRATA_DBG_FEAT        = /home/srcds/strata-window-dumps/RACEIDS1-feat.bin
    STRATA_DBG_FEAT_LAYERS = "-1"
  sends: 8 (four driver calls) -- needs the sends flag below
```

Both keys go in the derived config, not the shell. The runner derives the boot config from the arm config and then
warns that any `STRATA_*` variable present in the shell but absent from the config reaches the engine unrecorded
(`run_withinboot_repeat.sh:278-291`). The window's identity proof is that config's digest (`:35`), so a shell
export would leave the dump's two keys outside the proof of what ran.

**Harness work this window needs, before any boot.**

| work | site | why it does not exist yet |
|---|---|---|
| a sends flag | `run_withinboot_repeat.sh:458` (`for i in 1 2 3 4`) | the loop is hardcoded to four driver calls, 8 sends (`:440`); there is no `--sends` |
| an ids parser | `analyze_withinboot.py` | `--run` is `action="append", required=True` (`:886`), and the file contains zero occurrences of "feat": no `STRATA_DBG_FEAT` reader exists |
| a record reader | new | the dump is binary: 4 x int32 header, then `T*K` u16 ids, then `T*K` u16 weights (`prefill.cpp:5061-5069`), where K = the engine's `n_expert_used` (`generate.cpp:5585`, 10 for this model - 16 was an unvalidated assumption, and the parser's `--topk` default is now 10) |
| drop the logits dump | `run_withinboot_repeat.sh:112`, `:173`, `:312` | the runner always injects `STRATA_LOGITS_DUMP` (~0.5-0.8 GB per send, ~5 GB per window, `:216`); the ids window does not read it |

The parser must detect interleaving rather than silently mis-attribute. Records are self-describing
(`{layer, pos, T, has_router_input}`, `prefill.cpp:5061`), so in a per-stage file the `pos` values must chain
`pos -> pos + T` within each layer; a file that breaks the chain is torn, not a result.

The parser must also tolerate a **truncated tail**. The hook never flushes or closes the file: there is no `fflush`
and no `fclose` anywhere in the block (`prefill.cpp:5056-5070`), so the last buffered record can be lost when the
window stops. S2's rebuild is the natural place to add a flush at chunk exit; until then a short final record is
expected, not evidence.

Decision rule. The dump has three observables per (layer, chunk): **ids**, **weights**, and optionally the router
input. Compare send A against send B, chunk 1 first, all 48 layers:

| outcome | reading | consequence |
|---|---|---|
| chunk-1 ids differ at layer L, and L is the **first routed layer** | nothing upstream of L ran an expert GEMM | **candidate 3 confirms** at the entry layer; the next step is the embedding and the first block's attention, the recon target named in s3.2 |
| chunk-1 ids differ at layer L, and L is **not** the first routed layer | L's router read L-1's expert output through attention, so a difference at L is inherited, not originated | this **localizes the ENTRY LAYER to L**; candidate 1 stays live at L-1, and the row is read exactly as the chunk-2 row below is |
| chunk-1 ids identical, weights differ | the router's own logits differ (the `bf16_proj` gate GEMM, `prefill.cpp:5015`), not the expert GEMMs | a **fourth** candidate: non-determinism in the BF16 router projection; still a GEMM, a different one |
| chunk-1 ids and weights identical, first ids difference at chunk 2 layer L | chunk 1's own routing was stable, the values it wrote were not | **candidate 1 strengthens**, and the dump brackets the first routing boundary crossed |
| all 8 sends identical | no divergence drawn | inconclusive; repeat. With p = (5,1,1,1)/8, 8 sends agree by chance 2.3% (double-cold-result s7.3) |

Limit to state up front: weights are stored as bf16 truncation of the float (`prefill.cpp:5060`), so a difference
below bf16 resolution is invisible in this dump. A tie in "weights" is therefore a coarse tie, not a bit-exact one.

Cost: 8 sends in one boot, measured at 41.7 min wall including boot and teardown (`window-progress.tsv:35`, `:46`),
plus the harness work above and, under S2, a build, a 1-send rehearsal on the rebuilt binary, and a harness edit to
the pin sha (s5). 8 sends is the size because the event is 3/8: 4 sends agree by chance 15.3%, 8 sends 2.3%
(double-cold-result s7.3). It also restores the counter grouping as a free second detector, so the ids window is
compared exactly as DC was **within its own boot**. Under S2 that boot runs a rebuilt engine, so its counters and
shas are not comparable against DC-DC1's records (s5).

### (b) `STRATA_HIP_PROMPT_F16=0`, same window shape. No rebuild. NOT a cross-arm comparison. Not affected by the blocker.

What the env actually gates, at the pin:

| effect | site |
|---|---|
| `prompt_f16()` returns false | `gemm.cu:598` |
| `f16_io_` false, so `f16_inplace` is never entered | `gemm.cu:1187` |
| the expert GEMM falls to the FP32-out `cublasGemmEx` | `gemm.cu:1250-1253` |
| `bf16()` leaves its `f16_io_` branch | `gemm.cu:1059` |
| the activation image becomes BF16, not FP16 | `prefill.cpp:2189`, `kernels.cu:2761` |
| BF16X2 stays **off**: `bf16x2_mode(bool f16_io)` returns `f16_io ? 0 : v`, `v` defaults to 0, and `STRATA_PREFILL_BF16X2` is unset in the DC config | `prefill.cpp:466-473`; `configs/DC-adapt0-promptcache0.json` `.env` |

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

Cost: same shape as (a) but with no dump, so no stage-file blocker: 8 sends, ~42 min measured (`window-progress.tsv:35`, `:46`).

### (c) `STRATA_PREFILL_HELPER=0`. Candidate 2.

| item | site |
|---|---|
| the prompt tier is armed only when the env is 1 | `src/program/generate.cpp:12902-12909` |
| the value-return path | `src/core/expert_helper_socket.cpp:642-687` |
| row validation (the only value check) | `src/core/expert_helper_socket.cpp:60-101` |
| quantisation acceptance rules the helper's rows must meet | `src/core/expert_helper_socket.cpp:108-171` |

Boot: the same 8-send window with `STRATA_PREFILL_HELPER=0` (and drop `STRATA_PREFILL_HELPER_PIPE`). No dump, so no blocker. Decision:

| outcome | reading |
|---|---|
| still diverges | **candidate 2 excluded** |
| becomes identical | candidate 2 confirmed; then the next probe is a per-row sha of the helper reply for identical claims, which does not exist yet and would be new code |

Prior evidence already argues against candidate 2: the helper counters follow the routing (identical on the five
matching sends), and every helper window is accounted with zero timeouts and zero fallbacks
(double-cold-result L3, D4). Treat (c) as the cheapest confirmation of a weak candidate, and run it **after** (a),
not before.

Cost: ~42 min, and it also removes the helper's speed contribution, so its walls are not comparable.

### Recommended order

| # | boot | prod-down | why here |
|---|---|---|---|
| 1 | arm (a) DBG_FEAT, 8 sends | ~42 min + the S2 build and harness edit | the only test that localizes a layer and splits all candidates; blocked on the stage-file decision (s5) |
| 2 | arm (b) F16=0, 8 sends | ~42 min | decisive on candidate 1 vs everything else, no rebuild, no blocker |
| 3 | arm (c) helper=0, 8 sends | ~42 min | closes the weakest candidate cheaply |

The experiment arms above are (a)/(b)/(c); the stage-file options in s5 are S1/S2/S3. They are separate sets.

If the operator takes S1 or S3 in s5 — no rebuild — then the no-rebuild arms (b) and (c) can run first while the
dump decision is settled, and none of their results depend on the dump.

---

## 3. The fix design per outcome

### 3.1 If candidate 1 (the FP16-out expert GEMM is not bit-reproducible)

Three options, in the order to try them. Option (i) is the design; (ii) and (iii) are the fallbacks.

**(i) Pin the handle to atomics-not-allowed.** The design.

| item | detail |
|---|---|
| call site | immediately after `cublasCreate` in `Gemm::init_external`, i.e. after `src/prefill/gemm.cu:676` |
| scope of the pin | the handle is **per-prompt, not per-expert**: it is the one `handle_` (`gemm.cu:680`) used by the router `bf16_proj`, the dense projections (`cublasSgemm`, `gemm.cu:1024`, `:1125`, `:1217`), attention, and the expert GEMMs (`cublasGemmEx`, `:1164`, `:1231`, `:1250`, `:1332`) |
| why the cost is whole-prompt | atomics mode is a property of the handle, so the opt-in A/B must measure the **whole prompt**, not the expert GEMMs alone |
| `Gemm::init` left unpinned | `Gemm::init` (`gemm.cu:744`, handle at `:747`) is **not** test-only: it is the Qwen3.6 engine's prompt GEMM handle (`src/qwen35/q36_engine.cu:1410`) as well as what the parity tools call (`tests/hip/gemm_f16_io_parity.cpp`, `tests/hip/prefill_gemm.cpp`, `tests/hip/prefill_hcd_exact_parity.cpp`). Leaving it unpinned is right for this box, because the served family takes `init_external`; the consequence is stated: the Qwen3.6 prompt path stays atomics-allowed and is knowingly out of scope. Pinning it would also move the parity tools' cuBLAS reference bits |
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

**Forwarding is settled, and it is not the hard part.** `objdump -d /opt/rocm-6.1.0/lib/libhipblas.so` shows
`hipblasSetAtomicsMode` calling `rocblas_set_atomics_mode@plt` directly (`57a3f`, one hit), so hipBLAS 2.1 forwards
the mode to the rocBLAS handle it holds. No cast or deprecated direct call is needed.

**The honest residual:** `HIPBLAS_ATOMICS_NOT_ALLOWED` only excludes solutions that use atomics. It does **not**
promise bit-reproducibility on gfx906 — the library may still pick different non-atomic solutions, and gfx906's own
kernels are not covered by the promise. **The sha gate decides, not the header:** the pin is accepted only when
temp-0 sends match.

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

The value path is `ExpertHelperClient::finish` (`src/core/expert_helper_socket.cpp:642`) ->
`window_reply_take` (`:669`) -> `validate_rows_payload` (`:60-101`). The protocol already pins the pairing
(stage-4 window slots, `:653-668`) and the length exactly (`:69`). Where non-determinism could still enter:

| place | note |
|---|---|
| the helper's own quantise/dequantise of the activation | the acceptance rules at `src/core/expert_helper_socket.cpp:108-171` define what "same input, same bits" means |
| the helper's row set for a claim set | `select_prompt_rows` (`src/core/expert_helper_socket.cpp:214`, declared in `include/strata/core/expert_helper_socket.hpp:65`) is a host scan; deterministic given `cnt` |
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
| R7 | the dump inserts a `cudaStreamSynchronize` per layer per chunk (`prefill.cpp:5054`) into the very path whose race is timing-sensitive — a **confound**, not a cost | a **null** result (all sends identical) under the dump is **weaker** than one without it: the sync may have hidden the interleaving. A **positive** result (sends still differ) stands |
| R8 | an 8-send window agrees by chance 2.3% | an identical outcome is inconclusive, not a negative; 4 sends (15.3%) is not used |
| R9 | the pin binary has no `STRATA_ROCBLAS_AVAILABLE` (s1.5) | option 3.1(ii) costs a rebuild, not an env flip |
| R10 | the helper's internal state between requests is unmeasured | candidate 2 can be excluded, not fully explained, by (c) alone |

---

## 5. The recommended first window

One boot: **the `STRATA_DBG_FEAT` ids window, 8 sends, `STRATA_DBG_FEAT_LAYERS=-1`**, on a derived config
(`configs/RACEIDS1.json` = `DC-adapt0-promptcache0.json` plus the two dump keys in `.env`), through
`run_withinboot_repeat.sh --key RACEIDS1`, about 42 prod-down minutes measured for 8 sends.

### The decision the operator must take first

The window cannot run as originally specified. The dump is one function-static `std::FILE*` shared by both stage
threads, written with three unsynchronized `fwrite` calls and no stage suffix (`prefill.cpp:5025`, `:5062-5064`),
while the DC boot ran two stage threads (`layer_split: 30`, `gpu: [0,1]`; `DC-DC1-engine.log:72`). The repo fixed
this exact bug class once already, for `STRATA_PREFILL_DUMP_R` (`prefill.cpp:7305-7311`), and the fix did not reach
this hook. So **"no rebuild" and "two-stage parseable" cannot both hold.**

| option | prod-down cost | shape kept | rebuild |
|---|---|---|---|
| **S1** single-stage ids window | ~1 boot + 8 sends | one card, no hand-off; the race may be split-specific, and 48 layers may not fit | no |
| **S2** rebuild with per-stage dump storage, then the window | a build + a 1-send rehearsal + a harness edit to the pin sha + ~42 min | the exact DC shape, one parseable file per stage | yes |
| **S3** 1-send rehearsal on the current binary | one send | the negative control that proves the blocker exists; not a fix | no |

**Recommended: S2, ordered build -> 1-send rehearsal on the rebuilt binary -> the 8-send window.** Section 2(a)
carries the full argument and the exact code change required. It is the only option that keeps the two-stage shape in which the race
was measured, and its change sits inside a block the default boot never enters (`prefill.cpp:5022` gates on
`STRATA_DBG_FEAT`), so the default path stays byte-identical by construction. S1 changes the object under
measurement exactly where the divergence may live; S3 alone cannot make a two-stage dump parseable.

**S2 changes the window's engine identity.** A rebuild produces a new pin sha, and the runner refuses any other
engine: `PIN` and `WANT_SHA` are constants (`run_withinboot_repeat.sh:71-73`), the pre-boot check dies on a mismatch
(`:206-207`), and the running process is re-checked after boot (`:424-425`); the live refusal is
`diag_boot.sh:164-166` (the `:92-94` lines sit in the dry-run branch at `:86` and only print, they never refuse).
`PIN` is a directory, and the new pin dir must also contain `rpcw-cuda/strata-expert-helper` (the pair rule,
`run_withinboot_repeat.sh:208-211`), or the runner still refuses. So the window's own runner must be re-pointed at
the new binary, with that helper in place, before it will boot. The evidence consequence: the
ids window then runs a different engine from DC-DC1, so its counters and shas are comparable within that boot only,
never against DC's records.

### Why this window is still first

It is the only test that localizes a layer, and one boot returns a three-way answer: a first chunk-1 ids difference
at a non-entry layer localizes the entry layer while leaving candidate 1 live at L-1; ids equal with a weights
difference names the router's own `bf16_proj` projection as a fourth candidate; ids equal with the first difference
at chunk 2 confirms candidate 1 and brackets the boundary it crossed. F16=0 needs a second boot to localize
anything, and the helper probe is aimed at the candidate the existing evidence already disfavours.

8 sends, not 4: the event is 3/8, so 4 sends agree by chance 15.3% and 8 sends 2.3% (double-cold-result s7.3), and
the measured 8-send window is 41.7 min (`window-progress.tsv:35`, `:46`). 8 sends also restores the counter grouping
as a free primary detector, so the ids window is compared the way DC was compared — within one boot. Under S2 that
boot runs a rebuilt engine, so nothing in it is compared against DC-DC1's records.

### Cost, stated fully

| item | cost |
|---|---|
| the rebuild under S2, if chosen | one build of the engine, producing a new pin sha |
| harness: re-point `PIN` and `WANT_SHA` at the rebuilt binary, and make the new pin dir carry `rpcw-cuda/strata-expert-helper` (the pair rule, `run_withinboot_repeat.sh:208-211`; the gates at `:71-73`, `:206-207`, `:424-425`; live refusal `diag_boot.sh:164-166`) | script edit, or the window refuses to boot |
| the 1-send rehearsal on the rebuilt binary | one send; checks per-stage parseability and the `pos` chain |
| harness: a `--sends` flag in `run_withinboot_repeat.sh` (today hardcoded at `:458`, `:440`) | script work |
| harness: an ids parser (no `feat` reader exists; `analyze_withinboot.py:886` takes `--run` only) | new code, must detect torn records |
| harness: drop the always-injected logits dump (`run_withinboot_repeat.sh:112`, `:173`, `:312`; ~5 GB per window at `:216`) | script work; the ids window does not read it |
| the boot itself | ~42 min measured for 8 sends including boot and teardown |

`STRATA_ROUTE_STATS` is not in `DC-adapt0-promptcache0.json`; the runner injects it (`run_withinboot_repeat.sh:312`).
The two dump keys go in the derived config for the same reason the runner injects the rest: so the config digest
that proves the window's identity carries every key the engine saw.

Every number in this document is from the file named beside it, read at the pin or from the DC-DC1 artifacts.
No measurement was taken for this document.