# Mixed-backend numerical measurement

The original relative-error gate is still open. The older CUDA-only harness is not
an AMD reference. No measured GPU accuracy result follows from the builds below.

## Opt-in tools

`STRATA_P2_DIAGNOSTICS=ON` requires a native-expert gfx906 build. It adds
`p2_measure_hip_reference`, linking the same HIP MMQ library as the primary engine.
The CUDA helper is a separate process. Reference backend, ordinal, device name and
architecture are recorded in report notes. No NVIDIA runtime is linked into the
HIP reference process.

The option also enables `STRATA_P2_DUMP_PREFIX` in that build's engine. On the first
prefill chunk it writes `<prefix>.<layer>.bin` for layers32–47. Each file contains
three int64 dimensions, float activations and int32 routed expert IDs. Device copies
and writes are checked. Existing files are refused, not overwritten. Check every
expected file and the capture log; a partial capture is not a valid fixture.

The option is off by default. The legacy single-layer capture is unchanged. The
new hook is compiled out, not merely disabled by an environment variable.

## Validation produced here

On 2026-11-02, `build-mixed-gpu/nmse-reference1/build.log` recorded:

- Full default CUDA/gfx906 builds, followed by the opt-in gfx906 build, with `-j11`.
- Default primary and helper executable hashes identical to the preceding build.
- Six CTests per backend passed, including the real CPU reporting test.
- All52 Python writer/build-boundary/report tests passed in1.66seconds.
- HIP runtime from ROCm6.1 and engine rocBLAS from `~/rocm-gfx906-xnack`.
- Source pins and all four protected executable hashes matched after testing.

The first CPU invocation selected an old reporting binary automatically and raised
fixture errors. That failed log is retained. The passing runs explicitly selected
the real CMake CPU binary with `STRATA_P2_MEASURE_TEST`.

`tools/mixed_gpu/build_p2_diagnostics.sh` is the bounded local build recipe. It uses
the named unprotected validation trees; it never deletes a tree or fetches sources.
Its saved manifests and build log are local evidence, not a portable installer.

## Remaining physical evidence

Use fresh real inputs from at least eight fixtures and all layers32–47. Name the
reference backend and preserve every refusal and coverage gap. Run the strict-v2
auditor before interpreting rows. Keep relative p99.9≤0.005 **and** max≤0.02. Report
absolute error and sum-energy tensor NMSE separately; no NMSE threshold is defined.
MMQ product agreement does not establish complete task-output equivalence.

Do not use the legacy measurement scripts unchanged: their process cleanup and
production restoration do not meet the current supervised canonical contract.

## Measured result — 2026-11-02 (fin1, the first fresh same-input reference run)

Real inputs: the 8 pinned fixtures' first-chunk dumps, all layers 32-47 (128 files,
sha256-pinned). Reference: gfx906 HIP on a Radeon VII; candidate: the CUDA helper
on the RTX 3080. Strict-v2 audit passed (rc 0). 125,350 of 125,350 rows measured,
0 skipped, 8/8 fixtures. Against the rule above: relative p99.9 = 0.00599 FAILS
(> 0.005), relative max = 0.01348 passes (<= 0.02). Separately: absolute p99.9 =
0.00120, absolute max = 0.00254, tensor NMSE = 4.228e-06 (energy error 2.342 /
reference energy 554,050). Coverage: rows only in layers 32-35 — the helper held
1,596 of 7,198 requested expert pairs — and 3 of 7 format pairs; both gaps stay
visible in the report notes. Evidence: `build-mixed-gpu/p2-finish/fin1/`
(measure.json sha256 8557a2e6..., audit.log, per-attempt att1-3 preserved).
MMQ product agreement still does not establish task-output equivalence.

## Measured result — 2026-11-02 (layers 36-47 completed, pooled 32-47 verdict)

The user approved completing the 36-47 coverage with three 4-layer windows over the same
fin1 capture (no recapture; the IQ3_S capacity arm was dropped). Each window ran the same
supervised outage → helper → HIP reference → strict-v2 audit → restore contract, each with
its own report, logs and result file, each restored and smoke-verified before the next:

- W1 36-39: 128,551 rows, 0 skipped, 8/8 fixtures, audit rc 0 (measure-L36-39.json,
  sha256 73b71b6c...). rel p99.9 0.00627 FAILS, rel max 0.02480 FAILS. Separately: abs
  p99.9 0.00279, abs max 0.01182, NMSE 4.332e-06 (9.581 / 2,211,791).
- W2 40-43: 128,383 rows, 0 skipped, 8/8 fixtures, audit rc 0 (measure-L40-43.json,
  sha256 45d1d99e...). rel p99.9 0.00656 FAILS, rel max 0.01696 passes. Separately: abs
  p99.9 0.00284, abs max 0.00643, NMSE 4.534e-06 (8.607 / 1,898,552).
- W3 44-47: 128,195 rows, 0 skipped, 8/8 fixtures, audit rc 0 (measure-L44-47.json,
  sha256 469cfda6...). rel p99.9 0.00693 FAILS, rel max 0.01805 passes. Separately: abs
  p99.9 0.00693, abs max 0.03142, NMSE 4.298e-06 (11.899 / 2,768,492).

`tools/mixed_gpu/pool_p2_reports.py` (7 CPU tests) pooled the four audited reports with
the audit's own percentile method, row-identity uniqueness across reports, and energies
summed as one document would (510,479 rows, all layers 32-47, 0 ref-zero, 0 nonfinite;
`pooled-L32-47.json`). Pooled against the unchanged rule: relative p99.9 = 0.00648 FAILS
(> 0.005) **and** relative max = 0.02480 FAILS (> 0.02). Separately: absolute p99.9 =
0.00421, absolute max = 0.03142, tensor NMSE = 4.363e-06 (32.430 / 7,432,884).

Verdict: the original relative-error gate FAILS for the completed 32-47 coverage and stays
in force unchanged. The gate is not relaxed; absolute error and NMSE are reported
separately and never substituted. MMQ product agreement still does not establish
task-output equivalence. Evidence: `build-mixed-gpu/p2-finish/fin1/` (per-window reports,
audit logs, results, preflight/verify logs) and `build-mixed-gpu/p2-finish/fin1-pooled.log`.

## Input-quantizer diagnostic — 2026-11-03

Opt-in `--quantizer-only` (`5c4d4bdb`) compared the actual MMQ producer with the
helper's actual host quantizer on the same saved inputs. Each device processed
64 rows from each of 8 fixtures at layers32–47: 128 records, 8,192 row observations.
These prefixes overlap (80 distinct layer/input-hash keys), not 128 independent inputs.

| MMQ device | scales different / 655,360 | integers different / 20,971,520 |
|---|---:|---:|
| Radeon VII, HIP | 655,255 | 23 |
| RTX3080 Laptop GPU, CUDA | 655,255 | 40 |

MMQ keeps float32 scales; the helper wire format rounds them to float16. Rounding
MMQ scales to float16 still leaves 7 differing HIP scales and 22 CUDA scales.
Both MMQ runs repeated bit-identically for every record. This establishes a
format/rounding mismatch, not a quantizer race or a complete cause of changed answers.
No expert products, CPU verification or returned messages were measured here.
Evidence: `build-mixed-gpu/repro-q81-evidence3/q64-{hip,cuda}.json`, matching logs,
input/pack manifests and build log (both builds, CPU CTests and52 Python tests pass).
Input, source and protected executable hashes stayed unchanged. The pooled gate still FAILS.

## Controlled CPU/helper expert computation — 2026-11-03

**Measured cause at the expert boundary: placing a CPU expert on the helper changes
its activation arithmetic.** The CPU uses Q8_K (one float32 scale per 256 values)
for the tested IQ gate/up weights. The helper uses Q8_1 (one float16 scale per 32).
These are different inputs to the same weights, not just different GPU brands.

The opt-in `--expert-only` diagnostic (`13057ef8`) ran the first routed expert for
each of two saved `pinned-sample` tokens at layers 32–47: 32 expert observations
per device. The CPU used `native_quant_act`, `native_gu_rows`, `native_quant_h`
and `native_down_rows`. The GPU used the helper's `native_expert_grouped`.
GGUF types, sizes and input/weight hashes were checked. Devices: Radeon VII (HIP)
and RTX 3080 Laptop GPU (CUDA). No helper/server process or generation ran.

Two interventions held the weights and GPU kernels fixed:

1. Transfer the CPU's Q8_K integers and scales to helper wire blocks, rounding
   only the scales to float16. This reduced hidden and output error in all 32
   observations. Hidden error energy fell 99.74%; output error energy fell 94.82%.
2. Transfer the CPU's exact Q8_0 down input and run only the GPU down projection.
   The remaining output difference was at float32 rounding size.

| Measurement | Normal helper input | CPU input transferred |
|---|---:|---:|
| Largest hidden-row max-relative difference | 0.0192743 | 0.000494652 |
| Largest output-row max-relative difference | 0.0276884 | 0.00446645 |

With the exact CPU down input, the largest output-row max-relative difference
was **1.78199e-7**. These use the existing `max_abs / max(row_amax, eps)` metric;
the columns are maxima over 32 observations, not a new acceptance test.

Every repeated GPU output was bit-identical. Observable v1 and normal grouped
outputs matched bit-for-bit in all 32 observations on each device. Final GPU
expert rows also matched bit-for-bit across HIP and CUDA in all 32 observations.
Thus, in this sample, CPU/helper arithmetic changes the result while switching
between the two GPU backends does not. Matching only input scales to MMQ would
not preserve the CPU reference contract.

Source trace: `src/kernels/cpu/native_expert.cpp:131–151` selects the CPU producer;
`src/core/expert_helper_socket.cpp:98–126` implements the host Q8_1 producer;
`tools/mixed_gpu/sidecar/helper_main.cpp:590–606` runs the grouped helper kernel.
The helper window replaces CPU work; the prompt helper claims before the CPU
share (`src/prefill/prefill.cpp:4003–4017`). Assignment can therefore change the
arithmetic contract. Same-config assignment changes were not traced in this run.

Evidence: `build-mixed-gpu/repro-expert-evidence1/expert2-{cuda,hip}.json`, matching
logs, `expert2-reports.sha256`, input/source/binary manifests and `build.log`.
Both diagnostic builds, both CPU CTests and 52 Python report tests passed.
Protected executable hashes remained unchanged.

Limits: one fixture prefix, single-entry expert computations, not full inference
or a live placement trace. This establishes a causal numerical mechanism, not
that it is the only cause of every changed answer. No production fix was applied.
The pooled numerical gate and frozen-request returned-message validation remain
unpassed. Production remains down with permission; no speed claim or adoption.

## The Q8_K reference kernel: the helper can run the CPU's arithmetic (q8k3)

`build-mixed-gpu/repro-q8k-evidence3`, bounded run 2026-11-03 ~15:00+01, RTX 3080,
the same pinned inputs and weights as expert2 (32 single-entry rows, layers 32-47).

`native_expert_grouped_q8k` (`src/kernels/cuda/iq_kernels.cu`, a diagnostic entry
with no caller in any serving path) consumes ggml's Q8_K activation image for
gate/up (292 bytes per 256 values: one FP32 scale, 256 int8) and keeps the CPU
reference's arithmetic: the exact `bsum` integers (odd scales `2*ls+1`, no
per-sub-block truncation, the trailing power-of-two row factor of quants.c), then
SwiGLU and the down rows on the default path. Measured against the CPU reference
on the same rows as expert2:

| gate/up input | worst output rel, 32 rows |
|---|---|
| helper wire Q8_1 (FP16 scale per 32) | 2.77e-2 |
| CPU integers, scales rounded to FP16 (expert2 `cx`) | 4.47e-3 |
| CPU Q8_K image through the Q8_K kernel (this run) | 1.78e-7 |

On 32/32 rows the output residual equals the matched-down counterfactual's exactly
(the down kernel's summation order, expert2's measured floor); hidden rows are
1.1e-8..2.2e-7 for every gate/up type 17/18/21/22; GPU repeats are bit-identical
(`q8k_repeat_equal` 32/32). The h re-quantization reproduced the CPU's Q8_0
integers on every row (0/32 boundary flips).

Two intermediate runs are retained as the measurement's own controls. `q8k2`
(truncating integers, the CUDA q8_1 forms) left 1e-5..1.1e-4 on types 17/18/22
while type 21 matched at 1e-7: the integers, not the scales. `q8k1` had a
whole-warp shuffle called inside a single-lane branch (garbage output, rel about
1); fixed before any conclusion was drawn.

Limits: single-entry expert rows on one fixture prefix; no complete inference; no
engine, protocol or helper change (the wire still carries Q8_1 - carrying Q8_K
through the prompt and window paths is the next step); no timing claim; the
frozen-request identity gates remain unpassed.

HIP rerun resolved (q8k4, clean tree): the failures were the RUN ENVIRONMENT, not
code - this box's gfx906 runtime needs the canonical env
(`HSA_OVERRIDE_GFX_VERSION=9.0.6`, `HIP_FORCE_P2P=1`, xnack-first
`LD_LIBRARY_PATH`), which `prod-config-swift15-dflash-w4-q4_0-mixed.json`'s `env`
block and the project's own tooling (`capture_window.py`, `finish_window.py`,
`build_l8.sh`) document. Without the override every first kernel launch fails
with `invalid device function`, on the pre-change tree as on HEAD (a from-scratch
rebuild did not change it). With the canonical env the run PASSES and matches the
CUDA arm: worst output rel 1.78e-7 (identical), output q8k == matched-down on
32/32 rows, `q8k_repeat_equal` 32/32, and the output rows are BITWISE equal to
the CUDA arm's 32/32 (same down-input integers, same down kernel); the hidden
rows differ backend-to-backend only in summation order (0/32 bitwise, all within
2.2e-7 of the CPU reference).

CORRECTION (2026-12-07, the fault-VA lane's clean re-probe, journaled): the
attribution above is refuted for this symptom - the first-launch `invalid device
function` failure is driven by the missing DEVICE VISIBILITY filter, not the
missing override. Probed live on the same box (the P1-P4 differential,
2026-12-07): with `HIP_VISIBLE_DEVICES=0,1` + `CUDA_VISIBLE_DEVICES=0,1` and
`env -i` supplying NOTHING (no `HSA_OVERRIDE_GFX_VERSION` at all - note
`~/.profile:32` exports it into every login shell, which confounded earlier
"minus the override" probes), `mmvq_multi_parity` PASSES (258,048 outputs, 0
differ bitwise, raw exit 0); with no visibility filter the same binary fails
with the exact `invalid device function` error. The canonical env above worked
because the real runs also carried the visibility filter (the engine derives
`HIP_VISIBLE_DEVICES` from `--gpu`, generate.cpp:3878-3893; every boot carries
`--gpu 0,1`); the override itself is not what the launch failure keyed on.

Evidence: `build-mixed-gpu/repro-q8k-evidence3/q8k3-cuda.{json,log}` and
`build-mixed-gpu/repro-q8k-evidence4/q8k4-hip.{json,log}`,
`q8k3-hip*.log` (the failed attempts, retained), `q8k3-reports.sha256`,
`q8k4-reports.sha256`, `q8k3-final-audit.log`, `q8k4-final-audit.log`, the
`q8k3-prechecks.log` (in `repro-q8k-evidence1/`), the retained
`repro-q8k-evidence1`/`repro-q8k-evidence2` runs, and the build logs. Both
diagnostic builds (the HIP tree from scratch in evidence4), both CPU CTests and
52 Python report tests passed; input and protected-executable pins unchanged.

## The Q8_K helper wire: built and measured — and the pooled gate's answer (q8k-wire2, q8k1)

The wire is implemented and OFF by default. With `STRATA_EXPERT_HELPER_Q8K=1`
(read at each call, never cached) AND a helper that advertises `kFeatureQ8K`,
the engine sends the CPU's own activation arithmetic to the helper: Q8_K blocks
(one FP32 scale per 256 values, 292 bytes) instead of Q8_1 (one FP16 scale per
32). The window tier uses a new `kBeginQ8K` frame; the prompt tier marks the
image `image_format=2` in the existing `kBeginP` header. A peer without the
feature bit never receives either frame, and with the env unset the default
frames are byte-identical to before. The helper refuses a Q8_K frame for any
gate/up type or row width it cannot serve exactly; the engine then falls back
to its established path. Host tests (`tests/core/expert_helper_socket_test.cpp`,
section 19) pin the CPU-twin quantizer's structure on hand-checked blocks, the
local refusal with a silent wire, the exact `kBeginQ8K` frame, the prompt image
bytes, and the default-off byte identity. Both diagnostic builds, the socket
CTest and the 52 Python tests passed (evidence `build-mixed-gpu/q8k-wire2/`).

The pooled gate did NOT flip. One window was measured with the wire on: layers
32-35, the same fin1 capture and fixtures, strict-v2 audit rc 0, 125,978 of
125,978 rows, 0 skipped. Candidate helper and candidate harness, both
sha-pinned; driver `tools/mixed_gpu/measure_q8k_wire.py`; evidence
`build-mixed-gpu/p2-finish/q8k1/`.

| same window (L32-35, same inputs) | rel p99.9 | rel max | tensor NMSE |
|---|---:|---:|---:|
| stock Q8_1 wire (fin1, measured 2026-11-02) | 0.00599 | 0.01348 | 4.228e-06 |
| Q8_K wire (q8k1, measured 2026-11-03) | 0.02507 | 0.03857 | 1.913e-04 |

The wire fired: full retention with zero refusals is only possible through the
format-2 acceptance path, and the error moved to the Q8_1-vs-Q8_K class, uniform
(~0.021 p99) across all three format pairs and all four layers. Helper-vs-MMQ
agreement became about four times WORSE, not better. The reason is structural.
The pooled gate's reference side is MMQ over MMQ's OWN Q8_1 activation bytes
(float32 scales). A helper faithful to the CPU's Q8_K arithmetic cannot also be
faithful to MMQ, because MMQ's own inputs deviate from the CPU's by the same
class this run measured (0.02507 p99.9 here; expert2 measured 0.0277 for the
mirror direction, CPU reference vs the Q8_1 wire). The gate as written can only
pass on a helper that shares MMQ's input format. Redefining the reference side
is a maintainer decision; the gate stays in force unchanged. The remaining
windows (36-47) and the pooling were NOT run: with this reference they are a
foregone FAIL, not evidence.

Limits: one window of four; no new pooled file (the retained 2026-11-02 pooled
verdict stands); the stock row is the retained fin1 measurement, not a same-day
rerun; no returned-message validation here — the frozen-request identity arms
are the next step; no timing claim. Production remains down with permission.

## Frozen-request returned-message identity (q8k-id1)

Driver `tools/mixed_gpu/identity_q8k_arms.py`; evidence
`build-mixed-gpu/p2-finish/q8k-id1/`. Three arms in a sandwich: stock1, then
the candidate, then stock2. Stock = the protected `rpcw-hip` engine with the
protected `rpcw-cuda` helper. Candidate = the wire build (`repro-hip-q8k`
engine, sha 596dc22a…) with the `repro-q81-cuda` helper and
`STRATA_EXPERT_HELPER_Q8K=1`. The three frozen `ppf1-a-r1/r2/r3` request bytes
(temperature 0, seed 1729, thinking off, 512 new tokens) were sent verbatim,
unchanged, in every arm. Each arm ran the three probes; the comparison is the
sha256 of the returned message content.

| probe | stock1 = stock2 | candidate |
|---|---|---|
| r1 | 55b723c0… | ac49102c… |
| r2 | 15e2a75a… | 195f9e31… |
| r3 | ec8ade89… | dfaf44fb… |

Stock1 and stock2 are identical on all three probes: the required determinism
gate passed. The candidate differs from stock on all three probes: the wire
changes returned messages. Engagement was clean in every arm: the helper
carried 6,588–7,224 requests per probe with 0 timeouts and 0 fallbacks, so the
Q8_K wire served all of its traffic without one refusal. Elapsed time per
probe, recorded as evidence only: candidate 63.8/61.6/61.4 s against stock
64.4/62.5/61.3 s — inside run-to-run noise, and not a speed claim. Measured on
the Radeon VII engine with the RTX 3080 helper.

What the candidate difference means is decided by the attribution arm: the same
frozen requests against the same stock engine with NO helper (the shipped
helper-less path).

## Attribution: the helper-less arm (q8k-id2)

Driver `tools/mixed_gpu/identity_q8k_arms.py --arms nohelper`; evidence
`build-mixed-gpu/p2-finish/q8k-id2/`. Same stock engine, same frozen requests,
no helper process: the config carries no socket keys, the shipped helper-less
path. The inverted gate passed (0 helper requests on all probes).

| probe | nohelper | stock1 | candidate |
|---|---|---|---|
| r1 | 0f56f7ad… | 55b723c0… | ac49102c… |
| r2 | 33e5d296… | 15e2a75a… | 195f9e31… |
| r3 | 7d25460a… | ec8ade89… | dfaf44fb… |

All three configurations return different messages. Two findings:

1. The stock system itself is assignment-sensitive at the returned-message
   level: stock differs from helper-less on 3 of 3 probes. The output mismatch
   this work started from exists in the stock system whenever the helper is
   attached; the wire did not introduce it.
2. The candidate is not message-identical to the helper-less system either
   (3 of 3). The wire changes the SIZE of the per-row deviation, not its
   existence: the controlled fixtures measured the helper's Q8_K arithmetic at
   1.78e-7 of the CPU reference (bit-identical on standard rows, hidden rows
   differ only in summation order), against 2.77e-2 for the stock Q8_1 wire.
   A nonzero row deviation is enough for 512 autoregressive steps at
   temperature 0: after the first flipped token the suffix diverges (message
   lengths differ by roughly 200 characters).

Returned-message identity across assignment would require the GPU helper to
reproduce the CPU's exact summation order in every reduction — a stronger
contract than same-arithmetic, not part of this change, and one the stock
system does not meet either. What is established, on this hardware: per-run
determinism (stock1 = stock2, 3 of 3); row-level CPU parity at the kernel floor
(retained q8k3/q8k4 fixtures); and message-level assignment sensitivity in
every tested configuration. Elapsed time per probe, evidence only, not a
claim: helper-less 104.8/99.3/60.6 s against 61–64 s with a helper attached.

## Speed: the stock helper against the Q8_K wire (q8k-sp2)

Driver `tools/mixed_gpu/identity_q8k_arms.py --timing`; evidence
`build-mixed-gpu/p2-finish/q8k-sp2/`. Stock stack (rpcw-hip engine +
rpcw-cuda helper, the Q8_1 wire) against the wire build (repro-hip-q8k engine
+ repro-q81-cuda helper, `STRATA_EXPERT_HELPER_Q8K=1`). Radeon VII engine,
RTX 3080 helper, 262144 context, speculative decode 5, temperature 0. The
three request files turned out to be byte-identical across the a/b/c sets, so
each arm ran the same three prompts three times (9 probes per arm); the b/c
runs reused the prompt prefix (10,458 of 10,465 tokens), identically in both
arms.

| request | stock decode | Q8_K wire decode | difference |
|---|---:|---:|---:|
| r1 | 13,953 ms (36.7 tok/s) | 14,395 ms (35.6 tok/s) | +3.2% |
| r2 | 14,766 ms (34.7 tok/s) | 14,920 ms (34.3 tok/s) | +1.0% |
| r3 | 14,158 ms (36.2 tok/s) | 14,610 ms (35.0 tok/s) | +3.2% |

Decode — the part the wire touches — costs 1.0–3.2% with the Q8_K wire on.
Each number is the median of three repetitions; repeating the same request
within an arm varied by about 1%. End-to-end these requests are
prefill-dominated (about 47 s read for the 10,465-token prompt against 14–15 s
decode), so elapsed medians are 61.4 s stock against 61.6 s wire, not
separable at this sample size. One transient stall: the wire arm's second
probe read the prompt in 164 s (about 3.5× the usual); the same request re-ran
at 47 s later in the same arm — treated as an outlier, not a wire effect.

The helper carried all traffic in both arms (0 timeouts, 0 fallbacks,
34,840–39,287 rows per request). The two helpers did not serve identical row
sets (for example 35,994 stock rows against 36,881 wire rows on r1), so this
compares the two stacks end to end, not the same rows under two formats.

Limits: three prompts, one machine; the refused first attempt (q8k-sp1,
gate-correct) matches q8k-id1 stock exactly; the wire stays default OFF —
this documents the cost of turning it on and claims no gain.

## First-token KL: stock helper, Q8_K wire, helper-less (q8k-kl1)

Driver `identity_q8k_arms.py --first-logits`; evidence
`build-mixed-gpu/p2-finish/q8k-kl1/`. The engine dumps the full-vocabulary
float32 logits of the row that decided each request's FIRST generated token
(config env `STRATA_DUMP_FIRST_LOGITS`, vocabulary 248,320; the machinery is
`performance_window`'s, recorded as evidence only). Three arms — stock
helper, Q8_K wire, helper-less — the same three frozen prompts; engagement
gates green everywhere (helper arms 6,588–7,224 helper requests, 0 timeouts,
0 fallbacks; helper-less arm 0), and the returned-message hashes reproduce
q8k-id1/q8k-id2 exactly. KL is the stable full-softmax KL in nats.

| pair | mean KL forward / reverse | per-rep KL forward | max abs logit delta |
|---|---:|---:|---:|
| stock vs Q8_K wire | 5.5e-4 / 5.4e-4 | 2.2e-4 – 7.7e-4 | 1.2 – 1.4 |
| stock vs helper-less | 3.4e-3 / 4.8e-3 | 3.2e-3 – 3.8e-3 | 1.8 – 2.5 |
| Q8_K wire vs helper-less | 3.6e-3 / 5.2e-3 | 2.7e-3 – 4.7e-3 | 2.1 – 2.9 |

The two helper stacks agree with each other far more closely — about 6–9×
smaller KL — than either agrees with the helper-less system. Distribution
parity with stock is close: 5.5e-4 nats between wire and stock, against the
3.4e-3/4.8e-3 the stock system itself shows against its own helper-less
configuration. The sizeable max-abs logit deltas (1.2–2.9) sit on
low-probability tokens; the probability mass barely moves, which is why the
KL stays small.

Limits: the first generated token only, three prompts, one machine,
temperature 0; evidence only, never a gate. This does not contradict the
message-level divergence — 512 autoregressive steps amplify distribution
differences of exactly this size.

## The prompt tier's CLAIM BATCH: `kBeginPB` / `kRowsPB` (built, OFF by default)

The transport for K consecutive prompt-tier claims in ONE exchange, served by
the helper under ONE device-lock acquisition. It is armed by `STRATA_CLAIM_BATCH`
(read per client, never cached; clamped to 1..`kMaxClaimBatch` = 16, **default 1**)
AND a helper that advertises `kFeaturePromptBatch` (HelloAck bit 5). A peer
without the bit never sees the new frame types; with the env unset (K = 1)
`begin_prompt`/`finish_prompt` keep today's `kBeginP`/`kRowsP` code path and
today's bytes, and the ack gains no bytes (the `features` field already exists,
`sizeof(HelloAck) == 32`).

Wire (`include/strata/core/expert_helper_protocol.hpp`):

- request `kBeginPB` (18): `BeginPBReq{n_parts, flags, reserved0}` (16 B, layout
  pinned by `static_assert`), then `n_parts` parts concatenated in the engine's
  **claim order**, each part byte-for-byte a standalone `kBeginP` payload
  (`BeginPReq` + pairs + the layer's primary bitmap + the image).
- reply `kRowsPB` (19): `RowsPBResp{n_parts, reserved0}` (8 B), then `n_parts`
  parts in the request's part order, each byte-for-byte a standalone `kRowsP`
  payload (`RowsPResp` + `n_rows * (4 + n_embd*4)`).
- Caps, all refused **before any write**: parts ≤ `kMaxClaimBatch`, request bytes
  ≤ `kMaxBatchPayload` (64 MiB, so a batch never crowds the 128 MiB frame cap),
  reply rows ≤ `kMaxBatchPayload / (4 + n_embd*4)`. The helper slices by
  `kBeginP`'s own byte contract and length-checks every part against the frame's
  exact total before any device work.

**A queue of exactly ONE part is sent as a plain `kBeginP`/`kRowsP` exchange**:
no `BeginPBReq`, no `RowsPBResp`, no per-part split. The flush sends the staged
bytes with the same frame type, the same `req_id_`/`seq_` bookkeeping and the
same counters a batch=1 claim uses, and the reply is read and validated by the
same single-claim path. Section 20e pins the frame type and byte equality with a
batch=1 frame captured in the same run. This matters because of the claim
structure measured in the ab9-D windows (below): at K>1 every flush of the
prefill walk is one part, and on the GPU the wrapper alone cost ~6% of an 8k
prefill (8.60 s vs 8.11 s at `STRATA_CLAIM_BATCH=8`, parity exact) — so an inert
pipeline must pay exactly batch=1, which is what the one-part flush guarantees.

The batch is transport-only: the same rows are claimed, the same rows return, and
the parts are applied in claim order — the helper runs `serve_prompt_core` per
part, which is the parse, caps, launch and reply layout a standalone `kBeginP`
runs, so downstream parity gates (greedy sha) see one claim at a time. Each part
is validated against **its own** claims by the same whole-or-nothing
`validate_rows_payload` a single `kRowsP` uses; a missing row stays the caller's
same-layer CPU fallback. A caller whose claims do not match the queued front part
is refused `kErrSeq` **before the flush** (nothing on the wire, channel closed).
`kMaxRowsPerLayer`-scale batching semantics are unchanged: nothing reorders rows.

Verified claim structure (ab9-D windows, 2026-11-09 — why K>1 is a gate and not
a win): the prefill walk issues **exactly ONE prompt claim per MoE layer**. The
layer's whole pair list travels in a single dense plan — one begin
(`src/prefill/prefill.cpp:5377`, or the M6 lane worker at `:5317`) and one finish
(`:6450`), with single-slot `m.hp_rows`/`hp_claims`/`hp_stage` per layer. The
helper's own profile lines confirm it: 256 `serve tier=p` lines = 32 MoE layers ×
8 walks, the layers strictly ascending inside a walk, each line one claim of
490–1245 rows (that layer's full row set), and at `STRATA_CLAIM_BATCH=8` all 256
lines carried `parts=1`.

So coalescing is unavailable to this pipeline **by structure, not by omission**:
layer `l+1`'s routing reads layer `l`'s MoE output, so a begin for `l+1` cannot
precede `l`'s reply (cross-layer batching is not definable here), and within a
layer there is exactly one claim to coalesce. The transport keeps multi-part
batching for any caller whose call shape supplies it (the socket test's K=3 round
trip), the helper serves K parts under one lock acquisition, and the engine's
per-layer walk pays nothing for it — at K>1 its flushes are one-part, i.e.
today's wire.

Host tests: `tests/core/expert_helper_socket_test.cpp` section (20a–20e) pins
the batch=1 byte identity, the K=3 round trip (wire silent while queueing, one
`kBeginPB` whose parts are byte-exact `kBeginP` payloads, one `kRowsPB`, parts
applied in claim order at their own pair indices, one exchange for 18 rows), the
queue cap and order refusal with a silent wire, that the frame type never reaches
a peer without the bit, and (20e) that a one-part flush sends `kBeginP` with
bytes equal to a batch=1 frame captured in the same run — twice, because the
walk's next claim flushes alone too. Evidence:
`build-mixed-gpu/claim-batch-build.log` and
`build-mixed-gpu/claim-batch-onepart-build.log` (`tools/mixed_gpu/build_l3.sh`,
both trees CPU-only): CUDA tree guard PASS (helper fatbin sm_86) + `ctest -R
helper` 5/5 passed; HIP tree guard PASS (gfx906 HIP: `libamdhip64` +
`.hip_fatbin` + `STRATA_HIP_GFX906`) + `ctest -R helper` 1/1. The GPU windows in
the ab9-D logs were run by the operator; this tree ran no GPU program and
touched no golden conf.

## The engine-side q8_1 prompt image: `STRATA_HELPER_Q8_IMAGE` (default OFF, 2026-11-10)

The L3 serve sub-spans (appended to `rpcprofile: serve tier=p …`, same env gate)
decomposed the helper's per-claim device lock on the 8k window
(`ab9-20261109-235338-D-helper.log`, 256 claims with spans): `quant 2.630 s =
44.9 %` of lock (median 6036 µs/claim), `ksync 2.292 s = 39.1 %` (the GEMM),
`pack 0.652 s = 11.1 %`, `scan 0.150 s`, `upload 0.099 s`, `lookup 0.022 s`,
`parse ~0`. The `quant` span is the fp32→q8_1 twin the helper runs on its CPU
**inside the device lock**, and it is there only because M4c (b) shipped the
tier's image as fp32 (`image_format 1`) for an fp32-advertising peer to get the
quantize off the ENGINE's critical path.

`image_format 0` — the tier's original wire — is fully wired on both sides:
`build_beginp_payload` quantizes with `quantize_q8_1_cpu` and the helper uploads
the blocks verbatim (its quant span collapses to ~0, no helper change). So the
lever is a gate, not a new path: with `STRATA_HELPER_Q8_IMAGE=1` (read per call,
like the other envs) and an fp32-capable peer, the engine quantizes and sends
format 0. Q8_K keeps precedence; a peer without the fp32 bit was already on
format 0, so the env is inert there; env unset keeps today's bytes exactly.

Parity is byte-identity, not approximation: the helper's `quantize_q8_1_twin`
(`tools/mixed_gpu/sidecar/helper_main.cpp`) is `quantize_q8_1_cpu`'s body
verbatim — a mechanical diff of the two function bodies differs only by the
engine-side comments. Same constants, same clamps, same amax/sum order, same
FP16 scales, same `std::roundf`, same 36-byte block layout, so the grouped
kernel receives the exact bytes it produces for itself today and no output
moves; the gate4 greedy-sha baseline does not shift.

Request size (measured on the same window's engine lines, 256 claims, sel median
335 rows at H=2560): the image is 1469 MiB as fp32 (`sel*H*4`) and 413 MiB as
q8_1 (`sel*(H/32)*36`) — 3.56× smaller, 1056 MiB and ~0.25 s of wire at the
measured 4.42 GB/s stream rate. Per row: 10240 B → 2880 B.

The cost is MOVED, not deleted: ~2.6 s of quantize leaves the helper's device
lock and lands on the engine's begin path (synchronous in the prefill walk),
where M4c (b) picked it up from. What the window gains is the wire saving and a
device lock that no longer spends 45 % of its time on CPU quantization — that
lock is the M7 single-socket serialization point, so the gain shows up in
`queue_us` and in any tier that contends with the prompt claim.

Host tests: section (21) pins, with a socketpair mock helper, the format-0 round
trip (frame type unchanged `kBeginP`; `image_format 0`, `n_q8 =
n_sel*(H/32)*36`, the image byte-exact against `quantize_q8_1_cpu` of the tier's
own rows; a plain `kRowsP` reply applied in one exchange at the pair indices),
the env's inertness (peer without the fp32 bit keeps format 0; Q8_K keeps
precedence, never format 0), and the frame's byte total in both env states with
the difference pinned to `n_sel*(H*4 − (H/32)*36)`. Evidence
`build-mixed-gpu/q8-image-final-build.log` (both trees, CPU-only: CUDA guard
PASS + `ctest -R helper` 5/5, HIP guard PASS + 1/1, socket test 326 checks):
this tree ran no GPU program.

## The engine-side per-layer spans: `STRATA_ENGINE_SPANS` (default OFF, 2026-11-10)

The fmt0 window moved the quantize off the helper's lock (`quant` 44.9% → 0% of
`lock_us`, lock 5.856 → 3.376 s) and the 8k wall moved only 0.8%: the engine
paces the layer cycle. The engine's own claim line (`src/prefill/prefill.cpp`,
the sync lane, `STRATA_RPC_PROFILE`) reports only `d2h_us`/`begin_us`/`reply_us`
around the helper — it says nothing about the rest of the layer.

`STRATA_ENGINE_SPANS=1` adds one line per MoE layer that claimed, at the layer's
end, as a sibling of the claim line (same log, additive; the default path reads
no clock and writes nothing):

`rpcprofile: span layer=N pipe=P layer_us=A attn_us=B router_us=C claim_us=D
expert_us=E wait_us=F apply_us=G helper_us=H rest_us=I`

The segments do not overlap and sum to `layer_us` (the engine's wall time for the
layer); `helper_us` is an overlay. `attn` = layer start → the router mark (the
norm + attention block with its host syncs); `router` = the router gemm, top-k,
the shared expert and the residency/selection scan; `claim` = the helper block's
entry → the frame on the wire (the quantize lives in here under
`STRATA_HELPER_Q8_IMAGE`); `expert` = send → the reply read begins (the
primary's own experts, where a helper answer arrives free); `wait` = the reply
read — the TRUE helper exposure on the critical path; `apply` = reply → the
claimed block staged and its H2D queued; `rest` = the remainder; `helper` = send
→ staged, the round trip as the layer feels it. `pipe=1` names the M6 worker
lane. Reader: `bench/ab-v0210/rpcprof/engine_breakdown.py`.

The same window exposed a reporting defect that is fixed here: the claim line's
`img_kb` reported the fp32 image size whatever the wire carried. It is now
`prompt_last_image_bytes()` — the bytes the frame built — and the line appends
`img_fmt=0|1|2`, so the wire arithmetic is right for the q8_1 and Q8_K images
too. Measure-only: two members stored per frame build.

## What the router span actually is (`STRATA_ENGINE_SPANS`, sub-spans, 2026-11-10)

The window put `router_us` at 64.6% of the layer cycle (med 52.6 ms / 256 claimed
layers). It is not the router's math: the span runs from the `kPfRouter` mark to
the helper block's entry, and its last act is the layer's one big GPU barrier
(`cudaStreamSynchronize(m.cs)`, the code's #579: "a stall here is the GPU (this
layer's attention and router, or the previous layer's work), not the host").

The span line therefore appends five sub-spans that sum to `router_us`:
`gate_us` (the gate GEMM + route kernel enqueues), `ids_us` (the shared-expert
enqueues when inline + the routed ids' D2H), `barrier_us` (the `#579` sync — the
GPU queue drain), `group_us` (post-barrier CPU grouping, CPU-share probes, the
deferred shared enqueue), `sel_us` (the claim plan build).

Traffic/flops at gfx906 (fp16/bf16 MFMA peak 6.46 TFLOP/s, HBM2 ~1 TB/s): the
gate GEMM is 23.6 MFLOP/token → 386 GFLOP at T=16384 (63–70 ms, compute-bound);
the logits (T×4600×4 B) cost ≤3 passes = 0.9 ms at 16384. Measured router
medians 19/44/320 ms at T=512/8192/16384: at 8192 the span is the gate's own
drain; at 16384 the ~250 ms excess is the previous layer's queued MoE-expert
GEMMs (131k pairs × ~11.8 MFLOP = 1.55 TFLOP) draining at the barrier; at 512
the 19 ms is the fixed floor (the 4600-expert scans, launches, `pt.fold`). Per
chunk, not per prompt: the 80k legs show 32 layers × 320 ms = 10.2 s per
16384-token chunk (70–74% of `layer_us`).

Consequence for the levers: fusing gate+softmax+top-k is worth ≤0.9 ms/layer
(≤0.2%) and fp16 logits can flip top-k ties — declined on the parity rule. The
shipped M6 PIPE lane (`STRATA_PREFILL_HELPER_PIPE=1`) moves send→gather onto the
worker so the walk never blocks, but its payoff is leg-size dependent: `wait_us`
is ~36% of the *host* cycle on the 1648-token legs (where the host is the pacer)
and only ~1.6% at ~14.6k tokens, where the host runs deep inside the GPU's window.
Harness env, no code change.

## The outside-layer gap: the peer half (`STRATA_ENGINE_SPANS` L5, 2026-11-10)

The span lines only covered *claiming* layers, so they accounted for 47% of the
8k-leg wall (3.7 s of 8.05 s) and 30% of the 80k wall (14.6 s of 48.0 s). The rest
is not loose time: it is a layer class that never claims.

- Model: 48 layers, **all MoE** — 12 full-attention (QSA) + 36 linear-attention
  (GDN), `core::is_qsa_layer` (`geometry.hpp:75`).
- The window runs a layer split: *"layer split: CUDA1 holds its weights, session
  [32, 48) and the head"*. The stages are separate `Prefill` instances with their
  own windows (`set_stage`); the primary walks `stage_lb_..stage_le_` = layers
  0..31, and **layers 32..47 and the head run in the peer stage's own `run_impl`
  on CUDA1**, invoked nested per chunk from the primary's chunk loop after the
  hand-off (`next_->run_impl`, `prefill.cpp:6899`; the peer stage is also the
  primary's stream-only helper, `set_stage_helper`). The primary's chunk wall
  therefore excludes the peer's run, its pass wall includes it — the span/chunk/
  pass lines carry `gpu=` to keep them apart. Those 16 layers' experts live on
  the peer, so `on_helper` is empty and they emitted no span line.
- Gap = the peer half: 4.3 s / 16 = **269 ms per layer** at 1648 tokens;
  33.4 s / 16 = **2088 ms per layer** at 14642 tokens. Against a 3080's floors
  (fp16 ~15–20 TFLOP/s): its expert GEMMs are 155 GFLOP = 8–10 ms at 1648 tokens
  and 1.4 TFLOP = 70–95 ms at 14642 — **20–27× over**, and the growth tracks the
  touched-expert set (the blobs its staging path moves per layer), not flops. The
  gap is structural (host-side expert staging on the peer half), not dense-layer
  compute.

L5 makes it measurable with the same gate: the span line is emitted for **every**
walked layer with `gpu=`, `claim=0|1`, `attn=qsa|gdn`, and `post_us` (a
non-claiming layer's whole remainder: its expert compute, the combine, the
write-back); `rpcprofile: chunk` splits each chunk's wall into intake
(embeddings/PLE/stream plan), walk and tail; `rpcprofile: pass` is the whole run.
`engine_breakdown.py` prints per-class tables and, with `--wall MS` per leg, the
gap-attribution table. Expected next-window table: claiming layers as before, plus
`gpu=1 claim=0` lines at ~270 ms/layer (1648 tok) and ~2100 ms/layer (14.6k tok),
their `post_us` carrying most of it, and `unattributed (wall − pass_us)` down to
the serve/sample residue.

## `STRATA_PIPELINE_CHUNKS` — the pipeline knob, stated exactly (2026-11-10)

`--prefill-pipe` cannot express "read this prompt in 2 chunks": its value is **whole tokens** in the
cost model (`ratio_tokens` = `llround(min(v, 2^20))`, `prefill.cpp:2879`), so `1.1` reads as b = 1
token per chunk and the model then maximizes the chunk count at its own bounds (≥512 tokens, ≤64
chunks) — 512-token chunks, 29 of them at 14,637 tokens, 3.3x slower. `STRATA_PIPELINE_CHUNKS=N`
states the intent instead: exactly N equal chunks (256-token grid, remainder last), the remainder
never below 512 tokens, N ≤ 64, N=1 = today's single-chunk read, unset = today's plan byte-for-byte.
Unusable N says so on stderr once and falls back to today's chunks. First stage only, split only.
Math: `include/strata/prefill/pipeline_chunks.hpp` (+ `tests/prefill/pipeline_chunks_test.cpp`);
plan site `Prefill::plan_chunk` (`prefill.cpp:2924`). At cap 16384: 14637/2 = 7424+7213 (stages
overlap → the 22–27 s projection), 1643/2 = 1024+619, 14637/8 refused. Chunking is parity-safe
(byte-exact at every chunk count in the 13:45 gate3).
