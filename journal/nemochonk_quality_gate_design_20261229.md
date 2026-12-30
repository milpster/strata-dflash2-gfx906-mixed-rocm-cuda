NemoChonk functional quality gate for two rounding arms (replaces the temp-0 sha gate under rule 72)
date 2026-12-29, HEAD 066c703b8ff5016e17008549e9c0a3aede3acf12, engine 8c93e80d98, branch nemochonk-merge
status DESIGN ONLY. No engine edit, no build, no GPU touched, nothing committed. Written by a read-only lane.

ARMS THIS GATE COVERS
  A1 FP16 prompt GEMM (f16 in / f32 out), the D-b variant parked for sign-off in
     journal/nemochonk_dense_prompt_gemm_gfx906_design_20261229.md:242-277. Touches nc_kquant_linear_f32's
     non-fp32 route (nc_kquant_kernels.cu:1595-1630) and the rocBLAS f16_f32 tuning rows
     (nc_rocblas_tuning.hpp:45). ROUNDING: 2^-11 per element on an already-quantised weight and a bf16 activation.
  A2 GPU staging of host-miss experts, replacing the cpu_buckets path (stats.cpu_expert_misses incremented at
     nc_engine.cu:3148 and :3237). NOT neutral by default: an AVX2 horizontal sum is replaced by GPU reduction
     trees, so the routed sum changes order and value
     (journal/nemochonk_prefill_compute_track_design_20261229.md:86, row 2.8).

WHY THIS GATE EXISTS
  The temp-0 greedy sha gate cannot be used: byte-identical greedy requests do not reproduce on the UNMODIFIED
  control binary 558f2c9b (out/nemochonk_window_20261229_..._w2/window_summary.txt:105-129, section 6;
  divergence at char 0 and char 21, cached_tokens 0 on every run, full prefill proven by stream stats).
  Rule 55 says such a failure is a bug, not a norm; rule 72 lets the operator waive the gate for a change with
  minor or no projected quality impact and replace it with a proper quality gate plus signoff. That is this file.
  The baseline non-reproducibility is treated as a live bug in a separate investigation lane; this gate is built
  so that it stays valid whether or not that bug is ever fixed, and so that it measures the noise floor itself.

0. WHAT IS MEASURED, IN ONE TABLE

  tier  what                                   instrument                          rows scored  cost/arm
  P0    drift and NaN precheck, top-32 logits   --dump-taps (one forward)           prompt only   ~1 min
  P1    PRIMARY: full-vocab PPL, both-way KLD,  --dump-taps final_norm.bin + offline  4095/window  ~110 s/window
        top-1 agreement                         f32 lm_head on the host
  P2    CONFIRMATION: independent full-vocab    nc_tf_probe (teacher forced, engine  256-512/     ~200-330 s/
        PPL/KLD, different code path            head, row by row)                   window       window
  P3    FUNCTIONAL: needle, short QA, greedy    tools/needle_bench.py + HTTP, cold   n/a          ~5 min
        token agreement vs measured self-agree  boots, no prefix reuse

  P1 is the core of the gate and it needs NO engine change (section 2). P2 is the confirmatory arm and needs no
  change as top-32/256; P2 with full vocabulary needs the small probe-only change in section 8.

1. CORPUS: WIKITEXT, AS THE OPERATOR REQUIRED

  Primary corpus, pinned to bytes and to a recipe:
    dataset   wikitext-2-raw-v1, split test, dataset Salesforce/wikitext on Hugging Face
              4358 rows, verified today through the datasets-server rows API
    text      canonical HF concatenation ''.join(row.text) - each row already carries its trailing newline,
              so no separator is inserted. This is the convention that reproduces the file already on disk.
    file      data/quant_quality/wikitext2/wiki.test.raw
              1,287,656 bytes, 1,285,622 chars, sha256 bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a
    tokens    292,773 ids under the engine's own Tekken rule (measured today with
              nemochonk_quality_gate.load_tokenizer + token_ids on the Q4_K_XL GGUF), 0.2277 tok/char
    71 whole non-overlapping 4096-token windows fit; the corpus is used, not truncated to a toy sample.

  Provenance caveats, measured today, recorded so no number is over-claimed:
    - The original research zip wiki.test.raw is 1,257,649 bytes (the pytorch mirror copies it as 1,256,449).
      It is NOT byte identical to the HF reconstruction above (1,287,656). Published perplexities differ in
      which variant, which detokeniser and which context they used, so an absolute PPL from this gate is
      "wikitext-2-raw test, pinned sha, Tekken tokenizer, 4096-token windows, our estimator", comparable to
      literature in method and corpus family, NOT bit comparable to any single published figure. Bits-per-byte
      (section 4) is the number that survives a cross-tokenizer comparison and it is reported for that reason.
    - wikitext-103-raw-v1 test is the SAME 4358 rows as wikitext-2-raw-v1 test (num_rows_total 4358 and the
      first 100 rows identical byte for byte, measured today). Quoting "wikitext-103 test" buys nothing; a
      larger held-out sample would have to come from wikitext-103 train, which is then not the standard
      held-out split and must be labelled as such. Default: do not do that.
    - /archive/Downloads/wiki.test.raw, still the default corpus of tools/nemochonk_quality_gate.py:85
      (sha256 a011c050399a982473e17ffd40d4892775a7834ee5cc37c2fc26ab4d0dd6c0aa, 2,581,180 bytes,
      2,577,112 chars, 585,826 tokens) is NOT this split. It is about 2x the test split and contains the
      Robert Boulter article twice (offsets 3 and 1,288,558); its size matches test+validation concatenated.
      Unconfirmed static reading of the bytes, recorded so nobody quotes it as wikitext-2 test. Switch the
      default to the pinned file above when this gate is built.

  Tokenisation: the engine's Tekken v15, loaded from the pack GGUF (nc_tekken.hpp:661-668 reads
  tokenizer.ggml.tokens). Never a foreign tokenizer. Reuse tools/nemochonk_quality_gate.py:148-170
  (load_tokenizer, which asserts the engine's split rule) and :188-194 (token_ids) - both exist, do not rewrite.
  The probe can also produce the ids itself with nc_tf_probe --tokenize TEXTFILE OUT.ids.txt
  (engine/src/nemochonk/hip/nc_tf_probe.cu:132-154, encode_plain), which is the engine's own C++ path; use it
  for the P2 arm so a tokenizer disagreement cannot masquerade as a model difference.

  Window layout, identical for every arm and pinned in the manifest:
    window w in 0..5, start token S_w = w * 4096, length 4096 ids, stride 4096, NO overlap, NO stride-back
    scored positions: rows 0..4094, i.e. row r predicts id S_w + r + 1. Row 4095 of the last scored window
    predicts a token outside the window and is dropped. 6 windows = 24,570 scored positions per arm.
    Prompt prefix: none (windows are raw text). This is the llama.cpp style "no context carry, full window"
    protocol; with stride 0 and no overlap every position is scored exactly once, so the PPL is exact for the
    window set and not an average of overlapping estimates.
    Trim knob for a short window: --windows 2 --rows-each 2048 halves the cost; never shrink below
    2 windows x 1024 rows, or the top-1 confidence interval (section 4) gets too wide to decide.

  Determinism of the corpus step: ids are cut from a pinned sha256, the window list is written into the
  manifest with per-window digests, and both arms read the same manifest. No prefix reuse anywhere: every
  window is a cold prefill from position 0 in its own process (P1) or its own job (P2).

2. INSTRUMENT FOR P1: WHAT --dump-taps ACTUALLY WRITES, AND WHY IT IS ENOUGH

  --dump-taps DIR is parsed at nc_main.cpp:1003 and its artifacts are written by the engine:
    embed.bin                    first chunk, chunk x H bf16 widened to f32   nc_engine.cu:7158-7161
    block_NN_streams.bin         first chunk, blocks 0-5 and the last block,   nc_engine.cu:7282-7286
                                 chunk x R x H f32
    final_norm.bin               LAST chunk, chunk x H bf16 widened to f32     nc_engine.cu:7353-7356
    logits_top32.txt             top-32 logits + decoded piece, ONE row (the   nc_main.cpp:1395-1410
    last_logits.bin              last position only), full V f32               nc_main.cpp:1396-1408

  The operator's suspicion is correct: top-32 logits cannot carry a full-vocabulary KLD, and 32 of 262,144
  classes is a support mass too small for a defensible KL. But final_norm.bin is the full normalised hidden
  state of EVERY row of the last chunk, and the engine's head above it is a single linear map
  (nc_linear_f32 at nc_engine.cu:7359-7360). So:

    logits_row_r = final_norm_row_r (1 x H f32)  @  output.weight^T (H x V)      H = 4096, V = 262144

  Applying that map on the host, with the SAME dequantised head for both arms, gives full-vocabulary logits for
  all 4096 positions from ONE forward. That is a full-vocab PPL and a full-vocab two-way KLD with zero engine
  change, no serving-path risk, and no HTTP logprobs.

  Geometry and cost, measured inputs: H = 4096 and V = 262144 (boot line of b2_s0_boot.log:
  "chunk=8192", "262144 vocab"; journal/nemochonk_decode_tg_30tps_design_20261229.md:32).
    final_norm.bin per window          4096 x 4096 x 4 B            = 67.1 MB
    embed.bin per window               4096 x 4096 x 4 B            = 67.1 MB
    block_NN_streams.bin per window    4096 x 3 x 4096 x 4 B        = 201.3 MB each (R = num_residuals = 3,
                                       nc_config.hpp:76), 7 of them = 1.41 GB (keep only if a layer is suspected)
    head dequant to f32 once           262144 x 4096 x 4 B         = 4.29 GB RAM (27 GB MemAvailable today)
    offline head per window            4096x262144x4096 = 8.8 TFLOP = 45-90 s on 8 cores with BLAS sgemm
    per window per arm, total          forward 4096 tok at ~90-100 tok/s = 42-45 s (W2 table 88-104 pp tok/s)
                                       plus head 45-90 s              = ~90-135 s
    6 windows x 3 arms (base, base repeat, arm) = 18 runs  ~30-40 min plus 3 loads (load 40.5-41.7 s warm,
    boot wall 52 s measured in b2_s0_boot.log)
  Rows scored per arm 6 x 4095 = 24,570, at about one eighth of the cost per row of the teacher-forced probe,
  because the probe decodes one row per forward (nc_tf_probe.cu:252-262).

  Hard limits of the P1 instrument, all verified in code and all respected by the window design:
    - The dump is ONE forward only: taps_dumped latches at nc_engine.cu:7356 and do_dump requires
      !taps_dumped at :7107. One window per process.
    - final_norm.bin covers the LAST chunk only (:7353, is_last_chunk). With --chunk 8192 and a 4096-token
      window the last chunk IS the whole window, so all rows are covered. Keep windows <= chunk. A 20k prompt
      would leave only the last 3616 rows, which is why the windows are 4096 and not 20k/32k.
    - --dump-taps is refused under a super-chunk (nc_engine.cu:5545-5547) and refused beside
      --tensorfold-weights (nc_main.cpp:1036, nc_tensorfold_cli.hpp). Both are arguments to this gate:
      S = 0 and no tensorfold. The W2 summary's "not collectable" verdict rests on the 20k-prompt design;
      with 4096-token windows and S=0 the refusal is not reached.
    - The head is applied on the host in f32, so the absolute PPL is "engine trunk+norm, our f32 head". The
      head arithmetic is COMMON to both arms, so the arm-versus-base deltas, which are what the gate decides on,
      are unaffected. State this next to every number.
    - The one-shot path needs the tokenizer loaded for logits_top32.txt; it loads when --gen > 0
      (nc_main.cpp:1161). Pass --ids <csv> --gen 1. The dump happens on the prefill, the single decoded token is
      discarded.

3. INSTRUMENT FOR P2 (CONFIRMATION): nc_tf_probe

  engine/src/nemochonk/hip/nc_tf_probe.cu, teacher forced, prefills ids[0,OFF) with the head off and then feeds
  one token per row with the head on (:244-262), writing <id>.tf.bin in the layout
  int32 P, int32 K, int32 ids[P][K], float logits[P][K], float lse[P] (:111-120). lse is over the FULL
  vocabulary in double (:79-88), so the PPL of the target token is exact up to the top-K clamp that
  tools/nemochonk_quality_gate.py documents; the KL is over the top-K support only.
  - Cheap precheck and confirmation: --topk 256 (default is 256, nc_tf_probe.cu:161).
  - Full-vocab KL: needs the small probe-only change in section 8.
  - Job arithmetic is already implemented and tested: tools/nemochonk_quality_gate.py:211-222
    (job_span, scored_targets), OFF = prompt-1, ROWS = chunk-prompt.
  Why P2 exists at all: it is a different code path (engine head at M=1 versus a host head at M=4096), so a
  systematic mistake in the P1 offline head shows up as disagreement between the two tiers instead of passing.
  Agreement between P1 and P2 on the BASE arm (delta PPL under 0.2 % on the same windows) is itself a gate.

  One asymmetry to record, because it decides how the FP16 arm is exercised: in P2 the scored rows are decoded
  one token at a time, and at M=1 the FP16 prompt option is not taken (nc_kquant_linear_f32 keeps the <=6-row
  GEMV path, nc_kquant_kernels.cu:1595-1607). The arm still acts on the scored logits through the state the
  prefill wrote (KV and hidden states, M = OFF = 3840-4096 through the prompt GEMM). That is the intended and
  useful effect for a prompt-GEMM arm, but the gate must say so rather than imply the arm was measured at M=4096.

4. NUMERIC GATE: FLOOR FIRST, THEN THRESHOLDS

  Step C0, the calibration run, is mandatory and comes before any arm is judged: the SAME binary, twice, on the
  SAME windows, warm, separate processes, in the same boot-state class. It measures the floor N0 of every
  metric. Nothing below is allowed to be tighter than what C0 measures.

    metric                     how computed                                    symbol
    dPPL_pct                   (PPL_b2 - PPL_b1)/PPL_b1 x 100                  N0_dppl
    KLD base||base per token   sum_v p_b1(v)(ln p_b1(v) - ln p_b2(v))          N0_kl
    KLD base||base reverse     same with the two arms swapped                  N0_kl_rev
    top-1 disagreement         fraction of positions whose argmax differs      N0_top1
    max |d logit| per row      max over v of |L_b1 - L_b2|                     N0_dlogit
    bytes identical            sha256 of final_norm.bin and of the tf.bin      N0_bytes

  If C0 shows byte identity, N0 = 0 exactly and the arm thresholds below are used as written. If C0 shows a
  non-zero floor (the likely case while the baseline bug is open), replace every bar T by T' = max(T, 3 x N0)
  and record the substitution in the report. A gate that cannot be met because the floor is higher than the bar
  must be reported as INCONCLUSIVE, never as PASS and never as an arm failure.

  Per-token quantities, for position r with target id t:
    p(v)      = exp(L(v) - lse) with lse = ln sum_v exp(L(v)), computed in float64 over the full vocabulary
    nll       = -(L(t) - lse)                                  nats
    KL(A||B)  = sum_v p_A(v) (ln p_A(v) - ln p_B(v))            nats per token, full vocabulary, both directions
    top-1     = argmax_v L_A(v) == argmax_v L_B(v), tie aware (a tie on the maximum counts as agreement)
    bpb       = sum over scored positions of -log2 p(t)  /  sum over scored positions of len(bytes(t))
                len(bytes(t)) from the tokenizer's byte span (tools/strata_tokenizer.py:336-356, token_bytes),
                so bpb is exact and independent of the tokenizer on the other side of a comparison.

  PPL per token and bits per byte are both reported, per window and pooled. Pooling is a sum of NLLs over a sum
  of tokens (or bytes), never an average of per-window PPLs.

  Thresholds. One sided where the direction is meaningful, as the existing engine-parity bars are
  (tools/nemochonk_quality_gate.py:94, "a better run never fails it"):

    metric                       A1 FP16 prompt GEMM        A2 GPU staging            basis
    dPPL_pct (one sided, <=)     +0.50 %                    max(0.02 %, 3xN0_dppl)    A1: the operator's engine-parity
                                                                                      bar, dppl_pct 0.5, already in
                                                                                      use at quality_gate.py:94.
                                                                                      A2: staging must sit inside the
                                                                                      floor, it is not allowed a
                                                                                      rounding budget of its own.
    mean KLD arm||base (<=)      5.0e-3                     max(1e-5, 3xN0_kl)        A1: literature for the same
                                                                                      lever, FP16 prompt on RX 6700 XT
                                                                                      IQ2_XS 2K, is KL 0.00549
                                                                                      (docs/AMD_HIP.md:593). A f16
                                                                                      rounding of an already-quantised
                                                                                      weight cannot plausibly be
                                                                                      better than the far coarser IQ2
                                                                                      reference, so 5e-3 is the
                                                                                      honest ceiling.
    mean KLD base||arm (<=)      5.0e-3                     max(1e-5, 3xN0_kl_rev)    KL is asymmetric; both
                                                                                      directions are gated so a
                                                                                      collapsed arm cannot hide.
    p99 KLD per position (<=)    5.0e-2                     max(1e-3, 3xN0_p99)       the tail, not the mean, is
                                                                                      what a user notices. The old
                                                                                      bar of 1.0 (quality_gate.py:94)
                                                                                      was set against a Q4 quant, not
                                                                                      a rounding change, so it is not
                                                                                      reused here.
    top-1 agreement (>=)         99.00 %                    99.90 % and >= 3-sigma     Wilson lower bound must clear
                                                            below the C0 self-         the bar, not the point estimate.
                                                            agreement                 A1 is provisional: the Q4-vs-Q8
                                                                                      literature floor is 98.28 %
                                                                                      (quality_gate.py:96-99), and a
                                                                                      rounding-only change must be
                                                                                      better than a quant step.
    NaN/Inf anywhere             0                          0                         absolute, no margin.
    bpb delta (report, no bar)   report                     report                    the cross-tokenizer metric; no
                                                                                      bar until a floor exists.
    P1 vs P2 agreement (base)    <= 0.20 % dPPL             <= 0.20 % dPPL            proves the two instruments
                                                                                      measure the same thing.

  Every number above marked (<=) or (>=) is PROVISIONAL until C0 has run on this box, and the report must carry
  that word next to the bar it was judged against, the way the existing gate labels its long-prompt bars
  (engine/tests/qwen4/q4_exact.py:32-33).

  Statistics and confidence:
  - top-1: Wilson score interval at 95 % over 24,570 positions. The gate uses the LOWER bound. Half-width at
    99.5 % agreement and n = 24,570 is about 0.09 points, so a 99.0 % bar is decidable; at n = 2048 it is about
    0.31 points, which is why the trim floor is 2 x 1024 rows.
  - KLD and NLL: paired block bootstrap over windows (2000 resamples, block = one 4096-token window) for the
    mean and the p99. Report the 95 % interval; the gate compares the point estimate and prints whether the
    interval straddles the bar (straddle = INCONCLUSIVE, not PASS).
  - dPPL: same bootstrap on the pooled NLL difference per token; report the interval next to the percentage.

5. FUNCTIONAL GATE (P3)

  Run against the serving engine over HTTP on 8010, cold boot per arm, one request per item, no prefix reuse
  (each item is its own request; between items send the throwaway prompt the W2 plan used, so cached_tokens
  comes back 0, and assert cached_tokens == 0 on every scored item, window_summary.txt:113-115).

  Item sets, all fixed and sha-pinned in the manifest:
    F1 needle at 20k and 32k, 3 depths (10/50/90), 2 items each = 12 items.
       Instrument: tools/needle_bench.py (:1-19, ask() at :54, deterministic word choice seeded 7 at :82).
       Reuse as is; pass --lengths 20k,32k --depths 10,50,90 --out <file>. Score: found / 12.
    F2 short QA, 40 items: 20 factual with a unique short answer, 20 arithmetic/logic with a checkable answer,
       all under 200 tokens. Exact-match after a documented normalisation (lowercase, strip punctuation), plus
       token-level similarity for the free-form half. Score: exact-match count / 40 and mean similarity.
    F3 reasoning, 8 items: the kind that produced the observed divergence (multi-step, a branch decision early).
       Score: (a) final answer correctness, (b) greedy token agreement statistics (below).
    F4 greedy token agreement, 16 prompts x 256 greedy tokens at temperature 0, seed 1.
       Score: per-position agreement against the BASE arm, and the BASE arm against ITSELF.

  The measurement that makes F4 meaningful: baseline self-agreement is NOT 100 %.
  Window summary section 6 records divergence at char 0 and at char 21 between two byte-identical requests on
  the control binary. So the gate measures the base arm's self-agreement rate R0 on the same 16 prompts and
  requires the arm's agreement with base to be at least R0's Wilson lower bound, and to be no worse than
  R0 minus 2 points if R0 itself is high. Concretely: run the base arm 5 times (16 prompts each, one cold boot,
  throwaway between requests) to get R0 as a distribution rather than a single number; the reference is the
  minimum over the 5 pairs, reported with its interval. An arm that agrees with base as often as base agrees
  with itself has passed; an arm that agrees less often has changed the output distribution in a way the numeric
  tier did not see.

  Pass criteria for P3, per arm:
    F1 found >= 12/12 and no item that base finds is missed by the arm       (a single miss fails the arm)
    F2 exact-match within 2 items of base, and mean similarity >= 0.97 of base
    F3 final answers all correct if base is all correct; otherwise no new wrong answers
    F4 agreement with base >= min(R0 pairs) and >= R0_lower_95 - 2 points

  Note the F1 caveat the W2 plan already recorded: needle scoring is a functional recall check, not a
  statistical measurement; 12 items cannot resolve a 2-point difference, so F1 is a PASS/FAIL tripwire only.

6. PER-ARM PASS/FAIL, AND SAMPLE SIZES

  Arm A1 FP16 prompt GEMM passes when, on 6 windows x 4095 positions:
    P0 ok, P1: dPPL <= +0.50 %, KLD both ways <= 5.0e-3, p99 <= 5.0e-2, top-1 >= 99.00 % (Wilson lower bound),
    0 NaN/Inf, P2 confirms within 0.20 % dPPL, P3 all four sets pass.
  Arm A2 GPU staging passes when, on the same windows:
    P0 ok, P1: dPPL <= max(0.02 %, 3xN0), KLD both ways <= max(1e-5, 3xN0), p99 <= max(1e-3, 3xN0_p99),
    top-1 >= 99.90 % and >= 3 sigma below the C0 self-agreement, 0 NaN/Inf, P2 confirms, P3 all four sets pass,
    AND the arm-live evidence below is present.

  Arm-live evidence, required or the gate is vacuous:
    A1 the f16 route must be proven to have run. Record STRATA_NC_ROCBLAS_VERBOSE=1 output and the
       nc_tuning launch lines for DType::f16 / f16_f32 (nc_rocblas_tuning.hpp:45,126-127,247-256), or the
       table-hit count; a leg whose log shows no f16 or f16_f32 launch is NOT MEASURED, not PASS.
    A2 the staging path must be proven to have run. Record stats.cpu_expert_misses > 0 and the staged-read
       counter for that leg (nc_engine.cu:3148 and :3237 increment cpu_expert_misses; the staging arm adds
       its own counter). A leg with zero host misses never touched the arm and is NOT MEASURED.

  Sample sizes, justified rather than asserted:
    P1 24,570 positions per arm. 6 windows is the smallest count that keeps the bootstrap block count usable
       for a p99 and keeps the run inside 40 minutes.
    P2 2 windows x 256 rows = 512 rows per arm, enough to confirm a 0.2 % dPPL agreement between instruments,
       not enough to judge the arm on its own. That is deliberate: P2 confirms, P1 decides.
    P3 12/40/8/16 items as above, plus 5 base repetitions for R0.

7. COMMANDS, ALL FROM ON-DISK SCRIPTS (rule 6)

  One script is built for this gate, in the project tree, reusing the existing pieces rather than adding a
  parallel harness (rules 30, 62):

    tools/nemochonk_rounding_quality_gate.py     new, thin. Four modes, no maths of its own where a module
      --corpus      pin the wikitext-2 windows: writes manifest.json with the file sha256, the 6 window starts,
                    per-window ids sha256 and the scored target ids. Offline. Reuses the tokenizer loader and
                    token_ids from nemochonk_quality_gate.py:148-194.
      --dump        one cold process per window per arm: strata-nemochonk --ids <csv> --gen 1 --dump-taps DIR,
                    with the arm's env. Collects final_norm.bin and its sha256.
      --score       host head: f32 dequant of output.weight (reuse the GGUF reader already in tools/,
                    tools/gguf_reader.py, or python -m gguf), final_norm @ W^T with float64 accumulation,
                    per-token nll/KLD/top-1/bpb, Wilson and block-bootstrap intervals, JSON out.
      --compare     two or three arm JSONs -> the gate table and PASS/FAIL/INCONCLUSIVE per arm.
    Engine-side scripts stay as they are: run_boot.sh, run_leg.sh, run_stop.sh in the W2 event directory.

  Exact invocations for the P1 tier, one window, one arm (the loop and the env come from the caller):

    python3 tools/nemochonk_rounding_quality_gate.py --corpus \
        --corpus data/quant_quality/wikitext2/wiki.test.raw \
        --corpus-sha256 bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a \
        --windows 6 --window-tokens 4096 \
        --gguf /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf

    LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib HSA_OVERRIDE_GFX_VERSION=9.0.6 \
    <arm env> \
    <bin> --model /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL \
          --gpus 2 --cpu-threads 7 --ctx 4096 --chunk 8192 \
          --superchunk 0 --host-experts-gb 22 --host-total-gb 20 \
          --ids "$(cat ids_w0.txt)" --gen 1 --dump-taps <out>/w0_<arm>

    python3 tools/nemochonk_rounding_quality_gate.py --score --arm <arm> --window 0 \
        --taps <out>/w0_<arm> --gguf <same shard> --vocab 262144 --hidden 4096 --out <out>/w0_<arm>.json

  Arm environments:
    base      no arm env
    base_b    no arm env, second process, same boot-state class (the C0 floor run)
    A1        the FP16 prompt GEMM switch, one env variable, name to be fixed in its own design; the switch must
              be an env, not a default change, so the default path stays byte identical (CONTRIBUTING rule)
    A2        the staging switch, same rule
  The model directory the W2 boots actually used is the Q4_K_XL pack named in b2_s0_boot.log
  ("model":"NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL").

  P2, the confirmation tier (existing pinned probe, top-32/256):
    python3 tools/nemochonk_quality_gate.py --prepare --corpus data/quant_quality/wikitext2/wiki.test.raw \
        --corpus-sha256 bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a \
        --num-chunks 2 --chunk-tokens 4096 --prompt-tokens 3840 --gguf <shard 1> --out out/qgate_w2
    python3 tools/nemochonk_quality_gate.py --run --manifest out/qgate_w2/chunks.json \
        --probe-bin out/window_binaries_20261227/hip_gfx906_build/nc_tf_probe --out out/qgate_w2/base
    python3 tools/nemochonk_quality_gate.py --compare --ref-dir out/qgate_w2/base --run-dir out/qgate_w2/arm \
        --dppl 0.5 --kl-mean 0.005 --kl-p99 0.05 --top1 99.0

  P3, functional:
    python3 tools/needle_bench.py --url http://127.0.0.1:8010 --lengths 20k,32k --depths 10,50,90 \
        --out <out>/needle_<arm>.json
    the QA and reasoning items and the agreement scorer ride in the same new script (--functional mode), which
    posts the fixed items from the manifest and records cached_tokens, the answer text and the token shas.

8. THE ONE ENGINE-SIDE ITEM THAT NEEDS ORACLE REVIEW (rule 24)

  Only if full-vocabulary KL from the ENGINE's own head is wanted in P2 (P1 already gives full vocabulary from
  the host head, so this is confirmatory, not blocking):

    file   engine/src/nemochonk/hip/nc_tf_probe.cu   (the probe tool, NOT the serving engine, NOT nc_engine.cu)
    change add "--raw-logits DIR" that writes the lg vector (:254, already full V, already copied D2H) as V
           little-endian float32 per row into <id>.rows.f32, and skips topk_row when K == 0.
    lines  argument parse beside :178, the row loop at :252-261 (forward_tokens at :254, topk_row at :260),
           writer beside :111-120.
    size   about 20 lines. No arithmetic change, no kernel change, no serving path.
    cost   disk ROWS x V x 4 B: 256 rows x 262144 x 4 = 268 MB per job per arm; memory unchanged (lg is
           already V floats).
    reader engine/tests/qwen4/q4_exact.py:141-148 already reads raw f32 rows with --vocab, so no new parser.
           Pass --vocab 262144 (DEFAULT_VOCAB there is 248320, a Qwen4 value, and would misread the file).
    pins   the probe is sha-pinned: PROBE_SHA256 at tools/nemochonk_quality_gate.py:88; the pin and the
           runbook entry (journal/gpu_window_option_a_draft_probe_runbook_20261227.md:234) must be updated
           together, and the rebuild is the hip-route configure recorded in
           out/window_binaries_20261228/BUILD_NOTES.txt:82-95.
    review this is a measurement tool, so it needs Oracle review and an operator signoff like any other engine
           artifact, even though it cannot touch serving.
  Not proposed, and why: a flag in nc_engine.cu to dump full-vocab logits per row. It would need an extra
  chunk x V x 4 B device buffer (4096 rows x 1.05 MB = 4.3 GB, more than the 932 MiB of VRAM headroom the boots
  actually have, b2_s0_boot.log line 2) or a per-row synchronisation inside the trunk, which perturbs the very
  timings the W3 window measures. The host head reaches the same full vocabulary for free.

9. RUNNING THIS INSIDE THE W3 WINDOW WITHOUT TOUCHING THE TIMING LEGS

  Facts that decide the schedule: nc_tf_probe and the one-shot --dump-taps run are their own processes that LOAD
  the model and take both cards. They cannot coexist with the serving engine on 8010. A boot costs 52 s wall and
  a load 40.5 s (b2_s0_boot.log), so switching is cheap but not free, and every switch perturbs the page cache
  and the card state the timing legs are judged in.

  Rule: quality work is a separate SLOT, never interleaved with a timing leg inside a boot.
    Slot Q1 (before the first timing boot of the window): P0 precheck + P1 base run + P1 base repeat (the C0
      floor). Nothing else is running. This also warms the page cache, which the first timing leg must then be
      allowed to settle from - do one throwaway prefill before the first measured leg, as the W2 window did.
    Slot Q2 (after the last timing boot is closed, before the window's teardown): P1 arm runs for A1 and A2, then
      P2 confirmation, then P3 cold boots. Arms inherit the same boot-state class as Q1; record MemAvailable,
      swap and card kernel lines per run exactly as run_boot.sh does.
    Timing legs in between: untouched, no quality process, no probe, no --dump-taps.
  Cost: Q1 about 2 x 2 windows x 110 s plus 2 loads = 10-12 min; Q2 about 4 window-runs plus P2 plus P3 =
  30-40 min. Both slots fit inside one window's opening and closing without moving a measured leg.

  Boot-state bookkeeping (the W2 standard, kept): per run record bin sha256, bin commit, MemAvailable before,
  card2/card3 VRAM before, kernel line count, GPU reset count, page-cache warmth, and the arm env in full. A
  quality run whose boot state differs from the C0 runs is not comparable to them for the top-1 bar, and the
  report must say so.

  If the window is too short for both slots: run Q1 only, with the arm runs appended to Q1's boot-state class
  and the timing legs moved to the next window. Do not run quality legs after a timing leg in the same boot.
  If only a sliver of time exists: P0 + P1 on 2 windows x 2048 rows is the minimum that still decides top-1
  (0.31 point interval) and gives an indicative KLD. Everything else is INCONCLUSIVE, never PASS.

10. WHAT MUST BE RECORDED (the report has to survive a reader who trusts nothing)

  Per run: arm label, arm env verbatim, binary path, binary sha256, binary commit, model pack name and shard
  sha256, probe path and sha256 (P2), corpus file and sha256, window manifest sha256, per-window ids sha256,
  --chunk, --ctx, KV type, host expert caps, GPU ids, MemAvailable/swap/VRAM before, GPU reset and kernel line
  counts, start and end timestamps, load wall, per-window forward wall.
  Per window: scored rows, sum NLL, PPL, bpb, mean and p99 KLD both directions, top-1 count and Wilson interval,
  max |dlogit| (P2), NaN count, and the sha256 of final_norm.bin (P1) so byte identity or its absence is a
  recorded fact rather than a claim.
  Per gate: the bar used, whether that bar was the provisional one or a C0 floor substitution, and the verdict
  PASS / FAIL / INCONCLUSIVE / NOT MEASURED, kept apart as CONTRIBUTING.md requires.
  Global: the C0 floor numbers, the P1-versus-P2 agreement number, and one line stating that the host head is
  common to both arms.

11. LIMITS, STATED UP FRONT SO NOBODY OVERREADS THE RESULT

  - P1 measures the trunk and the final norm through a host f32 head. An arm that changes the HEAD's own
    arithmetic (a rounding of output.weight, a head GEMM dtype) is NOT covered by P1 and needs its own gate.
    Neither A1 nor A2 does that: at M=1 the head keeps the GEMV path (nc_kquant_kernels.cu:1595-1607).
  - P1 covers 6 windows of 4096 tokens = 24,570 positions of one domain (Wikipedia). It says nothing about code,
    maths or long-context behaviour. F1's needle items cover recall at 20k/32k separately.
  - The absolute PPL here is not comparable to a published figure (section 1), only the deltas and the bpb are
    meaningful across arms.
  - The baseline non-reproducibility is an open bug. If C0 shows a non-zero floor, the arm bars widen by the
    substitution rule in section 4, and a change with a real but small effect can then pass. That risk is
    recorded, and the operator owns it: it is the direct cost of running under rule 72 while the bug is open.
  - Greedy agreement in F4 is measured against a baseline that does not agree with itself; the R0 distribution
    is the only honest reference and it is measured, not assumed.
  - The staging arm is only proven by its counter. A configuration where host misses do not occur during a
    4096-token window would make the arm a no-op; the gate reports NOT MEASURED, not PASS.

12. OPEN QUESTIONS FOR THE OPERATOR
  - The env switch names for A1 and A2 (the design keeps them opt-in and default-off; the names are not fixed
    here because they belong to those two changes, not to this gate).
  - Whether the 5 base repetitions for R0 in P3 are wanted in the first window or deferred; at 16 prompts x 256
    tokens they cost about 25 minutes of decode at the measured 2.1-4.1 tok/s.
  - Whether the corpus default of tools/nemochonk_quality_gate.py:85 is switched from the archive file to the
    pinned wikitext-2 test file. This note recommends the switch and records why.
