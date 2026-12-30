NemoChonk rounding quality gate, implementation of the W3 runners
date 2026-12-29, branch nemochonk-merge, design journal/nemochonk_quality_gate_design_20261229.md
status IMPLEMENTED AND CHECKED OFFLINE, then revised for the Oracle review (D1 blocking plus D2-D4, see
section 4). No engine edit, no build, no GPU touched, nothing committed.

1. WHAT EXISTS NOW

  file                                        lines  role
  tools/nemochonk_quality_gate_metrics.py      385   head (Q8_0 dequant, f32 matmul), per-row maths,
                                                    statistics (Wilson, block bootstrap, bpb)
  tools/nemochonk_rounding_quality_gate.py    1937   the runner: eight modes and the CLI
  tools/test_nemochonk_rounding_quality_gate.py 366  the offline checks, 26 of them, pytest-clean
  tools/bench_nemochonk_quality_gate_head.py    107  measured cost and determinism of the head

  Reused, not rewritten (rules 30, 62):
    tools/nemochonk_quality_gate.py            load_tokenizer (:148) and token_ids (:188)
    terminal/tools/strata_tokenizer.py          token_bytes for bits per byte
    terminal/tools/strata_quants.py             Q8_0 dequantize + BLOCK geometry
    tools/gguf_reader.py                        header and tensor directory only
    tools/needle_bench.py                        F1 needle, invoked as its own process, unchanged
    tools/nemochonk_benchmark_regime.py         nothing at runtime; the corpus cutting was reimplemented
                                               as whole fixed windows, which that module does not offer

2. MODES AND THEIR EXACT COMMANDS

  offline first, then the two that need hardware:

    python3 tools/nemochonk_rounding_quality_gate.py --corpus --work out/qgate_w3 \
        --corpus-file data/quant_quality/wikitext2/wiki.test.raw --gguf <pack shard 1>

    python3 tools/nemochonk_rounding_quality_gate.py --dump --work out/qgate_w3 --arm base --window 0 --dry-run
    python3 tools/nemochonk_rounding_quality_gate.py --dump --work out/qgate_w3 --arm base          # GPU
    python3 tools/nemochonk_rounding_quality_gate.py --precheck --work out/qgate_w3 --arm-a base --arm-b a1
    python3 tools/nemochonk_rounding_quality_gate.py --kld --work out/qgate_w3 --arm-a base --arm-b a1
    python3 tools/nemochonk_rounding_quality_gate.py --score --work out/qgate_w3 --arm base
    python3 tools/nemochonk_rounding_quality_gate.py --compare --work out/qgate_w3 --arms base_b a1 a1_rate a2
    python3 tools/nemochonk_rounding_quality_gate.py --functional --work out/qgate_w3 --arm base \
        --url http://127.0.0.1:8010 --repeats 5                                                     # GPU + server
    python3 tools/nemochonk_rounding_quality_gate.py --selftest
    python3 tools/test_nemochonk_rounding_quality_gate.py [--pack]

  Work directory layout, all under the chosen --work:
    manifest.json                       the pinned windows and their digests
    windows/wNN.ids.txt, wNN.targets.json
    taps/<arm>_wNN/                     the engine's --dump-taps output plus final_norm.bin
    runs/<arm>_wNN.json                 argv, env, boot state, digests, wall, evidence
    pairs/<a>__vs__<b>/wNN.json         the P1 numbers
    pairs/<a>__vs__<b>/wNN.rows.npz     the per-position series, so --compare needs no second head pass
    precheck/<a>__vs__<b>/wNN.json      P0
    scores/, functional/, compare.json

3. WHAT WAS MEASURED HERE TODAY (no GPU used)

  corpus pin, verified against the design
    wiki.test.raw            1,287,656 B, sha256 bbf94c53a05abe9e
    tokenizer                tekken-num3 from the Q4_K_XL shard, 262,144 ids
    ids in the file          292,773  (design says 292,773, exact match)
    windows cut              6 x 4096 ids, stride 0, rows 0..4094 scored
    scored positions         24,570  (design: 24,570, exact match)
    per-window ids sha256    f267948c, 956bd0b3, e0a25ad7, e9124660, d9a89b22, b9d4d19e
    special ids in windows   0 (no BOS/EOS/pad id inside any window, checked)

  output.weight, the head
    geometry                 262144 x 3072 Q8_0, 3.22 GB as float32
    dequant + load           7.5-11.2 s (varies with what else runs on this box)
    dequant sha256           9a87ed27d9444cbe56c31ba01bc2c32f (first 32 chars)
    matmul, 8 BLAS threads   k1024 f64 accumulation 46.5 s per 4095-row window
                             full-K f32            36.5 s per window, max |dlogit| 1.7e-6 against the f64 path
                             full-K f64            229 s per window
    determinism              identical head logits sha256 across three processes and at 8 and at 16 threads

  the design's H = 4096 IS WRONG for this pack: nemochonk.embedding_length is 3072 and output.weight is
  262144 x 3072. Every size in the design that used 4096 (final_norm.bin 67.1 MB, head 4.29 GB) is 0.75x here
  (50.3 MB and 3.22 GB). The runner takes --hidden and defaults to 3072.

4. DEFECTS FOUND AND FIXED WHILE IMPLEMENTING

  a) final_norm.bin holds the WHOLE last chunk, i.e. 4096 rows for a 4096-token window, while only rows
     0..4094 are scored. The first version of load_taps demanded exactly `rows` rows and would have refused
     every real dump. It now requires at least `rows` whole rows, drops the surplus, and every record names
     dumped_rows, scored_rows and dropped_rows. The synthetic test dumps 13 rows for 12 scored rows on purpose.
  b) The host head was unbounded in BLAS threads. Measured 266 s per window that way against 46.5 s pinned to
     8, because the box runs other lanes (load average 12-16 on 16 cores). HEAD_THREADS is now set for the
     process before numpy loads. This also keeps the logits byte identical, which the C0 floor depends on.
  c) The dPPL floor of a same-binary repeat can be NEGATIVE (measured -1.7e-5 % on the synthetic floor). The
     substitution rule now uses |N0| x 3: a repeat that lands below the first run is as much noise as one that
     lands above.
  d) The A2 top-1 bar is defined as "99.90 % AND at least 3 sigma below the C0 self-agreement". The first
     version only carried the constant. --compare now computes sigma = sqrt(p(1-p)/n) on the C0 rows and takes
     min(bar, C0 top-1 - 3 sigma), recording the substitution.
  e) A top-1 Wilson LOWER bound can fail a bar while the point estimate clears it, on a sample too small to
     decide. That is INCONCLUSIVE by the design's own trim-floor reasoning, not FAIL; a point estimate below
     the bar is still FAIL. Measured Wilson lower bounds at 95 %, exact, all counts perfect:
       512/512    = 99.255 %     2048/2048   = 99.813 %     2457/2457 = 99.844 %
       3838/3838  = 99.900 %     4095/4095   = 99.906 %     24570/24570 = 99.984 %
     The first perfect count whose lower bound reaches 99.90 % is 3838 (computed by scan, not interpolated).
     So: 2048 rows CANNOT clear a 99.90 % bar, and clearing it on a perfect run needs about 3838 rows, i.e.
     about one window short of the full six (6 x 4095 = 24,570). The design's trim floor of 2 x 1024 = 2048
     rows is therefore not enough for A2's top-1 bar; it is enough for A1's 99.00 % bar. A trimmed sample
     that comes in perfect but short of ~3838 rows comes out INCONCLUSIVE, never PASS, which is the intended
     behaviour and not a reason to lower the bar.
  f) --corpus collided with the design's own `--corpus <path>` in one argument table. The mode flag is bare and
     the path is --corpus-file.
  g) A control arm has no switch whose live evidence could be required, so requiring one made base and base_b
     permanently NOT MEASURED. Control arms now pass the evidence check on their run records alone; armed arms
     still need their pattern (or their binary's env name) to be present.
  h) --dump now refuses before spending GPU time when the binary does not carry the arm's own switch, and
     --dry-run prints the command with the 4096 ids elided.

  After the Oracle review (2026-12-29, not approved: D1 blocking plus D2-D4) these were fixed in place:

  i)  D1, BLOCKING: scan_evidence used ANY-match, so a1 passed on the always-present boot text (the per-card
      line already says "FP16-TC", nc_engine.cu:6633) and a2 passed on cold_experts=, which the control binary
      prints too. It is now ALL-match, and a pattern that captures a number must see it above zero. a1's
      pattern must see the arm word and its dtype on ONE line (a lookahead pattern), so two unrelated lines
      cannot satisfy it. Verified against the real boot line: a1 dead, a2 dead, cold_experts alone dead, a zero
      staging counter dead, a genuine arm line live.
  j)  D2: --functional treated cached_tokens absent as clean. Both servers emit usage.prompt_tokens_details.
      cached_tokens unconditionally (nc_http_server.hpp:1321, serve/server.py:7481), so an absent field means
      the reply did not come from the engine being measured: F5 is now NOT MEASURED for any missing field and
      FAIL for a non-zero one. Every item is stored, not the first 64.
  k)  D3: the Wilson arithmetic in this journal was wrong twice. First 99.255 % was given for 2048 rows when it
      is the 512-row bound. Then "about 2460 perfect rows" was given for clearing a 99.90 % bar, when 2460
      reaches only 99.844 %: the first perfect count that clears it is 3838 (99.900 %; 3837 gives 99.89998 %).
      (e) above now carries the measured scan, and --selftest asserts the 3838 figure, so the number cannot
      drift again. The conclusion never changed: 2048 perfect rows cannot clear 99.90 %, so A2's top-1 bar
      needs most of the six windows, and a short perfect sample is INCONCLUSIVE.
      Code was unaffected either way: _judge takes the Wilson lower bound for top-1 and marks INCONCLUSIVE when
      the point clears but the bound does not (:1191-1213, the INCONCLUSIVE branch at :1206-1210).
  l)  D4 (four notes, all applied):
      - the floor's dPPL is now the ratio of NLL sums over all windows (design section 3 pooling), with the
        mean of per-window ratios kept beside it as dppl_pct_mean_of_windows and the per-window list after it
      - the _bootstrap_series docstring said JSON and now names the npz path and its keys
      - a control arm's PASS now needs completed legs: exit 0, a final_norm.bin, and rows that match the window
        (a non-zero exit or a short dump is NOT MEASURED, not PASS)
      - a1 graded D-b2 (=2) while B6's rate arm is D-a (=1). Both variants are now graded: a1 stays the numeric
        control on the same bars, a1_rate is the new entry for STRATA_NC_F16_PROMPT_GEMM=1, and neither number
        is quoted as "the B6 number". THE OPERATOR PICKS WHICH VARIANT B6 PROMOTES.

5. HOW IT RUNS INSIDE THE W3 WINDOW (design section 9, kept as written)

  Q1, before the first timing boot, nothing else running:
    --corpus once (already done, offline, out/qgate_w3)
    --dump base w00..w05; --dump base_b w00..w05         2 boots, 12 window runs
    --precheck base vs base_b; --kld base vs base_b      the C0 floor
    --compare --arms base_b                               the floor numbers, before any arm exists
    then one throwaway prefill so the first timing leg settles (the W2 procedure)

  Q2, after the last timing boot is closed:
    --dump a1 w00..w05, --dump a1_rate w00..w05, --dump a2 w00..w05   only once a binary carries the switch
    --precheck and --kld for (base, a1), (base, a1_rate) and (base, a2)
    --compare --arms base_b a1 a1_rate a2 --p2-dir <P2 dir>
    P2: tools/nemochonk_quality_gate.py --prepare/--run/--compare (unchanged, existing runner)
    P3: --functional for base with --repeats 5 (the R0 set), then for each arm

  a1 is D-b2 (STRATA_NC_F16_PROMPT_GEMM=2, the numeric control) and a1_rate is D-a (=1, the arm the FP16 plan
  rates on B6). They are the same switch at different values, so they are two dumps and two pairs, not one.
  If the operator decides B6 promotes only one, the other dump is wasted GPU time: ask before Q2, not after.
  Dropping a1 saves about 25 min of the Q2 budget.

  Nothing in this tool may run between two timing legs. Every mode that touches the cards is a separate process
  that loads the model and takes both.

  Cost, from the measurements above and the design's own figures:
    head, per window per pair of arms     ~2 x 47 s = 95 s at 8 threads on an idle box
    forward, per window per arm           ~42-45 s (design section 2, from the W2 pp table)
    a full 6-window pair                  ~14 min of head plus ~9 min of forwards
    Q1 (base + base_b, 12 dumps)          ~25 min including two loads
    Q2 (a1 + a2, 12 dumps, 12 pairs)      ~50 min including two loads
    Q2 with a1_rate as well               ~75 min: one more load, six more dumps, six more pairs
  This box's load average changed the head cost by up to 5x today, so budget the upper end.

6. WHAT STILL NEEDS SOMEONE ELSE

  A1's switch STRATA_NC_F16_PROMPT_GEMM does not exist in this tree and is not in
  out/window_binaries_20261228/standalone_gfx906_build/strata-nemochonk (checked with strings). A2's
  STRATA_NC_STAGE_HOST_MISS does not exist either, and neither do the staging counters stage_host_experts /
  stage_rows / cold_experts its plan puts in section 11. So today both arms are NOT MEASURED by construction,
  which the tool now refuses to discover after a 40 s load.
    needed for A1: the env switch plus one stderr line carrying both the arm's word and the dtype it took
                   ("prompt gemm ... f16_f32" for D-b2, "... f16" for D-a). One line, not two: the per-card
                   boot text already prints a precision, so a dtype pattern alone passes a dead arm (D1).
    needed for A2: the env or flag switch plus its counters, at least one of which is non-zero per leg
    needed for A1 and A2 either way: a binary built with the switch, sha256 recorded in the run record

  The arm table is overridable with --arms-file {"arms": {...}} so an env name can change without editing code.

  P3 cannot measure token agreement: the engine exposes no tokenizer endpoint and no logprobs (only /health,
  /props, /v1/models, /v1/chat/completions). F4 therefore measures TEXT: reply sha256 equality per prompt and a
  common-prefix fraction, with cached_tokens asserted PRESENT and 0 on every scored item (a missing field is
  NOT MEASURED: both servers emit it unconditionally, so its absence means the reply came from somewhere else).

  P2 needs the probe-only --raw-logits addition of design section 8 for a full-vocabulary KL. P2 as it stands
  (top-256) still confirms PPL; --compare's P1-versus-P2 check reads whatever tools/nemochonk_quality_gate.py
  writes and needs no change here.

7. CHECKS RUN, ALL PASSED

  python3 -m py_compile on all four files                                    OK
  python3 tools/test_nemochonk_rounding_quality_gate.py                     26/26 checks pass
  python3 -m pytest tools/test_nemochonk_rounding_quality_gate.py           1 passed
  python3 tools/nemochonk_rounding_quality_gate.py --selftest               15/15 checks pass
  python3 tools/test_nemochonk_rounding_quality_gate.py --pack              real head, 262144 x 3072 Q8_0
  python3 tools/nemochonk_rounding_quality_gate.py --corpus ...             6 windows, 24,570 rows, pinned
  git status confirms nothing staged or committed; out/qgate_w3 carries only the corpus pin (388 KB)
  the two model shards are pinned in out/qgate_w3/shard_digests.json:
    00001 49,524,185,280 B sha256 acaa1922b5c5ec58..., 00002 3,858,659,584 B sha256 c874ab8b2eac2588...

  Not run, deliberately: --dump (needs both cards and a free port), --functional (needs a serving engine).
  Nothing on 8009 or 8010 was touched, no engine was built, nothing was committed.

  The 26 offline checks and what each pins: the identical-arm identities (dPPL 0, both KLs 0, top-1 100 %,
  |dlogit| 0), head determinism, a real perturbation being told apart from the floor, the NLL identity against
  lse - logit, bits per byte, the zero bootstrap, the tie-aware top-1 rule, the Wilson interval, the
  INCONCLUSIVE verdicts, the floor substitution, the dumped-versus-scored row split, P0 pass and fail, the
  --dump argv, the arm env, the pinned P3 item sets, plus the four review fixes:
    all-patterns-and-positive evidence (a1 and a2 dead on the real boot text, live on their own arm line,
      dead on a zero counter)
    both FP16 variants graded and the control named as the control
    a control arm passing only on completed legs (exit 1 and a short dump both NOT MEASURED)
    a missing cached_tokens NOT MEASURED while a non-zero one is FAIL
    the floor's dPPL pooled by NLL sums, with the mean of per-window ratios beside it
    --dump --dry-run printing the command and creating or deleting nothing
    how many perfect rows A2's 99.90 % top-1 bar needs (3838, measured; 3837 do not clear it)

8. REVISION 4 DEFECTS FIXED (2026-12-30, design section 4)

  Four defects, all found by reading the w3 window data, all fixed before the window is reported.

  8.1 DEFECT a - the floor never reached the top-1 agreement bar
    _bars widened only the max-sense metrics (dPPL, KL mean, KL p99). Top-1 is min-sense: it needs
    T' = min(T, 100 - 3 x N0 disagreement), which is the same rule stated for a metric where more is better.
    The C0 floor of the w3 window disagrees on 0.989 % of rows, so the A1 bar 99.00 % cannot be met by any arm
    and was silently a gate no arm could pass. Fix: _bars applies the min-sense widening for every arm and
    records bars["substituted"]["top1_pct"] = {from 99.0, to 97.03296703296704, kind "floor_widened"}.
    The dPPL and KL entries now carry kind "floor_widened" too.

  8.2 DEFECT b - control arms were skipped entirely
    _bars returned early for bars["source"] == "floor", so base/base_b were judged against the raw design bars
    while every arm was judged against widened ones. A control leg is the same binary as the other control leg
    and meets the floor by construction, so it cleared the raw bars with zero margin and was reported PASS on
    noise. Fix: the early return is gone; the control arms get the same substitution recorded (top-1 99.90 ->
    97.033; dPPL 0.02 and KL 1e-5/1e-3 stay, 3 x N0 sits far below them). BARS["floor"] is still the
    unsubstituted design table.

  8.3 DEFECT c - the A1 evidence pattern was a dtype, not an arm
    ARMS["a1"] matched r"f16_f32(?!\w)", which the D-a boot line can satisfy and which reads a precision rather
    than a switch. A1 therefore proved nothing about which variant ran. Fix: a1 matches "arm D-b2" on the same
    line as "prompt gemm", a1_rate matches "arm D-a". Verified by scan against the three real w3 logs:
      a1 live on a1_w00.log only; a1_rate live on a1_rate_w00.log only; base live on neither.
    The same defect made the six stored run records of a1 carry evidence_live=false from the old pattern, so
    _arm_evidence re-scans a leg's own log when the stored pattern is not the current one and says so.

  8.4 DEFECT d - a widened bar could certify an arm
    _judge treated a clear on a floor-widened bar as PASS, which is exactly what design :180-181 forbids: a gate
    the floor itself meets cannot tell an arm apart. Fix: _judge takes the metric's substitution, and a PASS on
    kind "floor_widened" becomes INCONCLUSIVE (detail names both bars); a FAIL on it stays FAIL; the A2 three
    sigma tightening is kind "a2_sigma" and a clear on it stays PASS; unsubstituted metrics are unchanged.

  8.5 CHECK COMMANDS AND RESULTS (all exit 0)
    python3 -m pytest tools/test_nemochonk_rounding_quality_gate.py   1 passed
    python3 tools/test_nemochonk_rounding_quality_gate.py             33/33 checks pass (was 26)
    python3 tools/nemochonk_rounding_quality_gate.py --selftest       18/18 checks pass (was 15)

    New offline checks: the real w3 C0 floor widens the A1 top-1 bar to 97.033 and records kind floor_widened;
    the control arm is widened too; clearing a widened top-1 bar is INCONCLUSIVE and missing it is FAIL; a
    widened dPPL bar behaves the same; A2 with a floor this wide is INCONCLUSIVE on top-1; the A2 three-sigma
    entry (kind a2_sigma) still PASSes a clear; the A1 evidence pattern fires on the D-b2 boot line only and the
    rate pattern on D-a only. New selftest checks: the control-arm widening, widened clear INCONCLUSIVE versus
    miss FAIL, and the a2_sigma clear PASS.

  8.6 COMPARE RE-RUN INTO NEW FILES (CPU only, reads out/qgate_w3, no engine, no port)
    qs1: --arms base_b --base-arm base --floor-a base --floor-b base_b
         -> out/nemochonk_window_20261230_w3_prefill_measured_wave/quality/qs1_compare_fixed.json, exit 0
    qs2: --arms a1_rate a1 --base-arm base --floor-a base --floor-b base_b
         -> out/nemochonk_window_20261230_w3_prefill_measured_wave/quality/qs2_compare_fixed.json, exit 0
    The earlier qs1_compare.json and qs2_compare.json are untouched: the comparison is by file.

  8.7 CORRECTED VERDICTS
    qs1 (base_b, the C0 control arm):  dppl INCONCLUSIVE, kl_mean INCONCLUSIVE, kl_rev INCONCLUSIVE,
      kl_p99 INCONCLUSIVE, top-1 INCONCLUSIVE, NaN PASS, arm_live PASS, precheck NOT MEASURED,
      P1-vs-P2 NOT MEASURED. Before the fix this arm read FAIL on four metrics against unwidened bars; it was
      always noise, never a difference. Overall NOT MEASURED (precheck and P2 absent).
    qs2 a1_rate (D-a, the rate arm):   dPPL +0.00491 % PASS, KL mean 9.69e-4 PASS, KL rev 9.71e-4 PASS,
      p99 1.14e-2 PASS, top-1 98.767 % INCONCLUSIVE (bar 97.033, widened by the floor), NaN PASS,
      arm_live PASS, precheck NOT MEASURED, P1-vs-P2 NOT MEASURED. Overall NOT MEASURED.
    qs2 a1 (D-b2, the numeric control): dPPL -0.00133 % PASS, KL mean 9.20e-4 PASS, KL rev 9.25e-4 PASS,
      p99 1.04e-2 PASS, top-1 98.812 % INCONCLUSIVE, NaN PASS, arm_live PASS (re-scanned logs), precheck
      NOT MEASURED, P1-vs-P2 NOT MEASURED. Overall NOT MEASURED.
    Both FP16 arms sit inside the A1 dPPL and KL bars with room; their top-1 cannot be certified against a
    floor that already spends most of the bar's headroom, and that is reported as INCONCLUSIVE, not PASS.

  8.8 STILL OPEN, NOT TOUCHED HERE
    precheck and P1-vs-P2 are NOT MEASURED for every arm because the w3 work directory holds no precheck
    records and no P2 directory was passed; both are separate runs. Nothing was committed (lane rule) and no
    engine, GPU or port was used.
