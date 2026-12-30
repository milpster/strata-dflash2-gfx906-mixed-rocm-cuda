D2 decode verify width, implementation plan, revised against live code
2026-12-29. Read-only lane: no build, no GPU, no port 8009/8010 contact, nothing committed.
Every line number below is from HEAD 84d8e9b0f7 read with git show, because the working tree
carries an uncommitted read-pipeline lane (+321 lines in nc_engine.cu) that shifts them.

0. WHAT CHANGED AGAINST THE SOURCE PLAN

The source plan (nemochonk_decode_tg_30tps_implementation_plan_20261229.md section 2) says D2 is
three max_chunk substitutions and that it is worth 1.18-3.33x. Two mechanism facts break that:

F1  The verify pass is re-split by the forward loop. forward_tokens runs
      while (done < T) { int chunk = std::min(T - done, opts_.max_chunk); ... }   nc_engine.cu:7110
    so a verify window wider than the resolved chunk does NOT run as one V-row pass. With
    --chunk 1 and a 6-token window, the "SINGLE batched trunk verify pass" at :7774 decomposes into
    6 consecutive 1-row forwards. Each of those routes, misses and reads its own experts. The union
    read that D2 is supposed to buy never happens. The flag as planned is therefore inert time-wise
    and bit-identical output-wise.

F2  At the standing register the window is already at its cap. With --chunk 1024 (the 80k anchor),
    nc_max_verify_drafts(requested, 1024) returns min(requested, 5) for any requested, so the
    draft width is already 5 and the window already 6 regardless of any new flag:
      depth            = min(mtp_depth, live 5)                    nc_engine.cu:7674
      have_lookup      = ... nc_max_verify_drafts(lookup_max_t, chunk) >= 1     :7675-7676
      max_l            = clamp(nc_max_verify_drafts(lookup_max_t, chunk), 1, 5) :7713
    There is nothing left to raise at chunk >= 6. A flag can only lower the window there.

F3  The 80k anchor never entered the verify machinery at all. Its boot carried no --lookup, so
    lookup_min_match was 0, have_lookup false; MTP was not loaded; the step fell through to the
    plain one-token path at :7724-7734. Evidence: the engine line in
    out/nemochonk_window_20261228_80k_infill_1024_decode/window_summary.txt reads
    "tg=592 (8.66 tok/s) hit=90.3% mtp=0.0%", and the boot line in the same directory reads
    "MTP=0 ... chunk=1024". So 8.66 tok/s is a plain V=1 decode at 90.26% hit.

Consequence. The gain D2 is looking for needs a V-row pass to actually run as V rows AND the draft
source to be armed. Both are reachable with existing flags at chunk >= 6. So:

  step A (zero code): boot --lookup 3 --lookup-max-t 5 on the standing --chunk 1024. This is the D2
          answer and it costs one boot.
  step B (code, only if step A shows the window has to be wider than the chunk, i.e. the chunk has
          to shrink for VRAM reasons): split the decode forward bound from the prefill chunk. This
          is a different edit from the source plan's, and it is the only version of D2 that can
          move tok/s when the chunk itself is small.
  step C: decode_verify + the host unit test, as the safety clamp and the regression gate for B.

1. EXACT EDITS

1.1 Step A, no edit
  Boot: --chunk 1024 --lookup 3 --lookup-max-t 5 --ctx 393216 (the anchor's other flags unchanged).
  Expected: window 6, drafts from the suffix lookup, no MTP weights needed.

1.2 Step C, the clamp flag (small, safe, default off = today)
  engine/include/strata/nemochonk/nc_verify_plan.hpp, after nc_max_verify_drafts at :97-100:

    inline int nc_resolve_verify_drafts(int requested, int max_chunk,
                                       int live_cap = nc_max_verify_drafts_live) {
        if (requested <= 0) return 0;
        return nc_max_verify_drafts(requested, max_chunk, live_cap);
    }

  requested <= 0 must return 0, and this is the correction of a real bug in the first draft of this
  plan, which had "requested > 0 ? requested : live_cap" and claimed the result was the identity at
  requested == 0. It is not. nc_max_verify_drafts(5, c) returns min(5, c - 1), which is 1..4 for
  c in 2..5, so a default-off flag would have raised the draft width on its own at every chunk below
  6: have_lookup is false today whenever lookup_max_t is 0 (:7675-7676), and depth today is clamped
  by max_ctx - cur_pos_ - 1 at :7674 and by the MTP depth at :7679-7684, neither of which the helper
  can see. Returning 0 keeps the default path literally untouched.

  The flag then only ever acts when it is set, and nc_resolve_verify_drafts must never replace an
  existing expression: at the sites it is combined with today's value, never instead of it (1.3 c
  states the same property as a test).

  engine/src/nemochonk/nc_engine.hpp, beside lookup_max_t at :61:

    int decode_verify = 0;   // decode verify drafts, 0 = off (today's window untouched), 1..5 = ask
                             // for that many drafts; still bounded by the resolved chunk and, for a
                             // decode pass, by the decode forward width (nc_engine.cu:7110)

  engine/src/nemochonk/nc_main.cpp, beside :1001-1002, in the parse_i32_safe style used at :921-927:

    else if (a == "--decode-verify") {
        const std::string raw = nx();
        int dv = 0;
        if (!parse_i32_safe(raw, dv) || dv < 0 || dv > nc_max_verify_drafts_live) {
            std::fprintf(stderr, "ERROR: --decode-verify needs 0..5 (0 = off), got '%s'\n", raw.c_str());
            return 2;
        }
        opts.decode_verify = dv;
    }

  One range everywhere: 0..5, and 5 is the live cap nc_max_verify_drafts_live. The earlier draft of
  this plan refused only above live+1 = 6, which accepted a 6 that the next line would clamp to 5 -
  a flag that says one number and does another. Refuse > 5 so the accepted value is the value used.

  help line after :227:
    "  --decode-verify N      Decode verify drafts 0..5 (0 = off, the default). Bounded by the\n"
    "                         resolved --chunk and, in decode, by the decode forward width.\n"

  engine/src/nemochonk/nc_engine.cu. First give :7674's geometry clamp a name, because the raise at
  :7677 has to respect it and a second copy of the expression would drift:

    const int geom   = std::min(nc_max_verify_drafts_live, std::max(0, opts_.max_ctx - cur_pos_ - 1));  // was inline at :7674
    depth            = std::min(depth, geom);                                                            // :7674, same value as today
    const int dec_w  = (opts_.decode_verify > 0) ? nc_resolve_verify_drafts(opts_.decode_verify, opts_.max_chunk) : 0;
    const int look_d = std::max(nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk), dec_w);

  The sites widen, they do not replace. With decode_verify == 0, dec_w is 0, look_d is exactly today's
  lookup term, and every one of the three lines evaluates to what it evaluates to today:

  :7676  ... nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk) >= 1)
              -> ... look_d >= 1)
  :7677  depth = nc_max_verify_drafts(depth, opts_.max_chunk);
              -> depth = std::max(nc_max_verify_drafts(depth, opts_.max_chunk), std::min(dec_w, geom));
          dec_w, not look_d, and the min with geom, for two separate reasons. On look_d: look_d carries
          lookup_max_t, so using look_d here would raise the window whenever
          lookup_max_t exceeds the MTP depth - a change with the flag off, which is the exact defect
          this line exists to avoid. dec_w is 0 when the flag is 0, so the max() is today's value.
          The min with geom is what keeps a raise honest near the end of the context: depth has
          already been clamped to max_ctx - cur_pos_ - 1 at the renamed :7674 line above, and without
          the min a 5-draft request at cur_pos_ = max_ctx - 2 would set depth past the 6-position
          history the GDP ring holds.
  :7713  const int max_l = std::clamp(nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk), 1, nc_max_verify_drafts_live);
              -> const int max_l = std::clamp(look_d, 1, nc_max_verify_drafts_live);
  The live cap stays enforced twice over: look_d is at most 5 because nc_max_verify_drafts clamps to
  nc_max_verify_drafts_live, and the std::clamp at :7713 keeps the 1..5 range.

1.3 Step B, the decode forward bound (the only version that can gain at small chunk)
  engine/src/nemochonk/nc_engine.hpp:  int decode_chunk = 0;  (0 = the prefill chunk, today)
  engine/src/nemochonk/nc_main.cpp:    --decode-chunk N parse (refuse > 8192) + help, same style.

  engine/src/nemochonk/nc_engine.cu, three edits, and the order of them is the whole point:

    a) raise the resolved chunk at its single resolution point, :5501, replacing
         opts_.max_chunk = Tmax;
       with
         if (opts_.decode_chunk > 0)
             Tmax = std::max(Tmax, std::min(opts_.decode_chunk, nc_verify_legacy_rows));
         opts_.max_chunk = Tmax;
       Read the resolution again: Tmax is resolved at :5451-5500 and the flag branch at :5483-5499
       calls dflash2_load_vram_estimate with the OLD Tmax at :5485. Raising Tmax before that call
       would change the VRAM estimate and could turn a working boot into an "insufficient free VRAM"
       refusal, so the raise goes after the estimate and before the assignment. That is :5501, not
       :5630. This is the correction: the first draft of this plan raised Tmax at :5630, which is
       seventy-one lines too late to be seen by the host charge (:5612-5615) and the pinned
       allocations (:5617-5618) that come before it.

    b) the host buffers that a decode pass writes T*H into are sized at :5617-5618 and charged
       against the host budget at :5612-5615, both from Tmax, both BEFORE :5630. They must see the
       raised Tmax too, and they do once (a) is at :5501:
         h_emb_stage       :5617, written by memcpy of chunk * H * 2 B at :7131
         h_streams_bridge  :5618, written by memcpy of chunk * R * H * 4 B at :7178
       With (a) at :5630 instead, both stay one row wide while :7110 sends a 6-row chunk into them:
       a host heap overflow of 5 x H x 2 B and 5 x R * H * 4 B on every decode step. This is the
       reason the raise cannot live in the allocation block.

    c) the forward loop bound at :7110:
         const int fwd = (T <= nc_verify_legacy_rows && opts_.decode_chunk > 0) ? opts_.decode_chunk : opts_.max_chunk;
         int chunk = std::min(T - done, fwd);
       and the three verify-site caps of 1.2 must read the same width, or the wider forward runs with
       have_lookup still false: with --chunk 1 --decode-chunk 6, :7676 keeps asking
       nc_max_verify_drafts(lookup_max_t, opts_.max_chunk) which is 0 for chunk 1, the window stays
       plain decode, and only the cost of the wider buffers is paid. So 1.2's dec_w/look_d lines in
       this arm use std::max(opts_.max_chunk, fwd) as their chunk argument, i.e. the decode forward
       width, at :7676, :7677 and :7713 alike. Prefill (T > 6) still takes today's expressions.

  Nothing else. Prefill calls keep T > 6 and keep the chunk-major loop unchanged.

2. BEHAVIOUR, STEP BY STEP

| stage | what runs | width | bound |
|---|---|---|---|
| prefill | forward_tokens over T tokens | min(T, max_chunk) | :7110, unchanged |
| decode, no lookup | plain one-token forward | 1 | :7724-7734, unchanged |
| decode, lookup armed, chunk >= 6 | single pass over [last, drafts] | up to 6 | :7774, live cap 5 at :7674 |
| decode, lookup armed, chunk 1..5 | pass split into chunk-many single-row forwards | 1..5 effective | :7110, F1 |
| --decode-verify N set, chunk >= 6 | today's pass, drafts widened toward N | min(N, 5, chunk-1) drafts | 1.2, :7674 + :7677 |
| --decode-verify N set, chunk 1..5, no step B | pass still split, so N buys nothing | 1..5 effective | :7110, F1 |
| step B armed | pass bound by decode_chunk, resolved chunk raised to cover it | up to min(decode_chunk, 6) | 1.3 a and c |

Greedy path: each draft is compared with the target argmax and the target token is emitted on
reject, :7785-7805. Sampled path: nc_spec_verify_drafts, :7821 and nc_sampling.hpp:147-152. Rollback
to the accepted prefix at :7916, position at cur_pos_ = saved_pos + accepted + 1 (:7919).

3. ARITHMETIC AND FLOP COST

Per emitted token, a V-row pass that emits k tokens is V/k times the baseline arithmetic:
dense projections, MoE up/down for V rows, attention over V queries all scale with rows and there is
no row sharing. At V=6, k=2 that is 3.0x the FLOPs of plain decode. What D2 reduces is only the
expert read: reads per emitted token go from m_1 x 3.188 MiB to m_V x 3.188 / k MiB, where m is
distinct missed experts per pass. So this lever is a pure I/O for arithmetic trade and it only pays
while the wall is I/O, which at 80k it is (design 2.1-2.2: 28 MoE layers x 4.2-6.0 ms against a
115.5 ms token).

4. EXACTNESS

Emitted stream. Both verify paths emit the target's own token: greedy emits the target argmax on a
reject, sampled goes through nc_spec_verify_drafts. A bad drafter costs time, not quality.

Is a V-row pass bit-identical to V single-row steps? Mostly, and where it is not, the difference is
the accumulation order the engine already varies run to run.
 - row-invariant by construction: K-quant dense GEMV, nc_kquant_kernels.cu:757 and :763 - each token
   column owns its accumulator acc[r][j] and its own kq_warp_sum, and the lane striding is
   independent of the column count, so NC=1 and NC=6 give the same bits per column
   (launch_kquant_gemv_t, :1382-1396). BF16 GEMV keeps M <= 8 on the same route
   (nc_kernels.cu:1064, :1139, with the row-invariance comment at :927-928). Attention split count
   is one value for the whole window: if (T <= 8) n_splits = 32 (nc_kernels.cu:3602-3603).
 - NOT invariant: atomicAdd into the shared FP32 latent accumulator (nc_kernels.cu:3983 batched,
   :4181 grouped, :1369 K-quant grouped) makes the sum order over experts depend on which block
   wins the atomic; the CPU pool assigns work by atomic counter. Both are already run-to-run
   nondeterminism in this engine, documented as C3 and C4 in
   journal/nemochonk_temp0_nonreproducibility_investigation_20261229.md.
 - route change to name: use_grouped_gpu = (T > 1 || sc_rows > 0) (nc_engine.cu:3058), so a V=6
   decode pass flips from the batched expert kernels to the grouped ones. The grouped kernels clamp
   cnt to 8 (nc_kernels.cu:4113 at HEAD, 6 <= 8 so no loss) and keep one accumulator per token column (:4162-4171),
   so it is a different kernel, not a different arithmetic.
 - 80k top-k route change: at V=1 and max_kv > 8192 the DSA indexer takes the 11-bit histogram path
   (nc_kernels.cu:3123-3133); at V=6 it takes k_dsa_radix_topk with one row per block (:3135). Both
   select top-k by the same score comparison; ties are broken in atomic-ticket order in both. This is
   the one place where a tie can change the selected key set, and it is the same class of tie the
   engine already has at V=1.

Rule 72: not invoked, and not needed. Nothing here changes a rounding rule or a quantisation; a
multi-row pass with the same row-invariant kernels is what every prefill chunk already does with
1024 rows. What the arm still needs is a comparison, not a sha assertion: the temp-0 sha gate is
already red on the control binary (its own pair disagrees, per the investigation journal), so state
the gate as "a1's first 64 tokens are compared against a4's plain-decode stream on the same prompt,
and any difference is reported as a tie/atomic-order difference, never silently accepted".

5. VRAM AND HOST COST

Step A: zero VRAM. The buffers it needs already exist and are already sized for 6 rows: d_logits
6 x vocab (:5945 at HEAD), d_argmax_id/val 64 slots (:5946-5947), Q8 image 6 columns (:5704),
GDP conv history 6 rows (:5833-5836), verify head Q8 only when Vlen <= 6 (:7782), single D2H cap 6
(:569). Host: the suffix drafter's n-gram table, no VRAM. Computed from suffix_drafter.hpp:181-185
(Slot 48 B: u64 key + 8 x u32 pos + u8 n, padded), capacity 1<<19 tokens rounded to 1<<20 slots,
two tables in v2 (v2_ default true), so about 96 MiB host plus a position array. That cost is paid
by --lookup itself, not by D2, and it is why step A needs no new allocation.

Step C: zero (a constant).

Step B: positive and small. Raising Tmax to 6 makes every Tmax-scaled line in :5632-5692 six rows
wide instead of one. The largest terms are d_moe_inter (Tmax x K x I x 2 B) and d_streams
(sT x R x H x 4 B). Computed from the allocation expressions, not measured: about 0.13 MiB per
extra row (d_moe_inter 10 x 4096 x 2 B and d_streams 3 x 3072 x 4 B dominate), so about 0.8 MiB at
6 rows and about 2.1 MiB at 16. It comes out of the expert pool, which is the
wrong direction for hit rate, and that is the argument for capping the floor at 6
(nc_verify_legacy_rows) rather than at the chunk.

6. EXPECTED GAIN AT 80k

Baseline a4: V=1, chunk 1024, no lookup: 8.66 tok/s, 115.5 ms/token, 27.3 misses/token, 280 lookups,
hit 90.26%, 4.23 ms per marginal miss (window_summary.txt, design 2.1).
Model: tok/s = k / (m_V x 4.23 ms + c), m_V = 27.3 x g, g = the miss-growth factor of a 6-row window,
k = 1 + accepted drafts. k and g are both unmeasured today; that is what step A reports.

| arm | V | k | g | ms/token | tok/s | source |
|---|---|---|---|---|---|---|
| a4 control | 1 | 1 | 1.0 | 115.5 | 8.66 | measured |
| a1 realistic prose | 6 | 2 | 1.7 | 98.0 | 10.2 | design 3.2 |
| a1 good acceptance | 6 | 4 | 1.7 | 49.1 | 20.4 | design 3.2 |
| a1 ceiling | 6 | 5 | 1.7 | 39.3 | 25.4 | design 3.2 |
| a1 short of 30 | 6 | 5 | 1.5 | 34.6 | 28.9 | design 3.2 |

Honest band for step A on this corpus: 1.2-1.8x, i.e. 10-16 tok/s. The corpus is Wikipedia-like
prose (window_summary.txt), which is the regime where a suffix lookup accepts least; the 20-25 tok/s
rows need 3-4 of 5 drafts accepted, which needs code, JSON or repeated structure. State the band as
1.15-2.35x with 10-16 as the expectation, and let a1's k and g replace the estimate rather than
average with it.

Step B adds a separate, smaller effect: shrinking the chunk from 1024 to 6 frees the chunk-scaled
scratch (kv+scratch is 0.49 GiB per card at chunk 1024, boot line), which buys expert slots and
therefore hit rate. Arithmetic, unmeasured, and the miss arithmetic was wrong in the first draft:

  about 0.4 GiB per card chunk-scaled -> about 0.8 GiB total
  -> about 260 expert instances at 3.188 MiB each (0.81 GiB / 3.188 MiB = 260)
  -> +1.8 points of instance coverage (260 / 14336)
  -> +1.8 points of hit at the b6 calibration (design 2.4: at 46.3% instances the hit is 46.0%, so
     one instance point is about one hit point there)
  -> 1.8 points of 280 lookups = 5.0 fewer misses per token, not the 0.5 the first draft printed
  -> 5.0 of 27.3 misses is about 18%, so about +22% tok/s, i.e. 8.66 -> about 10.6, before any
     verify window is involved.

The first draft's "0.5 fewer misses" was the same 1.8 points divided by the wrong ratio (2.8 misses
per hit point instead of 1/280 lookups). Which of the two ratios applies is the one thing to check
before quoting this: 280 x 0.018 = 5.0 is the lookup arithmetic and is the one I stand behind; the
2.8 ratio would only hold if a hit point moved 2.8 misses, which contradicts 280 lookups and
would mean the hit percentage is not decode-only. It is decode-only (design 2.1, reset_stats before
the loop), so 5.0 misses stands. Either way this is an estimate off a 0.49 GiB boot line, so
measure it as b1-style hit at chunk 6 and do not bank the 22%.

7. GATING TESTS, IN ORDER

| # | gate | pass condition | why |
|---|---|---|---|
| G1 | build | the two touched files compile on gfx906 per AGENTS.md | the engine rule, no new file |
| G2 | test_verify_plan | extended sweep passes (section 8) | the clamp is the only new logic |
| G3 | default identity | --decode-verify absent: boot line and the a4 decode stream match the anchor | rule 12, no regression |
| G4 | refusal | --decode-verify 6, 7 and -1 exit 2 with the message; 0..5 accepted and used as given | parse guard, one range |
| G5 | a1 vs a4 on the same prompt | k, g and hit are reported from the same reset_stats window | the whole lever is k/g |
| G6 | stream comparison | a1's first 64 tokens against a4's; differences explained, not averaged | section 4 |
| G7 | memory | per-leg max_rss, min_avail, swap, per-card VRAM recorded | box rule for every leg |
| G8 | Step B only: host staging | boot --chunk 1 --decode-chunk 6 does not refuse and does not fault; VmHWM rises by about the 6-row h_emb_stage and h_streams_bridge, not by 1-row figures | D1's :5612-5618 charge and :7131/:7178 writes |
| G9 | Step B only: the window actually widens | the a1 leg at --chunk 1 --decode-chunk 6 reports have_lookup true and drafts > 0, not a plain V=1 decode | D2's :7676/:7677/:7713 must read the forward width |

8. STANDALONE UNIT TEST (no GPU, no CUDA)

Extend engine/tests/nemochonk/test_verify_plan.cpp (already registered at engine/CMakeLists.txt:1523-1534,
CUDA-free, include dir is engine/include). Add to it:

  a) the default is exactly off, over requested in {0,-1,INT_MIN} and max_chunk in
     {-8..20, 256, 1024, 4096, 8192, INT_MAX}: nc_resolve_verify_drafts(r, c) == 0. This is the
     defect the first draft of this plan would have shipped, so it is the first test: a 0 must not
     silently widen anything, and in particular a chunk of 2..5 must not turn a lookup-disabled or
     max_ctx-clamped decode into a drafted one.
  b) the set case: for requested in {1..5}, nc_resolve_verify_drafts(r, c) equals
     nc_max_verify_drafts(r, c) and never exceeds min(requested, 5, max(0, c - 1)) and never exceeds
     nc_max_verify_drafts_live, so the 6-row buffers and the static_assert at nc_verify_plan.hpp:58
     can never be exceeded by the flag.
  c) the widen-not-replace property, as integer assertions mirroring 1.2 without CUDA, for
     c in {-8..20, 1024, 8192} and lookup_max_t in {0..5}:
       decode_verify == 0  =>  look_d == nc_max_verify_drafts(lookup_max_t, c) exactly,
                               and the :7677 result == nc_max_verify_drafts(depth, c) exactly, for
                               depth 0..5 - i.e. the flag off cannot move any of the three sites;
       decode_verify > 0   =>  look_d >= nc_max_verify_drafts(lookup_max_t, c), and
                               max(nc_max_verify_drafts(depth, c), min(dec_w, geom)) <= geom for
                               geom 0..5, so the raise never passes the max_ctx geometry clamp.
  d) a note in the file header that the flag is bounded by the decode forward width: with
     --chunk 1 --decode-chunk 6 the forward loop runs 6 rows but a chunk-1 verify cap still says 0,
     which is why 1.3 c switches those caps to the forward width. The GPU half (that a wider pass is
     actually split, or actually not split) is only observable in a leg, and G5 is where it shows.

Run: python -m pytest is not needed; it is a ctest case. ctest -R test_verify_plan in the build dir.

9. RISKS

| risk | effect | mitigation |
|---|---|---|
| suffix lookup rarely fires on prose | k stays 1, D2 buys nothing | a1 reports k in one leg; DFlash2 is the phase-two draft source |
| g above 1.7 at 80k | window reads more experts, gain collapses toward 1.0 | G5 reports g before anything else is built |
| grouped-kernel route at V>1 is slower per row | cost not in the model above | G5's ms/token is the check; if V=6 loses to V=4 the window is the knob |
| chunk-scratch freed by step B goes to the wrong pool | hit does not rise | measure hit at chunk 6 against chunk 1024 before trusting the 18% |
| --decode-verify read as a gain knob | an operator sets it at a small chunk and sees nothing | help names the chunk bound; 1.3 c is what makes it act there |
| Step B raises Tmax after the VRAM estimate | a boot that worked refuses for insufficient VRAM, or overflows the 1-row host staging buffers | the raise is at :5501 by construction; G8 checks both |
| Step B at chunk 6 | 6-row pass is 6x the dense FLOPs for k tokens, so k < 6 is a net loss on the dense part | G5 reports ms/token at V=4 and V=6 and the smaller window wins |
| line numbers | the working tree has an uncommitted +321-line lane | every citation here is HEAD; re-read before editing |

10. STEP ORDER

| step | work | cost | gate |
|---|---|---|---|
| 0 | read this journal, confirm F1-F3 on the live tree | read only | done |
| 1 | step A leg: --lookup 3 --lookup-max-t 5 at chunk 1024, 8k and 80k | one or two boots | G5, G6, G7 |
| 2 | decide from k and g: stop, widen with step B, or wait for DFlash2 drafts | no code | decision record |
| 3 | step C clamp flag + unit test, then re-check 1.3 c still reads the forward width | small edit | G1-G4 |
| 4 | step B only if step 2 asks for it | medium edit | G1, G2, G5, G8, G9 |
