NemoChonk temp-0 determinism: concrete implementation plan for F1-F4
2026-12-29. Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7, engine 8c93e80d98
(git diff --stat 8c93e80d98 HEAD -- engine/ is empty, so every engine line number below is valid at HEAD).
Read-only design lane. No engine edit, no build, no boot, no GPU, no port 8010 or 8009, no commit.
Only file written: this one.

Inputs, both read in full:
    journal/nemochonk_temp0_nonreproducibility_investigation_20261229.md      (258 lines, causes C1-C5, arms 1-5)
    journal/nemochonk_determinism_atomics_pin_design_20261229.md             (369 lines, Oracle APPROVED, D1/D2)
Marks: CODE = file:line read at this HEAD. MEASURED = read from a named artifact. DERIVED = arithmetic shown.
EST = model with a band. STATIC = source reading, not run.

============================================================================
0. THE PLAN IN ONE PARAGRAPH
============================================================================
Four code changes, five fixes, one order. F1 makes the DSA sparse index list deterministic in both content and
order by replacing the atomic ticket with a contiguous-range prefix placement inside the two existing selectors.
It is the only fix that can change the attention INPUT, and it is the smallest edit. F2 removes the two real timing
dependencies in expert promotion so that residency is a function of the routing history and nothing else. F3
replaces the six-way atomicAdd into the f32 latent accumulator with an unconditional store into a T*K-row partial
table plus one ascending gather, 240 MiB per card at chunk 8192. F4 pins hipBLAS/rocBLAS atomics off on both
handles the tree owns. A fifth, three-line change makes the CPU pool tile assignment static. All five are behind
separate environment variables, all default off, so one binary serves every arm and the default path stays
byte-identical (CONTRIBUTING.md:63). Before any of that, one no-code measurement decides whether the work is even
the right work: the 5-arm experiment of the temp0 document, plus a device-side hash of d_idx_topk, which is the
single piece of evidence that document says is missing.
Honest prediction, stated before it is run: with residency frozen (--promote 0), F1 alone is the most likely single
restorer; with defaults (--promote 3) F1+F2 is the most likely pair; F3 and F4 are last-bit backstops whose cost
only becomes defensible once F1 and F2 are measured in. Section 8 says what would falsify that.

============================================================================
1. WHAT EACH CANDIDATE MECHANISM CAN DO TO A TOKEN, RANKED BY MAGNITUDE
============================================================================
This ranking is what the fix order follows. It ranks by how large a change each mechanism can put into a token,
because that is what decides whether a sha gate can hold; the temp0 document ranks by structural likelihood and so
puts the DSA set first, and the Oracle document puts residency first on the ground that it is measured. The table
below agrees with the Oracle document on the order and with the temp0 document on the mechanism list.

  rank mechanism                     largest change it can make            survives the bf16 round?   source
  M1   residency (which code path    a different computation per expert   yes, many bf16 ULPs      MEASURED
       computes an expert)           (CPU AVX2 tanh vs GPU tanhf,                                  (hit 84.5 vs
                                     different dot blocking)                                        88.1 percent)
  M2   DSA selected SET at a tie     one key in or out of a 2048-key      yes, a different input  CODE
                                     attention set                        entirely
  M3   DSA list ORDER (set equal)    re-association of an online softmax  mostly: the attention    CODE
                                     over up to 2048 terms                output is bf16
  M4   latent_accum add order        about 1 f32 ULP on the routed row    attenuated, see 1.1     CODE + DERIVED
  M5   rocBLAS split-K               re-association of a dense GEMM       mostly, out is bf16/f32 CODE
  M6   CPU pool tile assignment      different addend values per thread,  mostly, same as M4      CODE
                                     fixed join order
  1.1 Why M4 is attenuated but not negligible (DERIVED, and it is the number the temp0 document does not carry).
      d_latent_accum is f32 (nc_engine.cu:5688) and the next consumer rounds it: nc_rmsnorm_f32_to_bf16 into
      d_latent_normed, nc_linear into a __nv_bfloat16* routed_out, then nc_add_bf16 (nc_engine.cu:4033-4036; the
      super-chunk form at :3817-3834). A 1-ULP f32 change (2^-24 relative) flips the bf16 rounding only when the
      value sits within 2^-24 of a bf16 midpoint, probability about 2^-24 / 2^-8 = 2^-16 = 1.5e-5. Elements per
      8k chunk: 768 latent rows x 8192 tokens x 28 MoE layers = 1.76e8, so about 2.6e3 bf16 values flip, each by
      one bf16 ULP on one element of a 3072-wide hidden vector, i.e. about 1.3e-6 relative on a logit. So M4
      reaches the logits at the margin, not at the level M1 or M2 does. Consequence: F3 is worth its 240 MiB only
      after F1 and F2 are measured, which is the Oracle document's option-A-first conclusion reached independently.
  1.2 A measured fact that sharpens the whole plan: the failing request's last prefill chunk is T=2, not T=8192.
      MEASURED b2_s0_engine.log: "chunk_tokens=16387" then "chunk_tokens=2", req_tokens 16389. So token 0's logits
      come from a 2-row dispatch whose own accumulators are tiny, and the big chunk reaches it only through (a) the
      bf16 KV rows it wrote and (b) the GDP recurrent state, zeroed per request at nc_engine.cu:6712-6715. Precisely
      what is float there: the three short convolutions are zeroed as 2-byte elements (q_conv :6712, k_conv :6713,
      v_conv :6714, each a x3 x sizeof(bf16) span, i.e. bf16 state re-quantised every chunk), while the SSM state IS
      f32 (:6715, x sizeof(float)). So the carried-forward low bits come from the f32 SSM (:6715) and from a bf16
      re-round of the convolution windows, which is a rounding the routing cannot avoid.
      Two consequences that stand: a chunk-sized table is needed for the gate (an 8192-row chunk has to be
      reproducible) but not for the decisive row; and a decode-sized F3 would NOT close it, because the SSM state
      (:6715, f32) carries the big chunk's last bits forward.

============================================================================
2. F1 - DETERMINISTIC DSA SPARSE TOP-K: CONTENT AND ORDER
============================================================================
2.1 Where the selection happens, and which selector actually runs
  Prefill (T > 1): nc_engine.cu:2746 takes the sparse branch when pos_start + T > dsa_topk (2048, nc_config.hpp:57).
    The indexer is called in tiles of GpuCtx::IDX_TILE = 32 rows (nc_engine.cu:573, :2754-2763).
    nc_dsa_indexer_topk (nc_kernels.cu:3100) then takes the single-block-per-row path at :3134-3136, because the
    11-bit multi-block chain is gated on T == 1 and max_kv > 8192 (:3123). PREFILL USES k_dsa_radix_topk (nc_kernels.cu:2885-2947).
  Decode (T == 1, max_kv > 8192): the 11-bit chain runs, k_dsa_hist11 :2952, k_dsa_find_bin11 :2971, k_dsa_emit11
    :3014, k_dsa_finish11 :3030, launched at :3130-3133 only when that gate holds.
  THE TWO PATHS ARE NOT SPLIT BY PREFILL VERSUS DECODE, and an earlier draft of this plan said they were. The gate at
    :3123 tests T, which is the TILE size tc = min(IDX_TILE, T - t0) passed at nc_engine.cu:2761, not the request
    length. A prefill of any length whose last tile is a single row (T mod 32 == 1, and always the tail) therefore
    runs the 11-bit chain for that row, and 16387 mod 32 = 3, so the W2 requests' 16387-token chunk ends in a 3-row
    tile and does NOT take it, while an exact multiple plus one would. Both selectors must therefore be fixed, both
    are exercised by the gate's 512 decode tokens, and the tail case is a third caller that no arm isolates. This is
    the reason section 2.2's defect list covers both kernels rather than the decode one only.
2.2 Two separate defects, not one
  D-a, order: every emitter writes with an atomic ticket and the list is consumed in written order.
    k_dsa_radix_topk :2934-2940 (key > thresh) and :2941-2947 (key == thresh), atomicAdd(&s_write_cnt) at :2936
      and :2943.
    k_dsa_emit11 :3021 atomicAdd(&g_meta[2]) then topk_out[pos] = j at :3022-3025.
    k_dsa_finish11 :3085-3090 and :3091-3097, atomicAdd(&s_wcnt) at :3086 and :3094.
  D-b, set: when more keys tie at the final threshold than the remaining budget rem, the ticket decides WHICH of
    them is emitted. rem is s_rem in k_dsa_radix_topk (:2930-2931, used at :2933) and rem0 = g_meta[1] in
    k_dsa_finish11 (:3082). D-b is a material change: a different key enters a 2048-key attention set, so it is M2,
    not M3.
  Consumer: sp_row at nc_kernels.cu:3220, the loop at :3227, the running-max rescale and the fmaf accumulation at
    :3261-3269, direct bf16 store when n_splits == 1 (:3275-3282). Split counts 32/16/8/4 at :3601-3606 and
    :3630-3632, so at prefill T=8192 n_splits is 1 and the list order IS the add order with no merge to normalise
    it; at decode the split membership also depends on the order, and k_mqa_attn_merge (:3375-3403) then combines
    splits in split order (:3385-3398).
2.3 The fix: contiguous-range counting and prefix placement, in place of the ticket
  Target form: a fully ascending-position list, produced by counting rather than racing, because that is canonical,
  needs no sort, and makes prefill and decode share one association.
  The observation that makes it cheap: once thresh is known the selected set is analytic.
    { j : key(j) > thresh } has exactly topk - rem members;
    { j : key(j) == thresh } contributes the lowest-index rem of them.
  So one block computes the whole list in two passes over the row.
  New device helper in nc_kernels.cu next to the selectors, about 45 lines plus a 20-line block exclusive scan
  (the tree has warp_reduce_sum at :183 but no block scan, so the scan is new code, not duplicated code):
    template <typename KeyFn> __device__ void d_dsa_place_ordered(const KeyFn& key, int n, uint32_t thresh,
        uint32_t rem, int32_t* dst, int topk, uint32_t* s_scan)
      1  contiguous partition, not strided: lo = tid * n / blockDim, hi = (tid + 1) * n / blockDim, so each thread
         owns one ascending range and "lowest index wins" is one local counter plus a base.
      2  pass A over [lo,hi): a_i = count(key > thresh), b_i = count(key == thresh).
      3  block exclusive scan of a_i -> base_a_i, total_gt; of b_i -> base_b_i, total_eq.
      4  sel_i = a_i + clamp((int)rem - (int)base_b_i, 0, (int)b_i); block exclusive scan -> base_sel_i.
      5  pass B over [lo,hi) with local_tie = base_b_i, ascending j: if key > thresh write dst[base_sel_i++] = j;
         else if key == thresh and local_tie < rem write dst[base_sel_i++] = j; increment local_tie on equality.
      Result: dst is ascending in j, holds exactly topk entries, and the tie rule is index-lowest-wins, the same
      rule the argmax already uses (nc_kernels.cu:4871, :4883, :4898: ov == bv and oi < bi).
      The count identity that makes this legal against the existing selectors, written out so a reviewer can check it
      rather than trust it: both selectors leave rem as the residual budget inside the chosen bin, so
        |{ j : key(j) > thresh }| = topk - rem          (DERIVED from the radix invariant)
      In k_dsa_radix_topk that is s_rem after the four passes (:2920-2931). In the 11-bit chain it is out_base +
      rem0 - s_rem where out_base = g_meta[2] counts the strictly higher bins that k_dsa_emit11 already wrote
      (:3008, :3021) and rem0 = g_meta[1] (:3007); because thresh = bound_bin<<21 | (21 prefix bits), every key with
      bin > bound_bin is > thresh and every key with bin < bound_bin is < thresh, so the two groups partition
      exactly, and the union is again topk - rem. So "all keys > thresh, then the lowest-index rem of the ties" is
      the same multiset both selectors produce today, only ordered, which is why form (ii) of E2 is a re-ordering
      and not a re-selection. That identity is what the set-equality assertion of S1 tests.
  Edits, exact:
    E1  nc_kernels.cu:2933-2947, inside k_dsa_radix_topk: replace both emit loops with one d_dsa_place_ordered call
        over [0, kv_len) with thresh = s_prefix, rem = s_rem. s_write_cnt (declared :2902, initialised :2904) and its
        atomics go; the hist[] and s_prefix / s_rem machinery and all four histogram passes stay untouched. The
        kv_len <= topk early
        path (:2893-2895) already writes 0..kv_len-1 and returns; leave it, it is ordered.
    E2  nc_kernels.cu:3030-3098, k_dsa_finish11: add an int kv_len argument to the KERNEL and replace both emit
        loops (:3084-3097) with the same helper over [0, kv_len). CORRECTION to an earlier draft of this plan, which
        said "g_cand feeds nothing": that is false and would have broken the decode path. g_cand is load-bearing
        before the emit loops: n_cand = g_meta[3] (:3037) is the loop bound of all three local radix passes
        (:3061-3062) and of the early return (:3038), and g_cand[i] is the key source those passes read. So the
        ordered mode must NOT touch k_dsa_emit11's candidate writes or its g_meta[3] ticket (:3021-3025), and
        k_dsa_finish11 must still run its three passes over g_cand. What the ordered mode replaces is only the two
        ticket loops that write topk_out and bump s_wcnt (:3083-3097). In the ordered mode s_wcnt (:3043) and
        out_base (:3036) are then read by nobody, so they go unused. g_meta[2] keeps being advanced by k_dsa_emit11
        (:3008, :3021) and g_meta[3] by the candidate ticket (:3024) unchanged, because n_cand = g_meta[3] is still
        the bound of the three local radix passes and of the early return: leave the emit kernel exactly as it is.
        Two conforming forms, and the second is the one to take:
          (i) keep the passes on g_cand and place the leftover candidates in ascending index order: the passes
              already know the surviving set, and the placement is a scan over g_cand's entries sorted by j, which
              needs a sort of at most n_cand entries, i.e. it reintroduces the sort this plan exists to avoid;
          (ii) scan the FULL row [0, kv_len) in the placement pass instead, as k_dsa_radix_topk does: the row holds
              every key that g_cand points at, so the same thresh and the same rem0 select the same set, and the
              placement is ascending by construction with no sort. Cost: two extra passes over kv_len floats
              (65 KB at kv 16389) inside a 200-300 ms decode step, with the three existing passes on g_cand left
              untouched. Take (ii).
        Two mechanics that form (ii) must also settle, and both are easy to miss:
          (a) the placement OVERWRITES all of topk_out. k_dsa_emit11 has already written the keys with bin > bound_bin
              into topk_out[0 .. out_base) (:3022) in ticket order. The ordered placement writes dst[0 .. topk) from
              index 0 over the whole row, so those tickets are superseded, not merged with. Leave k_dsa_emit11's write
              in place (it costs nothing, and removing it would change the unordered path); the ordered pass owns the
              array afterwards. That is also why the placement's base starts at 0 and not at out_base.
          (b) the early return at :3038 must not swallow the ordered mode. It returns when rem0 == 0 or n_cand == 0,
              which in unordered mode is harmless because topk_out is already complete; in ordered mode it would
              leave the list in ticket order, i.e. still nondeterministic. So the ordered branch must run its
              placement whenever topk_out has been written at all, including when rem0 == 0, and the guard becomes:
              return early only in the UNORDERED mode.
        Correctness of (ii) rests on the count identity written in 2.3: the row scan with thresh and rem0 selects the
        same multiset the emit11-plus-local-passes path selects. A test that runs both and compares sorted sets is the
        gate (B3).
    E3  nc_kernels.cu:3133, pass max_kv as the new argument to the KERNEL k_dsa_finish11 (:3030). The host function
        nc_dsa_indexer_topk keeps the signature it has today (nc_kernels.cuh:254-259: q_idx, w_idx, idx_k_cache,
        score_scratch, topk_out, pos_start, T, idx_heads, idx_dim, topk, stream, topk_scratch, use_tc, scores_only):
        it already computes max_kv = pos_start + T at :3105 and hands it to the other three kernels, so the launch
        site :3133 just forwards the value it has. No header change, therefore no caller change: the existing
        nc_unit_test.cpp:235, :1016, :1915-1916, :1934-1937 call sites all keep working unchanged.
    E4  Gate every changed line on a uniform kernel argument bool ordered, fed from one env read
        (STRATA_NC_DSA_ORDERED_TOPK, default 0) via a static bool in nc_dsa_indexer_topk. A uniform branch on a
        kernel parameter keeps the default path BEHAVIOUR-identical: the compiler is free to emit different
        instructions around the new branch, so the claim is identical results and identical ordering, not an
        identical binary. The env-off leg of B4 is what proves it.
  Deliberately NOT done: a separate normalisation or sort kernel. Count-and-place beats a bitonic sort of 2048
  elements (66 compare-exchange stages) and it fixes D-b as well, which a sort cannot.
2.4 Cost
  Passes over one score row today: four histogram passes (:2909-2921) plus two emit passes = six reads of kv_len
  floats. After: four histogram plus one count plus one place = six. Score traffic is unchanged; the additions are
  one block scan chain (three scans of 256 values, about nine __syncthreads) per row and one extra barrier.
  Scale: per DSA layer per 32-row tile at kv 16389 one pass is 32 x 16389 x 4 B = 2.1 MB; eight DSA layers
  (num_dsa_layers, nc_config.hpp:107) and 256 tiles per 8k chunk. EST under 0.1 percent of chunk wall, no VRAM.
  Decode: two passes over kv_len per layer, about 1 MB per token over eight layers, EST under 0.02 percent of a
  decode step. Re-measure, do not publish the EST.
2.5 Does it change arithmetic (rule 72 sign-off analysis)
  Yes, in two distinct classes, and the sign-off must name both:
    (a) re-association, class "minor or nil quality impact": the online softmax sums up to 2048 p*v terms in
        ascending position order instead of ticket order. The definition is unchanged. This also makes the sparse
        path agree with the dense branch's natural i = i0..i1 order (nc_kernels.cu:3227-3269 with sp_row == nullptr),
        which is why position-ascending is the right canonical order and score-descending is not.
    (b) set selection at an exact tie, class "input change, low probability": when two indexer scores are bit-equal at
        the threshold, the lowest index now wins. Both candidates score equal by construction, so this picks one of
        two equally preferred keys. It is a rule, not a quality change, and it is the rule the argmax uses.
  Replacement gate under rule 72: PPL/KLD of the arm against the same binary with the env off, using the N0-based
  bars of journal/nemochonk_quality_gate_design_20261229.md section 4 (dPPL <= max(0.50 percent, 3 x N0_dppl),
  KLD mean/p99, top-1 agreement) plus the P0 final_norm.bin precheck. No sha against the control binary is valid
  for this arm: the arm changes the association by design.
2.6 The measurement that proves it, and that does not exist yet
  The temp0 document's own gap is "no dump of d_idx_topk between the two runs exists" (its section 7). Add, env
  STRATA_NC_DUMP_DSA_IDX (default off): a device FNV-1a over the whole d_idx_topk buffer (Tmax * dsa_topk int32,
  allocated nc_engine.cu:5677) with per-block partials and a small combine, printed once per request on the
  [nc-http] line next to hit= (engine/src/nemochonk/nc_http_server.hpp:1372-1375). Cost one read of the whole buffer
  once per request: 8192 x 2048 x 4 = 67.1 MB at the gate's chunk 8192 (DERIVED), about 0.1 ms, so hash it per REQUEST
  and not per chunk. This turns
  M2 from STATIC to MEASURED and it is F1's before/after datum: same build, two identical requests, hash equal
  (fixed) or not (not fixed).
============================================================================
3. F2 - PROMOTION DETERMINISM
============================================================================
3.1 Two real timing dependencies and one non-dependency, each stated for what it is
  P-a commit on a timing poll: commit_moe_promotions (nc_engine.cu:2912-2925) applies a finished batch only when
    cudaEventQuery(m.promo_ev) returns cudaSuccess (:2914). Which layer boundary sees a finished copy therefore
    depends on how fast the compute stream ran that layer. It is called from queue_moe_router at :2941.
  P-b ring gate on a timing poll: launch_moe_promotions (nc_engine.cu:4042-4104) skips the launch when the ring
    slot's copy has not completed: the event query at :4055 breaks the loop. So HOW MANY promotions are launched per
    visit depends on copy-stream progress.
  P-c candidate order among equal hit counts: the hot list is built and sorted on hit counts alone, std::partial_sort
    at :3260-3262 and std::sort at :3264-3265, comparator a.first > b.first. Both are order-unstable among equal
    counts, so which of two equally hot experts is promoted first can differ run to run. The packet path's
    one-candidate form (:3167-3171) walks the token's top-k, which is router-derived and stable.
  Already deterministic, leave alone: candidate admission by expert_hits >= thresh (:3167-3170, :3251-3257), the hit
  decay on T <= 6 every 128 heat rows (:3076-3082), the empty-slot-first victim scan (:4058-4074), and safe_ts_cap
  from pre_chunk_lru (:4048-4049, set at :3044).
3.2 Exact edits, behind STRATA_NC_PROMOTE_DETERMINISTIC (default 0)
  E5  Signature: commit_moe_promotions(MoeLayerWeights&) becomes
      bool commit_moe_promotions(GpuCtx& g, MoeLayerWeights&, std::string& err) so that E6's assertion can propagate.
      Update the one call site at :2941, which has g and err in scope, to check the return.
  E6  In the deterministic branch replace the query with a stream-ordered dependency and commit unconditionally.
      A null event must NOT be tolerated: with promo_in_flight true and no event, there is nothing to wait on, so
      committing would publish a slot whose copy may not have landed, and skipping would silently never commit. Both
      are wrong, so the deterministic branch treats it as a programming error and fails loudly:
        if (m.promo_in_flight) {
            if (det) {
                if (!m.promo_ev) { err = "promotion in flight with no event"; return false; }
                cudaStreamWaitEvent(g.stream, m.promo_ev, 0);
            }
            else if (!m.promo_ev || cudaEventQuery(m.promo_ev) != cudaSuccess) return false;
            ... existing apply loop :2915-2921 unchanged ...
        }
      The event is created unconditionally whenever promotion is armed and not pinned out
      (nc_engine.cu:6543-6545 gated on promote_thresh > 0 && !pinned_mxfp4_no_host), and launch_moe_promotions
      already refuses to launch without it (:4045), so promo_in_flight can never be true with a null event; the
      assertion is there so that a future edit cannot make it possible. Returning an error rather than void forces
      the single call site at :2941 to propagate it.
      Determinism gained: a batch becomes visible exactly at the next router of that layer, never earlier and never
      later. No hazard is introduced: every kernel that reads the slot is enqueued on g.stream after the wait.
  E7  In launch_moe_promotions, the deterministic form of the ring gate at :4055. The ring buffer is written by the
      HOST before the H2D (read_expert_blob at :4079-4088, then cudaMemcpyAsync :4086-4088), so the correct primitive
      is a host-side event synchronise, not a stream wait. Same null-event rule as E6: a null event is an error, not
      a reason to proceed, because proceeding would overwrite a ring slot whose H2D may still be reading it:
        if (g.h_promo_ring[ri] == nullptr) break;
        if (!g.promo_ring_ev[ri]) { err = "promotion ring slot has no event"; return false; }
        if (det) cudaEventSynchronize(g.promo_ring_ev[ri]);
        else if (cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) break;
      Both events are created together at :6048-6052 (cudaEventRecord on g.copy_stream) whenever promotion is armed,
      so the null case is unreachable today; the check exists to keep it that way.
      Determinism gained: max_b candidates are launched every visit (bounded by candidate count and by a candidate
      that still lacks a slot), instead of as many as the copy stream happened to have finished.
  E8  Total-order comparator in the same branch, at :3260-3266:
        [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; }
      With a strict total order both partial_sort and sort produce one unique answer.
  E9  No change to promotion policy, LRU clock, batch size (MAX_PROMO_BATCH 6, :451) or ring depth (PROMO_RING 8,
      :568). Nothing about WHICH expert is promoted changes; only WHEN and HOW MANY per visit.
3.3 The promote-off arm, and two caveats that are easy to misread
  --promote 0 (nc_main.cpp:971, help text :155) is a boot argument, no code. It forces
  skip_host_for_vram = ... || promote_thresh <= 0 (nc_engine.cu:1853-1854 safetensors loader, :2537-2538 GGUF loader),
  so VRAM-placed MXFP4 experts are pinned with no host copy, and the candidate, hot-list and decay blocks are all
  skipped (:3167, :3246, :3077 each require promote_thresh > 0).
  Caveat 0, promote 0 only takes effect when the elastic VMM cache is off. Both loaders gate the whole expression on
    g.elastic_exp_vmm.chunks() == 0 (:1853, :2537), so with an elastic expert cache armed, promotion_thresh <= 0 does
    NOT pin anything and the arm is not the frozen-map arm it claims to be. MEASURED: the W2 boots print no elastic
    line and peer=-1, and the gate legs are to assert both conditions, not assume them.
  Caveat 1, host-only experts keep their arena slices. The SIZE_MAX exemption is applied only to in_vram and in_peer
    experts (:1881-1883), so the CPU pool tier still runs. The tier split is FROZEN, not removed. That is what a bit
    gate needs, and it must be said this way or the arm will be misread as "CPU path off". It also means the promote-0
    arm computes a different expert set than the served default, so it certifies the compute graph and not the
    default configuration: both tiers are needed (tier A promote 0 with sha, tier B defaults with a divergence
    count), which is what the temp0 F4 and the Oracle 4.1 already recommend.
  Caveat 2, load-time residency is not pinned by promote 0. slots_per_layer comes from cudaMemGetInfo free bytes
    divided by the summed expert blob (nc_engine.cu:6485-6492), and free VRAM varies by a few MiB between boots, so a
    division boundary can flip a whole slot. It did not on the two recorded boots (both print vram_experts=4312/14336,
    MEASURED b1x_control_determinism_vram_experts.txt and b2_s0_engine.log), so the gate must ASSERT it per leg rather
    than assume it: read the "[nc-http] model=... vram_experts=N/T" boot line and require equality before comparing
    shas. --vram-experts-gb is not the fix: it is one cap applied to every GPU (nc_main.cpp:931, used per card at
    :6477-6480) and the two cards hold the same 4312 slots at different GiB (7.15 on card 0, 6.28 on card 1,
    b2_s0_engine.log), so a single value cannot reproduce both.
3.4 Does it change arithmetic
  With promotion off, nothing at all. With promotion on, it changes nothing about the arithmetic of a given expert,
  but it changes WHICH TIER computes an expert, and the tier is the largest-magnitude mechanism in section 1 (M1).
  So this is not a rounding change and not a quality change: it removes a random variable that today is drawn once
  per copy completion. Sign-off framing: no operand narrows and no formula changes; the arm must show, under the
  defaults, that PPL/KLD stays inside 3 x N0 of the control and that the path really ran, i.e. stats.lru_promotions
  (NcStats:117) is greater than zero.
3.5 Cost and risk
  E6 adds a stream wait per MoE layer where a batch is in flight. The copy is 3.19 MiB per expert (MEASURED 20.16 GiB
  over 6475 streamed experts, b2_s0_engine.log, 20.16 x 1024 / 6475 = 3.188 MiB, DERIVED) on g.copy_stream, and
  promo_ms measured 122-568 ms per request (b2_s0_engine.log [nc-stream] lines). Expect no measurable stall: the
  compute between two visits of the same layer is milliseconds and one copy is about 1 ms. The risk is the opposite corner, a loaded host disk, where the new wait
  converts a skipped promotion into a stalled layer.
  E7 adds a host blocking wait where a slot is being reused. During prefill the query usually returns not-ready today,
  so this arm will promote MORE than the control; the promo_ms counter is the one to watch. Gate: promo_ms inside the
  control's own spread and lru_promotions > 0.

============================================================================
4. F3 - THE ATOMICADD INTO latent_accum
============================================================================
4.1 Which sites are live here
  | site | kernel | live on this box |
  | nc_kernels.cu:3983 | k_mxfp4_w2_accum_batched (:3954-3987) | YES, T == 1 decode (the packet path exists only when use_grouped_gpu is false, nc_engine.cu:3056-3058) |
  | nc_kernels.cu:4181 | k_mxfp4_w2_accum_grouped (:4100-4186) | YES, prefill and every cold-staged launch |
  | nc_kernels.cu:4575-4584, :4667 | k_mxfp4_w2_tc_grouped | no, use_tc forced false on HIP (:4686-4688) |
  | nc_kquant_kernels.cu:1182, :1369 | kquant MoE | no, KQ_exp=0 (MEASURED b2_s0_engine.log:4) |
  Dispatch: nc_mxfp4_experts_gpu_grouped (:4678-4710) picks the non-TC pair on this box, and that one function serves
  resident groups (nc_engine.cu:3891-3896), the super-chunk batches (:3628-3629), cold staged experts (:3984-3986)
  and peer groups (:3537-3540), so one edit covers all four callers.
4.2 Why the decode site must be included
  The gate's 512 generated tokens come from T == 1 dispatches, which take the batched kernel and the atomic at :3983,
  so a table built only for prefill would leave the generated stream order-dependent. That is the Oracle document's
  point; section 1.2 adds the other half: the prefill path still reaches token 0 through the f32 SSM state, which is
  why the table must be chunk-sized and not decode-sized.
4.3 Option B, exact edits
  E10 k_mxfp4_w2_accum_grouped: add a nullable float* __restrict__ partials. Replace :4175-4183 with one
      unconditional store when partials is non-null:
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if (partials) partials[(int64_t)(grp.tok_offset + m) * latent_dim + row] = s * group_weights[grp.tok_offset + m];
            else atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);   // default path, unchanged
        }
      The store address is the BATCH-LOCAL task row (tok_offset + m), not the token id, exactly as the Oracle document
      specifies: two experts of one token land on different task rows, so there is no collision, no atomic, and no
      prefill of the buffer.
  E11 k_mxfp4_w2_accum_batched: the same shape at :3983, store to partials[task_i * latent_dim + row].
  E12 New kernel k_moe_gather_partials(const float* partials, const int32_t* task_of_pair, int T, int K, int L,
      float* out): out[t][r] = sum over k ascending of partials[task_of_pair[t*K+k]*L + r], skipping -1. One thread per
      (t, r), ten loads and ten adds. Placement: after the cold-stage loop, before the peer add (nc_engine.cu:3993)
      and the CPU add (:4012-4031), so the routed order becomes GPU ascending k, then peer, then CPU: a defined order.
  E13 Host-side task table. The buckets are std::vector<std::vector<std::pair<int,float>>> holding (row, weight)
      (nc_engine.cu:1472-1474); carry k as well, i.e. {row, k, wt}, filled in the two bucket loops (:3085-3145 packet,
      :3210-3243 grouped) and consumed by the group emission (:3311-3353). While emitting task rows, write
      task_of_pair[row*K + k] = tok_off + j. Size T*K int32 = 320 KB at chunk 8192, uploaded per layer with the tables
      that already go up at :3421-3427 into buffers allocated at :5699-5700.
      MANDATORY: task_of_pair must be FILLED WITH -1 for every (t, k) that no GPU task row serves, on EVERY layer and
      EVERY launch, before the emission writes into it. Not every routed pair becomes a GPU task row: pairs land in
      cpu_buckets and peer_buckets (:3235, :3238) as well as gpu_buckets (:3232), a pair whose expert already has a
      slot in a previous layer's promotion can be skipped, and the gather must skip exactly those with -1
      (E12 skips -1 explicitly). If the table is only partially rewritten, a stale row from the PREVIOUS layer or the
      previous token is summed into this token's latent row, which is a silent wrong result and not a rounding
      question at all. So: one host-side std::fill(task_of_pair.begin(), task_of_pair.end(), -1) per layer before
      the bucket loops, cost 320 KB of memset per layer (nothing against a 5 MB layer), or a device memset of the
      same buffer on g.stream if the fill is moved to the GPU. The H2D of the table (:3421-3427) must happen AFTER
      the fill and after the emission, i.e. at the same point the existing task tables are uploaded.
      Verification: a unit block that runs a layer where at least one pair is CPU-only and asserts that the gathered
      result equals the old atomic result, which it cannot do if a stale row is summed.
  E14 Allocation: one buffer per card, reused by every layer and every launch on the stream,
      d_moe_partials = dev_alloc<float>((size_t)Tmax * K * L) beside d_latent_accum (:5688), sized from the SAME
      resolved Tmax the rest of the per-card block uses, i.e. int Tmax = opts.max_chunk at :5451, resolved once at
      :5501 and then held in sT at :5630. The size is NOT a constant and must not be written as one:
        Tmax 4096 (auto ceiling, dflash2_auto_max_chunk_estimate returns at most 4096:
             engine/include/strata/nemochonk/nc_dflash2_weights.hpp:241-247)  4096 x 10 x 768 x 4 = 125.8 MB = 120 MiB
        Tmax 8192 (the W2 gate's --chunk 8192, w2_env.sh:5)                     8192 x 10 x 768 x 4 = 251.7 MB = 240 MiB
        Tmax 16384 (only if an operator passes --chunk 16384)                   16384 x 10 x 768 x 4 = 503.3 MB = 480 MiB
      The gate runs --chunk 8192, so the arm costs 240 MiB per card, 26 percent of the measured 932/967 MiB headroom;
      the 480 MiB figure is what a 16k-chunk operator would pay and would not fit at all. Therefore the env must
      refuse to enable on a Tmax whose table does not fit the post-load headroom, with a clear message, instead of
      failing the later allocation. One correction to section 2.6 of an earlier draft, which quoted 134 MB: that is
      the Tmax 16384 figure and it belongs to no arm in this plan.
      It must be reserved BEFORE the expert pool is sized, or the allocation fails late; the pattern and the
      refusal message shape exist for the super-chunk carrier (nc_engine.cu:5771-5790), which is also sized from
      the resolved chunk for the same reason.
  E15 Three-valued env STRATA_NC_MOE_PARTIALS = 0 | 1 | reserve, where reserve allocates the 240 MiB and leaves the
      atomics in place. This is not a convenience: 240 MiB / 3.188 MiB is about 75 expert slots per card, so enabling
      the table changes residency by itself, which is M1, the largest mechanism. Without a reserve arm the F3
      comparison would confound the reduction order with the residency map.
  E16 The super-chunk path is out of scope for the first landing: its batches rebase tok_offset to 0 per launch
      (nc_engine.cu:3594-3607), so one token's K partials can straddle two batches and the gather would need a
      per-batch (tok_base, task_base) list. Refuse the combination with --superchunk at load, in the refusal block at
      :5511-5570, and keep the atomics there. The gate runs S=0, so nothing is lost and the first landing stays
      reviewable.
4.4 Memory, traffic, cost, and the alternatives
  Memory: 240.0 MiB per card, one buffer, 26 percent of the MEASURED post-load headroom of 932/967 MiB
    (b1x_control_determinism_boot_console.txt:2), competing with the 288 MiB super-chunk carrier (W2 plan 2.1) and the
    300 MiB VRAM-packing reserve. With peer enabled it costs a second 240 MiB on the peer card; allocate only when
    peer.active() (peer is 0 on every W2 leg).
  Traffic: 240 MiB written plus 240 MiB read per MoE layer per chunk, 28 MoE layers (nc_config.hpp:108, MEASURED
    "28 MoE") = 14.09 GB decimal (13.1 GiB) of VRAM traffic per 8k chunk (DERIVED: 251,658,240 x 2 x 28 = 1.409e10 B),
    and L2 reuse is nil on a 4 MiB L2. At the card's roughly 1 TB/s
    that is about 13 ms against a MEASURED chunk wall of 141-157 s (b2_s0_engine.log), i.e. 0.01 percent. One
    correction to the Oracle document: its +0.02 percent is the right magnitude in TIME, but this is VRAM traffic and
    not the disk stream, so read_bytes will NOT move; judge the arm on wall time and on the MoE stage, never on
    read_bytes. The real cost is L2 pressure: 240 MiB per layer streaming past expert weights evicts them, and that is
    the number to measure, not model.
  Rejected alternatives, priced so nobody rediscovers them: per-launch slots 6.0 GB per card (the Oracle document's own
    section 3.4 arithmetic); K sequential passes over the expert list (deterministic, no memory, far more launches);
    int64 fixed-point atomics, which ARE order-free and cost only 2x the accumulator (25 MB) but need a shared
    per-token exponent, i.e. a max-|partial| pass, and truncate every partial, a larger quality question than any
    re-association here; recorded, not recommended.
4.5 Does it change arithmetic
  Yes: the K = 10 routed contributions to one latent row are summed in ascending k (expert slot) order instead of an
  arbitrary interleaving. Class: re-association, minor or nil under rule 72, with the attenuation of section 1.1, so
  the replacement gate is the N0-based PPL/KLD bar and not a sha. One property is gained that the Oracle document asks
  for: with the table, the peer add and the CPU add follow a complete GPU reduction, so its A-B-A' versus A-A' hazard
  disappears by construction rather than by peer being inactive.
============================================================================
5. F4 - THE ATOMICS PIN, AND THE SECOND rocBLAS HANDLE
============================================================================
5.1 Why a one-liner does not compile here
  include/strata/hip_compat/cublas_v2.h branches on hipblasVersionMajor at :5.
    0.x branch (:5-41): cublasHandle_t is rocblas_handle (:21), cublasCreate is rocblas_create_handle (:19), and the
      file already carries one hand-written shim of exactly this shape, cublasSetMathMode at :26-31. The rocBLAS
      atomics API lives in rocblas/internal/rocblas-auxiliary.h:77-90 with its enum in rocblas/internal/
      rocblas-types.h:241, reachable through the rocblas/rocblas.h include at :8.
    2.x branch (:42-63): the macro block at :58-62 (handle :58, SetMathMode :59, workspace :61, status :62).
  The live branch here is 2.x: MEASURED /opt/rocm-6.1.0/include/hipblas/hipblas-version.h:30 "hipblasVersionMajor 2",
    and hipBLAS 2.1 does export the call, /opt/rocm-6.1.0/include/hipblas/hipblas.h:846-848 hipblasSetAtomicsMode with
    the enum at :586-590 (HIPBLAS_ATOMICS_NOT_ALLOWED = 0, HIPBLAS_ATOMICS_ALLOWED = 1). The symbol is in the loaded
    library: nm -D /opt/rocm-6.1.0/lib/libhipblas.so.2 shows T hipblasSetAtomicsMode.
  Backend default is ALLOWED and the header states the consequence: rocblas-auxiliary.h:77-83, "By using atomic
    operations, results are not guaranteed to be identical between multiple runs ... By default, this is set to
    rocblas_atomics_allowed".
  The tree never sets it anywhere: on the engine path there is one cublasCreate at nc_engine.cu:5305 and only
    cublasSetMathMode at :5306, and no AtomicsMode / rocblas_set_atomics_mode hit exists anywhere under engine/,
    src/, include/, metal/ or sycl/ (MEASURED grep, zero hits, both journals agree on this).
5.2 Exact edits
  E17 cublas_v2.h, 0.x branch, immediately after the SetMathMode stub which ends at :31:
        #define CUBLAS_ATOMICS_NOT_ALLOWED 0
        inline rocblas_status cublasSetAtomicsMode(rocblas_handle h, int mode) {
            if (!h) return rocblas_status_invalid_handle;
            return mode == CUBLAS_ATOMICS_NOT_ALLOWED
                ? rocblas_set_atomics_mode(h, rocblas_atomics_not_allowed)
                : rocblas_status_invalid_value;
        }
      The same refusal shape as the math-mode stub three lines above it.
  E18 cublas_v2.h, 2.x branch, in the macro block at :58-62:
        #define cublasSetAtomicsMode hipblasSetAtomicsMode
        #define CUBLAS_ATOMICS_NOT_ALLOWED HIPBLAS_ATOMICS_NOT_ALLOWED
  E19 nc_engine.cu, one line after :5306, inside the per-GPU loop opened at :5291:
        if (nc_atomics_pin_enabled()) cublasSetAtomicsMode(g.cublas, CUBLAS_ATOMICS_NOT_ALLOWED);
      with a tiny static helper reading STRATA_NC_ATOMICS_PIN (default 0) beside the other env reads (:59, :2848,
      :5116, :5214, :6054). One handle per card is all there is on the engine's own prefill path: the only cublasCreate in the loaded
      engine is :5305. The other handle creations in the tree are off this path and must be named so the claim is
      exact: the off-path handle creations are
        nc_mmproj.hpp:303, the Pixtral vision projector;
        engine/src/prefill/gemm.cu:1134 and :1251, plus the tuning-only :1882 and :1906, which belong to the
          separate strata_prefill library (engine/cmake/strata_gpu_engine.cmake:541) and are not linked into
          nemochonk_core (engine/src/nemochonk/CMakeLists.txt:100-127 lists its own sources and does not include
          src/prefill);
        engine/src/nemochonk/ncx/ncx_pptest.inc:16, ncx/ncx_main.cu:1578 and ncx/ncx_vision.cu:258, which are the
          ncx binaries (CMakeLists.txt:268, :297, :339);
        the nc_unit_test.cpp sites (:293, :653, :1982, :2655, :2724), which are the test binary.
      PeerCtx (:833-880) holds no cublas handle at all, because peer experts run our own kernels.
  E20 nc_rocblas_tuning.hpp, the second handle created at :307 for the solution table: pin it on the next line behind
      the same env, rocblas_set_atomics_mode(shared.handle, rocblas_atomics_not_allowed). The whole file is inside
      #if defined(STRATA_USE_HIP) (:58 ... :430) and its tuned call is rocblas_gemm_ex with
      rocblas_gemm_algo_solution_index (:396-399), deliberately bypassing the shim, so without this the table arm
      re-introduces the variable. Tuned rows name a solution and are unaffected; the untuned rows fall through to
      cublasGemmEx and are covered by E19.
  E21 Leave the off-path handles of the list above alone and say so in the commit message: not on the served prefill
      path, not linked into this binary, or a separate executable. If a later arm pins the vision projector too, it
      is the same two-line call.
5.3 Warning and build notes
  rocblas_set_atomics_mode carries ROCBLAS_DEPRECATED_MSG in this ROCm (rocblas-auxiliary.h:86-89). The standalone HIP
  build passes -w for HIP language files (engine/src/nemochonk/CMakeLists.txt:171) and nc_engine.cu compiles as HIP
  here (engine/src/nemochonk/hip/CMakeLists.txt:38 lists it), so the deprecation cannot break the build. The CUDA tree
  is untouched: the shim is HIP-only and nothing calls it there (CUDA has the real CUBLAS_ATOMICS_NOT_ALLOWED,
  /usr/local/cuda/include/cublas_api.h:118). Do not add -Wno-deprecated-declarations; state the reason instead.
5.4 What the pin does NOT cover
  Not our own atomics: the MoE accumulator (section 4) and the DSA selectors (section 2) are our kernels and a BLAS
  mode cannot touch them, so a green arm after F4 alone must never be reported as "the atomics were the cause".
  No quality change: removing split-K re-associates dense GEMM reductions, class nil.
  Cost: the -0.02 percent prefill figure is a transfer from another model on the same backend
  (journal/nemochonk_qwen38_history_mining_20261229.md item 53), not this model's number. Re-measure on this box.

============================================================================
6. THE FIFTH FIX - CPU POOL STATIC TILE ASSIGNMENT
============================================================================
  Today three phases take work with an atomic ticket, so which thread computes which tile is set by wake order:
    nc_cpu_mxfp4.cpp:783 phase 0 w1 tiles (TILE 64 over I), :880 phase 2 activation quantize, :911 phase 1 w2 tiles
    (TILE 32 over H). Per-thread partials go to tls_out_[tid] (:902-903) and are joined in fixed tid order (serial
    :1094-1102, parallel :886-897), so the ORDER is deterministic and the ADDENDS are not.
  E22 Replace each "int w = next_work_.fetch_add(1, memory_order_relaxed); if (w >= total) break;" loop with
      "for (int w = tid; w < total_work; w += num_threads_)". Three sites, three lines each. No new state. The
      existing next_work_.store(0) at :1065 stays for the phases that keep the ticket.
  Determinism: for a fixed thread count the whole pool is then bit-reproducible at no cost. The tiles are uniform,
  and the stride keeps each thread's group index monotone, so the S_K activation reuse cache (:905-912) still works.
  Caveat: deterministic per THREAD COUNT only. The gate pins --cpu-threads 7, the MEASURED value on every W2 leg
  ("CPU=7 thr", b2_s0_engine.log:3), or the join order changes and the fix buys nothing.
  Env: STRATA_NC_CPU_STATIC_TILES (default 0). Arithmetic class: re-association, nil.
  It also feeds M1: the CPU path is one of the four residency paths, so this narrows one tier's noise without removing
  the tier difference.

============================================================================
7. STEP ORDER, AND WHY THAT ORDER
============================================================================
  S0  MEASURE, NO CODE (rule 55, rule 31 measured before read). Two boots, five pairs: exactly the temp0 document's
      arms 1-5, which are the Oracle document's L1/L2 in a different order.
        G0  control 558f2c9b, defaults (promote 3)      expect FAIL, confirms the harness reproduces the bug
        G1  control, --promote 0                        frozen map: is the pipeline reproducible at all
        G2  control, --promote 0 --cpu-threads 1        removes the pool's dynamic assignment AND the pool's noise
        G3  control, --promote 0, ~1900-token prompt    below dsa_topk, so the DENSE branch runs (:2746)
        G4  control, --promote 0 --dump-taps DIR        embed.bin sha must match; final_norm.bin is the f32
                                                        comparator; refused under --superchunk (:5544-5548)
      Assertions that hold the arms together, checked per leg BEFORE any sha is compared: the boot line prints
      vram_experts=4312/14336 on both cards, peer=-1, and no elastic expert cache armed (3.3 Caveat 0). If the elastic
      cache is on, --promote 0 pins nothing and G1 is not a frozen-map arm at all.
      Decision table, written before it is run (rule 59): G1 IDENTICAL -> the map was the whole confound and the gate
      is usable with --promote 0 today; G1 DIFFERENT but its hit= and read_bytes match its own repeats -> an
      arithmetic or list-order cause remains and G3 decides which (dense reproduces, sparse does not => F1);
      G1 DIFFERENT and hit= still drifts -> the freeze did not take, stop and find out why before any arm.
      Note on G3: a ~1900-token prompt is below dsa_topk = 2048, so pos_start + T never exceeds it and the DENSE
      branch runs (:2746). It therefore cannot exercise the E2 tail case (2.1) and does not isolate k_dsa_finish11.
  S1  F1 plus the index hash of 2.6. Cheapest edit with the largest mechanism (M2). Gate: the DSA unit blocks
      (nc_unit_test.cpp:235, :1016, :1915-1935) plus three new assertions, all three mandatory because E2 changed the
      k_dsa_finish11 design late: (i) the emitted list is strictly ascending; (ii) a tie at the threshold picks the
      lowest index; (iii) the row-scan selection of E2 form (ii) picks the SAME SET as the old k_dsa_emit11-plus-local-
      passes path on the same scores, compared as sorted sets. Without (iii) the ordered decode mode is unverified
      against the code it replaces. G5 = F1 only, --promote 0.
  S2  F4. Four tiny edits, 0 MB, and it removes a whole candidate class (M5) from every later arm. G6.
  S3  CPU static tiles. Three lines. G7.
  S4  F2. Removes M1's randomness, which is what the served default needs. G8 = F1+F4+tiles+F2 with defaults.
  S5  F3, last: largest edit, 240 MiB per card, smallest expected effect (M4). G9 with defaults, plus its reserve arm.
      G10 is a second boot of the same binary, for the cross-boot claim only.
  Why this order rather than the Oracle document's (pin and reduction first): neither the pin nor the reduction can
  repair a divergence measured in the tier map, and both can only reduce the last bit, while F1 is the only fix that
  can restore the INPUT. F1 is also cheaper than F3 by an order of magnitude in code and by 240 MiB per card in
  memory, so rule 62 (no redundant work) and rule 31 (measured first) both point at it. The Oracle document's own
  section 3.8 already says the two documents agree on what to do; this order follows from section 1's magnitudes.

============================================================================
8. WHICH FIX ALONE LIKELY RESTORES REPRODUCIBILITY
============================================================================
| scenario after section 7's S0 | most likely single restorer | why | confidence |
|---|---|---|---|
| G1 (promote 0) reproduces               | none needed; F1-F4 become quality insurance, and the gate is usable today with --promote 0 | residency was the whole confound: MEASURED 3.6 points of hit rate and 13.2 GB of device read on byte-identical requests | high |
| G1 fails, G3 (dense) reproduces         | F1 | the only difference between G1 and G3 is which attention branch runs, and the sparse branch's selector is the only nondeterministic thing in it | high |
| G1 fails, G3 also fails                 | F1 then F3 | with the map frozen and the dense branch still failing, both the ordering and the accumulator are live; F1's tie-set change is still the larger of the two | medium |
| defaults (promote 3) reproduce          | F1 + F2 | M1 must be removed and M2 must be fixed; neither alone is sufficient | medium |
  Nothing in this table rests on P-c/E8: it was reclassified as hygiene in 3.1, so F2's expected effect is P-a and
  P-b alone, i.e. WHEN and HOW MANY promotions land, not which expert is chosen.
  The claim this plan is willing to be judged on: F1 is the single most likely restorer under a frozen map, and
  F1+F2 is the pair for the served default. If G1 or G3 disagrees, the order of section 7 is wrong and S2 and S5
  swap. That falsification test is written here, before the measurement.

============================================================================
9. GATES
============================================================================
| gate | what | pass |
|---|---|---|
| B1 build | the CUDA tree and the HIP gfx906 tree, because nc_kernels.cu, nc_engine.cu and nc_cpu_mxfp4.cpp are in both file lists (hip/CMakeLists.txt:38, :44); cublas_v2.h and nc_rocblas_tuning.hpp are HIP-only (:58-430) so no CUDA build touches them; SYCL and Metal compile their own sources (pack/sycl/nemochonk_sy_core.cpp) and are unaffected | both link; -Werror clean in the CUDA tree (CMakeLists.txt:427-428); the 62 s build wall of BUILD_NOTES.txt:122 is the reference |
| B2 ldd | the AGENTS.md expected sonames under LD_LIBRARY_PATH: libhipblas.so.2 and libamdhip64.so.6 from /opt/rocm-6.1.0/lib, librocblas.so.4 from the xnack tree | exact match |
| B3 unit | nc_unit_test DSA topk (:235, :1016, :1915), MQA parity (:2350, :2904-2927), host arena (:2109-2169), the MoE blocks; plus the ascending-order, tie-rule and ordered-vs-legacy set-equality assertions of S1, a task_of_pair stale-row block (E13) and a gather-versus-atomic equivalence block for F3 | all pass, no new abort (the rocBLAS handle-destroyed abort is pre-existing, W2 window_summary.txt section 6) |
| B4 arm-off identity | every env var unset: the default path must be unchanged. Prove it two ways: G0 must fail in the same place it fails today, and a PPL/KLD run of arm-off against the previous binary must sit inside N0 | inside N0, and G0's failure mode unchanged |
| B5 determinism tier A | warm repeat, throwaway between, cached_tokens 0 asserted on every leg, --promote 0, index hash (2.6) equal, hit= equal, vram_experts equal, reply sha equal | both repeats identical AND index hash identical |
| B6 determinism tier B | same with defaults: report a DIVERGENCE COUNT and the char of first difference, not pass/fail | number recorded; the arm is not failed |
| B7 quality | tools/nemochonk_rounding_quality_gate.py, P0 precheck and P1 PPL/KLD on the pinned wikitext-2 windows (journal/nemochonk_quality_gate_design_20261229.md:46, :150-200) | dPPL <= max(0.50 percent, 3 x N0_dppl); KLD mean/p99 and top-1 inside that document's bars |
| B8 memory and behaviour | F3: the 240 MiB reserve visible in the per-card VRAM peak, the 512 MiB post-load gate still passing, MoE stage time within 2 percent; F2: lru_promotions > 0 and promo_ms inside the control spread | pass |
| B9 arm confound | F3 compared only against the STRATA_NC_MOE_PARTIALS=reserve arm of the SAME binary (E15) | identical vram_experts on both legs |

============================================================================
10. MEASUREMENT PLAN (the standing W2 regime, unchanged, rules 45-46)
============================================================================
  Environment: out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/w2_env.sh
  unmodified (chunk 8192, ctx 262144, --host-experts-gb 22 --host-total-gb 20, STRATA_NC_STREAM_STATS=1,
  STRATA_NC_ROCBLAS_TUNING unset), port 8010 only, prod 8009 never stopped, request file sha
  3a8b4a6371ec52f19631d01e4a4fb3d609159f55598deae6c86e04469f7a21db.
  Scripts, all existing (rule 30, rule 62): run_boot.sh, check_boot.sh, run_leg.sh, run_stop.sh, compare_greedy.py,
  slice_stream_stats.py, run_gpu_sampler.py, all in that event directory.
  Leg procedure: warm A, throwaway from 0, warm B; cached_tokens 0 asserted on all three; per leg record content sha,
  first-divergence char, hit percent, read_bytes delta, rchar delta, cpu_join_ms, gpu_sync_ms, cold_read_ms,
  promo_ms, vram_experts, and the new index hash.
  Cost per pair from MEASURED numbers: prefill 141-144 s per 16k request, decode 512 tokens at 4.85-5.51 tok/s =
  93-105 s, throwaway 8225 tokens at 101-113 tok/s = 73-81 s, so about 10 minutes per pair plus 40 s load per boot.
  Eleven pairs is about 110 minutes of leg time, i.e. one two-hour window on top of one 62 s build.
  Arms: G0-G4 in the first window (no code), then G5-G10 in the second, in the S1-S5 order.

============================================================================
11. RISKS AND NON-CLAIMS
============================================================================
| # | risk or non-claim | mitigation |
|---|---|---|
| R1 | F1 changes every attention output's low bits, so no sha of an F1 build can be compared to the control binary; only arm-vs-arm is meaningful | B5/B6 compare a build to itself; B7 is the cross-build gate |
| R2 | F3's 240 MiB shifts residency by about 75 slots per card, the largest mechanism (M1), so it would confound its own arm | E15 three-valued env, B9 |
| R3 | F3's 240 MiB per layer streaming past a 4 MiB L2 can cost expert-weight hits; flagged by the Oracle document, unmeasured | B8 MoE stage time within 2 percent, else the option is dropped |
| R4 | F2's E7 turns a skipped promotion into a host wait; on a loaded disk that is a stalled layer | promo_ms against the control spread; E7 sits behind its own env |
| R5 | The F4 pin may cost more here than the transferred -0.02 percent and may change rocBLAS's solution choice for the five untuned shapes | re-measure on this box (B8) |
| R6 | No claim about the peer path: peer=0 on every W2 leg (MEASURED load line "peer=-1"), so the peer accumulator, the second 240 MiB and the A-B-A' hazard are designed but unexercised | stated; allocate the peer table only when peer.active() |
| R7 | No claim about the kquant MoE atomics (nc_kquant_kernels.cu:1182, :1369): KQ_exp=0, so they are designed and dead; the same edits apply and need a KQ model to validate | listed as untested |
| R8 | No claim about the super-chunk path: F3 is refused with --superchunk (E16) | the gate runs S=0, the W2 baseline |
| R9 | Cross-boot byte identity is a stronger claim than within-boot, and load-time residency (:6485-6492) is not pinned by any flag | assert vram_experts per leg; claim G10 only if both boots print the same slot count |
| R10 | Rules 55 and 72 still point differently: 55 wants the root cause, 72 lets the operator waive the sha gate. This plan serves 55 (S0-S5 ARE the root-cause work) and offers 72's replacement gate (B5/B7) in case the operator waives | both decisions stay with the operator; nothing here is promoted without them |

  Two operator decisions stay open and are not answered here (rules 16, 20): D1, whether the scope includes the list
  normalisation and the reduction at all, given section 8's prediction that F1+F2 is what the defaults need; D2, the
  rule-72 sign-off for the four re-associations and the one tie rule, and the replacement gate (tier A sha with the
  map frozen plus tier B divergence count, plus the PPL/KLD bars of B7).

============================================================================
12. FILE AND LINE INDEX (at HEAD 84d8e9b0f7, engine 8c93e80d98)
============================================================================
| what | where |
|---|---|
| sparse branch gate, tile loop, consumer call | nc_engine.cu:2746, :2754-2763, :2770-2772; IDX_TILE :573 |
| DSA selector dispatch | nc_kernels.cu:3100, :3123-3133 (11-bit chain), :3134-3136 (radix) |
| k_dsa_radix_topk and its two ticket loops | nc_kernels.cu:2885-2947, thresh :2933, loops :2934-2940, :2941-2947 |
| k_dsa_finish11 and its two ticket loops | nc_kernels.cu:3030-3098, thresh :3082, loops :3084-3090, :3091-3097 |
| k_dsa_emit11 ticket | nc_kernels.cu:3014-3027, :3021-3025 |
| online softmax consumer, split counts, merge | nc_kernels.cu:3220-3269, :3275-3282, :3601-3606, :3630-3632, :3375-3403 |
| argmax tie rule (the model for the tie rule) | nc_kernels.cu:4865-4871, :4883, :4898 |
| latent_accum alloc, memset, consumers | nc_engine.cu:5688, :2984, :3000, :3467, :4033-4036, :3817-3834 |
| live atomicAdd sites | nc_kernels.cu:3983 (decode), :4181 (prefill and cold); dispatcher :4678-4710, HIP dead gate :4686-4688 |
| bucket build and group emission | nc_engine.cu:3085-3145 (packet), :3210-3243 (grouped), :3311-3353, :3421-3427 |
| promotion commit, launch, hot list | nc_engine.cu:2912-2925, :4042-4104, :3246-3268; MAX_PROMO_BATCH :451, PROMO_RING :568 |
| promote 0 semantics | nc_engine.cu:1853-1854, :2537-2538; nc_main.cpp:155, :971 |
| load-time residency from free VRAM | nc_engine.cu:6485-6492 |
| BLAS handle and math mode | nc_engine.cu:5305, :5306 |
| shim branches | include/strata/hip_compat/cublas_v2.h:5, :19-24, :26-31, :58-62 |
| hipBLAS 2.1 atomics API | /opt/rocm-6.1.0/include/hipblas/hipblas.h:586-590, :846-848; hipblas-version.h:30 |
| rocBLAS atomics default, deprecation, enum | /opt/rocm-6.1.0/include/rocblas/internal/rocblas-auxiliary.h:77-90; -types.h:241 |
| second rocBLAS handle, tuned call | nc_rocblas_tuning.hpp:58-430, :307, :279-296, :396-399 |
| CPU pool tickets and joins | nc_cpu_mxfp4.cpp:783, :880, :911, :902-903, :1094-1102, :886-897, :1065 |
| temperature 0 is argmax, no rng | nc_sampling.hpp:36-40, :53, :98-99; nc_engine.cu:6924-6926 |
| refusal site for new flag combinations | nc_engine.cu:5511-5570 (dump-taps refusal :5544-5548) |
| W2 evidence | out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/: b2_s0_engine.log, b1x_control_determinism_*, window_summary.txt:105-127 |
| headroom, slot counts | b1x_control_determinism_boot_console.txt:2 (932/967 MiB), b1x_control_determinism_vram_experts.txt (4312/14336) |
| quality gate and its bars | journal/nemochonk_quality_gate_design_20261229.md:46, :150-200, :300-370 |
| -0.02 percent transfer | journal/nemochonk_qwen38_history_mining_20261229.md item 53 |
| the two source journals | journal/nemochonk_temp0_nonreproducibility_investigation_20261229.md sections 4, 5, 6; journal/nemochonk_determinism_atomics_pin_design_20261229.md sections 3.1-3.9, 4, 5 |