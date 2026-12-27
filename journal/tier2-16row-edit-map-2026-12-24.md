Tier 2 preparation: 6-row to 16-row verify widening, symbol edit map (safe offline stage), 2026-12-24
Prepared under Oracle ses_d573aa322ffes0SWeSL1xB9HrF. Read-only over source; this file is the only write.
Worktree nemochonk-merge, HEAD 1da5a9015d. No GPU, prod, network, staging, commit, CMake change, test edit
or agent use from this stage. Other lanes do change files here; section 7 records what disk says, whoever
changed it.
revision 2: two factual corrections and four tightenings, all verified against source before editing.
  sources: Oracle ses_d570d649dfferZe2306FpIVOzq (c_f32 layout, static_assert count) and independent
  audit ses_d570d649affenw5LPgTNQ3WGsM (nc_mqa_attention dead arm, single-d2h gate sites, drifted hashes).
  No claim in this file was changed on the reviewers' word alone: each was re-read in the source first,
  and one of them (the kernel-gate count) came out differently from the audit's first phrasing.
revision 3 (audit ses_d570d649affenw5LPgTNQ3WGsM rev 2, defect E1): two stale statements repaired, both
  re-verified against disk. The SINGLE_D2H_MAX_T occurrence count now separates the definition from the
  code mentions (9 occurrences = 1 definition + 5 gates + a 3-line allocation). The rollback helper's
  status is stated as it actually is: its host test is now registered in engine/CMakeLists.txt by another
  lane, while the header itself is still included by nothing under engine/src. No other claim moved.

DECISION RECORD (what this stage is, what it is not)
  Unblocked now, offline only:
    - this edit map (symbols, not nc_engine.cu line numbers: that file is hot under other lanes)
    - the VRAM arithmetic review in section 2, reproduced from the current source
    - the pure host rollback signature helper engine/include/strata/nemochonk/nc_verify_rollback_sig.hpp
      and its test engine/tests/nemochonk/test_verify_rollback_sig.cpp: both exist on disk. The helper is
      still not wired into any engine path (no include of it anywhere under engine/src), but its standalone
      host test IS registered in engine/CMakeLists.txt (guarded add_executable + add_test). Nothing about
      that registration changes an engine path; it stays that way in this stage.
    - the per-qtype parity harness DESIGN in section 5 (design only; no harness is built here)
  Blocked, unchanged:
    - any edit to the hot engine sources (nc_engine.cu, nc_kernels.cu, nc_kquant_kernels.cu)
    - any kernel edit, any static_assert raise, any pinned-test edit
    - moving the live draft cap off 5 (nc_max_verify_drafts_live)
    - route B (vocabulary slicing of the lm_head) - no code, no test exists
    - raising the lookup buffer, the SINGLE_D2H_MAX_T sizing or any other hidden wall in section 1.5
    - wiring rb_sig to the rollback signature helper
    - any GPU parity run
  Static asserts and pinned tests stay untouched until a real Tier 2 change moves everything in ONE change.

1. SYMBOL-BASED EDIT MAP FOR THE 6 -> 16 ROW WIDENING
1.1 Six allocations (all in NcEngine::load; both loading branches carry the same four)
    GGUF branch (inside the "if (impl_->is_gguf)" per-block loop, per MixerKind::GDP block):
      GdpState::q_conv_hist   dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3)
      GdpState::k_conv_hist   dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3)
      GdpState::v_conv_hist   dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3)
      GdpState::ssm_hist      dev_alloc<float>((size_t)6 * gdp_n_v_heads * gdp_v_head_dim * gdp_qk_head_dim)
      guarded by "(opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0 || probe_hist"
    Safetensors branch (the "else" of the same per-block loop):
      the same four symbols, guarded by "opts.load_mtp || opts.lookup_min_match > 0 || probe_hist"
    Both guards end with the shared literal "|| probe_hist) {"; a pinned test counts exactly 2 of them.
    Allocations 5 and 6 (last GPU only, after the block loop):
      GpuCtx::d_logits   dev_alloc<float>((size_t)6 * cfg_.vocab_size)
      GpuCtx::act_q8_bytes + GpuCtx::d_act_q8
        act_q8_bytes = (size_t)6 * nc_act_img_col_bytes(max_act_k), GGUF branch only
        max_act_k = max({2*H, cfg_.hidden_dim, I, cfg_.n_heads*cfg_.head_dim, cfg_.gdp_o_dim()})
    No other buffer in this set is row-bounded by 6: d_moe_lat_q8, d_moe_glat_q8 and d_moe_inter_q8 are
    Tmax rows; d_argmax_id and d_argmax_val hold 64 entries each, so 16 rows fit them unchanged.
    The row count a widened load would use is already named: nc_verify_rows_for(bool) in
    nc_verify_plan.hpp returns nc_max_verify_rows (16) or nc_verify_legacy_rows (6). Nothing calls it.
1.2 VRAM estimate path that must follow the same number
    NcEngine::load's pre-allocation estimate adds, for the probe only,
      model_bytes += cfg_.num_gdp_layers * nc_verify_legacy_rows * (hist_qkv_b + hist_ssm_b)
    with hist_qkv_b = (q_dim*3 + k_dim*3 + v_dim*3) * 2 and hist_ssm_b = n_v_heads*v_head_dim*qk_head_dim*4.
    A widening must replace nc_verify_legacy_rows here with the same chosen row count, or the auto chunk
    and the headroom check size the load for 6 rows while the allocation takes 16.
1.3 Thirteen host gates (13 literal T <= 6 / chunk <= 6 / Vlen <= 6 sites, by function)
    run_dsa_mixer        fused-in Q8 image gate (fused_in_mode 4 or 0, kquant, T <= 6)
                         indexer act image (d.idx_wq_b kquant, T <= 6)
    run_gdp_mixer        fused-in Q8 image gate (fused_in_mode 5 or 0, kquant, T <= 6)
                         RECORD GATE, the critical one:
                           const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr)
                         o-norm Q8 image (w.wo kquant, T <= 6)
    queue_moe_router     lat_q8_out (m.is_kquant, T <= 6)
    queue_moe_shared     sh_q8 (m.shared_w2 kquant, T <= 6)
    finish_moe_routed    grouped kquant experts choose d_latent_in vs nullptr by (T <= 6)
                         up_proj lat_q8 (m.up_proj kquant, T <= 6)
    forward_input_impl   dec_q8 = (chunk <= 6 && is_gguf), drives d_act_q8 for the whole block loop
                         seg-graph gate (spec.mixer == GDP && chunk <= 6 && !do_dump)
                         head_q8 for the final-norm Q8 image feeding the head (chunk <= 6, last chunk,
                           no token_ids or no mtp)
    step_mtp_impl        v_head_q8 = (Vlen <= 6 && is_gguf && kquant head) ? d_act_q8 : nullptr
    record_gdp_hist itself is a plain bool on the Impl, set true then false only inside
    NcEngine::step_mtp_impl around its own trunk verify pass. Two assignments, no probe guard.
1.4 Fourteen kernel gates (15 literal sites; one gate owns two sites, by symbol)
    nc_kernels.cu
      nc_wide_read_rmsnorm          fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 127) == 0)
                                    plus its own "if (out_act_q8 != nullptr && T <= 6)" conversion call
      nc_rmsnorm_f32_to_bf16        fuse_q8 (T <= 6)
      nc_layernorm_bf16             fuse_q8 (T <= 6)
      nc_clamped_relu2_inplace      fuse_q8 (n % K == 0 && n / K <= 6)
      nc_bf16_to_f32                fuse_q8 (n % K == 0 && n / K <= 6)
      nc_linear                     FP8 M <= 6 GEMV (m += 6 chunked fallback below it)
      nc_linear_f32                 FP8 M <= 6 GEMV (same fallback shape)
      nc_gdp_o_norm_gated           fuse_q8 (T <= 6); the T >= 16 warp64 path is taken only when
                                    !fuse_q8, so rows 7..15 currently get neither fusion nor warp64
    nc_kquant_kernels.cu
      nc_kquant_linear   F16 route     (M <= 6 || scratch null/undersized) -> m += 6 GEMV chunks
      nc_kquant_linear   F32 route     same
      nc_kquant_linear   kquant route  "if (M <= 6)" -> launch_kquant_gemv_t (NC = 6 template)
      nc_kquant_linear_f32 F16 route   same shape as the bf16-out version
      nc_kquant_linear_f32 F32 route   same
      nc_kquant_linear_f32 kquant      "if (M <= 6)" -> launch_kquant_gemv_t
    NOT a wall, corrected: nc_mqa_attention. Its split ladder reads "if (T <= 8) n_splits = 32" first, so
    the "else if (T == 1 ...)", "else if (T <= 4 ...)" and "else if (T <= 6 ...) n_splits = 8" arms after
    it can never fire: the T <= 6 arm is dead code, and what it sets is a split count, not a row bound. A
    T <= 6 window already takes n_splits = 32 there, and the function's only fusion gate is "T == 1". It is
    a tuning ladder, it does not cap rows, and it is not part of the widening.
    Counting note: a literal grep finds 10 T<=6/M<=6 sites in nc_kernels.cu and 6 in nc_kquant_kernels.cu
    = 16. Dropping nc_mqa_attention's split line leaves the 15 sites of the 14 gates above: 8 nc_kernels
    gates over 9 sites (nc_wide_read_rmsnorm owns 2, its fuse_q8 flag and its own conversion call) plus 6
    nc_kquant gates over 6 sites.
1.5 Hidden walls (each is a separate fix with its own sizing argument)
    GpuCtx::SINGLE_D2H_MAX_T = 6
      five gate sites, all comparing T against it:
        queue_moe_router        the single_d2h flag for the primary router read
        sync_and_dispatch_moe   the single_d2h flag for the host-side packet (topk ids, weights, latent)
                                the expert-heat halving that runs only while rows stay in that window
                                the can_grp_pkt flag for the grouped packet
        finish_moe_routed       the sd2h flag that decides where the CPU experts read their latents
      queue_moe_shared has no such gate, and neither does run_mtp_batch: it never reads the constant.
      Global grep for the symbol returns 9 occurrences: 1 definition (the constexpr itself) and 8 code
      mentions - the 5 gates above plus the allocation, which names it on all three of its lines:
        sd2h_cap = single_d2h_ids_bytes(SINGLE_D2H_MAX_T, max(K, GpuTaskPacket::MAX_K))
                 + single_d2h_wts_bytes(SINGLE_D2H_MAX_T, max(K, GpuTaskPacket::MAX_K))
                 + SINGLE_D2H_MAX_T * L * sizeof(float)
      Its packet bounds are GpuTaskPacket::MAX_K = 16 and GpuGroupPacket::MAX_TASKS = 64, so a raise means
      re-deriving sd2h_cap, not editing a literal.
    int32_t lbuf[5] in NcEngine::step_mtp_impl
      propose(max_l, lbuf) writes up to max_l int32 values. Safe only because max_l is
        std::clamp(nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk), 1, nc_max_verify_drafts_live)
      Raising the live cap to 15 without growing lbuf would overflow that stack array inside propose.
    lookup_max_t: default 5 (NcEngineOpts::lookup_max_t, nc_engine.hpp), usage text "1..5".
      nc_main.cpp parses --lookup-max-t with std::atoi and applies no range check. The only effective upper
      bounds are the clamp above and nc_max_verify_drafts' own nc_max_verify_rows - 1.
    nc_main lookup upper bound: none at parse time; nothing in nc_main rejects a larger value.
    depth in step_mtp_impl is bounded by min(nc_max_verify_drafts_live, max_ctx - cur_pos - 1) with the
      comment "history holds 1 + nc_max_verify_drafts_live = 6 positions": that comment is the 16-row claim
      in disguise and must move with the number.
    d_fp8_deq sizing (GpuCtx, per GPU, from max_linear_elems / max_fp8_elems / max_deq_elems):
      fp32_prefill: (max(max_linear_elems, max_q) + Tmax*max_linear_io) * 2   [gfx906 takes this one]
      no bf16 tc:   max(max(max_linear_elems, max_q) + Tmax*max_linear_io, 2*Tmax*max_linear_io)
      bf16 tc:      max(max_q, 2*Tmax*max_linear_io)
      All in bf16 ELEMENTS (allocated as dev_alloc<__nv_bfloat16>), so bytes are double these.
      See section 3 for the numbers at the defaults and why the head is excluded from every maximum.

2. VERIFIED VRAM ARITHMETIC (NcConfig defaults: gdp_n_qk_heads 24, gdp_n_v_heads 24, gdp_qk_head_dim 128,
   gdp_v_head_dim 64, gdp_num_householder 3, vocab_size 262144, dim 3072, hidden_dim 12288,
   expert_hidden_dim 4096, n_heads 16, head_dim 256)
   Derived dims: q_dim 3072, k_dim 9216, v_dim 4608, o_dim 1536; ssm row 24*64*128 = 196608 fp32 elements.
   GDP history, bytes per row:
     q_conv_hist  3072*3*2   = 18432
     k_conv_hist  9216*3*2   = 55296
     v_conv_hist  4608*3*2   = 27648
     ssm_hist     196608*4   = 786432
     per layer, per row      = 887808
   Row table (per GDP layer slot):
     rows   6   5326848 B
     rows  16  14204928 B
     delta 10   8878080 B
   All 32 GDP layers (docs/NEMOCHONK.md: 32 GDP of 40 fused blocks; nemochonk_spec_graph.hpp default
   num_gdp_layers = 32):
     delta 8878080 * 32 = 284098560 B = 270.94 MiB (271.0 MiB)
     total at 16 rows  14204928 * 32 = 454557696 B = 433.5 MiB, against 5326848*32 = 170459136 B
     = 162.6 MiB at 6 rows
   lm_head logits, last GPU only:
     per row 262144 * 4 = 1048576 B
     rows 6 -> 6291456 B, rows 16 -> 16777216 B, delta 10485760 B (exactly +10 MiB)
   Q8 activation image, per GPU (the GGUF branch allocates it):
     max_act_k = max(2H 6144, hidden 12288, I 4096, n_heads*head_dim 4096, o_dim 1536) = 12288
     nc_act_img_dsz(12288) = ((12288/32)*4 + 15) & ~15 = 1536
     nc_act_img_col_bytes  = K + 2*dsz = 12288 + 3072 = 15360 per row
     rows 6 -> 92160 B, rows 16 -> 245760 B, delta 153600 B per GPU
   Total added by the widening at 32 GDP layers, one GPU holding the head:
     284098560 + 10485760 + 153600 = 294737920 B = 281.1 MiB
   Per-GPU spread: the history delta is 8878080 B per GPU that owns a GDP block (270.94 MiB summed across
   GPUs, not on one card); the logits delta lands wholly on the last GPU; the act image delta lands on every
   GPU that allocates one.

3. HEAD HAZARD (the reason route A is a memory-safety requirement, not a preference)
   output.weight is uploaded with track_prefill_deq = false in both branches:
     gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)
     upload_linear      (gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)
   Consequence: output.weight never raises max_linear_elems, max_linear_io, max_fp8_elems or max_deq_elems,
   so GpuCtx::d_fp8_deq is NOT sized for N*K = 262144*3072 = 805306368 elements (the head's element count).
   The largest tracked entry is the stacked GDP fused-in weight:
     N = q_dim+v_dim+k_dim+o_dim+n_v_heads+n_v_heads*num_householder = 3072+9216+4608+1536+24+72 = 18528
     max_linear_elems = 18528*3072 = 56918016; max_linear_io = 18528+3072 = 21600
   On the gfx906 fp32_prefill route the scratch is sized
     (max(max_linear_elems, max_q) + Tmax*max_linear_io) * 2 elements, allocated as bf16
   which is 124895232 elements / 238.2 MiB at Tmax 256 and 290783232 elements / 554.6 MiB at Tmax 4096.
   Against the head's 805306368 elements that is 6.4x the scratch at Tmax 256 and 2.8x at Tmax 4096, counted
   in elements. Counted in bytes the gap is wider still (12.9x at Tmax 256) because the write is float and
   the scratch is bf16: 4 B per element out, 2 B per element of room. Too small on any chunk either way.
   The head runs nc_linear_f32 (C is float = d_logits). For a BF16 head its first branch is
     if (M > 6 && W.bf16 != nullptr) nc_bf16_linear_f32(..., scratch, stream)
   with no size parameter and no scratch_elems argument. Inside:
     M <= 8                     -> launch_bf16_gemv_small, returns before touching the scratch (safe)
     M >= 9, !bf16_tc, fp32_pf  -> w_f32 = scratch; a_f32 = w_f32 + N*K; C is d_logits, written directly
                                   by cuBLAS. There is NO c_f32 term here: that third slot belongs to the
                                   bf16-out sibling nc_bf16_linear (w_f32, a_f32, c_f32 at +M*K), not to
                                   this f32-out function, which ends at a_f32.
                                   footprints: w_f32 = N*K floats = 3221225472 B, a_f32 = M*K floats
                                   = 49152 floats = 196608 B, total 3221422080 B
   gfx906 is that path: nc_classify_device sets fp32_prefill = true and bf16_tc = false for gfx906
   (nc_is_vega20_arch), and this box runs gfx906 under HSA_OVERRIDE_GFX_VERSION=9.0.6.
   So M = 9..16 on a BF16 head writes 3221422080 B (3.2 GB) into a 124895232-element bf16 scratch
   (249790464 B, 238.2 MiB at Tmax 256): 12.9x the buffer. The write starts at the buffer base, so the
   portion landing past its end is 2971631616 B (2.77 GiB); either way it is silent corruption rather
   than a crash we would get to see, and the same buffer is the live dequant scratch of every other
   linear in the pass.
   The other head types part company here, and each needs stating separately because they differ:
     FP8_B32 head, M > 6:  nc_linear_f32's "if (M <= 6 && (W.K & 15) == 0)" GEMV is skipped, the scratch
       check then finds scratch_elems < need, and its inner "(W.K & 15) == 0" branch falls back to a
       6-row-chunked k_fp8_block32_gemv_vec loop. K = 3072 satisfies (K & 15) == 0, so this route is SAFE
       and correct: it is already the chunked batching route A asks for.
     F16 head, M > 6:  nc_kquant_linear_f32's "(M <= 6 || scratch null/undersized)" test uses
       need_f16 = 2*(N*K + M*K) = 2*(805306368 + 49152) = 1610711040 elements on the fp32 route, far above
       the scratch, so it takes the m += 6 k_f16_gemv_vec loop. SAFE and correct.
     F32 head, M > 6:  the same test uses need_f32 = 2*M*K = 2*16*3072 = 98304 elements, which the scratch
       DOES satisfy, so this one does NOT chunk: it converts A to f32 at the head of the scratch (M*K
       floats = 196608 B) and runs one real f32 GEMM with W.raw. SAFE and correct, and it also shows the
       scratch checks are not one rule: two of the four size their need differently and reach different
       branches for the same M.
     K-quant head, M > 6:  nc_kquant_linear_f32 has a bare "if (M <= 6)" GEMV gate with NO chunked
       fallback. M = 9..16 therefore reaches the dequant + GEMM route, whose scratch check in the f32-out
       function needs 2*(N*K + M*K) = 1610711040 elements on the gfx906 route, against the
       124895232..290783232 the scratch holds. It prints
       "[nc] ERROR: nc_kquant_linear_f32 scratch undersized" and returns leaving C unwritten, so the pass
       reads stale d_logits rows. WRONG, silently, with the head never applied. (The bf16-out sibling,
       nc_kquant_linear, sizes its need as 2*(N*K + M*(K+N)) = 1619099648; the head goes through the f32
       one, so 1610711040 is the number that matters here.)
   So of the five head types, BF16 corrupts memory, K-quant leaves logits stale, and FP8 / F16 / F32 happen
   to fall back correctly. That split is exactly why the M > 6 head path cannot be relied on as it stands,
   and why route A is written as 6-row calls rather than "let the library chunk it".
   ROUTE A (the memory-safety requirement): 6+6+4 full-vocabulary batching. Call the head up to three times
   per 16-row window, each call with M <= 6, each producing its own full d_logits rows. Every call stays on
   the GEMV / M <= 6 route for every qtype, so no scratch arithmetic above N*K is ever reached. d_logits must
   still be 16 rows (section 2) because the three calls write disjoint row bands.
   ROUTE B (vocabulary slicing, N split so one M = 16 call fits): NO code and NO tests exist anywhere in the
   tree. It is not a fallback; it is unwritten work.
   Rule for any future Tier 2 change: do not raise the M <= 6 device gates, do not raise T <= 6, and do not
   touch the head until a split exists AND has been measured at parity.

4. ROLLBACK FACTS (what the current guard does and does not cover)
   Location: the rollback block at the end of NcEngine::step_mtp_impl ("ZERO-REPLAY on-device GDP state
   rollback to exact index accepted"), one nc_rollback_copy launch per GPU.
   Signature: rb_sig is an FNV-1a-style fold over exactly 8 pointers per GDP block that lives on that GPU:
     gs.q_conv, gs.q_conv_hist, gs.k_conv, gs.k_conv_hist, gs.v_conv, gs.v_conv_hist, gs.ssm, gs.ssm_hist
   It carries no row count, no capacity and no per-row byte size. rb_desc_sig stores it on GpuCtx and is
   cleared on free/unload (GpuCtx teardown sets d_rb_desc null, n_rb_desc 0, rb_max_bytes 0, rb_desc_sig 0)
   and on a signature mismatch (the same four fields plus cudaFree). The descriptor block is published only
   after a successful cudaMalloc AND cudaMemcpy: d_rb_desc, then n_rb_desc, then rb_max_bytes, then
   rb_desc_sig. A failed build frees the temporary and returns an error, so a half-built block is never
   published.
   Descriptor content: NcRollbackDesc { void* dst; const void* hist; unsigned long long bytes; }, one per
   (live, history) pair; bytes = q_sz*2, k_sz*2, v_sz*2, s_sz*4, where q_sz/k_sz/v_sz are the *3 conv sizes
   and s_sz is the ssm row. rb_max_bytes = max of those four, used only for grid sizing.
   Therefore a row-count-only change produces byte-identical descriptors: they stay reusable and the
   signature cannot see the change. What the signature protects is pointer movement, not capacity.
   Two bounds the current code lacks:
     k_rollback_copy has no row bound. It computes src = hist + accepted * bytes and copies, knowing nothing
     about how many rows hist has. An accepted index past the capacity reads silently past the buffer.
     The call-site guard is "if (accepted < (int)draft_ids.size())": it admits accepted in [0, drafts-1] and
     skips the rollback entirely on full acceptance. nc_verify_commit_plan admits accepted in [0, drafts] and
     commits accepted + 1 rows, so the rollback buffer must hold rows >= drafts + 1, i.e. accepted in
     [0, rows - 1]. Today that holds only because rows = 6 and drafts <= 5.
   Required before a 16-row window can run: add the row capacity to the signature (so any capacity or
   geometry change forces a rebuild) and assert accepted <= rows - 1 at the call site. The drafted helper
   that is not yet on any engine path does exactly both: NcRollbackSignatureInputs folds 8 pointers + rows
   + the four per-row byte sizes, and nc_rollback_signature_check refuses rows_zero, accepted_out_of_range
   (accepted < 0 or accepted >= rows), live_missing and history_missing, in that order.
   Direction mismatch to respect when wiring: nc_rollback_signature_hash folds a domain tag first, so its
   value can never equal the engine's inline rb_sig. A wiring change must replace the inline loop, not
   compare the two hashes.

5. PER-QTYPE PARITY HARNESS DESIGN (design only; nothing is built in this stage)
   The question, per weight type: does a 16-row window produce exactly the same logits as 16 single-row
   projections? Every route below must be covered, because they disagree with each other by construction and
   only the row-invariant ones may serve as the reference.
   Routes to cover:
     BF16      nc_bf16_linear_f32: GEMV for M <= 8, fp32 GEMM route for M >= 9 (the hazard in section 3)
     FP8_B32   k_fp8_block32_gemv_vec (M <= 6) versus the dequant + GEMM route
     K-quants  Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1: the ten launch_kquant_gemv_t
               cases versus nc_dequant_to_* + cuBLAS
     F16       k_f16_gemv_vec (M <= 6 chunks) versus the f16 GEMM route
     F32       k_f32_gemv_vec (M <= 6 chunks) versus the f32 GEMM route
   Method: for each qtype feed one identical 16-row activation matrix and project it three ways:
     (a) sixteen calls with M = 1 (the reference; every route reduces to the row-invariant GEMV)
     (b) four chunked calls with M = 4, and separately 6+6+4, which is route A's actual batching
     (c) one call with M = 16 on a build where it is allowed, recorded as a negative control and never as
         a pass. What it is expected to do differs per qtype and that difference is the point of running it:
         BF16 writes 3221422080 B into the 249790464 B scratch, so 2971631616 B of it lands past the
         end; the K-quant route prints scratch undersized and leaves C unwritten; FP8 / F16 chunk
         internally while F32 takes the real GEMM. A pass that reports "M=16 worked" without saying which
         of those happened has measured nothing.
   Compare full logits rows element by element, not only the argmax, and compare the argmax id sequence as a
   second, coarser check. A matching argmax with differing logits is a fail.
   acc[6] ceilings, four kernels not three:
     k_fp8_block32_gemv_vec   float acc[6]                         FP8 route
     k_f16_gemv_vec           float acc[6]                         F16 route
     k_f32_gemv_vec           float acc[6]                         F32 route
     k_kquant_gemv            float acc[R][NC] launched as NC = 6   the ten K-quant cases (not a literal
                                                                    acc[6]; the 6 is a template argument)
   Run each qtype at M = 6 and at M = 7 against the M = 1 reference. M = 7 through any of these four must be
   shown either unreachable (the gate holds) or correct (the kernel was widened). A run where rows 6.. come
   back untouched is a defect, not a pass.
   Evidence to collect in one GPU window (the operator's window, not this stage):
     - full logits for every (qtype, route) pair, saved as binary rows plus argmax ids
     - proof the head never used d_fp8_deq: pre-poison the scratch with a sentinel pattern, run the pass, show
       no logit row contains a sentinel-derived value, then repeat with poison in the last row band
     - rollback sweep accepted 0..15 against a 16-row history, checking the restored live buffers equal
       history row (accepted) byte for byte, plus accepted = 16 refused
     - fused Q8 epilogue parity: the same rows computed with the Q8 activation image fused into the norm
       kernel and computed without it (a separate nc_quant_bf16_to_act_img call) must agree
     - one end-to-end generation run that is hash-reproducible, with memory tracked per leg
       (max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib); no speed or parity claim is
       reported apart from its memory cost
   No CPU parity harness. The routes being compared are device routes; a host reimplementation would test
   the reimplementation.

6. STATIC-ASSERT AND PINNED-TEST WALLS (all stay as they are until one coordinated change)
   Counts below are declarations, re-checked against disk at this revision: 9 / 12 / 10 / 2 / 20.
   engine/include/strata/nemochonk/nc_verify_plan.hpp (9 asserts)
     nc_max_verify_rows == 16; nc_max_verify_drafts_tensorfold == 15; drafts == rows - 1;
     nc_verify_legacy_rows == 6;
     nc_max_verify_drafts_live <= 5                                  <- the live gate
     nc_verify_rows_for(false) == legacy; (true) == 16; (true) - 1 == 15;
     nc_verify_rows_for(false) - 1 == nc_max_verify_drafts_live       <- ties 6 rows to 5 drafts
   engine/include/strata/nemochonk/nc_target_verify_host.hpp (12 asserts, listed in part)
     nc_target_verify_max_drafts == nc_max_verify_drafts_live; max_drafts < drafts_tensorfold;
     sizeof(drafts) == 4*15; sizeof(target_ids) == 4*16; the five NcTargetVerifyResult offsets
     Counted as declarations, not as lines containing the word: the word appears 14 times but two of
     those (the "static_assert below" and "constant with a static_assert" mentions) are comment lines.
     The other four headers have no such comment, so grep and declaration counts agree there.
   engine/include/strata/nemochonk/nc_dflash2_draft_step.hpp (10 asserts, 8 listed)
     rows == 16; slots == 15; slots == selector slots; max_slots == slots; embed_bytes == 98304;
     seq 64 / probs 60; nc_dflash2_draft_step_live_verify_drafts == 5 <- the live cap; live < max_slots
     The two not listed are the stage-enum pins: (int)Dflash2DraftStepStage::Acquire == 8 and
     dflash2_draft_step_device_stage_count == the enum's last tag. They pin stage order, not row counts,
     which is why the list above stops at 8 of the 10.
   engine/include/strata/nemochonk/nc_tensorfold_cli.hpp (2 asserts)
     nc_tensorfold_draft_probe_max == 15 and == nc_max_verify_rows - 1
   engine/include/strata/nemochonk/nc_verify_commit_plan.hpp (20 asserts)
     NcVerifyAdmission member offsets, the tail extent (nothing may be appended after
     draft_cap_for_allocated_rows), and the default cap = nc_max_verify_drafts_live
   Pinned tests (each fails on a partial widening, by design)
     tests/terminal/test_nemochonk_tensorfold_flag.py
       text.count("(size_t)6 * cfg_.gdp_") == 8 (q/k/v/ssm x 2 branches)
       text.count of each of the four full allocation expressions == 2
       text.count("opts.lookup_min_match > 0 || probe_hist) {") == 2
       reads nc_verify_legacy_rows out of the plan header and requires it to equal 6
       requires the estimate line to use (uint64_t)cfg_.num_gdp_layers * (uint64_t)nc_verify_legacy_rows
       requires exactly 2 record_gdp_hist assignments and the exact record-gate text
       rb_sig shape: "uint64_t rb_desc_sig = 0;", the mismatch test, the 8 pointer symbols inside the folded
       block, NcRollbackDesc's two pointer sides, "g.rb_desc_sig = rb_sig;", "rb_desc_sig = 0;", and at
       least 4 occurrences of rb_desc_sig
     engine/tests/nemochonk/test_verify_plan.cpp          16-row ceiling, 5 live drafts, row arithmetic
     engine/tests/nemochonk/test_target_verify_host.cpp   the 6-row capacity fixture and the 16-row refusal
     engine/tests/nemochonk/test_verify_commit_plan.cpp   13 stages, default cap 5, clamp to 15, arity probe 19
     engine/tests/nemochonk/test_dflash2_draft_step.cpp   produced 15 / requested 15 / verify_slots 5
     out/verify_stage0_20261224 mutants: 9 of 9 caught (7 at build, 2 at run)
   The 6 and the 16 in these files are one change seen from six angles. Moving one without the others is
   exactly what the asserts exist to stop.

7. HASHES AT WRITE TIME (2026-12-24, branch nemochonk-merge, HEAD 1da5a9015d)
   engine/src/nemochonk/nc_engine.cu                          328065c0efd4d85305f7bd16f3e1a248569395d7d9d05244b08fbfc590bdcf29  6278 lines (S3 wiring landed; was 2455e681 / 5700 lines when this map was first written)
   engine/src/nemochonk/nc_kernels.cu                         e0f756b747111a52552007f51221b3d5b2aa9a21c7aca4337f566e1ad71e0118  5128
   engine/src/nemochonk/nc_kquant_kernels.cu                  d82319f6a0afe9e40b209ac93b124089331a4d34287153eb148e2d70dd33fdfd  1841
   engine/src/nemochonk/nc_kernels.cuh                        985d98b72aab9e1ff0927c487c8c68e5640e036031fe0a73de78b26c10ade8c4   392
   engine/src/nemochonk/nc_config.hpp                         182da72a7547ce40805493586da057940ae3aba4ecec4af2ceb199ee8e5441e1   592
   engine/src/nemochonk/nc_engine.hpp                         7478661b9346565688d2e0340c3c26cb7d11e7173dba1afa9c09f6ea5cb387f9   602
   engine/src/nemochonk/nc_main.cpp                           62b46b969edd0a7923b675ce298f7adcb8e4611ac82f3837ce533b391194d230  1308
   engine/src/nemochonk/nc_arch_policy.cuh                    bdd5c4d91522b4a64a03d4771330faf60d4e6ac3afb47657de303813a9edc8e4    59
   engine/include/strata/nemochonk/nc_verify_plan.hpp          8422a8c882c58f006a0c63c73192dd46818dbe55b9c087f3d031db02a1b69668   102
   engine/include/strata/nemochonk/nc_target_verify_host.hpp   be54711a98641430d1e9f9c3abffd0db2aa40efa1a76955642b21d0d1927c182   547
   engine/include/strata/nemochonk/nc_dflash2_draft_step.hpp   b33cb5e3151628bdfb747a48dbdbfbb99757135dab422cf65e43ce0adedbf953  1251
   engine/include/strata/nemochonk/nc_tensorfold_cli.hpp       17870ce54468f9a2f6d3d50e28f54d5e84f976a87cd04c0496fba46aecddb316   201
   engine/include/strata/nemochonk/nc_verify_commit_plan.hpp   6660ce558b8d871c2f562e4e9dc9a5621b8b174c0c26b99e206be0d83cd0a26b   719
   engine/include/strata/nemochonk/nc_verify_rollback_sig.hpp  dcdd46375fc91111af71db4b4b567f358a154c081cfbdbb17a7aa1b3d7f38486   221  header, no engine src includes it
   engine/tests/nemochonk/test_verify_rollback_sig.cpp         ee26aff49f54af4b9099011a1c1bd3e28fe5a460c22605ba71852c07dc3613a3   527  host test, registered
   engine/CMakeLists.txt                                      1a02145067164651dd5cedf3111de6094bd28c47cd7aa93b889fd683ebb89dba  1781  has the guarded block
                                                                                                                                at 1747-1756
   engine/tests/nemochonk/test_verify_plan.cpp                 eb38337d92da4e6a857c6d32dccffa59f41c9a5b27c1f91a2bf9135787e8d46c   221
   engine/tests/nemochonk/test_target_verify_host.cpp          950e068aa9aac8ae2b2c44939a18377d484d1232bc3edfe1355bace056639867  1177
   engine/tests/nemochonk/test_verify_commit_plan.cpp          f66b710c5b565e9560f0d0dcdd184cbd443d7510231107f3e40e0bf8a8484517  1260
   engine/tests/nemochonk/test_dflash2_draft_step.cpp          6da2b0311ffb3983a93dbb138d093dab120c83b428b83c7ff2ff50124f5e01c4  2235
   engine/tests/nemochonk/test_dflash2_ring_state.cpp          04db0661317ace302f196617455fecc44d0abfd5c09cd78fdf21acaeb8845270   827
   tests/terminal/test_nemochonk_tensorfold_flag.py             78cf5904507e46a289a12fd4bddda0f6527c69e626819c191ddd6761608066d9   741
   Provenance of the plan header, so the two journals that quote different hashes are both accounted for:
     journal/verify_stage0_16_row_window_2026_12_24.md records 606b95eb... / 75 lines (its revision 4).
     journal/target-verify-host-seam-2026-12-24.md records the later step 606b95eb -> 8422a8c8, which is
     nc_verify_rows_for() and its four asserts arriving (S3a). The live file is 8422a8c8... / 102 lines,
     so the Stage-0 journal's hash is one change behind, not wrong.
   Re-verified against disk at this revision: nc_engine.cu and nc_engine.hpp moved with the S3 wiring
   (rows above updated), and engine/CMakeLists.txt has since gained the rollback test registration
   (row added). Every other hash above is unchanged from the first write. The five Stage-0 files still
   match their recorded hashes (plan 8422a8c8 per the seam journal, commit_plan 6660ce55, ring_state
   04db0661, and the three test files).
   The CMake registration is another lane's work, not this stage's: this map only records it, because it
   changes what "unwired" means for the helper. Registration makes the helper's pure host logic testable;
   it does not put the helper on any engine path, and it does not widen a row count.
   Section 1's gate and allocation facts were re-read after the S3 shift and still hold: the 8 literal
   "(size_t)6 * cfg_.gdp_" allocations, the 2 probe guards, the estimate line naming
   nc_verify_legacy_rows, 13 host T/chunk/Vlen gates, and the 2 record_gdp_hist assignments. Only the
   line numbers moved, which is why this map cites symbols.

8. LIMITS OF THIS STAGE
   Read-only over source. One file written: this one. No build, no test run, no compiler, no GPU, no
   allocation, no engine launch, no prod contact, no network, no staging, no commit, no CMake change of
   this stage's own, no static_assert or pinned-test change, no delegation.
   No measurement is claimed anywhere in this file. The VRAM table is arithmetic on source sizes, and the
   head overflow is a static-analysis reading of nc_bf16_linear_f32 plus the two upload call sites, not an
   observed fault. Nothing here was run on gfx906.
