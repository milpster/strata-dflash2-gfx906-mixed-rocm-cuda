nemochonk layer-major super-chunk prefill, design note, revision 4, 2026-12-29
status: design only. No code change, no build, no boot, prod 8009 untouched.
project /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 478a4f1358a6fae4f043fa5a0ee9bd61b84efeac.

Revision 4 answers Oracle's five remaining defects (N1..N5) and the minor note against revision 3.
D1..D12 and R1..R9 are recorded by Oracle as fixed and are not re-litigated here; where a number
changes, the change is marked with the defect that caused it. The N1..N5 ledger is at the end of
section 12.

PRIORITY, unchanged: parallel expert I/O is the priority-1 code change; this super-chunk work is
priority-2, and neither is built before the W1 chunk sweep completes and the rchar / read_bytes
split is measured (section 8.4).


1. WHAT THE CURRENT LOOP DOES, AND WHAT IT COSTS

engine/src/nemochonk/nc_engine.cu (bare line numbers below are this file unless a path is given).

  6387-6388   while (done < T) { int chunk = min(T - done, opts_.max_chunk);         outer = chunk
  6389        ensure_kv_mapped(cur_pos_ + chunk)                                    per chunk
  6391-6392   prefix_kv.on_trunk_write(cur_pos_, token_ids + done, chunk, ckpt)     per chunk
  6401-6422   stage_token_embeddings + memcpy d_emb_in + nc_embed_to_wide_streams   per chunk
  6441-6457   for gi (2 cards): if gi > 0 copy d_streams from card 0, with a
              cudaStreamSynchronize of card 0 first                                 per chunk
  6462-6557   for b in [b0,b1): the whole block                                     per layer, per chunk
                6472-6520 pre_dispatch: attn read/mixer/write, ffn read (+router)   per chunk
                6544 sync_and_dispatch_moe: cudaEventSynchronize(ev_router) :2850   per chunk
                6546 finish_moe_routed: experts, peer join, cpu join, up_proj      per chunk
                6555 nc_wide_write(streams, routed_out, shared_out)                 per chunk
  6568-6623   cur_pos_ += chunk, final norm, MTP, d_saved_last_h, logits           per chunk

Every one of the 79 chunks of an 80k prompt reads that layer's routed set again. With chunk 1024
and K=10 there are 10,240 routed pairs per layer per chunk, which routes most of the 512 experts of
that layer.

Residency, measured 2026-12-28
(out/nemochonk_window_20261228_80k_infill_1024_decode/window_summary.txt, budget line
"host-only 3339/8120 resident (10.39 GiB) | vram copies 2541/6216 (7.91 GiB, promotion source) |
streamed 4781 experts (14.88 GiB)"). The three categories are mutually exclusive and sum to the
model's 512 x 28 = 14,336 expert instances: 6,216 + 3,339 + 4,781 = 14,336. Read that way, and
per MoE layer (28):

  category                                    count   per layer   bytes
  VRAM-resident (6,216, of which 2,541 are
    promoted host copies)                     6,216       222      7.91 GiB
  host arena, CPU pool only (no VRAM copy)    3,339       119      10.39 GiB with the copies above
  streamed to GPU staging per request         4,781       171      14.88 GiB
  ------------------------------------------------------------------------------------------
  total                                      14,336       512

  One expert blob: 14.88 GiB / 4,781 = 3.1875 MiB.
  Worst case per 80k prompt: 79 x 14.88 GiB = 1,175.5 GiB = 1.15 TiB of expert bytes touched.

Measured reality, which makes this a partial win: journal/nemochonk_prefill_bundled_window_plan_
20261229.md section 3 measured 35.3 GB of *storage* read (read_bytes) for 8,213 prompt tokens,
4.30 MB/token, 344 GB for an 80k turn, 29 percent of the 1.15 TiB worst case. The rest is page
cache, or those streamed experts are not all routed by every chunk. Which of storage, host memcpy
or PCIe H2D binds is open (section 11 Q1). The super-chunk cut applies to all three, but the
predicted multiplier is far below 1/S for the reason measured in 8.2.

Secondary costs per chunk that a super-chunk also divides:
  -  6450-6457 two full stream synchronizations for the card-0 to card-1 hand-off
  -  2850 one cudaEventSynchronize(ev_router) per layer per chunk (28 x 79 = 2,212 stalls)
  -  6389, 6391 two host bookkeeping calls per chunk
  -  6546-6557 the FFN write of layer b waits for the experts of layer b


2. WHAT S IS, WHERE IT IS DECIDED, AND THE EXACT LOOP

2.1 S is a load option, not a request option

  The pool, the dense cache and the auto chunk are all settled at load: pool sizing at :5777-5806
  (avail_b :5791-5800, slots_per_layer :5802-5806), dense cache keep_b at :5882-5885, auto Tmax
  at :4893-4939. A request-time seam could only spend the ~950 MiB post-load headroom and would
  allocate and free up to 248 MiB per request. So:

    load time   --superchunk N (and NC_SUPERCHUNK) fixes S, clamped to a multiple of the resolved
                Tmax; S == Tmax is allowed and is the identity arm (7.1). S < Tmax is refused. The
                S-wide set is allocated before :5777 and SUBTRACTED from avail_b at :5791-5800, and
                the same subtraction is applied to keep_b (:5882) and to the auto chunk estimator
                (:4893-4939). S is therefore a boot parameter like --chunk.
    request time a small gate in forward_input_impl (:6343) decides whether THIS request uses the
                already-allocated set or falls through to the existing loop (7.1).

2.2 The carrier is 3x wider than Qwen's, which decides VRAM vs host

  The carrier is not one row of D floats. It is d_streams, T x R x H FP32, R=3 (nc_config.hpp:76),
  H = cfg_.dim = 3072 (allocation :4987, default nc_config.hpp:44): 36,864 B per token. Qwen parks
  its carrier in pinned host memory (src/prefill/prefill.cpp:1393-1399) because there it is
  D*4 = 12 KiB per token, copied once per sub-chunk per layer. Here a host carrier would move
  2 x 40 x S x 36 KiB of PCIe per super-chunk: at S=4096, 11.5 GB per super-chunk, 345 GB per 120k
  turn. Not viable. The carrier is VRAM only; if it does not fit, the super-chunk does not run.

2.3 The loop

  forward_input_impl (:6343)
    if (sc_armed() && sc_request_ok(...)) return forward_superchunk(token_ids, emb_bf16, T, ...)
    ... existing while (done < T) loop at :6387, untouched ...

  forward_superchunk (new, about 250 lines):
    const int sub = opts_.max_chunk;   /* sub stays exactly today's chunk (section 5.1) */
    while (done < T) {
      const int S_cur = min(S, T - done);
      const int base  = cur_pos_;      /* the position of row 0, fixed for the whole pass (D5) */
      ensure_kv_mapped(base + S_cur, ...)                          /* once, replaces :6389 */
      prefix_kv.on_trunk_write(base, token_ids + done, S_cur, ckpt) /* once, replaces :6391 */
      for (int c0 = 0; c0 < S_cur; c0 += sub) {
          stage_token_embeddings(token_ids + done + c0, ...) ;
          memcpy d_emb_in ;
          nc_embed_to_wide_streams(d_emb_in, g0.d_streams + (size_t)c0*R*H, ..., sub)  /* D4 */
      }
      for (int gi = 0; gi < n_gpus; ++gi) {                        /* same order as :6441 */
          set device ; if (gi > 0) hand off d_streams rows [0,S_cur) in sub-sized pieces
          for (int b = b0; b < b1; ++b) {
              pass A+B  for c0 in 0..S_cur step sub:               /* today's code, T=sub, offsets */
                  attn read  (streams + c0*R*H)
                  run_gdp_mixer | run_dsa_mixer(pos_start = base + c0)
                  attn write (streams + c0*R*H)
                  ffn read into d_shortcut rows [c0, c0+sub)
                  queue_moe_router(..., row_off = c0)
                  queue_moe_shared  -> d_shared_out rows [c0, c0+sub)
              pass C    one S*K routing copy, one ev_router wait, experts for all S_cur rows
              pass D    for c0: nc_wide_write(streams + c0*R*H, routed + c0*H, shared + c0*H, sub)
          }
      }
      cur_pos_ += S_cur ; done += S_cur ;
      for (int ci = 0; ci < S_cur; ++ci)                            /* R8, see 7.4 */
          active_tokens_.push_back(token_ids ? token_ids[done - S_cur + ci] : -1);
      final norm only when done == T ; d_saved_last_h from row S_cur-1
    }


3. PASS DETAIL

3.1 Pass A: attention at T=sub with an explicit position offset

  Today :6494-6497 passes cur_pos_ (and :6490 for GDP), and cur_pos_ advances only at :6568. If
  every sub-chunk passed cur_pos_, all sub-chunks of a super-chunk would append KV at the same
  positions and overwrite each other. Every sub-chunk therefore passes pos_start = base + c0,
  threaded through the three position-sensitive call sites inside run_dsa_mixer (2553-2641):
    nc_kv_cache_append(..., pos_start, T, ...)                at :2607
    nc_dsa_indexer_topk(..., pos_start + t0, tc, ...)         at :2622 (inside the IDX_TILE loop)
    nc_mqa_attention(..., pos_start, T, ...)                  at :2636
  run_gdp_mixer uses no position value (the recurrence advances st->ssm in order), so GDP only
  needs the sub-chunks to run in ascending order, which they do.

  cur_pos_ is NOT advanced inside a super-chunk. prefix_kv.on_trunk_write marks all S_cur rows
  before any of that layer's KV is written (it must: checkpoints are keyed on absolute positions and
  none may be taken inside a super-chunk). A failure anywhere inside the pass therefore leaves rows
  whose KV is partly written and must poison at base: forward_poisoned = true,
  forward_poison_pos = base, as a failed chunk poisons at :6548-6554. That is a requirement on every
  early return in forward_superchunk.

3.2 Pass B: the router needs a row offset and must not sync per sub-chunk

  queue_moe_router (:2790) writes d_topk_ids at row 0 (:2803-2804), starts the whole T*K device-to-
  host copy (:2817-2821), records ev_router (:2824) and memsets d_latent_accum (:2828) on every
  call; sync_and_dispatch_moe (:2843) waits on ev_router (:2850). single_d2h is T <= 6 only
  (:2800, :488, :2872), so a prefill chunk never takes that path.

  Required:
    - queue_moe_router gains a row_off: d_tids = d_topk_ids + row_off*K, d_twts = d_topk_wts +
      row_off*K, d_latf = d_latent_in_f32 + row_off*L (D3; see 3.5 for that buffer's size), and the
      shortcut_in / ffn_in pointers arrive already offset to the sub-chunk's rows.
    - the copy at :2817-2821 is issued once for the whole S*K block, after the last sub-chunk, and
      ev_router is recorded once after it: one stall at :2850 instead of four.
    - the memset at :2828 becomes one S*L memset before the first sub-chunk.
    - the group tables rebase per batch: grp.tok_offset (:3170-3176) indexes the S-wide d_task_tok,
      and the kernel reads group_tok_ids[grp.tok_offset + m] (nc_kernels.cu:4088 top, :4158 inter).
    - the accumulator index is the S-LOCAL token index: the atomicAdd at nc_kernels.cu:4173-4175 is
      latent_accum[tok * latent_dim + row] with tok = group_tok_ids[grp.tok_offset + m] (:4173), so
      we must write c0 + t there, not the absolute position. d_latent_accum is then S*L floats, read
      once per sub-chunk by the up_proj (:3493 norm, :3494 linear) with row offset c0. Same for CPU and peer
      accumulators.

3.3 Pass C: one expert visit per layer, batched launches

  Each distinct expert is staged once and its rows for all S*K/512 tokens run through the grouped
  kernels. On this box that is the cold path: nc_tc_ok() is hard-false on HIP (:41-47), so
  use_pcie_cold is false (:3092), every non-resident expert goes to plan.cold_pcie (:3143) and runs
  through the ping-pong staging loop at :3380-3460 with nc_mxfp4_experts_gpu_grouped(use_tc=false).

  Group width stays 8 tokens: k_mxfp4_w1_act_grouped holds s_toks[8] and clamps
  (nc_kernels.cu:4006-4011), nc_plan_mxfp4_grouped(shape, tc_ok=false).max_tokens == 8 (pinned by
  nc_unit_test.cpp:1367-1385). An average expert at S=4096 serves about 80 tokens = 10 groups.

  d_moe_inter is indexed by group tok_offset (nc_kernels.cu:4088, :4158) and sized Tmax*K*I at
  :5048 = 1024*10*4096*2 B = 80 MiB. It must NOT grow to S*K*I (320 MiB at S=4096). One group uses
  8*I*2 = 64 KiB, so 80 MiB / 64 KiB = 1,280 groups fit; a launch batch of G_batch = 256 groups uses
  16 MiB. Accumulation stays correct because each down projection atomicAdds into d_latent_accum
  (nc_kernels.cu:4175). One launch per batch of G_batch groups is the adopted granularity.

3.4 Pass D: the wide kernels take no row offset, so the callers must

    nc_wide_write          wrapper :499-512, kernels k_wide_write_v4 :416-464 and k_wide_write
                           :466-497; idx -> t = idx / H4, writes streams[t*3*H], reads update[idx]
    nc_wide_read_rmsnorm   :399-414, k_wide_read_rmsnorm_v4 :353+
    nc_embed_to_wide_streams nc_kernels.cu:261+
    nc_rmsnorm_f32_to_bf16 at :3493, likewise if up_proj ever ran over S rows
  All of them address rows 0..T-1 only, so each call must carry an explicit base pointer:
    nc_wide_write(g.d_streams + (size_t)c0*R*H, g.d_routed_out + (size_t)c0*H,
                  g.d_shared_out + (size_t)c0*H, ..., sub)
    nc_wide_read_rmsnorm(g.d_streams + (size_t)c0*R*H, ..., sub)
    nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams + (size_t)c0*R*H, ..., sub)
  Without that, pass D overwrites rows 0..sub-1 on every sub-chunk and rows 2.. of the super-chunk
  are silently garbage. This is the most likely silent-corruption defect in the change.

3.5 The S-wide set (R4: d_latent_normed dropped, d_latent_in_f32 kept)

  bytes/token  buffer                  note
  36,864   d_streams  R*H*4            exists at Tmax (:4987), grows to S
   6,144   d_shortcut      H*2         pre-mixer highway read for the MoE router; captured before
                                       the attention write changes the streams (ShortcutMoE
                                       invariant, docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md:31)
   6,144   d_shared_out    H*2         shared expert output for the deferred FFN write
   6,144   d_routed_out    H*2         routed sum from pass C
   1,536   d_latent_in     L*2         down_proj result, expert input
   3,072   d_latent_accum  L*4         S-local accumulator (3.2), zeroed once per super-chunk
   3,072   d_latent_in_f32 L*4  (R4)   the router's f32 latent image and the CPU/peer hand-off;
                                       required by the row_off of 3.2, so it IS S-wide even though
                                       the up_proj is not
      40   d_topk_ids       K*4
      40   d_topk_wts       K*4
     320   d_w1/s1/w2/s2_ptrs 4*8*K
      40   d_task_tok       K*4
      40   d_task_wt        K*4
  -------
  63,456 bytes/token = 62.0 KiB/token, VRAM

  R4 in full: revision 2 listed d_latent_normed (L*2 = 1,536 B/token) as S-wide "only if up_proj runs
  once per layer over S rows" while section 3.2 ran the up_proj per sub-chunk. The up_proj stays per
  sub-chunk (:3493 with row offset c0), so d_latent_normed is DROPPED and stays Tmax-sized. The
  converse error was d_latent_in_f32: revision 2 used it with a row offset (d_latf = d_latent_in_f32
  + row_off*L) but never listed it. It is now in the table at 3,072 B/token. Net effect: 64,992 ->
  63,456 B/token (revision 2's table minus 1,536 plus 3,072 is 66,528, so revision 2 was internally
  inconsistent in both directions; 63,456 is the audited figure).

  D10, unchanged: d_w1_ptrs, d_s1_ptrs, d_w2_ptrs, d_s2_ptrs, d_task_tok, d_task_wt, d_groups
  (:5080-5094) and h_groups / h_task_tok / h_topk_* are sized Tmax*K. With S rows the resident task
  count reaches about 0.43*S*K (S=4096: about 17,600 tasks against 10,240 entries), which overflows
  them. Size the routing/task arrays for S*K (the 400 B/token above). d_moe_inter is the exception
  (stays Tmax*K*I, batched per 3.3); d_router_logits (:5040) stays Tmax*E*4 (router runs per
  sub-chunk).

  Deliberately NOT S wide: d_emb_in, d_normed, d_mixer_out, d_ffn_in, d_ffn_out, d_dense_inter,
  d_shared_inter, d_moe_inter, d_router_logits, d_latent_normed, d_latent_cpu_in, every d_gdp_* and
  d_dsa_* scratch, d_idx_topk, d_fp8_deq. The last few are the batched ones: the CPU pool, its output
  ring and d_latent_cpu_in all work one sub-chunk at a time (6.2) and receive the batch row offset
  instead of a bigger allocation. d_gdp_fused is 18,528 x 2 B = 36.2 KiB/token and d_moe_inter
  80 KiB/token: either one at S=4096 would add 144 MiB or 320 MiB on its own.

  --cuda-graph (nc_main.cpp:163) replays T <= 6 decode / verify segments only, so it never applies
  to a prefill pass at any chunk size; state that in the code comment, do not refuse it. The parity
  dumps are the one debug path that needs S-awareness and they are refused (7.1).


4. VRAM COST OF S, AND THE ADMISSION TEST

4.1 The S-wide allocation (62.0 KiB/token)

  S      total bytes       MiB     slot-sets (44.625 MiB)
  1024     64,978,944      62.0      1.39
  2048    129,957,888     123.9      2.78
  4096    259,915,776     247.9      5.55
  8192    519,831,552     495.7     11.11

  R-note: Oracle's review quoted 253.4 MiB at S=4096. From the audited 63,456 B/token,
  63,456 x 4,096 = 259,915,776 B = 247.9 MiB; 253.4 MiB would need 64,872 B/token. The byte figure
  is the audited one and 247.9 MiB is used throughout, which changes the slot-set count from 5.7 to
  5.55 and the expert cost per card from 80 to 78 (4.3).

  N1 unit note, applied to 4.3: one slot-set is ONE expert position in EACH of a card's 14 MoE
  layers, so it holds 14 experts. Every slot-set figure must be multiplied by 14 to become experts
  (5.55 x 14 = 78), not by the K=10 tokens per row. Revision 3's S=1024 row (-14) and S=2048 row
  (-28) used 10 and are corrected to -19.5 -> -20 and -38.9 -> -39 below.

4.2 KV, from the allocation code

  per DSA layer per token, bf16 (default, nc_engine.hpp:60): K head_dim*2 = 512 B, V 512 B, idx_k
  dsa_head_dim*2 = 256 B -> 1,280 B (nc_kv_row_bytes, nc_kernels.cuh:228-235; alloc_dsa_cache
  :1220-1227, one cache per dsa_idx 0..7, nc_config.hpp:38). Eight DSA layers: 10,240 B/token.

    ctx 393216 -> 3,840 MiB total = 480 MiB per DSA layer
    ctx 262144 -> 2,560 MiB total = 320 MiB per DSA layer
    difference 1,280 MiB = 1.25 GiB total, i.e. 640 MiB per card on an even split.

  R5: the per-card figure depends on how the eight DSA layers fall across the block ranges
  (block_start/block_end :4785-4815, pattern from hybrid_layer_pattern nc_config.hpp:104, :383-414,
  dsa_idx at :394 and :561). A 5/3 split against a 4/4 split moves ONE 480 MiB layer at ctx 393216
  (320 MiB at 262144), so the per-card difference is 160 MiB, not "up to 320 MiB" as revision 2 said.
  Read placement_.kv_state_gib (:5107) from the boot line before using the 640 MiB/card figure.

4.3 Admission, corrected (R1)

  Revision 2's table was wrong in its base. 950 MiB is the post-load headroom left above the reserve
  and keep_b, NOT the pool's budget. The pool's budget is the measured residency: 6,216 VRAM expert
  instances x 3.1875 MiB / 2 cards = 9,906 MiB per card = 3,108 instances per card. One slot-set
  (one expert position in each of a card's 14 MoE layers) costs 14 x 3.1875 = 44.625 MiB.

  So every change is a DELTA against a measured base of 3,108 experts per card:

    change                          VRAM/card   slot-sets   experts/card
    ctx 393216 -> 262144              +640 MiB    +14.34      +200.8 -> +201
    reserve 1.0 -> 0.3 GiB            +716.8 MiB  +16.06      +224.9 -> +225
    S-wide set, S=1024                 -62.0 MiB   -1.39       -19.5 -> -20
    S-wide set, S=2048                -123.9 MiB   -2.78       -38.9 -> -39
    S-wide set, S=4096                -247.9 MiB   -5.55       -77.7 -> -78
    S-wide set, S=8192                -495.7 MiB  -11.11      -155.5 -> -156

    configuration                                        experts/card   total (2 cards)
    baseline (measured)                                       3,108           6,216
    + ctx 262144, S=4096               3108+200.8-77.7 =      3,231           6,462
    + ctx, reserve 0.3, S=4096         3108+200.8+224.9-77.7= 3,456           6,912
    + ctx, reserve 0.3, S=2048         3108+200.8+224.9-38.9= 3,495           6,990
    + ctx, reserve 0.3, S=8192         3108+200.8+224.9-155.5=3,378           6,756

  N1 corrections applied: (a) the S=1024 and S=2048 expert cells were computed with 10 per slot-set
  and are now 14 per slot-set (-19.5 and -38.9); (b) reserve 1.0 -> 0.3 GiB is 0.7 x 1024 = 716.8
  MiB, not 700, so it is +16.06 slot-sets = +225 experts per card; (c) consequently the previous
  "3,450 / 6,900" row was about 5 experts low and reads 3,456 / 6,912. Oracle's headline 3,448 /
  6,896 for S=4096 with both changes differs from 3,456 by the rounding of the three terms, which
  is now shown. The "about 419 or 479 experts per card" of revision 2 stays withdrawn: it compared
  an excess-budget figure against a per-card base that does not exist.

  Convention note: the S-wide set is charged GROSS (the whole carrier comes out of the pool budget,
  as it must, because the allocation happens before :5777). Counted incrementally against the
  Tmax-sized buffers that exist today, S=4096 costs 247.9 - 62.0 = 185.9 MiB = 4.17 slot-sets = 58
  experts per card, and the S=4096 row becomes 3,476 / 6,952 (3,456 + the 20-expert difference
  between the gross -78 and the incremental -58). Either way the answer to "does S
  conflict with a packed card" is no, and the operator no longer pays in experts what was thought.

  The three places that would otherwise eat the S room, all load-time:
    :5791-5792  avail_b = free - reserve                     -> subtract S here
    :5793-5796  then min() with vram_experts_cap (if set)
    :5797-5800  then minus the elastic granule (if elastic; refused, 7.1)
    :5882-5885  keep_b  = max(256 MiB, vram_reserve_gib) in the BF16 dense cache   -> add S
    :4893-4939  the auto Tmax estimate from free VRAM                              -> subtract S
  With S explicit, resolve in that order: Tmax first, then S = clamp to a multiple of Tmax, then the
  S-wide allocation, then the pool. The 512 MiB post-load gate (NC_VRAM_HEADROOM_MIN_MIB, launcher
  :50) stays live for every boot; the 300 MB figure is the end goal, not a gate to meet early, and it
  is a separate leg with operator sign-off (9).


5. INVARIANTS AND EQUIVALENCE

5.1 What is identical, and why sub = max_chunk carries it

  - Attention, indexer and sparse selection run with T = sub = max_chunk, the same shape as today.
    The indexer grid is (max_kv+7)/8 x T (nc_kernels.cu:2720+) and k_dsa_radix_topk runs one block
    per row (:2872-2924); rocBLAS picks tiles by shape. Keeping the shape is what makes the DSA path
    bit-identical rather than merely close - a wider attention call risks flipping a top-k tie,
    which is a much larger numeric jump than rounding.
  - GDP: recurrence and conv states advance per layer in positional order; the same sub-chunks in
    the same order leave the trajectory unchanged (:5148-5156 hold the per-layer state).
  - Wide residual writes are row-local once given the base pointer (3.4).
  - Every embed / norm / mixer / FFN call inside a pass has the same arguments and the same T.
  - The routed expert arithmetic per token is the same kernel, the same bytes, the same 8-token
    group width.

5.2 What cannot be identical

  - The routed sum is already an atomic accumulation in the baseline: nc_kernels.cu:4175, :4569-4578,
    :4661 all atomicAdd into latent_accum. The baseline itself therefore has no cross-run
    determinism guarantee on that accumulator.
  - Hence a within-S temp-0 sha check is NOT stronger than the baseline's own status. Run it on the
    baseline first. If the baseline fails, that is pre-existing mechanics, not a super-chunk bug, and
    must be reported as such. If the baseline passes and the arm fails, the difference is
    attributable.
  - Across different S the last bits cannot match by construction: the group count and row contents
    change. Qwen's header says the same, and lists two sources: the experts' sum order and "the MMQ
    products run on other row groupings" (src/prefill/prefill.cpp:7567-7569). This design removes the
    second by holding sub = max_chunk, leaving only the atomic order. That is a real advantage and
    must be stated as "one of their two sources is avoided", not as bit-identity.
  - Qwen's measured gate (docs/release-notes-0.2.7.md:20: KL 0.0007-0.009, same top choice, needles
    12/12) is 2x RTX A4000 on CUDA. Evidence that the class of change is benign; NOT evidence about
    gfx906, and never quoted as one.

5.3 Checks, in order

  1. baseline, temp 0, two warm runs, same prompt: byte-identical logits? Record it. If no, stop and
     report (5.2); nothing below can then be attributed to the super-chunk.
  2. super-chunk at S = Tmax (the identity arm, 7.1), temp 0, two warm runs: byte-identical logits
     against step 1's status. This arm is also the sharpest test of 3.4 / 3.1 / 3.2 / 3.5, because
     any missed base offset or pos_start shows up as rows 2..4 differing from a bit-identical
     expectation.
  3. S=2*Tmax and S=4*Tmax: same greedy tokens, max |dlogit|, KL, first-token probabilities.
  4. needle set 12/12 at baseline and at the arm.
  5. the suite of 7.4 green.
  6. only then a tok/s number, with its memory cost (per-leg max_rss, min avail, VmHWM, VRAM peak).


6. THE COLD-EXPERT POOL AND THE PROMOTE / COPY STREAM

6.1 The two residency configurations, corrected (R2)

  Revision 2's promote-0 row put 222 in "streamed" and omitted the streamed set entirely. Revision 3
  replaced it with arithmetic, which N2 rejects: promote=0 was then actually booted in W1, so both
  rows are measured now.

    configuration           VRAM-resident   host arena only   streamed   boot
    promote=3 (b1_control)  6,216 (222/l)   3,339 (119/l)     4,781 (171/l)  b1_control_engine.log:11
      of the VRAM-resident, 2,541 (91/l) are promoted host copies
    promote=0 (b6)          6,636 (237/l)   5,897 (211/l)     1,803 (64/l)   b6_promote0_1024_engine.log:8

  Promote=0 differs from "no promotions" in a second way that the arithmetic row missed: static
  mode does not make the duplicate host copy of a VRAM-pinned expert at all, so the promoted-copy
  set does not "return to the arena". load_moe_experts_placed streams a VRAM-pinned MXFP4 expert
  straight to VRAM with zero duplicate host RAM copy when promote_thresh == 0 (nc_engine.cu:1727-1730),
  and the host file vector is skipped entirely, skip_hfv true when promote_thresh <= 0
  (:5835-5837). That is why b6 shows "vram copies 0/0" while its three categories still add up:
  6,636 VRAM-resident + 5,897 host-arena-only + 1,803 streamed = 14,336.

  Do not compare that 6,636 against b1's 6,216: those boots differ in ctx and in host budget as well
  as in the flag. The same-ctx comparison is b5a (ctx 262144, promote 3, 4,312 VRAM experts,
  b5a_ctx262144_engine.log:8) against b6 (same ctx, promote 0, 6,636), a +2,324 difference in the
  same direction, and even that pair differs in host budget (16.15 vs 18.36 GiB), which N2 names as
  the confound: b6 ran with --host-experts-gb 22 against a host budget of 18.36 GiB while b1 measured
  20.00 / 20.00 GiB. So the residency split is not a clean function of the promote flag alone, and no
  single-expert-count claim may be made across boots (R11).

  Revision 2's "8120 = 512x28 - 2216 exempt" stays withdrawn; 8,120 is the promote=3 host-resident
  total (arena 3,339 + streamed 4,781) and promote=0 differs from it.

  The measurement that matters is promote=3, the standing configuration. Keep promote=3 on both
  control and arm, and run a separate promote-0 control pair rather than mixing them.

6.2 The CPU pool stays Tmax-sized (D7, unchanged)

  CpuMxfp4Pool's buffers resize from n_tokens (nc_cpu_mxfp4.cpp:1059-1061): inter_buf_ =
  total_group_tokens * I * 4, tls_out_ = num_threads * n_tokens * L * 4, plus sk_x_q8_ / kq_x_q8_ /
  kq_inter_q8_. The ledger charges them once at load as nc_host_cpu_pool_bytes(Tmax, K, L, I, cpu_thr)
  (:5737). At Tmax=1024 with 9 threads (the operator's measured 9) that is about 196 MiB; at S=4096
  it would be about 784 MiB, a 588 MiB unbudgeted growth and a direct W4 (MemAvailable floor) risk.
  So the pool keeps Tmax buffers and is called once per sub-chunk batch. Consequence for the ring,
  which the earlier draft stated wrongly: because the pool works one batch of sub rows at a time, the
  pinned ring does NOT go to S. h_latent_cpu_ring[4] is consumed at :3315 with the batch's T
  (:3323-3326 pass T to start_groups_async) and d_latent_cpu_in is copied and added per batch
  (:3485-3489, T*L floats). Both stay Tmax-sized, and the add gets the batch's row offset
  (d_latent_accum + c0*L) exactly like every other wide call in 3.4. The same holds for the peer
  hand-off (not used: peer refused, 7.1).

  Pinned host, S wide, charged to host_budget (the full Tmax*K routing set of :5070-5080 with only
  the arrays that must span S enlarged):
    h_latent_in   L*4              3,072
    h_topk_ids    K*4                 40
    h_topk_wts    K*4                 40
    h_w1/s1/w2/s2_ptrs (T)>8*K       320
    h_task_tok    K*4                 40
    h_task_wt     K*4                 40
    h_groups      sizeof(GpuExpertGroup)=40 B x K   400
    -------
    3,952 B/token -> at S=4096: 16,187,392 B = 15.4 MiB total, i.e. +11.6 MiB over the
    Tmax-sized 3.86 MiB.
    (R7 correction: revision 3 charged 15,440 B/token / 60.3 MiB by folding in the 12,288 B/token
    CPU ring, which 6.2 itself keeps batched; and it omitted the 320 + 40 + 40 + 400 B/token of
    pointer and task arrays. Both errors are fixed here.)

6.3 Promote and the copy stream: cadence unchanged

  The heat-decay block at :2879-2884 sits inside `T <= GpuCtx::SINGLE_D2H_MAX_T`, i.e. T <= 6, so it
  never runs during a prefill at any chunk size and S does not touch it. What changes is only the
  promotion block at :3037-3058, which runs once per layer per visit: four chunk-major visits become
  one, so the cap (MAX_PROMO_BATCH = 6, :370) applies once per layer per super-chunk with 4x the hit
  evidence per candidate. The candidate rule (T >= 32 in that block) stays true for S*K, and the
  victim choice (:3499-3516, safe_ts_cap = pre_chunk_lru) is unchanged. Record the outcome in the A/B
  as a side effect.

  g.copy_stream is shared by the cold staging H2D copies (:3427-3434) and the promotion copies
  (:3534-3536).
  Both keep their event ordering; the stream is busier per layer while g.stream works the S block.


7. SEAM, FLAGS, ROLLBACK, TESTS

7.1 Refusal lists (R6 applied)

  Load time (refused outright):
    S < Tmax, or S not a multiple of Tmax. S == Tmax is ALLOWED: it is the identity arm of 5.3
      step 2, the sharpest test of the base offsets (3.4), the pos_start (3.1), the row_off (3.2)
      and the carrier table (3.5), and it must stay reachable. Revision 2 refused S <= Tmax, which
      made its own step 3 unreachable.
    opts_.elastic              KV <-> expert borrowing has no room for the S-wide set
    impl_->peer.active()       the asymmetric peer expert tier has no layer-major form. This single
      test covers --peer-device and --peer-auto alike: --peer-auto only does anything when
      opts.peer_device >= 0 (nc_main.cpp:1089), so testing peer_device alone would be
      equivalent but narrower to read. (Revision 2 claimed the peer_device test "misses --peer-auto";
      that was wrong and is corrected here.)
    opts_.load_mtp             MTP KV population is chunk-boundary keyed (:6595-6616)
    opts_.lookup_min_match > 0 suffix drafter tables are charged and used per chunk (:5739, :5930,
      :6692)
    opts_.dflash2_draft_probe  probe history is a 6-row bracket (:5148, :4684)
    opts_.capture_dflash2_taps / dflash2_dir   one forward must be one chunk (7.2)
    the S-wide set does not fit after 4.3's subtraction (print the MiB)

  Request time (fall through to the chunk-major loop, one printed reason, once per reason):
    T < S                      a prompt shorter than one super-chunk
    an image segment           a request split into token and embedding forwards
                               (nc_http_server.hpp:672-701) must not span a super-chunk
    !dump_taps_dir.empty()     parity dumps are per chunk
    stale cold staging: g.cold_stage_slots == 0 while an expert is non-resident would refuse at
                               :3188 anyway; surface it here with that text instead of failing
                               mid-pass
    should_stop() / cancellation hook

7.2 Tap capture and the chunk seam

  nc_prefill_chunk.hpp's contract is one forward == one chunk while capture is on
  (nc_dflash2_tap_forward_request_ok at :6349; the tap ring is overwritten by the next forward). A
  super-chunk would capture only its last sub-chunk's taps, so capture is a load-time refusal.

7.3 Flag and log line

  NcEngineOpts::superchunk_tokens = 0   /* 0 = off; else S, a multiple of the resolved Tmax */
  CLI   --superchunk N (nc_main.cpp, next to --chunk at :909)  and --superchunk 0
  env   NC_SUPERCHUNK read by the launcher (journal/start_dflash2_probe_window_20261227.sh:40
        pattern: the launcher turns env into the flag). The engine does not read NC_CHUNK today and
        should not start reading NC_* here, so one place decides.
  one greppable boot line:
    [nc] super-chunk: S=4096 sub=1024 (4 sub-chunks), carrier 63,456 B/token = 247.9 MiB,
        -5.55 slot-sets (-78 experts/card); 3,108 -> 3,456 experts/card with ctx 262144 and reserve 0.3

7.4 Tests that must stay green (R8), and one engine bookkeeping site

  engine/src/nemochonk/pack/CMakeLists.txt (nemochonk_add_test, function :290-312):
    :319 test_mixers_gdp_and_dsa_mqa
    :322 test_engine_c1_c8_parity      C1 == C8 bitwise over multi-chunk prefill, plus
                                       forward_naive_fp32_oracle parity (header lines 1-17)
    :323 test_tier1_accelerators
    :324 test_tier2_tekken_sam_grammar
    :325 test_tier3_ep_multigpu        the two-card hand-off
  engine/CMakeLists.txt:
    :1640 test_prefill_chunk           the caller-side chunk loop equals the engine's own slicing
    :1653 test_host_expert_budget      the ledger charge (the S pinned rows must be charged)
  nc_unit_test.cpp:1367-1385 pins the 8-token group cap on gfx906; :2234-2235 pins
  nc_host_cpu_pool_bytes.
  Any new CLI flag: tests/terminal (pytest).

  R8 also names a bookkeeping site that is not a test: active_tokens_ (:6627). The chunk loop pushes
  its chunk's tokens after cur_pos_ += chunk (:6626-6628), and the prefix-cache fast path checks
  (int)active_tokens_.size() == cur_pos_ and compares token by token (:6152-6153). A super-chunk must
  therefore push all S_cur tokens after cur_pos_ += S_cur (2.3), or every later lookup sees a size
  mismatch and the cache silently degrades to the slow path. Missing this is not a wrong answer, it
  is a lost optimisation that would be mistaken for the super-chunk being worthless.

  Build and validation are assigned by the orchestrator only. Per AGENTS.md the gfx906 recipe is the
  reconfigure at its top (PATH=/opt/rocm-6.1.0/bin, HIP arch gfx906, the mandatory
  -DCMAKE_HIP_FLAGS), and any binary is checked with ldd on the production library path
  (LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib) before it is booted.

7.5 Rollback

  Flag absent: no allocation, no branch, no log line - byte-identical to HEAD 478a4f1358. Because S is
  a load option, rollback also restores the exact expert packing of the previous boot, which a
  request-time option could not do.


8. WHAT S IS WORTH

8.1 The saturation model, and why the Qwen argument is withdrawn (R3)

  A 1/S model assumes a fixed streamed set per chunk. It is not fixed: at a bigger S the same expert
  is routed by more tokens, so the count of DISTINCT experts per layer per visit saturates,

    D(S) = sum over e of (1 - (1 - p_e)^S)

  Fitted to the measured 49.4 distinct streamed experts per layer per chunk (171 streamed experts
  over 79 chunks against the storage figure):

    S      D(S) distinct/layer   multiplier vs S=1024   bytes/token (4.30 MB basis)
    1024   49.4                  1.00x                  4.30 MB (measured, 8k leg)
    2048   54.5                  1.81x                  2.38 MB
    4096   59.6                  3.32x                  1.30 MB
    8192   64.7                  6.11x                  0.70 MB

  R3: revision 2 tried to corroborate this with Qwen's numbers by calling 141.8 -> 27.7 s "5.12x wall
  for a 4x ratio, far below 1/S". That was a misreading in both directions. The release note says
  "once per 8,192 tokens" (docs/release-notes-0.2.7.md:20), and the two constants are
  kLmDefaultTokens = 8192 (src/prefill/prefill.cpp:7610) and kLmDefaultOnTokens = 32768 (:7612, not
  :7660). So the Qwen ratio IS 4x (32K super-chunk against an 8K chunk) for 5.12x wall, i.e. slightly
  BETTER than linear, and it says nothing either way about saturation. The Qwen corroboration is
  withdrawn. The model above stands on the distinct-expert arithmetic alone, its exponential tail is
  unconfirmed, and leg C1 must measure D(S) directly (distinct expert ids per layer per super-chunk
  from the engine log).

8.2 W1 so far, with the confound named (R9)

  W1 legs, one binary, config only:

    boot  config                            leg    tok/s   bytes/token
    b1    chunk 1024 control                8k a   52.4    9.43 MB
    b1    chunk 1024 control                8k b   66.3    (same boot, same config)
    b1    chunk 1024 control                16k    67.4
    b1    chunk 1024 control                32k    73.6    6.41 MB
    b2    chunk 2048                        8k     65.4
    b2    chunk 2048                        16k    75.2    5.34 MB
    b3    chunk 4096                        8k     77.2    4.50 MB
    b3    chunk 4096                        16k    89.6    3.64 MB (read 330-480 MiB/s)
    b4    chunk 8192                        8k     84.5    3.28 MB
    b5    ctx 262144 + chunk 8192           8k     87.7
    b5    ctx 262144 + chunk 8192           16k   105.0    2.42 MB
    b6    ctx 262144 + chunk 1024, promote 0 8k    63.8    3.87 MB
    b6    ctx 262144 + chunk 1024, promote 0 16k   64.0    3.39 MB  (same boot as the 8k leg)
    b7    ctx 262144 + chunk 8192, promote 0 8k    78.8    2.48 MB
    b7    ctx 262144 + chunk 8192, promote 0 16k   82.7    1.91 MB

  N3: the "promote-0 boot in progress" note is stale and replaced by the two b6 legs above. b6 is a
  same-boot pair (8,226 and 16,418 prompt tokens, one engine pid 2224605), so 63.8 -> 64.0 is a valid
  same-boot comparison and it is the cleanest promote-0 statement available: at chunk 1024 and ctx
  262144, doubling the prompt from 8k to 16k buys 0.3 percent of throughput and cuts bytes/token only
  3.87 -> 3.39. Its residency is the promote=0 line of 6.1 (6,636 / 5,897 / 1,803, host arena
  18.36 GiB), so it is NOT comparable to b1's chunk-1024 legs in a cross-boot sense.

  The promote-0 vs promote=3 contrast at the same chunk and depth is worth noting for the ranking,
  with the residency caveat attached: chunk 1024 at 16k reads 64.0 (b6, promote 0) against 67.4
  (b1, promote 3), and chunk 8192 at 16k reads 82.7 (b7) against 105.0 (b5). Promote=3 is faster in
  both pairs, so promotion is not the thing to switch off to gain throughput.

  R9, the confound that must be stated with every one of these: the legs are separate boots and the
  boots did NOT hold the same residency. Measured per boot: b2 5,894 VRAM / 5,081 streamed / host
  arena 18.00 GiB; b3 5,222 / 5,638 / 17.38 GiB; b4 3,906 / 6,732 / 16.15 GiB. A boot with fewer
  VRAM slots streams more experts per chunk, so "bytes/token" here mixes the chunk change with a
  changed pool split. The within-boot spread is the proof: b1's two 8k legs, same config, read 52.4
  and 66.3 tok/s - a 1.27x spread that EXCEEDS the whole 1024 -> 2048 effect (66.3 -> 65.4, i.e.
  0.99x, comparing the same-boot leg rather than the cross-boot 52.4 -> 65.4).

  Consequences for the argument, and for the design:
    - No chunk-size claim may be made from cross-boot legs alone. Compare same-boot pairs, or pin
      --vram-experts-gb / --host-experts-gb to hold the split fixed across boots.
    - The one trend that survives the confound is bytes/token at fixed chunk falling with depth
      (chunk 1024: 9.43 MB at 8k, 6.41 MB at 32k) and bytes/token falling with chunk at fixed depth
      (16k: 6.41 -> 5.34 -> 3.64 MB for 1024 / 2048 / 4096), because those are ratios of a large
      read against a large token count rather than tok/s across varying residency.
    - The ctx 262144 + chunk 8192 leg (105.0 tok/s, 2.42 MB/token) is the current best and shows the
      ctx change alone is worth real throughput, which is why ctx 262144 is its own leg (9).

8.3 What S alone would be worth

    S      expert bytes/token   predicted tok/s at 120k   note
    1024   4.30 MB (measured)   about 75 (80k anchor)     unmeasured at 120k
    2048   2.38 MB              95-115                    -2.78 slot-sets (-39 experts/card)
    4096   1.30 MB              130-175                   -5.55 slot-sets (-78 experts/card)
    8192   0.70 MB              170-240                   -11.11 slot-sets (-156 experts/card)

  Super-chunk alone does not reach 400. By the saturation model it lands in the 130-175 region at
  S=4096. The remaining gap needs the non-read levers: parallel expert I/O (priority 1, which raises
  the read ceiling for every S), the dp4a branch, the dense BF16/F32 cache, and finally cross-card
  pipelining of super-chunks (9, deferred).

8.4 Priority

  The read rate (353 MiB/s in the profile window, 330-480 MiB/s in the W1 chunk-4096 legs) is the
  ceiling every arm sits under. A super-chunk reduces bytes; it cannot raise MiB/s. Parallel expert
  pread / prefetch is the priority-1 code change, this note is priority-2, and neither is built
  before (a) the W1 chunk sweep completes and (b) the rchar / read_bytes split is measured, because
  that split decides whether storage, host memcpy or PCIe H2D is the term to attack.


9. WHERE SUPER-CHUNK STOPS

  Not addressed by S: the depth term at 120k (the indexer score pass plus top-2048 out of 114,688
  rows in one pinned regime block; 120,000 - 114,688 = 5,312 rows in the third), the dense trunk's
  GEMM rate on gfx906 (no dp4a branch, 393 dequant linears per chunk), decode (T=1, S has no effect),
  and the idle card: the two cards still run 0..19 then 20..39 sequentially (:6462). Cross-card
  pipelining of super-chunk i+1 on card 0 against card i on card 1 is the natural next step - Qwen
  does it on a layer split (src/prefill/prefill.cpp:8883-8908) - and Oracle has deferred it out of
  v1.

  Also deferred out of v1 by Oracle: no even-split tail (the tails 1,216 / 1,216 / 5,312 are all at
  or above wy_min_t = 512, and run_gdp_mixer's WY gate at :2719-2723 keeps the WY route), no
  promote-0 arm mixed into the promote=3 arm, and ctx 262144 and the 300 MB reserve are separate
  boots with operator sign-off, the 512 MiB post-load gate staying live throughout.


10. RISKS

  R1  Atomic re-association in the routed sum, which the baseline already has (5.2). Gate on tokens
      plus KL; a baseline within-S sha failure is pre-existing, not this change.
  R2  A missed base pointer in pass D or pass A (nc_wide_write / nc_wide_read_rmsnorm /
      nc_embed_to_wide_streams, or the pos_start of the KV append) silently corrupts rows 2.. of
      every super-chunk while row 1 looks right. Mitigation: the S == Tmax identity arm (5.3 step 2)
      reproduces the baseline bit-for-bit or the change is wrong.
  R3  Task-array overflow if the S*K sizing is missed: about 17,600 tasks against 10,240 entries at
      S=4096. Size for S*K and assert ceil(0.43*S*K) <= allocated entries at startup.
  R4  A short tail under 512 rows falls to the sequential GDP recurrence (:2719-2723), a different
      reduction. The pinned 120k blocks have tails 1,216 / 1,216 / 5,312 so no even-split is needed,
      but a caller's shorter prompt can still produce a sub-512 tail; refuse a super-chunk under
      wy_min_t.
  R5  VRAM: S is charged against the pool (4.3), so the loss is experts, not headroom. The 512 MiB
      gate stays; the 300 MB target is a separate leg.
  R6  Host budget: +3,952 B/token pinned (11.6 MiB delta at S=4096) must be charged, and the CPU
      pool and its output ring must stay Tmax-sized and batched (6.2) or the W4 floor abort
      returns with a ~588 MiB growth at S=4096.
  R7  Prefix cache: on_trunk_write marks S rows before their KV exists, so every early return in
      forward_superchunk must poison at base (3.1). active_tokens_ must be filled for all S_cur rows
      (7.4), or the prefix-cache fast path silently stops matching.
  R8  --elastic, peer, MTP, lookup, probe, taps are load-time refusals, not half-support (7.1).
  R9  4.30 MB/token is a storage figure; the engine may move more through the host. A speed claim
      without the rchar / read_bytes split is not attributable.
  R10 gfx906 has no WMMA grouped MXFP4 path, so an expert's rows still run in 8-token groups. A wider
      group kernel (16 or 32 tokens) is the compute-side twin of this change, outside this design,
      and is where the remaining compute cost sits.
  R11 Boot-to-boot residency varies (8.2): a leg's tok/s and bytes/token are not comparable to
      another boot's unless the pool split is pinned or the comparison is same-boot.

11. OPEN QUESTIONS FOR ORACLE

  Q1  Which bound do we optimise: NVMe storage (353 MiB/s), host memcpy out of the arena, or PCIe
      H2D? Super-chunk divides all three but its value differs by up to 3x between them.
  Q2  Is the C1 distinct-expert count D(S) the gate for proceeding, and is 130-175 tok/s at S=4096
      (8.3) worth the change given priority-1 parallel I/O may raise the ceiling without it?
  Q3  Should the S*K routing/task arrays replace the Tmax*K ones, or be a separate S-sized set so the
      chunk-major path's layout is provably untouched?
  Q4  Promote=3 on both arms plus a separate promote-0 pair: how many legs is that worth in one
      window, against boot cost and the 1.27x within-boot spread of 8.2?
  Q5  Does the operator want S=4096 at ctx 262144 in the same window as the chunk sweep, or after,
      given both consume the same VRAM budget and cannot be attributed in one boot?
  Q6  Should every future leg pin --vram-experts-gb / --host-experts-gb (R11), accepting that this
      changes the standing regime, or should comparisons be restricted to same-boot pairs?

12. CITATIONS CHECKED BY REVISION 3, AND THE N1..N5 CORRECTIONS

  HEAD 478a4f1358. Baseline pool 6,216 VRAM instances (window_summary.txt) = 3,108/card; one
  slot-set = 14 MoE layers x 3.1875 MiB = 44.625 MiB. 14.88 GiB / 4,781 = 3.1875 MiB per blob.
  ctx 393216 -> 3,840 MiB KV, 480 MiB per DSA layer; ctx 262144 -> 2,560 MiB, 320 MiB per layer;
  per-card difference between a 5/3 and a 4/4 DSA split is 160 MiB (was "up to 320").
  S-wide set 63,456 B/token after dropping d_latent_normed (1,536) and adding d_latent_in_f32
  (3,072); 247.9 MiB at S=4096 by 63,456 x 4,096 = 259,915,776 B.
  Pinned S-wide 3,952 B/token (h_latent_in, h_topk ids/wts, the four pointer arrays, h_task_tok,
  h_task_wt, h_groups); 3,952 x 4,096 = 16,187,392 B = 15.4 MiB, +11.6 MiB over Tmax-sized. The
  CPU output ring and d_latent_cpu_in stay Tmax because the pool is batched per sub-chunk (:3315,
  :3485-3489).
  kLmDefaultTokens = 8192 src/prefill/prefill.cpp:7610, kLmDefaultOnTokens = 32768 at :7612.
  Qwen gate: "once per 8,192 tokens" docs/release-notes-0.2.7.md:20; ratio 4x, 5.12x wall.
  pack/CMakeLists.txt: :319 mixers, :322 c1_c8_parity, :323 tier1, :324 tier2, :325 tier3
  (function :290-312). engine/CMakeLists.txt:1640 test_prefill_chunk, :1653
  test_host_expert_budget.
  active_tokens_ push :6626-6628; prefix-cache check :6152-6153; forward_poisoned :6548-6554.
  --peer-auto requires opts.peer_device >= 0 (nc_main.cpp:1089), so impl_->peer.active()
  covers every peer configuration.
  d_latent_in_f32 allocated Tmax*L at :5044; today used at :2805 and copied at :2820. The super-chunk
  adds a row_off to both, which is why it is in the S-wide table.
  d_moe_inter Tmax*K*I at :5048 = 80 MiB; one group 8*I*2 = 64 KiB; 1,280 groups; G_batch 256 = 16 MiB.
  Two prefill trees differ: src/prefill/prefill.cpp gates HIP off unless STRATA_LM_HIP=1 (:7640),
  engine/src/prefill/prefill.cpp defaults layer-major ON for HIP (:10936); the release note's gfx906
  statement ("One card, Radeon and the approximate-read mode keep the old path",
  docs/release-notes-0.2.7.md:20) agrees with src/. Every Qwen citation in this note is to src/.
  The launcher sets CHUNK from NC_CHUNK and passes --chunk
  (journal/start_dflash2_probe_window_20261227.sh:40); the engine does not read NC_CHUNK.
  Heat decay :2879-2884 is T <= 6 only.
  CPU pool buffers nc_cpu_mxfp4.cpp:1059-1061; ledger charge nc_host_cpu_pool_bytes
  (nc_host_expert_budget.hpp:210) at :5737; calls start_groups_async :3318, wait_groups_async :3476,
  synchronous run_groups :3482.

  N1..N5 corrections applied in this revision:
    N1  one slot-set = 14 experts (14 MoE layers per card), so S=1024 is -19.5 -> -20 and S=2048 is
        -38.9 -> -39 (revision 3 used 10); reserve 1.0 -> 0.3 GiB is 716.8 MiB = +16.06 slot-sets =
        +225/card, not 700 MiB / +220; the S=4096 row reads 3,456 / 6,912 and the incremental
        convention row 3,476 / 6,952.
    N2  6.1 promote=0 row is now the measured b6_promote0_1024 boot (6,636 VRAM / 5,897 host arena /
        1,803 streamed, vram copies 0/0, host arena 18.36 GiB), replacing the arithmetic row
        (6,216 / 5,878 / 2,242); static mode skips the VRAM host copy (nc_engine.cu:1727-1730,
        skip_hfv :5835-5837); --host-experts-gb 22 / 18.36 GiB named as the confound.
    N3  the stale "promote-0 boot in progress" line is replaced by l6a_8k 63.8 tok/s / 3.87 MB/tok
        and l6b_16k 64.0 / 3.39 MB/tok (same boot b6, chunk 1024, ctx 262144, promote 0), plus the
        b7 promote-0 chunk-8192 pair 78.8 / 82.7.
    N4  pass-A citations: nc_kv_cache_append :2607, nc_dsa_indexer_topk :2622, nc_mqa_attention
        :2636 (revision 3 had :2601 / :2620 / :2634).
    N5  avail_b :5791-5792, cap :5793-5796, elastic :5797-5800; cold H2D copies :3427-3434 and
        promotion copies :3534-3536; Qwen comment src/prefill/prefill.cpp:7567-7569; --peer-auto
        condition nc_main.cpp:1089; up_proj norm :3493 and linear :3494.
    minor  d_latent_in_f32 wording: today used at :2805 and copied at :2820, the super-chunk adds
        the row_off.

13. NOT TESTED / NOT DONE

  Nothing was built, booted, profiled or measured for this note. Every figure is read out of the code
  at the cited line, quoted from
  out/nemochonk_window_20261228_80k_infill_1024_decode/window_summary.txt,
  journal/nemochonk_prefill_bundled_window_plan_20261229.md section 3, the W1 legs listed in 8.2, or
  labelled a planning estimate. 120k prefill has never been measured on this box; the 1,604 s
  baseline is arithmetic from the 80k leg. The 63,456 B/token carrier is computed from the
  allocation lines (:4987, :5043-5048, :5080-5094) and nc_config.hpp defaults, not from a
  cudaMemGetInfo delta at S. The D(S) saturation model is a fit whose tail is unconfirmed and whose
  Qwen corroboration has been withdrawn (8.1).