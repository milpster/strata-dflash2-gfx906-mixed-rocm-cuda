Layer-major super-chunk prefill, implementation record (2026-12-29)

Status: implemented, compile-checked, NOT built, NOT booted, NOT measured, NOT committed (Oracle gate).
Spec: journal/nemochonk_layer_major_superchunk_prefill_design_20261229.md revision 4 (approved).
Branch: nemochonk-merge, working tree on HEAD 88f0c03a30.

Oracle review round 1: NOT APPROVED on three blocking defects (all static). All three are fixed; see
section 10. Oracle review round 2: the three confirmed fixed, one blocking defect left (the pinned
h_sc_groups batch rewritten under its own in-flight H2D); fixed and compiled clean in this revision, see
section 11. Oracle review round 3: ev_sc_groups verified passing, the bridge drain still ordered wrong
(its sync sat after the overwrite); fixed in section 12. Line numbers below are from this revision (they
moved with every fix).

1. What the flag is
   --superchunk N, or NC_SUPERCHUNK=N when the flag is absent. 0 = off (default). S is fixed at load
   because it sizes VRAM allocated before the expert pool. S must be a whole multiple of the resolved
   chunk and at least it; S == chunk is the identity arm. A prompt shorter than S, an embedding
   forward or a tap dump falls back to the chunk-major loop for that request, saying why once per
   distinct reason (nc_engine.cu:7072-7093).

2. Files and sites
   nc_engine.hpp:38-42   NcEngineOpts::superchunk_tokens
   nc_engine.hpp:472-476 NcEngine::forward_superchunk declaration
   nc_main.cpp:138-145   usage text
   nc_main.cpp:878       superchunk_given flag
   nc_main.cpp:918-931   --superchunk parse (negative or non-numeric = exit 2)
   nc_main.cpp:1099-1113 NC_SUPERCHUNK fallback, read only when the flag is absent

   nc_engine.cu:68-76    nc_superchunk_row_bytes: carrier bytes per token, computed from the real
                         allocation list rather than the note's table
   nc_engine.cu:80-83    nc_superchunk_bytes: the same, times S and the card count
   nc_engine.cu:2425-2434 Impl: sc_tokens (2427), sc_row_cap (2431), sc_cold_rows (2434)
   nc_engine.cu:678-682  GpuCtx: SC_GROUP_BATCH = 256 (680), d_sc_groups, h_sc_groups
   nc_engine.cu:720-726  GpuCtx: ev_h2d_groups (chunk-major) and ev_sc_groups + sc_groups_pending
                         (super-chunk), the two pinned group-staging guards; 825-826 destroys the second
   nc_engine.cu:2896-2899 MoeDispatchPlan::cpu_windows (one group list per sub-chunk window)
   nc_engine.cu:2932-2935 queue_moe_router gains superchunk_row and superchunk_defer
   nc_engine.cu:2952-2967 the router writes at row_off in the S-wide top-k, f32-latent and bf16-latent
                         arrays; the single-D2H packet is never taken with a row offset
   nc_engine.cu:2989-3001 commit_moe_router_superchunk: one S*K D2H pair, one S*L latent D2H, one
                         ev_router record, one S*L accumulator memset for the whole visit
   nc_engine.cu:3019-3041 sync_and_dispatch_moe gains sc_rows/row_off/sc_sub and per-window CPU lists
   nc_engine.cu:3274-3280 group emission capped at sc_row_cap rows when sc_rows > 0 (resident path)
   nc_engine.cu:3361-3389 CPU bucket emission, one window list per sub-chunk, window-local token ids
   nc_engine.cu:3417-3418 a layer-major call never uploads the whole-visit group table
   nc_engine.cu:3586-3630 launch_superchunk_experts: one expert launch of a visit, groups rebased to
                         the batch, token ids S-local, K-quant quantize once per visit; drains
                         ev_sc_groups before rewriting h_sc_groups (3597-3600) and records it on the
                         d_sc_groups copy alone (3611)
   nc_engine.cu:3635-3838 finish_moe_routed_superchunk: resident batches (3655-3679), streamed experts
                         one staging per expert (3683-3797), per-window CPU pool (3799-3826),
                         per-sub-chunk up_proj and promotions (3828-3837)
   nc_engine.cu:3846-3855 finish_moe_routed takes sc_rows and delegates; the non-sc body is unchanged
   nc_engine.cu:4042-4105 the promotion body, extracted into launch_moe_promotions
   nc_engine.cu:5473    the auto-chunk estimate adds the carrier to model_bytes
   nc_engine.cu:5509-5578 S validation and every load refusal, then sc_cold_rows = sc_row_cap (5578)
   nc_engine.cu:5630-5752 S-wide VRAM carriers, sT-sized pinned host set, sT-sized pinned charge,
                         h_sc_groups and its ev_sc_groups (5748-5752)
   nc_engine.cu:5768-5790 carrier-fit refusal and the one boot line per card (5786)
   nc_engine.cu:7072-7093 request gate in forward_input_impl
   nc_engine.cu:7401-7650 NcEngine::forward_superchunk


3. Buffers that grow to S (per card), as implemented
   d_streams, d_shortcut, d_shared_out, d_routed_out, d_topk_ids, d_topk_wts, d_latent_in,
   d_latent_in_f32, d_latent_accum, d_w1/s1/w2/s2_ptrs, d_task_tok, d_task_wt, d_groups, plus the
   matching pinned host set and the per-visit group batch (d_sc_groups / h_sc_groups, 256 entries).
   Still chunk-sized on purpose: d_emb_in, d_normed, d_mixer_out, d_ffn_in, d_ffn_out, d_dense_inter,
   d_shared_inter, d_router_logits, d_moe_inter, the three K-quant images, d_latent_normed,
   d_latent_cpu_in, the CPU ring, h_latent_cpu, h_emb_stage and h_streams_bridge. The last two are
   reused across the sub-chunk pieces of one visit, so each piece drains the stream that reads them
   (10.3); they are never enlarged.

4. Carrier figure
   Computed from the real allocation list in nc_superchunk_row_bytes (H=3072, R=3, L=768, K=10):
     d_streams R*H*4                36,864
     d_shortcut + d_shared_out + d_routed_out  3*H*2   18,432
     d_latent_in L*2                 1,536
     d_latent_accum + d_latent_in_f32  2*L*4    6,144
     d_topk_ids + d_task_tok  K*4*2     80
     d_topk_wts + d_task_wt   K*4*2     80
     d_w1/s1/w2/s2_ptrs       4*K*8    320
     d_groups                 K*40      400
     total                             63,856 B/token = 62.4 KiB/token
   The design note's 63,456 B/token omits d_groups although its own D10 sizes that array for S*K; the
   400 B is kept and counted. The load prints the computed figure per card:
   "[nc] super-chunk: S=... sub=... carrier ... B/token = ... MiB on GPU n, ... MiB free after it".

5. Refusals (all at load, exit 1)
   S not a whole multiple of the resolved chunk, or S < chunk
   --elastic
   --peer-device / --peer-auto
   --mtp 1
   --lookup N > 0
   --dflash2-draft-probe N
   tap capture (--tensorfold-weights / --dflash2-dir)
   --dump-taps DIR
   K-quant MoE with S > chunk
   S > chunk*K
   carrier does not fit: free VRAM after it <= --vram-reserve-gib

6. Deliberate deviations from the design, for review
   a) 2.1 vs 7.1: 2.1 says "clamp S to a multiple of the chunk", 7.1 says a non-multiple is refused.
      7.1 implemented (refuse). A clamp would silently change a user's S.
   b) avail_b / keep_b: the design asks to subtract the carrier from the pool's free-VRAM figures.
      cudaMemGetInfo runs after the carrier is allocated, so its bytes are already out of those
      numbers; subtracting again would double-count. Only the auto-chunk estimate subtracts it
      (model_bytes += nc_superchunk_bytes), which is a real pre-allocation figure.
   c) 3.5's table omits d_groups although D10 sizes it for S*K. Kept at S*K, and added to the
      computed carrier figure. Net: 63,856 B/token here, not 63,456.
   d) The CPU pool's buffers stay chunk-sized (D7/R6), so a visit runs the pool once per sub-chunk
      window instead of once per super-chunk. This loses the CPU/GPU expert overlap in super-chunk
      mode: each window runs synchronously before its add. Documented gap, not measured.
   e) --cuda-graph: no refusal. A layer-major visit only runs at T >= chunk, which the segment graph
      path never takes (it is gated on T <= 6), so the two do not meet. Nothing to refuse, nothing said.
   f) R7 pins the S-wide routing set but the design does not say the per-visit group batch is pinned
      too. It is (256 groups), charged to the host budget, and its reuse is ordered by ev_sc_groups
      (11.1) - the design also did not say the second thing, and leaving it out was a real defect.
   g) No should_stop()/cancellation hook exists in this tree, so a visit is not interruptible between
      sub-chunks. Not implemented; noted rather than invented.
   h) One extra bound beyond the design, from d_moe_inter staying chunk*K rows and the cold staging
      tables staying chunk*K entries: group emission is capped at chunk*K rows, and a launch batch is
      bounded by the same figure. The design's "batch the launches" is what this implements. (An
      earlier revision also split a streamed expert's token list into staging segments; that split is
      gone, see 10.1: it re-read the expert once per segment.)

7. Default path
   With no --superchunk (S = 0) every branch is the old one: sT == Tmax, sc_tokens == 0 turns off the
   request gate, sync_and_dispatch_moe's new parameters default to 0, finish_moe_routed's sc_rows
   defaults to 0, queue_moe_router's superchunk_row/superchunk_defer default to 0/false. The extraction
   of launch_moe_promotions moved the body verbatim; the only edit inside it is none.

8. Compile check (the only validation run)
   Script: run/compile_check_nc_engine_gfx906.sh (new, project path, no temp dirs).
   /opt/rocm-6.1.0/llvm/bin/clang++ -DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1 -O1 -std=c++20
   --offload-arch=gfx906 -Wall -Wextra -Werror=return-type
   --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include
   -isystem engine/include/strata/hip_compat -x hip -c
   nc_engine.cu: exit 0, 0 errors, 240 warnings. Every one is -Wunused-result (a HIP API return
     left unchecked, the file's existing convention, which the chunk-major group staging already
     follows); the same class and only that class appears at HEAD, which compiles with 229. No new
     warning class, no -Werror=return-type hit. 237 after round 1, 240 after round 2 (the three
     ev_sc_groups calls: destroy 825, synchronize 3598/3599, record 3611).
   nc_main.cpp: exit 0, 0 errors, 1 pre-existing warning (nc_http_server.hpp:713 unused sample_fn).
   Objects after the round-3 fix: run/obj-superchunk/nc_engine.cu.o 2,125,072 B,
   run/obj-superchunk/nc_main.cpp.o 764,576 B.
   HEAD control: git show HEAD:...nc_engine.cu compiled by the same script gives 229 warnings, 0 errors.
   Log: run/obj-superchunk/final.log.

9. Not run
   No CMake build. No boot, no GPU action, no model call, no measurement. No unit test. No parity run
   against the chunk-major path, no identity-arm (S == chunk) comparison. Nothing staged or committed.

10. Oracle review round 1: three blocking defects, all fixed here
   10.1 Cold streamed expert re-read once per staging segment (finish_moe_routed_superchunk, 3683-3797;
        the fix is the batch loop at 3699 and the per-expert read/emit at 3726-3756)
        The visit's cold list was flattened into segments of min(max_tokens, toc_cap) rows and each
        segment got its own stage slot, its own read_expert_blob, and its own full-blob H2D, while
        cold_experts++ fired per segment. On HIP nc_tc_ok() is false, so max_tokens is 8: at S=8192
        (about 160 rows per expert at K=10) one expert cost about 20 reads and 20 copies per layer
        instead of one, and the A1 cold_experts counter was inflated against the chunk-major path.
        Fix: the list is walked one distinct expert at a time (for (int cbase = 0; cbase < n_total;)),
        the batch loop fills stage slots with whole experts (n_exp), each expert is read once into
        h_stage_base + si*eb.total() and copied once ((size_t)n_exp * m.eb.total()), and all of its
        <=max_cg-row groups are emitted against that one staged blob, exactly as the chunk-major path
        does. Only the launch batch is bounded, by toc_cap rows and cold_stage_slots experts; an expert
        naming more than toc_cap rows is refused rather than split (the load already refuses S > chunk*K,
        so one expert's list cannot exceed the table). Group width is also min(max_tokens, row_cap) so
        no emitted group overshoots the batch at a small chunk. cold_experts++ now fires once per expert.
        Result: the visit's cold cost is one read and one copy per distinct streamed expert per layer.
   10.2 Output head read the wrong activation image when the last super-chunk row count is 1
        (NcEngine::forward_superchunk, 7597-7606 and 7616-7619)
        The final norm was called with out_act_q8 = nullptr while the head later took head_q8 from
        gl.d_act_q8 when last_cw == 1 and the output linear is K-quant; nothing had written that row's
        image into d_act_q8, so the head quantized a stale tensor. The chunk-major path decides head_q8
        before the norm and passes it in. Fix: head_last = (done + S_cur == T) is computed first, then
        head_q8 = (last_cw == 1 && head_last && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 :
        nullptr, and that pointer goes into nc_wide_read_rmsnorm as out_act_q8 and into nc_linear_f32.
        The same pointer gates the logits/greedy block (if (head_last)).
   10.3 Pinned host staging buffers overwritten under an in-flight async H2D (forward_superchunk, 7437-7497)
        h_emb_stage (Tmax*H uint16) and h_streams_bridge (Tmax*R*H float) stay chunk-wide by design 3.5,
        but a visit reuses them for every c0 piece of an S_cur > sub window with no ordering: the host
        overwrote the embedding stage while g0.stream still read it, and the bridge while g.stream still
        read it (cudaStreamSynchronize(gprev.stream) only orders the D2H side). Fix, the second option
        the review offered: the buffers stay chunk-wide and the consuming stream is drained before each
        reuse - cudaStreamSynchronize(g0.stream) before every inner embedding pass, including the first
        (a previous visit may still have a copy in flight), and, for the bridge, the drain of g.stream
        before the host bridge is rewritten (the ordering itself was still wrong in this revision; the
        code as of 12.1 drains before the D2H write).
   10.4 Compile check after all three
        nc_engine.cu exit 0, 0 errors, 237 warnings (unchanged class, all -Wunused-result); nc_main.cpp
        exit 0, 1 pre-existing warning. Log run/obj-superchunk/final.log.

11. Oracle review round 2: one blocking defect, fixed here
   11.1 The pinned group batch h_sc_groups was rewritten while its own H2D was still reading it
        (launch_superchunk_experts, 3586-3630; allocated 5748-5752)
        h_sc_groups is one pinned buffer, rewritten on the host for every expert launch of a visit and
        then copied with cudaMemcpyAsync into d_sc_groups. Nothing ordered a later rewrite against an
        earlier copy: the two loops that call launch_superchunk_experts, the resident one (3655-3679)
        and the cold one (3776-3793), run it back to back with no sync, and the
        host runs far ahead of g.stream (about 40 launches a layer at S=8192, about 5 even at S==Tmax).
        A later batch could therefore overwrite the staging before the earlier H2D had read it, giving
        a silently wrong group table, hence wrong expert pointers and token offsets. The chunk-major
        path guards its own h_groups exactly this way, with ev_h2d_groups and h2d_groups_pending
        (3195-3199, 3425-3426).
        Fix (the review's first option): GpuCtx gains ev_sc_groups + sc_groups_pending (722-726),
        created with the batch at 5752 and destroyed at 825. launch_superchunk_experts drains the
        event before it rewrites the staging (3597-3600) and records it on the d_sc_groups copy alone
        (3611) - not after the expert kernels - so a later launch waits only for the staging to be
        free, not for the expert math. The device side needed nothing: d_sc_groups, d_task_tok and
        d_task_wt reuse is already stream-ordered on g.stream. Cost: one event wait per launch, the
        same trade chunk-major makes.
       Recompile after this fix: nc_engine.cu exit 0, 0 errors, 240 warnings (three new -Wunused-result,
       the ev_sc_groups destroy/sync/record, same class as everything else in the file).
       Still no build, no boot, no GPU action, no measurement, no prod touch; nothing staged or committed.

12. Oracle review round 3: one blocking defect left, fixed here
   12.1 The bridge's consumer stream was drained AFTER the host bridge had been overwritten
        (NcEngine::forward_superchunk, non-P2P branch 7482-7496; h_streams_bridge allocated 5618)
        The non-P2P hand-off did, per c0 piece: cudaStreamSynchronize(gprev.stream), then the blocking
        D2H into h_streams_bridge, then cudaStreamSynchronize(g.stream), then the async H2D out of the
        bridge on g.stream. The blocking D2H is the host WRITE and g.stream is the READER, so the drain
        came one step too late: for S_cur > sub, piece c0+sub overwrote the pinned bridge while piece
        c0's H2D on g.stream could still be reading it, and the first piece of a visit could overwrite
        under the previous visit's H2D. Round 2's fix put the sync in the wrong place and its record said
        "right before the bridge's H2D", which was the wrong ordering to describe.
        Fix: drain the reader first, each stream with its own device current - setDevice(g);
        sync(g.stream); setDevice(gprev); sync(gprev.stream); the blocking D2H; setDevice(g); the async
        H2D. g.stream is drained first because it is the reader that has to be clear of the buffer, then
        gprev.stream so the source rows are complete; both syncs now precede the write. No extra cost:
        the same two drains, in the correct order.
       Recompile after this fix: nc_engine.cu exit 0, 0 errors, 240 warnings (unchanged count and class).
       Still no build, no boot, no GPU action, no measurement, no prod touch; nothing staged or committed.
