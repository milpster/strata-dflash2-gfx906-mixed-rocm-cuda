NemoChonk VRAM packing to ~300 MB free per card and the 256k context question, 2026-12-29 (rev 5)
Read-only research lane. No code edit, no build, no boot, no GPU action, no prod 8009 contact. Repo
/mnt/srcds/land-nemochonk/merge. All nc_engine.cu line numbers are cited against ENGINE commit 8c93e80d98
("[Engine] layer-major super-chunk prefill with A1 stream stats"), whose tree is clean; repo HEAD 5d267d616c is
docs-only and changes no engine file.
Every number is measured (source named), a code fact (file:line), or arithmetic labelled EST.
Rev 5 corrects the sixth Oracle review: the staircase DIRECTION and step size in 1.2, the card2 remainder miss in
1.2, the default-reserve figure in the headline, R7's causality (dense weights), and two stale numbers.
Wording fix after the W2 review (nemochonk_w2_analysis_and_next_wave_plan_20261229.md:2.6): the exactness claim
in 4.3 and the quality sentence in the headline are split into re-siting (exact) and residency increase (a
rounding change needing rule-72 sign-off), and 4.3 now says which rung does which.
Second wording round (Oracle): the carrier column of 2.2 was shifted one carrier step and is now anchored on the
MEASURED S=8192 = 4312 and S=16384 = 4004 (window_summary.txt section 7, reserve 1.0), so S=16384 costs 308
experts TOTAL, not 616; P6 is re-derived to 4368 and its 4060 figure withdrawn as a pre-W2 extrapolation. The
bit-identical comment is cited at :2485-2487 and promotion at :598-601 / :4054-4090. Class 1 now says a VRAM or
peer slot, filled directly or by promotion through the pinned host ring. P3 no longer claims f1 is closed.

0. HEADLINE

  The 256k context goal is ALREADY MET on the current best config and needs no further work. W1's best boot is
  ctx 262144 with kv=bf16 (b9_120k_engine.log:4 shows kv=bf16 and b9_120k_engine.log:10 shows max_ctx=262144;
  dir out/nemochonk_window_20261229_prefill_config_bundle_w1), and 262144 IS 256k; f16 and bf16 are one enum (nc_main.cpp:963 maps "bf16"/"f16"/"fp16" to NcKvType::BF16,
  nc_kernels.cuh:228-235 stores head_dim*2 bytes, so f16 would be byte-identical). The 393216 -> 262144 step was
  already paid for in that boot: vram_experts rose from 149/130 to 164/144 slots per card between b4 and b5a,
  i.e. +29 slot-sets = +406 experts total. The design journal predicted 640 MiB/card = 14.3 slot-sets
  (nemochonk_layer_major_superchunk_prefill_design_20261229.md:279-290); measured is 15/14, inside one slot of
  quantization. Nothing further is available from context - 262144 is the regime's 120k block ceiling plus room.

  The real target is packing, and the engine's own default is already close to it. nc_engine.hpp:45 sets
  vram_reserve_gib = 0.375 (384 MiB) and nc_main.cpp:151 prints it; on the staircase of 1.2 that lands at 178 slots
  and 271..308 MiB of free VRAM on card2 (the 0.35-0.39 plateau of 2.2), so the shipped default would MISS a
  300 MiB gate on card2 by -29..+8 MiB depending on the boot drift. It is close to the target zone but does not
  reliably clear it. The 1.0 GiB
  in use is a WINDOW setting, not an engine requirement (journal/start_dflash2_probe_window_20261227.sh:42,
  NC_VRAM_RESERVE_GB default 1.0). What stands between today's 933/968 MiB and ~300 is the launcher's 512 MiB
  post-load gate (start_dflash2_probe_window_20261227.sh:50, enforced :270-283) and the same 512 hard-coded in the
  W1 runtime monitor (run_gate_monitor.sh:28, abort at :36). Lowering it is an operator decision, not engineering.

  Predicted gain from packing, stated before it is measured: +364 experts total (+8.4% of 4312) at a 300 MiB
  gate, +406 at a 256 MiB gate (2.2). That is LOW single-digit percent of prefill wall at 120k, not a 400 tok/s
  lever. Its real payoff is decode residency (4.2). It is NOT quality-neutral as a whole: re-siting an expert
  that already runs on a card is exact, but every rung below the current 1.0 GiB reserve also converts host-pool
  experts into card experts, which changes their accumulation order and needs rule-72 operator sign-off (4.3).
  The 384 rung admits 322 such experts, the 300 rung 364.

  THE ONE FACT THAT GOVERNS EVERY LADDER BELOW: free VRAM rises with the RESERVE, one 44.625 MiB step per slot-set
  released (1.2), so a boot that shows ~300 MiB free is one whose reserve is ~0.35-0.39 - and a gate above 300
  would kill exactly that boot (3.2). There is no way to hold a higher gate and still see 300 MiB free.

1. WHAT THE ENGINE ACTUALLY DOES WITH THE RESERVE

1.1 The reserve is subtracted once, from the expert pool only
  nc_engine.cu:6475-6476: reserve_b = vram_reserve_gib * 1 GiB, avail_b = free_b - reserve_b,
  then slots_per_layer = avail_b / sum(MoE eb.total()) and the pool is 14 per-layer allocations of
  slots*eb.total() (nc_engine.cu:2562-2566). The same value also gates the super-chunk carrier BEFORE the pool
  (nc_engine.cu:5771-5782, refuses if free-after-carrier <= reserve), the BF16 dense cache (nc_engine.cu:6562-6568,
  inert here - 1.3), the auto-chunk estimate (:5439-5473) and the DFlash2 session (:6234). With no reserve all
  of it is moot.

1.2 What the reserve actually controls: a staircase, not a line
  The code is exact and simple (nc_engine.cu:6475-6490): reserve_b = vram_reserve_gib*1 GiB, avail_b = free_b -
  reserve_b, slots_per_layer = avail_b / sum(eb.total()), i.e. FLOOR division, and 14 per-layer pool allocations
  of slots*eb.total() each (nc_engine.cu:2562-2566). Everything the pool does not take stays free VRAM, so with
      free_b  = VRAM free just before the pool is sized,
      SS      = 44.625 MiB = 14 x 3.1875 MiB = one slot-set (one expert position in each of 14 MoE layers),
      L(r)    = (free_b - 1024*r) mod SS   (the floor remainder, 0 <= L < 44.625),
  the model is:      free VRAM = 1024*r + L(r) - offset
  How it behaves, worked out from the code - this is the part rev 3 got wrong and rev 4 stated clumsily:
  a) Within one plateau free VRAM is CONSTANT in the reserve. Example (verified by scan, card2): 0.360, 0.375 and
     0.390 all give 178 slots and exactly 308.25 MiB free; 0.395..0.430 give 177 slots and exactly 352.88 MiB.
     Why: as r falls, avail rises 1024 MiB/GiB but the pool takes whole slot-sets, and everything left over
     (which includes L(r), a value in [0, 44.625)) stays free - so the leftover is absorbed exactly.
  b) At each slot-set boundary free VRAM moves by exactly one slot-set, 44.625 MiB, and never by 1024. Direction:
     RAISING the reserve by one step (0.0436 GiB) releases one slot-set from the pool, so free VRAM goes UP by
     44.63 MiB (0.390 -> 0.395 on card2, 308.25 -> 352.88); LOWERING it takes one back, so free goes DOWN by the
     same. Rev 4's clauses "steps up by 1024 MiB" and "buys free VRAM in 1024 MiB steps" were both WRONG and are
     withdrawn. Because 22.95 such steps fit in one GiB, the TREND over a whole GiB is still ~1024 MiB; only the
     individual step is 44.625.
  c) So the reserve buys residency in 44.6 MiB steps and free VRAM in the same 44.6 MiB steps, one plateau at a
     time. Trend over many steps is ~1024 MiB of free VRAM per GiB of reserve; within a step it is flat, and at a
     step it jumps by the slot-set size. Rev 3 printed 308/303/288 MiB on one and the same 177-slot pool; that is
     impossible under (a) and that error stays withdrawn.
  MEASURED ANCHORS (b5a_ctx262144_boot.log, b9_120k_engine.log, b5b_reserve04_boot.log):
    reserve 1.0 -> card2 933 MiB free, 164 slots/MoE ; card3 968 MiB, 144 slots
    reserve 0.4 -> card2 316 MiB free              ; card3 352 MiB
  One free_b CANNOT fit both anchors, and the miss is small enough to state exactly. Fitting free_b from the
  reserve-1.0 boot gives 8343.5 MiB on card2. At reserve 0.4 with 177 slots the floor requires
  free_b >= 409.6 + 177*44.625 = 8308.2 MiB (a remainder L < 0 is not representable), so the 1.0-boot value is
  35.3 MiB too high and a naive fit lands at 8306.6 - which would need L = -1.6 MiB, impossible. Rev 4 quoted
  that -1.6 implicitly; it is now out in the open. Taking the representable fit instead (free_b 8308.2, L = 0 at
  0.4) moves the offset from 92.0 to 93.6 MiB for that boot, so the displacement between the two boots is
  35.3 MiB of free_b plus 1.6 MiB of offset, i.e. ~37 MiB total. Card3 behaves the SAME way and the same size:
  at reserve 0.4 it sits on 157 slots (2.2 row 0.40), so the floor is 409.6 + 157 x 44.625 = 7415.7 MiB and the
  measured 352 MiB of free VRAM puts the fit at 352 + 157 x 44.625 + 61 = 7419.1 MiB (L = 3.4, valid). The 1.0
  anchor gives 7455.0, i.e. 35.9 MiB high - a ~36 MiB residual, the same magnitude and the same SIGN as card2's
  35.3. (Rev 5 wrote 7463.8 here and called it an 8.8 MiB residual of opposite sign. That figure came from using
  158 slots, which is card3's reserve-1.0 count, not its 0.4 count; with 158 the floor is 7460.4 and the 7455.0
  anchor sits 8.8 MiB LOW. Both cannot hold, and the 0.4 count is the one that matters, so 157/7419.1 stands.)
  The tabulated low..high band in 2.2 is exactly this displacement and is unaffected by how it is split.
  This is recorded as an UNEXPLAINED ~36 MiB boot-to-boot drift (35.3 card2, 35.9 card3), most plausibly rocBLAS/hipBLAS device state or
  driver bookkeeping that is not re-created identically each boot. It is not a modelling detail: it is the
  dominant error term, and every free-MiB figure below is given as a RANGE low..high spanning it.
  So the model carries TWO fitted unknowns - free_b from the boot and offset, the post-pool device cost (92 MiB on
  card2, 61 on card3, anchored on the reserve-1.0 boot) - and the anchors pin their SUM, not each. The drift above
  is the size of that ambiguity, and leg P1 (5) is what splits them. Composition of the offset - static analysis,
  unconfirmed:
    cold staging buffers, 2 per card, cslots = min(max(32MiB/eb, K),32) = 10 experts: device 2 x 10 x 3.1875 =
      63.75 MiB plus 2 x (max_tk*40 B + 2*max_tk*4 B) = 7.5 MiB at Tmax 8192, i.e. 71.25 MiB of DEVICE memory
      (alloc at nc_engine.cu:6145-6155, forced on at :6116-6128 because --host-experts-gb > 0). The
      group/token/weight tables in the same call are PINNED HOST, not VRAM.
    so card2 leaves 92 - 71.25 = +20.8 MiB for hipBLAS/rocBLAS and driver state, and card3 leaves -10.2 MiB,
      i.e. NEGATIVE, which cannot be a true decomposition. With a 37 MiB drift already established, this is read
      as the same drift, not as a separate oddity.
  The one number that matters for a low gate is rocBLAS: the engine calls cublasSetWorkspace NOWHERE in
  nc_engine.cu (grep: only ncx/ncx_main.cu:1581 and src/prefill/gemm.cu), so rocBLAS owns its own device memory
  and allocates it lazily at the first GEMM, after the pool exists. UNMEASURED (3.1 f1), and it may be the drift.

1.3 Two things that are NOT in the offset, checked so nobody budgets them twice
  The BF16 dense prefill cache is dead on this box: nc_engine.cu:6562 "if (!g.has_bf16_tc) continue;" and gfx906
  reports FP32-SIMT in every boot line (e.g. b9_120k_engine.log:5). grep over all 8 W1 engine logs for "dense
  BF16 prefill cache": 0 matches. Packing therefore buys NOTHING for the dense trunk dequant + SGEMM cost, which
  is 268 trunk nc_linear calls per chunk: 232 Q8_0 K-quant linears plus 36 F32 (28 gate + 8 indexer proj). DSA is
  NOT fused on this GGUF - indexer.proj.weight is F32 in all 8 DSA blocks, so gguf_try_upload_linear_stacked
  returns stacked=false at nc_engine.cu:2256-2276 and the block loads fused_in_mode 0 at :2277-2284, i.e. 7
  nc_linear per DSA layer. The load line's KQ_lin=393 is a count of K-quant TENSORS at load (GDP 7 + DSA 6 + MoE 4
  + Dense 2 + head 1 per block), not the per-chunk call count. The cost ranks 4 in the compute track
  (journal/nemochonk_prefill_compute_track_design_20261229.md:52).
  The runtime curve is FLAT. Per-leg sampler maxima over 18 legs (<leg>_gpu.csv, 0.5 s): card2 peak used
  15435-15444 MiB, card3 15400-15444, within-leg spread 0-4 MiB. Treating the load-time figure as the run-time
  peak is measured at ~930 MiB free and is an ASSUMPTION at 300 MiB until a leg runs there (leg P5).

1.4 Why b5b (reserve 0.4) failed, exactly
  Gate 512, measured 316/352 (b5b_reserve04_gate_failure.txt:3; b5b_reserve04_boot.log:1-2). That is
  arithmetic, not bad luck: on the measured 1.2 staircase reserve 0.4 lands at 177 slots and 316..353 MiB of free
  VRAM on card2, so 0.4 cannot clear a 512 gate on any branch of the drift band. Reading 2.2 backwards, a 512 gate
  needs reserve > 0.60 (0.61, the 2.2 row that clears 512 on its low branch of 539; the 0.53 row's low branch is
  450, below 512) and a 300 MiB reading needs reserve ~0.40 - and that same value FAILS both a 512 and a
  384 gate (316..353 < 384).
  b5b also shows the wave behaved: the launcher killed the engine itself
  (start_dflash2_probe_window_20261227.sh:279-283), exit 1 at 52 s, no leg ran - and the engine log was LOST,
  because the launcher truncates run/nemochonk-probe-8010.log at the next boot and the stop script that copies
  it never ran. That loss is why 1.4 and 2.2 carry b5b's measured headroom but an inferred slot count.

2. BUDGET ARITHMETIC AT ctx 262144, chunk 8192

2.1 Anchors, the per-expert cost, and which S values are legal
  Measured anchor (b5a/b9 load lines): card2 164 slots/MoE = 2296 experts, card3 144 = 2016, total 4312 of
  14336 (30.1%), free 933/968 MiB. One slot-set = one expert position in each of a card's 14 MoE layers; the
  committed design costs it at 14 x 3.1875 = 44.625 MiB (design journal :295-320 and :756).
  The cost is CONFIRMED straight from the load line, which prints both the bytes and the count: card2 7.15 GiB /
  164 slots = 44.64 MiB per slot-set, card3 6.28 GiB / 144 = 44.66, against 14 x 3.1875 = 44.625. Both cards run
  exactly 14 MoE layers and one 44.625 MiB slot-set is used throughout. (Rev 3 differenced the two boots instead
  and got 47.3/43.9; that spread was the 37 MiB boot drift of 1.2 leaking into an expert count, see Q3.)
  S LEGALITY, and this governs the whole table. nc_engine.cu:5511-5515 refuses any S that is not a
  whole multiple of the resolved chunk AND >= it (message at :5513, "S must be >= chunk and a whole number of
  chunks"), and :5554-5567 refuses K-quant models for S > chunk. At chunk 8192 the legal carriers are therefore S = 8192,
  16384, ... ; S = 4096 is REFUSED at chunk 8192 and exists only at chunk <= 4096. (Design doc 4.1 states the
  same rule.) Committed at 8c93e80d98.
  Carrier, working tree nc_engine.cu:68-76 with H 3072, R 3, L 768, K 10, one row per token per card:
    R*H*sizeof(float) = 3*3072*4            36,864 B   d_streams
    3*H*sizeof(uint16_t) = 3*3072*2         18,432 B   d_shortcut, d_shared_out, d_routed_out
    L*sizeof(uint16_t) = 768*2               1,536 B   d_latent_in
    2*L*sizeof(float) = 2*768*4              6,144 B   d_latent_in_f32, d_latent_accum
    K*sizeof(int32_t)*2 = 10*4*2                80 B   d_topk_ids, d_task_tok
    K*sizeof(float)*2 = 10*4*2                  80 B   d_topk_wts, d_task_wt
    K*sizeof(void*)*4 = 10*8*4                 320 B   d_w1/s1/w2/s2_ptrs
    K*sizeof(GpuExpertGroup) = 10*40           400 B   d_groups (nc_kernels.cuh:291-298)
    total                                   63,856 B/token/card
  The design table omits the 400 B d_groups term although its own D10 sizes d_groups for S*K, so the design's
  63,456 B/token and 247.9 MiB are 400 B/token SHORT (committed at 8c93e80d98). Corrected carriers:
    S=4096  249.4 MiB/card = 5.59 slot-sets = 78 experts/card  -> 6 slot-sets counted (84)
    S=8192  498.9 MiB/card = 11.18 slot-sets = 157 experts/card -> 11 slot-sets counted (154)
    S=16384 997.8 MiB/card = 22.36 slot-sets = 313 experts/card -> 22 slot-sets counted (308)
  The counted column is the exact fraction rounded down-ish to whole slot-sets per card; the tables below use the
  counted value, because a pool can only be allocated in whole slot-sets. The count is per CARD.
  The carrier comes out of the POOL, not the headroom: it is allocated before :6453 and the gate is evaluated
  after the pool, so S costs experts and leaves headroom where it was (design journal :512-527, code
  :5771-5782). Correct: the S rows below differ from S=0 only in experts.
  MEASURED against the MiB estimate, at reserve 1.0, ctx 262144, chunk 8192 (window_summary.txt section 7): the
  S=8192 carrier (498.9 MiB, 11.18 slot-sets) cost NO experts - against the 157/card this table expects - and the
  S=16384 carrier (997.8 MiB, 22.36 slot-sets) cost 154/card, i.e. 11 slot-sets, against the 308/card expected.
  Both measurements fall short of the slot-set arithmetic, the S=16384 one by half. Recorded as measured, not
  explained. Consequence for the table: the S=16384 cost used below is the MEASURED 11 slot-sets per card, not
  the 22 the MiB arithmetic predicts, and it is applied unchanged at every reserve as an EST.
  Refusal at these reserves does NOT trigger. Free before the pool is ~8343 MiB on card2 (1.2), so at reserve 0.40
  free-after-carrier with S=16384 is 8343 - 998 = 7345 MiB against a 410 MiB reserve (nc_engine.cu:5775-5781).
  Reaching that refusal needs S of about 125,000 tokens, so it is unreachable here and the separability of the two
  failure messages (5, P6) stays a code-reading exercise, not a boot to run.

2.2 The table, ctx 262144, chunk 8192 (free-VRAM staircase from 1.2; S=0 anchors MEASURED, carrier row
  MEASURED only at 1.00, the rest EST)
  Columns: slots per MoE layer on card2/card3, free VRAM as low..high over the 37 MiB boot drift, and total
  resident experts. Carrier cost is MEASURED at reserve 1.0 and only there (window_summary.txt section 7):
  S=8192 costs 0 experts (498.9 MiB carrier absorbed with no residency loss in that boot), S=16384 costs 308
  total, i.e. 154 per card = 11 slot-sets per card. The S=8192 column below is therefore S=0 repeated, and the
  S=16384 column is derived at 11 slot-sets per card and EXTRAPOLATED down the reserve ladder (marked EST).
  reserve  slots2 slots3  free2      free3      exp S=0  exp S=8192  exp S=16384
  1.00       164    144    896..933   932..968    4312 *     4312 *      4004 *   <- * all MEASURED (W2 s.7)
  0.61       172    153    539..576   530..566    4550       4550        4242
  0.60       173    153    494..531   530..566    4564       4564        4256
  0.53       174    154    450..487   486..522    4592       4592        4284
  0.50       175    155    405..442   441..477    4620       4620        4312
  0.48       175    156    405..442   397..432    4634       4634        4326
  0.44       176    156    361..397   397..432    4648       4648        4340
  0.43       177    157    316..353   352..388    4676       4676        4368
  0.40       177    157    316..353   352..388    4676 *     4676        4368     <- * S=0 headroom MEASURED b5b
  0.39       178    158    271..308   307..343    4704       4704        4396
  0.35       178    159    271..308   263..299    4718       4718        4410
  0.30       180    160    182..219   218..254    4760       4760        4452
  The model reproduces both measured free-VRAM anchors: 933/968 at 1.0, and a fit of 316.0/352.0 at 0.4 against
  316/352 measured. The 0.40 row's slot count (177/157) is INFERRED because b5b's engine log was lost (1.4); the
  adjacent rows bracket it, so the expert total there is +-14.
  WHICH CARRIER FIGURES ARE MEASURED: only the 1.00 row. The earlier revision of this table was a pre-W2
  extrapolation: it charged S=8192 the S=16384 cost and S=16384 twice that (616 experts total), and it printed
  S=8192 = 4004 against a MEASURED 4312. Those three columns are corrected here and the superseded figures (4004
  at S=8192, 3696 at S=16384 on row 1.00) are withdrawn. Every S column below the 1.00 row is EXTRAPOLATED from
  the one measured cost above - the carrier comes out of the pool, so its expert cost is reserve-dependent, and
  a chunk-8192 boot at reserve 0.40 has never run with a carrier.
  Read the STAIRCASE, not a slope. Residency is flat between these reserves and steps at the boundaries:
    1.00 -> 164 slots, 0.95 -> 165, 0.91 -> 166, 0.86 -> 167, 0.82 -> 168, 0.78 -> 169, 0.73 -> 170,
    0.69 -> 171, 0.65 -> 172, 0.60 -> 173, 0.56 -> 174, 0.52 -> 175, 0.47 -> 176, 0.43 -> 177,
    0.39 -> 178, 0.34 -> 179, 0.30 -> 180   (card2; one slot-set = 0.0436 GiB of reserve)
  So several reserves give the SAME pool again: 0.43, 0.42 and 0.40 all give 177 slots and the SAME free VRAM.
  Ladder rungs must be spaced more than 0.044 GiB apart, or two rungs measure one pool and one free-MiB value.
  THE GATE CONSEQUENCE (qualitative, unaffected by the drift): free VRAM rises with the reserve, and the launcher
  kills any boot with free < gate. So a boot that shows ~300 MiB free necessarily runs a gate at or below 300;
  holding a 512 gate and reading 300 MiB free cannot happen (3.2). That conclusion is robust - it holds on both
  edges of the drift band and on either card.
  The total gain, bucket to bucket: 1.0 GiB down to the last plateau that still clears a 300 MiB gate (0.40) is
  +364 experts (+8.4% of 4312); down to 0.35 is +406 (+9.4%). Do not quote a figure finer than +-14.

2.3 What fits, in words
  At the 0.40 reserve, ctx 262144, chunk 8192, S=0: 177 slots on card2 + 157 on card3 = 4676 of 14336 experts
  (32.6%). Slots ARE experts per MoE layer, so that is 177 per layer on card2 and 157 on card3, against 512 for
  full residency. With the legal S=8192 carrier: 4676 by the MEASURED cost (no loss at reserve 1.0) and 4368
  EST by the extrapolation, so the honest range is 4368..4676 (30.5-32.6%); with S=16384: 4060 EST, or 4368 if
  the measured 11-slot-set cost holds down the ladder. At chunk 4096 with S=4096: ~4510 (31.4%, EST from 2.1's
  6-slot-set cost). No configuration in this window makes the model resident: the host arena
  (--host-experts-gb 22, "host-only 3549/10024 resident (11.05 GiB)", b9_120k_engine.log:8) stays the backbone
  and --host-total-gb 20 the binding host constraint, both untouched.

3. LOWERING THE 512 MiB GATE SAFELY - OPERATOR SIGN-OFF REQUIRED

3.1 What must be measured before the gate moves at all
  f1  rocBLAS/hipBLAS workspace peak. No cublasSetWorkspace call exists in nc_engine.cu, so rocBLAS allocates
      its own device memory lazily at the first GEMM after the pool exists. Must be measured on THIS box with the
      xnack rocblas (/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1, 81.9 MB). Method: 0.2 s sampler on
      mem_info_vram_used across the first 8k chunk; the dip between "Loaded in" and the first "[nc-http] #1 SSE"
      line is the answer. NOT MEASURED today.
  f2  Failure mode, because it is fatal and not graceful: an OOM inside a GEMM reaches nc_check_cublas
      (nc_kernels.cuh:24-29), which prints FATAL and calls std::abort(). A too-low gate risks a hard process
      death mid-leg, not a slow leg - hence a staged ladder with a sampler running, never a jump.
  f3  Peak scratch during a chunk at the target chunk. Flat at ~930 MiB free (1.3, 18 legs, 0-4 MiB spread) and
      unproven at 440, 400 or 350; one leg at each stage, 0.2 s, minimum free recorded.
  f4  Fragmentation and launch effects, not directly observable from sysfs. Proxy: three consecutive 120k legs
      on one boot at 0.2 s with zero FATAL lines. The pool is 14 separate per-layer allocations
      (nc_engine.cu:2562-2566) of 164 x 3.1875 = 522.75 MiB each on card2, so a tight card refuses at load, not mid-chunk - a
      clean signal, provided the log survives (Q6).
  f5  Device-lost / reset signature, already instrumented and green: card2 kernel lines 104 unchanged, GPU
      resets 0, queue resets 0, ring page0 timeout 0, device lost from bus 0, soft lockup 0 in every W1 boot
      and leg (window_summary.txt, "GATES, none breached"). Any change stops the stage; brainfile 15 item 10
      additionally requires pp_power_profile_mode, link speed/width and AER at preflight, which W1 preflights
      still do not capture.
  f6  One documented gap in the existing evidence. The b5a and b9 stop scripts report card3 still holding
      904 MiB and 298 MiB used after the engine was gone (b5a_ctx262144_stop_output.txt:5,
      b9_120k_stop_output.txt:5) and b1 reported 824 MiB (b1_control_stop_output.txt:4). That is 300-900 MiB of
      some other owner on card3 at stop time - larger than the headroom a 300 MiB gate would leave, on the same
      card whose 104-kernel-line counter is used as the device-lost gate. Identify it before stage 5.

3.2 The staged ladder: each rung a separate boot, each with a pass criterion
  The launcher fails a boot whenever headroom < NC_VRAM_HEADROOM_MIN_MIB (start_dflash2_probe_window_20261227.sh
  :273-275). Because free VRAM rises with the reserve (1.2), a rung's reserve must be chosen FROM its gate, and
  rungs must be spaced wider than one 0.044 GiB slot-set step (2.2) or two rungs measure one pool. Reserves below
  are the smallest tested value whose LOW (pessimistic, drift-corrected) free still clears the gate.
  stage  gate  reserve  free2 low..high  exp(S=0)  what it proves
  0      512   1.000    896..933         4312      reference, MEASURED already (b5a, b9)
  1      512   0.61     539..576         4550      the staircase holds at a second reserve; +238 experts
  2      448   0.53     450..487         4592      first move under the standing number
  3      384   0.48     405..442         4634      the 384 figure low_vram_rules uses
  4      336   0.44     360..397         4648      one rung below
  5      300   0.40     316..353         4676      the operator's number; needs f1 and f6 closed
  6      256   0.35     271..308         4718      the next residency step; last before the 256 floor
  Stages 5 and 6 are only 0.05 GiB apart yet differ by one slot-set, which is exactly the spacing the staircase
  requires; a 0.42 rung would have been a duplicate of 0.40 and is not listed.
  THERE IS NO WAY TO 300 MiB FREE WITH THE GATE ABOVE 300, and this is arithmetic, not caution: free VRAM rises
  with the reserve, so a boot showing ~300 MiB free runs reserve ~0.40 and a 384 or 512 gate kills it at :273-275
  exactly as it killed b5b. Rev 1 asserted such a boot would pass; it would not, and that claim is withdrawn.
  Consequence for the operator: if the goal is 300 MiB free, the gate must be 300 and stages 1-4 are the evidence
  that gets there. If the goal is instead the EXPERT GAIN, stage 3 already delivers 4634 of stage 5's 4676
  (99.1%) with ~89 MiB more free VRAM (405 vs 316 low branch), no need to identify f6, and f1 measured on the
  way (its first-chunk sampler is the f1 method) - the Q1 recommendation.
  Prior art and its limits: engine/include/strata/core/low_vram_rules.hpp:44-51 records 384 -> 192 MiB as a
  Windows WDDM late-allocation reserve, with "below ~256 MiB a later allocation pages GPU memory" observed on an
  8 GB laptop. That is a Windows discrete-GPU finding, NOT a gfx906 Linux measurement, and must not be quoted as
  one (unverified on this box). The same header's kDefaultReserveMib is 700 and kLowVram12ReserveMib 550
  (:33-35), so stage 1 onward is already below every default the engine ships.
  Pass criterion, identical for stages 1-6: readiness reached; gate holds at load; one 8k leg and one 16k leg
  complete; one 120k leg completes at 120005 prompt tokens; 0.2 s sampler minimum free >= gate - 8 MiB in every
  sample; no FATAL cuBLAS; 0 GPU resets, 0 queue resets, 0 ring page0 timeouts, card2 kernel lines 104; engine
  VmSwap 0 and scope oom_kill 0; hit% and pp recorded. A rung that fails is recorded and the ladder stops - no
  retry at the same rung.

3.3 Both 512s must move together
  The boot gate is NC_VRAM_HEADROOM_MIN_MIB (start_dflash2_probe_window_20261227.sh:50, documented :15) but the
  W1 monitor re-hardcodes 512 at run_gate_monitor.sh:28 and aborts at :36. Lowering only the boot gate leaves the
  monitor killing every leg; lowering only the monitor leaves boots failing. Both, in one window, recorded.
  Neither script is part of the measurement regime, so rules 45/46 do not cover the SCRIPT change - the sign-off
  is needed for the reserve and gate VALUES, which do change the configuration under test.

4. IS 300 MB FREE REACHABLE, AND WHAT IT DOES TO DECODE

4.1 Reachable?
  Only with the gate at or below 300 (3.2, stage 5), because free VRAM rises with the reserve and the launcher
  kills a boot below its gate - the conclusion holds on both edges of the 37 MiB drift band (1.2). Given a 300
  gate, the staircase says yes on both cards at chunk 8192 with S=0 or the legal S=8192, and at chunk 4096 with
  S=4096. Whether it is reachable in PRACTICE is what f1 and f6 decide; until then 300 MiB free is a projection.
  What it does not give: a large prefill gain (+364 experts, +8.4% over the 1.0 reference), a resident model, or
  any relief on the host budget. S and packing compete - at reserve 1.0 the S=16384 carrier costs 308 experts
  TOTAL, 154 per card (2.2, MEASURED), so the tightest reserve and the widest carrier should not be stacked
  without a leg between them.
  And the step from stage 4 to stage 5 buys 28 experts out of 4676 (0.6%) for ~44 MiB less free VRAM - on these
  numbers the 300 label is a label, not a performance step.

4.2 Decode and hit% - the strongest argument for packing, with the numbers that actually exist
  Solid: 80,005 prompt tokens, 592 completion tokens, decode 8.66 tok/s, VRAM hit 90.26%
  (out/nemochonk_window_20261228_80k_infill_1024_decode/window_summary.txt:8-13) at chunk 1024.
  Weak: every W1 tg figure rests on 16 completion tokens (legs_table.csv tg column, e.g. l9a 1.81 tok/s at
  hit 59.4%). 16 tokens cannot carry a decode claim; they are recorded here only as direction.
  The mechanism that matters: chunk scratch is paid out of the same VRAM as the pool, so the prefill-optimal
  chunk is the decode-hostile one. Measured at promote 3, ctx 393216:
    chunk 1024 -> 6216 experts of 14336 (design journal :295-300 and b1's window)
    chunk 2048 -> 5894 (b2_chunk2048_engine.log:5-7)
    chunk 4096 -> 5222 (b3_chunk4096_engine.log:5-7)
  and at ctx 262144 chunk 8192 -> 4312 (b5a/b9), the best prefill config.
  The residency comparison that is actually supportable is same-chunk: today there is NO ctx-262144 chunk-2048
  boot, only the ctx-393216 one (5894). Adding the measured ctx-262144 adjustment (+406 experts, from b4 -> b5a)
  would put a chunk-2048 boot near 6300, but that figure is ESTIMATED and unmeasured; it is listed as leg P7 in
  section 5 precisely so it stops being an estimate. If it holds, a config-only chunk change is worth about +46%
  residency over the 4312 of the best prefill config, with headroom unchanged (2.2: headroom depends on the
  reserve, not the chunk). Packing to 300 MiB free adds +8.4% (+364 experts of 4312) on top of whichever chunk
  is chosen.
  Why that should move decode: at 28 MoE layers and top-10, a 10% miss costs 28 x 3.19 MiB = 89 MiB of reads per
  token, and 8.66 tok/s is 115 ms/token. Hit% therefore enters decode nearly linearly through reads - EST, not
  measured, because no leg has ever measured tg over more than 16 tokens at two residencies. That measurement
  is the first thing a decode leg should do.
  30 tok/s is 3.5x the measured 8.66. Packing plus a decode-shaped chunk gives, EST, about 1.6x (1.084 x 1.46 =
  1.58, the two factors of this section multiplied), and no more. They do not reach
  30 from there: the remainder must come from the compute track (ranks 2-5, ~32-47 s/chunk EST) and from MTP,
  which is off in every measured leg (mtp=0.0% in every boot line). The 30 tok/s target should not be planned
  against the packing work - but packing is a prerequisite, not an alternative, because nothing else raises
  hit% at all.

4.3 Quality - two classes, and only one of them is exact
  CLASS 1, re-siting an expert that the GPU already computes: exact. The changed thing is which copy of the
  byte range the same GPU kernel reads - a VRAM slot or a peer card's slot, filled directly or by promotion
  through the pinned host ring - and every one of those copies comes from the same GGUF slices
  (nc_engine.cu:2510-2600 places and reads them). A streamed expert and a resident one are bit identical
  (nc_engine.cu:2485-2487, the code's own comment; STATIC reading, not measured). Promotion is not a new copy of
  the bytes in a different format: the pinned host ring is declared at nc_engine.cu:598-601, filled through
  read_expert_blob and copied to the VRAM slot at :4054-4090, and allocated at :6049-6051. For this class there
  is no kernel change, no dtype change and no accumulation order change, so the result is exact, not "within
  rounding". The cold-stage path is NOT in this class and is not part of the packing change: it is a separate
  dispatch and this document makes no reduction-order claim about it.
  CLASS 2, converting a host-pool expert into a VRAM-resident one: NOT exact. That expert stops being computed
  by the CPU and starts being computed by the card, and the two do not reduce in the same order. The CPU path
  applies the block scale AFTER the four partial products and reduces with an hsum256 tree; the GPU path folds
  the scale into each weight first and reduces with a shfl butterfly plus atomicAdd into latent_accum
  (journal/nemochonk_cpu_expert_path_design_20261229.md:4.2, and :480 for the W2 atomicAdd case). Each converted
  expert therefore changes its summation order. That is a rounding change, and it is the rule-72
  operator-sign-off route: a warm temp-0 reply sha may legitimately move against the control, and the honest
  gate is logits/KL plus ordered top-k on the 120k prompt. A token sha is not available even for the unmodified
  control (journal/nemochonk_w2_analysis_and_next_wave_plan_20261229.md:2.7).
  WHICH RUNG DOES WHICH, ctx 262144, chunk 8192, S=0, expert totals from 2.2. The base is P0's 4312; every rung
  below P0 adds slots, and the experts it adds are exactly the ones that leave the CPU pool. So every rung below
  P0 does BOTH classes at once, and no rung in this list is a pure class-1 change:
    P0  reserve 1.00, 4312 experts - the measured reference (b5a/b9). This is the rung the comparison starts at.
    P1  reserve 0.61, 4550 (+238)  class 1 on the already-resident set, class 2 on the 238 added
    P2  reserve 0.53, 4592 (+280)  same split
    P3  reserve 0.48, 4634 (+322)  same split; THIS IS THE 384 rung (gate 384) and the Q1 recommendation -
        99.1% of P5's residency for ~89 MiB more free VRAM. What it does NOT need is f6 identified first: f6 is
        a 300-900 MiB card3 residue that would swamp a 300 MiB gate, not a 384 MiB one. f1 is a different
        matter - the rocBLAS workspace peak is NOT MEASURED today (3.1), and no reserve below 512 is safe from
        it, so P3 measures f1 on its own first chunk with the 0.2 s sampler before its gate is read as cleared.
        P3 is the cheapest rung that buys almost all of the residency, but it is still a class-2 rounding change.
    P4  reserve 0.44, 4648 (+336)  same split
    P5  reserve 0.40, 4676 (+364)  same split; THIS IS THE 300 rung (gate 300), the operator's stated number,
        and the largest class-2 move in the list. Only after f1 and f6.
    P6  reserve 0.40, 4676 -> 4368 at S=16384 if the measured cost holds down the ladder: the carrier cost at
        reserve 1.0 is 308 experts TOTAL, 154 per card, 11 slot-sets per card (2.2, measured in
        window_summary.txt section 7), NOT the 616 total this document extrapolated before W2. 4368 is an EST
        because no chunk-8192 boot at reserve 0.40 has ever run with a carrier present; the pre-W2 4060 figure
        is withdrawn as a pre-W2 extrapolation that charged 22 slot-sets per card and is superseded. Class 2
        again, in the opposite direction - the carrier pushes experts back onto the host pool. The carrier bytes
        themselves are not arithmetic.
    P7  reserve 0.40, chunk 2048. Its residency is not predicted here (4.2): the pool moves with the chunk, and
        adding this document's own +406 ctx-262144 adjustment (b4 -> b5a) to the ctx-393216 chunk-2048 boot of
        5894 puts a chunk-2048 boot near 6300 - EST, against P0's 4312 that is roughly 2000 converted experts.
        Listed as a leg so the number stops being an estimate.
    P8  reserve 0.35, 4718 (+406)  same split as P1-P5; needs f1 and f6 first.
  The summary, stated once: the packing does NOT leave the operator's exact-math rule alone. Re-siting is exact;
  raising residency is not, because it converts host-pool experts into card experts and changes their summation
  order. P3 is the 384 MiB rung: it lowers the reserve from P0's 1024 MiB to 384 and admits 322 experts. P5 is
  the 300 MiB rung: reserve 300, 364 experts. Both need rule-72 sign-off and the logits/top-k quality gate before
  their tok/s and hit% figures are read as final.

5. CONFIG-ONLY BOOT LIST FOR A FUTURE WINDOW (regime unchanged)

  Prompts, run stamps, binary, depth and protocol stay exactly as the operator set them: 8k/16k A/B pairs then
  120k, STRATA_NC_STREAM_STATS=1, cached_tokens 0 asserted. Each leg is one boot through
  journal/start_dflash2_probe_window_20261227.sh. Every reserve is the smallest one whose pessimistic free clears
  its gate (3.2), and no two legs sit inside one 0.044 GiB slot-set step (2.2).

  leg  reserve  gate  --chunk  S      free2 low..high  purpose
  P0   1.000    512   8192     0      896 / 933        same-day reference, pairs with b5a/b9
  P1   0.610    512   8192     0      539 / 576        second reserve point; tests the 37 MiB drift (1.2)
  P2   0.530    448   8192     0      450 / 487        first move under the standing 512
  P3   0.480    384   8192     0      405 / 442        the 384 rung; 4634 experts (99.1% of P5); its
                                                       first-chunk sampler is the f1 measurement
  P4   0.440    336   8192     0      360 / 397        one rung below
  P5   0.400    300   8192     0      316 / 353        the operator's 300 MiB gate; ONLY after f1 and f6
  P6   0.400    300   8192     16384  316 / 353        legal 2-sub-chunk carrier; costs 308 experts TOTAL
                                                       (154/card) measured at reserve 1.0; EST at 0.40
  P7   0.400    300   2048     0      n/a              decode-shaped chunk; measures 4.2's +46% claim
  P8   0.350    256   8192     0      271 / 308        next residency step; needs f1 and f6
  Common to every leg: NC_CTX=262144, NC_PROMOTE=3, NC_HOST_TOTAL_GB=20, NC_EXTRA_ARGS='--host-experts-gb 22
  --chunk <n>' plus '--superchunk 16384' on P6, NC_MEMORY_MAX_GB=22 NC_MEMORY_MIN_GB=22
  NC_MEMORY_SWAP_MAX_GB=0, NC_PROBE=0, NC_MEMAVAIL_MIN_MIB=16384, run_gate_monitor.sh with its 512 replaced by
  the leg's gate and its sampler at 0.2 s instead of 0.5 s.
  P6 uses S=16384, not 8192: at chunk 8192 an S equal to the chunk is the "identity arm" (nc_engine.cu:5513-5514)
  and a wider S is the only way to exercise the carrier itself.
  P7's free VRAM is not predicted: chunk 2048 changes the pool itself (4.2), so it is a residency measurement,
  not a headroom one, and it reuses P5's reserve and gate unchanged.
  Per leg, additionally record: min free VRAM at 0.2 s, the first-chunk dip (f1), the "Host expert budget" and
  "Total VRAM experts" lines, vram_hit_pct, pp, tg, read_bytes, rchar, and the stop-time card3 residue (f6).
  P1 is the leg that matters most for this document: a third reserve separates "staircase with a 37 MiB boot
  drift" from "wrong model", which is the one open question in 1.2.
  NOT worth a boot in this window: any --superchunk 4096 at chunk 8192. The engine refuses it at
  nc_engine.cu:5511-5515 for being below the chunk, so it tests the multiple-of-chunk gate, not the
  carrier-size refusal at :5775-5781 - and that refusal cannot be reached in this VRAM range at all (2.1).
  Order matters: P0 before P1 (same-day pairing and the drift test), P2 -> P3 -> P4 -> P5 one rung at a time,
  and P3 and P4 must both pass a clean 120k before P5 is attempted. P5 before P6 (a carrier needs a known-good
  baseline at the same reserve).
  Effort, from W1's own timestamps: boot to readiness 50-52 s plus 39-52 s load, 8k leg ~110 s, 16k leg
  ~170-230 s, 120k leg ~1135 s, teardown ~60 s, so about 30 min per leg and about 4.5 h for P0-P8. W1 ran 10
  boots and 18 legs in 2 h 03 min.

6. RISKS

  R1  A 300 MiB gate leaves less free VRAM than the unexplained card3 residue at stop (300-904 MiB, 3.1 f6).
      Close f6 first or stage 5/P5 is not interpretable - a "pass" could be another process' transient.
  R2  rocBLAS workspace is allocated lazily after the pool and its OOM path is abort(), not a degraded leg
      (nc_kernels.cuh:24-29). Unmeasured (f1).
  R3  The 14 per-layer pool allocations are 164 x 3.1875 = 522.75 MiB each on card2; the tight card refuses at load, which is
      clean - but only if the engine log survives, and b5b's did not.
  R4  The reserve/free model of 1.2 is exact in form (floor quantization, code-cited) but is anchored on two
      boots that disagree by ~37 MiB, so every free-MiB figure in 2.2 is a low..high range, not a point, and the
      expert counts carry +-14 per card on top of that. A third reserve (leg P1) is the cheapest test that
      separates a staircase-with-drift from a wrong model.
  R5  Gate and target coincide in effect (2.2): a 300 MiB reading requires a gate at or under 300. There is no
      configuration that keeps the standing 512 gate and still shows 300 MiB free, so this is an operator
      decision about the gate, not a tuning knob.
  R6  Every leg is a separate boot, and W1 showed a 1.27x within-boot spread (l1a 52.4 vs l1b 66.3,
      window_summary.txt) with residency that moved boot to boot. Packing changes residency by design, so this
      wave MUST compare 8k/16k pairs inside one boot and pin --host-experts-gb, or the tok/s numbers are
      unreadable (design journal 8.2, R9).
  R7  The two cards bind DIFFERENT things, and the causes are the dense weights. card3 holds 3.97 GiB of dense
      weight against card2's 3.12 GiB (b9_120k_engine.log:5-6) and therefore has less room for experts (144 vs 164
      slots at reserve 1.0), so CARD3 is the binding card for expert count. Because card3 also spends more of its
      VRAM before the pool, it ends up with ~35 MiB MORE free VRAM than card2 at the same reserve, so CARD2 is the
      binding card for the free-VRAM gate. Both are stated per card in 2.2 and no claim mixes them. A per-card
      reserve would be the clean fix but does not exist as a flag (single vram_reserve_gib, nc_engine.hpp:45).

7. OPEN QUESTIONS FOR ORACLE

  Q1  Is 300 MiB free a TARGET or a GATE? Effectively the same request: free VRAM rises with the reserve and the
      launcher rejects a boot below its gate, so a 300 MiB reading implies a gate at or under 300 (2.2, 3.2).
      Recommendation: stage 3, not stage 5 - gate 384, reserve 0.48, 405..442 MiB free, 4634 experts, which is
      99.1% of stage 5's 4676 with ~89 MiB more free VRAM, no need to identify f6, and f1 measured in the same
      window before this gate is read as cleared. Take stage 5 only if
      the operator wants the 300 label, and then f1 and f6 must close first.

  Q2  Does the 384 MiB Windows-WDDM late-allocation floor (low_vram_rules.hpp:44-51) transfer to gfx906 Linux
      in any sense the operator will accept as evidence? If not, stage 5's floor is a preference, not a limit.
  Q3  Superseded by the boot lines and withdrawn as a question: b5a/b9 print experts=7.15 GiB for 164 slots on
      card2 (44.64 MiB each) and 6.28 GiB for 144 slots on card3 (44.66 MiB each) against 14 x 3.1875 = 44.625, so
      BOTH cards run exactly 14 MoE layers and one 44.625 MiB slot-set. The 47.3/43.9 figures rev 3 quoted came
      from differencing two boots, and that difference is the 37 MiB boot-to-boot drift of 1.2, not a layer count.
      Q3 in its old form asked the model for an answer the raw log already gives.
  Q4  Should the carrier row be corrected in the design document before the rev4 review closes? Yes: measured
      terms give 63,856 B/token, i.e. S=4096 is 249.4 MiB, S=8192 is 498.9 and S=16384 is 997.8 MiB per card. The
      design's 63,456 B/token and 247.9 MiB are 400 B/token low, and the missing term is d_groups, which the
      design's own D10 already sizes for S*K - the table is short, not the code.

  Q5  Is a decode-shaped chunk (P7) inside the regime or outside it? It changes no prompt and no protocol, but
      it does change a standing configuration value, so by rule 45 it needs the operator's word - and 4.2's
      +46% residency claim rests on it.
  Q6  Should the launcher copy run/nemochonk-probe-8010.log itself before the gate kill? One line; without it
      every gate failure after b5b is unreadable, which is exactly why the 0.4 anchor in 1.4/2.2 has a measured
      headroom and an inferred slot count.

NOT DONE BY THIS LANE
  no engine code edit, no build, no boot, no GPU work beyond reading idle sysfs counters, no prod 8009 contact,
  no other lane contacted, no staging, no commit. Everything above is arithmetic over the records named plus
  static reading of committed and working-tree code. Any figure not traceable to a file and line above is
  labelled EST and has not been measured.
