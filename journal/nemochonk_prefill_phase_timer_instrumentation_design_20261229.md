NemoChonk prefill phase-timer instrumentation design - 2026-12-29

Lane: read-only analysis. Design only. Nothing in this file was measured by this lane; every
number is quoted from the named source or marked as a static fact this lane read from a file. No
engine edit, no build, no GPU, no boot, prod 8009/8010 untouched, nothing committed. Line numbers
are HEAD 066c703b8f (engine 8c93e80d98; git diff 8c93e80d98..HEAD -- engine/ is empty, so both
agree).

Why this document exists. Three designs ask for the same missing thing: a per-stage clock on the
prefill path, and none of them wants to build it in the other's way. Dense D0 wants
dense_ms/deq_ms/gemm_ms/cvt_ms (dense journal 7, :295-296). The wider expert groups note wants a
baseline MoE s/chunk before any width change (wider journal 15, :430). The CPU expert note wants
C1-C8 and L1-L4 behind a second level (cpu journal 1.2-1.3, :63-108).
The bundled window plan already records that no per-stage profiler exists on this path and that
rocprof is not dependable (prefill_bundled_window_plan :333-336). This note is the one design that
covers all of it, so the next window does not build three overlapping timers (rules 30, 62).

Naming note for the reader coming from the dense journal. Its D0 field name dense_ms is not used
here. Section 2.1 shows why: the 268 trunk GEMM calls of a chunk are spread over all 40 blocks, so
a timer at the dense-FFN call site measures 8 of them. This design reports the block span
(trunk_ms) and the per-call split separately, and says which is which wherever it is printed.

Summary of the five items, in one line each, so a reader can find their item without reading all
of it.
  item 1 (dense)  section 2: per-block event pairs behind level 2, one pinned deq/gemm/cvt sample
                  behind level 3, kept inside nc_kquant_kernels.cu.
  item 2 (CPU)    section 3: C1-C8 plus C7b on rdtsc with one calibration, C3 counted not
                  clocked, L1-L4 read out of the plan, all behind level 2.
  item 3 (MoE)    section 4: one event pair per MoE layer behind level 2, a 128-pair ring for one
                  named layer behind STRATA_NC_MOE_PROBE, plus the static instruction counts that
                  say what the number has to distinguish.
  item 4 (tools)  section 5: perf works for CPU only, rocprof is not dependable on this box, the
                  sampler and rocm-smi are the fallbacks.
  item 5 (code)   section 6: env, output format, the six-step order, and the gates.
  Minimum to implement first: steps 1 and 2 of section 6.3 (MoE layer pair, block span pair), one
  boot, no new allocation, level 1 untouched.

1. WHAT ALREADY EXISTS AT HEAD

1.1 The A1 line and its env
  nc_engine.cu:57-64 nc_stream_stats_env() - a function-local static bool, "non-empty and not '0'".
  nc_engine.cu:100-127 NcStreamStats: enabled/active, 7 accumulated ms fields, tokens/batches/
    cold_experts, and begin() at :118-127 which re-reads the env and zeroes the accumulators.
  nc_engine.cu:2424 the one instance lives on Impl.
  nc_engine.cu:2436-2462 print_stream_stats, one fprintf to stderr, prefix [nc-stream].
  nc_engine.cu:7098-7105 window open (chunk-major path), :7387-7390 window close and print.
  nc_engine.cu:7408-7413 window open (super-chunk path), :7645-7648 print.
  nc_engine.cu:3029, :3643, :3852, :4044 the four inner sites that read stream_stats.enabled.

1.2 What the A1 fields do and do not say (authority: cpu journal 1.1 :56-61, astra 3.3, plus the
  code; the journals' phrasing is corrected here for the super-chunk and overlap-off paths)
  The cpu journal (:58-61) says cpu_join_ms is "the remaining wait after concurrent work, not
  total CPU cost" and that "there is no counter for CPU compute at all". That holds for the
  chunk-major path with overlap on; the code has three different behaviours, not two, and the
  difference decides what any leg can claim:
    chunk-major (S=0) with async overlap on: the pool is started at :3572-3576 and joined at
      :4014-4018, so here cpu_join_ms IS the residual wait after the overlap. On these legs there
      is no CPU-compute number at all.
    chunk-major (S=0) with overlap off: the pool runs synchronously at :4023-4024 and that call is
      NOT timed at all, so cpu_join_ms records nothing for it. On these legs the CPU pool time is
      invisible, not merely reduced to a wait. Worth knowing before anyone quotes cpu_join_ms as
      "the CPU cost on S=0".
    super-chunk (S>0): the pool does NOT overlap the GPU experts. The code's own comment says so
      (:3799-3801: "the pool no longer overlaps the GPU experts here, since each window runs
      synchronously before its add"), and the timer wraps the whole run_groups call
      (:3817-3820). So on these legs cpu_join_ms is the FULL synchronous CPU-pool wall time and is
      already a CPU-compute number, one number for the whole pool.
  Therefore the gap is narrower and sharper than "no CPU counter exists": what is missing is the
  per-phase, per-thread split of that pool time (C1-C8, section 3) and, for chunk-major legs, any
  CPU-compute number at all - with overlap on only the residual wait is recorded, and with overlap
  off even that is missing. Any later report quoting cpu_join_ms must name the path and the overlap
  setting, because the same key means residual wait, nothing, or full pool wall depending on them,
  and calling the super-chunk value a "wait" would understate the CPU cost to zero.
  router_sync_ms covers everything queued before ev_router (:3030-3032), not the router alone.
  There is no counter for any single GPU stage. That is the rest of the gap this design fills.

1.3 Level scheme (one env var, three levels)
  Replace the bool with an int reader at nc_engine.cu:57-64. The rule, stated so it cannot be read
  two ways: the shorthand ">=3 -> 3" in the first version of this section could mean a clamp or the
  literal string, and the DSA plan reads this parser as its authority. The order is:
    1. read the value, trim surrounding whitespace;
    2. empty or unset -> 0;
    3. parse it as a base-10 integer and CLAMP to 3: 0 -> 0, 1 -> 1, 2 -> 2, 3 -> 3, 7 -> 3,
       10 -> 3. A numeric value is never a surprise, and "3" doing what it says removes the trap
       where a user writes 3 and silently gets nothing;
    4. additionally accept the literal string ">=3" as 3, which is the form already written in
       the DSA plan;
    5. anything else (for example "yes", "on", "3x") -> 0 AND one warning line on stderr.
  Note the one behaviour change this makes against today's code: the current boolean
  ("non-empty and first character not '0'") turns "abc" ON; the new parser turns it OFF with a
  warning. That is deliberately the safe direction - off cannot trigger a per-chunk drain.
  Consequence for the DSA plan, stated here because it reads this parser as its authority: its
  rev-4 rule 5 says the strings "3" and "10" fall to level 0 with a warning. Under the clamp above
  they become level 3 instead, so that sentence is superseded and the DSA plan needs a small
  correction in its next revision (rules 3-4 stay as written; only the "3"/"10" consequence
  changes). Nothing else in either document depends on it, and failure for an unknown string is
  still off with a warning.
  Keep NcStreamStats::enabled = (level >= 1) so every existing site keeps working unchanged.
  Add a second predicate perf = (level >= 2). Level 1 must stay byte-identical: the existing
  fprintf at :2449-2460 is not touched and no field is appended to it. All new data goes on new
  lines with new prefixes, so nothing that reads the [nc-stream] line can be affected.
  Collector consequence, found by reading the W2 harness rather than assumed: the per-leg artifact
  is produced by slice_stream_stats.py, which selects lines with startswith("[nc-stream]") at :45
  and writes them as kind= records at :53-62. (The leg-header line is written at :48-49; the
  select is at :45.) A level-2 run would therefore write the new lines to the engine log and then
  silently drop them from the per-leg file. The harness change is one extra select-and-write loop
  in that same script (a second list matched on "[nc-trunk]", "[nc-moe]", "[nc-cpu]",
  "[nc-layer]"), writing lines verbatim; no existing branch of it may change, because
  build_legs_table_w2.py:84-98 depends on the current shape.

2. ITEM 1 - TRUNK (DENSE-PATH) STAGE WALL TIMER, PER CARD

2.1 What "the dense stage" is, and why the call sites alone cannot bound it
  The dense journal calls the whole non-expert projection trunk the dense stage: 268 trunk
  nc_linear calls per chunk (232 of them on the dequant path), 55.46 TFLOP per chunk over the pair,
  27.73 TFLOP per card, against a 76.85 s chunk budget (dense journal 1.3 :66, 1.4 :82-83, 7 :293).
  Those 268 calls are spread over every block: GDP 2 per block, DSA 7, MoE 5 (shared and latent),
  Dense FFN 2 (dense journal 1.4 :71-76). So only 2 calls per dense block, 8 of 268 in total,
  sit at the dense FFN site below.
    Dense FFN site, chunk-major, inside the pre_dispatch lambda (:7194-7239):
      :7222-7224 wide read rmsnorm into d_ffn_in
      :7225 nc_linear w1 (dense.w1)
      :7227 clamped_relu2_inplace
      :7228 nc_linear w2 (dense.w2)
      :7229-7231 wide write
    Same site in super-chunk Pass A, inside the c0 loop (:7512-7563):
      :7550-7552 read, :7553 w1, :7556 relu, :7558 w2, :7560-7562 write.
  Consequence for the design: a timer around only :7225/:7228 measures those 8 calls, i.e.
  4.95 TFLOP per chunk (4 blocks x 2*P*M with P = 2*12288*3072 and M = 8192, dense journal 1.4
  :76/:82) or 8.9% of the 55.46 TFLOP trunk. That is NOT the stage the D0 gate asks about, and
  calling it dense_ms would recreate exactly the unmeasured-denominator problem this document
  exists to remove. So the design measures two nested things and names them differently.
  All 268 calls reach nc_linear (nc_kernels.cu:1367-1400) and, for a Q8_0 weight on an
  fp32-preferred device, the fp32_pf branch of nc_kquant_linear (nc_kquant_kernels.cu:1561-1572):
  dequant :1565, activation cast :1566, GEMM :1567-1570 (nc_tuning::launch :1567, cublasGemmEx
  fallback :1568), result cast :1572. One probe there therefore covers every call in the trunk,
  which is why the per-call detail belongs at that site and not at the call sites.

2.2 Level 2 - per-block, per-card span (the cheap half)
  Mechanism: one cudaEvent pair per BLOCK, recorded on g.stream at the block's own boundaries:
  e0 at the top of the per-block loop body - chunk-major :7186-7188, Pass A :7502-7503 - and e1 at
  the block's own last trunk point, always BEFORE the MoE hand-over, so a non-MoE block records it
  too: chunk-major :7262 (the blank line before the MoE test at :7263) and Pass A :7572 (the blank
  line after the c0 loop closes at :7571 and before "if (!moe) continue" at :7573, which IS that
  test and cannot carry the record). A record placed inside the MoE branch would silently lose the
  4 dense blocks' spans (and any GDP/DSA block that carries no MoE), so those blocks would appear
  to cost zero. This is the one placement detail in 2.2 that must not be moved.
  What the span deliberately excludes, so nobody later "fixes" it: for gi > 0 the cross-card bridge
  copy is queued on g.stream just before the block loop (:7174 or :7180 chunk-major, :7479-7495
  Pass A), and it is outside the pair because e0 is recorded at the top of the block loop, after
  those copies. That copy is a cross-card fact, not this block's trunk cost, and it must not be
  attributed to the first block of a card. Its own cost stays visible in the level-2 wall and in
  the stream sampler.
  Everything the block queues for itself, including all of its nc_linear trunk calls, is between the
  two, so the pair costs 2 events per block and touches no call site.
  What that number is and is not: it is the block span, i.e. the trunk plus the mixer kernels and
  the norm/wide ops queued in the same region. Summed over the 40 blocks and both cards it is the
  trunk region of the chunk, which is the quantity the D0 gate compares against GPU busy time
  (dense journal 7 :335-336). It is NOT the GEMM-only time; that split comes from 2.3.
  Reading them needs one drain, and the existing syncs cannot be borrowed: the
  chunk-major path syncs gl.stream only on the last chunk and only when logits or a deferred sync
  asks for it (:7363-7384), and the super-chunk path the same way (:7626-7641). cudaEventElapsedTime
  on an event the stream has not reached returns cudaErrorNotReady, so a sync is unavoidable.
  Therefore: at level >= 2 only, print_stream_stats performs one cudaStreamSynchronize(g.stream)
  per card before reading any event. Placement inside that function matters, because it computes a
  second wall itself: wall_ms at :2442 from s.t_start_ms, while chunk_wall_ms arrives as an already
  evaluated argument from :7389 / :7647. Both must stay clean, so the drain is inserted after the
  derived fields are computed (:2443-2448, ending at "share") and before the first event read. A
  drain anywhere earlier would inflate wall_ms; anywhere later is fine but the order above is the
  simplest to verify. Its own duration is measured and printed as drain_ms in the [nc-trunk] header
  line, so a reader sees exactly what the drain cost.
  The drain is per card and needs cudaSetDevice(g.dev_id) before each cudaStreamSynchronize: event
  reads are device-context operations, and by the time print_stream_stats runs the current device
  is the last card only (set at :7292-7293 for the head, re-set at :7596 in the super-chunk path).
  So iterate impl_->gpus, set each device, sync, read. No restore is needed because the function
  only prints and every caller sets its own device before queuing work.
  Consequence that must be stated with every level-2 leg: a level-2 run drains the stream once per
  card per chunk, so its wall is not directly comparable to a level-1 wall. Level 2 exists to
  attribute time inside a chunk; level-1 and level-0 runs remain the performance reference.
  Storage: events are created per GpuCtx beside ev_sc_groups (:5752-5764) with
  cudaEventDefault (timing must be enabled; every existing event at :5752-5764, :6167-6168 is
  created with cudaEventDisableTiming and cannot be reused for this).
  Bound on the need: every W2 boot prints the placement, blocks 0..19 on card2 and 20..39 on card3
  (out/nemochonk_window_..._w2/b3_s8192_engine.log:3 and :7-8), so at most 20 blocks per card.
  Level 2 needs one span pair per block (at most 20) plus one stage pair per MoE block, and the
  28 MoE blocks sit roughly 14 per card but the split need not be even. Allocate 32 span pairs and
  32 stage pairs = 128 events per card: that covers 20 blocks and up to 32 MoE blocks on one card,
  so no placement can overflow it.
  Accumulators: add to NcStreamStats (beside :110-116) a double trunk_ms (sum of block spans) and
  an int64_t trunk_blocks, plus a per-card std::vector<float> block_span_ms and
  std::vector<int> block_id for the top-5 list. The deq/gemm/cvt split is NOT stored here: it
  lives in the TrunkSample that nc_trunk_prof_take returns (2.3) and is printed from it. Keep all
  of these names separate from dense_ms (which dense journal 7 :295 would otherwise imply covers
  the whole stage) so nobody later reads a block span as a GEMM time.
  Attribution hand-off: the events are read inside print_stream_stats after the per-card drain
  described above, so the numbers are per forward call like the A1 line and are produced at exactly
  the one place that already owns the [nc-stream] print (:2436-2462). No new read-out function and
  no new call site are introduced.
  Pass criterion (dense journal D0 :335-336, restated against the corrected quantity): the
  per-block spans plus the per-card [nc-moe] stage must account for the chunk's GPU busy span within
  5%, and the top-5 block list by ms must be printed so one slow block is visible without a
  profiler.

2.3 Level 3 - the deq/gemm/cvt split, kept inside nc_kquant_kernels.cu
  The dense journal's open Q1 (:372-373) asks whether a print in nc_engine.cu is acceptable. It is
  not needed: the split lives wholly in nc_kquant_kernels.cu (and its header) and is read out by
  the one print that already exists.
  New file-static API in nc_kquant_kernels.cu, declared once in nc_kernels.cuh:
    nc_trunk_prof_level() - int, read once into a static; 0 unless the level is 3 under the 1.3
      parser, i.e. STRATA_NC_STREAM_STATS set to 3 or more (or the literal ">=3").
    nc_trunk_prof_set_device(int dev) - the caller's device, so the probe records on the right one.
    nc_trunk_prof_begin() / nc_trunk_prof_end() - arm or disarm for the next qualifying call.
    nc_trunk_prof_take(TrunkSample& out) - returns the one pending sample (deq_ms, gemm_ms, cvt_ms,
      M, N, K, call_index) and clears it; called from print_stream_stats after the per-card drain.
      Returns "no sample" when nothing was armed, so a level-3 run with no qualifying call prints
      TRUNK_CALL with all fields -1 rather than a fabricated zero.
  Events inside the fp32_pf branch: e0 before :1565, e1 after :1566 (dequant), e2 after :1570
  (GEMM), e3 after :1572 (cast). Four events per sampled call, read under the recorded device.
  Sampling policy - this is the part that decides whether the number is usable:
    select by SHAPE, never by call order, because the block order is not something this note has
    established. Default target: the first dequant-path call in the chunk whose N*K is at least
    1e6, which picks a large weight rather than a 4-row indexer projection. The choice is made with
    a host-side integer compare per call, so it costs nothing on the stream.
    Print the sampled M, N, K and the call index with the split, so the sample is identifiable in
    every leg and a reader can see whether it is the same call as last time.
    Refuse to report a split when the sampled call is not on the dequant path: F32 weights skip
    :1561-1572 entirely and the journal counts 232 of 268 calls on that path (dense journal 1.3
    :66). A split reported for an F32 call would be an empty measurement.
  Why not all 268 calls by default: 268 x 4 = 1072 live events plus 1072 elapsed-time reads per
  chunk, about 8.5 KiB of handles and 1072 host reads. A chunk-end sweep is mechanically possible -
  after the one level-2 drain all of those events have completed, so no per-call read is needed -
  and this is therefore a cost and readability choice, not a correctness one. One pinned sample
  answers the D0 question with one line instead of 268; a full sweep, if it is ever wanted, is a
  separate probe run at level 3 that prints an aggregate and the worst five calls, not a default.
  Extrapolation rule, stated so nobody over-claims: the split is a RATIO (deq:gemm:cvt) measured on
  one pinned call. It is reported as that ratio plus that call's absolute ms, and it is NOT scaled
  onto trunk_ms, because trunk_ms also contains mixer, norm and wide-op time that this probe never
  sees. Combining them is a reader's judgement, made with both numbers printed.

2.4 What this settles and what it cannot
  Settles: with 2.2, whether the trunk region is 5 s or 15 s per chunk (dense journal 7 :307-309);
  with 2.3, whether its cost sits in the dequant, the GEMM, or the two casts, and hence whether
  option (a) of the dense journal (a cached f32 weight, worth 10.6 ms, dense journal 2 :123-124)
  is even measurable against the noise.
  Cannot settle: the rate inside the GEMM (tile shape, LDS behaviour). That needs a GPU counter
  tool, which section 5 shows is not dependable on this box. Any residual after the sampled split
  must be attacked by a measured kernel A/B change, not by a counter.

3. ITEM 2 - CPU POOL COUNTERS C1-C8 AND PER-LAYER L1-L4, LEVEL 2

3.1 Definitions are already written down and are not restated
  C1..C8 and L1..L4 with their cost analysis: cpu journal 1.2 :63-93 and 1.3 :95-108. This section
  gives only the implementation face (clock, storage, dump, gate).
  One counter is added here and is not in that list: C7b kq_serial_us (3.3). It exists because
  the cpu journal's phase model assumes four parallel phases, and the code has two serial
  fallbacks (:1085-1089, :1098-1101) that would otherwise disappear into another phase's number.

3.2 Clock choice: rdtsc, with the evidence
  /proc/cpuinfo on this box carries constant_tsc, nonstop_tsc and rdtscp (read this session; flags
  == 3 of the three, 16 logical CPUs). So the TSC is invariant across frequency changes and the
  per-core value is synchronised, which is what makes a cheap serial read valid here.
  Add to nc_cpu_mxfp4.cpp beside cpu_relax() (:29-37):
    static inline uint64_t nc_cpu_tsc() - __builtin_ia32_rdtsc() on x86, the same pattern the
    existing cpu_relax uses; on aarch64 fall back to std::chrono::steady_clock.
    One-time calibration at pool construction (:611-623): ticks per microsecond measured against
    CLOCK_MONOTONIC over about 10 ms, stored in a member.
  Never call clock_gettime on a per-row or per-tile path. The ONLY clock_gettime in this design is
  that single calibration.
  Print the measured ticks/us in the level-2 header line. If a future box virtualises the TSC the
  number moves and the reader sees it immediately instead of trusting a wrong conversion.

3.3 Where each counter is taken
  | id | site | reads |
  | C1 w1_us[tid] w1_rows[tid] | around the phase-0 tile loop, nc_cpu_mxfp4.cpp:776-876 | 2 per worker phase |
  | C2 w2_us[tid] w2_rows[tid] | around the phase-1 tile loop, :898-1008 | 2 per worker phase |
  | C3 act_n act_sat_n | counted at :804-810 :826 :841 :855 :872 vs :92-96 | 0 clocks, 2 adds per row |
  | C4 red_us[tid] red_elems | phase 3 :886-897, serial tail :1098-1101 | 2 per phase |
  | C7 phase_us[4] | inside run_phase :1063-1078 (calls at :1080 :1083 :1092 :1096) | 2 per phase, coordinator |
  | C7b kq_serial_us | the serial kq_quant variant :1085-1089, when phase 2 is skipped | 2 per call |
  | C5 spin/yield/park per worker | :726-742 (spin then yield), :744-755 (park) | 3 per wake cycle |
  | C5b same three on the coordinator | async_loop :648-652, :655-664, :668-674 | 3 per wake cycle |
  | C6 join_spin/join_yield | run_phase :1075-1077 (pure spin), wait_groups_async :710-718 (spin then yield) | 2 per join |
  | C8 lane_occupancy | derived from C1, C2, C7 | none |
  The phase numbering is not sequential in wall order: phase 0 (:1080), then phase 2 (the K-quant
  intermediate quantize, :1081-1091), then phase 1 (:1092), then phase 3 (:1095-1102). Report the
  phases by name, not by index, so a reader is not misled by the call order.
  Two of the four phases are conditional, and neither may print 0 when it did not run:
    Phase 2 runs only when has_kq_groups_ and total_toks >= 4 and num_threads_ > 1 (:1081-1083).
      Otherwise the same quantize runs serially on the engine thread at :1085-1089, inside the
      phase-1 span. That path gets its own clock, C7b kq_serial_us, so the serial work is not
      hidden inside phase 1's number.
    Phase 3 runs only when out_elems >= 4096 and num_threads_ > 1 (:1095). Otherwise the reduce
      runs serially at :1098-1101, which is exactly what C4 red_us already covers (:886-897 and
      :1098-1101 are one counter), so C4 needs no variant and phase_us.reduce is reported as -1
      with red_us carrying the number.
  A printed 0 for a phase that never ran would be read as "that work was free", which is wrong.
  Rule kept from the cpu journal (:83-88): C3 is COUNTED, never clocked per row; if a duration is
  ever wanted it is rdtsc on every 16th row, scaled, clearly labelled as sampled.
  Storage: per-thread arrays sized num_threads_ in nc_cpu_mxfp4.hpp beside the existing per-pool
  arrays (:105-135), a CpuPoolStats struct in the header, reset in run_groups (:1015-1035) and in
  start_groups_async (:687-708), and one new CpuMxfp4Pool::stats_take(CpuPoolStats&) that the
  engine calls once per chunk. Per-thread accumulation only: no shared atomic on the hot path.

3.4 L1-L4 per layer
  L1 (the CPU group-size histogram) and L2 (n_gpu_groups, n_cpu_groups, n_peer_groups per layer) are
  pure counts over data already in the plan, so they cost one pass over a vector that is being
  visited anyway.
  Computed from the plan, not timed: MoeDispatchPlan at nc_engine.cu:2878-2903 already holds
  cpu_groups (:2895) and cpu_windows (:2899), n_gpu_groups (:2880), n_peer_groups (:2882),
  cold_pcie (:2900), promote_candidates (:2901). A group's own width is in
  CpuExpertGroup::count (nc_cpu_mxfp4.hpp:40), so L1 is a switch over count 1..8 and L2 is three
  integers already stored in the plan - neither needs a new field.
  Bucket push sites to count from, all already looping over experts: chunk-major :3147-3172
  (host_resident group push :3150-3161, cold push :3165, promote push :3167-3171), the grouped
  tail cut :3390-3408 (:3406 push), the super-chunk window push :3372, hot promotion :3267.
  L3 (distinct CPU / streamed / VRAM expert ids) needs one 512-bit mask per class per layer = 64 B,
  filled in the same loop that already visits every expert (:3311-3410): no extra pass.
  L4 (per-layer cpu_join_ms, meaning per 1.2, plus the four phase_us) needs NcStreamStats reachable
  from finish_moe_routed (:3846) and finish_moe_routed_superchunk (:3635); both already take
  MoeDispatchPlan and stats, so pass the pool snapshot in the plan instead of adding a parameter.

3.5 Cost and gate
  What this adds on top of A1, said per path because of 1.2: on a super-chunk leg cpu_join_ms
  already gives the pool's total, and C1-C8 split it into phases and threads. On a chunk-major leg
  cpu_join_ms gives only the residual wait with overlap on and nothing at all with overlap off, so
  C1/C2/C7/C7b are the FIRST CPU-compute numbers that path has ever had. That is the concrete
  answer to "which legs gain what", and it is why step 3 of 6.3 is not redundant with A1.
  All of the above is behind perf (level >= 2). Level 0/1 pays one predictable branch per site and
  nothing else, exactly as the A1 instrumentation does today. The per-tile clocks are under 1% of a
  15-30 us tile by the cpu journal's own arithmetic (:80-82); the row counters are two integer
  increments and are the reason C3 is not clocked.

4. ITEM 3 - MoE GPU STAGE TIMER, LAYER / GROUP / EXPERT

4.1 The kernel pair and its launch sites
  Kernels: k_mxfp4_w1_act_grouped (nc_kernels.cu:4008-4098) and k_mxfp4_w2_accum_grouped
  (:4100-4184), launched by nc_mxfp4_experts_gpu_grouped (:4678-4710) at :4702 and :4707.
  The TC pair exists but is compiled out on HIP (:4687 forces use_tc = false), so on this box the
  two non-TC kernels are the whole stage.
  Call sites, all in nc_engine.cu:
    :3537 peer grouped (with :3530 the K-quant twin)
    :3628 super-chunk grouped, inside launch_superchunk_experts (:3586-3632)
    :3891 chunk-major grouped (K-quant twin :3878), batched twin :3886
    :3984 cold streamed grouped (K-quant twin :3977)
  Which of those a prefill chunk actually takes: plan.use_grouped_gpu = (T > 1 || sc_rows > 0)
  (:3058), so every prefill arm is grouped and the batched twin (:3886, nc_mxfp4_experts_gpu_batched
  at nc_kernels.cu:3987) is the decode path. A prefill timer can therefore ignore the batched
  kernels entirely and still claim coverage; the K-quant twins stay in scope only if a leg runs a
  K-quant expert set, which W2 did not: KQ_exp=0 in
  out/nemochonk_window_..._w2/b3_s8192_engine.log:6.
  Layer boundaries to hang the numbers on: sync_and_dispatch_moe (:3019, router wait at :3030-3032),
  finish_moe_routed_superchunk (:3635), finish_moe_routed (:3846), launch_superchunk_experts
  (:3586). The cold stage already has its own events (:6167-6168) and its own A1 fields
  (cold_read_ms, h2d_copy_ms, gpu_sync_ms) - do not duplicate those.

4.2 Level 2 - one event pair per LAYER per card
  Sites: record stage0 immediately before sync_and_dispatch_moe and stage1 immediately after
  finish_moe_routed returns - chunk-major :7266-7269, super-chunk :7578-7581. One pair per MoE
  block per card. The model has 28 MoE layers (wider journal 15 :439) over 2 cards, so about 14
  pairs per card per chunk, and 32 preallocated stage pairs cover any split of those 28 blocks.
  The same pair also serves the [nc-layer] line (3.4), which is why L2 costs no clock of its own.
  Note what the pair therefore contains: also the cold streamed experts, the peer join and the CPU
  pool work, because all of those run inside those two calls (:3560-3578, :3799-3825, :3993-4030).
  On a super-chunk leg the pool runs synchronously in there (:3799-3801), so that portion is real
  CPU compute sitting inside the MoE stage; on a chunk-major leg it is either an overlap plus a
  residual wait or, with overlap off, an untimed synchronous run (:4023-4024). The A1 fields inside
  the pair (cold_read_ms, cpu_join_ms, router_sync_ms) let a reader see which, and 1.2 says how to
  read cpu_join_ms per path. The design does not subtract anything silently.
  Read inside the level-2 drain described in 2.2, once per card per chunk. Print one [nc-moe] line
  per layer with: layer index (global block number), card, stage_ms, n_groups, n_rows, max_g,
  n_cold, n_peer, n_cpu_groups. Group and expert shape come from the plan counters, not from a
  timer, and that is deliberate: what has to be tested is ms per row at a known group width, and the
  width is already in the plan.
  Per-card and per-layer accumulation goes into NcStreamStats beside the trunk fields.

4.3 Level 3 - per-launch pairs for ONE named layer
  A ring of 128 timing event pairs (256 events) per card, ARMED only for the layer named by
  STRATA_NC_MOE_PROBE=<block index> and READ at the chunk-end level-2 drain in print_stream_stats,
  not at that layer's end (recording stops at the layer's end; reading there would need its own
  sync). That drain is the one from 2.2, so the ring adds no synchronisation of its own. This
  yields per-launch ms and the group-size histogram together, i.e. ms per row against G, which is
  the number the width decision needs (wider journal 3, :116, and its risk table :396-397).
  128 pairs is chosen because a layer is about 40 launches at S=8192 (comment at
  nc_engine.cu:3593-3594), so one layer fits the ring and no reading is overwritten mid-layer.
  Do not enable it for every layer: 28 layers x 40 launches exceeds one ring and the per-launch
  readings would then depend on which launch came last.
  Per-launch pairs must be recorded around the two launches only, i.e. around :4702 and :4707 of
  nc_mxfp4_experts_gpu_grouped, not around the engine-side call: the engine-side call also contains
  the group H2D copy and its wait (:3597-3599). Those two events are the only place where a
  kernel-only ms exists without a profiler, and they are why this level is worth its 256 events.
  The ring reuses the level-2 drain to read its events, so it adds no second sync. Setting
  STRATA_NC_MOE_PROBE without level >= 2 must therefore print one warning line and leave the ring
  off, otherwise the reads would return cudaErrorNotReady and the probe would look broken instead
  of misconfigured.

4.4 The caveat that must travel with every number
  A cudaEvent pair measures STREAM-ELAPSED time between two points. If the host starves the stream
  between the two records, the gap is counted. On this path the host does starve the stream - it
  runs roughly 40 launches ahead, reads experts over PCIe and joins the CPU pool. Therefore:
  per-layer stage_ms is an upper bound on kernel time, and it must always be printed beside the
  launch count and row count so a reader can see whether the time is per-row cost or host gaps.
  Kernel-only time comes from the level-3 ring (records immediately before and after a launch), and
  the difference between the two is itself a measurement worth having: it is the host-side
  feeding cost of the MoE stage.

4.5 Static facts this lane read, which shape what the timer must distinguish
  Extracted and disassembled from the release build object this session:
  out/window_binaries_20261229_superchunk/standalone_gfx906_build/CMakeFiles/nemochonk_core.dir/
  nc_kernels.cu.o -> run/nc_meta_probe/nc_kernels.cu.o-offset106496-size456552.co
  -> run/nc_meta_probe/dis.txt (llvm-objdump -d, ROCm 6.1.0).
    k_mxfp4_w1_act_grouped: 1301 static instructions, 98 v_fmac (88 inside the single hot loop),
      15 global_load of which 13 are dwordx4, 12 ds_ instructions (8 ds_read, 1 ds_write) for the
      per-group activation staging, vgpr_count 50, sgpr_count 54, 0 spills, private_segment 0,
      wavefront 64.
    k_mxfp4_w2_accum_grouped: 1251 static instructions, 96 v_fmac, 15 global_load, 5 ds_
      instructions and none of them a read or a write of data (no shared-memory weight staging),
      vgpr_count 52, sgpr_count 59, 0 spills.
    Largest backward-branch region of W1 (the token loop): 957 instructions, of which 690 are
      vector and 88 are FMA. So 9.2% of all instructions and 12.8% of the vector instructions in
      the loop are FMA.
    Non-FMA vector weight in that loop: 141 v_cndmask_b32_e64, 78 v_lshlrev_b32_e32,
      76 v_and_b32_e32, 33 v_mul_f32_e32, 32 v_bfe_u32, 32 v_and_or_b32, 32 v_cvt_f32_ubyte0_e32
      (424 unpack/select/shift/multiply ops), plus 88 s_cmp_eq_u32 with 88 s_cselect_b64 on the
      scalar side.
  Static density comparison, which is the useful part: the wider-groups note's op model counts
  8 FMA out of 23 operations per token, i.e. 2.9 emitted ops per FMA (wider journal 3 :104-105).
  The compiled token loop carries 690 vector instructions for 88 FMA, i.e. 7.8 vector ops per FMA,
  and 424 of those 690 are unpack/select/shift/multiply (4.8 per FMA). So the emitted code spends
  roughly 2.7x more vector slots per FMA than the model assumes, and the excess is almost entirely
  the MXFP4 unpack and the group select, not arithmetic.
  What that does and does not prove: it is a static instruction-count fact and it is consistent
  with a large part of the 4.4-5.9x gap (wider journal 15 :437-448), but it cannot be turned into
  seconds without a dynamic count. There are no spills, so the note's spill risk (:397) is not the
  explanation. This is precisely why the timer must report ms per row at a known G, with the group
  histogram beside it: a width change that raises FMA density has to show up there, and if it does
  not, the residual belongs to the unpack/select mix above.

5. ITEM 4 - EXTERNAL PROFILERS IN A WINDOW: WHAT WORKS, WHAT DOES NOT

5.1 perf - usable, CPU side only (verified on this box this session)
  perf 7.0.14 present, kernel.perf_event_paranoid = 2.
  Works for the engine's own processes: perf stat -p <pid> -e
  task-clock,cycles:u,instructions:u,branch-misses:u,cache-misses:u,stalled-cycles-frontend:u
  against a 1 s busy loop returned 100% enabled for all six events; perf record -F 499 -p <pid>
  produced 572 samples with 0 lost.
  Does NOT work: anything kernel-mode (paranoid 2 blocks cycles:k), AMD IBS (ibs_op, ibs_fetch are
  present as PMUs but need kernel access), and any GPU block counter through perf - the only GPU
  PMUs here are amdgpu_2/amdgpu_3 (2 events each) and amdgpu_df_2/amdgpu_df_3 (8 events each);
  per-thread GPU mode is rejected ("enable system wide with -a") and -a is refused at paranoid=2
  (both tried this session). The engine's release binary keeps .symtab and has no .debug_*
  sections, so perf report resolves typed C++ names (nm -C shows
  CpuMxfp4Pool::run_single_range etc.) but no source lines.
  Procedure, one boot, one 8k leg:
    1. perf stat -p <engine pid> -e task-clock,cycles:u,instructions:u,context-switches -x, \
         -- sleep 300 > run/perf_stat_w2.txt   (start before the request, stop after it)
    2. perf record -q -F 499 -p <engine pid> -o run/perf_w2.data -- sleep 300, then
       perf report -i run/perf_w2.data --stdio --sort symbol for the per-thread CPU split.
  Expected size of the record file: 499 Hz over a 90 s leg is about 45k samples, a few MB.
  Window length, from what this box already produced in W2: boot load 41.7 s (the [nc] Loaded
  line, out/nemochonk_window_..._w2/b1_control_engine.log:4) plus a leg wall of 85.7-109.2 s at 8k
  and 162.0-190.0 s at 16k (legs_table.csv, column wall_s; 8k rows 100.1, 100.9, 85.7, 109.2, 89.5,
  16k rows 164.9, 162.0, 185.3, 190.0). Plan 4-6 minutes per 8k leg including boot.
  What it buys that C1-C8 cannot: IPC, stalled-cycles-frontend and which thread (coordinator vs
  worker) burns the cycles. It is the only way on this box to see whether the CPU stage is
  instruction-bound or stalled, and it costs no code.

5.2 rocprof - NOT dependable here, and already recorded as such
  rocprofv3 exists only in ROCm 7.x trees: /opt/rocm/bin/rocprofv3 (7.15.0) and
  /opt/_rocm-6.4.4/bin. The engine links the 6.1.0 userspace (libamdhip64.so.6,
  libhsa-runtime64.so.1.13.60100, and the xnack librocblas.so.4), and 6.1.0 ships only
  librocprofiler-register.so.0.3.0 whose exported API is two symbols
  (rocprofiler_register_error_string, rocprofiler_register_library_api_table) against 0.6.0's seven
  (the extra ones include rocprofiler_register_attach and _invoke_all_registrations, which is how a
  7.x tool hooks a loaded runtime). The 6.1.0 HSA runtime itself imports exactly those two symbols
  and nothing else (nm -D --undefined-only on libhsa-runtime64.so.1.13.60100 shows
  "U rocprofiler_register_error_string" and "U rocprofiler_register_library_api_table"), so a 7.x
  tool would have to interpose a library whose whole contract in this process is those two calls.
  This matches the earlier record, journal/nemochonk_prefill_bundled_window_plan_20261229.md
  :333-336.
  If someone wants one attempt anyway, the exact command and the pass criterion:
    PATH=/opt/rocm/bin:$PATH LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib \
      /opt/rocm/bin/rocprofv3 --kernel-trace --stats -d run/rocprof_w2 -o nc -- <engine argv>
  What that command actually does, so the attempt is not blind: rocprofv3 is a python launcher
  (/opt/rocm/bin/rocprofv3:1-3) that preloads the tool library
  /opt/rocm/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so and prepends /opt/rocm/lib to
  LD_LIBRARY_PATH (:304, :1577-1617). Both register libraries carry
  the same soname (librocprofiler-register.so.0), so the preload can interpose, but then the 6.1.0
  HSA runtime's two registration calls go to a library built for a newer client interface. That is
  the failure mode to watch for, and it is why the attempt is a single 5-minute boot and not a
  tuning exercise.
  Duration: about 4-6 minutes of wall, the same window budget as 5.1 (boot 41.7 s plus one leg).
  Call it FAILED and fall back to 5.3 if the boot aborts, if the engine prints an HSA init error,
  if no kernel records are written, or if the kernel list lacks the two mxfp4 grouped kernels. Do
  not spend a window iterating on it: nothing else here depends on it. This lane did not run it,
  because starting the engine is outside this lane's remit.

5.3 The dependable substitutes, both already on disk
  out/nemochonk_window_..._w2/run_gpu_sampler.py: card2/card3 busy, sclk, power, VRAM at 0.5 s from
  sysfs. Reuse it; do not write a second sampler (rules 30, 62).
  /opt/rocm-6.1.0/bin/rocm-smi exists with --showuse/--showclocks/--showpower, but the sampler
  already reads the same sysfs files, so rocm-smi is only a manual cross-check.

6. ITEM 5 - ENV, OUTPUT FORMAT, AND THE MINIMUM SET TO IMPLEMENT FIRST

6.1 Env
  STRATA_NC_STREAM_STATS=0/1  today's behaviour, byte for byte.
  STRATA_NC_STREAM_STATS=2    adds the [nc-trunk], [nc-moe], [nc-cpu], [nc-layer] lines.
  STRATA_NC_STREAM_STATS=3    adds the sampled [nc-trunk] TRUNK_CALL split (2.3). Any numeric value
                              above 3 is clamped to 3, and the literal ">=3" is also accepted as 3;
                              the full parse rule is 1.3.
  STRATA_NC_MOE_PROBE=<block> per-launch ring for one layer (4.3). Unset means off. It is armed at
  the named layer and its per-launch events are READ at the chunk-end level-2 drain, inside
  print_stream_stats, so it does nothing unless the level is 2 or more: without that drain the
  reads would return cudaErrorNotReady. In that case it prints one warning line and stays off,
  instead of silently doing nothing.
  Exactly one new variable (STRATA_NC_MOE_PROBE); the levels are added to the variable that already
  exists. Nothing is on by default, and no existing default changes (rule 12).

6.2 Output format
  Fixed key=value, stable key order, one line per kind, prefixes that the existing parsers ignore:
    [nc-trunk] kind=TRUNK card=%d drain_ms=%.3f trunk_ms=%.3f blocks=%lld top5=%s
    [nc-trunk] kind=TRUNK_CALL card=%d dev=%d call=%lld M=%d N=%d K=%d deq_ms=%.3f
      gemm_ms=%.3f cvt_ms=%.3f        (all fields -1 when nothing was sampled, see 2.3)
    [nc-moe] kind=MOE card=%d layer=%d stage_ms=%.3f kernel_ms=%.3f host_gap_ms=%.3f
      groups=%d rows=%d max_g=%d cold=%d peer=%d cpu_groups=%d
      kernel_ms and host_gap_ms come from the level-3 ring (4.3) and print as -1 whenever the ring
      is off, so a reader never mistakes a stage_ms for a kernel time (4.4).
    [nc-cpu] kind=CPU tsc_per_us=%.3f threads=%d phase_us=w1:%.3f,kq_quant:%.3f,w2:%.3f,reduce:%.3f
      w1_us=%.3f w2_us=%.3f red_us=%.3f red_elems=%lld kq_serial_us=%.3f
      act_n=%lld act_sat_n=%lld
      worker_spin_us=%.3f worker_yield_us=%.3f worker_park_us=%.3f
      coord_spin_us=%.3f coord_yield_us=%.3f coord_park_us=%.3f
      join_spin_us=%.3f join_yield_us=%.3f lane_occ=%.3f
      worker_* are C5 summed over all worker threads, not averaged, so a reader divides by the
      printed threads value when a per-thread figure is wanted; coord_* are C5b on the single
      coordinator thread; join_* are C6 on the engine thread that called run_groups. Keeping them
      on separate keys is what makes "spin versus work" readable without arithmetic.
    [nc-layer] kind=LAYER block=%d cpu_groups=%d hist=%s gpu_groups=%d peer_groups=%d cold=%d
      distinct_cpu=%d distinct_streamed=%d distinct_vram=%d cpu_join_ms=%.3f
      hist= is L1, the group-size histogram of the CPU groups for that block, printed as
      "1:12,2:40,3:8" so it stays one token and needs no escaping.
      cpu_join_ms in this line keeps the A1 meaning and therefore 1.2's per-path reading: on S>0
      legs it is that block's synchronous pool wall, on chunk-major legs with overlap on it is a
      residual wait, and with overlap off nothing. It is printed only so the two can be compared
      per layer; the [nc-cpu] line is the one to quote for CPU cost.
      top5= in the TRUNK line uses the same form, "block:ms;block:ms;...", so one slow block is
      readable without a second pass over the per-block vectors (2.2 pass criterion).
  Convention used consistently: a field that was never sampled prints -1, never 0. That applies to
  a skipped TRUNK_CALL (2.3), to the level-3 kernel split (4.3) and to phase_us.reduce when the
  serial reduce ran instead (3.3). Every other CPU field is always a real measurement, because
  every other phase is timed on both of its paths.
  phase_us uses the names w1, kq_quant, w2, reduce in the wall order described in 3.3 (phase
  indices 0, 2, 1, 3), so no reader has to remember the numbering.
  The existing A1 line at nc_engine.cu:2449-2460 is not modified, and no new field is appended to
  it, so level 1 stays byte-identical and the table builder
  (out/nemochonk_window_..._w2/build_legs_table_w2.py:84-98) keeps working untouched. The one
  harness change needed is in slice_stream_stats.py (:45 select, :53-62 kind= write): one added
  select-and-write pass for the four new prefixes, next to the existing [nc-stream] pass and not
  replacing it.

6.3 Order of implementation, with reasons
  | step | what | files | why in this order |
  | 1 | per-layer MoE stage pair, [nc-moe] | nc_engine.cu | settles the 4.4-5.9x denominator every wider-group multiplier rests on (wider 15 :447-448) |
  | 2 | per-block span pair, [nc-trunk] | nc_engine.cu | D0: decides 5 s vs 15 s for the trunk, i.e. whether the dense track is worth any work (dense 7 :307-309) |
  | 3 | C1 C2 C7 C7b C5 C5b C6, [nc-cpu] | nc_cpu_mxfp4.cpp/.hpp | cheapest clocks; answers spin versus work, which cpu_join_ms alone cannot on either path |
  | 4 | L1 L2 per-layer counts, [nc-layer] | nc_engine.cu | printing of counters that already exist |
  | 5 | sampled deq/gemm/cvt split (level 3) | nc_kquant_kernels.cu | only after step 2 shows the trunk is worth splitting |
  | 6 | C3 C4 C8 L3 L4 | both | largest cost, only needed if steps 3-4 leave a question open |
  Steps 1 and 2 are the minimum set. They are two event pairs and two print lines, they need no
  CPU-side change at all, and each closes a denominator that another design already waits on.
  Everything from step 3 on is CPU-side detail, and it is only worth its cycle if the GPU numbers
  from steps 1-2 leave the CPU path as the remaining unknown.
  Build cost for each: the W2 build measured 62 s for a 20-edge incremental ninja build
  (out/nemochonk_window_..._w2/BUILD_NOTES.txt:122), so every step above is a one-minute rebuild
  plus one boot.

6.4 Gates before any of it is trusted
  1. Level 1 byte identity: rerun one 8k leg with STRATA_NC_STREAM_STATS=1 and diff the [nc-stream]
     lines against out/nemochonk_window_..._w2/lw4b_8k_stream_stats.txt. Any difference is a bug.
  2. Level 0 cost: one leg with the env unset, compared against the same binary at level 1, to show
     the new branches do not move the wall.
  3. Arithmetic sanity, printed beside the data: the sum of [nc-moe] stage_ms for one card plus the
     sum of [nc-trunk] trunk_ms for the same card must not exceed chunk_wall_ms. If it does, either
     an event pair spans a region it should not (a nested pair counted twice, or a pair recorded
     outside its own cudaSetDevice) or the drain is not reaching the events. Both are bugs in the
     instrumentation, never in the engine, so they are checked before any number is used.
  4. Every speed claim carries its memory numbers (operator directive 2026-11-12, AGENTS.md): the
     new lines are per-stage and add no allocation, so the leg's existing max_rss / min-available /
     swap / per-card VRAM columns are the ones to cite; state that the instrumentation allocates no
     device memory: level 2 allocates 128 events per card (32 span pairs + 32 stage pairs),
     level 3 adds 256 more for the ring plus 4 for the sampled trunk call, and no buffer of any
     kind is resized.

7. WHAT THIS DESIGN DELIBERATELY DOES NOT DO
  No profiler dependency in the measurement path (5.2).
  No new synchronisation inside the compute path. The ONE added sync is the level-2 per-card drain
  before the event reads (2.2), it exists only at level >= 2, and it is measured and printed so its
  cost is never hidden. Levels 0 and 1 keep today's schedule exactly.
  No change to chunk width, residency, promote threshold or any default.
  No second benchmark harness: it reuses run_leg.sh, run_gpu_sampler.py, slice_stream_stats.py and
  build_legs_table_w2.py in
  out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/, adding
  only the one extra select pass in slice_stream_stats.py that 1.3 names.
  No claim about GPU-internal time on this box beyond what the stream-level event pairs can show,
  and every such number is labelled as an upper bound (4.4).
  No rename in any other document: the dense journal's D0 row and the W2 notes keep their wording;
  this note only refuses to reuse the name dense_ms for a quantity it does not describe.

8. OPEN QUESTIONS FOR ORACLE
  Q1  Is one env var with three levels acceptable, or does the operator want the CPU counters on a
      separate variable so a GPU-only arm cannot accidentally carry CPU instrumentation?
  Q2  Level 2 prints 2 [nc-trunk] headers, 28 [nc-moe] and 40 [nc-layer] lines per chunk (20
      blocks per card), roughly 10 KiB. Acceptable in the leg logs, or should the per-layer lines
      be reduced to the worst five plus the total?
  Q3  The level-3 MoE ring measures one named layer. Is a fixed layer index acceptable, or should it
      be the layer with the largest plan.n_gpu_groups so the sample is the worst case?
  Q4  Section 4.4 says a stream-level event pair is an upper bound because the host starves the
      stream. Is that enough to judge a width change, or does the operator require kernel-only
      timing from an external tool before any MoE change is measured?
  Q5  Section 2.1 rejects the dense journal's dense_ms for a quantity that would cover only 8 of
      268 trunk calls. Confirm that trunk_ms (block spans, 2.2) plus the pinned TRUNK_CALL split
      (2.3) is the pair the D0 gate should be rewritten against, so the dense journal's row can be
      closed rather than left open.
  Q6  The harness needs one added select pass in slice_stream_stats.py (1.3). Acceptable as part
      of the instrumentation change, or must it be a separate change so the A1 artifact stays
      produced by an untouched script?

9. CORRECTIONS APPLIED AFTER THE FIRST ORACLE REVIEW
  D1 (blocker) 1.2 rewritten: cpu_join_ms is a residual wait on chunk-major legs with async
     overlap on (:3572-3576, :4014-4018), records NOTHING on chunk-major legs with overlap off
     (:4023-4024 is untimed), and is the FULL synchronous pool wall on S>0 legs (:3799-3801
     comment, :3817-3820 timer). The "no CPU compute counter anywhere" claim was false for S>0; the
     real gaps are the per-phase split and any CPU-compute number on chunk-major. 4.2 and 3.4 now
     read cpu_join_ms per path instead of lumping it in.
  D2 2.2 now states that the per-block span deliberately excludes the cross-card bridge copy
     queued on g.stream at :7174/:7180 (chunk-major) and :7479-7495 (Pass A), and why it stays
     out.
  D3 e1 in Pass A moved from :7573 (which IS the if (!moe) continue) to :7572, the line before it.
  D4 4.3 now says the ring is ARMED for the named layer and READ at the chunk-end level-2 drain in
     print_stream_stats, matching 6.1; recording stops at the layer's end, reading there would need
     its own sync.
  D5 1.3 replaced ">=3 -> 3" with an explicit parser: integer, clamped to 3, the literal ">=3"
     also accepted, anything else 0 with a warning. 6.1 repeats the clamp. This keeps DSA rev 4
     rules 3-4 intact but supersedes its rule-5 consequence ("3" and "10" -> 0): under a clamp they
     are level 3. Stated in 1.3 so the DSA plan can be corrected in its next revision instead of
     silently diverging.
  D6 Collector line numbers fixed: the select is slice_stream_stats.py:45, the header write is
     :48-49, the kind= write is :53-62. 1.3 and 6.2 both corrected.
  D7 2.3 "why not all 268 calls" softened: a chunk-end sweep is mechanically possible after the one
     level-2 drain, so the reason for one pinned sample is cost and readability, not a per-call read
     failing. The 1072 events / 8.5 KiB figure stands.
