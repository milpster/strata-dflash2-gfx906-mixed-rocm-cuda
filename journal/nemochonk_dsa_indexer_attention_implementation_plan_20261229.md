NemoChonk DSA indexer and sparse-attention gfx906 implementation plan, 2026-12-29 (rev 5)
rev 2 applied the first Oracle review (5 blocking, 20 corrections); rev 3 the second (4 blocking:
the drain is per forward not per chunk, the shared key tile cannot be masked per row at load, a partial
next tile in the D3 pipeline, a static env var that cannot be flipped inside one test process) plus 9
corrections; rev 4 applied 6 corrections on top of rev 3 - effort figures, the level parser's literal
">=3", two arithmetic slips in the D1/D3 sizing, one wrong hazard reason, and a parked / measure-only
mismatch - and was approved with one alignment note. Rev 5 applies that note: the level parser now
clamps an integer to 3, matching phase-timer rev 2, which is the authority for it. Sections 13 and 14
are cumulative, so a reader of any earlier rev can see every item and where it landed.
Read-only planning lane. No engine edit, no build, no boot, no GPU, no 8010/8009 contact, no commit.
Only file written: this one. All code facts are static analysis of HEAD 84d8e9b0f7, whose engine/ subtree
is byte-identical to the layer-major super-chunk commit the source design cites: git diff 8c93e80d98 HEAD
-- engine/ is empty and both resolve engine/ to tree e3128c2b9c. That commit is not an ancestor of HEAD
(HEAD's history carries the same subject as 34dfc82cf1, with the same engine tree), so the tree is what
makes the numbers below valid at this HEAD; every engine line cited here was read at HEAD directly.
Source design: journal/nemochonk_dsa_indexer_attention_gfx906_design_20261229.md (Oracle-approved, 199 lines).
Ranking context: journal/nemochonk_w2_analysis_and_next_wave_plan_20261229.md rank 7 / section 3.4 C5.
Timer scheme it must not duplicate: journal/nemochonk_prefill_phase_timer_instrumentation_design_20261229.md.
No number here is measured by this lane. Gains are EST off the design's FLOP model; code facts are STATIC.

0. THE PLAN IN ONE SCREEN

| step | what | why first | gate | effort |
|---|---|---|---|---|
| 0 | stage timer: 2 event pairs per DSA layer, 1 per GDP layer, behind STRATA_NC_STREAM_STATS level 2; per-chunk drain; name filter | today's "4.5-7.5 s indexer" is an EST; nothing on this path is measured | [nc-stream] line unchanged, drain cost printed per chunk, closure within chunk wall | 1.5 d (2 if blocker A needs the ncx localiser) |
| 1 | one timer window (16k + 8k, level 2) | decides whether D1 is worth any code | idx_ms, mqa_ms, wy_ms | 0.5 d |
| 2 | D1 tiled score kernel 32 keys x 4 rows, 256 threads, env STRATA_NC_DSA_TILE | the only lever that attacks the dominant pass, and it is meant to be bit-exact | score-array sha identical, heads == 4, load-side tails | 2 d |
| 3 | D3 MQA: double-buffered K/V tiles with register staging, then index row in LDS | latency-bound loop, exact by construction | d_dsa_o byte identical | 1 d |
| 4 | A/B window + quality gate + 120k confirmation | two boots per arm, because the switch is an env var read once | bars in section 9.4, change beyond the baseline repeat spread | 1.5 d |
| - | D2 top-K determinism, D4, D6, int8 (parked) and D5 WY batching (measure only) | each with its status and reason in section 5 | rule-72 sign-off for D2/D6; D5 is already covered by the wy_ms field | - |

Band, stated before measuring: 2-5 s/chunk saved by D1, 2.4-5.7 s by D1+D3. On the 76.85 s anchor that
is 109-114 and 110-115 tok/s; on W2's 78.3 s anchor, 107-111 and 108-113 tok/s. The whole lane's ceiling
is ~7 s of a 76.85 s chunk (section 7). Two things can shrink it to near nothing, and both become visible
only after step 1: the score pass may already be at its read floor, and the MQA gap may already be small
once the K/V tiles are double-buffered.

1. THE PATH THAT RUNS TODAY, EXACTLY (STATIC)

1.1 Call chain and per-chunk counts, at T=8192 chunk, 8 DSA layers, HEAD lines
  run_dsa_mixer nc_engine.cu:2687-2775
    indexer-entry gate  :2746   pos_start + T > dsa_topk (2048), true for every prefill chunk past 2k
    idx projections     :2748 (idx_w_proj, only fused_in_mode==0), :2751 layernorm idx_q,
                        :2752 idx_wq_b
    32-row tile loop    :2754-2763  t0 += IDX_TILE (=32, nc_engine.cu:573) -> 256 iterations per DSA layer
      nc_dsa_indexer_topk :2756-2762 with pos_start = base + t0, T = tc, topk = cfg.dsa_topk (2048)
    sparse MQA          :2770-2773 one call for all T rows, sparse_ptr = g.d_idx_topk
    out projection      :2774
  nc_dsa_indexer_topk nc_kernels.cu:3100-3138
    score launch :3116-3120  grid ((max_kv+7)/8, T), 128 threads  (no TC path: nc_tc_ok false on HIP,
                             nc_engine.cu:41-49; TC kernels are compiled out at nc_kernels.cu:2789-2878 / :3429-3558)
    selection    :3123-3133  hist11/find11/emit11/finish11 only when T==1 && max_kv>8192 && max_kv>topk
                             && topk_scratch!=nullptr (:3123); never in prefill
                 :3134-3136  otherwise k_dsa_radix_topk<<<T, 256>>> (nc_kernels.cu:2885-2947)
  nc_mqa_attention nc_kernels.cu:3560-3628
    :3600-3611 this model (head_dim 256, n_heads%16==0): k_mqa_attn_mqa16<NcKvType::BF16>
                 grid (T*(n_heads>>4), n_splits=1), 512 threads; kernel nc_kernels.cu:3173-3293
  WY (GDP blocks, 32 of 40): nc_engine.cu:2847-2869 gate wy_min_t = 512 (HIP reports sm_90, :2853),
    nc_gdp_wy_prefill nc_kernels.cu:2224-2355: k_gdp_wy_prepare, 2 x cublasSgemmStridedBatched
    (batch = 24 heads x ceil(T/32) = 6144 at T=8192), k_gdp_wy_factor, k_gdp_wy_seq2
  Per chunk: 8 layers x 256 tiles = 2048 score+topk call pairs, 8 MQA calls, 32 WY calls.
  Per call: T=32 rows, max_kv = pos_start+32 (mean 115,925 on the late chunk of a 120005 prompt;
  115,909.5 is the mean number of VALID positions per row, astra:110, which is mean max_kv minus 15.5,
  the midpoint of the +0..31 row offset inside a 32-row tile).

1.2 Kernel shape that matters, per score call
  k_dsa_indexer_scores_vec nc_kernels.cu:2725-2785: 128 threads = 8 sub-groups of 16 lanes; sub-group
  = one key, 16 lanes x 8 bf16 dims (uint4 load at :2755-2757), per-head dot :2770-2773, XOR reduce
  8/4/2/1 :2774-2777, head-order accumulation fmaf(w, relu(dot), total) :2778-2780, store :2782-2784.
  Blocks per call = 32 rows x ceil(max_kv/8), and max_kv moves through the chunk, so the count per call
  is not one number. Do the arithmetic with the range rather than a single tile figure: a chunk covering
  pos_start 111,813..120,005 issues 256 calls of 32 rows, i.e. 8,192 rows over 13,981..15,001 key tiles
  (ceil(max_kv/8) for max_kv 111,845..120,005, the last call's max_kv being pos_start+T = 120,005 and
  not more), so 447k..480k blocks per call and a mean of about 14,491 tiles = 464k blocks per call. Over the 2048 calls of that chunk (8 layers x 256) that is
  950-983M blocks, each with 2 KiB of key reads and 32 dots. The 32,768-tile figure belongs to a 256k
  context, not to this chunk: 262,144 keys / 8 = 32,768.
  Numbers: 65,536 rows (8,192 rows x 8 layers) x 115,909 mean VALID positions = 7.60e9 query/key pairs,
  x 256 B = 1.94 TB of key reads. Two astra numbers are quoted for this row and must not be mixed, because
  they are on different depth bases:
    astra:110  7.779 TFLOP = 2*T*8*4*128*115909.5, i.e. on the 115,909 mean-valid-position basis of this
               late chunk - the same basis as the 1.94 TB read figure here.
    astra:170  3.932e9 query/key pairs is the MEAN-DEPTH (60,003) basis, astra's "equivalent chunk".
               Converting it on this row's terms: 3.932e9 x 4 heads x 128 dims x 2 FLOP = 4.03 TFLOP,
               not 7.779, and its traffic is about 938 GiB of logical key reads, not 1.94 TB.
  Intensity below uses the late-chunk pair (7.779 TFLOP / 1.944 TB = 4.0 FLOP/B); astra:170's read and
  query-traffic figures are the mean-depth ones. Mixing the two bases is how a 2x error reaches a table.
  So the pass runs at 4.0 FLOP/B against the 13.4 FLOP/B gfx906 FP32 ridge (13.4 TF/s over
  ~1 TB/s, astra:183-186). This is the whole indexer EST: compute-track design :53 gives rank 5 "DSA
  indexer score" 4.5-7.5 s, and rank 7 (:55) gives MQA 1.5-2.5 + radix topk 0.1-0.3 + WY 0.8-1.5, i.e.
  the "2-4 s" the design quotes for attention+WY. Both are EST with no timer, which is 2.1's point.

1.3 MQA kernel shape
  k_mqa_attn_mqa16 nc_kernels.cu:3173-3293: 512 threads = 16 warps, one per Q head; s_k/s_v are
  single-buffered 8-key tiles (nc_kernels.cu:3201-3202, s_k[8][32] uint4 = 4 KiB each, 8 KiB total,
  matching dsa design :113), one barrier after load :3240 and one after compute :3272; key loop is
  '#pragma unroll 1' :3242 with the online-softmax chain :3261-3270. Blocks per chunk 8192 x 8 =
  65,536 against 950M for the score pass.

2. STEP 0 - THE STAGE TIMER (lands first, blocks every acceptance claim)

2.1 Why this step exists and why it is not a second harness
  Today's stage split (indexer 4.5-7.5 s, attention+WY 2.4-4.3 s; compute-track design :53, :55) is an
  EST from a FLOP model, not a measurement: the A1 line (nc_engine.cu:100-127, :2436-2462) has no
  per-stage GPU field. The phase-timer design already adds the level scheme and the collector fix, so this
  step only adds the DSA and WY pairs to that scheme (rules 30, 62: one timer, not two).

2.2 Env and level, exactly as the phase-timer design specifies
  nc_engine.cu:57-64 nc_stream_stats_env(): keep the bool, add nc_stream_stats_level() returning int.
  The parser is the phase-timer design's, and rev 2 of that design is now the authoritative statement of
  it (phase-timer :78-97, repeated at :508-510 and logged at :642-646). This plan does not restate a
  variant of it; it states the same rule, so the two cannot drift:
    1. read the value and trim surrounding whitespace;
    2. empty or unset -> 0;
    3. parse as a base-10 integer and CLAMP to 3: 0 -> 0, 1 -> 1, 2 -> 2, 3 -> 3, 7 -> 3, 10 -> 3.
       A numeric value always does what it says, which is the whole point of the clamp;
    4. additionally accept the literal string ">=3" as 3, which is the form the first version of this
       section used;
    5. anything else (for example "yes", "on", "3x") -> 0 AND one warning line on stderr.
  Rev 4 of this plan had rules 3-4 right and rule 5 wrong: it sent the strings "3" and "10" to level 0
  with a warning, which contradicted a parser it had just called its authority. Under the clamp they are
  level 3. That wrong consequence is now gone everywhere in this document (2.2, 6.1, the Q3 row and the
  defect log), so a reader cannot pick up the superseded version from a later table.
  The one behaviour change this makes against today's code, stated so the commit message can carry it:
  the current bool (nc_engine.cu:57-58, "e != nullptr && e[0] != '\0' && e[0] != '0'") turns ANY string
  whose first character is not '0' ON, so "abc" is ON today and becomes OFF with a warning here. That is
  deliberately the safe direction - off cannot trigger a per-chunk drain.
  Two parsers over one env var would be a bug waiting to happen, so this plan adds no second reader and
  no second variable for the level. Where the two documents could ever disagree, the phase-timer's 1.3
  wins and this section is corrected to match, as it was here.
  enabled = level >= 1, perf = level >= 2; level 3 is reserved for the phase-timer design's sampled
  per-call split and this plan neither uses nor defines it.
  Level 1 output keeps the same single [nc-stream] line, same fields, same order, same precision
  (rule 12); nothing is appended to it. Its VALUES still differ between boots, which is a property of
  the engine, not of this change (W2 section 1.4).
  No change to any default: unset means nothing new runs.

2.3 What to time, and the choice that keeps it cheap
  Two event pairs per DSA layer per chunk, not per 32-row tile:
    pair A  idx_ms: one record on a new line just before the tile loop opens at nc_engine.cu:2754, one
            on a new line just after it closes (:2763), both inside the indexer branch (:2746-2765). It is
            recorded only when that branch runs, and it covers all 256 score launches plus all 256 topk
            launches of the layer and nothing else.
    pair B  mqa_ms: start on a new line immediately after the branch closes (:2765), end just before
            :2774. That start is reached with or without the indexer, so a dense layer gets a pair too.
            The span holds the one MQA call at :2770-2773 plus the three host lines :2767-2769 (the
            kv length, the merge decision, the q8 pointer), which queue nothing, so it is that kernel's
            stream time in either mode.
            Pair A's end and pair B's start are two records on two adjacent lines, not one shared record:
            sharing it would have forced the shared record inside the branch, and then a dense (short
            prefix) layer would have had no pair B at all.
  One pair per GDP layer for WY: at nc_engine.cu:2857 (before the WY/fallback if) and after :2869, and
  printed only when the WY path actually RAN, which is not the same as use_wy. The gate is use_wy
  (:2854-2856) OR-ed with the return value of nc_gdp_wy_prefill in the same condition at :2857-2862, so
  a true use_wy with a failed prefill still falls through to nc_gdp_recurrence (:2863-2868). Capture the
  prefill result in a local bool wy_ran = use_wy && nc_gdp_wy_prefill(...) and print [nc-wy] only when
  wy_ran; a fallback GDP block prints no [nc-wy] line, and the closure sum in 2.5 must use the same
  flag so the fallback time is not counted as WY cost.
  Deliberately outside both DSA pairs, and therefore to be read in the block-span or dense column rather
  than as indexer cost: the indexer's own query preparation at :2747-2752 (idx_w_proj or nothing, the
  layernorm into d_idx_qin, idx_wq_b) and the wo projection at :2774. Both are nc_linear calls, i.e. trunk
  GEMM work that the dense/trunk timer already owns; counting them here would double-count them.
  The branch split, restated because the whole line's meaning depends on it: the indexer branch is
  pos_start + T > dsa_topk (:2746, closes :2765). Only pair A lives inside it. The MQA call at :2770 is
  outside and always runs, with sparse_ptr null on a short prefix. So the line must say which mode it
  timed - sparse=%d, 1 when sparse_ptr != nullptr - print idx_ms as "n/a" rather than 0.000 when
  sparse=0, and never average the two modes together: dense MQA over the full depth is a different
  quantity from sparse MQA over 2048 keys.
  Cost when armed: 2 records per DSA block and 1 per GDP block, and ONE drain per card PER CHUNK -
  see the drain paragraph below, because this is where the first draft of this plan was wrong.
  Per-card bound, from the real placement: the auto split is 20 or 21 blocks (nc_engine.cu:5352), and
  the DSA blocks are 3,7,12,17,22,27,32,37 (design journal :30), i.e. 4 on each card under either split.
  With 1 pair per GDP block that is 4x2 + 17 = 25 pairs per card at worst (the older runbook journal
  lists the last DSA block as 36 instead of 37; either way it is the second card under both splits, so
  the count does not move). Allocate 32 pairs (64 events) per GpuCtx, created with cudaEventDefault
  (timing must be enabled; the existing events at nc_engine.cu:5752-5764 and :6167-6168 all use
  cudaEventDisableTiming and cannot be reused), destroyed in GpuCtx::free_all (nc_engine.cu:768-830).
  That 32 covers the AUTO split only. It is a function of the placement, so it is not a bound at all
  under an explicit --split: put all 8 DSA blocks on one card (16 pairs) plus that card's GDP blocks
  (up to 32 pairs) and the need is 48 pairs. Two acceptable answers, and the plan takes the second:
    (i) size the pool from the placement at init - count the DSA and GDP blocks this card owns and
        allocate 2*dsa_blocks + gdp_blocks, so no config can overflow it; or
    (ii) keep 32, and add a hard guard that prints one warning and turns the DSA/WY pairs off for that
         boot if the placement needs more. Silent overflow of 32 slots would corrupt event reads.
  Do not write "no placement can overflow it" against a fixed 32; only (i) can say that.
  Relation to the phase-timer design's own pool (rule 62): that design allocates 32 span pairs and 32
  stage pairs per card (phase-timer :133-141) and neither covers the DSA/WY stages. If it lands first,
  these pairs fold into its stage-pair pool as a third consumer; if this plan lands first, it brings
  its own pool and the phase timer reuses it. Do not create both and leave one idle.

  The drain, and why it is per chunk rather than per forward. This is the defect that would have thrown
  away every chunk but the last: print_stream_stats is called ONCE PER FORWARD, after the chunk loop has
  finished - once at nc_engine.cu:7389 after while (done < T) (:7109, done += chunk at :7347), and once
  at :7647 after the super-chunk loop (:7428, done += S_cur at :7609). A 16k request at chunk 8192 is
  TWO passes through that loop, and a 120k request is about fifteen. The 25 event pairs are per block,
  not per block-per-chunk, so a drain placed inside print_stream_stats (:2436-2460) would read only the
  LAST chunk's events and every earlier chunk's pair would be overwritten before anyone read it. So:
    - emit and read at the END OF EACH CHUNK, not at the end of the forward. Two call sites, one helper:
        main loop   beside the stream-stats block at :7387-7390, scoped so it runs once per iteration
                    rather than once per forward. Careful: that block sits AFTER the chunk loop's closing
                    brace (:7386) and its tokens += T counts the whole forward, so the per-chunk call has
                    to go INSIDE the loop (at the point where the chunk is finished, near :7347) and keep
                    enabled && active so the forward-level line at :7389 still prints exactly once, with
                    the same fields, unchanged (rule 12).
        super-chunk beside :7645-7648, same treatment inside the loop at :7428-7609.
      Recording the pairs needs no change: they are keyed by block, not by chunk, so a per-chunk read and
      zero leaves :7389's line byte-identical.
    - the helper does what the phase-timer design section 2.2 describes: cudaSetDevice per card from
      impl_->gpus (not the caller's last card), cudaStreamSynchronize, elapsed_time per pair, print, and
      ZERO the accumulators. Zeroing is not optional here - the same slots serve the next chunk.
    - it prints its own cost as drain_ms per chunk, and the pair count printed must match the blocks
      this card actually ran, so a missing line is visible.
  Coordination consequence, and it is new: the phase-timer design drains once per forward, this plan
  drains once per chunk. One drain must win, and the per-chunk one is the only correct choice for
  block-keyed pairs. If the phase timer lands first, its drain moves into the same per-chunk helper -
  its cost model (:130-132, "one drain per card per chunk") already assumed that wording. Ask its owner
  before changing its call site; that is Q15.
  Consequence to state on every such leg: a level-2 wall is not comparable to a level-0/1 wall, and at
  level 2 the number of drains scales with the number of chunks, so a 120k leg pays roughly 15 of them
  per card against a 16k leg's 2.

2.3b Why this is TWO pairs per DSA layer and the design asks for FOUR
  Design :152-155 asks for four event pairs per DSA layer - idx_score, idx_topk, mqa, wy - "accumulated
  into NcStreamStats and printed on the existing one-line-per-chunk print". Two parts of that do not
  survive contact with the code:
    - the split. At 32-row tiles a layer does 256 score launches and 256 topk launches (1.1). One pair
      per launch is 512 records per layer per chunk, and one pair per LAYER around each kernel type
      cannot be written at all without either 512 records or an in-kernel clock: the score launches are
      interleaved with the selection launches inside one host loop (nc_engine.cu:2754-2763). So idx_score
      and idx_topk are one pair in this plan (idx_ms) and the split is deferred to the probe ring in item 4
      of 2.5.
    - the print. Appending fields to the existing [nc-stream] line (design :154-155) would change the line
      every W2 parser reads (slice_stream_stats.py:45-63, build_legs_table_w2.py) and break rule 12's
      "no regression" for a diagnostic. New prefixes instead, so nothing existing must be re-read.
  The one thing the design asks for that this plan keeps verbatim: no behaviour change when the switch is
  unset (design :155).

2.4 Output lines (new prefixes only, so the existing parsers are untouched)
  [nc-dsa] kind=DSA card=%d layer=%d rows=%d mi=%d mk=%d sparse=%d idx_ms=%s mqa_ms=%.3f
           (one line per DSA block per chunk, and every field in it is a whole-LAYER quantity, because
           pair A spans the whole tile loop and pair B spans the MQA call for all T rows (2.3). So:
           rows   = T, the block's rows, not "the tile size at the tail". The tail tile is a detail of
                    the 32-row loop inside the layer and is not what this line measures.
           mi     = pos_start + T, the depth pair A scored: the indexer's own max_kv, which is the
                    dispatcher's max_kv at the last tile.
           mk     = the key count MQA actually walked: topk (2048) when sparse=1, pos_start + T when
                    sparse=0. This was ONE max_kv field in rev 2 and it cannot be: when the indexer runs,
                    MQA walks 2048 keys and not the full depth, so a single field describes one of the
                    two stages and lies about the other. Two fields, two stages, no ambiguity.
           sparse = 1 when sparse_ptr != nullptr (indexer ran, MQA over its top-K), 0 when MQA is dense
                    over the full depth. The two must never be averaged together.
           idx_ms is printed with %s and carries the text "n/a" - not 0.000 - when sparse=0, because a
           float format cannot express "not measured".
           Do NOT say these fields "change through a chunk": for one fixed block they are constants, and
           across blocks they change only through the 32-row tail of the layer's own tile loop.
           No topk_calls field: it is derivable from T and IDX_TILE and would only be noise.)
  [nc-wy]  kind=WY  card=%d layer=%d rows=%d wy_ms=%.3f
  [nc-prof] kind=DRAIN card=%d chunk=%d drain_ms=%.3f pairs=%d
           (there is exactly ONE drain per card PER CHUNK at level >= 2 (2.3), shared with the
           phase-timer design. chunk=%d is the chunk index within the forward, because a 16k request is
           two chunks and a 120k request about fifteen - without it a missing chunk is invisible.
           pairs=%d is how many pairs this card read, so a placement that outgrew the pool shows up as a
           wrong count and not as a silent zero. If the phase-timer [nc-trunk] header already prints
           drain_ms, drop THIS line rather than adding a second drain or a second report of the same
           number. Rule 62.)
  Collector: out/..._w2/slice_stream_stats.py:45-63 selects only lines starting with "[nc-stream]"; add
  one extra select-and-write pass for the three new prefixes next to it. That script edit is already
  mandated by the phase-timer design section 1.3, so this plan inherits it rather than adding a new one.

2.5 Gate 0 acceptance (before any kernel change is judged)
  1. format identity at level 1: one 8k leg must emit the [nc-stream] line with the same field set, the
     same order and the same precision as out/..._w2/lw4b_8k_stream_stats.txt:3 (the PREFILL verbatim
     line, 16419 tokens). Be precise about which line: :2 is the parsed kind=PREFILL record and :3 is
     the verbatim=[nc-stream] text, so the shape check diffs the field names on :3 while the parsed
     field set is checked against :2. The values cannot repeat across boots (W2 section 1.4), so the
     check is on the line's shape: diff the field names, not the values.
  2. level 0 vs level 2 wall on the same binary: the drain cost is visible and named.
  3. arithmetic closure, defined so it cannot double-count: the phase-timer design's per-block span
     pairs cover EVERY block, including the DSA and GDP blocks whose time this plan also records, so
     "sum everything" would count the same seconds twice. Two acceptable forms, and the leg note must
     say which was used:
       (i) span-total over the non-DSA, non-GDP blocks only, plus sum over both cards of ([nc-dsa]
           idx_ms + mqa_ms) plus sum([nc-wy] wy_ms where wy_ran), <= chunk_wall_ms; or
       (ii) per block, the DSA and GDP block spans from the phase timer compared against the DSA and WY
           sums they contain, block by block, each must be <= its own span.
     A violation is an instrumentation bug, never an engine bug. The residual (chunk_wall_ms minus the
     sum) is expected and must be named: it is the host gaps the phase timer does not span.
  4. the one split this level cannot give: idx_ms is score AND selection together. If it comes back
     large enough to act on but not clearly dominated by one of them, add one call-level pair for one
     named layer behind STRATA_NC_DSA_PROBE=<global block>.
     Size the ring for what it must SPLIT, not for the tile count: one layer issues 256 score launches
     and 256 selection launches, interleaved, at an 8k chunk - and 512 of each at a 16k chunk, because
     the call count is T/IDX_TILE = 8192/32 or 16384/32 per layer per chunk. To separate score from
     selection you need two pairs per call, i.e. 512 pairs (1,024 events) at 8k and 1,024 pairs (2,048
     events) at 16k, per probed layer. A 256-pair ring cannot do it: it covers 256 calls, and if score
     and topk shared one pair per call it would not split them at all. Note also which buffer this
     cannot live in: the phase-timer design's pool is 32 span pairs plus 32 stage pairs per card
     (phase-timer :133-141), sized for one span per block and one stage pair per MoE block, so it holds
     neither 512 nor 1,024 pairs. A probe ring this size is its own allocation, created only when
     STRATA_NC_DSA_PROBE is set and only at level >= 2, and it is the one place in this plan where an
     allocation grows (see 8).
     Two honest options, and this plan does not pick silently:
       (i) allocate 1,024 pairs and only probe 8k chunks (state the chunk size in the leg note), or
       (ii) keep a 256-pair ring and accept that the probe gives ONE number per call - total call time -
           which is enough to attribute the layer to score-plus-selection but cannot split them. In that
           case say so instead of writing a "score vs selection" claim.
     The split that is genuinely cheap without any ring: run one leg with STRATA_NC_DSA_TILE=1 and one
     without; the difference in the LAYER pair is the score pass's cost, because the tiled kernel changes
     nothing else. That is a wall-scale instrument, not a per-call one, and it needs no probe at all.
     The ring stays opt-in per layer so it cannot become a second timer.
  Realistic expectation of the outcome, stated before measuring: if idx_ms comes back at 1-2 s per chunk
  instead of 4.5-7.5 s, the score pass is already near its read floor, D1 is worth under 1 s, and this plan
  reduces to D3 plus the timer. That branch is the reason the timer lands first.

3. STEP 2 - D1: TILED SCORE KERNEL (the main lever; step numbering follows the table in section 0)

3.1 New kernel, keep the old one
  Add k_dsa_indexer_scores_tile after nc_kernels.cu:2785. Do not delete or edit
  k_dsa_indexer_scores_vec (nc_kernels.cu:2725-2785); it stays the reference and the default.
  Block: 32 keys x 4 rows, 256 threads = 16 sub-groups of 16 lanes.
    LDS  s_k[32][136] bf16 = 8.50 KiB (136 = 128+8 pad, same pad reasoning as the ncx kernel
         engine/src/nemochonk/ncx/ncx_dsa_prefill.cuh:325) + s_q[4][4][136] bf16 = 4.25 KiB + s_w[4][4]
         float = 64 B, total 13,120 B = 12.81 KiB
    sub-group g (0..15) = (row r = g & 3, key octet o = g >> 2); it walks 8 keys of the octet and, for
    each, the 4 index heads, exactly as today's sub-group does for its single key.
  Declared deviation from the design's wording: dsa design :92 says "4 groups of 64". That phrasing does
  not name a lane mapping, and a 64-lane group would have to invent a reduction that today's kernel does
  not use. This plan keeps 16-lane sub-groups instead, because the 16-lane XOR 8/4/2/1 is exactly the
  reduction the current kernel performs, so the exactness argument in the next paragraph is a statement
  about the code that exists rather than a hope about a new one. The row/key/head work is identical; only
  the assignment of lanes to (row, key-octet) differs.
  Arithmetic order, preserved element for element (this is the exactness argument, not a hope):
    - each lane still holds dims [slane*8, slane*8+8) -> lane partial is the same source expression
      nc_kernels.cu:2770-2773 over the same 8 elements; today those 8 come from a uint4 of the key kept
      in registers (:2755-2761), in the tile they come from s_k via d_unpack_smem_kv8-equivalent
      widening, and the expressions and their order are unchanged;
    - the reduction is still 16-lane XOR 8,4,2,1 (:2774-2777); on wave64 those masks never cross a
      16-lane half, so a sub-group inside a wave behaves as it does in a 4-warp block today;
    - the head accumulation is still fmaf(s_w, fmaxf(0,dot), total) in head order 0..3 (:2778-2780),
      one total per (row,key);
    - the store is still scores[t*score_stride + j] (:2782-2784), per row, where t is the row's index
      inside this call (t = 4*blockIdx.y + r in the tiled kernel, t = blockIdx.y today) and the row's own
      limit is j <= pos_start + t, i.e. the same predicate :2754 evaluates, against the same values -
      with the one addition that the tiled kernel must also test t < T at the store, because its
      grid.y = (T+3)/4 can hold dead rows (3.2).
  What must NOT be reused: the current block's query and weight tiles. s_q[8][16] is 8 HEADS x 16
  lanes (2 KiB, nc_kernels.cu:2737, filled with nq_vecs = idx_heads*16 at :2742-2747) and s_w[8] is 8
  heads of weight (:2738, :2748-2750), both valid because today's block serves ONE row. A 4-row block
  needs four rows of both - 4 x 4 heads x 16 uint4 of q and 4 x 4 floats of weight - because both are
  row-indexed pointers (q_tok and w_tok at :2740-2741), which is why the tile kernel's LDS is 4.25 KiB
  larger. The head loop itself (:2764-2781) and its h < idx_heads bound carry over unchanged.
  Score stride stays max_kv for every row (the dispatcher passes max_kv, :3119).
  One guard the numbers depend on: the s_q tile holds exactly 4 heads, so the dispatch gates on
  idx_heads == 4. Give the true reason, because rev 1 and rev 2 gave a wrong one. The kernel loads
  h < idx_heads and zero-fills the rest (as specified below), so idx_heads < 4 does NOT read past q_idx -
  there is no out-of-bounds access to fear. What breaks is different and quieter:
    - the LDS budget is sized for 4 heads. A tile that carries only idx_heads valid heads wastes the
      rest but still reserves 4.25 KiB, so the 4-blocks-per-CU bound in 3.2 is unaffected either way;
    - more importantly the exactness argument and the parity gate are written for 4 heads. A pack with
      3 heads would run the kernel on 3 valid heads and 1 zero head, which is arithmetic on a zero
      weight and therefore exact only by accident of fmaf(0, relu(dot), total) - and nothing would have
      tested it.
  So ==4 is a correctness-scope gate, not an out-of-bounds gate. This pack has exactly 4 (dsa_n_heads,
  nc_config.hpp:58-59 with design journal :31), so it is satisfiable today; template the head count if a
  future pack needs a different number, and re-derive the 4-block occupancy claim for that template,
  because s_q doubles to 8.5 KiB at 8 heads.
  The weight the kernel must store is the SCALED one. Today s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) *
  w_scale (nc_kernels.cu:2748-2750, with w_scale = 1/sqrt(idx_dim*idx_heads) at :3106), and the
  accumulation is fmaf(s_w, relu(dot), total) (:2778-2780). So s_w in the tiled kernel is 4 rows x
  4 heads of already-scaled float, not the raw bf16 weight and not the scale folded into the dot: folding
  w_scale into the key or query tile instead would change the product's rounding and break the
  exactness claim in the next paragraph.
  fp32/bf16 handling: keys and queries stay BF16 in LDS and are widened with
  nc_bf162_to_f32x2_dev on the uint4 exactly as :2758-2761. No fp16, no int8: dsa design :118-135
  settles int8 for this path (both operands are BF16 activations, so the set changes - a quality change,
  not a rounding detail - and the payoff is capped anyway because the pass is read-bound), and
  astra:321, :480 puts FP16 and v_dot2_f32_f16 behind an explicit sign-off.
  Vectorisation: 16-byte uint4 loads into LDS, 16 per key row, 512 uint4 per 32-key tile with 256
  threads = 2 per thread; the 256 query uint4 (4 rows x 4 heads x 16) are 1 per thread.
  Bank behaviour, and why the pad 136 is enough: a row is 136 bf16 = 272 B = 68 words, so consecutive
  keys are rotated by 68 mod 32 = 4 banks. With (r = g & 3, octet = g >> 2) one wave64 holds exactly
  four sub-groups = one key octet across the four rows, so all 64 lanes of a wave request the SAME key
  row at the same step: 16 distinct 16-byte chunks asked by 4 lanes each, which is a broadcast, not a
  conflict, and the per-key rotation keeps successive keys off the same banks. Verify with a --save-temps
  build before relying on it; if the compiler picks a different lane mapping the pad may need to move.

3.2 Launch and dispatch
  nc_kernels.cu:3116-3120: dispatch
    dim3 grid_t((max_kv + 31) / 32, (T + 3) / 4);  k_dsa_indexer_scores_tile<<<grid_t, 256>>>
    when tile_env_on() && idx_dim == 128 && idx_heads == 4 && T >= 4, else the existing
    dim3 grid((max_kv+7)/8, T) path. Every other case - other head counts, decode T<4 - keeps today's
    kernel, so the flag can only change the shape it was written for.
  What "TC-capable hardware" means for this dispatch, stated precisely because the first draft got it
  backwards. On HIP the TC branch is preprocessor-excluded (:3107-3115), so today's path on this box is
  always the vec kernel and the tile kernel simply replaces it. On CUDA, use_tc is true only for
  T >= 16 && idx_dim == 128 && idx_heads <= 8 (:3108), so for T in 4..15 on CUDA today's code already
  falls through to the vec kernel and the tile kernel WOULD run there. Two acceptable answers, and the
  plan takes the second: either add #if defined(STRATA_USE_HIP) around the tile dispatch (HIP only,
  zero CUDA risk), or accept that an opt-in env var on CUDA also affects T=4..15. It is opt-in and off by
  default either way, so no CUDA default changes; say which one is implemented in the commit message.
  env STRATA_NC_DSA_TILE=1 enables it, unset = today's kernel (default off, rule 12). The switch is an
  env var read once into a static const, exactly like the existing NCX_* flags (nc_kernels.cu:2262,
  :2283-2287, :3846) and STRATA_NC_STREAM_STATS itself (nc_engine.cu:57-62), so it CANNOT be toggled
  inside a running engine. One boot per arm, therefore, not one boot with alternating legs:
  run_boot.sh:27 starts a single engine process and run_leg.sh:32-34 only POSTs to it. The A/B protocol
  is two boots of the same binary with different env, alternating order between pairs, each arm against
  a same-day reference pair (section 10, leg blocks D1 wall, D2 timer, E1 wall, E2 timer). No claim of
  "no boot-to-boot spread" is
  made anywhere in this plan: W2 section 1.4 measured that spread and it is real, which is why the
  reference pair exists.
  If a true in-boot A/B is wanted later it needs a real runtime control (a request field or a socket
  command that flips a non-static atomic), which is new engine surface and is not part of this plan.
  Q13 asks the operator to confirm two boots per arm is acceptable; the alternative is that control.
  Decode stays on the legacy kernel on purpose: T=1 tiles (tc<4) keep today's bit-identical path and
  today's hist11 selection, so no decode behaviour is touched.
  Tail handling. This is the part of rev 2 that was wrong, and the error is specific: the key tile is
  SHARED by the block's four rows, and the four rows have four different limits. Row r's limit is
  q_pos(r) = pos_start + 4*blockIdx.y + r (nc_kernels.cu:2731-2733, generalised), so in any tile one row
  can be one to three keys deeper than the row above it. A load predicate of "j <= q_pos" evaluated for
  a LOWER row would zero-fill keys that a HIGHER row still needs - and because the tile is shared, that
  corrupts the higher row's score. So the two predicates must be split, and this is the whole rule:
    - the KEY LOAD is block-wide: load key j whenever it is inside the call's key space, i.e.
      j < max_kv, and zero-fill only what lies outside that. Do NOT predicate the load on any single
      row's q_pos. The reference can do it per key only because its block serves one row (:2753-2757).
    - ROW LIMITS are applied at COMPUTE time, per row: a row whose limit is below the tile keeps
      reading the shared key but must not let it contribute. The cheap and exact form is to mask the
      row's own accumulation, e.g. by making the shared weight for that (row, key) zero, so the
      fmaf term vanishes exactly as it does in the reference's zero-filled key.
    - the QUERY and WEIGHT loads are predicated on t < T, because grid.y = (T+3)/4 creates row slots
      past T (T=4k+1..4k+3 leaves 3, 2 or 1 dead rows) and reading q_idx past T reads the next call's
      rows. A dead row's q is zero-filled and its weight zero, so it computes zeros and stores nothing.
    - the STORE is predicates BOTH: t < T && j <= pos_start + t (:2782-2784 does the j half today, for
      a block that cannot have a dead row). The t < T half is not optional: a dead row has
      q_pos = pos_start + t with t >= T, so j <= q_pos is true for every key in the tile and the row
      would write past the T-row score array, into whatever the next tile or the next call owns.
  Zero-filling rather than skipping matters for the load half: LDS is reused between tiles, so a
  skipped slot holds the previous tile's key, and exp() of a garbage dot enters the online-softmax sum.
  Outside max_kv, zero-fill (as the reference does at :2755-2757); inside max_kv but past a row's limit,
  the key is real and shared, so mask the row instead of the key.
  Cost of getting this wrong, stated so it is not treated as a nicety: a wrong load predicate gives a
  wrong score for the deeper row of the last tile only, which is exactly the kind of difference a
  score-sha gate catches but an end-to-end KL gate under the baseline spread of 9.4 would not.
  LDS bound: 12.81 KiB/block; declare __launch_bounds__(256, 4) (51.25 KiB at 4 blocks of the 64 KiB
  per CU) and verify with --save-temps that registers do not drop it below 4.

3.3 Why 4 rows x 32 keys and not 32 rows x 8 keys (design open question Q1)
  Key HBM traffic scales as 1/rows_per_block, and rows are capped by IDX_TILE=32 (scratch is 32 rows,
  nc_engine.cu:5674-5675). Do the block counts from the tile shape rather than by eye: blocks per call
  = (rows / ROWS) x (ceil(max_kv / KEYS)) x 32 rows ... written for this model, rows = 32 per call, so
  4x32 gives (32/4) x (max_kv/32) = 8 x max_kv/32, and 32x8 gives (32/32) x (max_kv/8) = 1 x max_kv/8 =
  4 x max_kv/32 - half as many, not a sixteenth. Concretely: 4 rows gives 486 GB/chunk of key reads and
  about 59M blocks; 32 rows gives 61 GB and about 30M blocks (not 7M - rev 3 said 7M, which is the
  figure a 16x reduction would give and a 16x reduction is not what happens). The per-block work is the
  same arithmetic restated: a 32x8 block covers 256 row-key pairs against 128 for 4x32, so its serial
  work per thread is about 2x longer, not 16x. It is the LDS and the query tile that grow, 32x4x128 bf16
  = 32 KiB, and that is what actually makes 32x8 a second step rather than a free win.
  Take 4 rows first (least new LDS, same grid.y semantics, smallest step), and make ROWS/KEYS template
  parameters so the 8x16 and 32x8 variants are one env value apart for a later leg. Do not change the
  LDS-heavy variant before step 0 says the score pass is still dominant.

3.4 Expected effect and the honest uncertainty
  Per chunk: blocks 950-983M -> 59-61M (16x), key reads 1.94 TB -> 486 GB (4.0x), intensity 4.0 ->
  16 FLOP/B. Floors, computed per card because the 8 DSA layers split 4 and 4 across the pair (3.89 TFLOP,
  243 GB per card): 0.29 s of FP32 at 13.4 TF/s (astra:183) and 0.29 s of reads at 850 GB/s. At 40-60%
  of peak (not of the floor - the two are inverses, and 60% of the floor would be under 40% of peak)
  that efficiency the pass lands at 0.5-0.7 s. The design's own conservative band is 1.6-2.6 s against a
  4.5-7.5 s EST, i.e. it removes 4.5-2.6 = 1.9 s at worst and 7.5-1.6 = 5.9 s at best; its summary line
  says "saves 2-5 s" (dsa design :92, :143) and this plan keeps that rounded band rather than the wider
  arithmetic one, so nothing here over-promises.
  Uncertainty is real and one-sided: if the score pass is really 2 s today (it declares ~850 GB/s at
  256k in its own comment, nc_kernels.cu:2724), D1 saves under 1 s and section 3.3's wider variants are not
  worth a window. The timer in step 0 is what decides, which is why it is step 0.

3.5 What already exists in this tree (rule 30: look before building), and what it can and cannot give
  engine/src/nemochonk/ncx/ncx_dsa_prefill.cuh holds a tiled scorer k_dsa_indexer_scores_fast (:318-427,
  64 keys x 64 rows), a deterministic radix top-K k_topk_det_fast (:69-298, 11+11+10 bits, lowest-index
  tie-break, 13.1 KiB LDS from :83-87) and a portable whole-row MQA (:597-670, same 8-key
  double-barrier shape as the engine's kernel).
  Three separate verdicts, because they differ:
    - the scorer is CUDA-only - body guarded at :324 by __CUDA_ARCH__ >= 800 and built on cp.async and
      mma.sync (:358, :391), launcher guarded at :675 and returning false at :687. On HIP it cannot be
      called, so ncx_main.cu:3954-3961 falls through to nc_dsa_indexer_topk, i.e. today's kernel. Its
      VALUE here is design evidence, not code: the pad constant 136 with its one-line reason (:325), the
      masked store against a per-row limit (:408-421), and the 64x64 shape that 3.3 deliberately defers.
    - k_topk_det_fast IS portable and does run on HIP: no arch guard at :69, and its launcher :690-692 has
      no HIP guard at all. It is also not a drop-in, because it changes the emitted index order
      (lowest-index tie-break instead of the atomicAdd race at nc_kernels.cu:2936), which is exactly the
      ROUNDING class D2 is parked under. When D2 is ever scheduled, this is the reference implementation
      to copy rather than re-derive. It is also the cheapest localiser for blocker A of 9.2: the kernel
      body is portable (no cp.async, no mma, no arch guard), so its ~230 lines can be pasted into
      nc_unit_test.cpp as a second selection and run on the same score array. If it agrees with today's
      kernel, the score pass is the suspect; if it disagrees, the selection is. Copying test code is not
      a dependency on ncx, and no engine file is touched.
    - neither is reachable from the engine at run time: ncx is a separate executable (CMakeLists.txt:268,
      sources ncx/ncx_main.cu) and strata-nemochonk (CMakeLists.txt:210) includes nothing from ncx/. So no
      environment variable can turn these on for the engine; only the shapes travel.

4. STEP 3 - D3: MQA LATENCY DIET

4.1 Changes (all in k_mqa_attn_mqa16, nc_kernels.cu:3173-3293)
  Line numbers below are verified at HEAD 84d8e9b0f7, whose engine/ tree is identical to the commit the
  design cites (see the header). dsa design :95 still cites the same constructs a few lines higher (s_k/s_v
  at :3205-3206 against :3201-3202 here, barriers at :3242/:3270 against :3240/:3272), and the same drift
  appears elsewhere (nc_tc_ok at :41-46 there against :41-49 here; run_dsa_mixer at :2680-2768 there
  against :2687-2775 here). Its header names 8c93e80d98, whose engine/ tree is identical to this HEAD, so
  some of its line numbers are simply off by a few lines; this plan does not try to explain why. Where the
  two disagree, the numbers here are the ones that resolve; the constructs and the arguments are the same.
  a. Double-buffer the 8-key K/V tiles: s_k[2][8][SMEM_U4] + s_v[2][8][SMEM_U4] (16 KiB, up from 8 KiB,
     nc_kernels.cu:3201-3202). Order of the online-softmax chain per key (:3261-3270) is untouched.

     The barrier order, written out, because the naive form does not overlap and one variant is racy.
     Every one of the 512 threads is both a loader and a computer: is_v_loader, ld_tk and ld_d8
     (:3221-3223) are per-thread ROLES inside the same thread, not separate warps, so "loaders prefetch
     while computers compute" is not available without splitting the block. The only correct shape is:

       prologue: load tile i0 into buf0 with cnt = min(8, i1 - i0), __syncthreads()
       iteration for tile n (buffer cur = n & 1, other = 1 - cur; base = i0 + 8*n):
         cnt_next = min(8, i1 - (base + 8)), clamped to 0 when base + 8 >= i1
         (1) issue the global loads for tile n+1 into REGISTERS (not into shared), predicated on
             cnt_next > 0 AND on the per-thread loader role, i.e. ld_tk < cnt_next - not merely on
             ld_tk < 8 and not merely on base + 8 < i1;
         (2) compute tile n out of s_k[cur] / s_v[cur] - the whole key loop :3243-3271 unchanged;
         (3) store those registers into s_k[other] / s_v[other], same ld_tk < cnt_next predicate;
         (4) exactly one __syncthreads() at the end of the iteration.

     The cnt_next predicate is the second half of this defect, and the reason has to be the right one.
     What it protects is the GLOBAL READ, not the result: a loader thread with ld_tk >= cnt_next would
     fetch a key that does not belong to the row, and in the dense case kv_pos = base + 8 + ld_tk can
     reach or pass the row's own key count (:3193), so the fetch is an out-of-bounds read of k_cache /
     v_cache. The garbage it returns would NOT then be used: the compute half iterates tk < cnt with
     cnt = min(8, i1 - base) (:3228), and cnt <= cnt_next on every iteration except the last, where
     cnt_next is 0 - so a wrongly prefetched slot in s[other] is never read by (2). Do not claim "a
     wrong key reaches the sum"; that was rev 3's error and it would send a reader looking in the wrong
     place. The two real reasons to keep the predicate are an out-of-bounds device read (undefined, and
     on a cached page it can be a fault rather than a wrong value) and the wasted traffic. The current
     loader does exactly this with "if (ld_tk < cnt)" at :3230-3232, so the prefetch uses the same shape
     with cnt_next in place of cnt. Note also the one case where the predicate is trivially satisfied:
     with topk 2048 the sparse path is always a multiple of 8, so this only bites on the dense path -
     which is the short-prefix path, i.e. the one nobody benchmarks.

     Why each step is where it is. Step (1) must be register staging, not the current direct
     shared store at :3235-3237: "s_k[..] = __ldg(..)" makes the shared-store wait on the LDG return,
     so with only a buffer swap the thread still stalls on the load before it can compute. Step (3)
     must come after (2), not before: writing s[other] while other is still being read by other threads
     is the race. And (4) must be a single barrier at the end: a barrier between (1) and (2) would wait
     for the next tile's load before computing the current one, which is no overlap at all; a barrier is
     also required before the next iteration's (3) can write a buffer, which the end-of-iteration
     barrier already provides. Two barriers per iteration is still correct and easier to verify if the
     compiler spills under (1) - measure, do not assume.
     Tail cases, none of which may change the iteration count, because that count sets the
     online-softmax order. Three of them, and rev 2 covered only the first:
       1. no next tile at all: base + 8 >= i1, so cnt_next = 0, (1) and (3) are predicated off. Do not
          shorten the loop.
       2. a PARTIAL next tile: 1 <= cnt_next <= 7. Then (1) and (3) run only for ld_tk < cnt_next. This
          is the case rev 2 missed and it is the common one at the end of every row.
       3. a partial CURRENT tile: cnt = min(8, i1 - base) at :3228 is already the loop's own bound, so
          the compute half needs nothing new.
     An absent index is already handled by the "pos < 0 continue" at :3245 plus the kv_pos guard at
     :3230-3232, and the prefetched tile inherits that: the guard that sets kv_pos has to be applied to
     the prefetch too, or a tile whose index is -1 prefetches key -1.

  b. Stage the sparse index row into LDS: today the row is read with __ldg twice - by the loader at
     :3231 (kv_pos = sp_row[base + ld_tk]) and again inside the key loop at :3244 - so a staged copy
     costs one barrier BEFORE the loop, not just a buffer. Size: topk int32 = 8 KiB at topk=2048, but the
     kernel takes topk as an argument and nothing caps it, so gate the staging on topk <= 2048 and fall
     back to __ldg otherwise; do not silently truncate. With (a) that is 16 KiB + 8 KiB = 24 KiB, so
     launch_bounds(512,2) at :3173 still fits (2 CTAs x 24 KiB = 48 KiB of 64 KiB per CU).
     Do this only if the timer shows the gap between mqa_ms and its floors is still large after (a).
     Two floors, neither measured here:
       reads    T x topk x 1024 B x 8 layers = 137.4 GB/chunk (astra:174 rounds it to "about 128 GiB",
                i.e. the same number in GiB), which is 68.7 GB per card = 0.07 s at the ~1 TB/s
                headline rate (astra:186), or 0.14 s if one card were charged all of it.
       compute  2.20 TFLOP/chunk (astra:112; 2.75 with the online-softmax rescaling) = 0.16 s at one
                card's 13.4 TF/s. That is the number dsa design :95 calls the arithmetic ceiling, and it
                is deliberately conservative: both cards are being charged one card's rate.
  c. Optional, separate arm: split each 16-head block into two 8-head blocks (grid.x = T*2, 256 threads)
     to double resident CTAs. The extra traffic is the second read of the same K/V rows, not 2x total:
     +137.4 GB/chunk = +68.7 GB per card = 0.07 s per card, or 0.14 s if the whole extra is charged to
     one card. Note what the design actually prints, because rev 2 misquoted it: dsa design :95 charges
     the DOUBLED total to one card - "KV reads x2 = 256 GiB per chunk = 0.27 s at 1 TB/s" - so its 0.27 s
     is the whole doubled read, not the marginal cost and not derived from a 128 GiB single-card charge.
     The marginal figure here (0.07 s/card, 0.14 s total) is the one to compare against the gain. Two
     conditions on (c), both to be settled by measurement rather than arithmetic:
       occupancy  with (b) in place the kernel is at 24 KiB/block, so only 2 CTAs fit per 64 KiB CU
                  (64/24 = 2.67) and 256-thread blocks would halve the resident warps per CU that the
                  current 512-thread/2-CTA shape has; without (b), 16 KiB leaves room for 4.
       check      require the --save-temps build's VGPR count and LDS size before believing any occupancy
                  claim, and state in the leg note whether (c) was measured with or without (b).
     Small against the EST either way: judge it on the timer, never on arithmetic.
  Launch config nc_kernels.cu:3600-3612 stays as is for (a) and (b); only (c) touches grid.x.

4.2 Exactness
  (a) and (b) move loads, not arithmetic: not one fmaf, exp, compare or index order changes. Bit-exact
  by construction, provable by comparing d_dsa_o byte for byte on the same inputs (see 9.3).

5. PARKED, WITH THE REASON

| id | status | reason |
|---|---|---|
| D2 multi-block top-K (nc_kernels.cu:2885-2947, :3123-3137) | park as a determinism fix, not a speed arm | it cannot change the traffic: 4 histogram passes plus 2 emit passes over the same score rows (7.6e9 floats/chunk = 30.4 GB per pass) is 182 GB = 170 GiB per chunk, ~0.09 s per card at 1 TB/s, and a second block per row does not remove a single scan. The gain is occupancy only, 0.1-0.15 s on a 0.2-0.3 s stage. Reconciliation with the design's number, because the two look contradictory: dsa design :65 and :73 count SEVEN passes (1 write + 6 reads) = 198 GiB, and 198 GiB at 850 GB/s is 0.25 s, not the 0.23 s the same lines print; this plan quibbles only about the pass count (6 scans after the write, which is what k_dsa_radix_topk does) and the rate (1 TB/s headline against 850 GB/s effective), so it quotes 170 GiB / 0.09 s. Either figure leaves the stage at 0.1-0.3 s, which is far below the score pass and is why D2 was never a speed arm. Its real value: the emit uses atomicAdd on a position counter (:2936, :2943), so the index order inside the threshold tie is not reproducible; that is the likely mechanism behind the W2 temp-0 finding and rule 55 treats it as a bug. Doing it changes the emitted order versus today, which changes the online-softmax sum order downstream, so it is a ROUNDING change and needs rule-72 sign-off, not a speed argument |
| D4 fused score+histogram | park | worth 0.3-0.8 s only after D1, and its 4x2048-bin LDS (32 KiB) halves occupancy |
| D5 WY batching | measure only | the timer in step 0 already produces wy_ms. NCX_WY_PROF exists (nc_kernels.cu:2262-2266, :2338-2352) but uses static events and synchronises per profiled sub-batch, so it is diagnostics, not acceptance timing. No WY arithmetic change without sign-off |
| D6 packed dot (v_dot2_f32_f16 / v_pk_fma_f16) | park | not FP32-association exact, and both stages are read- or latency-bound, so the realistic wall gain is near zero until D1 and D3 land. llvm-mc on this box encodes v_dot2_f32_f16 and v_pk_fma_f16 for gfx906 and rejects v_dot2_f32_bf16; the exact invocation matters, because -mcpu alone rejects all three (checked this session: llvm-mc -mcpu=gfx906 prints an error for v_dot2_f32_f16 on its own, and the same line succeeds with the triple added - printf 'v_dot2_f32_f16 v0, v1, v2, v3' | /opt/rocm-6.1.0/llvm/bin/llvm-mc -mcpu=gfx906 -triple=amdgcn-amd-amdhsa -show-encoding returns encoding [0x00,0x40,0xa3,0xd3,0x01,0x05,0x0e,0x1c], AMD LLVM 17.0.0git), so the instruction exists; the objection is numerical, not hardware |
| int8 / dp4a | rejected | both operands are BF16 activations, so every score changes and the top-2048 set with it (dsa design :118-135), and the pass is read-bound at 4.0 FLOP/B so the issue rate is not the limiter; the gfx906 dp4a branch that does exist (engine/include/strata/hip_compat/intrinsics.hpp:32-37, __builtin_amdgcn_sdot4 with clamp false) belongs to other paths |

6. EXACT VS ROUNDING-CHANGING, AND WHERE RULE 72 APPLIES

| change | class | gate |
|---|---|---|
| step 0 timer | none (no arithmetic; the new lines exist only at level >= 2) | level-1 line unchanged in shape, wall closure (2.5 items 1 and 3) |
| D1 tiled score | INTENDED EXACT: same 16-lane dot, same 8-element order, same XOR 8/4/2/1, same head order, same fmaf | score-array sha identical old vs new; if it is not identical the change is reclassified as ROUNDING and needs rule-72 sign-off before any speed number is quoted |
| D3 (a)(b) | EXACT by construction (loads move, arithmetic does not) | d_dsa_o byte compare |
| D3 (c) 8-head split | EXACT (same per-head reduction, same KV rows) | same compare |
| D2 | ROUNDING (emitted order changes) | rule-72 sign-off, operator, plus selection-set and logit/KL gate |
| D6, any fp16 route | ROUNDING | rule-72 sign-off, parked |

6.1 Every flag this plan introduces, and its default

| flag | values | default | what it does | who reads it |
|---|---|---|---|---|
| STRATA_NC_STREAM_STATS | any integer, clamped to 3; literal ">=3" also 3; anything non-numeric 0 + warning | unset (= 0) | 1: the existing [nc-stream] line, unchanged. 2: adds the [nc-dsa], [nc-wy], [nc-prof] lines and the per-chunk drain. 3 (from 3, 7, 10 or ">=3"): the phase-timer design's sampled per-call split; this plan adds nothing there. Exact rules in 2.2 | nc_stream_stats_level() in nc_engine.cu:57-64, identical to phase-timer 1.3 |
| STRATA_NC_DSA_TILE | unset / 0 / 1 | unset (= 0) | 1: dispatch the tiled scorer at nc_kernels.cu:3116-3120 instead of the 8-key kernel | the dispatch in nc_dsa_indexer_topk |
| STRATA_NC_DSA_PROBE | unset / a global block number | unset | opt-in per-call record pair for one layer; ring sized per 2.5 item 4 (1,024 pairs at 8k if the score/selection split is wanted, 256 pairs for a per-call total only); diagnostics only | the tile loop in run_dsa_mixer |
| NCX_WY_PROF, NCX_WY_SEQ, NCX_WY_JW, NCX_WY_NW, NCX_WY_V2, NCX_WY_CHECK | existing | existing | not introduced here; NCX_WY_PROF is the pre-existing WY profiler and is diagnostics, not acceptance | nc_gdp_wy_prefill nc_kernels.cu:2262-2287 |

  Rule 12 checked against this table: with every variable unset the only difference from HEAD is that a
  few extra branches test a cached bool. No allocation, no launch, no sync, no printed line changes.

7. EXPECTED WALL EFFECT (EST, with the basis written out)
  Two anchors, and every tok/s below is given on both, because they differ by 2 tok/s and a reader who
  mixes them will see a change that did not happen:
    anchor A  76.85 s/chunk, 106.6 tok/s at 120005 tokens (W1 l9a_120k; astra:37-47, dsa design :139).
    anchor B  78.3 s/chunk, 104.6 tok/s, the 16k S=0 leg of W2 (w2 section 1.1), where the DSA work sits
              inside a measured gpu_sync of 23.0 s. This is W2's next-window reference, which is why its
              rank row (w2:319) computes 107-111 tok/s for the same 2-5 s saving.

| arm | s/chunk saved (EST) | tok/s at A | tok/s at B | note |
|---|---|---|---|---|
| timer only | 0 | 106.6 | 104.6 | measurement, no wall change |
| D1 | 2-5 | 109-114 | 107-111 | depends on where the score pass really sits; timer decides |
| D1+D3 | 2.4-5.7 | 110-115 | 108-113 | D1's 2-5 plus D3's 0.4-0.7 (dsa design :95); D3 is the smaller half |
| D1+D3+D2 | 2.5-5.9 | 110-115 | 108-113 | the design's own D1+D2+D3 band (dsa design :144); D2 carries a sign-off |
| everything incl. D4/D5 | 2.5-6.9 | 110-117 | 108-115 | the design's own ceiling row (dsa design :145); D4/D5 only if a timer justifies them |

  Read the table as a band, not a point. The ceiling of this whole lane is about 7 s of a 76.85 s chunk:
  it is a 3-9% lever that rides alongside the ranks 1-3 work (read pipeline, GPU staging, wider expert
  groups), and it is not a route to 400 tok/s (astra:367 puts a 2x indexer alone at 111.3). Any claim of
  more than ~+5 tok/s from this lane should be treated as an error until a leg shows it.

8. MEMORY COST
  VRAM: +0 for D1 and D3 (LDS only: D1 12.81 KiB/block, D3 16-24 KiB/block). No allocation is resized;
  d_idx_scores (32 rows x max_ctx x 4 B = 32 MiB/card, nc_engine.cu:5674-5675) keeps its size because
  IDX_TILE stays 32. Timer events: 64 per card at level >= 2, ~1 KiB of handles.
  The one allocation that can grow, and only when armed: the opt-in probe ring in 2.5 item 4 -
  1,024 pairs = 2,048 events per probed layer if the score/selection split is wanted, ~32 KiB of handles
  at 16 B each, created only when STRATA_NC_DSA_PROBE is set. It is per probed layer, so probe one layer,
  not eight. Nothing else in this plan allocates.
  Host: +0. The WY workspace keeps its current alias (d_fp8_deq, else d_idx_scores, else a compact
  allocation, nc_engine.cu:6013-6029) - this plan does not touch that choice, and must not, because the
  DSA scratch is the fallback alias.
  Every speed leg still reports max_rss, VmHWM, min available, system swap, engine swap and per-card VRAM
  peak (operator directive 2026-11-12). Headroom on this box is 931/967 MiB at S=0 (W2 section 2.1); this
  lane spends none of it.

9. CORRECTNESS AND QUALITY GATE HOOKS

9.1 The temp-0 gate is not available as a token sha
  W2 section 2.7: the unmodified control binary does not reproduce byte-identical greedy output at
  temperature 0 (char 0 differs). So no arm here is accepted on a response sha - which is a direct
  contradiction of the source design's own Phase-1 gate, "the same temp-0 reply sha on a warm engine
  (rule 55)" (dsa design :158-159). That sentence was written before W2 measured the failure, and it is
  the second of the two places this plan departs from the approved design as written - the other is the
  four-pair timer (2.3b, now two pairs). Both departures are named in section 13 rather than made
  quietly. Rule 72 is the route for this one: the operator waives the sha gate for this lane and the
  per-intermediate gates plus 9.4 stand in its place.
  Note the tension rather than papering over it: the mechanism behind that failure is most likely the
  tie-order race inside the selection (section 5, D2), so the waiver is the honest position only until
  that race is decided.
  D1 and D3 are designed to be provably exact, so they are gated on the intermediate they actually change
  (9.2, 9.3) plus a logit/KL gate (9.4). D2, which is a rounding change, is gated on rule-72 sign-off.

9.2 Score-array bit compare (the D1 gate)
  This subsection has two parts: the comparator the gate uses (also see 9.3), and the three harness
  blockers that must be cleared before the comparator can report anything at all. The blockers come
  first in reading order because they decide whether the gate is usable.
  Blocker A, and it is worse than the abort below: the indexer test that DOES run before it,
  test_dsa_radix_topk_and_mqa (nc_unit_test.cpp:202-250, called at :3138), prints
  "bad=2048" on this box, i.e. every one of the 2048 selected indices fails its own check
  (out/..._w2/nc_unit_test_run.log:11). It prints the word PASS/CHECK while returning false, so a reader
  of the log alone would miss it. Either the test's setup (it passes stream 0 and a null topk_scratch,
  :235) or the kernel is wrong on this box, and nothing in W2 depended on it, so it was never
  investigated. A gate cannot rest on a test that already reports a total mismatch: establishing which
  side is wrong is part of step 0, before D1 is judged.
  Read the failure precisely, because it narrows the search a lot: bad = 2048 means EVERY entry fails,
  and the test's own predicate (:245) fails an entry either when the index is outside [0, 2500) or when
  that index's score is below the reference threshold. A tie-order artifact, or any ordinary rounding
  difference, could only fail a handful near the boundary. So this is systematic: either the selection
  returned the -1 sentinel everywhere, or the score array itself is ~0/NaN on this box. The cheap first
  probe is 10 lines of printf in the test - the first 8 scores and the first 8 indices - which separates
  the two cases before any kernel is blamed.
  Do not jump to the comfortable explanation. The obvious candidate - the CPU reference sums the 128-element
  dot sequentially (nc_unit_test.cpp:219) while the kernel sums 16 lane partials through a shuffle tree
  (:2774-2777, four __shfl_xor_sync steps) and folds them with fmaf at :2779 - is a real difference, but
  it is a ~1e-5 effect on values of order
  10, against a 1e-4 tolerance (:245). That sells a handful of boundary flips, not 2048. So if the print
  shows the scores in the right range, the cause is structural (a stride, a sentinel, an uninitialised
  array) and the test is right to fail; if the scores are ~0 or NaN, the score pass is the suspect. Either
  way the print decides, and the answer must be recorded before D1 is judged, because a green score-sha
  gate on a broken harness proves nothing. Note also that this test takes the k_dsa_radix_topk path
  (topk_scratch is null at :235 AND max_kv is 2500, below the 8192 the hist11 branch needs, so neither
  condition of the branch at nc_kernels.cu:3123 can hold), and that the 65536-token sub-test which does
  pass a scratch buffer (nc_unit_test.cpp:1016) has never run on this box, because it sits behind the
  abort at :3146.
  Blocker B: nc_unit_test aborts on this box (SIGABRT, "rocBLAS internal error: Handle
  object destroyed while device memory still in use") immediately after the FP8 block, i.e. right after
  the test_fp8_block32_linear call at nc_unit_test.cpp:3139, so test_mqa16_and_256k_dsa_topk (:3146) and
  test_dsa_indexer_tc_parity (:3160) never run (out/..._w2/nc_unit_test_run.log:13; the abort is
  recorded as pre-existing in BUILD_NOTES.txt section 8). nc_unit_test ignores argv (main at :3128), so a
  name filter must be added (argc/argv + a per-test switch, ~20 lines) before any DSA result from that
  binary means anything. That filter is a prerequisite of both gates.
  Blocker C: the comparator that is closest to the one D1 needs, test_dsa_indexer_tc_parity
  (nc_unit_test.cpp:1888-1950), cannot serve as written on this box, for a subtler reason than "the TC
  kernel is missing". The mechanism: nc_dsa_indexer_topk's TC branch is preprocessor-excluded on HIP
  (#if !defined(STRATA_USE_HIP) at nc_kernels.cu:3107, the #else voiding use_tc at :3113-3115), so both
  calls in the test - use_tc false at :1915 and use_tc true at :1916 - run the SAME vec kernel and the
  same radix topk into two separate output buffers. The comparison is therefore vec against vec: it
  passes trivially and measures nothing, because the two sides differ only by the buffer address. It also
  does not skip, because its guard tests cc_major < 8 (:1891-1894) while HIP reports 9 for gfx906
  (nc_engine.cu:41-49). Reuse its SHAPE - two score buffers, a set difference over the top-K, event
  timing - and re-point it at old kernel vs new kernel, which is a comparison that can actually fail.
  The gate shape itself, once the three blockers are cleared: T=32, idx_heads=4, idx_dim=128, kv 32768 and
  131072, q/w/k from a fixed seed; run the dispatcher twice into two score buffers, once on each kernel;
  compare sha256 of the full score tile, then the top-2048 set per row, then d_dsa_o.
  How "twice, once on each kernel" is arranged, because the obvious way cannot work: STRATA_NC_DSA_TILE
  is a static const read once per PROCESS (3.2), so a single test process cannot flip it between the two
  calls - both calls would take the same branch and the compare would be vec-against-vec with extra
  steps, which is precisely blocker C's failure mode in a new costume. Two workable forms:
    (i) pass an explicit bool down. nc_dsa_indexer_topk already ends in defaulted parameters
        (nc_kernels.cuh:254-259, topk_scratch/use_tc/scores_only), so add one more defaulted
        bool force_tile = false that ORs into the env check; the unit test passes false then true, the
        engine never passes it and keeps the env behaviour. This is what this plan implements.
    (ii) run two processes with different env and compare the two output files. Correct too, but it
        needs a file format, a comparator and a harness change - more surface for the same evidence.
  Either way the assertion must be that the two calls actually took DIFFERENT paths, i.e. the test prints
  which kernel each call dispatched. Without that, a bug that makes both calls take the vec branch reads
  as a pass.

9.3 Attention output compare (the D3 gate)
  test_mqa16_and_256k_dsa_topk (nc_unit_test.cpp:927-1038) already compares d_dsa_o against a double
  reference with cos > 0.9999 (:993). For D3 the needed comparison is stricter and cheaper: same inputs,
  old kernel vs new, byte compare of d_dsa_o. Nothing else in that test needs to change. Note it is
  exactly the sub-test that the abort (blocker B) stops from running, so 9.3 depends on the name filter
  just as much as 9.2 does.

9.4 Logit/KL gate for the end-to-end arm (both D1 and D3)
  tools/nemochonk_quality_gate.py: --prepare once, then --run per arm, then --compare. Bars at :94:
  delta PPL <= 0.5%, mean KL <= 0.02, p99 KL <= 1.0, top-1 >= 99%. The probe is sha-pinned
  (PROBE_SHA256 at :88, refusal at :441), and the probe links nc_kernels.cu, so each arm has a different
  probe sha: the run must pass --allow-other-probe (:868) and record both shas in the leg note. Say that
  in the report rather than being surprised by the refusal.
  Absolute expectation, and it cannot be stated as "0.000% or nothing" while 9.1 holds. The baseline
  repeats are not bit-identical through the engine: with the temp-0 reply sha known to differ between
  identical runs (W2 section 2.7), two legs of the SAME binary already produce a nonzero delta PPL, a
  nonzero mean KL and a top-1 below 100%, and the probable mechanism is the selection tie order this plan
  parks as D2 (:2936, :2943). So the gate is run as a spread control:
    1. baseline vs baseline: two off-arm runs, --compare. The resulting delta PPL, mean KL, p99 KL and
       top-1 become the acceptance floor, recorded in the leg note as four numbers.
    2. change vs baseline: the on-arm must stay inside that floor, or improve on it. Only a delta beyond
       the baseline spread is a bug in this change.
  The per-intermediate gates in 9.2 and 9.3 remain primary and are unaffected by this: they compare two
  kernels on the same device buffers in one process, with no engine and no sampling, so a mismatch there
  is unambiguous - one process is enough precisely because the kernel choice is passed in as a parameter
  (9.2) rather than read from a static env var. Do not quote a 0.000% expectation until D2 is fixed; quoting one now would be a claim
  that the baseline itself does not make.
  That spread control costs two extra --run invocations (two off-arm runs where rev 1 budgeted one), and
  step 4's 1.5 d already includes them.

10. MEASUREMENT PLAN INSIDE A WINDOW
  Standing regime is the operator's and is not changed here (rules 45, 46): one boot per block of legs
  through the W2 harness, port 8010 only, prod 8009 never stopped, chunk 8192, ctx 262144, promote 3,
  --host-experts-gb 22, cached_tokens 0 asserted, warm engine, lock taken by the window owner.
  Reuse out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/:
  run_boot.sh, check_boot.sh, run_leg.sh, run_gpu_sampler.py, slice_stream_stats.py (plus the new prefix
  pass), build_legs_table_w2.py. No new harness.

  Leg blocks are named A, B, C, D1, D2, E1, E2, F and G, not numbered, so they cannot be confused with
  the implementation steps 0-4 of section 12. D1/D2 and E1/E2 deliberately share a number per change and
  differ in the suffix: the "wall" suffix is a level-0 speed leg, the "timer" suffix a level-2 stage leg
  (R2), and they are never quoted in the same sentence.

  Two rules govern every block below, and both come from the code rather than from taste:
  R1 one boot per arm. Every switch in this plan is an env var read once into a static const
     (nc_kernels.cu:2262, :2283-2287, :3846; nc_engine.cu:57-62), and run_boot.sh:27 starts one engine
     process that run_leg.sh:32-34 only POSTs to. A boot therefore carries exactly one value of
     STRATA_NC_DSA_TILE and one value of STRATA_NC_STREAM_STATS.
  R2 level-0 walls and level-2 timer fields are never mixed. idx_ms, mqa_ms and wy_ms only exist at
     level >= 2 (2.4), and level 2 adds a per-card drain per chunk (2.3), so a level-2 wall is not
     comparable to a level-0/1 wall. Worse, the drain count grows with the number of chunks, so a level-2
     wall is not even comparable to another level-2 wall with a different chunk count. So a speed claim
     is carried by level-0 legs, and a stage attribution by level-2 legs; each block states which one it
     accepts.

| leg block | legs | level | gate to continue |
|---|---|---|---|
| A timer fields | one boot at level 2: warm leg, then 16k, then 8k | 2 | closure check 2.5 item 3 passes; 8 [nc-dsa] lines per chunk (4 per card) and 1 [nc-wy] per GDP block per chunk; one [nc-prof] line per card per chunk, so the 16k leg shows 2 chunks and the 8k leg 1 - a count that does not match the chunk count means the per-chunk drain (2.3) was wired at forward level |
| B decision | none (arithmetic on block A's timer fields) | - | if idx_ms < 2 s the score pass is near its floor: skip D1, go to D3 only |
| C parity | host-only unit run with the name filter | - | score sha identical, selection set identical, d_dsa_o byte identical |
| D1 wall D1 A/B | 4 boots: off, on, on, off (order balanced), each 16k then 8k, warm leg first | 0 | on-arm chunk wall below the off-arm pair by more than the off-vs-off spread; every memory column reported |
| D2 timer D1 | 2 boots at level 2 (off, on), same legs | 2 | idx_ms down by more than the off-vs-off spread in block A; walls from this block are NOT quoted |
| E1 wall D3 A/B | 4 boots same shape as block D1 wall, 16k only | 0 | chunk wall down, d_dsa_o byte identical on the unit test |
| E2 timer D3 | 2 boots at level 2 (off, on) | 2 | mqa_ms down by more than the off-vs-off spread |
| F quality | quality_gate --run per arm + --compare | - | bars of 9.4, judged against the baseline repeat spread (9.4) |
| G confirmation | 120k, S=0: off boot, on boot, off boot again (three boots) | 0 | pp tok/s vs W1's 106.6 and vs the same-day off-arm pair; the repeated off boot is the spread control |
  The off-vs-off spread in blocks D1 wall, D2 timer and G is the acceptance floor for the whole plan:
  W2 section 1.4 measured that two identical boots do not reproduce, so a change below that spread is
  not a change this lane can claim. Each pair is also listed in legs_boot.txt (run_leg.sh:17-19) so
  build_legs_table_w2.py keeps arm and boot together.
  GPU busy analysis: run_gpu_sampler.py writes the CSV (run_leg.sh:21) but nothing calls analyze_gpu.py,
  and that script prints four shares - both>50%, only card3, only card2, neither - plus a per-card busy
  mean and max (analyze_gpu.py:46-52). It prints no union line; derive union as both + only2 + only3 or
  quote the four shares as they come. Call it per leg by hand (or add the call to run_leg.sh), so a wall
  gain is not read as a scheduling artifact. A first-request leg is not a baseline (W2 section 1.4).

11. RISKS

| risk | why | guard |
|---|---|---|
| the EST collapses | the 4.5-7.5 s indexer figure is a FLOP model (compute-track :53); the score kernel's own comment claims ~850 GB/s | step 0 before any code |
| D1 not bit-exact after all | -ffp-contract=fast (CMakeLists.txt:200) may regroup the lane partial if the source expression changes | keep the expression textually identical; gate on the score sha; reclassify as rounding if it fails |
| LDS/occupancy loss | 12.81 KiB (D1) and 16-24 KiB (D3) per block | launch_bounds, --save-temps check, measure both bounds if 4 blocks/SM is lost |
| tail masking errors | 4-row blocks x 32-key tiles meet two different row limits at tc<32 and at the sequence end | unit test at T=4,5,31,32 and kv = 2049, 8191, 32769 |
| super-chunk L2 residency | a layer-major visit runs 8 sub-chunk indexer calls back to back, changing L2 reuse | measure D1 with S=0 (the default) and note S>0 is out of scope; W2 measured S=8192/16384 slower for unrelated reasons |
| timer drain distorts the wall | one sync per card PER CHUNK at level >= 2 (2.3), so the drain count scales with the chunk count - a 120k leg pays about 15 per card, a 16k leg 2 | level-2 walls are labelled and never compared to level-0/1 walls (section 10 R2); every speed claim comes from a level-0 leg |
| timer events lost across chunks | pairs are per block, but the drain is invoked once per forward at :7389 and :7647, so a multi-chunk request would overwrite every chunk but the last | the drain moves to per-chunk sites (2.3), zeroes after reading, and prints chunk= so a missing chunk is visible (2.4) |
| event pool outgrown by an explicit --split | a fixed 32-pair pool covers only the 20/21 auto split; all 8 DSA blocks plus 32 GDP blocks on one card needs 48 | size the pool from the placement, or guard with a warning and turn the pairs off (2.3) |
| boot-to-boot spread swallows the gain | the A/B needs two boots per arm because the env switch is read once (3.2), and W2 section 1.4 measured that two identical boots do not reproduce | balanced off/on/on/off order plus a repeated off boot (section 10 blocks D1 wall, G); a gain below the off-vs-off spread is not claimed |
| D3(a) pipeline written wrong | 512 threads are both loaders and computers (:3221-3223), so a blind buffer swap either stalls on the LDG or races on the buffer | the exact prologue/register-staging/single-barrier order in 4.1; gate on d_dsa_o byte compare, and step 4 of that order is the one to check first if it fails |
| D1 tail masking wrong | the key tile is shared by four rows with four different q_pos, and grid.y = (T+3)/4 adds dead rows | load predicate is block-wide (j < max_kv) with per-row masking at compute; store tests t < T && j <= q_pos (3.2); unit test at T=4,5,31,32 and kv not a multiple of 8 |
| D3(a) partial next tile | a next tile with 1..7 valid keys lets loader threads read past i1 (4.1(a)) | cnt_next = min(8, i1-(base+8)) and ld_tk < cnt_next, same shape as :3230-3232; d_dsa_o byte compare catches a wrong key |
| unit-test abort blocks the gates | pre-existing SIGABRT right after nc_unit_test.cpp:3139 | add the name filter first (9.2); if that is refused, build a small standalone parity binary modelled on hip/nc_lbench.cu:1-14 rather than duplicating comparators |
| a DSA test that already fails on this box | test_dsa_radix_topk_and_mqa reports bad=2048 here (9.2), and it runs BEFORE the abort | establish the failing side in step 0; a gate cannot rest on it either |
| probe sha pin refusal | the probe links the changed kernels | --allow-other-probe plus both shas recorded |
| tree not clean | at HEAD 84d8e9b0f7 two journals from other lanes are modified in the working tree (nemochonk_cpu_expert_path_design, nemochonk_vram_packing...plan) | the window owner's tracked-clean gate needs those resolved or the gate records them explicitly |

12. ORDER AND EFFORT

| step | work | files | effort |
|---|---|---|---|
| 0 | level scheme + per-chunk drain helper + DSA/WY pairs + [nc-dsa]/[nc-wy]/[nc-prof] + slice pass + name filter + localise blocker A (bad=2048) | nc_engine.cu (per-chunk call sites near :7347 and :7609, pairs at :2754-2775, :2857-2869, forward-level line at :7387-7390 kept), slice_stream_stats.py, nc_unit_test.cpp | 1.5 d (2 if blocker A needs the ncx localiser) |
| 1 | timer window: one boot, 16k + 8k at level 2 | - | 0.5 d |
| 2 | D1 tiled kernel + env dispatch + forced-path parameter for the parity test | nc_kernels.cu:2785 (add), :3116-3120 (dispatch), nc_kernels.cuh:254-259 (one more defaulted bool, so the engine's call sites are untouched) | 2 d |
| 3 | D3 (a) double buffer, (b) index LDS if needed | nc_kernels.cu:3201-3202, :3227-3272 | 1 d |
| 4 | A/B window (two boots per arm), quality gate, 120k confirmation | - | 1.5 d |
  Total 6.5 d including two window slots (1.5 + 0.5 + 2 + 1 + 1.5), or 7 if blocker A needs the ncx
  localiser - the step column and the total now agree; rev 2 printed 5.5-6.5 against a 6-6.5 step sum.
  Up one day from rev 1 for two reasons, both real rather than padding: the boot count (section 10 R1)
  and the per-chunk drain helper (2.3, which is two call sites and a zeroing contract, not a one-liner).
  Two legitimate stop points: after leg block A, if idx_ms shows the score pass is already at its floor
  (then only D3 is left and it is worth 0.4-0.7 s); and after leg block D2 timer, if the measured D1
  gain in idx_ms is under 1 s - then the lane is closed with a written negative result, which is a real
  outcome and cheaper than leg blocks E1-G.

13. ORACLE ANSWERS, AND WHAT CHANGED BECAUSE OF THEM
  All twelve original questions are answered and applied. Two are still open, both created by later
  review rounds rather than by the original list: Q13 (two boots per arm, or add a runtime control) and
  Q15 (whose drain wins - see below).

| q | answer | where it landed |
|---|---|---|
| Q1 shape | approved: 4 rows x 32 keys first, ROWS/KEYS as template parameters, 32x8 deferred | 3.1, 3.3 |
| Q2 name filter | approved as a test-only change in nc_unit_test.cpp (main at :3128) | 9.2 blocker B, step 0 |
| Q3 timer home | shared level 2, new prefixes, same parser as the phase timer (integer clamped to 3, plus the literal ">=3"), no separate env var | 2.2, 6.1 |
| Q4 D2 | confirmed: determinism fix under rule 72, not a speed arm | 5 (D2 row) |
| Q5 9.4 | kept, but with a baseline-vs-baseline repeat; exact 0/0/100% is not demanded until D2 is fixed; per-intermediate gates are primary | 9.4 |
| Q6 super-chunk | out of scope, S=0 default | 11 (risk row) |
| Q7 two pairs | accepted, two pairs per DSA layer plus the opt-in probe ring | 2.3, 2.3b |
| Q8 rule-72 substitution | recommended accept, with the waiver recorded | 9.1 |
| Q9 bad=2048 | localisation belongs in step 0, coordinate with the determinism owner, does not block the timer or D3 | 9.2, step 0 |
| Q10 ncx | design reference only, no port of the ncx runtime to HIP | 3.5 |
| Q11 k_topk_det_fast copy | approved, test-only, with the ord_u32 ordering | 3.5 |
| Q12 hold or proceed | recommended: proceed with timer + D3 under per-intermediate gates; D1 acceptance needs the rule-72 substitution signed off OR the temp-0/D2 fix; do not claim both | 9.1, 9.4 |
| Q14 quality-run count | implied by Q5's spread control: two off-arm runs, not one, added to step 4 | 9.4, 12 |

  Q13 was created by the D1 defect and Q15 by the D26 one. Both are decisions rather than recorded
  recommendations, so they are stated as questions.

  Q15 (new, created by the D26 defect): this plan must drain once per CHUNK, because its pairs are keyed
  by block and a multi-chunk request would otherwise keep only the last chunk (2.3). The phase-timer
  design drains once per forward from print_stream_stats (:123-132). One drain must win, and per-chunk is
  the only correct choice for block-keyed pairs. Confirm that its drain moves into the same per-chunk
  helper, or say whose call site is authoritative - the two must not both exist, and this plan will not
  change another design's call site without that answer.

  Q13 (new, created by the D1 defect): every switch in this plan is an env var read once, so each A/B
  arm is a separate boot and the wall comparison carries the boot-to-boot spread that W2 section 1.4
  measured. Section 10 answers it with balanced off/on/on/off boots plus a repeated off boot, which is
  more machine time than one-boot ABAB would have cost (section 12 now charges 1.5 d for step 4, not 1
  d). The alternative is a real runtime control in the engine - a request field or a socket command that
  flips a non-static atomic - which is new engine surface, touches the default path, and is not in this
  plan. Confirm the two-boots-per-arm protocol, or order the runtime control and add 1 d to step 2.

14. DEFECT LOG (cumulative: rev 1 review 5 blocking + 20 corrections, rev 2 review 4 blocking +
  9 corrections, rev 3 review 6 corrections, rev 4 approval note 1 alignment, all 41 applied)

  Each row: the defect, the code fact that makes it true, where it is fixed. "Verified" means the cited
  engine or harness line was re-read in that session, not taken from the review text. Rows D1-D25 are
  the rev 1 review, fixed in rev 2; rows D26-D34 are the rev 2 review, fixed in rev 3.

| id | defect | code fact | fixed in |
|---|---|---|---|
| D1 | one-boot ABAB impossible with an env var | static const env reads nc_kernels.cu:2262, :2283-2287, :3846, nc_engine.cu:57-62; run_boot.sh:27 boots one engine, run_leg.sh:32-34 only POSTs. Verified | header, 0 table, 3.2, 10 R1 + blocks D1/D2/E1/E2/G, 12, Q13 |
| D2 | level-0 legs gated on level-2 fields; level-2 walls not comparable | the three stages exist only at level >= 2 (2.4) and the drain exists only there (2.2). Verified by construction | 10 R2 + the split into wall and timer blocks, 11 |
| D3 | D3(a) racy and non-overlapping | all 512 threads are loaders AND computers (:3221-3223); direct shared store from __ldg (:3235-3237) stalls on the LDG. Verified | 4.1(a): prologue, register staging, compute, store, one barrier |
| D4 | D1 masked at store only | reference predicates the key load and zero-fills (:2753-2757). Verified | 3.2 tail handling, now load-side |
| D5 | D1 head gate too loose; weight scale unstated | s_q sized for 4 heads; dispatch said <= 4; s_w holds the scaled float (:2749, scale :3106). Verified | 3.1 guard paragraph, 3.2 dispatch idx_heads == 4 |
| D6 | WY pair mislabels the fallback | use_wy true with a failed prefill still runs nc_gdp_recurrence (:2857-2869). Verified | 2.3, wy_ran flag |
| D7 | D3(c) cost and occupancy | extra reads marginal not 2x; 24 KiB/block fits 2 CTAs (64/24), 16 KiB fits 4. Verified against :3198-3202 | 4.1(c) |
| D8 | wrong tile range | late chunk is 13,981..15,001 tiles (447k..480k blocks/call, mean 14,491); 32,768 tiles is 256k context. Re-derived | 1.2 |
| D9 | astra cites on two depth bases | astra:110 is the 115,909.5 basis, astra:170 the 60,003 basis; 3.932e9 x 1024 B = 4.03 TFLOP. Verified | 1.2 |
| D10 | blocker C reason wrong | TC branch preprocessor-excluded (:3107-3115), so both nc_unit_test.cpp:1915-1916 calls run the vec kernel: vec vs vec, trivially equal. Verified | 9.2 blocker C |
| D11 | 9.4 contradicts 9.1 | baseline repeats are not bit-identical (W2 2.7). Verified as a contradiction | 9.4 spread control |
| D12 | probe ring undersized | 256 score + 256 selection launches per layer at 8k, 512 each at 16k, from T/IDX_TILE. Verified | 2.5 item 4, 6.1 |
| D13 | level parser mismatch | phase-timer :57, :446-448 define 0/1/2/>=3. Verified | 2.2, first as a table for non-canonical strings and finally as the clamp confirmed in rev 5 (D41) |
| D14 | closure double-counts | phase-timer span pairs cover DSA and GDP blocks too (:133-141). Verified | 2.5 item 3, two acceptable forms |
| D15 | wrong lw4b line | :2 is parsed kind=PREFILL, :3 is verbatim=[nc-stream]. Verified | 2.5 item 1 |
| D16 | 198 GiB cite and unit | dsa design :65, :73 count 7 passes; 198 GiB at 850 GB/s is 0.25 s; 6 scans here are 182 GB = 170 GiB. Verified | 5, D2 row |
| D17 | llvm-mc invocation incomplete | -mcpu alone errors; with -triple=amdgcn-amd-amdhsa it encodes [0x00,0x40,0xa3,0xd3,0x01,0x05,0x0e,0x1c]. Verified this session | 5, D6 row |
| D18 | intrinsics path missing | engine/include/strata/hip_compat/intrinsics.hpp:32-37. Verified | 5, int8 row |
| D19 | hist11 condition incomplete | :3123 is T==1 && max_kv>8192 && max_kv>topk && topk_scratch!=nullptr; :3134-3136 is the else. Verified | 1.1 |
| D20 | mean max_kv vs mean valid positions; blockIdx.y | 115,909.5 valid positions against 115,925 mean max_kv; t = 4*blockIdx.y + r. Verified | 1.1, 3.1 |
| D21 | idx_ms=%.3f cannot print n/a | - | 2.4 |
| D22 | sp_row 8 KiB assumes topk <= 2048 | topk is a kernel argument; the row is read at :3231 and :3244. Verified | 4.1(b) guard plus fallback |
| D23 | TC-capable hardware claim inverted | on CUDA the TC branch needs T >= 16 (:3108), so T=4..15 already uses the vec kernel and would take the tile kernel. Verified | 3.2 new paragraph |
| D24 | sampler and analyzer claim wrong | run_leg.sh:21 starts the sampler, nothing calls analyze_gpu.py, which prints four shares plus per-card mean/max and no union line (:46-52). Verified | 10 closing paragraph |
| D25 | "40-60% of that floor" | it is 40-60% of peak, i.e. 0.48-0.72 s. Re-derived | 3.4 |

  Two consequences of the review that are not single-line fixes and are easy to miss when skimming:
  the acceptance protocol is now boot-blocked, because an env switch cannot be flipped inside a running
  engine (section 10 R1), and the two D1 defects that would have failed silently - load-side masking and
  the head-count gate - are stated as preconditions of the parity gate, not as implementation detail.

  Second review (rev 2 -> rev 3). D26 through D29 are blocking; the rest are corrections.

| id | defect | code fact | fixed in |
|---|---|---|---|
| D26 | timer pairs are per chunk but the drain is per forward | print_stream_stats is called once per forward, at nc_engine.cu:7389 (outside the loop, after the closing brace at :7386) after while (done < T) (:7109, done += chunk at :7347), and at :7647 after the super-chunk loop (:7428, done += S_cur at :7609). A 16k request at chunk 8192 is two passes; 120k is about fifteen. Verified | 2.3 drain paragraph with both call sites, 2.4 [nc-prof] chunk= and pairs=, 11 (two new risk rows), 12, Q15 |
| D27 | D1 tail masking predicated per row on a SHARED key tile | the tile is shared by 4 rows with 4 different q_pos, so a per-row zero-fill corrupts the deeper row; and the store needs t < T because grid.y = (T+3)/4 dead rows have q_pos >= max_kv. Reference (:2753-2757, :2782-2784) is one-row-per-block and cannot be copied literally. Verified | 3.2 rewritten: block-wide load (j < max_kv), per-row masking at compute, store tests t < T && j <= q_pos |
| D28 | D3(a) prefetch misses a partial next tile | loader predicate must be ld_tk < cnt_next with cnt_next = min(8, i1-(base+8)); the current loader uses exactly this shape at :3230-3232. Dense kv_len = pos_start+t+1 (:3193) is not a multiple of 8, so the hazard is an out-of-bounds global read, not a consumed garbage value. Verified | 4.1(a) steps (1)-(3), the tail-case list now has three cases, hazard reason corrected in rev 4 |
| D29 | the parity gate cannot toggle the arm inside one process | STRATA_NC_DSA_TILE is a static const (3.2), so two calls in one process take the same branch - which is blocker C's failure in a new costume | 9.2: an explicit defaulted bool appended to nc_dsa_indexer_topk (nc_kernels.cuh:254-259 already ends in defaulted params), and the test prints which kernel each call took |
| D30 | max_kv upper bound wrong | the last call's max_kv is pos_start + T = 120,005, not 120,037 | 1.2 |
| D31 | [nc-dsa] field semantics | pair A spans the whole layer, so rows = T and there is no single max_kv: the indexer scores to pos_start+T while sparse MQA walks topk=2048 | 2.4: rows = T, two fields mi and mk, and the "changes through a chunk" sentence removed |
| D32 | "no placement can overflow it" only holds for the auto split | all 8 DSA blocks (16 pairs) plus 32 GDP blocks (32 pairs) on one card is 48 pairs against a fixed 32 | 2.3: size from the placement, or guard with a warning; claim removed |
| D33 | design :95 misquoted | it says "KV reads x2 = 256 GiB per chunk = 0.27 s", i.e. the doubled total, not a 128 GiB single-card charge | 4.1(c) |
| D34 | idx_heads < 4 does not read past q_idx | the kernel zero-fills h >= idx_heads, so the ==4 gate is a scope gate, not a bounds gate | 3.1 rewritten with the real reasons |

  Also fixed in rev 3 without their own row: the level parser gained an explicit rule covering "abc",
  "01", "10" and the literal ">=3" (2.2, D13 row) - its final form is the clamp settled in rev 5, D41;
  the effort total equals its step sum, 6.5 d or 7 (12); and the shuffle/fma citation for the ~1e-5
  argument is split correctly into :2774-2777 and :2779 (9.2).

  What the second review changed structurally, beyond the four blockers: the timer is no longer a
  print-time instrument but a per-chunk one, which also settles the phase-timer coordination question
  (Q15); and D1's tail rule is now "the load is block-wide, the mask is per row", which is the opposite
  of what rev 2 said and is the difference between a correct score array and one that is wrong in the
  last tile of every row.

  Third review (rev 3 -> rev 4). No blockers; six corrections, all internal consistency or arithmetic.

| id | defect | code fact | fixed in |
|---|---|---|---|
| D35 | step 0 effort disagreed between the two tables | section 0 said 1 d, section 12 said 1.5 d, so the sum read 6.0 or 6.5 depending on which table a reader started from | section 0 step 0 now 1.5 d (2 with the ncx localiser), matching the 6.5 / 7 total in section 12 |
| D36 | the level parser rejected the literal ">=3" | phase-timer :57 maps the STRING ">=3" to 3; rev 3 read it as documentation of a clamp and would have returned 0 with a warning, contradicting "keep the phase-timer's parser" | 2.2 rule 4. Its rev-4 rule 5 is itself superseded by D41: it sent "3" and "10" to 0, and phase-timer rev 2 clamps them to 3 |
| D37 | two D1 sizing numbers wrong | a 32x8 block covers 256 row-key pairs against 128 for 4x32, so per-block work is about 2x not 16x; blocks per call go 59M -> about 30M, not 7M | 3.3, with the block-count derivation written out from (32/ROWS) x (max_kv/KEYS) rather than by eye |
| D38 | MQA read floor used 0.08 / 0.16 s | 68.7 GB per card at ~1 TB/s is 0.07 s, and 0.14 s if one card is charged both - the figures 4.1(c) already used two paragraphs later | 4.1(b) |
| D39 | D28's hazard reason was wrong | a wrongly prefetched slot is never consumed, because the compute loop runs tk < cnt (:3228); the real hazard is the out-of-bounds global read of k_cache / v_cache in the dense case (:3193) | 4.1(a) rewritten: OOB read plus wasted traffic, and an explicit note that the garbage value never reaches the sum |
| D40 | D5 called parked in section 0, measure-only in section 5 | section 5 lists D5 as "measure only" because wy_ms already covers it; section 0 lumped it with the parked items | section 0 last row now separates the parked items from D5 and points at section 5 |

  Rev 4 is a consistency pass rather than a redesign: no finding changed a mechanism, and the only
  content change is D36, where the plan's parser now matches the phase timer's literal string instead of
  inventing a clamp. The lesson worth keeping from these six is D39's: a plausible-sounding failure
  ("a wrong key reaches the sum") that the code cannot actually produce is worse than no reason at all,
  because it sends the next reader to the wrong place.

  Approval note (rev 4 -> rev 5). Not a defect in this plan's own reasoning: an alignment with phase-timer
  rev 2, which revised the parser that this plan names as its authority.

| id | item | the source | fixed in |
|---|---|---|---|
| D41 | rule 5 sent the integers "3" and "10" to level 0, where the revised phase timer clamps them to 3 | phase-timer 1.3 :78-97 now defines the parser explicitly - integer clamped to 3, the literal ">=3" also 3, anything non-numeric 0 with a warning - and :92-97 says so precisely because this plan reads it as the authority; 6.1 :508-510 and the log row :642-646 repeat it. Verified | 2.2 rewritten to the clamp, and 6.1, the Q3 row and the D36 row all restated from it |

  What changed in substance: nothing except the fate of the strings "3", "7" and "10", which are now level
  3 instead of level 0 with a warning. A user typing 3 gets what they asked for, which is the reason the
  phase timer adopted the clamp. The failure direction for a non-numeric value is unchanged (off, with a
  warning), so the one behaviour change against today's code that a commit message must mention is still
  the "abc" one in 2.2.
  The alignment rule this leaves behind, stated so the next divergence is caught rather than absorbed:
  where this plan and the phase-timer design both describe the level parser, the phase timer's 1.3 is the
  authority and this plan is corrected to match. This plan adds no second reader and no second variable,
  so there is exactly one parser to keep right.
