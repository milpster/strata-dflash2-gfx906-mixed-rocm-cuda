NemoChonk A2: read-once window / prompt-stage memo across prefill chunks - design
2026-12-29. Read-only design. Only file written: this one. No build, no boot, no GPU, no prod contact, no commit.
Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 066c703b8f (engine 8c93e80d98; nc_engine.cu
unchanged since, every line below re-read in this tree).
Labels: MEASURED = a number read from W2 output under
out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/ ; DERIVED = arithmetic on
measured numbers, shown ; STATIC = read from engine source, not run ; EST = a model with no measurement.

====================================================================
1. VERDICT FIRST
====================================================================
A2 as specified in the wave plan (a bounded 256-512 MiB host LRU memo keyed by expert, filled by the cold read,
reused across chunks) is worth 0.1-0.2 s per 8192-token chunk, not the plan's EST of -2.5 to -5 s. That is
0.1-0.3 percent of the wall and inside the recorded boot spread. Three measured facts decide it:

| # | fact | MEASURED value | consequence |
|---|---|---|---|
| 1 | the population a memo must cover (every streamed expert of the model) | 6,475 pairs = 20.16 GiB | a 512 MiB memo covers 2.5 percent of it |
| 2 | reads per 8192-token chunk | 5,353 pairs = 17.05 GiB | a memo hit can only remove a read it already holds |
| 3 | repeat fraction across chunks (reads made minus distinct pairs) | 10,952 reads of 6,475 distinct pairs over a 16k request = 4,477 repeats = 40.9 percent of reads = 13.94 GiB of the 34.09 GiB read | the ceiling of ANY cross-chunk memo at 16k is 6.97 GiB per chunk = 7.69 s at today's rate, and only at full coverage |

A memo sized to the plan's cap therefore captures 2.5 percent of a 41 percent effect: 0.19 s per chunk. The
plan's own gain estimate (-2.5 to -5 s) is arithmetically reachable only with 6.7 to 13.4 GiB of memo (section 3).
The 512 MiB the plan asks for does fit in this box's slack (7.3: about 6-7 GiB of MemAvailable headroom at a
20.00 / 22.00 GiB ledger), so the finding is not "no room" - it is that the room buys 0.19 s, and the sizes that
would pay are 13-40x larger than the room available.

Recommendation: DROP A2 for this box, and keep this design on file for a machine with spare host RAM. The one
variant that pays on this box is not a memo at all: spend the same bytes on the host expert arena, which is the
same mechanism with a static admission policy and no new code (section 4.6). That ceiling is the same 2.5 percent,
so it also does not pay, which is the real finding: this box has no spare host cache and therefore no read-once
lever above 0.2 s per chunk.

====================================================================
2. THE MEASURED BASIS (all from one W2 leg, plus the budget line of the same boot)
====================================================================
Leg lw2b_16k, boot b2_s0, S=0, chunk 8192, ctx 262144, promote 3, --host-experts-gb 22, scope 22/22/0.
Source: lw2b_16k_stream_stats.txt, lw2b_16k_engine_slice.log, b2_s0_scope.txt.

2.1 One nc-stream line covers TWO internal chunks, not one
MEASURED line: chunk_tokens=16419 batches=1097 cold_experts=10705 read_bytes=36605263872 cold_read_ms=37154
active_MiBps=928.37 wall_ms=156940.
STATIC: the chunk loop is nc_engine.cu:7109-7110 and print_stream_stats is called once AFTER the loop
(:7388-7389), so a 16,419-token forward prints one line for both of its 8,192-token chunks. This matters: every
per-chunk figure in this design is the line divided by 2, and the wave plan's 1.1 table already divides by the
chunk count this way.

| quantity | per forward call (16,419 tokens) | per 8,192-token chunk |
|---|---|---|
| cold_experts (pairs read) | 10,705 | 5,353 |
| read_bytes | 34.09 GiB | 17.05 GiB |
| batches | 1,097 | 549 |
| cold_read_ms | 37,154 | 18,577 |
| active_MiBps | 928.37 | 928.37 |

DERIVED: blob = eb.total() = 3,342,336 B = 3.1875 MiB = 3.342 MB (STATIC nc_engine.cu:5207 with L=768,
I=4096; the same 3.19 MiB the io design uses at :102), and the budget line (:61) cross-checks it: 3549 resident =
11.05 GiB gives 3.1875 MiB per blob. Counted in blobs, one chunk is 17.045 GiB / 3.1875 MiB = 5,476 blobs of read,
while its cold pair count (cold_experts/2) is 5,353 - the gap of 122 blobs, 2.4 percent, is read the pair counter
does not name. Section 3 sizes on the 5,353 pairs, so its byte figures sit 2.4 percent under the 17.045 GiB ceiling.

2.2 The population, and where the streamed set comes from
MEASURED, host budget line of the same boot:
  [nc] Host expert budget: 16.15 GiB | host-only 3549/10024 resident (11.05 GiB) | vram copies 1640/4312
       (5.10 GiB, promotion source) | arena 16.15 GiB total | streamed 6475 experts (20.16 GiB) |
       total 20.00 / 20.00 GiB
So 6,475 (layer, expert) pairs have no resident copy and are read on demand; 20.16 GiB is their whole extent.
STATIC: the "streamed" count is NcHostBudget::streamed_experts (nc_engine.cu:2409 area, printed by
nc_host_budget_report_line, nc_host_expert_budget.hpp:303).

2.3 The repeat fraction, measured without new code
MEASURED: streamed_experts=10952 is NcStats::host_file_streams, incremented once per real file read
(STATIC nc_engine.cu:2511-2514, counted only when count_stats is true). cold_experts=10705 is the matching
stream counter into NcStreamStats.
DERIVED: 10,952 reads against 6,475 distinct pairs = 4,477 reads that re-read a pair already read earlier in the
same request. In bytes: 4,477 x 3.1875 MiB = 13.94 GiB of the 34.09 GiB read (40.9 percent in pairs and the same
40.9 percent in bytes, because every blob is the same size). Per chunk, if every one of those repeats hit, the
saving ceiling is 6.97 GiB = 7.69 s at the measured 928 MiB/s or 3.40 s at the drive's 2,098 MiB/s.

Consequences, and they are the opposite of the plan's premise and the same as its conclusion:
  - the plan's EST of "15-30 percent chunk-to-chunk overlap" is LOW. The measured repeat fraction is 40.9
    percent at 16k, and it rises with chunk count (a 120k request is about 15 chunks over the same set, so nearly
    every routed pair is a repeat). Section 3.1 shows why that does not rescue the item: the repeat fraction sets
    the CEILING of what a full-coverage memo could return, and the budget sets the coverage.
  - the plan's conclusion that A2 is a small lever is RIGHT, but for a different reason than it gives. The
    overlap is large; the budget is what kills it (section 3).

2.4 Why a per-layer figure is 191 and not 512
DERIVED: 5,353 / 28 MoE layers = 191 cold pairs per layer per chunk, out of ~231 streamed pairs per layer
(6,475 / 28). So a single chunk reads 83 percent of that layer's streamed set, and the next chunk re-reads most of
it. This matches W2's 1.5 (191 cold experts per layer) and it is why the ceiling is a repeat fraction and not a
coverage fraction.

====================================================================
3. THE SIZING CURVE (the whole decision, in one table)
====================================================================
Model, DERIVED and stated so it can be rechecked: a memo of M bytes holds M / 3.1875 MiB blobs of the 6,475 the
set contains (3,342,336 B = 3.1875 MiB, not 3.342 MiB; see 2.1). Per chunk, hits = covered x (5,353 / 6,475) x
0.41 (a covered pair is routed in 83 percent of chunks and is a repeat in 41 percent of its reads); saved seconds
= hits x 3.1875 MiB / 928 MiB/s. No row of the table reaches the pair-level cap: the series tops out at 2,195 hits
= 6.83 GiB and the 6.97 GiB cap is 2,239 hits, so the full-set row is bound by the set itself (a memo of 20.16 GiB
holds all 6,475 pairs and not one more) and the curve flattens there.

| memo | blobs held | coverage of set | hits/chunk | GiB saved/chunk | s saved @928 MiB/s | s saved @2098 MiB/s (after A1) | tok/s from 104.6 (78.3 s chunk) |
|---|---|---|---|---|---|---|---|
| 0 (today) | 0 | 0.0 | 0 | 0.00 | 0.00 | 0.00 | 104.6 |
| 256 MiB | 80 | 1.2 | 27 | 0.08 | 0.09 | 0.04 | 104.7 |
| 512 MiB (plan cap) | 160 | 2.5 | 54 | 0.17 | 0.19 | 0.08 | 104.8 |
| 1 GiB | 321 | 5.0 | 109 | 0.34 | 0.37 | 0.17 | 105.1 |
| 2 GiB | 642 | 9.9 | 218 | 0.68 | 0.75 | 0.33 | 105.6 |
| 4 GiB | 1,285 | 19.8 | 436 | 1.36 | 1.50 | 0.66 | 106.6 |
| 6.7 GiB | 2,152 | 33.2 | 729 | 2.27 | 2.51 | 1.11 | 108.1 |
| 8 GiB | 2,570 | 39.7 | 871 | 2.71 | 2.99 | 1.32 | 108.8 |
| 13.4 GiB | 4,304 | 66.5 | 1,459 | 4.54 | 5.01 | 2.22 | 111.8 |
| 20.16 GiB (full set) | 6,476 | 100.0 | 2,195 | 6.83 | 7.54 | 3.33 | 115.7 |

The model in one line, so every cell can be recomputed:
hits = slots x (5,353 / 6,475) x 0.41 ; GiB = hits x 3.1875 MiB / 1,024 ; s = GiB x 1,024 / rate ;
tok/s = 104.6 x 78.3 / (78.3 - s). Checked cell by cell: 512 MiB gives 160 slots, 54 hits, 0.17 GiB, 0.19 s; the
full set gives 2,195 hits, 6.83 GiB, 7.54 s. The 6.97 GiB pair cap (4,477 repeats over the whole 16k request / 2
chunks = 2,239 hits per chunk) is never reached, because even a memo of the whole set returns 2,195 hits - 44 short
of the cap, 2 percent - so the cap is the arithmetic ceiling of the design and the set size is what the last row
spends.

3.1 The 120k prompt does not rescue it, and this is worth stating because the wave plan argues from the 120k read
It is tempting to say the long prompt is where a memo pays, since its repeat fraction rises toward 1 - 1/N over
N chunks. It does not pay, and the reason is that a memo's hits per chunk do not grow with N: a slot is hit in a
chunk whenever its pair is routed, which is 83 percent of chunks regardless of how many chunks there are. So the
per-chunk saving is fixed by the budget and only the per-request total grows with N:

| memo | pairs held | hits/chunk at 120k | GiB saved/chunk | s/chunk @928 | total s over a 15-chunk 120k request |
|---|---|---|---|---|---|
| 512 MiB | 160 | 132 | 0.41 | 0.45 | 6.8 |
| 4 GiB | 1,285 | 1,062 | 3.31 | 3.65 | 54.7 |
| 13.4 GiB | 4,304 | 3,558 | 11.08 | 12.22 | 183.3 |

DERIVED from the same routing share (5,353 / 6,475 = 0.827 pairs routed per chunk) with no repeat discount, because
at 15 chunks nearly every routed pair is a repeat. Read as tok/s, the 512 MiB row is 0.45 s of a 78.3 s chunk =
104.6 -> 105.2 tok/s, i.e. the same 0.2-0.5 percent band. The 6.8 s it saves over a whole 120k request is real
but it is 6.8 s of 1,175 s. This is the clearest statement of the design's finding: A2 is a per-request constant,
so it cannot move a per-token rate on this box at a budget this box can afford.

Read the table three ways.
  (a) The plan's -2.5 to -5 s band is the 6.7-13.4 GiB rows. Nothing smaller reaches it: the plan's own cap of
      512 MiB sits two orders of magnitude below that band, at 0.19 s.
  (b) The A1 column is the honest post-A1 figure. A1 removes the serialisation of the read, not its bytes, so a
      memo hit after A1 saves drive time only: at 2,098 MiB/s the 512 MiB row is 0.08 s per chunk and the 13.4 GiB
      row is 2.22 s. A2 gets weaker the better A1 is, so "only worth after A1" inverts: A2 is worth most BEFORE A1,
      and even then only 0.19 s at the cap the plan names.
  (c) The best row on a 20.16 GiB set is 115.7 tok/s from 104.6 - a 1.11x gain that requires holding the whole
      20.16 GiB streaming set in host RAM, which is a second arena, not a memo (4.6).

====================================================================
4. THE DESIGN (as it would be built, if an operator overrides section 1)
====================================================================
4.1 Shape
A request-scoped byte-window, keyed by (MoE layer, expert), holding the exact blob bytes the cold read produced,
filled on a miss and served on a later chunk's miss. One choke point: read_expert_blob (STATIC nc_engine.cu:2490)
is the only request-time reader (its own comment at :460 says so) and every cold path already goes through it -
chunk-major :3733, super-chunk :3935, promotion :4082, load-time fill :2628. A hook inside that one function
covers all four call sites and nothing else has to know the memo exists.

This is a deliberate departure from Strata's two mechanisms, and the reason is that neither fits here:
  - Strata read_once (include/strata/core/read_once.hpp:75-190) is built for a multi-threaded stager: shared_ptr
    holders per blob, a std::mutex on every find/admit, per-blob heap allocation. NemoChonk reads on one thread
    today (STATIC: the whole cold loop runs inline on the engine thread, :3733 and :3935), so a lock is dead
    weight; it becomes necessary only if A1's stager thread lands first, and then read_once's holder pattern is
    the right one to copy.
  - Strata PromptStageMemo (prefill.cpp:676-724) is a fixed-cap, never-evicting slot map for exactly the same
    reason ("a chunk reads a pair at most once"), which is false for NemoChonk (2.4: 83 percent of a layer's set
    is re-read next chunk, and admission must evict).

4.2 Key, and the one field it needs
The expert index repeats in every layer, so the key must contain the layer. The MoE layer ordinal exists only at
load time (blk_moe_idx built at STATIC nc_engine.cu:6400-6406, passed as mi at :6533). Add one field to
MoeLayerWeights (struct at :407): int moe_layer_index = -1; set it in the load loop beside mp (after :6533) from
blk_moe_idx, and for the MTP MoE layer (:5984) to cfg_.num_moe_layers so it never collides.
Key = (int64_t)m.moe_layer_index * cfg.num_experts + e. 28 x 512 + mtp fits in int64 trivially.

4.3 Lifecycle, stated exactly
| event | action | where |
|---|---|---|
| load | read the budget knob, size the byte pool once, charge or guard it (4.5) | load, beside the cold stage (nc_engine.cu:6132-6175) |
| request start | arm(): clear the map, zero held bytes, reset per-request counters | NcEngine::reset_stats (:4168) or the forward entry (:7096) |
| miss | pread into the stage buffer as today, then admit a copy of those bytes | read_expert_blob (:2490), after the pread at :2504 |
| hit | memcpy the held bytes into dst, no pread, count a hit | read_expert_blob, before the format guard at :2497 |
| request end | disarm(): drop every entry, free nothing (the pool is reused) | after the last chunk print (:7388), and in reset_state (:6691) and unload (:4173) |
| decode (T == 1) | memo disarmed, so decode never consults it | the T==1 branch at :7101-7104 already ends the stream window; reuse that gate |
A hit costs a memcpy of 3.1875 MiB into the stage buffer; a miss costs a 3.1875 MiB pread plus that same copy.
DERIVED at a conservative 8 GiB/s memcpy: hit 0.39 ms, miss 3.43 + 0.39 = 3.82 ms, so a hit is 3.43 ms cheaper and
the whole saving is the read time - 0.39 ms of copy is paid either way. That is why the curve in section 3 is
driven by the read rate and why section 3's post-A1 column falls in proportion.

4.4 Eviction and admission
LRU over the pool, one byte-budget, evict-until-fit, admit-never-refuse-a-blob-that-fits-alone (the read_once
rule at read_once.hpp:132-170, minus the lock). Admission policy: admit every miss. With a 41-93 percent repeat
fraction a frequency filter buys nothing at these sizes and would need a second table; LRU is enough and is what
read_once already does, so the behaviour is a known quantity.
Slab, not per-blob new[]: allocate the budget once at load as one block and hand out fixed-size slots of
impl_->max_eb_total bytes. STATIC basis for one fixed slot size: impl_->eb is computed once from the model's
expert geometry (:5201-5207) and max_eb_total is its total (:5207), raised by any layer that differs (:5853,
:5918, :5984) - so max_eb_total is by construction the largest blob any layer can produce. A slab of equal slots
at that size therefore fits every layer, including the MTP MoE layer, with no per-layer check at all. The waste
is (max - this layer's eb) per slot, which is 0 in this model because every MoE layer shares the geometry and 0
is what the measured cold_experts arithmetic assumes (2.1). The one unbounded case is a checkpoint whose MoE
layers really differ; that costs slack, never a wrong byte, because the slot is only ever read for its own
total() (the H2D at :3760 and :3962 copies m.eb.total()).

4.5 Budget: charge it or guard it, and why charging is a trap here
Two ways, and the design must pick one and say so:
  (a) Charge it to NcHostBudget::charge() BEFORE the arena cap is derived (STATIC: the derivation is at
      nc_engine.cu:6437-6444). Then --host-total-gb holds by construction and the report line prints the truth.
      The cost: every byte the memo takes is a byte the arena cannot have (nc_host_total_arena_cap,
      nc_host_expert_budget.hpp:265), so at a fixed 20 GiB cap the memo converts an arena resident into a memo
      slot one for one - and an arena resident is strictly better (4.6). Charged, the memo is a pessimisation.
  (b) Do not charge it; guard it at arm time with a free-RAM check like read_once_effective_budget
      (read_once.hpp:62-70), budget = min(knob, MemAvailable - reserve). This is what Strata's PromptStageMemo
      does (plain new[], prefill.cpp:707-712). On this box it is unsafe: the systemd scope is memory.max =
      22 GiB with swap.max = 0 and it is ALREADY saturating - MEASURED b2_s0_scope.txt shows memory.max
      23,622,320,128, memory.peak equal to memory.max, memory.events max 471,677, and the window's own floor is
      NC_MEMAVAIL_MIN_MIB=16384 (w2_env.sh). 512 MiB of unaccounted pageable RAM comes straight out of that
      2 GiB floor.
So the honest answer under (b) is "512 MiB fits inside the measured headroom (7.3) and returns 0.19 s", and under
(a) "it is a net loss, because it displaces an arena resident that does the same job better". Neither is a
recommendation, and that is the whole reason section 1 is a DROP rather than a "no room" refusal.

4.6 The mechanism the engine already has, which is the memo
STATIC: read_expert_blob's first branch (:2493-2496) is
  if (m.host_resident(e)) { std::memcpy(dst, m.host_w1_p(e), m.eb.total()); return true; }
That is a memo hit: a byte-window keyed by (layer, expert), served by memcpy, filled at load, never evicted within
a request. The host arena IS a read-once window whose admission policy is the hot profile
(--expert-profile, nc_engine.cu:1191-1236) instead of LRU.
The comparison at equal bytes is therefore not close:
| property | 512 MiB more host arena | 512 MiB memo |
|---|---|---|
| blobs covered | 160 | 160 |
| saves per chunk | 0.17 GiB | 0.17 GiB |
| new code | none (raise --host-experts-gb) | ~250 lines, a field, an env, a test |
| resident from chunk 1 | yes | only after the first miss read |
| helps decode | yes (a host-resident expert is the promotion source) | no (disarmed at T==1) |
| interacts with promotion | supplies it | competes with it for the same reuse |
| needs --host-total-gb raised | yes | yes (if charged) |
At equal bytes the arena wins on every row except "the memo tunes itself to the routing". With 83 percent of the
set routed per chunk (2.4) there is nothing for self-tuning to find.

====================================================================
5. FILE:LINE EDITS, IF IT IS BUILT ANYWAY
====================================================================
5.1 Load and budget
| # | file:line | edit |
|---|---|---|
| 1 | engine/src/nemochonk/nc_engine.hpp:51 (opts block) | add double read_memo_mib = 0.0; 0 = off. Env-only is also acceptable and matches the STRATA_NC_* style of nc_stream_stats_env (nc_engine.cu:57-63); pick one, not both |
| 2 | engine/src/nemochonk/nc_engine.cu:407 (struct MoeLayerWeights) | add int moe_layer_index = -1; the memo key needs it (4.2) |
| 3 | engine/src/nemochonk/nc_engine.cu:6533 (load loop, mi is in hand) | set mp->moe_layer_index = mi; and for the MTP MoE at :5984 set cfg_.num_moe_layers |
| 4 | engine/src/nemochonk/nc_engine.cu:6132-6175 (cold stage block) | beside it, size one slab of (read_memo_mib MiB / m.eb.total()) slots; refuse the knob if it holds < 8 blobs; charge via host_budget.charge(...) IF 4.5(a) is chosen, and place the charge BEFORE :6437 or the arena derivation will not see it |
| 5 | engine/src/nemochonk/nc_engine.cu:2424 (Impl members) | add NcReadOnceMemo read_memo; beside stream_stats |
5.2 The hook, the arm and the counters
| # | file:line | edit |
|---|---|---|
| 6 | engine/src/nemochonk/nc_engine.cu:2490 (read_expert_blob) | at the top, after host_resident: if armed and key present, memcpy from the held blob into dst, count a hit, return true. After the successful pread (:2504) admit a copy of dst. Both inside the single reader, so the load-time (:2628), super-chunk (:3935), chunk-major (:3733) and promotion (:4082) sites are all covered with no other change |
| 7 | engine/src/nemochonk/nc_engine.cu:4168 (reset_stats) | arm() with the resolved budget; zero the per-request counters |
| 8 | engine/src/nemochonk/nc_engine.cu:7388 (after the last chunk print) | disarm() |
| 9 | engine/src/nemochonk/nc_engine.cu:6691 (reset_state) | disarm() |
| 10 | engine/src/nemochonk/nc_engine.cu:2436-2462 (print_stream_stats) | append memo_hits, memo_hit_MiB, memo_used_MiB, memo_evicted to the nc-stream line. Without these the change cannot be measured at all |
| 11 | engine/src/nemochonk/nc_engine.cu:146-152 area (nc_main help text) and docs/SETTINGS.md:484 (env table) | document the knob. Note STRATA_NC_STREAM_STATS is itself absent from SETTINGS.md, so add both or neither |
5.3 New host-only files (testable without a GPU, the nc_host_expert_budget.hpp pattern)
| # | path | content |
|---|---|---|
| 12 | engine/include/strata/nemochonk/nc_read_once_memo.hpp | pure C++: slot pool, LRU list, key math, budget resolution, counters. No CUDA, so the offline test links it |
| 13 | engine/tests/nemochonk/test_read_once_memo.cpp | cases: off is a no-op; a hit returns the same bytes; a second layer's same expert index is a different key; eviction order is LRU; a blob larger than the budget is refused and not admitted; counters add up |
| 14 | engine/CMakeLists.txt:1652-1660 (the test_host_expert_budget block) or engine/src/nemochonk/pack/CMakeLists.txt:290 (nemochonk_add_test) | register test 13 the same way |

Exactness: the memo holds the bytes read_expert_blob placed in dst, i.e. the OCP-packed MXFP4 layout or the raw
K-quant layout (:2481-2487), and hands back those exact bytes. Same bytes to the same H2D (:3760, :3962) into the
same kernels means bit-identical output. This is EXACT by construction and needs no operator sign-off, which the
wave plan already says. It is also checkable: a debug-only assert may compare a sampled memo hit against a fresh
pread, which is the test that would catch a key collision.

====================================================================
6. RISKS, ORDERED BY BLAST RADIUS
====================================================================
| # | risk | why it is real here | mitigation |
|---|---|---|---|
| 1 | host RAM exhaustion | scope memory.max 22 GiB with swap.max 0 and memory.events max already 471,677 (b2_s0_scope.txt); measured MemAvailable at the 16k leg is 9.7-10.8 GiB (lw2b_16k_result.txt), so 512 MiB is safe and a 4 GiB memo is not | charge the memo (4.5a) so the ledger never lies, and cap the knob by MemAvailable at arm time (4.5b) as a second gate |
| 2 | it silently shrinks the arena | at a fixed 20 GiB cap a charged memo converts an arena resident into a memo slot 1:1, and the arena is strictly better (4.6) | never ship a charged memo without raising --host-total-gb in the same boot (wave plan 2.8 #3) |
| 3 | it fragments the reuse budget | arena, promotion and memo all cache the same 6,475 blobs; promote=3 already pulls hot pairs into VRAM (:4040-4090) | sequence it: promotion first, memo never, until a measurement shows promotion is saturated |
| 4 | A1 ordering inversion | A1 is the prerequisite the plan names, but A1 makes the memo worth LESS (0.19 -> 0.08 s, section 3), and A1's stager thread invalidates the single-thread contract of 4.1 | if A1 lands first, the memo must take read_once's shared_ptr holder plus a mutex (read_once.hpp:108-130). Budget for that or do not start |
| 5 | O_DIRECT incompatibility | A1 pairs with O_DIRECT (io design 4.1), and an O_DIRECT read must target an aligned buffer, never a pageable memo slab | the design already reads into the stage buffer and copies after, so this is satisfied; it would break if a later version read directly into the memo |
| 6 | it corrupts a W2 diagnostic | today rchar_delta ~ read_bytes proves every byte came off the device (rchar/read 0.87-1.19). Memo hits make rchar < read_bytes and the check would read as a regression | report memo_hits beside both, and keep the interpretation in the journal that owns the gate |
| 7 | key collision | 28 layers share the 0..511 expert index; a key missing the layer returns another layer's weights | the layer field is edit 2, and test 13's second case is exactly this |
| 8 | churn | at 2.5 percent coverage almost every admit evicts another slot; the hit/miss churn costs a memcpy either way | the byte-budget rule refuses a blob bigger than the budget and evicts only to fit (read_once.hpp:141-148), so churn is bounded; it is still pure overhead at this coverage |

The one risk that is not on the list because it is the whole point: at 512 MiB the effect (0.19 s) is smaller than
the boot-to-boot spread this project already recorded (1.27x within-boot spread at chunk 8192, io design 3.1). A
leg could not resolve it.

====================================================================
7. MEASUREMENT PLAN, AND THE ZERO-CODE TEST THAT COMES FIRST
====================================================================
7.1 Step 0, no code, one leg: settle whether ANY budget this box can afford pays
The whole design collapses to one question that existing output already nearly answers: is a chunk's read
dominated by pairs the previous chunk also read? At 16k the answer is 41 percent of pairs (2.3). The test that
turns it into a decision is a fixed-pair run at the size where reuse is largest:
| step | legs | what it shows | gate to continue |
|---|---|---|---|
| 0a | one 120k leg, S=0, chunk 8192, unchanged binary | repeat fraction at 15 chunks: (host_file_streams - 6475) / host_file_streams, from the nc-stream line and the budget line | not a continue gate. It CONFIRMS the ceiling: section 3.1 predicts ~132 hits and 0.45 s per chunk at 512 MiB however long the prompt is. If the leg shows the ceiling is far larger than 6.97 GiB/chunk the model in 3 is wrong and only then is a resizing worth discussing |
| 0b | the same boot with --host-experts-gb raised by 512 MiB and --host-total-gb raised by the same (needs 22 -> 23 GiB, which the 22 GiB scope forbids: see 7.3) | the arena's version of the same 512 MiB, at zero lines of engine code | the real gate. If the arena leg at +512 MiB shows no wall change, no memo at the same bytes can show one either, because the arena is a memo with an admission policy and no miss path (4.6). A2 then closes on one boot |

Step 0b is the design's own kill switch and it is why section 1 is a DROP and not a park: the arena is the memo
with less code, so a memo can only win where the arena cannot reach, and the arena cannot reach only above the
cap this box has.

7.2 If it is built anyway, the regime is the operator's and does not change (rules 45, 46)
One boot per leg through the existing window scripts, port 8010 only, prod 8009 never stopped,
STRATA_NC_STREAM_STATS=1, cached_tokens 0 asserted on every leg, chunk 8192, ctx 262144, promote 3.
| leg | config | report |
|---|---|---|
| A | reference, memo off | chunk_wall_ms, cold_read_ms, read_bytes, rchar_delta, active_MiBps, cold_experts, plus memo_* all zero |
| B | same boot, memo 512 MiB | the same fields; memo_hits and memo_hit_MiB must read 54 hits and 172 MiB of hits per chunk (54 x 3.1875 = 172.1), i.e. 0.17 GiB of reads removed (section 3). Any other figure means the model in 3 is wrong and the sizing argument must be redone before the leg is interpreted |
| C | memo 4 GiB (only if host RAM permits) | 436 hits, 1,390 MiB of hits (436 x 3.1875 = 1,389.8), 1.36 GiB removed, -1.5 s; this is the leg that shows the curve is real |
Predicted B: 0.19 s of 78.3 s = 0.24 percent, 104.8 tok/s from 104.6. That is below this project's recorded
within-boot spread, so B is expected to read as no change and must be reported as no change, not as a gain.
Every leg reports memory: max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib, and the host
budget line, because the memo's entire cost is host memory and the wave plan's rule is that a speed claim is
never reported apart from its memory cost.
A temp-0 sha gate is unavailable (W2 2.7: the baseline does not reproduce). A2 does not need one - it is exact
by construction (5.3) - but no leg may be accepted on a token sha either.

7.3 The memory arithmetic that closes it
| figure | GiB |
|---|---|
| cgroup memory.max for the engine scope | 22.00 (23,622,320,128 B) |
| host total ledger already planned | 20.00 |
| of which the expert arena | 16.15 |
| the memo the plan asks for | 0.50 |
| the memo that would return -2.5 s/chunk | 6.7 |
| the memo that would return -5 s/chunk | 13.4 |
| the memo that would return the full ceiling (115.7 tok/s) | 20.16 |
There is 2.00 GiB of slack between the 20.00 GiB ledger and the 22 GiB scope, and the W2 window already spends it
on headroom rather than on cache: its abort thresholds are NC_MEMAVAIL_MIN_MIB=16384 and NC_ABORT_FLOOR_MIB=2048
(w2_env.sh), and the boot's MemAvailable was 9,749 MiB before the 16k leg and 10,847 MiB after it
(lw2b_16k_result.txt) - i.e. the box runs inside its floor with roughly 6-7 GiB to spare, not 2 GiB. So a 512 MiB
memo does fit today; what does not fit is any row of section 3 that would pay for the code. That distinction is
the honest one and it does not change the verdict: 0.50 GiB buys 0.19 s.

====================================================================
8. WHAT WOULD CHANGE THE VERDICT
====================================================================
| change | effect on A2 |
|---|---|
| host RAM above 32 GiB for this model (or a smaller model with a smaller streamed set) | the 6.7-20 GiB rows become buyable and A2 becomes a 1.03-1.11x item; on a set of 4 GiB a 1 GiB memo already covers 25 percent |
| --host-total-gb raised to 32 with the arena held at 16.15 GiB | a 13.4 GiB memo is affordable and worth 5.01 s/chunk (111.8 tok/s). This is the only configuration in which the mechanism is worth code on this box, and it needs the operator's RAM decision, not an engine change |
| residency raised so the streamed set shrinks (VRAM packing, wave item C4) | the set shrinks, coverage per byte rises, and A2 gets cheaper and better. C4 and A2 are complements, not competitors |
| A1 landing with a fully overlapped read | A2 drops to the 2,098 MiB/s column: 0.08 s at 512 MiB, 2.22 s at 13.4 GiB. Re-running 7.1 0a after A1 measures the same repeat fraction, so the ceiling in bytes is unchanged - only the rate doubles, which halves the value |
| promotion made to reach the whole streamed set | the memo has nothing left to do: promotion is the same cache with a faster destination. Measure promotion's coverage before ever building this |

============================
9. WHAT WAS NOT DONE
============================
No build, no boot, no GPU, no prod contact, no commit, no engine edit. Only this file was written. Every engine
line was read in this tree at HEAD 066c703b8f. The 41 percent repeat fraction is DERIVED from two measured
counters of one leg (host_file_streams and the budget line's streamed count) rather than from a direct
per-pair trace, which is why 7.1 0a exists: it measures the same quantity at the size where it matters and costs
one leg. The sizing curve in section 3 is a model, labelled as such, and its per-row numbers are checks 7.2 B and
C would confirm or refute.
