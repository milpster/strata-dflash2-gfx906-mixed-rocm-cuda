PP ATTRITION RESLICE - why tonight's cold 143,893-token reads run 239-312 tok/s while 11-18 hit 445-516 and 10-18 hit 573-611
Date 2026-11-29. Reviewer oracle. Records, logs and source only: no boots, no GPU work, no :8009 traffic.
Every number cites file:line or a record path. Tags: [M] measured, [D] derived, [S] source, [U] unmeasured.

0. THE INSTRUMENT THAT WAS ASKED FOR DOES NOT EXIST IN THESE LEGS
A per-chunk STRATA_PREFILL_TIMING table is printed only with that env var set (src/prefill/prefill.cpp:6950-6956).
  tonight  0 matches in the four logs under bench/fault-va/out/memknob-2026-11-29/logs/                     [M]
  era dec  0 matches in the 24 logs under bench/ab-v0210/rpcprof/out/port-ab-20261123/logs/*dec*            [M]
  11-28   10 legs have it and they are the only per-chunk instrument in the tree:
          combined-2026-11-28/{W6ctl,W6fold,P4aC}, diagnostic-2026-11-28/{foldoff,foldon},
          gates-bundle/{w1,w6c,w6c2}, residual-separating-2026-11-28/fold. All read the SAME corpus
          (dec144k, 143,893 tokens = 8x16384 + 12,816).                                                    [M]
So: 11-28 gives the exact shape, and the server's 10 s narration (serve/server.py:6369, every=10, +-10 s) confirms
that the same shape exists in the legs that have no table.

1. SHAPE - A CEILING OF 33-48 s PER 16,384 TOKENS AND A DECAY TO 69-83 s PER 16,384 (all [M], chunk-table legs)
Per-chunk tok/s, c1..c9 (c9 is 12,816 tokens), same corpus, same routing:
  arm          c1     c2     c3     c4     c5     c6     c7     c8     c9   whole read
  W-FOLD r1  494.6  400.3  347.6  338.1  324.6  313.7  310.9  303.3  238.6     311.1
  FOLD-OFF   424.9  377.8  330.3  314.4  308.1  291.5  290.8  284.7  221.4     289.6
  W6ctl      340.0  312.1  266.0  285.5  275.0  264.6  260.2  247.7  197.7     252.0
  W-FOLD chunk wall ms: 33124 40931 47131 48466 50476 52220 52704 54025 53707 (c9 = 12,816 tokens: 53.7 s,
  i.e. 68.6 s per 16,384; FOLD-OFF c9 57.9 s = 74.0 s per 16,384; W6ctl c9 64.8 s = 82.8 s per 16,384)
    residual-separating-2026-11-28/logs/engine-fold-20261128.log:83-143 (two pipeline threads print per chunk;
    the larger wall is the chunk), whole read :165 "prompt 143893 tokens = 0 reused + 143893 read in 462531 ms (311.1)"
    diagnostic-2026-11-28/logs/engine-foldoff-20261128.log:81-141 (walls 38564 .. 57898)
    combined-2026-11-28/W6ctl/engine-W6ctl.log (walls 48184 .. 64816)
Routing is deterministic and arm-INDEPENDENT: MMQ groups gate/up per chunk are 671, 552, 582, 591, 604, 612, 622,
619, 611 (second pass 411, 360, 362, 370 ...) and sum(maxr) 2,816,569 -> 2,533,983 -> 2,478,863 -> 2,447,313 in all
three arms. So the decay is not routing entropy and not the corpus.                                          [M]
experts_host is 95-100 % of every chunk wall, chunk 1 included (FOLD-OFF :81 "23352 | experts_host 22235",
:90 "43363 | 43362", :137 "57898 | 57896"). PP time here IS the host expert-read time; there is no compute term to
negotiate in this range.                                                                                      [M]
Arithmetic:
  decay inside one leg, one corpus  494.6 / 238.6 = 2.07x                                                      [D]
  whole-read gap tonight -> October 611.2 / 311.6 = 1.96x                                                      [D]
  today's best chunk 1 vs October   611.2 / 494.6 = 1.24x                                                      [D]
The ~2x is one leg's worth of decay. The ceiling is not the problem: 33.1 s per 16,384 tokens at chunk 1 today is
FASTER than the 36.2-36.8 s per 16,384 that 11-18 sustained for whole reads (section 2). The problem is that the
ceiling does not hold.

2. THE RESIDENCY LADDER (the one variable that orders the three eras)
  regime                                  expert service                     rate            per 16,384 tokens
  10-18, engine 0.1.45, pack iq3xxs-15    expert arena, host-registered   573-611 tok/s    26.8-28.6 s   [M]
      bench/logs/2026-10-18-env-ab/engine-base.log:69 (218307 tok, 371105 ms, 588.3) and engine-f16.log:71
      (218307 tok, 357171 ms, 611.2); --prefill 8192; "expert arena: cudaHostRegister PORTABLE ok"
      and "expert arena read through the file cache" in the same log - a registered arena, and no
      "experts via mmap" line anywhere in it.
  11-15/16/18 champions + recurrence      file tier on the GGUF IN PLACE    448.7-466.2      35.1-37.7 s   [M]
      "experts via mmap (not enough RAM for the expert arena ... the GGUF shards in place, no experts.bin)"
      bench/ab-v0210/rpcprof/out/tg-recurrence-20261118-222722-2700212/engine-start.log boot block;
      79989 tok at 444.8 :4580, 444.9 :4762, 445.9 :5386, 445.4 :5577, 447.1 :6152, 434.0 :7370, 446.2 :9974,
      463.3 :10148; 233551 tok at 452.1 :2802 (36.2 s per 16,384).
      79986 tok at 448.7 / 465.0-466.2 across
      bench/ab-v0210/rpcprof/out/champions-20261118/logs/{nov15,nov16,current}.engine.log (0 reused, all three).
  11-18 same tier, FIRST reads of new text   file tier on the GGUF IN PLACE 336-376 tok/s                 [M]
      bench/ab-v0210/rpcprof/out/game-exit-debug-20261118-163135-1526550/pre-request-engine-tail.log:
      77070 tok at 336.5, 85961 at 338.7, 89526 at 376.1 (none of these was a repeat).
  11-23..11-29 (era band + tonight)        file tier on experts.bin          222.8-322.4       51-74 s      [M]
      21 era dec legs: W2-A-dec-r1 322.4 (W2-A-dec-r1.engine.log:112) down to W7-B-dec-r1 222.8
      (W7-B-dec-r1.engine.log:113); tonight FASTERA-r1 311.6 (FASTERA-r1.engine.log:200), r2 254.7, sw1 238.8.
  Reading: the ladder is monotone in how much of the expert set is in RAM when the read starts (arena > warm
  page cache > cold page cache). Nothing else in the record orders these groups. The 448-466 band is 0-reused
  (new text for the conversation cache) but always a repeat of a text whose expert set is already resident;
  336-376 is the same file tier on first contact with new text. Tonight's 311.6 is first contact, a longer prompt
  and the bigger pack.                                                                                       [D]
  (Counter-note: the 233551 read at 452.1 is a different text from the nine 79,989 ones, so its 452.1 is residency
  inherited from the same expert set, not from the same text. It is the cleanest observation of the point and also
  the one that needs the measurement in section 7 to be confirmed.)                                         [D][U]
Also: chunk 1 of a cold read lands at 340-495 tok/s, i.e. inside the warm band, and the read decays out of it. That
is the whole difference between a 311.6 whole read and a 445 one.

3. THE MATCHED PAIR - NOTHING SET BY TONIGHT'S KNOBS MOVED THE LEVEL [M]
  era     W2-B-dec-r2: 143893 tokens = 0 reused + 143893 read in 460468 ms (312.5 tok/s)
          bench/ab-v0210/rpcprof/out/port-ab-20261123/logs/W2-B-dec-r2.engine.log:115
  tonight FASTERA-r1:  143893 tokens = 0 reused + 143893 read in 461843 ms (311.6 tok/s)
          bench/fault-va/out/memknob-2026-11-29/logs/FASTERA-r1.engine.log:200
  same args (configs/fast_era_tuple_W2_B_dec_r2_harness_paths_only.json: paths only), same tier line at :32 in both,
  same 4,291 slots at :41 in both, page-cache room 43 % vs 33 %. 0.9 tok/s apart.
  Every recorded dec144k read is inside 222.8-322.4 and tonight's best equals the era's second best, so the level is
  set by what both windows share, not by a knob tonight turned.

4. WHAT IS EQUAL ACROSS ALL THREE ERAS, AND WHAT IS NOT (config, [S]+[M] from the boot lines)
Equal - so none of these can explain a gap:
  --prefill 16384 in 11-18, era and tonight, and "--prefill N ... always win[s]" over the prompt-size planner
    (docs/DETAILS.md:304-309)
    -> the chunk size is the same everywhere and there is no chunk-planning drift to blame;
  the stager is the SSD profile everywhere: "prefill: STRATA_SWAPIN_DEPTH=64: ... up to 64 experts per batch
    (ring 128, ~162 MiB of staging in flight per run)" in FASTERA-r1, W2-B-dec-r2, engine-fold-20261128 AND
    tg-recurrence-20261118 engine-start; src/prefill/prefill.cpp:1972 (32 threads, SSD profile) and :1975-1992 (depth).
    Queue depth is not an unexploited lever and it does not separate the eras;
  STRATA_IO_PREFETCH stays OFF everywhere (page-cache room 33-44 % against the 55 % gate,
    src/program/generate.cpp:8437-8459, log line :32 in every dec leg). Its documented effect is a decode read-ahead;
    nothing in these logs shows it touching prefill, so it is not this question's lever either;
  the 32 GiB RAM pool serves NOTHING during prefill: "pool_bytes=34359738368 ... preads_per_blob=1
    resident_pairs=0 hits=0 misses=0" (FASTERA-r1.engine.log:28, W2-B-dec-r2.engine.log:28); foresight swap is
    clamped to zero slots against the free-VRAM line (FASTERA-r1.engine.log:78-80, :169).
Not equal - and these are the only structural differences between the 445-467 era and the 222-322 era:
  expert source: 11-15/16/18 read the GGUF shards in place ("no experts.bin"); every leg from 11-23 on reads
    /mnt/srcds/ai/iq3xxs-ud/experts.bin, mtime 2026-11-20 11:19:45, 50,294,988,800 B, 1,079 tensors
    (/mnt/srcds/ai/iq3xxs-ud/index.txt:2 "tensors 1079"), largest expert blob 2.66 MB (FASTERA-r1.engine.log:11).
    experts.bin did not exist when the 445-467 and 573-611 numbers were taken.
  engine: 0.1.45 = 10-18 (their logs' "session is up (engine 0.1.45)"); 0.1.57 = the 11-15/16/18 windows AND
    tonight's champion_base arm (87d26778, BASE.engine.log); 0.1.64 = the era band and FASTERA (15d330ea,
    W2-B-dec-r2.engine.log and FASTERA-r1.engine.log). 0.1.57 sits on BOTH sides of the 445/311 split - it read
    445-467 in 11-18 on the GGUF in place and 267.9 tonight on experts.bin - so the version is not the term.

5. THE STATE VARIABLES, AND WHY THE CACHE LINE MUST NOT BE USED AS A PROXY [M]
  run order (elapsed time in a window)  Spearman rho -0.85 (era n=21), -0.80 (tonight n=4)  <- best separator
  cached_start_mib -0.56, cached_end_mib -0.62, min_avail_mib -0.55, swap +0.54, delta_cache +0.15
  "page cache has room for N %" does not order legs (43-44 % are the slowest, 32-33 % fastest and medium), and the
  same 41-44 % band contains 11-18's 445-452 reads. It is a boot-time prediction of free RAM, not a residency
  measurement. Do not use it.
  More free RAM and more cache go WITH slower legs - the inverse of "RAM pressure slows the read", and what a shared,
  order-driven state looks like.
  ab9_driver.MemSampler (bench/ab_v0210/rpcprof/ab9_driver.py:213-260) keeps min/max only: no series, no pgmajfault,
  no diskstats, no cgroup io.stat. Cache state cannot be aligned to a chunk after the fact, which is why section 1
  had to be established from 11-28 instead of from these legs.

6. LEADING CANDIDATE FOR THE ~2x (D, medium confidence)
The read is page-cache-fed and the cache cannot hold the working set, so every cold read starts in the warm band and
decays as the read's own pages displace what it will need again: 50.29 GB pack, 2.05 MB av. blob, a 64 GB box, a
94 %-full /dev/nvme0n1p2 (57 G free of 938 G), a 32 GiB RAM pool mapped, dense weights and PLE resident, and
conversation-cache parks that hand their own cached pages back ("conversation cache: file page-cache release ON":
1 hit in W2-B-dec-r2, 6 in FASTERA-r1, 101 in the 11-18 recurrence log, absent in 0.1.45's 10-18 logs).
Under that budget the read could walk into reclaim as it proceeds, which is the measured shape: ceiling at
chunk 1, half of it by chunk 8-9, ~95-100 % of the wall in the host read.
Byte budget, so the claim is falsifiable (D): 671 gate/up + 671 down MMQ groups per chunk; one blob is one
(layer, expert) holding the three roles (role_ptr_ / role_bytes_, src/core/expert_source.cpp:3150-3160), 2.05 MB
average -> ~1.37 GB per chunk, ~12.4 GB over 9 chunks if chunks barely overlap, against 33 % of 50.29 GB = 16.6 GB
of page-cache room. The working set may therefore JUST fit, which is exactly why the decay must not be assumed to
be pure capacity: the series in section 7 has to show per-chunk page-cache hits and pgmajfault, not a byte count.
If it fits and the decay is still there, the mechanism is inside the read path (ring reuse, fault burst behaviour,
stager threads), and limb C of the A/B is the one that moves it.
Why the earlier eras did not show it: 10-18 held the whole expert set in a RAM arena; 11-18's 445-467 numbers are
repeats of one text whose expert set was already resident, so nothing had to be reclaimed mid-read. Both are the
same mechanism seen from its good side.
Counter-evidence, stated plainly:
  (i) 11-18's 452.1 is a 14+ chunk read that shows no decay, and it came after nine repeats of a neighbouring text -
      so that window cannot separate "resident" from "does not decay";
  (ii) tonight's four legs are repeats too yet got slower in run order (311.6, 254.7, 267.9, 238.8); each was a fresh
      boot, so what each inherited is unknown, and a simple warmth story does not predict that ordering;
  (iii) nothing in the records measures experts.bin residency, reclaim or writeback at any instant, so the decay's
      mechanism is inference from shape + budget, not a measurement.

7. WHAT THE NEXT WINDOW MUST ARM, AND THE A/B (one boot, three legs; the operator owns the window)
Instrumentation on every leg:
  STRATA_PREFILL_TIMING=1  (per-chunk walls and experts_host split; 0 of tonight's and the era's logs have it)
  1 Hz series rather than min/max: MemAvailable / Cached / SwapCached / Dirty / Writeback / Active(file);
    /proc/vmstat pgmajfault and pgpgin deltas; /proc/diskstats for nvme0n1p2 (read sectors, await, util);
    /proc/<pid>/io; cgroup io.stat; mincore()/smaps_rollup on the experts.bin mapping at each chunk boundary
  keep tonight's aggregates (max_rss, min_avail, max_swap, per-card max_vram) so tonight stays comparable
Legs, same corpus and harness, no prod changes:
  A  cold replay of the dec144k read          admissible only if it lands on 311.6 +-5 and reproduces the decay
  B  A again, same boot, immediately after    the decisive leg: same text, same expert set, cache already grown
  C  A with STRATA_SWAPIN_DEPTH=128 STRATA_STAGER_BATCH=128 (knob already in the tree, prefill.cpp:1975-1992)
Decision rule:
  B flat at 445-495 over all 9 chunks -> the gap is residency/reclaim; the fix is to keep the prefill working set
                                         resident (pin, shrink, or reuse it across reads), not a read-path change
  B keeps the 250-310 decay           -> residency is not the term either; the loss is inside the read path and C
                                         plus the per-chunk series says where
  B better but still decaying         -> both terms, and B/C size them separately for the operator
  C >= 1.25x over A at the same shape -> revisit the depth default (prefill.cpp:1978 already records a flat
                                         ~1.0 GiB/s behind the old 8-deep default on a 2.5-4 GiB/s drive)
Not admissible afterwards: whole-read tok/s on its own (it is the mean of a decaying curve, section 1); the boot-time
"page cache has room for N %" line (a prediction, does not order, section 5); and any claim that tonight's
swappiness or RAM knobs caused an era-vs-tonight PP difference (0.9 tok/s apart, section 3).
