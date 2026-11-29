# review: gate55 io-prefetch + 55% gate window

target: bench/fault-va/out/gate55-2026-11-29.md (commit cd937de749, 123 lines)
reviewer: oracle (read-only). evidence: records/gate55_{A,B,B2,N,C}, logs/gate55_{base,nohuge,prefetch}.engine.log,
configs/gate55_*.json, diagnostic-2026-11-28 boot-*.{env,console}/<KEY>-identity.txt/samples/*.jsonl.
tags: [M] measured from these artifacts, [D] derived by reading artifacts/source, [S] source or docs, [U] unverified.

## verdicts

| # | report claim | verdict | why |
|---|---|---|---|
| 1 | cold deficit is the READ PATH, not residency (B2 27.6 == A 27.7) | SUPPORTED, reasoning must be restated | the support is cache-INSENSITIVITY over a 7.6 GiB range, not "page cache intact" - B2's cache was the smallest of the three, not intact (report admits this at :122) |
| 2 | io-prefetch is decode-only; per-chunk PP identical (298.2 vs 296.5, 502.5 vs 503.8) | static half SOUND; "identical" unsupported as stated | aggregate equality holds, but the per-chunk series that would show it EXISTS in these logs (report :121 says it does not) and shows a +-10-15% leg spread; C is not separable from A/B2/N |
| 3 | prefetch at 41% room did not help cold TG (26.0 vs 27.7) | NOT SUPPORTED as written | the -6% token rate is draft-acceptance (66.8% vs 75.4%); per decode window C was the CHEAPEST leg (105.10 vs 114.07 ms) - the two metrics disagree and neither separates the knob at n=1 |
| 4 | the 03:05 NOHUGE 32.9 was state, not the knob | partially: knob-not-reproduced SUPPORTED, state attribution NOT | N ran with 3.4 GiB LESS pre-boot cache than A and 1.2 tok/s FASTER, the opposite sign of the run-order hypothesis it invokes (:76-77, :94-96) |

Net: the window is worth keeping for claim 1 and for the four-leg cold-read set it produced. Claims 2-4 need
their headline numbers replaced by the per-chunk and per-window data that is already in the logs.

## 1. claim 1 - residency vs read path

Cold read rate against page cache at leg start [M: records mem.cached_start_mib + engine prompt lines]:

| leg | cached_start MiB | cold read tok/s | cold read ms | cold TG tok/s |
|---|---:|---:|---:|---:|
| B2 | 4,652 boot / 8,358 driver | 300.0 | 479,594 | 27.6 |
| N | 11,434 boot / 8,909 driver | 291.9 | 492,872 | 28.9 |
| A | 24,076 boot / 12,308 driver | 296.5 | 485,233 | 27.7 |
| C | 12,484 boot / 8,710 driver | 298.2 | 482,591 | 26.0 |

Read rate is flat (291.9-300.0, -2.7% spread) across a 3.7 GiB boot-start / 7.6 GiB driver-start cache range, with the
SMALLEST cache first and the LARGEST third. That is the evidence for "not residency", and it is stronger than the
B2-vs-A pair the report argues from. Two further supports the report misses:
- the tuple runs --conversation-cache-evict-page-cache (configs/gate55_base.json args) [M], i.e. the engine itself
  destroys expert page-cache residency on park/restore; a residency-driven PP would then be self-inflicted and visible
  as a per-chunk cliff, not a flat 296 tok/s.
- B2's read was 0 reused after a restart (engine :398) [M], so nothing in the restore path carried over.
What is still missing: no leg instrumented MemAvailable/pgmajfault per chunk (samplers are GPU-only [M: samples/*.jsonl]),
so "residency never mattered" is inference from insensitivity, not a direct measurement. Say that in one line.

## 2. claim 2 - decode-only, PP identical

static half: sound. The prompt path goes copy_blob/copy_blobs -> read_direct (O_DIRECT, pdirect_) and io_pf_ gates only
io_blob/blob_stable/blob_parts [S: src/core/expert_source.cpp:3480-3580, :4770-4830]. Gate semantics as the report
states [S: :1211-1214, src/program/generate.cpp:8461]. One latent coupling the report should record: with io_pf_ on,
FileExpertSource::warms() turns true (expert_source.hpp:1070), which is the precondition for the prefill page-warmer
(prefill.cpp:1994) - it stays off only because STRATA_PREFILL_WARM is unset in all four configs [M]. A future arm that
combines IO_PREFETCH with PREFILL_WARM would silently exercise a prefill path, contradicting claim 2's own premise.

empirical half: the per-chunk series exists and the report does not use it. Each cold request prints 9 chunks
(8 x 16,384 + 12,816 tokens); per-chunk wall from the "GPU timeline ... wall" line [M, logs/*.engine.log]:

| leg | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 504.1 | 409.1 | 388.1 | 381.4 | 367.8 | 319.5 | 338.8 | 322.7 | 522.3 |
| B2 | 510.3 | 399.1 | 392.5 | 380.3 | 358.0 | 326.3 | 329.6 | 333.9 | 526.6 |
| N | 502.7 | 373.5 | 388.7 | 361.4 | 352.8 | 340.0 | 328.1 | 334.7 | 515.6 |
| C | 494.9 | 399.6 | 374.8 | 323.7 | 358.9 | 359.1 | 326.9 | 342.6 | 523.0 |

(tok/s, 16,384/wall_ms; c9 is 12,816 tokens. Chunk sums 377.2/377.1/382.3/382.2 s.)

Reading: the shape is leg-independent - ~500 tok/s, decay to 320-340 by c6-c8, then c9 back to ~520. Column spread
between legs (+-5% typical, up to -15% at c4 for C vs A and -21% at c2 for N vs A) exceeds any A-vs-C pattern, so
"PP identical" is right in substance and now has evidence - but the evidence contradicts report :121 ("the engine
prints no per-chunk PP series") and the stated basis (whole-read mean alone) was called inadmissible in
review-pp-attrition-2026-11-29. Replace the basis, keep the verdict, drop the disclaimer.

## 3. claim 3 - prefetch did not help cold TG

decode windows [M: logs decode timing lines, cold request]:

| leg | windows | ms/window | tok/window | accepted of drafts | acceptance | TG tok/s | TG at A's tok/win |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 81 | 114.07 | 3.16 | 175/232 | 75.4% | 27.7 | 27.7 |
| B2 | 83 | 112.23 | 3.10 | 174/240 | 72.5% | 27.6 | 28.2 |
| N | 83 | 106.74 | 3.08 | 173/227 | 76.2% | 28.9 | 29.6 |
| C | 94 | 105.10 | 2.73 | 163/244 | 66.8% | 26.0 | 30.1 |

tok/window = 1 + accepted/windows, so the cold TG rate is (1 + acceptance x windows) / window cost; the report compares
the product of two independently noisy factors and reports it as a knob effect. C had the lowest token rate because its
drafts were accepted 8.6 points less often, and the cheapest window of the four (verify 84.11 vs A's 91.66; per-layer
host 33.80 vs 38.62; jobs 29.37 vs 34.35; CPU experts 0.77 vs 0.91 entries/window; swaps 9.8 vs 10.2) [M]. But N, which
had prefetch OFF, is second-cheapest (106.74), so window cost does not sort by the knob either - it is leg noise of the
same +-8% size. Correct claim 3 to: "no cold-TG effect is attributable at n=1; the window cost ranking (C 105.1, N 106.7,
B2 112.2, A 114.1) does not follow the knob, and the token ranking is acceptance-driven." At temperature 1.0 (serve log
"sampling defaults ...": temperature=1.0, top_p=0.95 [M]) acceptance is stochastic for a fixed prompt, so this cannot be
tightened without either temp 0 / fixed seed or n>=3 with acceptance reported beside every TG cell.

## 4. claim 4 - the 03:05 NOHUGE 32.9

Supported part: N cold 28.9 does not reproduce 32.9, so the memknob NOHUGE row is not a promotion candidate [M].
Unsupported part: the report attributes 32.9 to "state" citing run-order (rho -0.85, more cache -> faster) and then
reports N at 11,434 MiB pre-boot vs A 24,076 MiB - N had 12.6 GiB LESS cache and ran 1.2 tok/s FASTER. Under the cited
hypothesis N should have been the slow leg. So the window supports "32.9 was not the knob" and simultaneously
undercuts "32.9 was cache/run-order"; what remains is an unexplained outlier with no candidate mechanism. Also :93-94
mislabels driver-start values (8,909 / 17,180) as boot-start, and :119-120 calls the driver's cached_start "the engine's
own start state" - it is the leg-start sample, after load.

## 5. bookkeeping errors to fix before this report is cited

1. :121 "the engine prints no per-chunk PP series" - false; the logs carry 38/20/20 "chunk N tokens" lines
   (two per chunk), i.e. 9 chunks per cold request plus the 278-token continuation chunk [M].
2. :53 "WARM = the same boot's cached continuation" - the WARM column is the repeat of the cold prompt (143,888 reused
   + 5 read); the continuation is a different request (143,888 reused + 279 read, 7.4-8.0 s) that the records never
   capture as a request. Rename the column; the numbers stay.
3. §2 "request: cold 0-reused read + 512 gen, then the warm cached continuation" - each boot served 3-4 prompt lines,
   the record captures 2. The recorded second request's walls (16.001/15.799/14.83/28.244/29.1 s) span two engine
   requests (e.g. N: 506 ms + 8,558 ms then 8,018 ms + 5,270 ms), so those walls are not usable as request times. The
   report already avoids them - say why.
4. §2 boot identity omits that A/B2's boot needed 14 attempts: 13 starts at 03:12:08-03:17:04 died with
   FileNotFoundError opening the engine log path (relative path, serve host cwd), the 14th succeeded 03:18:58
   [M: boot-gate55_base.console, logs/prod-...-0312*.log]. No GPU work in the failures, so A is not invalidated, but
   the report should record it and diag_boot.sh should create the engine-log directory with the same base it passes.
5. :119-120 attributes A's 24,076 MiB pre-boot cache to "the prior memknob window's session caches" only. The C and B2
   legs of the prior window plus the ramplus2 arm ran in the same hours; the attribution is a guess. Keep it as [U].
6. §4 column header "cached start->end MiB" is driver-sampled, not boot-sampled; B2's 4,652 boot-start appears only in
   prose. One header fix.
7. §7 "C2 not run": the config configs/gate55_prefetch_nogate.json and an empty cache/gate55_prefetch_nogate/ (created
   04:14:53, no boot/SAMPLER/record anywhere) exist [M]. Label both "prepared, never booted", or delete them, so a
   later reader does not count 5 legs.
8. Decode stats unit: ":114.07 ms/T" - T is the draft depth; the figure is ms/window [M].
9. :64 "all 2.7-3.2 tok/window" - correct (2.73-3.16) but pair it with acceptance, per section 3.

## 6. checks that pass

| check | result |
|---|---|
| fault lines (Memory access fault, hipError, XNACK, abort) in all three engine logs | 0 [M] |
| prompt sha 6559450342... and engine sha 87d26778... on all five legs | identical [M] |
| knob isolation | base/nohuge/prefetch differ only by STRATA_POOL_NOHUGEPAGE / STRATA_IO_PREFETCH (+ log and cache dir) [M: config diff] |
| invalid-B handling | correct: B (143,888 reused + 5 read, 25.2 s) rejected, B2 substituted, no B number used [M] |
| helper fill per leg | 4,600 slots cap, filled 3,934 / 7.32 GiB, 67 MiB free, every boot [M] |
| max_rss / VRAM / swap | 37,039-37,172 MiB, 16,349-16,353 + 16,240-16,243, nvidia0 7,775, swap 2,601 all legs [M] |
| §7 not-run table | honest and complete for the two arms that matter [M] |
| knob proof block | still ': ABSENT' in every <KEY>-identity.txt - knobs evidenced only by config sha 37de751c/6ebcd169/603b9556 [M]; same harness defect as the memknob window |

## 7. what carries the PP question now

gate55 closes the residency branch and leaves the read path as the carrier. Inside the read path the logs put the cost
somewhere narrower than "the read path":

| observation | value | status |
|---|---|---|
| experts_host share of each chunk wall | 94.4% (c1 A) to 99.99% (c3 A); never below 93% | [M] |
| shape | ~500 tok/s c1 -> 320-340 c6-c8 -> ~520 c9, identical on all four legs | [M] |
| prompt read mechanism | copy_blobs -> read_direct, O_DIRECT, 32 MiB merge | [S] |
| prefill stager depth 64, stager threads, request size | not varied in this window, no counter printed per chunk | [U] |

So the next arm should vary the staging path itself (read_direct request size / stager depth), not page-cache state and
not the decode-side prefetch knob, and should read the per-chunk series that already exists as its primary metric. The
c9 snap-back (12,816-token chunk at ~520 tok/s after c8 at ~322) is the one unpriced anomaly: either the smaller chunk
amortizes a fixed per-chunk cost better, or the last chunk stops paying something the others pay. It is cheap to settle
from these logs before building anything else.

## 8. one-line summary for the report

claim 1 keep (restate the reason); claim 2 keep the static half, replace the "identical" basis with the per-chunk table
and delete :121; claim 3 rewrite to "not attributable, acceptance-confounded, window cost did not follow the knob";
claim 4 narrow to "32.9 not reproduced, mechanism unknown".
