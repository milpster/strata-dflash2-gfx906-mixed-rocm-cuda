RULING contamination criterion - 2026-12-08 (oracle, adjudicating readiness check 4b vs the fire-path audit)
Read-only. No boot, no :8009, no GPU, no driver leg. Evidence: committed blobs + banked records + /proc.
Probes: none run beyond /proc reads and one read-only DRY_RUN recorded earlier (23:07:41). Nothing committed.

CONFLICT: readiness audit 4b approved "swap in use > 0 abort"; the fire-path audit said a swap>0 rule refuses
the state the round's own baseline was measured in. BOTH read the data correctly; both inferred wrongly.

THE DECIDING TABLE (banked records, all prefill pp80k, same protocol family)
| leg (record) | wall_s | min_avail MiB | max_swap MiB | rate / note |
| A1 clean bench/fault-va/out/gpu-stage-profile-20261208/a1-clean/records/cmp-champ-p1-pp80k.json | 163.4 | 14453 | 2460 | 74.60 ms/win - BEST of day (journal 15:1x) |
| pristine prev out/pristine-20261208/records/cmp-prev-p1-pp80k.json | 161.9 | 14518 | 2098 | 36.8 tok/s |
| pristine champ .../cmp-champ-p1-pp80k.json | 162.2 | 14274 | 2096 | 38.3 tok/s |
| hunt A out/boxspeed-.../ctrl-bootA/records/cmp-champ-p1-pp80k.json | 171.5 | 10100 | 2036 | 81.64 ms/win |
| hunt B .../clean-bootB/records/cmp-champ-p1-pp80k.json | 165.7 | 10228 | 2012 | 83.04 ms/win |
| six-arm CLEAN reference (journal 3505-3511 + records) | 156-170 | 12764-13322 | 0 | the frozen 2*lent expectation, 3a34f959 |
| lent2/lent1 19:03 VOID (records/) | 425/418 | 10587/10799 | 3027 | 4 foreign serve lines, 2.5x walls |

1. IS "swap in use" A LEGITIMATE GATE VARIABLE - NO. RULING: RECORD ONLY, DO NOT GATE.
- No banked pair shows swap presence alone moving the rate. The four fastest legs of the day carried
  2,096-2,460 MiB (161.9-163.4 s, 74.60 ms/win); the frozen CLEAN reference carried 0 and ran 156-170 s -
  i.e. the swap-bearing legs were not slower, they were the fastest. The only 2.5x-slow legs carried 3,027
  MiB, but their slowdown has a proven independent cause (4 foreign serve lines inside the leg byte ranges,
  journal:3634) - swap is not needed to explain them.
- The variable that does separate degraded from clean: min_avail. Degraded legs cluster at 10,100-10,799;
  clean reference at 12,764-13,322; best cells at 14,274-14,518. So avail captures the pressure that matters;
  swap occupancy does not track it (2,460 MiB at the best rate).
- Mechanically the two are not the same measurement. max_swap_used_mib is OCCUPANCY
  (SwapTotal-SwapFree, ab9_driver.py:276-277) - a HISTORY marker: pages were evicted at some point and never
  faulted back. MemAvailable is CURRENT headroom. Occupy 1.4 GiB of idle desktop pages in swap and nothing
  is being read from that swap file. Live proof that this is idle app residue, not load: /proc VmSwap today
  = hindsight-api 191 MiB, bun 138, gjs 127, python3 124, bun 82, gnome-shell 58, corectrl 56, mutter 41...
  the top 12 are ~1.06 GiB of 1.45 GiB, and NONE of it is prod or the engine. Stopping prod will not clear it.
- The third option (threshold above the observed clean maximum) is vacuous: clean max 0, fast-leg max 2,460,
  void max 3,027. Any number in that span separates nothing that matters, and 3,200 would ADMIT the void.
  There is no evidence-backed swap threshold to pick. Therefore: no swap gate at all.

2. START vs LEG-TIME - DIFFERENT NUMBERS, AND THEY MUST BE APPLIED AT DIFFERENT MOMENTS
| threshold | value | where | derivation |
| START (hard) | MemAvailable >= 13,312 MiB | engine DOWN: once before the round, and again before each arm after the previous stop | the two documented bad round starts read 11,000 MiB (19:03 preflight, log:8-9) and 8,200 MiB (17:3x window open, journal:3500); the two measured pass readings read 17,057 MiB (today 23:07, prod up) and 20,291 MiB (22:54 gate probe). 13,312 excludes both bad starts by >=2.3 GiB and sits 3.7 GiB under the lowest measured pass. |
| LEG FLOOR (flag) | min_avail_mib >= 11,264 MiB | engine RESIDENT, evaluated from the leg record after the fact | worst clean leg 12,764 (margin 1,500); best degraded banked leg 10,799 (margin 465); hunt legs 10,100/10,228 (margin 1,036/1,164). Every banked leg is on the correct side. |
- THE TRAP that must not be implemented: 13,312 applied at leg time refuses 5 of the 6 clean reference arms
  (spec4 12,829, spec8 13,137, tile32 12,764, tile64 12,818, lent2 12,767; only lent1 13,322 passes). Readiness
  4b already said the gate is admissible ONLY because it runs before boot - that is correct and it means the
  13,312 test is a START test by construction, never a leg test.
- A leg between the two thresholds (leg-time 11,264-13,312) is the NORMAL clean band: admitted, unflagged,
  banked. A leg that dips under 11,264 is banked WITH a flag (hard mode: refused). A round whose engine-down
  start reads under 13,312 is refused before any prod action - that is the honest refusal.
- ORDER MATTERS: a "before each leg" re-check placed inside the runner's leg step runs with the engine up
  (~37.6 GiB resident) and must use 11,264; the same check placed in the driver before "prep" runs after the
  previous "stop" (engine down) and must use 13,312.

3. DOES LOOSENING DESTROY COMPARABILITY - NO for the pair, YES for the reported absolute line
- Both arms are re-booted per leg (prep wipes the conversation cache, boot is fresh), so model pages are read
  cold four times, evenly. Inert swap residue cannot favour one arm.
- The mechanism that CAN distort the pair is drift confounded with order, not swap. In the armed order
  k2,k1,k2,k1 with a per-leg drift d, the k2 mean carries d and the k1 mean carries 2d - a linear drift
  biases the treatment by +d. k2,k1,k1,k2 cancels it. Two ways out that do not touch the operator's regime:
  (i) report the two leg-pair deltas separately (leg1-vs-leg2 and leg3-vs-leg4) - drift then shows as the two
  deltas disagreeing, which is self-diagnosing; (ii) reorder to k2,k1,k1,k2 - an operator decision, because
  the driver header (:3) fixes the order and rule 45 says the operator owns the regime.
- Swap ACTIVITY inside a single leg is the one remaining distorting mechanism, and it hits whichever arm it
  hits. It is invisible in the current field: max_swap_used_mib is an occupancy high-water, so a leg that
  starts at 2,460 and ends at 2,460 reads 2,460 whether it swapped 0 bytes or 2 GiB. A flag on this field
  cannot answer the question it is meant to answer.

4. BLOCKING TODAY - NO LONGER BLOCKED
- Measured 23:07:41 and re-read at 23:1x: MemAvailable 17,057 MiB (>= 13,312 PASS), swap in use 1,449 MiB
  (flag only under this ruling). The round is admitted. Note the driver's gate will read even higher because
  the round is prod-down; 17.0 GiB already passes with prod up.
- What the old rule did: it refused on 1,449 MiB of desktop swap (probe 22:54: 1,450 MiB; 23:05: 472 MiB;
  23:07: 1,449 MiB - it moves on its own while nothing is measured). A gate whose variable wanders 472->1,449
  MiB with no measurement running is a coin flip, not an admission test.

5. RESIDUAL SURFACE AFTER THIS RULE
- Foreign HTTP during a leg: covered. The gate's arithmetic is even corroborated by the incident - the 19:03
  lent2 boot log carries 6 "[strata] done: " lines = 2 own (warm+measured) + 4 foreign, exactly the 4 lines
  journal:3634 counts inside the leg ranges. done>expected -> INVALID.
- What remains, and it is only one class: a local process that consumes RAM or GPU without HTTP, mid-leg.
  Detectable as an EFFECT, not attributable as an IDENTITY: min_avail (1 s sampler, ab9_driver.py:307
  stop_evt.wait(1.0)), max_rss via VmHWM/clear_refs, per-card max_vram_mib + nvidia-smi. So: memory/VRAM
  pressure, yes, to 1 s resolution; a spike shorter than 1 s, no; a job using already-allocated VRAM, no
  (only as a slower wall_s); who did it, never - the records carry no process list, no swap-in/out counters.
- Cheap record-only improvement (not a gate): store swap at leg START and the pswpin/pswpout delta, plus the
  steam/load snapshot the preflight already takes. That turns "was this leg swapping" from unanswerable into
  a number, and it is the only way the swap question can ever be settled from the record.

6. THE FIXER SHAPE (ses_da87efa98ffe) - RIGHT CARRIER, FIVE CORRECTIONS
| item | ruling |
| record + flag instead of abort | RIGHT. Keep. |
| both thresholds as named constants citing their banked origin | RIGHT, with the numbers in 2 above; cite record paths, not journal prose. |
| ONE switch, hard invalidation, default flag-only | RIGHT DIRECTION, WRONG SCOPE. The switch must cover the MemAvailable leg floor ONLY. Swap gets no hard path at all: no banked pair shows occupancy affects rate, and a switchable swap abort will eventually refuse a clean round (1.45 GiB of desktop residue is the normal state). |
| swap constant | MIS-SPECIFIED. A flag on max_swap_used_mib (= occupancy high-water) fires forever on this box and distinguishes nothing. Use the DELTA (swap at leg end minus swap at leg start) and store both. |
| R1 re-check before each leg | RIGHT INTENT, WRONG PLACE AS DESCRIBED. It must read the START threshold at the engine-down moment (driver, before "prep", after the previous "stop"). In the runner's leg step (engine resident) 13,312 refuses 5 of 6 clean reference arms. |
| R3 DRY_RUN non-zero | CORRECT, and overdue: at HEAD driver:92-93 sets local_rc and :98 exits 0 regardless - measured live 23:07:41, ABORT printed, EXIT=0. |
| flag carrier | Do NOT reuse ".INVALID": that marker means "refused by every consumer" (1be48d0aaf, f0a3de293d) and 63d6d6db6c made it deliberately one-way. Use a record field (mem_flag / mem_suspect) plus a distinct sibling if a file marker is wanted, so the resolver never silently drops a leg the operator still wants counted. |
| consumption | The flag must be printed by the verdict/analyzer and the pair reported as two separate leg-pair deltas. An unread flag is decoration. |

UNCERTAINTY
- Window-to-window speed on this box moved 11% today, so cross-window wall comparisons are confounded; the
  swap argument above rests on within-day co-existence (fast legs carrying 2.1-2.5 GiB) and not on ordering.
- No leg was fired; leg-time behaviour of the proposed floor is inferred from banked records, not re-measured.
- The exact start reading the driver will see is prod-down; today's 17,057 MiB is prod-up and therefore a
  lower bound.

CONTAMINATION CRITERION: gate MemAvailable >= 13,312 MiB at engine-down start (once per round and before each
arm), flag (do not abort) any leg whose record shows min_avail_mib < 11,264, and record swap occupancy plus
its per-leg delta with no threshold.
ROUND CAN START TODAY: YES


================================================================================
CORRECTION 2026-12-09 - SUPERSEDES THE "LEG FLOOR (flag) 11,264 MiB" ABOVE
================================================================================
Trigger: operator enumerated the full pp80k class. My 11,264 floor was fitted to a 7-row sample, not derived.
Confirmed on disk (my own query, ctx 442851, every banked record with memory data, n=32):

| class | n | min_avail range |
| fast (wall <= 180 s) | 21 | 9,575 - 14,518 |
| slow (wall >= 390 s) | 11 | 10,587 - 13,276 |

The ranges OVERLAP across [10,587, 13,276] - 2.7 GiB wide. NO threshold inside that overlap separates the
classes; every candidate flags fast legs. The floor at 11,264 scores: catches 2 of 11 slow legs (18 %),
falsely flags 3 of 21 fast legs (14 %). Both of its correct hits are the voided lent pair, which the
done-line gate already marks INVALID on its own evidence - so it adds no detection.

Rows that settle it:
- bench/fault-va/out/gpu-window-20261207/tps2lent-pp80k-tps2lent-31b40ec3.json - LOWEST avail in the class,
  9,575 MiB with 5,680 MiB swap, wall 178.4 s. Fast.
- boxspeed ctrl-bootA 10,100 / 171.5 s and clean-bootB 10,228 / 165.7 s. Fast, below the floor.
- nine SLOW legs sit ABOVE the floor (11,846 / 504 s, 11,903 / 730 s, 11,939 / 550 s, 12,042 / 566 s,
  12,072 / 393 s, 12,279 / 422 s, 12,518 / 447 s, 12,960 / 515 s, 13,276 / 732 s) - all repeatability p1-p7,
  whose cause is PROVEN: foreign passes from the parent session's own model calls (journal 03:3x / 04:0x).
  Their memory was fine; their contention was a different client.

CONCLUSION, plainly: in this class min_avail does not discriminate rate. It failed for the same reason the
swap rule failed - it is a symptom of the box, not of the leg. I convicted swap for firing on a variable that
does not co-vary with rate, then built the same defect one level down out of a 7-row sample. The correct
reading of the 19:03 pair was "foreign traffic made those legs slow"; I read it as "low avail made those legs
slow" because both were true at once.

RULING CHANGE
- DELETE the leg-time avail flag and MEMAVAIL_FLAG_MIB. min_avail_mib stays in the record as a NUMBER with no
  verdict, exactly like max_swap_used_mib.
- KEEP the engine-down START gate at MemAvailable >= 13,312 MiB (driver, before "prep", re-checked before each
  arm). It is not the same test: it runs in a state the legs never occupy, its two documented bad readings
  (11,000 and 8,200 MiB) sit wholly on one side and its two pass readings (17,057 and 20,291 MiB) wholly on
  the other, and its failure mode is "refuse a window" (cheap, reversible) rather than "mislabel a valid leg"
  (corrupts the record). It is a 4-reading tripwire, single-purpose, and it is the only memory number that
  may refuse anything.
- KEEP R3 (DRY_RUN non-zero) and R1 (re-check at the engine-down point).
- DROP the "one switch for hard invalidation": nothing memory-based is left to invalidate. One less knob.
- Still record, no threshold: swap at leg start and end (occupancy max cannot tell "started at 2,460 and
  ended at 2,460" from "swapped 2 GiB during the leg"), plus pswpin/pswpout deltas. That is the only route
  to ever settling paging from the record, and it is what a future flag would have to be built on.

WORDING RULE for anything that survives
- Allowed, in a record summary: "mem: min_avail 10228 MiB | max_swap 2012 MiB (recorded, no verdict)".
- Forbidden anywhere in a banked record or verdict: SUSPECT, DEGRADED, CONTAMINATED, FLAG, BAD as adjectives
  on a memory number. A flag that fires on reference-speed legs teaches the next reader to ignore all flags.
- The only refusal wording permitted: "ABORT: box-state gate: MemAvailable 11000 MiB < 13312 MiB required -
  round must not start (no leg was run)".

DOES A FALSE FLAG CORRUPT THE k1-vs-k2 COMPARISON
- Cosmetic to the number, if nothing excludes flagged legs: walls and the two leg-pair deltas are computed
  identically, and pairing is by leg position, not by flag. Both arms flagged in one pair = symmetric, delta
  unchanged, n reduced.
- Not cosmetic the moment a consumer drops flagged legs: one flagged leg removes its pair (n=1 per arm, no
  drift diagnosis), and a pair with BOTH arms flagged removes the pair anyway. Four flagged legs = the round
  reports nothing although four valid legs were banked. Worse, if the flag reused ".INVALID", a false flag
  would silently delete a control leg and compare leg1 against leg4.
- So: cosmetic for the comparison, fatal for the round's evidence. That asymmetry is the reason to delete it
  rather than word around it.


================================================================================
ADDENDUM 2026-12-09 - PROTOCOL IDENTITY OF THE FIVE COUNTER-EXAMPLE ROWS (verified on disk)
================================================================================
The last defence of the 11,264 floor was "the low-memory rows may not be protocol-comparable". They are. Read
from the records, not from the claim:

| leg | kind | ctx | prompt_bytes | max_tokens | prompt_sha256 | engine | wall | avail | swap |
| a1-clean cmp-champ-p1 | prefill | 442851 | 442851 | 512 | e0f53e97 | 76fdc2f4 | 163.4 | 14453 | 2460 |
| boxspeed clean-bootB   | prefill | 442851 | 442851 | 512 | e0f53e97 | 76fdc2f4 | 165.7 | 10228 | 2012 |
| a2-profile cmp-champ-p1| prefill | 442851 | 442851 | 512 | e0f53e97 | 76fdc2f4 | 165.9 | 12479 | 2450 |
| boxspeed ctrl-bootA    | prefill | 442851 | 442851 | 512 | e0f53e97 | 76fdc2f4 | 171.5 | 10100 | 2036 |
| speed-tile64           | prefill | 442851 | 442851 | 512 | e0f53e97 | 643e8ef1 | 169.5 | 12818 | 0    |

FIXED PROTOCOL, FIXED BINARY (the four 76fdc2f4 rows): avail spans 10,100-14,453 = 4,353 MiB while wall spans
163.4-171.5 = 8.1 s (5 %), with no ordering by avail - the highest-avail leg is fastest, the lowest is slowest,
but the middle two (12,479 -> 165.9 and 10,228 -> 165.7) invert. n=4, inside the day's unmeasured drift, so it
is a hint at a dose-response, never a reason to discard a leg. A dose-response would have to be established by
a designed sweep, not by choosing a cut point on four rows.

PAIRING ALREADY CONTROLS MEMORY - the number that matters for the comparison question:
| adjacent pair | avail delta |
| voided lent2 -> lent1 (19:12 / 19:20, same arms as this round) | 212 MiB |
| boxspeed ctrl-bootA -> clean-bootB (8 min apart) | 128 MiB |
| Dec-7 speed-compare champ p1 -> prev p1 | 441 MiB |
| Dec-7 speed-compare champ p2 -> prev p2 | 83 MiB |
Within-pair spread 83-441 MiB vs cross-window 4,353 MiB - 10x to 50x smaller. Pairing, not a threshold, is what
keeps memory out of the k1-vs-k2 delta.

TWO OPERATOR FACTS ADOPTED
- bench/fault-va/out/speed-compare-20261209/ records are dated 2026-12-07 22:09-22:37; nothing has run there
  since. No k1-vs-k2 pair other than the voided 19:12/19:20 legs has ever been banked. The class has no further
  evidence to weigh, which is why the floor cannot be re-derived from data - it would have to be re-specified.
- Dec-7 champ-vs-prev at this protocol: 167.6 / 168.1 and 167.9 / 168.3 s (0.3-0.5 %). Independent of the flag
  question; it also says prefill wall is a coarse carrier (0.5 s) next to the round's own frozen effect
  (lent2 152,804 ms vs lent1 149,056 ms = 3.7 s, 2.5 %), so any memory covariate belongs against TG tok/s and
  ms/win from the elog, not against wall_s.

RULING UNCHANGED: FLAG FLOOR DROPPED. The addendum removes the last ground on which the floor could stand.

