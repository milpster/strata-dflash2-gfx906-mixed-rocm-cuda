MEMORY-KNOB WINDOW 2026-11-29 - REVIEW OF bench/fault-va/out/memknob-window-2026-11-29.md (2b7576dcdf)
Date 2026-11-29/30. Reviewer oracle. Records, logs and configs only: no boots, no GPU work, no :8009 traffic.
Every claim cites file:line or a record path. Tags: [M] measured, [D] derived, [S] source, [U] unmeasured.
Report = bench/fault-va/out/memknob-window-2026-11-29.md. Records = bench/fault-va/out/memknob-2026-11-29/records/.
Boot artifacts = bench/fault-va/out/diagnostic-2026-11-28/logs/boot-<KEY>.{env,console}, <KEY>-identity.txt.

0. VERDICTS ON THE THREE LOAD-BEARING ROWS

| report row | as written | verdict | what changes |
|---|---|---|---|
| 6 (line 40) STRATA_STAGE_TRIM carries the cold leg | YES at n=1, -6.3 tok/s (-21.4 %), read 349.8 -> 282.4 | **effect SUPPORTED, reasoning FALSIFIED** | "same tuple, same fill, same boot geometry" is false: trim off also costs expert-cache pairs (-22.8 %). Direction and size stand; the mechanism must be named or the row overstates a clean knob |
| 3 (line 37) swappiness=1 restores the era band | NOT SUPPORTED, cold 29.5 / 24.3 | **SUPPORTED as written** | nothing; numbers verify to the judge row |
| 7 (line 41) POOL_NOHUGEPAGE | NOT MEASURABLE, confounded, no verdict | **SUPPORTED as written** | nothing; cached_start 17,180 vs 11,211 verifies |

Rows 1 and 9 also decide what the section 0 table tells a reader, and both are wrong: see F1, F2.

1. THE TRIM MECHANISM THE REPORT SAYS DOES NOT EXIST  [M]

BASE r2 (champion_base_r2) engine log:
  "expert cache auto: 11.14 GiB free ... -> 4291 slots"; "expert cache 5739 slots, 10.64 GiB";
  "CUDA1 ... 5410 slots (10.75 GiB), 5410 of its 9216 profiled pairs".
NOTRIM engine log:
  "expert cache auto: 9.67 GiB free ... -> 3699 slots"; "expert cache 4951 slots, 9.17 GiB";
  "CUDA1 ... 4174 slots (8.29 GiB), 4174 of its 9216 profiled pairs".
NOHUGE = BASE exactly (5739 / 5410).
Era reference: W2-B-dec-r2 also fills 5739 slots / 10.64 GiB - the BASE geometry is the era geometry. [M]
Logs: bench/fault-va/out/memknob-2026-11-29/logs/{BASE,NOTRIM,NOHUGE}.engine.log (boot segments
02:26:33 / 02:38:49 / 02:51:41).
Loss: -788 slots (-13.7 %), -1,236 card-1 pairs (-22.8 %), -1.47 GiB at boot. That is not a page-cache
artefact and not "same boot geometry": the knob changes the cache the cold read is served from. [D]
Window data the report omits (judge rows, cold):
  BASE r2 192 windows @ 90.66 ms, 2.67 tok/window, T 3.62, 97.3 % hit
  NOTRIM  163 windows @ 127.74 ms, 2.95 tok/window, T 3.93, 95.5 % hit
  -> window time +41 %, acceptance per window UP, whole read -19.3 %. The deficit is per-window latency,
     not drafting. This turns row 6 from "a knob fired" into "a capacity-for-latency trade", which is
     the useful finding and is currently absent. [M]
No trim/refill lines appear in BASE r1's 00:48 segment, so r1 cannot corroborate or contradict. [U]

2. WARM ROW: MIS-SLICED, AND IT FALSIFIES ROW 9  [M]

champion_base_r1 record has every request at elog_start=elog_end=0
(bench/fault-va/out/memknob-2026-11-29/records/champion_base_r1/champion_base_r1-dec144k.json).
extract_cold_and_warm_judge_rows.py falls back to a whole-file scan; in BASE.engine.log that boot served
THREE prompts, and the scan took the middle one:
  :112 143,893 tok, 0 reused, 515 gen / 16,457 ms (31.3)              = cold
  :120 144,423 tok, 143,888 reused, 129 gen / 5,078 ms (25.4)          = 144k continuation
  :127 143,893 tok, 143,888 reused, 758 gen / 24,914 ms (30.4)         = the request's own re-run
Recovered-slice rule (verified on r2 and on era r0: record wall = read+gen + 3.3-3.7 s overhead):
  r2 23.824 - (20.325+0.216) = 3.28 s;  r1 28.603 - 24.914 = 3.69 s  -> :127 is req1.
  :120 would need 23.5 s of overhead and cannot be req1.
Therefore champion_base_r1 WARM = 30.4, ramp -0.9 (era r0 -0.9, r2 -0.7), not 25.4 / -5.9.
Consequences:
  - report line 107 "negative ramp consistent with its mid-leg sysctl change" is a slice artefact: delete.
  - line 43 "30.2-40.2 tok/s on all nine legs" is false twice: only EIGHT warm rows exist (sw1-r2
    faulted) and the ninth number it quotes (25.4) is the artefact above. Floor for the eight is 30.2
    (sw1-r1) / 30.4 (BASE r1); ceiling 40.2 (NOHUGE). Restate: "30.2-40.2 across the eight legs that
    completed a warm request".
  - line 98 table cell 25.4 -> 30.4; ramp list line 103 -5.9 -> -0.9.
The extractor's zero-offset fallback should also refuse or flag when elog_start==elog_end, or the next
zero-length record produces the same silent error. [S]

3. COLD-WALL COLUMN MIXES UNITS  [M]

Line 88 column "COLD wall s". Rows 90-100 carry the leg TOTAL (walls[0]+walls[1]): FASTERA-r1 517.587,
r2 619.929, sw1-r1 651.235, r2b 707.199, BASE r1 603.577, BASE r2 465.117, NOTRIM 559.643.
Line 101 (NOHUGE) carries walls[0] alone: 559.592; its total is 582.733.
Records: records/<arm>/<arm>-dec144k.json, field walls / wall_s. [M]
Effect: the one row the report already calls "confounded" is also made to look 23.1 s faster than measured,
i.e. faster than BASE r2, inside the same table that concludes trim is the only lever. Fix by using wall_s
for every row (or relabel the column "req0 wall").

4. ROW 1 AND THE ERA READ CELLS ARE OFF A DIFFERENT ARM  [M]

Line 35 says the fast-era prefill read was 289.6 tok/s. 289.6 is FOLD-OFF's whole-read rate
(bench/fault-va/out/diagnostic-window-2026-11-28.md:77), not an era value.
Era logs, same corpus, cold read:
  W2-B-dec-r0 :115 143,893 read in 461,391 ms = 311.9
  W2-B-dec-r1 :115 481,769 ms = 298.7
  W2-B-dec-r2 :115 460,468 ms = 312.5
  (bench/ab-v0210/rpcprof/out/port-ab-20261123/logs/W2-B-dec-r{0,1,2}.engine.log)
So FASTERA-r1's 311.6 is INSIDE the era range and -0.3 % vs r2. "prefill was FASTER than the era" is
unsupported; the honest statement is "read equal to the era, decode 8 tok/s below it". Fill the two "—"
cells (lines 91-92) with 298.7 / 312.5 and reword row 1: the era comparison supports "wall in range",
not "prefill faster".

5. SECTION 3 DECODE-WINDOW PARAGRAPH IS WRONG ABOUT THE MECHANISM AND THE DATA  [M]

Lines 109-113: "only the leg that ran with STRATA_DECODE_TIMING=1 ... the 15d330ea binary predates the
flag, so FASTERA-r1/r2 and the champion BASE leg carry no windows".
  - All four configs in memknob-2026-11-29/configs/ set STRATA_DECODE_TIMING=1. [M]
  - Judge rows carry windows for BASE r2 (192 cold / 245 warm), NOTRIM (163 / 187), NOHUGE (172 / 137). [M]
  - 15d330ea does not predate the flag: sw1-r2b ran the same binary (boot-FASTERA-sw1-r2b.env, engine
    15d330ea) and printed windows. The FASTERA configs 42b61e83 simply lack the variable. [M]
  - Line 174 contradicts line 109-110 ("all three resume legs carry windows"). [M]
Replace the paragraph with the real table (rows above) and keep the era 3.58 tok/window comparison,
which is the useful one: NOTRIM beats the era per window (2.95) while BASE does not (2.67).

6. SECTION 4: THE KERNEL ROW HAS NO ARTIFACT  [D]

logs/FAULT-FASTERA-swappiness1-r2.txt contains ONLY engine lines: five "engine started" plus
":573 Memory access fault by GPU node-2 (Agent handle: 0xa5ff3e0) on address 0x7f69eb7be000".
No kernel line, no PERMISSION_FAULTS, no pid, no page range. journalctl -k for the window: "No entries"
(rotated). [M]
The quoted row (line 120: XDMA 0x0, 0x00800031, "10 sequential 4 KiB pages
0x7f69eb7ac000-0x7f69eb7b1000", pid 163446) is internally inconsistent - that range is 5 pages, and it
excludes the faulting address 0x7f69eb7be000 - and matches the 11-23/11-24 incident text, not a capture
from this window. Time 01:27:38 has no artifact either: fault file header 01:28:05, next engine start
01:27:46. [M]
Keep and mark verified: engine :573 (address/node), binary 15d330ea mtime 2026-11-24 01:30:44, gate
census (15d330ea 0 REFILL / 0 PINNED vs champion 87d26778 1+3), r2b clean at 707.199 s on the same
binary, faulted-leg min_avail 13,906 vs 9,760 / 10,019, zero fault lines in BASE/NOTRIM/NOHUGE.
Mark the kernel row "not captured (journal rotated)" and drop pid / page range.

7. SMALLER DEFECTS, ALL [M]

| report line | as written | actual |
|---|---|---|
| 122 | base rate ~7 % per 144k | sources give ~8 % (memory-fault-cause-analysis-2026-11-28.md:150; journal/session-2026-11-26-overnight.md:76) and 18 % per cold 58k (:79). The report cites none of them |
| 19, 148 | aborted boot "killed at 02:58" | timeout 180 -> ~01:58:37; samples/ABORTED-readiness-boot-20261129-015537.jsonl spans 01:55:37.749-01:59:16.347 |
| 28, 74-76 | "every row carries the boot's own engine start time" | era rows are date-only; section 2 lists 3 of 7 boots. Missing: BASE r2 02:26:33, NOTRIM 02:38:49, NOHUGE 02:51:41 (+ their fill). sw1-r2 boot is 01:15:51 (launch 01:15:48), not "01:16:xx" |
| 74 | FASTERA r1 boot 00:20:37 | boot-FASTERA-r1.console has two "Starting mixed backend" lines (002038, 002336); engine starts 00:20:41 and 00:23:39. The measured leg ran on 00:23:39 |
| 75 | sw1-r2b only | sw1-r2 console also shows two starts (011548, 012743); the second is the supervisor's post-fault relaunch - name it, it is the restart_count the fault file reports |
| 35, 99 | 29.8 floor | correct but uncited: champion-promotion-2026-11-28.md:29 (W4-B 29.8; fast-era-testing-regime-2026-11-28.md:279) |
| 49, 52 | pin column: STAGE_TRIM = 1 | configs/pin-r1.json has STRATA_STAGE_TRIM ABSENT; the "1" pair belongs to b5-r1.json |
| 78-80 | fast-era config "byte-identical ... except three harness-owned paths" | the archived configs/fast_era_tuple_W2_B_dec_r2_harness_paths_only.json sha is e0a27194 and it ADDS STRATA_DECODE_TIMING=1 and names four paths. r1/r2/sw1-r1 booted on 42b61e83 without it (boot-<KEY>.env config sha). The archived file no longer reproduces those three legs |
| 139-142 | restore "supervisor generation 1 / state attached" | verified at 03:05:16-18 (fill 3934 slots / 7.32 GiB, 67 MiB free; pool_bytes; 4291/5410; 11149 resident; one 48-token completion 21.4 tok/s) but not now: run/prod-swift15-f16kv-mixed-supervisor.json reads generation 1, state "stopped". Say "verified at 03:05", not present tense |
| 160-161 | memknob logs/ hold "boot consoles, identity env files" | memknob logs/ holds no boot console and no <KEY>-identity.txt; both live only in diagnostic-2026-11-28/logs/. memknob holds engine logs, mem-pre, judge rows, FAULT, samples, window/ |
| 40 | "same fill" | true in GiB only: NOTRIM/NOHUGE helper fill 3,913 / 3,934 slots, all 7.32 GiB / 67 MiB free. windows/pre-state.txt records --slots 4600 --fill-mib 7500 and nvidia0 7801 MiB free 42 MiB; no "3,934 / 41 MiB" line |
| 74 | helper "3,683 slots / 6.83 GiB, 541 MiB free" for FASTERA | matches boot env, but the 3,683/3,934 inconsistency across arms means "same fill" cannot be claimed for FASTERA vs champion either |
| 43 | nine legs | eight warm rows (sw1-r2 faulted) |

8. KNOB PROOF IS A CONFIG SHA, NOT AN ENVIRON DUMP  [M]

<KEY>-identity.txt for champion_base_r2 shows the knob block with only STRATA_PROD_WORK (and ABSENT for
NOTRIM/NOHUGE); boot-<KEY>.env requested_env= is empty; diag_boot.sh's loop iterates the unset bash array
BOOTENV (bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh:142-146).
What actually identifies the arms:
  configs/champion_base.json / champion_without_stage_trim.json / champion_with_pool_nohugepage.json,
  shas recorded in boot-<KEY>.env; BASE<->NOTRIM diff is exactly STRATA_STAGE_TRIM + the log path. [M]
The report should say the proof is the config sha + engine log fingerprint, and that /proc environ proof
was empty for these boots. As written a reader would think the environ dump confirms the knobs.

9. WHAT VERIFIES CLEANLY (do not touch)

| item | check |
|---|---|
| cold gen/read every arm (lines 90-101) | identical to logs/judge-rows-cold-and-warm.txt, which reproduces from engine lines [M] |
| wall_s / walls (lines 35-41, 99-101) | identical to the nine records [M] |
| row 3 swappiness numbers | 29.5 / 24.3 cold, read 238.8 / 219.0 with swappiness=1 vs 311.6 / 254.7 before [M] |
| row 7 confound | cached_start 17,180 vs 11,211 MiB, > 2 GiB rule, verdict withheld correctly [M] |
| row 8 fault count | 1 fault, 0 on the three resume legs [M] |
| fault attribution | binary/gate census and r2b clean re-run, as above [M] |
| era walls 504.740 / 505.246 / 528.307 | records/walls in the era tree [M] |
| ramp arithmetic for the other legs | +12.0 / +8.6 / +0.7 / +6.2 / +4.0 / +7.8 / +7.3 recompute from judge rows [D] |

10. MANDATORY CHANGES BEFORE THIS REPORT IS USED

1. Warm row: BASE r1 25.4 -> 30.4, ramp -0.9; delete line 107; restate line 43 as eight legs,
   30.2-40.2. Without this the "healthy warm" verdict rests on a number the record contradicts.
2. Row 1: era read 289.6 -> r0 311.9 / r1 298.7 / r2 312.5; drop "prefill was FASTER"; verdict becomes
   "wall in range, decode 8 tok/s below, prefill at era level".
3. Row 6: replace "same tuple, same fill, same boot geometry" with the 5,739/5,410 -> 4,951/4,174 pair
   loss and add the cold window table (90.66 vs 127.74 ms, 2.67 vs 2.95 tok/window).
4. COLD wall column: use wall_s for NOHUGE (582.733) or relabel.
5. Section 3 window paragraph: all four configs set the flag, BASE/NOTRIM/NOHUGE carry windows, the
   binary is not the reason; reconcile with line 174.
6. Section 4 kernel row: mark not captured, drop pid/range, add the ~8 % source and the 01:58:37 kill.
7. Section 2: add the three resume boots and their fill; fix 00:20:37 -> 00:23:39 measured engine,
   sw1-r2 01:15:51, name the sw1-r2 relaunch.
8. Section 6: consoles/identity live in diagnostic-2026-11-28/logs/, not memknob logs/.
9. State the knob proof is config sha; note the environ dump was empty.
10. Note that every boot served an unrecorded third request (144,423-token continuation): BASE r2 321
    gen, NOTRIM 161, NOHUGE 152, absent from records and judge rows. Not a verdict input, but the
    records are incomplete and a reader may take the middle request for the warm one - exactly the
    error in item 1.
11. Add the extra FASTERA-r1 record (records/FASTERA-r1/FASTERA-r1-dec144k-b.json, 46.685 s) to section
    2 or 7: it exists and is unexplained in the report.

Nothing here overturns the direction of the three verdicts. It does overturn the two numbers a reader is
most likely to quote: "prefill faster than the era" and "warm healthy on all nine legs", and it strips
row 6 of the claim that makes trim look like a free knob.
