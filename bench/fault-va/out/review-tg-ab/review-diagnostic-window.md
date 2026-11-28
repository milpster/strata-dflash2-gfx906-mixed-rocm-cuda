REVIEW diagnostic window 2026-11-28 (oracle, read-only)
Scope: bench/fault-va/out/diagnostic-window-2026-11-28.md (227 lines), its records under
bench/fault-va/out/diagnostic-2026-11-28/, and the tested build lineage in src/.
No boot, no GPU work, no request to :8009. All numbers cite a file:line. All commands rc0.

VERDICT
1. Claim "verify bucket is neither wait nor host - GPU execution; 40.4% unnamed": REJECT as stated.
   The subtraction is invalid (children sum past their parent), the 40.4% is not a bucket, and the
   window's own GPU-stage line shows 22.76 ms/window of GPU wait on the host's expert rows.
2. Claim "fold REGRESSION, prior -18.8 was the build": PARTIAL on the pair, REJECT on causality.
   +12.2% holds for that pair; the same binary and fold env produced 466.729 s at 21:16 and
   562.156 s at 23:14 (+20.4%), and the pair differs 1,412/1,773 MiB in page cache / available RAM.
3. Claim "clocks buy ~1 tok/s only; not the constraint": REJECT as overreach. dpm=high did not hold
   sclk (level 0 in 35.1%/78.9% of decode samples), the leg's two requests disagree (cold +3.5%,
   continuation +21.6%), and the 21-22 tok/s tuple was never run.
4. Sampler under the corrected key: APPROVE with notes (thin slices; FAST-BAND is a TG gate only).
5. Champion restore: APPROVE as a service restore; REPAIR the box-state wording (not exact).
6. CHAMPION.md fill-7500 note, commits 596250ab30 + a65de7f65a: APPROVE, numbers verified, repairs correct.

A. TIMING COUNTER SEMANTICS
Printed "verify" = dt_run = host wall of one window verify call (generate.cpp:22945).
"GPU-reach wait" = ms_wait = host spinning on h_seq_ until the GPU rings that layer (verify.cpp:3618,
loop 3524-3600). It means the GPU had not reached the layer; it is not GPU idle.
"per-layer host" = ms_pool = doorbell to end of step, i.e. the pool() dispatch (verify.cpp:3619).
plan/actq/jobs/CPU = ms_plan/ms_actq/ms_jobs/ms_run = c0-c1, c1-c2, c2-c3, c3-c4 of one dispatch
(expert_source.cpp:5095,5315,5329,5496,5554-5557). "stage" = ms_host = staging/PLE (verify.cpp:3413,3614).
"VRAM hits 32.85" is a COUNT of experts per layer-window (int64_t hits, generate.cpp:21569,23085-94),
not milliseconds. The report (line 58, line 222) reads it as ms and offers it as the 40.4%.

The bracket is not additive. In all five timing lines of engine-verify-20261128.log,
plan+actq+jobs fits inside ms_pool and adding CPU overflows it:
  :226 cold      verify 82.32 wait 21.92 pool 27.06  p+a+j 24.86  +CPU 30.39  headroom +2.20
  :238 cont.     verify 67.84 wait 21.91 pool 14.08  p+a+j 10.63  +CPU 15.69  headroom +3.45
  :352 DPM cold  verify 85.07 wait 21.69 pool 33.41  p+a+j 30.84  +CPU 37.82  headroom +2.57
  :364 DPM cont. verify 59.86 wait 21.81 pool 11.52  p+a+j  7.65  +CPU 12.96  headroom +3.87
  :375 3rd req.  verify 67.91 wait 22.92 pool 17.24  p+a+j 13.41  +CPU 19.01  headroom +3.83
ms_run is counted again on top of the job loop it already sits in (ms_jobs -= run_ms_extra only on
the cold path, expert_source.cpp:5493-94; the batch run adds to ms_run at :5557). Any
"unnamed = verify - wait - host - stage" is arithmetic on overlapping scopes. That is lines 52, 56-59, 222.

The window is closed by the GPU-stage line, not by a missing counter:
  verify wall 82.32 (line 226); GPU stage 0 stamps 52.41 (227); stage 1 stamps 29.35 (228);
  sum 81.76 = 99.3% of verify. Inside it waitCPU 22.76 (15.37+5.51+1.24+0.64) and
  waitA+waitB+PCIe grp 3.79, so GPU productive = about 55.2 ms/window = 53.8% of the 102.70 wall.
waitCPU is the GPU spinning at wait_flag_ge(m_flag_) for the host's CPU-expert rows
(verify.cpp:2432-2434, stamp 23). It mirrors host jobs 22.52 and host wait 21.92: each layer the host
waits about 0.46 ms for the doorbell, then serves the CPU experts while the GPU spins about 0.47 ms.
So the largest named item in the verify bucket IS a wait, on the host. "GPU is busy for ~73%"
(lines 55-56) is inferred from the absence of a named wait; the stamps say the GPU is busy 99.3% of
the window but 26.55 ms of that is waiting on the host.
Measured: the counter definitions and the additivity failure. Static inference: jobs contains the
cold-read wait (wait_landed, expert_source.cpp:5479) as well as CPU compute; the 33.27 is the closing
cudaStreamSynchronize (verify.cpp:3659) plus the chained stage-1 host loop. Unmeasured: the split of
the 33.27.

B. THE FOLD
Same binary 1e06282c, same fold env (MMQ=1, HELPER=0, CPU_SHARE=0, TIMING=1, DM_GROUP=1); configs
differ only in STRATA_PF_DM_GROUP and the log path. Staged volume and expert count are identical in
the pair (14,476/28.84 GB vs 13,822/27.54 GB, 9+9 chunks, engine-foldoff/foldon logs). The ON arm
moved 4.5% fewer bytes and took 12.2% longer, so the pair's delta is real.
But the same binary, fold env and staged volume had already run 95 s faster tonight:
  W-FOLD 21:16  cached_start 14,062  min_avail 11,416  wall 466.729  read 311.1
  FOLD-OFF 23:03             11,304            11,386       501.028        289.6
  FOLD-ON 23:14              9,892             9,613       562.156        258.0
The three walls are monotone in page cache and available RAM; the leg is host-staging-bound
(wall = experts_host, 93-100% per chunk). Per chunk against W-FOLD, chunk 1 is equal (-3.4%) and later
chunks are 9-29% slower: a degrading read state during the run, not a per-chunk fold overhead.
"The prior -18.8% was the build" (line 84) does not follow: W-FOLD and FOLD-ON are the same build
(20.4% apart), and the 74 s figure compares FOLD-OFF (1e06282c, HELPER=0/MMQ=1/CPU_SHARE=0) with B1
(87d26778, HELPER=1/MMQ=0/CPU_SHARE=auto, combined-2026-11-28/W6ctl) - different binary and different
prefill design, 4 h apart. At fixed fill the records already span 466.7-575.0 s (W-FOLD 466.7,
W-B5 535.7, GB 519.9/527.3/547.1/548.6/548.6/560.2/575.0, W6ctl 575.0, all at nvidia0 7,275-7,313 MiB).
So: "+12.2% this pair" stands; "the fold costs 12%" and "the prior gain was the build" do not.

C. THE DPM LEG
dpm=high is a policy, not a clock. samples/DPM-HIGH.jsonl (399 lines, 23:25:53-23:32:32) records
high throughout, and still reads sclk level 0 (700 MHz) in 67.6% of card2 prefill and 35.1% of card2
decode, and 54.6%/78.9% on card3. mclk was level 2 (1000) in 100% of samples (natural legs: mclk0 in
39-72% card2, 58-72% card3). So the leg did not run at 1800/1720 MHz; only mclk was held.
The two requests disagree:
  VERIFY-R2 natural: cold 28.3 (450 in 15,918 ms), continuation 33.8 (522 in 15,432 ms; :238 82.09 ms/window)
  DPM-HIGH:          cold 29.3 (741 in 25,322 ms), continuation 41.1 (516 in 12,541 ms; :364 72.49 ms/window)
  delta:             +1.0 (+3.5%)                +7.3 (+21.6%), -11.7% ms/window
Acceptance is comparable (295/426 = 69.2% vs 499/705 = 70.8%). Line 108 quotes only the cold request.
The 21.7-22.5 tuple was never run under this policy (line 218 says so; line 112 does not).

D. RESTORE, THE TWO "FAILED" BOOTS, THE PORT, THE REGIME
Restore verified: logs/prod-swift15-...-233356-2012599-helper.log "filled 3934 slots (7.32 GiB)",
"fill stopped ... device free now 41 MiB of 7842"; engine log "done: 12 tokens in 3 s (24.7 tok/s)";
logs/prod-champion-restore-20261128-233356.console line 1 binds :8009.
Box state is NOT exact: pre-window (window/pre-state.txt) card2 manual sclk 0:700 mclk 0:350, card3
manual sclk 1:808 mclk 0:350; after (logs/PART3-dpm-probe.txt 23:33:24) both manual sclk 0:700
mclk 2:1000. So card3 sclk 1->0 as well as both mclk 0->2; D3b (line 168) names only mclk.
23:12 and 23:25 were FOLD-ON and DPM-HIGH trial boots, not failed champion boots
(boot-FOLD-ON.console:1 and boot-DPM-HIGH.console:1 both "Starting mixed backend on 127.0.0.1:8019").
Port :8019 is correctly recorded as a violation (line 170); ownership is the parent brief that ordered
the trial lane.
Draft count: line 20 says 11/11, line 158 says draft_n 12 / accepted 11. Source is
logs/engine-prod-champion.log: "15 generated in 608 ms (24.7 tok/s), drafts accepted 11 of 11".
Regime: no leg met dec144k + 512-1024 TG. pp58k legs generated 450/741/516; the dec144k legs ran
--max-tokens 16 (8 generated). No long-context end-to-end claim is available.
Memory is in section 8 but absent from the sections 2/3 conclusions: FOLD-ON -1,773 MiB min_avail and
-5,106 MiB cached_end vs FOLD-OFF; DPM-HIGH -2,386 MiB min_avail vs VERIFY-R2.

CHAMPION.md (596250ab30, a65de7f65a): APPROVE. Checked against champion-promotion-2026-11-28.md:162-186
and the restored helper log: budget 7,527.1 MiB, cap 7,500, 3,934 slots / 7.32 GiB, 41 MiB free of 7,842
(nvidia-smi 42), "exactly 500 MiB less free than the pre-change boot's 541/542 MiB at 7000", identity
unchanged, rollback one boot. Both repairs are the right wording: 541/542 is the 7000 boot's, and the
restore's completion differs from the promotion's (11/11 vs 12/12), so "unchanged" was wrong.

REQUIRED CORRECTIONS
1. line 16: replace "neither wait nor host - GPU execution" with GPU productive ~55.2 ms/window
   (53.8% of wall), GPU waiting on the host's rows 22.8, host waiting on the GPU 21.9; no 40.4% bucket.
2. lines 44-52 table and 54-60 Reading: delete the 40.4% row and the "VRAM-hit path at 32.85 ms" sentence
   (it is a count); mark CPU as nested inside jobs; fix the plan/actq/CPU share to 9.6% of verify / 7.7% of wall.
3. lines 17 and 70-87: demote to "single adjacent pair, +12.2%, carrier unidentified"; add the same-binary
   466.729 vs 562.156 pair and the cached_start/min_avail row; delete line 84.
4. lines 18, 95-99, 108-112: state the measured sclk shares under dpm=high; add the continuation pair
   33.8 -> 41.1 tok/s (-11.7% ms/window); scope "not the constraint" to "not measured on the 21-22 tuple".
5. lines 20 vs 158: one draft figure, cite logs/engine-prod-champion.log ("11 of 11", 15 generated).
6. lines 168 and 185: add card3 sclk 1 -> 0; say "mode restored, clock levels not identical".
7. lines 216-227: add that no leg met the standing dec144k + 512-1024 regime, and that FAST-BAND is a
   TG gate that short-circuits the clock test (diag_verdict.py order), not a clock verdict.
8. diag_verdict.py:9-23 docstring says a <60-sample decode slice withholds classification; the code only
   withholds below 7 and adds a caveat. Align the docstring; no result changes.

CHEAPEST NEXT DIAGNOSTIC (records only, existing tools, no boots)
The software-delta framing is already contradicted by the same-binary pair: identical binary, config and
staged volume, 21% apart, ordered by page-cache state. Separate sha from memory state first.
1. Records join, minutes, no GPU. The ledger parser already prints the columns:
   python3 bench/ab-v0210/rpcprof/records.py bench/fault-va/out/diagnostic-2026-11-28/records/FOLD-OFF
     bench/fault-va/out/diagnostic-2026-11-28/records/FOLD-ON
     bench/fault-va/out/residual-separating-2026-11-28/records/W-FOLD
     bench/fault-va/out/residual-separating-2026-11-28/records/W-B5 bench/fault-va/out/combined-2026-11-28/W6ctl
   (verified working). Extend to every bench/fault-va/out/**/records dir and add the two mem keys the
   printer omits, cached_start_mib and cached_end_mib, from the same JSON.
2. CPU-only config arithmetic: from champion-promotion-2026-11-28.md:176-181, budget 7,527.1 of 7,842
   minus cap 7,500 leaves 27.1 MiB headroom, i.e. 41 MiB free, against the engine's own 512 MiB floor
   (engine-verify-20261128.log:233). Show from the records that every leg after 22:12 ran below that floor
   and every leg before it did not.
3. Only with operator sign-off: one-knob A/B, fill 7000 vs 7500 on the champion, adjacent boots, same leg.
   That is a new regime and does not start without the operator.
No new harness: records.py, champions_log.py and ab9_driver.py carry the fields, and both logs already
carry the per-chunk STRATA_PREFILL_TIMING tables.

LIMITS
Source is the branch tree; the two bins are not sha-matched to it, but the counter arithmetic is the one
the printed lines use (all five lines reproduced). Summing two chained stages as additive is first order
(81.76 vs 82.32); overlap would shrink the 99.3% but not change the direction. n = 1 per leg, 3
same-binary fold runs, one DPM pair, no reruns.

COMMANDS (all read-only, rc0)
git show --format= --check 596250ab30 a65de7f65a
python3 bench/ab-v0210/rpcprof/records.py <5 record dirs>
grep/sed over diagnostic-2026-11-28/{logs,samples,records,window}
serena initial_instructions + activate_project /mnt/srcds/Strata
