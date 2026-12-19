EPOCH-HUNT ROUND-2 AUDIT (read-only, 2026-12-08)
Sources: journalctl --list-boots/-k; bench/ab-v0210/rpcprof/out/ws0-baseline-20261205; bench/fault-va/out/{gpu-window-20261207,p8ab,speed-window-20261208,speed-compare-20261209,repeatability-20261208}; /mnt/srcds/Strata/logs/prod-...-20261207-032239-1066798.log; src/core/expert_source.cpp; include/strata/core/tail_skip.hpp; src/program/generate.cpp.
Scripts: run/epoch2-audit-20261208/{summarize_elog,leg_boot_map,window_timeline,leg_table,bootcfg_diff}.py

C1 REBOOT BOUNDARY - CORRECTED
boot -2 8c899e02 12-04 20:23:47 .. 12-07 16:31:31 kernel 7.3.7 (#0~20261201.g31976b6)
boot -1 505a5291 12-07 16:32:10 .. 17:16:38 kernel 7.3.8 (#0~20261206.ga2c184c), clean poweroff 17:16:34
boot  0 cff0d8f2 12-07 17:17:43 .. now kernel 7.3.8
Report skips boot -1. Kernel switch is 16:31:31 (ok).
ad834eb0: 12-05 09:44 CHAMP-A, 09:48 CHAMP-B, 12-07 03:26 tps2lent - all boot -2, last 03:26:51 CORRECT.
But first post-reboot 80k leg is 17:06:33 boot -1 = e5b51b8c (spec4), then 17:27:11 = 2d03f3ad (spec8). 3a34f959 first 17:31:55 CORRECT.
"every leg since is a different class" TOO COARSE: post-reboot 0.78/0.76 shas exist (57e44212 02:30, 82d337a2 02:49).

C2 p8abB 11:41:53 boot -2, sha ae746892, acc 174/244=0.7131, p8ab-B.engine.log:80 "cap 0.00 ... (2 x lent 29.78...)", :70 HC_PERSIST=1 -> different arm. CONFIRMED. Path is gpu-window-20261207/p8ab, not fault-va/out/p8ab.

C3 tps2lent: elog is the APP/launcher log (56 lines, "5739 experts, 10.64 GiB", layer split [0,1]). Fresh one-shot process; 80066 is the FIRST and ONLY request (lines 19-52). Acceptance NOT MEASURED (0 "drafts" lines). 0.821 inferred from sha only.
=> 0.821 needs no warm legs (both Dec-5 and 03:26 runs were first-request). H2 as stated is dead by this evidence.

C4 DISCRIMINATOR - REFUTED. cmp-prev 80066 per boot: @78 177/227=.7797 57e44212 (p7); @1102 174/229=.7598 82d337a2 (p8); @2193 161/243=.6626 3a34f959 (p9, restore@2298); @2731 155/237=.6540 476ff46d (p10); @3344 161/243=.6626 3a34f959 (p11, cold@3450).
p9 restored AND p11 cold give byte-identical 161/243. Dec-5 0.821 had no restore/mount at all. p8abB restored -> .7131.
Real correlate: p7/p8 boots each had a 96k/104k prefill before 80066; p9/p10/p11 had only 2057/2107. Same build 6e2b48f4, same rows, same boot class.
Per-layer VRAM hits confirmed: p10 28.60 (:3182), p9 (:2642) and p11 (:3795) 30.73, Dec-5 (:441) 30.73 -> separates p10 only, not the epoch.

C5 MECHANISM - REFUTED AS STATED. Gate tail_skip_gate = rank>0 && !peer && (remote_count==0 || TAIL_SKIP_HELPER). Neither bootcfg has TAIL_SKIP_HELPER/ROUTE_TAIL_SKIP (7 is the compiled default); helper tier registered -> gate false. generate.cpp:23590 prints "route tail skip: N ... skipped" when tail_experts>0; line ABSENT in both epochs. Banner :78/:3344 lacks the "(helper rig: per entry)" + "TAIL_SKIP_HELPER=0 suspends it" suffix that generate.cpp:15728-15734 appends when remote_count>0 -> skip was inert. [remote_count timing = unconfirmed static; counter absence = measured]
The sub-claim "without it lossless verify means acceptance cannot change tokens" is unsupported: rows are computed by different tiers (HIP/CPU/helper), so residency can change numerics. [static, unverified]

C6 CONFIRMED. bootcfg diff ws0 vs cmp-prev: args[58] cache dir, 2 helper sockets, log path, SPEC_TRACE absent-vs-empty, trial_note. No other args/env delta. p9/p11 80066 lines identical (acc 161/243, helper reqs 2733 rows 17117 bytes 175278080); only read ms differ. Engine sha 6e2b48f4 constant across p7-p11.

C7
(b) H1 weakened not dead; H2-as-stated dead; protocol/state alive as "preceding large prefill" (post-reboot reproducible), not as warm 2057 legs.
(c) "two factors, no third" NOT sound.
(d) missed: boot -1; 17:06 first post-reboot leg; fill-7500 first-request cell never run post-reboot; app lane (5739 experts) gave ad834eb0 and has no post-reboot twin; helper fill at hello is nondeterministic under identical argv (3683r/6.83G vs 3934r/7.32G); tps drop 41.2 -> 32.6 unexplained (clocks/DPM); four different engine builds all give 3a34f959 at 17:31-17:46.
(e) order: (1) first-request 80066, fill 7500 (3934 rows), fresh engine boot, current kernel; (2) exact Dec-5 replay (pp8k then pp80k, same cache dir) post-reboot; (3) reboot to 7.3.7 (image present) only if both fail, and it cannot separate kernel from amdgpu/DPM/page-cache reset.
Path fixes: ws0 = bench/ab-v0210/rpcprof/out/ws0-baseline-20261205.
