AUDIT fire-path recon - 2026-12-08 (oracle review of the un-reviewed recon)
Read-only. No GPU, no boot, no stop, no signal, no :8009 API, no driver for real. Only md5/sha256, /proc reads
and DRY_RUN=1. Nothing committed. Probes: run/a1-audit-20261208/ (this file only; no new scratch files).

SUBJECT: the recon of the queued round's fire path (its verdict line is journal:3651, claims expanded in this
task). Judged against the tree the recon read (pre-3602732612), then against HEAD (0191ae56eb).

VERDICT TABLE
| # | Claim | Was it true at recon time | Still true / superseded |
|---|-------|---------------------------|-------------------------|
| 1 | vehicle + frozen arm pair + sha checks | CONFIRMED | TRUE, unchanged |
| 2 | no live checksum mismatch on the path | CONFIRMED | TRUE, no new stale site after 3e4d511532 |
| 3 | log routing (marker -> boot log, gate slices it) | CONFIRMED | TRUE, unchanged |
| 4 | the three blockers | CONFIRMED (all three real) | CLOSED by 3602732612, each only partly |
| 5 | fire_speed_compare is champ-vs-prev, must not be used | CONFIRMED | TRUE |
| 6 | :96 verifies the p8ab pin for speedvariants arms | CONFIRMED | TRUE, and now harder to fix |
| 7 | anchorfix-k1 has no SHA256SUMS | CONFIRMED | TRUE (stronger: no file at all) |
| 8 | ~520 s/arm, 34:20 for four legs | CONFIRMED as arithmetic | MISLEADING as a plan number (voided run) |

1. VEHICLE AND ARM PAIR - CONFIRMED
- driver:9 RUNNER=bench/fault-va/speed_window_20261208.sh; driver:22 LEG_LIST.
- lent2 = k2 CONTROL: runner:78 ENG="\$DEFPIN/rpcw-hip/strata", DEFPIN runner:27, DEF_SHA runner:28
  643e8ef1...b36c. lent1 = k1 TREATMENT: runner:80-84 reads BASE/variants.json -> 
  run/candidate-pin-20261208-speedvariants/k1/strata, sha 76fdc2f4...46ba (variants.json verified on disk).
- sha identity checks in the runner: prep :99-102 (variant sha vs ESHA), boot :186 (/proc/<pid>/exe sha vs
  ESHA), config sha vs plan :189-190, corpus sha :97-98.
- RESIDUAL (not in the claim): lent1's expected sha comes from variants.json, a work-tree JSON that nothing
  checksums. The runner never runs "sha256sum -c" on the speedvariants SHA256SUMS (it exists and verifies
  3/3: 643e8ef1, 76fdc2f4, af6bb8a0). So the treatment binary's identity is anchored in a mutable file.

2. NO LIVE CHECKSUM MISMATCH - CONFIRMED, with three corrections
- runner md5 5842b68d == md5sum on disk == driver:13 == preflight:9, enforced preflight:15 and driver:54-56/:106.
- launcher md5 2671f06a == md5sum of launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh; pinned driver:16 and
  fire_gpu_stage_profile_window_20261208.sh:164.
- engines: p8ab SHA256SUMS 2/2 OK from the repo root (37963ec2, 9d16742d); speedvariants 3/3 OK.
- only stale launcher md5: run/a1-audit-20261208/window-203b39ed36.sh:146 (47fd88c5 = the frozen audit
  baseline, deliberate per journal:3649). No other live 47fd88c5 site.
- still true after 3e4d511532: it rewrote two launchers' provenance comments, and neither launcher carries an
  md5 pin anywhere - grep for the new md5s (a31fcb2f, cd95874d) and the old (f337591f, 07f60466a) finds only
  the journal. No new stale site was created.
- CORRECTION a: the launcher gate is not a pre-fire check. It runs only inside restore_prod (driver:34-46),
  i.e. after a double leg failure. Before the round, nothing verifies the launcher.
- CORRECTION b: the two pins disagree on path convention. p8ab SHA256SUMS entries are repo-root-relative
  ("run/candidate-pin-20261207-p8ab/...") and verify only with cwd=/mnt/srcds/Strata; the speedvariants file
  is pin-relative. A future cwd change turns :96 into a hard abort (claim 6's surface, made likelier).
- CORRECTION c: "checksum mismatch" is not the only failure mode. The runner's own fingerprint is
  speed_window_20261208.sh only; the fail-closed logic is in speed_window_leg_gate.py and
  leg_gate_outcome.sh, neither of which is pinned by anything. 63d6d6db6c changed the gate (R5) and
  deliberately did not re-pin, so the pin does not cover the logic it exists to protect.

3. LOG ROUTING - CONFIRMED (measured, and still true)
- The marker is the SERVER's line: v0215/serve/server.py:6876 prints "[strata] done: ..." (v0215 is the tree
  bound into \$WORK/serve at runner:94). The server's stdout is redirected to P_BLOG at port_ab_boot.sh:75.
  NOTE: :75 is the redirect, not the marker text; the marker literal lives in server.py. The runner's own
  comment cites ":74-75" (runner:218) - same conclusion.
- The driver never passes --blog, and could not: ab9_driver.py:318-319 accepts --elog and --hlog only.
- The gate is given the boot log: runner:229 and :247 pass --blog "\$BLOG" --bs "\$BS".
- measured now: speed-lent1-boot.log 6 markers / speed-lent2-boot.log 6 / both .engine.log 0 each.
- therefore the gate slice and the marker are the same file, and the record's offsets are the other file:
  records/speed-lent2-...-pp80k.json elog_start 91860 -> elog_end 179315 (engine log). Confirmed by design.

4. THE THREE BLOCKERS - all three REAL, all three closed by 3602732612, each only partly
| blocker | at recon time (pre-3602732612) | closed by | residual at HEAD |
| a. one measured leg per arm per invocation | driver^:41 "for arm in lent2 lent1" | 3602732612 driver:22 + :110 | none; 4 legs, k2,k1,k2,k1 |
| b. runner fingerprint only in the preflight | driver^ had no RUNNER_MD5; only LAUNCHER_MD5 :13 (restore only) | 3602732612 driver:13,:50,:106 | pin covers the wrapper, not speed_window_leg_gate.py / leg_gate_outcome.sh; two hand-kept copies (driver:13, preflight:9) |
| c. no box-state precondition anywhere | none in driver^; preflight only printed free -h / swapon (preflight:25-31) | 3602732612 driver:20,:63-86,:107 | ONE-SHOT (nothing between legs) and swap==0 is not evidence-based (see misses) |

5. fire_speed_compare_20261209.sh - CONFIRMED, decision correct
- fire_speed_compare:39 cycles "prev 1" "champ 1" "prev 2" "champ 2"; speed_compare_20261209.sh:51-55
  prev = run/candidate-pin-20261201-upstream-ports 6e2b48f4, champ = run/candidate-pin-20261209-anchorfix-k1
  76fdc2f4. There is no k2 arm at all.
- Nuance in the recon's wording: "wrong arms" is right, "wrong binaries" would be wrong - champ's binary is
  byte-identical to lent1's k1 (same sha256, different pin dir). The script would exercise the treatment
  binary and still be useless for this round, because it measures champion-vs-previous-prod, not k2-vs-k1.
- No code guard exists; the decision lives in the journal only. fire_speed_compare:34 installs
  "trap restore_prod EXIT", so typing it boots prod on exit. Worth a header refusal (operator call).

6. :96 p8ab PIN FOR SPEEDVARIANTS ARMS - CONFIRMED, live, unfixed
- runner:96 sha256sum -c "\$PIN/SHA256SUMS" with PIN=runner:26 candidate-pin-20261207-p8ab, inside prep for
  every arm including lent2 (:78) and lent1 (:80-84), which boot candidate-pin-20261208-speedvariants.
- It verifies 2/2 today, so it does not abort now. Two harms remain: (i) a latent abort surface (claim
  correct); (ii) false assurance - the pin it verifies is not the binary the leg boots, and the pin that IS
  the arm's authority (speedvariants) is never verified by the runner.
- Worse after 3602732612: the runner md5 is now pinned in two files, so fixing :96 also has to re-pin
  driver:13 and preflight:9 or the round aborts before it starts. The recon did not foresee this cost.

7. anchorfix-k1 HAS NO SHA256SUMS - CONFIRMED, and stronger at HEAD
- run/candidate-pin-20261209-anchorfix-k1/ contains rpcw-hip/, rpcw-cuda/, PIN-SHAS.txt (engine 76fdc2f4,
  helper 9d16742d, filled 2026-12-07T19:34:30Z). No SHA256SUMS file exists, so "sha256sum -c" is impossible.
- journal:3627 records "SHA256SUMS EXISTS BUT IS EMPTY (0 entries)". At HEAD the file is absent; either way
  the operational conclusion (that pin cannot self-verify) is correct.

8. WALL CLOCK - arithmetic CONFIRMED, plan number MISLEADING
- From logs/fire-speed-lent-ab-20261208.out: lent2 prep 19:03:39-40 (1 s), boot ->19:04:45 (65 s), leg
  ->19:12:16 (451 s), stop ->19:12:19 (3 s); lent1 prep ~0, boot 65 s, leg ->19:20:46 (442 s), stop 3 s.
- Recorded leg walls: 424.995 s (lent2) and 417.825 s (lent1) plus warm 25.9 / 24.x s - consistent.
- 2x520 + 2x511 = 2062 s = 34 min 22 s: the claim's 34:20 is supported BY THOSE LEGS.
- But those legs are the VOIDED window: journal:3634 records leg walls 425/418 s against the frozen clean
  170/165 s (2.5x), a start state of 11 GiB available + 4.2 GiB swap + load 8.5 + 2 steam instances, and 4
  foreign serve lines inside the leg ranges. At the frozen clean rate the four legs are
  4 x (170+65+1+3) = 956 s = 15.9 min. Plan 16-36 min, and say which regime you mean.

WHAT THE RECON MISSED, AND WHY IT MATTERED
| miss | evidence at HEAD | consequence |
| M1 box gate is ONE-SHOT | driver:107 before the loop; :110-128 never re-checks | legs 2-4 run on a box state nothing admits. The banked lent legs hit max_swap 3027 MiB and min_avail 10587 MiB - both outside the gate's own thresholds, mid-leg. A clean round is admitted on a start reading it never re-tests. |
| M2 swap-ONLY, and swap==0 is unattainable | gate aborts on swap>0 (driver:78-81) | live now: swap in use 1449 MiB, MemAvailable 17137 MiB -> the round cannot start (measured, DRY_RUN at 23:07:41). Also measured at 22:54 (1450 MiB). Reaching 0 needs a reboot/swapoff. And it is not evidence-based: clean banked legs exist at swap 0 (spec4/8, tile32/64: max_swap_used_mib 0) AND at 2.4-3.0 GiB (A1 leg 15:1x swap 2460; the round's own lent legs 3027). The criterion refuses states that produced valid legs, including the round's own reference state (4.2 GiB at start, journal:3634). |
| M3 DRY_RUN exits 0 on a failed gate | driver:92-93 local_rc set, never used; :98 exit 0 | measured: ABORT printed, EXIT=0, and the md5 branch at :91 does exit non-zero - asymmetric. Any scripted readiness check reads a refused box as ready. |
| M4 pin covers the wrapper, not the gate | 63d6d6db6c re-pinned nothing, by design | the fail-closed behaviour can change while driver:13 still says OK. |
| M5 lent1 sha anchored in mutable JSON | runner:80-84 <- variants.json | an edit to variants.json redirects the treatment arm with no md5 anywhere noticing. |
| M6 the log is DOUBLED | driver:26-32 tees to LOG; the outer fire wrapper tees again | every line appears twice in logs/fire-speed-lent-ab-20261208.out. Harmless today, a trap for any grep -c analyzer (this is the same first-match/counting class that produced the bogus band table on 12-08). |
| M7 arm order not counterbalanced | driver:22 k2,k1,k2,k1 | drift over ~35 min loads onto the pairing (k2 legs 1,3; k1 legs 2,4). k2,k1,k1,k2 cancels first-order drift. |

DID A CLAIM JUSTIFY A CHANGE THAT WAS NOT IMPLEMENTED?
- Claim 4 -> FIX A/B/C/D in 3602732612: all four are present in the code as the journal describes. Nothing
  claimed is missing. The defects are in what the recon did not specify, not in what it asked for.
- Claim 6 -> surfaced, never fixed, and no commit claims to fix it. The recon's own wording ("unrelated but
  live abort surface") is accurate. The cost it did not foresee is the double pin that now guards the fix.
- Claim 3 -> confirmation only. The gate already had --blog/--bs at runner md5 5842b68d (runner mtime 22:24,
  before the 22:49 recon entry), so the recon confirmed the design rather than causing it. Correctly no
  change followed.
- Claim 5 -> the decision is implemented as prose only; no guard in any script.
- Net: no claim was used to justify an unimplemented change. The recon's failure is omission (M1-M3), not
  overstatement.

UNCERTAINTY
- The "clean" 170/165 s legs and the 4.2 GiB reference start come from the journal's own void analysis
  (journal:3634), not from a re-measurement by me.
- Whether swap==0 is reachable without a reboot on this box is an operator question; I measured the current
  value twice (472 MiB at 23:05, 1449 MiB at 23:07) and did not attempt to drain it.
- No driver leg, no boot, no gate run against a live leg: everything about gate behaviour on a real leg is
  read from the code and from the banked records.

FIRE-PATH RECON: PARTLY CONFIRMED - all 8 claims stand as stated; the gaps are the one-shot gate, the
swap-only criterion (which blocks the round today), the DRY_RUN false green, and an unpinned gate behind a
pinned wrapper.
