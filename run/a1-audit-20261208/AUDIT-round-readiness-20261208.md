AUDIT round readiness - commit 3602732612 (fixer/castagna-p1-p5-20261202, fork tip)
Auditor: oracle subagent. Read-only on prod: no boot, no stop, no :8009 contact, no driver for real,
no pkill/signal, no GPU. Only DRY_RUN=1 and stub probes in run/a1-audit-20261208/. Nothing committed.

SUBJECT: 3602732612 "Lent A/B driver: two legs per arm, runner md5 gate, box-state gate, DRY_RUN proof"
Files: bench/fault-va/out/run_lent_ab_driver_20261208.sh (+81/-11, md5 4cd7bbd1d571327c547d00202b2d631b),
       bench/fault-va/out/live-racedraw-20261204/JOURNAL-live-racedraw-20261204.md (+8/-0)

VERDICT TABLE
| # | Check | Result | Evidence |
|---|-------|--------|----------|
| 1 | Arm sequence k2,k1,k2,k1, flags unchanged | CONFIRMED | driver:22,110-111; stub probe B call log |
| 2 | No record collision across repetitions | CONFIRMED | runner:198-214; same-second pid probe |
| 3 | Runner md5 gate before any prod command | CONFIRMED | driver:13,50,106; probe A exit 2, stub never invoked |
| 4 | Box-state gate thresholds | CONFIRMED (threshold judgement in 4b) | driver:20,63,75-83,107 |
| 5 | DRY_RUN=1 cannot touch prod | CONFIRMED | live run exit 0, records/sockets byte-identical |
| 6 | Residual (post-start contamination) | STATE ONLY - real gap, not fixed | see 6 |
| 7 | Journal entry | CONFIRMED (2 nits) | git diff +8/-0, 0x0a tail, line refs all correct |
| 8 | No drift, no stray files | CONFIRMED | git show --name-only 2 files |
| 9 | Four-leg wall clock | 20 min clean / 36 min banked worst | logs/fire-speed-lent-ab-20261208.out timestamps |

1. ARM SEQUENCE - CONFIRMED
- driver:22 LEG_LIST="lent2 lent1 lent2 lent1"; loop driver:110-111 over $LEG_LIST with LEG counter.
- Probe B (matching-md5 stub, run/a1-audit-20261208/probeB.calls) shows exactly 20 calls in this order:
  prep,boot,leg,stop,verdict x lent2, lent1, lent2, lent1. Exit 0.
- Control = lent2 (643e8ef1...) and treatment = lent1 (76fdc2f4...) are fixed by the runner's arm table,
  not the driver; the driver's arm strings are unchanged from the pre-commit blob (diff hunks only add
  the LEG counter and `| exit $?` wiring).
- Byte-identical parameters: the commit does NOT touch speed_window_20261208.sh (git show --name-only = 2
  files; runner md5 5842b68d == the pin == the previously approved build in
  run/a1-audit-20261208/AUDIT-harness-residuals-20261208.md:129). Therefore per-leg flags
  (--ctx 11064 warm / 442851 prefill, --max-tokens 16 / 512, corpus, timeout 600 / 3600) and fill
  7000 (driver:19 STRATA_PROD_HELPER_FILL_MIB, unchanged line) are identical by construction.
- Retry/restore: probe C injected one failure on leg lent2 -> sequence prep,boot,leg,stop, prep,boot,leg,
  stop,verdict, i.e. one cold retry from prep, then the round continued (exit 0). restore_prod (driver:34-46)
  is reachable only on the double failure (driver:118-121); this audit did NOT execute it (it runs
  stop-prod.sh and the launcher = prod commands). Static diff: behaviour preserved, plus `return 0` and
  quoting of "$LAUNCHER" (previously unquoted -> a launcher path with spaces would have broken restore;
  this is a fix, not a drift).

2. RECORD COLLISION - CONFIRMED (the decisive check)
- Record path is minted by the RUNNER, not the driver: speed_window_20261208.sh:198
  RUN_ID=${RUN_ID-$(date +%Y%m%dT%H%M%S)-$$}; :208 RUNDIR="$RECORDS/$RUN_ID"; :213-215 the refuse-existing
  loop only tests "$RUNDIR/$KEY-warm.json" and "$RUNDIR/$KEY.json" (KEY=speed-<arm>-pp80k).
- The driver calls `bash "$RUNNER" leg $arm` (driver:26-32) = a NEW bash process per leg, so $$ is that
  process's pid. Proven: two invocations inside one wall-clock second gave
  20261208T225521-3186413 and 20261208T225521-3186415 (probe_runid_same_second.sh), distinct from the
  parent pid 3186404.
- Same-second collision would need the same second AND the same pid; two sequential processes cannot share
  a pid inside one second (pid reuse requires a wrap of the 4M-range pid space). Across the round the legs
  are minutes apart anyway. So leg 3 (second lent2) writes records/<new RUN_ID>/, never the leg-1 dir:
  no overwrite, no spurious "record already exists".
- The legacy flat records (records/speed-lent2-...-pp80k.json, 12 files, from the pre-RUN_ID era) are not
  in any RUNDIR, so they do not trip the refuse loop either.
- Residual hazard (not a refutation): the driver never unsets RUN_ID, so an exported RUN_ID in the
  operator's shell would pin all four legs to one RUNDIR; leg 3 would then fail closed with
  "REFUSING: record already exists" (exit 2) - an abort, never an overwrite. One-line fix if wanted:
  `unset RUN_ID` next to the env export.
- DRY_RUN preview prints "...-1..4" suffixes, which are NOT the real ids (real = date+pid). Cosmetic only;
  the driver's own comment (:93-95) says so.

3. RUNNER FINGERPRINT GATE - CONFIRMED
- driver:13 RUNNER_MD5=5842b68d8d2ba922735f138f4af766b4; `md5sum bench/fault-va/speed_window_20261208.sh`
  = 5842b68d8d2ba922735f138f4af766b4 (exact match).
- Enforcement order: the file's first executable statements are cd (:8), constants, `export` (:19), function
  definitions; the first side-effecting call is runner_md5_check at :106, then box_state_gate :107, then the
  loop :110. stop/prep/boot/leg/verdict exist only inside step() and cannot run before :110. restore_prod
  is only called from the double-failure branch.
- Probe A (RUNNER=stub, RUNNER_MD5=deadbeef...): prints expected+actual, EXIT=2, and the stub's call log
  is empty - no prep/boot/leg/stop was even attempted. `exit $?` after the `||` yields the function's 2.
- MAINTENANCE HAZARD (real, benign direction): the pin now lives twice - bench/fault-va/out/
  lent_ab_preflight_20261208.sh:9 (WANT=5842b68d...) and driver:13. No test, no shared file, no generation
  step ties them (grep: no code references the other; the only other hit is the journal). Failure mode:
  the runner is edited and one file is re-pinned -> the two gates disagree. If the DRIVER is stale, the round
  aborts after the operator has already opened the window (no prod harm, lost window). If the PREFLIGHT is
  stale, the preflight refuses before the window (also safe). The dangerous direction is only "both re-pinned
  by hand without review", which no check can prevent. Cheap mitigation: driver sources a single pin file
  (or a 3-line test asserting the two literals are equal).

4. BOX-STATE GATE - CONFIRMED as implemented; threshold judgement below
- driver:20 MEMAVAIL_MIN_MIB=13312; :63-86 gate; :75 <13312 -> abort with shortfall; :80 swap>0 -> abort;
  :84 PASS. No override variable, no retry, no sleep. Enforced at :107, before the first prep/boot/prep.
  Unreadable /proc/meminfo -> return 3 -> abort.
- Live evidence: today 22:54 the gate printed
  "MemAvailable 20291 MiB (19 GiB) | swap in use 1450 MiB of 98303 MiB" then aborted on swap, exit path
  correct. The 2026-12-08 voided-window start state (logs/fire-speed-lent-ab-20261208.out:8-9, journal:3634)
  was 11 GiB available + 4.2 GiB swap -> now refused on BOTH conditions. That is the state that voided
  the window, so the gate does the job it was written for.
4b. THRESHOLD JUDGEMENT - 13312 is a START-state threshold and must not be read as a leg guarantee
- Known-good banked legs (swap in use 0, 2026-12-08 reference window, records/*.json mem.min_avail_mib):
  spec4 12829, spec8 13137, tile32 12764, tile64 12818 (measured prefill legs); warm legs 14236-14769.
  ALL FOUR clean measured legs sit BELOW 13312. So 13312 evaluated mid-leg would reject every clean
  reference leg - it is only admissible because it runs before boot, when the engine is not yet resident.
- Admit-direction check: clean warm-leg minima are 14236-14769 with the engine already up, so a clean
  start-of-round reading is >= ~14.2 GiB -> 13312 admits a clean round with ~0.9-1.4 GiB margin. A clean
  prod-up start that reads 13.0 GiB (e.g. the game running, 3-5 GiB system RAM) would be refused: a false
  negative, i.e. the safe direction, but it is a real possibility and the operator should not treat a
  refusal as proof of contamination.
- No banked clean start ever read below 13312 MiB with swap 0; no banked contaminated start is admitted
  (both known bad starts were swap>0 AND avail<13312). Threshold is defensible.
- Naming caveat: a round admitted at exactly 13.4 GiB will still run its measured leg at ~12.8 GiB (normal,
  see spec4). The gate cannot and does not promise the leg-time floor.

5. DRY_RUN=1 - CONFIRMED
- Branch driver:89-98, before every prod-capable statement; ends `exit 0` at :98. When DRY_RUN is unset
  ${DRY_RUN:-0} != 1, block skipped, default path unchanged (probe B and C ran the real loop without it).
- Live run: EXIT=0. Snapshot before/after: records dir listing md5 identical (7d423bf2...),
  run/*.sock listing md5 identical (4962c674...), 0 files newer than 5 min under records/. No record,
  no socket, no log append (say/echo only; tee lives in step()).
- Nit: when the box gate FAILS the dry run still exits 0 (it prints ABORT but returns success) because of
  `box_state_gate || local_rc=$?` at :93 and never uses local_rc. For a human that is fine; for a scripted
  "is the box ready" check it advertises ready. One line: `exit $local_rc` (or a READY/NOT READY line).

6. WHAT THE GATE STILL CANNOT CATCH - stated, not fixed
- It is a ONE-SHOT pre-boot admission test. Contamination that develops after :107 is invisible to it:
  swap growth, memory pressure, foreign HTTP traffic, a game/browser starting, VRAM starvation, thermal
  drift. Nothing re-checks between leg 1 and leg 4 (driver:110 loop has no gate call).
- Covered by the already-approved machinery: foreign traffic DURING a leg is caught by
  speed_window_leg_gate.py (done-line count over the boot-log byte slice: done>expected -> INVALID
  foreign-traffic, exit 2; empty/truncated/unreadable -> INVALID; .INVALID sibling written) and the warm
  leg now fails the arm hard (runner:219 leg_require_ok "warm"). That is the class that ruined the 12-08
  window (4 foreign serve lines inside the leg ranges) and it would be caught now.
- Still slips through:
  a) swap/memory-only contamination with no foreign requests - a leg can bank at max_swap_used_mib 3027
     (exactly what the 12-08 lent legs recorded) with no INVALID marker; the numbers are recorded but
     nothing enforces a bound.
  b) foreign requests that never produce "[strata] done:" (rejected, aborted, timed out) - no done line,
     no gate trip.
  c) non-HTTP load (game, browser, another GPU job) - shows up only as a slower wall_s / lower tps.
  d) contamination between arms, e.g. leg 1 clean and leg 3 dirty; only the per-leg gate can see the
     traffic part of that, nothing sees the memory part.
  e) operator-side: an exported RUN_ID (see 2) aborts mid-round rather than corrupting records.
- Cheapest real improvement (not applied): call box_state_gate before each leg (1 s, no prod action).

7. JOURNAL - CONFIRMED, two nits
- Append-only: diff is +8/-0 at the file tail; grep '^2026-12-08 22:49 - RECON' = 1 occurrence; file ends
  0x0a (xxd tail = 0a). Prefix byte-identical to the pre-commit blob.
- Header format "2026-12-08 22:49 - " matches the file's existing convention; commit time 22:50:11 is
  1 min later, consistent with a date-generated header.
- Content: every file:line reference checks out - :13 pin, :20 threshold, :22 LEG_LIST, :63 gate, :89 dry
  run, :91 dry-run md5, :106 ordering, :110-111 loop.
- fire_speed_compare_20261209.sh claim CONFIRMED: bench/fault-va/fire_speed_compare_20261209.sh:2-3,35 runs
  "prev 1 / champ 1 / prev 2 / champ 2" = champion-vs-previous-prod, wrong arms for k1-vs-k2.
- "REGIME UNCHANGED" CONFIRMED (same arms, order, fill 7000, corpus; only repeated twice).
- Nit 1: "today's box MemAvailable ~14.5 GiB" is not reproducible now (20291 MiB at 22:54); the swap figure
  matches (1452 vs 1450). Plausible at a different minute; unverifiable, harmless.
- Nit 2: the entry does not name the residual of 6 (one-shot gate) - a reader could take "FIX C" as covering
  the whole round.

8. NO DRIFT / NO STRAY FILES - CONFIRMED
- git show --name-only 3602732612 = exactly the 2 files. No .proof-*, no stub, no temp dir in the commit.
- bench/fault-va/out/tmpj4r__dp5 and .../speed-window-20261208/.gate-proof are pre-existing and gitignored
  (bench/fault-va/.gitignore:3 out/); the repo-root untracked "argparse" is a 140 KB PostScript file,
  unrelated to this commit.
- No semantics changed beyond the addition: fill 7000, arms, order, retry, restore all as before; the
  runner (which owns ctx/max-tokens/corpus/timeouts) is untouched and md5-pinned.

9. FOUR-LEG WALL CLOCK (measured, not estimated)
Source: logs/fire-speed-lent-ab-20261208.out step timestamps (the 12-08 window, swap-contaminated).
| step | lent2 | lent1 | note |
|------|-------|-------|------|
| prep | 1 s | 1 s | |
| boot | 65 s | 65 s | launcher + identity/config sha checks |
| leg  | 451 s | 442 s | warm 25.9/23.7 s + measured 425.0/417.8 s + gates |
| stop | 3 s | 3 s | |
| verdict | 0 s | 0 s | |
| arm total | 520 s (8:40) | 510 s (8:30) | |
Two arms = 1030 s = 17 min 10 s. Four legs at the same rate = ~2060 s = 34 min 20 s.
Clean reference: the frozen clean lent legs are 170 s / 165 s (journal:3634; consistent with the
same-day clean spec/tile measured legs 169.5-193.0 s) -> arm ~263 s -> four legs ~1052 s = 17 min 32 s.
Preflight (separate script, one completion POST) = 58 s measured; prod stop + quiet check ~20-25 s
(AGENTS.md stop-all discipline).
=> EXPECTED 19-20 min clean, 35-36 min if the legs regress to the 12-08 contaminated rate.
=> Operator should approve a 45 min production-down window (36 min worst banked + one allowed retry
   would exceed it: a retry adds one arm, i.e. +4.5-8.7 min).

RESIDUALS (none blocking; listed for the operator, not fixed here)
| R1 | box-state gate is one-shot; no per-leg re-check (1 s fix) | medium |
| R2 | memory/swap-only contamination still banks as valid (only recorded) | medium |
| R3 | DRY_RUN exits 0 when the gate fails (scripted ready-check misreads it) | low |
| R4 | pin duplicated in preflight:9 and driver:13 with no tie | low |
| R5 | exported RUN_ID would pin all legs to one dir (aborts, no overwrite) | low |

AS OF NOW: the box FAILS the gate (swap in use 1450 MiB). The round cannot start until swap is cleared;
this is by design, and the gate says so with numbers.

ROUND READINESS: APPROVED
