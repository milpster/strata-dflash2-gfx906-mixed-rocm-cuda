# AUDIT - record-correction commits on fixer/castagna-p1-p5-20261202 (f240f40250, 39dd7708cb)

Scope: verify the two record-correction commits are TRUE, COMPLETE, and did not damage
append-only evidence or a live gate. Read-only. No GPU work, no boot, no :8009 access,
no signal, no prod state write. Evidence read 2026-12-08 22:44-22:52.
Paths relative to /mnt/srcds/Strata.

HEAD moved while auditing: the audited range is f240f40250 -> 39dd7708cb (tip at read time
22:44). At 22:50 another lane committed 3602732612 on top; the working tree also holds that
lane's uncommitted edits (armed launcher sha fill). Line numbers below are given for the
audited commit and re-checked at HEAD where they moved.

## Verdicts

| # | Check | Verdict |
|---|---|---|
| 1 | Journal append-only integrity | CONFIRMED |
| 2 | Correction content accurate + complete | CONFIRMED (one omission, one imprecision, one tense defect) |
| 3 | Launcher change comment-only and inert | CONFIRMED |
| 4 | Pin cascade + frozen baseline | CONFIRMED for the pins/baseline; **REFUTED for completeness** (two live launchers still carry the stale engine) |
| 5 | Operator report append | CONFIRMED |
| 6 | No prod/GPU interference by this lane | CONFIRMED for the edits; premise "no new boot event" is FALSE (other lane booted prod twice) |
| 7 | Surviving misleading locations | gate belief: corrected, attached; cure belief: none. Two residuals named |

## 1. Journal append-only integrity - CONFIRMED

File: bench/fault-va/out/live-racedraw-20261204/JOURNAL-live-racedraw-20261204.md

| Test | Result |
|---|---|
| pre-commit blob 39dd7708cb~1 is an exact byte prefix of the committed file | **TRUE** (867360 B -> 869609 B, delta 2249 B; old sha256 0498185d6b..., new 74d0cce1db..., blob 538304306d) |
| any existing text altered | none possible: the old file is a literal prefix of the new one |
| exactly one new entry | one header + 3 continuation lines (the file's own style; the preceding entry also has continuation lines) |
| the one diff deletion | only the previously unterminated last line (DEPLOY IS PARENT-OWNED...) re-added with its newline - the text is inside the shared prefix, unchanged |
| file ends 0x0a | TRUE (was FALSE before) |
| glued entries | none: every added segment is newline-terminated, no CRLF, no NUL |
| header form | `2026-12-08 22:3x - ` matches the file's dominant de-facto form (285 of 287 headers use `HH:Mx` placeholders, e.g. the preceding entry 21:3x), and file mtime 22:39:09 puts the write inside the 22:3x bucket. It is NOT the strict `date` form `22:39`; coarse, not false. |

Checks run: run/a1-audit-20261208/verify_journal_append_integrity.py.
Note: after 39dd7708cb another lane appended 8 lines at 22:49:54 (its own driver entry); that
is outside this commit and was not present when the prefix test ran.

## 2. Correction content - CONFIRMED, with three record defects

(a) No md5 enforcement in the launcher. TRUE. The only md5/sha token in
launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh is comment line 31. The refusal pair cited as
:84-86 is the port-8009 and two-socket check, and the numbers did not shift: 156 lines before
and after, 105 code lines byte-identical, and the pre-fix :84-86 are the same three lines.
IMPRECISION (non-blocking): "its only refusals are port 8009 and an existing socket" is loose -
the launcher also exits on "REFUSING unowned pair child" (:72), usage (:81), "Missing
executable" (:88), helper readiness (:136), second-channel socket missing (:142), plus set -e
json/greps. None is a checksum gate; the narrow claim (no md5 gate) is true.

(b) 47fd88c5 was an external pre-check that passed. TRUE. `md5sum` of the pre-commit launcher
blob f240f40250~1 is exactly 47fd88c5e854a06e71952d408479c6b1; the boot ran that file
(launcher mtime 2026-12-07 21:34:43 unchanged across the boot, per claim 3 of the boot audit),
so the recorded value matched the file that booted.

(c) Quoted values vs AUDIT-prod-boot-supervisor-fix-20261208.md - no drift:

| Value in the correction | Boot audit source | Match |
|---|---|---|
| boot 21:45:41.799 latest | claim 1 | yes |
| script mtime 21:06:46 before pid 9240 start 21:45:40 | claim 2 | yes |
| five pids 9240/9271/10223/11750/9334, start 21:45:40-43 | claim 5 | yes |
| engine sha256 76fdc2f4...46ba | claim 7 | yes |
| --stall-timeout 600 --startup-timeout 900 | claim 6, launcher:79-80 | yes |
| DONE at pair_supervisor.py:45 | claim 8 (re-read at :45, unchanged) | yes |
| 409512 absent | claim 9 | yes |
| 361 s downtime, 21:41:50 -> 21:47:51.0 | claim 10 | yes |
| boot log 239 B, no gate output | claim 3b (still 239 B) | yes |

TENSE DEFECT: "all five pids ... are still alive ... and were NEVER replaced" is present tense.
It was true at the audit (22:14) and at the write (22:39), but the generation was replaced at
22:39:59/22:43:24 by another lane's reboots (see 6). Read today the sentence is false. It needed
"at audit time (22:14)". Same sentence in the operator report (:838).

(d) Limit stated, not softened. TRUE. Journal: "this boot shows the fixed CODE IS LOADED, not
that the stall is CURED ... 192k-context ... never re-exercised ... remains UNRUN because the
operator took prod." Report: same, "load-proven-not-cured" and "UNRUN".

(e) No unproduced claim. TRUE. Every number traces to the audit. "the three short requests all
printed done:" matches Check 7 item 1 of the audit.
OMISSION (minor): the audit's claim-6 caveat that 600 s is NOT the fix (launcher unchanged
since 2026-12-07; the pre-fix 19:49:47 event already fired at 600 s) is not repeated. The entry
lists 600 only as a confirmed value and the LIMIT paragraph blocks a cure reading, so no reader
is led to "600 = fix", but the explicit warning is absent.

## 3. Launcher comment-only - CONFIRMED

| Test | Result |
|---|---|
| code lines (comments/blanks stripped) | 105 = 105, byte-identical; first-token sequence identical |
| comment lines | 51 = 51; only the 3-line 2026-11-21 provenance block changed |
| bash -n | passes for the new file and for a copy of the pre-fix blob (run/a1-audit-20261208/launcher-prefix-47fd88c5.sh) |
| md5 | 2671f06abe4f7d7dbf997f50055838d9 |
| "same length" | 156 lines both; bytes 9917 -> 10030 (+113 B, inherent to rewording a comment). No line added or removed; no flag, default or ordering moved. |
| re-exec claim | TRUE: pair_supervisor.py:341 does `Popen(["nice", ..., "bash", str(args.launcher), "--pair-child"])` inside the generation loop, and the launcher :75 execs the supervisor with `--launcher "$0"`. Each new generation re-reads the launcher from disk; a comment edit is re-read but cannot change behaviour. A running generation is untouched (no restart on a file edit). |

Checks: run/a1-audit-20261208/verify_launcher_comment_only.py.

## 4. Pin cascade - pins CONFIRMED, completeness REFUTED

| Location | Value | Live? |
|---|---|---|
| bench/fault-va/fire_gpu_stage_profile_window_20261208.sh:164 | 2671f06a... | yes (gate at :222) |
| bench/fault-va/out/run_lent_ab_driver_20261208.sh:13 at the audited commit | 2671f06a... | yes (gate at :40) |
| run/a1-audit-20261208/window-203b39ed36.sh:146 | 47fd88c5... | frozen baseline |
| journal, two audit reports, two fire logs (15:03, 15:59) | 47fd88c5... | history |

No live gate still carries the old md5. Note: commit 3602732612 (22:50) added RUNNER_MD5 at :13
and moved LAUNCHER_MD5 to :16; the journal's ":13" was correct at authoring and is now shifted.

Frozen baseline judgment: correct. window-203b39ed36.sh is byte-identical to commit 203b39ed36's
fire script (sha256 b8918b00a3..., cmp clean), so its old md5 is the regression reference for
that commit, not a live pin. If someone executes it today its gate fails closed (GATE-MISS) by
design; the file itself does not say "frozen", so add such a header when convenient.

Completeness REFUTE - two live launchers still carry the pre-fix 2026-11-21 provenance block:

| File | Stale text | Its actual BIN |
|---|---|---|
| launch-prod-anchorfix-k1-parkgain60k-ram2048-armed-20261209.sh:55-58 | engine d534e72a7369..., helper 553f3bf48219... | :62 candidate-pin-20261209-anchorfix-k1 (76fdc2f4) |
| launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh:39-42 | same block | :46 candidate-pin-20261201-upstream-ports (6e2b48f4) |

Both are live: the first is the pre-authored promotion launcher (bench/fault-va/out/
apply-window-plan-20261208.md:12 "Step 2 - the apply launcher, PRE-AUTHORED 2026-12-09";
run/promote-anchorfix-k1-20261209.py:56), the second is the readiness manifest's "anchor-armed
restore launcher" (bench/fault-va/window-readiness-manifest-20261207.sh:15). The first has an
engine-sha guard (:118-124) that blocks a wrong binary, so the risk is documentary; the second
has no guard. Both are the exact trap f240f40250 set out to remove, so per the task's rule this
is a REFUTE. docs/, runbooks, README, AGENTS.md and the preflight carry no launcher-md5 or
d534e72a statement (checked). CHAMPION.md:412 separately still says "tuple B (engine 5a699be1)"
for the prod config although its own header (:3-5) says anchorfix-k1 serves prod - adjacent
staleness, not the engine named in this check.

## 5. Operator report append - CONFIRMED

bench/fault-va/out/operator-report-20261207-autonomous-window.md: old blob 39dd7708cb~1
(96510 B, sha256 a241e050d7...) is an exact byte prefix of the 98254 B file (sha256 35d11429...);
pure addition of 1744 B; both end 0x0a; history not rewritten. Correction heading at :832.
The wrong sentence "restored through the md5-gated launcher" is still visible at :813 with the
correction attached below, not silently deleted. Checks:
run/a1-audit-20261208/verify_operator_report_append.py.

## 6. Interference - CONFIRMED for the edits, premise FALSE

The two commits are text-only (3 comment lines + 2 md5 pins + 2 append-only docs) and contain
no boot, request or signal. Write times: launcher 22:35:12, journal 22:39:09, report 22:39:44.

But prod was stopped/rebooted three times in the same window: supervisor events 22:38:15,
22:39:57, 22:43:24 ("gen 1 stopping: launcher exited"), engine logs
...-20261208-223959-2468302.log and ...-20261208-224327-2631545.log. The current state file is
generation 1, supervisor 2631544, attached 22:45:19. The 22:39:59 boot served 0 prompt
summaries before it was stopped - an identity/readiness boot, not a measurement. Attribution:
the concurrent gate-proof lane, whose files were written 22:35-22:46 (speed_window_leg_gate.py,
fire_boxspeed_*, fire_pristine_*, .gate-proof cases), which committed 4d078984b6 (22:45:43) and
3602732612 (22:50:11) and appended the journal at 22:49:54. No evidence ties a boot to the
documentation edits; the audited pids 9240/9271/10223/11750/9334 are gone.
Consequence: the commit's "no boot" line cannot be proven from files, only that the edits are
text-only; and the journal's liveness sentence (2c) is now stale.

## 7. What a reader still sees

(i) "the launcher gates the binary": the pre-correction sentences survive at journal :3636
("launcher md5 gate PASS 47fd88c5...") and :3645, and report :813; each has the correction
attached later (journal :3647-3649, report :832-838). No other artifact asserts a launcher md5
gate. A reader who stops at :3636/:3645 is misled until the next entry; that is the accepted
append-only convention, not a new trap.
(ii) "the stall is cured": nothing asserts it. LIMIT sentences are present in both files; the
launcher comment says nothing about the supervisor.

Residuals: (1) the two armed launchers in 4 (blocking per the task rule); (2) present-tense
liveness in journal :3646 and report :838; (3) "only refusals" wording in 2a;
(4) CHAMPION.md:412 engine 5a699be1 vs its own header.

RECORD CORRECTIONS: REJECTED - the two commits' own claims all verify and no evidence was
damaged, but the stale-provenance trap the commit set out to remove survives in two live
launchers, one of them the pre-authored 2026-12-09 promotion launcher
(launch-prod-anchorfix-k1-parkgain60k-ram2048-armed-20261209.sh:55-58, still "engine
d534e72a7369..." while BIN is anchorfix-k1), plus
launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh:39-42. Remedy: rewrite those two
comment blocks as f240f40250 did for the prod launcher ("the 2026-11-21 pin was d534e72a...")
and qualify the "still alive/never replaced" sentences as "at audit time 22:14". Do not touch
the current uncommitted sha fill in the armed launcher (another lane is editing it).
