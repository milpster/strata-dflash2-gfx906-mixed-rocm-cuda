# AUDIT: harness tickets, commits ce2ce7af6d + e02479d22e (2026-12-08)

Branch fixer/castagna-p1-p5-20261202, tip e02479d22e, audited 2026-12-08.
Constraints honoured: CPU only. No GPU work, no boot, nothing touching :8009, no prod process
or socket, no kill/pkill, no push. Engine logs read with tr -d '\0'.

## Verdicts

| # | check | verdict |
|---|---|---|
| 1 | no-overwrite semantics | CONFIRMED (2 minor caveats) |
| 2 | driver default path unchanged | CONFIRMED |
| 3 | FOREIGN-TRAFFIC gate | (a,c,d,f) CONFIRMED, (b) CONFIRMED w/ citation drift, (e) PARTIAL |
| 4 | measurement semantics untouched | CONFIRMED |
| 5 | md5 gate references | CONFIRMED (1 live file, history only elsewhere) |
| 6 | commit B adjudication | CONFIRMED, 44 passed / 63 subtests / 0 failed |
| 7 | risk to next round | fit for the QUEUED round only; see blockers |

## 1. No-overwrite semantics: CONFIRMED

Per-run scheme (bench/fault-va/speed_window_20261208.sh:194-205): RUN_ID = timestamp+pid,
RUNDIR = $RECORDS/<RUN_ID>, both targets pre-checked, exit 2 if either exists.
Driver side (bench/ab-v0210/rpcprof/ab9_driver.py:455-475): refuse_existing opens with "x"
(exclusive create); FileExistsError -> SystemExit("refusing to overwrite existing record: ..."),
exit 1 before any JSON is printed. The runner then sees driver rc != 0, and the gate returns 4
(record MISSING), so the leg exits non-zero and is not banked.

Executed proof (iii): second write refused, first record {'first': True} intact. Re-run by me:
bench/fault-va/out/speed-window-20261208/.gate-proof/overwrite/ held the first file unchanged.

Caveats:
- RUN_ID is not validated. RUN_ID=. (or ..) would target the legacy flat names; the pre-check
  saves it only because those files exist. One-line guard would close it.
- speed_compare_20261209.sh and run/fillcheck_variant_20261208.sh still write flat records with
  no --refuse-existing (see check 7).

## 2. Driver default path: CONFIRMED additive

Two hunks only: +4 lines in the argparse block (:344), and the write call + new function (:443-475).
No diff line touches build_prompt, build_body, post, the timing calls (t0/wall), the requests[]
record fields, or the record dict. Default refuse_existing=False writes exactly
open(path,"w") + json.dump(indent=1) as before; the added os.makedirs is idempotent.
Only caller passing the flag: speed_window_20261208.sh:213,225. Zero other callers.

## 3. FOREIGN-TRAFFIC gate

(a) CONFIRMED, with a wording correction. The gate does NOT slice the record's
    elog_start..elog_end; it slices the BOOT log at the runner's bs/be stat snapshots
    (leg_gate.py count_done). That is correct, and the record's elog offsets are engine-log
    offsets: measured marker counts over the real Dec-08 logs:

    | log | anchored done lines |
    |---|---|
    | speed-lent1.engine.log | 0 |
    | speed-lent2.engine.log | 0 |
    | spec4/spec8/tile32/tile64 .engine.log | 0 |
    | speed-lent1-boot.log | 6 |
    | speed-lent2-boot.log | 6 |
    | speed-spec4-boot.log | 2 |
    | speed-spec8-boot.log | 4 |
    | speed-tile32/tile64-boot.log | 2 |

    Server stdout -> P_BLOG confirmed at bench/ab-v0210/rpcprof/port_ab_boot.sh:79-80
    (">>$P_BLOG 2>&1"); the boot script writes no done lines itself.

(b) CONFIRMED (anchored), citation drift. Regex rb"(?m)^\[strata\] done: " requires line
    start. My probe: "boot ok [strata] done: ..." and "plain [strata] done: y" mid-line -> 0 hits.
    Citation drift: serve/server.py:6900 is the REPO tree (sha 1809dbc6). The runner boots
    $WORK/serve -> v0215/serve (speed_window:112), where the same print is
    v0215/serve/server.py:6876 (sha b6463e7b). Same literal, one print site, once per request,
    so the gate's assumption holds for the tree actually served - the docstring cites the
    wrong tree. Fix the citation in the gate's WHY block.

(c) CONFIRMED. expected = len(rec["requests"]); the driver appends exactly one entry per fired
    request (ab9_driver.py:368-383), runs=1 for prefill/warm, 2 for tg; no in-driver retry path
    (--champs-retry default 0, not passed by the runner). A mid-loop exception writes no
    record at all -> gate rc 4 -> leg not banked.

(d) CONFIRMED. NULs stripped after the byte slice, so offsets stay raw-stream offsets.
    Probes: 400 NUL bytes before a real done line -> counted; NUL-padded foreign line -> rc 2.

(e) PARTIAL. The runner invalidates and fails the leg: sibling <record>.INVALID written, record
    bytes untouched, "FOREIGN-TRAFFIC: leg ... not banked", exit 2. The driver itself is
    gate-unaware (by design), and nothing downstream refuses an .INVALID record:
    lent_ab_evidence_20261208.py reads the record regardless, and its find_record() picks the
    NEWEST mtime across records/*/, so a later re-fire can be the one read. Enforcement is
    the exit code plus a sibling file, not an ingestion gate. Also the warm leg is fail-soft:
    speed_window:216-217 says "gate FAILED (continuing to the measured leg)".

(f) CONFIRMED. Proof run (my execution, CPU only):
    (i)   CLEAN rc=0, requests=1 done=1 range=2211..4670
    (ii)  FOREIGN-TRAFFIC rc=2, done=2 -> .INVALID (requests=1, done=2), record bytes unchanged
    (iii) second write refused, first record intact
    PROOF_RC=0

Adversarial (mine, run/a1-audit-20261208/adversarial_gate_probe.py, 13/13 PASS):
    mid-line substring ignored; NUL-padded real and foreign lines both handled; slice boundaries
    exact (line ending at bs and line starting at be both excluded); 2req/2done CLEAN; 2req/3done
    rc 2 with .INVALID counts; record untouched; missing record rc 4.
    Residual silent-pass surfaces (all one-sided, none re-creates the Dec-08 loss):
      - done < expected -> SHORT-COUNT, exit 0 (by design)
      - zero-length slice -> done=0, exit 0: a wrong --blog path or a >1 s late flush passes
      - the 1 s flush sleep before stat is a race, not a guarantee
      - .INVALID is not consulted by any reader

## 4. Measurement semantics: CONFIRMED untouched

Runner: exactly one hunk (@@ -191,25 +191,51 @@), all of it inside the leg branch.
Unchanged: arm table and pin shas, prep config rewrite, cache wipe, boot identity checks,
warm 600 s / prefill 3600 s timeouts, helper argv, stop/restore branch, verdict branch.
Fill regime: the plan carries --fill-mib "${STRATA_PROD_HELPER_FILL_MIB:-7500}" (unchanged); the
7000 regime still requires the env export at fire time, as before. No number-producing path
(post, walls, mem sampler, identity) is in the diff, so no measured value can move.

## 5. md5 gate references: CONFIRMED

Updated live gate: bench/fault-va/out/lent_ab_preflight_20261208.sh:9  WANT=ef4bb2ce...
Verified: md5sum bench/fault-va/speed_window_20261208.sh = ef4bb2cebb9489adde5d1e45e6285d85
(the file is clean in git status, so the pin matches the commit).
Old value 8993f796f8b127ed7b6ce5fdd16449aa survives only as history:
bench/fault-va/out/live-racedraw-20261204/JOURNAL-live-racedraw-20261204.md:3627 and :3630.
No live .sh/.py pins the old value. Unrelated pin, still valid and not to be confused with it:
bench/fault-va/out/run_lent_ab_driver_20261208.sh:31 pins the LAUNCHER md5
47fd88c5e854a06e71952d408479c6b1 (matches the file on disk).

## 6. Commit B: CONFIRMED

History: 43a0aa36a8 "prod: arm the prompt-re-read fix (STRATA_GEN_ANCHOR=1, gate 16384)" added
launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh (165 lines) plus its config, and
modified nothing else. It is a distinct file, not a copy: md5 07f60466... vs 47fd88c5... for the
plain launcher. Intentional. The ==7 assertion predates it (83a8000c5c, 2026-11-23).
Test now derives both set and count: PROD_LAUNCHERS at tests/mixed_gpu/test_pair_supervisor.py:741-750,
compared name-by-name at :766. The declared list matches the 8 files on disk exactly.

Run: /home/srcds/.pyenv/versions/3.11.9/bin/python3 -m pytest tests/mixed_gpu/test_pair_supervisor.py -q
     -> 44 passed, 63 subtests passed in 34.14s
(.venv has no pytest installed; used the pyenv 3.11.9 interpreter, pytest 9.0.2.)

## 7. Fit for the queued clean k1-vs-k2 round

Fit, through speed_window_20261208.sh, subject to the conditions below. Arms lent2 (control
643e8ef1, DEF_SHA) then lent1 (k1 76fdc2f4 from variants.json) both exist and verify; A,B,A,B
across boots is a sequence of independent leg firings, each now landing in its own
records/<RUN_ID>/ so n>=2 admissible legs per arm coexist and no earlier leg can be overwritten.

Blockers and gaps, in order of bite:
1. bench/fault-va/speed_compare_20261209.sh (tracked, commit d7f6bc5503; arms prev 6e2b48f4 vs
   champ 76fdc2f4) still carries the OLD leg block: flat $RECORDS, no --refuse-existing, no
   gate. It would reintroduce BOTH Dec-08 failures. It is the round after this one, not the
   queued one - but it must inherit these two hunks before it fires.
   Same for run/fillcheck_variant_20261208.sh (flat records, no gate).
2. Nothing consumes the .INVALID sibling. A leg is "not banked" only because the runner exits
   non-zero; the evidence reader still loads the record and picks the newest mtime. Add an
   .INVALID check to the evidence/ledger step, or the invalidation stays advisory.
3. One-sided gate: a zero-length or truncated slice exits 0. Make done==0 with requests>0 an
   error, and take BE after the flush is proven (or poll for the expected count, bounded).
4. The warm-leg gate failure is fail-soft; consider aborting, since a foreign client present
   during the warm leg is likely still there during the measured one.
5. Docstring citations (gate WHY block, commit message) point at serve/server.py:6900; the booted
   tree is v0215/serve/server.py:6876.
6. Hygiene: the proof script writes into the frozen evidence tree
   bench/fault-va/out/speed-window-20261208/.gate-proof/ (dot-dir, untracked); my audit artifacts
   are in run/a1-audit-20261208/. Neither touches a record path.

## Evidence hygiene

No measurement was produced here. Every number above is a log line count, a file size, a git
lookup, or a test summary from a command I ran on this box today; the marker table is a count
over existing Dec-08 logs. No fire, no boot, no :8009 request.

HARNESS TICKETS: APPROVED