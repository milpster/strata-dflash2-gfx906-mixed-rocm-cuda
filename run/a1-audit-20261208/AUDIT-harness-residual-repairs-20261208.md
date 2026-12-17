# AUDIT: harness residual repairs R1-R4 (2026-12-08)

Subject: commits 1a77c5587c (R1+R4), 1be48d0aaf (R2), f0a3de293d (R3), 4d078984b6 (proof)
on fixer/castagna-p1-p5-20261202. Audited by SHA at 4d078984b6. Constraints honoured:
CPU only, no GPU work, no boot, nothing touching :8009 (not even a health check), no prod
process/socket/state write, no signal/pkill, no commit/push. Banked logs read with tr -d '\0'
where used. Probes and fixtures under run/a1-audit-20261208/; no banked record was written
(the records + env files already modified in the worktree are 19:03-19:20, before this audit).

## Verdicts

| # | check | verdict |
|---|---|---|
| 1 | R1 closed: unreadable / deleted / dangling / truncated blog | CONFIRMED (one new low residual R5, record-side) |
| 2 | R4 closed, no over-rejection of legitimate records | CONFIRMED |
| 3 | R2 happy path intact, LEG_RC=1 cannot poison success | CONFIRMED (legacy process exit stays non-record-based, by design) |
| 4 | R3 output identical on real records, invalidated leg skipped | CONFIRMED |
| 5 | no measurement drift | CONFIRMED |
| 6 | pins | CONFIRMED |
| 7 | auditor adversarial cases | 7/7 PASS |
| 8 | shipped proof + supervisor suite | PROOF_RC=0, 44/44; pytest 44 passed 36.64 s |
| 9 | fit for the queued k2/k1 A,B,A,B round | FIT; residuals named below |

## 1. R1 - every boot-log read failure is caught

Gate code: bench/fault-va/speed_window_leg_gate.py:135-142 (unreadable -> rc 5 + .INVALID),
:148 initial stat, :159-162 poll stat+count, :179 size refresh, :196 final count. Every
getsize/read/seek on the blog is reached through one of those wrapped calls; count_done's
open/seek/read (gate:77-82) cannot be reached unwrapped.

Probe run/a1-audit-20261208/r1_r4_gate_probe_20261208.py (output .out; RC=1 only because the
two EDGE rows below are tracebacks):

| case | rc | .INVALID | traceback |
|---|---|---|---|
| chmod 000 boot log (stat-able, unreadable) | 5 | yes (unreadable-blog) | no |
| dangling symlink blog | 5 | yes | no |
| symlink to a valid blog | 0 CLEAN | no | no |
| log deleted between getsize and read (fixed slice) | 5 | yes | no |
| log deleted during the poll | 5 | yes | no |
| log truncated between getsize and read | 3 | yes (missing-completions) | no |
| blog path is a directory | 5 | yes | no |
| negative --bs (seek EINVAL) | 5 | yes | no |

New residual R5 (pre-existing, not introduced by these commits, low): a record whose JSON is
a scalar/list (not an object) escapes at gate:109 rec.get(...) with AttributeError, rc 1, no
.INVALID (probe rows "EDGE record JSON is a list/string"). ab9_driver always writes an
object, so it is hand-corruption only; same class as R1 but on the record side. The only
other unguarded open is write_invalid's marker write (gate:98-100): if the record directory
is unwritable the marker cannot be written at all - inherent.

## 2. R4 - schema validated, legitimate records untouched

Guard gate:111-133. Results (same probe):

| requests value | rc | marker reason | traceback |
|---|---|---|---|
| list of 3 dicts | 0 CLEAN | - | no |
| list of dicts with extra keys | 0 CLEAN | - | no |
| list of 2 dicts + 2 matching done lines | 0 CLEAN | - | no |
| "abc" | 6 | malformed-requests | no |
| dict of 3 keys (previously CLEAN) | 6 | malformed-requests | no |
| int 3 (previously rc 1 traceback) | 6 | malformed-requests | no |
| list with one non-dict element | 6 | malformed-requests | no |
| list of lists | 6 | malformed-requests | no |
| absent | 6 | no-requests | no |
| null | 6 | no-requests ("carries no 'requests' field") | no |
| [] | 6 | no-requests ("0 requests") | no |

Marker payload carries record/arm/leg/reason/verdict/blog/range; requests+done_lines are 0
on schema paths (cosmetic only). No legitimate shape is rejected.

## 3. R2 - flat fallback gone, happy path unchanged, no LEG_RC poison

No "|| <flat path>" fallback remains (grep bench/fault-va/*.sh; only "|| rec=\"\""). The
resolver fixture (r3_analyzer_compare_20261208.out, "R2 resolver evidence") returns the valid
run-scoped record, then the flat valid record, and REFUSED when all candidates are invalid.

| script | happy path (valid record) | failure path (no valid record) |
|---|---|---|
| fire_pristine_leg:75-88 | resolver rc 0, same "[ -f \"$rec\" ]" numbers block | prints "MISSING or INVALID leg record <path>", no numbers; analyzer repeatability_band skips .INVALID; records.py filters |
| fire_pristine_and_cuda:102-115 | identical | same |
| fire_boxspeed:168-184, 217-219, 316-319 | resolver rc 0 -> class_guard unchanged | judge prints MISSING/INVALID; run_leg returns 1 -> CLASS=0; ANALYZER 3 exits 2 before printing invalidated evidence |
| fire_gpu_stage:138, 569-577, 797 | "_rec=$(rec_of)" succeeds, same print; non-TEXTS_DIR path untouched | "FAIL: leg record INVALID or MISSING" + LEG_RC=1; banked branch aborts exit 2 |

LEG_RC=1 cannot poison a successful run: run_leg sets LEG_RC=$? from the driver and only
overrides it to 1 when rec_of fails; the script exits on RESTORED (tail:
"[ \"$RESTORED\" = 1 ] && exit 0 || exit 1"), and LEG_RC only feeds the analyzer's leg-rc
column. All four scripts use "set -uo pipefail" (no -e), so a failed leg does not abort the
window - intended. Caveat, stated plainly: these four legacy scripts do not exit non-zero on
a missing record at process level (boxspeed does via ANALYZER 3); the queued speed_window
runner, where that matters, was already confirmed fail-closed in the previous audit.

## 4. R3 - evidence unchanged on real records

Old blobs from f0a3de293d^ run against copies of REAL banked records
(run/a1-audit-20261208/analyzer-fixtures-20261208/; output r3_analyzer_compare_20261208.out):

| analyzer | real input | old vs new |
|---|---|---|
| extract_judge.py | ab9/{A,B,D,E}-warm.json | identical; with B-warm.json.INVALID new prints 0 B lines, old prints 1 |
| compare-ws2-port-ab.py | ws2-port-ab/PORT-B-pp8k.json | identical (both rc 1: "expected exactly 2 arms", pre-existing); with .INVALID new reports 0 leg records and no numbers |
| tg-window-quality-check.py | ws2-port-ab/PORT-B-pp8k.json | identical; with .INVALID compares 0 |
| regress-table.py | global scan (94 lines) | identical |
| ab9_collect.py | ab9 warm records | rc 0 both, written tsv/md identical; fixture yields rows=0 (warm-only), so the skip is wired but not observable there |

The inserted code is only "if is_invalidated(path): continue" before the existing read
(ab9_collect:97, compare:30, extract_judge:28, regress-table:54/86, tg:17), so output for a
valid record cannot change. Records lacking a field (requests/mem/wall_s removed) behave
identically old vs new (rc 1, same header, no new crash). No REFUTE.

## 5. Measurement drift

Diff 1a77c5587c^..4d078984b6 (199+/28-): no changed line matches
fill|ctx|corpus|timeout|retry|restore|--arm|max-token|sleep|warm|ESHA|SRC_CFG; no multi-digit
parameter changed in the fire_* hunks (only record paths and message text). Arms, fill 7000,
corpus, context, timeouts, retries and restore paths are byte-identical.

## 6. Pins

| item | evidence |
|---|---|
| gate md5 now | a2edaa7d515746760c9261184714b02f |
| pre-commit gate | ecf61b75f878f6f3b2c9bc98b36c08f9 (1a77c5587c^) |
| live pin of ecf61b75 | none (repo-wide grep: 0 hits) |
| gate referenced by path only | speed_window:210, speed_compare:187, run/fillcheck:179 |
| proof / edited fire scripts pinned by md5 | none (grep for md5 literals near fire/proof: only the runner pin) |
| live runner pin | bench/fault-va/out/lent_ab_preflight_20261208.sh:9 WANT=5842b68d8d2ba922735f138f4af766b4 = actual md5 of speed_window_20261208.sh |

## 7. Auditor adversarial cases (7/7 PASS)

Probe run/a1-audit-20261208/adversarial_residuals_20261208.py and
adversarial_lower_symlink_followup_20261208.py:

| case | result |
|---|---|
| log truncated mid-read during the poll | rc 6 + marker, no traceback |
| lowercase .invalid sibling | gate CLEANs, both readers consume: only exact .INVALID is the contract, gate and readers agree |
| marker written a second time (stale marker present) | rc 3, marker rewritten as valid JSON |
| record path is a symlink | marker written beside the symlink path (not the target); select_valid + resolver both refuse |
| valid record replaces one that has .INVALID | readers still refuse (fail-closed) |
| gate CLEAN on a record with a stale marker | rc 0, stale marker kept -> reader still refuses (fail-closed; records are refuse-existing per run so it does not occur in the queued path) |

## 8. Proof and suite (re-run by this audit)

| run | result |
|---|---|
| python3 bench/fault-va/speed_window_gate_proof_20261208.py | PROOF_RC=0, 44 PASS assertions, cases (i)-(xv) all pass (output proof_rerun_20261208.out) |
| python3 -m pytest tests/mixed_gpu/test_pair_supervisor.py -q | 44 passed in 36.64 s |

## 9. Fit for the queued k2/k1 A,B,A,B round

Yes, the harness is fail-closed end to end for the queued speed_window round: the leg gate
marks every bad leg (missing/unreadable/truncated/empty/foreign/missing-completions/schema),
the resolver and leg_records refuse an invalidated record, the runners refuse-existing and
gate per run, and after these commits the fire_* readers and the legacy flat-json analyzers
can no longer reach an invalidated leg. Nothing in the queued evidence path consumes
.INVALID-sibling records.

Still missing / named, none blocking this round:
- R5 (new, low): gate crashes rc 1 with no marker if the record JSON is not an object
  (hand-corruption only; add an isinstance(rec, dict) guard before rec.get).
- A gate CLEAN does not clear a stale .INVALID marker; a record cleaned in place stays
  refused (safe direction; the per-run refuse-existing layout avoids it).
- The unreadable-record path (rc 4) writes no marker by design (no record to mark).
- Legacy fire_* scripts (pristine/gpu_stage) still exit on RESTORED, not on the record; the
  refusal is at the report level. boxspeed's ANALYZER 3 does exit 2.

HARNESS RESIDUAL REPAIRS: APPROVED