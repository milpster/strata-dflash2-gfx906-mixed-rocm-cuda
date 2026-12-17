AUDIT - R5 gate rejects a non-object record (commit 63d6d6db6c)
date 2026-12-08  auditor oracle (verification subagent)  scope: commit 63d6d6db6c only
constraints: CPU only; no GPU, no boots, no :8009, no prod/socket/state writes, no signals,
no driver run, no commit/push. Working copies were NOT modified (another lane edits them).

Reviewed blobs (md5 match the claimed values)
  gate   63d6d6db6c:bench/fault-va/speed_window_leg_gate.py           546e2921502810fc8bd51f8cac09fe0b OK
  proof  63d6d6db6c:bench/fault-va/speed_window_gate_proof_20261208.py f0bfd82ddaf1ee4943e9ead1ff95ffeb OK
  working copies had the same md5 at audit start (23:0x), so the snapshot == the lane's base.

Method: commit blobs materialized into run/a1-audit-20261208/r5-snapshot (symlink tree,
proof/gate from the commit) so a concurrent edit cannot contaminate the re-run.
Scripts: run/a1-audit-20261208/{r5_build_snapshot_20261208.sh,r5_gate_probe_20261208.py,
r5_depth_sweep_20261208.py}. Output: run/a1-audit-20261208/{r5-proof-rerun.out,r5-probe-cases/}.

Results
| # | check | verdict | evidence |
|---|-------|---------|----------|
| 1 | guard before any record access | CONFIRMED | whole-file scan: only record accesses are 88-89 (isinstance-guarded in write_invalid), 136 (after guard 128), 149 (after guard 128). No rec.get/rec[...] in the read path, name/arm derivation, or schema helpers before 128. |
| 2 | all three shapes + my own | CONFIRMED | proof (xvi) scalar/list/null -> rc6, marker, "record JSON is str/list/NoneType, not an object", no traceback. My probes: true/false -> "bool"; 7 -> "int"; 42.5 -> "float"; nested list depth 50/100/500/900 -> "list"; UTF-8 odd string (e-acute, CJK, emoji, tab, NUL) -> "str". All rc6 + marker. |
| 3 | no over-rejection | CONFIRMED | valid object -> rc0 CLEAN, no marker; object + unknown keys -> CLEAN; requests list of dicts with extra keys -> CLEAN; requests absent -> rc6 "carries no 'requests' field"; requests null -> same; requests [] -> rc6 "carries 0 requests"; all marked, no traceback. |
| 4 | marker validity | CONFIRMED | marker parses as JSON: record(abspath), arm=null, leg=null, reason="malformed-record", requests=0, done_lines=0, blog(abspath), blog_range, verdict="INVALID". leg_records.select_valid -> None; CLI -> rc2; leg_record_resolve.sh -> REFUSED; no crash. Other approved readers use existence-only is_invalidated (regress-table.py:20, extract_judge.py:15). |
| 5 | one-way marker | CONFIRMED | gate has no remove/unlink/rename (only open read/write); pre-existing marker is byte-identical after a CLEAN, resolver still REFUSED (proof (xx) + my probe). Only marker deletion anywhere is the proof's own temp fixture (proof:328). Cannot block a legitimate future record: records are per-run records/<RUN_ID>/<name> and the runners refuse to overwrite an existing record (proof iii, xi), so a new measurement takes a new path; a same-RUN_ID re-fire or a legacy flat path stays refused until manual removal - documented, deliberate, safe direction. |
| 6 | proof integrity | CONFIRMED | my re-run: PROOF_RC=0, 49 assertions (49 PASS / 0 FAIL). Diff is +49/-0, pure insertion after line 348: (xvi) at 349-371, (xix) 373-377, (xx) 379-396, each asserting what is claimed (rc6+marker+type name+no "not an object" traceback / CLEAN / gate rc0 + marker kept + resolver REFUSED). No earlier assertion line changed, so nothing was weakened (the 49 PASS lines were not trusted). |
| 7 | scope and pins | CONFIRMED | exactly 2 files: gate +35/-2 (the 2 deletions are the old unguarded rec.get("arm")/rec.get("leg") lines), proof +49/-0. No measurement parameter touched (comments, one guard, new proof cases only). Live pins: NONE. Old md5 a2edaa7d occurs only as a historical row in run/a1-audit-20261208/AUDIT-harness-residual-repairs-20261208.md:123 (a report, not a check); c2008ad8 occurs nowhere in the tree. Consumers reference the gate by path only (speed_window_20261208.sh:210, speed_compare_20261209.sh:187, run/fillcheck_variant_20261208.sh:179). |
| 8 | residual unmarked exits | REFUTED (residual remains) | see below |

Residual (check 8) - measured
| record shape | rc | marker | traceback |
|---|---|---|---|
| truncated/partial JSON | 4 | no | no ("cannot read record ... cannot be banked") |
| missing file | 4 | no (by design, nothing to grade) | no |
| record path is a directory | 4 | no | no |
| invalid UTF-8 bytes | 1 | no | yes (UnicodeDecodeError) |
| JSON nesting ~>1000 (list or object) | 1 | no | yes (RecursionError; depth 900 is fine rc6) |
| UTF-8 BOM object | 4 | no | no |

So R5 closes the stated case (well-formed scalar/list/null) but "no malformed record gives an
unmarked exit" is not yet true: invalid UTF-8 and pathological nesting still exit rc1 with a
traceback and no .INVALID. These paths exist identically at 63d6d6db6c^ (pre-existing, not a
regression), the driver's writer cannot emit them (ASCII json.dump, shallow), and every nonzero
gate rc fails the arm via leg_gate_outcome.sh, so no bad evidence is banked - the harm is a
missing marker/readable reason only. Follow-up ticket (out of R5 scope): widen the except at
gate:121 to (OSError, ValueError, RecursionError) and mark an existing-but-unparseable record
with its own reason (e.g. unparseable-record) instead of rc4-with-no-marker.

Minor, non-blocking: proof docstring Cases list (lines 9-21) was not updated with xvi/xix/xx.

Verdict: the commit does exactly what it claims, the proof is honest and reproduces, scope and
pins are clean, and the one-way semantics are correct and documented.

R5 GATE FIX: APPROVED
