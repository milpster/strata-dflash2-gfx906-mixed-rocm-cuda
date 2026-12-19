# AUDIT: harness residuals, commits e583017dae..78e87cca6b (2026-12-08)

Branch fixer/castagna-p1-p5-20261202, audited by SHA (HEAD at audit time 78e87cca6b; worktree
matched every audited file byte-for-byte). Constraints honoured: CPU only. No GPU work, no boot,
nothing touching :8009, no prod process/socket write, no signal/pkill, no push, no commit.
One engine was detected running read-only (compare_champ pin, pid 11750) and every accept test
was routed to an arm with no process, so no runner reached a network call. Engine logs read with
tr -d '\0'.

## Verdicts

| # | check | verdict |
|---|---|---|
| 1 | bite 3 fail-closed, exit codes, CLEAN condition, timeout | CONFIRMED for valid records; one claim caveat (permission-unreadable blog) |
| 2 | auditor adversarial cases | 13 PASS, 4 FAIL (malformed requests type x2, int requests, unreadable blog) |
| 3 | bite 2 really bites | CONFIRMED for the primary consumers + selectors; REFUTED repo-wide (fire_* fallback, legacy readers) |
| 4 | bites 1/4/5 refuse-existing, gate, RUN_ID accept+reject | CONFIRMED |
| 5 | no measurement drift | CONFIRMED |
| 6 | md5 pins | CONFIRMED |
| 7 | log routing | CONFIRMED |
| 8 | proof + supervisor suite | CONFIRMED (PROOF_RC=0; 44 passed, 63 subtests) |
| 9 | fit for queued k1-vs-k2 round | FIT for the speed_window round; residual R1-R4 below |

## 1. Bite 3 is fail-closed for valid records

Code path bench/fault-va/speed_window_leg_gate.py:99-186. Executed every path (probe
run/a1-audit-20261208/gate_probe_audit2.py; shipped proof also re-run, check 8).

| outcome | claimed | code | observed |
|---|---|---|---|
| record missing | 4 | :99-102 | 4 |
| record unreadable/bad JSON | 4 | :103-108 | 4 |
| requests length 0 / missing | 6 | :109-117 | 6 + .INVALID |
| boot log stat fails (missing) | 5 | :121-128 | 5 + .INVALID |
| empty slice (be<=bs) | 6 | :159-164 | 6 + .INVALID |
| truncated slice (be>size) | 6 | :153-158 | 6 + .INVALID |
| done < expected | 3 | :176-183 | 3 + .INVALID |
| done > expected | 2 | :168-175 | 2 + .INVALID |
| done == expected, non-empty in-range slice | 0 CLEAN | :159,166,185 | 0, no .INVALID |
| poll timeout (--be omitted) | INVALID | :130-143 | 3 if bytes, 6 if empty |
| permission-unreadable (stat-able) log | 5 claimed | open() raises, uncaught | 1, traceback, NO .INVALID |

Only done==expected over be>bs, be<=size reaches the CLEAN return (:159, :166, :168, :176, :185).
The truncated/short race is closed: be>size -> 6, be<=bs -> 6, done<expected -> 3.
--blog is required (:90), so it cannot be omitted; --be is optional and enters the bounded poll,
which cannot pass without the expected count (timeout -> 3 or 6).
Residual: the "every INVALID writes .INVALID" claim is true for graded outcomes, not for the
two rc-4 no-record paths or for an exception during poll/read.

## 2. Auditor adversarial cases (rc observed)

| case | rc | verdict |
|---|---|---|
| marker mid-line (prefix text) | 3 | PASS (not counted) |
| marker mid-line joined through a NUL | 3 | PASS (not counted) |
| NUL-padded real done line | 0 | PASS (counted) |
| NUL-padded foreign line | 2 | PASS (counted) |
| slice ends exactly at last byte | 0 | PASS |
| slice stops exactly before foreign line | 0 | PASS |
| bs > be | 6 | PASS |
| requests length 0 | 6 | PASS |
| requests field missing | 6 | PASS |
| requests is the string "abc" + 3 done | 0 CLEAN | FAIL (type not validated) |
| requests is a dict of 3 keys + 3 done | 0 CLEAN | FAIL (type not validated) |
| requests is an int | 1 | FAIL (traceback, no .INVALID) |
| unreadable blog (chmod 000) | 1 | FAIL (traceback, no .INVALID) |
| blog appended while gate runs | 0 | PASS (poll sees it) |
| completion split across the read boundary | 0 | PASS (counted once) |
| record elog_end past file size | 0 | PASS (gate never reads elog offsets) |
| poll timeout, bytes but no marker | 3 | PASS |
| poll timeout, zero-length log | 6 | PASS |

The string/dict cases require a hand-edited/corrupted record; ab9_driver always writes requests
as a list. The int case still fails the arm (rc 1), but leaves no .INVALID.

## 3. Bite 2: selection and consumers

Selectors (executed, run/a1-audit-20261208/selector_probe_audit2.py):
- only invalidated candidate -> select_valid None, CLI rc 2 (:53-64) PASS
- valid older run id preferred over newer invalidated run; mtime inverted both ways -> PASS
- flat valid used only when no valid run record; flat invalid refused -> PASS
- leg_record_resolve.sh parity (rc 1 on only-invalid) -> PASS
- records.load_legs skips the invalid sibling (real recovered record, n=1) -> PASS

Updated and correct: bench/ab-v0210/rpcprof/records.py:150-160; lent_ab_evidence_20261208.py
(select_valid + sys.exit); run/lent-judge-lines-20261209.py:8-14; run/window-records-20261209.py
:12-15; run/repeatability_band_20261208.py:151-157; bench/fault-va/fire_speed_compare_20261209.sh
:52-54; bench/fault-va/tg_ab.sh:566-568.

Readers that can still consume an invalidated leg:
- fire_boxspeed:165,211,307-308; fire_pristine_leg:72; fire_pristine_and_cuda:99;
  fire_gpu_stage:138. The idiom `rec=$(leg_record_resolve ...) || rec=<flat path>` returns the
  invalidated flat record when the resolver correctly fails. Reproduced: CONSUMED on a
  flat record with a .INVALID sibling.
- bench/ab-v0210/rpcprof/regress-table.py:45-57,78-86 reads `*warm*.json` by mtime, no check.
- ab9_collect.py:91-104, extract_judge.py:20-26, compare-ws2-port-ab.py:26,
  tg-window-quality-check.py:13 read flat `*.json`, no check.
These are legacy lane analyzers, not the queued speed_window evidence path, but the repo-wide
claim "an invalidated leg can no longer be consumed" is not proven.

## 4. Bites 1/4/5 executed

| test | result |
|---|---|
| RUN_ID "", ".", "..", "a/b", "a b", tab rejected on all three runners | 18/18 PASS rc 2 |
| legitimate RUN_ID reaches the normal path (engine probe) | 3/3 PASS (compare/fillcheck prev, speed_window lent2; rc 1 "engine not running", no :8009) |
| compare + fillcheck refuse an existing record before the probe | 2/2 PASS rc 2 REFUSING |
| warm gate/driver failure fails the arm; success returns 0 | PASS (leg_gate_outcome.sh:9-17) |
| shared warm+measured wiring in all three runners | PASS |
| speed_window accept wrote nothing into the evidence tree | PASS |

Refs: speed_window:198-201,214,229-233,237,247-255; compare:175-178,190,205-208,219-227;
fillcheck:167-170,182,195-198,206-214.

## 5. No measurement drift

No diff line touches an arm, ESHA, SRC_CFG, corpus/warm path, ctx, max-tokens, timeout, retry or
restore/stop/verdict. The fill lines are byte-identical parent vs child: speed/compare
`--fill-mib "${STRATA_PROD_HELPER_FILL_MIB:-7500}"`, fillcheck `--fill-mib ${FILL:-7000}`.
Only behavioural timing change: the post-response `sleep 1` is replaced by the bounded poll;
wall_s/sha/tok-s are produced inside ab9_driver from the HTTP exchange and are untouched.
`--out` moved to the per-run dir and `--refuse-existing` added; neither changes record content.
No hunk lands in a number-producing path.

## 6. Pins

| file | md5 @ SHA | worktree | claimed |
|---|---|---|---|
| speed_window_20261208.sh @c65eda9bbe | 5842b68d8d2ba922735f138f4af766b4 | same | 5842b68d... |
| speed_compare_20261209.sh @3fcd3481c5 | 388cbc7be7a2c2cea8bfee4d482f488c | same | 388cbc7b... |
| fillcheck_variant_20261208.sh @3fcd3481c5 | 8dd86a0893d233af6f500b8bab9df854 | same | 8dd86a08... |

Only live pin: bench/fault-va/out/lent_ab_preflight_20261208.sh:9 WANT=5842b68d...
ef4bb2ce... survives in my earlier audit doc and git history (c65eda9bbe changed it);
8993f796... survives in journals and the banked logs/fire-speed-lent-ab-20261208.out:2.
No live script pins either old value.

## 7. Log routing

| item | evidence |
|---|---|
| server stdout -> boot log | port_ab_boot.sh:75 `>>"$P_BLOG" 2>&1` |
| runner BLOG = boot log; P_BLOG=$BLOG | speed_window:64,143; compare:64,123; fillcheck:57,115 |
| gate reads the runner's BLOG | speed_window:229,247; compare:205,219; fillcheck:195,206 |
| supervisor marker anchored | pair_supervisor.py:45 `^\[strata\] done: ` |
| served print site | v0215/serve/server.py:6876 (repo serve/server.py:6900) |
| banked Dec-08 markers | boot logs 6/6/2/4/2/2; engine logs 0/0/0/0/0/0 |

A wrong --blog now yields 5/6/3 or a hard failure, never a pass.

## 8. Proof and supervisor suite

Shipped proof re-run: `PROOF_RC=0`, cases (i)-(xi) = 11, 35/35 assertions PASS.
`/home/srcds/.pyenv/versions/3.11.9/bin/python3 -m pytest tests/mixed_gpu/test_pair_supervisor.py -q`
-> 44 passed, 63 subtests passed, 0 failed in 37.23 s.

## 9. Fit for the queued k1-vs-k2 round

Fit for the queued speed_window round (k2 control=lent2, then k1=lent1, A,B,A,B across restarts,
>=2 valid legs per arm, records/<RUN_ID>/): RUN_ID guard, per-run dirs, refuse-existing on both
targets, warm fail-hard, measured-leg gate and the primary evidence consumers are all fail-closed.
A failed or contaminated leg exits non-zero and is marked .INVALID; a pure-invalid set makes the
reader exit non-zero; a valid older run is preferred.

Named residuals, in bite order:
- R1 (gate, low): a stat-able but unreadable boot log (or a deleted-during-poll log) raises an
  uncaught OSError -> rc 1 with NO .INVALID. The arm fails, but a later reader can still consume
  the unmarked record. Fix: catch OSError around getsize/read and write_invalid/return 5.
- R2 (bite 2, low for this round): the fire_* `|| flat` fallback resurrects an invalidated flat
  record. Not used by the queued speed_window path; must be fixed before the speed_compare /
  fillcheck round.
- R3 (bite 2, low): regress-table.py and the legacy flat-`*.json` analyzers do not check
  .INVALID. Not the queued evidence path.
- R4 (gate, low): malformed non-list `requests` can return CLEAN (string/dict of matching
  length). Not reachable from ab9_driver; add an isinstance(requests, list) guard.

None of R1-R4 is reachable in the normal queued operation (driver-written list record, own boot
log, primary consumers only). Close R1/R2 before the next (speed_compare) round.

## Artifacts

Auditor probes (CPU only, project paths): run/a1-audit-20261208/gate_probe_audit2.py,
selector_probe_audit2.py, runid_probe_audit2.sh. Temp trees under run/a1-audit-20261208/.
The shipped proof wrote only its own .gate-proof/ tree. No record, engine log or prod state was
modified. The accidental accept-probe attempt created no evidence directory (enginepid fails
before mkdir; verified). Note: three banked records (lent1, lent2, spec8-warm) were already
modified in the worktree at 19:12-19:20, before this audit (the Dec-08 re-fire); no record was
written during this audit and no .INVALID exists under the real records dir.

HARNESS RESIDUALS: APPROVED