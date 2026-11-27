# Review: tg_ab practical 240k/1024 @ 3fc2bcddbe — diff-focused, CPU-only

Subject: `3fc2bcddbec59fe60fa038e6b50cda7f559a9df5`, on-disk == HEAD, exactly the five owned files
(`tg_ab.sh`, `diag_boot.sh`, `build_alt58k_corpus.py`, `test_tg_ab.sh`, `fixtures/tg_ab_stub_boot.sh`).
`tg_ab.sh` sha256 `da0ac7fd…`. Diff `8621799..3fc2bcd`. No GPU, no boot, no signals, no build.
All checks under `bench/fault-va/out/review-tg-ab/`.

## Verdict: BLOCK

The parity gate, ctx plumbing, default path and status contract are correct and re-derived below.
One claim (writer 3) and one focus item (d) are false: the nan/inf detection cannot see the
non-finite path it exists for, so a poisoned leg can be accepted as a valid rate and the run can
report COMPLETE.

### B1 (blocker) — non-finite detection is judge-line-only

- `tg_ab.sh:561` rejects only a judge line containing `nan`/`inf`.
- The judge line is printed at `generate.cpp:23954` from guarded finite arithmetic
  (`prompt_ms > 0 ? … : 0.0`, same for decode), so a non-finite logit never puts nan/inf there.
- The non-finite marker IS in the same engine-log window: `generate.cpp:15528` prints
  `strata serve: non-finite logits (#879) …` to stderr, but the nanos check looks only at the
  `strata serve: prompt` line, so the window can hold the marker and still be accepted.
- #879 in the server (`v0215/serve/server.py:6691-6708`): at n==0 it retries once silently
  ("sending the request again once"); at n>0 it ends the reply as "length" and prints
  `[strata] … non-finite after N tokens (#879)` to server stdout (the boot log, verified to carry
  `[strata]` lines) — a second place the harness never reads.
- Consequence: a read that produced >=128 tokens before the poison is accepted; STATUS can read
  COMPLETE; and the "never retried" sentence at `tg_ab.sh:910` is inaccurate (the server retries
  once at n==0). This is precisely the new-defect class practical mode exists to surface.

Minimum repair (owner):
1. In the same `$window`, also count `non-finite logits` (and `nonfinite`) and reject the read
   with a named non-finite reason; cross-check `<bootdir>/logs/*-boot.log` for
   `sending the request again once` to flag the n==0 server retry; make the run INCOMPLETE (exit 3).
2. Add a stub scenario: a normal judge line plus a non-finite server line, asserting exit 3 and the
   leg excluded; include the n==0 retry line.
3. Fix the "never retried" wording: the harness does not retry; the server may retry once.

## Verified (claims 1, 2, 4, 5, 6)

| claim | check | exit | result |
|---|---|---|---|
| 240k corpus deterministic | rebuild x2 in memory + compare disk | 0 | 1,325,120 B; seed 1730 sha `4ca0c806…6a1775`, 1731 `b1a14734…fd3c8f25`; disk match; 58k longgen unchanged |
| instruction head / filler | head bytes | 0 | `[champs work=alt58k-240k pair=0 ctx=1325120]` + "item 400"; body stream identical to 58k |
| ctx plumbing | `diag_boot --dry-run --corpus-ctx 1325120 --corpus-name alt58k-240k` | 0 | driver `--ctx 1325120 --prompt-file …ctx1325120.bin`; name and driver ctx consistent |
| default untouched | `diag_boot --dry-run`, no corpus flags | 0 | `alt58k-seed1730/1731.ctx323200.bin`, `--ctx 323200` |
| practical dry | `tg_ab --practical --dry-run` | 0 | 4 commands, `--reads 1`, `--max-tokens 1024`, `--corpus-ctx 1325120`; parity ok:true, cwd v0215, helper 9d16742d, settings 54888a26 |
| default dry | `tg_ab --dry-run` | 0 | `ctx323200` x9, no 1325120, `--max-tokens 256` x4 |
| one tuple | both parity configs | 0 | arm A, 40 flags, no `--conversation-spill-mib`, 0 missing in either binary |
| suites | test_tg_ab / test_diag_boot | 0 / 0 | 78 pass / 0 fail; 37 / 0 |
| static | bash -n + shellcheck -x, four shell files | 0 | clean |

Logs: `static-3fc2bcd.log`, `practical-dry-3fc2bcd.log`, `default-dry-3fc2bcd.log`,
`diag-dry-practical.log`, `suite-3fc2bcd.log`, `diag-suite-3fc2bcd.log`.

## Secondary

- S1 (low) `tg_ab.sh:153-159` overrides explicit `--reads`/`--max-tokens`/`--no-longtg` under
  `--practical`, contradicting the comment at `:132-133`. Parent command is unaffected.
- S2 (readiness) driver HTTP timeout is 1800 s at ctx >= 80,000 (`ab9_driver.py:327`). A 240k
  prefill at 173–295 tok/s is ~810–1380 s plus up to 1024 decode tokens; a slow boot can reach the
  ceiling and fail the boot (exit 1), not a wrong rate.
- S3 practical corpora exist for seeds 1730/1731; `--practical` forces `--reads 1`, so the parent
  command is safe.

## Earlier F1–F9 (review-8621799) — unchanged, not masked

F1 `parity.json` is still invalid JSON (OK line on stdout; `jq -e .` rc5; the suite masks it).
F2 rehearsal reports generated 0 from accepted-only rows (raw row keeps truth). F3 1730+r-1 still
diverges from `seed_for` for reads 5–7. F4 no quiet check on the failed-boot path. F5 no persisted
rehearse case. F6 "parity used one tuple" is still a line count. F7 guard exit 5 = not observed,
not clearance. F8 relative `TG_AB_OUT` still fails the parity gate. F9 corpus still not named in
the boot config/trial_note.

## Bottom line

Everything except the non-finite detector passes on this hash. Do not run `--practical --run`
until B1 is fixed and re-reviewed on a new hash: at 239k the point is to catch that class, and
today a poisoned leg with >=128 produced tokens would be averaged in.
