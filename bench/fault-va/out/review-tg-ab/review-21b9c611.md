# Review: B1 repair @ 21b9c61198 — non-finite detection (CPU-only, diff-focused)

Subject `21b9c61198cda1a8809203436e4f3e4d5a53f431`, three owned files, on-disk == HEAD.
`tg_ab.sh` sha256 `c24bdab88b2bd79808d7f605800bdcda9d4c2606d9f75fc042a428b6902f967b` (re-hashed).
Diff `3fc2bcd..21b9c611`. No GPU, no boot, no signals, no build.

## Verdict: APPROVE

`bash bench/fault-va/tg_ab.sh --practical --run` is **safe for the parent to execute now** on the
operator go. B1 is fixed at both places the marker can land, with a test that a poisoned leg fails.

## B1 verification

- Engine window: `tg_ab.sh:579` counts `non-finite logits|nonfinite` in the read-s own byte window
  (`elog_start..elog_end` from that record) and rejects with `tg_ab.sh:599`
  "N non-finite marker line(s) (#879) in this read-s engine-log window". No cross-read scan.
- Server/boot log: `boot_poison()` (`tg_ab.sh:210`) greps `<bootdir>/logs/*-boot.log` for
  `non-finite|nonfinite|EngineNonFinite|sending the request again once`; the reason names the
  matched line. It runs before `parse_boot` in the A/B loop (`:810`, the loop practical uses) and
  in rehearsals (`:688`). A poisoned boot therefore rejects its read(s) and the run is INCOMPLETE.
- Exit: any rejection -> STATUS INCOMPLETE -> exit 3; boot failure 1; rehearse 4; guard 5; usage 2.
  No averaging: rejected rows keep their reason and are excluded from `paired`.
- Stub: `nonfinite` writes the server line + retry line to the boot log; `nonfinite_engine` writes
  the marker inside the judge byte window. Both assert exit 3 and 0 accepted reads.

## Checks I ran (logs under bench/fault-va/out/review-tg-ab/)

| check | exit | result |
|---|---|---|
| static: bash -n + shellcheck -x on the 3 files (`static-21b9c611.log`) | 0 | clean |
| `test_tg_ab.sh --dir …` (`suite-21b9c611.log`) | 0 | 85 pass / 0 fail; both new cases pass |
| `test_diag_boot.sh --dir …` (`diag-suite-21b9c611.log`) | 0 | 37 pass / 0 fail |
| practical fixture with `nonfinite` (`pract-nf/`) | 3 | 4 boots, 4 reads, 0 accepted, INCOMPLETE; reason names the boot-log line |
| practical dry run, no flags (`pract-dry-21b9c611.log`) | 0 | 4 commands, 1 read, 1024, ctx1325120 |
| `--practical --reads 2 --max-tokens 512 --dry-run` (S1) | 0 | honours 2 / 512 |
| default dry run (`def-dry-21b9c611.log`) | 0 | 256, ctx323200, no 1325120 |

No false positive: no existing real boot log under out/diag/logs carries the poison pattern.

## Residual (non-blocking, unchanged from prior notes)

- Guard-leg (`tg_ab.sh:744`) parses with the window scan but does not call `boot_poison`; it is a
  seam check, not a rate, and a poisoned leg would normally lose the seam (exit 5). Low.
- F1 parity.json still invalid JSON (OK line on stdout; jq -e rc5; suite check masks it).
- F2 rehearsal summary still reports generated 0 from accepted-only rows. F3 seed arithmetic still
  diverges from `seed_for` for reads 5-7 (practical default is 1). F4 failed-boot path still has no
  quiet check. F5 no persisted `--rehearse` case. F6 the "one tuple" assertion is a line count.
  F7 guard exit 5 = not observed. F8 relative TG_AB_OUT still fails the parity gate. F9 corpus not
  named in the boot config. None is regressed or newly masked by this diff.
- S2 is now stated in the report (`tg_ab.sh:946`): 1800 s driver ceiling can fail a slow boot, exit 1.

## Bottom line

B1 is closed as specified: the engine-window marker, the server boot-log poison and the retry line
all reject the leg, and the practical path was exercised end-to-end in the fixture (exit 3).
