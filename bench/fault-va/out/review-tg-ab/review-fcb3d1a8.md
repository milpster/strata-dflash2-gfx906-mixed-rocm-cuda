# Review: practical-window fix @ fcb3d1a88d (hash 12a94929…) — CPU-only

Subject `fcb3d1a88d00c04aef3d2839c8ee7a09fd5283c4`, 3 owned files, on-disk == HEAD;
`tg_ab.sh` sha256 `12a94929073c04978dc4106d29b31dbb7ed913218fad0e224beb2c8ecefed075`.
No GPU, no boots, no signals; prod on :8009 untouched. Diff `21b9c611..fcb3d1a8`.

## Verdict: BLOCK (one demonstrated data-integrity bug + one unproven teardown claim)

### B1 (blocker, demonstrated) — the continuation fields are not reset per read
`tg_ab.sh:548` initialises `c2_prompt/c2_reused/c2_pp/c2_gen/c2_tps` once per `parse_boot`, but the
per-read reset at `:556` does not touch them, and `:661` records a continuation whenever `c2_gen`
is non-empty. With `--practical --reads 2`, read 2 (one judge line) inherits read 1-s continuation.
Repro (fixture `practical_pair --practical --run --boots-per-arm 1 --reads 2`): read 2 is
recorded with `role=continuation generated=494 reused=239388 accepted=true`, values copied from
read 1; log `pp-reads2/stdout.log`, rc 0. The cold rows and pairs are unaffected, but the report
fabricates a continuation. Fix: add the five `c2_*` (and `c2_gen`) to the `:556` reset; add a
2-read fixture case where only read 1 has a continuation and assert read 2 has no continuation row.

### B2 (blocker unless restricted) — cache reclaim runs on every boot, including a failed/hard-killed one
`tg_ab.sh:853` calls `reclaim_cache` immediately after `run_boot`, before the `rc != 0` check at
`:855`. `diag_boot.sh` traps EXIT/INT/TERM, so a normal stop is clean; a SIGKILLed diag_boot can
leave the server/engine running, and the boot-s cache is then removed under it. The claim "never
removes a still-running boot-s cache" is not enforced. Fix: reclaim only after a clean boot
(`rc == 0`) or after `quiet_or_die` confirms no engine, and move the call after the rc check.

## Secondary (fix in the same pass)

- **S1** `tg_ab.sh:231-235`: the path guard is a `case` pattern; `*` matches `/` and `..`, so
  `$OUT/boots/../../x/cache` would match. Call sites are internal (no `..`), so not exploitable
  today, but the "really cannot delete outside" claim needs `readlink -f` containment.
- **S2** `tg_ab.sh:940-950`: the per-read table prints `.reads[]` without a `role` column, so each
  practical read appears twice (cold 58435/0 and continuation 239923/239388) with no label. Add a
  role column or filter the table to cold and point at the continuation table.
- **S3** the cold row-s `generated` includes the thinking segment: the real boot shows
  "thinking capped at 512 of max_tokens 1024" and line 1 = 514 tokens (512 thinking + wrapping);
  the answer is the continuation (494 at 25.1). The floor is therefore a decode floor, not an
  answer-length floor, and the cold "TG" is the thinking segment. State this in the report; the
  journal screenshot table now says "514 generated" without the thinking caveat.
- **S4** 3+ lines rejects with a named reason ("N judge lines ... want 1..2"), INCOMPLETE, exit 3:
  loud and honest. If another legitimate continuation appears (a second budget cap), it will fail
  the window rather than silently price it; say that in the report.

## Verified (claims 1, 2, 4, 5 and the real mechanism)

| check | exit | result |
|---|---|---|
| static (`static-fcb3d1a8.log`) | 0 | bash -n + shellcheck clean on the 3 files |
| test_tg_ab (`suite-fcb3d1a8.log`) | 0 | 100 pass / 0 fail |
| test_diag_boot (`diag-suite-fcb3d1a8.log`) | 0 | 37 / 0 |
| practical_pair | 0 | COMPLETE, cold+continuation rows (2 each), cold PP mean 45 not averaged, 1 pair |
| practical_cold_only | 0 | accepted, no continuation row |
| practical_two_cold | 3 | named "two cold reads in one window", 0 pairs |
| cache reclaim | 0 | no cache/ left, records kept |
| B1 detection | static | `non-finite logits|nonfinite` still over the whole window; boot_poison unchanged |
| disk gate | static | diag_boot.sh untouched |
| F1-F9 | - | unchanged: F1 parity.json still invalid JSON (jq -e rc5), F2/F3/F4/F5/F6/F7/F8/F9 as reviewed |

The causal correction is right: the split is the thinking cap (boot log `:17`), not a two-request
tg_ab design. The fix for reads=1 is sound; the defects above are in the multi-read path and the
teardown claim. No approval of this hash carries to a future hash.

