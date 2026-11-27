# Review: two-path B2 fix @ 04f462af4c (hash c3dc8dc3…) — CPU-only

Subject `04f462af4c1a31fa7a8c1c62664d6965ab51fa32`, 3 owned files, on-disk == HEAD;
`tg_ab.sh` sha256 `c3dc8dc38c96aa8c5c7b97b6dd810b943418b97b2257b8b6fa553231d9386ed3`.
Baseline: d7220d47 BLOCK (rehearse/guard reclaim before rc check, no quiet check).
No GPU, no boots, no signals; prod :8009 untouched.

## Verdict: APPROVE

The two-path finding is closed:

- rehearsal: `reclaim_cache` moved inside the `rc == 0` arm (`tg_ab.sh:740`); the failure arm calls
  `quiet_or_die 'the failed rehearsal'` (`:745-746`) and keeps the cache.
- guard leg: same (`:797` clean arm, `:801-802` failure arm).
- the A/B run loop is untouched (its `:866` reclaim and `:859-861` quiet check were verified at
  d7220d47).

## Verification

| check | exit | result |
|---|---|---|
| static (`static-04f462af.log`) | 0 | bash -n + shellcheck clean, 3 files |
| test_tg_ab (`suite-04f462af.log`) | 0 | **110 pass / 0 fail** |
| test_diag_boot (`diag-suite-04f462af.log`) | 0 | 37 / 0 |
| fail fixture | 0 | rehearsal, guard leg and A/B each exit 1; the boot-s `cache/` is present in all three (suite `:64-69`; I checked the dirs: fail-rehearse/fail-guard/fail-ab all present) |
| B1/S1/S2/S3/S4 | static | unchanged from d7220d47; the diff touches only the two reclaim arms, the stub scenario and the test |
| run loop | static | unchanged |

Note: in fixture mode `quiet_or_die` returns immediately, so the fixture proves the cache is kept
and the exit is non-zero, not the live "pair survived" message; that is the same shared function
used by the A/B loop and was already reviewed. Future practical and diagnostic windows may use this
hash (`c3dc8dc3…`).
