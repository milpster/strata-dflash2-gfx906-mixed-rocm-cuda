# Review: B1/B2 repair @ d7220d47ba (hash b0e86005…) — CPU-only

Subject `d7220d47bac7fbeda47529e4918c743fd64f97e0`, 2 owned files, on-disk == HEAD;
`tg_ab.sh` sha256 `b0e86005b1d302f9df9770af2ef5b7ee323e068ed3c77f9f691a2a1157105d83`.
Baseline: my fcb3d1a8 BLOCK. No GPU, no boots, no signals; prod :8009 untouched.

## Verdict: BLOCK — B2 is fixed only in the A/B loop, not in the other two boot paths

B1 is fully fixed and tested. The B2 ordering was applied at `tg_ab.sh:866` (run loop) but the
same unconditional reclaim remains in **rehearsal** (`:738`) and **guard leg** (`:795`):
both call `reclaim_cache "$bootdir"` immediately after `run_boot`, before their `rc == 0` branch,
and neither calls `quiet_or_die` on failure. A hard-killed diag_boot can leave the pair running and
its cache is then deleted; a failed rehearsal/guard-leg also exits without verifying quiet. This is
exactly the class my B2 named, so the claim "a failed boot goes through quiet_or_die and keeps its
cache" is false for two of the three boot paths.

Minimum fix (owner): in both modes, delete the `:738`/`:795` calls, and in each failure arm call
`quiet_or_die` then leave the cache; in the `rc == 0` arm call `reclaim_cache` before parse. Add a
fixture scenario whose stub exits non-zero and assert (i) the cache dir is still present, (ii) the
run exits non-zero. (The practical window itself uses the run loop, which is correct.)

## Verified (everything else)

| check | exit | result |
|---|---|---|
| static (`static-d7220d47.log`) | 0 | bash -n + shellcheck clean |
| test_tg_ab (`suite-d7220d47.log`) | 0 | **104 pass / 0 fail** |
| test_diag_boot (`diag-suite-d7220d47.log`) | 0 | 37 / 0 |
| B1 reset | static | `tg_ab.sh:560` resets all five `c2_*` per read; every read site (`:624-625`) is inside the loop; `lines` is truncated by `mapfile`, `count`/`nf`/`bad` are per read |
| B1 fixture | 0 | `practical_pair_reads2` JSON: 2 continuations total, both on read 1, **0 on read 2**; both read-2 cold rows accepted; the 4 new assertions are real (`suite:55-58`) |
| S1 containment | static | `readlink -f` both sides; grandparent must equal resolved `$OUT/boots`, basename `cache`; symlink escapes refused; unreadable paths return without deleting |
| S2 role column | static | per-read table now prints `role` |
| S3 floor/TG note | static | report states the cold line is the thinking segment (512 of 514) and the continuation is the answer (~25.1) |
| S4 3+ lines | static | count > 2 -> named reason -> INCOMPLETE exit 3 |
| #879 / two-cold | suite | both still pass (`suite:38,43,62-63`) |
| F1-F9 | - | unchanged (F1 parity.json still invalid JSON; F4 now correct in the run loop only) |

No data-fabrication remains on the run path; the block is the two single-boot teardown paths.

