# n=4 gate-leg window archive

Archived from `/mnt/srcds/Strata/bench/fault-va/out/divergence-withinboot-20261203` into `/mnt/srcds/Strata/bench/fault-va/out/divergence-withinboot-20261203-n4-20261204` on 2026-12-04T04:44:33+00:00.

## Provenance

| item | value |
|---|---|
| window | `/mnt/srcds/Strata/bench/fault-va/out/divergence-withinboot-20261203` |
| frozen n=2 commit | `7fcf722a4a8cfdcc2ae09fcd903e235c2ec870c3` |
| allow-list digest | `8f05e2eab2ebcb17539e089a45a47e7111eae2aa9c0a6f84fafefae49bd3bd7d` (57 paths) |
| archived files | 237 |
| manifest sha256 | `fa139d2e25f6b93a66152a837e5c6f32f43d9cc574517166a32ce87b0f9e169e` |
| repointed record copies | 12 |
| helper logs | 12 from the n=4 records, 6 old n=2 ones kept |

The twelve legs are `B0/F1/F2` x `L1..L4`. Every leg has thirteen files: its record directory
(five files), its engine, driver and identity logs, its boot `.env` and `.console`, its sampler
console, its samples `.jsonl`, and its boot config.

## What is here

- `window/` - byte-identical copies of the live artifacts, exactly as the run left them.
- `records-repointed/` - the same leg records with `.elog` and `.hlog` pointing into this
  archive instead of at the live tree. The digests, the request indices and the log windows are
  unchanged; only those two paths differ. Use these once the live tree is restored to n=2.
- `helper-logs/` - the helper logs the records name. The twelve n=4 ones are required; the old
  n=2 ones are kept when they still existed at archive time.
- `MANIFEST.sha256` - sha256 of every file above.
- `VERIFIED.json` - the manifest digest and the counts, written last. `--restore-originals`
  refuses unless this file and the manifest both check out.

## What cannot be restored

The n=4 run reused the L1/L2 artifact paths of the frozen n=2 run, so those files were
overwritten in place as it ran. Their n=2 content survives only in commit `7fcf722a4a`,
which is what `--restore-originals` puts back.

The n=2 run's boot sidecars - `configs/boot-<KEY>.json`, `logs/boot-<KEY>.env`,
`logs/boot-<KEY>.console`, `logs/sampler-<KEY>.console` - were never committed. They were
overwritten by the n=4 run and cannot be restored. The n=4 versions of those same paths are in
`window/` here.

## Restoring the originals

    python3 bench/fault-va/archive_gate_window_run.py --restore-originals \
        --archive-dir /mnt/srcds/Strata/bench/fault-va/out/divergence-withinboot-20261203-n4-20261204

That is a dry run: it prints the `git restore` command. Add `--apply` to run it. It restores
only the 57 paths of commit `7fcf722a4a` and never touches any other
modification, and it refuses unless this archive's manifest and `VERIFIED.json` verify.

NOTE ADDED 2026-12-04: the six uncommitted n=2 boot sidecars (boot-*.json/.env/.console, sampler-*.console for the reused keys) were never committed and are permanently lost; they cannot be restored. The logits dump under /home (about 5 GB, if the run wrote one) is NOT part of this archive: it was never copied here and it is not one of the 57 paths a restore touches.
