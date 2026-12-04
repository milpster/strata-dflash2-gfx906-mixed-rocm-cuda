# Oracle review - archive_gate_window_run.py and the archive it produced

Reviewed 2026-12-04. Scope: `bench/fault-va/archive_gate_window_run.py` (999 lines, commits
f6a399b7d1 + eb1e4fe206), `bench/fault-va/test_archive_gate_window_run.py` (678 lines, 90 checks),
and the archive at `bench/fault-va/out/divergence-withinboot-20261203-n4-20261204/`.

Method: static read of both files, plus independent read-only re-implementations of the checks
(digest of the allow-list, manifest verify, coverage of the 57, repointed-record diff, live-vs-archive
comparison, `/proc` liveness scan). No GPU, no boot, no signal, no `--archive`, no `--restore-originals`.
Every number below was recomputed here, not copied from the fixer's report.

**Headline: the artifact is sound and the restore is safe today. Two guard defects (b, f) must be
fixed before this script is reused as a gate; neither can misfire on today's invocation.**

## (a) The allow-list - exact. Cannot reach outside the 57, cannot miss one

| check | result |
|---|---|
| `git diff-tree --root -r 7fcf722a4a` | 57 paths |
| digest, sorted + newline-joined | `8f05e2ea…bd3bd7d` = `ALLOW_LIST_SHA256` (:57) |
| count | 57 = `ALLOW_LIST_COUNT` (:58) |
| paths outside the window prefix | none; all 57 under `bench/fault-va/out/divergence-withinboot-20261203/` |
| `git show --stat` of the commit | 57 files changed |
| with vs without `--root` | identical sets |

The set is closed by construction: `diff-tree` on one commit can only name paths that commit
touched, `cmd_restore` re-derives it and refuses unless count **and** digest match the pinned
constants (:842-846), and `git ls-files --error-unmatch` (:848) refuses if any path is untracked, so
`git restore` cannot create a file git does not already know. The `--allow-list-file` seam (:911)
cannot widen the set either: the digest is over the *sorted* list, so reordering is neutral, and a
duplicate or an extra path changes the count. `--root` is harmless here (this is not a root commit,
verified) and is correct for the case the comment cites.

Composition: 30 `records/gate/**`, 6 `samples/*.jsonl`, 6 `logs/*-engine.log`, 6 `logs/*-driver.log`,
6 `logs/*-identity.txt`, `gate-progress.tsv`, `logs/gate-summary.txt`, `logs/gate-legs-run.log`.

## (b) The liveness guard - precise where it looks, blind to the three real writers. **Defect.**

`_touches_window` (:141-178) is good work: argv tokens resolved against `/proc/<pid>/cwd`, so the
documented relative launch (`bash bench/fault-va/out/<window>/gate_legs.sh`) is caught while a
same-named directory elsewhere is not. The `None` -> name-substring fallback (:219-220) does refuse
more, never less, as claimed: it fires only when cwd is unreadable *and* a relative token exists.

The gap is upstream of it. The candidate filter at :213 is
`os.path.basename(a) in needles` with `needles = {"gate_legs.sh", "diag_boot.sh", "diag_stop.sh"}`
(:191). Those three are the *orchestrators*. The processes that actually write 48 of the 57 paths
are:

| writer | writes | how it starts | survives its parent? | in needles? |
|---|---|---|---|---|
| `gate_legs.sh` | drives all legs | `bash …/gate_legs.sh` | no | **yes** |
| `ab9_driver.py` (`gate_legs.sh:273,364`) | 30 records + 6 `*-driver.log` | foreground child | yes, if the shell is killed | no |
| `sep_clk_sampler.py` (`diag_boot.sh:141-143`) | 6 `samples/*.jsonl`, 6 `sampler-*.console` | `setsid nohup` | **yes, by design** | no |
| `sep-trial-launcher.sh` (`diag_boot.sh:145-150`) | `boot-*.console`, engine stdout | `setsid nohup` | **yes, by design** | no |
| engine `rpcw-hip/strata` | 6 `logs/*-engine.log` | child of the launcher, inherits fd 1 | yes | no |

So the realistic escape is not exotic: a host restart or a killed orchestrator leaves a
`setsid nohup` sampler appending to `samples/<KEY>.jsonl` and a launcher/engine appending to
`logs/<KEY>-engine.log`, while `live_runners` reports "no runner". That is precisely the case this
window already suffered, and it is the case the guard exists for. Today nothing is alive - I scanned
`/proc` for cwd or open fd under the window and for every writer name above, and found nothing - so
**the restore would pass the guard correctly right now**; this is a latent defect, not a present hazard.

One correction to the "name check only refuses more" argument as applied to the *new* names: adding
`sep_clk_sampler.py` and `ab9_driver.py` is precise because both put the window path in argv
(`--out …`, `--out …`), so `_touches_window` resolves it and returns True. The engine cannot be
caught that way at all - it inherits an already-open fd and names no path - which is why the
name-independent scan below is the part that actually closes the hole.

## (c) copy_verified and the repointed records - sound; the archive cannot silently diverge

`copy_verified` (:550-559) hashes source, copies, hashes destination, raises on any difference, and
keys the manifest by destination so a rewritten file keeps one line with its final digest. `main`
adds a second net for `--archive`: it re-hashes the whole 159-file inventory before and after the
copy and fails if anything moved (:971-978), so a sampler appending mid-copy aborts the archive
rather than archiving a torn file. Both nets are needed and both are present.

Independently verified on the artifact:

| check | result |
|---|---|
| `sha256(MANIFEST.sha256)` vs `VERIFIED.json` | equal, `fa139d2e…0f9e169e` |
| manifest lines vs `files` | 237 = 237 |
| all 237 digests | verify, 0 problems |
| files on disk | 240 = 237 + MANIFEST + README + VERIFIED |
| keys differing across the 12 repointed records | `elog`, `hlog` only |
| `sha256`, per-request `response_sha256`, indices, `elog_start` | unchanged in all 12 |
| repointed `elog`/`hlog` | resolve to files inside the archive |
| live window vs archive, all 159 archived paths | **159/159 byte-identical, 0 differ, 0 absent** |
| the 48 currently-modified paths | all 48 archived, and each archived copy equals live |

That last pair is the decisive one for the destructive step: nothing the restore overwrites exists
only in the working tree. The 9 remaining allow-list paths are clean, so the restore is a no-op for
them; the only one of the 57 absent from `window/` is `logs/gate-legs-run.log`, which is clean
(the n=4 run wrote `logs/gate-legs-n4-run.log`) - benign, not a coverage hole.

## (d) verify_archive as the restore precondition - sufficient for "undo copy intact", with one seam

It checks `VERIFIED.json` + `MANIFEST.sha256` exist, the manifest digest matches the recorded one,
and every manifest line's file exists and re-hashes (:698-720). It does not compare the line count
to `meta["files"]`, but the manifest digest is itself pinned in `VERIFIED.json`, so truncation or
extension cannot pass - the count is implicitly bound and the missing explicit check is harmless.

Two fields in `VERIFIED.json` are recorded but never consulted by the restore: `allow_list_sha256`
(harmless - `cmd_restore` recomputes the allow-list and compares to the constant at :842-846, which
is equivalent) and **`n2_commit`**. `cmd_restore` takes its source commit from `--n2-commit`
(default `N2_COMMIT`, :910) and never checks it against the archive's record. Restoring from a
different commit while the archive was built for `7fcf722a4a` would overwrite the window with
content the archive was never designed to undo. Low severity (deliberate misuse, and the flag is
labelled a test seam) but it is the one precondition mismatch worth closing, and it is one line.

## (e) This box's failure modes

| item | finding |
|---|---|
| `setsid nohup` writers | **the real hazard**, see (b). The sampler and launcher outlive the orchestrator by design; the needle set does not name them |
| sampler appending during a copy | correctly handled: `copy_verified` double hash + the inventory before/after re-hash abort the archive. Nothing alive at archive time (verified) |
| `/home` logits dump (5.0 GB) | omitted from the archive (by design) and **not mentioned anywhere in README** - 0 occurrences of "dump" or "/home". Not a false statement, a completeness gap. It is also not one of the 57, so the restore does not touch it |
| the six n=2 boot sidecars | README's claim is **accurate**: no commit ever touched `configs/boot-<KEY>.json`, `logs/boot-<KEY>.env`, `logs/boot-<KEY>.console`, `logs/sampler-<KEY>.console` for the six n=2 keys (the frozen commit holds only `boot-DIV-A1.*` / `sampler-DIV-A1.console`), and the n=4 run overwrote them. It says "were never committed … cannot be restored"; it does not use the word "permanently", but the meaning is unambiguous |
| space | archive 20 MB + 292 KB + 76 KB, already written; the restore writes in place and needs no new space. `/mnt` pressure is not a factor for `--apply` |
| archive tracked in git | 240 files, not ignored - so the undo copy itself is protected against a worktree accident |

## (f) Gating a restore with a different window's archive - **defect, currently unreachable**

`verified_window` (:722-763) does what its docstring says: absolute, no `..`, must exist, must be
inside `bench/fault-va/out`, and must agree with `--window` when that flag is non-default. But it
validates only *where the archive says its window is*, never that the archive is the archive **of
this window**. The allow-list is a fixed global constant for `divergence-withinboot-20261203` and has
no dependency on `win`. So the sequence that defeats the guard is:

1. an archive is built and verified for a *different*, idle directory under `bench/fault-va/out`;
2. `--restore-originals --archive-dir <that archive>` - `verify_archive` passes (it is a genuine,
   intact archive), `verified_window` passes (a real directory, inside `out`), `live_runners` on that
   idle directory passes (nothing is writing it, by construction);
3. `cmd_restore` then restores **this** window's 57 paths, having proved liveness for the wrong one.

That is exactly the failure the docstring claims to prevent - it blocks an *arbitrary* path but not a
*second legitimate* archive. It cannot fire today: `find` over `bench/fault-va/out` returns exactly
one `VERIFIED.json`. It will be reachable the first time anyone archives a second window.

The fix is one check: bind the allow-list to `win`. After `win` is established and before the
restore, require every allow-list path to sit under `win` (relative to `--repo`); refuse otherwise.
Then an archive can only ever gate the window it archived.

## Required changes before the script is reused as a gate

All three are small, none changes the outcome of today's restore, and none should fail against the
current archive/window pair.

1. **Liveness must see the real writers** (`live_runners`, :191 and :213). Extend the needle set to
   `{"gate_legs.sh", "diag_boot.sh", "diag_stop.sh", "sep_clk_sampler.py", "ab9_driver.py",
   "sep-trial-launcher.sh"}` and add a name-independent scan: for every pid, if `/proc/<pid>/cwd`
   resolves under `win`, or any `/proc/<pid>/fd/*` resolves under `win` **with write intent**
   (`/proc/<pid>/fdinfo/<fd>` flags `& 3` in `{1, 2}`, i.e. O_WRONLY/O_RDWR), report it as live.
   The fd scan is the only thing that catches the engine, which inherits an open fd and names no
   path. Exclude `os.getpid()` so the script never refuses itself.
2. **Bind the allow-list to the window** (`cmd_restore`, after `verified_window`, before the
   restore). Compute `prefix = win.resolve().relative_to(repo.resolve()).as_posix() + "/"` and
   refuse unless `all(p.startswith(prefix) for p in paths)`. This closes (f).
3. **Cross-check the source commit** (`cmd_restore`). Refuse unless
   `json.loads((dest/"VERIFIED.json").read_text()).get("n2_commit") == n2_commit`. This closes the
   `--n2-commit` seam in (d).

Optional, documentation only: add one sentence to `README.md` under "What cannot be restored" noting
that the ~5.0 GB `/home` logits dump is outside this archive and outside the 57, so the archive is
not a complete record of the run. Not required for the restore.

Two test gaps worth naming while the file is open: `test_archive_gate_window_run.py` has no case
where a `setsid`-style writer (`sep_clk_sampler.py`, or a process holding an inherited write fd into
the window) is alive, and no case where a *second, valid* archive of a different window is offered to
`--restore-originals` (the existing cross-window test at :588 covers a same-named runner in another
window, which is the opposite direction). Both should get a fixture alongside the fixes.

## Verdict

**APPROVE-WITH-CHANGES.**

The artifact itself is approved without reservation: the allow-list is exact, the archive is intact
and byte-identical to the live window for all 159 archived paths, the repointed records preserve
every digest, index and log window, the six-sidecar loss is stated accurately, and nothing is alive
that would write the window. If the parent ran the restore against this archive today, the
preconditions all hold and no un-archived evidence would be destroyed - I verified that independently.

The changes are required because this script is a reusable gate on a destructive operation, and two
of its guarantees are weaker than their docstrings claim: the liveness guard does not name the three
writers that actually produce 48 of the 57 paths and that are `setsid`-detached by design (b), and a
verified archive of a *different* window would satisfy every gate while the restore still writes this
window's 57 paths (f). Apply 1-3 above through the same fixer session, re-run the 90 CPU checks, and
the restore is unambiguously safe rather than safe-by-inspection.