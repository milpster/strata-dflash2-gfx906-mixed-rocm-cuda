# Shared git store: 6 zero-byte loose objects (read-only investigation)

Date 2026-12-29. Worktree /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 0131576af5.
Read-only: nothing in /mnt/srcds/Strata/.git was created, deleted, repaired, gc'd or modified.
git version 2.53.0. Sources for every line below are the commands quoted in it.

## 1. Store sharing confirmed

| check | command | result |
|---|---|---|
| common dir of this worktree | git rev-parse --git-common-dir | /mnt/srcds/Strata/.git |
| per-worktree gitdir | git rev-parse --git-dir | /mnt/srcds/Strata/.git/worktrees/merge |
| worktrees on this store | git worktree list | 149 entries |
| object sharing | git count-objects -v | count 4916 loose, in-pack 609186, 22 packs, 5.0 GiB pack |
| alternates | cat .git/objects/info/alternates | absent - no borrowed store |

The store is genuinely shared: our worktree, the main checkout and all 147 other worktrees write the
same object database. /mnt/srcds/dflash2/* and /mnt/srcds/Strata/.slim/worktrees/* are also gitdir
links into /mnt/srcds/Strata/.git/worktrees/*, so they are on the same store too.

## 2. The six files (exact state)

All six: size 0, mode 444, owner srcds:srcds, link count 1, mtime 2026-12-26 09:10:18 (+0100) -
five of them within 50 ms of each other, the sixth 40 ms later.

| object id | path | size | mtime |
|---|---|---|---|
| 1ca6b27f0c5d7d178baef3ecce16d71301b2ae34 | objects/1c/a6b27f0c... | 0 | 2026-12-26 09:10:18.098 |
| fbcd74c7435890d9bc3c93dacbe323b1bfb798b5 | objects/fb/cd74c743... | 0 | 2026-12-26 09:10:18.098 |
| 487eab74d6d1d908f57cd0e8f41a9c79e238124b | objects/48/7eab74d6... | 0 | 2026-12-26 09:10:18.058 |
| d0cad22097f8073c5886abfdc5b438b1791c8edb | objects/d0/cad22097... | 0 | 2026-12-26 09:10:18.094 |
| b36721a5e06960a31630c14c981015e9e136c202 | objects/b3/6721a5e0... | 0 | 2026-12-26 09:10:18.098 |
| 85fec365f4c8f8806b268934d16dbd64e193bab4 | objects/85/fec365f4... | 0 | 2026-12-26 09:10:18.105 |

These are the only zero-byte files under /mnt/srcds/Strata/.git (find -size 0 since 2026-12-20).
No other store file was touched in that minute (find -newermt 09:05 ! -newermt 09:20 returns only
these six). They are NOT empty-but-valid: git reads them as corrupt.

    git cat-file -t <id>   -> error: object file ... is empty      (all six)
    git cat-file --batch-all-objects --batch-check | awk '$2=="missing"'
                          -> exactly these six, type "missing"

Same-second creation with 0 bytes and 444 mode is the shape of an interrupted write that allocated
the file, not of a complete object: an object that was written and later truncated would normally
still be findable in some pack, and none of the six is in any pack (git show-index over all 22
indexes: no hits; cat-file also sees no copy).

## 3. Reachability: unreachable everywhere

| reach test | result |
|---|---|
| git rev-list --objects --all | 0 hits |
| git for-each-ref (351 refs incl. tags, refs/remotes, refs/stash) | 0 hits on ref tips |
| all 149 worktree HEADs + all refs (313 unique tips) | 0 hits |
| any of the 44 refs/remotes/fork tips | 0 hits |
| git rev-list --objects HEAD | 0 hits |
| .git/packed-refs, .git/logs/**, .git/FETCH_HEAD, .git/lost-found | 0 mentions |
| worktree indexes (grep over worktrees/*/index) | 0 mentions |
| git fsck --connectivity-only | exit 0, no "missing"/"broken" complaint |

git fsck (full) reports only these six as unreadable and exits 1; fsck --connectivity-only exits 0,
i.e. nothing reachable depends on them. They are junk, not damage to history.

## 4. Our HEAD and push/fetch of nemochonk-merge

* HEAD 0131576af5 is linear on top of fork/main 99c7b83b60: git rev-list --count HEAD ^fork/main = 2005,
  merge-base is 99c7b83b60 itself. Nothing of the six touches this.
* The push set (git rev-list --objects HEAD --not --remotes=fork) is 50119 objects and contains
  none of the six.
* The store is SHALLOW: /mnt/srcds/Strata/.git/shallow = 7f47e8d66139883f249fe1177ef47ee2695e6bd3
  (git rev-parse --is-shallow-repository = true). That commit is an in-set object of our push
  (its own entry IS in the push set), and it is a merge whose recorded parents are
  c7326d92a6 and 6d7fdd03bb - both outside the push set because the shallow file severs them.

## 5. c7326d92a6: exists, intact, and it is the thin-push base problem

| fact | evidence |
|---|---|
| exists and parses | git cat-file -t = commit, 2178 bytes |
| located | pack-57910d1ba0e55e5266c88c6eb2e5c8462ae72fa5 (verify-pack: offset 430602, not a delta) |
| that pack is healthy | git verify-pack on its idx: clean, no errors |
| commit | "r9700: EXACT is the default of the main engine on a validated R9700", 2026-12-15 08:50 |
| parents | 79479af743 (present) |
| NOT an ancestor of our HEAD | git merge-base --is-ancestor c7326d92a6 HEAD -> 1 |
| IS an ancestor of origin/main | both local refs/remotes/origin/main 464a7bde8c and real origin main 233fe3b3d5 contain it |
| NOT on fork at all | 0 of 44 fork tips contain it; git ls-remote fork and origin: no ref points at it |
| dangling locally | git fsck lists "dangling commit c7326d92a6"; also recorded in .git/lost-found/commit/ |
| in our push set? | no (0 hits) |

Mechanism of the failed first thin push, consistent with all of the above: the receiver (fork) does
not have c7326d92a6. Our side does have it (from origin history, kept locally as a dangling object),
and it is the recorded parent of the shallow boundary commit 7f47e8d661, so a thin pack is allowed to
reference it as a base. The receiver answers "missing base object c7326d92a6". The object is fine
locally; it is simply absent on the fork remote. This is a thin-pack/remote-content issue, not
corruption and not one of the six zero-byte files.

Verified mitigation (built the very same push set, output to /dev/null, nothing written to the store):

    git rev-list --objects HEAD --not --remotes=fork | git pack-objects --stdout --thin ...  -> fatal: bad revision 'dd6d0741df...'
        (rev-list --objects prints "<sha> <path>" lines; pack-objects read a path-bearing line as a
         revision name. Feeding bare ids with awk '{print $1}' instead succeeds - exit 0. Harness
         artefact only, not an object-store error.)
    ...same set, non-thin build                                                               -> exit 0
    { git for-each-ref --format='^%(objectname)' refs/remotes/fork; echo HEAD; } | git pack-objects --stdout --thin --revs -q   -> exit 0
    same thin pack piped to git unpack-objects -n                                             -> unpacked, no "unresolved delta" message

So the push set is complete and self-consistent locally; the failure is only about what the remote
lacks. Practical next attempt for the push owner: git push --no-thin fork nemochonk-merge
(or first fetch the fork branch that carries c7326d92a6 upstream, which does not exist - so --no-thin
is the direct route). Not done here: read-only task.

## 6. Stale refs

| ref set | state | verdict |
|---|---|---|
| refs/remotes/fork (44 heads + HEAD symref -> fork/main) | identical to git ls-remote --heads fork, name for name and sha for sha (diff empty) | NOT stale |
| refs/remotes/origin/main = 464a7bde8c | remote is 233fe3b3d5 (453 commits ahead, 2026-12-29 02:54) | STALE |
| refs/remotes/origin/ci/intel-runner = bd075a3a88 | branch gone on the remote | STALE (deleted upstream) |
| tags | 109 local vs 74 on fork; 35 local-only; v0.2.11 local 4a416016 (tag object) vs fork a28c9b8d (object not present locally) | local tags include moved/extended ones, stale vs fork |
| fork remote-only branches | none: every fork head has a local tracking ref | complete |

The task's note that refs/remotes/fork is stale does not hold today - it was refreshed 2026-12-27
(refs/remotes/fork dir mtime) and matches the remote exactly. The stale remote-tracking set is
origin, not fork.

Unrelated but reported by git count-objects: "warning: garbage found:
/mnt/srcds/Strata/.git/worktrees/merge/refs" - that path is an EMPTY DIRECTORY in our worktree's
gitdir, harmless bookkeeping noise, 4 bytes of "garbage" counted.

## 7. How the six could have appeared, and what is safe

Facts: single second 09:10:18 on 2026-12-26; only these six files touched; all zero bytes; mode 444;
shallow file rewritten later the same day (2026-12-27 22:43); git gc.log absent; no *.lock and no
pack/*.tmp left behind; dmesg shows no nvme/ext4 errors. Note also that some pack files have a .pack
mtime far newer than their .idx (pack-57910d1b: idx 2026-12-21 21:03, pack 2026-12-29 03:43;
pack-0031cc01: idx 2026-12-26 07:23, pack 2026-12-29 15:44). Git never rewrites a pack in place, so
those timestamps indicate an external process (copy/sync/backup/restore of the store) touching the
object database, not git itself. Both observations are consistent with an interrupted external
write/copy on 2026-12-26 09:10; I mark this as a hypothesis from timestamps, not confirmed.

Recommendation to the repo owner (do not run while 149 worktrees and other lanes are active):

| option | effect | risk |
|---|---|---|
| leave as is | fsck prints 6 "is empty" errors; connectivity fine; pushes/fetches unaffected | none |
| surgical removal of exactly these six 0-byte paths | git stops reporting them | none on reachable history - they are unreachable and unreadable; only destroys information already lost |
| git prune / git gc --prune=now | removes the six too, but ALSO drops 3609 other unreachable objects that are reachable today (git prune -n lists 3615 entries: the 6 "unknown" plus 165 lost-found commits and their trees/blobs) | HIGH for other lanes: those dangling commits include work other agents may still want; and gc while 149 worktrees are live is a concurrency hazard |
| re-fetch nothing / no re-clone | not needed: no reachable object is missing (fsck --connectivity-only exit 0) | none |

Key numbers for the prune question (measured, read-only, git prune -n): 3615 prunable entries total,
6 of them "unknown" (our six), c7326d92a6 NOT among them (it lives in a pack, and git prune only
touches loose objects - so prune is not a threat to it either).

If a repair is ever authorised, the minimal, reversible form is to move the six files out of the
store rather than delete them (e.g. into a folder next to the store, not under it), then run
git fsck --connectivity-only to confirm exit 0 and git fsck to confirm the six errors are gone.
Do not run git gc/repack on this store as a side effect.

## 8. One-line answer

The six zero-byte loose objects are unreachable garbage from one interrupted write at
2026-12-26 09:10:18; they are in no pack, on no ref, in no index, and are not ancestors of our HEAD;
they do not affect the push or fetch of nemochonk-merge. The failed thin push is a separate,
unrelated issue: base object c7326d92a6 exists intact locally in pack-57910d1b and is an ancestor of
origin/main but not of our HEAD and not present on the fork remote, so a thin pack referenced a base
the receiver lacks - retry with --no-thin.
