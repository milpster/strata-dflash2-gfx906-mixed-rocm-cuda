2026-12-24 brainfile reconciliation after the 00:59:33 truncation

Scope: merge/brainfile.txt only. No source, test, CMake, build or evidence edit, no GPU/prod/network/staging.

Result
  file now 4611 lines, 666053 bytes, sha256 e66453f48181b18788516959617073f05d5b785f4a776d6ae22c31fa6b4feaa0
  pre-edit file bdb70473 (607217 B, 4385 lines); net +249 / -23
  git diff --numstat vs HEAD 1da5a9015d: 294 / 11

Restored
  main's committed brainfile is now the base (prefix byte-identical to out/.main_brainfile_4494.txt)
  177 more lines than branch HEAD, 11 of them amended in place with UPDATE clauses, no wording lost
  two 2026-12-22 guard-tools entries restored verbatim from tools/brainfile_guard_section_snapshot.txt (35/35 lines exact)

Corrected in place
  ring state: skipped chunks do capture taps but are never absorbed; next capture rewrites from row 0; shorter capture leaves stale bytes; pinned absorbChunk publishes end after wait, decode before; poison keeps from/end as record only
  ring state: 11 stages, f2e3a79a / 86e1aba5, mutants 13/34/101 (supersedes 10 stages, bc3459d4 / 7465546a, 14/34/98)
  compose: 51cadb6e / bedb9a6a supersede 539f0f4c / 90093752; "no CMake edit" and "test not CMake-registered" retracted

Not recoverable
  the 361-line intermediate truncated state exists in no copy; the clobbered snapshot is that damaged state
  any other uncommitted entry between HEAD and 00:59:33 has no surviving copy; none was invented

Commit
  none. merge/ is a linked worktree on nemochonk-merge with MERGE_HEAD 7c98495a36 and 9973 pre-staged paths; git refuses a partial commit. brainfile.txt stays modified in the working tree for the parent merge commit.

Tooling
  tools/brainfile_reconcile_20261224.py (build/apply, idempotent from the preserved pre-edit copy)
  tools/brainfile_verify_20261224.py (27 checks, ALL_OK)
  pre-edit copy probes/brainfile_reconcile_20261224/brainfile_before_20261224.txt
