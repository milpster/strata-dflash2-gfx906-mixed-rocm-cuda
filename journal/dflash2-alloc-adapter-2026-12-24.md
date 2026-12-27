dflash2 allocator adapter, 2026-12-24, fixer lane (round 5: parking-only audit F1-F4)

SOURCE
  engine/include/strata/nemochonk/nc_dflash2_alloc_adapter.hpp   974 lines
    sha256 a315484d2b43f196994a24c273b19eaceb91a0caa11a7da80e6202b0746160a8
  engine/tests/nemochonk/test_dflash2_alloc_adapter.cpp         1781 lines, 33 stages
    sha256 8280039f5f2d7762f24382e9dec7f1c9e32e15983ec41db7066ebb10fc09925c
  engine/include/strata/nemochonk/nc_dflash2_buffer_owner.hpp   062b5b05, untouched
  engine/include/strata/nemochonk/nc_dflash2_buffers.hpp        8f0992e2, untouched
  Hashes re-measured after the last edit: probes/nc_dflash2_alloc_adapter_20261224/source_sha256.txt
  Parking-only design unchanged: no resolve, no reconcile, no index API. One behaviour changed
  in round 4 (parked outranks released, stale identity cleared per pass) and it is untouched
  here. This round is pins, documentation and coverage, not machinery.

F1  NotFreed must keep a usable device alias (reviewer mutant mutM1 survived).
  Code already did the right thing - on NotFreed the record is left alone - but nothing
  asserted it, and mutM1 (adding r.device_ptr = nullptr in the NotFreed branch) survived the
  whole suite. Clearing the device pointer there leaves a live allocation outside the overlap
  comparison, which is the one way a live buffer could be overlapped unnoticed.
  Stage 28: acquire a device and a mapped record, release the mapped one with NotFreed, and
  check it is still live with its pointer, size and device alias, that live bytes still count
  it, that an alias landing inside its extent is refused with AddressRangeOverlap, that an
  alias exactly at the end is accepted, and that the retry frees it once. mutM1 now fails
  stage 28.

F2  A mapped-pointer call that reports success and produces null must be refused (mutM2).
  Stage 29: the double returns true and writes nullptr. The adapter must not hand out that
  allocation, so the acquire fails with AliasLookupFailed (or AliasLookupFailedKept when the
  cleanup is not established), the record never becomes live, no live record has a null device
  pointer, and the orphan path is pinned too. mutM2 (dropping "|| alias == nullptr") now fails
  stage 29.

F3  Reviewer mutants incorporated. Both are in the mutation suite verbatim in effect:
  mutM1_notfreed_drops_the_device_alias and mutM2_null_alias_accepted, alongside a third that
  guards the ambiguity refusal, mutV_ambiguous_pointer_frees_a_claimant. 18 mutants, 18 caught,
  runner exits non-zero if any does not apply or survives.
  Independently confirmed against the reviewer's own trees: this test compiled against
  review_alloc_adapter_20261224/mutM1/strata/... and .../mutM2/strata/... fails on both
  (run_checks.sh rebuilds and reruns both, expecting non-zero; logs in reviewer_mutants/).

F4  Owner resolver misuse, and adapter terminal dominance.
  The owner has dflash2_owner_resolve_unresolved of its own. Stage 31 calls it to declare a
  fate the runtime never reported - Freed in one scenario, NotFreed in the other - and then
  checks that the adapter is unmoved: its record is still Unresolved with its pointer and its
  bytes, it still refuses acquire with UnresolvedRetained, it allocates nothing, and a direct
  release of that pointer still answers Unknown with RecordNotLive and frees nothing. In the
  NotFreed scenario the owner re-arms its slot and retries, the hook answers Unknown, the retry
  fails and the slot is parked again. The test states that this is a misuse; it does not
  endorse it, and the adapter never consults or advances the owner's bookkeeping.

DOCUMENTATION ADDED (header, no behaviour change)
  - NotFreed leaves the record, its size and its device-visible pointer exactly as they were,
    and says why.
  - The release hook does not synchronize; the owner calls its synchronize hook first, so an
    owner-driven release is safe by construction, and a caller that calls the hook directly owns
    the barrier obligation itself. Pinned by stage 32, which also shows the owner's barrier
    visits every declared stream and frees nothing when one fails.
  - Ambiguity: more than one live claimant is answered Unknown with no runtime call, both
    records stay live, the break is reported on every attempt, and there is no repair path
    because picking a winner would be a double free. Pinned by stage 30 (three attempts, no
    free, both records live, unrelated work still possible).
  - A fate recorded against the owner's own records cannot reach this adapter; the record here
    stays parked for the adapter's life.
  - A refused init writes nothing: ops, records, streams, expected_device and the diagnostic
    error fields keep what they had, so a refusal cannot erase the record of a held allocation.
    Pinned by stage 33.

TESTS, 33 STAGES
  1-23 as before (init refusals allocate nothing, dispatch from ownership not alignment or
  category, request/snapshot disagreement, the three free outcomes and untracked pointers,
  driver error as Unknown and never retried, NotFreed keeps the record, misalignment refused and
  freed or retained, mapped alias failure freed or retained, every declared stream synchronized
  and fail-closed, release path allocates nothing, the published plan through the owner, rollback
  then a fresh pass, sync failure frees nothing, an unresolved free blocks both layers, retry
  after a definitely-still-held free, reinit refused while holding records, lookup returns only
  live records, device-only plan needs only device ops, release identity prefers the live record,
  tap-ring and totals parity, device mismatch refused before allocating, device-visible overlap
  refused).
  24 parked pointer outranks a released one across records (h9/h12 address reuse, addresses
     chosen by the test).
  25 stale released identity is dropped between passes.
  26 every live record carries a usable device alias; all live device extents pairwise disjoint.
  27 owner cannot silently unbind a parked allocation (bytes leave only through a reported free).
  28 not freed keeps a usable device alias, and the overlap guard still sees it.
  29 alias success with a null pointer is refused.
  30 ambiguous pointer refused until the table is sound.
  31 owner resolver misuse does not move the adapter.
  32 release hook does not synchronize; the owner's barrier comes first and fails closed.
  33 refused init preserves the adapter and its last diagnostic.
  No test uses an owner resolver to make anything work; stage 31 uses it only to show that it
  cannot.

CHECKS, final source, reproduced by
  /mnt/srcds/land-nemochonk/probes/nc_dflash2_alloc_adapter_20261224/run_checks.sh
  g++ 15.2.0 C++20 / C++17 -Wall -Wextra -Werror -O1   build 0, run 0, PASS 33/33 each
  clang++ 21.1.8 C++20                                  build 0, run 0, PASS 33/33
  g++ ASAN+UBSAN+_GLIBCXX_ASSERTIONS -O1 -g             build 0, run 0, PASS 33/33,
                                                        no leak, no UB, no assertion report
  header double include (twice in one TU)               0
  nvcc 13.1 -arch=sm_80 compile only, host -Werror      0
  hipcc 6.1.40091 ROCm 6.1.0 gfx906 compile only        0
    without --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 the same command fails with
    "member access into incomplete type '__normal_iterator'" - the documented machine fact,
    reproduced rather than assumed
  reviewer index_probe.cpp against this header          exit 1 (expected: that API is gone)
  reviewer pre-fix binary                                exit 0 (still prints the round-3 defect)
  mutation 18/18 CAUGHT: A dispatch by alignment, B Unknown reported as Freed, C only the first
  stream synced, D no cycle reset, E orphan not retained, F unresolved does not block, G identity
  first match, H no tap parity, I no overlap check, J no totals parity, M no device check,
  N ready requires mapped, S parked not consulted before released, T released identity kept,
  U mapped alias assumed equal, M1 NotFreed drops the alias, M2 null alias accepted,
  V ambiguous pointer frees a claimant.

EVIDENCE, ABSOLUTE PATHS
  /mnt/srcds/land-nemochonk/probes/nc_dflash2_alloc_adapter_20261224/
    run_checks.sh, statuses.txt, commands.txt, tool_versions.txt, source_sha256.txt
    run_gcc20.log run_gcc17.log run_clang20.log run_gcc20_assert.log  33 stages each
    build_*.log, runtime_check.cu, runtime_check_nvcc.o, runtime_check_hip906.o
    build_hipcc_601_gfx906_without_gcc_pin.log      the failing control run
    review_index_probe_prefix_output.log            the round-3 defect, kept
    index_probe_review, build_index_probe_review.log  that API no longer existing (current run)
    mutation/summary.txt, mutation/report.txt, mutation/mut*/{build,run}.log
    reviewer_mutants/{build,run}_mutM1.log, ..._mutM2.log   the reviewer's mutated headers failing
                                                            this test, rebuilt every run
    ARCHIVE.txt and archive/                        superseded evidence, segregated not deleted
      archive/withdrawn_round3_api/   the index-API probe and its logs
      archive/superseded_mutants/     the six mutants aimed at the withdrawn API
      archive/superseded_runs/        an older compile log and a hand-built scratch binary
  Relative "probes/" resolves against /mnt/srcds/land-nemochonk, the worktree's parent; there is
  no merge/probes/. All paths above are written in full.

PARKED STATE, STATED
  An unresolved free and an orphan are terminal: the record keeps its pointer, its size and the
  outcome that left it unclear, it is counted by unresolved_count/bytes or orphan_count/bytes and
  reachable by orphan_at, acquire refuses for the rest of the adapter's life, release answers
  Unknown without calling the runtime, and reinit is refused. The owner counts the same bytes and
  refuses acquire, release and forward. Nothing in the owner's own bookkeeping changes that. A
  process that cannot establish the fate reports those numbers and stops using the pair.

SKIPS AND LIMITS
  No device execution, no GPU allocation, no engine or runtime wiring, no performance claim; the
  real CUDA/HIP ops were compiled, never run. Not registered in CMake (another lane owns
  engine/CMakeLists.txt). No commit: merge/ is a linked worktree mid-merge (MERGE_HEAD 7c98495a)
  and staging belongs to the merge, so the files stay untracked on nemochonk-merge. brainfile.txt
  not written here; this file is the entry text.
  Remaining limits: over-alignment above what the runtime delivers is refused, not manufactured;
  the overlap check is numerical and conservative and does not see the target's tap ring;
  mapped-memory coherence stays the caller's discipline; stream attribution is by declaration
  only; nothing here proves a free at driver or kernel level. An ambiguous pointer is reported,
  never repaired.
