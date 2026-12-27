2026-12-24 DFlash2 buffer ownership contract (host header + host test only)

Files owned by this lane, all host-only and untracked:
  engine/include/strata/nemochonk/nc_dflash2_buffer_owner.hpp   996 lines
  engine/tests/nemochonk/test_dflash2_buffer_owner.cpp         2109 lines, 32 stages
  journal/dflash2-buffer-ownership-2026-12-23.md (this file)
The owner also uses dflash2_buffer_detail::ranges_overlap() from
engine/include/strata/nemochonk/nc_dflash2_buffers.hpp, which this lane added in the
first round; that header is now being edited again by another writer (mtime 00:43,
current sha256 8f0992e2...), so its hash is not pinned by this lane. The helper this
header calls is unchanged. No CMake edit, no allocator/CUDA/HIP/stream/launch, no
engine wiring, no GPU, prod, network or staging. Nothing committed or staged.

CONTRACT

Who owns what
  The plan says what must exist and how big; the owner tracks which allocation a slot is
  bound to, who may free it and when. DraftDevice and DraftHostMapped entries are
  allocated by dflash2_owner_acquire() and live until dflash2_owner_release(). The one
  TargetTapRing entry belongs to the target: it is borrowed for exactly one forward by
  dflash2_owner_begin_forward() and dropped by dflash2_owner_end_forward(), never
  allocated, freed or retained by the owner.

Environment, checked before the first allocation
  Exactly one GPU, no peer device, allocation device == compute device, non-empty plan,
  per-entry element*element_bytes == bytes, power-of-two alignments, unique names,
  ownership/lifetime pairing, exactly one borrowed tap entry, and plan buckets equal its
  entries and its total. The target's observed max tap rows must equal plan.max_tap_rows;
  when capture is enabled the pinned capture gate must also pass. The plan must carry at
  least one draft-owned entry, because an owner that owns nothing can never run a forward.

Short forwards
  Capture writes 1..Tmax rows, so a forward may capture fewer than Tmax. Only T == 0 and
  T > Tmax are rejected. The borrowed extent is rows * nc_dflash2_tap_row_bytes(); the
  slot keeps its immutable planned size and a separate claimed_bytes records what is
  actually bound, so overlap and accounting compare captured extents, never the whole
  ring. The ring start must satisfy the tap entry's allocation alignment, which plan_ok
  pins to at least the published device alignment (256 B) because every tap reader in
  this tree performs vector accesses.

Free outcomes (the corrected seam)
  A free has three outcomes and the seam says so:
    Freed    the allocation is definitely gone and the caller no longer owns the pointer.
    NotFreed the allocation is definitely still held, so a retry is safe.
    Unknown  not established. Neither answer may be substituted.
  Reporting Freed for a free that did not happen hides a live allocation; reporting
  NotFreed for one that did happen makes the owner free it twice. A bool has no room for
  "not established", so no boolean adapter exists here and none may be added unless it
  can establish the side of every failure. Clearing a driver's last error and then
  calling the free does not prove that free's outcome: the call can still fail, the clear
  says nothing about the allocation, and an error returned by a free can belong to an
  earlier asynchronous operation. A future CUDA adapter must map a failed cudaFree to
  Unknown unless it has stronger, verifiable evidence.
  Unknown parks the slot as FreeUnresolved. It keeps counting in owned_bytes and in
  unresolved_bytes, is never retried, and blocks acquire, begin_forward and init until
  dflash2_owner_resolve_unresolved() records a fate the allocator owner has actually
  established. Leaving an owner unresolved forever is the safe resting state.

Resolution is an assertion of fact
  resolve_unresolved() is not a way to make the owner look clean. Freed means the
  allocation is definitely gone: passing it for a free that did not happen forgets a live
  allocation that nothing will ever free or report. NotFreed means it is definitely still
  held: passing it for a free that did happen re-arms the slot and the next retry or
  release frees the same pointer twice. When the fate cannot be established, do not call
  it at all. Both hazards are demonstrated in the evidence directory by
  resolve_hazard_probe.cpp with ASAN.

Release and retry
  Release synchronizes the consuming stream once before the first free; a failed or
  absent synchronization frees nothing. Each free's own outcome decides its slot. true
  from either release or retry means every free it attempted is definitely done and no
  unresolved free remains. Through release the pending list is rebuilt, never appended, so
  repeating a release cannot queue the same slot twice; retry skips slots that are no
  longer FreePending. The one append path is resolve_unresolved(NotFreed), which re-arms a
  single slot, so the list order is the release order plus that later index and nothing may
  depend on it - retry frees each entry independently. A retry that turns a NotFreed into
  an Unknown reports failure and names the unresolved slot, because it made no progress on
  that allocation.

Malformed owners
  Every public entry point requires an owner that dflash2_owner_init() accepted: a
  non-empty plan, one slot per entry and a usable acquire/release/ctx seam. A default,
  hand-cleared or shrunk owner is refused instead of dereferencing a hook pointer or
  indexing one vector by the other's length. A plan and slot table shrunk together still
  passes that check, so recorded pending and unresolved indices are reported through a
  bounded name helper rather than by indexing the plan.

DEFECTS FIXED, EACH WITH A REPRODUCTION

Round 1 (audit ses_d5b004e60ffe5MCF81Png2AbIx)
  1 Repeated release appended failed frees, so one retry could free a slot twice; release
    now rebuilds the list. Stage 13.
  2 Tap rows required equality with Tmax, rejecting the normal short forward; 1..Tmax is
    now accepted with a captured-extent check. Stage 14.
  3 Re-init over an owner that still held buffers lost the only record of them; init now
    refuses and builds aside. Stage 15.
  4 A default-constructed owner reached the allocator; owner_ready() refuses it. Stage 17.
  5 A failed init could leave caller data half-written; it now builds aside and moves.
    Stage 16.

Round 2 (Oracle ses_d658a9e83ffeqRDEEMS1vexOgN)
  6 The header told an adapter to report true on an unknown free. Replaced by the
    tri-state outcome and the contract above. Stages 18, 19, 21.
  7 Malformed owners could segfault or read out of range. owner_ready() at every entry
    point. Stage 22.
  8 Tap alignment was only as strong as the plan claimed; plan_ok now pins it. Stage 24.
  9 The captured-extent overlap check was asserted by value but not by use. Stage 23.
 10 Doubled "buffer owner: " prefix on plan and borrow paths. Stage 25.
 11 A plan with only the tap ring initialised and "acquired" nothing. Refused now.

Round 3 (re-review ses_d5b004e60ffe5MCF81Png2AbIx, findings A-E)
  A retry_pending_frees returned true right after creating an Unknown (pending empty,
    unresolved 1, err empty), contradicting release. It now reports failure and names both
    remaining sets. Stage 26.
  B resolve_unresolved() documented only that "the caller has established the fate". The
    doc now states the proof obligation and both hazards: a wrong Freed forgets a live
    allocation, a wrong NotFreed re-arms a double free, and an unestablished fate must
    stay unresolved rather than be guessed. Demonstrated by resolve_hazard_probe.cpp
    (ASAN double-free on the NotFreed path; owner reports clean with one live block on the
    Freed path).
  C release still read o.plan.entries[o.unresolved_frees[0]].name, which is out of range
    when the plan and slot table are shrunk together - that passes owner_ready. Both
    release and retry now use a bounded entry_name() helper. Stage 27, run under
    _GLIBCXX_ASSERTIONS so the old code aborts instead of reading garbage.
  D Stage 20's "ring starts one row before an owned buffer" case sat inside an unasserted
    if, so a geometry change would silently delete it. The preconditions are asserted and
    the check always runs.
  E This journal and the brainfile carried stale line counts (795/1582) and a stale
    journal hash. Corrected to the measured 845/1708 lines and 27 stages.

Round 4 (Oracle ses_d658a9e83ffeqRDEEMS1vexOgN, findings F1-F3)
  F1 The failure-behaviour bullets claimed every rejection happens before the first
    allocation and that a failed acquire ends with no owned buffers. Both were false after
    the tri-state change: the misalignment, overlap and byte-total checks run after that
    call has allocated, and a rollback whose frees report NotFreed or Unknown leaves the
    slots counted (pending or unresolved). The bullets now say so and tell the caller to
    inspect the owner, not only the return value, before release or reinit.
  F2 (superseded by F-4.1..4.3 in round 5: a swap-based assignment was itself unsafe, so the
    type now has no assignment at all) The owner was copyable, so a copy of a live owner could
    free the same pointers. The copy constructor and copy assignment were deleted, and move
    construction and assignment exchanged the whole record through swap(), so no slot was
    reachable from two owners and a move dropped nothing: the destination's previous record
    was left in the source. That is why the one move this header performed, in
    dflash2_owner_init(), was only into an owner it had just verified held nothing.
    Compile-time static_asserts in the test rejected a copy and required a noexcept move;
    stage 28 moves an empty and a live owner, checks a moved-from owner is refused by every
    entry point, checks reinit of a moved-in record is refused, and checks the moved record
    frees each allocation exactly once. mutN (copy restored, build fails on the
    static_assert) and mutO (the transfer forgets owned_bytes, stage 28 fails) prove both
    halves.
  F3 "re-derives nothing" in the scope list was false: plan_ok() revalidates the supplied
    plan (entry bytes from elements and element size, ownership buckets, totals, tap row
    geometry, alignment, ownership/lifetime pairing, the target's observed tap rows). The
    bullet now says the header never chooses placement or sizing but does revalidate.
    Code-only proof: the pre-round-4 header is reconstructed byte-exact at
    owner_before_f1f3_reconstructed.hpp (sha 678d805c..., 854 lines); after stripping "//"
    lines the diff is code_only_f1f3.diff, 38 lines: <utility>, the special members and
    swap(). No other code changed.

Round 5 (independent move audit, findings F-4.1..F-4.4)
  F-4.1..4.3 The swap-based move assignment was unsafe, not merely unnecessary: assigning
    over a live owner put that owner's record into the doomed temporary, where it was
    destroyed with nothing freed and nothing reporting it - the exact silent leak the
    round-4 comment claimed a move could not cause. Public move assignment (copy assignment
    was already deleted) is now deleted, the unused public swap() with it, and the type has
    no assignment at all. Move construction stays and is the only public transfer: the
    destination is newly constructed, so nothing is displaced, and the source is left
    default-constructed. dflash2_owner_init() installs its built record through a narrow
    internal take_record() that moves each member into the destination and resets the source
    member by member; its guards (open forward, owned bytes, pending frees, unresolved frees,
    any bound slot) run before the call, so the destination is provably empty. The test now
    requires !std::is_move_assignable and !std::is_assignable<&,&&>, and stage 28 uses move
    construction only, then checks the moved owner frees each allocation exactly once.
  F-4.4 The header now says outright that the type has no destructor and never frees on
    destruction, so destroying a live owner loses the record the same way assignment would,
    and that a moved-from owner is a default-constructed owner: acquire/release/retry/
    begin/end refuse it, dflash2_owner_init() accepts it again, which is how one is reused
    after its record moved. Stages 29 and 30 cover moves of a record holding a pending free
    (retried once, exactly once), an unresolved free (reported, never retried) and an open
    forward with its borrowed tap ring (the moved owner ends the borrow, the ring is never
    freed). mutP (assignment restored -> build fails on the static_assert), mutQ (source keeps
    the moved bytes -> stage 28), mutR and mutS (transfer drops pending_frees /
    unresolved_frees -> stage 29) prove the new code.
  Code-only proof: code_only_after_f1f3.txt (the round-4 code extraction, sha 99ebfc53) vs
  the current header with comment lines stripped -> code_only_f5_round_only.diff, 52 lines:
  the special members, take_record(), the move constructor definition and init's call site.

Round 6 (independent audit ses_d5b004e60ffe5MCF81Png2AbIx, findings F-5.1 and F-5.2)
  F-5.1 The transfer that installs a record was a free function in a detail namespace, so
    any caller could hand it a destination that still held buffers or the owner itself.
    Either way a live record was destroyed with nothing freed and nothing reporting it:
    transfer_misuse_probe.cpp shows it against the pre-fix header (sha 9b1c75a5, kept as
    owner_before_f51_f52.hpp) as LIVE_DESTINATION_RECORD_DROPPED_SILENTLY and
    SELF_TRANSFER_DROPPED_THE_RECORD. The transfer is now a private member of the owner with
    two callers, move construction (fresh destination, distinct source) and
    dflash2_owner_init() (a friend that builds aside and refuses a destination with an open
    forward, owned bytes, pending or unresolved frees, or a bound slot). The same probe no
    longer compiles against it: "take_record(...) is private within this context". No
    runtime refusal was added on purpose: the conditions cannot be reached from the two
    callers, so a guard there would be untested code, and a "no" answer from a transfer
    would still leave the caller holding the lost record. Private access is the prevention.
    init keeps the same public behaviour, including re-init of a released owner, whose plan
    and unbound slot table stay and are simply overwritten (stage 32 pins the refusals and
    the counters that survive them).
  F-5.2 A moved-from owner is now pinned field by field, including the facts (so
    dflash2_owner_capture_enabled() is false), the hook seam, the plan, the slot table, both
    free lists, both byte counters and forward_open. The test helper
    check_moved_from_is_empty() does this in stages 28, 29, 30 and 31. Stage 31 moves an
    owner while its forward is open and then re-initialises and acquires the moved-from
    owner; the moved record keeps the borrow, the fresh one has none, and both release
    independently with the target's ring never freed. Stage 32 pins init's failure path
    (live, then pending record) and shows that a refused init allocates nothing, keeps every
    slot bound and leaves the old seam in place. The transfer's noexcept promise is now
    checked at compile time: six static_asserts require non-throwing copy assignment for the
    facts and hooks, non-throwing move assignment for the plan and the two vectors, and
    non-throwing default construction for the three reset members.
    Scope of the remaining limit, stated in the header: the record's fields are public so an
    adapter can read them, which also means a caller can rewrite them, and nothing here can
    tell a record that was never filled from one edited to look empty; the type has no
    destructor and frees nothing on destruction, so a live owner destroyed without release
    loses its record. Those two limits are the caller's to respect; the private transfer
    only removes the in-tree operation that lost records by mistake.
  Code-only proof: owner_before_f51_f52.hpp (the round-5 header, sha 9b1c75a5, byte exact)
  vs the current header with comment lines stripped -> code_only_f51_f52.diff, 78 lines:
  <type_traits>, the private take_record declaration and friend, the six static_asserts,
  the transfer body moved from the detail namespace into the member, and the two call sites.

Round 7 (final review ses_d5b004e60ffe5MCF81Png2AbIx, findings F-6.1..F-6.3, no design change)
  F-6.1 check_moved_from_is_empty() now pins the moved-from plan's scalars, not only its
    entry list: the six span-ring scalars, every layer's span and ring, and the eight plan
    totals. A reset that kept the geometry would have left the moved-from owner looking like
    a plan without slots.
  F-6.2 the registered test now holds the transfer private by assertion, not by convention:
    a SFINAE probe (transfer_is_reachable) is well-formed only when the member is
    nameable, and static_assert(!...) fails the build otherwise. Making the transfer public
    again (mutX) now fails the test build with "take_record() must stay private; a
    reachable transfer drops records" in addition to the misuse probe compiling.
  F-6.3 the "default-constructed or hand-tampered owner is refused" bullet was overbroad.
    owner_ready() refuses a default-constructed owner and one whose plan, slot table and
    seam disagree; it cannot detect a caller who edits the fields and keeps those three
    consistent. The bullet now says exactly that and points at the public-fields limit.

CHECKS (evidence probes/nc_dflash2_buffer_owner_20261223)

  g++ 15.2.0 C++20 -Wall -Wextra -Werror -O1            build 0 run 0  PASS 1/32..32/32
  g++ 15.2.0 C++17 same flags                           build 0 run 0  PASS 1/32..32/32
  clang++ 21.1.8 C++20 same flags                       build 0 run 0  PASS 1/32..32/32
  g++ ASAN+UBSAN                                        build 0 run 0  no leak/UB report
  g++ ASAN+UBSAN + _GLIBCXX_ASSERTIONS                   build 0 run 0  no leak/UB/assertion
  header double include                                 build 0
  sibling builds and runs all 0: nc_dflash2_absorb_test, nc_dflash2_block_test,
    nc_dflash2_head_test, test_dflash2_hproj_plan, test_dflash2_head_plan,
    test_dflash2_hproj_launch, test_dflash2_buffers, test_dflash2_weights,
    test_dflash2_taps, test_dflash2_ring_state
  mutation check 24/24 caught, including mutX (transfer made public again: the misuse
    probe compiles and reproduces the loss, mutation/README.txt maps each mutant)
  transfer misuse probe: pre-fix header compiles and runs, prints
    LIVE_DESTINATION_RECORD_DROPPED_SILENTLY and SELF_TRANSFER_DROPPED_THE_RECORD; the
    current header fails to compile with "take_record(...) is private within this context"
  registered CMake test, no CMake edit, 32/32 stages in each pre-existing tree:
    build-nemochonk-cpu ctest #27, build-both ctest #329, build-cpu-check ctest #284
  resolve hazard probe: leak path exits 0 reporting OWNER_REPORTS_CLEAN_WHILE_ONE_
    ALLOCATION_IS_STILL_LIVE; double-free path aborts under ASAN with "attempting
    double-free"

Hashes, line counts and tool versions are in probes/nc_dflash2_buffer_owner_20261223/
source_sha256.txt, statuses.txt and tool_versions.txt. They are kept outside this file
because a hash written here would not describe the file that contains it.

SKIPS AND LIMITS
  No real allocator, device, stream or engine wiring; no mapped-memory coherence; no GPU
  execution or performance claim. Tmax is trusted from caller facts and only cross-checked
  against the plan. The free contract is an obligation the header cannot enforce against a
  hook that lies; what it can do, and now does, is refuse to invent an answer, keep a
  possibly-live allocation counted, never retry it, and never report success while it
  remains.
  CMake registration was not done by this lane: the selector writer owned
  engine/CMakeLists.txt and engine/src/nemochonk/pack/CMakeLists.txt while it was active.
  A later fixer lane registered the test on 2026-12-24 (engine/CMakeLists.txt guarded
  host-only block "test_dflash2_buffer_owner" with cxx_std_20 and strata_warnings, and
  nemochonk_add_test(test_dflash2_buffer_owner) in engine/src/nemochonk/pack/
  CMakeLists.txt). I did not edit that configuration; I built and ran the registered
  target in the three pre-existing build trees (build-nemochonk-cpu, build-both,
  build-cpu-check) and all 32 stages pass in each, but this says nothing about a fresh
  configure, another backend, or a CUDA/HIP build.
