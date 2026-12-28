option A device-local probe design, 2026-12-28
read-only investigation and design, no code edits, no build, no GPU

1. What is blocked today, and where
2. What the probe needs from seq/probs
3. Why host_mapped_alias is refused, and why a flush path cannot exist on this stack
4. Option A (recommended): device-local seq/probs plus an explicit D2H copy-back
5. Option B (documented fallback): coherent mapped state
6. Option C (rejected): flush/invalidate
7. Flag and opt-in behaviour, fail-closed rules
8. Touch list with snippets
9. What can be tested on the host, what needs a GPU window
10. Open questions for Oracle

================================================================================
1. WHAT IS BLOCKED TODAY, AND WHERE
================================================================================

Step 0 on gfx906 + ROCm 6.1.0 userspace printed host 0x7f8c3a6a4000 and alias
0x7f8c3a6a4000, the same address (out/nemochonk_window_20261227/step0_mapped_alias.txt).
hipHostGetDevicePointer returns the host pointer, so the plan's DraftHostMapped
seq/probs entries resolve to host_mapped_alias.

The probe then refuses by name at
  engine/include/strata/nemochonk/nc_dflash2_draft_probe_wiring.hpp:160-165
and the same statement is repeated in the engine's declaration comment at
  engine/src/nemochonk/nc_engine.hpp:431-433 (note: engine/src, not engine/include).

The refusal is at request time, not at load: HTTP -> nc_dflash2_probe_seam
(engine/src/nemochonk/nc_dflash2_probe_seam.hpp:184) -> NcEngine::dflash2_draft_probe_step
(engine/src/nemochonk/nc_engine.cu:3986) -> dflash2_draft_probe_wiring
(nc_dflash2_draft_probe_wiring.hpp:461) -> dflash2_probe_select_mapped_mode (:107).
The full model is already loaded at that point, which is why the probe boot costs ~53 GiB
of reads before it can refuse. The plan shape is decided earlier, at load, so any fix
must decide the plan at load and keep the request-time gate.

================================================================================
2. WHAT THE PROBE NEEDS FROM seq/probs
================================================================================

Four pointers, fixed extents, one pipeline (nc_dflash2_draft_step.hpp:360-371):

  seq_host    uint32_t*   exactly 64 bytes (16 u32)     host memory the step reads
  probs_host  float*      exactly 60 bytes (15 f32)     host memory the step reads
  seq_device  void*       exactly 64 bytes              what the selector writes
  probs_device void*      exactly 60 bytes              what the selector writes
  mode        HostMappedAlias or DeviceLocalCopyBack

seq[0] is the pending token the step publishes before the walk; seq[1..15] and
probs[0..14] are the walk's outputs (nc_dflash2_draft.hpp:182-203). The step reads
seq_host[0] and the 15+15 outputs after the drain (nc_dflash2_draft_step.hpp:1209-1222)
and copies them into Dflash2DraftStepResult (:1243-1245).

Who writes them today:
  publish_seq0  engine/src/nemochonk/nc_engine.cu:3870-3890
                seq_host[0] = pending_token, then cudaMemcpyAsync H2D of the whole 64 bytes
                into seq_device on the step's stream. Already a real copy, not a CPU-side
                write into device memory.
  selector      nc_dflash2_probe_selector nc_engine.cu:3892-3921 ->
                nc_dflash2_selector_linear_bf16 ->
                nc_dflash2_draft_walk_bf16 writes seq[1..15] and probs[0..14]
                (engine/src/nemochonk/nc_dflash2_draft_device.cu, launchers via
                nc_dflash2_selector_device.cu:64-105)
  sync          cudaStreamSynchronize nc_engine.cu:3923-3933
  acquire       nc_engine.cu:3935-3960, blocking cudaMemcpy D2H of 64 and 60 bytes into
                seq_host/probs_host

Two consequences that shape the design:

  (a) publish and acquire already use runtime copies in both directions, so a
      device-local seq/probs needs NO change to the stage callbacks. Only the pointer
      resolution and the plan change.
  (b) In HostMappedAlias the acquire callback would copy a range onto itself
      (seq_host == seq_device), which the step header explicitly says must not happen
      ("acquire invalidates the ranges after the drain. No copy is involved.",
      nc_dflash2_draft_step.hpp:334-337). So accepting the alias case is not a one-line
      change on the gate; it also needs an engine-side mode branch.

Where the buffers come from today (all host-mapped, plan nc_dflash2_buffers.hpp:452-463):
  seq      Dflash2BufferOwnership::DraftHostMapped, 16 x 4 = 64 B, 4-byte alignment
  probs    Dflash2BufferOwnership::DraftHostMapped, 15 x 4 = 60 B, 4-byte alignment
  ids      Dflash2BufferOwnership::DraftHostMapped, 16 x 4 = 64 B (never used by the probe)
  emb_rows_host DraftHostMapped, 98304 B (the staging host rows; unaffected by this work)

The allocator turns every DraftHostMapped entry into
  ops.alloc_host_mapped (cudaHostAlloc(cudaHostAllocMapped)) plus
  ops.mapped_device_ptr (cudaHostGetDevicePointer)
(nc_dflash2_alloc_adapter.hpp:16-18, :813-827; engine ops at nc_engine.cu:76-99, table
at :217-228), and
records the answer per record (device_ptr, coherent_established).
On this stack the alias is the host pointer, so the owner slot ptr (host) and the record
device_ptr (alias) are one address.

Is there another buffer path for real drafting on gfx906? No. dflash2_draft_step() has
exactly one caller in the tree (nc_engine.cu:4277, inside the probe). No engine draft loop
exists yet; the only device consumers of seq/probs are the selector composition and the
pinned TensorFold reference, whose flush/invalidate discipline is documented at
engine/src/nemochonk/nc_dflash2_selector_device.cuh:50-56 and
engine/include/strata/nemochonk/nc_dflash2_selector_launch.hpp:74-84. The probe is the
first consumer, so there is no proven alternative path to copy.

--dflash2-multi-gpu does not change any of this: it only spreads tap capture. The draft
session's allocation device is the head GPU (nc_engine.cu:5212-5221) and the require
allocation_device == compute_device holds (nc_dflash2_session.hpp:365-368), so the
device seq/probs buffers would live on the head GPU in both regimes.

================================================================================
3. WHY host_mapped_alias IS REFUSED, AND WHY A FLUSH PATH CANNOT EXIST HERE
================================================================================

The gate is doing what it documents. It cannot tell "mapped memory the CPU may read after
a sync" from "mapped memory the CPU may read stale", so it refuses the identity case
rather than hand out a possibly stale read (nc_dflash2_draft_probe_wiring.hpp:27-33).

Two separate facts, and they must not be merged.

(a) There is no flush or invalidate call to make. HIP has no equivalent of cuMemHostFlush,
    hipHostFlushMappedRange or hipHostInvalidateMappedRange.
    /opt/rocm-6.1.0/include/hip/hip_runtime_api.h has no such symbol; the only related
    names are hipHostMallocCoherent 0x40000000 and hipHostMallocNonCoherent 0x80000000
    (:718, :721), plus hipFlushGPUDirectRDMAWrites for RDMA (:548). A flush path is
    therefore not writable on this stack at all, whatever the build does about coherence.

(b) The shim this build actually compiles against does NOT force coherence on Linux.
    The booted standalone gfx906 build force-includes
    engine/include/strata/hip_compat/cuda_runtime.h (engine/src/nemochonk/CMakeLists.txt
    :135-142, and the -include in out/window_binaries_20261227/standalone_gfx906_build/
    build.ninja:50-51 and :61). Its host_alloc adds hipHostMallocCoherent only inside
    #if defined(_WIN32) (cuda_runtime.h:157-167), so on Linux it passes plain
    hipHostMallocMapped. engine/include/strata/platform/hip_compat/strata_hip.h:114-122
    does force coherence on every mapped allocation, but that is a different shim and it
    is not the one nemochonk_core is built with. Do not cite it as this build's behaviour.
    Consequence: on Linux gfx906, seq/probs are mapped but coherence is neither requested
    nor recorded, which is the second reason the alias case cannot be read directly.

So the dispatch is: coherence has to be *chosen at allocation* (and on HIP it cannot be
verified or repaired afterwards), or avoided entirely. Option A avoids it.

================================================================================
4. OPTION A (RECOMMENDED): DEVICE-LOCAL seq/probs PLUS EXPLICIT D2H COPY-BACK
================================================================================

Idea. Make the two state buffers ordinary device allocations (hipMalloc), let the selector
write device memory, publish seq[0] with the existing H2D copy, and copy the results back
with the existing blocking D2H copy into a plain host staging array owned by the probe call.

Why this is the right shape here:
  - it needs no coherence property, no flush and no unified-addressing assumption, so it is
    the same code on CUDA and HIP and on every card;
  - publish_seq0 and acquire already do exactly these two copies (nc_engine.cu:3870, :3935),
    so no stage callback changes;
  - it closes the "plan-ownership gap" the step header names as the one missing piece
    (nc_dflash2_draft_step.hpp:175-190) instead of working around it;
  - every decision it adds is host-testable (plan, gate, adapter, selector validator), which
    option B is not.

The four pieces:

4.1 A plan option, not a new ownership value.
    Add to Dflash2BufferPlanOptions (nc_dflash2_buffers.hpp:131-136):
        bool seq_probs_device_local = false;   // opt-in: seq/probs are device buffers
    In dflash2_buffer_plan (:456-462) the seq and probs entries choose ownership and
    alignment from it:
        const Dflash2BufferOwnership state_own = opts.seq_probs_device_local
            ? Dflash2BufferOwnership::DraftDevice
            : Dflash2BufferOwnership::DraftHostMapped;
        const uint64_t state_align = opts.seq_probs_device_local
            ? nc_dflash2_buffer_device_alignment_bytes
            : nc_dflash2_buffer_host_alignment_bytes;
    Bytes stay 64 and 60, min_alignment stays 4, and the per-ownership byte buckets
    (:324-328) follow automatically: with the option on,
        draft_owned_host_bytes   98492 -> 98368   (ids 64 + emb_rows_host 98304)
        draft_owned_device_bytes 181732608 -> 181732732
    ids stays DraftHostMapped, so the mapped allocation path is still exercised.
    Nothing else in the plan changes, so a default call produces the identical plan.

4.2 The selector validator accepts a device entry for these two names, and only as a pair.
    dflash2_selector_launch_args refuses any plan whose seq/probs ownership is not
    DraftHostMapped (nc_dflash2_selector_launch.hpp:383-420, ownership compare at :407).
    Two changes, and the second is required, not optional.

    (a) Per-entry admission. Add a field to ExpectedEntry,
            bool device_local_ok;   // seq/probs only
        set true for "seq" and "probs", false for the rest, and relax the ownership test to
            if (e->ownership != x.ownership &&
                !(x.device_local_ok && e->ownership == Dflash2BufferOwnership::DraftDevice))
                return fail(...);

    (b) Pair consistency, as its own rule after the expected-entry loop (:420), because (a)
        alone is not fail-closed. With (a) only, the loop accepts seq DraftDevice while
        probs is still DraftHostMapped: probs matches x.ownership exactly, and seq is
        admitted by device_local_ok. Nothing else in the function compares the two entries -
        the loop compares each entry to its own table row (:401-420), and the head_vocab,
        chunks and absorb_batch_rows checks (:365-374) are plan-wide scalars, not per-entry.
        So the mixed plan would be accepted, and the probe would then run with one mapped
        state buffer and one device buffer, which is exactly the case the wiring gate refuses
        with "the seq and probs pointers disagree on host/device identity". The refusal must
        be here as well, so a hand-built plan cannot reach a device call at all:

            const Dflash2BufferEntry* seq_e   = dflash2_selector_detail::find_entry(plan, "seq");
            const Dflash2BufferEntry* probs_e = dflash2_selector_detail::find_entry(plan, "probs");
            // both are non-null here: the loop above refused a missing entry
            if (seq_e->ownership != probs_e->ownership)
                return fail("buffer plan seq and probs entries disagree on ownership: the two
                             state buffers must both be host-mapped or both be device-local");

        Both entries are already looked up and proven present by the loop, so this adds no
        new lookup path. The message names the pair, so a mixed plan reads as what it is
        rather than as one entry being wrong.

    The byte, alignment and range checks (:409-419, :503-527) are ownership-agnostic and
    already accept a 256-byte-aligned device pointer against a 4-byte requirement. The
    "seq is the single in-place buffer" overlap logic (:593-620) is unchanged, and it
    matters more here because a real device buffer makes the in-place read/write visible.

    Note the layers, so the rules are not confused: this pair rule is about the *plan*
    (both entries agree), while R4 in section 7 is about the *lookup* (both host views are
    staging or neither is). Both are needed; neither subsumes the other.

4.3 The probe resolves host views from a staging array instead of the owner slot.
    Today the engine reads the host view from the owner slot (nc_engine.cu:4051-4060),
    which for a device-local plan returns the *device* pointer and would re-create the
    identity the gate refuses. So the host side becomes probe-local memory:
        struct Dflash2DraftStepCtx {
            ...
            std::vector<uint32_t> seq_host_staging{16, 0u};
            std::vector<float>    probs_host_staging{15, 0.0f};
        };
    and the lookup is filled from the allocator records for the device side and from the
    staging arrays for the host side. The gate must be told the difference, otherwise its
    "the owner has no owned seq slot" message would lie.

    The gate has no plan input today: dflash2_probe_select_mapped_mode takes only
    const Dflash2ProbeMappedLookup&, and Dflash2ProbeMappedLookup carries no plan field
    (nc_dflash2_draft_probe_wiring.hpp:70-84). The plan ownership therefore has to arrive
    through the lookup, not be inferred inside the gate. Chosen API - four new defaulted
    fields on Dflash2ProbeMappedLookup, plus one optional const helper:

        Dflash2BufferOwnership seq_plan_ownership =
            Dflash2BufferOwnership::DraftHostMapped;
        Dflash2BufferOwnership probs_plan_ownership =
            Dflash2BufferOwnership::DraftHostMapped;
        bool both_state_entries_device_local() const noexcept;  // convenience only

    and the staging facts:

        bool seq_host_is_probe_staging = false;
        bool probs_host_is_probe_staging = false;

    The *_host_found comments become "a host view exists at this address" (owner slot when
    not staging, the probe's own staging when staging). All four fields default to the
    published plan's shape, so every existing aggregate initialisation and every existing
    test fixture keeps its exact meaning.

    Filled at nc_engine.cu:4051, from the plan the session validated, never from the flag:
        const Dflash2BufferEntry* seq_e  = dflash2_selector_detail::find_entry(session.plan, "seq");
        const Dflash2BufferEntry* probs_e = dflash2_selector_detail::find_entry(session.plan, "probs");
        mapped_lookup.seq_plan_ownership  = seq_e  ? seq_e->ownership  : Dflash2BufferOwnership::DraftHostMapped;
        mapped_lookup.probs_plan_ownership = probs_e ? probs_e->ownership : Dflash2BufferOwnership::DraftHostMapped;
    find_entry is dflash2_selector_detail::find_entry, nc_dflash2_selector_launch.hpp:286-292,
    not a helper in nc_dflash2_buffers.hpp. Reading the plan here is new; nc_engine.cu:4051
    reads only dflash2_owner_slot_ptr today and never touches session.plan for seq/probs.
    The existing selector block at nc_engine.cu:4150-4156 already proves session.plan is in
    scope at that point.

    Both staging flags must be true or both false; a half-staging pair is refused.
    Reported size for a staging host view must still be exactly 64 / 60 bytes.

4.4 The gate keeps its rule and only learns where the host view came from.
    dflash2_probe_select_mapped_mode (nc_dflash2_draft_probe_wiring.hpp:107-202) keeps
    requiring four distinct, aligned, non-overlapping, exactly-sized ranges and keeps
    producing DeviceLocalCopyBack. It gains one new first stage, before the pointer checks:

        plan-versus-staging agreement (new, first)
          - seq_plan_ownership DraftDevice  and !seq_host_is_probe_staging   -> named refusal
          - seq_plan_ownership DraftHostMapped and seq_host_is_probe_staging -> named refusal
          - the same two rules for probs
          - seq_host_is_probe_staging != probs_host_is_probe_staging        -> named refusal
          - an ownership that is TargetTapRing (not a state entry at all)   -> named refusal

    Everything after that stage keeps its present order and its present text: the
    *_host_found checks (:111-114), the *_device_found checks (:115-120), null, exact size,
    alignment, range fit, the identity comparison (:153-165) and the overlap matrix.
    The host_mapped_alias refusal at :160-165 stays verbatim: with the default plan it is
    still the answer, and it remains the only answer for any future caller that hands in an
    alias. In a DraftDevice plan with staging the two pairs differ, so that branch is simply
    not reached.

    Also update the two "plan still describes the pinned host-mapped layout" comments,
    because after this change the first half of that sentence stops being true whenever the
    option is on: nc_dflash2_draft_step.hpp:175-190 and nc_engine.cu:4150-4153.

4.5 Nothing else changes.
    publish_seq0 still writes 64 bytes host-to-device (now into a real device buffer).
    acquire still copies 64 + 60 bytes device-to-host with blocking copies after the drain.
    The adapter, the owner, the buffer view, the step and the report need no change: a
    DraftDevice entry is already handled everywhere (alloc via alloc_device, slot ptr is the
    device pointer, kind_for -> Device, no mapped calls required for it).
    hipMalloc returns at least 256-byte alignment, which is the alignment the option asks
    for; an under-aligned answer still fails closed as MisalignedAllocation.

================================================================================
5. OPTION B (FALLBACK, DOCUMENTED NOT RECOMMENDED): COHERENT MAPPED STATE
================================================================================

Idea. Keep the mapped plan, make the two allocations explicitly coherent and let the gate
accept the alias case when coherence was established per record.

Pieces: the engine's ops request hipHostMallocCoherent for these two entries (the adapter
already has the machinery: dflash2_host_mapped::host_mapped_flags() and per-record
coherent_established, nc_dflash2_alloc_adapter.hpp:337-430, :845-848, and the aggregate
accessor at :1066-1091 which no caller uses yet); the lookup carries one stated fact per
pair; acquire branches to "no copy, nothing to invalidate" when the pointers are the same.

Why it is not the recommendation:
  - it still rests on a device property nobody has measured on this box: that ROCm 6.1.0
    coherent mapped memory on gfx906 really makes a kernel's writes visible to plain CPU
    loads after a stream sync. Step 0 tested "a kernel reads the alias correctly", not
    "the CPU reads the kernel's write";
  - the shim this build compiles against only forces coherence on Windows
    (engine/include/strata/hip_compat/cuda_runtime.h:157-167 is inside #if defined(_WIN32),
    see section 3), so on Linux gfx906 it would need a new, deliberate flag path, and there
    is no flush or invalidate call to fall back on;
  - acquire must not copy a range onto itself, so this touches the engine's stage callbacks
    as well as the gate, and it cannot be verified without a GPU window;
  - it is HIP-specific and leaves the CUDA stack's alias case refused as it is today.
Cost: comparable to option A, weaker guarantee, worse testability.

================================================================================
6. OPTION C (REJECTED): FLUSH/INVALIDATE PATH
================================================================================

Not implementable on HIP (section 3): there is no mapped-range flush or invalidate call in
ROCm 6.1.0. A path that claims to flush would have to be a copy anyway, which is option A
with the extra step of first writing into memory the CPU can also address. Record the
finding so the comment at nc_dflash2_draft_probe_wiring.hpp:161-164 can say "HIP has no
flush/invalidate call" instead of "not wired on this stack", which is the same fact but
checkable.

================================================================================
7. FLAG, OPT-IN BEHAVIOUR, FAIL-CLOSED RULES
================================================================================

New flag: --dflash2-draft-probe-device-state
  - requires --dflash2-draft-probe N;
  - sets NcEngineOpts::dflash2_probe_device_state, which sets
    Dflash2OwnerFacts::device_local_state, which session.init turns into
    plan_opts.seq_probs_device_local (nc_dflash2_session.hpp:390-393).

The existing argument helpers cannot carry this flag on their own, and that is a real gap:
  - nc_dflash2_probe_bench_flags_ok(bool probe_present, bool bench_requested, std::string&)
    has no parameter for it (nc_dflash2_probe_report.hpp:732-739), so it cannot see the flag;
  - nc_tensorfold_draft_probe_flags_ok returns true immediately when !present
    (nc_tensorfold_cli.hpp:164), so a run with the device-state flag and no probe flag is
    never examined and would reach the load.
So the check has to be its own explicit block, and it has to exist twice:
  CLI   nc_main.cpp, two places:
          - parsing: a new else-if branch, inserted right after the --dflash2-draft-probe
            branch's closing brace at :943 and before the --pp branch at :944, setting
            opts.dflash2_probe_device_state = true. It takes no value, so it does not use nx().
          - validation: inside the existing probe block at :970-983, right after the
            nc_dflash2_probe_bench_flags_ok call that ends at :983:
                if (opts.dflash2_probe_device_state && !opts.dflash2_draft_probe) -> ERROR exit 2
                if (opts.dflash2_probe_device_state && do_bench)                 -> ERROR exit 2
            Order matters only in that both come after the whole flag list is parsed.
  LOAD  nc_engine.cu, inside the existing probe argument gate at :4420-4428, before anything
        touches a device, so a caller that fills NcEngineOpts directly cannot reach a load:
            if (opts.dflash2_probe_device_state && !opts.dflash2_draft_probe) { err = ...; return false; }
        That is the same parity pattern the existing probe guard uses for a hand-filled
        options struct.

Default path (flag absent): byte-identical to today. Same plan (same entries, same bytes,
same alignments, same buckets), same gate answer, same host_mapped_alias refusal text and
the same exit code. No new allocation kind is reachable.

Fail-closed rules, all before the first device call:
  R0 the plan's seq and probs entries disagree on ownership (one DraftDevice, one
     DraftHostMapped)                                    -> refused by the selector
     validator's pair rule (4.2b) at plan validation, before any allocation is used
  R1 flag without probe, or with --bench                 -> exit 2 at CLI, refused at load
  R2 device-local plan but an allocator record for seq/probs is missing or not Live -> refuse
  R3 device-local plan but the record bytes are not exactly 64 / 60               -> refuse
  R4 staging host view declared for one pair only                                 -> refuse
  R5 staging host view bytes not exactly 64 / 60, or not 4-byte aligned           -> refuse
  R6 a host view and a device buffer at the same address (any plan)               -> refuse by name, as today
  R7 plan says DraftDevice for seq/probs but no staging host view is declared     -> named refusal
  R8 plan says DraftHostMapped but a staging host view is declared                -> named refusal
  R9 any overlap between the four ranges, as today                                -> refuse
  R10 no fallback: no flag combination makes the probe read mapped memory directly.

Gate check order, fixed here because the messages depend on it:
  1. plan-versus-staging agreement, R4/R7/R8, plus the TargetTapRing case   (new, first)
  2. !seq_host_found / !probs_host_found  (unchanged text, :111-114)
  3. !seq_device_found / !probs_device_found  (unchanged text, :115-120)
  4. null, exact bytes, alignment, range fit
  5. host/device identity and the alias refusal (:153-165, verbatim)
  6. the overlap matrix (:167-195)
R7/R8 have to precede 2, because on a DraftDevice plan with no staging the engine reports
seq_host_found = false and the old message "the owner has no owned seq slot" would fire
instead of the named cause. The default plan reaches stage 2 with the same flags, the same
message and therefore the same text the tests pin at
test_dflash2_draft_probe_wiring.cpp:170 and :178.

The request-time gate stays the only place 2..6 are decided, so a bad flag fails at the
request and never mid-block; nothing is written to the plan on a refusal.

================================================================================
8. TOUCH LIST WITH SNIPPETS
================================================================================

engine/include/strata/nemochonk/nc_dflash2_buffers.hpp
  :131  struct Dflash2BufferPlanOptions += bool seq_probs_device_local = false;
  :456  and :460, the "seq" and "probs" add_entry calls take
        state_own / state_align as in 4.1 instead of the literals.
  :324-328  unchanged (the bucket follows ownership); add one comment naming the option.

engine/include/strata/nemochonk/nc_dflash2_selector_launch.hpp
  :383  ExpectedEntry += bool device_local_ok;
  :396  "seq"  ... device_local_ok = true
  :398  "probs"... device_local_ok = true, every other row false
  :407  ownership test relaxed exactly for device_local_ok rows (4.2a)
  :420  new pair-consistency rule right after the expected-entry loop (4.2b): a plan whose
        seq and probs entries do not carry the same ownership is refused by name. Required,
        not optional - without it the loop accepts a mixed plan (seq DraftDevice admitted by
        device_local_ok, probs DraftHostMapped matching its own row) and a hand-built plan
        could reach a device call with one mapped and one device state buffer.
        find_entry here is dflash2_selector_detail::find_entry, same header :286-292.
  :76-84  the mapped-memory visibility paragraph: state that a device-local plan needs no
        flush and no invalidate, only a completed copy-back, and that the plan can now say so

engine/include/strata/nemochonk/nc_dflash2_draft_probe_wiring.hpp
  :70-84 Dflash2ProbeMappedLookup += four defaulted fields, all DraftHostMapped/false so
        existing aggregate initialisation keeps its meaning:
            Dflash2BufferOwnership seq_plan_ownership   = DraftHostMapped
            Dflash2BufferOwnership probs_plan_ownership = DraftHostMapped
            bool seq_host_is_probe_staging  = false
            bool probs_host_is_probe_staging = false
        (four fields in all; the const helper both_state_entries_device_local() is optional)
        the *_host_found comments corrected (4.3)
  :107  select_mapped_mode: one new first stage, the plan-versus-staging agreement (R4, R7,
        R8, TargetTapRing), then every existing check in its present order and text; the
        alias refusal stays verbatim. The function signature does not change - the plan
        ownership arrives through the lookup (4.3).
  :31   header comment: say that the plan can now declare device-local seq/probs and that
        the alias case stays refused because HIP has no flush/invalidate call

Note on the gate's call sites: dflash2_probe_select_mapped_mode is called directly 16 times
in engine/tests/nemochonk/test_dflash2_draft_probe_wiring.cpp:129-274, all of them through
good_lookup() (:104-119). Because the four new fields default to the published plan's shape,
every one of those calls keeps its present outcome and message; only the new cases added for
this option set them. No existing assertion needs rewriting.

engine/include/strata/nemochonk/nc_dflash2_draft_step.hpp
  :175  the "plan still declares DraftHostMapped" paragraph: note that a plan built with
        the new option declares DraftDevice and that the two now agree
  (no code change; the header already accepts and models DeviceLocalCopyBack)

engine/include/strata/nemochonk/nc_dflash2_buffer_owner.hpp
  :205  Dflash2OwnerFacts += bool device_local_state = false;  (a plan fact the session
        reads; ownership_lifetime_ok and plan_ok already accept DraftDevice for any entry)

engine/src/nemochonk/nc_dflash2_session.hpp
  :390  plan_opts.seq_probs_device_local = facts_in.device_local_state;

engine/src/nemochonk/nc_engine.hpp
  :95   NcEngineOpts += bool dflash2_probe_device_state = false;
  :431  the declaration comment updated (the mapped mode is refused only when the plan is
        the mapped one; device-local is the wired mode)

engine/src/nemochonk/nc_engine.cu
  :3709 Dflash2DraftStepCtx += the two staging vectors (4.3)
  :4051 seq/probs resolution: device side from dflash2_alloc_adapter_find (unchanged),
        host side from staging when the plan's entry is DraftDevice, from the owner slot
        otherwise; set the two staging flags and the two plan-ownership fields from
        dflash2_selector_detail::find_entry(session.plan, "seq"/"probs")
        (nc_dflash2_selector_launch.hpp:286-292)
  :4150 the selector comment (the plan now agrees when the option is on)
  :4215 no change to the wiring call shape
  :4420 the existing probe argument gate: add the load-side parity refusal
        opts.dflash2_probe_device_state && !opts.dflash2_draft_probe -> err, return false,
        still before any device setup
  :5221 session_facts.device_local_state = opts_.dflash2_probe_device_state;  (after
        observed_max_tap_rows)
  :3870 publish_seq0 and :3935 acquire: unchanged

engine/src/nemochonk/nc_main.cpp
  :173  usage line next to --dflash2-draft-probe (the option's own lines follow it)
  :943  insert the new else-if branch for --dflash2-draft-probe-device-state right after
        the --dflash2-draft-probe branch's closing brace (:943), before --pp at :944
  :983  inside the existing probe validation block (:970-983), after the bench check:
        flag without probe -> ERROR exit 2; flag with --bench -> ERROR exit 2

tests (host only, all existing targets, no new CMake entries)
  engine/tests/nemochonk/test_dflash2_buffers.cpp:153-164 and :296-306
        default plan expectations untouched; new case with the option on: seq/probs
        DraftDevice, 64/60 bytes, 256 alignment, 38 entries, host bucket 98368,
        device bucket 181732732
  engine/tests/nemochonk/test_dflash2_selector_launch.cpp - ONE EXISTING CASE MUST FLIP
        :332-339 currently builds a plan with "seq" set to DraftDevice and probs left
        DraftHostMapped, and expects "seq entry has the wrong ownership" to be refused.
        That plan is still refused after this design, but for a different reason and with a
        different message: the per-entry rule (4.2a) now admits seq DraftDevice, and the new
        pair-consistency rule (4.2b, after :420) refuses it as
        "seq and probs entries disagree on ownership". So the case has to be updated in two
        ways: its pinned message changes to the pair message, and it must sit next to a new
        positive case proving that the same seq DraftDevice setting with probs also
        DraftDevice is ACCEPTED. Without this edit the existing assertion fails on its
        message text.
        Add, all three dispatches for each:
          - both DraftHostMapped (the published plan): accepted, unchanged
          - both DraftDevice (the option on): accepted
          - seq DraftDevice, probs DraftHostMapped: refused by the pair rule
          - seq DraftHostMapped, probs DraftDevice: refused by the pair rule
  engine/tests/nemochonk/test_dflash2_draft_probe_wiring.cpp:104-119 good_lookup() and the
        16 direct calls at :129-274
        unchanged by construction (the new lookup fields default to the published shape);
        :170 and :178 keep pinning "no owned seq slot" / "no owned probs slot" for the
        default plan; :998 keeps pinning host_mapped_alias.
        Add: device-local plan + staging accepted as DeviceLocalCopyBack; one-pair staging
        refused; staging bytes wrong refused; DraftDevice plan without staging refused with
        its own named cause (not the "no owned seq slot" text); mapped plan with staging
        refused by name.
  engine/tests/nemochonk/test_dflash2_alloc_adapter.cpp
        device seq/probs entries allocate through alloc_device with no mapped call, while
        ids and emb_rows_host still allocate mapped
  engine/tests/nemochonk/test_dflash2_draft_step.cpp:344-362
        already covers DeviceLocalCopyBack; add one case where the plan's seq/probs are
        DraftDevice to pin that the step does not read the plan's ownership

================================================================================
9. WHAT CAN BE TESTED ON THE HOST, WHAT NEEDS A GPU WINDOW
================================================================================

Host (no GPU, no driver) - covers all of the logic the refusal turns on:
  plan shape and byte buckets for both options
  selector validator acceptance per ownership combination, plus the pair-consistency
  refusal for a mixed seq/probs plan (4.2b) - both dispatches, both mixing directions
  gate: staging flags, R2..R9, plan-versus-staging agreement, alias refusal unchanged
  step: publish/acquire ordering and copy extents driven by recording doubles
  plan pair rule: a mixed seq/probs plan is refused by the validator, both mixing
  directions, on the published plan and on the device-local option
  adapter/owner: a device-only seq/probs allocation path and its free path
Not reachable on the host: hipMalloc of 64/60 bytes, the real selector writing a real
device buffer, the D2H copy-back landing in the staging array, and one real completion
from the probe. Those need a GPU window.

Suggested window order (one boot, after the operator's go, and only if a venue exists -
the 44.62 GiB host-expert finding of 2026-12-27 still governs): load with
--dflash2-draft-probe N --dflash2-draft-probe-device-state, send one request, then read
three things apart:
  - the DPROBE line: status=Drafted, ids= and probs= carrying fifteen values each;
  - the JSON member beside it;
  - the mapped mode, which is NOT on the DPROBE line. That line has exactly nine fixed
    fields and no mode field (nc_dflash2_probe_report.hpp:494-535). Confirm the mode from
    the step result (Dflash2DraftStepResult::mapped_mode, which the step copies from the
    request at nc_dflash2_draft_step.hpp:1242) and from the staging path actually taken,
    read from the engine's own log or an added diagnostic, not from the report.
Then the usual teardown. The alias diagnostic stays as a pre-window gate only for the
default plan; it is not needed for this option.

================================================================================
10. OPEN QUESTIONS FOR ORACLE
================================================================================

Q1 Do the host views have to be an owned allocation? This design uses probe-local staging
   vectors, which needs no new ownership value, no allocator change and no extra plan
   entry. The alternative is a DraftHostPlain ownership (hipHostMalloc without mapped) with
   an adapter kind and a plan entry per buffer. Staging is smaller; owned is more uniform.
Q2 Should ids also become device-local for symmetry, or stay mapped as the one exercised
   mapped entry? Staying mapped keeps the alias path under test in the default plan.
Q3 Flag surface: an explicit --dflash2-draft-probe-device-state (this design) or automatic
   whenever the probe flag is present. Automatic would silently change the plan shape for
   any existing probe invocation and breaks the "default unchanged" rule.
Q4 Should the selector validator key on the entry's ownership (self-describing, this
   design) or on the plan option (a second source of truth)?
Q5 The DPROBE line has nine fixed fields and carries no mapped mode (see section 9), so a
   window run cannot read the mode from it. If the mode has to be visible in the line, that
   is a grammar change with its own tests and is not part of this design. Left out
   deliberately; the mode is read from the step result and the staging path instead.
Q6 Is Dflash2DraftStepMappedMode::DeviceLocalCopyBack the right name once the device
   buffers are real device buffers? It already describes exactly this case, so the design
   renames nothing; confirm.
Q7 Nothing here changes the fail-closed default. Confirm that keeping the
   host_mapped_alias refusal verbatim, including its text, is required rather than
   rewriting it to name the missing HIP call.
