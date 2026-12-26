// engine/include/strata/nemochonk/nc_dflash2_draft_step.hpp
//
// Host-only (CUDA-free) orchestration of ONE fixed linear DFlash2 draft step: the
// 16-row draft block (embed prelude + five layers) plus the head, the hidden
// projection and the linear selector, started from a ring that a finished prompt
// prefill left behind. It owns order, bounds and failure semantics; every device
// action arrives as a callback.
//
// What this header is for. The pieces exist separately and are reviewed: the ring
// transition contract (nc_dflash2_ring_state.hpp), the composed 16-row forward
// (nc_dflash2_compose.hpp), the chunked head plan and wrapper
// (nc_dflash2_head_plan.hpp, nc_dflash2_head_wrapper.hpp), the hidden projection
// adapter (nc_dflash2_hproj_launch.hpp), the selector composition
// (nc_dflash2_selector_launch.hpp) and the prompt-absorb driver
// (nc_dflash2_prompt_absorb.hpp). What was missing is the seam that runs them in
// one order for one draft block, so a caller cannot start a block that the ring
// will not accept, cannot consume the block's completion twice, and cannot hand
// out ids from a block whose stream was never drained.
//
// Scope and exclusions (fail-closed):
//   - Linear mode only. tree_mode, kv_snapshots and use_shortlist are refused, and
//     so are mtp_active, lookup_active and suffix_active: one drafter per step. A
//     step with another generator armed is not a step this header describes.
//   - No device allocation, no CUDA/HIP include, no launch, no stream query, no
//     device or free-memory query, no engine wiring and no live session edit. The
//     mapped-memory flush/invalidate pair, the host-to-device upload, the launches,
//     the stream drain and the acquire of the mapped outputs arrive as callbacks.
//     This header also allocates no buffer of its own: every buffer it touches is the
//     caller's own view.
//
//     One narrow host-plan exception, stated as it is rather than as "no allocation":
//     the existing validators this step calls — dflash2_hproj_launch_args() and
//     dflash2_selector_launch_args() — build a Dflash2WeightPlan internally through
//     dflash2_weight_plan_build() (nc_dflash2_weights.hpp), whose entries and
//     fused_views are std::vector members. So a successful step does perform host
//     heap allocation while those plans are built, and that allocation is transient
//     host bookkeeping that dies with the call. What stays true, and is what callers
//     of this header may rely on: no device allocation, no allocation whose lifetime
//     outlives the call, no allocation the caller must free, and no device memory or
//     caller-visible buffer is created here. Callers that need a strictly
//     allocation-free path must pre-build those plans themselves, which this header
//     does not currently accept.
//   - No lookup and no draft-vocabulary remap. A resolved view is accepted as the
//     caller built it; the embedding gather is the caller's staging callback, which
//     is where dflash2_stage_draft_embedding_rows() (nc_dflash2_embed_stage.hpp)
//     belongs. This header checks the staging extent, alignment and token policy but
//     never walks a table itself.
//   - Verification is a separate future step. This header ends a successful draft
//     block exactly once, after the draft stream drained, and hands out 15 slots; it
//     never claims an accepted count. See "Abandoned probe versus verified zero" below.
//
// The one start condition. A draft block may start only from a ring that the whole
// retained prompt prefill left in a startable shape: phase Committed with no draft
// residue, or phase DraftDirty holding the residue a completed verify absorb left,
// which the next 16-row block rewrites. In both cases no taps are fresh, no absorb
// is launched or recorded, the committed end equals the caller's anchor and its live
// position (anchor == cur_pos == ring.end), and the floor is not above the end.
// dflash2_draft_step_ring_ready() is that predicate, exported so a caller can gate on
// it before it builds the rest of a request, and re-checked inside the step.
//
// The order a step runs in, and what each boundary promises:
//   1. Validate everything (config, plan, modes, devices, stream, handle, bounds,
//      ring, staging, mapped views, the four stage plans and the cross-stage buffer
//      identities). Nothing is called and nothing is changed on a rejection.
//   2. stage_embed: the caller's host gather of the 16 rows into an exactly
//      98304-byte 8-byte-aligned host view. The row policy the pinned gather uses is
//      row 0 the pending token and rows 1..15 the mask id 999; this header does NOT
//      read the staged rows and cannot prove they were built that way, so that policy
//      is the staging callback's contract, not an enforced postcondition here. What
//      this header does enforce is everything the gather depends on: the exact extent
//      and alignment, a non-null embedding table view whose geometry, qtype and row
//      extent match the published config, and the F32 row scratch a non-BF16 table
//      needs. This runs BEFORE the ring is touched, so a host staging failure leaves
//      the ring exactly as it was. The staged rows are scratch, not output.
//   3. ring_begin_draft(). One transition; on refusal nothing is changed.
//   4. upload: the 98304 staged bytes to the compose embed rows.
//   5. compose: the existing composed forward (embed prelude + five layers).
//   6. head: the chunked 15-row full head from activation row 1 of the 16-row x.
//   7. hproj: the M=15 hidden projection from the same row 1 of the same x.
//   8. publish_seq0: write the pending token to seq[0] and make it visible to the
//      device before the walk that reads it is enqueued. In host_mapped_alias that is
//      a flush of the mapped range; in device_local_copy_back it is the copy that puts
//      the value on the device buffer.
//   9. selector: Top-32 part, Top-32 join and the linear walk over the declared device
//      seq and probs buffers.
//  10. sync: drain the draft stream, in the same call shape as every stage, so the
//      drain sees the stream, the device and the validated plan it is draining.
//  11. acquire: make the device output readable on the host. In host_mapped_alias that
//      is an invalidate of the mapped ranges; in device_local_copy_back it is the copy
//      of the whole host ranges back, the 16 u32 seq view (seq[0] included) and the 15
//      f32 probs view. seq[0] is part of the range because step 12 checks it, and the
//      pinned decode loop invalidates the same 16 x 4 bytes.
//  12. Validate the 15 ids and 15 probabilities before any of them is exposed.
//  13. ring_complete_draft() exactly once, after the successful drain and before any
//      future verify. A completed block must be verified before the next one starts;
//      the ring refuses a second start until then, and this header never completes a
//      block twice.
//
// Failure model.
//   - A rejection in step 1 or a staging failure in step 2 changes nothing: the ring
//     keeps its phase, no callback after the staging callback ran, and the output
//     result is not written.
//   - After the ring started (step 3) the block is in flight and there is no
//     rollback. A callback that returns false, or throws, aborts the block: the step
//     drains the stream once (the upload request is issued immediately after the ring
//     start, so device work is always in flight by then), poisons the ring with
//     StreamFailure, poisons the compose state if the compose request was made, and
//     returns false. Poison marks the ten rings and the shared scratch of the
//     composition indeterminate, as the compose contract already says, and a poisoned
//     ring can only be recovered by reset plus a full prefill. A prepare-time refusal
//     (step 1) and a staging failure (step 2) both happen before the ring start, so
//     they poison nothing and leave the ring startable.
//   - Uncertain drain means sticky parking. If the drain that follows an abort fails
//     or throws, the step cannot say which queued writes reached memory, so it calls
//     the mandatory park callback, which must park the caller for the life of the
//     process: no reset, no re-init, no reuse of the streams or the target state the
//     session holds. The step then returns false with an error that says the caller
//     is parked. A false return from the drain is never reported as a plain failure.
//   - Caller-owned state after a step. A successful step leaves the compose state
//     Launched (the block did launch), so the next block needs the caller to rebuild
//     it exactly as dflash2_compose_state_can_reuse() requires. A failed step leaves
//     the ring Poisoned and, past the compose request, the compose state Poisoned. This
//     header resets neither: only the owner of the rings, the scratch and the mapped
//     views may decide to rebuild them.
//   - The output result is written only on success, and its 15 ids and 15 probs are
//     validated first: every id inside [0, vocab) and not 0xFFFFFFFF, every
//     probability finite and inside [0, 1]. A violation is treated as a failed block
//     (poison, no output), because the pinned walk guarantees those values and
//     anything else means the selector wrote something this step cannot describe.
//
// Abandoned probe versus verified zero. These are different outcomes and this header
// keeps them apart, because an abandoned probe consumes a ring generation while a
// verified zero accepts nothing and still commits the base row:
//   - Abandoned: the call returned false, the ring is poisoned (or was never
//     started, for a preflight or staging refusal), no ids exist, and the result
//     object was not written. dflash2_draft_step_abandoned() names that state.
//   - Verified zero: a future verify run compared one base row plus N drafts, matched
//     none, and reports accepted_drafts == 0 with committed_rows == 1. Only a verify
//     can produce it. A successful step reports verified == false,
//     accepted_drafts == -1 and committed_rows == -1, so "not verified yet" can never
//     be read as "verified and accepted nothing".
//
// The requested draft count N is the width a verify will ask for, not a change to the
// block: the block is always the fixed 16 rows and 15 slots. N is bounded by the
// block's slots, by max_chunk - 1 (the verify runs N + 1 rows as one chunk), and it
// is recorded against the legacy live cap, which this header does not move:
// nc_max_verify_drafts_live stays 5, and verify_slots is what a verify may check
// today. A caller that asks for 15 gets 15 slots and verify_slots == 5.
//
// What this header cannot check, and therefore does not claim:
//   - Device accessibility, lifetime and ownership of every pointer. The views are
//     nonowning; nothing here keeps a buffer alive or proves it is on this device.
//   - That the declared stream and BLAS handle are the session's. They arrive as
//     opaque pointers plus the equality facts the caller states, and a stated fact is
//     an assertion, not a measurement.
//   - That the declared mode describes the real mapping. In host_mapped_alias the
//     check is that the selector pointers equal the declared device buffers and that
//     the host views were declared at the same addresses, which a caller can only do
//     for a genuine alias in one address space; in device_local_copy_back it is that
//     the two pairs differ. Which of the two is true of a real allocation, and
//     whether a flush or an invalidate is enough for it, is the caller's to know.
//   - That the staged rows describe this model's embedding table, or that row 0 is the
//     pending token and rows 1..15 the mask id: the staging callback owns the gather
//     and this header never reads the staged bytes. What is checked is everything the
//     gather depends on - the table view's geometry, qtype and row extent, the F32
//     scratch a non-BF16 table needs, the exact 98304-byte aligned output extent and the
//     pinned mask id in the config.
//   - That the publish and the walk agree on seq[0] beyond the value: after the drain
//     this header requires seq[0] to still hold the pending token and abandons the block
//     otherwise, which catches a publish that did not land and a walk that overwrote its
//     own base row, but not a coherent-but-wrong base written by both.
//   - That a flush, an invalidate or a copy-back is sufficient for the platform's
//     memory. The publish and acquire callbacks own that work; this header owns their
//     order and the mode they were told.
//   - That the caller's buffer plan actually declares what device_local_copy_back needs.
//     This is the forward-mode plan-ownership gap, stated here rather than papered over:
//     the published plan declares the seq and probs entries as
//     Dflash2BufferOwnership::DraftHostMapped (nc_dflash2_buffers.hpp, the "seq" and
//     "probs" add_entry calls), and dflash2_selector_launch_args() refuses a plan whose
//     seq/probs entries are not DraftHostMapped (nc_dflash2_selector_launch.hpp, the
//     expected-entry table and its category/ownership comparison). So a
//     device_local_copy_back step still runs against a plan that calls those entries
//     host-mapped: the step's mapped mode describes the memory the caller actually
//     passes, while the plan still describes the pinned host-mapped layout. The two
//     agree today because copy-back is exercised with the published plan unchanged, and
//     that is exactly what the tests do. A real device-local seq/probs allocation will
//     need a plan that can declare a different ownership for these two entries, which is
//     a change to the buffer plan and the selector launcher - not to this header. Until
//     then this header accepts the mode, checks the addresses, and does not claim the
//     plan agrees.
//   - Any numerical or bit parity with pinned TensorFold. The block, head, hproj and
//     selector keep their own documented device differences, and the probs read out
//     here are the device's.
#pragma once

#include "strata/nemochonk/nc_dflash2_compose.hpp"
#include "strata/nemochonk/nc_dflash2_head_wrapper.hpp"
#include "strata/nemochonk/nc_dflash2_hproj_launch.hpp"
#include "strata/nemochonk/nc_dflash2_ring_state.hpp"
#include "strata/nemochonk/nc_dflash2_selector_launch.hpp"
#include "strata/nemochonk/nc_verify_plan.hpp"

#include <cmath>
#include <cstdint>
#include <string>

namespace strata::nemochonk {

// The fixed block: 16 rows, 15 draft slots, 98304 staged embedding bytes, and the
// pinned mapped state extents (16 u32 ids layout is not used here, 16 u32 seq and
// 15 f32 probs are).
inline constexpr int nc_dflash2_draft_step_rows = nc_dflash2_block_size;
inline constexpr int nc_dflash2_draft_step_slots = nc_dflash2_block_size - 1;
inline constexpr int nc_dflash2_draft_step_max_slots = nc_max_verify_drafts_tensorfold;
inline constexpr uint64_t nc_dflash2_draft_step_embed_bytes = nc_dflash2_draft_embed_bytes;
inline constexpr uint64_t nc_dflash2_draft_step_embed_alignment_bytes = 8;
inline constexpr uint64_t nc_dflash2_draft_step_mapped_alignment_bytes = 4;
inline constexpr uint64_t nc_dflash2_draft_step_seq_bytes = nc_dflash2_selector_linear_seq_bytes;
inline constexpr uint64_t nc_dflash2_draft_step_probs_bytes = nc_dflash2_selector_linear_probs_bytes;
inline constexpr int nc_dflash2_draft_step_live_verify_drafts = nc_max_verify_drafts_live;
inline constexpr uint32_t nc_dflash2_draft_step_exhausted_id = 0xFFFFFFFFu;

static_assert(nc_dflash2_draft_step_rows == 16, "the draft block is the fixed 16-row block");
static_assert(nc_dflash2_draft_step_slots == 15, "the fixed block carries 15 draft slots");
static_assert(nc_dflash2_draft_step_slots == nc_dflash2_selector_linear_slots,
              "the draft slots and the linear selector slots are one number");
static_assert(nc_dflash2_draft_step_max_slots == nc_dflash2_draft_step_slots,
              "the TensorFold draft ceiling is exactly the block's slots");
static_assert(nc_dflash2_draft_step_embed_bytes == 98304ULL,
              "16 rows of 3072 BF16 is 98304 bytes: the exact staged and uploaded extent");
static_assert(nc_dflash2_draft_step_seq_bytes == 64ULL &&
                  nc_dflash2_draft_step_probs_bytes == 60ULL,
              "the mapped outputs are 16 u32 seq and 15 f32 probs");
static_assert(nc_dflash2_draft_step_live_verify_drafts == 5,
              "this header keeps the legacy verify cap at 5; raising it is a separate measured change "
              "that needs 16-row allocations, widened recording gates and a sliced lm_head");
static_assert(nc_dflash2_draft_step_live_verify_drafts < nc_dflash2_draft_step_max_slots,
              "the live verify cap stays below the block's slot count");

// One stage of a step. The tag is what a callback sees, so a recording double can
// assert the order without a second channel.
enum class Dflash2DraftStepStage : uint8_t {
    StageEmbed = 0,
    Upload,
    Compose,
    Head,
    Hproj,
    PublishSeq0,
    Selector,
    Sync,
    Acquire,
};

// A successful step requests exactly these device stages: upload, compose, head,
// hproj, publish_seq0, selector, sync and acquire. Staging is excluded because it is
// the caller's host gather and touches no device. The plan records this count and a
// test asserts it, so adding a stage to the enum without a plan update fails the
// build (below) or the test rather than silently drifting.
inline constexpr int dflash2_draft_step_device_stage_count = 8;

static_assert((int)Dflash2DraftStepStage::Acquire == 8,
              "the stage enum is 0..8 in step order; a new stage shifts this and must "
              "update dflash2_draft_step_device_stage_count");
static_assert(dflash2_draft_step_device_stage_count ==
                  (int)Dflash2DraftStepStage::Acquire,
              "every stage after StageEmbed issues device work: the count is the last "
              "enum value, because StageEmbed is index 0 and touches no device");

inline const char* dflash2_draft_step_stage_name(Dflash2DraftStepStage stage) noexcept {
    switch (stage) {
        case Dflash2DraftStepStage::StageEmbed: return "stage_embed";
        case Dflash2DraftStepStage::Upload: return "upload";
        case Dflash2DraftStepStage::Compose: return "compose";
        case Dflash2DraftStepStage::Head: return "head";
        case Dflash2DraftStepStage::Hproj: return "hproj";
        case Dflash2DraftStepStage::PublishSeq0: return "publish_seq0";
        case Dflash2DraftStepStage::Selector: return "selector";
        case Dflash2DraftStepStage::Sync: return "sync";
        case Dflash2DraftStepStage::Acquire: return "acquire";
    }
    return "unknown";
}

// The caller's facts about the loaded target, session and block. Stated, not
// derived: nothing here can be measured from a pointer.
struct Dflash2DraftStepFacts {
    // The target's max_chunk row capacity, which must also be the buffer plan's
    // max_tap_rows. The verify runs N + 1 rows as one chunk, so N <= max_chunk - 1.
    int max_chunk = 0;
    // Device the draft slab, the rings and every scratch buffer live on. The stream
    // and the handle must be bound to it.
    int device = -1;
    int stream_device = -1;
    int handle_device = -1;
    // The launch stream and the borrowed BLAS handle, opaque. Both must be present.
    void* stream = nullptr;
    void* cublas = nullptr;
    // Declared identities: the stream is the session's compute stream and the handle
    // is the session's borrowed handle. Stated by the caller, not measurable here.
    bool stream_is_session_compute = false;
    bool handle_is_session_borrow = false;
    // One drafter per step, linear only.
    bool tree_mode = false;
    bool kv_snapshots = false;
    bool use_shortlist = false;
    bool mtp_active = false;
    bool lookup_active = false;
    bool suffix_active = false;
};

// The host gather target and the device rows the compose prelude reads.
//
// host_rows is the BF16 row image: 16 rows of cfg.hidden_size elements, exactly
// 98304 bytes at the published geometry. scratch holds the gather's per-row F32
// buffer for every non-BF16 embedding table, exactly as
// dflash2_stage_draft_embedding_rows() requires (at least cfg.hidden_size
// floats); it may stay null for a BF16 table, which is the pinned checkpoint. This
// header checks the extent and the policy, and never allocates: a caller that sizes
// the scratch keeps the gather allocation free.
struct Dflash2DraftStepStaging {
    uint16_t* host_rows = nullptr;
    uint64_t host_rows_bytes = 0;   // must be exactly 98304
    const void* device_rows = nullptr;
    uint64_t device_rows_bytes = 0; // must be exactly 98304
    float* scratch = nullptr;       // optional unless the table is not BF16
    uint64_t scratch_bytes = 0;
};

// How the host views and the device buffers of seq/probs are made coherent. The
// selector always writes the declared device buffers; the mode says what has to
// happen around it. A host/device address pair cannot be compared, so this is a
// fact the caller states, not one this header can measure.
enum class Dflash2DraftStepMappedMode : uint8_t {
    // The host views are the mapped image of the device buffers (the pinned
    // Dflash2BufferOwnership::DraftHostMapped case). publish_seq0 writes seq[0] and
    // flushes that range before the walk is enqueued; acquire invalidates the ranges
    // after the drain. No copy is involved.
    HostMappedAlias = 0,
    // The host views are ordinary host memory and the device buffers are ordinary
    // device memory. publish_seq0 writes seq[0] host-side and the same callback (or
    // the caller's staging) must have the value reach the device buffer before the
    // walk reads it; acquire must copy the whole 16 u32 seq range and the 15 f32 probs
    // range back after the drain. This is the mode a device-local seq/probs allocation
    // needs.
    DeviceLocalCopyBack,
};

inline const char* dflash2_draft_step_mapped_mode_name(
    Dflash2DraftStepMappedMode mode) noexcept {
    switch (mode) {
        case Dflash2DraftStepMappedMode::HostMappedAlias: return "host_mapped_alias";
        case Dflash2DraftStepMappedMode::DeviceLocalCopyBack: return "device_local_copy_back";
    }
    return "unknown";
}

// The pinned mapped state: host views plus the device buffers the selector runs on.
// In HostMappedAlias the device pointers are the aliases of the host views; in
// DeviceLocalCopyBack they are separate allocations and the caller copies across.
struct Dflash2DraftStepMapped {
    uint32_t* seq_host = nullptr;
    uint64_t seq_host_bytes = 0;   // must be exactly 64
    float* probs_host = nullptr;
    uint64_t probs_host_bytes = 0; // must be exactly 60
    // The device buffers the selector reads and writes. In HostMappedAlias these are
    // the aliases of the two host views; in DeviceLocalCopyBack they are separate
    // allocations and the caller copies across in publish_seq0 and acquire.
    void* seq_device = nullptr;
    void* probs_device = nullptr;
    Dflash2DraftStepMappedMode mode = Dflash2DraftStepMappedMode::HostMappedAlias;
};

// The caller's resolved, nonowning views. Every one is required; the step builds the
// validated stage plans from them and refuses a set that does not describe one
// pipeline.
struct Dflash2DraftStepViews {
    // The embedding table the staging gather reads. Required: stage_embed cannot
    // resolve a row without it, and this header does not own or walk the table.
    const Dflash2EmbeddingSource* embed_table = nullptr;
    const Dflash2BlockWeightsActuals* block_weights = nullptr;
    const Dflash2BlockBufferActuals* shared = nullptr;
    const Dflash2ComposeRingActuals* rings = nullptr;  // nc_dflash2_layers entries
    const Dflash2ComposeEmbedActuals* embed = nullptr;
    const Dflash2TargetBindFacts* head_facts = nullptr;
    const Dflash2HeadWeightActuals* head_weight = nullptr;
    const Dflash2HeadBufferActuals* head_buffers = nullptr;
    const Dflash2HprojWeightActuals* hproj_weight = nullptr;
    const Dflash2HprojBufferActuals* hproj_buffers = nullptr;
    const Dflash2SelectorCodebookActuals* codebooks = nullptr;
    const Dflash2SelectorBufferActuals* selector = nullptr;
    float inv_t = 0.0f;
};

struct Dflash2DraftStepRequest {
    const Dflash2Config* cfg = nullptr;
    const Dflash2BufferPlan* plan = nullptr;
    Dflash2DraftStepFacts facts;
    Dflash2DraftStepStaging staging;
    Dflash2DraftStepMapped mapped;
    Dflash2DraftStepViews views;
    // Drafts a verify will ask for: 1..15 and <= max_chunk - 1.
    int requested_slots = 0;
    // Absolute ring position the block starts at, and the engine's own live position.
    // Both must equal the committed end.
    uint32_t anchor = 0;
    uint32_t cur_pos = 0;
    // Table row of the pending/base token, staged into row 0.
    int pending_token = -1;
};

// Evidence of one validated step: the plans every stage runs with, plus the fixed
// extents. The device stages read their arguments from here, so a callback cannot
// invent a shape the validation did not approve.
struct Dflash2DraftStepPlan {
    int requested_slots = 0;
    int slots = 0;
    int verify_slots = 0;
    uint32_t anchor = 0;
    uint32_t from = 0;
    int max_chunk = 0;
    int device = -1;
    uint64_t stage_bytes = 0;
    uint64_t upload_bytes = 0;
    uint64_t seq_bytes = 0;
    uint64_t probs_bytes = 0;
    // How many device stages a successful step requests, so a caller sizing a record
    // or a trace knows the count without recounting the enum. Equal to
    // dflash2_draft_step_device_stage_count below, which is the single source.
    int device_stages = 0;
    Dflash2ComposeOptions compose_options;
    Dflash2ComposePlan compose;
    Dflash2HeadPlanOptions head_options;
    Dflash2HeadProjectionPlan head;
    Dflash2HprojLaunchArgs hproj;
    Dflash2SelectorLaunchArgs selector;
};

// The stage tag, the fixed launch identity and the validated plan, in one argument
// every callback shares. views, staging and mapped are the caller's own objects, so
// a callback reads the same resolved pointers the validation approved rather than
// reconstructing them. compose_state is the live record the compose callee advances
// and the step poisons; it is non-null for every stage after the ring started and is
// skipped by the staging callback, which runs before the block exists.
struct Dflash2DraftStepCall {
    Dflash2DraftStepStage stage = Dflash2DraftStepStage::StageEmbed;
    void* stream = nullptr;
    void* cublas = nullptr;
    int device = -1;
    const Dflash2DraftStepPlan* plan = nullptr;
    const Dflash2DraftStepViews* views = nullptr;
    const Dflash2DraftStepStaging* staging = nullptr;
    const Dflash2DraftStepMapped* mapped = nullptr;
    Dflash2ComposeState* compose_state = nullptr;
    // Row 0 of the staged rows. Written by publish_seq0, read by the walk.
    uint32_t pending_token = 0;
};

// The whole device seam. Every entry is mandatory, including park: a step that cannot
// report an uncertain drain cannot be run at all. ctx must be non-null, because it is
// the only channel by which a callback reaches the caller's session state (this header
// passes no session, handle table or workspace): a null context is refused up front
// rather than dispatched into ten callbacks that cannot do their work.
//
// The drain contract: sync(ctx, call, err) waits for device work queued on
// call.stream by the stages before it and reports whether the stream reached a
// completed, error-free state. It is called once on the success path (stage Sync) and
// once on an abort path (with the stage that failed as call.stage), and it is the only
// place a stream error can be observed, because the launchers report request success,
// not execution. A false return or a throw from it means the drain is uncertain: the
// step poisons, calls park, and reports the caller as parked.
struct Dflash2DraftStepDevice {
    void* ctx = nullptr;
    bool (*stage_embed)(void* ctx, const Dflash2DraftStepCall& call, std::string& err) = nullptr;
    bool (*upload)(void* ctx, const Dflash2DraftStepCall& call, std::string& err) = nullptr;
    bool (*compose)(void* ctx, const Dflash2DraftStepCall& call, std::string& err) = nullptr;
    bool (*head)(void* ctx, const Dflash2DraftStepCall& call, std::string& err) = nullptr;
    bool (*hproj)(void* ctx, const Dflash2DraftStepCall& call, std::string& err) = nullptr;
    bool (*publish_seq0)(void* ctx, const Dflash2DraftStepCall& call, std::string& err) = nullptr;
    bool (*selector)(void* ctx, const Dflash2DraftStepCall& call, std::string& err) = nullptr;
    bool (*sync)(void* ctx, const Dflash2DraftStepCall& call, std::string& err) = nullptr;
    bool (*acquire)(void* ctx, const Dflash2DraftStepCall& call, std::string& err) = nullptr;
    // Called when the drain after an abort is uncertain. Must park the caller for the
    // life of the process and must not throw.
    void (*park)(void* ctx, const char* stage, const std::string& reason) noexcept = nullptr;
};

enum class Dflash2DraftStepOutcome : uint8_t {
    // No usable block. Written by nothing here: a failed step leaves the result
    // untouched, and this value exists so a caller can name the state it saw.
    Abandoned = 0,
    // The fixed 15-slot block completed and its ids/probs were validated. Nothing is
    // verified yet.
    Drafted,
};

// One step's outcome. accepted_drafts and committed_rows are -1 because only a verify
// can produce them: -1 (unknown, never verified) is not 0 (verified, nothing accepted,
// base row committed).
struct Dflash2DraftStepResult {
    Dflash2DraftStepOutcome outcome = Dflash2DraftStepOutcome::Abandoned;
    int requested_slots = 0;
    int produced_slots = 0;
    int verify_slots = 0;
    bool verified = false;
    int accepted_drafts = -1;
    int committed_rows = -1;
    uint32_t anchor = 0;
    Dflash2DraftStepMappedMode mapped_mode = Dflash2DraftStepMappedMode::HostMappedAlias;
    uint32_t ids[nc_dflash2_draft_step_slots] = {};
    float probs[nc_dflash2_draft_step_slots] = {};
};

// True when the last step on this ring was abandoned: the ring is poisoned, so no
// draft block completed and none of its slots may be used. A ring that was never
// started (a preflight or staging refusal) is not poisoned and reads false, which is
// why a caller holds the step's own return value as well.
inline bool dflash2_draft_step_abandoned(const Dflash2RingState& ring) noexcept {
    return ring.phase == Dflash2RingPhase::Poisoned;
}

// The start predicate, exported so a caller can gate before it builds a request and
// so the rule has one home. True only for a ring a finished retained prefill left
// startable, at the caller's own anchor and live position.
inline bool dflash2_draft_step_ring_ready(const Dflash2RingState& ring, uint32_t anchor,
                                          uint32_t cur_pos, std::string& err) {
    err.clear();
    auto fail = [&](const char* m) {
        err = std::string("draft step: ") + m;
        return false;
    };
    if (ring.phase == Dflash2RingPhase::Poisoned)
        return fail("the ring is poisoned, so no draft block may start");
    const bool clean_committed =
        ring.phase == Dflash2RingPhase::Committed && !ring.draft_residue &&
        !ring.draft_started && !ring.draft_complete;
    const bool rewrite_residue =
        ring.phase == Dflash2RingPhase::DraftDirty && ring.draft_residue &&
        !ring.draft_complete && !ring.draft_started;
    if (!clean_committed && !rewrite_residue) {
        if (ring.phase == Dflash2RingPhase::Empty)
            return fail("the retained prefill has not committed a span yet");
        if (ring.phase == Dflash2RingPhase::PendingAbsorb)
            return fail("an absorb is still pending, so the retained prefill has not finished");
        return fail("the ring is neither cleanly committed nor holding a rewritable draft "
                    "residue, so no 16-row draft may start");
    }
    if (ring.taps_fresh || ring.absorb_launched ||
        ring.absorb_origin != Dflash2RingAbsorbOrigin::None)
        return fail("an absorb is still recorded, so the retained prefill has not finished");
    if (ring.from > ring.end) return fail("the ring floor is above its committed end");
    if (anchor != ring.end)
        return fail("the anchor must equal the committed end; the retained span ends at a "
                    "different position");
    if (cur_pos != anchor)
        return fail("the anchor must equal the live position; the caller is not at the ring end");
    if (static_cast<uint64_t>(anchor) + static_cast<uint64_t>(nc_dflash2_draft_step_rows) >
        UINT32_MAX)
        return fail("the 16-row block would run past the 32-bit position space");
    return true;
}

namespace dflash2_draft_step_detail {

inline bool fail(std::string& err, const std::string& msg) {
    err = "draft step: " + msg;
    return false;
}

inline bool aligned_to(const void* p, uint64_t align) noexcept {
    if (p == nullptr || align == 0 || (align & (align - 1u)) != 0) return false;
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0;
}

inline bool ptr_range_fits(const void* base, uint64_t bytes) noexcept {
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    return bytes == 0 || bytes - 1 <= UINTPTR_MAX - b;
}

inline bool mapped_layout_ok(const Dflash2DraftStepMapped& mapped, std::string& err) {
    if (mapped.seq_host == nullptr) return fail(err, "the mapped seq host view is missing");
    if (mapped.probs_host == nullptr) return fail(err, "the mapped probs host view is missing");
    if (mapped.seq_device == nullptr)
        return fail(err, "the mapped seq device buffer is missing");
    if (mapped.probs_device == nullptr)
        return fail(err, "the mapped probs device buffer is missing");
    if (mapped.seq_host_bytes != nc_dflash2_draft_step_seq_bytes) {
        return fail(err, "the mapped seq host view is " + std::to_string(mapped.seq_host_bytes) +
                             " bytes, expected exactly " +
                             std::to_string(nc_dflash2_draft_step_seq_bytes));
    }
    if (mapped.probs_host_bytes != nc_dflash2_draft_step_probs_bytes) {
        return fail(err, "the mapped probs host view is " + std::to_string(mapped.probs_host_bytes) +
                             " bytes, expected exactly " +
                             std::to_string(nc_dflash2_draft_step_probs_bytes));
    }
    if (!aligned_to(mapped.seq_host, nc_dflash2_draft_step_mapped_alignment_bytes))
        return fail(err, "the mapped seq host view is not 4-byte aligned");
    if (!aligned_to(mapped.probs_host, nc_dflash2_draft_step_mapped_alignment_bytes))
        return fail(err, "the mapped probs host view is not 4-byte aligned");
    if (!aligned_to(mapped.seq_device, nc_dflash2_draft_step_mapped_alignment_bytes))
        return fail(err, "the mapped seq device buffer is not 4-byte aligned");
    if (!aligned_to(mapped.probs_device, nc_dflash2_draft_step_mapped_alignment_bytes))
        return fail(err, "the mapped probs device buffer is not 4-byte aligned");
    if (!ptr_range_fits(mapped.seq_host, nc_dflash2_draft_step_seq_bytes) ||
        !ptr_range_fits(mapped.probs_host, nc_dflash2_draft_step_probs_bytes))
        return fail(err, "a mapped host view range overflows the address space");
    if (!ptr_range_fits(mapped.seq_device, nc_dflash2_draft_step_seq_bytes) ||
        !ptr_range_fits(mapped.probs_device, nc_dflash2_draft_step_probs_bytes))
        return fail(err, "a mapped device buffer range overflows the address space");
    // All four ranges are checked, not only the two host views: the selector validator
    // already keeps the two device buffers apart, but nothing else keeps a host view from
    // sitting inside the device buffer it is copied from, which would make the
    // copy-back a self-overlapping copy.
    //
    // Exactly two pairs may share an address, and only when they share it exactly: the
    // seq host view with the seq device buffer, and the probs host view with the probs
    // device buffer. That is one mapped allocation seen through its host view and its
    // device handle, which is the alias case, and mapped_mode_ok already requires the
    // whole declaration to be aliased or wholly copied. Every other pair must be
    // disjoint: seq host with probs host, seq host with probs device, probs host with
    // seq device and seq device with probs device. Equal begins are therefore NOT a
    // blanket exemption - a cross-role pair that starts at the same address overlaps
    // and is refused, which is what keeps a 64-byte seq view and a 60-byte probs view
    // from being one allocation handed in twice.
    struct Named {
        const char* name;
        uintptr_t begin;
        uint64_t bytes;
    };
    const Named ranges[4] = {
        {"seq host view", reinterpret_cast<uintptr_t>(mapped.seq_host),
         nc_dflash2_draft_step_seq_bytes},
        {"probs host view", reinterpret_cast<uintptr_t>(mapped.probs_host),
         nc_dflash2_draft_step_probs_bytes},
        {"seq device buffer", reinterpret_cast<uintptr_t>(mapped.seq_device),
         nc_dflash2_draft_step_seq_bytes},
        {"probs device buffer", reinterpret_cast<uintptr_t>(mapped.probs_device),
         nc_dflash2_draft_step_probs_bytes},
    };
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            // (0,2) is seq host against seq device and (1,3) is probs host against probs
            // device: the two same-role pairs. Only those may be the identical address,
            // and only because they are one buffer. Every other pair is checked even
            // when the begins match, so a cross-role overlap cannot hide behind equality.
            const bool same_role = (i == 0 && j == 2) || (i == 1 && j == 3);
            if (same_role && ranges[i].begin == ranges[j].begin) continue;
            if (dflash2_buffer_detail::ranges_overlap(ranges[i].begin, ranges[i].bytes,
                                                      ranges[j].begin, ranges[j].bytes)) {
                return fail(err, std::string("the mapped ") + ranges[i].name + " and " +
                                     ranges[j].name + " overlap");
            }
        }
    }
    return true;
}

// The declared mode has to agree with what the two address pairs actually say. A
// host and a device address can only be compared when they are in the same address
// space, which is exactly the alias case; there a declared alias must be the host
// pointer itself, and a copy-back pair must not be. Anything else is a caller that
// picked the wrong mode, and picking wrong means the flush/invalidate is skipped (or
// a copy is made between a range and itself).
inline bool mapped_mode_ok(const Dflash2DraftStepMapped& mapped, const Dflash2Config& cfg,
                           const Dflash2SelectorBufferActuals& buffers, std::string& err) {
    (void)cfg;
    if (buffers.seq != mapped.seq_device || buffers.probs != mapped.probs_device) {
        return fail(err, "the selector seq/probs buffers are not the declared device buffers");
    }
    const bool seq_same = static_cast<const void*>(mapped.seq_host) == mapped.seq_device;
    const bool probs_same = static_cast<const void*>(mapped.probs_host) == mapped.probs_device;
    if (seq_same != probs_same) {
        return fail(err, "the mapped seq and probs disagree on host/device identity; one pair "
                         "cannot be an alias and the other a copy");
    }
    if (mapped.mode == Dflash2DraftStepMappedMode::HostMappedAlias && !seq_same) {
        return fail(err, "the mapped mode is host_mapped_alias but the host views are not the "
                         "device buffers; that pair needs device_local_copy_back");
    }
    if (mapped.mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack && seq_same) {
        return fail(err, "the mapped mode is device_local_copy_back but the host view is the "
                         "device buffer itself; that pair is host_mapped_alias");
    }
    return true;
}

inline bool staging_ok(const Dflash2DraftStepStaging& staging, uint64_t embed_bytes,
                       std::string& err) {
    if (staging.host_rows == nullptr) return fail(err, "the host staging rows are missing");
    if (staging.device_rows == nullptr) return fail(err, "the device embedding rows are missing");
    if (staging.host_rows_bytes != embed_bytes) {
        return fail(err, "the host staging rows are " + std::to_string(staging.host_rows_bytes) +
                             " bytes, expected exactly " + std::to_string(embed_bytes));
    }
    if (staging.device_rows_bytes != embed_bytes) {
        return fail(err, "the device embedding rows are " +
                             std::to_string(staging.device_rows_bytes) +
                             " bytes, expected exactly " + std::to_string(embed_bytes));
    }
    if (!aligned_to(staging.host_rows, nc_dflash2_draft_step_embed_alignment_bytes))
        return fail(err, "the host staging rows are not 8-byte aligned");
    if (!aligned_to(staging.device_rows, nc_dflash2_draft_step_embed_alignment_bytes))
        return fail(err, "the device embedding rows are not 8-byte aligned");
    if (!ptr_range_fits(staging.host_rows, embed_bytes) ||
        !ptr_range_fits(staging.device_rows, embed_bytes))
        return fail(err, "a staging range overflows the address space");
    return true;
}

// The gather's own preconditions, as far as the host can state them before the
// callback runs: the table matches the published config, its row extent is the
// pinned one, the F32 scratch the gather needs for a non-BF16 table is present, and
// the three ranges the gather touches are pairwise disjoint.
// dflash2_stage_draft_embedding_rows() re-checks all of it; this keeps a caller from
// approving a request that the staging callback would have to refuse.
//
// The three overlap checks mirror nc_dflash2_embed_stage.hpp (table_row_overlap(),
// then the staged-rows/scratch pair, then scratch against the same two table rows),
// so this header cannot approve a request the gather rejects. They are exactly the
// ranges the gather reads and writes: the staged 16 rows, the F32 scratch when the
// table is not BF16, and the two table rows actually accessed - the pending token's
// row and the mask id's row. The rest of the table, allocator slack and unused
// output capacity stay caller preconditions, matching the repo rule that only
// accessed ranges are validated.
inline bool embed_table_ok(const Dflash2Config& cfg, const Dflash2EmbeddingSource& table,
                           const Dflash2DraftStepStaging& staging, int pending_token,
                           std::string& err) {
    if (table.raw == nullptr) return fail(err, "the embedding table storage is missing");
    if (table.vocab_size != cfg.vocab_size || table.hidden_size != cfg.hidden_size) {
        return fail(err, "the embedding table is " + std::to_string(table.vocab_size) + "x" +
                             std::to_string(table.hidden_size) + ", expected " +
                             std::to_string(cfg.vocab_size) + "x" +
                             std::to_string(cfg.hidden_size));
    }
    if (!dflash2_embedding_qtype_supported(table.qtype)) {
        return fail(err, "the embedding table quantisation is not supported by the gather");
    }
    const int64_t row_bytes = nc_qtype_row_bytes(table.qtype, (int64_t)table.hidden_size);
    if (row_bytes <= 0 || table.row_bytes != (size_t)row_bytes) {
        return fail(err, "the embedding table row is " + std::to_string(table.row_bytes) +
                             " bytes, expected " + std::to_string(row_bytes));
    }
    // The two table rows the gather reads. cfg.mask_token_id is pinned to 999 and
    // pending_token was already range-checked against this vocabulary, so both row
    // offsets are in range; the products are still checked for overflow the way the
    // gather does, because row_bytes is the caller's size_t.
    if (!dflash2_draft_detail::size_mul_ok((size_t)pending_token + 1u, table.row_bytes) ||
        !dflash2_draft_detail::size_mul_ok((size_t)cfg.mask_token_id + 1u, table.row_bytes)) {
        return fail(err, "the accessed embedding table byte extent overflows");
    }
    const uintptr_t pending_row = reinterpret_cast<uintptr_t>(table.raw) +
                                  (uintptr_t)pending_token * (uintptr_t)table.row_bytes;
    const uintptr_t mask_row = reinterpret_cast<uintptr_t>(table.raw) +
                               (uintptr_t)cfg.mask_token_id * (uintptr_t)table.row_bytes;
    const auto row_overlap = [&](uintptr_t other, uint64_t other_bytes) {
        return dflash2_buffer_detail::ranges_overlap(other, other_bytes, pending_row,
                                                     table.row_bytes) ||
               dflash2_buffer_detail::ranges_overlap(other, other_bytes, mask_row,
                                                     table.row_bytes);
    };

    const uintptr_t staged = reinterpret_cast<uintptr_t>(staging.host_rows);
    if (row_overlap(staged, nc_dflash2_draft_step_embed_bytes)) {
        return fail(err, "the staged embedding rows and the accessed embedding table rows "
                         "overlap");
    }

    if (table.qtype == NcQuantType::BF16) return true;
    // Every other supported qtype dequantises through the caller's F32 row buffer.
    if (staging.scratch == nullptr) {
        return fail(err, "the embedding table is not BF16, so the gather needs the F32 row "
                         "scratch the request does not provide");
    }
    if (staging.scratch_bytes < (uint64_t)cfg.hidden_size * sizeof(float)) {
        return fail(err, "the F32 row scratch is " + std::to_string(staging.scratch_bytes) +
                             " bytes, expected at least " +
                             std::to_string((uint64_t)cfg.hidden_size * sizeof(float)));
    }
    if (!aligned_to(staging.scratch, alignof(float)))
        return fail(err, "the F32 row scratch is not float-aligned");
    const uintptr_t scratch = reinterpret_cast<uintptr_t>(staging.scratch);
    const uint64_t scratch_bytes = (uint64_t)cfg.hidden_size * sizeof(float);
    if (dflash2_buffer_detail::ranges_overlap(staged, nc_dflash2_draft_step_embed_bytes,
                                             scratch, scratch_bytes)) {
        return fail(err, "the staged embedding rows and the F32 row scratch overlap");
    }
    if (row_overlap(scratch, scratch_bytes)) {
        return fail(err, "the F32 row scratch and the accessed embedding table rows overlap");
    }
    return true;
}

inline bool output_values_ok(const uint32_t* ids, const float* probs, int slots, int vocab,
                             std::string& err) {
    if (ids == nullptr || probs == nullptr) return fail(err, "an output view is null");
    for (int i = 0; i < slots; ++i) {
        if (ids[i] == nc_dflash2_draft_step_exhausted_id) {
            return fail(err, "slot " + std::to_string(i) +
                                 " is the selector's exhausted marker, so the block produced no token");
        }
        if (ids[i] >= static_cast<uint32_t>(vocab)) {
            return fail(err, "slot " + std::to_string(i) + " holds id " +
                                 std::to_string(ids[i]) + " outside the vocabulary 0.." +
                                 std::to_string(vocab - 1));
        }
        const float p = probs[i];
        if (!std::isfinite(p) || p < 0.0f || p > 1.0f) {
            return fail(err, "slot " + std::to_string(i) + " holds a probability outside [0, 1]");
        }
    }
    return true;
}

}  // namespace dflash2_draft_step_detail

// One draft step. See the file comment for the order, the start condition and the
// failure model. Returns true only when the block completed, its stream drained, its
// outputs were acquired and validated, and the ring recorded exactly one completion.
inline bool dflash2_draft_step(Dflash2RingState& ring, Dflash2ComposeState& compose,
                               const Dflash2DraftStepRequest& req,
                               const Dflash2DraftStepDevice& dev,
                               Dflash2DraftStepResult& out, std::string& err) {
    using namespace dflash2_draft_step_detail;
    err.clear();

    // ---- 1. Validate everything. Nothing is called and nothing is changed. ----
    if (req.cfg == nullptr) return fail(err, "the published config is required");
    if (req.plan == nullptr) return fail(err, "the buffer plan is required");
    if (req.views.embed_table == nullptr) {
        return fail(err, "the embedding table view is required; stage_embed cannot resolve a row "
                         "without it");
    }
    if (req.views.block_weights == nullptr) return fail(err, "the block weight view is required");
    if (req.views.shared == nullptr) return fail(err, "the shared buffer view is required");
    if (req.views.rings == nullptr) return fail(err, "the per-layer ring view is required");
    if (req.views.embed == nullptr) return fail(err, "the embed prelude view is required");
    if (req.views.head_facts == nullptr) return fail(err, "the target bind facts are required");
    if (req.views.head_weight == nullptr) return fail(err, "the head weight view is required");
    if (req.views.head_buffers == nullptr) return fail(err, "the head buffer view is required");
    if (req.views.hproj_weight == nullptr) return fail(err, "the hproj weight view is required");
    if (req.views.hproj_buffers == nullptr) return fail(err, "the hproj buffer view is required");
    if (req.views.codebooks == nullptr) return fail(err, "the selector codebook view is required");
    if (req.views.selector == nullptr) return fail(err, "the selector buffer view is required");

    if (dev.stage_embed == nullptr || dev.upload == nullptr || dev.compose == nullptr ||
        dev.head == nullptr || dev.hproj == nullptr || dev.publish_seq0 == nullptr ||
        dev.selector == nullptr || dev.sync == nullptr || dev.acquire == nullptr ||
        dev.park == nullptr) {
        return fail(err, "the device seam is incomplete; every stage, the drain, the acquire and "
                         "the park callback are required");
    }
    if (dev.ctx == nullptr) {
        return fail(err, "the device context is missing; every callback reaches the session "
                         "through it, so a step with no context cannot be run");
    }

    const Dflash2DraftStepFacts& facts = req.facts;
    if (facts.tree_mode) return fail(err, "tree mode is not supported (published linear mode only)");
    if (facts.kv_snapshots) return fail(err, "KV ring snapshots are not supported");
    if (facts.use_shortlist) return fail(err, "the shortlist head is not supported");
    if (facts.mtp_active || facts.lookup_active || facts.suffix_active) {
        return fail(err, "another drafter is active (mtp/lookup/suffix); one drafter per step");
    }
    if (facts.device < 0) return fail(err, "a real device id is required");
    if (facts.stream_device != facts.device) {
        return fail(err, "the launch stream is on device " + std::to_string(facts.stream_device) +
                             " but the draft buffers are on device " + std::to_string(facts.device));
    }
    if (facts.handle_device != facts.device) {
        return fail(err, "the BLAS handle is on device " + std::to_string(facts.handle_device) +
                             " but the draft buffers are on device " + std::to_string(facts.device));
    }
    if (facts.stream == nullptr) return fail(err, "the launch stream is missing");
    if (facts.cublas == nullptr) return fail(err, "the borrowed BLAS handle is missing");
    if (!facts.stream_is_session_compute) {
        return fail(err, "the launch stream must be the session's compute stream");
    }
    if (!facts.handle_is_session_borrow) {
        return fail(err, "the BLAS handle must be the session's borrowed handle");
    }
    if (facts.max_chunk <= 0) return fail(err, "max_chunk must be the target's row capacity");
    if (req.plan->max_tap_rows != static_cast<uint64_t>(facts.max_chunk)) {
        return fail(err, "the buffer plan is sized for max_chunk " +
                             std::to_string(req.plan->max_tap_rows) + " but the target reports " +
                             std::to_string(facts.max_chunk));
    }
    if (req.requested_slots < 1 || req.requested_slots > nc_dflash2_draft_step_max_slots) {
        return fail(err, "requested drafts must be in 1.." +
                             std::to_string(nc_dflash2_draft_step_max_slots) + " (got " +
                             std::to_string(req.requested_slots) + ")");
    }
    // max_chunk - 1 without the subtraction in int: a verify runs N + 1 rows as one
    // chunk, so a chunk of 0 or less admits nothing, and INT_MIN cannot wrap here.
    const int64_t chunk_slots = static_cast<int64_t>(facts.max_chunk) - 1;
    if (static_cast<int64_t>(req.requested_slots) > chunk_slots) {
        return fail(err, "requested drafts " + std::to_string(req.requested_slots) +
                             " exceed max_chunk - 1 = " + std::to_string(chunk_slots) +
                             "; the verify runs the drafts plus the base row as one chunk");
    }
    if (!dflash2_compose_state_can_reuse(compose)) {
        return fail(err, "the compose state is not idle; rebuild the rings and the scratch first");
    }
    if (!dflash2_draft_step_ring_ready(ring, req.anchor, req.cur_pos, err)) return false;
    if (req.pending_token < 0 || req.pending_token >= req.cfg->vocab_size) {
        return fail(err, "the pending token " + std::to_string(req.pending_token) +
                             " is outside [0, " + std::to_string(req.cfg->vocab_size) + ")");
    }
    if (req.cfg->mask_token_id != 999) {
        return fail(err, "unsupported mask token id (supported: 999)");
    }
    {
        std::string stage_err;
        if (!staging_ok(req.staging, nc_dflash2_draft_step_embed_bytes, stage_err))
            return fail(err, stage_err);
        std::string mapped_err;
        if (!mapped_layout_ok(req.mapped, mapped_err)) return fail(err, mapped_err);
        std::string table_err;
        if (!embed_table_ok(*req.cfg, *req.views.embed_table, req.staging,
                            req.pending_token, table_err))
            return fail(err, table_err);
    }

    Dflash2DraftStepPlan plan;
    plan.requested_slots = req.requested_slots;
    plan.slots = nc_dflash2_draft_step_slots;
    plan.verify_slots = nc_max_verify_drafts(req.requested_slots, facts.max_chunk);
    plan.anchor = req.anchor;
    plan.from = ring.from;
    plan.max_chunk = facts.max_chunk;
    plan.device = facts.device;
    plan.stage_bytes = nc_dflash2_draft_step_embed_bytes;
    plan.upload_bytes = nc_dflash2_draft_step_embed_bytes;
    plan.seq_bytes = nc_dflash2_draft_step_seq_bytes;
    plan.probs_bytes = nc_dflash2_draft_step_probs_bytes;
    plan.compose_options.anchor = req.anchor;
    plan.compose_options.from = ring.from;

    // The compose prelude and the five layers, through the reviewed validator. The
    // compose options are derived here, not accepted from the caller, so the block
    // cannot be started at an anchor or floor other than the ring's own.
    {
        std::string compose_err;
        if (!dflash2_compose_validate(*req.cfg, plan.compose_options, *req.views.block_weights,
                                      *req.views.shared, req.views.rings, *req.views.embed,
                                      plan.compose, compose_err)) {
            return fail(err, compose_err);
        }
    }
    // The composed plan must land on the ring's committed end and floor. Comparing
    // against req.anchor alone would be vacuous, because the options were built from
    // it; ring.end is the independent value a caller cannot restate.
    if (plan.compose.anchor != ring.end || plan.compose.from != ring.from) {
        return fail(err, "the composed plan did not preserve the ring end and floor");
    }

    // The 15-row head from activation row 1 of the 16-row x. The options are recorded
    // in the plan, so the head wrapper can be called with the exact options the
    // validation approved instead of a set the callback reconstructs.
    {
        Dflash2HeadPlanOptions& head_opts = plan.head_options;
        head_opts.rows = nc_dflash2_draft_step_slots;
        head_opts.input_present = req.views.head_buffers->activation != nullptr;
        head_opts.input_aligned =
            aligned_to(req.views.head_buffers->activation,
                       nc_dflash2_head_plan_alignment_bytes);
        head_opts.output_present = req.views.head_buffers->logits != nullptr;
        head_opts.output_aligned =
            aligned_to(req.views.head_buffers->logits, nc_dflash2_head_plan_alignment_bytes);
        head_opts.input_row_capacity = static_cast<uint64_t>(nc_dflash2_draft_step_rows);
        head_opts.output_row_capacity = static_cast<uint64_t>(nc_dflash2_draft_step_slots);
        std::string head_err;
        if (!dflash2_head_projection_validate(*req.cfg, *req.views.head_facts, head_opts,
                                              *req.views.head_weight, *req.views.head_buffers,
                                              plan.head, head_err)) {
            return fail(err, head_err);
        }
    }
    if (plan.head.projected_rows != nc_dflash2_draft_step_slots ||
        plan.head.input_row_start != 1) {
        return fail(err, "the head plan does not project 15 slots from activation row 1");
    }

    // The M=15 hidden projection from the same row 1 of the same x.
    {
        std::string hproj_err;
        if (!dflash2_hproj_launch_args(*req.cfg, *req.views.hproj_weight,
                                       *req.views.hproj_buffers, plan.hproj, hproj_err)) {
            return fail(err, hproj_err);
        }
    }
    if (plan.hproj.m != nc_dflash2_draft_step_slots) {
        return fail(err, "the hidden projection does not run the pinned 15 draft rows");
    }

    // The full-vocabulary linear selector over the mapped device aliases.
    {
        std::string selector_err;
        if (!dflash2_selector_launch_args(*req.cfg, *req.plan, *req.views.codebooks,
                                          *req.views.selector, req.views.inv_t, plan.selector,
                                          selector_err)) {
            return fail(err, selector_err);
        }
    }
    if (plan.selector.slots != nc_dflash2_draft_step_slots) {
        return fail(err, "the selector does not run the pinned 15 draft slots");
    }
    plan.device_stages = dflash2_draft_step_device_stage_count;

    // Cross-stage identities: one pipeline, not four views of different buffers.
    const uint64_t embed_bytes = nc_dflash2_draft_step_embed_bytes;
    if (req.views.embed->emb_rows != req.staging.device_rows) {
        return fail(err, "the compose embedding rows are not the uploaded device rows");
    }
    if (req.views.embed->emb_rows_bytes != embed_bytes) {
        return fail(err, "the compose embedding rows are " +
                             std::to_string(req.views.embed->emb_rows_bytes) +
                             " bytes, expected exactly " + std::to_string(embed_bytes));
    }
    if (req.views.head_buffers->activation != req.views.shared->x) {
        return fail(err, "the head activation is not the composed x buffer");
    }
    if (req.views.hproj_buffers->input != req.views.shared->x) {
        return fail(err, "the hidden projection input is not the composed x buffer");
    }
    if (req.views.hproj_buffers->input_bytes < embed_bytes) {
        return fail(err, "the hidden projection input is " +
                             std::to_string(req.views.hproj_buffers->input_bytes) +
                             " bytes, expected at least the 16-row " +
                             std::to_string(embed_bytes));
    }
    if (req.views.head_buffers->activation_bytes < embed_bytes) {
        return fail(err, "the head activation is " +
                             std::to_string(req.views.head_buffers->activation_bytes) +
                             " bytes, expected at least the 16-row " +
                             std::to_string(embed_bytes));
    }
    if (req.views.head_buffers->logits != req.views.selector->logits) {
        return fail(err, "the selector logits are not the head's logits buffer");
    }
    if (plan.hproj.c != req.views.selector->hid) {
        return fail(err, "the selector hid rows are not the hidden projection output");
    }
    if (plan.selector.seq != req.mapped.seq_device) {
        return fail(err, "the selector seq pointer is not the declared device buffer");
    }
    if (plan.selector.probs != req.mapped.probs_device) {
        return fail(err, "the selector probs pointer is not the declared device buffer");
    }

    // The exact kind of buffer pair the caller declared for seq/probs.
    if (!mapped_mode_ok(req.mapped, *req.cfg, *req.views.selector, err)) return false;

    // One call builder: every callback sees the same resolved identity, the same
    // validated plan and the caller's own views and mapped objects. compose_state is
    // exposed only once the block exists, so the staging callback cannot advance or
    // poison a state that has not started.
    bool block_started = false;
    auto make_call = [&](Dflash2DraftStepStage stage) {
        Dflash2DraftStepCall call;
        call.stage = stage;
        call.stream = facts.stream;
        call.cublas = facts.cublas;
        call.device = facts.device;
        call.plan = &plan;
        call.views = &req.views;
        call.staging = &req.staging;
        call.mapped = &req.mapped;
        call.compose_state = block_started ? &compose : nullptr;
        call.pending_token = static_cast<uint32_t>(req.pending_token);
        return call;
    };

    // Every device entry has one signature, so one runner serves them all and no stage
    // can be dispatched with a differently shaped call.
    using StageFn = bool (*)(void*, const Dflash2DraftStepCall&, std::string&);
    std::string stage_err;
    // 0 = reported success, 1 = reported failure, 2 = threw.
    auto run_stage = [&](StageFn fn, Dflash2DraftStepStage stage) -> int {
        const Dflash2DraftStepCall call = make_call(stage);
        stage_err.clear();
        try {
            return fn(dev.ctx, call, stage_err) ? 0 : 1;
        } catch (...) {
            return 2;
        }
    };

    // ---- 2. Host staging, before the ring is touched. ----
    {
        const int rc = run_stage(dev.stage_embed, Dflash2DraftStepStage::StageEmbed);
        if (rc != 0) {
            // Nothing device-side has been requested and the ring is untouched.
            return fail(err, "stage_embed: " +
                                 (rc == 2 ? std::string("the host staging callback threw")
                                          : (stage_err.empty() ? std::string("no reason reported")
                                                               : stage_err)));
        }
    }

    // ---- 3. Start the block. ----
    {
        std::string begin_err;
        if (!dflash2_ring_begin_draft(ring, req.anchor, begin_err)) return fail(err, begin_err);
        block_started = true;
    }

    // From here the block is in flight: no rollback, and every abort drains, poisons
    // the ring, and parks when the drain is uncertain.
    bool compose_requested = false;

    auto abort_step = [&](Dflash2DraftStepStage stage, const std::string& text, bool drained,
                          bool drain_attempted) -> bool {
        const char* name = dflash2_draft_step_stage_name(stage);
        std::string reason = std::string(name) + ": " +
                             (text.empty() ? std::string("no reason reported") : text);
        bool drain_ok = drained;
        if (!drain_attempted) {
            // Drain before telling anyone the block failed: queued writes must not be
            // left running under a caller that is about to reuse or free buffers. The
            // drain is told which stage failed, so it can name it in its own log.
            const Dflash2DraftStepCall drain_call = make_call(stage);
            std::string drain_err;
            try {
                drain_ok = dev.sync(dev.ctx, drain_call, drain_err);
            } catch (...) {
                drain_ok = false;
            }
        }
        dflash2_ring_poison(ring, Dflash2RingPoisonCause::StreamFailure);
        if (compose_requested) dflash2_compose_state_poison(compose, name);
        if (!drain_ok) {
            std::string park_reason = "draft step: the " + reason +
                                      " could not be drained, so the caller is parked: no reset, "
                                      "no re-init and no reuse of the session's streams or target "
                                      "state";
            dev.park(dev.ctx, name, park_reason);
            err = park_reason;
            return false;
        }
        err = "draft step: " + reason;
        return false;
    };

    auto abort_from = [&](Dflash2DraftStepStage stage, int rc)
        -> bool { return abort_step(stage, rc == 2 ? "the callback threw" : stage_err, false, false); };

    // ---- 4. Upload the staged rows. ----
    {
        const int rc = run_stage(dev.upload, Dflash2DraftStepStage::Upload);
        if (rc != 0) return abort_from(Dflash2DraftStepStage::Upload, rc);
    }

    // ---- 5. The composed forward. ----
    {
        // Counted before the request: a false return does not mean nothing launched.
        compose_requested = true;
        const int rc = run_stage(dev.compose, Dflash2DraftStepStage::Compose);
        if (rc != 0) return abort_from(Dflash2DraftStepStage::Compose, rc);
    }

    // ---- 6, 7. Head and hidden projection from the same x. ----
    {
        const int rc = run_stage(dev.head, Dflash2DraftStepStage::Head);
        if (rc != 0) return abort_from(Dflash2DraftStepStage::Head, rc);
    }
    {
        const int rc = run_stage(dev.hproj, Dflash2DraftStepStage::Hproj);
        if (rc != 0) return abort_from(Dflash2DraftStepStage::Hproj, rc);
    }

    // ---- 8. Publish seq[0] before the walk is enqueued. ----
    {
        const int rc = run_stage(dev.publish_seq0, Dflash2DraftStepStage::PublishSeq0);
        if (rc != 0) return abort_from(Dflash2DraftStepStage::PublishSeq0, rc);
    }

    // ---- 9. The selector. ----
    {
        const int rc = run_stage(dev.selector, Dflash2DraftStepStage::Selector);
        if (rc != 0) return abort_from(Dflash2DraftStepStage::Selector, rc);
    }

    // ---- 10. Drain the draft stream. ----
    {
        const int rc = run_stage(dev.sync, Dflash2DraftStepStage::Sync);
        // The drain was attempted here, so a failed or throwing drain is already the
        // uncertain case: it must not trigger a second drain.
        if (rc != 0)
            return abort_step(Dflash2DraftStepStage::Sync,
                              rc == 2 ? "the drain callback threw" : stage_err, false, true);
    }

    // ---- 11. Acquire the mapped outputs. ----
    {
        // The drain succeeded, so a failure from here is a known state: the block wrote
        // a ring span nothing can describe, which is poisoned without parking.
        const int rc = run_stage(dev.acquire, Dflash2DraftStepStage::Acquire);
        if (rc != 0)
            return abort_step(Dflash2DraftStepStage::Acquire,
                              rc == 2 ? "the callback threw" : stage_err, true, true);
    }

    // ---- 12. Validate the 15 slots before any of them is exposed. ----
    {
        // seq[0] must still hold the pending token the step published. The walk reads it
        // as its base row, so a changed value means either the publish never landed or
        // the walk overwrote its own input: in both cases the 15 slots were drafted from
        // a base this step cannot describe, and they must not be handed out.
        if (req.mapped.seq_host[0] != static_cast<uint32_t>(req.pending_token)) {
            return abort_step(Dflash2DraftStepStage::Acquire,
                              "seq[0] holds " + std::to_string(req.mapped.seq_host[0]) +
                                  " after the drain but the step published " +
                                  std::to_string(req.pending_token) +
                                  "; the walk did not draft from the pending token",
                              true, true);
        }
        std::string values_err;
        const uint32_t* ids = req.mapped.seq_host + 1;  // seq[0] is the pending token
        if (!output_values_ok(ids, req.mapped.probs_host, nc_dflash2_draft_step_slots,
                             req.cfg->vocab_size, values_err)) {
            return abort_step(Dflash2DraftStepStage::Acquire, values_err, true, true);
        }
    }

    // ---- 13. Complete the block, exactly once. ----
    {
        std::string complete_err;
        if (!dflash2_ring_complete_draft(ring, true, complete_err)) {
            return abort_step(Dflash2DraftStepStage::Sync, complete_err, true, true);
        }
    }

    Dflash2DraftStepResult result;
    result.outcome = Dflash2DraftStepOutcome::Drafted;
    result.requested_slots = plan.requested_slots;
    result.produced_slots = plan.slots;
    result.verify_slots = plan.verify_slots;
    result.verified = false;
    result.accepted_drafts = -1;
    result.committed_rows = -1;
    result.anchor = plan.anchor;
    result.mapped_mode = req.mapped.mode;
    for (int i = 0; i < nc_dflash2_draft_step_slots; ++i) {
        result.ids[i] = req.mapped.seq_host[1 + i];
        result.probs[i] = req.mapped.probs_host[i];
    }
    out = result;
    return true;
}

}  // namespace strata::nemochonk
