// engine/include/strata/nemochonk/nc_verify_commit_plan.hpp
//
// Host-only (CUDA-free) admission and commit planning for ONE TensorFold
// speculative verify window on the NemoChonk target stack. Shared by the engine
// and the host test suite; no CUDA, cuBLAS or third-party tensor-backend include.
//
// Planning only: nothing here allocates, launches, synchronizes, downloads,
// records GDP history or mutates engine state. It answers two questions: may this
// window run (nc_verify_admit), and, after the caller has compared the target
// rows itself, what does the pass commit (nc_verify_commit).
//
// Return and error semantics: both return true on success and false on failure.
// err is cleared on entry, so it is empty on success and holds the reason on
// failure; an error from an earlier call never survives a later successful call.
//
// Admission is fail closed and runs before the forward. A rejected admission
// leaves the output window untouched, so a caller that drops the error cannot
// forward a half-admitted window. A window is admitted only when all of these
// hold:
//   - Tap capture is active: the verify readout is the capture ring, so there is
//     nothing to verify against without it. One GPU, or two with the opt-in
//     allow_multi_gpu argument of nc_verify_admit (--dflash2-multi-gpu), no peer
//     expert device, pinned 40-block hidden=3072 target. Reused from nc_dflash2_taps.hpp
//     (nc_dflash2_tap_load_opts_ok / nc_dflash2_tap_forward_request_ok), not
//     restated here.
//   - The window is ONE chunk: Vlen = drafts + 1 fits max_chunk() and the KV
//     context. A second chunk would restart the GDP history at slot 0, and
//     max_chunk() is also the capture ring's row capacity, so Vlen captured rows
//     always fit the ring the commit reads.
//   - 1 <= drafts <= the caller's draft cap, itself clamped to at most
//     nc_max_verify_drafts_tensorfold (15) and bounded by the one-chunk limit. The cap
//     field defaults to nc_max_verify_drafts_live (5), so an unset caller gets today's
//     limit, but admission does not hardcode 5: it takes the caller's cap and clamps it
//     down. Zero drafts is rejected, never replaced by another draft source: this
//     window plans one caller-supplied draft list and has no fallback drafting path.
//   - That list is the only draft source. An active MTP head, an active lookup
//     drafter or an active suffix drafter is refused, because each of them drafts
//     behind the caller's back, and the accepted count must come from an exact
//     compare of the target rows against the drafts: a sampled acceptance draws its
//     decision instead of comparing, so the count it produces is not reproducible
//     from the rows and this planner does not describe it. These two facts are
//     checked before every placement, geometry and history fact, so a request that
//     could never be verified is never examined as if it could. Nothing in this tree
//     drives this header today, and a caller that keeps the engine's own MTP, lookup
//     or suffix drafting cannot present its window here: that refusal is one reason
//     no engine path calls this planner yet.
//
//   - The window base equals the engine's live token position, and the whole
//     window fits the context with 64-bit position arithmetic.
//   - Every GDP layer the pass advances has both of these caller facts:
//       (a) its four history buffers are supplied, read from the actual pointers
//           through NcVerifyGdpHistoryPointers (the engine's *_hist arrays, not the
//           live conv/ssm state), and
//       (b) valid conv/ssm history for it is asserted, layer by layer through a
//           mask whose bit k is the engine's DENSE GDP layer index k (the gdp_idx
//           counter that assigns mixer slots), never a logical layer id, a block
//           index or a sublayer id.
//     Presence and validity are deliberately separate: a non-null buffer pointer
//     proves only that the caller named a buffer at that address. It does not prove
//     the buffer holds this run's history, that it belongs to this layer or this
//     model, or that its contents are anything but zeros, and a dangling or
//     misdirected pointer cannot be told from a live one here. Validity, and the
//     identity of the model/weights the history belongs to, stay caller-owned facts
//     checked elsewhere; nothing here can tell one model's GDP state from another's.
//     What the pointers do add is checkable: none of them may be null, and no two
//     named buffers may be the same address, since the forward writes every one of
//     them and the rollback reads every one of them. That is the whole of it: the
//     check is done once, on the addresses the caller names at admission, so it says
//     nothing about the buffers still being allocated, still mapped to this device,
//     or still being the ones the forward writes and the rollback reads. Keeping
//     them alive and unchanged until the commit is caller work. The slot count is
//     likewise a caller fact: this header only bounds the mask and the table to it,
//     so a bit for a layer that does not exist cannot pass and no entry past the
//     slots is read.
//
// Why the current CLI cannot supply these buffers, stated so nobody reads admission
// as proof that a device run is reachable: the four *_hist arrays are allocated only
// when the load enables drafting, at two sites in NcEngine::load that differ by one
// term, one per model-loading branch:
//   GGUF branch:         (opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0
//   safetensors branch:   opts.load_mtp                 || opts.lookup_min_match > 0
// The safetensors gate is the more permissive of the two, so a load that allocates
// them at all needs --mtp/--mtp-dir or --lookup in some form. Both gates sit inside
// the per-block loop, next to the live q_conv/k_conv/v_conv/ssm allocations. Tap
// capture, which is the readout this window verifies against, is on when
// NcEngineOpts::capture_dflash2_taps is set or dflash2_dir is non-empty
// (NcEngine::load: "capture_taps = opts.capture_dflash2_taps || !opts.dflash2_dir.empty()");
// no CLI flag sets capture_dflash2_taps directly, and the only CLI load that
// implies it is --tensorfold-weights, whose path then refuses --mtp and --lookup
// before any model or device work (nc_tensorfold_cli.hpp, nc_main.cpp --tensorfold-weights). So on
// the CLI today capture and drafting are mutually exclusive: capture without
// drafting has no *_hist arrays to name, and drafting without capture has no verify
// readout. The pair of gates is closed for the current CLI by construction, not
// merely unimplemented, and a device test of this window needs a load that
// allocates the four histories and enables capture in the same run.
//
// Commit runs after the forward. Acceptance itself stays the caller's exact
// compare of the target rows against the drafts: this header never re-derives it
// and only validates and translates the accepted count.
//   accepted in [0, drafts]  ->  committed_rows = accepted + 1
//
// The one premise this translation rests on is aliasing: the rows the caller
// compared and the history the rollback will restore must belong to the SAME
// forward, per layer, because each dense GDP layer's *_hist arrays are its own and
// every later pass on that layer overwrites them, so slot `accepted` of a later
// pass describes a different token. Nothing here can see a forward, a target row or
// a history slot, so the caller's one-window-per-forward discipline is the whole
// guarantee; a caller that admits and commits around a second forward gets a count
// that is arithmetically valid and describes the wrong rows.
//
// The tap prefix is layer-state taps in the DFlash2 capture ring. It is NOT a KV
// cache prefix and NOT the engine's prefix checkpoint reused by reuse_prefix(): this
// header plans one verify window's rows and nothing that survives as a KV, DSA or
// MTP-cache prefix. Read "prefix" below as "leading rows of one window" only.
//
// The tap prefix is the retained layer-state rows, and it is NOT the predicted
// next token. Window row r holds the read of absolute position base_pos + r, and
// row r is what predicts the token at base_pos + r + 1. So:
//   row 0                      the re-verified base token (already committed, fed
//                              again by this pass)
//   rows 1..accepted           the accepted drafts
//   row accepted               also predicted the bonus token
// The bonus token itself is never fed by this pass: its own layer state is written
// when it becomes the next window's base row. committed_rows = accepted + 1 is
// therefore exactly the base row plus the accepted draft rows, it is also the row
// count the GDP commit rolls forward, and the committed taps are rows
// [0, committed_rows) at positions [base_pos, base_pos + committed_rows).
// nc_verify_tap_prefix_bytes() gives that prefix in bytes in the ring layout from
// nc_dflash2_taps.hpp, so the layout is not restated here. Taps at rows
// >= committed_rows are the rejected tail: not committed, and stale after the next
// forward.
//
// Pre- and post-rollback, which is where this can be misread: the forward writes
// all Vlen rows of taps AND all Vlen history rows; only afterwards does the GDP
// rollback restore the live conv/ssm from slot `accepted` (the GDP rollback step in
// NcEngine::step_mtp_impl, which calls nc_rollback_copy for the accepted index).
// So the rows exist before the rollback and the rollback does not touch them - it
// rewinds the live state, not the capture ring. The two views must then agree: the
// live state after the rollback is the state as of the token at
// base_pos + committed_rows - 1, which is exactly what the last committed tap row
// describes. A row in the rejected tail describes a position the rollback discarded,
// so it is never a state the engine continued from, and reading it as one would
// describe a run that never happened.
//
// Tap freshness is not tracked here because it is owned by the capture ring
// (nc_dflash2_taps.hpp): taps are valid only immediately after a successful
// forward with capture enabled, and are invalidated by reset_state(),
// reuse_prefix(), any failure, or another forward. A commit result therefore
// describes rows of one forward only; read the prefix before the next forward, and
// never re-read it after a reset, reuse, failure or new forward.
//
// One window object summarizes one forward. The commit record (committed) is a
// per-object planning guard, not a sequencing authority: it stops this object from
// committing or admitting twice, so a caller that keeps the same object cannot
// publish the same rows a second time by accident. It cannot see a fabricated
// record, a reset, a fresh window, or a copy taken before the commit, and it does
// not try to: a copy taken AFTER the commit carries the record and is refused, but
// a copy taken BEFORE it still has committed false, so both copies commit; the same
// holds for rebuilding the same fields, resetting, or admitting a fresh window at
// the same base_pos. Every one of those can publish the same rows a second time.
// There is deliberately no nonce or token here.
//
// Sequencing and freshness are owned by the engine, not by this record: the live
// token position, the GDP conv/ssm state, and the capture ring are the real
// authority, and the engine advances them once per forward. A caller must drive
// one admitted window per forward. Two explicit routes continue a run:
//   - next pass: admit a fresh NcVerifyWindow at the returned commit_pos;
//   - rebuilt state: nc_verify_reset(w) after rebuilding rings, GDP state and taps,
//     then admit again.
// Reset only clears this record; it rebuilds nothing for the caller.
//
// Failure. Any commit-time inconsistency (reported stream failure, an accepted
// count outside the admitted window, or a committed range that leaves the
// context) means the forward already advanced the layer state and the window can
// no longer be summarized. The window is then marked poisoned and every later
// call on that object fails until the caller resets it and rebuilds rings, GDP
// state and taps. Like the commit record, the poison marker is per object and
// advisory: a copy taken after the marker carries it, but a copy taken before it or
// a rebuilt record does not.
#pragma once

#include "strata/nemochonk/nc_dflash2_taps.hpp"
#include "strata/nemochonk/nc_verify_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace strata::nemochonk {

// The four history buffers one dense GDP layer needs for a verify pass, named as
// the engine names them: GdpState::q_conv_hist, k_conv_hist, v_conv_hist and
// ssm_hist (struct GdpState in nc_engine.cu, the four fields commented "Optional
// on-device history for zero-replay MTP verify rollback"). They are NOT the live
// conv/ssm state (q_conv, k_conv, v_conv, ssm) and this header names none of the
// live buffers.
//
// What the pass does with them, in order:
//   1. the direct forward WRITES this window's history into them, one row per token
//      of the window, and those rows are the ones the rollback later reads
//      (NcEngine::step_mtp_impl sets record_gdp_hist true around the verify
//      forward_tokens and false after it; run_gdp_mixer's gate "rec = record_gdp_hist
//      && T <= 6 && st.ssm_hist != nullptr" requires the history pointers to be
//      non-null, and the conv and ssm kernels receive "rec ? <state>_hist : nullptr");
//   2. after the caller's compare, the ROLLBACK READS slot `accepted` out of them
//      and copies it into the live state (kernel k_rollback_copy sources from
//      r.hist + accepted * r.bytes and is launched by nc_rollback_copy, both in
//      nc_kernels.cu; the descriptors built in NcEngine::step_mtp_impl pair each live
//      buffer with its own history buffer, four descs per GDP block).
// The pairing is per layer and per pass, and that is the whole premise: each dense
// GDP layer owns its own four arrays, allocated once when the load created that
// layer (both NcEngine::load drafting gates sit inside the per-block loop), and every later
// pass on that layer overwrites its rows in place. So a window's rows are produced
// and consumed inside the same pass on the same layer, and a slot `accepted` read in
// a later pass is a different token through the same address. These are the buffers
// a window must have; the live buffers are the rollback's destination and are not
// facts this header asks for.
//
// These are the only pointers admission reads, and this header compares and
// reports them, nothing more. The type is const void* on purpose: the header cannot
// know an element type, an extent, an owner or a device, so it must not pretend to.
// A non-null pointer says "the caller names a buffer here, now" and nothing about
// what is in it. Presence is not validity - that is a separate caller fact, the
// gdp_history_valid mask - and the two are never folded into one.
struct NcVerifyGdpHistoryPointers {
    const void* q_conv_hist = nullptr;
    const void* k_conv_hist = nullptr;
    const void* v_conv_hist = nullptr;
    const void* ssm_hist = nullptr;
};

inline constexpr int nc_verify_gdp_history_fields = 4;

// Field order is the engine's: q, k, v, ssm. Both structures here are aggregates,
// so a brace initializer fills them in declaration order and adding a field in the
// middle would silently reinterpret an existing positional initializer. Fill either
// one by member name. The name helpers below are what the rejection text uses, so a
// field name and its index can never drift apart silently.
//
// Index order used by the two helpers below and by the rejection text.
inline const void* nc_verify_gdp_history_field(const NcVerifyGdpHistoryPointers& p, int field) {
    switch (field) {
        case 0: return p.q_conv_hist;
        case 1: return p.k_conv_hist;
        case 2: return p.v_conv_hist;
        case 3: return p.ssm_hist;
        default: return nullptr;
    }
}

inline const char* nc_verify_gdp_history_field_name(int field) {
    switch (field) {
        case 0: return "q_conv_hist";
        case 1: return "k_conv_hist";
        case 2: return "v_conv_hist";
        case 3: return "ssm_hist";
        default: return "unknown";
    }
}

// First field of this layer that has no buffer, or -1 when all four are present.
inline int nc_verify_gdp_history_first_missing(const NcVerifyGdpHistoryPointers& p) {
    for (int field = 0; field < nc_verify_gdp_history_fields; ++field) {
        if (nc_verify_gdp_history_field(p, field) == nullptr) return field;
    }
    return -1;
}

// Caller-supplied facts for one verify window. Nothing is derived behind the
// caller's back, so every field is a fact the caller already owns.
//
// This is an aggregate, so brace initialization fills it in declaration order and a
// field inserted in the middle would silently reinterpret an existing positional
// initializer. New facts are therefore appended after gdp_history_valid and the
// struct is meant to be filled by member name. test_verify_commit_plan.cpp pins the
// layout for that reason.
struct NcVerifyAdmission {
    // Target readout and placement.
    bool capture_enabled = false;
    int n_gpus = 0;
    int peer_device = -1;
    int num_blocks = 0;
    int hidden = 0;

    // The window: [window_pos, window_pos + drafts + 1).
    int requested_drafts = 0;
    int max_chunk = 0;
    int max_ctx = 0;
    int64_t window_pos = 0;  // position of the re-verified last token
    int64_t active_pos = 0;  // engine's live token position

    // GDP layers this pass advances and the ones the caller has explicit valid
    // conv/ssm history for. Bit k is the engine's DENSE GDP layer index k (the
    // gdp_idx counter), not a logical layer id, block index or sublayer id. Both
    // masks are bounded by gdp_layer_slots, the caller's GDP layer count for the
    // loaded model; which model the history belongs to stays a caller check.
    int gdp_layer_slots = 0;
    uint64_t gdp_layers_needed = 0;
    uint64_t gdp_history_valid = 0;

    // Buffer facts for the needed layers, read from the real pointers rather than
    // from a mask: entry k describes dense GDP layer k and must be the caller's
    // table of at least gdp_layer_slots entries. Only entries whose bit is set in
    // gdp_layers_needed are read, so nothing past the declared slots is touched.
    // These describe buffer presence; they do not carry validity, which stays the
    // gdp_history_valid mask. The caller must keep all four buffers of every needed
    // layer allocated and unchanged until it commits: admission reads the addresses
    // once, and a buffer freed, reallocated or remapped afterwards is indistinguishable
    // here from the live one that was named.
    const NcVerifyGdpHistoryPointers* gdp_history = nullptr;

    // Draft sources. This window plans exactly one caller-supplied draft list, so a
    // generator that drafts on its own is refused before any other request fact is
    // read. All three are caller statements about the live run and default to "not
    // active"; each is a separate field because in this tree the lookup runner and
    // the suffix drafter are two names for related machinery and either wiring must
    // trip the gate.
    bool mtp_active = false;            // the MTP head is loaded and engaged
    bool lookup_active = false;         // the engine lookup drafter (min-match) is engaged
    bool suffix_drafter_active = false; // the suffix drafter is proposing from committed text

    // Target selection. The accepted count this header translates must be an exact
    // compare of the target rows against the drafts; a sampled acceptance draws its
    // decision, so the count is not reproducible from the rows and is not planned
    // here. The fact defaults to false (unsupported), so a caller that never states
    // it is refused rather than admitted by omission.
    bool greedy_target_compare = false;

    // Drafts the CALLER'S ALLOCATIONS can carry for this pass - not a preference and
    // not a capability of this planner. It describes buffers that already exist: the
    // per-layer GDP history (q_conv_hist/k_conv_hist/v_conv_hist/ssm_hist), the
    // lm_head logits rows and the d_act_q8 activation image. The default is
    // nc_max_verify_drafts_live (5), which matches the 6-row allocations in the tree
    // today, so a caller that never sets this field gets exactly the behaviour it got
    // before the field existed.
    //
    // Pass nc_max_verify_drafts_tensorfold (15) ONLY when the engine that will run
    // this pass actually allocated 16 rows for those buffers, the T <= 6 write path
    // that records history was widened, and lm_head is sliced. This header cannot
    // see an allocation, so passing 15 without them admits a window whose higher rows
    // are read unwritten: the planner proves the request is internally consistent and
    // nothing more.
    //
    // Zero and negative fail closed: a cap of 0 would silently mean "no drafts" while
    // the caller asked to verify some, so it is refused instead of clamped up. A cap
    // above nc_max_verify_drafts_tensorfold is clamped DOWN to it, never up to a row
    // count the buffers do not have, and the refusal names the cap actually in force.
    int draft_cap_for_allocated_rows = nc_max_verify_drafts_live;
};

// Layout pin, four independent checks, because each alone leaves a hole:
//   1. order: the cap follows greedy_target_compare, so the tail is unchanged in
//      meaning for a positional initializer.
//   2. tail extent: everything from the cap to the end of the object is that int.
//      An appended field grows sizeof and breaks this even when it would not disturb
//      an existing offset.
//   3. member count, checked in the test: a field inserted anywhere changes the
//      number of initializers a brace-init accepts, which no offset comparison over
//      named fields would report.
//   4. concrete offsets for every member, below. Ordering checks alone cannot see a
//      swap of two members of the same type: swapping peer_device and num_blocks
//      keeps the sequence ascending and both are int, so only a real offset catches
//      it. The literal offsets are ABI-neutral because none of the members they name
//      is a pointer, a long or anything whose size varies by target: bool is 1 byte
//      and int/int64_t use their natural alignment on every target this engine builds
//      for. Members from gdp_history onwards are pinned relative to it instead, so a
//      32-bit pointer build would still satisfy them.
static_assert(offsetof(NcVerifyAdmission, greedy_target_compare) <
                  offsetof(NcVerifyAdmission, draft_cap_for_allocated_rows),
              "draft_cap_for_allocated_rows must follow greedy_target_compare");
static_assert(sizeof(NcVerifyAdmission) - offsetof(NcVerifyAdmission, draft_cap_for_allocated_rows) == sizeof(int),
              "draft_cap_for_allocated_rows must be the last member: nothing may be appended after it");

static_assert(offsetof(NcVerifyAdmission, capture_enabled) == 0, "capture_enabled must stay first, at offset 0");
static_assert(offsetof(NcVerifyAdmission, n_gpus) == 4, "n_gpus must stay at offset 4");
static_assert(offsetof(NcVerifyAdmission, peer_device) == 8,
              "peer_device must stay at offset 8; swapped with num_blocks it would silently name the wrong device");
static_assert(offsetof(NcVerifyAdmission, num_blocks) == 12, "num_blocks must stay at offset 12");
static_assert(offsetof(NcVerifyAdmission, hidden) == 16, "hidden must stay at offset 16");
static_assert(offsetof(NcVerifyAdmission, requested_drafts) == 20, "requested_drafts must stay at offset 20");
static_assert(offsetof(NcVerifyAdmission, max_chunk) == 24, "max_chunk must stay at offset 24");
static_assert(offsetof(NcVerifyAdmission, max_ctx) == 28, "max_ctx must stay at offset 28");
static_assert(offsetof(NcVerifyAdmission, window_pos) == 32, "window_pos must stay at offset 32");
static_assert(offsetof(NcVerifyAdmission, active_pos) == 40, "active_pos must stay at offset 40");
static_assert(offsetof(NcVerifyAdmission, gdp_layer_slots) == 48, "gdp_layer_slots must stay at offset 48");
static_assert(offsetof(NcVerifyAdmission, gdp_layers_needed) == 56,
              "gdp_layers_needed must stay at offset 56; it is a mask, so a swap with a count is not a type error");
static_assert(offsetof(NcVerifyAdmission, gdp_history_valid) == 64,
              "gdp_history_valid must stay at offset 64; swapped with gdp_layers_needed it would admit on the wrong mask");
// The tail after the pointer, pinned relative to it so the checks hold on a 32-bit pointer build too.
// The four draft-source and target-selection flags are byte-packed bools (alignof(bool) == 1), so no padding can
// separate them; a target that padded them would fail here loudly instead of shifting the cap.
static_assert(offsetof(NcVerifyAdmission, mtp_active) == offsetof(NcVerifyAdmission, gdp_history) + sizeof(void*),
              "mtp_active must directly follow gdp_history");
static_assert(offsetof(NcVerifyAdmission, lookup_active) == offsetof(NcVerifyAdmission, mtp_active) + 1,
              "lookup_active must directly follow mtp_active");
static_assert(offsetof(NcVerifyAdmission, suffix_drafter_active) == offsetof(NcVerifyAdmission, lookup_active) + 1,
              "suffix_drafter_active must directly follow lookup_active");
static_assert(offsetof(NcVerifyAdmission, greedy_target_compare) ==
                  offsetof(NcVerifyAdmission, suffix_drafter_active) + 1,
              "greedy_target_compare must directly follow suffix_drafter_active");
static_assert(offsetof(NcVerifyAdmission, draft_cap_for_allocated_rows) ==
                  offsetof(NcVerifyAdmission, mtp_active) + 4,
              "draft_cap_for_allocated_rows must directly follow the four bools");

// Admitted window. Only nc_verify_admit writes it successfully; the caller reads
// drafts/vlen to stage the forward and poisoned to know it must reset. committed
// is this object's advisory record that it already summarized a forward: a
// committed object refuses a second commit and a re-admission. It is not proof
// that the forward ran once: a fabricated or rebuilt record, a reset, or a copy
// taken before the commit is not detected. The engine owns the real sequencing.
// Continue with a fresh window at commit_pos, or reset only after rebuilding rings,
// GDP state and taps.
struct NcVerifyWindow {
    int64_t base_pos = 0;
    int drafts = 0;
    int vlen = 0;
    int max_chunk = 0;
    int max_ctx = 0;
    uint64_t gdp_layers = 0;
    // Needed dense layers whose four history buffers were all supplied and distinct.
    // Admission only succeeds when that is every needed layer, so this is the layer
    // count of the admitted pass - not the slot count and not the table size.
    // This window is an aggregate as well: the field is placed after gdp_layers and
    // before the state flags, and its offset is pinned by the test, so fill the window
    // by member name or keep a positional initializer inside the fields you set.
    int gdp_history_layers = 0;
    bool committed = false;
    bool poisoned = false;
};

// One committed pass. committed_rows = accepted + 1 is the base row plus the
// accepted draft rows, and also the GDP commit row count. tap_row_count is that
// same committed tap prefix, i.e. captured rows [0, committed_rows) at positions
// [tap_pos_first, tap_pos_first + tap_row_count). tap_pos_first is always the
// re-verified base position, never the position of a predicted next token.
struct NcVerifyCommit {
    int drafts = 0;
    int vlen = 0;
    int accepted = 0;
    int committed_rows = 0;
    int tap_row_count = 0;
    int64_t tap_pos_first = 0;
    int64_t commit_pos = 0;
};

namespace nc_verify_detail {

inline constexpr int64_t nc_verify_pos_max = std::numeric_limits<int64_t>::max();

// [base, base + rows) must stay inside [0, limit) without wrapping.
inline bool pos_range_ok(int64_t base, int64_t rows, int64_t limit) {
    if (base < 0 || rows < 0 || limit < 0) return false;
    if (base > nc_verify_pos_max - rows) return false;
    return base + rows <= limit;
}

inline bool fail(std::string& err, std::string msg) {
    err = std::move(msg);
    return false;
}

// The forward already advanced layer state, so the window can no longer be
// summarized. Only a caller reset recovers.
inline bool poison(NcVerifyWindow& w, std::string& err, std::string msg) {
    w.poisoned = true;
    err = std::move(msg);
    return false;
}

inline int first_missing_layer(uint64_t mask) {
    for (int slot = 0; slot < 64; ++slot) {
        if ((mask >> slot) & 1ull) return slot;
    }
    return -1;
}

}  // namespace nc_verify_detail

// Clears the planning record, including the advisory committed/poisoned flags. The
// caller owns rings, GDP state and taps and must reset/rebuild them too: this
// restores no engine state and validates none, so call it only after the rebuild.
inline void nc_verify_reset(NcVerifyWindow& w) { w = NcVerifyWindow{}; }

// Bytes spanned by a committed tap prefix in the capture ring. Rows are contiguous
// in the [row][tap_count][hidden] layout, so a prefix is one range.
inline uint64_t nc_verify_tap_prefix_bytes(int tap_row_count) {
    if (tap_row_count < 0) return 0;
    return static_cast<uint64_t>(tap_row_count) * nc_dflash2_tap_row_bytes();
}

// allow_multi_gpu is the opt-in --dflash2-multi-gpu fact, threaded as a parameter rather than as an
// admission field so the pinned offsets of NcVerifyAdmission stay exactly where its static_asserts
// put them. Default false, so every existing caller keeps the single-GPU answer.
inline bool nc_verify_admit(const NcVerifyAdmission& in, NcVerifyWindow& out, std::string& err,
                            bool allow_multi_gpu = false) {
    using namespace nc_verify_detail;

    err.clear();
    // State guards first: they are facts about this window, not about the request.
    if (out.poisoned) return fail(err, "verify admission: window is poisoned; reset it first");
    // Refuse this object once it has a commit record: admission clears the record,
    // so readmitting this object would let its rows be committed twice. This is a
    // per-object check only; a fabricated or rebuilt record, or a copy taken before
    // the commit, is not detected. Continue with a fresh window at commit_pos, or
    // reset after rebuilding rings/GDP/taps.
    if (out.committed) {
        return fail(err, "verify admission: window was already committed; admit the next window at "
                          "the returned commit_pos, or reset after rebuilding rings, GDP state and taps");
    }

    // Draft sources and target selection come next, before the request is examined
    // for placement, geometry or history. A window with another generator active, or
    // with a target selection whose acceptance this header cannot count, is not a
    // window this planner can describe at all.
    if (in.mtp_active) {
        return fail(err, "verify admission: the MTP head is active; this window plans one "
                          "caller-supplied draft list and no MTP drafts");
    }
    if (in.lookup_active) {
        return fail(err, "verify admission: the lookup drafter is active; this window plans one "
                          "caller-supplied draft list and no lookup drafts");
    }
    if (in.suffix_drafter_active) {
        return fail(err, "verify admission: the suffix drafter is active; this window plans one "
                          "caller-supplied draft list and no suffix drafts");
    }
    if (!in.greedy_target_compare) {
        return fail(err, "verify admission: the target selection is not the exact greedy compare; a "
                          "sampled acceptance decides by drawing rather than by comparing rows, so this "
                          "planner cannot describe it");
    }

    // The shared load gate passes when capture is off (nothing to check), so the
    // capture requirement is stated here; the gate then owns placement and geometry.
    if (!in.capture_enabled) {
        return fail(err, "verify admission: DFlash2 tap capture is not enabled, so the window has no readout");
    }
    if (!nc_dflash2_tap_load_opts_ok(true, in.n_gpus, in.peer_device, in.num_blocks, in.hidden, err,
                                     allow_multi_gpu)) {
        return false;
    }
    if (in.max_ctx < 1) return fail(err, "verify admission: max_ctx must be >= 1");
    // The shared helper now saturates max_chunk < 1 to zero drafts, so there is no
    // overflow left to avoid here. The explicit check stays so a nonsense chunk
    // fails as a chunk error instead of looking like a draft-limit failure.
    if (in.max_chunk < 1) {
        return fail(err, "verify admission: max_chunk must be >= 1 (got " +
                             std::to_string(in.max_chunk) + ")");
    }
    if (in.requested_drafts < 1) {
        return fail(err, "verify admission: needs at least one draft (got " +
                             std::to_string(in.requested_drafts) +
                             "); plain decode and other draft sources are not substituted here");
    }

    // The caller's live cap, clamped before it is used: zero and negative fail
    // closed (they would mean "verify no drafts" for a caller that asked for
    // some), and anything above the TensorFold ceiling is clamped DOWN to it. The
    // cap can only narrow the limit below, never raise it past the row ceiling or
    // the one-chunk bound.
    if (in.draft_cap_for_allocated_rows < 1) {
        return fail(err, "verify admission: the draft cap must be at least 1 (got " +
                             std::to_string(in.draft_cap_for_allocated_rows) +
                             "); a cap of zero or less cannot admit a window");
    }
    const int effective_cap =
        std::min(in.draft_cap_for_allocated_rows, nc_max_verify_drafts_tensorfold);

    // nc_max_verify_drafts() folds the one-chunk bound (max_chunk - 1), the live
    // draft limit and the 16-row ceiling, so this bound is the whole draft-side
    // rule and is not restated piecewise here. The helper itself saturates
    // max_chunk < 1 to zero drafts, so its one-chunk term cannot wrap.
    const int limit = nc_max_verify_drafts(in.requested_drafts, in.max_chunk, effective_cap);
    if (in.requested_drafts > limit) {
        return fail(err, "verify admission: drafts=" + std::to_string(in.requested_drafts) +
                             " exceed the one-chunk limit " + std::to_string(limit) +
                             " (max_chunk=" + std::to_string(in.max_chunk) + ", live cap=" +
                             std::to_string(effective_cap) + ")");
    }

    // That bound implies 1 <= Vlen <= max_chunk, so the shared capture chunk gate
    // cannot fire here while nc_max_verify_drafts keeps its max_chunk - 1 term. It
    // stays a checked invariant rather than an assumption: if the shared bound ever
    // drifts, admission still refuses a multi-chunk window instead of forwarding
    // one that would restart the GDP history at slot 0.
    const int64_t vlen = static_cast<int64_t>(in.requested_drafts) + 1;
    if (!nc_dflash2_tap_forward_request_ok(true, static_cast<int>(vlen), in.max_chunk, err)) return false;

    if (in.window_pos != in.active_pos) {
        return fail(err, "verify admission: window base " + std::to_string(in.window_pos) +
                             " does not match the live position " + std::to_string(in.active_pos));
    }
    if (!pos_range_ok(in.window_pos, vlen, in.max_ctx)) {
        return fail(err, "verify admission: window [" + std::to_string(in.window_pos) + ", +" +
                             std::to_string(vlen) + ") leaves the context of " +
                             std::to_string(in.max_ctx) + " tokens");
    }

    if (in.gdp_layer_slots < 1 || in.gdp_layer_slots > 64) {
        return fail(err, "verify admission: gdp_layer_slots must be in 1..64 (got " +
                             std::to_string(in.gdp_layer_slots) + ")");
    }
    const uint64_t in_range =
        in.gdp_layer_slots == 64 ? ~0ull : ((1ull << in.gdp_layer_slots) - 1ull);
    if (in.gdp_layers_needed == 0) {
        return fail(err, "verify admission: no GDP layer is declared for the pass");
    }
    if ((in.gdp_layers_needed | in.gdp_history_valid) & ~in_range) {
        return fail(err, "verify admission: a GDP layer bit lies outside the declared " +
                             std::to_string(in.gdp_layer_slots) + " layer slots");
    }
    // Buffer facts first, then the validity assertion, so the caller hears about a
    // layer it never named a buffer for before it hears about a missing declaration.
    if (in.gdp_history == nullptr) {
        return fail(err, "verify admission: no GDP history buffer table is supplied for the declared "
                          "layers; a needed layer needs its q_conv_hist, k_conv_hist, v_conv_hist and ssm_hist buffers");
    }
    // Only the needed entries are read, so a table of exactly gdp_layer_slots entries
    // is enough and a mask bit past the slots cannot reach a buffer.
    int needed_layers = 0;
    for (int slot = 0; slot < in.gdp_layer_slots; ++slot) {
        if (((in.gdp_layers_needed >> slot) & 1ull) == 0) continue;
        ++needed_layers;
        const int field = nc_verify_gdp_history_first_missing(in.gdp_history[slot]);
        if (field >= 0) {
            return fail(err, "verify admission: GDP layer slot " + std::to_string(slot) + " has no " +
                                 nc_verify_gdp_history_field_name(field) + " history buffer");
        }
    }
    // Addresses only, and equality only: no relational order over addresses from
    // different allocations is used, so nothing here depends on an unspecified
    // pointer order. Two needed layers sharing a buffer, or one layer naming the same
    // address twice, would make the forward write one row through two names and the
    // rollback read one layer's row into another layer's live state.
    //
    // The premise is per-layer and per-pass, and it is read from the code, not checked
    // here: each loading branch of NcEngine::load calls dev_alloc once per GDP layer
    // slot for each of the four history buffers (inside that branch's drafting gate),
    // so in this tree the four allocations of a layer are distinct from every other
    // layer's. That is a property of that loading path observed on 2026-12-24, not an
    // invariant this header can see, and it says nothing about what a future load path
    // does. A caller that shares or aliases a history buffer - by pooling, by
    // passing one layer's buffers for two, or by a future load path that reuses an
    // allocation - trips this check, which is what makes it worth running even though
    // it proves only that the addresses differ, and nothing about size, ownership,
    // lifetime or contents.
    for (int slot = 0; slot < in.gdp_layer_slots; ++slot) {
        if (((in.gdp_layers_needed >> slot) & 1ull) == 0) continue;
        for (int field = 0; field < nc_verify_gdp_history_fields; ++field) {
            const void* here = nc_verify_gdp_history_field(in.gdp_history[slot], field);
            for (int other_slot = slot; other_slot < in.gdp_layer_slots; ++other_slot) {
                if (((in.gdp_layers_needed >> other_slot) & 1ull) == 0) continue;
                for (int other = (other_slot == slot ? field + 1 : 0);
                     other < nc_verify_gdp_history_fields; ++other) {
                    if (here != nc_verify_gdp_history_field(in.gdp_history[other_slot], other)) continue;
                    return fail(err, "verify admission: GDP layer slot " + std::to_string(slot) + " " +
                                         nc_verify_gdp_history_field_name(field) + " and layer slot " +
                                         std::to_string(other_slot) + " " +
                                         nc_verify_gdp_history_field_name(other) +
                                         " are the same buffer; each needed layer needs its own four "
                                         "history buffers");
                }
            }
        }
    }

    const int missing = first_missing_layer(in.gdp_layers_needed & ~in.gdp_history_valid);
    if (missing >= 0) {
        return fail(err, "verify admission: no valid GDP conv/ssm history for layer slot " +
                             std::to_string(missing));
    }

    out.base_pos = in.window_pos;
    out.drafts = in.requested_drafts;
    out.vlen = static_cast<int>(vlen);
    out.max_chunk = in.max_chunk;
    out.max_ctx = in.max_ctx;
    out.gdp_layers = in.gdp_layers_needed;
    out.gdp_history_layers = needed_layers;
    out.committed = false;
    out.poisoned = false;
    return true;
}

// Translates the caller's exact compare result into the commit. accepted is not
// re-derived here; an out-of-range value is an invariant failure, not a retry.
inline bool nc_verify_commit(NcVerifyWindow& w, int accepted, bool stream_ok, NcVerifyCommit& out,
                             std::string& err) {
    using namespace nc_verify_detail;

    err.clear();
    if (w.poisoned) return fail(err, "verify commit: window is poisoned; reset it first");
    if (w.committed) return fail(err, "verify commit: window was already committed; admit the next one");
    if (w.drafts < 1 || w.vlen < 2) {
        return fail(err, "verify commit: window was never admitted");
    }
    if (!stream_ok) return poison(w, err, "verify commit: target stream failed");

    if (accepted < 0 || accepted > w.drafts) {
        return poison(w, err, "verify commit: accepted " + std::to_string(accepted) +
                                  " is outside the admitted window of " + std::to_string(w.drafts) +
                                  " drafts");
    }

    const int64_t rows = static_cast<int64_t>(accepted) + 1;
    if (rows > static_cast<int64_t>(w.vlen) || !pos_range_ok(w.base_pos, rows, w.max_ctx)) {
        return poison(w, err, "verify commit: " + std::to_string(rows) +
                                  " committed rows do not fit the admitted window or its context");
    }

    out.drafts = w.drafts;
    out.vlen = w.vlen;
    out.accepted = accepted;
    out.committed_rows = static_cast<int>(rows);
    out.tap_row_count = static_cast<int>(rows);
    out.tap_pos_first = w.base_pos;
    out.commit_pos = w.base_pos + rows;
    w.committed = true;
    return true;
}

}  // namespace strata::nemochonk
