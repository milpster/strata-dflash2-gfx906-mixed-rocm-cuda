// engine/include/strata/nemochonk/nc_verify_rollback_sig.hpp
//
// Host-only (CUDA-free) identity signature for one GDP block's MTP verify rollback
// buffer set: the four live conv/ssm buffers that receive the restore and the four
// history buffers it copies from. Stdlib only; no CUDA, cuBLAS or tensor-backend
// include, so it builds and runs on a CPU-only box.
//
// UNWIRED, PLANNING ONLY. Nothing in this tree includes this header yet and no engine
// path calls it. NcEngine::step_mtp_impl still builds GpuCtx::rb_desc_sig with its own
// inline pointer loop. This header is the host-side shape a later wiring would use in
// its place; the device half of that change is not made.
//
// Why the signature is more than the eight pointers. The inline loop hashes only the
// pointers, so two loads that keep the same eight addresses but change the row capacity
// (the 6-row allocations today, the planned 16-row TensorFold block) fold to the same
// value and the descriptors built for the narrow buffers are reused against the wide
// ones. The descriptors, not the buffers, carry the row count: each is one row copy of
// a fixed byte size, so a block sized for 6 rows stays 6 rows wide while the buffers
// hold 16. Folding rows, the four per-row byte sizes and the derived largest copy into
// the hash makes any capacity or geometry change invalidate the signature, which is the
// only thing that forces a rebuild.
//
// Relationship to nc_verify_commit_plan.hpp: the rollback reads slot `accepted` out of
// re-verified rows, so the slot must exist. That planner admits accepted in [0, drafts]
// and commits drafts + 1 rows, so the rollback's buffers must hold rows >= drafts + 1,
// i.e. accepted in [0, rows - 1]. nc_rollback_signature_bounds_ok states exactly that
// bound and nothing wider: it never lets a caller read slot `rows` or a slot of a block
// with no rows at all.
//
// The hash is an identity check inside one load, not a reproducible checksum of data:
// pointer addresses differ between runs, so two runs of the same model hash differently.
// That is intended. What it must do is change whenever anything the descriptors were
// built from changes, and it folds every field byte-wise in a fixed order, so it does.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::nemochonk {

// One GDP block: four (live, history) pairs, in the engine's field order q, k, v, ssm
// (struct GdpState in nc_engine.cu).
inline constexpr int nc_rollback_signature_pairs = 4;
inline constexpr int nc_rollback_signature_pointers = 2 * nc_rollback_signature_pairs;

// Everything one GDP block's rollback descriptors are built from. An aggregate filled by
// member name: brace-initializing positionally would reinterpret any reorder.
//
// The live pointers are restore destinations (q_conv, k_conv, v_conv, ssm) and the
// history pointers are copy sources (q_conv_hist, k_conv_hist, v_conv_hist, ssm_hist).
// Both sides of every pair are hashed, because either moving means the descriptor names
// storage this load does not own.
struct NcRollbackSignatureInputs {
    const void* q_conv = nullptr;
    const void* q_conv_hist = nullptr;
    const void* k_conv = nullptr;
    const void* k_conv_hist = nullptr;
    const void* v_conv = nullptr;
    const void* v_conv_hist = nullptr;
    const void* ssm = nullptr;
    const void* ssm_hist = nullptr;

    // Rows every buffer above was allocated for. The rollback sources row `accepted`
    // from the history side, so this is the capacity that bounds the accepted index -
    // not the engine's live limit and not a request. 0 means "no rows", which no
    // rollback slot fits.
    uint32_t rows = 0;

    // Bytes one row copy moves for each pair, as the engine's descriptor build computes
    // them (q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4). Folded per field, so a changed
    // tensor geometry invalidates the signature even when the rows and pointers match.
    uint64_t q_row_bytes = 0;
    uint64_t k_row_bytes = 0;
    uint64_t v_row_bytes = 0;
    uint64_t ssm_row_bytes = 0;
};

static_assert(nc_rollback_signature_pairs == 4, "a GDP block pairs four live buffers with four history buffers");
static_assert(nc_rollback_signature_pointers == 8,
              "the engine hashes eight pointers per GDP block: q, k, v, ssm live and history");

namespace nc_rollback_sig_detail {

// FNV-1a, 64-bit, published offset basis and prime.
inline constexpr uint64_t fnv_offset_basis = 14695981039346656037ull;
inline constexpr uint64_t fnv_prime = 1099511628211ull;

// Domain tag folded first ("NCRBSIG1" read as a big-endian u64), so this hash is a
// different function from the engine's inline pointer loop even before the first field.
inline constexpr uint64_t domain_tag = 0x4e43524253494731ull;

// Eight bytes, least significant first, whatever the host byte order is: the value is
// the same on every target this engine builds for.
inline uint64_t fold_u64(uint64_t h, uint64_t value) {
    for (int byte = 0; byte < 8; ++byte) {
        h ^= (value >> (8 * byte)) & 0xffull;
        h *= fnv_prime;
    }
    return h;
}

inline uint64_t fold_pointer(uint64_t h, const void* p) {
    return fold_u64(h, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)));
}

}  // namespace nc_rollback_sig_detail

inline constexpr uint64_t nc_rollback_signature_fnv_offset_basis = nc_rollback_sig_detail::fnv_offset_basis;
inline constexpr uint64_t nc_rollback_signature_fnv_prime = nc_rollback_sig_detail::fnv_prime;

// Largest single row copy this block moves, the engine's GpuCtx::rb_max_bytes.
inline uint64_t nc_rollback_max_row_bytes(const NcRollbackSignatureInputs& in) {
    return std::max({in.q_row_bytes, in.k_row_bytes, in.v_row_bytes, in.ssm_row_bytes});
}

// Deterministic 64-bit signature over all thirteen fields, after the domain tag. Field
// order is fixed and pinned by a known-answer vector in the test: pointers q, q_hist, k,
// k_hist, v, v_hist, ssm, ssm_hist, then rows, then the four row byte sizes.
inline uint64_t nc_rollback_signature_hash(const NcRollbackSignatureInputs& in) {
    using namespace nc_rollback_sig_detail;
    uint64_t h = fnv_offset_basis;
    h = fold_u64(h, domain_tag);
    h = fold_pointer(h, in.q_conv);
    h = fold_pointer(h, in.q_conv_hist);
    h = fold_pointer(h, in.k_conv);
    h = fold_pointer(h, in.k_conv_hist);
    h = fold_pointer(h, in.v_conv);
    h = fold_pointer(h, in.v_conv_hist);
    h = fold_pointer(h, in.ssm);
    h = fold_pointer(h, in.ssm_hist);
    h = fold_u64(h, static_cast<uint64_t>(in.rows));
    h = fold_u64(h, in.q_row_bytes);
    h = fold_u64(h, in.k_row_bytes);
    h = fold_u64(h, in.v_row_bytes);
    h = fold_u64(h, in.ssm_row_bytes);
    return h;
}

inline bool nc_rollback_signature_equal(uint64_t a, uint64_t b) { return a == b; }

// True when `stored` was produced from this exact block description. 0 is the engine's
// "no descriptors built yet" value and never matches; a stale or foreign signature never
// matches either, so the caller rebuilds instead of copying through old pointers.
inline bool nc_rollback_signature_matches(uint64_t stored, const NcRollbackSignatureInputs& in) {
    return stored != 0 && stored == nc_rollback_signature_hash(in);
}

// Why a rollback slot request is refused. ok is the only admitting value.
enum class NcRollbackSignatureReject {
    ok = 0,
    rows_zero,             // rows == 0: no row exists to restore from
    accepted_out_of_range, // accepted < 0 or accepted >= rows (accepted + 1 committed rows do not fit)
    live_missing,          // a restore destination is null
    history_missing,       // a copy source is null
};

inline const char* nc_rollback_signature_reject_name(NcRollbackSignatureReject r) {
    switch (r) {
        case NcRollbackSignatureReject::ok: return "ok";
        case NcRollbackSignatureReject::rows_zero: return "rows_zero";
        case NcRollbackSignatureReject::accepted_out_of_range: return "accepted_out_of_range";
        case NcRollbackSignatureReject::live_missing: return "live_missing";
        case NcRollbackSignatureReject::history_missing: return "history_missing";
    }
    return "unknown";
}

// Fail closed. Checked in this order: rows, then the accepted index, then the buffers.
// accepted is the planner's accepted count, so the admitting range is [0, rows - 1] -
// one slot per committed row, exactly the rows a pass of accepted + 1 rows wrote.
inline NcRollbackSignatureReject nc_rollback_signature_check(const NcRollbackSignatureInputs& in, int accepted) {
    if (in.rows == 0) return NcRollbackSignatureReject::rows_zero;
    if (accepted < 0 || static_cast<uint64_t>(accepted) >= static_cast<uint64_t>(in.rows)) {
        return NcRollbackSignatureReject::accepted_out_of_range;
    }
    if (in.q_conv == nullptr || in.k_conv == nullptr || in.v_conv == nullptr || in.ssm == nullptr) {
        return NcRollbackSignatureReject::live_missing;
    }
    if (in.q_conv_hist == nullptr || in.k_conv_hist == nullptr || in.v_conv_hist == nullptr ||
        in.ssm_hist == nullptr) {
        return NcRollbackSignatureReject::history_missing;
    }
    return NcRollbackSignatureReject::ok;
}

inline bool nc_rollback_signature_bounds_ok(const NcRollbackSignatureInputs& in, int accepted) {
    return nc_rollback_signature_check(in, accepted) == NcRollbackSignatureReject::ok;
}

// Drafts a block of this capacity can roll back: rows - 1, the drafts the commit planner
// can report for the same buffers. 0 rows can carry no drafts. A capacity above INT_MAX
// reports INT_MAX rather than narrowing out of range: the value still exceeds any draft
// count a window can carry, so clamping down never admits a wider pass.
inline int nc_rollback_signature_draft_capacity(const NcRollbackSignatureInputs& in) {
    if (in.rows == 0) return 0;
    const uint32_t drafts = in.rows - 1u;
    constexpr uint32_t int_max = static_cast<uint32_t>(std::numeric_limits<int>::max());
    return static_cast<int>(drafts > int_max ? int_max : drafts);
}

// What the built descriptors were made from, apart from the pointers: the row capacity
// they were sized for and the largest single row copy they move. A caller can store and
// compare this without rehashing, and a change in either value means the descriptors no
// longer describe the buffers.
struct NcRollbackDescriptorSignature {
    uint32_t rows = 0;
    uint64_t max_row_bytes = 0;
};

inline NcRollbackDescriptorSignature nc_rollback_descriptor_signature(const NcRollbackSignatureInputs& in) {
    return NcRollbackDescriptorSignature{in.rows, nc_rollback_max_row_bytes(in)};
}

inline bool nc_rollback_descriptor_signature_equal(const NcRollbackDescriptorSignature& a,
                                                  const NcRollbackDescriptorSignature& b) {
    return a.rows == b.rows && a.max_row_bytes == b.max_row_bytes;
}

}  // namespace strata::nemochonk
