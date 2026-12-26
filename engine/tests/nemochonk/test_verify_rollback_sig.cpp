// engine/tests/nemochonk/test_verify_rollback_sig.cpp
//
// Host (CUDA-free) coverage for engine/include/strata/nemochonk/nc_verify_rollback_sig.hpp:
// the pure-host identity signature and bounds check for one GDP block's MTP verify
// rollback buffers. No GPU, no device, no allocation, no engine wiring.
//
// Covered:
//   1. pinned constants: four (live, history) pairs, eight pointers, FNV-1a 64 basis/prime;
//   2. eight-pointer sensitivity: changing any ONE of the eight pointers changes the hash;
//   3. capacity sensitivity: the same eight pointers at 6 rows and at 16 rows hash
//      differently, so a row-count-only change invalidates a stored signature;
//   4. per-row byte sensitivity: each of the four row sizes and the derived largest copy;
//   5. a known-answer vector and agreement with an independent byte-stream reference,
//      including that the fold order is fixed;
//   6. the accepted bounds matrix: accepted 0..rows-1 admits, accepted == rows and above
//      refuses, rows == 0 refuses, and the refusal order is rows -> index -> buffers;
//   7. null live and null history buffers are refused, field by field;
//   8. the 16-row sweep (accepted 0..15) against the 6-row path (accepted 6..15 refused),
//      including the draft capacity the commit planner's accepted = drafts would need;
//   9. stored-signature matching: 0 never matches, a stale or foreign signature never
//      matches, an unchanged block does;
//  10. the descriptor signature (rows + largest row copy) and its equality;
//  11. aggregate layout: field offsets, member count and trivial copyability.
//
// Direct build and run:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -I engine/include
//       engine/tests/nemochonk/test_verify_rollback_sig.cpp -o <build>/test_verify_rollback_sig
// =============================================================================

#include "strata/nemochonk/nc_verify_rollback_sig.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

using namespace strata::nemochonk;

namespace {

int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

void stage(const char* name) { std::printf("stage: %s\n", name); }

// Aggregate-arity probe, C++17-clean: AnyInit converts to anything, so "T{AnyInit x N}" is
// valid for every N up to the member count and invalid one past it. A field inserted or
// removed anywhere changes that count, which no offset comparison would report.
struct AnyInit {
    template <class T>
    operator T() const;
};

template <class T, class Tuple, class = void>
struct brace_init_ok : std::false_type {};

template <class T, class... A>
struct brace_init_ok<T, std::tuple<A...>, std::void_t<decltype(T{std::declval<A>()...})>>
    : std::true_type {};

template <class T, class Seq>
struct brace_init_with;

template <class T, std::size_t... I>
struct brace_init_with<T, std::index_sequence<I...>>
    : brace_init_ok<T, std::tuple<std::conditional_t<true, AnyInit, std::integral_constant<std::size_t, I>>...>> {};

template <class T, std::size_t N>
constexpr bool brace_init_ok_for_n = brace_init_with<T, std::make_index_sequence<N>>::value;

// Independently written reference: the same documented field order, folded one byte at a
// time from an explicit list, so a change in the header's fold order shows up here.
uint64_t reference_hash(uint64_t tag, const void* const* pointers, std::size_t n_pointers, const uint64_t* tail,
                        std::size_t n_tail) {
    const uint64_t basis = 14695981039346656037ull;
    const uint64_t prime = 1099511628211ull;
    uint64_t h = basis;
    auto fold = [&](uint64_t v) {
        for (int byte = 0; byte < 8; ++byte) {
            h ^= (v >> (8 * byte)) & 0xffull;
            h *= prime;
        }
    };
    fold(tag);
    for (std::size_t i = 0; i < n_pointers; ++i) fold(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pointers[i])));
    for (std::size_t i = 0; i < n_tail; ++i) fold(tail[i]);
    return h;
}

uint64_t reference_hash(const NcRollbackSignatureInputs& in) {
    const void* pointers[8] = {in.q_conv, in.q_conv_hist, in.k_conv, in.k_conv_hist,
                               in.v_conv, in.v_conv_hist, in.ssm,    in.ssm_hist};
    const uint64_t tail[5] = {static_cast<uint64_t>(in.rows), in.q_row_bytes, in.k_row_bytes, in.v_row_bytes,
                              in.ssm_row_bytes};
    return reference_hash(0x4e43524253494731ull, pointers, 8, tail, 5);
}

// One distinct stand-in address per named buffer. Nothing dereferences these: the header
// only folds addresses, so the test needs values that are non-null and different.
constexpr uintptr_t kBaseAddress = 0x100000ull;
constexpr uintptr_t kStride = 0x40000ull;

const void* stand_in(int slot) { return reinterpret_cast<const void*>(kBaseAddress + kStride * static_cast<uintptr_t>(slot)); }

enum Field : int {
    f_q_conv = 0, f_q_hist, f_k_conv, f_k_hist, f_v_conv, f_v_hist, f_ssm, f_ssm_hist, f_count
};

const char* field_name(int field) {
    switch (field) {
        case f_q_conv: return "q_conv";
        case f_q_hist: return "q_conv_hist";
        case f_k_conv: return "k_conv";
        case f_k_hist: return "k_conv_hist";
        case f_v_conv: return "v_conv";
        case f_v_hist: return "v_conv_hist";
        case f_ssm: return "ssm";
        case f_ssm_hist: return "ssm_hist";
        default: return "unknown";
    }
}

const void* field_of(const NcRollbackSignatureInputs& in, int field) {
    switch (field) {
        case f_q_conv: return in.q_conv;
        case f_q_hist: return in.q_conv_hist;
        case f_k_conv: return in.k_conv;
        case f_k_hist: return in.k_conv_hist;
        case f_v_conv: return in.v_conv;
        case f_v_hist: return in.v_conv_hist;
        case f_ssm: return in.ssm;
        case f_ssm_hist: return in.ssm_hist;
        default: return nullptr;
    }
}

void set_field(NcRollbackSignatureInputs& in, int field, const void* p) {
    switch (field) {
        case f_q_conv: in.q_conv = p; break;
        case f_q_hist: in.q_conv_hist = p; break;
        case f_k_conv: in.k_conv = p; break;
        case f_k_hist: in.k_conv_hist = p; break;
        case f_v_conv: in.v_conv = p; break;
        case f_v_hist: in.v_conv_hist = p; break;
        case f_ssm: in.ssm = p; break;
        case f_ssm_hist: in.ssm_hist = p; break;
        default: break;
    }
}

// The engine's shape for one GDP block: eight distinct buffers, the four live ones
// at even slots and their histories at the following odd slot.
NcRollbackSignatureInputs make_block(uint32_t rows, uint64_t q_bytes, uint64_t k_bytes, uint64_t v_bytes,
                                     uint64_t ssm_bytes) {
    NcRollbackSignatureInputs in;
    in.q_conv = stand_in(0);
    in.q_conv_hist = stand_in(1);
    in.k_conv = stand_in(2);
    in.k_conv_hist = stand_in(3);
    in.v_conv = stand_in(4);
    in.v_conv_hist = stand_in(5);
    in.ssm = stand_in(6);
    in.ssm_hist = stand_in(7);
    in.rows = rows;
    in.q_row_bytes = q_bytes;
    in.k_row_bytes = k_bytes;
    in.v_row_bytes = v_bytes;
    in.ssm_row_bytes = ssm_bytes;
    return in;
}

constexpr uint64_t kQRowBytes = 4096;
constexpr uint64_t kKRowBytes = 2048;
constexpr uint64_t kVRowBytes = 2048;
constexpr uint64_t kSsmRowBytes = 786432;

NcRollbackSignatureInputs legacy_block() { return make_block(6, kQRowBytes, kKRowBytes, kVRowBytes, kSsmRowBytes); }
NcRollbackSignatureInputs tensorfold_block() { return make_block(16, kQRowBytes, kKRowBytes, kVRowBytes, kSsmRowBytes); }

// Pinned signatures. They pin the fold order, the domain tag, the byte order and the field
// set: any change to the construction breaks this stage instead of silently invalidating
// every engine-built block on upgrade. Addresses are the fixed stand-ins above, so these
// values are reproducible without a GPU and without a run of the engine.
constexpr uint64_t kKnownAnswerEmpty = 0x2488cc0d2af0e338ull;
constexpr uint64_t kKnownAnswerLegacy = 0x229404aad7e111a2ull;
constexpr uint64_t kKnownAnswerTensorfold = 0x65de64dc6955f994ull;
constexpr uint64_t kKnownAnswerFilled = 0x34acbe972d01627cull;

} // namespace

int main() {
    stage("constants");
    CHECK(nc_rollback_signature_pairs == 4);
    CHECK(nc_rollback_signature_pointers == 8);
    CHECK(nc_rollback_signature_fnv_offset_basis == 14695981039346656037ull);
    CHECK(nc_rollback_signature_fnv_prime == 1099511628211ull);
    // The header must never repeat the engine's inline 32-bit-truncated basis, which is
    // the value nc_engine.cu starts its pointer loop from.
    CHECK(nc_rollback_signature_fnv_offset_basis != 1469598103934665603ull);

    stage("layout");
    static_assert(std::is_trivially_copyable<NcRollbackSignatureInputs>::value,
                  "the inputs must stay a plain aggregate");
    static_assert(nc_rollback_signature_pointers == f_count, "eight named pointers, no more and no fewer");
    CHECK(offsetof(NcRollbackSignatureInputs, q_conv) == 0);
    CHECK(offsetof(NcRollbackSignatureInputs, rows) ==
          static_cast<std::size_t>(nc_rollback_signature_pointers) * sizeof(void*));
    CHECK(offsetof(NcRollbackSignatureInputs, q_row_bytes) > offsetof(NcRollbackSignatureInputs, rows));
    CHECK(offsetof(NcRollbackSignatureInputs, ssm_row_bytes) > offsetof(NcRollbackSignatureInputs, v_row_bytes));
    // 13 members: eight pointers, rows, four row byte sizes. A field added or removed
    // anywhere changes the largest initializer count a brace-init accepts.
    static_assert(brace_init_ok_for_n<NcRollbackSignatureInputs, 13>, "the inputs have 13 members");
    static_assert(!brace_init_ok_for_n<NcRollbackSignatureInputs, 14>, "the inputs have at most 13 members");

    stage("known answer and reference agreement");
    {
        NcRollbackSignatureInputs empty;
        const uint64_t empty_hash = nc_rollback_signature_hash(empty);
        CHECK(empty_hash == kKnownAnswerEmpty);
        CHECK(empty_hash == reference_hash(empty));
        CHECK(empty_hash != 0);

        const NcRollbackSignatureInputs legacy = legacy_block();
        const NcRollbackSignatureInputs wide = tensorfold_block();
        CHECK(nc_rollback_signature_hash(legacy) == kKnownAnswerLegacy);
        CHECK(nc_rollback_signature_hash(wide) == kKnownAnswerTensorfold);
        CHECK(nc_rollback_signature_hash(legacy) == reference_hash(legacy));
        CHECK(nc_rollback_signature_hash(wide) == reference_hash(wide));

        NcRollbackSignatureInputs filled;
        filled.q_conv = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x11111111ull));
        filled.q_conv_hist = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x22222222ull));
        filled.k_conv = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x33333333ull));
        filled.k_conv_hist = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x44444444ull));
        filled.v_conv = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x55555555ull));
        filled.v_conv_hist = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x66666666ull));
        filled.ssm = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x77777777ull));
        filled.ssm_hist = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x88888888ull));
        filled.rows = 16;
        filled.q_row_bytes = 1;
        filled.k_row_bytes = 2;
        filled.v_row_bytes = 3;
        filled.ssm_row_bytes = 4;
        CHECK(nc_rollback_signature_hash(filled) == kKnownAnswerFilled);
        CHECK(nc_rollback_signature_hash(filled) == reference_hash(filled));
        // Deterministic and side-effect free: the same input hashes the same twice.
        CHECK(nc_rollback_signature_hash(filled) == nc_rollback_signature_hash(filled));
    }

    stage("eight-pointer sensitivity");
    {
        const NcRollbackSignatureInputs base = legacy_block();
        const uint64_t base_hash = nc_rollback_signature_hash(base);
        for (int field = 0; field < f_count; ++field) {
            NcRollbackSignatureInputs moved = base;
            set_field(moved, field, stand_in(16 + field));
            if (nc_rollback_signature_hash(moved) == base_hash) {
                std::fprintf(stderr, "FAIL stage eight-pointer: %s change did not flip the hash\n", field_name(field));
                ++g_failures;
            }
            CHECK(nc_rollback_signature_hash(moved) == reference_hash(moved));
            // Restoring the address restores the signature: no hidden per-call state.
            CHECK(nc_rollback_signature_hash(base) == base_hash);
        }
        // Two blocks whose pointers differ only by a swap are different blocks.
        NcRollbackSignatureInputs swapped = base;
        swapped.q_conv = base.k_conv;
        swapped.k_conv = base.q_conv;
        CHECK(nc_rollback_signature_hash(swapped) != base_hash);
        // Nulls are addresses too: clearing one pointer is a change, not a no-op.
        for (int field = 0; field < f_count; ++field) {
            NcRollbackSignatureInputs nulled = base;
            set_field(nulled, field, nullptr);
            CHECK(nc_rollback_signature_hash(nulled) != base_hash);
        }
    }

    stage("capacity sensitivity");
    {
        const NcRollbackSignatureInputs legacy = legacy_block();
        const NcRollbackSignatureInputs wide = tensorfold_block();
        CHECK(nc_rollback_signature_hash(legacy) != nc_rollback_signature_hash(wide));
        // The pointers are identical in that pair, so the row count alone is what moved.
        for (int field = 0; field < f_count; ++field) CHECK(field_of(legacy, field) == field_of(wide, field));

        // Every row count in 0..17 is distinct for one fixed pointer set, so a capacity
        // change can never hash to a value another capacity produced.
        uint64_t seen[18];
        for (uint32_t rows = 0; rows < 18; ++rows) {
            seen[rows] = nc_rollback_signature_hash(make_block(rows, kQRowBytes, kKRowBytes, kVRowBytes, kSsmRowBytes));
            for (uint32_t earlier = 0; earlier < rows; ++earlier) CHECK(seen[rows] != seen[earlier]);
        }
        // The wide uint32 rows values do not collide with small ones either.
        const uint64_t big = nc_rollback_signature_hash(
            make_block(0xffffffffu, kQRowBytes, kKRowBytes, kVRowBytes, kSsmRowBytes));
        for (uint32_t rows = 0; rows < 18; ++rows) CHECK(big != seen[rows]);
    }

    stage("per-row byte sensitivity");
    {
        const NcRollbackSignatureInputs base = legacy_block();
        const uint64_t base_hash = nc_rollback_signature_hash(base);
        // One byte off in any of the four sizes is a different descriptor set.
        const uint64_t* sizes[4] = {&base.q_row_bytes, &base.k_row_bytes, &base.v_row_bytes, &base.ssm_row_bytes};
        const char* names[4] = {"q_row_bytes", "k_row_bytes", "v_row_bytes", "ssm_row_bytes"};
        for (int i = 0; i < 4; ++i) {
            NcRollbackSignatureInputs bumped = base;
            switch (i) {
                case 0: bumped.q_row_bytes += 1; break;
                case 1: bumped.k_row_bytes += 1; break;
                case 2: bumped.v_row_bytes += 1; break;
                default: bumped.ssm_row_bytes += 1; break;
            }
            if (nc_rollback_signature_hash(bumped) == base_hash) {
                std::fprintf(stderr, "FAIL stage row bytes: %s change did not flip the hash\n", names[i]);
                ++g_failures;
            }
            CHECK(*sizes[i] == (i == 3 ? kSsmRowBytes : (i == 0 ? kQRowBytes : kKRowBytes)));
        }
        // Equal byte sizes in different fields are still different inputs: the fold is
        // positional, so swapping two row sizes must not hash the same. k and v are equal
        // in the fixture above, so the swap is proved on distinct values instead.
        CHECK(kKRowBytes == kVRowBytes);
        NcRollbackSignatureInputs distinct = make_block(6, 4096, 2048, 1024, kSsmRowBytes);
        NcRollbackSignatureInputs crossed = distinct;
        crossed.k_row_bytes = distinct.v_row_bytes;
        crossed.v_row_bytes = distinct.k_row_bytes;
        CHECK(nc_rollback_signature_hash(crossed) != nc_rollback_signature_hash(distinct));
        // All-zero row sizes are distinct from the real geometry.
        CHECK(nc_rollback_signature_hash(make_block(6, 0, 0, 0, 0)) != base_hash);
    }

    stage("max row bytes and descriptor signature");
    {
        const NcRollbackSignatureInputs legacy = legacy_block();
        CHECK(nc_rollback_max_row_bytes(legacy) == kSsmRowBytes);
        CHECK(nc_rollback_max_row_bytes(make_block(6, 900, 800, 700, 600)) == 900);

        const NcRollbackDescriptorSignature d_legacy = nc_rollback_descriptor_signature(legacy);
        CHECK(d_legacy.rows == 6);
        CHECK(d_legacy.max_row_bytes == kSsmRowBytes);
        const NcRollbackDescriptorSignature d_wide = nc_rollback_descriptor_signature(tensorfold_block());
        CHECK(d_wide.rows == 16);
        CHECK(d_wide.max_row_bytes == kSsmRowBytes);
        CHECK(!nc_rollback_descriptor_signature_equal(d_legacy, d_wide));

        NcRollbackDescriptorSignature same = d_legacy;
        CHECK(nc_rollback_descriptor_signature_equal(d_legacy, same));
        same.max_row_bytes += 1;
        CHECK(!nc_rollback_descriptor_signature_equal(d_legacy, same));
        same = d_legacy;
        same.rows = 5;
        CHECK(!nc_rollback_descriptor_signature_equal(d_legacy, same));

        // The descriptor signature ignores pointers, the hash does not: both are needed.
        NcRollbackSignatureInputs moved = legacy;
        moved.ssm_hist = stand_in(20);
        CHECK(nc_rollback_descriptor_signature_equal(nc_rollback_descriptor_signature(moved), d_legacy));
        CHECK(nc_rollback_signature_hash(moved) != nc_rollback_signature_hash(legacy));
    }

    stage("stored signature matching");
    {
        const NcRollbackSignatureInputs legacy = legacy_block();
        const uint64_t stored = nc_rollback_signature_hash(legacy);
        CHECK(stored != 0);
        CHECK(nc_rollback_signature_matches(stored, legacy));
        CHECK(nc_rollback_signature_equal(stored, nc_rollback_signature_hash(legacy)));
        // 0 is the engine's "no descriptors built"; it must never look like a match.
        CHECK(!nc_rollback_signature_matches(0, legacy));
        // Capacity, pointer, row-size and foreign-signature changes all miss.
        CHECK(!nc_rollback_signature_matches(stored, tensorfold_block()));
        NcRollbackSignatureInputs moved = legacy;
        moved.v_conv = stand_in(21);
        CHECK(!nc_rollback_signature_matches(stored, moved));
        NcRollbackSignatureInputs wider_row = legacy;
        wider_row.ssm_row_bytes *= 2;
        CHECK(!nc_rollback_signature_matches(stored, wider_row));
        CHECK(!nc_rollback_signature_matches(nc_rollback_signature_hash(tensorfold_block()), legacy));
    }

    stage("accepted bounds matrix");
    {
        using R = NcRollbackSignatureReject;
        const NcRollbackSignatureInputs wide = tensorfold_block();
        for (int accepted = 0; accepted < 16; ++accepted) {
            CHECK(nc_rollback_signature_check(wide, accepted) == R::ok);
            CHECK(nc_rollback_signature_bounds_ok(wide, accepted));
        }
        for (int accepted : {16, 17, 100, 1 << 20}) {
            CHECK(nc_rollback_signature_check(wide, accepted) == R::accepted_out_of_range);
            CHECK(!nc_rollback_signature_bounds_ok(wide, accepted));
        }
        for (int accepted : {-1, -2, -100}) {
            CHECK(nc_rollback_signature_check(wide, accepted) == R::accepted_out_of_range);
            CHECK(nc_rollback_signature_bounds_ok(wide, accepted) == false);
        }
        // One row: only accepted 0 fits, which is drafts = 0, no rollback of a draft.
        const NcRollbackSignatureInputs one = make_block(1, kQRowBytes, kKRowBytes, kVRowBytes, kSsmRowBytes);
        CHECK(nc_rollback_signature_check(one, 0) == R::ok);
        CHECK(nc_rollback_signature_check(one, 1) == R::accepted_out_of_range);
        CHECK(nc_rollback_signature_draft_capacity(one) == 0);

        // 0 rows: every accepted count is refused, and the reason is the row count, not
        // the index - the order the header documents.
        const NcRollbackSignatureInputs none = make_block(0, kQRowBytes, kKRowBytes, kVRowBytes, kSsmRowBytes);
        for (int accepted : {-1, 0, 1, 5, 15}) {
            CHECK(nc_rollback_signature_check(none, accepted) == R::rows_zero);
            CHECK(!nc_rollback_signature_bounds_ok(none, accepted));
        }
        CHECK(nc_rollback_signature_draft_capacity(none) == 0);
        CHECK(nc_rollback_signature_draft_capacity(wide) == 15);
        CHECK(nc_rollback_signature_draft_capacity(legacy_block()) == 5);

        // rows at the uint32 ceiling: every int accepted count fits, -1 does not, and the
        // reported draft capacity clamps to INT_MAX instead of narrowing out of range.
        NcRollbackSignatureInputs huge = make_block(0xffffffffu, kQRowBytes, kKRowBytes, kVRowBytes, kSsmRowBytes);
        CHECK(nc_rollback_signature_bounds_ok(huge, INT_MAX));
        CHECK(nc_rollback_signature_bounds_ok(huge, 0));
        CHECK(!nc_rollback_signature_bounds_ok(huge, -1));
        CHECK(huge.rows - 1u == 0xfffffffeu);
        CHECK(nc_rollback_signature_draft_capacity(huge) == INT_MAX);
    }

    stage("null buffer refusal");
    {
        using R = NcRollbackSignatureReject;
        const NcRollbackSignatureInputs wide = tensorfold_block();
        // Every live destination and every history source is required for a rollback.
        for (int field = 0; field < f_count; ++field) {
            NcRollbackSignatureInputs nulled = wide;
            set_field(nulled, field, nullptr);
            const R got = nc_rollback_signature_check(nulled, 0);
            const R want = (field == f_q_conv || field == f_k_conv || field == f_v_conv || field == f_ssm)
                               ? R::live_missing
                               : R::history_missing;
            if (got != want) {
                std::fprintf(stderr, "FAIL stage null: %s gave %s, want %s\n", field_name(field),
                             nc_rollback_signature_reject_name(got), nc_rollback_signature_reject_name(want));
                ++g_failures;
            }
            CHECK(!nc_rollback_signature_bounds_ok(nulled, 0));
        }
        // Refusal order: rows first, then the index, then the buffers. A null block with
        // 0 rows reports the row count, and a null block with a bad index reports the
        // index, so a caller never hears "missing buffer" for a request that could not
        // fit even with every buffer present.
        NcRollbackSignatureInputs all_null;
        CHECK(nc_rollback_signature_check(all_null, 0) == R::rows_zero);
        CHECK(nc_rollback_signature_check(all_null, 7) == R::rows_zero);
        NcRollbackSignatureInputs null_with_rows = all_null;
        null_with_rows.rows = 6;
        CHECK(nc_rollback_signature_check(null_with_rows, 6) == R::accepted_out_of_range);
        CHECK(nc_rollback_signature_check(null_with_rows, 0) == R::live_missing);
        // Reject names are complete and stable: the test prints them, so an added value
        // without a name would be a "unknown" in a report.
        for (R r : {R::ok, R::rows_zero, R::accepted_out_of_range, R::live_missing, R::history_missing}) {
            CHECK(std::string(nc_rollback_signature_reject_name(r)) != "unknown");
        }
        CHECK(std::string(nc_rollback_signature_reject_name(R::rows_zero)) == "rows_zero");
        CHECK(std::string(nc_rollback_signature_reject_name(R::accepted_out_of_range)) == "accepted_out_of_range");
        CHECK(std::string(nc_rollback_signature_reject_name(R::live_missing)) == "live_missing");
        CHECK(std::string(nc_rollback_signature_reject_name(R::history_missing)) == "history_missing");
        CHECK(std::string(nc_rollback_signature_reject_name(R::ok)) == "ok");
    }

    stage("16-row sweep versus 6-row path");
    {
        using R = NcRollbackSignatureReject;
        const NcRollbackSignatureInputs wide = tensorfold_block();
        const NcRollbackSignatureInputs legacy = legacy_block();
        CHECK(wide.rows == 16);
        CHECK(legacy.rows == 6);

        // The planned window: accepted 0..15, i.e. drafts 0..15 against accepted <= drafts.
        for (int accepted = 0; accepted <= 15; ++accepted) CHECK(nc_rollback_signature_check(wide, accepted) == R::ok);

        // The legacy path serves 5 drafts, so accepted 0..5 fit and 6..15 do not.
        for (int accepted = 0; accepted <= 5; ++accepted) CHECK(nc_rollback_signature_check(legacy, accepted) == R::ok);
        for (int accepted = 6; accepted <= 15; ++accepted) {
            if (nc_rollback_signature_check(legacy, accepted) != R::accepted_out_of_range) {
                std::fprintf(stderr, "FAIL stage 16/6: legacy block admitted accepted %d\n", accepted);
                ++g_failures;
            }
        }
        // For every accepted count the two blocks disagree exactly where the draft
        // capacity of the 6-row block ends, which is the row-count reason this is a
        // separate signature at all.
        for (int accepted = 0; accepted <= 20; ++accepted) {
            const bool wide_ok = nc_rollback_signature_bounds_ok(wide, accepted);
            const bool legacy_ok = nc_rollback_signature_bounds_ok(legacy, accepted);
            const bool want_legacy = accepted <= 5;
            const bool want_wide = accepted <= 15;
            CHECK(legacy_ok == want_legacy);
            CHECK(wide_ok == want_wide);
            if (accepted >= 6 && accepted <= 15) CHECK(wide_ok && !legacy_ok);
        }

        // The commit planner's accepted = drafts must fit the block it is paired with:
        // 15 drafts needs a 16-row block, and a 6-row block cannot carry it.
        const int drafts_wide = nc_rollback_signature_draft_capacity(wide);
        CHECK(drafts_wide == 15);
        CHECK(nc_rollback_signature_bounds_ok(wide, drafts_wide));
        CHECK(!nc_rollback_signature_bounds_ok(legacy, drafts_wide));
        // committed_rows = accepted + 1 = 16 fits 16 rows exactly, one more would not.
        CHECK(drafts_wide + 1 == static_cast<int>(wide.rows));
        CHECK(!nc_rollback_signature_bounds_ok(wide, drafts_wide + 1));
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: test_verify_rollback_sig (%d failed checks)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_verify_rollback_sig (8-pointer, capacity, row-byte, known answer, accepted bounds, "
                "null buffers, 16-row sweep vs 6-row path, descriptor signature, layout)\n");
    return 0;
}
