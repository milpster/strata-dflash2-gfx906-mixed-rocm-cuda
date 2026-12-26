// engine/include/strata/nemochonk/nc_dflash2_embed_stage.hpp
//
// Host-only (CUDA-free) staging of the 16 BF16 draft embedding rows that feed
// nc_dflash2_draft_embed_norm() in the pinned TensorFold one-layer DFlash2 draft
// block (tensorfold_pin/engines/vulkan_tf/src/nemochonk_dflash2.zig:323-340;
// mask id from nemochonk_dflash2_config.zig:135): row 0 is the pending token and
// rows 1..15 are the draft's mask_token_id.
//
// The pinned block writes those ids into its mapped ids buffer, and its
// buildDf2EmbedNorm kernel reads the target embedding table as BF16 with no id
// bounds check. This helper produces the same 16 host rows, one per draft block
// position, by reusing the existing target row gather
// (dflash2_gather_embedding_row in nc_dflash2_weights.hpp) instead of
// duplicating qtype dequantization.
//
// Precision, per table qtype (the documented difference from the pinned kernel):
//   - BF16 table: the gather memcpys E[id] verbatim, so each staged row is bit
//     identical to the BF16 table row the pinned kernel reads; no precision is
//     lost relative to the pinned path.
//   - Every other supported qtype (F32, F16, Q8_0, Q2_K..Q6_K, Q4_0..Q5_1,
//     MXFP4_BLK): the table row is dequantized to F32 and rounded once,
//     round-to-nearest-even, to BF16. The pinned kernel has no dequantization
//     path and never reads such a table, so a non-BF16 table is a host-side
//     convenience whose rows are not bit-comparable with pinned BF16 output.
//     F16 and F32 sources widen exactly to F32, but a value that is not
//     BF16-representable still differs from the pinned BF16 table value it
//     would have had.
//
// Token policy (fail closed, before any output write):
//   - pending_token and cfg.mask_token_id must both be in [0, table.vocab_size).
//     An out-of-range id is rejected, never clamped: the pinned kernel has no
//     bounds check, and dflash2_gather_embedding_row() would otherwise silently
//     stage table row 0 for it.
//   - cfg.mask_token_id must also be the supported mask id, 999, matching the
//     DFlash2 block runtime gate (dflash2_block_validate() in
//     nc_dflash2_block_wrapper.hpp rejects every other value as unsupported),
//     the pinned Config default (mask: u32 = 999) and the published checkpoint.
//     The pinned engine itself would accept any
//     in-range mask id, but only 999 can reach this helper's consumer, and
//     Dflash2Config::mask_token_id defaults to 0, so an unset or stale config
//     must not silently stage table row 0 in place of the mask row.
//   - ids are plain table row indexes. No draft-vocabulary remap, LUT or
//     shortlist is applied; the published config pins
//     draft_vocab_size == vocab_size, so a draft id is a table row.
//
// Validation before the first output write; a rejection leaves emb_rows
// untouched and returns false with a message in err:
//   - dflash2_buffer_detail::validate_published_geometry() plus the explicit
//     block_size 16 check, so hidden size, both vocabulary sizes and the draft
//     geometry match the published checkpoint.
//   - output present and at least nc_dflash2_draft_embed_rows rows long.
//     Alignment beyond the uint16_t element is not checked: the host embed+norm
//     reference needs 2 bytes, while a device launcher for the same rows
//     additionally needs 8 bytes for its 4-channel BF16 groups, so consumer
//     alignment stays a documented caller precondition.
//   - table present, hidden_size and vocab_size equal to the published config,
//     qtype supported by the gather, and row_bytes equal to
//     nc_qtype_row_bytes(qtype, hidden_size). Dflash2EmbeddingSource carries no
//     separate capacity field, so the table's input capacity is exactly
//     vocab_size * row_bytes, and the in-range token policy above keeps both
//     accessed rows inside it.
//   - caller F32 scratch holding at least hidden_size elements for every
//     non-BF16 qtype, so the gather never resizes it. The helper allocates
//     nothing; a caller that pre-sizes the scratch keeps the call allocation
//     free.
//   - pairwise disjointness of the accessed ranges: the staged rows and, when
//     used, the F32 scratch range against the two table rows the gather reads
//     (the pending row and the mask row, unclamped). Only those accessed ranges
//     are covered, matching the repo rule that only accessed ranges are
//     validated: the rest of the table, allocator slack and unused output
//     capacity remain caller preconditions. The check uses the shared
//     dflash2_buffer_detail::ranges_overlap() so this header cannot drift from
//     the wrappers, the plans and the buffer owner.
//   - every extent uses the existing overflow-checked size arithmetic
//     (dflash2_draft_detail::size_mul_ok). With published geometry pinned these
//     products cannot overflow, so the checks are defensive.
//
// After validation the table geometry is pinned, so the gather cannot fail; a
// failure is still reported, and emb_rows contents are then undefined, because
// concurrent mutation of the borrowed table violates the caller precondition.
// The helper allocates nothing and performs no device work, copy, stream
// operation, engine/loader wiring or runtime call. It only fills host memory.
#pragma once

#include "strata/nemochonk/nc_dflash2_buffers.hpp"
#include "strata/nemochonk/nc_dflash2_draft.hpp"
#include "strata/nemochonk/nc_dflash2_weights.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

static_assert(nc_dflash2_draft_embed_rows == nc_dflash2_block_size,
              "draft embedding rows must match the pinned block size");

// Fills emb_rows with nc_dflash2_draft_embed_rows (= 16) BF16 rows of
// cfg.hidden_size elements: row 0 is pending_token and rows 1..15 are
// cfg.mask_token_id. emb_row_capacity is the output's row count. f32_scratch is
// the gather's row buffer and must hold at least cfg.hidden_size elements when
// the table is not BF16. err is cleared on entry and carries the reason on
// rejection.
inline bool dflash2_stage_draft_embedding_rows(const Dflash2Config& cfg,
                                               const Dflash2EmbeddingSource& table,
                                               int pending_token,
                                               uint16_t* emb_rows,
                                               std::size_t emb_row_capacity,
                                               std::vector<float>& f32_scratch,
                                               std::string& err) {
    err.clear();
    auto fail = [&](const std::string& m) { err = "draft embed stage: " + m; return false; };

    std::string geom_err;
    if (!dflash2_buffer_detail::validate_published_geometry(cfg, geom_err)) return fail(geom_err);
    if (cfg.block_size != nc_dflash2_block_size) {
        return fail("unsupported block_size " + std::to_string(cfg.block_size) +
                    " (supported: " + std::to_string(nc_dflash2_block_size) + ")");
    }

    if (emb_rows == nullptr) return fail("embedding row output is null");
    const std::size_t rows = static_cast<std::size_t>(nc_dflash2_draft_embed_rows);
    if (emb_row_capacity < rows) {
        return fail("embedding row capacity " + std::to_string(emb_row_capacity) +
                    " is smaller than the required " + std::to_string(rows));
    }

    if (table.raw == nullptr) return fail("embedding table is null");
    if (!dflash2_embedding_qtype_supported(table.qtype)) {
        return fail("unsupported embedding dtype " + std::string(nc_qtype_name(table.qtype)));
    }
    if (table.hidden_size != cfg.hidden_size) {
        return fail("embedding table hidden size " + std::to_string(table.hidden_size) +
                    " does not match the draft hidden size " + std::to_string(cfg.hidden_size));
    }
    if (table.vocab_size != cfg.vocab_size) {
        return fail("embedding table vocabulary " + std::to_string(table.vocab_size) +
                    " does not match the draft vocabulary " + std::to_string(cfg.vocab_size));
    }
    const std::size_t expected_row =
        nc_qtype_row_bytes(table.qtype, static_cast<int64_t>(cfg.hidden_size));
    if (expected_row == 0 || table.row_bytes != expected_row) {
        return fail("embedding table row size " + std::to_string(table.row_bytes) +
                    " does not match the " + std::string(nc_qtype_name(table.qtype)) +
                    " row size " + std::to_string(expected_row));
    }

    if (pending_token < 0 || pending_token >= table.vocab_size) {
        return fail("pending token id " + std::to_string(pending_token) + " is outside [0, " +
                    std::to_string(table.vocab_size) + ")");
    }
    if (cfg.mask_token_id < 0 || cfg.mask_token_id >= table.vocab_size) {
        return fail("mask token id " + std::to_string(cfg.mask_token_id) + " is outside [0, " +
                    std::to_string(table.vocab_size) + ")");
    }
    // Matches dflash2_block_validate() and the published checkpoint; see the
    // token policy note above for why the mask id is pinned rather than merely
    // range-checked.
    constexpr int kSupportedMaskTokenId = 999;
    if (cfg.mask_token_id != kSupportedMaskTokenId) {
        return fail("unsupported mask token id " + std::to_string(cfg.mask_token_id) +
                    " (supported: " + std::to_string(kSupportedMaskTokenId) + ")");
    }

    // The staged extent is a compile-time constant here: previous checks pinned
    // cfg.hidden_size to nc_dflash2_hidden_size and the rows to the draft block
    // size, so the product cannot overflow and the existing constant is reused
    // instead of recomputed. The table row extent is not pinned that tightly
    // (row_bytes depends on qtype and size_t width is the caller's), so its
    // offset is checked before the pointer arithmetic below.
    const std::size_t hidden = static_cast<std::size_t>(nc_dflash2_hidden_size);
    const std::size_t staged_bytes = static_cast<std::size_t>(nc_dflash2_draft_embed_bytes);
    // The gather reads exactly two table rows: the pending row and the mask row.
    if (!dflash2_draft_detail::size_mul_ok(static_cast<std::size_t>(pending_token) + 1u,
                                          table.row_bytes) ||
        !dflash2_draft_detail::size_mul_ok(static_cast<std::size_t>(cfg.mask_token_id) + 1u,
                                          table.row_bytes)) {
        return fail("accessed embedding table byte extent overflows");
    }
    const uint8_t* pending_row =
        table.raw + static_cast<std::size_t>(pending_token) * table.row_bytes;
    const uint8_t* mask_row =
        table.raw + static_cast<std::size_t>(cfg.mask_token_id) * table.row_bytes;
    auto table_row_overlap = [&](const void* other, std::size_t other_bytes) {
        const uintptr_t other_base = reinterpret_cast<uintptr_t>(other);
        return dflash2_buffer_detail::ranges_overlap(
                   other_base, other_bytes, reinterpret_cast<uintptr_t>(pending_row),
                   table.row_bytes) ||
               dflash2_buffer_detail::ranges_overlap(
                   other_base, other_bytes, reinterpret_cast<uintptr_t>(mask_row), table.row_bytes);
    };

    const bool needs_scratch = table.qtype != NcQuantType::BF16;
    std::size_t scratch_bytes = 0;
    if (needs_scratch) {
        if (f32_scratch.size() < hidden) {
            return fail("f32 scratch holds " + std::to_string(f32_scratch.size()) + " of " +
                        std::to_string(hidden) + " required elements for " +
                        std::string(nc_qtype_name(table.qtype)));
        }
        if (!dflash2_draft_detail::size_mul_ok(hidden, 4u)) {
            return fail("f32 scratch byte extent overflows");
        }
        scratch_bytes = hidden * 4u;
    }

    if (table_row_overlap(emb_rows, staged_bytes)) {
        return fail("staged embedding rows and the accessed embedding table rows overlap");
    }
    if (needs_scratch) {
        const float* scratch = f32_scratch.data();
        if (dflash2_buffer_detail::ranges_overlap(reinterpret_cast<uintptr_t>(emb_rows),
                                                  staged_bytes,
                                                  reinterpret_cast<uintptr_t>(scratch),
                                                  scratch_bytes)) {
            return fail("staged embedding rows and the f32 scratch overlap");
        }
        if (table_row_overlap(scratch, scratch_bytes)) {
            return fail("f32 scratch and the accessed embedding table rows overlap");
        }
    }

    for (int row = 0; row < nc_dflash2_draft_embed_rows; ++row) {
        const int token = (row == 0) ? pending_token : cfg.mask_token_id;
        if (!dflash2_gather_embedding_row(table, token,
                                          emb_rows + static_cast<std::size_t>(row) * hidden,
                                          f32_scratch)) {
            return fail("row " + std::to_string(row) + " gather failed after validation");
        }
    }
    return true;
}

} // namespace strata::nemochonk