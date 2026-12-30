// engine/tests/nemochonk/test_verify_plan.cpp
//
// Host (CUDA-free) coverage for engine/include/strata/nemochonk/nc_verify_plan.hpp:
//   1. the planning constants: 16 planned rows, 5 effective live drafts;
//   2. nc_max_verify_drafts keeps every legacy case (drafts + 1 <= max_chunk, 0 = plain decode);
//   3. staging state (default live cap 5) and final state (live_cap = nc_max_verify_rows - 1) both behave;
//   4. the row ceiling holds for any larger live cap;
//   5. invariants over a sweep of requested / max_chunk / live_cap;
//   6. the max_chunk boundary: a chunk below 1 saturates to 0 drafts instead of wrapping
//      (INT_MIN - 1 is signed-overflow UB in int), and no combination leaves 0..ceiling.
//   7. --decode-verify (nc_resolve_verify_drafts): absent means absent, a set value is the
//      nc_max_verify_drafts result, and the flag widens the three engine sites instead of
//      replacing them.
//
// The flag is bounded by BOTH the resolved chunk and the decode forward width: with
// --chunk 1 --decode-chunk 6 the forward loop runs 6 rows but a chunk-1 verify cap would
// still say 0, which is why the engine's three caps read nc_decode_verify_width, i.e.
// max(max_chunk, decode forward width). The width is never below the resolved chunk, so a
// verify window is never split across two chunks (each chunk restarts the GDP history at
// row 0 and the rollback would then restore a state that never existed). Whether the loop
// really runs as rows is a forward_tokens bound in nc_engine.cu: a leg, not a unit test.
// =============================================================================

#include "strata/nemochonk/nc_verify_plan.hpp"
#include "strata/nemochonk/nc_dflash2_config.hpp"
#include "strata/nemochonk/nc_dflash2_weights.hpp"
#include "../../src/nemochonk/nc_config.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>

namespace {

int g_failures = 0;

void expect(const char* what, int requested, int max_chunk, int live_cap, int got, int want) {
    if (got == want) return;
    std::fprintf(stderr, "FAIL %s: nc_max_verify_drafts(%d, %d, %d) = %d, want %d\n",
                 what, requested, max_chunk, live_cap, got, want);
    ++g_failures;
}

void expect_constant(const char* what, int got, int want) {
    if (got == want) return;
    std::fprintf(stderr, "FAIL %s = %d, want %d\n", what, got, want);
    ++g_failures;
}

// Exact int64 reference for the documented rule: max(0, min(requested,
// max_chunk - 1, live_cap, rows - 1)), with no wrap anywhere. The helper is
// expected to agree with it for every input, so any wrap shows up as a mismatch
// instead of as a silently different number.
void check_against_reference(int requested, int max_chunk, int live_cap) {
    using strata::nemochonk::nc_max_verify_drafts;
    using strata::nemochonk::nc_max_verify_rows;

    const int64_t chunk_drafts = static_cast<int64_t>(max_chunk) - 1;
    const int64_t floor_of = std::min<int64_t>(
        {static_cast<int64_t>(requested), chunk_drafts, static_cast<int64_t>(live_cap),
         static_cast<int64_t>(nc_max_verify_rows) - 1});
    const int64_t want = floor_of < 0 ? 0 : floor_of;
    const int got = nc_max_verify_drafts(requested, max_chunk, live_cap);
    if (got == want) return;
    std::fprintf(stderr, "FAIL reference: nc_max_verify_drafts(%d, %d, %d) = %d, want %lld\n",
                 requested, max_chunk, live_cap, got, static_cast<long long>(want));
    ++g_failures;
}

} // namespace

int main() {
    using strata::nemochonk::nc_max_verify_drafts;
    using strata::nemochonk::nc_resolve_verify_drafts;
    using strata::nemochonk::nc_decode_verify_width;
    using strata::nemochonk::nc_max_verify_drafts_live;
    using strata::nemochonk::nc_max_verify_rows;
    using strata::nemochonk::nc_max_verify_drafts_tensorfold;
    using strata::nemochonk::nc_verify_legacy_rows;
    using strata::nemochonk::nc_dflash2_block_size;
    using strata::nemochonk::nc_dflash2_draft_embed_rows;
    using strata::nemochonk::nc_dflash2_vocab_size;

    expect_constant("nc_max_verify_rows", nc_max_verify_rows, 16);
    expect_constant("nc_max_verify_drafts_live", nc_max_verify_drafts_live, 5);
    expect_constant("nc_max_verify_drafts_tensorfold", nc_max_verify_drafts_tensorfold, 15);
    expect_constant("nc_verify_legacy_rows", nc_verify_legacy_rows, 6);

    // The draft ceiling is the TensorFold block minus its pending row, and the embed
    // staging holds one block. Both are read from the DFlash2 geometry headers rather
    // than repeated as literals, so a block-size change breaks this build instead of
    // quietly planning a window the draft block cannot fill.
    expect_constant("nc_max_verify_drafts_tensorfold vs block size",
                    nc_max_verify_drafts_tensorfold, nc_dflash2_block_size - 1);
    expect_constant("nc_dflash2_draft_embed_rows vs block size",
                    nc_dflash2_draft_embed_rows, nc_dflash2_block_size);

    // The row sizes the engine allocates, as arithmetic on the config defaults:
    // ssm history is n_v_heads * v_head_dim * qk_head_dim floats per row (24*64*128*4
    // = 786432 bytes), and logits are vocab_size floats per row. These are the numbers
    // a row-count change has to multiply, so they are pinned where the row plan lives.
    {
        const strata::nemochonk::NcConfig cfg{};
        const uint64_t ssm_row_bytes = static_cast<uint64_t>(cfg.gdp_n_v_heads) *
                                       static_cast<uint64_t>(cfg.gdp_v_head_dim) *
                                       static_cast<uint64_t>(cfg.gdp_qk_head_dim) * 4ULL;
        expect_constant("ssm history row defaults", cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim,
                        24 * 64 * 128);
        if (ssm_row_bytes != 786432ULL) {
            std::fprintf(stderr, "FAIL ssm history row bytes = %llu, want 786432\n",
                         static_cast<unsigned long long>(ssm_row_bytes));
            ++g_failures;
        }
        if (cfg.vocab_size != nc_dflash2_vocab_size) {
            std::fprintf(stderr, "FAIL logits row: vocab %d != dflash2 vocab %d\n", cfg.vocab_size,
                         nc_dflash2_vocab_size);
            ++g_failures;
        }
        // The legacy allocation is 6 rows and the planned one is 16; both are whole
        // rows of the same size, which is what makes the window a row-count change.
        const uint64_t logits_row_bytes = static_cast<uint64_t>(cfg.vocab_size) * 4ULL;
        if (nc_verify_legacy_rows * ssm_row_bytes != 6ULL * 786432ULL) {
            std::fprintf(stderr, "FAIL legacy ssm history bytes disagree with 6 rows\n");
            ++g_failures;
        }
        if (logits_row_bytes != 1048576ULL ||
            nc_verify_legacy_rows * logits_row_bytes != 6291456ULL ||
            nc_max_verify_rows * logits_row_bytes != 16777216ULL) {
            std::fprintf(stderr, "FAIL logits row arithmetic: row %llu legacy %llu planned %llu\n",
                         static_cast<unsigned long long>(logits_row_bytes),
                         static_cast<unsigned long long>(nc_verify_legacy_rows * logits_row_bytes),
                         static_cast<unsigned long long>(nc_max_verify_rows * logits_row_bytes));
            ++g_failures;
        }
    }

    // Legacy cases from nc_unit_test's test_max_verify_drafts: the shared helper must keep all of them.
    const int legacy[][3] = {
        {3, 1, 0}, {5, 1, 0}, {3, 2, 1}, {3, 3, 2}, {3, 4, 3}, {5, 4, 3},
        {2, 256, 2}, {5, 256, 5}, {0, 256, 0}, {-1, 4, 0}, {3, 0, 0}};
    for (const auto& c : legacy) expect("legacy", c[0], c[1], nc_max_verify_drafts_live, nc_max_verify_drafts(c[0], c[1]), c[2]);

    // Staging state: a wider request or chunk never lifts the live 5-draft limit.
    const int staging[][3] = {
        {6, 256, 5}, {15, 256, 5}, {16, 256, 5}, {20, 256, 5}, {64, 256, 5}, {16, 8, 5}, {16, 6, 5}};
    for (const auto& c : staging) expect("staging", c[0], c[1], nc_max_verify_drafts_live, nc_max_verify_drafts(c[0], c[1]), c[2]);

    // Final state, once the row buffers land: drafts may reach nc_max_verify_rows - 1, chunk still bounds the pass.
    const int final_state[][4] = {
        {16, 256, 15, 15}, {20, 256, 15, 15}, {64, 256, 15, 15}, {5, 256, 15, 5},
        {16, 32, 15, 15}, {16, 8, 15, 7}, {16, 1, 15, 0}, {0, 256, 15, 0}, {-2, 256, 15, 0}};
    for (const auto& c : final_state) expect("final state", c[0], c[1], c[2], nc_max_verify_drafts(c[0], c[1], c[2]), c[3]);

    // Ceiling: no live cap can plan more rows than the verify window has.
    const int ceiling[][4] = {{64, 256, 64, 15}, {64, 256, 100, 15}, {15, 4096, 64, 15}};
    for (const auto& c : ceiling) expect("row ceiling", c[0], c[1], c[2], nc_max_verify_drafts(c[0], c[1], c[2]), c[3]);

    const int requested_vals[] = {-3, -1, 0, 1, 3, 5, 6, 15, 16, 20, 64};
    const int chunk_vals[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 255, 256, 4096};
    const int live_vals[] = {-1, 0, 5, 15, 16, 64};
    for (const int live : live_vals) {
        for (const int chunk : chunk_vals) {
            int previous = -1;
            for (const int requested : requested_vals) {
                const int got = nc_max_verify_drafts(requested, chunk, live);
                if (got < 0) expect("sweep lower bound", requested, chunk, live, got, 0);
                if (got > nc_max_verify_rows - 1) expect("sweep row ceiling", requested, chunk, live, got, nc_max_verify_rows - 1);
                if (requested >= 0 && got > requested) expect("sweep requested bound", requested, chunk, live, got, requested);
                if (chunk >= 1 && got > chunk - 1) expect("sweep chunk bound", requested, chunk, live, got, chunk - 1);
                if (live >= 0 && got > live) expect("sweep live bound", requested, chunk, live, got, live);
                if (got < previous) expect("sweep monotonic in requested", requested, chunk, live, got, previous);
                previous = got;
            }
        }
    }

    // 6. max_chunk boundary. The bound is max_chunk - 1, so a chunk below 1 must
    // saturate to 0 drafts rather than wrap: INT_MIN - 1 is signed-overflow UB and
    // used to wrap to INT_MAX, which admitted a full pass on a nonsense chunk.
    const int bad_chunks[] = {INT_MIN, INT_MIN + 1, INT_MIN + 2, -1000000, -3, -2, -1, 0};
    for (const int chunk : bad_chunks) {
        // Every invalid chunk means plain decode, whatever the request and cap.
        expect("bad chunk, default cap", 3, chunk, nc_max_verify_drafts_live,
               nc_max_verify_drafts(3, chunk), 0);
        expect("bad chunk, one draft", 1, chunk, nc_max_verify_drafts_live,
               nc_max_verify_drafts(1, chunk), 0);
        expect("bad chunk, max request", INT_MAX, chunk, nc_max_verify_drafts_live,
               nc_max_verify_drafts(INT_MAX, chunk), 0);
        expect("bad chunk, raised cap", 16, chunk, nc_max_verify_rows - 1,
               nc_max_verify_drafts(16, chunk, nc_max_verify_rows - 1), 0);
        // Guard against a wrap that would resurrect a pass: no chunk below 1 may
        // ever yield more than plain decode, for any cap.
        for (const int cap : {0, 5, 15, 64, INT_MAX}) {
            const int got = nc_max_verify_drafts(INT_MAX, chunk, cap);
            if (got != 0) expect("bad chunk never drafts", INT_MAX, chunk, cap, got, 0);
        }
    }

    // The valid boundary is unchanged: chunk 1 is still plain decode, chunk 2 the
    // first chunk that can carry a draft, and chunk n bound by n - 1.
    expect("chunk 1 unchanged", 5, 1, nc_max_verify_drafts_live, nc_max_verify_drafts(5, 1), 0);
    expect("chunk 2 first draft", 5, 2, nc_max_verify_drafts_live, nc_max_verify_drafts(5, 2), 1);
    expect("chunk 3", 5, 3, nc_max_verify_drafts_live, nc_max_verify_drafts(5, 3), 2);
    expect("chunk 6 at cap", 5, 6, nc_max_verify_drafts_live, nc_max_verify_drafts(5, 6), 5);
    expect("chunk 7 above cap", 5, 7, nc_max_verify_drafts_live, nc_max_verify_drafts(5, 7), 5);
    // At the 16-row ceiling a chunk of 16 is the first that can reach 15 drafts.
    expect("chunk 16 ceiling", 16, 16, nc_max_verify_rows - 1,
           nc_max_verify_drafts(16, 16, nc_max_verify_rows - 1), 15);
    expect("chunk 15 ceiling", 16, 15, nc_max_verify_rows - 1,
           nc_max_verify_drafts(16, 15, nc_max_verify_rows - 1), 14);

    // Exhaustive agreement with an exact int64 reference over the full chunk range
    // including both int extremes, so a wrap anywhere shows up as a value mismatch.
    // Only max_chunk is exercised this way; requested/live_cap reuse the sweep above.
    for (const int cap : {0, 5, 15, 64, INT_MAX}) {
        for (const int requested : {INT_MIN, -1, 0, 1, 5, 6, 15, 16, INT_MAX}) {
            // Walk small chunks densely and both extremes, then all valid chunks in steps.
            for (int chunk = -8; chunk <= 20; ++chunk) check_against_reference(requested, chunk, cap);
            check_against_reference(requested, INT_MIN, cap);
            check_against_reference(requested, INT_MIN + 1, cap);
            check_against_reference(requested, INT_MAX, cap);
            check_against_reference(requested, INT_MAX - 1, cap);
            for (int chunk = 21; chunk <= 4096; chunk += 37) check_against_reference(requested, chunk, cap);
        }
    }

    // 7a. --decode-verify absent is exactly off. nc_resolve_verify_drafts must not widen anything at requested <= 0:
    // a chunk of 2..5 would otherwise turn a lookup-disabled or max_ctx-clamped decode into a drafted one.
    const int off_requests[] = {0, -1, INT_MIN};
    const int off_chunks[] = {-8, -3, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 20, 256, 1024, 4096, 8192, INT_MAX};
    for (const int requested : off_requests) {
        for (const int chunk : off_chunks) {
            const int got = nc_resolve_verify_drafts(requested, chunk);
            if (got != 0) {
                std::fprintf(stderr, "FAIL flag off: nc_resolve_verify_drafts(%d, %d) = %d, want 0\n", requested, chunk, got);
                ++g_failures;
            }
        }
    }

    // 7b. A set value is the shared bound, never past it: 6 rows and the static_assert at :58 stay intact.
    for (int requested = 1; requested <= nc_max_verify_drafts_live; ++requested) {
        for (const int chunk : off_chunks) {
            const int got = nc_resolve_verify_drafts(requested, chunk);
            const int want = nc_max_verify_drafts(requested, chunk);
            if (got != want) {
                std::fprintf(stderr, "FAIL flag set: nc_resolve_verify_drafts(%d, %d) = %d, want %d\n",
                             requested, chunk, got, want);
                ++g_failures;
            }
            if (got > nc_max_verify_drafts_live || got > requested ||
                got > std::max(0, chunk - 1) || got < 0) {
                std::fprintf(stderr, "FAIL flag set bounds: nc_resolve_verify_drafts(%d, %d) = %d\n",
                             requested, chunk, got);
                ++g_failures;
            }
        }
    }

    // 7c. Widen, never replace, as the three nc_engine.cu sites compute it (step_mtp_impl). The chunk argument is the
    // decode forward width, i.e. max(resolved chunk, --decode-chunk) once --decode-chunk is set.
    // The width rule, first on its own: off is the chunk, set is never narrower than either side.
    for (const int chunk : {-8, 0, 1, 2, 5, 6, 16, 1024, 8192, INT_MAX}) {
        if (nc_decode_verify_width(0, chunk) != chunk) {
            std::fprintf(stderr, "FAIL width off: nc_decode_verify_width(0, %d) != %d\n", chunk,
                         nc_decode_verify_width(0, chunk));
            ++g_failures;
        }
        for (const int dc : {1, 2, 3, 6, 7, 16, 8192}) {
            const int got = nc_decode_verify_width(dc, chunk);
            if (got < dc || got < chunk) {
                std::fprintf(stderr, "FAIL width narrows: nc_decode_verify_width(%d, %d) = %d\n", dc, chunk, got);
                ++g_failures;
            }
            if (got != std::max(dc, chunk)) {
                std::fprintf(stderr, "FAIL width value: nc_decode_verify_width(%d, %d) = %d\n", dc, chunk, got);
                ++g_failures;
            }
        }
    }

    for (const int chunk : {1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 20, 1024, 8192}) {
        const int fwd = (chunk < 6) ? 6 : chunk;   // --decode-chunk 6 on a small prefill chunk
        const int vchunk = nc_decode_verify_width(fwd, chunk);
        for (const int lookup_max_t : {0, 1, 2, 3, 4, 5}) {
            const int today_look_d = nc_max_verify_drafts(lookup_max_t, chunk);
            // flag off: every one of the three sites is exactly today's expression.
            {
                const int dec_w = 0;
                const int look_d = std::max(today_look_d, dec_w);
                if (look_d != today_look_d) {
                    std::fprintf(stderr, "FAIL flag off moves the lookup site: chunk %d lookup %d\n", chunk, lookup_max_t);
                    ++g_failures;
                }
                for (int depth = 0; depth <= nc_max_verify_drafts_live; ++depth) {
                    const int got = std::max(nc_max_verify_drafts(depth, chunk), std::min(dec_w, depth));
                    const int want = nc_max_verify_drafts(depth, chunk);
                    if (got != want) {
                        std::fprintf(stderr, "FAIL flag off moves the depth site: chunk %d depth %d got %d want %d\n",
                                     chunk, depth, got, want);
                        ++g_failures;
                    }
                }
            }
            // flag set: widen only, and the raise never passes the max_ctx geometry clamp.
            for (int requested = 1; requested <= nc_max_verify_drafts_live; ++requested) {
                const int dec_w = nc_resolve_verify_drafts(requested, vchunk);
                const int look_d = std::max(nc_max_verify_drafts(lookup_max_t, vchunk), dec_w);
                if (look_d < nc_max_verify_drafts(lookup_max_t, vchunk)) {
                    std::fprintf(stderr, "FAIL flag narrows the lookup site: chunk %d lookup %d request %d\n",
                                 chunk, lookup_max_t, requested);
                    ++g_failures;
                }
                for (int depth = 0; depth <= nc_max_verify_drafts_live; ++depth) {
                    const int geom = depth;   // max_ctx - cur_pos_ - 1, already applied at the geometry site
                    const int got = std::max(nc_max_verify_drafts(depth, vchunk), std::min(dec_w, geom));
                    if (got > geom) {
                        std::fprintf(stderr, "FAIL flag passes the geometry clamp: chunk %d depth %d geom %d got %d\n",
                                     chunk, depth, geom, got);
                        ++g_failures;
                    }
                    if (got < nc_max_verify_drafts(depth, vchunk)) {
                        std::fprintf(stderr, "FAIL flag narrows the depth site: chunk %d depth %d\n", chunk, depth);
                        ++g_failures;
                    }
                }
            }
        }
        // 7c the step-A case, stated once: at chunk >= 6 the flag is inert because the window is already at its cap.
        if (chunk >= 6) {
            if (nc_max_verify_drafts(5, chunk) != nc_max_verify_drafts_live) {
                std::fprintf(stderr, "FAIL chunk %d is below the live cap, so --decode-verify is not inert there\n", chunk);
                ++g_failures;
            }
        }
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: test_verify_plan (%d failed checks)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_verify_plan (16-row ceiling, 5 live drafts, 11 legacy cases, staging/final caps, "
                "invariants, max_chunk saturating boundary, --decode-verify off/set/widen-not-replace)\n");
    return 0;
}
