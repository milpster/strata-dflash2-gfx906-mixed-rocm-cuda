// engine/tests/nemochonk/test_dflash2_embed_stage.cpp
//
// Host-only (CUDA-free) checks for the DFlash2 draft embedding staging helper
// (engine/include/strata/nemochonk/nc_dflash2_embed_stage.hpp): the 16
// pending/mask rows, qtype-dependent precision, the token range and supported
// mask id policy, capacity, overflow, aliasing and allocation freedom, all
// fail-closed before any write.
// =============================================================================

#include "strata/nemochonk/nc_dflash2_embed_stage.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::nemochonk;

namespace {

int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

constexpr int kHidden = nc_dflash2_hidden_size;
constexpr int kVocab = nc_dflash2_vocab_size;
constexpr int kRows = nc_dflash2_draft_embed_rows;
constexpr uint16_t kSentinel = 0xbeefu;
constexpr int kMaskId = 999;

Dflash2Config published_config() {
    Dflash2Config c;
    c.tap_mode = Dflash2TapMode::BlockReadout;
    c.block_size = 16;
    c.conv_group_size = 16;
    c.conv_kernel_size = 4;
    c.mask_token_id = kMaskId;
    c.selector_rank = 256;
    c.selector_top_k = 32;
    for (int v : nc_dflash2_target_taps) c.target_layer_ids.push_back(v);
    c.num_target_layers = 40;
    c.hidden_size = kHidden;
    c.intermediate_size = 12288;
    c.num_attention_heads = 24;
    c.num_key_value_heads = 8;
    c.head_dim = 128;
    c.num_hidden_layers = 5;
    c.vocab_size = kVocab;
    c.draft_vocab_size = kVocab;
    c.max_position_embeddings = 1048576;
    c.sliding_window = 4096;
    c.rms_norm_eps = 1e-06f;
    c.rope_theta = 10000.0f;
    c.is_causal = false;
    c.attention_bias = false;
    c.tie_word_embeddings = false;
    c.dtype = "bfloat16";
    c.hidden_act = "silu";
    c.model_type = "qwen3";
    c.layer_types = {"sliding_attention", "sliding_attention", "sliding_attention",
                     "sliding_attention", "full_attention"};
    c.no_rope_layers = {4};
    return c;
}

// Distinct BF16-exact bit patterns per table row, so a staged row proves which
// table row it came from.
uint16_t bf16_pattern(int row, int col) {
    return static_cast<uint16_t>(0x3c00u + ((row & 0x3f) << 6) + (col & 0x3f));
}

float f32_bits(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// F16 bit pattern for v = 1 + step/1024 in [1, 2): exact in F16, which has a
// 1/1024 grid there. BF16 has a coarser 1/128 grid, so only every eighth value
// is BF16-exact and the staged rows are the single RN-even rounding of an
// exactly known input, not a rounding-free copy.
uint16_t f16_unit_interval(int step) {
    return static_cast<uint16_t>(0x3c00u + (step & 0x3ff));
}

struct EmbeddingTable {
    std::vector<uint8_t> bytes;
    Dflash2EmbeddingSource src;
};

EmbeddingTable bf16_table(int max_row) {
    EmbeddingTable t;
    const std::size_t row_bytes = static_cast<std::size_t>(kHidden) * 2u;
    t.bytes.assign(static_cast<std::size_t>(max_row + 1) * row_bytes, 0);
    for (int r = 0; r <= max_row; ++r) {
        uint8_t* row = t.bytes.data() + static_cast<std::size_t>(r) * row_bytes;
        for (int c = 0; c < kHidden; ++c) {
            const uint16_t h = bf16_pattern(r, c);
            std::memcpy(row + 2u * static_cast<std::size_t>(c), &h, 2);
        }
    }
    t.src.raw = t.bytes.data();
    t.src.row_bytes = row_bytes;
    t.src.vocab_size = kVocab;
    t.src.hidden_size = kHidden;
    t.src.qtype = NcQuantType::BF16;
    return t;
}

const uint16_t* bf16_row(const EmbeddingTable& t, int row) {
    return reinterpret_cast<const uint16_t*>(t.bytes.data() +
                                             static_cast<std::size_t>(row) * t.src.row_bytes);
}

Dflash2EmbeddingSource f32_table(const std::vector<float>& values) {
    Dflash2EmbeddingSource s;
    s.raw = reinterpret_cast<const uint8_t*>(values.data());
    s.row_bytes = static_cast<std::size_t>(kHidden) * 4u;
    s.vocab_size = kVocab;
    s.hidden_size = kHidden;
    s.qtype = NcQuantType::F32;
    return s;
}

std::vector<uint16_t> sentinel_rows() {
    return std::vector<uint16_t>(static_cast<std::size_t>(kRows) * kHidden + 64u, kSentinel);
}

bool all_sentinel(const std::vector<uint16_t>& v) {
    for (uint16_t x : v)
        if (x != kSentinel) return false;
    return true;
}

bool row_matches(const std::vector<uint16_t>& out, int row, const uint16_t* want) {
    return std::memcmp(out.data() + static_cast<std::size_t>(row) * kHidden, want,
                       static_cast<std::size_t>(kHidden) * 2u) == 0;
}

// Every rejection must explain itself and leave the staged rows untouched.
bool expect_reject(const char* what, const Dflash2Config& cfg,
                   const Dflash2EmbeddingSource& table, int pending,
                   uint16_t* out, std::size_t capacity, std::vector<float>& scratch,
                   const char* needle) {
    std::string e;
    if (dflash2_stage_draft_embedding_rows(cfg, table, pending, out, capacity, scratch, e)) {
        std::fprintf(stderr, "FAIL %s: accepted, want rejection\n", what);
        ++g_failures;
        return false;
    }
    if (e.empty()) {
        std::fprintf(stderr, "FAIL %s: rejection carries no message\n", what);
        ++g_failures;
    } else if (e.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n", what, e.c_str(), needle);
        ++g_failures;
    }
    return true;
}

void test_pending_and_mask_rows() {
    const Dflash2Config cfg = published_config();
    const int pending = 7;
    EmbeddingTable table = bf16_table(kMaskId);
    std::vector<uint16_t> out = sentinel_rows();
    std::vector<float> scratch;
    std::string err;
    CHECK(dflash2_stage_draft_embedding_rows(cfg, table.src, pending, out.data(), kRows + 4u,
                                             scratch, err));
    CHECK(err.empty());
    CHECK(scratch.empty());

    CHECK(row_matches(out, 0, bf16_row(table, pending)));
    for (int row = 1; row < kRows; ++row) CHECK(row_matches(out, row, bf16_row(table, kMaskId)));
    CHECK(out[static_cast<std::size_t>(kRows) * kHidden] == kSentinel);
    // Row 0 carries the pending id only: it must differ from the mask row, or
    // the mask assertion above would pass for the wrong reason.
    CHECK(std::memcmp(out.data(), out.data() + kHidden, static_cast<std::size_t>(kHidden) * 2u) != 0);
    std::puts("[PASS 1/9] 16 rows staged: row 0 is the pending token, rows 1..15 are mask_token_id.");
}

void test_bf16_rows_are_bit_identical() {
    const Dflash2Config cfg = published_config();
    EmbeddingTable table = bf16_table(kMaskId);
    std::vector<uint16_t> out = sentinel_rows();
    std::vector<float> scratch;
    std::string err;
    CHECK(dflash2_stage_draft_embedding_rows(cfg, table.src, 3, out.data(), kRows, scratch, err));
    for (int row = 0; row < kRows; ++row)
        CHECK(row_matches(out, row, bf16_row(table, row == 0 ? 3 : kMaskId)));
    std::puts("[PASS 2/9] BF16 rows copy verbatim: bit identical to the table rows, no re-rounding.");
}

void test_non_bf16_rounds_once() {
    const Dflash2Config cfg = published_config();
    std::vector<float> f32(static_cast<std::size_t>(kMaskId + 1) * kHidden, 0.0f);
    for (int r = 0; r <= kMaskId; ++r) {
        for (int c = 0; c < kHidden; ++c) {
            // (c % 3) * 1e-5 is not BF16-representable, so the single RN rounding
            // the helper performs is observable against the raw F32 table.
            f32[static_cast<std::size_t>(r) * kHidden + static_cast<std::size_t>(c)] =
                static_cast<float>(r) * 0.5f + static_cast<float>(c % 512) * 0.001953125f +
                static_cast<float>(c % 3) * 1.0e-5f;
        }
        // Independent numeric anchors: literal F32 bit patterns with literal
        // expected BF16 results below, so this section does not trust any
        // reimplementation of the rounding rule. Two exact ties (only RN-even
        // gets both right), one value where truncation differs, one just past a
        // grid step, and both NaN signs.
        float* row = f32.data() + static_cast<std::size_t>(r) * kHidden;
        row[0] = f32_bits(0x3F802000u);  // 1 + 1/1024   -> 0x3F80
        row[1] = f32_bits(0x3F808000u);  // 1 + 1/256    -> 0x3F80 (tie to even)
        row[2] = f32_bits(0x3F818000u);  // 1 + 3/256    -> 0x3F82 (tie to even)
        row[3] = f32_bits(0x3F80FFC0u);  // 1.0078048    -> 0x3F81 (truncation gives 0x3F80)
        row[4] = f32_bits(0x7FC00000u);  // quiet NaN    -> 0x7FC0
        row[5] = f32_bits(0xFFC00000u);  // -quiet NaN   -> 0xFFC0
    }
    const uint16_t kAnchors[6] = {0x3F80u, 0x3F80u, 0x3F82u, 0x3F81u, 0x7FC0u, 0xFFC0u};
    std::vector<float> scratch(static_cast<std::size_t>(kHidden), 0.0f);
    std::vector<uint16_t> out = sentinel_rows();
    std::string err;
    CHECK(dflash2_stage_draft_embedding_rows(cfg, f32_table(f32), 5, out.data(), kRows, scratch, err));
    CHECK(err.empty());
    for (int row = 0; row < kRows; ++row) {
        const float* want = f32.data() + static_cast<std::size_t>(row == 0 ? 5 : kMaskId) * kHidden;
        const uint16_t* got = out.data() + static_cast<std::size_t>(row) * kHidden;
        bool rounded = true;
        for (int c = 0; c < kHidden; ++c) {
            const uint16_t anchor = c < 6 ? kAnchors[c] : nc_dq::f32_to_bf16_rn(want[c]);
            if (got[c] != anchor) rounded = false;
        }
        CHECK(rounded);
        CHECK(std::memcmp(got, want, static_cast<std::size_t>(kHidden) * 2u) != 0);
    }
    std::puts("[PASS 3/9] non-BF16 rows dequantize to F32 and round once (RN-even, NaN quieted) to BF16.");
}

void test_f16_and_quantized_tables() {
    const Dflash2Config cfg = published_config();
    std::vector<float> scratch(static_cast<std::size_t>(kHidden), 0.0f);
    std::vector<uint16_t> out = sentinel_rows();
    std::string err;

    // F16 table of values in [1, 2) on a 1/1024 grid: exact in F16, so the
    // staged rows are the single BF16 rounding of an exactly known input. Only
    // every eighth of these values is also BF16-exact, so the two literal
    // expectations below pin one value that survives and one that carries.
    const std::size_t f16_row_bytes = nc_qtype_row_bytes(NcQuantType::F16, (int64_t)kHidden);
    std::vector<uint8_t> f16(static_cast<std::size_t>(kMaskId + 1) * f16_row_bytes, 0);
    for (int r = 0; r <= kMaskId; ++r) {
        uint8_t* row = f16.data() + static_cast<std::size_t>(r) * f16_row_bytes;
        for (int c = 0; c < kHidden; ++c) {
            const uint16_t h = f16_unit_interval(c);
            std::memcpy(row + 2u * static_cast<std::size_t>(c), &h, 2);
        }
    }
    Dflash2EmbeddingSource f16src;
    f16src.raw = f16.data();
    f16src.row_bytes = f16_row_bytes;
    f16src.vocab_size = kVocab;
    f16src.hidden_size = kHidden;
    f16src.qtype = NcQuantType::F16;
    CHECK(dflash2_stage_draft_embedding_rows(cfg, f16src, 1, out.data(), kRows, scratch, err));
    CHECK(err.empty());
    CHECK(out[0] == 0x3F80u);  // 1.0 is BF16-exact
    CHECK(out[static_cast<std::size_t>(kHidden) - 1u] == 0x4000u);  // 1 + 1023/1024 carries

    // Q8_0 table with block delta 1.0 and zero quants: dequant yields a dense
    // zero row through the shared k-quant/8-bit dequant path.
    const std::size_t q8_row_bytes = nc_qtype_row_bytes(NcQuantType::Q8_0, (int64_t)kHidden);
    std::vector<uint8_t> q8(static_cast<std::size_t>(kMaskId + 1) * q8_row_bytes, 0);
    for (int r = 0; r <= kMaskId; ++r) {
        for (std::size_t b = 0; b < q8_row_bytes / 34u; ++b) {
            uint8_t* blk = q8.data() + static_cast<std::size_t>(r) * q8_row_bytes + b * 34u;
            blk[0] = 0x00;  // fp16 delta 1.0 (0x3c00, little endian)
            blk[1] = 0x3c;
        }
    }
    Dflash2EmbeddingSource q8src;
    q8src.raw = q8.data();
    q8src.row_bytes = q8_row_bytes;
    q8src.vocab_size = kVocab;
    q8src.hidden_size = kHidden;
    q8src.qtype = NcQuantType::Q8_0;
    std::vector<uint16_t> q8out = sentinel_rows();
    CHECK(dflash2_stage_draft_embedding_rows(cfg, q8src, 2, q8out.data(), kRows, scratch, err));
    CHECK(err.empty());
    bool all_zero = true;
    for (int i = 0; i < kRows * kHidden; ++i)
        if (q8out[static_cast<std::size_t>(i)] != 0u) all_zero = false;
    CHECK(all_zero);
    std::puts("[PASS 4/9] F16 and Q8_0 tables stage through the shared gather (dequant + single RN BF16).");
}

void test_capacity_rejections() {
    const Dflash2Config cfg = published_config();
    EmbeddingTable table = bf16_table(kMaskId);
    std::vector<float> scratch;
    std::vector<uint16_t> out = sentinel_rows();

    expect_reject("null output", cfg, table.src, 1, nullptr, kRows, scratch, "output is null");
    expect_reject("short row capacity", cfg, table.src, 1, out.data(), kRows - 1u, scratch,
                  "row capacity");
    expect_reject("zero row capacity", cfg, table.src, 1, out.data(), 0u, scratch, "row capacity");
    CHECK(all_sentinel(out));
    std::puts("[PASS 5/9] null output and short row capacity are rejected before any write.");
}

void test_qtype_and_table_shape_rejections() {
    const Dflash2Config cfg = published_config();
    EmbeddingTable table = bf16_table(kMaskId);
    std::vector<float> scratch;
    std::vector<uint16_t> out = sentinel_rows();

    {
        auto src = table.src;
        src.qtype = NcQuantType::MXFP4_OCP;
        expect_reject("unsupported qtype", cfg, src, 1, out.data(), kRows, scratch,
                      "unsupported embedding dtype");
    }
    {
        auto src = table.src;
        src.qtype = NcQuantType::S4_K;
        expect_reject("unsupported strata k qtype", cfg, src, 1, out.data(), kRows, scratch,
                      "unsupported embedding dtype");
    }
    {
        auto src = table.src;
        src.row_bytes -= 2u;
        expect_reject("row size mismatch", cfg, src, 1, out.data(), kRows, scratch, "row size");
    }
    {
        auto src = table.src;
        src.hidden_size = kHidden - 1;
        expect_reject("hidden mismatch", cfg, src, 1, out.data(), kRows, scratch, "hidden size");
    }
    {
        auto src = table.src;
        src.vocab_size = kVocab / 2;
        expect_reject("vocab mismatch", cfg, src, 1, out.data(), kRows, scratch, "vocabulary");
    }
    {
        auto src = table.src;
        src.raw = nullptr;
        expect_reject("null table", cfg, src, 1, out.data(), kRows, scratch, "table is null");
    }
    {
        Dflash2Config bad = cfg;
        bad.block_size = 32;
        expect_reject("block size", bad, table.src, 1, out.data(), kRows, scratch,
                      "unsupported block_size");
    }
    {
        Dflash2Config bad = cfg;
        bad.hidden_size = 2048;
        expect_reject("config geometry", bad, table.src, 1, out.data(), kRows, scratch,
                      "unsupported hidden_size");
    }
    CHECK(all_sentinel(out));
    std::puts("[PASS 6/9] unsupported qtype, row size, table shape, null table and config geometry fail closed.");
}

void test_token_policy_and_aliasing() {
    const Dflash2Config cfg = published_config();
    EmbeddingTable table = bf16_table(kMaskId);
    std::vector<float> scratch;
    std::vector<uint16_t> out = sentinel_rows();

    expect_reject("pending below range", cfg, table.src, -1, out.data(), kRows, scratch,
                  "pending token id");
    expect_reject("pending at vocab", cfg, table.src, kVocab, out.data(), kRows, scratch,
                  "pending token id");
    {
        Dflash2Config bad = cfg;
        bad.mask_token_id = -1;
        expect_reject("mask below range", bad, table.src, 1, out.data(), kRows, scratch, "mask token id");
        bad.mask_token_id = kVocab;
        expect_reject("mask at vocab", bad, table.src, 1, out.data(), kRows, scratch, "mask token id");
        // 0 is Dflash2Config::mask_token_id's default and is in range, so only the
        // supported-id check can reject it; without it row 1..15 would silently
        // stage table row 0 instead of the mask row.
        bad.mask_token_id = 0;
        expect_reject("unsupported mask id", bad, table.src, 1, out.data(), kRows, scratch,
                      "unsupported mask token id");
        bad.mask_token_id = kMaskId - 1;  // in range and adjacent, still unsupported
        expect_reject("adjacent unsupported mask id", bad, table.src, 1, out.data(), kRows, scratch,
                      "unsupported mask token id");
        bad.mask_token_id = kMaskId + 1;
        expect_reject("adjacent unsupported mask id above", bad, table.src, 1, out.data(), kRows,
                      scratch, "unsupported mask token id");
    }
    CHECK(all_sentinel(out));

    // pending == mask collapses the two accessed rows into one and must still
    // stage 16 identical rows.
    {
        std::vector<uint16_t> same = sentinel_rows();
        std::string err;
        CHECK(dflash2_stage_draft_embedding_rows(cfg, table.src, kMaskId, same.data(), kRows,
                                                 scratch, err));
        CHECK(err.empty());
        for (int row = 0; row < kRows; ++row) CHECK(row_matches(same, row, bf16_row(table, kMaskId)));
    }

    // Staged rows aliasing the F32 scratch, with a separate table so only the
    // scratch check can fire. The table is a full kMaskId+1 rows long so the
    // accessed mask row stays inside the allocation.
    {
        std::vector<float> alias_scratch(static_cast<std::size_t>(kRows) * kHidden, 0.0f);
        std::vector<float> other_table(static_cast<std::size_t>(kMaskId + 1) * kHidden, 0.0f);
        expect_reject("output/scratch overlap", cfg, f32_table(other_table), 0,
                      reinterpret_cast<uint16_t*>(alias_scratch.data()), kRows, alias_scratch,
                      "f32 scratch overlap");
    }
    // Aliasing exactly one of the two accessed rows, proving the check covers
    // the real rows instead of one coarse bounding extent. One buffer holds the
    // table rows 0..999 (mask_token_id is 999, so the table must be that long)
    // followed by kControlRows rows of slack. Table row k therefore sits at buf
    // row k, and the staged block starts at whichever buf row a case selects.
    {
        constexpr std::size_t kHiddenZ = static_cast<std::size_t>(kHidden);
        constexpr std::size_t kTableRows = static_cast<std::size_t>(kMaskId) + 1u;
        constexpr std::size_t kControlRows = static_cast<std::size_t>(kRows) + 1u;
        std::vector<uint16_t> buf((kTableRows + kControlRows) * kHiddenZ, 0);
        for (std::size_t i = 0; i < buf.size(); ++i)
            buf[i] = bf16_pattern(static_cast<int>(i / kHiddenZ), static_cast<int>(i % kHiddenZ));
        Dflash2EmbeddingSource src = table.src;
        src.raw = reinterpret_cast<const uint8_t*>(buf.data());
        const auto at_row = [&](std::size_t row) { return buf.data() + row * kHiddenZ; };

        // Control: the staged block sits entirely after the table, so the same
        // buffer stages cleanly and the rejections below come from the overlap.
        {
            const std::vector<uint16_t> original = buf;
            uint16_t* staged = at_row(kTableRows);
            std::string err;
            CHECK(dflash2_stage_draft_embedding_rows(cfg, src, 1, staged, kRows, scratch, err));
            CHECK(err.empty());
            CHECK(std::memcmp(staged, at_row(1), kHiddenZ * 2u) == 0);
            for (int row = 1; row < kRows; ++row)
                CHECK(std::memcmp(staged + static_cast<std::size_t>(row) * kHiddenZ,
                                  at_row(kMaskId), kHiddenZ * 2u) == 0);
            buf = original;
        }
        // Pending row 0 aliases staged row 0; the mask row (999) is outside the
        // staged block, so only the pending row can trigger the rejection.
        {
            const std::vector<uint16_t> original = buf;
            expect_reject("pending row overlap only", cfg, src, 0, at_row(0), kRows, scratch,
                          "accessed embedding table rows overlap");
            CHECK(buf == original);
        }
        // The mask row 999 aliases the last staged row while pending row 0 is
        // outside the staged block, so only the mask row can trigger it.
        {
            constexpr std::size_t kStagedStart = static_cast<std::size_t>(kMaskId) - (kRows - 1);
            const std::vector<uint16_t> original = buf;
            expect_reject("mask row overlap only", cfg, src, 0, at_row(kStagedStart), kRows, scratch,
                          "accessed embedding table rows overlap");
            CHECK(buf == original);
        }
    }
    // F32 scratch aliasing the two accessed table rows: one allocation is both
    // the Q8_0 table and the scratch, sized to hold the mask row.
    {
        const std::size_t q8_row_bytes =
            nc_qtype_row_bytes(NcQuantType::Q8_0, static_cast<int64_t>(kHidden));
        const std::size_t q8_table_bytes = static_cast<std::size_t>(kMaskId + 1) * q8_row_bytes;
        std::vector<float> alias_scratch(q8_table_bytes / sizeof(float) + kHidden, 0.0f);
        auto src = table.src;
        src.qtype = NcQuantType::Q8_0;
        src.row_bytes = q8_row_bytes;
        src.raw = reinterpret_cast<const uint8_t*>(alias_scratch.data());
        std::vector<uint16_t> alias_out = sentinel_rows();
        expect_reject("scratch/table overlap", cfg, src, 0, alias_out.data(), kRows, alias_scratch,
                      "accessed embedding table rows overlap");
        CHECK(all_sentinel(alias_out));
    }
    std::puts("[PASS 7/9] ids: range and supported 999 enforced, never clamped; alias cases 1-row precise.");
}

void test_scratch_capacity_and_allocation_free() {
    const Dflash2Config cfg = published_config();
    std::vector<uint16_t> out = sentinel_rows();
    std::string err;

    std::vector<float> f32(static_cast<std::size_t>(kMaskId + 1) * kHidden, 0.0f);
    const Dflash2EmbeddingSource src = f32_table(f32);
    {
        std::vector<float> too_small(static_cast<std::size_t>(kHidden) - 1u, 0.0f);
        expect_reject("short scratch", cfg, src, 1, out.data(), kRows, too_small, "f32 scratch holds");
        CHECK(all_sentinel(out));
    }

    // A pre-sized scratch must not be resized by the call. Size == hidden is the
    // exact lower bound, so it is checked first with capacity pinned to size.
    {
        std::vector<float> exact(static_cast<std::size_t>(kHidden), 0.0f);
        exact.shrink_to_fit();
        const float* before = exact.data();
        const std::size_t capacity_before = exact.capacity();
        CHECK(dflash2_stage_draft_embedding_rows(cfg, src, 4, out.data(), kRows, exact, err));
        CHECK(err.empty());
        CHECK(exact.size() == static_cast<std::size_t>(kHidden));
        CHECK(exact.data() == before);
        CHECK(exact.capacity() == capacity_before);
    }
    std::vector<float> scratch(static_cast<std::size_t>(kHidden) + 512u, 0.0f);
    const float* before = scratch.data();
    const std::size_t capacity_before = scratch.capacity();
    CHECK(dflash2_stage_draft_embedding_rows(cfg, src, 4, out.data(), kRows, scratch, err));
    CHECK(err.empty());
    CHECK(scratch.data() == before);
    CHECK(scratch.capacity() == capacity_before);
    CHECK(scratch.size() == static_cast<std::size_t>(kHidden) + 512u);

    // BF16 never touches the scratch, so an empty one is accepted.
    EmbeddingTable table = bf16_table(kMaskId);
    std::vector<float> empty;
    CHECK(dflash2_stage_draft_embedding_rows(cfg, table.src, 1, out.data(), kRows, empty, err));
    CHECK(err.empty());
    CHECK(empty.empty());
    std::puts("[PASS 8/9] scratch capacity is enforced and a pre-sized scratch is never resized.");
}


// The staged rows are exactly what the only consumer accepts: 16 rows of
// hidden_size BF16 values that do not overlap its weight, resid or out buffers.
// The pinned kernel's resid output is the raw widened F32 copy of those rows, so
// that is the value this check compares.
void test_staged_rows_feed_embed_norm() {
    const Dflash2Config cfg = published_config();
    EmbeddingTable table = bf16_table(kMaskId);
    std::vector<uint16_t> staged = sentinel_rows();
    std::vector<float> scratch;
    std::string err;
    CHECK(dflash2_stage_draft_embedding_rows(cfg, table.src, 6, staged.data(), kRows, scratch, err));
    CHECK(err.empty());

    std::vector<uint16_t> unit_weight(static_cast<std::size_t>(kHidden), 0x3f80u);  // BF16 1.0
    std::vector<float> resid(static_cast<std::size_t>(kRows) * kHidden, 0.0f);
    std::vector<uint16_t> normed(static_cast<std::size_t>(kRows) * kHidden, kSentinel);
    CHECK(nc_dflash2_draft_embed_norm(staged.data(), unit_weight.data(), resid.data(),
                                      normed.data(), kRows, kHidden, cfg.rms_norm_eps));
    for (int i = 0; i < kRows * kHidden; ++i)
        CHECK(resid[static_cast<std::size_t>(i)] ==
              nc_dflash2_draft_bf16_to_f32(staged[static_cast<std::size_t>(i)]));
    std::puts("[PASS 9/9] the staged 16 rows are accepted by nc_dflash2_draft_embed_norm, whose resid is their exact F32 widening.");
}
} // namespace

int main() {
    test_pending_and_mask_rows();
    test_bf16_rows_are_bit_identical();
    test_non_bf16_rounds_once();
    test_f16_and_quantized_tables();
    test_capacity_rejections();
    test_qtype_and_table_shape_rejections();
    test_token_policy_and_aliasing();
    test_scratch_capacity_and_allocation_free();
    test_staged_rows_feed_embed_norm();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILURES: %d\n", g_failures);
        return 1;
    }
    std::puts("PASS: test_dflash2_embed_stage");
    return 0;
}