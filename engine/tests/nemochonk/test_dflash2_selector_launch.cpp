// engine/tests/nemochonk/test_dflash2_selector_launch.cpp
//
// Host-only (CUDA-free) checks for the standalone full-vocabulary linear DFlash2
// selector composition (part -> join -> walk): pinned argument derivation,
// caller-plan cross-check, fail-closed validation and the documented seq
// in-place semantics. The composition launcher itself is device-only; this test
// validates the shared host adapter that both the device wrapper and this test
// call, then runs the existing host reference primitives with exactly the
// validated argument values.
// =============================================================================

#include "strata/nemochonk/nc_dflash2_selector_launch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

constexpr uintptr_t kLogitsBase = 0x1000000000ULL;
constexpr uintptr_t kPvalBase = 0x1001000000ULL;
constexpr uintptr_t kPidBase = 0x1002000000ULL;
constexpr uintptr_t kTvalBase = 0x1003000000ULL;
constexpr uintptr_t kTidBase = 0x1004000000ULL;
constexpr uintptr_t kHidBase = 0x1005000000ULL;
constexpr uintptr_t kSeqBase = 0x1006000000ULL;
constexpr uintptr_t kProbsBase = 0x1007000000ULL;
constexpr uintptr_t kSlabBase = 0x2000000000ULL;
constexpr uint64_t kSlabBytes = 0x20000000ULL;

uint8_t* fake_ptr(uintptr_t p) { return reinterpret_cast<uint8_t*>(p); }
const void* fake_cptr(uintptr_t p) { return reinterpret_cast<const void*>(p); }

Dflash2Config published_config() {
    Dflash2Config c;
    c.tap_mode = Dflash2TapMode::BlockReadout;
    c.block_size = 16;
    c.conv_group_size = 16;
    c.conv_kernel_size = 4;
    c.mask_token_id = 999;
    c.selector_rank = 256;
    c.selector_top_k = 32;
    for (int v : nc_dflash2_target_taps) c.target_layer_ids.push_back(v);
    c.num_target_layers = 40;
    c.hidden_size = 3072;
    c.intermediate_size = 12288;
    c.num_attention_heads = 24;
    c.num_key_value_heads = 8;
    c.head_dim = 128;
    c.num_hidden_layers = 5;
    c.vocab_size = 262144;
    c.draft_vocab_size = 262144;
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

Dflash2BufferPlan published_plan(uint64_t predecessor_offset, uint64_t successor_offset,
                               bool seq_probs_device_local = false) {
    (void)predecessor_offset;
    (void)successor_offset;
    Dflash2Config cfg = published_config();
    Dflash2BufferPlanOptions opts;
    opts.max_tap_rows = 1024;
    opts.seq_probs_device_local = seq_probs_device_local;
    Dflash2BufferPlan plan;
    std::string err;
    const bool ok = dflash2_buffer_plan(cfg, opts, plan, err);
    CHECK(ok);
    if (!ok) std::fprintf(stderr, "buffer plan error: %s\n", err.c_str());
    return plan;
}

Dflash2SelectorCodebookActuals valid_codebooks(uint64_t pred_off, uint64_t succ_off) {
    Dflash2SelectorCodebookActuals c;
    c.slab = fake_cptr(kSlabBase);
    c.slab_bytes = kSlabBytes;
    c.predecessor = fake_cptr(kSlabBase + pred_off);
    c.successor = fake_cptr(kSlabBase + succ_off);
    return c;
}

Dflash2SelectorBufferActuals valid_buffers() {
    Dflash2SelectorBufferActuals b;
    b.logits = fake_cptr(kLogitsBase);
    b.logits_bytes = nc_dflash2_selector_linear_logits_bytes;
    b.pvals = fake_ptr(kPvalBase);
    b.pvals_bytes = nc_dflash2_selector_linear_part_bytes;
    b.pids = fake_ptr(kPidBase);
    b.pids_bytes = nc_dflash2_selector_linear_part_bytes;
    b.tvals = fake_ptr(kTvalBase);
    b.tvals_bytes = nc_dflash2_selector_linear_top_bytes;
    b.tids = fake_ptr(kTidBase);
    b.tids_bytes = nc_dflash2_selector_linear_top_bytes;
    b.hid = fake_cptr(kHidBase);
    b.hid_bytes = nc_dflash2_selector_linear_hid_bytes;
    b.seq = fake_ptr(kSeqBase);
    b.seq_bytes = nc_dflash2_selector_linear_seq_bytes;
    b.probs = fake_ptr(kProbsBase);
    b.probs_bytes = nc_dflash2_selector_linear_probs_bytes;
    return b;
}

Dflash2SelectorLaunchArgs sentinel() {
    Dflash2SelectorLaunchArgs a;
    a.logits = fake_cptr(0x11ULL);
    a.logits_bytes = 12;
    a.pvals = fake_ptr(0x13ULL);
    a.pvals_bytes = 14;
    a.pids = fake_ptr(0x15ULL);
    a.pids_bytes = 16;
    a.tvals = fake_ptr(0x17ULL);
    a.tvals_bytes = 18;
    a.tids = fake_ptr(0x19ULL);
    a.tids_bytes = 20;
    a.hid = fake_cptr(0x21ULL);
    a.hid_bytes = 22;
    a.predecessor = fake_cptr(0x23ULL);
    a.predecessor_bytes = 24;
    a.successor = fake_cptr(0x25ULL);
    a.successor_bytes = 26;
    a.seq = fake_ptr(0x27ULL);
    a.seq_bytes = 28;
    a.probs = fake_ptr(0x29ULL);
    a.probs_bytes = 30;
    a.slots = 31;
    a.rank = 32;
    a.top_k = 33;
    a.vocab = 34;
    a.chunks = 35;
    a.softcap = -1.0f;
    a.inv_t = -2.0f;
    a.plan.slots = 36;
    a.plan.codebook_bytes = 37;
    a.plan.part_grid_x = 38;
    return a;
}

bool same_sentinel(const Dflash2SelectorLaunchArgs& a) {
    const Dflash2SelectorLaunchArgs s = sentinel();
    return a.logits == s.logits && a.logits_bytes == s.logits_bytes &&
           a.pvals == s.pvals && a.pvals_bytes == s.pvals_bytes &&
           a.pids == s.pids && a.pids_bytes == s.pids_bytes &&
           a.tvals == s.tvals && a.tvals_bytes == s.tvals_bytes &&
           a.tids == s.tids && a.tids_bytes == s.tids_bytes &&
           a.hid == s.hid && a.hid_bytes == s.hid_bytes &&
           a.predecessor == s.predecessor &&
           a.predecessor_bytes == s.predecessor_bytes &&
           a.successor == s.successor &&
           a.successor_bytes == s.successor_bytes &&
           a.seq == s.seq && a.seq_bytes == s.seq_bytes &&
           a.probs == s.probs && a.probs_bytes == s.probs_bytes &&
           a.slots == s.slots && a.rank == s.rank && a.top_k == s.top_k &&
           a.vocab == s.vocab && a.chunks == s.chunks &&
           a.softcap == s.softcap && a.inv_t == s.inv_t &&
           a.plan.slots == s.plan.slots &&
           a.plan.codebook_bytes == s.plan.codebook_bytes &&
           a.plan.part_grid_x == s.plan.part_grid_x;
}

bool same_ptrs(const Dflash2SelectorLaunchArgs& a, const Dflash2SelectorBufferActuals& b,
              const Dflash2SelectorCodebookActuals& c) {
    return a.logits == b.logits && a.pvals == b.pvals && a.pids == b.pids &&
           a.tvals == b.tvals && a.tids == b.tids && a.hid == b.hid &&
           a.seq == b.seq && a.probs == b.probs && a.predecessor == c.predecessor &&
           a.successor == c.successor;
}

bool expect_reject(const char* what, const Dflash2Config& cfg, const Dflash2BufferPlan& plan,
                   const Dflash2SelectorCodebookActuals& codebooks,
                   const Dflash2SelectorBufferActuals& buffers, float inv_t,
                   const char* needle) {
    Dflash2SelectorLaunchArgs args = sentinel();
    std::string e;
    if (dflash2_selector_launch_args(cfg, plan, codebooks, buffers, inv_t, args, e)) {
        std::fprintf(stderr, "FAIL %s: accepted, want rejection\n", what);
        ++g_failures;
        return false;
    }
    if (e.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n", what, e.c_str(), needle);
        ++g_failures;
    }
    if (!same_sentinel(args)) {
        std::fprintf(stderr, "FAIL %s: launch args mutated on rejection\n", what);
        ++g_failures;
    }
    return true;
}

void manifest_offsets(uint64_t& pred, uint64_t& succ) {
    Dflash2Config cfg = published_config();
    Dflash2WeightPlan plan;
    std::string err;
    CHECK(dflash2_weight_plan_build(cfg, plan, err));
    pred = 0;
    succ = 0;
    for (const Dflash2WeightEntry& e : plan.entries) {
        if (e.name == "candidate_selector.predecessor_codebook") pred = e.byte_offset;
        if (e.name == "candidate_selector.successor_codebook") succ = e.byte_offset;
    }
}

void test_pinned_arguments() {
    uint64_t pred_off = 0;
    uint64_t succ_off = 0;
    manifest_offsets(pred_off, succ_off);
    // Published slab layout: hproj [256,3072] at 94371840, then the two
    // [262144,256] codebooks at 256-byte aligned offsets.
    CHECK(pred_off == 95944704ULL);
    CHECK(succ_off == 230162432ULL);

    const Dflash2Config cfg = published_config();
    const Dflash2BufferPlan plan = published_plan(pred_off, succ_off);
    const Dflash2SelectorCodebookActuals codebooks = valid_codebooks(pred_off, succ_off);
    const Dflash2SelectorBufferActuals buffers = valid_buffers();

    Dflash2SelectorLaunchArgs args;
    std::string err;
    CHECK(dflash2_selector_launch_args(cfg, plan, codebooks, buffers, 1.0f, args, err));
    CHECK(err.empty());
    CHECK(same_ptrs(args, buffers, codebooks));

    CHECK(args.slots == 15);
    CHECK(args.rank == 256);
    CHECK(args.top_k == 32);
    CHECK(args.vocab == 262144);
    CHECK(args.chunks == 128);
    CHECK(args.plan.logits_bytes == 7864320ULL);
    CHECK(args.plan.pvals_bytes == 245760ULL);
    CHECK(args.plan.pids_bytes == 245760ULL);
    CHECK(args.plan.tvals_bytes == 1920ULL);
    CHECK(args.plan.tids_bytes == 1920ULL);
    CHECK(args.plan.hid_bytes == 7680ULL);
    CHECK(args.plan.seq_bytes == 64ULL);
    CHECK(args.plan.probs_bytes == 60ULL);
    CHECK(args.plan.seq_write_element_offset == 1ULL);
    CHECK(args.plan.seq_write_elements == 15ULL);
    CHECK(args.plan.codebook_elements == 67108864ULL);
    CHECK(args.plan.codebook_bytes == 134217728ULL);
    CHECK(args.plan.predecessor_slab_byte_offset == pred_off);
    CHECK(args.plan.successor_slab_byte_offset == succ_off);
    CHECK(args.plan.part_grid_x == 128ULL);
    CHECK(args.plan.part_grid_y == 15ULL);
    CHECK(args.plan.part_block_x == 256ULL);
    CHECK(args.plan.join_grid_x == 15ULL);
    CHECK(args.plan.join_block_x == 256ULL);
    CHECK(args.plan.walk_block_x == 32ULL);
    CHECK(args.plan.walk_block_y == 32ULL);
    CHECK(args.plan.softcap == 0.0f);
    CHECK(args.plan.inv_t == 1.0f);
    // softcap is the config value (default 0.0), never a caller argument.
    CHECK(args.softcap == cfg.final_logit_softcapping);

    // The validated composition must satisfy the primitives' host predicates
    // (nc_dflash2_draft.hpp) and the adapter's grid bounds, so an inner launcher
    // (whose device TU keeps its own stricter copies) cannot reject it after
    // part is issued.
    CHECK(dflash2_draft_detail::topk32_part_geometry_ok(args.slots, args.vocab, args.top_k,
                                                       args.chunks));
    CHECK(dflash2_draft_detail::topk32_join_geometry_ok(args.slots, args.top_k, args.chunks));
    CHECK(dflash2_draft_detail::walk_geometry_ok(args.slots, args.rank, args.top_k, args.vocab,
                                                 args.softcap, args.inv_t));
    std::puts("[PASS 1/7] pinned 15/256/32/262144/128 arguments, extents and grids derived.");
}

void test_plan_and_buffer_rejections() {
    uint64_t pred_off = 0;
    uint64_t succ_off = 0;
    manifest_offsets(pred_off, succ_off);
    const Dflash2Config cfg = published_config();
    const Dflash2BufferPlan plan = published_plan(pred_off, succ_off);
    const Dflash2SelectorCodebookActuals codebooks = valid_codebooks(pred_off, succ_off);
    const Dflash2SelectorBufferActuals buffers = valid_buffers();

    {
        Dflash2BufferPlan shortlist = plan;
        shortlist.head_vocab = 32000;
        expect_reject("shortlist plan", cfg, shortlist, codebooks, buffers, 1.0f,
                      "is not the full selector vocabulary 262144");
    }
    {
        Dflash2BufferPlan wrong_chunks = plan;
        wrong_chunks.chunks = 64;
        expect_reject("wrong chunk count", cfg, wrong_chunks, codebooks, buffers, 1.0f,
                      "is not the published selector chunk count 128");
    }
    {
        Dflash2BufferPlan missing = plan;
        for (size_t i = 0; i < missing.entries.size(); ++i) {
            if (missing.entries[i].name == "logits") {
                missing.entries.erase(missing.entries.begin() + (long)i);
                break;
            }
        }
        expect_reject("missing plan entry", cfg, missing, codebooks, buffers, 1.0f,
                      "buffer plan is missing the logits entry");
    }
    {
        Dflash2BufferPlan wrong_bytes = plan;
        for (Dflash2BufferEntry& e : wrong_bytes.entries) {
            if (e.name == "tval") e.bytes -= 4;
        }
        expect_reject("wrong entry bytes", cfg, wrong_bytes, codebooks, buffers, 1.0f,
                      "tval entry is");
    }
    {
        // A pinned device entry stays pinned: seq is the one entry the plan option may move.
        Dflash2BufferPlan wrong_owner = plan;
        for (Dflash2BufferEntry& e : wrong_owner.entries) {
            if (e.name == "hid") e.ownership = Dflash2BufferOwnership::DraftHostMapped;
        }
        expect_reject("wrong ownership", cfg, wrong_owner, codebooks, buffers, 1.0f,
                      "hid entry has the wrong ownership");
    }
    {
        // One device state buffer and one mapped: the pair rule refuses it, both directions.
        Dflash2BufferPlan mixed = plan;
        for (Dflash2BufferEntry& e : mixed.entries) {
            if (e.name == "seq") e.ownership = Dflash2BufferOwnership::DraftDevice;
        }
        expect_reject("seq device, probs mapped", cfg, mixed, codebooks, buffers, 1.0f,
                      "seq and probs entries disagree on ownership");
    }
    {
        Dflash2BufferPlan mixed = plan;
        for (Dflash2BufferEntry& e : mixed.entries) {
            if (e.name == "probs") e.ownership = Dflash2BufferOwnership::DraftDevice;
        }
        expect_reject("probs device, seq mapped", cfg, mixed, codebooks, buffers, 1.0f,
                      "seq and probs entries disagree on ownership");
    }
    {
        Dflash2BufferPlan wrong_align = plan;
        for (Dflash2BufferEntry& e : wrong_align.entries) {
            if (e.name == "hid") e.min_alignment_bytes = 4;
        }
        expect_reject("wrong min alignment", cfg, wrong_align, codebooks, buffers, 1.0f,
                      "hid entry declares the wrong minimum alignment");
    }
    {
        auto b = buffers;
        b.logits = fake_cptr(kLogitsBase + 1ULL);
        expect_reject("misaligned logits", cfg, plan, codebooks, b, 1.0f,
                      "logits pointer is not 2-byte aligned");
    }
    {
        auto b = buffers;
        b.pvals = fake_ptr(kPvalBase + 2ULL);
        expect_reject("misaligned pval", cfg, plan, codebooks, b, 1.0f,
                      "pval pointer is not 4-byte aligned");
    }
    {
        auto b = buffers;
        b.pids_bytes = nc_dflash2_selector_linear_part_bytes - 4ULL;
        expect_reject("short pids capacity", cfg, plan, codebooks, b, 1.0f,
                      "pid capacity 245756 is smaller than required 245760");
    }
    {
        auto b = buffers;
        b.tids = nullptr;
        expect_reject("null tids", cfg, plan, codebooks, b, 1.0f, "tid pointer is null");
    }
    {
        auto b = buffers;
        b.probs = fake_ptr(kSeqBase + 4ULL);
        b.probs_bytes = nc_dflash2_selector_linear_probs_bytes;
        expect_reject("seq aliases probs", cfg, plan, codebooks, b, 1.0f,
                      "seq and probs accessed ranges overlap");
    }
    {
        auto b = buffers;
        b.tvals = fake_ptr(kPvalBase);
        expect_reject("pval aliases tval", cfg, plan, codebooks, b, 1.0f,
                      "pval and tval accessed ranges overlap");
    }
    {
        auto b = buffers;
        b.hid = fake_cptr(kLogitsBase + 1024ULL);
        expect_reject("logits aliases hid", cfg, plan, codebooks, b, 1.0f,
                      "logits and hid accessed ranges overlap");
    }
    {
        auto c = codebooks;
        c.predecessor = fake_cptr(kSlabBase);
        expect_reject("codebook not at manifest offset", cfg, plan, c, buffers, 1.0f,
                      "does not match manifest offset 95944704");
    }
    {
        auto c = codebooks;
        c.slab_bytes = 1024;
        expect_reject("codebook larger than slab", cfg, plan, c, buffers, 1.0f,
                      "predecessor codebook lies outside the declared weight slab");
    }
    {
        auto c = codebooks;
        c.successor = fake_cptr(kLogitsBase);
        expect_reject("codebook outside declared slab", cfg, plan, c, buffers, 1.0f,
                      "successor codebook lies outside the declared weight slab");
    }
    {
        auto c = codebooks;
        c.slab = fake_cptr(kSlabBase + 8ULL);
        expect_reject("misaligned slab", cfg, plan, c, buffers, 1.0f,
                      "weight slab base pointer is not 16-byte aligned");
    }
    {
        auto c = codebooks;
        c.predecessor = nullptr;
        expect_reject("null predecessor", cfg, plan, c, buffers, 1.0f,
                      "predecessor codebook pointer is null");
    }
    std::puts("[PASS 2/7] plan cross-check, buffer geometry, aliasing and codebook placement reject.");
}

void test_state_plan_option() {
    uint64_t pred_off = 0;
    uint64_t succ_off = 0;
    manifest_offsets(pred_off, succ_off);
    const Dflash2Config cfg = published_config();
    const Dflash2SelectorCodebookActuals codebooks = valid_codebooks(pred_off, succ_off);
    const Dflash2SelectorBufferActuals buffers = valid_buffers();

    // Both mapped (the published plan) and both device-local (the opt-in) are accepted, through
    // all three dispatches, because the state buffers are the same extents either way.
    for (bool device_local : {false, true}) {
        const Dflash2BufferPlan state_plan =
            published_plan(pred_off, succ_off, device_local);
        const Dflash2BufferEntry* seq_e = dflash2_selector_detail::find_entry(state_plan, "seq");
        const Dflash2BufferEntry* probs_e =
            dflash2_selector_detail::find_entry(state_plan, "probs");
        CHECK(seq_e != nullptr && probs_e != nullptr);
        const Dflash2BufferOwnership want = device_local
            ? Dflash2BufferOwnership::DraftDevice
            : Dflash2BufferOwnership::DraftHostMapped;
        if (seq_e) CHECK(seq_e->ownership == want);
        if (probs_e) CHECK(probs_e->ownership == want);
        if (seq_e) CHECK(seq_e->min_alignment_bytes == 4ULL);
        if (probs_e) CHECK(probs_e->min_alignment_bytes == 4ULL);
        if (seq_e) {
            CHECK(seq_e->allocation_alignment_bytes ==
                  (device_local ? nc_dflash2_buffer_device_alignment_bytes
                                : nc_dflash2_buffer_host_alignment_bytes));
        }
        Dflash2SelectorLaunchArgs args = sentinel();
        std::string e;
        const bool ok =
            dflash2_selector_launch_args(cfg, state_plan, codebooks, buffers, 1.0f, args, e);
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "FAIL state plan (device_local=%d): %s\n",
                              (int)device_local, e.c_str());
        CHECK(args.seq == buffers.seq && args.seq_bytes == nc_dflash2_selector_linear_seq_bytes);
        CHECK(args.probs == buffers.probs &&
              args.probs_bytes == nc_dflash2_selector_linear_probs_bytes);
    }
    std::puts("[PASS 3/7] plan-listed seq/probs state keeps the selector extents and pointer identities as a pair, mapped or device-local.");
}

void test_pinned_primitive_predicate_cross_check() {
    // The adapter must reject anything the inner primitives would reject: the
    // header predicates plus the grid bounds the device TU adds. A composition
    // then never issues part and fails in join or walk.
    uint64_t pred_off = 0;
    uint64_t succ_off = 0;
    manifest_offsets(pred_off, succ_off);
    const Dflash2Config cfg = published_config();
    const Dflash2BufferPlan plan = published_plan(pred_off, succ_off);
    const Dflash2SelectorCodebookActuals codebooks = valid_codebooks(pred_off, succ_off);
    const Dflash2SelectorBufferActuals buffers = valid_buffers();
    CHECK(!dflash2_draft_detail::topk32_join_geometry_ok(15, 32, 129));
    CHECK(!dflash2_draft_detail::topk32_part_geometry_ok(15, 262144, 32, 127));
    CHECK(!dflash2_draft_detail::walk_geometry_ok(15, 128, 32, 262144, 0.0f, 1.0f));
    CHECK(!dflash2_draft_detail::walk_geometry_ok(15, 256, 64, 262144, 0.0f, 1.0f));
    CHECK(!dflash2_draft_detail::walk_geometry_ok(15, 256, 32, 262144, -1.0f, 1.0f));
    CHECK(!dflash2_draft_detail::walk_geometry_ok(15, 256, 32, 262144, 0.0f, 0.0f));
    CHECK(!dflash2_draft_detail::topk32_part_geometry_ok(0, 262144, 32, 128));
    CHECK(!dflash2_draft_detail::topk32_join_geometry_ok(15, 32, 0));

    // The header predicates have no grid bounds; the device TU adds them. The
    // adapter's grid_limits_ok repeats those exact bounds (part: slots <= 65535
    // and chunks <= 2^31-1; join: slots <= 2^31-1), so this is the superset
    // check that matters, and the composed run is at the pinned 15/128 point.
    CHECK(dflash2_selector_detail::grid_limits_ok(15, 128));
    CHECK(!dflash2_selector_detail::grid_limits_ok(0, 128));
    CHECK(!dflash2_selector_detail::grid_limits_ok(15, 0));
    CHECK(!dflash2_selector_detail::grid_limits_ok(65536, 128));
    CHECK(dflash2_selector_detail::grid_limits_ok(65535, 128));
    CHECK(!dflash2_selector_detail::grid_limits_ok(15, 2147483648LL));
    CHECK(dflash2_selector_detail::grid_limits_ok(15, 2147483647LL));

    Dflash2SelectorLaunchArgs args;
    std::string err;
    CHECK(dflash2_selector_launch_args(cfg, plan, codebooks, buffers, 1.0f, args, err));
    CHECK((uint64_t)args.chunks * (uint64_t)args.top_k == nc_dflash2_selector_join_capacity);
    CHECK(dflash2_selector_detail::grid_limits_ok(args.slots, args.chunks));
    std::puts("[PASS 4/7] join/part/walk capacity predicates and grid bounds are enforced before any dispatch.");
}

void test_parameter_rejections() {
    uint64_t pred_off = 0;
    uint64_t succ_off = 0;
    manifest_offsets(pred_off, succ_off);
    const Dflash2Config cfg = published_config();
    const Dflash2BufferPlan plan = published_plan(pred_off, succ_off);
    const Dflash2SelectorCodebookActuals codebooks = valid_codebooks(pred_off, succ_off);
    const Dflash2SelectorBufferActuals buffers = valid_buffers();

    // softcap is not a caller choice: it comes from cfg.final_logit_softcapping,
    // which the geometry validator pins to the published 0.0.
    {
        Dflash2Config bad = cfg;
        bad.final_logit_softcapping = -1.0f;
        expect_reject("negative config softcap", bad, plan, codebooks, buffers, 1.0f,
                      "unsupported final_logit_softcapping");
    }
    {
        Dflash2Config bad = cfg;
        bad.final_logit_softcapping = 30.0f;
        expect_reject("non-zero config softcap", bad, plan, codebooks, buffers, 1.0f,
                      "unsupported final_logit_softcapping");
    }
    {
        Dflash2Config bad = cfg;
        bad.final_logit_softcapping = std::numeric_limits<float>::quiet_NaN();
        expect_reject("nan config softcap", bad, plan, codebooks, buffers, 1.0f,
                      "unsupported final_logit_softcapping");
    }
    {
        Dflash2Config bad = cfg;
        bad.final_logit_softcapping = std::numeric_limits<float>::denorm_min();
        expect_reject("subnormal config softcap", bad, plan, codebooks, buffers, 1.0f,
                      "unsupported final_logit_softcapping");
    }
    expect_reject("zero inv_t", cfg, plan, codebooks, buffers, 0.0f,
                  "inv_t must be finite and > 0");
    expect_reject("nan inv_t", cfg, plan, codebooks, buffers,
                  std::numeric_limits<float>::quiet_NaN(), "inv_t must be finite and > 0");

    // The published 0.0 softcap and a subnormal inv_t are accepted: the pinned
    // kernels impose no subnormal restriction on inv_t, and softcap stays 0.0.
    Dflash2SelectorLaunchArgs args;
    std::string err;
    const float tiny = std::numeric_limits<float>::denorm_min();
    CHECK(dflash2_selector_launch_args(cfg, plan, codebooks, buffers, tiny, args, err));
    CHECK(args.softcap == 0.0f);
    CHECK(args.inv_t == tiny);

    {
        Dflash2Config bad = cfg;
        bad.selector_rank = 128;
        expect_reject("wrong selector rank", bad, plan, codebooks, buffers, 1.0f,
                      "unsupported selector_rank");
    }
    {
        Dflash2Config bad = cfg;
        bad.vocab_size = 152064;
        expect_reject("wrong vocab", bad, plan, codebooks, buffers, 1.0f,
                      "vocab_size");
    }
    {
        Dflash2Config bad = cfg;
        bad.block_size = 8;
        expect_reject("wrong block size", bad, plan, codebooks, buffers, 1.0f,
                      "unsupported block_size");
    }
    {
        Dflash2Config bad = cfg;
        bad.is_causal = true;
        expect_reject("causal config", bad, plan, codebooks, buffers, 1.0f,
                      "is_causal must be false");
    }
    std::puts("[PASS 5/7] config softcap/inv_t and pinned config parameters reject before any launch.");
}

void test_validated_arguments_drive_the_host_reference() {
    // Runs the existing host reference primitives with exactly the validated
    // argument values. This is the only check of seq in-place semantics and of
    // the part -> join -> walk data flow that exists without a GPU.
    uint64_t pred_off = 0;
    uint64_t succ_off = 0;
    manifest_offsets(pred_off, succ_off);
    const Dflash2Config cfg = published_config();
    const Dflash2BufferPlan plan = published_plan(pred_off, succ_off);
    const Dflash2SelectorCodebookActuals codebooks = valid_codebooks(pred_off, succ_off);
    const Dflash2SelectorBufferActuals buffers = valid_buffers();

    Dflash2SelectorLaunchArgs args;
    std::string err;
    CHECK(dflash2_selector_launch_args(cfg, plan, codebooks, buffers, 1.0f, args, err));
    if (!err.empty()) return;

    std::vector<uint16_t> logits((size_t)args.slots * (size_t)args.vocab);
    for (int row = 0; row < args.slots; ++row) {
        for (int tok = 0; tok < args.vocab; ++tok) {
            const float v = std::sin(0.001f * (float)(tok + row * 977)) * 4.0f;
            logits[(size_t)row * (size_t)args.vocab + (size_t)tok] =
                nc_dflash2_draft_f32_to_bf16(v);
        }
    }
    std::vector<uint16_t> hid((size_t)args.slots * (size_t)args.rank);
    for (size_t i = 0; i < hid.size(); ++i) {
        hid[i] = nc_dflash2_draft_f32_to_bf16(std::cos(0.01f * (float)i));
    }
    std::vector<uint16_t> pred((size_t)args.vocab * (size_t)args.rank);
    std::vector<uint16_t> succ((size_t)args.vocab * (size_t)args.rank);
    for (size_t i = 0; i < pred.size(); ++i) {
        pred[i] = nc_dflash2_draft_f32_to_bf16(std::sin(0.0001f * (float)i));
        succ[i] = nc_dflash2_draft_f32_to_bf16(std::cos(0.0001f * (float)i));
    }
    std::vector<float> pvals((size_t)args.slots * (size_t)args.chunks * (size_t)args.top_k);
    std::vector<uint32_t> pids(pvals.size());
    std::vector<float> tvals((size_t)args.slots * (size_t)args.top_k);
    std::vector<uint32_t> tids(tvals.size());
    std::vector<uint32_t> seq((size_t)args.slots + 1u, 0);
    std::vector<float> probs((size_t)args.slots, 0.0f);

    auto run = [&](std::vector<uint32_t>& seq_io, std::vector<float>& probs_io) {
        std::fill(pvals.begin(), pvals.end(), 0.0f);
        std::fill(pids.begin(), pids.end(), 0u);
        std::fill(tvals.begin(), tvals.end(), 0.0f);
        std::fill(tids.begin(), tids.end(), 0u);
        std::fill(probs_io.begin(), probs_io.end(), 0.0f);
        if (!nc_dflash2_draft_topk32_part(logits.data(), nullptr, pvals.data(), pids.data(),
                                          args.slots, args.vocab, args.top_k, args.chunks,
                                          false)) {
            return false;
        }
        if (!nc_dflash2_draft_topk32_join(pvals.data(), pids.data(), tvals.data(),
                                          tids.data(), args.slots, args.top_k, args.chunks)) {
            return false;
        }
        return nc_dflash2_draft_walk(tvals.data(), tids.data(), hid.data(), pred.data(),
                                     succ.data(), seq_io.data(), probs_io.data(), args.slots,
                                     args.rank, args.top_k, args.vocab, args.softcap,
                                     args.inv_t);
    };

    // seq[0] is caller-staged; walk reads it and writes seq[1..15] in place.
    seq[0] = 1234u;
    CHECK(run(seq, probs));
    CHECK(seq[0] == 1234u);
    int produced = 0;
    for (int e = 0; e < args.slots; ++e) {
        if (seq[(size_t)e + 1u] != 0xFFFFFFFFu) ++produced;
    }
    CHECK(produced > 0);
    for (int e = 0; e < args.slots; ++e) {
        const uint32_t tok = seq[(size_t)e + 1u];
        if (tok != 0xFFFFFFFFu) {
            CHECK(tok < (uint32_t)args.vocab);
            CHECK(probs[(size_t)e] > 0.0f);
            CHECK(probs[(size_t)e] <= 1.0f);
        } else {
            CHECK(probs[(size_t)e] == 0.0f);
        }
    }

    // Deterministic: a second identical run reproduces seq and probs exactly.
    std::vector<uint32_t> seq2((size_t)args.slots + 1u, 0);
    std::vector<float> probs2((size_t)args.slots, 0.0f);
    seq2[0] = 1234u;
    CHECK(run(seq2, probs2));
    CHECK(std::memcmp(seq.data(), seq2.data(), seq.size() * sizeof(uint32_t)) == 0);
    CHECK(std::memcmp(probs.data(), probs2.data(), probs.size() * sizeof(float)) == 0);

    // An out-of-vocabulary staged token makes every slot invalid: the pinned
    // walk propagates 0xFFFFFFFF and zero probability.
    std::vector<uint32_t> seq3((size_t)args.slots + 1u, 0);
    std::vector<float> probs3((size_t)args.slots, 1.0f);
    seq3[0] = 0xFFFFFFFFu;
    CHECK(run(seq3, probs3));
    for (int e = 0; e < args.slots; ++e) {
        CHECK(seq3[(size_t)e + 1u] == 0xFFFFFFFFu);
        CHECK(probs3[(size_t)e] == 0.0f);
    }
    std::puts("[PASS 6/7] validated arguments reproduce the pinned part/join/walk flow, in-place seq and exhaustion semantics.");
}

void test_extent_constants_match_the_buffer_plan() {
    uint64_t pred_off = 0;
    uint64_t succ_off = 0;
    manifest_offsets(pred_off, succ_off);
    const Dflash2BufferPlan plan = published_plan(pred_off, succ_off);
    struct Pair { const char* name; uint64_t bytes; };
    const Pair pairs[] = {
        { "logits", nc_dflash2_selector_linear_logits_bytes },
        { "hid", nc_dflash2_selector_linear_hid_bytes },
        { "pval", nc_dflash2_selector_linear_part_bytes },
        { "pid", nc_dflash2_selector_linear_part_bytes },
        { "tval", nc_dflash2_selector_linear_top_bytes },
        { "tid", nc_dflash2_selector_linear_top_bytes },
        { "seq", nc_dflash2_selector_linear_seq_bytes },
        { "probs", nc_dflash2_selector_linear_probs_bytes },
    };
    for (const Pair& p : pairs) {
        const Dflash2BufferEntry* e = nullptr;
        for (const Dflash2BufferEntry& x : plan.entries) {
            if (x.name == p.name) e = &x;
        }
        CHECK(e != nullptr);
        if (e) CHECK(e->bytes == p.bytes);
    }
    std::puts("[PASS 7/7] selector extents equal the caller buffer plan entries (single source of sizing).");
}

} // namespace

int main() {
    test_pinned_arguments();
    test_plan_and_buffer_rejections();
    test_pinned_primitive_predicate_cross_check();
    test_parameter_rejections();
    test_validated_arguments_drive_the_host_reference();
    test_state_plan_option();
    test_extent_constants_match_the_buffer_plan();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    return 0;
}
