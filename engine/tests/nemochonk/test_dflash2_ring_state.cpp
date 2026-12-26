// engine/tests/nemochonk/test_dflash2_ring_state.cpp
//
// Focused host-only (CUDA-free) checks for the linear DFlash2 ring-state
// transition contract in nc_dflash2_ring_state.hpp. No GPU, allocation,
// synchronization, snapshot storage or engine wiring is exercised.
#include "strata/nemochonk/nc_dflash2_ring_state.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

bool same_state(const Dflash2RingState& a, const Dflash2RingState& b) {
    return a.phase == b.phase && a.poison == b.poison && a.from == b.from && a.end == b.end &&
           a.taps_fresh == b.taps_fresh && a.tap_start == b.tap_start && a.tap_rows == b.tap_rows &&
           a.draft_started == b.draft_started && a.draft_complete == b.draft_complete &&
           a.draft_residue == b.draft_residue &&
           a.draft_anchor == b.draft_anchor && a.absorb_origin == b.absorb_origin &&
           a.absorb_start == b.absorb_start && a.absorb_rows == b.absorb_rows &&
           a.absorb_floor == b.absorb_floor && a.absorb_launched == b.absorb_launched;
}

bool no_transient(const Dflash2RingState& s) {
    return !s.taps_fresh && s.tap_start == 0 && s.tap_rows == 0 && !s.draft_started &&
           !s.draft_complete && !s.draft_residue && s.draft_anchor == 0 &&
           s.absorb_origin == Dflash2RingAbsorbOrigin::None && s.absorb_start == 0 &&
           s.absorb_rows == 0 && s.absorb_floor == 0 && !s.absorb_launched;
}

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

Dflash2SpanRingPlan published_plan() {
    Dflash2SpanRingPlan plan;
    std::string err;
    if (!dflash2_span_ring_plan(published_config(), plan, err)) {
        std::fprintf(stderr, "fixture span/ring plan failed: %s\n", err.c_str());
        std::exit(2);
    }
    return plan;
}

Dflash2RingState committed_state(uint32_t from, uint32_t end) {
    Dflash2RingState s;
    s.phase = Dflash2RingPhase::Committed;
    s.from = from;
    s.end = end;
    return s;
}

void test_empty_and_reset() {
    Dflash2RingState s;
    CHECK(s.phase == Dflash2RingPhase::Empty);
    CHECK(s.from == 0 && s.end == 0);
    CHECK(no_transient(s));
    CHECK(dflash2_ring_can_snapshot(s));
    CHECK(!dflash2_ring_can_continue(s));

    const Dflash2SpanRingPlan plan = published_plan();
    std::string err;
    CHECK(!dflash2_ring_begin_draft(s, 0, err));
    CHECK(same_state(s, Dflash2RingState{}));

    CHECK(dflash2_ring_record_prompt_taps(s, plan, 4096, 0, 64, true, err));
    CHECK(dflash2_ring_begin_absorb(s, err));
    dflash2_ring_reset(s);
    CHECK(same_state(s, Dflash2RingState{}));
    CHECK(dflash2_ring_can_snapshot(s));
    std::puts("[PASS 1/12] empty/reset clears every contract field and gates snapshot/continuation.");
}

void test_keep_window_eligibility() {
    const Dflash2SpanRingPlan plan = published_plan();
    const uint32_t keep_window = static_cast<uint32_t>(plan.keep_window);
    const uint32_t prompt_len = 20000;
    const uint32_t keep_from = prompt_len - keep_window;
    std::string err;

    Dflash2RingState early;
    Dflash2RingState before = early;
    CHECK(!dflash2_ring_record_prompt_taps(early, plan, prompt_len, 0, keep_from, true, err));
    CHECK(err.find("keep window") != std::string::npos);
    CHECK(same_state(early, before));

    CHECK(!dflash2_ring_record_prompt_taps(early, plan, prompt_len, 0, 16, true, err));
    CHECK(same_state(early, before));

    CHECK(dflash2_ring_record_prompt_taps(early, plan, prompt_len, keep_from, 16, true, err));
    CHECK(early.phase == Dflash2RingPhase::PendingAbsorb);
    CHECK(early.from == 0 && early.end == 0);
    CHECK(early.absorb_floor == keep_from);

    Dflash2RingState late;
    CHECK(dflash2_ring_record_prompt_taps(late, plan, prompt_len, keep_from + 1, 16, true, err));
    CHECK(late.absorb_floor == keep_from + 1);

    Dflash2RingState boundary;
    CHECK(!dflash2_ring_record_prompt_taps(boundary, plan, prompt_len, 0, keep_from, true, err));
    CHECK(same_state(boundary, Dflash2RingState{}));

    Dflash2RingState uninitialized;
    CHECK(!dflash2_ring_record_prompt_taps(uninitialized, Dflash2SpanRingPlan{}, 4096, 0, 64, true, err));
    CHECK(same_state(uninitialized, Dflash2RingState{}));

    Dflash2RingState past_end;
    CHECK(!dflash2_ring_record_prompt_taps(past_end, plan, 4096, 4096, 64, true, err));
    CHECK(same_state(past_end, Dflash2RingState{}));
    std::puts("[PASS 2/12] prompt eligibility comes from the plan: keep window, range and plan validation.");
}

void test_prompt_absorb_and_floor_timing() {
    const Dflash2SpanRingPlan plan = published_plan();
    const uint32_t prompt_len = 20000;
    const uint32_t keep_from = prompt_len - static_cast<uint32_t>(plan.keep_window);
    std::string err;

    Dflash2RingState s;
    CHECK(dflash2_ring_record_prompt_taps(s, plan, prompt_len, keep_from, 64, true, err));
    CHECK(s.phase == Dflash2RingPhase::PendingAbsorb);
    CHECK(s.from == 0 && s.end == 0);
    CHECK(s.taps_fresh && s.tap_start == keep_from && s.tap_rows == 64);
    CHECK(s.absorb_origin == Dflash2RingAbsorbOrigin::Prompt);
    CHECK(s.absorb_start == keep_from && s.absorb_rows == 64);
    CHECK(!dflash2_ring_can_snapshot(s) && !dflash2_ring_can_continue(s));

    CHECK(dflash2_ring_begin_absorb(s, err));
    CHECK(!s.taps_fresh && s.absorb_launched);
    CHECK(s.from == 0 && s.end == 0);
    CHECK(!dflash2_ring_can_snapshot(s) && !dflash2_ring_can_continue(s));

    CHECK(dflash2_ring_complete_absorb(s, true, err));
    CHECK(s.phase == Dflash2RingPhase::Committed);
    CHECK(s.from == keep_from && s.end == keep_from + 64);
    CHECK(no_transient(s));
    CHECK(dflash2_ring_can_snapshot(s) && dflash2_ring_can_continue(s));

    Dflash2RingState contiguous;
    CHECK(dflash2_ring_record_prompt_taps(contiguous, plan, 4096, 0, 64, true, err));
    CHECK(contiguous.absorb_floor == 0);
    CHECK(dflash2_ring_begin_absorb(contiguous, err));
    CHECK(contiguous.from == 0 && contiguous.end == 0);
    CHECK(dflash2_ring_complete_absorb(contiguous, true, err));
    CHECK(contiguous.from == 0 && contiguous.end == 64);

    CHECK(dflash2_ring_record_prompt_taps(contiguous, plan, 4096, 64, 16, true, err));
    CHECK(contiguous.from == 0 && contiguous.end == 64);
    CHECK(dflash2_ring_begin_absorb(contiguous, err));
    CHECK(dflash2_ring_complete_absorb(contiguous, true, err));
    CHECK(contiguous.from == 0 && contiguous.end == 80);
    std::puts("[PASS 3/12] prompt end and floor publish only after reported stream success.");
}

struct ChunkSweep {
    uint32_t prompt_len = 0;
    uint32_t chunk_rows = 0;
    std::vector<uint32_t> absorbed_start;
    std::vector<uint32_t> absorbed_rows;
    std::vector<uint32_t> from_after;
    std::vector<uint32_t> end_after;
    std::vector<uint32_t> skipped_start;
    Dflash2RingState state;
};

// Drives the pinned prefill chunk loop (nemochonk_forward.zig:222-239). Every
// chunk runs the target forward with tap capture, so a skipped chunk does write
// taps that nothing absorbs and the next forward overwrites; only a chunk ending
// past keep_from is recorded and absorbed here, and the floor advances only for
// a chunk starting past the committed end.
ChunkSweep run_prompt_chunks(const Dflash2SpanRingPlan& plan, uint32_t prompt_len,
                             uint32_t chunk_rows) {
    ChunkSweep sweep;
    sweep.prompt_len = prompt_len;
    sweep.chunk_rows = chunk_rows;
    std::string err;
    for (uint32_t start = 0; start < prompt_len; start += chunk_rows) {
        const uint32_t rows = std::min(chunk_rows, prompt_len - start);
        const Dflash2RingState before = sweep.state;
        if (!dflash2_ring_record_prompt_taps(sweep.state, plan, prompt_len, start, rows, true, err)) {
            CHECK(err.find("nothing may be absorbed") != std::string::npos);
            CHECK(same_state(sweep.state, before));
            sweep.skipped_start.push_back(start);
            continue;
        }
        CHECK(dflash2_ring_begin_absorb(sweep.state, err));
        CHECK(dflash2_ring_complete_absorb(sweep.state, true, err));
        sweep.absorbed_start.push_back(start);
        sweep.absorbed_rows.push_back(rows);
        sweep.from_after.push_back(sweep.state.from);
        sweep.end_after.push_back(sweep.state.end);
    }
    return sweep;
}

// Ring from/end after a sweep must be the ones the caller-visible transitions
// published: from is the start of the first absorbed chunk and end advances by
// the absorbed row counts. The absorbed chunks themselves are contiguous; the
// jump from the caller's starting end (0 here) up to the first absorbed chunk is
// the plan's gap, not an overlap, and is asserted per case instead of here.
// Nothing in this helper restates a keep-window formula.
void check_sweep_progression(const ChunkSweep& sweep) {
    CHECK(!sweep.absorbed_start.empty());
    if (sweep.absorbed_start.empty()) return;
    CHECK(sweep.from_after[0] == sweep.absorbed_start[0]);
    for (size_t i = 0; i < sweep.skipped_start.size(); ++i) {
        CHECK(sweep.skipped_start[i] == static_cast<uint32_t>(i) * sweep.chunk_rows);
        CHECK(sweep.skipped_start[i] < sweep.absorbed_start[0]);
    }
    for (size_t i = 0; i < sweep.absorbed_start.size(); ++i) {
        CHECK(sweep.absorbed_start[i] ==
              (static_cast<uint32_t>(sweep.skipped_start.size() + i)) * sweep.chunk_rows);
        CHECK(sweep.end_after[i] == sweep.absorbed_start[i] + sweep.absorbed_rows[i]);
        CHECK(sweep.from_after[i] == sweep.from_after[0]);
        if (i > 0) CHECK(sweep.absorbed_start[i] == sweep.end_after[i - 1]);
    }
    CHECK(sweep.end_after.back() == sweep.prompt_len);
}

void test_prompt_chunk_sweep() {
    const Dflash2SpanRingPlan plan = published_plan();
    CHECK(plan.keep_window == 16400);

    {
        // N = 20000, C = 2048: keep_from = 3600, so chunk 0 [0, 2048) is skipped
        // and chunk 1 [2048, 4096) straddles it and is absorbed whole.
        const ChunkSweep sweep = run_prompt_chunks(plan, 20000, 2048);
        CHECK(sweep.skipped_start.size() == 1 && sweep.skipped_start[0] == 0);
        CHECK(sweep.absorbed_start.size() == 9);
        CHECK(sweep.absorbed_start[0] == 2048);
        CHECK(sweep.absorbed_start[8] == 18432);
        CHECK(sweep.absorbed_rows[0] == 2048);
        CHECK(sweep.absorbed_rows[8] == 1568);
        check_sweep_progression(sweep);
        CHECK(sweep.state.phase == Dflash2RingPhase::Committed);
        CHECK(sweep.state.from == 2048);
        CHECK(sweep.state.end == 20000);
        CHECK(dflash2_ring_can_snapshot(sweep.state));
        CHECK(dflash2_ring_can_continue(sweep.state));

        // The straddling chunk keeps all 2048 rows of [2048, 4096) even though
        // only the 496 rows from 3600 on lie inside the keep window; truncating
        // it to the window would lose retained prompt rows.
        CHECK(sweep.absorbed_start[0] < 3600);
        CHECK(sweep.absorbed_start[0] + sweep.absorbed_rows[0] == 4096);
    }
    {
        // N = 154734, C = 2048: the first 67 chunks are skipped and chunk 67
        // [137216, 139264) is the first absorbed one; the keep window starts at
        // 138334, inside that chunk.
        const ChunkSweep sweep = run_prompt_chunks(plan, 154734, 2048);
        CHECK(sweep.skipped_start.size() == 67);
        CHECK(sweep.absorbed_start.size() == 9);
        CHECK(sweep.absorbed_start[0] == 137216);
        CHECK(sweep.absorbed_start[0] < 138334);
        CHECK(sweep.absorbed_rows[0] == 2048);
        CHECK(sweep.absorbed_rows[8] == 1134);
        check_sweep_progression(sweep);
        CHECK(sweep.state.from == 137216);
        CHECK(sweep.state.end == 154734);
    }
    {
        // N = 18448, C = 2048: the keep window starts at exactly 2048, so the
        // chunk ending on the boundary is skipped (strict comparison), the first
        // absorbed chunk starts on the boundary, and 9 chunks are absorbed.
        const ChunkSweep sweep = run_prompt_chunks(plan, 18448, 2048);
        CHECK(sweep.skipped_start.size() == 1 && sweep.skipped_start[0] == 0);
        CHECK(sweep.absorbed_start.size() == 9);
        CHECK(sweep.absorbed_start[0] == 2048);
        CHECK(sweep.absorbed_rows[8] == 16);
        check_sweep_progression(sweep);
        CHECK(sweep.state.from == 2048);
        CHECK(sweep.state.end == 18448);
    }
    {
        // A prompt shorter than the keep window clamps the window start to 0, so
        // every chunk is absorbed and the floor never moves.
        const ChunkSweep sweep = run_prompt_chunks(plan, 10000, 2048);
        CHECK(sweep.skipped_start.empty());
        CHECK(sweep.absorbed_start.size() == 5);
        CHECK(sweep.absorbed_rows[4] == 1808);
        check_sweep_progression(sweep);
        CHECK(sweep.state.from == 0);
        CHECK(sweep.state.end == 10000);
    }
    std::puts("[PASS 4/12] prompt chunk sweep absorbs chunks 1..9 of N=20000/C=2048 and the pinned boundary shapes.");
}

// A gap between the committed end and the next absorbed chunk start. The pinned
// linear prefill loop does not produce one, because after the first absorbing
// chunk every later chunk starts exactly at df.end (absorbChunk sets it). This
// contract still has to accept it, because the plan owns the decision and a
// caller can present a chunk above its committed end. The floor advances to the
// chunk start only when that start is past the committed end, and the ring then
// publishes from = max(from, floor). The dropped rows were never absorbed, so
// the gap must not be reported as committed, and the absorb must not be
// mistaken for an overlap of the span it skips.
void test_prompt_chunk_gap() {
    const Dflash2SpanRingPlan plan = published_plan();
    std::string err;

    Dflash2RingState contiguous = committed_state(100, 2048);
    CHECK(dflash2_ring_record_prompt_taps(contiguous, plan, 20000, 2048, 2048, true, err));
    CHECK(dflash2_ring_begin_absorb(contiguous, err));
    CHECK(dflash2_ring_complete_absorb(contiguous, true, err));
    CHECK(contiguous.from == 100);
    CHECK(contiguous.end == 4096);
    CHECK(contiguous.phase == Dflash2RingPhase::Committed);

    const uint32_t committed_end = 2048;
    const uint32_t gap_chunk_start = 6144;
    const uint32_t gap_chunk_rows = 2048;
    Dflash2RingState gapped = committed_state(100, committed_end);
    CHECK(dflash2_ring_record_prompt_taps(gapped, plan, 20000, gap_chunk_start, gap_chunk_rows, true, err));
    CHECK(gapped.absorb_origin == Dflash2RingAbsorbOrigin::Prompt);
    CHECK(gapped.absorb_start == gap_chunk_start && gapped.absorb_rows == gap_chunk_rows);
    CHECK(gapped.absorb_floor == gap_chunk_start);
    CHECK(gapped.from == 100 && gapped.end == committed_end);
    CHECK(dflash2_ring_begin_absorb(gapped, err));
    CHECK(dflash2_ring_complete_absorb(gapped, true, err));
    // Completion clears the transient fields, so the committed span is checked
    // against the chunk that was submitted rather than against absorb_rows.
    CHECK(no_transient(gapped));
    CHECK(gapped.end == gap_chunk_start + gap_chunk_rows);
    CHECK(gapped.from == gap_chunk_start);
    CHECK(gapped.end - gapped.from == gap_chunk_rows);
    CHECK(gapped.from > committed_end);
    CHECK(gapped.from - committed_end == 4096);
    CHECK(dflash2_ring_can_snapshot(gapped) && dflash2_ring_can_continue(gapped));
    std::puts("[PASS 5/12] a skipped chunk leaves a plan-decided gap that is dropped, not committed and not overlapped.");
}

void test_prompt_and_launch_failures() {
    const Dflash2SpanRingPlan plan = published_plan();
    const uint32_t prompt_len = 20000;
    const uint32_t keep_from = prompt_len - static_cast<uint32_t>(plan.keep_window);
    std::string err;

    Dflash2RingState capture_fail = committed_state(0, 64);
    CHECK(!dflash2_ring_record_prompt_taps(capture_fail, plan, prompt_len, keep_from, 16, false, err));
    CHECK(capture_fail.phase == Dflash2RingPhase::Poisoned);
    CHECK(capture_fail.poison == Dflash2RingPoisonCause::StreamFailure);
    CHECK(capture_fail.from == 0 && capture_fail.end == 64);
    CHECK(no_transient(capture_fail));
    CHECK(!dflash2_ring_can_snapshot(capture_fail) && !dflash2_ring_can_continue(capture_fail));

    Dflash2RingState absorb_fail = committed_state(0, 64);
    CHECK(dflash2_ring_record_prompt_taps(absorb_fail, plan, prompt_len, keep_from, 64, true, err));
    CHECK(dflash2_ring_begin_absorb(absorb_fail, err));
    CHECK(!dflash2_ring_complete_absorb(absorb_fail, false, err));
    CHECK(absorb_fail.phase == Dflash2RingPhase::Poisoned);
    CHECK(absorb_fail.poison == Dflash2RingPoisonCause::StreamFailure);
    CHECK(absorb_fail.from == 0 && absorb_fail.end == 64);
    CHECK(no_transient(absorb_fail));

    // The preserved from/end is a record of the span the failure left behind,
    // not a usable span: the failed absorb may have written part of its range
    // over the ring, so nothing may snapshot, resume or draft from it, and the
    // pending chunk cannot be retroactively absorbed.
    CHECK(!dflash2_ring_can_snapshot(absorb_fail));
    CHECK(!dflash2_ring_can_continue(absorb_fail));
    CHECK(!dflash2_ring_begin_absorb(absorb_fail, err));
    CHECK(!dflash2_ring_complete_absorb(absorb_fail, true, err));
    CHECK(!dflash2_ring_begin_draft(absorb_fail, absorb_fail.end, err));
    CHECK(!dflash2_ring_complete_draft(absorb_fail, true, err));
    CHECK(absorb_fail.from == 0 && absorb_fail.end == 64);

    Dflash2RingState launch_fail = committed_state(0, 64);
    CHECK(dflash2_ring_record_prompt_taps(launch_fail, plan, prompt_len, keep_from, 64, true, err));
    CHECK(dflash2_ring_begin_absorb(launch_fail, err));
    dflash2_ring_poison(launch_fail, Dflash2RingPoisonCause::StreamFailure);
    CHECK(launch_fail.phase == Dflash2RingPhase::Poisoned);
    CHECK(launch_fail.from == 0 && launch_fail.end == 64);
    CHECK(no_transient(launch_fail));
    CHECK(!dflash2_ring_complete_absorb(launch_fail, true, err));
    CHECK(!dflash2_ring_begin_draft(launch_fail, 64, err));

    Dflash2RingState defaults;
    dflash2_ring_poison(defaults, Dflash2RingPoisonCause::None);
    CHECK(defaults.poison == Dflash2RingPoisonCause::StreamFailure);

    Dflash2RingState overlap = committed_state(0, 64);
    Dflash2RingState before = overlap;
    CHECK(!dflash2_ring_record_prompt_taps(overlap, plan, prompt_len, 32, 64, true, err));
    CHECK(same_state(overlap, before));

    Dflash2RingState zero_rows = committed_state(0, 64);
    before = zero_rows;
    CHECK(!dflash2_ring_record_prompt_taps(zero_rows, plan, prompt_len, 64, 0, true, err));
    CHECK(same_state(zero_rows, before));

    // A reported stream failure must poison even when the arguments are also
    // invalid, so a caller cannot see a clean-looking state after a failed stream.
    Dflash2RingState bad_args = committed_state(0, 64);
    CHECK(!dflash2_ring_record_prompt_taps(bad_args, published_plan(), 20000, 0, 0, false, err));
    CHECK(bad_args.phase == Dflash2RingPhase::Poisoned);
    CHECK(bad_args.poison == Dflash2RingPoisonCause::StreamFailure);
    CHECK(bad_args.from == 0 && bad_args.end == 64);
    CHECK(no_transient(bad_args));

    Dflash2RingState bad_plan = committed_state(0, 64);
    CHECK(!dflash2_ring_record_prompt_taps(bad_plan, Dflash2SpanRingPlan{}, 20000, 0, 64, false, err));
    CHECK(bad_plan.phase == Dflash2RingPhase::Poisoned);
    CHECK(bad_plan.poison == Dflash2RingPoisonCause::StreamFailure);
    CHECK(no_transient(bad_plan));

    Dflash2RingState bad_target = committed_state(0, 64);
    CHECK(dflash2_ring_begin_draft(bad_target, 64, err));
    CHECK(dflash2_ring_complete_draft(bad_target, true, err));
    CHECK(!dflash2_ring_record_target_taps(bad_target, 0, 99, false, err));
    CHECK(bad_target.phase == Dflash2RingPhase::Poisoned);
    CHECK(bad_target.poison == Dflash2RingPoisonCause::StreamFailure);
    CHECK(bad_target.from == 0 && bad_target.end == 64);
    CHECK(no_transient(bad_target));

    Dflash2RingState past_prompt = committed_state(0, UINT32_MAX - 8);
    before = past_prompt;
    CHECK(!dflash2_ring_record_prompt_taps(past_prompt, plan, UINT32_MAX, UINT32_MAX - 8, 16, true, err));
    CHECK(err.find("past prompt length") != std::string::npos);
    CHECK(same_state(past_prompt, before));
    std::puts("[PASS 6/12] stream failure poisons before argument validation; scrub is complete.");
}

void test_draft_lifecycle() {
    std::string err;
    Dflash2RingState s = committed_state(0, 64);
    Dflash2RingState before = s;

    CHECK(!dflash2_ring_begin_draft(s, 63, err));
    CHECK(same_state(s, before));
    CHECK(!dflash2_ring_complete_draft(s, true, err));
    CHECK(same_state(s, before));

    CHECK(dflash2_ring_begin_draft(s, 64, err));
    CHECK(s.phase == Dflash2RingPhase::DraftDirty);
    CHECK(s.draft_started);
    CHECK(s.draft_anchor == 64 && !s.draft_complete && !s.draft_residue);
    CHECK(!dflash2_ring_can_snapshot(s) && !dflash2_ring_can_continue(s));
    CHECK(!dflash2_ring_begin_draft(s, 64, err));
    CHECK(s.draft_started);

    CHECK(!dflash2_ring_complete_draft(s, false, err));
    CHECK(s.phase == Dflash2RingPhase::Poisoned);
    CHECK(s.poison == Dflash2RingPoisonCause::StreamFailure);
    CHECK(s.from == 0 && s.end == 64);
    CHECK(no_transient(s));

    Dflash2RingState ok = committed_state(0, 64);
    CHECK(dflash2_ring_begin_draft(ok, 64, err));
    CHECK(dflash2_ring_complete_draft(ok, true, err));
    CHECK(ok.phase == Dflash2RingPhase::DraftDirty);
    CHECK(!ok.draft_started && ok.draft_complete && !ok.draft_residue);
    CHECK(!dflash2_ring_complete_draft(ok, true, err));
    CHECK(!dflash2_ring_can_snapshot(ok));
    CHECK(!dflash2_ring_can_snapshot(ok) && dflash2_ring_can_continue(ok));
    before = ok;
    CHECK(!dflash2_ring_begin_draft(ok, 64, err));
    CHECK(same_state(ok, before));

    Dflash2RingState boundary = committed_state(0, UINT32_MAX - static_cast<uint32_t>(nc_dflash2_block_size));
    CHECK(dflash2_ring_begin_draft(boundary, boundary.end, err));
    Dflash2RingState too_far = committed_state(0, UINT32_MAX - static_cast<uint32_t>(nc_dflash2_block_size) + 1);
    before = too_far;
    CHECK(!dflash2_ring_begin_draft(too_far, too_far.end, err));
    CHECK(same_state(too_far, before));
    std::puts("[PASS 7/12] draft start/completion gates, block-end boundary and failure poisoning.");
}

void test_target_accept_and_residue() {
    std::string err;
    Dflash2RingState s = committed_state(0, 64);
    CHECK(dflash2_ring_begin_draft(s, 64, err));
    CHECK(dflash2_ring_complete_draft(s, true, err));

    Dflash2RingState before = s;
    CHECK(!dflash2_ring_record_target_taps(s, 5, 0, true, err));
    CHECK(same_state(s, before));
    CHECK(!dflash2_ring_record_target_taps(s, 5, 6, true, err));
    CHECK(same_state(s, before));
    CHECK(!dflash2_ring_record_target_taps(s, 17, 1, true, err));
    CHECK(same_state(s, before));
    CHECK(!dflash2_ring_record_target_taps(s, 0, 0, true, err));
    CHECK(same_state(s, before));

    CHECK(dflash2_ring_record_target_taps(s, 5, 3, true, err));
    CHECK(s.phase == Dflash2RingPhase::PendingAbsorb);
    CHECK(s.taps_fresh && s.tap_start == 64 && s.tap_rows == 5);
    CHECK(s.absorb_origin == Dflash2RingAbsorbOrigin::DraftVerify);
    CHECK(s.absorb_start == 64 && s.absorb_rows == 3);
    CHECK(s.from == 0 && s.end == 64);
    CHECK(!s.draft_complete);
    CHECK(!dflash2_ring_can_snapshot(s) && !dflash2_ring_can_continue(s));

    CHECK(dflash2_ring_begin_absorb(s, err));
    CHECK(!s.taps_fresh && s.absorb_launched);
    CHECK(!dflash2_ring_begin_absorb(s, err));
    CHECK(dflash2_ring_complete_absorb(s, true, err));
    CHECK(s.phase == Dflash2RingPhase::DraftDirty);
    CHECK(s.from == 0 && s.end == 67);
    CHECK(s.draft_residue && !s.draft_complete);
    CHECK(!dflash2_ring_can_snapshot(s) && !dflash2_ring_can_continue(s));
    CHECK(!dflash2_ring_record_target_taps(s, 1, 1, true, err));
    before = s;
    CHECK(!dflash2_ring_complete_draft(s, true, err));
    CHECK(same_state(s, before));

    CHECK(!dflash2_ring_begin_draft(s, 64, err));
    CHECK(dflash2_ring_begin_draft(s, 67, err));
    CHECK(s.phase == Dflash2RingPhase::DraftDirty);
    CHECK(s.draft_started && s.draft_residue && !s.draft_complete);
    CHECK(s.draft_anchor == 67);
    CHECK(!dflash2_ring_can_continue(s));
    CHECK(dflash2_ring_complete_draft(s, true, err));
    CHECK(!s.draft_residue && s.draft_complete);
    CHECK(dflash2_ring_can_continue(s) && !dflash2_ring_can_snapshot(s));

    Dflash2RingState verify_fail = committed_state(0, 64);
    CHECK(dflash2_ring_begin_draft(verify_fail, 64, err));
    CHECK(dflash2_ring_complete_draft(verify_fail, true, err));
    CHECK(!dflash2_ring_record_target_taps(verify_fail, 4, 2, false, err));
    CHECK(verify_fail.phase == Dflash2RingPhase::Poisoned);
    CHECK(verify_fail.poison == Dflash2RingPoisonCause::StreamFailure);
    CHECK(verify_fail.from == 0 && verify_fail.end == 64);
    CHECK(no_transient(verify_fail));

    Dflash2RingState absorb_fail = committed_state(0, 64);
    CHECK(dflash2_ring_begin_draft(absorb_fail, 64, err));
    CHECK(dflash2_ring_complete_draft(absorb_fail, true, err));
    CHECK(dflash2_ring_record_target_taps(absorb_fail, 4, 2, true, err));
    CHECK(dflash2_ring_begin_absorb(absorb_fail, err));
    CHECK(!dflash2_ring_complete_absorb(absorb_fail, false, err));
    CHECK(absorb_fail.phase == Dflash2RingPhase::Poisoned);
    CHECK(absorb_fail.from == 0 && absorb_fail.end == 64);
    CHECK(no_transient(absorb_fail));
    std::puts("[PASS 8/12] accepted prefix, dirty residue rewrite and verify-path failure handling.");
}

void test_pending_termination() {
    const Dflash2SpanRingPlan plan = published_plan();
    const uint32_t keep_from = 20000 - static_cast<uint32_t>(plan.keep_window);
    std::string err;

    Dflash2RingState pending;
    CHECK(dflash2_ring_record_prompt_taps(pending, plan, 20000, keep_from, 64, true, err));
    CHECK(dflash2_ring_begin_absorb(pending, err));
    CHECK(!dflash2_ring_terminate(pending, err));
    CHECK(pending.phase == Dflash2RingPhase::Poisoned);
    CHECK(pending.poison == Dflash2RingPoisonCause::PendingTermination);
    CHECK(!dflash2_ring_can_snapshot(pending) && !dflash2_ring_can_continue(pending));
    CHECK(no_transient(pending));
    CHECK(!dflash2_ring_terminate(pending, err));
    dflash2_ring_reset(pending);
    CHECK(pending.phase == Dflash2RingPhase::Empty && pending.poison == Dflash2RingPoisonCause::None);

    Dflash2RingState clean = committed_state(0, 64);
    CHECK(dflash2_ring_terminate(clean, err));
    CHECK(clean.phase == Dflash2RingPhase::Committed && no_transient(clean));
    CHECK(dflash2_ring_can_snapshot(clean) && dflash2_ring_can_continue(clean));

    Dflash2RingState drafting = committed_state(0, 64);
    CHECK(dflash2_ring_begin_draft(drafting, 64, err));
    CHECK(!dflash2_ring_terminate(drafting, err));
    CHECK(drafting.phase == Dflash2RingPhase::Poisoned);
    CHECK(drafting.poison == Dflash2RingPoisonCause::PendingTermination);

    Dflash2RingState completed_draft = committed_state(0, 64);
    CHECK(dflash2_ring_begin_draft(completed_draft, 64, err));
    CHECK(dflash2_ring_complete_draft(completed_draft, true, err));
    CHECK(!dflash2_ring_terminate(completed_draft, err));
    CHECK(completed_draft.phase == Dflash2RingPhase::Poisoned);
    CHECK(completed_draft.poison == Dflash2RingPoisonCause::PendingTermination);

    Dflash2RingState empty;
    CHECK(dflash2_ring_terminate(empty, err));
    CHECK(empty.phase == Dflash2RingPhase::Empty && dflash2_ring_can_snapshot(empty));
    std::puts("[PASS 9/12] termination poisons pending work and leaves a clean span untouched.");
}

void test_snapshot_eligibility_without_restore() {
    std::string err;
    Dflash2RingState committed = committed_state(10, 80);
    CHECK(dflash2_ring_can_snapshot(committed));
    CHECK(!dflash2_ring_can_snapshot(committed_state(80, 10)));

    Dflash2RingState drafting = committed_state(0, 64);
    CHECK(dflash2_ring_begin_draft(drafting, 64, err));
    CHECK(dflash2_ring_complete_draft(drafting, true, err));
    CHECK(!dflash2_ring_can_snapshot(drafting));

    Dflash2RingState residue = committed_state(0, 64);
    CHECK(dflash2_ring_begin_draft(residue, 64, err));
    CHECK(dflash2_ring_complete_draft(residue, true, err));
    CHECK(dflash2_ring_record_target_taps(residue, 4, 2, true, err));
    CHECK(dflash2_ring_begin_absorb(residue, err));
    CHECK(dflash2_ring_complete_absorb(residue, true, err));
    CHECK(!dflash2_ring_can_snapshot(residue));

    Dflash2RingState poisoned = committed_state(0, 64);
    dflash2_ring_poison(poisoned, Dflash2RingPoisonCause::StreamFailure);
    CHECK(!dflash2_ring_can_snapshot(poisoned));
    CHECK(!dflash2_ring_can_continue(poisoned));
    dflash2_ring_reset(poisoned);
    CHECK(dflash2_ring_can_snapshot(poisoned));
    CHECK(same_state(poisoned, Dflash2RingState{}));
    std::puts("[PASS 10/12] snapshot eligibility is a predicate only; no restore entry exists.");
}

void test_span_may_exceed_ring() {
    const Dflash2SpanRingPlan plan = published_plan();
    CHECK(plan.layers == nc_dflash2_layers);
    const uint32_t widest_ring = std::max(plan.layer[nc_dflash2_layers - 1].ring,
                                          plan.layer[0].ring);
    CHECK(widest_ring > 0);

    const uint32_t prompt_len = 40000;
    const uint32_t keep_from = prompt_len - static_cast<uint32_t>(plan.keep_window);
    std::string err;
    Dflash2RingState s;
    CHECK(dflash2_ring_record_prompt_taps(s, plan, prompt_len, keep_from, 64, true, err));
    CHECK(dflash2_ring_begin_absorb(s, err));
    CHECK(dflash2_ring_complete_absorb(s, true, err));
    CHECK(s.from == keep_from);

    for (uint32_t round = 0; round < 1500; ++round) {
        CHECK(dflash2_ring_begin_draft(s, s.end, err));
        CHECK(dflash2_ring_complete_draft(s, true, err));
        CHECK(dflash2_ring_record_target_taps(s, nc_dflash2_block_size, nc_dflash2_block_size, true, err));
        CHECK(dflash2_ring_begin_absorb(s, err));
        CHECK(dflash2_ring_complete_absorb(s, true, err));
    }
    const uint32_t span = s.end - s.from;
    CHECK(span > widest_ring);
    CHECK(s.from == keep_from);
    CHECK(!dflash2_ring_can_snapshot(s));
    CHECK(!dflash2_ring_can_continue(s));
    CHECK(s.draft_residue && !s.draft_complete);
    CHECK(dflash2_ring_begin_draft(s, s.end, err));
    CHECK(dflash2_ring_complete_draft(s, true, err));
    CHECK(dflash2_ring_can_continue(s));

    Dflash2RingState huge = committed_state(0, 1000000);
    CHECK(huge.end - huge.from > widest_ring);
    CHECK(dflash2_ring_can_snapshot(huge));
    Dflash2RingState draft_at_huge = huge;
    CHECK(dflash2_ring_begin_draft(draft_at_huge, 1000000, err));
    CHECK(dflash2_ring_complete_draft(draft_at_huge, true, err));
    CHECK(dflash2_ring_can_continue(draft_at_huge));
    std::puts("[PASS 11/12] committed spans wider than every ring are accepted; no span cap exists.");
}

// The verified block is 16 rows: row 0 is the pending/base row the target
// re-verifies, rows 1..Vlen-1 are the drafts. record_target_taps() takes the
// COMMITTED SPAN - accepted drafts + the base row - and never the accepted count
// alone, so the sweep walks committed spans 1..Vlen and asserts end advances by the
// span it was given. A caller passing the accepted count instead under-advances by
// exactly one row; that case is held separately below.
void test_committed_span_sweep() {
    std::string err;
    const uint32_t bases[] = {0, 64, 1000, 4096, 65536, 1048576};

    for (const uint32_t base : bases) {
        for (int vlen = 1; vlen <= nc_dflash2_block_size; ++vlen) {
            for (int committed_span = 1; committed_span <= vlen; ++committed_span) {
                Dflash2RingState s = committed_state(base, base);
                if (!dflash2_ring_begin_draft(s, base, err)) {
                    std::fprintf(stderr, "FAIL sweep begin_draft base=%u: %s\n", base, err.c_str());
                    ++g_failures;
                    continue;
                }
                if (!dflash2_ring_complete_draft(s, true, err)) {
                    std::fprintf(stderr, "FAIL sweep complete_draft base=%u: %s\n", base, err.c_str());
                    ++g_failures;
                    continue;
                }
                if (!dflash2_ring_record_target_taps(s, static_cast<uint32_t>(vlen),
                                                     static_cast<uint32_t>(committed_span), true, err)) {
                    std::fprintf(stderr, "FAIL sweep record base=%u vlen=%d committed=%d: %s\n",
                                 base, vlen, committed_span, err.c_str());
                    ++g_failures;
                    continue;
                }
                CHECK(s.phase == Dflash2RingPhase::PendingAbsorb);
                CHECK(s.taps_fresh);
                CHECK(s.tap_start == base);
                CHECK(s.tap_rows == static_cast<uint32_t>(vlen));
                CHECK(s.absorb_start == base);
                CHECK(s.absorb_rows == static_cast<uint32_t>(committed_span));
                CHECK(s.end == base);
                if (!dflash2_ring_begin_absorb(s, err)) {
                    std::fprintf(stderr, "FAIL sweep begin_absorb base=%u committed=%d: %s\n",
                                 base, committed_span, err.c_str());
                    ++g_failures;
                    continue;
                }
                if (!dflash2_ring_complete_absorb(s, true, err)) {
                    std::fprintf(stderr, "FAIL sweep complete_absorb base=%u committed=%d: %s\n",
                                 base, committed_span, err.c_str());
                    ++g_failures;
                    continue;
                }
                CHECK(s.end == base + static_cast<uint32_t>(committed_span));
                CHECK(s.draft_anchor == s.end);
                CHECK(s.draft_residue);
            }
        }
    }

    // The parameter is the committed span, not the accepted draft count. Four accepted
    // drafts commit five rows, and the five-row span is what end advances by. The
    // accepted-only call is kept as the negative case: it under-advances by exactly one
    // row, which is the off-by-one the parameter name now prevents.
    {
        const uint32_t base = 1000;
        const uint32_t vlen = 16;
        const uint32_t accepted_drafts = 4;
        const uint32_t committed_span = accepted_drafts + 1;  // row 0 is the base row

        Dflash2RingState full_span = committed_state(base, base);
        CHECK(dflash2_ring_begin_draft(full_span, base, err));
        CHECK(dflash2_ring_complete_draft(full_span, true, err));
        CHECK(dflash2_ring_record_target_taps(full_span, vlen, committed_span, true, err));
        // The committed span is what the state records, asserted as that number and
        // explicitly not as the accepted draft count.
        CHECK(full_span.absorb_rows == committed_span);
        CHECK(full_span.absorb_rows != accepted_drafts);
        CHECK(full_span.tap_rows == vlen);
        CHECK(dflash2_ring_begin_absorb(full_span, err));
        CHECK(dflash2_ring_complete_absorb(full_span, true, err));
        CHECK(full_span.end == base + committed_span);

        Dflash2RingState short_span = committed_state(base, base);
        CHECK(dflash2_ring_begin_draft(short_span, base, err));
        CHECK(dflash2_ring_complete_draft(short_span, true, err));
        CHECK(dflash2_ring_record_target_taps(short_span, vlen, accepted_drafts, true, err));
        CHECK(dflash2_ring_begin_absorb(short_span, err));
        CHECK(dflash2_ring_complete_absorb(short_span, true, err));
        CHECK(short_span.end == base + accepted_drafts);
        CHECK(short_span.end + 1 == full_span.end);
        CHECK(full_span.tap_rows == 0 && full_span.tap_start == 0);
    }

    // A failed target stream poisons the pair and leaves the last published end where
    // it was: the recorded taps are dropped, the committed span is neither shortened
    // nor advanced.
    {
        const uint32_t base = 4096;
        Dflash2RingState s = committed_state(base - 64, base);
        CHECK(dflash2_ring_begin_draft(s, base, err));
        CHECK(dflash2_ring_complete_draft(s, true, err));
        CHECK(!dflash2_ring_record_target_taps(s, 16, 5, false, err));
        CHECK(s.phase == Dflash2RingPhase::Poisoned);
        CHECK(s.poison == Dflash2RingPoisonCause::StreamFailure);
        CHECK(s.end == base);
        CHECK(s.from == base - 64);
        CHECK(no_transient(s));
        CHECK(!dflash2_ring_can_snapshot(s) && !dflash2_ring_can_continue(s));
    }

    std::puts("[PASS 12/12] the committed span is accepted drafts + the base row; a failed stream keeps the last end.");
}

} // namespace

int main() {
    test_empty_and_reset();
    test_keep_window_eligibility();
    test_prompt_absorb_and_floor_timing();
    test_prompt_chunk_sweep();
    test_prompt_chunk_gap();
    test_prompt_and_launch_failures();
    test_draft_lifecycle();
    test_target_accept_and_residue();
    test_pending_termination();
    test_snapshot_eligibility_without_restore();
    test_span_may_exceed_ring();
    test_committed_span_sweep();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::puts("PASS: test_dflash2_ring_state");
    return 0;
}
