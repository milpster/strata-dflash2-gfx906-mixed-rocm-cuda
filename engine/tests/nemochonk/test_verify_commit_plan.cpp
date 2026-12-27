// engine/tests/nemochonk/test_verify_commit_plan.cpp
//
// Focused host-only (CUDA-free) checks for the verify admission/commit contract in
// strata/nemochonk/nc_verify_commit_plan.hpp. No GPU, no device, no allocation and
// no engine wiring: this file only states caller facts and reads plan results.
//
// Covered:
//   1. a valid window is admitted and reports drafts/vlen/position/layer mask;
//   2. every admission gate rejects fail closed and leaves the window untouched
//      (capture, placement, geometry, drafts, chunk, position, context, overflow,
//      GDP history), including max_chunk < 1, which fails with a chunk error (the
//      shared helper also saturates it to zero drafts);
//   3. the one-chunk draft bound agrees with nc_max_verify_drafts over a sweep;
//   4. accepted 0..drafts commits accepted + 1 rows with the tap prefix [0, rows);
//   5. commit-time failures poison the window and only a reset recovers;
//   6. no draft source other than the admitted window is substituted;
//   7. a committed window object refuses a second commit and a re-admission, the two
//      intentional continuations still work, and the guard is per object: a copy
//      taken after the commit carries the refusal, a copy taken before it still
//      commits, and a rebuilt window at the same base_pos is admitted again, so real
//      sequencing stays with the engine's position/GDP state/capture ring;
//   8. the committed tap prefix is the base row plus the accepted drafts, never the
//      predicted next token, and its extent is what the caller may read;
//   9. the GDP mask bit is the dense gdp_idx layer index, not a logical layer id;
//  10. an active MTP head, lookup drafter or suffix drafter, and any target
//      selection other than the exact greedy compare, are refused before the
//      placement, geometry and history facts are looked at;
//  11. every needed GDP layer must supply its four history buffers (q_conv_hist,
//      k_conv_hist, v_conv_hist, ssm_hist, the engine's names) as actual pointers;
//      presence is not validity and validity is not presence; a shared or repeated
//      buffer address is refused; and the buffer table is read by dense layer slot
//      and never past gdp_layer_slots;
//  12. both fact structures stay aggregates whose declaration order is pinned, and the
//      history field helper reports the engine's q/k/v/ssm names at the right index.
//
// Direct build and run:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -I engine/include
//       engine/tests/nemochonk/test_verify_commit_plan.cpp -o <build>/test_verify_commit_plan
// =============================================================================

#include "strata/nemochonk/nc_verify_commit_plan.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

using namespace strata::nemochonk;

namespace {

int g_failures = 0;

// Aggregate-arity probe, C++17-clean so this test keeps building at c++17 as well as c++20.
// AnyInit converts to anything, so "T{AnyInit...}" with N initializers is valid for every
// N up to the member count and invalid one past it. A field inserted anywhere in the struct
// raises that count, which no offset comparison over the named fields would report.
struct AnyInit {
    template <class T>
    operator T() const;
};

template <class T, class Tuple, class = void>
struct brace_init_ok : std::false_type {};

template <class T, class... A>
struct brace_init_ok<T, std::tuple<A...>, std::void_t<decltype(T{std::declval<A>()...})>>
    : std::true_type {};

// N copies of AnyInit, expanded from an index sequence; no C++20 lambda templates, so the
// file still compiles as c++17 like the rest of this test.
template <class T, class Seq>
struct brace_init_with;

template <class T, std::size_t... I>
struct brace_init_with<T, std::index_sequence<I...>>
    : brace_init_ok<T, std::tuple<std::conditional_t<true, AnyInit, std::integral_constant<std::size_t, I>>...>> {};

template <class T, std::size_t N>
constexpr bool brace_init_ok_for_n = brace_init_with<T, std::make_index_sequence<N>>::value;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

// One distinct stand-in address per (dense layer slot, history field). Nothing
// dereferences these: the header compares and reports the pointers, so the test
// only needs addresses that are non-null and different from one another.
int g_gdp_buffer_storage[64][nc_verify_gdp_history_fields] = {};

NcVerifyGdpHistoryPointers g_gdp_history[64];

// Fills the table for the first "slots" dense layers. valid_admission() calls it so
// every case starts from a complete table; cases that need a hole or an alias patch
// one entry afterwards.
void fill_gdp_history(int slots) {
    for (int layer = 0; layer < slots; ++layer) {
        g_gdp_history[layer].q_conv_hist = &g_gdp_buffer_storage[layer][0];
        g_gdp_history[layer].k_conv_hist = &g_gdp_buffer_storage[layer][1];
        g_gdp_history[layer].v_conv_hist = &g_gdp_buffer_storage[layer][2];
        g_gdp_history[layer].ssm_hist = &g_gdp_buffer_storage[layer][3];
    }
}

// Patches one (dense layer slot, history field) of the shared table. Admission takes
// the table as const, so cases that need a hole or an alias edit the stand-in table
// directly; every case calls valid_admission() first, which refills it.
void set_gdp_field(int layer, int field, const void* value) {
    NcVerifyGdpHistoryPointers& p = g_gdp_history[layer];
    switch (field) {
        case 0: p.q_conv_hist = value; break;
        case 1: p.k_conv_hist = value; break;
        case 2: p.v_conv_hist = value; break;
        case 3: p.ssm_hist = value; break;
        default: break;
    }
}

const void* get_gdp_field(int layer, int field) {
    return nc_verify_gdp_history_field(g_gdp_history[layer], field);
}

// A caller fact set that is admitted as written; each case perturbs one field.
NcVerifyAdmission valid_admission() {
    NcVerifyAdmission in;
    in.capture_enabled = true;
    in.n_gpus = 1;
    in.peer_device = -1;
    in.num_blocks = 40;
    in.hidden = 3072;
    in.mtp_active = false;
    in.lookup_active = false;
    in.suffix_drafter_active = false;
    in.greedy_target_compare = true;
    in.requested_drafts = 3;
    in.max_chunk = 16;
    in.max_ctx = 4096;
    in.window_pos = 1000;
    in.active_pos = 1000;
    in.gdp_layer_slots = 32;        // caller-declared dense GDP layer count for this model
    in.gdp_layers_needed = 0x5ull;  // dense gdp_idx layers 0 and 2
    in.gdp_history_valid = 0x5ull;
    fill_gdp_history(64);
    in.gdp_history = g_gdp_history;
    return in;
}

bool same_window(const NcVerifyWindow& a, const NcVerifyWindow& b) {
    return a.base_pos == b.base_pos && a.drafts == b.drafts && a.vlen == b.vlen &&
           a.max_chunk == b.max_chunk && a.max_ctx == b.max_ctx &&
           a.gdp_layers == b.gdp_layers && a.gdp_history_layers == b.gdp_history_layers &&
           a.committed == b.committed && a.poisoned == b.poisoned;
}

bool same_commit(const NcVerifyCommit& a, const NcVerifyCommit& b) {
    return a.drafts == b.drafts && a.vlen == b.vlen && a.accepted == b.accepted &&
           a.committed_rows == b.committed_rows && a.tap_row_count == b.tap_row_count &&
           a.tap_pos_first == b.tap_pos_first && a.commit_pos == b.commit_pos;
}

// Every rejection must leave the window exactly as it was, so a caller that
// ignores the error cannot forward a half-admitted window.
void expect_reject(const char* what, const NcVerifyAdmission& in, const char* needle) {
    NcVerifyWindow w;
    const NcVerifyWindow untouched = w;
    std::string err;
    const bool ok = nc_verify_admit(in, w, err);
    if (ok) {
        std::fprintf(stderr, "FAIL %s: admission accepted a rejected case\n", what);
        ++g_failures;
        return;
    }
    if (err.empty()) {
        std::fprintf(stderr, "FAIL %s: rejection carried no error text\n", what);
        ++g_failures;
    }
    if (needle != nullptr && err.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: error '%s' lacks '%s'\n", what, err.c_str(), needle);
        ++g_failures;
    }
    if (!same_window(w, untouched)) {
        std::fprintf(stderr, "FAIL %s: rejected admission mutated the window\n", what);
        ++g_failures;
    }
}

void test_admit_valid_and_derivations() {
    NcVerifyWindow w;
    NcVerifyAdmission in = valid_admission();
    std::string err;
    // A stale error from an earlier call must not survive this successful one:
    // err is cleared on entry, so success always reports an empty error.
    err = "stale error from an earlier call";
    CHECK(nc_verify_admit(in, w, err));
    CHECK(err.empty());
    CHECK(w.base_pos == 1000);
    CHECK(w.drafts == 3);
    CHECK(w.vlen == 4);
    CHECK(w.max_chunk == 16);
    CHECK(w.max_ctx == 4096);
    CHECK(w.gdp_layers == 0x5ull);
    // Two dense layers were needed, so two layers' four buffers were supplied; that
    // is the layer count, not the 32 declared slots.
    CHECK(w.gdp_history_layers == 2);
    CHECK(!w.poisoned);

    // Vlen is the single chunk of drafts + 1, and the window keeps the caller's ceiling.
    CHECK(w.vlen == w.drafts + 1);
    CHECK(w.vlen <= w.max_chunk);

    // The largest admitted window is the live limit, and it still fits the chunk.
    in.requested_drafts = nc_max_verify_drafts_live;
    in.max_chunk = 256;
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.drafts == nc_max_verify_drafts_live);
    CHECK(w.vlen == nc_max_verify_drafts_live + 1);

    // One draft is the smallest window and is a chunk of two.
    in.requested_drafts = 1;
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.drafts == 1);
    CHECK(w.vlen == 2);

    // A window ending exactly at the context limit is admitted.
    in.requested_drafts = 3;
    in.max_ctx = 1004;
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.base_pos + w.vlen == in.max_ctx);

    std::puts("[PASS 1/14] admitted windows report drafts, Vlen = drafts + 1, position, ceiling and layer mask.");
}

void test_admission_rejections() {
    NcVerifyAdmission base = valid_admission();

    // Readout: the verify readout is the capture ring, so capture must be active.
    NcVerifyAdmission in = base;
    in.capture_enabled = false;
    expect_reject("capture disabled", in, "tap capture is not enabled");

    // Placement: single GPU, no peer expert device, pinned target geometry.
    in = base;
    in.n_gpus = 2;
    expect_reject("two GPUs", in, "single GPU");
    in = base;
    in.peer_device = 1;
    expect_reject("peer device", in, "peer_device");
    in = base;
    in.num_blocks = 39;
    expect_reject("39 blocks", in, "40 target blocks");
    in = base;
    in.hidden = 2048;
    expect_reject("hidden 2048", in, "hidden=3072");

    // Drafts: at least one, and never more than the one-chunk live limit.
    in = base;
    in.requested_drafts = 0;
    expect_reject("zero drafts", in, "at least one draft");
    in = base;
    in.requested_drafts = -2;
    expect_reject("negative drafts", in, "at least one draft");
    in = base;
    in.requested_drafts = 6;  // above the live limit of 5 while the 6-row path is live
    expect_reject("six drafts", in, "one-chunk limit");
    in = base;
    in.requested_drafts = 3;
    in.max_chunk = 3;  // Vlen 4 would need two chunks
    expect_reject("chunk too small", in, "one-chunk limit");
    // max_chunk < 1 must fail with the chunk guard, not look like a draft-limit
    // failure: the shared helper now saturates such a chunk to zero drafts, so the
    // error text is what keeps the two causes distinguishable.
    in = base;
    in.max_chunk = 0;
    expect_reject("chunk zero", in, "max_chunk must be >= 1");
    in = base;
    in.max_chunk = INT_MIN;
    expect_reject("chunk INT_MIN", in, "max_chunk must be >= 1");
    in = base;
    in.max_chunk = 1;  // Vlen 4 needs max_chunk >= 4
    expect_reject("chunk one", in, "one-chunk limit");
    // A one-draft window is a chunk of two, so max_chunk 2 is the smallest that admits.
    in = base;
    in.requested_drafts = 1;
    in.max_chunk = 1;
    expect_reject("chunk one, one draft", in, "one-chunk limit");
    in = base;
    in.requested_drafts = 1;
    in.max_chunk = 2;
    NcVerifyWindow w2;
    std::string err2;
    CHECK(nc_verify_admit(in, w2, err2));
    CHECK(w2.vlen == 2);

    // Context ceiling is its own guard, independent of the chunk.
    in = base;
    in.max_ctx = 0;
    expect_reject("context zero", in, "max_ctx must be >= 1");

    // Active position: the window base must be the live token position.
    in = base;
    in.active_pos = 999;
    expect_reject("stale position", in, "does not match the live position");
    in = base;
    in.active_pos = 1001;
    expect_reject("ahead position", in, "does not match the live position");

    // Context: the whole window must fit, and negative positions are rejected.
    in = base;
    in.max_ctx = 1003;  // three drafts would end at 1004
    expect_reject("context overflow", in, "leaves the context");
    in = base;
    in.window_pos = -1;
    in.active_pos = -1;
    expect_reject("negative position", in, "leaves the context");
    in = base;
    in.window_pos = INT64_MAX - 1;
    in.active_pos = INT64_MAX - 1;
    expect_reject("position overflow", in, "leaves the context");

    // GDP history: every advanced layer needs explicit valid history.
    in = base;
    in.gdp_layers_needed = 0;
    expect_reject("no GDP layer", in, "no GDP layer is declared");
    in = base;
    in.gdp_history_valid = 0x1ull;
    expect_reject("missing layer 2", in, "no valid GDP conv/ssm history for layer slot 2");
    in = base;
    in.gdp_history_valid = 0ull;
    expect_reject("missing all history", in, "layer slot 0");

    // Slots must be declared, and no bit may claim a layer outside them.
    in = base;
    in.gdp_layer_slots = 0;
    expect_reject("no layer slots", in, "gdp_layer_slots must be in 1..64");
    in = base;
    in.gdp_layer_slots = 65;
    expect_reject("too many layer slots", in, "gdp_layer_slots must be in 1..64");
    in = base;
    in.gdp_layers_needed = 0x5ull | (1ull << 32);  // layer 32 does not exist with 32 slots
    in.gdp_history_valid = in.gdp_layers_needed;
    expect_reject("needed bit out of range", in, "outside the declared 32 layer slots");
    in = base;
    in.gdp_history_valid = 0x5ull | (1ull << 40);
    expect_reject("invalid bit out of range", in, "outside the declared 32 layer slots");

    // Extra valid history inside the declared slots is harmless.
    in = base;
    in.gdp_history_valid = 0x5ull | (1ull << 31);
    NcVerifyWindow w;
    std::string err;
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.gdp_layers == 0x5ull);

    // All 64 slots may be declared, and then bit 63 is in range.
    in = base;
    in.gdp_layer_slots = 64;
    in.gdp_layers_needed = 1ull << 63;
    in.gdp_history_valid = 1ull << 63;
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.gdp_layers == (1ull << 63));

    std::puts("[PASS 2/14] every admission gate rejects fail closed and leaves the window untouched.");
}

// The multi-GPU opt-in (--dflash2-multi-gpu) is a parameter of nc_verify_admit, not an
// admission field, so the pinned offsets above never move. Two cards are admitted with it
// and refused without it; a peer expert card, a third card and the pinned geometry are
// refused either way, and one card stays admitted with the flag on.
void test_multi_gpu_opt_in() {
    NcVerifyAdmission in = valid_admission();
    in.n_gpus = 2;
    NcVerifyWindow w;
    std::string err;

    err = "stale";
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("single GPU") != std::string::npos);
    err.clear();
    CHECK(nc_verify_admit(in, w, err, true));
    CHECK(err.empty());
    CHECK(w.vlen == in.requested_drafts + 1);

    // One card with the flag on is still admitted, and the derivations are unchanged.
    NcVerifyAdmission one = valid_admission();
    NcVerifyWindow w1;
    CHECK(nc_verify_admit(one, w1, err, true));
    CHECK(err.empty());
    NcVerifyWindow w1off;
    CHECK(nc_verify_admit(one, w1off, err));
    CHECK(same_window(w1, w1off));

    struct Case {
        const char* what;
        NcVerifyAdmission in;
        const char* needle;
    };
    std::vector<Case> cases;
    {
        NcVerifyAdmission f = in;
        f.peer_device = 1;
        cases.push_back(Case{"opt-in with a peer expert card", f, "peer_device"});
    }
    {
        NcVerifyAdmission f = in;
        f.n_gpus = 3;
        cases.push_back(Case{"opt-in with three cards", f, "at most 2 GPUs"});
    }
    {
        NcVerifyAdmission f = in;
        f.num_blocks = 39;
        cases.push_back(Case{"opt-in with 39 blocks", f, "40 target blocks"});
    }
    {
        NcVerifyAdmission f = in;
        f.hidden = 2048;
        cases.push_back(Case{"opt-in with hidden 2048", f, "hidden=3072"});
    }
    for (const Case& c : cases) {
        NcVerifyWindow bad;
        const NcVerifyWindow untouched = bad;
        std::string berr;
        const bool ok = nc_verify_admit(c.in, bad, berr, true);
        if (ok) {
            std::fprintf(stderr, "FAIL %s: admission accepted a rejected case\n", c.what);
            ++g_failures;
            continue;
        }
        if (berr.find(c.needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL %s: error '%s' lacks '%s'\n", c.what, berr.c_str(), c.needle);
            ++g_failures;
        }
        if (!same_window(bad, untouched)) {
            std::fprintf(stderr, "FAIL %s: rejected admission mutated the window\n", c.what);
            ++g_failures;
        }
    }

    std::puts("[PASS 14/14] the multi-GPU opt-in admits two cards and still refuses a peer, a third card and wrong geometry.");
}

void test_one_chunk_bound_matches_shared_plan() {
    const int requested_vals[] = {-1, 0, 1, 2, 3, 5, 6, 7, 16, 64};
    const int chunk_vals[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 256, 4096};
    for (const int chunk : chunk_vals) {
        for (const int requested : requested_vals) {
            NcVerifyAdmission in = valid_admission();
            in.requested_drafts = requested;
            in.max_chunk = chunk;
            in.max_ctx = 1 << 20;
            in.window_pos = 0;
            in.active_pos = 0;
            NcVerifyWindow w;
            std::string err;
            const bool admitted = nc_verify_admit(in, w, err);
            const int limit = requested >= 1 ? nc_max_verify_drafts(requested, chunk) : 0;
            const bool expected = requested >= 1 && requested <= limit;
            if (admitted != expected) {
                std::fprintf(stderr, "FAIL one-chunk bound: drafts=%d chunk=%d admitted=%d want=%d\n",
                             requested, chunk, admitted ? 1 : 0, expected ? 1 : 0);
                ++g_failures;
                continue;
            }
            if (!admitted) continue;
            if (w.vlen != requested + 1 || w.vlen > chunk || w.vlen > nc_max_verify_rows) {
                std::fprintf(stderr, "FAIL one-chunk window: drafts=%d chunk=%d vlen=%d\n",
                             requested, chunk, w.vlen);
                ++g_failures;
            }
        }
    }
    std::puts("[PASS 3/14] the admitted draft bound agrees with nc_max_verify_drafts and stays one chunk.");
}

void test_commit_accepted_range() {
    NcVerifyAdmission in = valid_admission();
    in.requested_drafts = 5;
    in.max_chunk = 16;
    std::string err;

    for (int accepted = 0; accepted <= 5; ++accepted) {
        NcVerifyWindow w;
        CHECK(nc_verify_admit(in, w, err));
        CHECK(w.vlen == 6);

        NcVerifyCommit c;
        NcVerifyCommit before = c;
        // A stale error from an earlier call must not survive a successful commit:
        // err is cleared on entry, so success always reports an empty error.
        err = "stale error from an earlier call";
        CHECK(nc_verify_commit(w, accepted, true, c, err));
        CHECK(err.empty());
        CHECK(c.drafts == 5);
        CHECK(c.vlen == 6);
        CHECK(c.accepted == accepted);
        CHECK(c.committed_rows == accepted + 1);
        CHECK(c.tap_row_count == c.committed_rows);
        CHECK(c.tap_row_count <= c.vlen);
        CHECK(c.tap_pos_first == w.base_pos);
        CHECK(c.commit_pos == w.base_pos + c.committed_rows);
        CHECK(!w.poisoned);

        // The committed tap prefix is a contiguous byte range in the capture ring
        // layout, so the committed rows are exactly ring rows [0, committed_rows).
        CHECK(nc_verify_tap_prefix_bytes(c.tap_row_count) ==
              static_cast<uint64_t>(c.committed_rows) * nc_dflash2_tap_row_bytes());

        // One window object commits once: a second commit on it would roll GDP
        // forward twice.
        NcVerifyCommit again = before;
        CHECK(!nc_verify_commit(w, 5 - accepted, true, again, err));
        CHECK(err.find("already committed") != std::string::npos);
        CHECK(same_commit(again, before));

        // The next window starts where this one committed.
        NcVerifyAdmission next = valid_admission();
        next.window_pos = c.commit_pos;
        next.active_pos = c.commit_pos;
        next.requested_drafts = 1;
        NcVerifyWindow nw;
        CHECK(nc_verify_admit(next, nw, err));
    }

    // The tap prefix is empty only for a zero-row commit, which is impossible:
    // accepted >= 0 always commits at least the bonus row.
    CHECK(nc_verify_tap_prefix_bytes(0) == 0);
    CHECK(nc_verify_tap_prefix_bytes(1) == nc_dflash2_tap_row_bytes());
    CHECK(nc_verify_tap_prefix_bytes(-3) == 0);

    // committed_rows also counts the GDP commit rows: accepted + 1, never vlen.
    NcVerifyWindow w0;
    NcVerifyAdmission in0 = valid_admission();
    in0.requested_drafts = 1;
    CHECK(nc_verify_admit(in0, w0, err));
    NcVerifyCommit c0;
    CHECK(nc_verify_commit(w0, 0, true, c0, err));
    CHECK(c0.committed_rows == 1);
    CHECK(c0.vlen == 2);

    std::puts("[PASS 4/14] accepted 0..drafts commits accepted + 1 rows with the tap prefix [0, rows).");
}

void test_commit_failures_poison() {
    std::string err;

    // Stream failure and out-of-window counts are invariant failures: poison.
    const int bad_accepted[] = {-1, 6, 100, INT32_MIN, INT32_MAX};
    for (const int accepted : bad_accepted) {
        NcVerifyWindow w;
        NcVerifyAdmission in = valid_admission();
        in.requested_drafts = 5;
        CHECK(nc_verify_admit(in, w, err));
        NcVerifyCommit c;
        NcVerifyCommit before = c;
        CHECK(!nc_verify_commit(w, accepted, true, c, err));
        CHECK(!err.empty());
        CHECK(w.poisoned);
        CHECK(same_commit(c, before));

        // The poisoned window refuses further commits and further admission of
        // itself until reset. Poison is per window: the caller rebuilds the real
        // rings/GDP state, and a fresh window is a fresh planning record.
        NcVerifyCommit c2;
        CHECK(!nc_verify_commit(w, 0, true, c2, err));
        CHECK(!err.empty());
        CHECK(!nc_verify_admit(in, w, err));
        CHECK(err.find("poisoned") != std::string::npos);

        nc_verify_reset(w);
        CHECK(!w.poisoned);
        CHECK(!w.committed);
        CHECK(w.vlen == 0 && w.drafts == 0 && w.base_pos == 0);
        CHECK(nc_verify_admit(in, w, err));
        CHECK(nc_verify_commit(w, 0, true, c, err));
    }

    // The poisoned state outranks an invalid request: a caller that fixes the request
    // still cannot reuse this window without a reset.
    {
        NcVerifyWindow pw;
        NcVerifyAdmission pin = valid_admission();
        CHECK(nc_verify_admit(pin, pw, err));
        NcVerifyCommit pc;
        CHECK(!nc_verify_commit(pw, 0, false, pc, err));
        CHECK(pw.poisoned);
        NcVerifyAdmission bad = valid_admission();
        bad.max_chunk = INT_MIN;
        bad.requested_drafts = 0;
        err.clear();
        CHECK(!nc_verify_admit(bad, pw, err));
        CHECK(err.find("poisoned") != std::string::npos);
        CHECK(pw.poisoned);
    }

    // A reported stream failure poisons before the accepted count is read.
    {
        NcVerifyWindow w;
        NcVerifyAdmission in = valid_admission();
        in.requested_drafts = 3;
        CHECK(nc_verify_admit(in, w, err));
        NcVerifyCommit c;
        CHECK(!nc_verify_commit(w, 0, false, c, err));
        CHECK(w.poisoned);
        CHECK(err.find("stream failed") != std::string::npos);
    }

    // Commit on a window that was never admitted is refused and does not poison.
    {
        NcVerifyWindow w;
        NcVerifyCommit c;
        CHECK(!nc_verify_commit(w, 0, true, c, err));
        CHECK(err.find("never admitted") != std::string::npos);
        CHECK(!w.poisoned);
    }

    std::puts("[PASS 5/14] commit-time failures poison the window; only a reset admits again.");
}

void test_no_substituted_draft_source() {
    // Zero drafts is a rejection, not plain decode: an empty window never becomes a
    // one-row pass and no other draft source fills it.
    NcVerifyAdmission in = valid_admission();
    in.requested_drafts = 0;
    NcVerifyWindow w;
    std::string err;
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(w.vlen == 0);
    CHECK(w.drafts == 0);
    CHECK(err.find("not substituted") != std::string::npos);

    // The admitted window is the only draft source: the pass length is the
    // caller's request, so nothing extends it behind the caller's back. A wider
    // chunk raises the ceiling but never the pass.
    const int requests[] = {1, 2, 3, 4, 5};
    for (const int req : requests) {
        for (const int chunk : {8, 16, 256, 4096}) {
            in = valid_admission();
            in.requested_drafts = req;
            in.max_chunk = chunk;
            NcVerifyWindow gated;
            std::string e;
            CHECK(nc_verify_admit(in, gated, e));
            CHECK(gated.drafts == req);
            CHECK(gated.vlen == req + 1);
            NcVerifyCommit c;
            CHECK(nc_verify_commit(gated, req, true, c, e));
            CHECK(c.committed_rows == req + 1);
            CHECK(c.committed_rows == gated.vlen);
        }
    }

    std::puts("[PASS 6/14] no plain-decode or other draft source is substituted for an empty window.");
}

// The committed flag guards one window object: it refuses a second commit and a
// re-admission of that object, and the two intentional continuations keep working.
// It is advisory, not global sequencing: a copy taken after the commit carries the
// refusal, a copy taken before the commit still commits, a rebuilt record is
// admitted again, and the engine's position, GDP state and capture ring are what
// actually own a double publish. This section pins both sides of that boundary.
void test_committed_window_is_not_reusable() {
    NcVerifyAdmission in = valid_admission();
    in.requested_drafts = 3;
    std::string err;

    NcVerifyWindow w;
    CHECK(nc_verify_admit(in, w, err));
    NcVerifyWindow admitted = w;  // copy taken BEFORE the commit
    NcVerifyCommit c;
    err.clear();
    CHECK(nc_verify_commit(w, 2, true, c, err));
    CHECK(err.empty());
    CHECK(w.committed);

    // Copy taken before the commit: it still has committed false, so it commits the
    // same rows. This is the documented hole, not an accident.
    NcVerifyCommit c_before;
    err.clear();
    CHECK(nc_verify_commit(admitted, 2, true, c_before, err));
    CHECK(err.empty());
    CHECK(c_before.committed_rows == c.committed_rows);
    CHECK(c_before.commit_pos == c.commit_pos);

    // Copy taken after the commit: it carries the record, so both commit and
    // re-admission are refused exactly like the original object.
    NcVerifyWindow carried = w;
    CHECK(carried.committed);
    NcVerifyCommit c_after;
    err.clear();
    CHECK(!nc_verify_commit(carried, 2, true, c_after, err));
    CHECK(err.find("already committed") != std::string::npos);
    err.clear();
    CHECK(!nc_verify_admit(in, carried, err));
    CHECK(err.find("already committed") != std::string::npos);

    // Re-admitting the same window object would clear committed and let the same
    // rows be committed again, so it is refused and changes nothing.
    err.clear();
    const bool readmit = nc_verify_admit(in, w, err);
    if (readmit) {
        std::fprintf(stderr, "FAIL readmit: a committed window was admitted again\n");
        ++g_failures;
    }
    if (err.find("already committed") == std::string::npos) {
        std::fprintf(stderr, "FAIL readmit: error '%s' lacks 'already committed'\n", err.c_str());
        ++g_failures;
    }
    CHECK(w.committed);
    CHECK(!w.poisoned);
    CHECK(w.base_pos == admitted.base_pos && w.drafts == admitted.drafts && w.vlen == admitted.vlen);

    // A different, wider request on the same committed window is refused the same
    // way: the guard is the window's record, not the argument equality.
    NcVerifyAdmission wider = valid_admission();
    wider.requested_drafts = 1;
    wider.window_pos = w.base_pos;
    wider.active_pos = w.base_pos;
    err.clear();
    CHECK(!nc_verify_admit(wider, w, err));
    CHECK(err.find("already committed") != std::string::npos);
    CHECK(w.committed);

    // Continuation 1: a fresh window at the returned commit_pos is admitted and
    // produces the next increment, so the chain advances exactly once per pass.
    NcVerifyWindow next;
    NcVerifyAdmission follow = valid_admission();
    follow.window_pos = c.commit_pos;
    follow.active_pos = c.commit_pos;
    follow.requested_drafts = 2;
    err.clear();
    CHECK(nc_verify_admit(follow, next, err));
    CHECK(next.base_pos == c.commit_pos);
    NcVerifyCommit c2;
    CHECK(nc_verify_commit(next, 1, true, c2, err));
    CHECK(c2.committed_rows == 2);
    CHECK(c2.commit_pos == c.commit_pos + 2);
    CHECK(c2.tap_pos_first == c.commit_pos);

    // Continuation 2: reset is the only way to reuse the same object, and it starts
    // from scratch rather than from the committed record.
    nc_verify_reset(w);
    CHECK(!w.committed);
    CHECK(!w.poisoned);
    CHECK(w.base_pos == 0 && w.drafts == 0 && w.vlen == 0 && w.gdp_layers == 0);
    err.clear();
    CHECK(nc_verify_admit(in, w, err));
    CHECK(!w.committed);

    // The guard is per object, not global sequencing: a rebuilt window at the same
    // base_pos is admitted and commits the same rows again. This is deliberate,
    // documented scope (there is no nonce); the engine's position, GDP state and
    // capture ring own the real sequencing, so this pins the boundary rather than
    // pretending the header enforces it.
    NcVerifyWindow rebuilt;
    err.clear();
    CHECK(nc_verify_admit(in, rebuilt, err));
    CHECK(rebuilt.base_pos == admitted.base_pos);
    NcVerifyCommit third;
    CHECK(nc_verify_commit(rebuilt, 2, true, third, err));
    CHECK(third.committed_rows == c.committed_rows);
    CHECK(third.commit_pos == c.commit_pos);

    std::puts("[PASS 7/14] a committed window object refuses re-commit and re-admission; a rebuilt window is not globally sequenced.");
}

// The committed tap prefix is layer state, not the predicted next token: row 0 is
// the re-verified base token and rows 1..accepted are the accepted drafts.
void test_tap_prefix_is_base_and_accepted_drafts() {
    NcVerifyAdmission in = valid_admission();
    in.requested_drafts = 5;
    in.window_pos = 1000;
    in.active_pos = 1000;
    std::string err;

    for (int accepted = 0; accepted <= 5; ++accepted) {
        NcVerifyWindow w;
        CHECK(nc_verify_admit(in, w, err));
        NcVerifyCommit c;
        CHECK(nc_verify_commit(w, accepted, true, c, err));

        // Rows retained: the base row plus every accepted draft, nothing else.
        CHECK(c.tap_row_count == accepted + 1);
        CHECK(c.committed_rows == accepted + 1);
        CHECK(c.accepted == accepted);

        // The prefix starts at the re-verified base token, so its first row predicts
        // base + 1 and its last row predicts base + accepted + 1.
        CHECK(c.tap_pos_first == 1000);
        CHECK(c.tap_pos_first + c.tap_row_count == 1001 + accepted);

        // The committed range never reaches the window end: the predicted next token
        // has no state of its own in this pass, so row vlen - 1 is not retained when
        // accepted < drafts.
        CHECK(c.tap_pos_first + c.tap_row_count <= w.base_pos + w.vlen);
        if (accepted < w.drafts) {
            CHECK(c.tap_pos_first + c.tap_row_count < w.base_pos + w.vlen);
        }

        // Extent in bytes follows the tap ring layout, so a caller can bound its read.
        CHECK(nc_verify_tap_prefix_bytes(c.tap_row_count) ==
              static_cast<uint64_t>(accepted + 1) * nc_dflash2_tap_row_bytes());
    }

    // Row 0 alone (accepted == 0) is still the base token and is still one row, not
    // zero: the bonus token is predicted by it, not captured as its own row.
    NcVerifyWindow w;
    CHECK(nc_verify_admit(in, w, err));
    NcVerifyCommit c;
    CHECK(nc_verify_commit(w, 0, true, c, err));
    CHECK(c.tap_row_count == 1);
    CHECK(c.tap_pos_first == 1000);
    CHECK(nc_verify_tap_prefix_bytes(1) == nc_dflash2_tap_row_bytes());
    CHECK(nc_verify_tap_prefix_bytes(0) == 0);
    CHECK(nc_verify_tap_prefix_bytes(-1) == 0);

    std::puts("[PASS 8/14] the committed tap prefix is the base row plus accepted drafts, never the predicted token.");
}

// The GDP mask bit is the dense gdp_idx layer index. Picking the reported slot by
// value pins the mapping: a logical id or block index would name a different bit.
void test_gdp_mask_is_dense_gdp_index() {
    std::string err;

    // The first missing layer is the lowest set bit of needed & ~valid, i.e. a dense
    // index, so each single-bit hole reports its own bit position back.
    for (int bit = 0; bit < 32; ++bit) {
        NcVerifyAdmission in = valid_admission();
        in.gdp_layers_needed = 1ull << bit;
        in.gdp_history_valid = 0ull;
        NcVerifyWindow w;
        err.clear();
        CHECK(!nc_verify_admit(in, w, err));
        const std::string needle = "layer slot " + std::to_string(bit);
        if (err.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL dense gdp index: bit %d reported '%s'\n", bit, err.c_str());
            ++g_failures;
        }
    }

    // Several holes report the lowest one, not a count and not the highest.
    NcVerifyAdmission in = valid_admission();
    in.gdp_layers_needed = (1ull << 3) | (1ull << 7) | (1ull << 11);
    in.gdp_history_valid = 0ull;
    NcVerifyWindow w;
    err.clear();
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("layer slot 3") != std::string::npos);

    // Masking to the needed layers is what decides the rejection: valid history for
    // a lower bit that is not needed must not mask a higher needed hole.
    in = valid_admission();
    in.gdp_layers_needed = 1ull << 9;
    in.gdp_history_valid = (1ull << 2) | (1ull << 4);
    err.clear();
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("layer slot 9") != std::string::npos);

    // Valid history must be explicit for exactly the needed bits; the admitted mask
    // echoes the dense bits that were needed, not the valid ones.
    in = valid_admission();
    in.gdp_layers_needed = (1ull << 1) | (1ull << 30);
    in.gdp_history_valid = (1ull << 1) | (1ull << 5) | (1ull << 30);
    err.clear();
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.gdp_layers == ((1ull << 1) | (1ull << 30)));

    std::puts("[PASS 9/14] the GDP mask bit is the dense gdp_idx layer index, not a logical layer id.");
}

// The draft source and the target selection are the first request facts looked at,
// because they decide whether the window can be described at all. Each rejected
// case here also carries a broken placement, a broken chunk and a hole in the GDP
// history, so a gate that ran later would report one of those instead: the error
// text is what proves the order, not just the refusal.
void test_other_draft_sources_refused_before_everything() {
    std::string err;

    NcVerifyAdmission broken = valid_admission();
    broken.n_gpus = 2;                        // placement would fail
    broken.peer_device = 1;
    broken.num_blocks = 39;
    broken.hidden = 2048;
    broken.max_chunk = 0;                     // chunk would fail
    broken.requested_drafts = 0;              // drafts would fail
    broken.window_pos = 7;                    // position would fail
    broken.active_pos = 1000;
    broken.gdp_layer_slots = 0;               // slots would fail
    broken.gdp_layers_needed = 0;             // needed mask would fail
    broken.gdp_history_valid = 0;
    broken.gdp_history = nullptr;             // buffer table would fail

    struct Source {
        const char* what;
        bool NcVerifyAdmission::*field;
        const char* needle;
    };
    const Source sources[] = {
        {"MTP head", &NcVerifyAdmission::mtp_active, "MTP head is active"},
        {"lookup drafter", &NcVerifyAdmission::lookup_active, "lookup drafter is active"},
        {"suffix drafter", &NcVerifyAdmission::suffix_drafter_active, "suffix drafter is active"},
    };
    for (const Source& s : sources) {
        NcVerifyAdmission in = broken;
        in.*s.field = true;
        NcVerifyWindow w;
        const NcVerifyWindow untouched = w;
        err.clear();
        if (nc_verify_admit(in, w, err)) {
            std::fprintf(stderr, "FAIL %s: a window with an active %s was admitted\n", s.what, s.what);
            ++g_failures;
            continue;
        }
        if (err.find(s.needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL %s: error '%s' lacks '%s' (gate ran out of order)\n", s.what,
                         err.c_str(), s.needle);
            ++g_failures;
        }
        if (!same_window(w, untouched)) {
            std::fprintf(stderr, "FAIL %s: rejected admission mutated the window\n", s.what);
            ++g_failures;
        }
    }

    // Target selection: the default is "not stated", which is unsupported, so a
    // caller that never fills the field is refused rather than admitted by omission.
    NcVerifyAdmission in = broken;
    in.greedy_target_compare = false;
    NcVerifyWindow w;
    err.clear();
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("exact greedy compare") != std::string::npos);
    CHECK(err.find("sampled acceptance") != std::string::npos);

    NcVerifyAdmission unstated;
    CHECK(!unstated.greedy_target_compare);
    err.clear();
    NcVerifyWindow wu;
    CHECK(!nc_verify_admit(unstated, wu, err));
    CHECK(err.find("exact greedy compare") != std::string::npos);

    // Greedy compare alone is still not enough: the request behind it has to hold,
    // and the later gates report their own facts once the sources are clear.
    in = broken;
    err.clear();
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("single GPU") != std::string::npos);
    in = broken;
    in.n_gpus = 1;
    in.peer_device = -1;
    in.num_blocks = 40;
    in.hidden = 3072;
    err.clear();
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("max_chunk must be >= 1") != std::string::npos);

    // The same three sources are also refused on an otherwise valid request, so the
    // gate does not depend on the broken case above.
    for (const Source& s : sources) {
        NcVerifyAdmission good = valid_admission();
        good.*s.field = true;
        err.clear();
        NcVerifyWindow gw;
        CHECK(!nc_verify_admit(good, gw, err));
        CHECK(err.find(s.needle) != std::string::npos);
        CHECK(gw.vlen == 0 && gw.drafts == 0);
    }

    // Nothing else changes when the sources are inactive: the plain greedy window
    // is still admitted, and no other field is a substitute for stating it.
    NcVerifyAdmission greedy = valid_admission();
    err.clear();
    NcVerifyWindow gw;
    CHECK(nc_verify_admit(greedy, gw, err));
    CHECK(err.empty());

    std::puts("[PASS 10/14] active MTP/lookup/suffix drafts and a non-greedy target selection are refused first.");
}

// The four history pointers are facts read from the actual buffers, one set per
// needed dense GDP layer. What admission proves about them is narrow and the checks
// below pin both sides: it proves they are named and distinct, and it does not and
// cannot prove they hold this run's history, which stays the validity mask's job.
void test_gdp_history_pointers() {
    std::string err;

    // All four must be present for every needed layer, and the report names the
    // field that is missing, in q_conv_hist/k_conv_hist/v_conv_hist/ssm_hist order.
    const char* field_names[] = {"q_conv_hist", "k_conv_hist", "v_conv_hist", "ssm_hist"};
    for (int field = 0; field < nc_verify_gdp_history_fields; ++field) {
        fill_gdp_history(64);
        NcVerifyAdmission in = valid_admission();
        in.gdp_layers_needed = 1ull << 2;  // one needed layer, so the report is unambiguous
        in.gdp_history_valid = 1ull << 2;
        set_gdp_field(2, field, nullptr);
        NcVerifyWindow w;
        err.clear();
        CHECK(!nc_verify_admit(in, w, err));
        const std::string needle =
            std::string("layer slot 2 has no ") + field_names[field] + " history buffer";
        if (err.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL gdp pointer: field %d reported '%s'\n", field, err.c_str());
            ++g_failures;
        }
        CHECK(w.vlen == 0);
    }

    // A layer with all four buffers still needs its validity declaration: the
    // pointers never stand in for it.
    fill_gdp_history(64);
    NcVerifyAdmission in = valid_admission();
    in.gdp_layers_needed = 1ull << 2;
    in.gdp_history_valid = 0ull;
    NcVerifyWindow w;
    err.clear();
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("no valid GDP conv/ssm history for layer slot 2") != std::string::npos);

    // The other side of the same boundary: a validity declaration with no buffer
    // table is refused even though the mask says every needed layer is valid.
    fill_gdp_history(64);
    in = valid_admission();
    in.gdp_history = nullptr;
    err.clear();
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("no GDP history buffer table") != std::string::npos);
    // The caller-facing text names the engine's four history buffers, not the live
    // conv/ssm state, so the message cannot send a reader to the wrong arrays.
    CHECK(err.find("q_conv_hist") != std::string::npos);
    CHECK(err.find("k_conv_hist") != std::string::npos);
    CHECK(err.find("v_conv_hist") != std::string::npos);
    CHECK(err.find("ssm_hist") != std::string::npos);

    // A shared address is refused: the forward writes one history row per token
    // through all four buffers of every needed layer and the rollback then reads one
    // of them per buffer, so two names on one buffer would write one layer's history
    // twice and could restore another layer's row into it. Both directions are
    // covered, across layers and inside one layer.
    fill_gdp_history(64);
    in = valid_admission();
    set_gdp_field(2, 3, get_gdp_field(0, 3));
    err.clear();
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("layer slot 0 ssm_hist") != std::string::npos);
    CHECK(err.find("layer slot 2 ssm_hist") != std::string::npos);
    CHECK(err.find("are the same buffer") != std::string::npos);

    fill_gdp_history(64);
    in = valid_admission();
    set_gdp_field(0, 1, get_gdp_field(0, 0));
    err.clear();
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("layer slot 0 q_conv_hist") != std::string::npos);
    CHECK(err.find("layer slot 0 k_conv_hist") != std::string::npos);

    // Only needed layers are read and compared: an entry outside the needed mask may
    // point anywhere, including at a needed layer's buffer, and is ignored.
    fill_gdp_history(64);
    in = valid_admission();
    set_gdp_field(5, 3, get_gdp_field(0, 3));
    set_gdp_field(5, 0, nullptr);
    err.clear();
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.gdp_history_layers == 2);

    // The table is indexed by dense layer slot, not by position in the needed list:
    // with 32 slots and only layer 30 needed, the rejected entry is entry 30. A
    // table read by needed order would report slot 0 or read entry 0.
    fill_gdp_history(64);
    in = valid_admission();
    in.gdp_layers_needed = 1ull << 30;
    in.gdp_history_valid = 1ull << 30;
    set_gdp_field(30, 2, nullptr);
    err.clear();
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("layer slot 30 has no v_conv_hist history buffer") != std::string::npos);

    // The same dense mapping for a high slot with all 64 slots declared.
    fill_gdp_history(64);
    in = valid_admission();
    in.gdp_layer_slots = 64;
    in.gdp_layers_needed = 1ull << 63;
    in.gdp_history_valid = 1ull << 63;
    err.clear();
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.gdp_history_layers == 1);
    set_gdp_field(63, 3, get_gdp_field(62, 3));
    in.gdp_layers_needed = (1ull << 63) | (1ull << 62);
    in.gdp_history_valid = in.gdp_layers_needed;
    err.clear();
    CHECK(!nc_verify_admit(in, w, err));
    CHECK(err.find("layer slot 62 ssm_hist") != std::string::npos);

    // Bounds: the table needs gdp_layer_slots entries and nothing more. A two-entry
    // table is enough for two slots, and a needed bit outside those slots is refused
    // by the mask range check before the table is indexed at all - the sanitizer
    // builds make that a stack read if it ever regresses.
    {
        NcVerifyGdpHistoryPointers small[2] = {g_gdp_history[0], g_gdp_history[1]};
        NcVerifyAdmission bounded = valid_admission();
        bounded.gdp_layer_slots = 2;
        bounded.gdp_layers_needed = 0x3ull;
        bounded.gdp_history_valid = 0x3ull;
        bounded.gdp_history = small;
        err.clear();
        CHECK(nc_verify_admit(bounded, w, err));
        CHECK(w.gdp_history_layers == 2);

        bounded.gdp_layers_needed = 0x3ull | (1ull << 3);  // layer 3 does not exist
        bounded.gdp_history_valid = bounded.gdp_layers_needed;
        err.clear();
        CHECK(!nc_verify_admit(bounded, w, err));
        CHECK(err.find("outside the declared 2 layer slots") != std::string::npos);
    }

    std::puts("[PASS 11/14] every needed GDP layer supplies its four history buffers; presence is not validity.");
}

// Both public structures here are aggregates, so a brace initializer fills them in
// declaration order and inserting a field in the middle would silently reinterpret an
// existing positional initializer instead of failing to compile. Two things are pinned:
// the field order the name helper reports matches the declared member order, and the
// declaration order of both aggregates is the one documented in the header.
void test_aggregate_field_order_is_pinned() {
    static_assert(std::is_aggregate_v<NcVerifyGdpHistoryPointers>);
    static_assert(std::is_aggregate_v<NcVerifyAdmission>);
    static_assert(std::is_aggregate_v<NcVerifyWindow>);
    static_assert(std::is_aggregate_v<NcVerifyCommit>);

    // One distinct sentinel per field, filled in declaration order by a positional
    // initializer: if two members were swapped, the helper would report the wrong one.
    const int a = 0, b = 0, c = 0, d = 0;
    const NcVerifyGdpHistoryPointers positional{&a, &b, &c, &d};
    const void* by_index[] = {&a, &b, &c, &d};
    for (int field = 0; field < nc_verify_gdp_history_fields; ++field) {
        if (nc_verify_gdp_history_field(positional, field) != by_index[field]) {
            std::fprintf(stderr, "FAIL aggregate order: history field %d is not declaration position %d\n",
                         field, field);
            ++g_failures;
        }
    }
    // The engine order is q, k, v, ssm: the names must line up with those positions, so
    // a rejection naming a field cannot point at a different buffer.
    CHECK(std::string(nc_verify_gdp_history_field_name(0)) == "q_conv_hist");
    CHECK(std::string(nc_verify_gdp_history_field_name(1)) == "k_conv_hist");
    CHECK(std::string(nc_verify_gdp_history_field_name(2)) == "v_conv_hist");
    CHECK(std::string(nc_verify_gdp_history_field_name(3)) == "ssm_hist");
    CHECK(std::string(nc_verify_gdp_history_field_name(-1)) == "unknown");
    CHECK(std::string(nc_verify_gdp_history_field_name(nc_verify_gdp_history_fields)) == "unknown");
    CHECK(nc_verify_gdp_history_field(positional, -1) == nullptr);
    CHECK(nc_verify_gdp_history_field(positional, nc_verify_gdp_history_fields) == nullptr);

    // Declaration order of the two facts structures, as offsets that must strictly
    // increase. This is what a positional brace initializer relies on.
    const size_t hist_offsets[] = {offsetof(NcVerifyGdpHistoryPointers, q_conv_hist),
                                   offsetof(NcVerifyGdpHistoryPointers, k_conv_hist),
                                   offsetof(NcVerifyGdpHistoryPointers, v_conv_hist),
                                   offsetof(NcVerifyGdpHistoryPointers, ssm_hist)};
    for (int i = 1; i < nc_verify_gdp_history_fields; ++i) {
        CHECK(hist_offsets[i] > hist_offsets[i - 1]);
    }
    // New admission facts are appended: the GDP block ends with the history table and
    // the draft-source and target-selection facts follow it. A caller filling by name is
    // unaffected either way, which is what the header asks for.
    CHECK(offsetof(NcVerifyAdmission, capture_enabled) < offsetof(NcVerifyAdmission, n_gpus));
    CHECK(offsetof(NcVerifyAdmission, gdp_history_valid) < offsetof(NcVerifyAdmission, gdp_history));
    CHECK(offsetof(NcVerifyAdmission, gdp_history) < offsetof(NcVerifyAdmission, mtp_active));
    CHECK(offsetof(NcVerifyAdmission, mtp_active) < offsetof(NcVerifyAdmission, lookup_active));
    CHECK(offsetof(NcVerifyAdmission, lookup_active) < offsetof(NcVerifyAdmission, suffix_drafter_active));
    CHECK(offsetof(NcVerifyAdmission, suffix_drafter_active) <
          offsetof(NcVerifyAdmission, greedy_target_compare));
    // The cap was appended after every field that existed before it, so no earlier
    // offset moved. Three checks, because each alone leaves a hole: the offset says the
    // cap follows greedy_target_compare, the tail extent says nothing was appended after
    // it, and the arity count says nothing was inserted anywhere (an inserted field keeps
    // every named offset ordered and only shows up as a larger member count).
    CHECK(offsetof(NcVerifyAdmission, greedy_target_compare) <
          offsetof(NcVerifyAdmission, draft_cap_for_allocated_rows));
    CHECK(sizeof(NcVerifyAdmission) - offsetof(NcVerifyAdmission, draft_cap_for_allocated_rows) ==
          sizeof(int));

    // Concrete offsets, restated here so the guarantee is visible from the test as well
    // as from the header's static_asserts. Ordering alone cannot see a swap of two
    // members of the same type - peer_device/num_blocks and
    // gdp_layers_needed/gdp_history_valid are both such pairs - so these are the checks
    // that actually fail when one is transposed with its neighbour.
    CHECK(offsetof(NcVerifyAdmission, capture_enabled) == 0);
    CHECK(offsetof(NcVerifyAdmission, n_gpus) == 4);
    CHECK(offsetof(NcVerifyAdmission, peer_device) == 8);
    CHECK(offsetof(NcVerifyAdmission, num_blocks) == 12);
    CHECK(offsetof(NcVerifyAdmission, hidden) == 16);
    CHECK(offsetof(NcVerifyAdmission, requested_drafts) == 20);
    CHECK(offsetof(NcVerifyAdmission, max_chunk) == 24);
    CHECK(offsetof(NcVerifyAdmission, max_ctx) == 28);
    CHECK(offsetof(NcVerifyAdmission, window_pos) == 32);
    CHECK(offsetof(NcVerifyAdmission, active_pos) == 40);
    CHECK(offsetof(NcVerifyAdmission, gdp_layer_slots) == 48);
    CHECK(offsetof(NcVerifyAdmission, gdp_layers_needed) == 56);
    CHECK(offsetof(NcVerifyAdmission, gdp_history_valid) == 64);
    // Tail after the pointer, relative so it holds on any pointer width.
    CHECK(offsetof(NcVerifyAdmission, mtp_active) == offsetof(NcVerifyAdmission, gdp_history) + sizeof(void*));
    CHECK(offsetof(NcVerifyAdmission, draft_cap_for_allocated_rows) ==
          offsetof(NcVerifyAdmission, mtp_active) + 4);
    // 19 members: 18 before this slice plus the cap. 19 initializers are accepted and 20
    // are not; a field added anywhere makes 20 valid and fails this line.
    constexpr bool nineteen_ok = brace_init_ok_for_n<NcVerifyAdmission, 19>;
    constexpr bool twenty_ok = brace_init_ok_for_n<NcVerifyAdmission, 20>;
    CHECK(nineteen_ok);
    CHECK(!twenty_ok);

    // The window is an aggregate too, and gdp_history_layers is the field this slice
    // added. It sits after the layer mask it counts and before the state flags, so a
    // positional initializer that stops at gdp_layers keeps its meaning and anything
    // written past it is checked here by offset.
    CHECK(offsetof(NcVerifyWindow, base_pos) < offsetof(NcVerifyWindow, drafts));
    CHECK(offsetof(NcVerifyWindow, gdp_layers) < offsetof(NcVerifyWindow, gdp_history_layers));
    CHECK(offsetof(NcVerifyWindow, gdp_history_layers) < offsetof(NcVerifyWindow, committed));
    CHECK(offsetof(NcVerifyWindow, committed) < offsetof(NcVerifyWindow, poisoned));

    std::puts("[PASS 12/14] aggregate field order and the history field names are pinned.");
}

void test_live_cap_input() {
    NcVerifyAdmission base = valid_admission();
    NcVerifyWindow w;
    std::string err;

    // The field is opt-in: a caller that never sets it keeps the cap in force
    // today, so six drafts are still refused by default.
    NcVerifyAdmission in = base;
    CHECK(in.draft_cap_for_allocated_rows == nc_max_verify_drafts_live);
    in.requested_drafts = 6;
    expect_reject("default cap, six drafts", in, "live cap=5");
    in.requested_drafts = nc_max_verify_drafts_live;
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.drafts == nc_max_verify_drafts_live && w.vlen == nc_max_verify_drafts_live + 1);

    // The TensorFold cap admits every draft count a full 16-row block can carry,
    // and refuses the 16th: row 0 is the pending/base row, so 15 is the ceiling.
    in = base;
    in.draft_cap_for_allocated_rows = nc_max_verify_drafts_tensorfold;
    in.max_chunk = nc_max_verify_rows;
    for (int drafts = 1; drafts <= nc_max_verify_drafts_tensorfold; ++drafts) {
        in.requested_drafts = drafts;
        if (!nc_verify_admit(in, w, err)) {
            std::fprintf(stderr, "FAIL tensorfold cap refused %d drafts: %s\n", drafts, err.c_str());
            ++g_failures;
            continue;
        }
        CHECK(w.drafts == drafts && w.vlen == drafts + 1);
    }
    in.requested_drafts = nc_max_verify_drafts_tensorfold + 1;  // 16 drafts would need 17 rows
    expect_reject("tensorfold cap, sixteen drafts", in, "live cap=15");

    // A cap above the ceiling is clamped DOWN to it, never up to rows the buffers do
    // not have, and the refusal names the cap that was actually in force.
    in = base;
    in.draft_cap_for_allocated_rows = 64;
    in.requested_drafts = nc_max_verify_drafts_tensorfold;
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.drafts == nc_max_verify_drafts_tensorfold);
    in.requested_drafts = 16;
    expect_reject("clamped cap, sixteen drafts", in, "live cap=15");
    in.draft_cap_for_allocated_rows = INT_MAX;
    expect_reject("INT_MAX cap, sixteen drafts", in, "live cap=15");

    // Zero and negative fail closed instead of meaning "no drafts".
    in = base;
    in.draft_cap_for_allocated_rows = 0;
    expect_reject("cap zero", in, "the draft cap must be at least 1");
    in.draft_cap_for_allocated_rows = -4;
    expect_reject("cap negative", in, "the draft cap must be at least 1");
    in.draft_cap_for_allocated_rows = INT_MIN;
    expect_reject("cap INT_MIN", in, "the draft cap must be at least 1");

    // The cap only narrows: the one-chunk bound still wins when it is smaller.
    in = base;
    in.draft_cap_for_allocated_rows = nc_max_verify_drafts_tensorfold;
    in.requested_drafts = 5;
    in.max_chunk = 4;  // Vlen 6 would need two chunks
    expect_reject("cap cannot widen the chunk", in, "one-chunk limit 3");

    // A full 16-row window is admitted at both ends of the context and refused one
    // row past the UPPER end, without mutating the window on refusal. The lower end
    // is not refused with a dedicated case here because it is covered earlier: the
    // negative-position rejection in stage 2 asserts "leaves the context" for a
    // window below zero.
    in = base;
    in.draft_cap_for_allocated_rows = nc_max_verify_drafts_tensorfold;
    in.requested_drafts = nc_max_verify_drafts_tensorfold;
    in.max_chunk = nc_max_verify_rows;
    in.max_ctx = nc_max_verify_rows;
    in.window_pos = 0;
    in.active_pos = 0;
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.vlen == nc_max_verify_rows && w.base_pos == 0 && w.base_pos + w.vlen == in.max_ctx);
    in.max_ctx = 4096;
    in.window_pos = 4096 - nc_max_verify_rows;
    in.active_pos = in.window_pos;
    CHECK(nc_verify_admit(in, w, err));
    CHECK(w.base_pos + w.vlen == in.max_ctx);
    in.window_pos = 4096 - nc_max_verify_rows + 1;
    in.active_pos = in.window_pos;
    expect_reject("full window past the context", in, "leaves the context");

    std::puts("[PASS 13/14] the live-cap input narrows only, clamps above the 16-row ceiling and fails closed at zero.");
}

}  // namespace

int main() {
    test_admit_valid_and_derivations();
    test_admission_rejections();
    test_one_chunk_bound_matches_shared_plan();
    test_commit_accepted_range();
    test_commit_failures_poison();
    test_no_substituted_draft_source();
    test_committed_window_is_not_reusable();
    test_tap_prefix_is_base_and_accepted_drafts();
    test_gdp_mask_is_dense_gdp_index();
    test_other_draft_sources_refused_before_everything();
    test_gdp_history_pointers();
    test_aggregate_field_order_is_pinned();
    test_live_cap_input();
    test_multi_gpu_opt_in();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: test_verify_commit_plan (%d failed checks)\n", g_failures);
        return 1;
    }
    std::puts("PASS: test_verify_commit_plan");
    return 0;
}
