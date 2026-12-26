// engine/tests/nemochonk/test_prefill_chunk.cpp
//
// Host-only checks for engine/include/strata/nemochonk/nc_prefill_chunk.hpp. No CUDA, no GPU, no
// files, no network. The fake engine implements the real NcEngine prefill surface, the real capture
// gate (nc_dflash2_tap_forward_request_ok) and the engine's internal chunk loop, so the seam is
// compared against the engine's own behaviour.
//
// The hook answers bool and may set err. Cases 1-15 check the chunking itself; case 16 checks that a
// refused slice stops the drive before the next forward, which is what makes the hook safe to use
// for consuming a tap ring that the next forward overwrites.
//
// Registered as the CTest target test_prefill_chunk: in engine/CMakeLists.txt for host builds, and
// when STRATA_BUILD_NEMOCHONK_PACK is on in engine/src/nemochonk/pack/CMakeLists.txt through
// nemochonk_add_test. Run it with ctest -R '^test_prefill_chunk$'.
// =============================================================================

#include "strata/nemochonk/nc_dflash2_taps.hpp"
#include "strata/nemochonk/nc_prefill_chunk.hpp"

#include <algorithm>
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

struct HookEntry {
    NcPrefillSlice slice;
    std::vector<int> ring;
};

// A hook that offers the seam's readiness question, as NcDflash2PrefillHook does. It counts the
// question separately from the slices, because the seam must ask it once and refuse before the
// first forward rather than once per slice. The counts live beside the hook, not in it: the seam
// takes its hook by value, so a copy has to report into the same place.
struct ProbeState {
    int ready_calls = 0;
    int slice_calls = 0;
    std::vector<NcPrefillSlice> slices;
};

struct ReadyProbe {
    explicit ReadyProbe(ProbeState* state) : st(state) {}

    ProbeState* st = nullptr;
    bool refuse = false;
    std::string why;

    bool ready(std::string& err) {
        ++st->ready_calls;
        if (!refuse) return true;
        err = why;
        return false;
    }

    bool operator()(const NcPrefillSlice& slice, std::string&) {
        ++st->slice_calls;
        st->slices.push_back(slice);
        return true;
    }
};

// One prefill slice as the fake engine saw it. A single public forward_tokens call can produce
// several entries, because the engine chunks internally.
struct FakeSlice {
    bool emb = false;
    int engine_call = 0;
    int start = 0;
    int rows = 0;
    bool need_full_logits = false;
    bool out_logits = false;
    bool out_greedy = false;
    bool ok = true;
    std::vector<int> ids;
    int emb_offset = -1;
};

struct FakeSample {
    int rows = 0;
    float temp = 0.0f;
    float top_p = 0.0f;
    float min_p = 0.0f;
    int top_k = 0;
    uint64_t seed = 0;
};

// Implements the NcEngine prefill surface the seam uses: cur_pos/max_ctx/max_chunk,
// dflash2_taps_enabled, forward_tokens, forward_and_sample, forward_embeddings_bf16.
struct FakeEngine {
    int pos = 0;
    int max_ctx_ = 4096;
    int max_chunk_ = 8;
    bool taps_enabled = false;
    int fail_at_slice = -1;
    std::string injected_err = "injected forward failure";
    int attempts = 0;
    int engine_calls = 0;
    int vocab = 6;
    const uint16_t* emb_base = nullptr;
    std::vector<FakeSlice> slices;
    std::vector<FakeSample> samples;
    // Stand-in for the tap ring: the rows the last successful internal slice wrote.
    std::vector<int> ring;

    int cur_pos() const { return pos; }
    int max_ctx() const { return max_ctx_; }
    int max_chunk() const { return max_chunk_; }
    bool dflash2_taps_enabled() const { return taps_enabled; }

    std::vector<float> logits_for(int last_tok) const {
        std::vector<float> l((size_t)vocab);
        for (int i = 0; i < vocab; ++i) {
            l[(size_t)i] = (float)(((last_tok * 7 + i * 3) % 11) - 5) * 0.25f;
        }
        return l;
    }
    int greedy_for(int last_tok) const {
        const std::vector<float> l = logits_for(last_tok);
        int best = 0;
        for (int i = 1; i < vocab; ++i) {
            if (l[(size_t)i] > l[(size_t)best]) best = i;
        }
        return best;
    }
    int sampled_for(uint64_t seed, int last_tok) const {
        const std::vector<float> l = logits_for(last_tok);
        // The offset is deliberately arbitrary, but it must be well defined: l[0] is a signed logit,
        // so a negative value converted straight to uint64_t is UB. Hashing the two's-complement bits
        // keeps the value deterministic without relying on that conversion.
        int32_t offset = 0;
        const float scaled = l[0] * 32.0f;
        std::memcpy(&offset, &scaled, sizeof(offset));
        const uint64_t mixed = (uint64_t)(uint32_t)offset;
        return (int)((seed * 2654435761u + mixed) % (uint64_t)vocab);
    }

    bool forward_tokens(const int* ids, int T, bool need_full_logits,
                        std::vector<float>* out_last_logits, int* out_greedy_id,
                        std::string& err) {
        ++attempts;
        if (!nc_dflash2_tap_forward_request_ok(taps_enabled, T, max_chunk_, err)) return false;
        if (T <= 0) return true;
        if (!ids) { err = "forward_tokens: token_ids is null"; return false; }
        if ((int64_t)pos + (int64_t)T > (int64_t)max_ctx_) {
            err = nc_prefill_context_overflow(pos, T, max_ctx_);
            return false;
        }
        ++engine_calls;
        const int engine_call = engine_calls;
        // load() resolves an auto max_chunk to 256..4096, so a non-capturing engine never runs
        // with a chunk below 1; model that rather than looping on zero rows.
        const int cap = max_chunk_ >= 1 ? max_chunk_ : T;
        int done = 0;
        while (done < T) {
            const int chunk = std::min(T - done, cap);
            const bool last = (done + chunk == T);
            FakeSlice s;
            s.engine_call = engine_call;
            s.start = pos;
            s.rows = chunk;
            s.ids.assign(ids + done, ids + done + chunk);
            s.need_full_logits = need_full_logits && last;
            s.out_logits = need_full_logits && last && out_last_logits != nullptr;
            s.out_greedy = last && out_greedy_id != nullptr;
            s.ok = ((int)slices.size() != fail_at_slice);
            slices.push_back(s);
            if (!s.ok) { err = injected_err; return false; }
            pos += chunk;
            ring = s.ids;
            done += chunk;
            if (last) {
                if (need_full_logits && out_last_logits) *out_last_logits = logits_for(s.ids.back());
                if (out_greedy_id) *out_greedy_id = greedy_for(s.ids.back());
            }
        }
        return true;
    }

    bool forward_embeddings_bf16(const uint16_t* emb, int T, bool need_full_logits,
                                 std::vector<float>* out_last_logits, int* out_greedy_id,
                                 std::string& err) {
        ++attempts;
        if (!nc_dflash2_tap_forward_request_ok(taps_enabled, T, max_chunk_, err)) return false;
        if (T <= 0) return true;
        if (!emb) { err = "forward_embeddings_bf16: emb is null"; return false; }
        if ((int64_t)pos + (int64_t)T > (int64_t)max_ctx_) {
            err = nc_prefill_context_overflow(pos, T, max_ctx_);
            return false;
        }
        ++engine_calls;
        const int engine_call = engine_calls;
        const int cap = max_chunk_ >= 1 ? max_chunk_ : T;
        int done = 0;
        while (done < T) {
            const int chunk = std::min(T - done, cap);
            const bool last = (done + chunk == T);
            FakeSlice s;
            s.emb = true;
            s.engine_call = engine_call;
            s.start = pos;
            s.rows = chunk;
            s.emb_offset = emb_base ? (int)(emb - emb_base) + done : done;
            s.need_full_logits = need_full_logits && last;
            s.out_logits = need_full_logits && last && out_last_logits != nullptr;
            s.out_greedy = last && out_greedy_id != nullptr;
            s.ok = ((int)slices.size() != fail_at_slice);
            slices.push_back(s);
            if (!s.ok) { err = injected_err; return false; }
            pos += chunk;
            // Ring stand-in for vision rows: the slice's first embedding index.
            ring.assign(1, s.emb_offset);
            done += chunk;
        }
        return true;
    }

    bool forward_and_sample(const int* ids, int T, float temp, float top_p, float min_p, int top_k,
                            uint64_t seed, int* out_id, std::string& err) {
        ++attempts;
        if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
        samples.push_back(FakeSample{T, temp, top_p, min_p, top_k, seed});
        if (temp <= 0.0f) return forward_tokens(ids, T, false, nullptr, out_id, err);
        if (!forward_tokens(ids, T, true, nullptr, nullptr, err)) return false;
        *out_id = sampled_for(seed, ids ? ids[T - 1] : 0);
        return true;
    }
};

std::vector<int> make_ids(int n, int first = 100) {
    std::vector<int> ids((size_t)(n > 0 ? n : 0));
    for (int i = 0; i < n; ++i) ids[(size_t)i] = first + i * 13;
    return ids;
}

bool same_ids(const std::vector<int>& a, const std::vector<int>& b) { return a == b; }

// Fresh reference engine: the engine's own non-capturing one-shot answer.
bool one_shot_sampled(int n, int entry_pos, int max_chunk, const NcPrefillSample& sp, int* out_id) {
    FakeEngine eng;
    eng.pos = entry_pos;
    eng.max_chunk_ = max_chunk;
    const std::vector<int> ids = make_ids(n);
    std::string err;
    return eng.forward_and_sample(ids.data(), n, sp.temp, sp.top_p, sp.min_p, sp.top_k, sp.seed,
                                  out_id, err);
}

// Exactly the CLI's op list (nc_main.cpp image branch): text before each placeholder, the vision
// tokens, [IMG_END], then the text after. prompt_end is the CLI's effective_prompt_tokens.
struct Op {
    bool is_image = false;
    std::vector<int> ids;
    std::vector<uint16_t> emb;   // image rows * dim values
    int rows = 0;                // tokens this op forwards
    int len() const { return rows; }
};

}  // namespace

int main() {
    // 1. Capture off: exactly one engine call even when n spans several internal chunks, the hook
    //    never runs, and prompt_end is never inspected (any value is accepted and ignored).
    for (int bogus_end : {0, -1, 1000000}) {
        FakeEngine eng;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(40);
        std::vector<float> logits;
        int greedy = -1;
        int hook_calls = 0;
        std::string err;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 40, bogus_end, true, &logits,
                                                  &greedy, err, hook);
        CHECK(ok);
        CHECK(err.empty());
        CHECK(eng.attempts == 1);
        CHECK(eng.engine_calls == 1);
        CHECK(hook_calls == 0);
        CHECK(eng.slices.size() == 5);
        for (size_t i = 0; i < eng.slices.size(); ++i) {
            CHECK(eng.slices[i].start == (int)i * 8);
            CHECK(eng.slices[i].rows == 8);
            CHECK(eng.slices[i].need_full_logits == (i + 1 == eng.slices.size()));
            CHECK(eng.slices[i].out_greedy == (i + 1 == eng.slices.size()));
        }
        CHECK(eng.pos == 40);
        CHECK((int)logits.size() == eng.vocab);
        CHECK(greedy == eng.greedy_for(ids.back()));
    }

    // 2. Capture off, sampling and embeddings: one call each, every sampler parameter forwarded
    //    verbatim, no hook.
    {
        FakeEngine eng;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(21);
        NcPrefillSample sp;
        sp.temp = 0.55f;
        sp.top_p = 0.75f;
        sp.min_p = 0.05f;
        sp.top_k = 17;
        sp.seed = 424242;
        int out_id = -1;
        int hook_calls = 0;
        std::string err;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_sample_chunked(eng, ids.data(), 21, -999, sp, &out_id, err, hook);
        CHECK(ok);
        CHECK(eng.engine_calls == 1);
        CHECK(eng.samples.size() == 1);
        CHECK(eng.samples[0].rows == 21);
        CHECK(eng.samples[0].temp == sp.temp);
        CHECK(eng.samples[0].top_p == sp.top_p);
        CHECK(eng.samples[0].min_p == sp.min_p);
        CHECK(eng.samples[0].top_k == sp.top_k);
        CHECK(eng.samples[0].seed == sp.seed);
        CHECK(hook_calls == 0);
        int ref_id = -1;
        CHECK(one_shot_sampled(21, 0, 8, sp, &ref_id));
        CHECK(out_id == ref_id);
    }
    {
        FakeEngine eng;
        eng.max_chunk_ = 8;
        const int dim = 3;
        std::vector<uint16_t> img((size_t)(21 * dim));
        for (size_t i = 0; i < img.size(); ++i) img[i] = (uint16_t)i;
        eng.emb_base = img.data();
        std::vector<float> logits;
        int greedy = -1;
        int hook_calls = 0;
        std::string err;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_embeddings_chunked(eng, img.data(), 21, dim, -999, true, &logits,
                                                      &greedy, err, hook);
        CHECK(ok);
        CHECK(err.empty());
        CHECK(eng.engine_calls == 1);
        CHECK(eng.slices.size() == 3);
        CHECK(eng.slices[0].emb_offset == 0);
        CHECK(hook_calls == 0);
        CHECK(eng.pos == 21);
    }

    // 3. Capture on, short prompts (n < max_chunk, n == max_chunk): one call, one hook, prompt_end
    //    reported unchanged.
    for (int n : {1, 5, 8}) {
        FakeEngine eng;
        eng.max_chunk_ = 8;
        eng.taps_enabled = true;
        std::vector<int> ids = make_ids(n);
        std::vector<float> logits;
        int greedy = -1;
        std::vector<HookEntry> hooks;
        std::string err;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), n, n, true, &logits, &greedy,
                                                  err, hook);
        CHECK(ok);
        CHECK(err.empty());
        CHECK(eng.engine_calls == 1);
        CHECK(eng.slices.size() == 1);
        CHECK(eng.slices[0].rows == n);
        CHECK(eng.slices[0].start == 0);
        CHECK(hooks.size() == 1);
        CHECK(hooks[0].slice.index == 0);
        CHECK(hooks[0].slice.start == 0);
        CHECK(hooks[0].slice.rows == n);
        CHECK(hooks[0].slice.prompt_end == n);
        CHECK(same_ids(hooks[0].ring, ids));
        CHECK(eng.pos == n);
    }

    // 4. Invalid max_chunk with capture on (0, negative): the seam does not chunk, the engine's own
    //    gate refuses, nothing is mutated and no hook runs. Capture off with max_chunk 0 still makes
    //    exactly one unchanged call.
    for (int bad_chunk : {0, -3}) {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = bad_chunk;
        std::vector<int> ids = make_ids(5);
        std::string err;
        std::string gate_err;
        nc_dflash2_tap_forward_request_ok(true, 5, bad_chunk, gate_err);
        int hook_calls = 0;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 5, 5, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == gate_err);
        CHECK(eng.attempts == 1);
        CHECK(eng.slices.empty());
        CHECK(eng.pos == 0);
        CHECK(hook_calls == 0);
    }
    {
        FakeEngine eng;
        eng.max_chunk_ = 0;
        std::vector<int> ids = make_ids(5);
        std::string err;
        int hook_calls = 0;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), 5, 5, false, nullptr, nullptr, err, hook));
        CHECK(err.empty());
        CHECK(eng.attempts == 1);
        CHECK(eng.engine_calls == 1);
        CHECK(eng.pos == 5);
        CHECK(hook_calls == 0);
    }
    {
        // max_chunk 1 with capture on: every slice is one row.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 1;
        std::vector<int> ids = make_ids(4);
        std::vector<HookEntry> hooks;
        std::string err;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), 4, 4, true, nullptr, nullptr, err, hook));
        CHECK(err.empty());
        CHECK(eng.engine_calls == 4);
        CHECK(hooks.size() == 4);
        for (int i = 0; i < 4; ++i) {
            CHECK(hooks[(size_t)i].slice.index == i);
            CHECK(hooks[(size_t)i].slice.start == i);
            CHECK(hooks[(size_t)i].slice.rows == 1);
            CHECK(hooks[(size_t)i].slice.prompt_end == 4);
            CHECK(same_ids(hooks[(size_t)i].ring, std::vector<int>(1, ids[(size_t)i])));
        }
        CHECK(eng.pos == 4);
    }

    // 5. T <= 0 passes through unchanged: one attempt, capture off stays a no-op, capture on keeps
    //    the engine's own fail-closed text even with an unusable prompt_end.
    {
        FakeEngine eng;
        int hook_calls = 0;
        std::string err;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_tokens_chunked(eng, nullptr, 0, -5, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(ok);
        CHECK(err.empty());
        CHECK(eng.attempts == 1);
        CHECK(eng.slices.empty());
        CHECK(eng.pos == 0);
        CHECK(hook_calls == 0);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        std::string err;
        std::string gate_err;
        nc_dflash2_tap_forward_request_ok(true, 0, eng.max_chunk_, gate_err);
        int hook_calls = 0;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_tokens_chunked(eng, nullptr, 0, -5, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == gate_err);
        CHECK(!err.empty());
        CHECK(eng.attempts == 1);
        CHECK(eng.slices.empty());
        CHECK(eng.pos == 0);
        CHECK(hook_calls == 0);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        std::string err;
        int hook_calls = 0;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_tokens_chunked(eng, nullptr, -7, -7, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err.find("requires 1 <= T <= max_chunk") != std::string::npos);
        CHECK(eng.attempts == 1);
        CHECK(hook_calls == 0);
    }

    // 6. Capture on, segment longer than max_ctx: checked before the first forward.
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 16;
        std::vector<int> ids = make_ids(24);
        std::string err;
        int hook_calls = 0;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 24, 24, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == nc_prefill_context_overflow(0, 24, 16));
        CHECK(eng.attempts == 0);
        CHECK(eng.slices.empty());
        CHECK(eng.pos == 0);
        CHECK(hook_calls == 0);
    }
    {
        // 10 + 24 = 34 > 32; each single slice would have fitted.
        FakeEngine eng;
        eng.pos = 10;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 32;
        std::vector<int> ids = make_ids(24);
        std::string err;
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 24, 34, false, nullptr, nullptr,
                                                  err);
        CHECK(!ok);
        CHECK(err == nc_prefill_context_overflow(10, 24, 32));
        CHECK(eng.attempts == 0);
        CHECK(eng.pos == 10);
    }
    {
        // Capture off keeps the engine's own one-call overflow text.
        FakeEngine eng;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 16;
        std::vector<int> ids = make_ids(24);
        std::string err;
        int hook_calls = 0;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 24, 24, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == nc_prefill_context_overflow(0, 24, 16));
        CHECK(eng.attempts == 1);
        CHECK(eng.slices.empty());
        CHECK(eng.pos == 0);
        CHECK(hook_calls == 0);
    }

    // 7. Capture on, chunked tokens: engine-identical slices, increasing absolute positions, logits
    //    and greedy only on the last slice, hook after each success before the next forward.
    {
        FakeEngine eng;
        eng.pos = 5;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        std::vector<int> ids = make_ids(21);
        std::vector<float> logits;
        int greedy = -1;
        std::vector<HookEntry> hooks;
        std::string err;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 21, 26, true, &logits, &greedy,
                                                  err, hook);
        CHECK(ok);
        CHECK(err.empty());
        CHECK(eng.engine_calls == 3);
        CHECK(eng.slices.size() == 3);
        const int rows[3] = {8, 8, 5};
        for (int i = 0; i < 3; ++i) {
            CHECK(eng.slices[(size_t)i].rows == rows[i]);
            CHECK(eng.slices[(size_t)i].start == 5 + i * 8);
            CHECK(eng.slices[(size_t)i].need_full_logits == (i == 2));
            CHECK(eng.slices[(size_t)i].out_logits == (i == 2));
            CHECK(eng.slices[(size_t)i].out_greedy == (i == 2));
        }
        CHECK(same_ids(eng.slices[0].ids, std::vector<int>(ids.begin(), ids.begin() + 8)));
        CHECK(same_ids(eng.slices[2].ids, std::vector<int>(ids.begin() + 16, ids.end())));
        CHECK(hooks.size() == 3);
        for (int i = 0; i < 3; ++i) {
            CHECK(hooks[(size_t)i].slice.index == i);
            CHECK(hooks[(size_t)i].slice.start == 5 + i * 8);
            CHECK(hooks[(size_t)i].slice.rows == rows[i]);
            CHECK(hooks[(size_t)i].slice.prompt_end == 26);
            CHECK(same_ids(hooks[(size_t)i].ring, eng.slices[(size_t)i].ids));
        }
        CHECK(eng.pos == 26);
        CHECK(greedy == eng.greedy_for(ids.back()));
        CHECK((int)logits.size() == eng.vocab);
    }
    {
        // n = max_chunk + 1: two slices [max_chunk, 1].
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(9);
        std::string err;
        std::vector<HookEntry> hooks;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 9, 9, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(ok);
        CHECK(eng.engine_calls == 2);
        CHECK(eng.slices.size() == 2);
        CHECK(eng.slices[0].rows == 8);
        CHECK(eng.slices[1].rows == 1);
        CHECK(eng.slices[1].start == 8);
        CHECK(hooks.size() == 2);
        CHECK(hooks[1].slice.prompt_end == 9);
    }

    // 8. Sampling with capture on: one sampler call on the last slice, every parameter forwarded
    //    verbatim, and the result equals one forward_and_sample over the whole n with the same
    //    parameters (a fresh reference engine per comparison). This is engine equivalence only;
    //    host-side sampling from logits is the caller's own sampler.
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(21);
        NcPrefillSample sp;
        sp.temp = 0.8f;
        sp.top_p = 0.95f;
        sp.min_p = 0.02f;
        sp.top_k = 40;
        sp.seed = 12345;
        int out_id = -1;
        std::string err;
        std::vector<HookEntry> hooks;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        const bool ok = nc_prefill_sample_chunked(eng, ids.data(), 21, 21, sp, &out_id, err, hook);
        CHECK(ok);
        CHECK(err.empty());
        CHECK(eng.engine_calls == 3);
        CHECK(eng.samples.size() == 1);
        CHECK(eng.samples[0].rows == 5);
        CHECK(eng.samples[0].temp == sp.temp);
        CHECK(eng.samples[0].top_p == sp.top_p);
        CHECK(eng.samples[0].min_p == sp.min_p);
        CHECK(eng.samples[0].top_k == sp.top_k);
        CHECK(eng.samples[0].seed == sp.seed);
        CHECK(hooks.size() == 3);
        int ref_id = -1;
        CHECK(one_shot_sampled(21, 0, 8, sp, &ref_id));
        CHECK(out_id == ref_id);
    }
    {
        // temp <= 0 keeps the engine's greedy path.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(21);
        NcPrefillSample sp;
        sp.temp = 0.0f;
        sp.seed = 999;
        int out_id = -1;
        std::string err;
        const bool ok = nc_prefill_sample_chunked(eng, ids.data(), 21, 21, sp, &out_id, err);
        CHECK(ok);
        CHECK(eng.samples.size() == 1);
        CHECK(eng.samples[0].rows == 5);
        CHECK(eng.samples[0].seed == sp.seed);
        CHECK(out_id == eng.greedy_for(ids.back()));
    }
    {
        // Short sample prompt: one sampler call, one engine call.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(4);
        NcPrefillSample sp;
        sp.temp = 0.7f;
        sp.top_p = 0.9f;
        sp.seed = 77;
        int out_id = -1;
        std::string err;
        const bool ok = nc_prefill_sample_chunked(eng, ids.data(), 4, 4, sp, &out_id, err);
        CHECK(ok);
        CHECK(eng.engine_calls == 1);
        CHECK(eng.samples.size() == 1);
        CHECK(eng.samples[0].rows == 4);
        CHECK(eng.samples[0].top_p == sp.top_p);
        int ref_id = -1;
        CHECK(one_shot_sampled(4, 0, 8, sp, &ref_id));
        CHECK(out_id == ref_id);
    }
    {
        // Fast-path parameters (top_p 1, top_k 0, min_p 0) reach the single sampler call unchanged,
        // so the engine's Gumbel kernel sees exactly what the caller asked for. The parameters that
        // select the filtered std::mt19937_64 path are covered above.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(21);
        NcPrefillSample sp;
        sp.temp = 1.0f;
        sp.top_p = 1.0f;
        sp.min_p = 0.0f;
        sp.top_k = 0;
        sp.seed = 2024;
        int out_id = -1;
        std::string err;
        const bool ok = nc_prefill_sample_chunked(eng, ids.data(), 21, 21, sp, &out_id, err);
        CHECK(ok);
        CHECK(eng.engine_calls == 3);
        CHECK(eng.samples.size() == 1);
        CHECK(eng.samples[0].rows == 5);
        CHECK(eng.samples[0].temp == sp.temp);
        CHECK(eng.samples[0].top_p == 1.0f);
        CHECK(eng.samples[0].min_p == 0.0f);
        CHECK(eng.samples[0].top_k == 0);
        CHECK(eng.samples[0].seed == sp.seed);
        int ref_id = -1;
        CHECK(one_shot_sampled(21, 0, 8, sp, &ref_id));
        CHECK(out_id == ref_id);
    }

    // 9. Embeddings with capture on: slices start at off * dim, the hook observes each slice's own
    //    ring rows (its own region), and a non-positive dim is refused before the first forward.
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        const int dim = 3;
        const int n = 21;
        std::vector<uint16_t> emb((size_t)(n * dim));
        for (size_t i = 0; i < emb.size(); ++i) emb[i] = (uint16_t)i;
        eng.emb_base = emb.data();
        std::string err;
        std::vector<HookEntry> hooks;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        const bool ok = nc_prefill_embeddings_chunked(eng, emb.data(), n, dim, n, false, nullptr,
                                                     nullptr, err, hook);
        CHECK(ok);
        CHECK(err.empty());
        CHECK(eng.engine_calls == 3);
        CHECK(eng.slices.size() == 3);
        CHECK(eng.slices[0].emb_offset == 0);
        CHECK(eng.slices[1].emb_offset == 8 * dim);
        CHECK(eng.slices[2].emb_offset == 16 * dim);
        CHECK(hooks.size() == 3);
        for (int i = 0; i < 3; ++i) {
            const int rows = (i < 2) ? 8 : 5;
            CHECK(hooks[(size_t)i].slice.index == i);
            CHECK(hooks[(size_t)i].slice.start == i * 8);
            CHECK(hooks[(size_t)i].slice.rows == rows);
            CHECK(hooks[(size_t)i].slice.prompt_end == n);
            CHECK(same_ids(hooks[(size_t)i].ring, std::vector<int>(1, i * 8 * dim)));
        }
        CHECK(eng.pos == n);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        const int dim = 3;
        std::vector<uint16_t> emb((size_t)(21 * dim), 0);
        eng.emb_base = emb.data();
        std::string err;
        const bool ok = nc_prefill_embeddings_chunked(eng, emb.data(), 21, 0, 21, false, nullptr,
                                                     nullptr, err);
        CHECK(!ok);
        CHECK(err.find("embedding dim=0 must be positive") != std::string::npos);
        CHECK(eng.attempts == 0);
        CHECK(eng.pos == 0);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        const int dim = 3;
        std::vector<uint16_t> emb((size_t)(4 * dim), 0);
        eng.emb_base = emb.data();
        std::string err;
        const bool ok = nc_prefill_embeddings_chunked(eng, emb.data(), 4, dim, 4, false, nullptr,
                                                     nullptr, err);
        CHECK(ok);
        CHECK(eng.engine_calls == 1);
        CHECK(eng.slices.size() == 1);
        CHECK(eng.slices[0].emb_offset == 0);
    }

    // 10. First-slice failure: one attempt, the engine's error, no hook, no state change and the
    //     caller's outputs untouched.
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        eng.fail_at_slice = 0;
        std::vector<int> ids = make_ids(21);
        std::vector<float> logits;
        int greedy = -1234;
        int hook_calls = 0;
        std::string err;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 21, 21, true, &logits, &greedy,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == eng.injected_err);
        CHECK(eng.attempts == 1);
        CHECK(eng.slices.size() == 1);
        CHECK(eng.pos == 0);
        CHECK(hook_calls == 0);
        CHECK(greedy == -1234);
        CHECK(logits.empty());
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        eng.fail_at_slice = 0;
        std::vector<int> ids = make_ids(21);
        NcPrefillSample sp;
        sp.temp = 0.8f;
        sp.seed = 4242;
        int out_id = -777;
        std::string err;
        const bool ok = nc_prefill_sample_chunked(eng, ids.data(), 21, 21, sp, &out_id, err);
        CHECK(!ok);
        CHECK(err == eng.injected_err);
        CHECK(eng.attempts == 1);            // the first slice fails before any sampler call
        CHECK(eng.samples.empty());
        CHECK(eng.pos == 0);
        CHECK(out_id == -777);
    }
    {
        // Failure in the middle keeps the state earlier slices wrote and still reports failure.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.fail_at_slice = 2;
        std::vector<int> ids = make_ids(21);
        std::vector<float> logits;
        int greedy = -1234;
        std::vector<HookEntry> hooks;
        std::string err;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 21, 21, true, &logits, &greedy,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == eng.injected_err);
        CHECK(eng.engine_calls == 3);
        CHECK(eng.slices.size() == 3);
        CHECK(!eng.slices[2].ok);
        CHECK(eng.pos == 16);
        CHECK(hooks.size() == 2);
        CHECK(hooks[0].slice.index == 0);
        CHECK(hooks[1].slice.index == 1);
        CHECK(greedy == -1234);
        CHECK(logits.empty());
    }
    {
        // Sampling fails on the last slice after the earlier slices succeeded. This is the engine's
        // temp > 0 path, which forwards first and only then draws, so no token is produced: the hook
        // ran for the slices that were written and the caller's out_id stays untouched.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.fail_at_slice = 2;
        std::vector<int> ids = make_ids(21);
        NcPrefillSample sp;
        sp.temp = 0.8f;
        sp.top_p = 0.9f;
        sp.min_p = 0.0f;
        sp.top_k = 20;
        sp.seed = 777;
        int out_id = -321;
        std::vector<HookEntry> hooks;
        std::string err;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        const bool ok = nc_prefill_sample_chunked(eng, ids.data(), 21, 21, sp, &out_id, err, hook);
        CHECK(!ok);
        CHECK(err == eng.injected_err);
        CHECK(eng.engine_calls == 3);
        CHECK(eng.slices.size() == 3);
        CHECK(!eng.slices[2].ok);
        CHECK(eng.pos == 16);
        CHECK(hooks.size() == 2);
        CHECK(hooks[0].slice.start == 0);
        CHECK(hooks[1].slice.start == 8);
        for (const HookEntry& h : hooks) CHECK(h.slice.prompt_end == 21);
        CHECK(out_id == -321);
    }

    // 11. Equivalence sweep against the engine's own non-capturing one-shot run, with a fresh
    //     reference engine per comparison, plus exact slice plans.
    {
        const int chunks[] = {1, 2, 3, 5, 8};
        const int lens[] = {1, 2, 7, 8, 9, 17, 23};
        const int entries[] = {0, 3};
        for (int mc : chunks) {
            for (int n : lens) {
                for (int entry : entries) {
                    const std::vector<int> ids = make_ids(n);
                    const int end = entry + n;
                    NcPrefillSample sp;
                    sp.temp = 0.9f;
                    sp.top_p = 0.85f;
                    sp.min_p = 0.01f;
                    sp.top_k = 12;
                    sp.seed = (uint64_t)(mc * 1000 + n * 10 + entry);

                    FakeEngine ref_eng;
                    ref_eng.pos = entry;
                    ref_eng.max_chunk_ = mc;
                    std::vector<float> ref_logits;
                    int ref_greedy = -1;
                    std::string ref_err;
                    CHECK(ref_eng.forward_tokens(ids.data(), n, true, &ref_logits, &ref_greedy,
                                                 ref_err));
                    int ref_sampled = -1;
                    CHECK(one_shot_sampled(n, entry, mc, sp, &ref_sampled));

                    FakeEngine eng;
                    eng.pos = entry;
                    eng.taps_enabled = true;
                    eng.max_chunk_ = mc;
                    std::vector<float> logits;
                    int greedy = -1;
                    std::vector<HookEntry> hooks;
                    std::string err;
                    auto hook = [&](const NcPrefillSlice& s, std::string&) {
                        hooks.push_back(HookEntry{s, eng.ring});
                        return true;
                    };
                    CHECK(nc_prefill_tokens_chunked(eng, ids.data(), n, end, true, &logits,
                                                    &greedy, err, hook));
                    CHECK(err.empty());
                    CHECK(logits == ref_logits);
                    CHECK(greedy == ref_greedy);
                    CHECK(eng.pos == end);

                    int sampled = -1;
                    FakeEngine seng;
                    seng.pos = entry;
                    seng.taps_enabled = true;
                    seng.max_chunk_ = mc;
                    CHECK(nc_prefill_sample_chunked(seng, ids.data(), n, end, sp, &sampled, err));
                    CHECK(sampled == ref_sampled);
                    CHECK(seng.samples.size() == 1);
                    CHECK(seng.samples[0].seed == sp.seed);
                    CHECK(seng.samples[0].temp == sp.temp);
                    CHECK(seng.samples[0].top_p == sp.top_p);
                    CHECK(seng.samples[0].min_p == sp.min_p);
                    CHECK(seng.samples[0].top_k == sp.top_k);

                    const int want_slices = (n + mc - 1) / mc;
                    CHECK((int)eng.slices.size() == want_slices);
                    CHECK((int)hooks.size() == want_slices);
                    int off = 0;
                    for (int i = 0; i < want_slices; ++i) {
                        const int rows = std::min(n - off, mc);
                        CHECK(eng.slices[(size_t)i].rows == rows);
                        CHECK(eng.slices[(size_t)i].start == entry + off);
                        CHECK(eng.slices[(size_t)i].need_full_logits == (i + 1 == want_slices));
                        CHECK(hooks[(size_t)i].slice.index == i);
                        CHECK(hooks[(size_t)i].slice.start == entry + off);
                        CHECK(hooks[(size_t)i].slice.rows == rows);
                        CHECK(hooks[(size_t)i].slice.prompt_end == end);
                        CHECK(same_ids(hooks[(size_t)i].ring, eng.slices[(size_t)i].ids));
                        off += rows;
                    }
                    CHECK(off == n);
                    CHECK(seng.samples[0].rows == eng.slices.back().rows);
                }
            }
        }
    }

    // 12. CLI segmented accounting, exactly as nc_main.cpp builds it: one image placeholder is
    //     replaced by its vision tokens plus [IMG_END], so the request grows by
    //     (image_tokens + 1) - 1 and effective_prompt_tokens is the absolute end.
    {
        const int reused = 4;
        std::vector<int> ids = make_ids(12, 300);       // placeholder at index 6
        const int img_toks = 21;
        const int dim = 3;
        std::vector<uint16_t> img((size_t)(img_toks * dim));
        for (size_t i = 0; i < img.size(); ++i) img[i] = (uint16_t)i;

        std::vector<Op> ops;
        int cur = reused;
        const int img_pos = 6;
        if (img_pos > cur) {
            Op o;
            o.ids.assign(ids.begin() + cur, ids.begin() + img_pos);
            o.rows = (int)o.ids.size();
            ops.push_back(o);
        }
        {
            Op o;
            o.is_image = true;
            o.emb = img;
            o.rows = img_toks;
            ops.push_back(o);
        }
        {
            Op o;
            o.ids.assign(1, 13);                        // [IMG_END]
            o.rows = 1;
            ops.push_back(o);
        }
        cur = img_pos + 1;
        CHECK(cur < (int)ids.size());
        {
            Op o;
            o.ids.assign(ids.begin() + cur, ids.end());
            o.rows = (int)o.ids.size();
            ops.push_back(o);
        }

        const int effective_prompt_tokens =
            (int)ids.size() - 1 + (img_toks + 1);       // ids.size() - img_pos.size() + img_total_tokens
        CHECK(effective_prompt_tokens == 33);

        FakeEngine eng;
        eng.pos = reused;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 128;
        eng.emb_base = img.data();
        std::vector<HookEntry> hooks;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        std::string err;
        std::vector<float> logits;
        int greedy = -1;
        int forwarded = 0;
        for (size_t oi = 0; oi < ops.size(); ++oi) {
            const Op& op = ops[oi];
            const bool last_op = (oi + 1 == ops.size());
            // The CLI hands logits and the greedy slot to the last op only.
            std::vector<float>* op_logits = last_op ? &logits : nullptr;
            int* op_greedy = last_op ? &greedy : nullptr;
            const bool ok =
                op.is_image
                    ? nc_prefill_embeddings_chunked(eng, op.emb.data(), op.len(), dim,
                                                    effective_prompt_tokens, last_op, op_logits,
                                                    op_greedy, err, hook)
                    : nc_prefill_tokens_chunked(eng, op.ids.data(), op.len(),
                                                effective_prompt_tokens, last_op, op_logits,
                                                op_greedy, err, hook);
            CHECK(ok);
            forwarded += op.len();
        }
        CHECK(err.empty());
        CHECK(reused + forwarded == effective_prompt_tokens);
        CHECK(eng.pos == effective_prompt_tokens);

        // Contiguous absolute positions across every segment, one shared prompt end.
        int expected_start = reused;
        for (size_t i = 0; i < hooks.size(); ++i) {
            CHECK(hooks[i].slice.start == expected_start);
            CHECK(hooks[i].slice.prompt_end == effective_prompt_tokens);
            expected_start += hooks[i].slice.rows;
        }
        CHECK(expected_start == effective_prompt_tokens);
        // Segment layout: text 4..5, vision 6..26 as 8/8/5, [IMG_END] 27, tail 28..32.
        CHECK(eng.slices[0].start == 4 && eng.slices[0].rows == 2 && !eng.slices[0].emb);
        CHECK(eng.slices[1].emb && eng.slices[1].start == 6 && eng.slices[1].rows == 8);
        CHECK(eng.slices[2].start == 14 && eng.slices[2].rows == 8);
        CHECK(eng.slices[3].start == 22 && eng.slices[3].rows == 5);
        CHECK(eng.slices[4].start == 27 && eng.slices[4].rows == 1 && !eng.slices[4].emb);
        CHECK(eng.slices[5].start == 28 && eng.slices[5].rows == 5 && !eng.slices[5].emb);
        CHECK(eng.slices.back().need_full_logits);
        CHECK(eng.slices.back().start + eng.slices.back().rows == effective_prompt_tokens);
        // Only the tail segment's last slice asked for logits.
        for (size_t i = 0; i + 1 < eng.slices.size(); ++i) {
            CHECK(eng.slices[i].need_full_logits == false);
            CHECK(eng.slices[i].out_greedy == false);
        }
        CHECK(greedy == eng.greedy_for(ops.back().ids.back()));
        CHECK((int)logits.size() == eng.vocab);
    }

    // 13. HTTP segmented accounting, exactly as nc_http_server.hpp builds it: the image tokens and
    //     [IMG_END] are inserted after [INST] (no placeholder replacement), so the request grows by
    //     (image_tokens + 1) per image and the end is prompt_ids.size() + that growth.
    {
        std::vector<int> ids = make_ids(12, 500);
        const int inst_split = 4;
        const int img_toks = 21;
        const int dim = 3;
        std::vector<uint16_t> img((size_t)(img_toks * dim));
        for (size_t i = 0; i < img.size(); ++i) img[i] = (uint16_t)i;
        const int img_end_id = 13;                       // [IMG_END] as nc_http_server.hpp hardcodes

        const int prompt_end = (int)ids.size() + (img_toks + 1);
        CHECK(prompt_end == 34);

        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 128;
        eng.emb_base = img.data();
        std::vector<HookEntry> hooks;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        std::string err;
        int out_id = -1;
        // text before the image
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), inst_split, prompt_end, false, nullptr,
                                        nullptr, err, hook));
        // vision tokens
        CHECK(nc_prefill_embeddings_chunked(eng, img.data(), img_toks, dim, prompt_end, false,
                                            nullptr, nullptr, err, hook));
        // [IMG_END]
        CHECK(nc_prefill_tokens_chunked(eng, &img_end_id, 1, prompt_end, false, nullptr, nullptr,
                                        err, hook));
        // the remaining prompt, sampled
        NcPrefillSample sp;
        sp.temp = 0.6f;
        sp.top_p = 0.9f;
        sp.min_p = 0.0f;
        sp.top_k = 20;
        sp.seed = 31415;
        CHECK(nc_prefill_sample_chunked(eng, ids.data() + inst_split,
                                        (int)ids.size() - inst_split, prompt_end, sp, &out_id, err,
                                        hook));
        CHECK(err.empty());
        CHECK(eng.pos == prompt_end);
        int expected_start = 0;
        for (size_t i = 0; i < hooks.size(); ++i) {
            CHECK(hooks[i].slice.start == expected_start);
            CHECK(hooks[i].slice.prompt_end == prompt_end);
            expected_start += hooks[i].slice.rows;
        }
        CHECK(expected_start == prompt_end);
        CHECK(eng.slices[0].start == 0 && eng.slices[0].rows == 4 && !eng.slices[0].emb);
        CHECK(eng.slices[1].emb && eng.slices[1].start == 4 && eng.slices[1].rows == 8);
        CHECK(eng.slices[2].start == 12 && eng.slices[3].start == 20 && eng.slices[3].rows == 5);
        CHECK(eng.slices[4].start == 25 && eng.slices[4].rows == 1 && !eng.slices[4].emb);
        CHECK(eng.slices[5].start == 26 && eng.slices[5].rows == 8 && !eng.slices[5].emb);
        CHECK(eng.slices.back().start + eng.slices.back().rows == prompt_end);
        CHECK(!eng.slices.back().emb);
        CHECK(eng.samples.size() == 1);
        CHECK(eng.samples[0].seed == sp.seed);
        CHECK(eng.samples[0].top_k == sp.top_k);
        CHECK(eng.samples[0].temp == sp.temp);
        CHECK(eng.samples[0].top_p == sp.top_p);
        CHECK(eng.samples[0].min_p == sp.min_p);
    }

    // 14. Invalid prompt ends fail closed before any forward while capture is on, exact boundaries
    //     pass, and capture off ignores the value entirely.
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        std::vector<int> ids = make_ids(21);
        std::string err;
        int hook_calls = 0;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 21, 20, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == nc_prefill_prompt_end_before_segment(20, 21));
        CHECK(eng.attempts == 0);
        CHECK(eng.pos == 0);
        CHECK(hook_calls == 0);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        std::vector<int> ids = make_ids(21);
        std::string err;
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 21, 65, false, nullptr, nullptr,
                                                  err);
        CHECK(!ok);
        CHECK(err == nc_prefill_prompt_end_over_ctx(65, 64));
        CHECK(eng.attempts == 0);
        CHECK(eng.pos == 0);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(21);
        std::string err;
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 21, -1, false, nullptr, nullptr,
                                                  err);
        CHECK(!ok);
        CHECK(err == nc_prefill_prompt_end_before_segment(-1, 21));
        CHECK(eng.attempts == 0);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        std::vector<int> ids = make_ids(21);
        std::string err;
        std::vector<HookEntry> hooks;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), 21, 21, false, nullptr, nullptr, err,
                                        hook));
        CHECK(hooks.size() == 3);
        CHECK(hooks.back().slice.prompt_end == 21);
        CHECK(eng.pos == 21);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        std::vector<int> ids = make_ids(21);
        std::string err;
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), 21, 64, false, nullptr, nullptr, err));
        CHECK(eng.pos == 21);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        const int dim = 3;
        std::vector<uint16_t> img((size_t)(21 * dim), 0);
        std::string err;
        const bool ok = nc_prefill_embeddings_chunked(eng, img.data(), 21, dim, 5, false, nullptr,
                                                      nullptr, err);
        CHECK(!ok);
        CHECK(err == nc_prefill_prompt_end_before_segment(5, 21));
        CHECK(eng.attempts == 0);
        CHECK(eng.pos == 0);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        std::vector<int> ids = make_ids(21);
        NcPrefillSample sp;
        sp.temp = 0.8f;
        sp.seed = 5;
        int out_id = -9;
        std::string err;
        const bool ok = nc_prefill_sample_chunked(eng, ids.data(), 21, 70, sp, &out_id, err);
        CHECK(!ok);
        CHECK(err == nc_prefill_prompt_end_over_ctx(70, 64));
        CHECK(eng.attempts == 0);
        CHECK(eng.samples.empty());
        CHECK(out_id == -9);
    }
    {
        // Capture off: the same unusable ends are still one unchanged call.
        for (int bogus_end : {0, -1, 1000000}) {
            FakeEngine eng;
            eng.max_chunk_ = 8;
            std::vector<int> ids = make_ids(21);
            std::string err;
            const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 21, bogus_end, false,
                                                      nullptr, nullptr, err);
            CHECK(ok);
            CHECK(err.empty());
            CHECK(eng.attempts == 1);
            CHECK(eng.engine_calls == 1);
            CHECK(eng.pos == 21);
        }
    }

    // 15. Validation is independent of the chunk decision. A short captured segment (n <= max_chunk)
    //     and a captured run with max_chunk < 1 both refuse an invalid prompt_end before any forward,
    //     so the caller sees the prompt_end text rather than the engine's gate text and nothing is
    //     mutated.
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        std::vector<int> ids = make_ids(5);
        std::string err;
        int hook_calls = 0;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 5, 4, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == nc_prefill_prompt_end_before_segment(4, 5));
        CHECK(eng.attempts == 0);
        CHECK(eng.slices.empty());
        CHECK(eng.pos == 0);
        CHECK(hook_calls == 0);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        std::vector<int> ids = make_ids(5);
        std::string err;
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 5, 65, false, nullptr, nullptr,
                                                  err);
        CHECK(!ok);
        CHECK(err == nc_prefill_prompt_end_over_ctx(65, 64));
        CHECK(eng.attempts == 0);
        CHECK(eng.pos == 0);
    }
    {
        // Short vision segment, same rule.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        eng.max_ctx_ = 64;
        const int dim = 3;
        std::vector<uint16_t> img((size_t)(4 * dim), 0);
        std::string err;
        const bool ok = nc_prefill_embeddings_chunked(eng, img.data(), 4, dim, 3, false, nullptr,
                                                      nullptr, err);
        CHECK(!ok);
        CHECK(err == nc_prefill_prompt_end_before_segment(3, 4));
        CHECK(eng.attempts == 0);
        CHECK(eng.pos == 0);
    }
    for (int bad_chunk : {0, -3}) {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = bad_chunk;
        eng.max_ctx_ = 64;
        std::vector<int> ids = make_ids(21);
        std::string err;
        std::string gate_err;
        nc_dflash2_tap_forward_request_ok(true, 21, bad_chunk, gate_err);
        int hook_calls = 0;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 21, 20, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == nc_prefill_prompt_end_before_segment(20, 21));
        CHECK(err != gate_err);
        CHECK(eng.attempts == 0);
        CHECK(eng.pos == 0);
        CHECK(hook_calls == 0);
    }
    {
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 0;
        eng.max_ctx_ = 64;
        std::vector<int> ids = make_ids(21);
        std::string err;
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 21, 70, false, nullptr, nullptr,
                                                  err);
        CHECK(!ok);
        CHECK(err == nc_prefill_prompt_end_over_ctx(70, 64));
        CHECK(eng.attempts == 0);
    }
    {
        // max_chunk < 1 with a valid prompt_end keeps the engine's own gate text.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 0;
        std::vector<int> ids = make_ids(5);
        std::string err;
        std::string gate_err;
        nc_dflash2_tap_forward_request_ok(true, 5, 0, gate_err);
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 5, 5, false, nullptr, nullptr,
                                                  err);
        CHECK(!ok);
        CHECK(err == gate_err);
        CHECK(eng.attempts == 1);
        CHECK(eng.pos == 0);
    }
    {
        // Short captured segment with a valid end still takes exactly one call and reports the end.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(5);
        std::vector<HookEntry> hooks;
        std::string err;
        auto hook = [&](const NcPrefillSlice& s, std::string&) {
            hooks.push_back(HookEntry{s, eng.ring});
            return true;
        };
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), 5, 7, false, nullptr, nullptr, err, hook));
        CHECK(eng.engine_calls == 1);
        CHECK(hooks.size() == 1);
        CHECK(hooks[0].slice.start == 0);
        CHECK(hooks[0].slice.rows == 5);
        CHECK(hooks[0].slice.prompt_end == 7);
        CHECK(eng.pos == 5);
    }

    // 16. A hook that refuses a slice stops the drive before the next forward. That is the whole
    //     point of the bool: the next forward overwrites the tap ring, so a consumer that could not
    //     record this slice must end the prompt rather than let the remaining rows run and be lost.
    {
        // Short segment: the one forward happened, its slice was refused, and the reported text is
        // the hook's own.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(5);
        std::string err;
        int seen = 0;
        auto hook = [&](const NcPrefillSlice&, std::string& e) {
            ++seen;
            e = "injected hook refusal";
            return false;
        };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 5, 5, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == "injected hook refusal");
        CHECK(seen == 1);
        CHECK(eng.engine_calls == 1);
        CHECK(eng.slices.size() == 1);
        CHECK(eng.pos == 5);
    }
    {
        // Chunked run refused on the second slice: the first slice was forwarded and accepted, the
        // second was forwarded and refused, and the third never runs.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(21);
        std::string err;
        std::vector<int> seen_starts;
        auto hook = [&](const NcPrefillSlice& s, std::string& e) {
            seen_starts.push_back(s.start);
            if (s.index == 1) {
                e = "second slice refused";
                return false;
            }
            return true;
        };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 21, 21, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == "second slice refused");
        CHECK(seen_starts.size() == 2);
        CHECK(seen_starts[0] == 0);
        CHECK(seen_starts[1] == 8);
        CHECK(eng.slices.size() == 2);
        CHECK(eng.pos == 16);            // the third slice (bytes 16..20) never ran
    }
    {
        // A refusal that names no reason still reports a text that identifies the slice, and never
        // inherits whatever the last engine call left in err.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(9);
        std::string err = "text from an earlier call";
        auto hook = [&](const NcPrefillSlice&, std::string&) { return false; };
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 9, 9, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == nc_prefill_hook_failed(NcPrefillSlice{0, 0, 8, 9}));
        CHECK(eng.pos == 8);
    }
    {
        // The default hook accepts every slice and leaves err untouched, so a capture-only caller
        // still drives the whole prompt.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(21);
        std::string err;
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), 21, 21, false, nullptr, nullptr, err));
        CHECK(err.empty());
        CHECK(eng.pos == 21);
        CHECK(eng.slices.size() == 3);
    }
    {
        // A hook is never consulted while capture is off, whatever it would answer.
        FakeEngine eng;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(21);
        std::string err;
        auto hook = [&](const NcPrefillSlice&, std::string&) { return false; };
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), 21, 21, false, nullptr, nullptr, err, hook));
        CHECK(err.empty());
        CHECK(eng.pos == 21);
        CHECK(eng.engine_calls == 1);
    }

    // 17. The readiness question, asked once at entry before the first forward. A hook that offers
    //     ready(err) and refuses stops the drive with nothing forwarded, because a consumer that is
    //     present but cannot record this run must not be driven exactly as if it were absent; a hook
    //     without the member is a plain per-slice consumer and is never asked. It is asked once, not
    //     per slice: what it answers describes the run's starting point, and later slices move it on.
    {
        // A refusal forwards nothing, keeps the position, and reports its own text.
        ProbeState st;
        ReadyProbe hook(&st);
        hook.refuse = true;
        hook.why = "draft prompt absorb is unavailable: the session is parked";
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(100);
        std::string err;
        const bool ok = nc_prefill_tokens_chunked(eng, ids.data(), 100, 100, false, nullptr, nullptr,
                                                  err, hook);
        CHECK(!ok);
        CHECK(err == "draft prompt absorb is unavailable: the session is parked");
        CHECK(st.ready_calls == 1);
        CHECK(st.slice_calls == 0);
        CHECK(eng.attempts == 0);
        CHECK(eng.engine_calls == 0);
        CHECK(eng.pos == 0);
    }
    {
        // A refusal that names no reason still refuses; the seam does not invent one for it, because
        // the hook is the only thing that knows why.
        ProbeState st;
        ReadyProbe hook(&st);
        hook.refuse = true;
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(12);
        std::string err;
        CHECK(!nc_prefill_tokens_chunked(eng, ids.data(), 12, 12, false, nullptr, nullptr, err, hook));
        CHECK(err.empty());
        CHECK(eng.engine_calls == 0);
    }
    {
        // Accepted readiness is asked exactly once even across many slices, and the drive is then
        // exactly the one without the member: every slice in order, the last asking for logits.
        ProbeState st;
        ReadyProbe hook(&st);
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 4;
        std::vector<int> ids = make_ids(26);
        std::string err;
        std::vector<float> logits;
        int greedy = -1;
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), 26, 26, true, &logits, &greedy, err, hook));
        CHECK(err.empty());
        CHECK(st.ready_calls == 1);
        CHECK(st.slice_calls == 7);
        CHECK(st.slices.size() == 7);
        for (size_t i = 0; i < st.slices.size(); ++i) {
            CHECK(st.slices[i].index == (int)i);
            CHECK(st.slices[i].start == (int)i * 4);
            // 26 rows in slabs of 4: the last slab carries the remaining two, exactly as the
            // engine's own loop would take them.
            CHECK(st.slices[i].rows == (i == st.slices.size() - 1 ? 2 : 4));
            CHECK(st.slices[i].prompt_end == 26);
        }
        CHECK(eng.pos == 26);
        CHECK((int)logits.size() == eng.vocab);
    }
    {
        // A hook without the member is a plain per-slice consumer: the seam never invents the
        // question for it, which is what keeps the capture-only default unchanged.
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(20);
        std::string err;
        int hook_calls = 0;
        auto hook = [&](const NcPrefillSlice&, std::string&) { ++hook_calls; return true; };
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), 20, 20, false, nullptr, nullptr, err, hook));
        CHECK(hook_calls == 3);
        CHECK(eng.pos == 20);
    }
    {
        // Readiness is asked only when capture is on and the segment has rows: a capture-off run
        // never consults it, so a capture-only caller cannot be refused by it.
        ProbeState st;
        ReadyProbe hook(&st);
        hook.refuse = true;
        FakeEngine eng;
        eng.taps_enabled = false;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(20);
        std::string err;
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), 20, 20, false, nullptr, nullptr, err, hook));
        CHECK(st.ready_calls == 0);
        CHECK(eng.pos == 20);
        CHECK(eng.engine_calls == 1);
    }
    {
        // An empty segment never asks either: there is nothing a capturing consumer could record.
        // Capture is on so the question would be eligible if the segment had rows; with zero rows it
        // is not asked, and the engine's own gate is left to answer the call as it always did.
        ProbeState st;
        ReadyProbe hook(&st);
        hook.refuse = true;
        FakeEngine eng;
        eng.taps_enabled = true;
        std::string err;
        const bool ok = nc_prefill_tokens_chunked(eng, nullptr, 0, 0, false, nullptr, nullptr, err,
                                                  hook);
        CHECK(!ok);                     // the tap gate refuses T = 0, unchanged
        CHECK(st.ready_calls == 0);
    }
    {
        // A malformed request still names the argument that is wrong: readiness is asked last, so
        // its text never hides a bad prompt_end or an overflow.
        ProbeState st;
        ReadyProbe hook(&st);
        hook.refuse = true;
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(20);
        std::string err;
        CHECK(!nc_prefill_tokens_chunked(eng, ids.data(), 20, 19, false, nullptr, nullptr, err, hook));
        CHECK(err == nc_prefill_prompt_end_before_segment(19, 20));
        CHECK(st.ready_calls == 0);
        CHECK(eng.pos == 0);
        std::string err2;
        CHECK(!nc_prefill_tokens_chunked(eng, ids.data(), 20, 5000, false, nullptr, nullptr, err2,
                                         hook));
        CHECK(err2 == nc_prefill_prompt_end_over_ctx(5000, eng.max_ctx()));
        CHECK(st.ready_calls == 0);
    }
    {
        // Sampling and embeddings ask the same question once, and only under capture.
        ProbeState st;
        ReadyProbe hook(&st);
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 4;
        std::vector<int> ids = make_ids(21);
        NcPrefillSample sp;
        sp.temp = 0.4f;
        sp.seed = 9;
        int out_id = -1;
        std::string err;
        CHECK(nc_prefill_sample_chunked(eng, ids.data(), 21, 21, sp, &out_id, err, hook));
        CHECK(st.ready_calls == 1);
        CHECK(st.slices.size() == 6);
        ProbeState st2;
        ReadyProbe hook2(&st2);
        std::vector<uint16_t> emb(21 * 8, 0);
        FakeEngine eng2;
        eng2.taps_enabled = true;
        eng2.max_chunk_ = 4;
        std::string err2;
        CHECK(nc_prefill_embeddings_chunked(eng2, emb.data(), 21, 8, 21, false, nullptr, nullptr,
                                            err2, hook2));
        CHECK(st2.ready_calls == 1);
        CHECK(st2.slices.size() == 6);
    }
    {
        // A long prompt is forwarded contiguously and asked about once: the question is about the
        // request, not the slices, so it neither adds a question per slab nor splits one.
        ProbeState st;
        ReadyProbe hook(&st);
        FakeEngine eng;
        eng.taps_enabled = true;
        eng.max_chunk_ = 8;
        std::vector<int> ids = make_ids(2000);
        std::string err;
        CHECK(nc_prefill_tokens_chunked(eng, ids.data(), 2000, 2000, false, nullptr, nullptr, err,
                                        hook));
        CHECK(st.ready_calls == 1);
        CHECK(st.slices.size() == 250);
        int next_expected = 0;
        for (const NcPrefillSlice& s : st.slices) {
            CHECK(s.start == next_expected);
            CHECK(s.rows == 8);
            next_expected += s.rows;
        }
        CHECK(next_expected == 2000);
        CHECK(eng.pos == 2000);
    }
    if (g_failures == 0) {
        std::printf("test_prefill_chunk: OK\n");
        return 0;
    }
    std::fprintf(stderr, "test_prefill_chunk: %d failure(s)\n", g_failures);
    return 1;
}