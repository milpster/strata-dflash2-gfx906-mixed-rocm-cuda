// engine/tests/nemochonk/test_dflash2_draft_probe_wiring.cpp
//
// Host-only (CUDA-free) checks for engine/include/strata/nemochonk/nc_dflash2_draft_probe_wiring.hpp:
//   1. mapped mode selection: copy-back for two distinct pairs, explicit refusals for the
//      host-mapped alias, a mixed pair, a missing lookup, a wrong extent, a misalignment and
//      an overlapping pair;
//   2. view identities: one x, one logits, one hid, one embedding row image, the exact 98304-byte
//      extent and alignment, and the F32 scratch rule for a non-BF16 table;
//   3. preconditions: absent probe, uninstalled, parked, weights not loaded, failed forward,
//      stopped prefill, bad token, bad N, N > max_chunk - 1, a short retained span, a ring that
//      is not startable, and the N_eff clamp;
//   4. the entry point: nothing is written on a refusal, and a full positive request fills the
//      plan the step runs with.
// =============================================================================

#include "strata/nemochonk/nc_dflash2_draft_probe_wiring.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

using namespace strata::nemochonk;

namespace {

int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

constexpr uintptr_t kSeqHostBase = 0x2000000000ULL;
constexpr uintptr_t kProbsHostBase = 0x2010000000ULL;
constexpr uintptr_t kSeqDeviceBase = 0x3000000000ULL;
constexpr uintptr_t kProbsDeviceBase = 0x3010000000ULL;
constexpr uintptr_t kXBase = 0x4000000000ULL;
constexpr uintptr_t kLogitsBase = 0x4100000000ULL;
constexpr uintptr_t kHidBase = 0x4200000000ULL;
constexpr uintptr_t kEmbHostBase = 0x5000000000ULL;
constexpr uintptr_t kEmbDeviceBase = 0x5100000000ULL;
constexpr uintptr_t kScratchBase = 0x5200000000ULL;

constexpr uint64_t kHidden = 3072ULL;
constexpr uint64_t kEncodeBytes = 98304ULL;

uint8_t* raw(uintptr_t p) { return reinterpret_cast<uint8_t*>(p); }
const void* craw(uintptr_t p) { return reinterpret_cast<const void*>(p); }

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

// The constants this header promises, stated once so a change breaks this build.
void test_constants() {
    CHECK(nc_dflash2_probe_rows == 16);
    CHECK(nc_dflash2_probe_slots == 15);
    CHECK(nc_dflash2_probe_max_drafts == 15);
    CHECK(nc_dflash2_probe_live_drafts == 5);
    CHECK(nc_dflash2_probe_embed_bytes == 98304ULL);
    CHECK(nc_dflash2_probe_embed_alignment_bytes == 8ULL);
    CHECK(nc_dflash2_probe_seq_bytes == 64ULL);
    CHECK(nc_dflash2_probe_probs_bytes == 60ULL);
    CHECK(nc_dflash2_probe_mapped_alignment_bytes == 4ULL);
    CHECK(nc_dflash2_probe_min_cur_pos == 16);
    CHECK(nc_dflash2_probe_embed_bytes == kEncodeBytes);
}

Dflash2ProbeMappedLookup good_lookup() {
    Dflash2ProbeMappedLookup l;
    l.seq_host = reinterpret_cast<uint32_t*>(raw(kSeqHostBase));
    l.seq_host_bytes = nc_dflash2_probe_seq_bytes;
    l.probs_host = reinterpret_cast<float*>(raw(kProbsHostBase));
    l.probs_host_bytes = nc_dflash2_probe_probs_bytes;
    l.seq_device = raw(kSeqDeviceBase);
    l.seq_device_bytes = nc_dflash2_probe_seq_bytes;
    l.probs_device = raw(kProbsDeviceBase);
    l.probs_device_bytes = nc_dflash2_probe_probs_bytes;
    l.seq_host_found = true;
    l.probs_host_found = true;
    l.seq_device_found = true;
    l.probs_device_found = true;
    return l;
}

void test_mapped_mode() {
    std::string err;

    // Positive: two distinct pairs resolve to the only wired mode.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        Dflash2DraftStepMapped out;
        err = "stale";
        const bool ok = dflash2_probe_select_mapped_mode(in, out, err);
        CHECK(ok);
        CHECK(err.empty());
        CHECK(out.mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack);
        CHECK(out.seq_host == in.seq_host);
        CHECK(out.seq_host_bytes == nc_dflash2_probe_seq_bytes);
        CHECK(out.probs_host == in.probs_host);
        CHECK(out.probs_host_bytes == nc_dflash2_probe_probs_bytes);
        CHECK(out.seq_device == in.seq_device);
        CHECK(out.probs_device == in.probs_device);
    }

    // Both pairs equal: the host-mapped alias, refused by name with no flush/invalidate path.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.seq_host = reinterpret_cast<uint32_t*>(raw(kSeqDeviceBase));
        in.probs_host = reinterpret_cast<float*>(raw(kProbsDeviceBase));
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("host_mapped_alias") != std::string::npos);
        CHECK(err.find("flush") != std::string::npos);
    }

    // Mixed pair: one equal, one distinct.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.seq_host = reinterpret_cast<uint32_t*>(raw(kSeqDeviceBase));
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("disagree on host/device identity") != std::string::npos);
    }

    // Missing lookups, one at a time, each naming its own table.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.seq_host_found = false;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("no owned seq slot") != std::string::npos);
    }
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.probs_host_found = false;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("no owned probs slot") != std::string::npos);
    }
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.seq_device_found = false;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("no live seq record") != std::string::npos);
    }
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.probs_device_found = false;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("no live probs record") != std::string::npos);
    }

    // A resolved flag with a null pointer is still a refusal.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.probs_device = nullptr;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("pointer is null") != std::string::npos);
    }

    // Extent mismatches, one per pointer.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.seq_host_bytes = 68;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("host seq view") != std::string::npos);
    }
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.probs_host_bytes = 64;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("host probs view") != std::string::npos);
    }
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.seq_device_bytes = 0;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("device seq buffer") != std::string::npos);
    }
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.probs_device_bytes = 56;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("device probs buffer") != std::string::npos);
    }

    // Misalignment on each of the four pointers.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.seq_host = reinterpret_cast<uint32_t*>(raw(kSeqHostBase + 2));
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("not 4-byte aligned") != std::string::npos);
    }
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.probs_device = raw(kProbsDeviceBase + 1);
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("not 4-byte aligned") != std::string::npos);
    }

    // A host view inside the device buffer it is copied from: refused, not a self copy.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.seq_host = reinterpret_cast<uint32_t*>(raw(kSeqDeviceBase + 4));
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("overlap") != std::string::npos);
    }
    // A cross-role pair that shares the address is refused even though each role is unique.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.probs_device = raw(kSeqHostBase);
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("overlap") != std::string::npos);
    }
}

Dflash2ProbeViewIdentities good_views() {
    Dflash2ProbeViewIdentities v;
    v.head_activation = craw(kXBase);
    v.head_activation_bytes = kEncodeBytes;
    v.head_logits = raw(kLogitsBase);
    v.head_logits_bytes = nc_dflash2_probe_max_drafts * 262144ULL * 2ULL;
    v.hproj_input = craw(kXBase);
    v.hproj_input_bytes = kEncodeBytes;
    v.hproj_output = raw(kHidBase);
    v.hproj_output_bytes = 15ULL * 256ULL * 2ULL;
    v.shared_x = raw(kXBase);
    v.shared_x_bytes = kEncodeBytes;
    v.embed_rows = craw(kEmbDeviceBase);
    v.embed_rows_bytes = kEncodeBytes;
    v.staging_host_rows = craw(kEmbHostBase);
    v.staging_host_rows_bytes = kEncodeBytes;
    v.staging_device_rows = craw(kEmbDeviceBase);
    v.staging_device_rows_bytes = kEncodeBytes;
    v.selector_logits = raw(kLogitsBase);
    v.selector_logits_bytes = nc_dflash2_probe_max_drafts * 262144ULL * 2ULL;
    v.selector_hid = craw(kHidBase);
    v.selector_hid_bytes = 15ULL * 256ULL * 2ULL;
    v.selector_seq = craw(kSeqDeviceBase);
    v.selector_probs = craw(kProbsDeviceBase);
    v.embed_table_bf16 = true;
    v.staging_scratch = nullptr;
    v.staging_scratch_bytes = 0;
    v.hidden_size = (int)kHidden;
    return v;
}

Dflash2ProbeMappedLookup device_local_lookup() {
    Dflash2ProbeMappedLookup l = good_lookup();
    l.seq_plan_ownership = Dflash2BufferOwnership::DraftDevice;
    l.probs_plan_ownership = Dflash2BufferOwnership::DraftDevice;
    l.seq_host_is_probe_staging = true;
    l.probs_host_is_probe_staging = true;
    return l;
}

void test_plan_staging_agreement() {
    std::string err;

    // The published plan's shape is the default, so an untouched lookup agrees with it.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        CHECK(in.seq_plan_ownership == Dflash2BufferOwnership::DraftHostMapped);
        CHECK(in.probs_plan_ownership == Dflash2BufferOwnership::DraftHostMapped);
        CHECK(!in.seq_host_is_probe_staging && !in.probs_host_is_probe_staging);
        CHECK(!in.both_state_entries_device_local());
        Dflash2DraftStepMapped out;
        CHECK(dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(out.mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack);
    }

    // The device-local plan with its own staging: the wired pair, accepted.
    {
        Dflash2ProbeMappedLookup in = device_local_lookup();
        CHECK(in.both_state_entries_device_local());
        Dflash2DraftStepMapped out;
        err = "stale";
        const bool ok = dflash2_probe_select_mapped_mode(in, out, err);
        CHECK(ok);
        if (ok) {
            CHECK(err.empty());
            CHECK(out.mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack);
            CHECK(out.seq_host == in.seq_host);
            CHECK(out.probs_host == in.probs_host);
            CHECK(reinterpret_cast<const void*>(out.seq_host) != out.seq_device);
            CHECK(reinterpret_cast<const void*>(out.probs_host) != out.probs_device);
        }
    }

    // A device-local plan that declares no staging: its own named cause, not the owner-slot text.
    {
        Dflash2ProbeMappedLookup in = device_local_lookup();
        in.seq_host_is_probe_staging = false;
        in.probs_host_is_probe_staging = false;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("declares seq device-local but no probe staging") != std::string::npos);
        CHECK(err.find("no owned seq slot") == std::string::npos);
    }
    // The same for probs alone, with seq mapped and no staging on either half, so the probs rule is
    // the first one that can fire.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.probs_plan_ownership = Dflash2BufferOwnership::DraftDevice;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("declares probs device-local but no probe staging") != std::string::npos);
        CHECK(err.find("no owned probs slot") == std::string::npos);
    }

    // A mapped plan that hands in staging disagrees about where the host view lives.
    {
        Dflash2ProbeMappedLookup in = good_lookup();
        in.seq_host_is_probe_staging = true;
        in.probs_host_is_probe_staging = true;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("declares seq host-mapped but the host view is declared as probe staging") !=
              std::string::npos);
    }
    {
        Dflash2ProbeMappedLookup in = device_local_lookup();
        in.probs_plan_ownership = Dflash2BufferOwnership::DraftHostMapped;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("declares probs host-mapped but the host view is declared as probe "
                       "staging") != std::string::npos);
    }

    // One pair stages and the other does not: no single mode describes them.
    {
        Dflash2ProbeMappedLookup in = device_local_lookup();
        in.probs_host_is_probe_staging = false;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("disagree on staging") != std::string::npos);
    }

    // A tap ring is not a state entry at all.
    {
        Dflash2ProbeMappedLookup in = device_local_lookup();
        in.seq_plan_ownership = Dflash2BufferOwnership::TargetTapRing;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("target tap ring") != std::string::npos);
    }
    {
        Dflash2ProbeMappedLookup in = device_local_lookup();
        in.probs_plan_ownership = Dflash2BufferOwnership::TargetTapRing;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("target tap ring") != std::string::npos);
    }

    // A device-local plan still pins the staging view's extent exactly.
    {
        Dflash2ProbeMappedLookup in = device_local_lookup();
        in.seq_host_bytes = 68;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("host seq view") != std::string::npos);
    }
    {
        Dflash2ProbeMappedLookup in = device_local_lookup();
        in.probs_host_bytes = 56;
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("host probs view") != std::string::npos);
    }
    // A staging view that landed on the device address is still the alias case, refused: the
    // staging flag says where the caller meant the view to live, the addresses decide the mode.
    {
        Dflash2ProbeMappedLookup in = device_local_lookup();
        in.seq_host = reinterpret_cast<uint32_t*>(raw(kSeqDeviceBase));
        in.probs_host = reinterpret_cast<float*>(raw(kProbsDeviceBase));
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("host_mapped_alias") != std::string::npos);
    }
    // One staging view on the device address and the other off it: the mixed-pair refusal.
    {
        Dflash2ProbeMappedLookup in = device_local_lookup();
        in.seq_host = reinterpret_cast<uint32_t*>(raw(kSeqDeviceBase));
        Dflash2DraftStepMapped out;
        err.clear();
        CHECK(!dflash2_probe_select_mapped_mode(in, out, err));
        CHECK(err.find("disagree on host/device identity") != std::string::npos);
    }
}

void test_view_identities() {
    std::string err;

    // Positive, BF16 table: no scratch needed.
    {
        Dflash2ProbeViewIdentities v = good_views();
        err = "stale";
        CHECK(dflash2_probe_check_view_identities(v, err));
        CHECK(err.empty());
    }

    // Positive, non-BF16 table with a properly sized scratch.
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.embed_table_bf16 = false;
        v.staging_scratch = craw(kScratchBase);
        v.staging_scratch_bytes = kHidden * 4ULL;
        err.clear();
        CHECK(dflash2_probe_check_view_identities(v, err));
        CHECK(err.empty());
    }

    // Each required pointer, refused by name.
    {
        struct Case {
            const char* needle;
            void (*mutate)(Dflash2ProbeViewIdentities&);
        };
        const Case cases[] = {
            {"the composed x buffer is missing",
             [](Dflash2ProbeViewIdentities& v) { v.shared_x = nullptr; }},
            {"the head activation view is missing",
             [](Dflash2ProbeViewIdentities& v) { v.head_activation = nullptr; }},
            {"the head logits view is missing",
             [](Dflash2ProbeViewIdentities& v) { v.head_logits = nullptr; }},
            {"the hidden projection input is missing",
             [](Dflash2ProbeViewIdentities& v) { v.hproj_input = nullptr; }},
            {"the hidden projection output is missing",
             [](Dflash2ProbeViewIdentities& v) { v.hproj_output = nullptr; }},
            {"the compose embedding rows are missing",
             [](Dflash2ProbeViewIdentities& v) { v.embed_rows = nullptr; }},
            {"the staged host rows are missing",
             [](Dflash2ProbeViewIdentities& v) { v.staging_host_rows = nullptr; }},
            {"the staged device rows are missing",
             [](Dflash2ProbeViewIdentities& v) { v.staging_device_rows = nullptr; }},
            {"the selector logits view is missing",
             [](Dflash2ProbeViewIdentities& v) { v.selector_logits = nullptr; }},
            {"the selector hid view is missing",
             [](Dflash2ProbeViewIdentities& v) { v.selector_hid = nullptr; }},
            {"the selector seq buffer is missing",
             [](Dflash2ProbeViewIdentities& v) { v.selector_seq = nullptr; }},
            {"the selector probs buffer is missing",
             [](Dflash2ProbeViewIdentities& v) { v.selector_probs = nullptr; }},
        };
        for (const Case& c : cases) {
            Dflash2ProbeViewIdentities v = good_views();
            c.mutate(v);
            err.clear();
            CHECK(!dflash2_probe_check_view_identities(v, err));
            if (err.find(c.needle) == std::string::npos) {
                std::fprintf(stderr, "FAIL view refusal %s does not mention %s\n", err.c_str(),
                             c.needle);
                ++g_failures;
            }
        }
    }

    // Cross-stage identities: a different buffer under one name is refused.
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.head_activation = craw(kLogitsBase);
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("head activation is not the composed x") != std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.hproj_input = craw(kLogitsBase);
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("hidden projection input is not the composed x") != std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.selector_logits = raw(kHidBase);
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("selector logits are not the head") != std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.selector_hid = craw(kLogitsBase);
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("selector hid rows are not the hidden projection output") !=
              std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.staging_device_rows = craw(kEmbHostBase);
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("compose embedding rows are not the uploaded device rows") !=
              std::string::npos);
    }

    // The exact 98304-byte extent on all three embedding views.
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.embed_rows_bytes = kEncodeBytes - 2;
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("compose embedding rows") != std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.staging_host_rows_bytes = kEncodeBytes + 2;
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("staged host rows are") != std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.staging_device_rows_bytes = 0;
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("staged device rows are") != std::string::npos);
    }

    // The activation an hproj input may be larger, never smaller than one 16-row block.
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.head_activation_bytes = kEncodeBytes - 1;
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("head activation is") != std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.hproj_input_bytes = 0;
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("hidden projection input is") != std::string::npos);
    }

    // Alignment: 8 bytes for both staged row images.
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.staging_host_rows = craw(kEmbHostBase + 2);
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("staged host rows are not 8-byte aligned") != std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.staging_device_rows = craw(kEmbDeviceBase + 4);
        v.embed_rows = craw(kEmbDeviceBase + 4);
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("staged device rows are not 8-byte aligned") != std::string::npos);
    }

    // The staged host image must not be the device image.
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.staging_host_rows = craw(kEmbDeviceBase);
        v.staging_host_rows_bytes = kEncodeBytes;
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("overlap") != std::string::npos);
    }

    // Scratch rules for a non-BF16 table.
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.embed_table_bf16 = false;
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("needs the F32 row scratch") != std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.embed_table_bf16 = false;
        v.staging_scratch = craw(kScratchBase);
        v.staging_scratch_bytes = kHidden * 4ULL - 4ULL;
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("F32 row scratch is") != std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.embed_table_bf16 = false;
        v.staging_scratch = craw(kScratchBase + 2);
        v.staging_scratch_bytes = kHidden * 4ULL;
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("not float-aligned") != std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.embed_table_bf16 = false;
        v.staging_scratch = craw(kEmbHostBase + 1024);
        v.staging_scratch_bytes = kHidden * 4ULL;
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("F32 row scratch and the staged host rows overlap") != std::string::npos);
    }
    {
        Dflash2ProbeViewIdentities v = good_views();
        v.embed_table_bf16 = false;
        v.hidden_size = 0;
        v.staging_scratch = craw(kScratchBase);
        v.staging_scratch_bytes = 0;
        err.clear();
        CHECK(!dflash2_probe_check_view_identities(v, err));
        CHECK(err.find("hidden size is required") != std::string::npos);
    }
}

Dflash2RingState committed_ring(uint32_t from, uint32_t end) {
    Dflash2RingState r;
    r.phase = Dflash2RingPhase::Committed;
    r.from = from;
    r.end = end;
    return r;
}

void test_preconditions() {
    std::string err;
    const Dflash2Config cfg = published_config();
    Dflash2RingState ring = committed_ring(0, 2000);

    Dflash2ProbePreconditions base;
    base.probe_present = true;
    base.session_installed = true;
    base.session_parked = false;
    base.weights_loaded = true;
    base.forward_failed = false;
    base.prefill_stopped = false;
    base.cur_pos = 2000;
    base.pending_token = 4242;
    base.vocab_size = cfg.vocab_size;
    base.requested_drafts = 5;
    base.max_chunk = 256;
    base.ring = &ring;

    // Positive: N_eff equals N when N is the smallest of the three bounds.
    {
        Dflash2ProbePreconditions p = base;
        int eff = -99;
        err = "stale";
        CHECK(dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.empty());
        CHECK(eff == 5);
    }
    // N below the live cap stays N.
    {
        Dflash2ProbePreconditions p = base;
        p.requested_drafts = 3;
        int eff = -99;
        err.clear();
        CHECK(dflash2_probe_check_preconditions(p, eff, err));
        CHECK(eff == 3);
    }
    // N above the live cap clamps to 5 but the block still produces 15 slots.
    {
        Dflash2ProbePreconditions p = base;
        p.requested_drafts = 15;
        int eff = -99;
        err.clear();
        CHECK(dflash2_probe_check_preconditions(p, eff, err));
        CHECK(eff == 5);
    }
    // A small chunk is a hard refusal, never a clamp: the chunk bound is refused above, so the
    // only clamp left in a legal request is the live cap. The smallest legal chunk still yields
    // the requested count.
    {
        Dflash2ProbePreconditions p = base;
        p.requested_drafts = 3;
        p.max_chunk = 4;
        int eff = -99;
        err.clear();
        CHECK(dflash2_probe_check_preconditions(p, eff, err));
        CHECK(eff == 3);
    }
    // N_eff for every legal N is min(N, 5), because the chunk bound cannot bind legally.
    for (int n = 1; n <= nc_dflash2_probe_max_drafts; ++n) {
        Dflash2ProbePreconditions p = base;
        p.requested_drafts = n;
        int eff = -99;
        err.clear();
        CHECK(dflash2_probe_check_preconditions(p, eff, err));
        CHECK(eff == (n < nc_dflash2_probe_live_drafts ? n : nc_dflash2_probe_live_drafts));
    }

    // Absent probe, refused by the flag's name.
    {
        Dflash2ProbePreconditions p = base;
        p.probe_present = false;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("--dflash2-draft-probe") != std::string::npos);
        CHECK(eff == -99);
    }
    // Uninstalled, parked, weights not loaded, failed forward, stopped prefill.
    {
        Dflash2ProbePreconditions p = base;
        p.session_installed = false;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("not installed") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.session_parked = true;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("parked") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.weights_loaded = false;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("weights are not loaded") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.forward_failed = true;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("previous forward failed") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.prefill_stopped = true;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("prefill stopped") != std::string::npos);
    }

    // The pending token: both ends of the vocabulary and outside on each side.
    {
        Dflash2ProbePreconditions p = base;
        p.pending_token = -1;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("outside [0, 262144)") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.pending_token = cfg.vocab_size;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("outside [0, 262144)") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.pending_token = 0;
        int eff = -99;
        err.clear();
        CHECK(dflash2_probe_check_preconditions(p, eff, err));
        CHECK(eff == 5);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.pending_token = cfg.vocab_size - 1;
        int eff = -99;
        err.clear();
        CHECK(dflash2_probe_check_preconditions(p, eff, err));
        CHECK(eff == 5);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.vocab_size = 0;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("vocabulary size is required") != std::string::npos);
    }

    // N bounds: 0, negative, 16.
    {
        Dflash2ProbePreconditions p = base;
        p.requested_drafts = 0;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("needs a count in 1..15") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.requested_drafts = -3;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("does not switch the probe off") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.requested_drafts = 16;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("exceeds the 15 draft slots") != std::string::npos);
    }

    // max_chunk: unresolved, then one narrower than N + 1.
    {
        Dflash2ProbePreconditions p = base;
        p.max_chunk = 0;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("max_chunk must be the resolved") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.requested_drafts = 5;
        p.max_chunk = 5;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("does not fit max_chunk=5") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.requested_drafts = 1;
        p.max_chunk = 2;
        int eff = -99;
        err.clear();
        CHECK(dflash2_probe_check_preconditions(p, eff, err));
        CHECK(eff == 1);
    }

    // Retained span: below one block, at the boundary, and negative.
    {
        Dflash2ProbePreconditions p = base;
        p.cur_pos = 15;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("needs at least 16") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.cur_pos = 16;
        p.ring = nullptr;
        Dflash2RingState short_ring = committed_ring(16, 16);
        p.ring = &short_ring;
        int eff = -99;
        err.clear();
        CHECK(dflash2_probe_check_preconditions(p, eff, err));
        CHECK(eff == 5);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.cur_pos = -1;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("needs at least 16") != std::string::npos);
    }

    // cur_pos must equal the ring end: a lagging and a leading position are both refused, each by
    // the name of that gap rather than by a generic ring complaint.
    {
        Dflash2ProbePreconditions p = base;
        p.cur_pos = 1999;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("is not the ring's committed end 2000") != std::string::npos);
    }
    {
        Dflash2ProbePreconditions p = base;
        p.cur_pos = 2001;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("is not the ring's committed end 2000") != std::string::npos);
    }

    // Ring phases the step's own rule refuses, taken from the exported predicate.
    {
        struct Case {
            Dflash2RingPhase phase;
            const char* needle;
        };
        const Case cases[] = {
            {Dflash2RingPhase::Empty, "retained prefill has not committed"},
            {Dflash2RingPhase::PendingAbsorb, "absorb is still pending"},
            {Dflash2RingPhase::Poisoned, "ring is poisoned"},
        };
        for (const Case& c : cases) {
            Dflash2RingState r = committed_ring(0, 2000);
            r.phase = c.phase;
            Dflash2ProbePreconditions p = base;
            p.ring = &r;
            int eff = -99;
            err.clear();
            CHECK(!dflash2_probe_check_preconditions(p, eff, err));
            if (err.find(c.needle) == std::string::npos) {
                std::fprintf(stderr, "FAIL ring phase refusal %s does not mention %s\n",
                             err.c_str(), c.needle);
                ++g_failures;
            }
        }
    }
    // Committed with draft residue: not startable.
    {
        Dflash2RingState r = committed_ring(0, 2000);
        r.draft_residue = true;
        Dflash2ProbePreconditions p = base;
        p.ring = &r;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("neither cleanly committed nor holding a rewritable") != std::string::npos);
    }
    // The state a successful probe leaves: DraftDirty with a completed block and no residue. A
    // second probe is refused here and stays refused until reset_state() plus a full prefill.
    {
        Dflash2RingState r;
        r.phase = Dflash2RingPhase::DraftDirty;
        r.from = 0;
        r.end = 2000;
        r.draft_residue = false;
        r.draft_complete = true;
        r.draft_started = false;
        Dflash2ProbePreconditions p = base;
        p.ring = &r;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("neither cleanly committed nor holding a rewritable") != std::string::npos);
    }
    // A rewritable residue (an absorb left one, no completed block) is startable: the same 16-row
    // block replaces it, which is the second start state the ring rule names.
    {
        Dflash2RingState r;
        r.phase = Dflash2RingPhase::DraftDirty;
        r.from = 0;
        r.end = 2000;
        r.draft_residue = true;
        r.draft_complete = false;
        r.draft_started = false;
        Dflash2ProbePreconditions p = base;
        p.ring = &r;
        int eff = -99;
        err.clear();
        CHECK(dflash2_probe_check_preconditions(p, eff, err));
        CHECK(eff == 5);
    }
    // The floor above the end is refused by the ring rule.
    {
        Dflash2RingState r = committed_ring(2100, 2000);
        Dflash2ProbePreconditions p = base;
        p.ring = &r;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("floor is above its committed end") != std::string::npos);
    }
    // Committed with a fresh tap range: the absorb has not consumed them.
    {
        Dflash2RingState r = committed_ring(0, 2000);
        r.taps_fresh = true;
        Dflash2ProbePreconditions p = base;
        p.ring = &r;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("absorb is still recorded") != std::string::npos);
    }
    // Committed with a pending absorb launch recorded.
    {
        Dflash2RingState r = committed_ring(0, 2000);
        r.absorb_launched = true;
        Dflash2ProbePreconditions p = base;
        p.ring = &r;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("absorb is still recorded") != std::string::npos);
    }

    // Missing ring.
    {
        Dflash2ProbePreconditions p = base;
        p.ring = nullptr;
        int eff = -99;
        err.clear();
        CHECK(!dflash2_probe_check_preconditions(p, eff, err));
        CHECK(err.find("ring state is required") != std::string::npos);
    }
}

// A full request through the entry point.
Dflash2ProbeWiringRequest good_request() {
    Dflash2ProbeWiringRequest req;
    req.pre.probe_present = true;
    req.pre.session_installed = true;
    req.pre.weights_loaded = true;
    req.pre.cur_pos = 2000;
    req.pre.pending_token = 4242;
    req.pre.vocab_size = 262144;
    req.pre.requested_drafts = 7;
    req.pre.max_chunk = 256;
    req.mapped = good_lookup();
    req.views = good_views();
    return req;
}

void test_entry_point() {
    std::string err;
    Dflash2RingState ring = committed_ring(0, 2000);

    // Positive: every field of the plan the step runs with.
    {
        Dflash2ProbeWiringRequest req = good_request();
        req.pre.ring = &ring;
        Dflash2ProbeWiringPlan plan;
        err = "stale";
        CHECK(dflash2_draft_probe_wiring(req, plan, err));
        CHECK(err.empty());
        CHECK(plan.requested_drafts == 7);
        CHECK(plan.effective_drafts == 5);
        CHECK(plan.produced_slots == 15);
        CHECK(plan.anchor == 2000u);
        CHECK(plan.mapped.mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack);
        CHECK(plan.mapped.seq_host == req.mapped.seq_host);
        CHECK(plan.mapped.probs_host == req.mapped.probs_host);
        CHECK(plan.mapped.seq_device == req.mapped.seq_device);
        CHECK(plan.mapped.probs_device == req.mapped.probs_device);
        CHECK(plan.staging.host_rows ==
              reinterpret_cast<const uint16_t*>(req.views.staging_host_rows));
        CHECK(plan.staging.host_rows_bytes == 98304ULL);
        CHECK(plan.staging.device_rows == req.views.staging_device_rows);
        CHECK(plan.staging.device_rows_bytes == 98304ULL);
        CHECK(plan.staging.scratch == nullptr);
        CHECK(plan.staging.scratch_bytes == 0);
    }

    // Positive with a non-BF16 table: the scratch is carried, sized one row.
    {
        Dflash2ProbeWiringRequest req = good_request();
        req.pre.ring = &ring;
        req.views.embed_table_bf16 = false;
        req.views.staging_scratch = craw(kScratchBase);
        req.views.staging_scratch_bytes = kHidden * 4ULL;
        Dflash2ProbeWiringPlan plan;
        err.clear();
        CHECK(dflash2_draft_probe_wiring(req, plan, err));
        CHECK(plan.staging.scratch == reinterpret_cast<const float*>(craw(kScratchBase)));
        CHECK(plan.staging.scratch_bytes == 3072ULL * 4ULL);
    }

    // A refusal from each group leaves the plan untouched.
    {
        Dflash2ProbeWiringRequest req = good_request();
        req.pre.ring = &ring;
        req.pre.probe_present = false;
        Dflash2ProbeWiringPlan plan;
        plan.requested_drafts = -5;
        plan.anchor = 77;
        err.clear();
        CHECK(!dflash2_draft_probe_wiring(req, plan, err));
        CHECK(plan.requested_drafts == -5);
        CHECK(plan.anchor == 77u);
    }
    {
        Dflash2ProbeWiringRequest req = good_request();
        req.pre.ring = &ring;
        req.mapped.seq_host = reinterpret_cast<uint32_t*>(raw(kSeqDeviceBase));
        req.mapped.probs_host = reinterpret_cast<float*>(raw(kProbsDeviceBase));
        Dflash2ProbeWiringPlan plan;
        plan.requested_drafts = -5;
        err.clear();
        CHECK(!dflash2_draft_probe_wiring(req, plan, err));
        CHECK(err.find("host_mapped_alias") != std::string::npos);
        CHECK(plan.requested_drafts == -5);
    }
    {
        Dflash2ProbeWiringRequest req = good_request();
        req.pre.ring = &ring;
        req.views.shared_x = raw(kXBase + 0x1000);
        Dflash2ProbeWiringPlan plan;
        plan.requested_drafts = -5;
        err.clear();
        CHECK(!dflash2_draft_probe_wiring(req, plan, err));
        CHECK(err.find("head activation is not the composed x") != std::string::npos);
        CHECK(plan.requested_drafts == -5);
    }

    // The selector must run on the resolved device buffers, not on some other pair.
    {
        Dflash2ProbeWiringRequest req = good_request();
        req.pre.ring = &ring;
        req.views.selector_seq = craw(kSeqHostBase);
        Dflash2ProbeWiringPlan plan;
        plan.requested_drafts = -5;
        err.clear();
        CHECK(!dflash2_draft_probe_wiring(req, plan, err));
        CHECK(err.find("selector seq buffer is not the resolved device seq buffer") !=
              std::string::npos);
        CHECK(plan.requested_drafts == -5);
    }
    {
        Dflash2ProbeWiringRequest req = good_request();
        req.pre.ring = &ring;
        req.views.selector_probs = craw(kProbsHostBase);
        Dflash2ProbeWiringPlan plan;
        plan.requested_drafts = -5;
        err.clear();
        CHECK(!dflash2_draft_probe_wiring(req, plan, err));
        CHECK(err.find("selector probs buffer is not the resolved device probs buffer") !=
              std::string::npos);
        CHECK(plan.requested_drafts == -5);
    }

    // A refused request clears the caller's stale error text rather than leaving it.
    {
        Dflash2ProbeWiringRequest req = good_request();
        req.pre.ring = &ring;
        req.pre.session_parked = true;
        Dflash2ProbeWiringPlan plan;
        err = "stale";
        CHECK(!dflash2_draft_probe_wiring(req, plan, err));
        CHECK(err.find("parked") != std::string::npos);
    }
}

}  // namespace

int main() {
    test_constants();
    test_mapped_mode();
    test_plan_staging_agreement();
    test_view_identities();
    test_preconditions();
    test_entry_point();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: test_dflash2_draft_probe_wiring (%d failed checks)\n",
                     g_failures);
        return 1;
    }
    std::printf("PASS: test_dflash2_draft_probe_wiring (mapped mode, view identities, "
                "preconditions, N_eff clamp, entry point)\n");
    return 0;
}
