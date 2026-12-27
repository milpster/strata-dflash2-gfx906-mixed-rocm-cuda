// engine/tests/nemochonk/test_dflash2_taps.cpp
//
// Host-only checks for the in-memory DFlash2 block_readout tap contract
// (engine/include/strata/nemochonk/nc_dflash2_taps.hpp). No CUDA, no files
// beyond this translation unit, no network.
//
// Registered in engine/CMakeLists.txt and engine/src/nemochonk/pack/CMakeLists.txt,
// and compilable directly:
//   c++ -std=c++20 -Wall -Wextra -Werror -I engine/include
//       engine/tests/nemochonk/test_dflash2_taps.cpp -o <build>/test_dflash2_taps
// =============================================================================

#include "strata/nemochonk/nc_dflash2_config.hpp"
#include "strata/nemochonk/nc_dflash2_taps.hpp"
#include "strata/nemochonk/nc_tensorfold_cli.hpp"

#include <cstdint>
#include <cstdio>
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

}  // namespace

int main() {
    constexpr int H = nc_dflash2_tap_hidden_size;
    constexpr int T = nc_dflash2_tap_count;
    constexpr int N = nc_dflash2_tap_target_layers;

    // 1. Pinned tap list, agreement with the published drafter config, and the
    // fail-closed geometry gate.
    {
        CHECK(T == 5);
        CHECK(N == 40);
        CHECK(H == 3072);
        CHECK(H == nc_dflash2_hidden_size);
        CHECK(N == nc_dflash2_target_layers);
        CHECK(T == (int)(sizeof(nc_dflash2_target_taps) / sizeof(nc_dflash2_target_taps[0])));
        for (int s = 0; s < T; ++s) {
            CHECK(nc_dflash2_tap_targets[s] == nc_dflash2_target_taps[s]);
        }
        CHECK(nc_dflash2_tap_targets[0] == 0);
        CHECK(nc_dflash2_tap_targets[1] == 10);
        CHECK(nc_dflash2_tap_targets[2] == 19);
        CHECK(nc_dflash2_tap_targets[3] == 29);
        CHECK(nc_dflash2_tap_targets[4] == 39);

        std::string err;
        CHECK(nc_dflash2_tap_geometry_ok(40, 3072, err));
        CHECK(err.empty());

        err.clear();
        CHECK(!nc_dflash2_tap_geometry_ok(39, 3072, err));
        CHECK(err.find("40 target blocks") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_geometry_ok(41, 3072, err));
        CHECK(err.find("40 target blocks") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_geometry_ok(40, 2048, err));
        CHECK(err.find("hidden=3072") != std::string::npos);
    }

    // 2. Exact capture map: {0->block1, 10->11, 19->20, 29->30, 39->final},
    // no block 0 read, no other block captured.
    {
        CHECK(nc_dflash2_tap_slot_for_block(1) == 0);
        CHECK(nc_dflash2_tap_slot_for_block(11) == 1);
        CHECK(nc_dflash2_tap_slot_for_block(20) == 2);
        CHECK(nc_dflash2_tap_slot_for_block(30) == 3);
        CHECK(nc_dflash2_tap_slot_for_block(0) == -1);
        CHECK(nc_dflash2_tap_slot_for_block(39) == -1);
        CHECK(nc_dflash2_tap_slot_for_block(40) == -1);
        // Independent expected map (target layer + 1 block -> slot); avoids tautological checks.
        int expected_slot[N];
        for (int b = 0; b < N; ++b) expected_slot[b] = -1;
        expected_slot[1] = 0;
        expected_slot[11] = 1;
        expected_slot[20] = 2;
        expected_slot[30] = 3;
        for (int b = 0; b < N; ++b) {
            CHECK(nc_dflash2_tap_slot_for_block(b) == expected_slot[b]);
        }
        CHECK(nc_dflash2_tap_slot_for_final_norm(39) == 4);
        CHECK(nc_dflash2_tap_slot_for_final_norm(38) == -1);
        CHECK(nc_dflash2_tap_slot_for_final_norm(40) == -1);
        CHECK(nc_dflash2_tap_slot_for_final_norm(0) == -1);
    }

    // 3. Ring layout arithmetic: [row][slot][hidden] bf16, row-major.
    {
        CHECK(nc_dflash2_tap_row_elems() == T * H);
        CHECK(nc_dflash2_tap_row_elems() == 15360);
        CHECK(nc_dflash2_tap_row_bytes() == (size_t)T * H * 2);
        CHECK(nc_dflash2_tap_row_bytes() == 30720u);

        CHECK(nc_dflash2_tap_offset(0, 0, 0) == 0);
        CHECK(nc_dflash2_tap_offset(0, 1, 0) == (size_t)H);
        CHECK(nc_dflash2_tap_offset(0, 0, H - 1) == (size_t)(H - 1));
        CHECK(nc_dflash2_tap_offset(0, T - 1, H - 1) == (size_t)(T * H - 1));
        CHECK(nc_dflash2_tap_offset(1, 0, 0) == (size_t)(T * H));
        CHECK(nc_dflash2_tap_offset(3, 4, 2) == (size_t)((3 * T + 4) * H + 2));

        for (int r = 0; r < 4; ++r) {
            for (int s = 0; s < T; ++s) {
                const size_t base = nc_dflash2_tap_offset(r, s, 0);
                CHECK(base == (size_t)(r * T + s) * (size_t)H);
                if (s + 1 < T) CHECK(base + (size_t)H == nc_dflash2_tap_offset(r, s + 1, 0));
            }
        }
    }

    // 4. Capture scatter contract. The engine writes one slot with a 2D device
    // copy: dst = ring + slot*H, dst pitch = row_bytes, src pitch = H*2,
    // width = H*2, height = rows. Simulate that copy with the header offsets and
    // check it produces TensorFold's [row][tap_count][hidden] layout with no
    // bleed into other slots.
    {
        const int rows = 4;
        const size_t ring_elems = (size_t)rows * (size_t)nc_dflash2_tap_row_elems();
        std::vector<uint16_t> ring(ring_elems, 0xDEAD);

        auto make_src = [&](int slot) {
            std::vector<uint16_t> src((size_t)rows * (size_t)H);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < H; ++c) {
                    src[(size_t)r * H + c] =
                        (uint16_t)((r * 4093 + slot * 617 + c * 31 + 7) & 0x7FFF);
                }
            }
            return src;
        };
        auto capture = [&](int slot, const std::vector<uint16_t>& src) {
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < H; ++c) {
                    ring[nc_dflash2_tap_offset(r, slot, c)] = src[(size_t)r * H + c];
                }
            }
        };

        // A single slot must not touch any other slot.
        std::vector<uint16_t> first = make_src(0);
        capture(0, first);
        for (int r = 0; r < rows; ++r) {
            CHECK(ring[nc_dflash2_tap_offset(r, 0, 0)] == first[(size_t)r * H]);
            for (int s = 1; s < T; ++s) {
                CHECK(ring[nc_dflash2_tap_offset(r, s, 0)] == 0xDEAD);
            }
        }

        // Fill the remaining slots in capture order.
        std::vector<std::vector<uint16_t>> srcs((size_t)T);
        srcs[0] = first;
        for (int s = 1; s < T; ++s) {
            srcs[(size_t)s] = make_src(s);
            capture(s, srcs[(size_t)s]);
        }

        // Every element was written, and the per-row view is slot 0..4 concatenated,
        // which is the tapWidth vector the drafter consumes.
        size_t sentinel = 0;
        for (uint16_t v : ring) {
            if (v == 0xDEAD) ++sentinel;
        }
        CHECK(sentinel == 0);

        for (int r = 0; r < rows; ++r) {
            const size_t row_base = (size_t)r * (size_t)nc_dflash2_tap_row_elems();
            for (int s = 0; s < T; ++s) {
                for (int c = 0; c < H; ++c) {
                    const uint16_t want = srcs[(size_t)s][(size_t)r * H + c];
                    CHECK(ring[row_base + (size_t)s * H + c] == want);
                    CHECK(ring[nc_dflash2_tap_offset(r, s, c)] == want);
                }
            }
        }
    }

    // 5. Fail-closed guards: load opts (one GPU, or two with the opt-in; peer_device < 0; geometry),
    // per-call forward chunk limit, and step_mtp_* rejection.
    {
        std::string err;
        // Disabled capture never blocks load or forward, including the T <= 0 no-op path.
        CHECK(nc_dflash2_tap_load_device_ok(false, 2, 1, err));
        CHECK(err.empty());
        CHECK(nc_dflash2_tap_load_opts_ok(false, 2, 1, 7, 128, err));
        CHECK(err.empty());
        CHECK(nc_dflash2_tap_forward_request_ok(false, 100000, 16, err));
        CHECK(nc_dflash2_tap_forward_request_ok(false, 0, 16, err));
        CHECK(err.empty());
        CHECK(nc_dflash2_tap_forward_request_ok(false, -1, 16, err));
        CHECK(err.empty());
        CHECK(nc_dflash2_tap_step_mtp_ok(false, err));

        // Load gate while enabled (device helper and combined helper agree).
        CHECK(nc_dflash2_tap_load_device_ok(true, 1, -1, err));
        CHECK(err.empty());
        CHECK(nc_dflash2_tap_load_opts_ok(true, 1, -1, 40, 3072, err));
        CHECK(err.empty());
        err.clear();
        CHECK(!nc_dflash2_tap_load_device_ok(true, 2, -1, err));
        CHECK(err.find("single GPU") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_load_device_ok(true, 1, 0, err));
        CHECK(err.find("peer_device=0") != std::string::npos);

        // Opt-in two-GPU capture (--dflash2-multi-gpu). One and two cards are accepted, a third is
        // not, zero cards is not, and a peer expert device stays refused even with the opt-in.
        err.clear();
        CHECK(nc_dflash2_tap_load_device_ok(true, 1, -1, err, true));
        CHECK(err.empty());
        CHECK(nc_dflash2_tap_load_opts_ok(true, 1, -1, 40, 3072, err, true));
        CHECK(err.empty());
        CHECK(nc_dflash2_tap_load_device_ok(true, 2, -1, err, true));
        CHECK(err.empty());
        CHECK(nc_dflash2_tap_load_opts_ok(true, 2, -1, 40, 3072, err, true));
        CHECK(err.empty());
        err.clear();
        CHECK(!nc_dflash2_tap_load_device_ok(true, 0, -1, err, true));
        CHECK(err.find("at most 2 GPUs") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_load_device_ok(true, 3, -1, err, true));
        CHECK(err.find("at most 2 GPUs") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_load_device_ok(true, 2, 0, err, true));
        CHECK(err.find("peer_device=0") != std::string::npos);
        CHECK(err.find("no peer expert device") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_load_opts_ok(true, 2, -1, 39, 3072, err, true));
        CHECK(err.find("40 target blocks") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_load_opts_ok(true, 2, -1, 40, 2048, err, true));
        CHECK(err.find("hidden=3072") != std::string::npos);
        // The flag-off answers are untouched: the same two-card case still names "single GPU".
        err.clear();
        CHECK(!nc_dflash2_tap_load_opts_ok(true, 2, -1, 40, 3072, err, false));
        CHECK(err.find("single GPU") != std::string::npos);
        err.clear();
        CHECK(nc_dflash2_tap_load_device_ok(false, 5, 3, err, false));
        CHECK(err.empty());
        CHECK(nc_dflash2_tap_load_device_ok(false, 5, 3, err, true));
        CHECK(err.empty());

        err.clear();
        CHECK(!nc_dflash2_tap_load_opts_ok(true, 2, -1, 40, 3072, err));
        CHECK(err.find("single GPU") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_load_opts_ok(true, 0, -1, 40, 3072, err));
        CHECK(err.find("single GPU") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_load_opts_ok(true, 1, 0, 40, 3072, err));
        CHECK(err.find("peer_device=0") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_load_opts_ok(true, 1, 1, 40, 3072, err));
        CHECK(err.find("peer_device=1") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_load_opts_ok(true, 1, -1, 39, 3072, err));
        CHECK(err.find("40 target blocks") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_load_opts_ok(true, 1, -1, 40, 2048, err));
        CHECK(err.find("hidden=3072") != std::string::npos);

        // Forward gate while enabled: one chunk per call, caller splits; T <= 0 fails closed.
        err.clear();
        CHECK(nc_dflash2_tap_forward_request_ok(true, 1, 1, err));
        CHECK(err.empty());
        CHECK(nc_dflash2_tap_forward_request_ok(true, 16, 16, err));
        CHECK(err.empty());
        err.clear();
        CHECK(!nc_dflash2_tap_forward_request_ok(true, 0, 16, err));
        CHECK(err.find("requires 1 <= T <= max_chunk=16") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_forward_request_ok(true, -1, 16, err));
        CHECK(err.find("T=-1") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_forward_request_ok(true, 17, 16, err));
        CHECK(err.find("exceeds max_chunk=16") != std::string::npos);
        CHECK(err.find("caller chunking") != std::string::npos);
        err.clear();
        CHECK(!nc_dflash2_tap_forward_request_ok(true, 1, 0, err));
        CHECK(err.find("max_chunk >= 1") != std::string::npos);

        // step_mtp_* rejected while enabled.
        err.clear();
        CHECK(!nc_dflash2_tap_step_mtp_ok(true, err));
        CHECK(err.find("step_mtp_*") != std::string::npos);
    }

    // --dflash2-multi-gpu's own argument gate, the one main calls after the whole list is parsed.
    // Flag off: every capture combination is allowed, so the default path cannot be changed by it.
    {
        std::string err;
        CHECK(nc_dflash2_multi_gpu_flags_ok(false, "", false, err));
        CHECK(err.empty());
        CHECK(nc_dflash2_multi_gpu_flags_ok(false, "", true, err));
        CHECK(err.empty());
        CHECK(nc_dflash2_multi_gpu_flags_ok(false, "/checkpoint", false, err));
        CHECK(err.empty());
        // Flag on with nothing to spread is the exit-2 refusal, and the message names the fix.
        err.clear();
        CHECK(!nc_dflash2_multi_gpu_flags_ok(true, "", false, err));
        CHECK(err.find("--tensorfold-weights") != std::string::npos);
        CHECK(err.find("would change nothing") != std::string::npos);
        // Flag on is satisfied by either way capture can already be on: the directory, which sets it,
        // or the capture flag itself, which a direct NcEngineOpts filler can set without a directory.
        err.clear();
        CHECK(nc_dflash2_multi_gpu_flags_ok(true, "/checkpoint", false, err));
        CHECK(err.empty());
        CHECK(nc_dflash2_multi_gpu_flags_ok(true, "", true, err));
        CHECK(err.empty());
        CHECK(nc_dflash2_multi_gpu_flags_ok(true, "/checkpoint", true, err));
        CHECK(err.empty());
    }

    if (g_failures == 0) {
        std::puts("PASS: test_dflash2_taps (mapping, geometry gate, layout, scatter, guards, multi-GPU opt-in, flag gate, T<=0)");
        return 0;
    }
    std::fprintf(stderr, "FAIL: test_dflash2_taps (%d failures)\n", g_failures);
    return 1;
}
