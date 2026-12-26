// engine/src/nemochonk/nc_arch_policy_test.cpp - CPU checks for the pure host route-selection policy.
// No GPU and no CUDA/HIP headers: these pin what the runtime probe hands to nc_classify_device().
#include "nc_arch_policy.cuh"

#include <cstdio>
#include <string_view>

using strata::nemochonk::NcDeviceCaps;
using strata::nemochonk::nc_classify_device;

static int g_failures = 0;

static void expect(const char* tag, bool hip, int major, int minor, std::string_view arch,
                   int want_sm, bool want_bf16, bool want_fp32) {
    const NcDeviceCaps got = nc_classify_device(hip, major, minor, arch);
    if (got.sm == want_sm && got.bf16_tc == want_bf16 && got.fp32_prefill == want_fp32) {
        std::printf("[PASS] %s: sm=%d bf16_tc=%d fp32_prefill=%d\n", tag, got.sm, (int)got.bf16_tc, (int)got.fp32_prefill);
        return;
    }
    std::printf("[FAIL] %s: got sm=%d bf16_tc=%d fp32_prefill=%d, want sm=%d bf16_tc=%d fp32_prefill=%d\n",
                tag, got.sm, (int)got.bf16_tc, (int)got.fp32_prefill, want_sm, (int)want_bf16, (int)want_fp32);
    ++g_failures;
}

int main() {
    // CUDA: byte-for-byte the historical rule (sm >= 80 BF16 tensor cores, sm < 70 FP32 prefill).
    expect("cuda sm_61", false, 6, 1, "", 61, false, true);
    expect("cuda sm_70", false, 7, 0, "", 70, false, false);
    expect("cuda sm_75", false, 7, 5, "", 75, false, false);
    expect("cuda sm_80", false, 8, 0, "", 80, true, false);
    expect("cuda sm_86", false, 8, 6, "", 86, true, false);
    expect("cuda sm_89", false, 8, 9, "", 89, true, false);
    expect("cuda sm_90", false, 9, 0, "", 90, true, false);
    expect("cuda sm_100", false, 10, 0, "", 100, true, false);
    expect("cuda sm_120", false, 12, 0, "", 120, true, false);

    // HIP Vega20/MI50/MI60: HIP reports gfx906 as capability 9.0, which the historical sm rule read as Hopper-class
    // BF16 tensor cores. These parts have no BF16 matrix unit and take the lossless FP32 prefill route instead.
    expect("hip gfx906", true, 9, 0, "gfx906", 90, false, true);
    expect("hip gfx906:xnack-", true, 9, 0, "gfx906:xnack-", 90, false, true);
    expect("hip GFX906", true, 9, 0, "GFX906", 90, false, true);
    expect("hip gfx900", true, 9, 0, "gfx900", 90, false, true);
    expect("hip gfx902", true, 9, 0, "gfx902", 90, false, true);
    expect("hip gfx904", true, 9, 0, "gfx904", 90, false, true);

    // Every other HIP family keeps today's behaviour unchanged.
    expect("hip gfx908", true, 9, 0, "gfx908", 90, true, false);
    expect("hip gfx90a", true, 9, 4, "gfx90a", 94, true, false);
    expect("hip gfx942", true, 9, 4, "gfx942", 94, true, false);
    expect("hip gfx1030", true, 10, 3, "gfx1030", 103, true, false);
    expect("hip gfx1100", true, 11, 0, "gfx1100", 110, true, false);
    expect("hip gfx1201", true, 12, 0, "gfx1201", 120, true, false);
    expect("hip unknown name", true, 9, 0, "gfx9cxx", 90, true, false);
    expect("hip empty name", true, 9, 0, "", 90, true, false);

    // The reported sm value itself is untouched, so logging and every other sm consumer stay as they were.
    const NcDeviceCaps hip906 = nc_classify_device(true, 9, 0, "gfx906");
    const NcDeviceCaps cuda90 = nc_classify_device(false, 9, 0, "");
    if (hip906.sm == cuda90.sm && hip906.bf16_tc != cuda90.bf16_tc) {
        std::printf("[PASS] gfx906 vs cuda sm_90 separated while sm stays 90\n");
    } else {
        std::printf("[FAIL] gfx906 vs cuda sm_90 not separated\n");
        ++g_failures;
    }

    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
