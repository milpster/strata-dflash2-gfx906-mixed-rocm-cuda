// engine/include/strata/nemochonk/nc_dflash2_hproj_launch.hpp
//
// CUDA-free launch-argument adapter for the standalone DFlash2 selector hidden
// projection (hproj). It runs the approved validation/plan in
// nc_dflash2_hproj_plan.hpp against the actual runtime weight view, weight slab
// and buffers, then derives the single M=15 nc_linear argument set:
//   A = input + 6144 bytes   (x_draft = x[row 1]), contiguous [15, 3072] BF16
//   C = output + 0 bytes     (hid row 0), contiguous [15, 256] BF16
//   M=15, N=256, K=3072, scratch=nullptr, scratch_elems=0
// No launch, allocation or runtime wiring happens here; the device launcher in
// nc_dflash2_hproj_device.cu calls nc_linear with these validated arguments.
//
// Validation is exactly the approved plan: published config geometry (including
// tap count/target layer ids), dense BF16 [256, 3072] weight containment at the
// manifest slab offset, input/output presence/16-byte alignment/declared
// capacities, overflow-checked offsets, per-row 16-byte alignment and pairwise
// disjoint accessed ranges. This adapter adds only the derived pointer values
// and re-checks that the pinned M/N/K and null-scratch policy are what the plan
// produced. Failure leaves the output untouched and launches nothing.
#pragma once

#include "strata/nemochonk/nc_dflash2_hproj_plan.hpp"

#include <cstdint>
#include <string>

namespace strata::nemochonk {

// Validated arguments for one M=15 BF16 nc_linear call. a_accessed_bytes and
// c_accessed_bytes are the byte extents covered by the pointers above; the plan
// recorded the same extents from the declared bases.
struct Dflash2HprojLaunchArgs {
    const void* a = nullptr;
    void* c = nullptr;
    int m = 0;
    int n = 0;
    int k = 0;
    uint64_t a_accessed_bytes = 0;
    uint64_t c_accessed_bytes = 0;
    uint64_t scratch_elems = 0;
    bool scratch_null = true;
    Dflash2HprojPlan plan;
};

inline bool dflash2_hproj_launch_args(const Dflash2Config& cfg,
                                      const Dflash2HprojWeightActuals& weight,
                                      const Dflash2HprojBufferActuals& buffers,
                                      Dflash2HprojLaunchArgs& out,
                                      std::string& err) {
    auto fail = [&](const std::string& m) { err = "hproj launch: " + m; return false; };

    Dflash2HprojPlan plan;
    if (!dflash2_hproj_plan(cfg, weight, buffers, plan, err)) return false;
    if (plan.m != nc_dflash2_hproj_rows || plan.n != nc_dflash2_hproj_rank ||
        plan.k != nc_dflash2_hproj_hidden_size) {
        return fail("plan geometry is not the pinned M=15/N=256/K=3072");
    }
    if (!plan.scratch_null || plan.scratch_elems != 0 || plan.scratch_bytes != 0)
        return fail("plan does not describe the mandatory null-scratch policy");

    uintptr_t a_addr = 0;
    uintptr_t c_addr = 0;
    if (!dflash2_hproj_detail::ptr_add_checked(buffers.input, plan.input_byte_offset, a_addr))
        return fail("input x launch pointer offset overflow");
    if (!dflash2_hproj_detail::ptr_add_checked(buffers.output, plan.output_byte_offset, c_addr))
        return fail("output hid launch pointer offset overflow");
    if ((a_addr & 15u) != 0)
        return fail("input x launch pointer is not 16-byte aligned");
    if ((c_addr & 15u) != 0)
        return fail("output hid launch pointer is not 16-byte aligned");
    if (!dflash2_hproj_detail::range_fits(a_addr, plan.input_bytes))
        return fail("input x launch range overflow");
    if (!dflash2_hproj_detail::range_fits(c_addr, plan.output_bytes))
        return fail("output hid launch range overflow");

    Dflash2HprojLaunchArgs args;
    args.a = reinterpret_cast<const void*>(a_addr);
    args.c = reinterpret_cast<void*>(c_addr);
    args.m = plan.m;
    args.n = plan.n;
    args.k = plan.k;
    args.a_accessed_bytes = plan.input_bytes;
    args.c_accessed_bytes = plan.output_bytes;
    args.scratch_elems = plan.scratch_elems;
    args.scratch_null = plan.scratch_null;
    args.plan = plan;

    out = args;
    return true;
}

} // namespace strata::nemochonk
