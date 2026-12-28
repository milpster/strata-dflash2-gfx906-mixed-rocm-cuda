// engine/include/strata/nemochonk/nc_grouped_tokens.hpp
//
// How many tokens one grouped-expert launch may carry, and whether it runs on the tensor-core kernels.
//
// The two kernel families are not interchangeable in capacity: the non-TC w1 kernel
// (k_mxfp4_w1_act_grouped) holds its token ids in __shared__ int32_t s_toks[8], and both non-TC kernels
// (w1 and k_mxfp4_w2_accum_grouped, which reads group_tok_ids directly) accumulate m < 8 and drop tokens 8 on,
// while the TC-WMMA pair holds s_toks[64]. A group wider than w1's array writes past it, so the cap and the
// use_tc argument are one decision, taken here, never twice in the caller.
//
// CUDA-free on purpose: the offline tests compile and run it without a GPU.
#pragma once

namespace strata::nemochonk {

// Tokens one grouped launch may carry on each kernel family.
inline constexpr int nc_mxfp4_grouped_tokens_non_tc = 8;    // s_toks[8] in w1; both non-TC kernels stop at 8
inline constexpr int nc_mxfp4_grouped_tokens_tc = 64;       // s_toks[64] in the WMMA grouped kernels

struct NcMxfp4GroupedPlan {
    int max_tokens = nc_mxfp4_grouped_tokens_non_tc;
    bool use_tc = false;
};

// tc_shape: the launch is a TC-shaped mxfp4 group (f32 shape rules of the caller, e.g. latent and inter dims
// divisible by 32). tc_ok: the caller's nc_tc_ok(sm_version), which is always false on HIP because the WMMA
// kernels are compiled out there. A TC shape without TC support stays at the 8-token kernel.
inline NcMxfp4GroupedPlan nc_plan_mxfp4_grouped(bool tc_shape, bool tc_ok) {
    NcMxfp4GroupedPlan plan;
    plan.use_tc = tc_shape && tc_ok;
    plan.max_tokens = plan.use_tc ? nc_mxfp4_grouped_tokens_tc : nc_mxfp4_grouped_tokens_non_tc;
    return plan;
}

}  // namespace strata::nemochonk
