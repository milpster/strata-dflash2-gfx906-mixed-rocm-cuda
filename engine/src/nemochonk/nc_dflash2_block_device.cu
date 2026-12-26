// engine/src/nemochonk/nc_dflash2_block_device.cu
// Standalone CUDA/HIP one-layer DFlash2 draft block wrapper. Validates all
// host contracts before the first launch and requests the pinned per-layer
// sequence on the caller stream; no allocation, synchronization, engine
// runtime wiring or state mutation.
#include "nc_dflash2_block_device.cuh"

#include <cstddef>

namespace strata::nemochonk {
namespace {

void fill_linear(const NcLinearWeight& src, Dflash2BlockLinearActuals& dst) {
    dst.bf16 = src.bf16;
    dst.raw = src.raw;
    dst.e8m0 = src.e8m0;
    dst.rows = src.N;
    dst.cols = src.K;
    dst.qtype = src.qtype;
    dst.is_fp8 = src.is_fp8;
}

} // namespace

bool dflash2_block_forward(const Dflash2BlockContext& ctx,
                           const Dflash2BlockOptions& opts,
                           Dflash2BlockPlan* out_plan,
                           std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err) *err = "block wrapper: " + m;
        return false;
    };
    if (ctx.cublas == nullptr) return fail("cublas handle is null");
    if (ctx.cfg == nullptr) return fail("config pointer is null");
    if (ctx.weights == nullptr) return fail("weights pointer is null");
    if (!ctx.weights->is_loaded())
        return fail("draft weights are not loaded");
    if (ctx.weights->layers.size() != static_cast<size_t>(nc_dflash2_layers))
        return fail("draft weight layer count is not " +
                    std::to_string(nc_dflash2_layers));

    Dflash2BlockWeightsActuals weights;
    weights.slab = ctx.weights->slab;
    weights.slab_bytes = ctx.weights->slab_bytes;
    weights.global_norm = ctx.weights->norm;
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        const Dflash2DraftLayerWeights& src = ctx.weights->layers[(size_t)i];
        Dflash2BlockLayerWeightsActuals& dst = weights.layers[i];
        dst.input_layernorm = src.input_layernorm;
        dst.post_attention_layernorm = src.post_attention_layernorm;
        fill_linear(src.qkv_fused, dst.qkv_fused);
        fill_linear(src.kv_fused, dst.kv_fused);
        fill_linear(src.o_proj, dst.o_proj);
        dst.q_norm = src.q_norm;
        dst.k_norm = src.k_norm;
        fill_linear(src.gate_up_fused, dst.gate_up_fused);
        fill_linear(src.down_proj, dst.down_proj);
        dst.attention_conv_base_kernel = src.attention_conv_base_kernel;
        fill_linear(src.attention_conv_kernel_projection,
                    dst.attention_conv_kernel_projection);
        dst.mlp_conv_base_kernel = src.mlp_conv_base_kernel;
        fill_linear(src.mlp_conv_kernel_projection,
                    dst.mlp_conv_kernel_projection);
    }

    Dflash2BlockBufferActuals buffers;
    buffers.resid = ctx.resid;
    buffers.resid_bytes = ctx.resid_bytes;
    buffers.x = ctx.x;
    buffers.x_bytes = ctx.x_bytes;
    buffers.xc = ctx.xc;
    buffers.xc_bytes = ctx.xc_bytes;
    buffers.dyn = ctx.dyn;
    buffers.dyn_bytes = ctx.dyn_bytes;
    buffers.qkv = ctx.qkv;
    buffers.qkv_bytes = ctx.qkv_bytes;
    buffers.q = ctx.q;
    buffers.q_bytes = ctx.q_bytes;
    buffers.pm = ctx.pm;
    buffers.pm_bytes = ctx.pm_bytes;
    buffers.pl = ctx.pl;
    buffers.pl_bytes = ctx.pl_bytes;
    buffers.po = ctx.po;
    buffers.po_bytes = ctx.po_bytes;
    buffers.attn = ctx.attn;
    buffers.attn_bytes = ctx.attn_bytes;
    buffers.y = ctx.y;
    buffers.y_bytes = ctx.y_bytes;
    buffers.gu = ctx.gu;
    buffers.gu_bytes = ctx.gu_bytes;
    buffers.act = ctx.act;
    buffers.act_bytes = ctx.act_bytes;
    buffers.k_ring = ctx.k_ring;
    buffers.k_ring_bytes = ctx.k_ring_bytes;
    buffers.v_ring = ctx.v_ring;
    buffers.v_ring_bytes = ctx.v_ring_bytes;

    Dflash2BlockPlan plan;
    std::string validation_err;
    if (!dflash2_block_validate(*ctx.cfg, opts, weights, buffers, plan,
                                validation_err)) {
        if (err) *err = validation_err;
        return false;
    }

    const Dflash2DraftLayerWeights& lw = ctx.weights->layers[(size_t)plan.layer];
    const __nv_bfloat16* next_norm = plan.next_norm_is_global
        ? ctx.weights->norm
        : ctx.weights->layers[(size_t)plan.layer + 1].input_layernorm;
    const int rows = plan.rows;
    const int hidden = plan.hidden;
    const int ffn = plan.intermediate;
    const int heads = plan.heads;
    const int kv_heads = plan.kv_heads;
    const int conv_block = plan.conv_block;
    const int conv_groups = plan.conv_groups;
    const int conv_taps = plan.conv_taps;
    const int q_off = 0;
    const int k_off = plan.q_width;
    const int v_off = plan.q_width + plan.kv_width;
    const int stride = plan.qkv_width;

    nc_linear(ctx.cublas, ctx.x, lw.attention_conv_kernel_projection, ctx.dyn,
              rows, nullptr, ctx.stream, nullptr, nullptr, 0);
    if (!nc_dflash2_draft_conv_bf16(
            ctx.x, ctx.dyn, lw.attention_conv_base_kernel, ctx.xc,
            rows, hidden, conv_block, conv_groups, 0, conv_taps, ctx.stream))
        return fail("conv attention launcher rejected validated arguments");
    nc_linear(ctx.cublas, ctx.xc, lw.qkv_fused, ctx.qkv, rows, nullptr,
              ctx.stream, nullptr, nullptr, 0);
    if (!nc_dflash2_draft_prep_bf16(
            ctx.qkv, lw.q_norm, lw.k_norm, ctx.q, ctx.k_ring, ctx.v_ring,
            rows, heads, kv_heads, plan.anchor, stride, q_off, k_off, v_off,
            plan.ring, plan.use_rope, plan.eps, plan.theta, ctx.stream))
        return fail("prep launcher rejected validated arguments");
    if (!nc_dflash2_draft_attend_bf16(
            ctx.q, ctx.k_ring, ctx.v_ring, ctx.pm, ctx.pl, ctx.po, ctx.attn,
            rows, plan.anchor, heads, kv_heads, plan.blocks, plan.key_block,
            plan.first, plan.scale, plan.hi, static_cast<uint32_t>(plan.span),
            plan.ring, plan.from, ctx.stream))
        return fail("attend launcher rejected validated arguments");
    if (plan.blocks > 1) {
        if (!nc_dflash2_draft_attend_merge_bf16(
                ctx.pm, ctx.pl, ctx.po, ctx.attn, rows, heads, plan.blocks,
                ctx.stream))
            return fail("attend_merge launcher rejected validated arguments");
    }
    nc_linear(ctx.cublas, ctx.attn, lw.o_proj, ctx.y, rows, nullptr,
              ctx.stream, nullptr, nullptr, 0);
    if (!nc_dflash2_draft_conv_add_norm_bf16(
            ctx.resid, ctx.y, ctx.dyn, lw.attention_conv_base_kernel,
            lw.post_attention_layernorm, ctx.x, rows, hidden, conv_block,
            conv_groups, 1, conv_taps, plan.eps, ctx.stream))
        return fail("attention conv_add_norm launcher rejected validated arguments");

    nc_linear(ctx.cublas, ctx.x, lw.mlp_conv_kernel_projection, ctx.dyn, rows,
              nullptr, ctx.stream, nullptr, nullptr, 0);
    if (!nc_dflash2_draft_conv_bf16(
            ctx.x, ctx.dyn, lw.mlp_conv_base_kernel, ctx.xc, rows, hidden,
            conv_block, conv_groups, 0, conv_taps, ctx.stream))
        return fail("conv mlp launcher rejected validated arguments");
    nc_linear(ctx.cublas, ctx.xc, lw.gate_up_fused, ctx.gu, rows, nullptr,
              ctx.stream, nullptr, nullptr, 0);
    if (!nc_dflash2_draft_swiglu_bf16(ctx.gu, ctx.act, rows, ffn, ctx.stream))
        return fail("swiglu launcher rejected validated arguments");
    nc_linear(ctx.cublas, ctx.act, lw.down_proj, ctx.y, rows, nullptr,
              ctx.stream, nullptr, nullptr, 0);
    if (!nc_dflash2_draft_conv_add_norm_bf16(
            ctx.resid, ctx.y, ctx.dyn, lw.mlp_conv_base_kernel, next_norm,
            ctx.x, rows, hidden, conv_block, conv_groups, 1, conv_taps,
            plan.eps, ctx.stream))
        return fail("mlp conv_add_norm launcher rejected validated arguments");

    if (out_plan) *out_plan = plan;
    return true;
}

} // namespace strata::nemochonk
