// engine/src/nemochonk/nc_dflash2_compose_device.cu
// Standalone composed DFlash2 draft forward (embed prelude + five blocks).
// All host validation runs once before the first launch; launches are requested
// asynchronously on the caller stream with no allocation, synchronization,
// rollback or runtime wiring.
#include "nc_dflash2_compose_device.cuh"

namespace strata::nemochonk {
namespace {

Dflash2BlockLinearActuals block_linear(const NcLinearWeight& src) {
    Dflash2BlockLinearActuals dst;
    dst.bf16 = src.bf16;
    dst.raw = src.raw;
    dst.e8m0 = src.e8m0;
    dst.rows = src.N;
    dst.cols = src.K;
    dst.qtype = src.qtype;
    dst.is_fp8 = src.is_fp8;
    return dst;
}

} // namespace

Dflash2BlockWeightsActuals
dflash2_draft_block_weight_actuals(const Dflash2DraftWeights& w) {
    Dflash2BlockWeightsActuals weights;
    weights.slab = w.slab;
    weights.slab_bytes = w.slab_bytes;
    weights.global_norm = w.norm;
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        const Dflash2DraftLayerWeights& src = w.layers[(size_t)i];
        Dflash2BlockLayerWeightsActuals& dst = weights.layers[i];
        dst.input_layernorm = src.input_layernorm;
        dst.post_attention_layernorm = src.post_attention_layernorm;
        dst.qkv_fused = block_linear(src.qkv_fused);
        dst.kv_fused = block_linear(src.kv_fused);
        dst.o_proj = block_linear(src.o_proj);
        dst.q_norm = src.q_norm;
        dst.k_norm = src.k_norm;
        dst.gate_up_fused = block_linear(src.gate_up_fused);
        dst.down_proj = block_linear(src.down_proj);
        dst.attention_conv_base_kernel = src.attention_conv_base_kernel;
        dst.attention_conv_kernel_projection =
            block_linear(src.attention_conv_kernel_projection);
        dst.mlp_conv_base_kernel = src.mlp_conv_base_kernel;
        dst.mlp_conv_kernel_projection = block_linear(src.mlp_conv_kernel_projection);
    }
    return weights;
}

Dflash2BlockBufferActuals
dflash2_draft_shared_buffer_actuals(const Dflash2ComposeContext& ctx) {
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
    return buffers;
}

bool dflash2_compose_forward(const Dflash2ComposeContext& ctx,
                             const Dflash2ComposeOptions& opts,
                             Dflash2ComposeState& state,
                             Dflash2ComposePlan* plan,
                             std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err) *err = "compose wrapper: " + m;
        return false;
    };

    if (ctx.cublas == nullptr) return fail("cublas handle is null");
    if (ctx.cfg == nullptr) return fail("config pointer is null");
    if (ctx.weights == nullptr) return fail("weights pointer is null");
    if (!ctx.weights->is_loaded()) return fail("draft weights are not loaded");
    if (ctx.weights->layers.size() != static_cast<size_t>(nc_dflash2_layers))
        return fail("draft weight layer count is not " +
                    std::to_string(nc_dflash2_layers));
    if (ctx.device < 0) return fail("device must be a real device id");
    if (ctx.device != ctx.weights->device_id)
        return fail("device " + std::to_string(ctx.device) +
                    " is not the draft slab device " +
                    std::to_string(ctx.weights->device_id));
    if (ctx.emb_rows == nullptr) return fail("embedding rows pointer is null");
    if (!dflash2_compose_state_can_reuse(state))
        return fail("composition state is not idle; rebuild rings and scratch first");

    const Dflash2BlockWeightsActuals weights =
        dflash2_draft_block_weight_actuals(*ctx.weights);
    const Dflash2BlockBufferActuals shared = dflash2_draft_shared_buffer_actuals(ctx);

    Dflash2ComposeEmbedActuals embed;
    embed.emb_rows = ctx.emb_rows;
    embed.emb_rows_bytes = ctx.emb_rows_bytes;
    embed.weight = ctx.weights->layers[0].input_layernorm;

    Dflash2ComposePlan composed;
    std::string validation_err;
    if (!dflash2_compose_validate(*ctx.cfg, opts, weights, shared, ctx.rings, embed,
                                  composed, validation_err)) {
        if (err) *err = validation_err;
        return false;
    }

    const __nv_bfloat16* embed_weight = ctx.weights->layers[0].input_layernorm;
    dflash2_compose_state_begin(state, opts.anchor);
    dflash2_compose_state_note_embed(state);
    if (!nc_dflash2_draft_embed_norm_bf16(ctx.emb_rows, embed_weight, ctx.resid, ctx.x,
                                          composed.rows, composed.hidden, composed.eps,
                                          ctx.stream)) {
        dflash2_compose_state_poison(state, "embed_norm");
        return fail("embed_norm launcher rejected validated arguments");
    }

    for (int layer = 0; layer < nc_dflash2_layers; ++layer) {
        Dflash2BlockContext block;
        block.cfg = ctx.cfg;
        block.weights = ctx.weights;
        block.resid = ctx.resid;
        block.resid_bytes = ctx.resid_bytes;
        block.x = ctx.x;
        block.x_bytes = ctx.x_bytes;
        block.xc = ctx.xc;
        block.xc_bytes = ctx.xc_bytes;
        block.dyn = ctx.dyn;
        block.dyn_bytes = ctx.dyn_bytes;
        block.qkv = ctx.qkv;
        block.qkv_bytes = ctx.qkv_bytes;
        block.q = ctx.q;
        block.q_bytes = ctx.q_bytes;
        block.pm = ctx.pm;
        block.pm_bytes = ctx.pm_bytes;
        block.pl = ctx.pl;
        block.pl_bytes = ctx.pl_bytes;
        block.po = ctx.po;
        block.po_bytes = ctx.po_bytes;
        block.attn = ctx.attn;
        block.attn_bytes = ctx.attn_bytes;
        block.y = ctx.y;
        block.y_bytes = ctx.y_bytes;
        block.gu = ctx.gu;
        block.gu_bytes = ctx.gu_bytes;
        block.act = ctx.act;
        block.act_bytes = ctx.act_bytes;
        block.k_ring = static_cast<__nv_bfloat16*>(ctx.rings[layer].k_ring);
        block.k_ring_bytes = ctx.rings[layer].k_ring_bytes;
        block.v_ring = static_cast<__nv_bfloat16*>(ctx.rings[layer].v_ring);
        block.v_ring_bytes = ctx.rings[layer].v_ring_bytes;
        block.cublas = ctx.cublas;
        block.stream = ctx.stream;

        Dflash2BlockOptions layer_opts;
        layer_opts.layer = layer;
        layer_opts.rows = composed.rows;
        layer_opts.anchor = opts.anchor;
        layer_opts.from = opts.from;

        // Counted before the request: a layer whose launcher returns false was
        // still requested, and its sequence may already have issued part of its
        // launches, so it must not be dropped from the record.
        dflash2_compose_state_note_layer(state, layer);
        std::string layer_err;
        if (!dflash2_block_forward(block, layer_opts, nullptr, &layer_err)) {
            dflash2_compose_state_poison(state, "layer" + std::to_string(layer));
            if (err) *err = "compose wrapper: layer " + std::to_string(layer) + ": " +
                            layer_err;
            return false;
        }
    }

    if (plan) *plan = composed;
    return true;
}

} // namespace strata::nemochonk
