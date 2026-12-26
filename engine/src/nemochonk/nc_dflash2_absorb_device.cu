// engine/src/nemochonk/nc_dflash2_absorb_device.cu
// CUDA/HIP standalone DFlash2 tap-absorption wrapper. Validates all host
// contracts before the first launch and then requests the pinned fc -> norm16
// -> all layer kv_fused -> all layer prep order per <=256-row batch on the
// caller stream with explicit nc_linear scratch=nullptr. No engine runtime
// wiring, allocation, synchronization or state mutation.
#include "nc_dflash2_absorb_device.cuh"

#include <cstddef>

namespace strata::nemochonk {
namespace {

void fill_linear(const NcLinearWeight& src, Dflash2AbsorbLinearActuals& dst) {
    dst.bf16 = src.bf16;
    dst.raw = src.raw;
    dst.e8m0 = src.e8m0;
    dst.rows = src.N;
    dst.cols = src.K;
    dst.qtype = src.qtype;
    dst.is_fp8 = src.is_fp8;
}

} // namespace

bool dflash2_absorb_chunk(const Dflash2AbsorbContext& ctx,
                          const Dflash2AbsorbOptions& opts,
                          std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err) *err = "absorb wrapper: " + m;
        return false;
    };
    if (ctx.cublas == nullptr) return fail("cublas handle is null");
    if (ctx.cfg == nullptr) return fail("config pointer is null");
    if (ctx.plan == nullptr) return fail("buffer plan pointer is null");
    if (ctx.weights == nullptr) return fail("weights pointer is null");
    if (!ctx.weights->is_loaded())
        return fail("draft weights are not loaded");
    if (ctx.weights->slab == nullptr)
        return fail("draft weight slab pointer is null");
    if (ctx.weights->slab_bytes < ctx.weights->plan.total_bytes)
        return fail("draft weight slab is smaller than the weight plan");
    if (ctx.weights->layers.size() != (size_t)nc_dflash2_layers)
        return fail("draft weight layer count is not " +
                    std::to_string(nc_dflash2_layers));

    Dflash2AbsorbWeightsActuals weights;
    weights.slab = ctx.weights->slab;
    weights.slab_bytes = ctx.weights->slab_bytes;
    fill_linear(ctx.weights->fc_weight, weights.fc);
    weights.hidden_norm = ctx.weights->hidden_norm;
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        fill_linear(ctx.weights->layers[(size_t)i].kv_fused,
                    weights.layers[i].kv_fused);
        weights.layers[i].k_norm = ctx.weights->layers[(size_t)i].k_norm;
    }

    Dflash2AbsorbBufferActuals buffers;
    buffers.taps = ctx.taps;
    buffers.taps_bytes = ctx.taps_bytes;
    buffers.fcx = ctx.fcx;
    buffers.fcx_bytes = ctx.fcx_bytes;
    buffers.hctx = ctx.hctx;
    buffers.hctx_bytes = ctx.hctx_bytes;
    buffers.kv_abs = ctx.kv_abs;
    buffers.kv_abs_bytes = ctx.kv_abs_bytes;
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        buffers.k_ring[i] = ctx.k_ring[i];
        buffers.k_ring_bytes[i] = ctx.k_ring_bytes[i];
        buffers.v_ring[i] = ctx.v_ring[i];
        buffers.v_ring_bytes[i] = ctx.v_ring_bytes[i];
    }

    Dflash2AbsorbPlan plan;
    std::string validation_err;
    if (!dflash2_absorb_validate(*ctx.cfg, *ctx.plan, opts, weights, buffers,
                                 plan, validation_err)) {
        if (err) *err = validation_err;
        return false;
    }

    const uint8_t* taps_base = reinterpret_cast<const uint8_t*>(ctx.taps);
    for (uint64_t bi = 0; bi < plan.batches; ++bi) {
        Dflash2AbsorbBatch batch;
        std::string batch_err;
        if (!dflash2_absorb_batch_at(plan, bi, batch, batch_err)) {
            if (err) *err = batch_err;
            return false;
        }
        const __nv_bfloat16* taps_batch = reinterpret_cast<const __nv_bfloat16*>(
            taps_base + static_cast<size_t>(batch.tap_byte_offset));
        const int rows = static_cast<int>(batch.rows);

        nc_linear(ctx.cublas, taps_batch, ctx.weights->fc_weight, ctx.fcx,
                  rows, nullptr, ctx.stream, nullptr, nullptr, 0);
        if (!nc_dflash2_draft_norm16_bf16(
                ctx.fcx, ctx.weights->hidden_norm, ctx.hctx, rows,
                static_cast<int>(plan.hidden), plan.eps, ctx.stream)) {
            return fail("norm16 launcher rejected validated arguments");
        }
        for (int i = 0; i < nc_dflash2_layers; ++i) {
            __nv_bfloat16* dst = ctx.kv_abs +
                static_cast<size_t>(i) *
                    static_cast<size_t>(plan.kv_abs_layer_elems);
            nc_linear(ctx.cublas, ctx.hctx,
                      ctx.weights->layers[(size_t)i].kv_fused, dst,
                      rows, nullptr, ctx.stream, nullptr, nullptr, 0);
        }
        for (int i = 0; i < nc_dflash2_layers; ++i) {
            const __nv_bfloat16* src = ctx.kv_abs +
                static_cast<size_t>(i) *
                    static_cast<size_t>(plan.kv_abs_layer_elems);
            if (!nc_dflash2_draft_prep_bf16(
                    src, nullptr, ctx.weights->layers[(size_t)i].k_norm,
                    nullptr, ctx.k_ring[i], ctx.v_ring[i], rows,
                    0, static_cast<int>(plan.kv_heads), batch.pos0,
                    static_cast<int>(plan.kv_stride), 0, 0,
                    static_cast<int>(plan.kv_width), plan.ring[i],
                    plan.use_rope[i], plan.eps, plan.theta, ctx.stream)) {
                return fail("prep launcher rejected validated arguments");
            }
        }
    }
    return true;
}

} // namespace strata::nemochonk
