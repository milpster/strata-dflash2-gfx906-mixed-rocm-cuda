// engine/src/nemochonk/nc_dflash2_draft_device.cu
// CUDA/HIP device kernels for the NemoChonk DFlash2 draft dynamic conv,
// BF16 embedding-row copy + RMSNorm, BF16 RMSNorm, fused
// conv+residual+RMSNorm, SwiGLU, padded Q/K/V prep
// (RMSNorm + optional RoPE + raw V ring copy), bidirectional sliding/global
// block GQA attention, multi-block partial merge primitives, and the linear
// selector Top-32 part/join and greedy bilinear walk. See
// nc_dflash2_draft_device.cuh for the exact contract. Selector execution is
// unwired; the tree selector is unsupported.
#include "nc_dflash2_draft_device.cuh"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>

namespace strata::nemochonk {
namespace {

__device__ __forceinline__ uint16_t nc_dflash2_draft_bf16_bits(__nv_bfloat16 v) {
    uint16_t b = 0;
    memcpy(&b, &v, sizeof b);
    return b;
}

__device__ __forceinline__ float nc_dflash2_draft_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float nc_dflash2_draft_load_bf16(const __nv_bfloat16* p) {
    return nc_dflash2_draft_bits_to_f32(nc_dflash2_draft_bf16_bits(*p));
}

__device__ __forceinline__ void nc_dflash2_draft_load_bf16x4(const __nv_bfloat16* p, float out[4]) {
    uint2 w;
    memcpy(&w, p, sizeof w);
    out[0] = __uint_as_float((w.x & 0xFFFFu) << 16);
    out[1] = __uint_as_float(w.x & 0xFFFF0000u);
    out[2] = __uint_as_float((w.y & 0xFFFFu) << 16);
    out[3] = __uint_as_float(w.y & 0xFFFF0000u);
}

__device__ __forceinline__ void nc_dflash2_draft_store_bf16x4(__nv_bfloat16* p, const uint16_t bits[4]) {
    uint2 w;
    w.x = static_cast<uint32_t>(bits[0]) | (static_cast<uint32_t>(bits[1]) << 16);
    w.y = static_cast<uint32_t>(bits[2]) | (static_cast<uint32_t>(bits[3]) << 16);
    memcpy(p, &w, sizeof w);
}

__device__ __forceinline__ uint32_t nc_dflash2_draft_bf16_round_bits(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
}

__device__ __forceinline__ float nc_dflash2_draft_bf16_round(float v) {
    return __uint_as_float(nc_dflash2_draft_bf16_round_bits(v));
}

__device__ __forceinline__ uint16_t nc_dflash2_draft_f32_to_bf16_bits(float v) {
    return static_cast<uint16_t>(nc_dflash2_draft_bf16_round_bits(v) >> 16);
}

__device__ __forceinline__ void nc_dflash2_draft_store_bf16_bits(__nv_bfloat16* p, uint16_t b) {
    memcpy(p, &b, sizeof b);
}

__device__ __forceinline__ void nc_dflash2_draft_conv_chunk(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    int row,
    int ch,
    int width,
    int block,
    int groups,
    int side,
    int taps,
    float out4[4]) {
    const int r_mod = row % block;
    const int g = ch / (width / groups);
    const size_t width_z = static_cast<size_t>(width);
    const size_t taps_z = static_cast<size_t>(taps);
    const size_t groups_z = static_cast<size_t>(groups);
    const size_t dyn_row_stride = static_cast<size_t>(2) * taps_z * groups_z;
    const size_t dyn_side_offset = static_cast<size_t>(side) * taps_z * groups_z;
    const size_t base_side_offset = static_cast<size_t>(side) * taps_z * width_z;
    float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int tp = 0; tp < taps && r_mod >= tp; ++tp) {
        const size_t x_off = static_cast<size_t>(row - tp) * width_z + static_cast<size_t>(ch);
        const size_t b_off = base_side_offset + static_cast<size_t>(tp) * width_z + static_cast<size_t>(ch);
        const size_t d_idx = static_cast<size_t>(row) * dyn_row_stride + dyn_side_offset +
                             static_cast<size_t>(tp) * groups_z + static_cast<size_t>(g);
        float xv[4];
        float bv[4];
        nc_dflash2_draft_load_bf16x4(x + x_off, xv);
        nc_dflash2_draft_load_bf16x4(base + b_off, bv);
        const float dv = nc_dflash2_draft_load_bf16(dyn + d_idx);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float bx = nc_dflash2_draft_bf16_round(__fmul_rn(bv[j], xv[j]));
            const float y0 = nc_dflash2_draft_bf16_round(__fadd_rn(y[j], bx));
            y[j] = nc_dflash2_draft_bf16_round(__fmaf_rn(dv, xv[j], y0));
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out4[j] = y[j];
    }
}

__device__ __forceinline__ float nc_dflash2_draft_norm_inv(
    float ss,
    int t,
    float* red,
    int width,
    float eps) {
    red[t] = ss;
    __syncthreads();
#pragma unroll
    for (int shift = 16; shift >= 1; shift >>= 1) {
        const float v = __fadd_rn(red[t], red[t ^ shift]);
        __syncthreads();
        red[t] = v;
        __syncthreads();
    }
    float tot = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        tot = __fadd_rn(tot, red[i * 32]);
    }
    const float mean = __fdiv_rn(tot, static_cast<float>(width));
    const float denom = __fsqrt_rn(__fadd_rn(mean, eps));
    return __fdiv_rn(1.0f, denom);
}

__device__ __forceinline__ float nc_dflash2_draft_prep_inv(
    float ss,
    int lane,
    float* red,
    float eps) {
    red[lane] = ss;
    __syncthreads();
#pragma unroll
    for (int shift = 16; shift >= 1; shift >>= 1) {
        const float v = __fadd_rn(red[lane], red[lane ^ shift]);
        __syncthreads();
        red[lane] = v;
        __syncthreads();
    }
    const float sum = red[0];
    const float mean = __fmul_rn(sum, 1.0f / 128.0f);
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
}

__device__ __forceinline__ float nc_dflash2_draft_attend_sum(float dp, int lane, float* red) {
    red[lane] = dp;
    __syncthreads();
#pragma unroll
    for (int shift = 16; shift >= 1; shift >>= 1) {
        const float v = __fadd_rn(red[lane], red[lane ^ shift]);
        __syncthreads();
        red[lane] = v;
        __syncthreads();
    }
    const float sum = red[0];
    __syncthreads();
    return sum;
}

__device__ __forceinline__ float nc_dflash2_draft_logical_wave32_max(
    float val,
    float* buf0,
    float* buf1,
    int tid) {
    float* src = buf0;
    float* dst = buf1;
    src[tid] = val;
    __syncthreads();
#pragma unroll
    for (int shift = 16; shift >= 1; shift >>= 1) {
        dst[tid] = fmaxf(src[tid], src[tid ^ shift]);
        __syncthreads();
        float* tmp = src;
        src = dst;
        dst = tmp;
    }
    return src[tid];
}

__device__ __forceinline__ uint32_t nc_dflash2_draft_logical_wave32_min_u32(
    uint32_t val,
    uint32_t* buf0,
    uint32_t* buf1,
    int tid) {
    uint32_t* src = buf0;
    uint32_t* dst = buf1;
    src[tid] = val;
    __syncthreads();
#pragma unroll
    for (int shift = 16; shift >= 1; shift >>= 1) {
        const uint32_t a = src[tid];
        const uint32_t b = src[tid ^ shift];
        dst[tid] = a < b ? a : b;
        __syncthreads();
        uint32_t* tmp = src;
        src = dst;
        dst = tmp;
    }
    return src[tid];
}

__device__ __forceinline__ float nc_dflash2_draft_logical_wave32_sum(
    float val,
    float* buf0,
    float* buf1,
    int tid) {
    float* src = buf0;
    float* dst = buf1;
    src[tid] = val;
    __syncthreads();
#pragma unroll
    for (int shift = 16; shift >= 1; shift >>= 1) {
        dst[tid] = __fadd_rn(src[tid], src[tid ^ shift]);
        __syncthreads();
        float* tmp = src;
        src = dst;
        dst = tmp;
    }
    return src[tid];
}

}  // namespace

__global__ void k_nc_dflash2_draft_conv(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ dyn,
                                        const __nv_bfloat16* __restrict__ base,
                                        __nv_bfloat16* __restrict__ y,
                                        int rows,
                                        int width,
                                        int block,
                                        int groups,
                                        int side,
                                        int taps) {
    const int ch4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int w4 = width >> 2;
    if (ch4 >= w4 || row >= rows) return;
    const int ch = ch4 << 2;
    float out4[4];
    nc_dflash2_draft_conv_chunk(x, dyn, base, row, ch, width, block, groups, side, taps, out4);
    uint16_t out_bits[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out_bits[j] = nc_dflash2_draft_f32_to_bf16_bits(out4[j]);
    }
    const size_t out_off = static_cast<size_t>(row) * static_cast<size_t>(width) +
                           static_cast<size_t>(ch);
    nc_dflash2_draft_store_bf16x4(y + out_off, out_bits);
}

__global__ void k_nc_dflash2_draft_swiglu(const __nv_bfloat16* __restrict__ gu,
                                          __nv_bfloat16* __restrict__ out,
                                          int rows,
                                          int width) {
    const int ch4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int w4 = width >> 2;
    if (ch4 >= w4 || row >= rows) return;
    const int ch = ch4 << 2;
    const size_t width_z = static_cast<size_t>(width);
    const size_t gu_row = static_cast<size_t>(row) * (2u * width_z);
    float gv[4];
    float uv[4];
    nc_dflash2_draft_load_bf16x4(gu + gu_row + static_cast<size_t>(ch), gv);
    nc_dflash2_draft_load_bf16x4(gu + gu_row + width_z + static_cast<size_t>(ch), uv);
    uint16_t out_bits[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        // expf is affected by the target's --use_fast_math (CUDA) / flush-denormal
        // flags (see header); conv and the surrounding ops stay explicitly RN.
        const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gv[j])));
        const float sr = nc_dflash2_draft_bf16_round(__fmul_rn(gv[j], sig));
        out_bits[j] = nc_dflash2_draft_f32_to_bf16_bits(__fmul_rn(sr, uv[j]));
    }
    const size_t out_off = static_cast<size_t>(row) * width_z + static_cast<size_t>(ch);
    nc_dflash2_draft_store_bf16x4(out + out_off, out_bits);
}

__global__ void k_nc_dflash2_draft_norm16(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ weight,
                                          __nv_bfloat16* __restrict__ out,
                                          int rows,
                                          int width,
                                          float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    __shared__ float red[256];
    const int w4 = width >> 2;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(width);
    float cache[4][4];
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int d4 = t + c * 256;
        if (d4 < w4) {
            float xv[4];
            nc_dflash2_draft_load_bf16x4(x + row_off + static_cast<size_t>(d4) * 4u, xv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                cache[c][j] = xv[j];
                ss = __fmaf_rn(xv[j], xv[j], ss);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) cache[c][j] = 0.0f;
        }
    }
    const float inv = nc_dflash2_draft_norm_inv(ss, t, red, width, eps);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int d4 = t + c * 256;
        if (d4 < w4) {
            const size_t ch_off = static_cast<size_t>(d4) * 4u;
            float wv[4];
            nc_dflash2_draft_load_bf16x4(weight + ch_off, wv);
            uint16_t out_bits[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float normed = nc_dflash2_draft_bf16_round(__fmul_rn(cache[c][j], inv));
                out_bits[j] = nc_dflash2_draft_f32_to_bf16_bits(__fmul_rn(wv[j], normed));
            }
            nc_dflash2_draft_store_bf16x4(out + row_off + ch_off, out_bits);
        }
    }
}

__global__ void k_nc_dflash2_draft_embed_norm(
    const __nv_bfloat16* __restrict__ emb_rows,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ resid,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int width,
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    __shared__ float red[256];
    const int w4 = width >> 2;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(width);
    float cache[4][4];
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int d4 = t + c * 256;
        if (d4 < w4) {
            const size_t ch_off = static_cast<size_t>(d4) * 4u;
            float ev[4];
            nc_dflash2_draft_load_bf16x4(emb_rows + row_off + ch_off, ev);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t idx = row_off + ch_off + static_cast<size_t>(j);
                cache[c][j] = ev[j];
                resid[idx] = ev[j];
                ss = __fmaf_rn(ev[j], ev[j], ss);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) cache[c][j] = 0.0f;
        }
    }
    const float inv = nc_dflash2_draft_norm_inv(ss, t, red, width, eps);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int d4 = t + c * 256;
        if (d4 < w4) {
            const size_t ch_off = static_cast<size_t>(d4) * 4u;
            float wv[4];
            nc_dflash2_draft_load_bf16x4(weight + ch_off, wv);
            uint16_t out_bits[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float normed =
                    nc_dflash2_draft_bf16_round(__fmul_rn(cache[c][j], inv));
                out_bits[j] = nc_dflash2_draft_f32_to_bf16_bits(__fmul_rn(wv[j], normed));
            }
            nc_dflash2_draft_store_bf16x4(out + row_off + ch_off, out_bits);
        }
    }
}

__global__ void k_nc_dflash2_draft_conv_add_norm(float* __restrict__ resid,
                                                 const __nv_bfloat16* __restrict__ x,
                                                 const __nv_bfloat16* __restrict__ dyn,
                                                 const __nv_bfloat16* __restrict__ base,
                                                 const __nv_bfloat16* __restrict__ weight,
                                                 __nv_bfloat16* __restrict__ out,
                                                 int rows,
                                                 int width,
                                                 int block,
                                                 int groups,
                                                 int side,
                                                 int taps,
                                                 float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    __shared__ float red[256];
    const int w4 = width >> 2;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(width);
    float cache[4][4];
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int ch4 = t + c * 256;
        if (ch4 < w4) {
            const int ch = ch4 << 2;
            float y4[4];
            nc_dflash2_draft_conv_chunk(x, dyn, base, row, ch, width, block, groups, side, taps, y4);
            const size_t chunk_off = row_off + static_cast<size_t>(ch);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t idx = chunk_off + static_cast<size_t>(j);
                const float nv = nc_dflash2_draft_bf16_round(__fadd_rn(resid[idx], y4[j]));
                cache[c][j] = nv;
                resid[idx] = nv;
                ss = __fmaf_rn(nv, nv, ss);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) cache[c][j] = 0.0f;
        }
    }
    const float inv = nc_dflash2_draft_norm_inv(ss, t, red, width, eps);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int ch4 = t + c * 256;
        if (ch4 < w4) {
            const size_t ch_off = static_cast<size_t>(ch4) * 4u;
            float wv[4];
            nc_dflash2_draft_load_bf16x4(weight + ch_off, wv);
            uint16_t out_bits[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float normed = nc_dflash2_draft_bf16_round(__fmul_rn(cache[c][j], inv));
                out_bits[j] = nc_dflash2_draft_f32_to_bf16_bits(__fmul_rn(wv[j], normed));
            }
            nc_dflash2_draft_store_bf16x4(out + row_off + ch_off, out_bits);
        }
    }
}

__global__ void k_nc_dflash2_draft_prep(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ qw,
                                        const __nv_bfloat16* __restrict__ kw,
                                        __nv_bfloat16* __restrict__ q_out,
                                        __nv_bfloat16* __restrict__ k_ring,
                                        __nv_bfloat16* __restrict__ v_ring,
                                        int rows,
                                        int heads,
                                        int kv_heads,
                                        uint32_t pos0,
                                        int stride,
                                        int q_off,
                                        int k_off,
                                        int v_off,
                                        int ring,
                                        bool use_rope,
                                        float eps,
                                        float theta) {
    const int unit = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (unit >= heads + kv_heads || row >= rows) return;
    __shared__ float red[32];
    __shared__ float nrm[128];
    const bool is_q = unit < heads;
    const int head = is_q ? unit : unit - heads;
    const int source_col = (is_q ? q_off : k_off) + head * 128;
    const size_t source_base = static_cast<size_t>(row) * static_cast<size_t>(stride) +
                               static_cast<size_t>(source_col);
    const __nv_bfloat16* weight = is_q ? qw : kw;
    float xv[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + j * 32;
        xv[j] = nc_dflash2_draft_load_bf16(x + source_base + static_cast<size_t>(d));
        ss = __fmaf_rn(xv[j], xv[j], ss);
    }
    const float inv = nc_dflash2_draft_prep_inv(ss, lane, red, eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + j * 32;
        const float wv = nc_dflash2_draft_load_bf16(weight + d);
        const float t = nc_dflash2_draft_bf16_round(__fmul_rn(xv[j], inv));
        nrm[d] = nc_dflash2_draft_bf16_round(__fmul_rn(wv, t));
    }
    __syncthreads();
    const uint32_t pos = pos0 + static_cast<uint32_t>(row);
    const uint32_t slot = pos % static_cast<uint32_t>(ring);
    const float pos_f = static_cast<float>(pos);
    __nv_bfloat16* dst = is_q
        ? q_out + (static_cast<size_t>(row) * static_cast<size_t>(heads) +
                   static_cast<size_t>(head)) * 128u
        : k_ring + (static_cast<size_t>(slot) * static_cast<size_t>(kv_heads) +
                    static_cast<size_t>(head)) * 128u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + j * 32;
        const float nd = nrm[d];
        uint16_t bits = 0;
        if (use_rope) {
            const int i_half = d & 63;
            const float exp_arg = __fmul_rn(static_cast<float>(i_half << 1), 1.0f / 128.0f);
            const float angle = __fdiv_rn(pos_f, powf(theta, exp_arg));
            const float cs = nc_dflash2_draft_bf16_round(cosf(angle));
            const float sn = nc_dflash2_draft_bf16_round(sinf(angle));
            const float partner = d < 64 ? -nrm[d + 64] : nrm[d - 64];
            const float rot = __fadd_rn(nc_dflash2_draft_bf16_round(__fmul_rn(nd, cs)),
                                        nc_dflash2_draft_bf16_round(__fmul_rn(partner, sn)));
            bits = nc_dflash2_draft_f32_to_bf16_bits(rot);
        } else {
            bits = nc_dflash2_draft_f32_to_bf16_bits(nd);
        }
        nc_dflash2_draft_store_bf16_bits(dst + d, bits);
    }
    if (!is_q) {
        const size_t v_src_off = static_cast<size_t>(row) * static_cast<size_t>(stride) +
                                 static_cast<size_t>(v_off) + static_cast<size_t>(head) * 128u;
        __nv_bfloat16* v_dst = v_ring +
            (static_cast<size_t>(slot) * static_cast<size_t>(kv_heads) +
             static_cast<size_t>(head)) * 128u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + j * 32;
            const uint16_t bits = nc_dflash2_draft_bf16_bits(
                x[v_src_off + static_cast<size_t>(d)]);
            nc_dflash2_draft_store_bf16_bits(v_dst + d, bits);
        }
    }
}

__global__ void k_nc_dflash2_draft_attend(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    float* __restrict__ pm,
    float* __restrict__ pl,
    float* __restrict__ po,
    __nv_bfloat16* __restrict__ direct_out,
    uint32_t rows,
    uint32_t pos0,
    uint32_t heads,
    uint32_t kv_heads,
    uint32_t blocks,
    uint32_t chunk,
    uint32_t first,
    float scale,
    uint32_t hi,
    uint32_t window,
    uint32_t ring,
    uint32_t floor_v) {
    const uint32_t head = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t z = blockIdx.z;
    const int lane = static_cast<int>(threadIdx.x);
    if (head >= heads || row >= rows || z >= blocks) return;
    __shared__ float red[32];
    const uint32_t g_per_kv = heads / kv_heads;
    const uint32_t kv = head / g_per_kv;
    const size_t slot_out =
        (static_cast<size_t>(head) * static_cast<size_t>(rows) + static_cast<size_t>(row)) *
            static_cast<size_t>(blocks) +
        static_cast<size_t>(z);
    const uint32_t p_row = pos0 + row;
    const uint32_t p1 = p_row + 1u;
    const uint32_t win_lo = p1 > window ? p1 - window : 0u;
    const uint32_t lo = win_lo > floor_v ? win_lo : floor_v;
    const uint32_t blk_start = (first + z) * chunk;
    const uint32_t from = lo > blk_start ? lo : blk_start;
    const uint32_t blk_end = blk_start + chunk;
    const uint32_t to = hi < blk_end ? hi : blk_end;
    const size_t q_base =
        (static_cast<size_t>(row) * static_cast<size_t>(heads) + static_cast<size_t>(head)) *
            128u +
        static_cast<size_t>(lane) * 4u;
    if (from >= to) {
        if (blocks == 1u) {
            const uint16_t zero_bits[4] = {0u, 0u, 0u, 0u};
            nc_dflash2_draft_store_bf16x4(direct_out + q_base, zero_bits);
        } else if (lane == 0) {
            pm[slot_out] = __uint_as_float(0xFF800000u);
            pl[slot_out] = 0.0f;
        }
        return;
    }
    float qraw[4];
    nc_dflash2_draft_load_bf16x4(q + q_base, qraw);
    float qv[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = __fmul_rn(qraw[j], scale);
    const float neg_inf = __uint_as_float(0xFF800000u);
    float top = neg_inf;
    float mass = 0.0f;
    for (uint32_t ki = from; ki < to; ++ki) {
        const size_t kslot =
            static_cast<size_t>(ki % ring) * static_cast<size_t>(kv_heads) +
            static_cast<size_t>(kv);
        const size_t kv_base = kslot * 128u + static_cast<size_t>(lane) * 4u;
        float kraw[4];
        float vraw[4];
        nc_dflash2_draft_load_bf16x4(k_ring + kv_base, kraw);
        nc_dflash2_draft_load_bf16x4(v_ring + kv_base, vraw);
        float dp = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dp = __fmaf_rn(qv[j], kraw[j], dp);
        const float sc = nc_dflash2_draft_attend_sum(dp, lane, red);
        const float old_t = top;
        const float peak = fmaxf(old_t, sc);
        const float rs = old_t == neg_inf ? 0.0f : expf(__fsub_rn(old_t, peak));
        const float w = expf(__fsub_rn(sc, peak));
        mass = __fmaf_rn(mass, rs, w);
        top = peak;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j] = __fmaf_rn(acc[j], rs, __fmul_rn(w, vraw[j]));
        }
    }
    if (blocks == 1u) {
        const float inv = mass > 0.0f ? __fdiv_rn(1.0f, mass) : 0.0f;
        uint16_t out_bits[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out_bits[j] = nc_dflash2_draft_f32_to_bf16_bits(__fmul_rn(acc[j], inv));
        }
        nc_dflash2_draft_store_bf16x4(direct_out + q_base, out_bits);
        return;
    }
    if (lane == 0) {
        pm[slot_out] = top;
        pl[slot_out] = mass;
    }
    const size_t po_base = slot_out * 128u + static_cast<size_t>(lane) * 4u;
    float4 pv;
    pv.x = acc[0];
    pv.y = acc[1];
    pv.z = acc[2];
    pv.w = acc[3];
    *reinterpret_cast<float4*>(po + po_base) = pv;
}

__global__ void k_nc_dflash2_draft_attend_merge(
    const float* __restrict__ pm,
    const float* __restrict__ pl,
    const float* __restrict__ po,
    __nv_bfloat16* __restrict__ o,
    uint32_t rows,
    uint32_t heads,
    uint32_t blocks) {
    const uint32_t head = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const int lane = static_cast<int>(threadIdx.x);
    if (head >= heads || row >= rows) return;
    const size_t base =
        (static_cast<size_t>(head) * static_cast<size_t>(rows) + static_cast<size_t>(row)) *
        static_cast<size_t>(blocks);
    const float neg_inf = __uint_as_float(0xFF800000u);
    float top = neg_inf;
    for (uint32_t z = 0; z < blocks; ++z) {
        top = fmaxf(top, pm[base + static_cast<size_t>(z)]);
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mass = 0.0f;
    for (uint32_t z = 0; z < blocks; ++z) {
        const size_t sl = base + static_cast<size_t>(z);
        const float mv = pm[sl];
        if (mv != neg_inf) {
            const float w = expf(__fsub_rn(mv, top));
            mass = __fmaf_rn(pl[sl], w, mass);
            const size_t po_base = sl * 128u + static_cast<size_t>(lane) * 4u;
            const float4 pv = *reinterpret_cast<const float4*>(po + po_base);
            acc[0] = __fmaf_rn(pv.x, w, acc[0]);
            acc[1] = __fmaf_rn(pv.y, w, acc[1]);
            acc[2] = __fmaf_rn(pv.z, w, acc[2]);
            acc[3] = __fmaf_rn(pv.w, w, acc[3]);
        }
    }
    const float inv = mass > 0.0f ? __fdiv_rn(1.0f, mass) : 0.0f;
    uint16_t out_bits[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out_bits[j] = nc_dflash2_draft_f32_to_bf16_bits(__fmul_rn(acc[j], inv));
    }
    const size_t o_base =
        (static_cast<size_t>(row) * static_cast<size_t>(heads) + static_cast<size_t>(head)) *
            128u +
        static_cast<size_t>(lane) * 4u;
    nc_dflash2_draft_store_bf16x4(o + o_base, out_bits);
}

__global__ void k_nc_dflash2_draft_topk32_part(
    const __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ lut,
    float* __restrict__ pvals,
    uint32_t* __restrict__ pids,
    uint32_t rows,
    uint32_t head_vocab,
    uint32_t top_k,
    uint32_t chunks,
    bool has_lut) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const int t = static_cast<int>(threadIdx.x);
    if (chunk >= chunks || row >= rows) return;
    const int sg = t >> 5;
    const int lane = t & 31;
    const float neg_inf = __uint_as_float(0xFF800000u);
    const uint32_t inv_id = 0xFFFFFFFFu;
    const int64_t idx0 =
        static_cast<int64_t>(chunk) * 2048 + static_cast<int64_t>(t) * 8;
    const size_t row_base =
        static_cast<size_t>(row) * static_cast<size_t>(head_vocab);
    float rv[8];
    uint32_t ri[8];
    float lv = neg_inf;
    uint32_t li = inv_id;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        rv[j] = neg_inf;
        ri[j] = inv_id;
    }
    const bool fast = idx0 + 8 <= static_cast<int64_t>(head_vocab);
    if (fast) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int64_t tok = idx0 + j;
            const float val = nc_dflash2_draft_load_bf16(
                logits + row_base + static_cast<size_t>(tok));
            rv[j] = val;
            ri[j] = static_cast<uint32_t>(tok);
            if (val > lv) {
                lv = val;
                li = static_cast<uint32_t>(tok);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int64_t tok = idx0 + j;
            if (tok < static_cast<int64_t>(head_vocab)) {
                const float val = nc_dflash2_draft_load_bf16(
                    logits + row_base + static_cast<size_t>(tok));
                rv[j] = val;
                ri[j] = static_cast<uint32_t>(tok);
                if (val > lv) {
                    lv = val;
                    li = static_cast<uint32_t>(tok);
                }
            }
        }
    }
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];
    __shared__ uint32_t sm_win[1];
    __shared__ float red0[256];
    __shared__ float red1[256];
    __shared__ uint32_t redi0[256];
    __shared__ uint32_t redi1[256];
    const size_t out_base =
        (static_cast<size_t>(row) * static_cast<size_t>(chunks) +
         static_cast<size_t>(chunk)) *
        static_cast<size_t>(top_k);
    for (uint32_t k = 0; k < top_k; ++k) {
        const float sv = nc_dflash2_draft_logical_wave32_max(lv, red0, red1, t);
        const uint32_t sel = lv == sv ? li : inv_id;
        const uint32_t si =
            nc_dflash2_draft_logical_wave32_min_u32(sel, redi0, redi1, t);
        if (lane == 0) {
            sm_v[sg] = sv;
            sm_i[sg] = si;
        }
        __syncthreads();
        float gv = neg_inf;
        uint32_t gi = inv_id;
        if (sg == 0 && lane < 8) {
            gv = sm_v[lane];
            gi = sm_i[lane];
        }
        const float bv =
            nc_dflash2_draft_logical_wave32_max(gv, red0, red1, t);
        const uint32_t gsel = gv == bv ? gi : inv_id;
        const uint32_t bi =
            nc_dflash2_draft_logical_wave32_min_u32(gsel, redi0, redi1, t);
        if (sg == 0 && lane == 0) {
            const size_t out_idx = out_base + static_cast<size_t>(k);
            pvals[out_idx] = bv;
            uint32_t mapped = bi;
            if (has_lut && bi < head_vocab) {
                mapped = lut[bi];
            }
            pids[out_idx] = mapped;
            sm_win[0] = bi;
        }
        __syncthreads();
        const uint32_t win = sm_win[0];
        if (li == win) {
            lv = neg_inf;
            li = inv_id;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t cij = ri[j];
                if (cij == win) {
                    rv[j] = neg_inf;
                    ri[j] = inv_id;
                } else {
                    const float cv = rv[j];
                    if (cv > lv || (cv == lv && cij < li)) {
                        lv = cv;
                        li = cij;
                    }
                }
            }
        }
    }
}

__global__ void k_nc_dflash2_draft_topk32_join(
    const float* __restrict__ pvals,
    const uint32_t* __restrict__ pids,
    float* __restrict__ vals_out,
    uint32_t* __restrict__ ids_out,
    uint32_t rows,
    uint32_t top_k,
    uint32_t chunks) {
    const uint32_t row = blockIdx.x;
    const int t = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const int sg = t >> 5;
    const int lane = t & 31;
    const uint32_t total = chunks * top_k;
    const size_t row_base =
        static_cast<size_t>(row) * static_cast<size_t>(total);
    const float neg_inf = __uint_as_float(0xFF800000u);
    const uint32_t inv_id = 0xFFFFFFFFu;
    float rv[16];
    uint32_t ri[16];
    float lv = neg_inf;
    uint32_t li = inv_id;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        rv[j] = neg_inf;
        ri[j] = inv_id;
        const size_t idx =
            static_cast<size_t>(t) + static_cast<size_t>(j) * 256u;
        if (idx < static_cast<size_t>(total)) {
            const float val = pvals[row_base + idx];
            const uint32_t id = pids[row_base + idx];
            rv[j] = val;
            ri[j] = id;
            if (val > lv || (val == lv && id < li)) {
                lv = val;
                li = id;
            }
        }
    }
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];
    __shared__ uint32_t sm_win[1];
    __shared__ float red0[256];
    __shared__ float red1[256];
    __shared__ uint32_t redi0[256];
    __shared__ uint32_t redi1[256];
    const size_t out_base =
        static_cast<size_t>(row) * static_cast<size_t>(top_k);
    for (uint32_t k = 0; k < top_k; ++k) {
        const float sv = nc_dflash2_draft_logical_wave32_max(lv, red0, red1, t);
        const uint32_t sel = lv == sv ? li : inv_id;
        const uint32_t si =
            nc_dflash2_draft_logical_wave32_min_u32(sel, redi0, redi1, t);
        if (lane == 0) {
            sm_v[sg] = sv;
            sm_i[sg] = si;
        }
        __syncthreads();
        float gv = neg_inf;
        uint32_t gi = inv_id;
        if (sg == 0 && lane < 8) {
            gv = sm_v[lane];
            gi = sm_i[lane];
        }
        const float bv =
            nc_dflash2_draft_logical_wave32_max(gv, red0, red1, t);
        const uint32_t gsel = gv == bv ? gi : inv_id;
        const uint32_t bi =
            nc_dflash2_draft_logical_wave32_min_u32(gsel, redi0, redi1, t);
        if (sg == 0 && lane == 0) {
            const size_t out_idx = out_base + static_cast<size_t>(k);
            vals_out[out_idx] = bv;
            ids_out[out_idx] = bi;
            sm_win[0] = bi;
        }
        __syncthreads();
        const uint32_t win = sm_win[0];
        if (li == win) {
            lv = neg_inf;
            li = inv_id;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t cij = ri[j];
                if (cij == win) {
                    rv[j] = neg_inf;
                    ri[j] = inv_id;
                } else {
                    const float cv = rv[j];
                    if (cv > lv || (cv == lv && cij < li)) {
                        lv = cv;
                        li = cij;
                    }
                }
            }
        }
    }
}

__global__ void k_nc_dflash2_draft_walk(
    const float* __restrict__ uv,
    const uint32_t* __restrict__ ui,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    uint32_t* __restrict__ seq,
    float* __restrict__ probs,
    uint32_t slots,
    uint32_t rank,
    uint32_t top_k,
    uint32_t vocab,
    float softcap,
    float inv_t) {
    const int lane = static_cast<int>(threadIdx.x);
    const int sg = static_cast<int>(threadIdx.y);
    const int tid = sg * 32 + lane;
    const float neg_inf = __uint_as_float(0xFF800000u);
    __shared__ float ah[256];
    __shared__ float cscore[32];
    __shared__ uint32_t prev_sh[1];
    __shared__ float red0[1024];
    __shared__ float red1[1024];
    __shared__ uint32_t redi0[1024];
    __shared__ uint32_t redi1[1024];
    if (tid == 0) {
        prev_sh[0] = seq[0];
    }
    __syncthreads();
    for (uint32_t e = 0; e < slots; ++e) {
        const uint32_t prev = prev_sh[0];
        if (prev < vocab && tid < static_cast<int>(rank)) {
            const size_t a_idx =
                static_cast<size_t>(prev) * static_cast<size_t>(rank) +
                static_cast<size_t>(tid);
            const size_t h_idx =
                static_cast<size_t>(e) * static_cast<size_t>(rank) +
                static_cast<size_t>(tid);
            const float av = nc_dflash2_draft_load_bf16(pred_cb + a_idx);
            const float hv = nc_dflash2_draft_load_bf16(h + h_idx);
            ah[tid] = nc_dflash2_draft_bf16_round(__fmul_rn(av, hv));
        }
        __syncthreads();
        const size_t slot_base =
            static_cast<size_t>(e) * static_cast<size_t>(top_k);
        const bool in_top = static_cast<uint32_t>(sg) < top_k;
        uint32_t cand = 0u;
        if (in_top) cand = ui[slot_base + static_cast<size_t>(sg)];
        const bool ok_c = in_top && prev < vocab && cand < vocab;
        float acc = 0.0f;
        if (ok_c) {
            const size_t b_base =
                static_cast<size_t>(cand) * static_cast<size_t>(rank);
            const int off8 = lane * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float bv = nc_dflash2_draft_load_bf16(
                    succ_cb + b_base + static_cast<size_t>(off8 + j));
                acc = __fmaf_rn(ah[off8 + j], bv, acc);
            }
        }
        const float pair =
            nc_dflash2_draft_logical_wave32_sum(acc, red0, red1, tid);
        if (in_top && lane == 0) {
            float score = neg_inf;
            if (ok_c) {
                const float uval = uv[slot_base + static_cast<size_t>(sg)];
                const float sv0 = nc_dflash2_draft_bf16_round(
                    __fadd_rn(uval, nc_dflash2_draft_bf16_round(pair)));
                score = sv0;
                if (softcap > 0.0f) {
                    score = __fmul_rn(
                        softcap, tanhf(__fdiv_rn(sv0, softcap)));
                }
            }
            cscore[sg] = score;
        }
        __syncthreads();
        const bool sg0 = sg == 0;
        const bool in_top_lane = static_cast<uint32_t>(lane) < top_k;
        float my_s = neg_inf;
        if (sg0 && in_top_lane) my_s = cscore[lane];
        const float best =
            nc_dflash2_draft_logical_wave32_max(my_s, red0, red1, tid);
        const uint32_t sel_c =
            (sg0 && in_top_lane && my_s == best)
                ? static_cast<uint32_t>(lane)
                : 32u;
        const uint32_t best_c =
            nc_dflash2_draft_logical_wave32_min_u32(sel_c, redi0, redi1, tid);
        float p_num = 0.0f;
        if (sg0 && in_top_lane && my_s > neg_inf) {
            p_num = expf(__fmul_rn(__fsub_rn(my_s, best), inv_t));
        }
        const float p_den =
            nc_dflash2_draft_logical_wave32_sum(p_num, red0, red1, tid);
        if (sg0 && lane == 0) {
            const bool ok_w = best_c < top_k && best > neg_inf;
            uint32_t next_tok = 0xFFFFFFFFu;
            if (ok_w) {
                next_tok = ui[slot_base + static_cast<size_t>(best_c)];
            }
            prev_sh[0] = next_tok;
            seq[static_cast<size_t>(e) + 1u] = next_tok;
            const float pr =
                (ok_w && p_den > 0.0f)
                    ? __fdiv_rn(1.0f, p_den)
                    : 0.0f;
            probs[e] = pr;
        }
        __syncthreads();
    }
    // System-scope release for the mapped seq/probs stores above (thread 0 wrote
    // them); orders them before the host reads after its stream sync.
    if (tid == 0) {
        __threadfence_system();
    }
}

static constexpr int nc_dflash2_draft_max_grid_y = 65535;
static constexpr int64_t nc_dflash2_draft_max_grid_x = 2147483647LL;

static bool nc_dflash2_draft_grid_ok(int rows, int width, int& grid_x) {
    if (rows <= 0 || rows > nc_dflash2_draft_max_grid_y) return false;
    if (width <= 0 || (width & 3) != 0) return false;
    const int64_t w4 = static_cast<int64_t>(width) >> 2;
    const int64_t blocks_x = (w4 + 255) / 256;
    if (blocks_x <= 0 || blocks_x > nc_dflash2_draft_max_grid_x) return false;
    grid_x = static_cast<int>(blocks_x);
    return true;
}

static bool nc_dflash2_draft_conv_args_ok(int width,
                                          int block,
                                          int groups,
                                          int side,
                                          int taps) {
    if (block <= 0 || groups <= 0 || (width % groups) != 0) return false;
    if (taps < 0 || (side != 0 && side != 1)) return false;
    return true;
}

static bool nc_dflash2_draft_conv_geometry_ok(int rows,
                                              int width,
                                              int block,
                                              int groups,
                                              int side,
                                              int taps,
                                              int& grid_x) {
    if (!nc_dflash2_draft_grid_ok(rows, width, grid_x)) return false;
    return nc_dflash2_draft_conv_args_ok(width, block, groups, side, taps);
}

static bool nc_dflash2_draft_norm_geometry_ok(int rows, int width, float eps) {
    if (rows <= 0) return false;
    if (width <= 0 || (width & 3) != 0 || width > 4096) return false;
    return std::isfinite(eps);
}

static bool nc_dflash2_draft_prep_geometry_ok(int rows,
                                              int heads,
                                              int kv_heads,
                                              uint32_t pos0,
                                              int stride,
                                              int q_off,
                                              int k_off,
                                              int v_off,
                                              int ring,
                                              bool use_rope,
                                              float eps,
                                              float theta) {
    if (rows <= 0 || rows > nc_dflash2_draft_max_grid_y) return false;
    if (heads < 0 || kv_heads <= 0) return false;
    if (ring <= 0 || rows > ring) return false;
    if (stride <= 0 || q_off < 0 || k_off < 0 || v_off < 0) return false;
    if (!std::isfinite(eps)) return false;
    if (use_rope && (!std::isfinite(theta) || theta <= 0.0f)) return false;
    const int64_t units = static_cast<int64_t>(heads) + static_cast<int64_t>(kv_heads);
    if (units <= 0 || units > nc_dflash2_draft_max_grid_x) return false;
    if (static_cast<uint64_t>(pos0) + static_cast<uint64_t>(rows - 1) > 0xFFFFFFFFull) {
        return false;
    }
    constexpr int64_t head_dim = 128;
    const int64_t stride64 = static_cast<int64_t>(stride);
    if (heads > 0 && static_cast<int64_t>(q_off) + static_cast<int64_t>(heads) * head_dim >
                          stride64) {
        return false;
    }
    if (static_cast<int64_t>(k_off) + static_cast<int64_t>(kv_heads) * head_dim > stride64) {
        return false;
    }
    if (static_cast<int64_t>(v_off) + static_cast<int64_t>(kv_heads) * head_dim > stride64) {
        return false;
    }
    return true;
}

static bool nc_dflash2_draft_size_mul_ok(size_t a, size_t b) {
    if (a == 0 || b == 0) return true;
    return a <= std::numeric_limits<size_t>::max() / b;
}

static bool nc_dflash2_draft_ranges_overlap(const void* a, size_t abytes,
                                            const void* b, size_t bbytes) {
    if (!a || !b || abytes == 0 || bbytes == 0) return false;
    const uintptr_t ap = reinterpret_cast<uintptr_t>(a);
    const uintptr_t bp = reinterpret_cast<uintptr_t>(b);
    return ap >= bp ? (ap - bp) < bbytes : (bp - ap) < abytes;
}

static bool nc_dflash2_draft_embed_norm_geometry_ok(int rows,
                                                    int width,
                                                    float eps) {
    if (rows <= 0 || static_cast<int64_t>(rows) > nc_dflash2_draft_max_grid_x) {
        return false;
    }
    if (!nc_dflash2_draft_norm_geometry_ok(rows, width, eps)) return false;
    const size_t rows_z = static_cast<size_t>(rows);
    const size_t width_z = static_cast<size_t>(width);
    if (!nc_dflash2_draft_size_mul_ok(rows_z, width_z)) return false;
    if (!nc_dflash2_draft_size_mul_ok(rows_z * width_z, 4u)) return false;
    return true;
}

static bool nc_dflash2_draft_attend_geometry_ok(int rows,
                                                uint32_t pos0,
                                                int heads,
                                                int kv_heads,
                                                int blocks,
                                                int chunk,
                                                int first,
                                                float scale,
                                                uint32_t hi,
                                                uint32_t window,
                                                int ring,
                                                uint32_t floor_v) {
    if (rows <= 0 || rows > nc_dflash2_draft_max_grid_y) return false;
    if (heads <= 0 || static_cast<int64_t>(heads) > nc_dflash2_draft_max_grid_x) return false;
    if (kv_heads <= 0 || (heads % kv_heads) != 0) return false;
    if (blocks <= 0 || blocks > nc_dflash2_draft_max_grid_y) return false;
    if (chunk <= 0 || first < 0 || ring <= 0) return false;
    if (!std::isfinite(scale)) return false;
    if (window == 0u || floor_v > pos0) return false;
    const uint64_t pos0_64 = static_cast<uint64_t>(pos0);
    const uint64_t hi64 = pos0_64 + static_cast<uint64_t>(rows);
    if (hi64 > 0xFFFFFFFFull) return false;
    if (static_cast<uint64_t>(hi) != hi64) return false;
    const uint64_t p1 = pos0_64 + 1u;
    const uint64_t win_lo = p1 > static_cast<uint64_t>(window)
        ? p1 - static_cast<uint64_t>(window)
        : 0u;
    const uint64_t global_lo = win_lo > static_cast<uint64_t>(floor_v)
        ? win_lo
        : static_cast<uint64_t>(floor_v);
    if (global_lo >= hi64) return false;
    const uint64_t chunk64 = static_cast<uint64_t>(chunk);
    if (static_cast<uint64_t>(first) != global_lo / chunk64) return false;
    const uint64_t last_block = (hi64 - 1u) / chunk64;
    if (last_block < static_cast<uint64_t>(first)) return false;
    if (static_cast<uint64_t>(blocks) != last_block - static_cast<uint64_t>(first) + 1u) {
        return false;
    }
    if (static_cast<uint64_t>(ring) < hi64 - global_lo) return false;
    const uint64_t last_blk_start =
        (static_cast<uint64_t>(first) + static_cast<uint64_t>(blocks) - 1u) * chunk64;
    if (last_blk_start > 0xFFFFFFFFull || last_blk_start + chunk64 > 0xFFFFFFFFull) {
        return false;
    }
    const size_t rows_z = static_cast<size_t>(rows);
    const size_t heads_z = static_cast<size_t>(heads);
    const size_t kv_heads_z = static_cast<size_t>(kv_heads);
    const size_t blocks_z = static_cast<size_t>(blocks);
    const size_t ring_z = static_cast<size_t>(ring);
    if (!nc_dflash2_draft_size_mul_ok(rows_z, heads_z)) return false;
    const size_t rows_heads = rows_z * heads_z;
    if (!nc_dflash2_draft_size_mul_ok(rows_heads, 128u)) return false;
    if (!nc_dflash2_draft_size_mul_ok(ring_z, kv_heads_z)) return false;
    if (!nc_dflash2_draft_size_mul_ok(ring_z * kv_heads_z, 128u)) return false;
    if (!nc_dflash2_draft_size_mul_ok(rows_heads, blocks_z)) return false;
    const size_t slots = rows_heads * blocks_z;
    if (!nc_dflash2_draft_size_mul_ok(slots, 128u)) return false;
    return true;
}

static bool nc_dflash2_draft_attend_merge_geometry_ok(int rows, int heads, int blocks) {
    if (rows <= 0 || rows > nc_dflash2_draft_max_grid_y) return false;
    if (heads <= 0 || static_cast<int64_t>(heads) > nc_dflash2_draft_max_grid_x) return false;
    if (blocks <= 1) return false;
    const size_t rows_z = static_cast<size_t>(rows);
    const size_t heads_z = static_cast<size_t>(heads);
    const size_t blocks_z = static_cast<size_t>(blocks);
    if (!nc_dflash2_draft_size_mul_ok(rows_z, heads_z)) return false;
    const size_t rows_heads = rows_z * heads_z;
    if (!nc_dflash2_draft_size_mul_ok(rows_heads, 128u)) return false;
    if (!nc_dflash2_draft_size_mul_ok(rows_heads, blocks_z)) return false;
    const size_t slots = rows_heads * blocks_z;
    if (!nc_dflash2_draft_size_mul_ok(slots, 128u)) return false;
    return true;
}

static bool nc_dflash2_draft_topk32_part_geometry_ok(int rows,
                                                         int head_vocab,
                                                         int top_k,
                                                         int chunks) {
    if (rows <= 0 || rows > nc_dflash2_draft_max_grid_y) return false;
    if (head_vocab <= 0 || top_k <= 0 || top_k > 2048) return false;
    if (chunks <= 0 ||
        static_cast<int64_t>(chunks) > nc_dflash2_draft_max_grid_x) {
        return false;
    }
    const int64_t expected =
        (static_cast<int64_t>(head_vocab) + 2047) / 2048;
    if (expected != static_cast<int64_t>(chunks)) return false;
    const size_t rows_z = static_cast<size_t>(rows);
    const size_t head_vocab_z = static_cast<size_t>(head_vocab);
    const size_t chunks_z = static_cast<size_t>(chunks);
    const size_t top_z = static_cast<size_t>(top_k);
    if (!nc_dflash2_draft_size_mul_ok(rows_z, head_vocab_z)) return false;
    if (!nc_dflash2_draft_size_mul_ok(rows_z, chunks_z)) return false;
    if (!nc_dflash2_draft_size_mul_ok(rows_z * chunks_z, top_z)) return false;
    return true;
}

static bool nc_dflash2_draft_topk32_join_geometry_ok(int rows,
                                                     int top_k,
                                                     int chunks) {
    if (rows <= 0 ||
        static_cast<int64_t>(rows) > nc_dflash2_draft_max_grid_x) {
        return false;
    }
    if (top_k <= 0 || chunks <= 0) return false;
    const int64_t total =
        static_cast<int64_t>(chunks) * static_cast<int64_t>(top_k);
    if (total <= 0 || total > 4096) return false;
    const size_t rows_z = static_cast<size_t>(rows);
    const size_t total_z = static_cast<size_t>(total);
    const size_t top_z = static_cast<size_t>(top_k);
    if (!nc_dflash2_draft_size_mul_ok(rows_z, total_z)) return false;
    if (!nc_dflash2_draft_size_mul_ok(rows_z, top_z)) return false;
    return true;
}

static bool nc_dflash2_draft_walk_geometry_ok(int slots,
                                              int rank,
                                              int top_k,
                                              int vocab,
                                              float softcap,
                                              float inv_t) {
    if (slots <= 0 || rank != 256) return false;
    if (top_k <= 0 || top_k > 32 || top_k > rank) return false;
    if (vocab <= 0) return false;
    if (!std::isfinite(softcap) || softcap < 0.0f) return false;
    if (!std::isfinite(inv_t) || inv_t <= 0.0f) return false;
    const size_t slots_z = static_cast<size_t>(slots);
    const size_t rank_z = static_cast<size_t>(rank);
    const size_t top_z = static_cast<size_t>(top_k);
    const size_t vocab_z = static_cast<size_t>(vocab);
    if (slots_z > std::numeric_limits<size_t>::max() - 1u) return false;
    if (!nc_dflash2_draft_size_mul_ok(slots_z, top_z)) return false;
    if (!nc_dflash2_draft_size_mul_ok(slots_z, rank_z)) return false;
    if (!nc_dflash2_draft_size_mul_ok(vocab_z, rank_z)) return false;
    return true;
}

bool nc_dflash2_draft_conv_bf16(const __nv_bfloat16* x,
                                const __nv_bfloat16* dyn,
                                const __nv_bfloat16* base,
                                __nv_bfloat16* y,
                                int rows,
                                int width,
                                int block,
                                int groups,
                                int side,
                                int taps,
                                cudaStream_t stream) {
    if (!x || !dyn || !base || !y) return false;
    int grid_x = 0;
    if (!nc_dflash2_draft_conv_geometry_ok(rows, width, block, groups, side, taps, grid_x)) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(rows), 1u);
    const dim3 block_dim(256u, 1u, 1u);
    k_nc_dflash2_draft_conv<<<grid, block_dim, 0, stream>>>(
        x, dyn, base, y, rows, width, block, groups, side, taps);
    return true;
}

bool nc_dflash2_draft_swiglu_bf16(const __nv_bfloat16* gu,
                                  __nv_bfloat16* out,
                                  int rows,
                                  int width,
                                  cudaStream_t stream) {
    if (!gu || !out) return false;
    int grid_x = 0;
    if (!nc_dflash2_draft_grid_ok(rows, width, grid_x)) return false;
    const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(rows), 1u);
    const dim3 block_dim(256u, 1u, 1u);
    k_nc_dflash2_draft_swiglu<<<grid, block_dim, 0, stream>>>(gu, out, rows, width);
    return true;
}

bool nc_dflash2_draft_norm16_bf16(const __nv_bfloat16* x,
                                  const __nv_bfloat16* weight,
                                  __nv_bfloat16* out,
                                  int rows,
                                  int width,
                                  float eps,
                                  cudaStream_t stream) {
    if (!x || !weight || !out) return false;
    if (!nc_dflash2_draft_norm_geometry_ok(rows, width, eps)) return false;
    const dim3 grid(static_cast<unsigned>(rows), 1u, 1u);
    const dim3 block_dim(256u, 1u, 1u);
    k_nc_dflash2_draft_norm16<<<grid, block_dim, 0, stream>>>(x, weight, out, rows, width, eps);
    return true;
}

bool nc_dflash2_draft_embed_norm_bf16(const __nv_bfloat16* emb_rows,
                                      const __nv_bfloat16* weight,
                                      float* resid,
                                      __nv_bfloat16* out,
                                      int rows,
                                      int width,
                                      float eps,
                                      cudaStream_t stream) {
    if (!emb_rows || !weight || !resid || !out) return false;
    if (!nc_dflash2_draft_embed_norm_geometry_ok(rows, width, eps)) return false;
    const size_t elems =
        static_cast<size_t>(rows) * static_cast<size_t>(width);
    const size_t bf16_bytes = elems * 2u;
    const size_t f32_bytes = elems * 4u;
    const size_t weight_bytes = static_cast<size_t>(width) * 2u;
    if (nc_dflash2_draft_ranges_overlap(emb_rows, bf16_bytes, weight, weight_bytes) ||
        nc_dflash2_draft_ranges_overlap(emb_rows, bf16_bytes, resid, f32_bytes) ||
        nc_dflash2_draft_ranges_overlap(emb_rows, bf16_bytes, out, bf16_bytes) ||
        nc_dflash2_draft_ranges_overlap(weight, weight_bytes, resid, f32_bytes) ||
        nc_dflash2_draft_ranges_overlap(weight, weight_bytes, out, bf16_bytes) ||
        nc_dflash2_draft_ranges_overlap(resid, f32_bytes, out, bf16_bytes)) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>(rows), 1u, 1u);
    const dim3 block_dim(256u, 1u, 1u);
    k_nc_dflash2_draft_embed_norm<<<grid, block_dim, 0, stream>>>(
        emb_rows, weight, resid, out, rows, width, eps);
    return true;
}

bool nc_dflash2_draft_conv_add_norm_bf16(float* resid,
                                         const __nv_bfloat16* x,
                                         const __nv_bfloat16* dyn,
                                         const __nv_bfloat16* base,
                                         const __nv_bfloat16* weight,
                                         __nv_bfloat16* out,
                                         int rows,
                                         int width,
                                         int block,
                                         int groups,
                                         int side,
                                         int taps,
                                         float eps,
                                         cudaStream_t stream) {
    if (!resid || !x || !dyn || !base || !weight || !out) return false;
    if (!nc_dflash2_draft_norm_geometry_ok(rows, width, eps)) return false;
    if (!nc_dflash2_draft_conv_args_ok(width, block, groups, side, taps)) return false;
    const dim3 grid(static_cast<unsigned>(rows), 1u, 1u);
    const dim3 block_dim(256u, 1u, 1u);
    k_nc_dflash2_draft_conv_add_norm<<<grid, block_dim, 0, stream>>>(
        resid, x, dyn, base, weight, out, rows, width, block, groups, side, taps, eps);
    return true;
}

bool nc_dflash2_draft_prep_bf16(const __nv_bfloat16* x,
                                const __nv_bfloat16* qw,
                                const __nv_bfloat16* kw,
                                __nv_bfloat16* q_out,
                                __nv_bfloat16* k_ring,
                                __nv_bfloat16* v_ring,
                                int rows,
                                int heads,
                                int kv_heads,
                                uint32_t pos0,
                                int stride,
                                int q_off,
                                int k_off,
                                int v_off,
                                int ring,
                                bool use_rope,
                                float eps,
                                float theta,
                                cudaStream_t stream) {
    if (!x || !kw || !k_ring || !v_ring) return false;
    if (heads > 0 && (!qw || !q_out)) return false;
    if (!nc_dflash2_draft_prep_geometry_ok(rows, heads, kv_heads, pos0, stride,
                                           q_off, k_off, v_off, ring, use_rope,
                                           eps, theta)) {
        return false;
    }
    const int units = heads + kv_heads;
    const dim3 grid(static_cast<unsigned>(units), static_cast<unsigned>(rows), 1u);
    const dim3 block_dim(32u, 1u, 1u);
    k_nc_dflash2_draft_prep<<<grid, block_dim, 0, stream>>>(
        x, qw, kw, q_out, k_ring, v_ring, rows, heads, kv_heads, pos0, stride,
        q_off, k_off, v_off, ring, use_rope, eps, theta);
    return true;
}

bool nc_dflash2_draft_attend_bf16(const __nv_bfloat16* q,
                                  const __nv_bfloat16* k_ring,
                                  const __nv_bfloat16* v_ring,
                                  float* pm,
                                  float* pl,
                                  float* po,
                                  __nv_bfloat16* direct_out,
                                  int rows,
                                  uint32_t pos0,
                                  int heads,
                                  int kv_heads,
                                  int blocks,
                                  int chunk,
                                  int first,
                                  float scale,
                                  uint32_t hi,
                                  uint32_t window,
                                  int ring,
                                  uint32_t floor_v,
                                  cudaStream_t stream) {
    if (!q || !k_ring || !v_ring || !direct_out) return false;
    if (!nc_dflash2_draft_attend_geometry_ok(rows, pos0, heads, kv_heads, blocks,
                                             chunk, first, scale, hi, window, ring,
                                             floor_v)) {
        return false;
    }
    if (blocks > 1 && (!pm || !pl || !po)) return false;
    const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(rows),
                    static_cast<unsigned>(blocks));
    const dim3 block_dim(32u, 1u, 1u);
    k_nc_dflash2_draft_attend<<<grid, block_dim, 0, stream>>>(
        q, k_ring, v_ring, pm, pl, po, direct_out,
        static_cast<uint32_t>(rows), pos0, static_cast<uint32_t>(heads),
        static_cast<uint32_t>(kv_heads), static_cast<uint32_t>(blocks),
        static_cast<uint32_t>(chunk), static_cast<uint32_t>(first), scale,
        hi, window, static_cast<uint32_t>(ring), floor_v);
    return true;
}

bool nc_dflash2_draft_attend_merge_bf16(const float* pm,
                                        const float* pl,
                                        const float* po,
                                        __nv_bfloat16* o,
                                        int rows,
                                        int heads,
                                        int blocks,
                                        cudaStream_t stream) {
    if (!pm || !pl || !po || !o) return false;
    if (!nc_dflash2_draft_attend_merge_geometry_ok(rows, heads, blocks)) return false;
    const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(rows), 1u);
    const dim3 block_dim(32u, 1u, 1u);
    k_nc_dflash2_draft_attend_merge<<<grid, block_dim, 0, stream>>>(
        pm, pl, po, o, static_cast<uint32_t>(rows), static_cast<uint32_t>(heads),
        static_cast<uint32_t>(blocks));
    return true;
}

bool nc_dflash2_draft_topk32_part_bf16(const __nv_bfloat16* logits,
                                       const uint32_t* lut,
                                       float* pvals,
                                       uint32_t* pids,
                                       int rows,
                                       int head_vocab,
                                       int top_k,
                                       int chunks,
                                       bool has_lut,
                                       cudaStream_t stream) {
    if (!logits || !pvals || !pids) return false;
    if (has_lut && !lut) return false;
    if (!nc_dflash2_draft_topk32_part_geometry_ok(rows, head_vocab, top_k,
                                                  chunks)) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>(chunks), static_cast<unsigned>(rows), 1u);
    const dim3 block_dim(256u, 1u, 1u);
    k_nc_dflash2_draft_topk32_part<<<grid, block_dim, 0, stream>>>(
        logits, lut, pvals, pids,
        static_cast<uint32_t>(rows), static_cast<uint32_t>(head_vocab),
        static_cast<uint32_t>(top_k), static_cast<uint32_t>(chunks), has_lut);
    return true;
}

bool nc_dflash2_draft_topk32_join_f32(const float* pvals,
                                      const uint32_t* pids,
                                      float* vals_out,
                                      uint32_t* ids_out,
                                      int rows,
                                      int top_k,
                                      int chunks,
                                      cudaStream_t stream) {
    if (!pvals || !pids || !vals_out || !ids_out) return false;
    if (!nc_dflash2_draft_topk32_join_geometry_ok(rows, top_k, chunks)) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>(rows), 1u, 1u);
    const dim3 block_dim(256u, 1u, 1u);
    k_nc_dflash2_draft_topk32_join<<<grid, block_dim, 0, stream>>>(
        pvals, pids, vals_out, ids_out,
        static_cast<uint32_t>(rows), static_cast<uint32_t>(top_k),
        static_cast<uint32_t>(chunks));
    return true;
}

bool nc_dflash2_draft_walk_bf16(const float* uv,
                                const uint32_t* ui,
                                const __nv_bfloat16* h,
                                const __nv_bfloat16* pred_cb,
                                const __nv_bfloat16* succ_cb,
                                uint32_t* seq,
                                float* probs,
                                int slots,
                                int rank,
                                int top_k,
                                int vocab,
                                float softcap,
                                float inv_t,
                                cudaStream_t stream) {
    if (!uv || !ui || !h || !pred_cb || !succ_cb || !seq || !probs) return false;
    if (!nc_dflash2_draft_walk_geometry_ok(slots, rank, top_k, vocab,
                                           softcap, inv_t)) {
        return false;
    }
    const dim3 grid(1u, 1u, 1u);
    const dim3 block_dim(32u, 32u, 1u);
    k_nc_dflash2_draft_walk<<<grid, block_dim, 0, stream>>>(
        uv, ui, h, pred_cb, succ_cb, seq, probs,
        static_cast<uint32_t>(slots), static_cast<uint32_t>(rank),
        static_cast<uint32_t>(top_k), static_cast<uint32_t>(vocab),
        softcap, inv_t);
    return true;
}

}  // namespace strata::nemochonk
