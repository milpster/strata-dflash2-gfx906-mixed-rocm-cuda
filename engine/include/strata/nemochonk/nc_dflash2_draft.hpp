// engine/include/strata/nemochonk/nc_dflash2_draft.hpp
//
// Host-only (CUDA-free) exact-semantics primitives for the NemoChonk-Nano-95B
// DFlash2 draft block. They mirror the pinned TensorFold SPIR-V kernels
// (tensorfold_pin/engines/vulkan_tf/src/nemochonk_kernels_dflash2.zig and
// nemochonk_kernels_common.zig):
//   - dynamic causal block conv: buildDf2Conv
//   - BF16 RMSNorm: buildDf2Norm16
//   - staged BF16 embedding row copy + RMSNorm: buildDf2EmbedNorm
//   - fused dynamic conv + BF16 residual add + RMSNorm: buildDf2ConvAddNorm
//   - unclamped BF16 SwiGLU: buildDf2Silu
//   - per-head RMSNorm + optional NeoX half-split RoPE + ring K/V prep: buildDf2Prep
//   - bidirectional sliding/global block GQA attention: buildDf2Attend
//   - multi-block partial merge: buildDf2AttendMerge
//   - exact per-chunk Top-32: buildDf2Topk32Part / buildDf2Topk32Join
//   - bilinear candidate-selector linear walk: buildDf2Walk
//
// Buffers are row-major. BF16 storage is uint16_t bit pattern (the convention of
// nc_safetensors.hpp and the rest of the engine). width must be a positive
// multiple of 4 because the pinned kernels process 4 channels per workitem.
// conv groups must divide width. RMSNorm paths (norm16, embed_norm,
// conv_add_norm) require width <= 4096, matching the pinned 256-thread x
// 4-chunk loop. Prep uses the pinned fixed head_dim = 128 and its own
// stride/offset/ring geometry.
//
// Caller-guaranteed buffer preconditions: buffers must be non-null and
// non-overlapping (no aliasing between inputs and outputs), except that
// conv_add_norm intentionally reads and writes resid in place; resid must not
// alias any other buffer. embed_norm additionally rejects overlapping input or
// output ranges on the host and in the device launcher before any write or
// launch. Buffers are sized per primitive: conv x/y rows*width,
// base 2*taps*width, dyn rows*2*taps*groups; swiglu gu rows*2*width, out
// rows*width; norm16 x/out rows*width, weight width; embed_norm emb_rows/out
// rows*width, resid rows*width floats, weight width; conv_add_norm resid
// rows*width floats, x/out rows*width, base 2*taps*width, dyn
// rows*2*taps*groups, weight width; prep x rows*stride, qw/kw 128 each, q_out
// rows*heads*128 when heads > 0, k_ring/v_ring ring*kv_heads*128 each; attend
// q/direct_out rows*heads*128, k_ring/v_ring ring*kv_heads*128, pm/pl
// heads*rows*blocks and po heads*rows*blocks*128 when blocks > 1; merge pm/pl
// heads*rows*blocks, po heads*rows*blocks*128, and o rows*heads*128. pm/pl/po
// may be null only when blocks == 1 for attend; q/k_ring/v_ring/direct_out are
// always required. The pinned caller
// invokes merge only when blocks > 1.
// uint16_t buffers need only 2-byte alignment on the host; the device launchers
// additionally require 8-byte alignment for the 4-channel BF16 blocks used by
// conv, norm16, embed_norm, conv_add_norm, SwiGLU, attend and attend_merge (see
// the device header) because the kernels access each 4-channel group as one
// 8-byte load/store, not because the compiler is assumed to vectorize.
// embed_norm resid is float* and requires 4-byte alignment (scalar float
// accesses). Prep uses scalar BF16 accesses and needs only 2-byte alignment.
// Device attend and attend_merge require 16-byte alignment for each 4-F32 lane
// block in po (pm/pl are scalar F32).
// The host reference accepts any positive rows. Device conv and SwiGLU
// launchers are limited to rows in [1, 65535] by gridDim.y and must be chunked
// above that; device norm16, embed_norm and conv_add_norm launchers use
// gridDim.x and accept any positive int rows; device prep uses gridDim.y for
// rows and is
// likewise limited to rows in [1, 65535]. Device attend uses grid
// (heads, rows, blocks), so device rows and blocks must be in [1, 65535] and
// heads in [1, 2147483647]; device attend_merge uses grid (heads, rows, 1), so
// device rows must be in [1, 65535] and heads in [1, 2147483647]. The host
// reference accepts any positive rows/heads/blocks that pass the overflow
// checks below.
//
// Pinned arithmetic contract:
//   - BF16 round (emitRoundBf16): bits + 0x7FFF + ((bits >> 16) & 1), masked to
//     0xFFFF0000. The pinned helper has no special NaN path; finite overflow
//     becomes infinity. The host and device reference use the same explicit RTNE
//     bit rule for F32 -> BF16 packing as an implementation choice; the pinned
//     f32ToBf16 conversion lives in the missing spv.zig and is unverified.
//   - conv: for row r, tap loop runs tp = 0..taps-1 while tp <= r % block.
//     base layout is [2, taps, width]; dyn layout is
//     [rows, 2, taps, groups] with element
//     r*(2*taps*groups) + side*(taps*groups) + tp*groups + g.
//     Each 4-channel chunk uses g = ch / (width / groups) where ch is the first
//     channel of the chunk, shared by all 4 channels (the kernel's udiv32 on
//     ch4*4). For each tap:
//       y0 = bf16_round(y + bf16_round(base * x))
//       y  = bf16_round(fma(dyn, x, y0))
//     and y is stored as BF16. This stepwise rounding is required; it is not
//     unrounded F32 accumulation across taps.
//   - norm16: ss is accumulated in F32 with FMA using the pinned 256-thread
//     (4 chunks per thread, d4 = t + c*256) layout and the wave32 XOR butterfly
//     reduction order (shifts 16,8,4,2,1), then 8 subgroup sums added in order
//     0..7; inv = 1 / sqrt(tot / width + eps); out = bf16(bf16(x * inv) * weight).
//     The intermediate bf16(x * inv) rounding is required (the pinned norm has
//     BF16 intermediate rounding).
//   - embed_norm: grid (rows, 1, 1), block 256, width positive multiple of 4
//     and <= 4096. emb_rows holds pre-staged BF16 rows [rows, width], one per
//     block position, gathered from the target embedding table by the existing
//     staging path (dflash2_gather_embedding_row); for in-range token ids this is
//     the pinned E[ids[row]] row. The existing gather clamps out-of-range token
//     ids to row 0 and dequantizes non-BF16 rows to F32 then RN BF16, while the
//     pinned kernel reads BF16 directly with no id bounds check; BF16 target rows
//     are copied verbatim and do not lose precision relative to the pinned BF16
//     table. Thread t owns chunks d4 = t + c*256 for c=0..3. For each valid
//     chunk it loads four BF16 embedding values, writes their exact widened F32
//     values to resid (raw copy, no additional rounding), caches them, and
//     accumulates ss with FMA in c then j order. The same wave32 subgroup
//     reduction order and inv formula as norm16 apply; output is
//     bf16(bf16(ev * inv) * weight), with the intermediate BF16 rounding
//     required.
//   - conv_add_norm: conv is evaluated with the given side in the same
//     256-thread / 4-chunk order; in the pinned block side=1 is used at both
//     finish stages (attention and MLP) while side=0 is the pre-MLP conv. Then
//     r' = bf16_round(resid + conv) is written back to resid as an F32 holding a
//     BF16-rounded value (matching the kernel's in-place residual store), and
//     the same reduction + norm16 is applied to r'.
//   - swiglu: input packs [gate | up] per row (stride 2*width); output is
//     bf16(bf16(g * sigmoid(g)) * u), where sigmoid(g) =
//     1 / (1 + exp(-g)) (emitSilu = x * emitSigmoid(x)), unclamped.
//   - attend: grid (heads, rows, blocks), block 32. Each block is one logical
//     wave32 for one Q head; lane l owns contiguous channels 4*l + j for
//     j=0..3. g_per_kv = heads / kv_heads; kv = head / g_per_kv (integer
//     division); kslot = (ki % ring) * kv_heads + kv computed in size_t. For
//     row and block z:
//     p1 = pos0 + row + 1; win_lo = (p1 > window) ? p1 - window : 0; lo =
//     max(win_lo, floor); blk_start = (first + z) * chunk; from =
//     max(lo, blk_start); to = min(hi, blk_start + chunk). Keys are exactly
//     ki from..to-1 in ascending order. If from >= to: blocks == 1 writes zero
//     direct_out[row,head,128]; blocks > 1 has lane 0 write PM = -inf and
//     PL = 0 at slot = (head*rows + row)*blocks + z and leaves PO untouched.
//     Otherwise qv[j] = bf16(q) * scale; dot dp = fma chain j=0..3 starting at
//     0; sc = logical wave32 XOR butterfly sum over dp with masks 16,8,4,2,1 in
//     that order (fadd per step). Online softmax: old_t=top;
//     peak=max(old_t,sc); rs=(old_t==-inf)?0:exp(old_t-peak); w=exp(sc-peak);
//     mass=fma(mass,rs,w); top=peak; acc[j]=fma(acc[j],rs,w*v[j]). Single
//     block: inv=mass>0?1/mass:0; out=acc*inv packed BF16 to direct_out.
//     Multi-block: lane 0 stores PM=top, PL=mass; every lane stores its four
//     F32 acc values to PO[slot*128 + lane*4 + j]. Q/K/V/O use [rows, heads,
//     128] and K/V rings use [ring, kv_heads, 128]. Slot and buffer offsets use
//     checked size_t arithmetic.
//   - attend_merge: grid (heads, rows, 1), block 32; validation requires
//     rows > 0, heads > 0, blocks > 1 because pinned callers invoke merge only
//     for blocks > 1 (blocks == 1 uses direct_out). base =
//     (head*rows + row)*blocks. First pass top =
//     sequential fmax over PM[base..base+blocks) seeded -inf. Second ascending
//     pass skips PM == -inf; otherwise w=exp(PM - top), mass=fma(PL,w,mass),
//     acc[j]=fma(PO[slot*128 + lane*4 + j], w, acc[j]). Final
//     inv=mass>0?1/mass:0; out=acc*inv packed BF16 to O[row,head,128]. Merge
//     has no cross-lane reduction and is warp-width independent.
//   - topk32_part: grid (chunks, rows, 1), block 256 (8 logical wave32 groups).
//     logits is row-major BF16 [rows, head_vocab]; chunk=2048; chunks must equal
//     (head_vocab+2047)/2048; top_k in [1, 2048]. Threads own 8 contiguous
//     tokens at idx0=chunk*2048+t*8. Pinned loads one 8-BF16 vector when
//     idx0+8 <= head_vocab and bounds-checked scalar loads otherwise; the host
//     reference and native device use eight scalar loads with the same
//     fast-path bound check.
//     The initial local best uses strict val > cur (first occurrence; ids
//     ascend within a thread), so -inf and NaN do not select initially. Each of
//     top_k iterations computes a per-subgroup wave32 value max sm_v and the
//     minimum raw token id sm_i among lanes whose local value equals sm_v.
//     Subgroup 0 then computes the pinned combined global bv in one wave32 max
//     over lanes 0..7 holding sm_v (lanes 8..31 are -inf) and bi as the minimum
//     sm_i among lanes whose sm_v equals bv. bv is written as F32 to pvals at
//     (row*chunks+chunk)*top_k+k; pids receives
//     has_lut && bi < head_vocab ? lut[bi] : bi. Every thread whose local best
//     raw id equals bi removes that raw id and recomputes its local best with
//     value-descending, raw-id-ascending tie-break. pvals/pids layout is
//     [rows, chunks, top_k]. Post-removal recomputation can select -inf tokens
//     with finite ids because equal values then tie-break by id ascending; NaN
//     never compares equal and is never selected. When no raw token remains, bv
//     is -inf and bi is 0xFFFFFFFF, and pids stays 0xFFFFFFFF even with has_lut
//     because 0xFFFFFFFF is not < head_vocab.
//   - topk32_join: grid (rows, 1, 1), block 256. Each thread owns up to 16 items
//     at idx=t+256*j over total=chunks*top_k (capacity 4096, so chunks*top_k
//     must be <= 4096). Local selection and post-removal recomputation use
//     value-descending, id-ascending tie-break where id is the stored pid
//     (already LUT-mapped when has_lut was true). Each of top_k iterations
//     computes per-subgroup wave32 max sm_v/min-id sm_i and then the pinned
//     combined global bv as one wave32 max over the 8 subgroup maxima (lanes
//     0..7, other lanes -inf), with bi the minimum sm_i among subgroups whose
//     value equals bv. It writes vals_out/ids_out at row*top_k+k and every
//     thread whose local best id equals bi removes every item with that id
//     before recomputing locally, which is the pinned removal scope. Initial
//     selection treats -inf with a finite id as selectable and never selects
//     NaN; when exhausted, bv is -inf and bi is 0xFFFFFFFF. Output values are
//     F32.
//   - walk: grid (1,1,1), block (32,32,1)=1024 threads (32 logical wave32
//     groups). Validation requires slots > 0, rank == 256, 0 < top_k <= 32,
//     vocab > 0, finite softcap >= 0, and finite inv_t > 0. There is no pinned
//     subnormal restriction on softcap or inv_t. seq[0] is the input pending
//     token; seq[e+1]
//     and probs[e] are output. Buffers are UV=F32 [slots,top_k], UI=u32
//     [slots,top_k], H=BF16 [slots,rank], A=pred_cb BF16 [vocab,rank],
//     B=succ_cb BF16 [vocab,rank], seq u32 [slots+1], probs F32 [slots], all
//     row-major. For each slot e with prev=seq[e]: if prev<vocab,
//     ah[tid]=bf16_round(A[prev][tid]*H[e][tid]) for tid<rank. Candidate
//     cand=UI[e][sg] is valid iff prev<vocab and cand<vocab. For a valid
//     candidate each lane l=0..31 accumulates fma(ah[l*8+j], B[cand][l*8+j],
//     acc) in j=0..7 order from 0, then reduces with logical wave32 XOR
//     butterfly masks 16,8,4,2,1 using fadd. Lane 0 of each sg computes the
//     nested sv0=bf16_round(UV[e][sg]+bf16_round(pair)); both BF16 rounds are
//     required and differ from rounding UV+pair once. If softcap>0,
//     score=softcap*tanh(sv0/softcap) in F32 with no additional BF16 rounding;
//     invalid candidates score -inf. Subgroup 0 combines all top_k scores in one
//     wave32 max to get best (lanes >= top_k are -inf) and breaks ties by
//     minimum candidate index (lane); probabilities are
//     p_num=exp((score-best)*inv_t) for in-range finite scores else 0, reduced
//     with the same wave32 sum. A winner exists iff best_c < top_k and
//     best > -inf; then next_tok=UI[e][best_c], seq[e+1]=next_tok, and
//     probs[e]=1/p_den when p_den>0 else 0; otherwise next_tok=0xFFFFFFFF,
//     seq[e+1]=0xFFFFFFFF and probs[e]=0. Any prev >= vocab makes the slot
//     invalid and propagates 0xFFFFFFFF and zero probability for all later
//     slots.
//   - prep: fixed head_dim = 128, grid (heads + kv_heads, rows, 1), block 32.
//     Each 32-thread workgroup is one wave32. unit < heads is Q head = unit;
//     otherwise KV head = unit - heads, which writes K and raw-copies V. pos =
//     pos0 + row (u32), slot = pos % ring. Source row offsets are q_off +
//     head*128, k_off + head*128, v_off + head*128. Q layout is [rows, heads,
//     128]; K/V ring layout is [ring, kv_heads, 128]. RMSNorm: lane l owns d =
//     l + j*32 for j=0..3, accumulates ss = fma(x, x, ss) in j order, reduces
//     with XOR masks 16,8,4,2,1, and computes inv = 1/sqrt(tot*(1/128)+eps).
//     nrm[d] = bf16_round(weight[d] * bf16_round(x[d] * inv)). For use_rope,
//     i = d & 63, angle = pos / pow(theta, float(i*2) * (1/128)), cs/sn are
//     BF16-rounded cos/sin, partner is -nrm[d+64] for d < 64 else nrm[d-64], and
//     rot = bf16_round(nrm[d]*cs) + bf16_round(partner*sn) is stored with final
//     RTNE BF16 conversion. use_rope=false stores nrm[d] directly. V is a raw
//     16-bit copy with no norm, RoPE, or rounding. Layer 4 of the pinned config
//     is the no-RoPE layer; the caller passes use_rope per layer.
//
// Host determinism and parity limits:
//   - Host uses IEEE F32 operations, std::fma, std::fmax, std::sqrt,
//     std::exp(float), std::tanh(float), std::pow(float,float), std::cos(float)
//     and std::sin(float). Callers must not enable fast-math or FP reassociation
//     when exact host semantics are required.
//   - Pinned attention final packing uses emitPackBf16x4 / builder f32ToBf16,
//     whose exact SPIR-V conversion semantics are in the missing spv.zig, while
//     intermediate emitRoundBf16 has the explicit bit rule (bits + 0x7FFF +
//     ((bits >> 16) & 1)) & 0xFFFF0000. The host and native device reference
//     use that explicit RTNE bit helper for both intermediate and final packing;
//     if f32ToBf16 differs for NaN, overflow or denormals, final packed attention
//     or norm/embed_norm output can differ from TensorFold. No exact GPU-bit
//     parity is claimed.
//   - Pinned OpExp, OpFDiv, OpFMax and OpTanh (also in missing spv.zig) can
//     differ from host libm and fmax NaN/signed-zero behavior; prep pow/cos/sin
//     are target-libm dependent. Device fast-math/FTZ flags can change expf,
//     tanhf and flush denormals; FTZ can also change results for normal inputs
//     whenever intermediate values are subnormal, so exp, tanh, softcap and
//     BF16 outcomes may differ from the host oracle. Walk accepts subnormal
//     softcap/inv_t with no pinned subnormal restriction; host acceptance does
//     not imply device bit parity. No exact GPU-bit parity is claimed for the
//     selector primitives; the host reference is the validation oracle once a
//     GPU run is permitted.
//   - These stateless primitives do not bind weights, allocate buffers, launch
//     kernels, or implement the tree walk (buildDf2TreeWalk), output head, or the
//     draft loop. The embed+norm host reference and device kernel/launcher are
//     implemented here; no engine runtime code calls them. The selector host
//     functions cover the linear buildDf2Walk path only; no engine runtime code
//     calls them. The host test is registered in engine/CMakeLists.txt and
//     engine/src/nemochonk/pack/CMakeLists.txt. Embed+norm and selector device
//     kernels and launchers are implemented in nc_dflash2_draft_device.cu but
//     remain unwired from engine runtime; the
//     tree walk (buildDf2TreeWalk) is not implemented or claimed. The draft
//     device source is not wired into nc_engine.cu or CMake in this slice.
//     Prep writes
//     caller-owned ring buffers; callers own per-layer ring storage and logical
//     position tracking. Attention reads caller-owned rings and either writes
//     direct_out (blocks == 1) or PM/PL/PO for merge (blocks > 1); callers own
//     the ring live-key invariant and invoke merge only when blocks > 1.
//   - Prompt absorption (pinned nemochonk_forward.zig:219-235 and
//     nemochonk_dflash2.zig absorbChunk): during chunked prefill, after
//     prefillChunkTaps for each chunk (start = cursor, take = chunk rows),
//     absorption runs only when use_df2 and
//     cursor + take > prompt_len -| (maxSpan() + block), with saturating
//     subtraction. The condition is on the chunk end, so a chunk straddling
//     that suffix boundary is absorbed in full. If cursor > df.end, then
//     df.from = max(df.from, cursor); absorbChunk projects the chunk taps in
//     ABSORB_MAX = 256-row batches at positions chunk_pos and sets
//     df.end = chunk_pos + take. Earlier prompt chunks outside the kept suffix
//     window are not absorbed.
//   - Pinned call geometry enforced by attend validation: rows > 0, heads > 0,
//     kv_heads > 0 and heads % kv_heads == 0; blocks > 0; chunk > 0; ring > 0;
//     finite scale; window > 0; floor <= pos0; hi == pos0 + rows;
//     global_lo = max((pos0+1)-|window, floor); first == global_lo / chunk;
//     blocks == (hi-1)/chunk - first + 1; ring >= hi - global_lo; positions and
//     block boundaries (including every blk_start + chunk) do not overflow u32;
//     size_t buffer products do not overflow. Zero window is unsupported and
//     fails closed. The pinned caller uses chunk=128, scale=1/sqrt(128),
//     window=layer span, ring=alignForward(span+block,128), floor=self.from and
//     merges only when blocks > 1.
//   - Selector caller preconditions: lut must be non-null when has_lut is true
//     and is ignored (may be null or arbitrary) when has_lut is false; when
//     used, lut has head_vocab entries mapping raw draft ids into [0, vocab).
//     Codebook rows for pred_cb/succ_cb are [vocab, rank]. Host buffers need
//     only natural alignment. topk32_part requires chunks ==
//     (head_vocab+2047)/2048 and top_k <= 2048; topk32_join requires
//     chunks*top_k <= 4096. walk accepts any finite softcap >= 0 and finite
//     inv_t > 0, including subnormals, matching the pinned kernel's absence of
//     a subnormal restriction; host and device results are not guaranteed
//     bit-equal under target fast-math/FTZ flags. All size_t products are
//     overflow-checked before any output write, and invalid input returns false
//     without modifying outputs.
//   - Selector device barrier rule: shared-memory logical wave32 reductions
//     must never call __syncthreads() only from subgroup 0; all block threads
//     reach every block-wide barrier uniformly, keeping gfx906 wave64 and
//     CUDA/HIP warps on the same fixed logical 32-lane order.
//   - Other deferred constraints for later integration lanes: Q8_0 head M <= 6
//     needs activation scratch; selector first five picks are independent of
//     later picks (tree walk). Full draft inference is not enabled or claimed
//     here.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::nemochonk {

inline uint32_t nc_dflash2_draft_f32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

inline float nc_dflash2_draft_f32_from_bits(uint32_t u) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof v);
    return v;
}

inline float nc_dflash2_draft_bf16_to_f32(uint16_t h) noexcept {
    return nc_dflash2_draft_f32_from_bits(static_cast<uint32_t>(h) << 16);
}

inline float nc_dflash2_draft_bf16_round(float v) noexcept {
    const uint32_t u = nc_dflash2_draft_f32_bits(v);
    const uint32_t rounded = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return nc_dflash2_draft_f32_from_bits(rounded);
}

inline uint16_t nc_dflash2_draft_f32_to_bf16(float v) noexcept {
    return static_cast<uint16_t>(nc_dflash2_draft_f32_bits(nc_dflash2_draft_bf16_round(v)) >> 16);
}

namespace dflash2_draft_detail {

inline bool conv_geometry_ok(int rows, int width, int block, int groups, int side, int taps) noexcept {
    if (rows <= 0 || width <= 0 || (width % 4) != 0) return false;
    if (block <= 0 || groups <= 0 || (width % groups) != 0) return false;
    if (taps < 0 || (side != 0 && side != 1)) return false;
    return true;
}

inline bool norm_geometry_ok(int rows, int width, float eps) noexcept {
    if (rows <= 0 || width <= 0 || (width % 4) != 0 || width > 4096) return false;
    return std::isfinite(eps);
}

inline bool prep_geometry_ok(int rows, int heads, int kv_heads, uint32_t pos0,
                             int stride, int q_off, int k_off, int v_off, int ring,
                             bool use_rope, float eps, float theta) noexcept {
    if (rows <= 0 || heads < 0 || kv_heads <= 0) return false;
    if (ring <= 0 || rows > ring) return false;
    if (stride <= 0 || q_off < 0 || k_off < 0 || v_off < 0) return false;
    if (!std::isfinite(eps)) return false;
    if (use_rope && (!std::isfinite(theta) || theta <= 0.0f)) return false;
    const int64_t units = static_cast<int64_t>(heads) + static_cast<int64_t>(kv_heads);
    if (units <= 0 || units > 2147483647LL) return false;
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

inline bool size_mul_ok(size_t a, size_t b) noexcept {
    if (a == 0 || b == 0) return true;
    return a <= std::numeric_limits<size_t>::max() / b;
}

inline bool embed_norm_geometry_ok(int rows, int width, float eps) noexcept {
    if (rows <= 0 || width <= 0 || (width % 4) != 0 || width > 4096) return false;
    if (!std::isfinite(eps)) return false;
    const size_t rows_z = static_cast<size_t>(rows);
    const size_t width_z = static_cast<size_t>(width);
    if (!size_mul_ok(rows_z, width_z)) return false;
    if (!size_mul_ok(rows_z * width_z, 4u)) return false;
    return true;
}

inline bool ranges_overlap(const void* a, size_t abytes, const void* b,
                           size_t bbytes) noexcept {
    if (!a || !b || abytes == 0 || bbytes == 0) return false;
    const uintptr_t ap = reinterpret_cast<uintptr_t>(a);
    const uintptr_t bp = reinterpret_cast<uintptr_t>(b);
    return ap >= bp ? (ap - bp) < bbytes : (bp - ap) < abytes;
}

inline size_t attend_kv_slot(uint32_t ki, uint32_t ring, int kv_heads, int kv) noexcept {
    return static_cast<size_t>(ki % ring) * static_cast<size_t>(kv_heads) +
           static_cast<size_t>(kv);
}

inline void wave32_max_reduce(const float in[32], float out[32]) noexcept {
    float s[32];
    for (int i = 0; i < 32; ++i) s[i] = in[i];
    for (int shift = 16; shift >= 1; shift >>= 1) {
        float next[32];
        for (int i = 0; i < 32; ++i) next[i] = std::fmax(s[i], s[i ^ shift]);
        for (int i = 0; i < 32; ++i) s[i] = next[i];
    }
    for (int i = 0; i < 32; ++i) out[i] = s[i];
}

inline void wave32_sum_reduce(const float in[32], float out[32]) noexcept {
    float s[32];
    for (int i = 0; i < 32; ++i) s[i] = in[i];
    for (int shift = 16; shift >= 1; shift >>= 1) {
        float next[32];
        for (int i = 0; i < 32; ++i) next[i] = s[i] + s[i ^ shift];
        for (int i = 0; i < 32; ++i) s[i] = next[i];
    }
    for (int i = 0; i < 32; ++i) out[i] = s[i];
}

inline bool topk32_part_geometry_ok(int rows, int head_vocab, int top_k,
                                    int chunks) noexcept {
    if (rows <= 0 || head_vocab <= 0 || top_k <= 0 || top_k > 2048) return false;
    if (chunks <= 0) return false;
    const int64_t expected = (static_cast<int64_t>(head_vocab) + 2047) / 2048;
    if (expected != static_cast<int64_t>(chunks)) return false;
    const size_t rows_z = static_cast<size_t>(rows);
    const size_t head_vocab_z = static_cast<size_t>(head_vocab);
    const size_t chunks_z = static_cast<size_t>(chunks);
    const size_t top_z = static_cast<size_t>(top_k);
    if (!size_mul_ok(rows_z, head_vocab_z)) return false;
    if (!size_mul_ok(rows_z, chunks_z)) return false;
    if (!size_mul_ok(rows_z * chunks_z, top_z)) return false;
    return true;
}

inline bool topk32_join_geometry_ok(int rows, int top_k, int chunks) noexcept {
    if (rows <= 0 || top_k <= 0 || chunks <= 0) return false;
    const int64_t total = static_cast<int64_t>(chunks) * static_cast<int64_t>(top_k);
    if (total <= 0 || total > 4096) return false;
    const size_t rows_z = static_cast<size_t>(rows);
    const size_t total_z = static_cast<size_t>(total);
    const size_t top_z = static_cast<size_t>(top_k);
    if (!size_mul_ok(rows_z, total_z)) return false;
    if (!size_mul_ok(rows_z, top_z)) return false;
    return true;
}

inline bool walk_geometry_ok(int slots, int rank, int top_k, int vocab,
                             float softcap, float inv_t) noexcept {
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
    if (!size_mul_ok(slots_z, top_z)) return false;
    if (!size_mul_ok(slots_z, rank_z)) return false;
    if (!size_mul_ok(vocab_z, rank_z)) return false;
    return true;
}

inline bool attend_geometry_ok(int rows, uint32_t pos0, int heads, int kv_heads,
                               int blocks, int chunk, int first, float scale,
                               uint32_t hi, uint32_t window, int ring,
                               uint32_t floor) noexcept {
    if (rows <= 0 || heads <= 0 || kv_heads <= 0 || (heads % kv_heads) != 0) return false;
    if (blocks <= 0 || chunk <= 0 || first < 0 || ring <= 0) return false;
    if (!std::isfinite(scale)) return false;
    if (window == 0u || floor > pos0) return false;
    const uint64_t pos0_64 = static_cast<uint64_t>(pos0);
    const uint64_t hi64 = pos0_64 + static_cast<uint64_t>(rows);
    if (hi64 > 0xFFFFFFFFull) return false;
    if (static_cast<uint64_t>(hi) != hi64) return false;
    const uint64_t p1 = pos0_64 + 1u;
    const uint64_t win_lo = p1 > static_cast<uint64_t>(window)
        ? p1 - static_cast<uint64_t>(window)
        : 0u;
    const uint64_t global_lo = win_lo > static_cast<uint64_t>(floor)
        ? win_lo
        : static_cast<uint64_t>(floor);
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
    if (!size_mul_ok(rows_z, heads_z)) return false;
    const size_t rows_heads = rows_z * heads_z;
    if (!size_mul_ok(rows_heads, 128u)) return false;
    if (!size_mul_ok(ring_z, kv_heads_z)) return false;
    if (!size_mul_ok(ring_z * kv_heads_z, 128u)) return false;
    if (!size_mul_ok(rows_heads, blocks_z)) return false;
    const size_t slots = rows_heads * blocks_z;
    if (!size_mul_ok(slots, 128u)) return false;
    return true;
}

inline bool attend_merge_geometry_ok(int rows, int heads, int blocks) noexcept {
    if (rows <= 0 || heads <= 0 || blocks <= 1) return false;
    const size_t rows_z = static_cast<size_t>(rows);
    const size_t heads_z = static_cast<size_t>(heads);
    const size_t blocks_z = static_cast<size_t>(blocks);
    if (!size_mul_ok(rows_z, heads_z)) return false;
    const size_t rows_heads = rows_z * heads_z;
    if (!size_mul_ok(rows_heads, 128u)) return false;
    if (!size_mul_ok(rows_heads, blocks_z)) return false;
    const size_t slots = rows_heads * blocks_z;
    if (!size_mul_ok(slots, 128u)) return false;
    return true;
}

inline void conv_chunk_bf16(float out4[4], const uint16_t* x, const uint16_t* dyn,
                            const uint16_t* base, int r, int ch, int width, int block,
                            int groups, int side, int taps) noexcept {
    const int r_mod = r % block;
    const int g = ch / (width / groups);
    float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int tp = 0; tp < taps && r_mod >= tp; ++tp) {
        const size_t width_z = static_cast<size_t>(width);
        const size_t taps_z = static_cast<size_t>(taps);
        const size_t groups_z = static_cast<size_t>(groups);
        const size_t x_off = static_cast<size_t>(r - tp) * width_z + static_cast<size_t>(ch);
        const size_t b_off = (static_cast<size_t>(side) * taps_z + static_cast<size_t>(tp)) *
                                 width_z + static_cast<size_t>(ch);
        const size_t d_idx = static_cast<size_t>(r) * static_cast<size_t>(2) * taps_z * groups_z +
                             static_cast<size_t>(side) * taps_z * groups_z +
                             static_cast<size_t>(tp) * groups_z + static_cast<size_t>(g);
        const float dv = nc_dflash2_draft_bf16_to_f32(dyn[d_idx]);
        for (int j = 0; j < 4; ++j) {
            const float xv = nc_dflash2_draft_bf16_to_f32(x[x_off + static_cast<size_t>(j)]);
            const float bv = nc_dflash2_draft_bf16_to_f32(base[b_off + static_cast<size_t>(j)]);
            const float y0 = nc_dflash2_draft_bf16_round(
                y[j] + nc_dflash2_draft_bf16_round(bv * xv));
            y[j] = nc_dflash2_draft_bf16_round(std::fma(dv, xv, y0));
        }
    }
    for (int j = 0; j < 4; ++j) out4[j] = y[j];
}

inline float reduce_norm_inv(const float lane_sum[8][32], int width, float eps) noexcept {
    float part[8];
    for (int sg = 0; sg < 8; ++sg) {
        float s[32];
        for (int lane = 0; lane < 32; ++lane) s[lane] = lane_sum[sg][lane];
        for (int shift = 16; shift >= 1; shift >>= 1) {
            float next[32];
            for (int lane = 0; lane < 32; ++lane) {
                next[lane] = s[lane] + s[lane ^ shift];
            }
            for (int lane = 0; lane < 32; ++lane) s[lane] = next[lane];
        }
        part[sg] = s[0];
    }
    float tot = part[0];
    for (int i = 1; i < 8; ++i) tot = tot + part[i];
    return 1.0f / std::sqrt((tot / static_cast<float>(width)) + eps);
}

}  // namespace dflash2_draft_detail

inline bool nc_dflash2_draft_conv(const uint16_t* x, const uint16_t* dyn,
                                  const uint16_t* base, uint16_t* y, int rows, int width,
                                  int block, int groups, int side, int taps) noexcept {
    if (!x || !dyn || !base || !y) return false;
    if (!dflash2_draft_detail::conv_geometry_ok(rows, width, block, groups, side, taps)) {
        return false;
    }
    for (int r = 0; r < rows; ++r) {
        for (int ch = 0; ch < width; ch += 4) {
            float out4[4];
            dflash2_draft_detail::conv_chunk_bf16(out4, x, dyn, base, r, ch, width, block,
                                                  groups, side, taps);
            const size_t off = static_cast<size_t>(r) * static_cast<size_t>(width) +
                               static_cast<size_t>(ch);
            for (int j = 0; j < 4; ++j) {
                y[off + static_cast<size_t>(j)] =
                    nc_dflash2_draft_f32_to_bf16(out4[j]);
            }
        }
    }
    return true;
}

inline bool nc_dflash2_draft_norm16(const uint16_t* x, const uint16_t* weight,
                                    uint16_t* out, int rows, int width, float eps) noexcept {
    if (!x || !weight || !out) return false;
    if (!dflash2_draft_detail::norm_geometry_ok(rows, width, eps)) return false;
    const int w4 = width / 4;
    for (int r = 0; r < rows; ++r) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(width);
        float lane_sum[8][32] = {};
        for (int t = 0; t < 256; ++t) {
            const int sg = t >> 5;
            const int lane_idx = t & 31;
            float ss = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const int d4 = t + c * 256;
                if (d4 < w4) {
                    const size_t chunk_off = row_off + static_cast<size_t>(d4) * 4;
                    for (int j = 0; j < 4; ++j) {
                        const float xv = nc_dflash2_draft_bf16_to_f32(
                            x[chunk_off + static_cast<size_t>(j)]);
                        ss = std::fma(xv, xv, ss);
                    }
                }
            }
            lane_sum[sg][lane_idx] = ss;
        }
        const float inv = dflash2_draft_detail::reduce_norm_inv(lane_sum, width, eps);
        for (int c = 0; c < width; ++c) {
            const size_t idx = row_off + static_cast<size_t>(c);
            const float xv = nc_dflash2_draft_bf16_to_f32(x[idx]);
            const float t = nc_dflash2_draft_bf16_round(xv * inv);
            const float wv = nc_dflash2_draft_bf16_to_f32(weight[c]);
            out[idx] = nc_dflash2_draft_f32_to_bf16(wv * t);
        }
    }
    return true;
}

inline bool nc_dflash2_draft_embed_norm(const uint16_t* emb_rows,
                                     const uint16_t* weight, float* resid,
                                     uint16_t* out, int rows, int width,
                                     float eps) noexcept {
    if (!emb_rows || !weight || !resid || !out) return false;
    if (!dflash2_draft_detail::embed_norm_geometry_ok(rows, width, eps)) return false;
    const size_t elems =
        static_cast<size_t>(rows) * static_cast<size_t>(width);
    const size_t bf16_bytes = elems * 2u;
    const size_t f32_bytes = elems * 4u;
    const size_t weight_bytes = static_cast<size_t>(width) * 2u;
    if (dflash2_draft_detail::ranges_overlap(emb_rows, bf16_bytes, weight, weight_bytes) ||
        dflash2_draft_detail::ranges_overlap(emb_rows, bf16_bytes, resid, f32_bytes) ||
        dflash2_draft_detail::ranges_overlap(emb_rows, bf16_bytes, out, bf16_bytes) ||
        dflash2_draft_detail::ranges_overlap(weight, weight_bytes, resid, f32_bytes) ||
        dflash2_draft_detail::ranges_overlap(weight, weight_bytes, out, bf16_bytes) ||
        dflash2_draft_detail::ranges_overlap(resid, f32_bytes, out, bf16_bytes)) {
        return false;
    }
    const int w4 = width / 4;
    for (int r = 0; r < rows; ++r) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(width);
        float lane_sum[8][32] = {};
        for (int t = 0; t < 256; ++t) {
            const int sg = t >> 5;
            const int lane_idx = t & 31;
            float ss = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const int d4 = t + c * 256;
                if (d4 < w4) {
                    const size_t chunk_off = row_off + static_cast<size_t>(d4) * 4;
                    for (int j = 0; j < 4; ++j) {
                        const size_t idx = chunk_off + static_cast<size_t>(j);
                        const float ev = nc_dflash2_draft_bf16_to_f32(emb_rows[idx]);
                        resid[idx] = ev;
                        ss = std::fma(ev, ev, ss);
                    }
                }
            }
            lane_sum[sg][lane_idx] = ss;
        }
        const float inv = dflash2_draft_detail::reduce_norm_inv(lane_sum, width, eps);
        for (int col = 0; col < width; ++col) {
            const size_t idx = row_off + static_cast<size_t>(col);
            const float ev = nc_dflash2_draft_bf16_to_f32(emb_rows[idx]);
            const float normed = nc_dflash2_draft_bf16_round(ev * inv);
            const float wv = nc_dflash2_draft_bf16_to_f32(weight[col]);
            out[idx] = nc_dflash2_draft_f32_to_bf16(wv * normed);
        }
    }
    return true;
}

inline bool nc_dflash2_draft_conv_add_norm(float* resid, const uint16_t* x,
                                           const uint16_t* dyn, const uint16_t* base,
                                           const uint16_t* weight, uint16_t* out, int rows,
                                           int width, int block, int groups, int side,
                                           int taps, float eps) noexcept {
    if (!resid || !x || !dyn || !base || !weight || !out) return false;
    if (!dflash2_draft_detail::conv_geometry_ok(rows, width, block, groups, side, taps)) {
        return false;
    }
    if (!dflash2_draft_detail::norm_geometry_ok(rows, width, eps)) return false;
    const int w4 = width / 4;
    for (int r = 0; r < rows; ++r) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(width);
        float lane_sum[8][32] = {};
        for (int t = 0; t < 256; ++t) {
            const int sg = t >> 5;
            const int lane_idx = t & 31;
            float ss = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const int d4 = t + c * 256;
                if (d4 < w4) {
                    const int ch = d4 * 4;
                    float y4[4];
                    dflash2_draft_detail::conv_chunk_bf16(y4, x, dyn, base, r, ch, width,
                                                          block, groups, side, taps);
                    const size_t chunk_off = row_off + static_cast<size_t>(ch);
                    for (int j = 0; j < 4; ++j) {
                        const size_t idx = chunk_off + static_cast<size_t>(j);
                        const float nv = nc_dflash2_draft_bf16_round(resid[idx] + y4[j]);
                        resid[idx] = nv;
                        ss = std::fma(nv, nv, ss);
                    }
                }
            }
            lane_sum[sg][lane_idx] = ss;
        }
        const float inv = dflash2_draft_detail::reduce_norm_inv(lane_sum, width, eps);
        for (int c = 0; c < width; ++c) {
            const size_t idx = row_off + static_cast<size_t>(c);
            const float nv = resid[idx];
            const float t = nc_dflash2_draft_bf16_round(nv * inv);
            const float wv = nc_dflash2_draft_bf16_to_f32(weight[c]);
            out[idx] = nc_dflash2_draft_f32_to_bf16(wv * t);
        }
    }
    return true;
}

inline bool nc_dflash2_draft_swiglu(const uint16_t* gu, uint16_t* out, int rows,
                                    int width) noexcept {
    if (!gu || !out || rows <= 0 || width <= 0 || (width % 4) != 0) return false;
    for (int r = 0; r < rows; ++r) {
        const size_t width_z = static_cast<size_t>(width);
        const size_t gu_off = static_cast<size_t>(r) * static_cast<size_t>(2) * width_z;
        const size_t out_off = static_cast<size_t>(r) * static_cast<size_t>(width);
        for (int c = 0; c < width; ++c) {
            const float gv = nc_dflash2_draft_bf16_to_f32(gu[gu_off + static_cast<size_t>(c)]);
            const float uv = nc_dflash2_draft_bf16_to_f32(
                gu[gu_off + static_cast<size_t>(width) + static_cast<size_t>(c)]);
            const float sig = 1.0f / (1.0f + std::exp(-gv));
            const float sr = nc_dflash2_draft_bf16_round(gv * sig);
            out[out_off + static_cast<size_t>(c)] =
                nc_dflash2_draft_f32_to_bf16(sr * uv);
        }
    }
    return true;
}

inline bool nc_dflash2_draft_prep(const uint16_t* x, const uint16_t* qw,
                                  const uint16_t* kw, uint16_t* q_out,
                                  uint16_t* k_ring, uint16_t* v_ring, int rows,
                                  int heads, int kv_heads, uint32_t pos0, int stride,
                                  int q_off, int k_off, int v_off, int ring,
                                  bool use_rope, float eps, float theta) noexcept {
    if (!x || !kw || !k_ring || !v_ring) return false;
    if (heads > 0 && (!qw || !q_out)) return false;
    if (!dflash2_draft_detail::prep_geometry_ok(rows, heads, kv_heads, pos0, stride,
                                                q_off, k_off, v_off, ring, use_rope,
                                                eps, theta)) {
        return false;
    }
    constexpr int head_dim = 128;
    for (int row = 0; row < rows; ++row) {
        const uint32_t pos = pos0 + static_cast<uint32_t>(row);
        const uint32_t slot = pos % static_cast<uint32_t>(ring);
        const float pos_f = static_cast<float>(pos);
        const size_t source_row = static_cast<size_t>(row) * static_cast<size_t>(stride);
        for (int unit = 0; unit < heads + kv_heads; ++unit) {
            const bool is_q = unit < heads;
            const int head = is_q ? unit : unit - heads;
            const int col = (is_q ? q_off : k_off) + head * head_dim;
            const uint16_t* weight = is_q ? qw : kw;
            const size_t source_base = source_row + static_cast<size_t>(col);
            float lane_ss[32] = {};
            for (int lane = 0; lane < 32; ++lane) {
                float ss = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int d = lane + j * 32;
                    const float xv = nc_dflash2_draft_bf16_to_f32(
                        x[source_base + static_cast<size_t>(d)]);
                    ss = std::fma(xv, xv, ss);
                }
                lane_ss[lane] = ss;
            }
            float s[32];
            for (int lane = 0; lane < 32; ++lane) s[lane] = lane_ss[lane];
            for (int shift = 16; shift >= 1; shift >>= 1) {
                float next[32];
                for (int lane = 0; lane < 32; ++lane) {
                    next[lane] = s[lane] + s[lane ^ shift];
                }
                for (int lane = 0; lane < 32; ++lane) s[lane] = next[lane];
            }
            const float inv = 1.0f / std::sqrt((s[0] * (1.0f / 128.0f)) + eps);
            float nrm[128] = {};
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = 0; j < 4; ++j) {
                    const int d = lane + j * 32;
                    const float xv = nc_dflash2_draft_bf16_to_f32(
                        x[source_base + static_cast<size_t>(d)]);
                    const float t = nc_dflash2_draft_bf16_round(xv * inv);
                    const float wv = nc_dflash2_draft_bf16_to_f32(
                        weight[d]);
                    nrm[d] = nc_dflash2_draft_bf16_round(wv * t);
                }
            }
            uint16_t* dst = is_q
                ? q_out + (static_cast<size_t>(row) * static_cast<size_t>(heads) +
                           static_cast<size_t>(head)) * static_cast<size_t>(head_dim)
                : k_ring + (static_cast<size_t>(slot) * static_cast<size_t>(kv_heads) +
                            static_cast<size_t>(head)) * static_cast<size_t>(head_dim);
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = 0; j < 4; ++j) {
                    const int d = lane + j * 32;
                    const float nd = nrm[d];
                    if (!use_rope) {
                        dst[d] = nc_dflash2_draft_f32_to_bf16(nd);
                        continue;
                    }
                    const int i_half = d & 63;
                    const float exp_arg = static_cast<float>(i_half << 1) * (1.0f / 128.0f);
                    const float angle = pos_f / std::pow(theta, exp_arg);
                    const float cs = nc_dflash2_draft_bf16_round(std::cos(angle));
                    const float sn = nc_dflash2_draft_bf16_round(std::sin(angle));
                    const float partner = d < 64 ? -nrm[d + 64] : nrm[d - 64];
                    const float rot = nc_dflash2_draft_bf16_round(nd * cs) +
                                      nc_dflash2_draft_bf16_round(partner * sn);
                    dst[d] = nc_dflash2_draft_f32_to_bf16(rot);
                }
            }
            if (!is_q) {
                const uint16_t* v_src = x + source_row + static_cast<size_t>(v_off) +
                                        static_cast<size_t>(head) * head_dim;
                uint16_t* v_dst = v_ring +
                    (static_cast<size_t>(slot) * static_cast<size_t>(kv_heads) +
                     static_cast<size_t>(head)) * static_cast<size_t>(head_dim);
                for (int d = 0; d < head_dim; ++d) v_dst[d] = v_src[d];
            }
        }
    }
    return true;
}

inline bool nc_dflash2_draft_attend(const uint16_t* q, const uint16_t* k_ring,
                                    const uint16_t* v_ring, float* pm, float* pl,
                                    float* po, uint16_t* direct_out, int rows,
                                    uint32_t pos0, int heads, int kv_heads, int blocks,
                                    int chunk, int first, float scale, uint32_t hi,
                                    uint32_t window, int ring, uint32_t floor) noexcept {
    if (!q || !k_ring || !v_ring || !direct_out) return false;
    if (!dflash2_draft_detail::attend_geometry_ok(rows, pos0, heads, kv_heads, blocks,
                                                  chunk, first, scale, hi, window, ring,
                                                  floor)) {
        return false;
    }
    if (blocks > 1 && (!pm || !pl || !po)) return false;
    constexpr int head_dim = 128;
    const int g_per_kv = heads / kv_heads;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int row = 0; row < rows; ++row) {
        const uint32_t p_row = pos0 + static_cast<uint32_t>(row);
        const uint32_t p1 = p_row + 1u;
        const uint32_t win_lo = p1 > window ? p1 - window : 0u;
        const uint32_t lo = win_lo > floor ? win_lo : floor;
        const size_t row_heads =
            static_cast<size_t>(row) * static_cast<size_t>(heads);
        for (int head = 0; head < heads; ++head) {
            const int kv = head / g_per_kv;
            const size_t q_off =
                (row_heads + static_cast<size_t>(head)) * static_cast<size_t>(head_dim);
            const size_t head_row =
                static_cast<size_t>(head) * static_cast<size_t>(rows) +
                static_cast<size_t>(row);
            for (int z = 0; z < blocks; ++z) {
                const uint64_t blk_start64 =
                    (static_cast<uint64_t>(first) + static_cast<uint64_t>(z)) *
                    static_cast<uint64_t>(chunk);
                const uint32_t blk_start = static_cast<uint32_t>(blk_start64);
                const uint32_t from = lo > blk_start ? lo : blk_start;
                const uint32_t blk_end =
                    static_cast<uint32_t>(blk_start64 + static_cast<uint64_t>(chunk));
                const uint32_t to = hi < blk_end ? hi : blk_end;
                const size_t slot_out =
                    head_row * static_cast<size_t>(blocks) + static_cast<size_t>(z);
                if (from >= to) {
                    if (blocks == 1) {
                        for (int d = 0; d < head_dim; ++d) {
                            direct_out[q_off + static_cast<size_t>(d)] = 0;
                        }
                    } else {
                        pm[slot_out] = neg_inf;
                        pl[slot_out] = 0.0f;
                    }
                    continue;
                }
                float qv[32][4];
                float acc[32][4] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    for (int j = 0; j < 4; ++j) {
                        const size_t idx =
                            q_off + static_cast<size_t>(lane * 4 + j);
                        qv[lane][j] =
                            nc_dflash2_draft_bf16_to_f32(q[idx]) * scale;
                    }
                }
                float top = neg_inf;
                float mass = 0.0f;
                for (uint32_t ki = from; ki < to; ++ki) {
                    const size_t kslot = dflash2_draft_detail::attend_kv_slot(
                        ki, static_cast<uint32_t>(ring), kv_heads, kv);
                    const size_t base = kslot * static_cast<size_t>(head_dim);
                    float dp[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        float d = 0.0f;
                        for (int j = 0; j < 4; ++j) {
                            const float kvf = nc_dflash2_draft_bf16_to_f32(
                                k_ring[base + static_cast<size_t>(lane * 4 + j)]);
                            d = std::fma(qv[lane][j], kvf, d);
                        }
                        dp[lane] = d;
                    }
                    float s[32];
                    for (int lane = 0; lane < 32; ++lane) s[lane] = dp[lane];
                    for (int shift = 16; shift >= 1; shift >>= 1) {
                        float next[32];
                        for (int lane = 0; lane < 32; ++lane) {
                            next[lane] = s[lane] + s[lane ^ shift];
                        }
                        for (int lane = 0; lane < 32; ++lane) s[lane] = next[lane];
                    }
                    const float sc = s[0];
                    const float old_t = top;
                    const float peak = std::fmax(old_t, sc);
                    const float rs = old_t == neg_inf ? 0.0f : std::exp(old_t - peak);
                    const float w = std::exp(sc - peak);
                    mass = std::fma(mass, rs, w);
                    top = peak;
                    for (int lane = 0; lane < 32; ++lane) {
                        for (int j = 0; j < 4; ++j) {
                            const float vv = nc_dflash2_draft_bf16_to_f32(
                                v_ring[base + static_cast<size_t>(lane * 4 + j)]);
                            acc[lane][j] = std::fma(acc[lane][j], rs, w * vv);
                        }
                    }
                }
                if (blocks == 1) {
                    const float inv = mass > 0.0f ? 1.0f / mass : 0.0f;
                    for (int lane = 0; lane < 32; ++lane) {
                        for (int j = 0; j < 4; ++j) {
                            direct_out[q_off + static_cast<size_t>(lane * 4 + j)] =
                                nc_dflash2_draft_f32_to_bf16(acc[lane][j] * inv);
                        }
                    }
                } else {
                    pm[slot_out] = top;
                    pl[slot_out] = mass;
                    const size_t po_base =
                        slot_out * static_cast<size_t>(head_dim);
                    for (int lane = 0; lane < 32; ++lane) {
                        for (int j = 0; j < 4; ++j) {
                            po[po_base + static_cast<size_t>(lane * 4 + j)] =
                                acc[lane][j];
                        }
                    }
                }
            }
        }
    }
    return true;
}

inline bool nc_dflash2_draft_attend_merge(const float* pm, const float* pl,
                                          const float* po, uint16_t* o, int rows,
                                          int heads, int blocks) noexcept {
    if (!pm || !pl || !po || !o) return false;
    if (!dflash2_draft_detail::attend_merge_geometry_ok(rows, heads, blocks)) {
        return false;
    }
    constexpr int head_dim = 128;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int row = 0; row < rows; ++row) {
        for (int head = 0; head < heads; ++head) {
            const size_t base =
                (static_cast<size_t>(head) * static_cast<size_t>(rows) +
                 static_cast<size_t>(row)) * static_cast<size_t>(blocks);
            float top = neg_inf;
            for (int z = 0; z < blocks; ++z) {
                top = std::fmax(top, pm[base + static_cast<size_t>(z)]);
            }
            float acc[32][4] = {};
            float mass = 0.0f;
            for (int z = 0; z < blocks; ++z) {
                const size_t sl = base + static_cast<size_t>(z);
                const float mv = pm[sl];
                if (mv != neg_inf) {
                    const float w = std::exp(mv - top);
                    mass = std::fma(pl[sl], w, mass);
                    const size_t po_base =
                        sl * static_cast<size_t>(head_dim);
                    for (int lane = 0; lane < 32; ++lane) {
                        for (int j = 0; j < 4; ++j) {
                            const size_t idx =
                                po_base + static_cast<size_t>(lane * 4 + j);
                            acc[lane][j] = std::fma(po[idx], w, acc[lane][j]);
                        }
                    }
                }
            }
            const float inv = mass > 0.0f ? 1.0f / mass : 0.0f;
            const size_t o_base =
                (static_cast<size_t>(row) * static_cast<size_t>(heads) +
                 static_cast<size_t>(head)) * static_cast<size_t>(head_dim);
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = 0; j < 4; ++j) {
                    o[o_base + static_cast<size_t>(lane * 4 + j)] =
                        nc_dflash2_draft_f32_to_bf16(acc[lane][j] * inv);
                }
            }
        }
    }
    return true;
}

inline bool nc_dflash2_draft_topk32_part(const uint16_t* logits,
                                         const uint32_t* lut, float* pvals,
                                         uint32_t* pids, int rows,
                                         int head_vocab, int top_k, int chunks,
                                         bool has_lut) noexcept {
    if (!logits || !pvals || !pids) return false;
    if (has_lut && !lut) return false;
    if (!dflash2_draft_detail::topk32_part_geometry_ok(rows, head_vocab, top_k,
                                                       chunks)) {
        return false;
    }
    constexpr int chunk = 2048;
    constexpr uint32_t inv_id = 0xFFFFFFFFu;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int row = 0; row < rows; ++row) {
        for (int ci = 0; ci < chunks; ++ci) {
            float rv[256][8];
            uint32_t ri[256][8];
            float lv[256];
            uint32_t li[256];
            for (int t = 0; t < 256; ++t) {
                lv[t] = neg_inf;
                li[t] = inv_id;
                for (int j = 0; j < 8; ++j) {
                    rv[t][j] = neg_inf;
                    ri[t][j] = inv_id;
                }
                const int64_t idx0 = static_cast<int64_t>(ci) * chunk +
                                     static_cast<int64_t>(t) * 8;
                const bool fast =
                    idx0 + 8 <= static_cast<int64_t>(head_vocab);
                for (int j = 0; j < 8; ++j) {
                    const int64_t tok64 = idx0 + j;
                    if (!fast && tok64 >= static_cast<int64_t>(head_vocab)) {
                        continue;
                    }
                    const size_t in_idx =
                        static_cast<size_t>(row) *
                            static_cast<size_t>(head_vocab) +
                        static_cast<size_t>(tok64);
                    const float val =
                        nc_dflash2_draft_bf16_to_f32(logits[in_idx]);
                    const uint32_t tok = static_cast<uint32_t>(tok64);
                    rv[t][j] = val;
                    ri[t][j] = tok;
                    if (val > lv[t]) {
                        lv[t] = val;
                        li[t] = tok;
                    }
                }
            }
            for (int k = 0; k < top_k; ++k) {
                float sm_v[8];
                uint32_t sm_i[8];
                for (int sg = 0; sg < 8; ++sg) {
                    float lvs[32];
                    float svs[32];
                    uint32_t lis[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        lvs[lane] = lv[sg * 32 + lane];
                        lis[lane] = li[sg * 32 + lane];
                    }
                    dflash2_draft_detail::wave32_max_reduce(lvs, svs);
                    uint32_t si = inv_id;
                    for (int lane = 0; lane < 32; ++lane) {
                        const uint32_t cand =
                            lvs[lane] == svs[lane] ? lis[lane] : inv_id;
                        if (cand < si) si = cand;
                    }
                    sm_v[sg] = svs[0];
                    sm_i[sg] = si;
                }
                float gv[32];
                uint32_t gi[32];
                for (int lane = 0; lane < 32; ++lane) {
                    if (lane < 8) {
                        gv[lane] = sm_v[lane];
                        gi[lane] = sm_i[lane];
                    } else {
                        gv[lane] = neg_inf;
                        gi[lane] = inv_id;
                    }
                }
                float bvs[32];
                dflash2_draft_detail::wave32_max_reduce(gv, bvs);
                uint32_t bi = inv_id;
                for (int lane = 0; lane < 32; ++lane) {
                    const uint32_t cand =
                        gv[lane] == bvs[lane] ? gi[lane] : inv_id;
                    if (cand < bi) bi = cand;
                }
                const size_t out_idx =
                    (static_cast<size_t>(row) * static_cast<size_t>(chunks) +
                     static_cast<size_t>(ci)) * static_cast<size_t>(top_k) +
                    static_cast<size_t>(k);
                pvals[out_idx] = bvs[0];
                pids[out_idx] =
                    (has_lut && bi < static_cast<uint32_t>(head_vocab))
                        ? lut[bi]
                        : bi;
                const uint32_t win = bi;
                for (int t = 0; t < 256; ++t) {
                    if (li[t] != win) continue;
                    lv[t] = neg_inf;
                    li[t] = inv_id;
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t cij = ri[t][j];
                        if (cij == win) {
                            rv[t][j] = neg_inf;
                            ri[t][j] = inv_id;
                            continue;
                        }
                        const float cv = rv[t][j];
                        if (cv > lv[t] || (cv == lv[t] && cij < li[t])) {
                            lv[t] = cv;
                            li[t] = cij;
                        }
                    }
                }
            }
        }
    }
    return true;
}

inline bool nc_dflash2_draft_topk32_join(const float* pvals,
                                         const uint32_t* pids,
                                         float* vals_out, uint32_t* ids_out,
                                         int rows, int top_k, int chunks) noexcept {
    if (!pvals || !pids || !vals_out || !ids_out) return false;
    if (!dflash2_draft_detail::topk32_join_geometry_ok(rows, top_k, chunks)) {
        return false;
    }
    constexpr uint32_t inv_id = 0xFFFFFFFFu;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const size_t total =
        static_cast<size_t>(chunks) * static_cast<size_t>(top_k);
    for (int row = 0; row < rows; ++row) {
        float rv[256][16];
        uint32_t ri[256][16];
        float lv[256];
        uint32_t li[256];
        const size_t row_base = static_cast<size_t>(row) * total;
        for (int t = 0; t < 256; ++t) {
            lv[t] = neg_inf;
            li[t] = inv_id;
            for (int j = 0; j < 16; ++j) {
                rv[t][j] = neg_inf;
                ri[t][j] = inv_id;
                const size_t idx = static_cast<size_t>(t) +
                                   static_cast<size_t>(j) * 256u;
                if (idx >= total) continue;
                const float val = pvals[row_base + idx];
                const uint32_t id = pids[row_base + idx];
                rv[t][j] = val;
                ri[t][j] = id;
                if (val > lv[t] || (val == lv[t] && id < li[t])) {
                    lv[t] = val;
                    li[t] = id;
                }
            }
        }
        for (int k = 0; k < top_k; ++k) {
            float sm_v[8];
            uint32_t sm_i[8];
            for (int sg = 0; sg < 8; ++sg) {
                float lvs[32];
                float svs[32];
                uint32_t lis[32];
                for (int lane = 0; lane < 32; ++lane) {
                    lvs[lane] = lv[sg * 32 + lane];
                    lis[lane] = li[sg * 32 + lane];
                }
                dflash2_draft_detail::wave32_max_reduce(lvs, svs);
                uint32_t si = inv_id;
                for (int lane = 0; lane < 32; ++lane) {
                    const uint32_t cand =
                        lvs[lane] == svs[lane] ? lis[lane] : inv_id;
                    if (cand < si) si = cand;
                }
                sm_v[sg] = svs[0];
                sm_i[sg] = si;
            }
            float gv[32];
            uint32_t gi[32];
            for (int lane = 0; lane < 32; ++lane) {
                if (lane < 8) {
                    gv[lane] = sm_v[lane];
                    gi[lane] = sm_i[lane];
                } else {
                    gv[lane] = neg_inf;
                    gi[lane] = inv_id;
                }
            }
            float bvs[32];
            dflash2_draft_detail::wave32_max_reduce(gv, bvs);
            uint32_t bi = inv_id;
            for (int lane = 0; lane < 32; ++lane) {
                const uint32_t cand =
                    gv[lane] == bvs[lane] ? gi[lane] : inv_id;
                if (cand < bi) bi = cand;
            }
            const size_t out_idx =
                static_cast<size_t>(row) * static_cast<size_t>(top_k) +
                static_cast<size_t>(k);
            vals_out[out_idx] = bvs[0];
            ids_out[out_idx] = bi;
            const uint32_t win = bi;
            for (int t = 0; t < 256; ++t) {
                if (li[t] != win) continue;
                lv[t] = neg_inf;
                li[t] = inv_id;
                for (int j = 0; j < 16; ++j) {
                    const uint32_t cij = ri[t][j];
                    if (cij == win) {
                        rv[t][j] = neg_inf;
                        ri[t][j] = inv_id;
                        continue;
                    }
                    const float cv = rv[t][j];
                    if (cv > lv[t] || (cv == lv[t] && cij < li[t])) {
                        lv[t] = cv;
                        li[t] = cij;
                    }
                }
            }
        }
    }
    return true;
}

inline bool nc_dflash2_draft_walk(const float* uv, const uint32_t* ui,
                                  const uint16_t* h, const uint16_t* pred_cb,
                                  const uint16_t* succ_cb, uint32_t* seq,
                                  float* probs, int slots, int rank, int top_k,
                                  int vocab, float softcap,
                                  float inv_t) noexcept {
    if (!uv || !ui || !h || !pred_cb || !succ_cb || !seq || !probs) return false;
    if (!dflash2_draft_detail::walk_geometry_ok(slots, rank, top_k, vocab,
                                                softcap, inv_t)) {
        return false;
    }
    const uint32_t vocab_u = static_cast<uint32_t>(vocab);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    uint32_t prev_sh = seq[0];
    for (int e = 0; e < slots; ++e) {
        const uint32_t prev = prev_sh;
        float ah[256] = {};
        if (prev < vocab_u) {
            for (int tid = 0; tid < rank; ++tid) {
                const size_t a_idx =
                    static_cast<size_t>(prev) * static_cast<size_t>(rank) +
                    static_cast<size_t>(tid);
                const size_t h_idx =
                    static_cast<size_t>(e) * static_cast<size_t>(rank) +
                    static_cast<size_t>(tid);
                ah[tid] = nc_dflash2_draft_bf16_round(
                    nc_dflash2_draft_bf16_to_f32(pred_cb[a_idx]) *
                    nc_dflash2_draft_bf16_to_f32(h[h_idx]));
            }
        }
        float cscore[32];
        for (int sg = 0; sg < top_k; ++sg) {
            const size_t slot_idx =
                static_cast<size_t>(e) * static_cast<size_t>(top_k) +
                static_cast<size_t>(sg);
            const uint32_t cand = ui[slot_idx];
            const bool ok_c = prev < vocab_u && cand < vocab_u;
            float score = neg_inf;
            if (ok_c) {
                float lane_pair[32];
                const size_t b_base =
                    static_cast<size_t>(cand) * static_cast<size_t>(rank);
                for (int lane = 0; lane < 32; ++lane) {
                    const int off8 = lane * 8;
                    float acc = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        const float bv = nc_dflash2_draft_bf16_to_f32(
                            succ_cb[b_base + static_cast<size_t>(off8 + j)]);
                        acc = std::fma(ah[off8 + j], bv, acc);
                    }
                    lane_pair[lane] = acc;
                }
                float pairs[32];
                dflash2_draft_detail::wave32_sum_reduce(lane_pair, pairs);
                const float uval = uv[slot_idx];
                const float sv0 = nc_dflash2_draft_bf16_round(
                    uval + nc_dflash2_draft_bf16_round(pairs[0]));
                score = sv0;
                if (softcap > 0.0f) {
                    score = softcap * std::tanh(sv0 / softcap);
                }
            }
            cscore[sg] = score;
        }
        float my_s[32];
        for (int lane = 0; lane < 32; ++lane) {
            my_s[lane] = lane < top_k ? cscore[lane] : neg_inf;
        }
        float best_arr[32];
        dflash2_draft_detail::wave32_max_reduce(my_s, best_arr);
        uint32_t best_c = 32u;
        for (int lane = 0; lane < 32; ++lane) {
            if (lane < top_k && my_s[lane] == best_arr[lane]) {
                const uint32_t lane_u = static_cast<uint32_t>(lane);
                if (lane_u < best_c) best_c = lane_u;
            }
        }
        float p_num[32];
        for (int lane = 0; lane < 32; ++lane) {
            p_num[lane] =
                (lane < top_k && my_s[lane] > neg_inf)
                    ? std::exp((my_s[lane] - best_arr[lane]) * inv_t)
                    : 0.0f;
        }
        float p_den_arr[32];
        dflash2_draft_detail::wave32_sum_reduce(p_num, p_den_arr);
        const float best = best_arr[0];
        const bool ok_w = best_c < static_cast<uint32_t>(top_k) && best > neg_inf;
        uint32_t next_tok = 0xFFFFFFFFu;
        if (ok_w) {
            next_tok =
                ui[static_cast<size_t>(e) * static_cast<size_t>(top_k) +
                   static_cast<size_t>(best_c)];
        }
        prev_sh = next_tok;
        seq[static_cast<size_t>(e) + 1u] = next_tok;
        const float p_den = p_den_arr[0];
        probs[e] = (ok_w && p_den > 0.0f) ? (1.0f / p_den) : 0.0f;
    }
    return true;
}

}  // namespace strata::nemochonk
