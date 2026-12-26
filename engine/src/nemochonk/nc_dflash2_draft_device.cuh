// engine/src/nemochonk/nc_dflash2_draft_device.cuh
//
// CUDA/HIP device primitives for the NemoChonk-Nano-95B DFlash2 draft block.
// These mirror the pinned TensorFold SPIR-V kernels
// (tensorfold_pin/engines/vulkan_tf/src/nemochonk_kernels_dflash2.zig and
// nemochonk_kernels_common.zig) and the host reference contract in
// strata/nemochonk/nc_dflash2_draft.hpp:
//   - dynamic causal block conv: buildDf2Conv
//   - BF16 RMSNorm: buildDf2Norm16
//   - staged BF16 embedding row copy + RMSNorm: buildDf2EmbedNorm
//   - fused dynamic conv + BF16 residual add + RMSNorm: buildDf2ConvAddNorm
//   - unclamped BF16 SwiGLU: buildDf2Silu
//   - per-head RMSNorm + optional NeoX half-split RoPE + ring K/V prep: buildDf2Prep
//   - bidirectional sliding/global block GQA attention: buildDf2Attend
//   - multi-block partial merge: buildDf2AttendMerge
//   - linear selector Top-32 part/join: buildDf2Topk32Part, buildDf2Topk32Join
//   - linear selector greedy bilinear walk: buildDf2Walk
//
// Buffers are row-major. BF16 storage is __nv_bfloat16 in engine memory (the
// same bit pattern as the host reference's uint16_t). width must be a
// positive multiple of 4 because each workitem processes 4 channels. conv
// groups must divide width. Prep uses the pinned fixed head_dim = 128 and its
// own stride/offset/ring geometry. All launchers validate non-null pointers,
// geometry and grid limits before requesting a launch. conv, SwiGLU and prep
// use gridDim.y for rows, so rows must be in [1, 65535]; conv and SwiGLU also
// require width to keep gridDim.x within the device limit. norm16, embed_norm
// and conv_add_norm use gridDim.x for rows and require positive int rows; all
// three require width positive, a multiple of 4, and <= 4096. Prep additionally
// requires ring > 0, rows <= ring, head offsets covered by stride, no u32
// overflow in pos0 + rows - 1, finite eps, and finite positive theta when RoPE
// is enabled. Attend uses grid (heads, rows, blocks), so rows and blocks must
// be in [1, 65535] and heads in [1, 2147483647]; it also requires the pinned
// call geometry documented below (positive rows/heads/kv_heads/blocks/chunk/
// ring, heads divisible by kv_heads, finite scale, window > 0, floor <= pos0,
// hi == pos0 + rows, matching first/blocks/ring, and no u32 overflow in
// positions or block boundaries). Attend_merge uses grid (heads, rows, 1), so
// rows must be in [1, 65535] and heads in [1, 2147483647], and requires
// blocks > 1 matching the pinned caller. Index arithmetic is widened to size_t
// before multiplication. Invalid input returns false and requests no launch;
// geometry is never silently truncated or launched out of bounds. The host
// reference accepts any positive rows/heads/blocks that pass its overflow
// checks; conv/SwiGLU/prep/attend device rows above 65535 and attend blocks or
// attend_merge rows above 65535 must be chunked by the caller.
// Selector launch geometry: topk32_part grid (chunks, rows, 1) requires rows in
// [1, 65535] and chunks in [1, 2147483647]; topk32_join grid (rows, 1, 1)
// requires rows in [1, 2147483647]; walk uses grid (1, 1, 1). Selector
// launchers require non-null buffers (lut non-null only when has_lut),
// topk32_part chunks == (head_vocab+2047)/2048 and top_k <= 2048,
// topk32_join chunks*top_k <= 4096, walk slots > 0, rank == 256,
// 0 < top_k <= 32 and top_k <= rank, vocab > 0, finite softcap >= 0, finite
// inv_t > 0, and overflow-checked buffer products. Invalid input returns false
// and requests no launch.
//
// Caller-guaranteed buffer preconditions (the launchers cannot check these;
// embed_norm additionally rejects overlapping input/output byte ranges in its
// launcher before requesting a launch):
//   - Device-accessible storage valid for the supplied stream until execution
//     completes; non-null pointers.
//   - Non-overlapping buffers (no aliasing between inputs and outputs; a buffer
//     must not be read and written by the same launch), except that
//     conv_add_norm intentionally reads and writes resid in place; resid must
//     not alias any other buffer.
//   - Element counts: conv x/y rows*width, base 2*taps*width, dyn
//     rows*2*taps*groups; swiglu gu rows*2*width, out rows*width; norm16
//     x/out rows*width, weight width; embed_norm emb_rows/out rows*width,
//     resid rows*width floats, weight width; conv_add_norm resid rows*width
//     floats, x/out rows*width, base 2*taps*width, dyn rows*2*taps*groups,
//     weight width; prep x rows*stride, qw/kw 128 each, q_out rows*heads*128 when
//     heads > 0, k_ring/v_ring ring*kv_heads*128 each; attend q/direct_out
//     rows*heads*128, k_ring/v_ring ring*kv_heads*128, pm/pl heads*rows*blocks
//     and po heads*rows*blocks*128 when blocks > 1; attend_merge pm/pl and po
//     heads*rows*blocks, o rows*heads*128. pm/pl/po may be null only when
//     blocks == 1 for attend; q/k_ring/v_ring/direct_out are always required.
//     Selector topk32_part logits rows*head_vocab, lut head_vocab when
//     has_lut (ignored otherwise), pvals/pids rows*chunks*top_k; join
//     pvals/pids rows*chunks*top_k, vals_out/ids_out rows*top_k; walk uv/ui
//     slots*top_k, h slots*rank, pred_cb/succ_cb vocab*rank, seq slots+1,
//     probs slots. Selector inputs and outputs must not alias.
//   - Alignment: x, base, y, gu, out, weight, emb_rows and norm weights must be
//     8-byte aligned for the 4-channel BF16 blocks used by conv, norm16,
//     embed_norm, conv_add_norm, SwiGLU and attend, because the kernels access
//     each 4-channel group as one 8-byte load/store (not because the compiler is
//     assumed to vectorize); dyn must be 2-byte aligned (all BF16 pointers are
//     typed __nv_bfloat16*, so 2-byte alignment is the minimum, while the
//     4-channel loads/stores require 8-byte base alignment). embed_norm and
//     conv_add_norm resid are float* and require 4-byte alignment (scalar float
//     accesses). Prep uses scalar BF16 accesses
//     only and needs 2-byte alignment for all its BF16 buffers; qw/q_out may be
//     null when heads == 0. Attend and attend_merge pack/unpack BF16x4 through
//     8-byte aligned pointers (q, k_ring, v_ring, direct_out, o); attend pm/pl
//     are scalar F32 and require 4-byte alignment; attend writes and
//     attend_merge reads po as four F32 values per lane, requiring 16-byte
//     alignment for each 4-F32 lane block. Selector kernels use scalar
//     accesses: BF16 buffers require 2-byte alignment and F32/u32 buffers
//     require 4-byte alignment.
//
// Launch contract (follows the engine's asynchronous launch style; see
// nc_kernels.cu for raw <<<>>> launches and nc_engine.cu for stream-boundary
// error checks):
//   - All launchers are asynchronous host functions that validate and request a
//     launch.
//     A true return means only that all host-side checks passed and the kernel
//     launch was requested. It does NOT prove the launch was accepted/enqueued,
//     and does not mean the kernel ran or succeeded on device.
//   - The launchers do not synchronize and do not call
//     cudaGetLastError()/hipGetLastError(); they cannot report whether the
//     unchecked <<<>>> launch enqueued or later failed. Callers are responsible
//     for checking launch and execution errors at their stream boundary (as
//     nc_engine.cu does); a per-launch error check would consume unrelated
//     sticky errors.
//   - The launchers use the supplied stream and perform no allocation, weight
//     binding, or stream synchronization.
//
// Target compile flags:
//   - nemochonk_core compiles CUDA sources with
//     "-O3 --use_fast_math --expt-relaxed-constexpr" and HIP sources with
//     "-O3 -freciprocal-math -ffp-contract=fast -fno-math-errno
//     -fgpu-flush-denormals-to-zero".
//   - Conv, norm16, embed_norm, conv_add_norm, SwiGLU, prep, attend and
//     attend_merge multiply/add/subtract/divide/sqrt steps use explicit RN intrinsics
//     (__fmul_rn, __fadd_rn, __fsub_rn, __fmaf_rn, __fdiv_rn, __fsqrt_rn) and
//     the bit-exact BF16 rounding helper. Attend and SwiGLU expf(),
//     attend/attend_merge fmaxf(), and prep's powf()/cosf()/sinf() are still
//     subject to --use_fast_math on CUDA (fast approximation) and to target
//     math library differences on HIP, and both backends flush f32 subnormals
//     to zero under those flags. BF16 subnormal inputs/results and
//     transcendental outputs can therefore differ from the host reference on
//     device. This source is compiled into nemochonk_core with those target
//     flags; exact flag-independent parity would require a future
//     flag-isolation change that disables fast-math/ftz for this source.
//
// Pinned arithmetic contract:
//   - BF16 round (emitRoundBf16): (bits + 0x7FFF + ((bits >> 16) & 1)) masked
//     to 0xFFFF0000, with no special NaN path; finite overflow becomes
//     infinity. Intermediate rounding uses this exact bit arithmetic; final
//     packing to __nv_bfloat16 uses the same round-to-nearest-even bit rule,
//     matching the host reference's f32_to_bf16.
//   - dynamic causal block conv: grid (ceil(width/4 / 256), rows, 1), block
//     256. For row r, tap loop runs tp = 0..taps-1 while tp <= r % block.
//     base layout is [2, taps, width]; dyn layout is [rows, 2, taps, groups]
//     with element r*(2*taps*groups) + side*(taps*groups) + tp*groups + g.
//     Each 4-channel chunk uses g = ch / (width / groups) where ch is the
//     first channel of the chunk, shared by all 4 channels (the kernel's
//     udiv32 on ch4*4). For each tap:
//       y0 = bf16_round(y + bf16_round(base * x))
//       y  = bf16_round(fma(dyn, x, y0))
//     and y is stored as BF16. This stepwise rounding is required; it is not
//     unrounded F32 accumulation across taps.
//   - SwiGLU: input packs [gate | up] per row (stride 2*width); output is
//     bf16(bf16(g * sigmoid(g)) * u), where sigmoid(g) =
//     1 / (1 + exp(-g)) (emitSilu = x * emitSigmoid(x)), unclamped. Grid is
//     (ceil(width/4 / 256), rows, 1), block 256.
//   - norm16: grid (rows, 1, 1), block 256, width positive multiple of 4 and
//     <= 4096. Thread t (0..255) owns chunks d4 = t + c*256 for c=0..3; its
//     ss accumulates x*x with FMA over valid chunks in c then j order. Then
//     the pinned wave32 subgroup reduction (8 subgroups of 32 lanes; XOR
//     masks 16,8,4,2,1, each step fadd(sum, shfl_xor(sum, mask))) produces
//     part[0..7] from lane 0 of each subgroup; all threads add part[0]..part[7]
//     in order 0..7 to get tot, then inv = 1/sqrt(tot/width + eps), and each
//     output is bf16(bf16(x * inv) * weight). Device implements the subgroup
//     butterfly in shared memory with the same mask sequence and logical
//     32-thread groups, so gfx906 wave64 (warpSize 64) and 32-lane CUDA/HIP
//     warps follow the same pinned order without relying on wave32 shuffle
//     width semantics.
//   - embed_norm: grid (rows, 1, 1), block 256, width positive multiple of 4
//     and <= 4096. emb_rows holds pre-staged BF16 rows [rows, width] gathered by
//     the existing target embedding staging path; for in-range token ids row r
//     is the pinned E[ids[r]] row, while the existing gather clamps out-of-range
//     ids to row 0 (the pinned kernel has no id bounds check) and dequantizes
//     non-BF16 rows to F32 then RN BF16 (BF16 target rows are copied verbatim,
//     so they do not lose precision relative to the pinned BF16 table). Thread
//     t (0..255) owns chunks d4 = t + c*256, c=0..3; for each valid chunk it
//     loads four BF16 embedding values, writes their exact widened F32 values to
//     resid (raw copy, no extra rounding), caches them, and accumulates ss with
//     FMA in c then j order. The pinned logical wave32 subgroup reduction (same
//     shared-memory barrier order as norm16, gfx906 wave64 safe) and same inv
//     formula apply; output is bf16(bf16(ev * inv) * weight), with intermediate
//     BF16 rounding required. The launcher rejects overlapping emb_rows/weight/
//     resid/out byte ranges before requesting a launch.
//   - conv_add_norm: grid (rows, 1, 1), block 256; same norm geometry and
//     reduction order. Thread t processes chunks ch4 = t + c*256; for each
//     valid chunk it evaluates the pinned conv (side/taps/block/groups) as in
//     buildDf2Conv, computes nv = bf16_round(resid + conv) for each of 4
//     channels, stores nv back to resid as F32 (in-place), caches nv for the
//     normalization pass, accumulates ss with FMA in j order, then applies the
//     same reduction and writes bf16(bf16(nv * inv) * weight).
//   - prep: grid (heads + kv_heads, rows, 1), block 32. Each 32-thread block is
//     a fixed logical wave32. unit < heads is Q head = unit; otherwise KV head
//     = unit - heads, which writes K and raw-copies V. Source row offsets are
//     q_off + head*128 (Q), k_off + head*128 (K), v_off + head*128 (V) into
//     x[row, stride]; Q is stored at [row, head, 128] and K/V at
//     [slot, head, 128] of their rings for slot = (pos0 + row) % ring. RMSNorm:
//     lane l owns d = l + j*32 for j=0..3, accumulates ss = fma(x, x, ss) in j
//     order, and reduces with the pinned logical wave32 XOR mask order 16,8,4,2,1
//     on shared-memory values (not hardware warp shuffles), which keeps the
//     same fixed 32-lane order on gfx906 wave64; inv = 1/sqrt(sum*(1/128)+eps),
//     nrm[d] = bf16_round(weight[d]*bf16_round(x[d]*inv)) is cached in shared
//     memory with a block barrier before RoPE partner reads. With use_rope,
//     i = d & 63, exp_arg = float(i*2)*(1/128), angle = pos/pow(theta, exp_arg),
//     cs/sn = bf16_round(cos/sin(angle)), partner is -nrm[d+64] for d < 64 else
//     nrm[d-64], rot = bf16_round(nrm[d]*cs) + bf16_round(partner*sn), stored
//     with final RTNE BF16 conversion. With use_rope=false, nrm[d] is stored
//     directly. V is a raw 16-bit copy with no norm, RoPE or rounding.
//   - attend: grid (heads, rows, blocks), block 32. Each block is one logical
//     wave32 for one Q head; lane l owns contiguous channels 4*l + j, j=0..3.
//     g_per_kv = heads / kv_heads; kv = head / g_per_kv; kslot = (ki % ring) *
//     kv_heads + kv computed in size_t. For row and block z: p1 = pos0 + row + 1; win_lo =
//     (p1 > window) ? p1 - window : 0; lo = max(win_lo, floor); blk_start =
//     (first + z) * chunk; from = max(lo, blk_start); to = min(hi, blk_start
//     + chunk). Keys are exactly ki from..to-1 in ascending order. If
//     from >= to: blocks == 1 stores BF16 zeros to direct_out[row,head,128]
//     (every lane's four channels); blocks > 1 has lane 0 store PM = -inf and
//     PL = 0 at slot = (head*rows + row)*blocks + z and leaves PO untouched.
//     Otherwise qv[j] = bf16(q) * scale; dot dp = fma chain j=0..3 starting at
//     0; sc = logical wave32 XOR butterfly sum over dp with masks 16,8,4,2,1 in
//     that order (fadd per step, implemented in shared memory with block
//     barriers, not hardware shuffles, so gfx906 wave64 follows the pinned
//     order). Online softmax: old_t=top; peak=fmax(old_t,sc); rs=(old_t ==
//     -inf)?0:exp(old_t-peak); w=exp(sc-peak); mass=fma(mass,rs,w); top=peak;
//     acc[j]=fma(acc[j],rs,w*v[j]); the key loop is not unrolled. Single block:
//     inv=mass>0?1/mass:0; out=acc*inv packed BF16 to direct_out. Multi-block:
//     lane 0 stores PM=top, PL=mass; every lane stores its four F32 acc values
//     to PO[slot*128 + lane*4 + j]. Q/direct_out use [rows, heads, 128] and
//     K/V rings use [ring, kv_heads, 128].
//   - attend_merge: grid (heads, rows, 1), block 32; launcher requires blocks
//     > 1 because pinned callers invoke merge only for blocks > 1. base =
//     (head*rows + row)*blocks. First pass top = sequential fmax over
//     PM[base..base+blocks) seeded -inf. Second ascending pass skips PM == -inf;
//     otherwise w=exp(PM-top), mass=fma(PL,w,mass),
//     acc[j]=fma(PO[slot*128 + lane*4 + j], w, acc[j]). Final inv=mass>0?1/mass:0;
//     out=acc*inv packed BF16 to O[row,head,128]. Merge has no cross-lane
//     reduction and is warp-width independent.
//   - topk32_part: grid (chunks, rows, 1), block (256, 1, 1) = 8 logical
//     wave32 groups. Inputs logits BF16 [rows, head_vocab], optional lut u32
//     [head_vocab] used only when has_lut; outputs pvals F32 and pids u32
//     [rows, chunks, top_k]. chunk=2048; chunks must equal
//     (head_vocab+2047)/2048; top_k in [1, 2048]. Each thread owns 8 contiguous
//     tokens at idx0=chunk*2048+t*8 with scalar loads (fast path when
//     idx0+8 <= head_vocab, otherwise bounds-checked). Initial local best uses
//     strict value >; -inf and NaN are not selected initially. Each of top_k
//     iterations reduces per logical wave32 subgroup to (max value, minimum raw
//     id among ties), then subgroup 0 combines the 8 subgroup maxima in one
//     logical wave32 max (lanes 8..31 are -inf) and takes the minimum raw id
//     among equal maxima. The winning raw id bi writes
//     pids = has_lut && bi < head_vocab ? lut[bi] : bi (sentinel 0xFFFFFFFF
//     stays unmapped). Every thread whose local best raw id equals bi removes
//     that raw id and recomputes local best with value-descending, raw-id-
//     ascending tie-break; post-removal recomputation may select -inf with
//     finite raw ids, NaN never compares equal, and exhaustion yields bv=-inf,
//     bi=0xFFFFFFFF. All block threads execute the same shared-memory logical
//     wave32 reductions with uniform barriers, so gfx906 wave64 matches CUDA
//     32-lane warps without hardware shuffle width assumptions.
//   - topk32_join: grid (rows, 1, 1), block (256, 1, 1). Inputs pvals/pids
//     [rows, chunks*top_k] with chunks*top_k <= 4096 (16 items per thread);
//     outputs vals_out F32 and ids_out u32 [rows, top_k]. Local best and
//     post-removal recomputation use value-descending, id-ascending tie-break
//     on stored ids (already LUT-mapped by part when has_lut was true). -inf
//     with a finite id is selectable, NaN is never selected, and each of top_k
//     iterations reduces per subgroup then combines the 8 subgroup maxima as
//     in part to select max value then minimum id. Every thread whose local
//     best id equals the winning id removes every item with that id before
//     recomputing, matching pinned removal scope; exhaustion yields bv=-inf,
//     bi=0xFFFFFFFF. Uses the same uniform-barrier logical wave32 reductions.
//   - walk: grid (1, 1, 1), block (32, 32, 1)=1024 threads (32 logical wave32
//     groups). Inputs uv F32 and ui u32 [slots, top_k], h BF16 [slots, rank],
//     pred_cb/succ_cb BF16 [vocab, rank], seq u32 [slots+1]; outputs seq[1..]
//     and probs F32 [slots]. Launcher requires slots > 0, rank == 256,
//     0 < top_k <= 32 and top_k <= rank, vocab > 0, finite softcap >= 0,
//     finite inv_t > 0 (subnormal softcap/inv_t accepted, matching pinned
//     absence of a subnormal restriction). seq[0] is the pending token; for
//     each slot e with prev=seq[e], ah[tid]=bf16_round(pred_cb[prev][tid] *
//     h[e][tid]) when prev < vocab and tid < rank, then a barrier. For each
//     candidate sg < top_k, cand=ui[e][sg] is valid iff prev < vocab and
//     cand < vocab; each lane l sums fma(ah[l*8+j], succ_cb[cand][l*8+j], acc)
//     in j=0..7 order from 0 and the logical wave32 sum uses masks 16,8,4,2,1
//     with fadd. Lane 0 computes nested
//     sv0=bf16_round(uv[e][sg] + bf16_round(pair)); if softcap > 0,
//     score=softcap*tanh(sv0/softcap) in F32 without extra BF16 rounding;
//     invalid candidates score -inf. Subgroup 0 selects max score, breaking
//     ties by minimum candidate lane index; p_num=exp((score-best)*inv_t) for
//     in-range lanes with score > -inf else 0, summed over logical wave32
//     masks 16,8,4,2,1. A winner exists iff best_c < top_k and best > -inf;
//     then next_tok=ui[e][best_c], seq[e+1]=next_tok and
//     probs[e]=1/p_den when p_den > 0 else 0; otherwise next_tok=0xFFFFFFFF
//     and probs[e]=0. Any prev >= vocab propagates 0xFFFFFFFF and zero
//     probability to later slots.
//
// Host determinism and parity limits:
//   - Device arithmetic uses explicit IEEE RN intrinsics (__fmul_rn,
//     __fadd_rn, __fsub_rn, __fmaf_rn, __fdiv_rn, __fsqrt_rn), fmaxf,
//     expf(float), and for prep powf/cosf/sinf. No GPU was run and spv.zig is
//     not in the pinned subset, so the pinned OpExp, OpFDiv, OpFMax,
//     OpInverseSqrt, OpPower/OpCos/OpSin and OpFConvert behavior cannot be
//     verified bit-for-bit; exact GPU-bit parity with TensorFold is not
//     claimed. Pinned attention final packing uses emitPackBf16x4 /
//     f32ToBf16, whose exact SPIR-V conversion is in the missing spv.zig, while
//     intermediate emitRoundBf16 has the explicit bit rule; the device uses
//     that explicit RTNE bit helper for intermediate and final packing, so
//     final packed attention or norm/embed_norm output can differ if f32ToBf16
//     differs for NaN, overflow or denormals. Target fast-math/FTZ flags and math library
//     implementations can also change expf, fmaxf and prep's RoPE values on
//     device, and flush BF16/f32 subnormals. The host reference is the
//     validation oracle once a GPU run is permitted.
//   - These kernels do not allocate buffers, bind weights, synchronize
//     streams, or implement the tree selector (buildDf2TreeWalk), output head,
//     or the draft loop. The embed+norm host reference and device kernel/launcher
//     are implemented here; the linear selector host reference and device
//     kernels/launchers are implemented too, but no engine runtime code calls
//     them; the tree selector is explicitly unsupported. The host test is
//     registered in engine/CMakeLists.txt and
//     engine/src/nemochonk/pack/CMakeLists.txt. Prep writes caller-owned rings;
//     callers own per-layer ring storage and logical position tracking.
//     Attend reads caller-owned rings and either writes direct_out (blocks ==
//     1) or PM/PL/PO for merge (blocks > 1); callers own the ring live-key
//     invariant and invoke merge only when blocks > 1. This device source is
//     compiled into nemochonk_core by engine/src/nemochonk/CMakeLists.txt and
//     engine/src/nemochonk/hip/CMakeLists.txt; no engine runtime code calls it
//     yet.
//   - Selector device barrier rule: shared-memory logical wave32 reductions
//     must never call __syncthreads() only from subgroup 0; all block threads
//     reach every block-wide barrier uniformly, which keeps gfx906 wave64 and
//     CUDA/HIP warps on the same fixed logical 32-lane order.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace strata::nemochonk {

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
                                cudaStream_t stream);

bool nc_dflash2_draft_norm16_bf16(const __nv_bfloat16* x,
                                  const __nv_bfloat16* weight,
                                  __nv_bfloat16* out,
                                  int rows,
                                  int width,
                                  float eps,
                                  cudaStream_t stream);

bool nc_dflash2_draft_embed_norm_bf16(const __nv_bfloat16* emb_rows,
                                      const __nv_bfloat16* weight,
                                      float* resid,
                                      __nv_bfloat16* out,
                                      int rows,
                                      int width,
                                      float eps,
                                      cudaStream_t stream);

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
                                         cudaStream_t stream);

bool nc_dflash2_draft_swiglu_bf16(const __nv_bfloat16* gu,
                                  __nv_bfloat16* out,
                                  int rows,
                                  int width,
                                  cudaStream_t stream);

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
                                cudaStream_t stream);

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
                                  uint32_t floor,
                                  cudaStream_t stream);

bool nc_dflash2_draft_attend_merge_bf16(const float* pm,
                                        const float* pl,
                                        const float* po,
                                        __nv_bfloat16* o,
                                        int rows,
                                        int heads,
                                        int blocks,
                                        cudaStream_t stream);

bool nc_dflash2_draft_topk32_part_bf16(const __nv_bfloat16* logits,
                                       const uint32_t* lut,
                                       float* pvals,
                                       uint32_t* pids,
                                       int rows,
                                       int head_vocab,
                                       int top_k,
                                       int chunks,
                                       bool has_lut,
                                       cudaStream_t stream);

bool nc_dflash2_draft_topk32_join_f32(const float* pvals,
                                      const uint32_t* pids,
                                      float* vals_out,
                                      uint32_t* ids_out,
                                      int rows,
                                      int top_k,
                                      int chunks,
                                      cudaStream_t stream);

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
                                cudaStream_t stream);

}  // namespace strata::nemochonk
