NemoChonk wider MXFP4 expert groups for gfx906 (non-TC), design
2026-12-29, repository /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 8d1a51ef52. The file is
untracked in this tree; no engine source has changed since 5d267d616c (git diff 5d267d616c..8d1a51ef52 -- engine/
is empty, the two commits in between are docs-only), so every nc_kernels.cu / nc_engine.cu line number below holds
at HEAD.
Read-only design lane: no code edit, no build, no boot, no GPU, no prod call. This file is the only write.

Revision 4, after a second Oracle review of revision 3 (NOT APPROVED, 13 defects; R1 and R2 substantive). All 13
are fixed here:
  R1  the decode count D omitted the 8 sc_half multiplies; D is now 75..91, not 67..83, and every sensitivity
      band, asymptote and the success bar were redone (sections 3, 4, 5, 11).
  R2  A3 was wrong twice: "23 -> 11 = 1.9-2.3x" contradicted its own op accounting, and an 8-float load is two
      16 B loads on gfx906, not one. c_f32 is now 12 (10..16) and A3 is 1.7-2.1x (sections 2, 5); the bar follows.
  R3  "both ceil to 3 groups" at t=20 was the G=8 baseline misapplied (section 4).
  R4  the group activation slice was stated as 24/48 KB where G=8 makes it 12/24 KB (section 5).
  R5  A1 said "6 caller sites", A2 said "four"; there are four launch sites (sections 5, 7).
  R6  "60 launches and 180 memcpys" is 120 kernel launches and 180 memcpys (section 4).
  R7  the 31.5% FMA density was carried over from the withdrawn c=25.4; at the current D=75, c=23 it is 31.6%
      (section 15).
  R8  nc_kquant_kernels.cu:1305-1306 is a signature, not the second 8-token loop (section 7).
  R9  the "91-94% realised" figure was attributed to section 8, which never stated it; it now lives with its
      derivation in section 3 and reads 90-94% under the corrected D (sections 3, 9).
  R10 the 6.01 s G=64 case gives 115.6 tok/s, above the stated 111-115 cap; the band is now 111-116 (section 3).
  R11 variant B's "1.8-2.5x" was unsized; it is marked unsized like C, with the reason (section 5).
  R12 the "epilogue: one atomicAdd" row was w2-only; w1 does a plain store (section 2).
  R13 the header named HEAD 5d267d616c and called the tree clean (section header above).
Earlier corrections that still stand: the token loop breaks at cnt so there is no fill waste (F3), and the
atomicAdd count per (token,row) is K regardless of G (section 8).

Every number is measured (source named), a code fact (file:line), EST (arithmetic shown), or unconfirmed static
analysis (read, not run). ISA facts were checked with the ROCm 6.1.0 assembler (llvm-mc -mcpu=gfx906), not on
hardware.

1. THE ANSWER IN ONE PARAGRAPH

Widening the 8-token group cap is worth 1.15-1.21x at G=16, 1.24-1.36x at G=32 and 1.28-1.43x at G=64 on the MoE
expert stream at the measured chunk 8192 (section 3). Per-expert partial sums are bit-identical at any width,
because a token's products, its fmaf chain and its output address do not depend on which group it sits in
(section 8). What is NOT invariant is the interleaving order of the K float atomicAdds that combine the 10
experts' partials into latent_accum: a wider group shrinks grid.y, which can reorder them, and float atomicAdd is
not associative. That nondeterminism already exists baseline-against-baseline, so the gate is per-expert partial
equality plus a baseline reproducibility check, not a token sha (section 8). The binding constraint is registers,
not bandwidth, VRAM or fill: acc[G] is a register per thread, and the launch-bounds table (section 6) puts G=16 at
half the current occupancy, G=32 and G=64 both at one CTA per SIMD. At chunk 8192 the stage saving is 2.0-3.5
s/chunk at G=16, 2.9-5.3 at G=32 and 3.3-6.0 at G=64, i.e. 106.6 tok/s becomes 109-112, 111-114 and 111-116 tok/s
respectively (section 3). Recommended: G=32, measured at both launch-bounds settings, paired with the
shared-memory activation stage that decouples token width from register count.

2. KERNEL STRUCTURE, AS IT ACTUALLY IS

  | fact | value | source |
  |---|---|---|
  | non-TC cap | 8 | nc_grouped_tokens.hpp:17; clamp nc_kernels.cu:4021 (w1), :4113 (w2) |
  | TC cap (precedent) | 64 | nc_grouped_tokens.hpp:18; arrays nc_kernels.cu:4265, :4379, :4477 |
  | group record | 4 x 8 B pointers + 2 x int32 = 40 B | nc_kernels.cuh:291-298; independently nc_engine.cu:66 ("K x 40 = 400 B at K = 10") |
  | w1 token ids | __shared__ int32_t s_toks[8], first cnt threads | nc_kernels.cu:4023-4025 |
  | w1 accumulators | float acc[8], one per token | nc_kernels.cu:4032 |
  | w1 thread map | 128 thr = 16 groups of 8 lanes, one OUTPUT ROW per 8-lane group | nc_kernels.cu:4016-4018 |
  | w1 k stride | 8-lane group strides k-blocks by 8; n_blocks = L>>5 = 24 at L=768 | nc_kernels.cu:4028, :4033 |
  | w1 shared memory | none besides s_toks (the "0B smem" design) | nc_kernels.cu:4007, :4023 |
  | w2 thread map | 128 thr = 4 warps, 32 lanes per row, 4 rows per CTA | nc_kernels.cu:4109-4111 |
  | weight block | 1 uint4 = 32 nibbles = 32 weights + 1 E8M0 byte per 32 | nc_kernels.cu:4028-4035 |
  | activation read | 1 uint4 = 8 bf16 per (token, row, k-word) | nc_kernels.cu:4076 |
  | nibble decode on gfx906 | d_e2m1_2x_reg, register LUT 0xC8643210u | nc_kernels.cu:176-181; branch at :4062-4070 |
  | prmt decode | CUDA only, not compiled on HIP | nc_kernels.cu:4041-4061 |
  | per-weight scale apply | 8 FMUL by sc_half, one per weight, inside the decode block | nc_kernels.cu:4063-4070 (w1), :4151-4158 (w2) |
  | bf16 -> f32 on gfx906 | 3 ops per PAIR (and, shl, and), so 12 per 8 values | nc_kernels.cu:122-125 |
  | value reuse across tokens | the 8-weight decode sits OUTSIDE the token loop | nc_kernels.cu:4037-4084, :4125-4173 |
  | token-loop exit | break at cnt, so a short group costs no padding FMA | nc_kernels.cu:4075, :4163 |
  | per-token chain | 8 chained fmaf into acc[m], fixed order | nc_kernels.cu:4081-4082 |
  | cross-lane reduce | fixed xor tree 4,2,1 (w1); 16..1 (w2) | nc_kernels.cu:4090-4092, :4177 |
  | w1 output write | plain STORE to inter_out, no atomic | nc_kernels.cu:4094 |
  | w2 output combine | atomicAdd into latent_accum, one per (group, token, row) | nc_kernels.cu:4181 |
  | launch bounds | __launch_bounds__(128, 4) on both | nc_kernels.cu:4008, :4100 |

  Three structural consequences:

  F1  One decode per group, shared across the group's tokens. The decode (nc_kernels.cu:4037-4071 for w1,
      :4125-4159 for w2) is hoisted out of the token loop, so a wider group amortises it over more tokens. This is
      the whole mechanism of the gain, and it is the same mechanism the 64-token TC kernels use.
  F2  No row tiling, no shared activation. Each 8-lane group (w1) or warp (w2) owns one row and walks that row's
      weights against every token, so the same token slice is re-read I/16 times per group (w1) and the bf16->f32
      widen runs once per (row, token, k-word) instead of once per (token, k-word). Per-CTA working set is small
      enough to stay in cache (G x L x 2 B = 12 KB at G=8, 48 KB at G=32), so this is cache traffic, not DRAM
      traffic, but it is 12 integer ops per token that variant B and A3 each attack from opposite ends.
  F3  Groups are emitted from real bucket contents, never padded: count = min(max_g, bucket_remaining)
      (nc_engine.cu:3315-3316). Combined with the break at :4075 there is no fill waste at all.

3. THE COST MODEL (EST, op counts from the source above)

Unit of work = one (row, k-word) pair of 8 weights: D decode ops, then cnt x c ops where cnt is the group's ACTUAL
token count and c is the per-token cost.

  Decode D, counted from nc_kernels.cu:169-181 and :4063-4070, per 8 weights:
    8 x d_e2m1_2x_reg, each = and(nib&7), shl, shr-by-LUT, and, cvt                =  40
    8 x sign splice       = and(nib&8), shl, or                                    =  24
    8 x scale multiply by sc_half (the " * sc_half" at :4063-4070 and :4151-4158)  =   8
    d_e8m0_to_f32 and the 0.5f fold (nc_kernels.cu:4035, :169-174)                 =   3
    counted base                                                                   =  75
    same 16-op slack as before (loop and address bookkeeping per unit)             -> D = 75..91
    (Revision 3 used D = 67..83, which omitted the 8 scale multiplies from the counted base and therefore
    understated the decode. Corrected.)

  Per token c, counted from nc_kernels.cu:4076-4082 and :122-125:
    1 LDG.128 + 4 pairs x 3 ops of widen = 12 + 8 FMA + ~2 address = 23. Range c = 21..27.

  Per expert with t tokens: work = ceil(t/G) x D + t x c, and
  speedup versus G=8 = [ceil(t/8) x D + t x c] / [ceil(t/G) x D + t x c].

  At the measured chunk (t = 8192 x 10 / 512 = 160 tokens per expert per layer, EST from E=512, K=10), with the
  counted base D=75, c=23:

  | G | groups/expert | decode ops | per-token ops | total | speedup |
  |---|---|---|---|---|---|
  | 8 (today) | 20 | 1,500 | 3,680 | 5,180 | 1.00x |
  | 16 | 10 | 750 | 3,680 | 4,430 | 1.17x |
  | 32 | 5 | 375 | 3,680 | 4,055 | 1.28x |
  | 64 | 3 | 225 | 3,680 | 3,905 | 1.33x |
  | infinity | 1 | 75 | 3,680 | 3,755 | 1.38x |

  Sensitivity over the counted ranges (D = 75..91, c = 21..27), speedup:

  | t (tokens/expert) | G=16 | G=32 | G=64 | G=32 over G=16 | G=64 over G=32 |
  |---|---|---|---|---|---|
  | 20 (S=1024) | 1.11-1.15 | 1.24-1.36 | 1.24-1.36 | 1.12-1.18 | 1.00 |
  | 40 (S=2048) | 1.11-1.16 | 1.18-1.27 | 1.26-1.39 | 1.06-1.09 | 1.06-1.10 |
  | 80 (S=4096) | 1.15-1.21 | 1.22-1.33 | 1.26-1.39 | 1.06-1.09 | 1.03-1.05 |
  | 160 (chunk 8192) | 1.15-1.21 | 1.24-1.36 | 1.28-1.43 | 1.08-1.12 | 1.03-1.05 |
  | 320 (S=16384) | 1.15-1.21 | 1.24-1.36 | 1.29-1.44 | 1.08-1.12 | 1.04-1.06 |

  Asymptote at t=160 over the same ranges: 1.32-1.50, i.e. 1.38 at the counted base (75,23). Realisation at
  G=32 = speedup(32)/asymptote, computed per (D, c) corner: (75,21) 92.0%, (75,27) 93.6%, (91,21) 90.5%, (91,27)
  92.4%, so 90-94%.

  Answer to "expected gain vs the 15-20 s/chunk estimate", all arithmetic shown. Saved seconds = (stage) x
  (1 - 1/speedup); new tok/s = 106.6 x 76.85 / (76.85 - saved), because the measured 120k leg is 1134.8 s for
  14.65 chunks = 77.4 s/chunk (out/nemochonk_window_20261229_prefill_config_bundle_w1/legs_table.csv, l9a_120k;
  76.85 s/chunk is the same leg with the tail chunk excluded, the stricter figure):

  | G | speedup | s/chunk saved | new tok/s at 120k |
  |---|---|---|---|
  | 16 | 1.15-1.21 | 2.0-3.5 | 109-112 |
  | 32 | 1.24-1.36 | 2.9-5.3 | 111-114 |
  | 64 | 1.28-1.43 | 3.3-6.0 | 111-116 |

  Spot checks, reproducing Oracle's figures: 15 x (1 - 1/1.23) = 2.80 s and 20 x (1 - 1/1.36) = 5.29 s for G=32;
  15 x (1 - 1/1.27) = 3.19 s for G=64. The G=64 upper end, 20 x (1 - 1/1.43) = 6.01 s, gives
  106.6 x 76.85 / 70.84 = 115.6 tok/s, which is why the G=64 band is written as ending at 116 and not at 115. It
  does not approach 400 tok/s and must not be sold as part of that.

4. WIDTH CHOICE UNDER THE SUPER-CHUNK S-WIDE PASSES

t(S) = S x K / E = S / 51.2 tokens per expert per layer per visit. Because there is no fill waste (F3), the width
rule is set by REGISTERS and by the decode's own diminishing return, not by fill:

  | S | t(S) | G=32 over G=16 | G=64 over G=32 | recommended cap |
  |---|---|---|---|---|
  | 1024 | 20 | 1.12-1.18 | 1.00: both give 1 group (G=8's 3) | 16 |
  | 2048 | 40 | 1.06-1.09 | 1.06-1.10 | 16 |
  | 4096 | 80 | 1.06-1.09 | 1.03-1.05 | 32 |
  | 8192 (measured chunk) | 160 | 1.08-1.12 | 1.03-1.05 | 32 |
  | 16384 | 320 | 1.08-1.12 | 1.04-1.06 | 32 |

  Launch-count effect at S=16384 (revision 2 had these wrong by 2.32x: it used 70,451 routed pairs per layer
  where S x K = 163,840):

    routed pairs per layer                    = 16384 x 10                = 163,840
    groups per layer, G=8                     = 163,840 / 8               =  20,480
    groups per layer, G=32                    = 163,840 / 32              =   5,120
    batches per layer at SC_GROUP_BATCH=256 (nc_engine.cu:680)            =  80 -> 20
    batches saved per layer per super-chunk   = 80 - 20                   =      60
    kernel launches saved                     = 60 x 2 (w1 + w2, nc_kernels.cu:4702 and :4707) = 120
    memcpys saved                             = 60 x 3 (groups, tok, wt: nc_engine.cu:3605-3608) = 180
    group-table entries saved                 = 20,480 - 5,120            =  15,360
    group-table bytes saved                   = 15,360 x 40 B             = 614,400 B = 600 KiB per layer

  So one super-chunk layer's routing of its expert tables costs 120 fewer kernel launches, 180 fewer memcpys and
  600 KiB less group traffic. At the launch scale nc_lbench exists to measure (engine/src/nemochonk/hip/nc_lbench.cu:1-14)
  that is tens of milliseconds per super-chunk. Real, and still not a reason to do the work.

5. VARIANTS EVALUATED

  | id | variant | exact change | net on the MoE stage | quality | effort |
  |---|---|---|---|---|---|
  | A1 | G = 16 | cap constant, 2 arrays, 4 launch sites | 1.15-1.21x (2.0-3.5 s/chunk) | per-expert partials bit-identical (section 8) | small |
  | A2 | G = 32 | as A1 | 1.24-1.36x (2.9-5.3 s/chunk) | as A1 | small |
  | A3 | f32 activation image | read d_latent_in_f32, drop the 12-op widen | 1.7-2.1x on the per-token stream, COMPOUNDING with A2 | per-expert partials bit-identical (exact widen) | small |
  | B | LDS activation + R-row tile | stage one k-word activation slice per group in LDS, R rows share it | UNRESIZED here; removes the I/16 re-read and frees acc[G]'s registers, so it is the enabler for G=64 | as A1 | medium-large |
  | C | dp4a / fdot2 experts | v_dot4_i32_i8 or v_dot2_f32_f16 | UNRESIZED | ROUNDING CHANGE, see below | large |

  A3 arithmetic, consistent with the single op count of section 3. c = 23 nominal = 1 LDG.128 + 12 widen + 8 FMA
  + 2 address. An 8-float slice is 32 B, and gfx906's widest load is 128 bits (16 B), so the f32 form needs TWO
  loads: c_f32 = 2 + 0 widen + 8 FMA + 2 address = 12 nominal, range 10..16. 23/12 = 1.9x nominal, and over the
  ranges 21/10 = 2.1 to 27/16 = 1.69, so the honest band is 1.7-2.1x (c_f32 = c - 11 at the ends: 21-11 = 10 and
  27-11 = 16).
  (Revision 3 said "1.6-1.9x (25.4 -> 13.4)" and then "13 ops per token: 23 -> 11 = 1.9-2.3x"; both are
  withdrawn: 25.4 was above c's upper bound, 23 - 11 is 12 and not 13, and the single-load assumption was wrong.)

  A3's cost is cache residency, and it is not free. At G=8 one w1 CTA reads 8 tokens x 768 values: 12 KB as bf16,
  which fits a 16 KB L1, but 24 KB as f32, which does not. Across a group at G=16 the same slice is 24 KB bf16 and
  48 KB f32, and all of that group's w1 CTAs read it, so the redundant reads are L2 hits in either format (Radeon
  VII L2 = 4 MB per die, vendor spec, not measured on this box). The instruction saving is therefore paid for with
  L1 misses and L2 bandwidth; measure the two against each other rather than assuming. Also unconfirmed: that the
  f32 image is written before the first expert batch on every path (chunk-major, super-chunk deferred, peer).

  B is deliberately left unsized, like C. The reason it is the structural fix is concrete even without a number:
  it moves the activation slice into LDS so acc[G] no longer has to cover a whole token group, which is the only
  route to G=64 without the 1-CTA/SIMD floor of section 6. Its template already exists in the RDNA2 kernel
  (ncx_expert_grouped_hip.inc:673-760). Sizing it needs the step-0 timer first.

  C is listed to be excluded. gfx906 does have the instructions (llvm-mc -mcpu=gfx906 assembles v_dot4_i32_i8 and
  v_dot2_f32_f16; v_mfma_* is refused), but both take int8 or f16 operands, so either the activation or the E2M1
  weight plus E8M0 scale must be re-quantised. That breaks "exact math only" and is out of scope.

6. VRAM, SCRATCH, REGISTERS, OCCUPANCY

  | item | effect of wider G |
  |---|---|
  | d_moe_inter | none; sized Tmax x K x I (nc_engine.cu:5692), independent of G |
  | group table | SHRINKS: 15,360 fewer entries x 40 B = 600 KiB per layer at S=16384 (section 4) |
  | s_toks | 8 -> G ints per CTA: 32 B -> 128 B at G=32; s_toks[64] is the existing TC precedent (nc_kernels.cu:4265) |
  | acc | G floats per thread: 8 -> 16 -> 32 -> 64 VGPRs |
  | occupancy | see the table below |
  | LDS for B | one k-word activation slice per group = G x 32 bf16 = G x 64 B (2 KB at G=32), not a G x L tile (48 KB at G=32) |

  Occupancy is the real cost. gfx906 gives 256 VGPRs per lane and one wave64 is 2 CUDA warps under the shim
  (strata_hip.h:1-13), so the VGPR budget per lane is 256 / (CTAs per SIMD x 2):

  | launch bounds | CTAs/SIMD | vgpr/lane available | acc[G] needs | verdict |
  |---|---|---|---|---|
  | (128, 4) today | 4 | 32 | acc[8] = 8, total ~34 | already at the edge |
  | (128, 2) | 2 | 64 | acc[16] ~ 50 | fits: G=16 at HALF the occupancy |
  | (128, 1) | 1 | 128 | acc[32] ~ 70 | fits: G=32 at ONE QUARTER |
  | (128, 1) | 1 | 128 | acc[64] ~ 100 | fits: G=64 also 1 CTA/SIMD, same as G=32 |

  So G=16 costs half the current occupancy, and G=32 costs three quarters of it. G=64 costs no additional
  occupancy over G=32, because both already sit at the 1 CTA/SIMD floor; its extra 32 registers are affordable only
  because nothing further can be given up. Actual VGPR and spill counts for the current kernel are unconfirmed: no
  object on disk for this tree carries its metadata (the only nc_kernels.cu.o found is
  out/audit_hiprepair_20261224, and objdump exposes no amdhsa code object metadata for it). The kernel is
  latency-bound on the activation LDG, so occupancy loss can eat the ALU gain, which is the single largest risk.

7. IMPLEMENTATION OUTLINE

  Step 0, measure. The MoE stage has never been timed on its own; 15-20 s/chunk is EST. A1 STRATA_NC_STREAM_STATS
  is committed (978ef768ae) but does not split the expert stage, so add one event pair around the two launches per
  layer (summed per chunk) before changing any kernel. Without that denominator the 1.24-1.36x cannot be checked.

  Step 1, A3 (f32 activation image), independently shippable and the largest per-line gain:
    - nc_kernels.cu:4008-4013 (w1) and :4100-4106 (w2): take a const float* activation pointer.
    - nc_kernels.cu:4076 and :4164: two float4 loads instead of the one uint4 bf16 load; delete the four
      nc_bf162_to_f32x2_dev calls at :4077-4080 and :4165-4168.
    - nc_kernels.cuh:300-315: signature.
    - launch sites (all four): nc_engine.cu:3537 (peer), :3628 (super-chunk route), :3891 (chunk-major
      grouped), :3984 (cold staged). Pass g.d_latent_in_f32, allocated at nc_engine.cu:5688 and filled by
      nc_bf16_to_f32 at :2967.
    - peer path risk: peer.d_latent_in is allocated at nc_engine.cu:6309 and read by the peer launches at :3531, so
      peer.d_latent_in_f32 must be allocated and filled on the peer device too.

  Step 2, A2 (width). Two arrays, two launch bounds, four launch sites plus their cap variables:
    - nc_grouped_tokens.hpp:17: non_tc 8 -> 32 (keep a 16 tier if the measurement wants it).
    - nc_kernels.cu:4023 s_toks[8] -> [G]; :4032 acc[8] -> [G]; :4021 clamp; :4033 k-block stride (unchanged, it
      is the stride, not a bound); :4074 and :4087 token-loop and epilogue bounds; :4120 acc[8] -> [G]; :4113
      clamp; :4162 and :4175 bounds; :4121 w2 k-block stride (unchanged). Note :4035 is the scale multiply, NOT a
      loop bound.
    - nc_kernels.cu:4008 and :4100: __launch_bounds__(128, 4) -> (128, 2) for G=16, (128, 1) for G=32. Measure
      both, per section 6.
    - nc_engine.cu:3271-3273 (base_gpu_g, max_gpu_g, max_peer_g), :3278 (super-chunk gcap, guarded at :3277),
      :3686 and :3690 (cold_grp plan, max_cg), :3907 and :3909 (chunk-major cold_grp, max_cg).
    - leave alone: the K-quant branches NcMxfp4GroupedPlan{(L > 1024) ? 4 : 8, false} at :3686 and :3907, because
      they feed nc_kquant_kernels.cu, whose two 8-token loops are at :1229-1230 (w1) and :1323-1324 (w2); the CPU
      pool (nc_cpu_mxfp4.hpp:40-42, the 8-token split at nc_engine.cu:3370); and the group record
      (nc_kernels.cuh:291-298), which already carries count as int32.
    - the TC kernels are untouched (nc_kernels.cu:4249-4700) and stay selected by nc_plan_mxfp4_grouped
      (nc_grouped_tokens.hpp:28-32), which is false on HIP anyway (nc_kernels.cu:4687).

  Step 3, B (LDS activation + R-row tile), only if step 0 shows the stage near 15-20 s/chunk and A3+A2 have
  landed. Take the ncx RDNA2 shape (ncx_expert_grouped_hip.inc:673-760) as the template: one k-word activation
  slice in LDS per group (G x 64 B), R in {8,16} rows per 8-lane group, 4-8 accumulators per thread, and keep the
  per-token fmaf order of nc_kernels.cu:4081-4082 so the per-expert partial equality of section 8 still holds.

8. EXACTNESS AND QUALITY

  Proven invariant at any G (each step from source):
    1. A token belongs to exactly one group of an expert: groups are contiguous slices of that expert's bucket
       (nc_engine.cu:3315-3316, bucket loop at :3315-3329), so tokens are partitioned, never duplicated.
    2. Within a group a token's contributions are its own acc[m] only: the token loop iterates m and each
       iteration touches acc[m] alone (nc_kernels.cu:4074-4083, :4162-4171).
    3. acc[m] accumulates over the same k-block sequence in the same order at any G: the stride is 8 (w1, :4033)
       or 32 (w2, :4121), the 8 chained fmaf are textually identical (:4081-4082), and the cross-lane reduce is a
       fixed xor tree (:4090-4092, :4177).
    4. The epilogue writes to the ABSOLUTE token row, not to a slot inside the group (grp.tok_offset + m at :4094
       for w1's plain store; group_tok_ids[grp.tok_offset + m] at :4179 for w2's atomicAdd), so a token's output
       address does not depend on grouping.
    5. The number of atomicAdds to latent_accum[tok*L + row] is K (one per expert that routed the token),
       identical at G=8 and G=64; a wider group never merges two partials for the same address. w1 adds no atomics
       at all: it stores to inter_out (:4094).

  Therefore the per-expert partial contribution to latent_accum (inter_out for w1, s x wt for w2, at :4094 and
  :4181) is bit-identical at every width. That is the exact claim, and it is the one to gate.

  NOT invariant: the ORDER in which the K experts' float atomicAdds reach latent_accum[tok*L + row]. G changes the
  number of groups per expert, hence grid.y (nc_kernels.cu:4701 and :4707 launch g1 and g2 with n_groups in y),
  hence the block scheduling, so two different experts' partials for the same address can interleave differently.
  Float atomicAdd is not associative, so the SUM can differ in the last bits. Revision 2's "bit-exact at every
  width" was an overclaim and is withdrawn.

  This nondeterminism is pre-existing: the K atomicAdds are already unordered at G=8, so baseline-against-baseline
  runs may differ too. The gate must therefore be:
    (a) per-expert partial equality, which the argument above proves and the test must show with max abs diff == 0
        on inter_out and on s x wt;
    (b) a baseline warm-sha reproducibility check FIRST, per rule 55, to establish the existing run-to-run spread.
        If baseline-vs-baseline already differs, a token-sha equality gate against the G=8 binary is not a valid
        requirement and the comparison must be a cos/KL/tokens gate like the TC path's (nc_unit_test.cpp:1854).

  No rounding change is introduced by A1/A2/A3: same E2M1 decode, same E8M0 scale, same widen (exact), same
  products, same per-token chain. The standing "any rounding change needs operator sign-off" rule therefore does
  not apply; what applies is the reproducibility discipline of (b).

9. INTERACTION WITH THE QWEN3.8-DERIVED GROUPED GEMM (width > 8)

  Not reachable on this card, so nothing there can be reused directly:
    - hip_grouped_arch_gen() returns 12, 11, 10 or -1; gfx906 falls to -1
      (engine/src/nemochonk/ncx/ncx_expert_grouped_hip.inc:70-86).
    - the grouped entry then returns false for any gen outside {10,11,12}
      (engine/src/nemochonk/ncx/ncx_expert_grouped.inc:303).
    - the width>8 machinery there is wave32 INT8 WMMA (NCX_HAVE_WMMA at ncx_expert_grouped_hip.inc:88) or the
      RDNA2 fdot2 path (:673-760), and the arch table has no gfx906/GFX9 case (ncx_arch.hpp:333-350; the RDNA2 case
      is :333).
    - the two engines are separate binaries: nc_engine.cu and nc_main.cpp contain zero ncx references, and ncx is a
      separate target (engine/src/nemochonk/CMakeLists.txt:268).

  What IS reusable is the design, and it agrees with this note:
    - Bucketing by expert into 16/32/64-pair work items (k_group_pairs_bucket_hip,
      ncx_expert_grouped_hip.inc:20-68, buckets at :46-62) is the same "amortise the decode over more pairs"
      mechanism, already shipped and already above width 8.
    - Its bucket ceilings (<=16, 17..32, >32 split in 64s) independently put the knee at 32, matching section 3's
      90-94% realisation of the asymptote at G=32.
    - k_expert_w1_r2 (ncx_expert_grouped_hip.inc:673-760) is variant B already written: 16 tokens x 64 rows,
      activations in 24.8 KB LDS (:683), weights decoded to LDS once per 64 rows, 4 accumulators per thread,
      declared zero-spill. That is the shape that lets a wide token group exist without acc[G] in registers, and it
      is the closest shipped proof the shape works on an AMD non-WMMA card.

10. TEST AND PARITY PLAN (reuse; nothing new is needed for steps 1-2)

  | gate | what it proves | where |
  |---|---|---|
  | per-expert partial equality, G=8 vs G=32, same inputs | section 8's invariant claim | clone the existing 8-vs-64 template at nc_unit_test.cpp:1712-1855 (reference groups built in 8-token slices at :1767; the CUDA-only skip is :1713; the cos gate is :1854); require max abs diff == 0 on inter_out and on s x wt, not cos > 0.999 |
  | baseline warm-sha reproducibility | establishes the existing atomic-order spread before any sha gate is proposed | two same-boot warm runs of the G=8 binary, per rule 55 |
  | 5-token GPU vs CPU MXFP4 | decode and products unchanged | nc_unit_test.cpp:383-452 (cos > 0.999999 at :451) |
  | w1 non-multiple-of-16 tail | CTA tail logic at the new G | nc_unit_test.cpp:1272-1365 (inter_dim = 100, kernel call at :1347, gate at :1364) |
  | plan constants | caller cap agrees with kernel arrays | engine/tests/nemochonk/test_host_expert_budget.cpp:446-468 (the CHECK(8)s at :451 and :466 move with the constant) |
  | plan unit test in the binary | same | nc_unit_test.cpp:1367-1382 (registered at :3151) |
  | no token dropped | every id present above 8 | add a case with grp.count in {9,16,17,32,33} asserting each token appears in the output; today the kernel silently drops past 8 (nc_kernels.cu:4021) |
  | A3 partial equality | the f32 image equals the widened bf16 | same harness, f32 buffer filled by nc_bf16_to_f32, expect diff == 0 |
  | end to end | tokens and KL within the baseline spread | existing window scripts; cos/KL/tokens like the TC path, not a sha, unless the baseline check above shows a stable sha |

11. MEASUREMENT PROTOCOL

  Unchanged regime: 8k/16k A/B pairs inside one boot, 120k confirmation only if the 16k leg clears its bar,
  STRATA_NC_STREAM_STATS=1 on every leg, same-boot pairs, resident pins held (--vram-experts-gb /
  --host-experts-gb), promote 3, scope 22G, chunk 8192, ctx 262144, memory columns reported every leg. Reuse the
  existing window harness rather than writing a new one
  (out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/: run_boot.sh,
  run_leg.sh, run_stop.sh, run_gpu_sampler.py, slice_stream_stats.py, build_legs_table_w2.py, analyze_gpu.py).

  | leg | config | purpose |
  |---|---|---|
  | wide_a_8k_control | G=8, A3 off | same-boot baseline |
  | wide_a2_8k_control_repeat | G=8, A3 off | the rule-55 baseline reproducibility check |
  | wide_b_8k_f32 | G=8, A3 on | A3 alone |
  | wide_c_8k_g32 | G=32, A3 off | width alone, isolates the occupancy question of section 6 |
  | wide_d_8k_g32_f32 | G=32, A3 on | the bundle |
  | wide_e_16k_g32_f32 | G=32, A3 on | usual 16k confirmation |
  | wide_f_16k_g64_f32 | G=64, A3 on | tests section 6's claim that G=64 costs no extra occupancy over G=32 |
  | wide_g_120k | best of the above | the number against 106.6 tok/s |

  Success, fixed in advance: width alone >= 1.24x on the isolated stage timer at G=32 (section 3's floor over the
  counted ranges); A3 alone >= 1.7x on the same timer (section 5's floor); the bundle >= 111 tok/s at 120k. 400
  tok/s is not reachable from this change and the report must say so.

12. WHAT THIS OVERTURNS IN THE PRIOR RECORDS

  | prior claim | finding |
  |---|---|
  | journal/nemochonk_prefill_compute_track_design_20261229.md row (d) "1.3-1.8x on the MoE stage" | directionally right for G=32-64 but high at the top: this note's estimate is 1.24-1.36x at G=32 and 1.28-1.43x at G=64. Its mechanism, "weight re-reads ~20x/layer/chunk", also has the wrong unit: 20 is groups per EXPERT per layer at G=8 (10,240 groups per layer, EST), and what is amortised is the 8-weight DECODE, not the weight read |
  | same row (d) "neutral if per-token accumulation order preserved" | correct for per-expert partials, but incomplete: the K experts' atomicAdd interleaving is not preserved (section 8) and is nondeterministic in the baseline already |
  | same row (e) "dp4a ... neutral if E2M1 exact ints" | not neutral. gfx906 has v_dot4_i32_i8 and v_dot2_f32_f16 (assembler-verified) but both need a re-quantised operand, so a dp4a/fdot2 expert path is a rounding change |
  | same section 4 Q8 "is the 8-token cap hard or a tuning choice?" | hard array bound with a silent clamp (nc_kernels.cu:4019-4021, :4112-4113) and a test asserting the 8 (test_host_expert_budget.cpp:451, :466) |
  | same rank 2 "MoE grouped 15-20 s/chunk" | still EST with no timer behind it, and it is the denominator for every speedup here. Step 0 exists to replace it |

13. RISKS

  | risk | severity | mitigation |
  |---|---|---|
  | occupancy loss (4 -> 2 -> 1 CTAs/SIMD) eats the ALU gain, because the kernel is LDG-latency bound | high | measure G=8/G=32 at both launch-bounds settings in one boot (wide_c); if it eats the gain, go to variant B before raising G |
  | register spills at acc[32]/acc[64] turn the win into a loss | high | build with AMDGPU verbose stats and read the spill count; the 1.32-1.50 asymptote is not worth a single spill |
  | the f32 image is not filled on some path (peer, super-chunk deferred, cold) | high, silent wrong results | A3 behind a flag; every path in the parity test, not on paper; the partial-equality gate of section 10 |
  | token sha is demanded as the acceptance gate while the baseline itself is not sha-stable | medium | wide_a2 establishes the baseline spread first; use cos/KL/tokens if the baseline moves |
  | G=64 adopted because "wider is better" | medium | section 3 caps the whole prize at 1.32-1.50 asymptote and section 6 shows G=64 buys 1.03-1.05x over G=32 at no extra occupancy; decide on measurement |
  | the 15-20 s/chunk denominator is wrong | medium | step 0 first; section 15 shows the instruction mix and the estimate are 4.4-5.9x apart |
  | K-quant expert models would silently keep the old cap | low | excluded on purpose (section 7); state it in the commit message |

14. OPEN QUESTIONS FOR ORACLE

  Q1  The instruction mix in section 3 and the 15-20 s/chunk estimate are 4.4-5.9x apart (arithmetic in section
      15). Either the estimate is pessimistic or something this note cannot see dominates (spills beyond my
      register estimate, the atomic epilogue, launch/tail effects, or streamed-expert stalls counted into the
      stage). Should step 0 be a rocprof capture rather than the event pair I propose?
  Q2  Is G=32 at 1 CTA/SIMD acceptable when it gives up three quarters of the occupancy, or should G=16 at half be
      the shipped cap until variant B arrives?
  Q3  Should A3 (f32 activation image) be its own commit ahead of any width change, given it is the largest
      per-line gain and touches no group logic?
  Q4  Does G=32 need an S-gate at all, given fill waste is zero (F3) and section 4's marginal gains only argue for a
      FLAT cap of 32? Confirm, so section 7 step 2 does not carry a gate nobody needs.
  Q5  Should variant B be this note's step 3 or its own design note? It changes LDS shape and occupancy, which is a
      different review than a constant bump, and it is still unsized.
  Q6  Should the K-quant expert path be widened for symmetry in a later change? This note recommends leaving it out
      because both of its token loops are fixed at 8 (nc_kquant_kernels.cu:1229-1230, :1323-1324).
  Q7  Is the per-expert group-count histogram at chunk 8192 already recorded (the super-chunk lane's D(S) work), or
      does it need its own leg? It is the only measurement that would tighten section 3's t = 160.
  Q8  Given section 8, is per-expert partial equality plus a baseline spread the right acceptance gate, or does the
      operator want a deterministic accumulation (a fixed per-expert reduction instead of atomicAdd) as its own
      change?

15. EFFORT, ORDER, AND THE UNRESOLVED FLOPS DISCREPANCY

  | step | files | size | gate |
  |---|---|---|---|
  | 0 stage timer | nc_engine.cu (2 event pairs) + A1 printer | small | baseline MoE s/chunk |
  | 1 A3 | nc_kernels.cu, nc_kernels.cuh, nc_engine.cu (4 launch sites + peer alloc), 1 test | small | partial equality + stage timer |
  | 2 A2 | nc_grouped_tokens.hpp, nc_kernels.cu (2 kernels), nc_engine.cu (4 sites), 2 tests | small-medium | partial equality + 8k/16k, then 120k |
  | 3 B | nc_kernels.cu (2 kernels re-shaped), occupancy retune | large | same protocol + spill counts |

  No VRAM change, no context change, no I/O change, no CPU-pool change in steps 0-2.

  The FLOPS discrepancy. Section 3's nominal G=32 mix is 1,280 FMA of 4,055 ops = 31.6% density (per token it is
  8 of 23 = 34.8%; the 31.6% figure is the whole-group one and is the one used here):
    routed MoE compute per chunk  = 28 layers x 8192 tok x 10 experts x 2 x 2 x 768 x 4096 = 28.8 TFLOP
    both cards work CONCURRENTLY on a chunk (14 MoE layers each), so the relevant peak is the PAIR:
      2 x 13.4 = 26.8 TFLOPS FP32
    at 31.6% density: 26.8 x 0.316 =        8.46 TFLOPS
    time if density were the only limit  = 28.8 / 8.46  =   3.40 s/chunk
    accepted estimate                                       15-20 s/chunk
    unexplained gap                                         15/3.40 = 4.4x  to  20/3.40 = 5.9x

  So the gap is 4.4-5.9x. That is far larger than anything this design can win, which makes step 0 the
  highest-value item in this note: until it lands, every multiplier here rests on an unmeasured denominator.
