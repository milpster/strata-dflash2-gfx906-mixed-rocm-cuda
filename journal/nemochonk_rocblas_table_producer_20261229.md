NemoChonk rocBLAS tuning table producer (tools/hip/tune_rocblas.cpp) - 2026-12-29

REVIEW ROUND 2 - Oracle defects 1-4 applied, in place. Not staged, not committed.

SCOPE
  tools/hip/tune_rocblas.cpp  (extended; existing STRATA_ROCBLAS_TUNING_V1 f16o path unchanged)
  journal/nemochonk_rocblas_table_producer_20261229.md (this record)
  No engine source touched. No table shipped. No boot, prod 8009 untouched.

DEFECT 1 (BLOCKING) - no call site on this model. FIXED by disclosure, not by hooking KQ.
  Fact: nc_arch_policy.cuh marks gfx900/902/904/906 as bf16_tc=false, fp32_prefill=true. The BF16 dense
    cache is skipped for those devices (nc_engine.cu:6008 "if (!g.has_bf16_tc) continue;").
  Consequence: every quantized dense linear goes nc_kquant_linear / nc_kquant_linear_f32
    (nc_kquant_kernels.cu:1445, :1588) which call cublasGemmEx directly and never call nc_tuning::launch.
    The hook exists only in nc_bf16_linear / nc_bf16_linear_f32 (nc_kernels.cu:1072,1090,1110,1147,1164,1181)
    which require BF16 or FP8 weights or a cached W.bf16.
  So on this box the producer writes rows that the running tuple (Q4_K_Q8 denses, gfx906, fp32_prefill)
    never reads. Hooking KQ is a separate change, dispatched by the Orchestrator.
  Applied: the tool now prints a scope note (--help, tuning run, --nc-check) and the table file carries the
    same note in its comment header; nothing claims KQ coverage.
  Exact KQ cublasGemmEx sites (line numbers at HEAD 7c720a12aa, before the parallel KQ-hook lane touched the
    file; geometry N, M, K, lda=K, ldb=K, ldc=N):
    1473 nc_kquant_linear     F16 weights, fp32_prefill -> f32     (w_f32, a_f32, c_f32)
    1482 nc_kquant_linear     F16 weights, no fp32_prefill -> f16
    1503 nc_kquant_linear     F32 weights, fp32 path -> f32
    1549 nc_kquant_linear     quantized, bf16_tc -> bf16
    1558 nc_kquant_linear     quantized, fp32_pf -> f32 (the gfx906 site, KQ_lin=393 per boot log)
    1568 nc_kquant_linear     quantized, no bf16_tc/fp32_pf -> f16
    1603 nc_kquant_linear_f32 F16 weights, fp32_pf -> f32 (C is FP32)
    1610 nc_kquant_linear_f32 F16 weights, no fp32_pf -> f16_f32
    1629 nc_kquant_linear_f32 F32 weights -> f32
    1674 nc_kquant_linear_f32 quantized, bf16_tc -> bf16_f32
    1682 nc_kquant_linear_f32 quantized, fp32_pf -> f32 (the gfx906 f32 C site)
    1690 nc_kquant_linear_f32 quantized, no bf16_tc/fp32_pf -> f16_f32
  Same key space: M = tokens/rows, N = W.N, K = W.K, lda = ldb = K, ldc = N. So the rows a KQ hook would
    need are exactly the rows this producer already writes; only the launch site is missing.

DEFECT 2 - GDP fused_in shape wrong, mode 5 and DSA mode 4 missing. FIXED.
  nc_engine.cu:2147-2165 items6 = attn_q dq, attn_k dk, attn_v dv, attn_gate dg, ssm_alpha dd, ssm_beta db.
  nc_config.hpp:111-114 with ssm.group_count 24, state_size 128, time_step_rank 24, inner_size 1536
    -> v_head_dim 64: dq = 3072, dk = 9216, dv = 4608, dg = 1536, dd = 24, db = 72.
  mode 6 = 3072+9216+4608+1536+24+72 = 18528   (was already 18528 in the list, now sourced)
  mode 5 = 3072+9216+1536+24+72      = 13920   (added)
  mode 4 = attn_q 4096 + attn_k 256 + indexer.attn_k 128 + indexer.proj 4 = 4484 (added)
  DSA mode 5 = 4096+256+256+128+4 = 4740 (was present, now sourced)
  Independent confirmation from the real GGUF (NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL):
    blk.0.attn_k.weight [3072, 9216] -> dk 9216; blk.0.attn_v.weight [3072, 4608] -> dv 4608;
    blk.0.attn_gate.weight [3072, 1536] -> dg 1536; blk.0.ssm_alpha.weight [3072, 24] -> dd 24;
    blk.0.ssm_beta.weight [3072, 72] -> db 72; blk.0.ssm_conv1d.weight [4, 16896] = dq+dk+dv.
  The list also now carries the mode-0 GDP legs (attn_q 3072, attn_k 9216, attn_v 4608, attn_gate 1536,
    ssm_alpha 24, ssm_beta 72) so a non-stacked checkpoint still has rows.

DEFECT 3 - token buckets missed the measured chunk. FIXED.
  Default --nc-tokens is now 256,1024,4096,8192. 8192 is the chunk the forward actually runs
    (boot log: chunk=8192; 120k leg = 120005 tokens = 14 full chunks of 8192 + 5317).
  --nc-tokens can still add 5317 or any other M explicitly (--nc-shape too).
  Documented limit: exact-key matching means the partial tail (M = 5317 at 120005, and any other
    non-multiple chunk remainder) has no row unless it is measured and written; it runs the default kernel.
    The tool prints this in --help and in the table header.

DEFECT 4 - record overclaimed the measurement. FIXED by stating the intent.
  nc_tune_key has no neighbour-token acceptance probe (unlike the f16o path's s.t-1/-37/-63/half+1 test).
    That is deliberate: the NemoChonk row key is exact on all seven fields and the loader does no bucketing
    (nc_rocblas_tuning.hpp find_row, exact compare), so a solution is only ever used at the M it was measured
    at. A solution that would refuse a smaller M is therefore harmless: it is never asked to run one.
  Every tuned row still requires: measured faster than the default pick by >= --min-gain (1.05),
    and output within tolerance (rel_l2 <= 1e-4 and max_abs <= 1e-3*max|ref| for FP32 outs;
    rel_l2 <= 2e-3 and max_abs <= 4 ulp for bf16/f16 outs) against the default kernel's own output.

OPTIONS (NemoChonk mode; any of these switches the tool off the f16o path)
  --nemochonk-out PATH (alias --nemochonk)  write STRATA_NC_ROCBLAS_TUNING_V1 table
  --nc-shape DTYPE,M,N,K                    add one key; repeatable
  --nc-tokens T1,T2,...                     token buckets (default 256,1024,4096,8192)
  --nc-check PATH (alias --nc-replay)       replay, compare tuned vs default max abs diff per key
  --nc-list                                 print the keys and exit (no GPU)
  --min-gain 1.05                           tuned row only if default/best >= min_gain
  dtypes: f32 bf16 bf16_f32 f16 f16_f32; compute FP32.

FORMAT (matches engine/src/nemochonk/nc_rocblas_tuning.hpp parser)
  header: STRATA_NC_ROCBLAS_TUNING_V1 <arch> <rocblas_get_version_string()> <canonical librocblas.so path>
  rows:   <dtype> <m> <n> <k> <lda> <ldb> <ldc> <solution|default>
  m,n are the caller's M,N; rocBLAS receives m=N, n=M, k=K, lda=ldb=K, ldc=N.
  library path from /proc/self/maps, weakly_canonical (same rule as the loader).
  duplicate keys rejected by --nc-check's parser, as the engine loader does.

BUILT-IN KEY COUNT
  5 dtypes x 23 shapes x 4 token buckets = 460 keys (--nc-list prints them; no GPU needed).

API CITATIONS (ROCm 6.1.0 headers, checked before coding)
  rocblas_gemm_ex_get_solutions: /opt/rocm-6.1.0/include/rocblas/internal/rocblas-beta.h:146
    (beta, deprecated; ROCBLAS_BETA_FEATURES_API already defined at the top of tune_rocblas.cpp)
  rocblas_gemm_algo_solution_index / _standard: .../rocblas-types.h:275-276
  solution_index doc: .../rocblas-functions.h:16857-16859
  rocblas_get_version_string gives the version field; no new link dependency.

COMPILE RESULT (this box, ROCm 6.1.0 userspace)
  clang++ -x hip --offload-arch=gfx906 --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15
    -isystem /opt/rocm-6.1.0/include -I/opt/rocm-6.1.0/include -Wall -Wextra -c tools/hip/tune_rocblas.cpp
    -> exit 0. Only warnings: rocblas_gemm_ex_get_solutions deprecated (the pre-existing f16o call and the
       new NemoChonk call). No other diagnostic.
  Link: -L/opt/rocm-6.1.0/lib -lrocblas -lamdhip64 -> exit 0.
  --nc-list under LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib -> 460 keys,
    shapes/counts as intended (4740, 4484, 4096, 256, 128, 4, 512, 3072x4096, 18528, 13920, 3072, 9216,
    4608, 1536, 24, 72, 3072x1536, 768, 3072x768, 12288, 3072x12288, 262144, 3072x6144).
  --help prints the scope note and the exact-key limit. No GPU touched by --nc-list.

NOT RUN
  No GPU execution, no table generated, no measurement, no engine boot, prod 8009 untouched.
  --nc-check parity gate not run (needs a GPU and a generated table).
  No CMake target build (tune_rocblas target is not configured in this tree; compiled directly as above).
  Not verified: whether a KQ hook would need different keys (same geometry is stated from source, not measured).

CONCURRENT LANE NOTE
  While this round ran, another lane already edited engine/src/nemochonk/nc_kquant_kernels.cu with
  nc_tuning::launch calls (12 added, uncommitted, outside this task's write scope). If that lands, the
  DEFECT 1 limitation above stops applying: the same keys would then reach the f32/f16 KQ sites. Not verified
  from that lane's work, which this task did not review or touch.

STATUS
  Defects 1-4 applied. Held for Oracle re-review; nothing staged or committed.
