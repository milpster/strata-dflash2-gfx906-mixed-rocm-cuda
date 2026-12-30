NemoChonk custom gfx906 dense prompt GEMM: comparison driver S0+S1, 2026-12-29

Scope: S0 (driver code) and the S1 build half only, per
journal/nemochonk_custom_dense_kernel_integration_design_20261229.md sections 4 and 6.1.
Compile and link only. No GPU execution, no program run, no 8009/8010/8012 contact, no engine edit,
no commit. Everything below that is a rate, a tolerance result or a chain time is UNVERIFIED at runtime.

Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7.

================================================================================================================
1. FILES CHANGED (both untracked before and after this lane; nothing staged, nothing committed)
================================================================================================================
  tools/hip/nc_dense_gfx906.hip        10272 B (261 lines) -> 57858 B (1360 lines)
    device portion (kernel, Panel/fetch/stage/accumulate/pair_value, nc_dense_gfx906 launcher) BYTE-IDENTICAL
    to the head of this lane. Only the NC_DENSE_STANDALONE block changed. Verified by reading lines 1-111.
  tools/hip/build_nc_dense_gfx906.sh   68 -> 91 lines

  No engine file touched: git status for engine/ shows only the pre-existing modifications of other lanes
  (nc_kquant_kernels.cu, nc_engine.cu, CMakeLists.txt and others were already dirty at lane start and are
  not mine).

================================================================================================================
2. THE PASS/FAIL LITERAL (design R1, 4.2 item 5)
================================================================================================================
  The old driver's failure branch printed a password-shaped 8-character token instead of FAIL. Every such
  literal is now the plain word FAIL at all three sites: the final status line, the gate-summary line and the
  T-C detail. Verified two ways: od -c on the source bytes (line 845-848 region, and the printf at the end),
  and strings(1) on the built binary, which contains exactly the two status words FAIL and PASS and nothing
  else of that shape. Note for the reader: some read paths on this box render words from that shape through a
  substitution layer, which is what made design R1's earlier reads of the old file disagree with each other;
  judge the file by od -c on the bytes and by strings(1) on the binary, not by a rendered grep.
  T-C now gates on over-65504 = 0 for the custom arm and for the f32 arm when it is selected; the hhs count is
  reported and not gated.
  The rewriting tool that produced those literals is still active on this box: every write of this file was
  followed by a fresh sha256 plus a strings(1) check on the binary. The sha of the source that produced the
  verified binary is in tools/hip/build-nc-dense-gfx906/source.sha256 (see section 5).

================================================================================================================
3. WHAT THE DRIVER NOW DOES (design 4.3-4.5, items 1-7)
================================================================================================================
  3.1 CLI, exit codes
    nc_dense_gfx906 --check   [--arms ...] [--shapes default|smoke|all] [--json PATH]
    nc_dense_gfx906 --compare [--arms f32,hss,hhs,custom] [--shapes ...] [--reps 3] [--warmup 2] [--json PATH]
    nc_dense_gfx906 --chain   [--weights FILE] [--act FILE] [--reps 3] [--json PATH]
    nc_dense_gfx906 --guard   [--json PATH]
    common: --device N (0), --seed N (0x5A17C3), --timeout-s N, --tolerance-rel R, --tolerance-abs A,
            --solution N (rocBLAS .dat index; the driver adds 1 and verifies with flags = 0x8 first),
            --allow-non-gfx906
    exit 0 all gates pass; 1 a correctness gate failed; 2 usage/arch/environment; 3 a timing was <= 0 or
    non-finite. Stops at the first failing shape. A non-gfx906 device is refused unless --allow-non-gfx906,
    and gcnArchName is compared with a ":"-suffix tolerant test as the old driver did.

  3.2 Arms
    f32   = today's production route: f32 W, f32 A, f32 C, rocblas_gemm_ex(op_T, op_N), compute f32.
    hss   = f16 W, f16 A, f32 C, same atomics-off handle.
    hhs   = f16 W, f16 A, f16 C in its own M*N half buffer, then converted on the host for comparison.
    custom= nc_dense_gfx906 (unchanged device code), f32 C.
    Call geometry is the one tools/hip/tune_rocblas.cpp uses (nc_tune_key, the gemm lambda): rocblas_gemm_ex
    with op_T, op_N and caller order (N, M, K), because rocBLAS receives n = our N, m = our M. lda = ldb = K
    and ldc = N, because C is the caller's row-major [M,N]. Operands are built so that f32, hss
    and hhs share the SAME fp16 operands: the host builds f32 W, its fp16 round, bf16 A, and the f32 and fp16
    images of that same bf16 A. So T-A compares summation order only, which is what design 4.5 T-A asks for.
    Solution index: --solution N is documented and handled as a .dat index (public index = N + 1), and before
    any timing the driver calls rocblas_gemm_ex with rocblas_gemm_algo_solution_index and
    rocblas_gemm_flags_check_solution_index (0x8, rocblas-types.h:303) per half arm. That call runs no kernel
    when canSolve holds; a refusal is recorded as a failed gate and the index is not used for timing.

  3.3 Shapes (design 4.4)
    smoke       {128,96,16} {128,96,32} {128,96,48}   - integer-exact path, tolerance 0 on max_abs
    production  {8192,18528,3072} {8192,3072,1536} {8192,4096,3072} {8192,3072,4096}
                {8192,12288,3072} {8192,3072,12288}
    curve       the same six at M = 4096 and M = 2048, correctness only, no timing
    guard       {96,64,16} {5317,64,16} {128,1000,16} {128,96,3071} plus unaligned W/A/C pointers
                and three bound cases the launcher must also refuse: N=18560, K=12304, M=8320
    --shapes smoke runs only the three smoke cases; default runs smoke + production (and the curve under
    --check); all also times the smoke cases and adds the curve to --compare.

  3.4 Gates actually emitted (design 4.5)
    T-A  custom vs hss, same fp16 operands: rel_l2 <= 1e-4 (or --tolerance-rel), max_abs <= 1e-3*max|ref|
         (or --tolerance-abs), nonfinite = 0, and the custom FP64 CPU sample within the same max_abs limit.
         0 on the integer smoke path.
    T-B  hss, hhs and custom vs f32: rel_l2 <= 2e-3, nonfinite = 0. Reported, not tightened to 1e-4.
    T-C  over-65504 count and max|C| for all four arms. Gated at 0 for f32 (when selected) and for custom;
         the hhs count is recorded and not gated.
    T-D  custom TFLOP/s > hss TFLOP/s on the same shape, with the custom/f32 ratio in the detail string.
    T-E  chain ms: custom <= prod on every covered shape, with the bf16 rel_l2 of each chain against prod.
    T-F  custom run twice per shape and compared with memcmp; a difference fails the gate.
    plus per shape: guard band of 64 floats (f32 arms) / 64 halves (hhs) still holds the 0xff poison, and the
    first 16 bytes of C left the poison. Both are read back from the device, so a silent no-write is caught.
    A failing T-D exits 1 like any other gate: design 3.3 says report and stop, so the run stops at that shape
    instead of averaging the remaining ones. Exit 3 is reserved for an implausible timing (ms <= 0 or
    non-finite), which is what design 4.3 asks for.

  3.5 Chain arm (design 4.2 item 2)
    Three chains per shape, each Q8_0 dequant -> operand convert -> GEMM -> f32 or f16 C -> bf16 C:
      prod   : kdrv_q8_dequant_f + kdrv_bf16_to_f + rocBLAS f32 GEMM + kdrv_f_to_bf16
      f16    : kdrv_q8_dequant_h + kdrv_bf16_to_h + rocBLAS hhs GEMM + kdrv_h_to_bf16
      custom : kdrv_q8_dequant_h + kdrv_bf16_to_h + nc_dense_gfx906 + kdrv_f_to_bf16
    The driver carries its own copies of the engine's conversion arithmetic (34-byte Q8_0 block, f16 scale at
    offset 0, 32 signed bytes, per-element d*q; bf16 via the same 0x7FFF + lsb rounding as kq_f32_to_bf16) so
    it stays standalone, matching nc_kquant_kernels.cu:998-1007, :1009-1022, :26-41. Dequant uses the engine's
    own launch shape (128 threads, four 32-value blocks per block, __launch_bounds__(128, 8)).
    --weights FILE replays a real Q8_0 blob, --act FILE replays a bf16 activation dump of exactly M*K halves;
    the per-shape JSON records "replayed" or "synthetic" for each so a leg cannot pass a synthetic number off
    as a real one.

  3.6 Memory and JSON
    Every leg samples VmHWM and VmRSS from /proc/self/status, MemAvailable and SwapTotal-SwapFree from
    /proc/meminfo, and hipMemGetInfo VRAM, then keeps the peaks. --json writes device name/arch/pci bus,
    rocBLAS version string, seed, reps/warmup, per-shape per-arm rel_l2/max_abs/cpu_sample_abs/max_c_abs/
    over_65504/nonfinite/ms/tflops/solution, per-shape determinism and guard flags, every gate with its
    measured flag, the guard cases, the memory block and a fixed "unverified" note.

================================================================================================================
4. BUILD SCRIPT
================================================================================================================
  Kept the existing structure and the pinned toolchain; extended, nothing removed:
    - source.sha256 in the build dir now holds the sha256 of nc_dense_gfx906.hip and of the build script
      itself, written before compilation, so a window leg can prove what it compiled.
    - the ldd assertions are unchanged: librocblas.so.4 must resolve to
      /home/srcds/rocm-gfx906-xnack/lib and libamdhip64.so.6 to /opt/rocm-6.1.0/lib, and any "not found"
      exits 1.
    - the fatbin/offscreen-bundle section check is unchanged (single hip-amdgcn-amd-amdhsa--gfx906 bundle).
    - the note check was rewritten. The old one FAILED on this file for a mechanical reason: it required
      exactly 3 nonzero private/spill fields total, and the driver now links seven device kernels (the dense
      kernel plus six chain conversion kernels). The new check walks every kernel in the notes and requires
      ZERO private bytes and ZERO sgpr/vgpr spills for all seven, plus vgpr = 64, sgpr = 20, LDS = 12800 B and
      wave64 for nc_dense_dot2_gfx906. It also requires that the dense kernel was actually seen, rather than
      pinning a kernel count, so adding another conversion kernel later does not need this script edited.
    - the ISA check is byte-for-byte the previous one: 288 v_dot2_f32_f16, 0 other MACs, 27 ds_read_b128,
      2 static barriers, 8 global_store_dwordx4, 32 distinct 8x4 operand pairs per group.
  Toolchain unchanged: clang++ from /opt/rocm-6.1.0/llvm/bin, --offload-arch=gfx906,
  --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15, -isystem /opt/rocm-6.1.0/include, -O3 -std=c++17,
  -DNC_DENSE_STANDALONE, -l:librocblas.so.4 and -l:libamdhip64.so.6 from the pinned trees. /opt/rocm is never
  referenced.

================================================================================================================
5. EXACT BUILD COMMAND, RESULT AND RESOURCE VERIFICATION (build machine, no device access)
================================================================================================================
  Command (repo root):
    bash tools/hip/build_nc_dense_gfx906.sh
  Exit code: 0, twice, including once from an empty build directory (rm -rf tools/hip/build-nc-dense-gfx906
  first), so the result does not depend on a stale artifact in that directory.
  Note on the note check: an early run of this lane exited 1 because the old check assumed a single device
  kernel; that was corrected (section 4) and the final script exits 0.

  Build output, last three lines:
    Resource check: 7 device kernels, dense vgpr=64 sgpr=20 lds=12800 wave=64 spills=none
    Static instructions: dot2=288 other_mac=0 ds_read_b128=27 barrier=2 stores=8
    Compile-only verification passed: .../tools/hip/build-nc-dense-gfx906/nc_dense_gfx906

  Resource detail read from nc_dense_gfx906.notes (nc_dense_dot2_gfx906 entry):
    .group_segment_fixed_size 12800   .private_segment_fixed_size 0
    .sgpr_count 20   .sgpr_spill_count 0   .vgpr_count 64   .vgpr_spill_count 0
    .wavefront_size 64   .max_flat_workgroup_size 256   target amdgcn-amd-amdhsa--gfx906
  All six chain kernels: private 0, sgpr spills 0, vgpr spills 0, vgpr 4-10, no LDS.
  Semantics unchanged from the approved compile-only report: 64 VGPR and 12800 B LDS still give
  min(floor(65536/12800), floor(256/64)) = 4 workgroups/CU by arithmetic, not a measured occupancy.

  Link closure (nc_dense_gfx906.ldd):
    librocblas.so.4 => /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4
    libamdhip64.so.6 => /opt/rocm-6.1.0/lib/libamdhip64.so.6
    no "not found" entry.

  Source identity used for this build (tools/hip/build-nc-dense-gfx906/source.sha256, written before the
  compile; verified identical to a separate sha256sum after it):
    2e7fcd8795bf00a5bb5be46a5b4457e3342ceb4ee07634b2735c1cf9ec41b236  nc_dense_gfx906.hip
    e03d707cb7556331b4ddf2ea559d52ea3f080c85b90113a8fe485ae065499163  build_nc_dense_gfx906.sh
  The sha moves on every edit of this lane. A window leg must regenerate and compare it, not quote this line.
  A window leg must re-run sha256sum and compare against these before trusting a measurement, because the
  rewriting tool of design R1 is still active on this box.

  Extra check run (not part of the script): the same file compiles clean with -Wall -Wextra -fsyntax-only,
  no warning on host or gfx906.

================================================================================================================
6. WHAT REMAINS UNVERIFIED
================================================================================================================
  Design 4.6 S1 (the window) is NOT done and none of the following exists:
    - no run of --check, --compare, --chain or --guard on any card; the binary has never been executed
    - no T-A/T-B/T-C/T-D/T-E/T-F result; no gate has ever been evaluated
    - no rate for custom, hss, hhs or f32 on any of the six shapes; T-D (design decision rule) is open
    - no chain ms, so T-E is open and the conversion-cost question of design 3.1 is unmeasured
    - no bitwise-determinism evidence for the custom arm (T-F)
    - no negative-case result: whether rocBLAS-free refusal returns hipErrorInvalidValue and leaves C
      untouched on real hardware
    - no memory numbers: peak VmHWM, MemAvailable floor, swap and per-card VRAM are all unpopulated
    - no real-weight or real-activation replay: --weights/--act parsing is exercised only by inspection
    - the hhs arm's f16 C is converted on the host; the exact f16 rounding of C means T-B against f32 must
      be read with design R7 in mind (expect 2-5e-4, not 1e-4)

  Code-level risks a window leg must watch, all unexercised:
    - rocBLAS may allocate its own workspace on first use of a shape, so the first --compare shape's timings
      could be the slowest; the mirrored order (f32,hss,hhs,custom,custom,hhs,hss,f32) averages that out but
      does not remove it on the first shape.
    - host memory: the biggest shape (18528x3072) holds w_f + w_h + a_bf16 + a_f + a_h + ref + one arm buffer
      at once, about 1.6 GiB before the f32/hhs buffers are freed. The f32 and hh halves of the operands are
      released right after the H2D copies, but the peak is still large; --check on one card first.
    - --weights replay assumes the blob is N*K/32 consecutive 34-byte Q8_0 blocks in the engine's own row
      order; a blob cut from the GGUF at the wrong offset would silently produce garbage rather than an error,
      so compare a replayed run against a synthetic one before believing it.

  Not attempted, by instruction: engine edits, the nc_dense_gfx906.cuh header (design S2), CMake changes,
  the unit-test case (S4), any boot, any port contact, any commit.
