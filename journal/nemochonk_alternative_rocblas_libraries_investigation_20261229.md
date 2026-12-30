NemoChonk alternative rocBLAS / GEMM library investigation for gfx906 - 2026-12-29

SCOPE AND METHOD
  Question: can the FP16 prompt GEMM path on the 2x Radeon VII (gfx906) pair be made faster by a different
  rocBLAS build, a different library, or a kernel we build ourselves?
  Method: every candidate library on this box was decoded, not trusted by filename. Tensile .co files were
  unpacked (CCOB + zstd containers and __CLANG_OFFLOAD_BUNDLE__ blobs) and disassembled with
  /opt/rocm-6.1.0/llvm/bin/llvm-objdump -d --arch-name=amdgcn; solution tables were read from the msgpack .dat
  files; Tensile logic yaml was parsed. Nothing was built, installed, edited, committed, or run on the GPU or on
  port 8009/8010. Read-only investigation.

1. VERIFIED INVENTORY AND INTEGRITY (all trees on the box)
  tree                            version                librocblas                    gfx906 kernels  verdict
  /home/srcds/rocm-gfx906-xnack   4.1.0.cefa4a9b-dirty   85.9 MB, eager, own build     4 files         PROD
  /home/srcds/rocblas-6.1-custom  4.1.2.8443539          85.9 MB, lazy per-dtype       156 files       alt
  /opt/rocm-6.1.0                 6.1.0-82               880 MB, 2078 lib files        156 files       dev
  /opt/b_rocm-6.1.0               6.1.0-82               880 MB, sha d8df6fb1...        156 files       copy of 6.1.0
  /opt/rocm-6.4.4                 6.1.0-82               880 MB, sha d8df6fb1...        156 files       copy of 6.1.0
  /opt/_rocm-6.4.4 (real 6.4.4)   6.4.4-129              6.4.4 userland, hipBLASLt 0.12  0 files        NO
  /usr/lib/x86_64-linux-gnu       7.1.0-1ubuntu4         librocblas.so.5.1, 164 MB      0 files        NO
  /opt/rocm                       7.15.0                 librocblas.so.5.6, 31 MB       210 files      NO (soname)
  /opt/rocm-7.2.4                 none                   NO SHARED LIBRARY AT ALL       156 files      NO

  The production dir holds 4 files (Kernels.so-000-gfx906-xnack-.hsaco 11.9 MB,
  TensileLibrary_gfx906.co 93.5 MB, TensileLibrary_gfx906.dat 16.4 MB, TensileManifest.txt); "156" is the
  lazy per-dtype file count that the stock and custom trees carry, not the eager dir.

  Integrity results:
  - /opt/rocm-6.4.4 is not ROCm 6.4.4. Its .info/version reads 6.1.0-82 and its librocblas.so.4.1.60100 is
    byte-identical to /opt/rocm-6.1.0 (sha256 d8df6fb1a363db0fc8f33ecb35b7614ea30b8f57dcd2c6984be4d659338cf4d1);
    the library dir lists are identical (2078 files, 156 gfx906). Misleading name, it is a copy.
  - The real ROCm 6.4.4 tree is /opt/_rocm-6.4.4 (version 6.4.4-129, clang 19.0.0git roc-6.4.4), a complete
    9.6 GB install from the Ubuntu package rocblas 4.4.1.60404-129~24.04. That package ships ZERO gfx906 rocBLAS
    kernels: its rocblas/library holds 1637 files covering gfx908, gfx90a(-xnack+/-), gfx942(-xnack+/-),
    gfx1030, gfx1100/1101/1102, gfx1150/1151, gfx1200/1201 only (dpkg -L rocblas | grep -c gfx906 = 0). Its
    hipBLASLt 0.12 likewise has no gfx906 kernels. This is a packaging decision, not an upstream removal - see
    section 4 for what the 6.4.4 source branch still contains.
  - /opt/rocm-7.2.4 is a stub: only lib/rocblas/library/ exists (156 files: 42 .co + 43 .dat + 71 .hsaco), there
    is no librocblas.so of any version. Unusable, not a candidate.
  - /usr/lib/x86_64-linux-gnu carries the ROCm 7.1 userland (librocblas5 7.1.0-1ubuntu4; the build id 7.1.52801
    appears in the libamdhip64 filename, which is what an earlier reading of this tree mistook for the rocBLAS
    version) and it wins ldconfig: librocblas.so.5, libhipblas.so.3, libamdhip64.so.7 all resolve there. Its
    5.1.0 kernel dir holds 1307 files, of which 237 mention HH_HPA (78 .co, 82 .dat, 77 .hsaco) and 0 are
    gfx906. A plain (non-LD_LIBRARY_PATH) run therefore gets a rocBLAS that cannot serve this card at all, which
    is why the xnack LD_LIBRARY_PATH prefix in launch-prod-*.sh and rocm-gfx906-xnack.env is mandatory.
  - /opt/rocm 7.15.0 does carry gfx906 kernels, but its soname chain is librocblas.so.5 <- libhipblas.so.3 <-
    libamdhip64.so.7, and 7.15 rocBLAS itself NEEDs librocblas->libhipblaslt.so.1 + libroctx64.so.4. The engine
    links librocblas.so.4 / libhipblas.so.2 / libamdhip64.so.6. Adopting it means rebuilding the engine against
    ROCm 7 userland, which AGENTS.md MACHINE FACTS forbids. (ROCm 6.4.4's rocBLAS also NEEDs libhipblaslt.so.0
    and libroctx64.so.4, so a 6.4.4 drop-in fails on a missing soname as well as missing kernels.)

2. PRODUCTION BUILD PROVENANCE (what we actually run)
  Source: /home/srcds/gfx906-setup.md, section "Build commands (for reference / re-applying)". Built here from
  ROCmSoftwarePlatform/Tensile branch release/rocm-rel-6.1 (Tensile 4.40.0, pip installed to
  ~/.local/lib/python3.11/site-packages) and ROCmSoftwarePlatform/rocBLAS branch release/rocm-rel-6.1, configured
  with -DAMDGPU_TARGETS=gfx906 -DTensile_ROOT=... -DROCM_PATH=/opt/rocm-6.1.0 -DBUILD_CLIENTS_*=OFF, built (1-3 h,
  dominated by Tensile kernel generation) and installed to ~/rocblas-6.1-custom. It was then repacked eagerly into
  ~/rocm-gfx906-xnack via ROCBLAS_TENSILE_LIB + TensileManifest.txt, producing TensileLibrary_gfx906.co/.dat plus
  Kernels.so-000-gfx906-xnack-.hsaco (7825 solutions in the manifest).
  Runtime env: /home/srcds/rocm-gfx906-xnack.env sets LD_LIBRARY_PATH=~/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
  and HSA_OVERRIDE_GFX_VERSION=9.0.6, and deliberately does not set ROCBLAS_TENSILE_LIBPATH.
  Why the custom tree exists: /home/srcds/rocblas-gfx906-bug-report.md. Stock 6.1.0 ships fallback .hsaco without
  the matching .dat, so Tensile::PlaceholderLibrary::loadPlaceholderLibrary() dereferences NULL on untuned shapes
  (m=48,k=5120 was the reproducer). The documented workaround patch /home/srcds/rocblas-gfx906-workaround.patch is
  no longer needed with the eager library. The build directory ~/rocblas-build is gone; the toolchain files that
  remain are /home/srcds/rocm61-toolchain.cmake and /home/srcds/rocm644-toolchain.cmake.

3. STOCK 6.1.0 vs THE XNACK PRODUCTION BUILD
  Decoded /opt/rocm-6.1.0/lib/rocblas/library/TensileLibrary_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx906.co
  (4,283,624 B, mtime 2023-12-07) against the xnack production TensileLibrary_gfx906.co, per kernel:
    HHS Alik_Bljk kernels            126 both, identical symbol names (126 common, 0 unique to either)
    v_dot2_f32_f16 total             49,744 both
    v_fma_mix_f32 total              174,112 both
    macro-tile multiset              34 distinct tiles, identical on both sides
    instruction text per kernel      NOT identical
  The differences are codegen/prologue only, not math:
    custom vs 7.15 repack   every kernel is 5-7 instructions longer in the custom build; 7.15 hoists the
                            s_load_dwordx16/x8/x4/x2 sequence above s_mov_b32 m0, 0x800 and v_mov_b32_e32 v34, v0.
    stock 6.1.0 vs custom   every kernel is 6-10 instructions longer in stock; stock also uses kernarg offset
                            0x8 for the first s_load_dwordx16 where custom uses 0x0 and a narrower load sequence.
  So the xnack build changes WHERE the kernels live (eager vs placeholder) and the prologue/kernarg layout; the
  dot2/mix counts and the tile selection are the same. No correctness or throughput claim is made about the delta.

  Instruction mix of the gfx906 f16 families, per-dtype files, Alik_Bljk orientation:
    HHS (Half in / Half out, HPA)     126 kernels, 49,744 dot2, 174,112 v_fma_mix_f32
    HSS/HS_HPA (Half in / Float out)   27 kernels,      0 dot2,  26,512 v_fma_mix_f32
    HB  (Half in / Half out, NON-HPA)  66 kernels, 59,356 v_pk_fma_f16, 0 dot2
    SS  (Float)                      1095 kernels, 1,246,362 v_fmac_f32
    4xi8I_HPA (Int8)                   78 kernels, 31,734 v_dot4_i32_i8
  Family identities confirmed from the msgpack .dat (aType/bType/cType/dType/HPA): HHS = Half/Half/Half/Half True;
  HB = Half/Half/Half/Half FALSE (non-HPA f16, not bf16); HSS = Half/Half/Float/Float True;
  BSS = BFloat16/BFloat16/Float/Float True; BBS = BFloat16 all four True; SB = Float all False.
  Bf16 is therefore BSS and BBS, not HB: 66 and 106 solutions in the eager .dat, 14 and 28 in Alik_Bljk orientation.
  All four HHS orientations together are 496 kernels / 211,936 dot2 / 429,216 mix (Ailk_Bjlk 133, Ailk_Bljk 193,
  Alik_Bjlk 44, Alik_Bljk 126).

  The dot2 tiles are a MINORITY of HHS: 27 of 126 Alik_Bljk kernels carry dot2 (LocalDotLayout 2 / MT128x128x{8,16,32},
  MT64x64x{8,16,32}, MT64x32x16, MT32x32x16/32, MT32x128x32, MT64x16x16/32, MT64x32x32). The other 99 are plain
  v_fma_mix_f32 at 1 MAC/insn. A tuning table can therefore silently halve the rate on an HHS shape by naming a
  non-dot2 solution; this is the hazard the existing tuning hook
  (journal/nemochonk_rocblas_tuning_table_20261229.md) must guard against.
  Solution-name detail: the eager .dat holds 187 Alik_Bljk HHS solutions = 131 KLA (ISA906 asm) + 56 KLS (source).
  All dot2 kernels are ISA906 asm. I8II in the eager library exists only as metadata - see the note below.

4. NEWER ROCm / TENSILE: NOTHING NEWER EXISTS FOR gfx906
  - /opt/rocm 7.15.0 gfx906 .co files are CCOB+zstd wrappers around a __CLANG_OFFLOAD_BUNDLE__; after inflating
    them the inner ELF holds the SAME 126 HH_HPA Alik_Bljk kernels with the same 49,744 dot2 and 174,112
    v_fma_mix_f32 as the local build, and the same 34 macro-tiles. (llvm-objdump symbol headers count 2920 because
    llvm-objdump also lists 778 per-block label_ symbols plus alignment and helper labels; the Cijk kernel count
    is 126.) The 7.15 gfx906 HHS .dat also has the same 37 macro-tile entries as 6.1.0. Repackaging only.
  - /opt/rocm-7.2.4 gfx906 files are sha256-identical to 6.1.0 for all 156 files
    (run/nc_alt_sha_610.txt and run/nc_alt_sha_724.txt diff clean).
  - Upstream ROCm/rocBLAS (branch develop_deprecated, last push 2026-12-11) still carries
    library/src/blas3/Tensile/Logic/asm_full/vega20/, including vega20_Cijk_Alik_Bljk_HHS_BH.yaml: 34,157 lines,
    152 solutions, each carrying a LocalDotLayout (27 LocalDotLayout 2 + 125 LocalDotLayout 1, none unset),
    16 distinct macro tiles,
    DepthU 4/8/16/24/32. Last commit touching that directory: 919107beeca3 2024-05-10.
  - The same file at the rocm-6.4.4 branch is BYTE-IDENTICAL to develop (diff clean), so the 6.4.4 source tree
    still contains full gfx906 tuning logic; only the Ubuntu package leaves the kernels out. Verified: the 6.4.4
    branch asm_full/ listing still has vega10, vega20, r9nano, arcturus, navi21/31/32/33, aldebaran, aquavanjaram,
    strixhalo, strixpoint, hip. Its root CMakeLists (run/nc_alt_rocblas_644_root_cml.txt) still lists
    gfx906:xnack- in TARGET_LIST_ROCM_5.6/5.7/6.0/6.3, and platform versions below 7.0.0 resolve to
    TARGET_LIST_ROCM_6.3, which includes gfx906. So a source build at 6.4.4 would generate gfx906 kernels; the
    package simply does not ship them. There is no upstream REMOVE_ITEM and no 6.4 target list, and the earlier
    reading of this box's CMakeLists as "6.4+ drops gfx906" was wrong.
  - Tensile 4.40.0 here still has gfx906 in AsmCaps.py as (9,0,6) with v_dot2_f32_f16 True, v_dot2c_f32_f16 False,
    VOP3v_dot4_i32_i8 True, HasMFMA False, and Components/MAC_F16_HPA.py still carries class FMA_F16_DOT2.
    Upstream Tensile develop is the same.
  Conclusion: "install a newer rocBLAS" is not available. Every gfx906 f16 GEMM body on this box, in every ROCm
  version that ships one, is the same 2023 asm generation with the same 27 dot2 kernels out of 126. The one
  potentially newer option, the real 6.4.4 tree, ships no gfx906 kernels at all.

5. OTHER LIBRARIES AND THEIR COMPATIBILITY COST
  hipBLASLt: absent from 6.1.0 entirely; 6.4.4 and 7.15 ship it with no gfx906 kernels (6.4.4: RDNA + gfx908/90a/
  942; 7.15: library/gfx1100 only). Structurally wrong for this card too: it is the TensileLite/CDNA path and gfx906
  has no MFMA. Cost: none worth paying.
  rocWMMA: not installed anywhere on the box (no rocwmma.hpp under /opt, /usr/include or /home/srcds). Official
  supported-architecture list starts at gfx908 and covers gfx908/90a/942/950/1250 plus RDNA3/4; gfx906 is not
  present (rocm.docs.amd.com, rocWMMA API reference, supported GPU architectures). MFMA-based, unusable here.
  Composable Kernel: also absent from the box, and likewise MFMA-oriented (gfx908 minimum). Unusable.
  MIOpen: installed, but from the ROCm 7.1 userland (libmiopen-dev / libmiopen1 7.1.1+dfsg-0ubuntu1,
  /usr/include/miopen/miopen.h). It is a convolution/primitive library, not a GEMM candidate for this path, and it
  is not part of the 6.1.0 tree the engine links. Irrelevant here.
  rocBLAS int8 (4xi8I_HPA): present in stock 6.1.0 (78 kernels, 31,734 v_dot4_i32_i8, tiles MT32x16x16, MT32x32x16,
  MT64x32x16, MT16x16x16, MT32x32x32, MT32x8x32, MT8x8x8, MT64x16x16 ...) but not in the eager production .co, so
  an int8 path needs the per-dtype lazy library or a rebuilt eager library.
  NOTE on the eager library's I8II metadata: the eager .dat carries 28 I8II Alik_Bljk KLS entries, but the eager
  .co has ZERO I8II kernel symbols (objdump -t | grep -c I8II = 0). Metadata without code: a solution selection
  on that library would resolve a name and find no kernel to launch. The int8 path must come from the per-dtype
  library (/opt/rocm-6.1.0/lib/rocblas/library/TensileLibrary_Type_4xi8I_HPA_*) or a rebuild that includes it.
  Verdict on this section: no external library on this box offers a gfx906 f16 GEMM that is not either the same
  asm we already run or not built for this card.

6. CAN WE BUILD FASTER KERNELS OURSELVES? YES, TWO VIABLE ROUTES
  6.1 Measured silicon rates (single card, cu=60, clk 1801 MHz) from the microbenchmark journal
      docs/bench-results/2026-12-25-gfx906-glimmer-step0-dot-throughput/JOURNAL.txt in
      /mnt/srcds/Strata-wt-glimmer-arena-probe (four runs, two binaries):
        v_dot4_i32_i8 (sdot4)   mean 2.01615e13 MAC/s  (2.0157e13, 2.0166e13)   72.9 % of peak
        v_dot2_f32_f16 (fdot2)  mean 9.57030e12 MAC/s   (9.4274..9.7231e12)      69.2 % of peak
        scalar dp4a path        3.9690e12 / 3.9701e12 MAC/s
      The journal's own ratios (JOURNAL.txt:54-55): M/S = 5.079 and M/F = 2.107, i.e. sdot4 is 5.08x the scalar
      path and 2.11x the fdot2 path on the same card and harness. (The 2.073 printed at JOURNAL.txt:35 is the ON
      binary's ratio_dp4a_over_fdot2, which divides by the ON-only fdot2 9.7231e12 rather than the mean
      9.57030e12; the mean-based figure is 2.11x and is the one used here.) The derived fdot2/scalar ratio is
      9.57030e12 / 3.96955e12 = 2.41x. These are kernel rates, not library rates, and they are the ceiling any
      self-built kernel can reach.
      Note on 1.96: that number is NOT a measured rate. It is the static MAC/instructions figure of the FP16 plan's
      per-shape picker (journal/nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md, per-shape column
      around line 93 and the flop-weighted 1.96 at line 185), i.e. dot2 delivers 1.96-1.97 MAC per issued
      instruction where v_fma_mix_f32 delivers 1.00. It is arithmetic on the ISA, not a measurement.

  6.2 Route A (RECOMMENDED, lowest risk): use the existing library with an f16-in/f16-out (HHS) call layout.
      The plan's arm D-a already targets this: route the prompt GEMMs to HH_HPA (dot2-capable) instead of the
      current HSS (0 dot2) path, and pin a LocalDotLayout-2 solution. No new library, no new toolchain, no build.
      Expected ceiling: 1.96x MAC per issued instruction on shapes that pick a dot2 tile, bounded by the measured
      2.41x fdot2/scalar silicon ratio. Effort: it is the tuning-hook work already in flight. Risk: solution
      selection must be verified per shape, because 99 of 126 HHS kernels are not dot2.

  6.3 Route B: hand-written gfx906 dot2 GEMM. Working code already exists in this repo family.
      - /mnt/srcds/Strata-wt-glimmer-opt-packed/engine/src/nemochonk/ncx/ncx_hip_gemm.cuh carries
        k_gemm_fdot2_64_r2: 256 threads, 4x4 FP32 register tile, double-buffered transposed [2][16][68] LDS,
        __builtin_amdgcn_fdot2. It is gated to RDNA2 at ncx_hip_gemm.cuh:21
        (#if __HIP_DEVICE_COMPILE__ && (__gfx1030__ || __gfx1031__ || __gfx1032__) -> NCX_HIP_HAVE_FDOT2) and at
        hip_arch_gen() :720-729 (gfx103 -> gen 10, else -1); ncx_arch.hpp only mentions it in a comment at :356.
        It has never been wired for gfx906.
      - Niko1221/Strata PR #11999 (branch gfx906-dense-w8) adds engine/src/prefill/gfx906_gemm.hip.h (517 lines):
        the same tile machinery as a reusable gemm_f16_dot2<TM,TN,...> plus a W8A8 gemm_i8_dot4 on
        v_dot4_i32_i8, 16x16/256-thread workgroups, K step 32 for f16 and 64 for int8, LDS double buffering,
        k-split. Its reported measurement (same binary, same model, one off/on pair): 13k prompt 11.36 s -> 8.79 s
        (1,148 -> 1,485 tok/s, +29.4 %), 2k prompt 2.67 s -> 2.12 s (+26.1 %), all switches default off.
        VERIFICATION STATUS: local copy of the kernel source is at run/nc_alt_pr_gfx906_gemm.hip.h; the commit
        hash and the percentages come from the PR page and were not reproduced here.
      Effort: port gemm_f16_dot2 to gfx906 (its dot2() guard already lists __gfx906__) and wire it behind a
      default-off switch. Risk: moderate - tile choice must avoid the 64-accumulator VGPR cliff (community
      reports: 1 block/CU needed for 256 VGPR; 2 blocks/CU -> 128 VGPR -> spills).

  6.4 Route C: custom Tensile / rocBLAS build for the 14 exact shapes.
      Technically possible and already done once on this box (section 2, recipe from /home/srcds/gfx906-setup.md).
      Inputs are all present: Tensile 4.40.0 installed, vega20 asm_full HHS logic available upstream at both
      develop and the rocm-6.4.4 branch (identical file, saved to run/nc_alt_upstream_vega20_HHS_Alik_Bljk.yaml,
      152 solutions, 27 with LocalDotLayout 2). The recipe is the rocBLAS one from that setup note:
        PATH=/opt/rocm-6.1.0/bin:... LD_LIBRARY_PATH=/opt/rocm-6.1.0/lib PYTHONPATH=~/.local/lib/python3.11/site-packages
        HIP_PATH=/opt/rocm-6.1.0 ROCM_PATH=/opt/rocm-6.1.0
        cmake -S <rocBLAS src> -B <build> -DCMAKE_BUILD_TYPE=Release
          -DCMAKE_CXX_COMPILER=/opt/rocm-6.1.0/lib/llvm/bin/clang++
          -DAMDGPU_TARGETS=gfx906 -DTensile_ROOT=$HOME/.local/lib/python3.11/site-packages/Tensile
          -DROCM_PATH=/opt/rocm-6.1.0 -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF
          -DBUILD_CLIENTS_SAMPLES=OFF
        then cmake --build -j (1-3 h, dominated by Tensile kernel generation) and cmake --install --prefix <dir>.
        This is the rocBLAS/Tensile recipe, not the Strata engine recipe (the engine recipe with
        -DSTRATA_HIP_GFX906 is a different build and does not produce rocBLAS kernels).
      Honest assessment: unless NEW Tensile solution parameters are authored (not merely re-run), the output is the
      same 2023 asm generation we already have - 27 of 126 HHS kernels carry dot2 and the rest do not. Re-running
      the generator buys nothing; the upstream logic has not changed since 2024-05-10. Authoring new logic means
      hand-tuning LocalDotLayout/DepthU/macro-tile per shape and benchmarking each, i.e. days of GPU time for a
      gain bounded by Route B's 2.41x ceiling and very likely below it. Effort high, payoff uncertain, least
      portable artifact of the three. The one cheap part is the per-shape solution_index table over the EXISTING
      library, which needs no build at all - that is the tuning hook already implemented and uncommitted.

  6.5 Route D: int8 (W8A8 / dp4a) on v_dot4_i32_i8.
      Fastest silicon path by measurement (2.02e13 MAC/s, 2.11x fdot2, 5.08x scalar). Requires quantization of both
      operands and per-row (or per-block) scales, so it is a numerics change, not a drop-in. It is the path PR
      #11999 takes. The eager production library does not ship the I8II code (metadata only, see section 5), so this
      route needs the per-dtype 4xi8I_HPA library or a rebuild that includes it.

7. GITHUB / COMMUNITY PRIOR ART
  repo / reference                                        claim                                    status
  Niko1221/Strata PR #11999, gfx906_gemm.hip.h            +29.4 % p13k, +26.1 % p2k, W8A8 dot2/dot4  PR page, not reproduced
  /mnt/srcds/Strata-wt-glimmer-opt-packed ncx_hip_gemm.cuh fdot2 GEMM, RDNA2-gated                in-repo source, read locally
  warpfront/hipfire experiments/gfx906-fused-mmq/probe-results.md 726.9 -> 779.9 tok/s (+7.3 %)   community report, not verified
  KIntegrated/vllm-gfx906-mobydick csrc/rocm/dense_gemv_gfx906.cu  __ockl_fdot2 W16A16 GEMV        community code, not verified
  sixvolts/reinstinct gfx906-inference-engine-design.md  reports 6.4+ drops prebuilt gfx906 kernels  community doc; consistent with the
                                                        and recommends -DGPU_TARGETS=gfx906:xnack-   package we inspected, but its
                                                                                                     "upstream removal" framing is wrong
  LaoBro/ComfyUI-GPU-Tuning docs/GFX906_EXPERIMENTS.md    no MFMA, 64-lane wave, 64 KB LDS, 1 block/CU community report, not verified
  Official: rocm.docs.amd.com rocWMMA supported architectures (no gfx906) - verified. ROCm/rocBLAS
  rocm-6.4.4 branch CMakeLists + asm_full/vega20 - verified, see section 4. Commit hashes 919107beeca3
  (develop) and the equivalence of the 6.4.4 copy were read from the GitHub API, not from a local clone.

8. RANKED RECOMMENDATION
  1  Route A - f16-in/f16-out (HHS) call layout + LocalDotLayout-2 solution pinned per shape, on the library we
     already run. Zero new library, zero build, 1.96 MAC/insn (static) against a measured 2.41x silicon ratio,
     already-designed arm D-a. Do this first.
  2  Route B - port the in-repo gemm_f16_dot2 (gfx906_gemm.hip.h / k_gemm_fdot2_64_r2) to gfx906 behind a
     default-off switch. Measured silicon rate 9.57e12 MAC/s (69.2 % of peak); the closest analogue in this repo
     family is reported at +26-29 % prompt throughput (not reproduced here). Fallback if Route A's tile selection
     does not hold on the 14 shapes.
  3  Route D - int8 W8A8 on v_dot4_i32_i8 if the numerics can absorb quantisation (2.02e13 MAC/s, fastest path;
     needs the I8II code, which the eager library does not carry).
  4  Route C - custom Tensile build: possible, documented, but reproduces the same asm unless new logic is authored;
     the per-shape solution_index table over the existing library is the only cheap part of it.
  Rejected: /opt/rocm 7.15 (soname/libamdhip64.so.7 -> engine rebuild, against MACHINE FACTS),
  /opt/_rocm-6.4.4 (no gfx906 kernels at all), /opt/rocm-6.4.4 (byte-identical copy of 6.1.0),
  /opt/rocm-7.2.4 (no shared library), /usr/lib 7.1 (no gfx906 kernels, and it wins ldconfig),
  hipBLASLt (no gfx906 kernels, MFMA-era design), rocWMMA and Composable Kernel (not installed, MFMA-only,
  gfx908 minimum), ROCm 7 source build (would need the 7.x userland this deployment cannot link against).

9. TOOLCHAIN CONSTRAINTS FOR ANY SELF-BUILD (unchanged, from AGENTS.md MACHINE FACTS)
  /opt/rocm-6.1.0/llvm/bin/clang++ (AMD clang 17.0.0, roc-6.1.0); -DCMAKE_HIP_FLAGS must carry both
  --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 and -isystem /opt/rocm-6.1.0/include when building the engine;
  HSA_OVERRIDE_GFX_VERSION=9.0.6; LD_LIBRARY_PATH must put /home/srcds/rocm-gfx906-xnack/lib before
  /opt/rocm-6.1.0/lib; resulting sonames must be librocblas.so.4, libhipblas.so.2, libamdhip64.so.6 (anything with
  .5/.3/.7 is a ROCm 7 misbuild).

EVIDENCE LEFT ON DISK
  run/nc_alt_sha_610.txt, nc_alt_sha_644.txt, nc_alt_sha_724.txt       gfx906 per-file sha256 by tree (610 == 644 == 724)
  run/nc_alt_upstream_vega20_HHS_Alik_Bljk.yaml                        upstream vega20 HHS logic, 152 solutions
  run/nc_alt_tensile_ascaps_develop.py, nc_alt_tensile_macf16_develop.py  upstream capability checks
  run/nc_alt_pr_gfx906_gemm.hip.h                                      PR #11999 kernel source, local copy
  run/nc_alt_rocblas_root_cml.txt, nc_alt_rocblas_644_root_cml.txt     upstream arch lists (develop, rocm-6.4.4)
  run/nc_alt_rocblas_lib_cmakelists.txt                                upstream library CMakeLists
  run/nc_f16_hhs_kernels.txt, run/nc_rocblas_f16_isa_census_gfx906.tsv existing f16 ISA census tooling
  All temporary decoded ELF scratch has been deleted.
