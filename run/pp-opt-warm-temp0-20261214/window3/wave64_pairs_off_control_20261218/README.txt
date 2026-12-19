Pairs-OFF control provenance for arm 07 (wave64)
Prepared offline 2026-12-18. No build, no execution, no production contact.

Purpose and status

This directory holds the provenance for a planned pairs-OFF control binary for arm 07. It is offline preparation only. Nothing here is built, executed, qualified or authorised. Status: source reproducibility proven, build not run.

The OFF control build has not been run. What this record proves is the documented procedure and the source reproducibility described below. The last step of that procedure, rebuilding to the ON engine digest a0fe216e, 50,647,928 bytes, has not been exercised, so the procedure is not claimed to be validated end to end.

Why a same-directory control is required

Arm 07 is the only arm on engine a0fe216e. d995df88 is a clean SOURCE control but not a clean BUILD control, because it comes from a different build directory and the build-directory path is embedded in the binary. A control whose only difference from a0fe216e is the pairs code must be rebuilt in the same build directory with the option flipped.

The switch

STRATA_IQ_DEQUANT_GFX906_PAIRS is compile-time only. CMakeLists.txt:94 declares it default OFF. CMakeLists.txt:897-901 applies the compile definition only to src/kernels/cuda/iq_kernels.cu. The added code is guarded by: #if defined(STRATA_IQ_DEQUANT_GFX906_PAIRS) && STRATA_IQ_DEQUANT_GFX906_PAIRS. That guard appears in four places in that file, at lines 3382, 5452, 5490 and 5512, so OFF compiles the pairs code out. There is no runtime override: the getenv count inside those guarded regions is 0.

The current build cache agrees: /mnt/srcds/Strata/build-3f-wave64-serving-allowlisted/build/CMakeCache.txt holds exactly one line for the switch, STRATA_IQ_DEQUANT_GFX906_PAIRS:BOOL=ON. The stack worktree cache at /mnt/srcds/Strata-wt-stack-s123-r2/build-stack-s123-r2/CMakeCache.txt holds 0 lines for it.

Source reproducibility, proven

The build source is regenerable from git plus the accepted patch, so the unversioned build copy does not need archiving. Measured here, not taken on trust:

base commit c0a5b11fdae64a69302e580a8f914fddc91168d7
tree digest 4ab54ccccc0f9c59cc6c6131b334a48b590ad5a8
git -C /mnt/srcds/Strata-wt-stack-s123-r2 archive of that commit yields 7012 files
the accepted patch applies with --fuzz=0, exit 0, to exactly two files, CMakeLists.txt and src/kernels/cuda/iq_kernels.cu
the result is byte-identical to the unversioned build source /mnt/srcds/Strata/build-3f-wave64-serving/source across the whole tree: diff -rq prints no lines and exits 0, and both sides hold 7012 files

Three digests per file, and what each one proves

One patch is applied to both files, so the patch digest below is the same for each. Read the base lines first. Checking the base digests is what detects base drift. The patched values alone cannot: they tell you only what you built from, not whether the base moved underneath it.

CMakeLists.txt

1. base blob at commit c0a5b11fda. Proves the starting file this build was patched from.
   git -C /mnt/srcds/Strata-wt-stack-s123-r2 show c0a5b11fda:CMakeLists.txt | sha256sum
   407e603b74a864b1c0b73e0b8d7c3cdc18594dfe0b9755c8e124baf62b026105

2. the accepted patch. Proves which patch is in play.
   run/pp-opt-warm-temp0-20261214/window3/wave64_serving_build_20261217/accepted_repair.patch
   sha256sum gives 73d9dcb4ff2119be5a6e735a91cedb8b0febf6a3205f619608e7c90d1f91db98
   pinned at wave64_serving_build_20261217/SHA256SUMS line 4

3. result of applying that patch to that base. Proves the patched file, and must equal the on-disk build source.
   sha256sum /mnt/srcds/Strata/build-3f-wave64-serving/source/CMakeLists.txt
   d544470287e704eb899b25631c007d4e3c15a4ca96ede499e02becde73bb2400

src/kernels/cuda/iq_kernels.cu

1. base blob at commit c0a5b11fda. Proves the starting file this build was patched from.
   git -C /mnt/srcds/Strata-wt-stack-s123-r2 show c0a5b11fda:src/kernels/cuda/iq_kernels.cu | sha256sum
   881fc0b7f88822d44bd0857151568ba840800981604766b1cfef71ba2c6c9517

2. the accepted patch, the same single patch as above.
   73d9dcb4ff2119be5a6e735a91cedb8b0febf6a3205f619608e7c90d1f91db98

3. result of applying that patch to that base. Must equal the on-disk build source.
   sha256sum /mnt/srcds/Strata/build-3f-wave64-serving/source/src/kernels/cuda/iq_kernels.cu
   e641ae7c654cb18323ac27c943fa2d07b9ce1385a591f29a0d21ed4cd8b3997d

What to run, and what should match. Rebuild the two base files with the git show commands above and compare against the base digests printed here. Apply the patch with --fuzz=0 to a fresh tree of c0a5b11fda and compare the result against the digests in points 3. The point 3 digests must equal the digests of the files actually under /mnt/srcds/Strata/build-3f-wave64-serving/source. That was checked here for both files, and for the whole tree with diff -rq. If a base digest no longer matches, the base has drifted and nothing below should be trusted until it is explained.

Build configuration, read from the caches

Source and patch alone do not determine the binary. Everything in this section was read from files on this machine on 2026-12-18 and is marked as read from the cache, not chosen by this record. Each value gives the command that obtains it.

The build directory that produced the ON engine

  /mnt/srcds/Strata/build-3f-wave64-serving-allowlisted/build/CMakeCache.txt
  sha256 36c5d716ed80832048908fe79e6d38633e0d421b339ddb33b3bc993434c1b35a, 36038 bytes
  This is the serving build. Its output ...allowlisted/build/strata is engine a0fe216e, 50647928 bytes.
  command: sha256sum /mnt/srcds/Strata/build-3f-wave64-serving-allowlisted/build/CMakeCache.txt

The other build directory on this machine, for contrast

  /mnt/srcds/Strata/build-3f-wave64-serving/build/CMakeCache.txt
  sha256 3c528794c49618d18bb3054503f67026d0893fbc791b7f0835db44f1026952f3, 35930 bytes
  This is the earlier, pre-allowlist build of the same source. Its output .../build/strata is 34f8bb8b, 50611064 bytes, which is NOT the serving engine.
  command: sha256sum /mnt/srcds/Strata/build-3f-wave64-serving/build/CMakeCache.txt

A third cache exists and is not the serving build

  /mnt/srcds/Strata-wt-stack-s123-r2/build-stack-s123-r2/CMakeCache.txt
  sha256 d457f233efa7a0602b70f091fd6b417a580dc45f885f3c341269478c1299fd65, 36527 bytes
  This is the stack worktree cache. It is not a serving build and holds 0 lines for the pairs switch.
  command: sha256sum /mnt/srcds/Strata-wt-stack-s123-r2/build-stack-s123-r2/CMakeCache.txt

The serving cache and the stack cache differ in 29 distinct cache keys. That count is the union of four disjoint groups, and every size below was measured, not assumed: 3 keys are present only in the serving cache, 4 are present only in the stack cache, 18 are present in both with a different value, and 4 are present in both with the same value but a different cache type. 3 + 4 + 18 + 4 = 29. A key that differs in both ways is counted once, in the value group, so the four groups do not overlap. To reproduce all four numbers, run exactly this, serving cache first: awk '/^[A-Za-z_0-9]+:[A-Z]+=/{k=$1;sub(/:.*/,"",k);r=substr($0,length(k)+2);e=index(r,"=");t=substr(r,1,e-1);v=substr(r,e+1);if(NR==FNR){ta[k]=t;va[k]=v;A[k]=1}else{tb[k]=t;vb[k]=v;B[k]=1}} END{for(k in A)u[k]=1;for(k in B)u[k]=1;for(k in u){if(A[k]&&!B[k])a++;else if(!A[k]&&B[k])b++;else if(va[k]!=vb[k])c++;else if(ta[k]!=tb[k])d++}print "only_serving="a," only_stack="b," value_differs="c," type_only="d," total="a+b+c+d}' /mnt/srcds/Strata/build-3f-wave64-serving-allowlisted/build/CMakeCache.txt /mnt/srcds/Strata-wt-stack-s123-r2/build-stack-s123-r2/CMakeCache.txt and it prints only_serving=3 only_stack=4 value_differs=18 type_only=4 total=29. Keys that still differ under this definition include CMAKE_PREFIX_PATH and AMDGPU_TARGETS, which are present in only one cache each, and _Python3_EXECUTABLE, GPU_TARGETS, GGML_CCACHE_FOUND and FETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP, which are present in both. Measured values: _Python3_EXECUTABLE=/usr/bin/python3.14 in the serving cache against /home/srcds/.pyenv/versions/3.11.9/bin/python3.11 in the stack cache, GGML_CCACHE_FOUND-NOTFOUND in the serving cache against /home/srcds/.local/bin/ccache in the stack cache, GPU_TARGETS empty in the serving cache against gfx906;gfx906;gfx90c in the stack cache, and AMDGPU_TARGETS set in the stack cache only. A bare key-presence diff gives 7, not 29, because it sees only keys missing from one side and ignores every key whose value or type differs; those 7 are the 3 plus the 4. Two caches on one machine therefore do not describe one binary, which is why the serving cache is named above.

Compiler and flags that matter for gfx906, quoted from the serving cache

  CMAKE_BUILD_TYPE:STRING=Release
  CMAKE_HIP_COMPILER:STRING=/opt/rocm-6.1.0/llvm/bin/clang++
  CMAKE_HIP_ARCHITECTURES:UNINITIALIZED=gfx906
  CMAKE_PREFIX_PATH:UNINITIALIZED=/opt/rocm-6.1.0
  CMAKE_HIP_FLAGS:STRING=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include
  CMAKE_HOME_DIRECTORY:INTERNAL=/mnt/srcds/Strata/build-3f-wave64-serving-allowlisted/source

Read from the cache, not chosen by this record. command: grep -nE '^(CMAKE_HIP_COMPILER|CMAKE_HIP_ARCHITECTURES|CMAKE_PREFIX_PATH|CMAKE_HIP_FLAGS|CMAKE_BUILD_TYPE|CMAKE_HOME_DIRECTORY):' /mnt/srcds/Strata/build-3f-wave64-serving-allowlisted/build/CMakeCache.txt

The serving build script

  /mnt/srcds/Strata/build-3f-wave64-serving-allowlisted/run_serving_build.sh
  sha256 c9cc432a8da58b33c53f42b84fb0b289c9583a5237252b1aa993d2657c2bfa2e, 3534 bytes
  The script is the authority for the build command, not this record. It carries the full cmake line, the compiler and flag values quoted above, the ROCm 6.1.0 library path, HSA_OVERRIDE_GFX_VERSION=9.0.6 and the -B path.
  An identical copy is archived at run/pp-opt-warm-temp0-20261214/window3/wave64_serving_build_20261217/allowlisted_build/run_serving_build.sh, same sha256.
  The earlier build used a different script, /mnt/srcds/Strata/build-3f-wave64-serving/run_serving_build.sh, sha256 791bea4fd5121fc6ba8aa68e5f3631561aacaa95a8a7bffb6b8cc1c722225e32, and produced the 34f8bb8b binary.
  command: sha256sum <script path>

Reproducing the binary requires these cache settings, not only this source. The build-directory path is also baked into the binary, so a different -B path yields a different sha256 even from identical source and identical cache values. That is why the control for arm 07 must be rebuilt in the same build directory with only the option flipped.

Context for the switch

At the base commit iq_kernels.cu is 7564 lines and contains 0 occurrences of dequant_flat_pairs_kernel. Patched and reference are 7669 lines and contain 3. The patch adds 105 lines to iq_kernels.cu, 98 with content and 7 blank, and 10 lines to CMakeLists.txt. It removes nothing. It holds 0 getenv lines, so the pairs key has no runtime override anywhere in it.

Engine a0fe216e is the current build output /mnt/srcds/Strata/build-3f-wave64-serving-allowlisted/build/strata and the archived copy wave64_serving_build_20261217/strata. Both are 50647928 bytes and both digest a0fe216e61caf4acab90310a88267c16f662ffd8711dda132f238eaee8c15e35.

Planned build sequence, not executed

None of the steps below has been run. They are the plan this record supports.

1. Archive the current build output and its CMakeCache.txt and logs.
2. Capture CMakeCache.txt before.
3. Flip STRATA_IQ_DEQUANT_GFX906_PAIRS to OFF.
4. One incremental rebuild.
5. Capture CMakeCache.txt after and confirm only that entry changed.
6. Archive the OFF binary with its digest.
7. Flip back to ON.
8. Rebuild and confirm the rebuild reproduces a0fe216e byte for byte, which also proves the recipe reproducible.

A failed final verification is a stop, not a workaround. The OFF binary must never be confused with the same-size 89afe169 reference at /mnt/srcds/Strata/v0240_iq_odd_tail_parity_20261217/revision_even_pairs_gfx906/engine_compile/build/strata, which is also 50647928 bytes but different bytes and not serving-qualified. Its digest is 89afe1696114b4f990426d54e57b45b6ad4276879f9e31c0249bf16a2afa42b4.

Named gaps

The build has not run. The OFF control has no measured engine digest yet, so no control arm can be authored against it. The admission schema numbers its arms 01 to 10 and pins each arm's engine digest as a constant in a per-arm table, so the OFF binary's digest has to be measured and entered before such an arm can be written, and the current schema has no arm for a pairs-OFF build. Qualification and a signed receipt are still required, and arm 07's own qualification is unchanged by this control. A pairs-OFF control only makes a wave64 speed claim attributable; it does not make arm 07 admissible.
