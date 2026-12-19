# ab3 rebuild — the prefill-GEMM INVALID_ENUM header skew, fixed at configure

Date 2026-12-03. Fixer lane: build + pin only, no boots, nothing on :8009.
Build dir: /mnt/srcds/Strata-wt-helper-ipc/build-native-906-ab3 (NEW; ab2 untouched).
Source: helper-ipc-diet @ 321023f602 (no source change needed).

## The bug, one line

CMAKE_HIP_FLAGS carried -I/tmp/opencode/hip610-overlay (hip/ only) with no path to
/opt/rocm-6.1.0/include, so src/prefill/gemm.cu compiled against /usr/include/hipblas (3.1,
hipblasGemmEx is the modern hipDataType variant) while the binary links
/opt/rocm-6.1.0/lib/libhipblas.so.2.1.60100 (2.1, where hipblasGemmEx is the legacy
150+ enum variant) -> the engine's datatype values (14/2/0) return cuBLAS status 10
HIPBLAS_STATUS_INVALID_ENUM at the first prefill GEMM. Symbol proof: failing pins show
U hipblasGemmEx; every working binary shows U hipblasGemmEx_v2.
Full analysis: bench/fault-va/out/gemm-regression-bisect-2026-12-03.md.

## Where the ab2 configure line came from

No script and no on-disk helper: the line is prose, not a file. Its two on-disk origins are
- bench/fault-va/out/castagna-ab-window-plan-2026-12-02.md section 2 (the re-scope section 5
  command, round-16-fixed) — the first statement of the line;
- bench/fault-va/out/castagna-ab-preflight-checklist-2026-12-03.md BLOCK 2 — the same line
  copied for execution day, plus CC=gcc-15 CXX=g++-15.
Executed verbatim, it wrote build-cast-native-906-ab and
/mnt/srcds/Strata-wt-helper-ipc/build-native-906-ab{,2} caches with the identical
CMAKE_HIP_FLAGS. The plan file does not note that the overlay covers hip/ only.

## The corrected configure (exactly what was run, from the worktree root)

    CC=gcc-15 CXX=g++-15 PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S . -B build-native-906-ab3 -G Ninja \
      -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
      -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
      -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF -DSTRATA_NATIVE_MOE_EXP=ON \
      -DSTRATA_PREFILL_MMQ=OFF -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_HIP_FLAGS="-I/tmp/opencode/hip610-overlay -isystem /opt/rocm-6.1.0/include --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -Xcompiler -fPIC"

The only change against ab2: -isystem /opt/rocm-6.1.0/include inserted AFTER the overlay -I.
Order matters and must not be reversed: the overlay -I stays FIRST so hip/ headers come from
the overlay; -isystem is searched before /usr/include so hipblas/ resolves to 6.1.0 (2.1).
Resulting cache line:

    CMAKE_HIP_FLAGS:STRING=-I/tmp/opencode/hip610-overlay -isystem /opt/rocm-6.1.0/include --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -Xcompiler -fPIC
    STRATA_HIP_GFX906:BOOL=ON / CMAKE_HIP_ARCHITECTURES=gfx906 / CMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ / CMAKE_PREFIX_PATH=/opt/rocm-6.1.0 / STRATA_ENABLE_DFLASH2:BOOL=ON / STRATA_HAVE_DFLASH2:BOOL=OFF / STRATA_NATIVE_MOE_EXP:BOOL=ON / STRATA_PREFILL_MMQ:BOOL=OFF / CMAKE_GENERATOR=Ninja

## Build result

    PATH=/opt/rocm-6.1.0/bin:$PATH ninja -j16 strata          # log: build-native-906-ab3/build-ab3.log
    [179/179] Linking HIP executable strata
    NINJA_EXIT=0

## Verification (a) — no legacy hipblasGemmEx symbol

    $ nm -D --undefined-only build-native-906-ab3/strata | grep -i hipblasGemmEx
                     U hipblasGemmEx_v2

Contrast, same command on the failing build:

    $ nm -D --undefined-only build-native-906-ab2/strata | grep -i hipblasGemmEx
                     U hipblasGemmEx

## Verification (b) — the gemm.cu compile line carries the include

    $ ninja -t commands | grep 'prefill/gemm.cu' | head -1
    ...
    -I/mnt/srcds/Strata-wt-helper-ipc/include
    -I/mnt/srcds/Strata-wt-helper-ipc/build-native-906-ab3/_deps/strata_llamacpp-src/ggml/src/../include
    -isystem
    /mnt/srcds/Strata-wt-helper-ipc/include/strata/platform/hip_compat
    -I/tmp/opencode/hip610-overlay
    -isystem
    /opt/rocm-6.1.0/include
    --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15
    -Xcompiler
    -fPIC
    -O3 -DNDEBUG -std=c++20 --offload-arch=gfx906 ...

    $ ninja -t commands | grep 'prefill/gemm.cu' | head -1 | grep -c 'isystem /opt/rocm-6.1.0/include'
    1

## Verification (c) — runtime-env ldd (the arbiter on this box)

    $ LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib ldd build-native-906-ab3/strata | grep -E 'libhipblas|libamdhip64|librocblas'
    libhipblas.so.2 => /opt/rocm-6.1.0/lib/libhipblas.so.2 (0x...)
    libamdhip64.so.6 => /opt/rocm-6.1.0/lib/libamdhip64.so.6 (0x...)
    librocblas.so.4 => /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4 (0x...)
    not found count: 0

All three expected paths. A bare ldd shows /opt/rocm-6.4.4 and is a false alarm.

## Identity

| item | sha256 | sha16 |
|---|---|---|
| engine build-native-906-ab3/strata | 28c318602f3461a583a5aeaa1acbd01aa78d230742720743ff0dc842ef079db4 | 28c318602f3461a5 |
| helper v0211 rpcw-cuda/strata-expert-helper-patient (LIVE prod helper) | 2204741d231232d64752998894d6f33d998032195501212dbc608e20dd3168d1 | 2204741d231232d6 |

Engine 50,692,072 B. Superseded engine: ab2 sha256 1d9362ef193c9231c15e8c580b81b08bda59401763a21a09160fd523ec0c765a
(the broken pin run/castagna-ab-pin-20261203).

## Re-pin

    bash bench/ab-v0210/rpcprof/stage4_makepin.sh \
      --build /mnt/srcds/Strata-wt-helper-ipc/build-native-906-ab3 \
      --pin /mnt/srcds/Strata/run/castagna-ab-pin-20261203-fix1 \
      --helper /mnt/srcds/Strata/v0211/build-mixed-gpu/rpcw-cuda/strata-expert-helper-patient

    stage4_makepin: pin=/mnt/srcds/Strata/run/castagna-ab-pin-20261203-fix1
      engine sha16=28c318602f3461a5 helper sha16=2204741d231232d6 ldd_not_found=0

Layout asserted by the script: rpcw-hip/strata sha == strata-engine,
rpcw-cuda/strata-expert-helper sha == strata-expert-helper-patient. Both holds.
NOTE: the only helper under v0211/build-mixed-gpu/rpcw-cuda is strata-expert-helper-patient;
the sibling name strata-expert-helper does not exist there (it is the name inside the pin dir).
sha16 2204741d is the helper the window expects.

## Rule for the next build

Every gfx906 configure on this box MUST name a hipblas header root, not only the hip/ overlay:
add -isystem /opt/rocm-6.1.0/include (or -I/opt/rocm-6.1.0/include before it is needed) whenever
CMAKE_HIP_FLAGS starts from -I/tmp/opencode/hip610-overlay. Cheap gate after any engine build:
nm -D --undefined-only <engine> | grep hipblasGemmEx must print hipblasGemmEx_v2.
