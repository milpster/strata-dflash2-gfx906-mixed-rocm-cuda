# prefill GEMM "cuBLAS status 10" - source bisect, 2026-12-03

Source-only. No GPU, no builds, no boot. Every claim carries file:line or a command's output.

## Verdict (one line)

The GEMM **calls did not change**. The 11-23-era binaries were built with
`-isystem /opt/rocm-6.1.0/include` in `CMAKE_HIP_FLAGS`; tonight's binaries are not, so
`src/prefill/gemm.cu` compiled against **/usr/include/hipblas/hipblas.h = hipBLAS 3.6** while
linking **/opt/rocm-6.1.0/lib/libhipblas.so.2.1.60100 = hipBLAS 2.1.0**. Status **10 is
`HIPBLAS_STATUS_INVALID_ENUM`, not NOT_SUPPORTED (7)**: 2.1's *deprecated* `hipblasGemmEx`
wants its 150+ `hipblasDatatype_t` values and receives hipDataType values 14/2/0.

## 1. The 11-23-era source

| what | value | source |
|---|---|---|
| fsclamp engine binary | sha256 `4b8251e9e06334a8...`, 50,147,224 B, mtime 2026-11-21 23:39:58 | `run/fsclamp-bin/SHA256SUMS`; `sha256sum` re-run |
| source commit | **`564e1dbbead9ef0e7e43de1c29d2f17bf8c02669`** 2026-11-21 23:38:51 "[Engine] clamp foresight-swap slots per card again" | journal/pool-admission-fix-2026-11-21.md:783-788; staged by commit `3b0dede7cb` (23:43:24) |
| branch | `merge-helper-ipc-diet` fork lineage; **not** an ancestor of HEAD (merge-base `9358921670`, 2026-11-21 08:17) | `git merge-base --is-ancestor` = no |
| tonight's rebuild of the same source | `run/fsclamp-ref-pin-20261203/rpcw-hip/strata`, sha256 `4b8251e9...` (bit-identical) | SHA256SUMS + `sha256sum` |

## 2. The GEMM files are textually identical

| file | diff 564e1dbbea -> 321023f602 |
|---|---|
| `src/prefill/gemm.cu` | **9 lines**, one hunk, in `native_mmq` only (`mmq_ids_margin.hpp` row-table margin, present in 1123, absent on HEAD). The three `cublasGemmEx` sites are unchanged. |
| `src/prefill/prefill.cpp` | 523 lines differ, but all 28 `gemm.<fn>(...)` call lines are **identical** (normalised `diff` of the grep'd call lists: empty) |
| `include/strata/hip_compat/cublas_v2.h`, `include/strata/platform/hip_compat/*` | +1 line each (`cudaErrorInvalidValue`); no hipBLAS change |
| `include/strata/core/*`, `src/core/native_dense.cpp` | decode-path hyper-connection scratch changes only |

So "the calls changed" is **not** what happened (UNVERIFIED premise refuted).

The three call sites, both trees (gemm.cu:1165, 1251, 1337 on HEAD):

```
1165  ck(cublasGemmEx(handle_, OP_T, OP_N, N, T, K, &alpha, W, CUDA_R_16BF, K, X, CUDA_R_16BF, ldx?ldx:K,
                     &beta, Y, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "cublasGemmEx");
1251  ... W, CUDA_R_16F, K, X, CUDA_R_16F, K, &beta, Y, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, ...  "cublasGemmEx f16"
1337  ... W, CUDA_R_16F, K, X, CUDA_R_16F, K, &zero, Y, CUDA_R_16F, 2*ldy, CUBLAS_COMPUTE_32F, ... "cublasGemmEx f16 out"
```

## 3. THE delta: which hipBLAS the same source binds to

Compile command per build dir (`ninja -t commands | grep prefill/gemm.cu`):

| build dir | `CMAKE_HIP_FLAGS` (CMakeCache) | hipblas.h used | imported symbol | result |
|---|---|---|---|---|
| `build-906` (Dec 2 19:29) | `--gcc-install-dir=... -isystem /opt/rocm-6.1.0/include` | 6.1.0 = **2.1** | `hipblasGemmEx_v2` | would work |
| `build-906-stage3` (Dec 2 10:12) | same | 2.1 | `hipblasGemmEx_v2` | work |
| Nov-21 fsclamp build | same shape | 2.1 | `hipblasGemmEx_v2` | **passes** |
| `build-native-906-ab` (Dec 2 02:56) | `-I/tmp/opencode/hip610-overlay --gcc-install-dir=... -Xcompiler -fPIC` | **/usr/include/hipblas = 3.6** | `hipblasGemmEx` | **dies** |
| `build-native-906-ab2` (Dec 2 03:08 = the pin `1d9362ef`) | same | 3.6 | `hipblasGemmEx` | **dies** |

```
$ nm -D --undefined-only <binary> | grep -i gemmex
fsclamp / fsclamp-ref-pin / build-906 / build-906-stage3 ...   U hipblasGemmEx_v2
castagna-ab-pin-20261203 / -wt / build-native-906-ab{,2} ...   U hipblasGemmEx
$ ldd  (runtime env)  libhipblas.so.2 -> /opt/rocm-6.1.0/lib   (2.1.0)
ninja -t commands link step: /opt/rocm-6.1.0/lib/libhipblas.so.2.1.60100 (the 2.1.0 library)
```

Mechanism:

- 6.1.0 `hipblas.h`: under `#ifdef HIPBLAS_V2` -> `#define hipblasGemmEx hipblasGemmEx_v2`
  (hipblas.h:26734) and `typedef hipDataType hipblasDatatype_t` (hipblas.h:505-506).
  Under `#else` the **deprecated** `hipblasDatatype_t` is an enum of **150..255**
  (hipblas.h:528-556; `HIPBLAS_R_16F=150`, `HIPBLAS_R_32F=151`, `HIPBLAS_R_16B=168`),
  and the exported legacy `hipblasGemmEx` takes that type (decl at hipblas.h:23570-23595).
- `include/strata/platform/hip_compat/cublas_v2.h:4-6` defines `HIPBLAS_V2` before
  `#include <hipblas/hipblas.h>`, and :17 maps `cublasGemmEx -> hipblasGemmEx`, :19
  `CUBLAS_COMPUTE_32F -> HIPBLAS_COMPUTE_32F` (=2), :22 `CUDA_R_16BF -> HIP_R_16BF` (=14).
  With the 2.1 header this yields the `_v2` symbol and correct values.
- `/usr/include/hipblas/hipblas.h` is hipBLAS **3.6** (`hipblas-version.h: hipblasVersionMajor 3`,
  mtime 2026-03-18): no `_v2` alias at all (it self-defines `HIPBLAS_V2`, lines 25865-25866),
  `hipblasGemmEx` is the modern API over `hipDataType` + `hipblasComputeType_t` (decl ~23727).
  So the object calls the *name* `hipblasGemmEx`, which in **libhipblas 2.1.0 is the legacy,
  150+ enum variant** -> values 14 (16BF), 2 (16F), 0 (32F), 2 (compute) are not in {150..169}
  -> converter throws `HIPBLAS_STATUS_INVALID_ENUM` = **10**.
- Status numbers: `/opt/rocm-6.1.0/include/hipblas/hipblas.h:404-415` - 7 = NOT_SUPPORTED,
  **10 = INVALID_ENUM**, 9 = HANDLE_IS_NULLPTR. The "status 10 = NOT_SUPPORTED" reading is wrong.
- HIP datatype values are stable (6.1.0 and 7.1 both: HIP_R_32F=0, HIP_R_16F=2, HIP_R_16BF=14,
  `/opt/rocm-6.1.0/include/hip/library_types.h:32-47`, `/usr/include/hip/library_types.h`).
  The `-I/tmp/opencode/hip610-overlay` only supplies `hip/*` (6.1.0) - it does **not** cover
  `hipblas/`, which is why the header mismatch survives it.
- UNVERIFIED (one link): the exact throw site in 2.1's datatype converter (the 2.1 gemm wrapper is
  generated; `library/src/amd_detail/hipblas.cpp` has no `hipblasGemmEx`). The same
  `throw HIPBLAS_STATUS_INVALID_ENUM` pattern is verified for the operation/fill/diag/side
  converters in that file, and the observed code 10 matches.

## 4. Consequences and the size story

- The failure is **size- and shape-independent**: every `hipblasGemmEx` in these binaries returns
  10, whatever T/N/K.
- Same harness, same request, 11-23 binary: TEST-FSCLAMP-engine.log:103
  `prompt 5252 tokens = 0 reused + 5252 read in 42493 ms (123.6 tok/s)`. HEAD binaries die at the
  first GEMM of the first chunk (A0..A3 logs, line ~318, right after the VRAM-free boot lines).
- Therefore the "61 tokens passes / 4k dies" split cannot be a hipBLAS size limit. Either that
  61-token run used another binary/pin, or it was served without a prefill GEMM (cache hit).
  **Re-test**: same pin, 61-token prompt, then `grep "cuBLAS status" <engine log>`.

## 5. Can any env combination keep chunk-scale prefill off hipBLAS? (HEAD call graph)

**No.**

| route | gate | covers |
|---|---|---|
| `Gemm::native` -> `dequant_f16` -> `Gemm::f16` | gemm.cu:1353 (native), 1469/1484/1492 (dequant), 1163 (f16) | every quantized dense projection; ends in a hipBLAS call |
| `native_mmq` (dense MMQ) | `STRATA_DENSE_MMQ=1` + `K<=8192` + `K%256==0` (gemm.cu:1263-1274), build `STRATA_PREFILL_MMQ=1` | quantized dense only; **excludes** the shared-expert down `K=640` (prefill.cpp:8302) |
| `strata_pf_gemm_f16` | `STRATA_PF_GEMM=1` (+ `STRATA_PF_SWITCH_MIN_T`), gemm.cu:1180 | gfx11 WMMA only (`src/prefill/wmma_gemm.cu:679`) - not gfx906 |
| `f16_inplace` | `f16_io_ && beta==0` (gemm.cu:1187 -> 1337) | still `cublasGemmEx f16 out` (1337) |
| hipBLASLt | `STRATA_HIPBLASLT_AVAILABLE` (gemm.cu:1074 bf16, 1191 f16) | not built (no hipblasLt symbol in any binary) |
| `STRATA_DENSE_F32` | gemm.cu:1199 | CUDA/sm60 only |
| `rdna2_sgemm` -> `hipblasSgemm` (no dtype enums!) | `STRATA_RDNA2_SGEMM=all` reaches any AMD device (gemm.cu:972-990) | **only `Gemm::f16`**, and only with `STRATA_HIP_PROMPT_F16=0` |
| direct `Gemm::bf16` sites | prefill.cpp:2586,2588 (hc), 4515,4522 (attn), 5085 (router) | always gemm.cu:1165 `cublasGemmEx` - no alternative on gfx906 |

`STRATA_RDNA2_SGEMM=all` is the only knob that moves *some* chunk GEMMs onto an API without
datatype enums; the direct `Gemm::bf16` sites (and the `K=640` down) still call `hipblasGemmEx`
and still die. The status-10 message the engine prints is from those.

## 6. Fix (no source change)

Configure the build like the working ones:

```
cmake -S . -B build-906 -G Ninja -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
  -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include" \
  -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF
```

Verification without a GPU run:
`nm -D --undefined-only <strata> | grep -i hipblasGemmEx` must print `hipblasGemmEx_v2`.
Older check: `ninja -t commands | grep prefill/gemm.cu` must contain `-isystem /opt/rocm-6.1.0/include`.

Optional follow-up (not required for the fix): make the gfx906 guide/scripts set that flag, and add
a static check that the engine's hipBLAS symbol is the one its headers declare - a header/library
major-version skew is otherwise silent until the first GEMM.
