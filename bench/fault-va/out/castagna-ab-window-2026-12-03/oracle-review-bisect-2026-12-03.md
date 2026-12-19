# Oracle review of the prefill-GEMM bisect and diagnosis, 2026-12-03

Read-only review. No GPU, no boot. Everything below is from files or from the
existing ab3 build (built by the fixer before this review; I only inspected it).

VERDICT: APPROVED-WITH-NOTES.
  The mechanism is sound and the fix is correct and already verified at symbol
  level (ab3 = U hipblasGemmEx_v2). No blocker for the re-pin.
  Two claims in the artifacts are factually wrong and must be corrected before
  either document is cited again (items N1, N2 below). Neither changes the fix.

## a. Is the header-skew mechanism sound? YES, with one version correction

Confirmed independently:

| claim | evidence |
|---|---|
| /opt/rocm-6.1.0 hipBLAS is 2.1.0 | /opt/rocm-6.1.0/include/hipblas/hipblas-version.h:34-36 (Major 2, Minor 1) |
| 3.x hipBLAS is what /usr/include carries | /usr/include/hipblas/hipblas-version.h:33-35 (Major **3**, Minor 1) - the bisect's "hipBLAS 3.6" (bisect §3) is **wrong**; the diagnosis' "3.1" is right |
| 2.1 header has the V2 alias | hipblas.h:26734 `#define hipblasGemmEx hipblasGemmEx_v2`; typedef at :503-506; alias block :26728-26740 |
| 2.1 header has the legacy enum | hipblas.h:527-556: HIPBLAS_R_16F=150, R_32F=151, R_16B=168 ... INVALID=255 |
| legacy entry takes that enum for a/b/c **and computeType** | hipblas.h:23581-23602 (hipblasDatatype_t aType/bType/cType/computeType); _v2 entry at :23605 (hipDataType) |
| the 2.1 library exports both | nm -D --defined-only /opt/rocm-6.1.0/lib/libhipblas.so.2.1.60100 -> T hipblasGemmEx, T hipblasGemmEx_v2 (same for /opt/rocm-6.4.4/lib/libhipblas.so.2) |
| 3.1 header has no legacy enum | grep '= 150,' /usr/include/hipblas/hipblas.h -> empty; modern decl at :23710; HIPBLAS_V2 self-defined only at :25865-25866, i.e. **after** the declarations |
| the compat header forces V2 | include/strata/platform/hip_compat/cublas_v2.h:4-7 (define before the include), :15 cublasGemmEx->hipblasGemmEx, :19 CUBLAS_COMPUTE_32F, :22 CUDA_R_16BF |
| ab2's HIP TUs had no ROCm include path | build-native-906-ab2/CMakeCache.txt CMAKE_HIP_FLAGS = `-I/tmp/opencode/hip610-overlay --gcc-install-dir=... -Xcompiler -fPIC`; build.ninja gemm.cu FLAGS identical; build-906's gemm.cu FLAGS carry `-isystem /opt/rocm-6.1.0/include` |
| the overlay covers hip/ only | /tmp/opencode/hip610-overlay/ contains hip/ alone; `diff -rq /tmp/opencode/hip610-overlay/hip /opt/rocm-6.1.0/include/hip` -> no output (byte-identical) |
| ab2 links the 2.1 lib | build.ninja: /opt/rocm-6.1.0/lib/libhipblas.so.2.1.60100 |
| status 10 = INVALID_ENUM, 7 = NOT_SUPPORTED | hipblas.h:404-415 |

Symbol check on real binaries (nm -D --undefined-only):

| binary | symbol |
|---|---|
| run/fsclamp-ref-pin-20261203/rpcw-hip/strata (4b8251e9) | hipblasGemmEx_v2 |
| run/castagna-ab-pin-wt-20261203/rpcw-hip/strata (c09c8a3a = build-native-906-ab) | hipblasGemmEx |
| run/castagna-ab-pin-20261203/rpcw-hip/strata (1d9362ef = build-native-906-ab2) | hipblasGemmEx |
| build-906 / build-906-stage3 | hipblasGemmEx_v2 |

Call sites unchanged: `git diff 564e1dbbea 321023f602` -> gemm.cu 9 lines,
prefill.cpp 523 lines but 0 changed `gemm_.` call lines, 0 changed
cublasGemmEx lines. The bisect's "the calls did not change" holds.

The direct proof the bisect lacks (I ran it): preprocess a probe with the ab2
flags plus the fix's path and with -H -
  `clang++ -x c++ -DHIPBLAS_V2 -I/tmp/opencode/hip610-overlay -isystem /opt/rocm-6.1.0/include -E -H`
  -> `. /opt/rocm-6.1.0/include/hipblas/hipblas.h`
  without the -isystem -> `. /usr/include/hipblas/hipblas.h`
So the object built from /usr/include/hipblas (hipDataType values, plain name)
binds, at run time, to the 2.1 legacy entry (150+ enum). Status 10 follows.
Mechanism: SOUND.

## b. Is the fix correct and complete? YES - and it is already built

build-native-906-ab3 (sha256 28c31860..., mtime 2026-12-03 04:33:38) exists and:

- gemm.cu FLAGS = `-I/tmp/opencode/hip610-overlay -isystem /opt/rocm-6.1.0/include
  --gcc-install-dir=... -Xcompiler -fPIC -O3 ...`
- nm -> **U hipblasGemmEx_v2**
- DEFINES identical to ab2 (`-DSTRATA_ENABLE_DFLASH2=1 ... -DSTRATA_PREFILL_MMQ=1 ...`);
  CMakeCache diff ab2 vs ab3 is only CMAKE_HIP_FLAGS and the build dir.

Include-path order: no risk. clang searches -I dirs, then -isystem dirs, then the
standard system dirs; /usr/include is last, so /opt/rocm-6.1.0/include wins for
hipblas/ even with the overlay first (overlay has no hipblas/). Proven by the -H
run above, not just by reading the spec. hip/ still resolves to the overlay,
whose content is byte-identical to /opt/rocm-6.1.0/include/hip, so nothing there
changes.

Deviation from the briefing, harmless: the fixer put `-isystem /opt/rocm-6.1.0/include`
after `-I...overlay` rather than appending it at the end of CMAKE_HIP_FLAGS.
Equivalent for resolution; no action.

Other header families that gemm.cu / the prefill TUs include:

| family | in /opt/rocm-6.1.0/include | in /usr/include | compiled in ab2/ab3? |
|---|---|---|---|
| hipblaslt | no | no | no (STRATA_HIPBLASLT_AVAILABLE undefined: 0 matches in build.ninja) |
| rocblas | 4.1.0 | **5.1.0** | no (STRATA_ROCBLAS_AVAILABLE undefined: 0 matches) |
| hiprand / hipsolver / hipfft / hipsparse | n/a | present | never included anywhere in src/ or include/ |

So there is no second *live* skew in ab2/ab3. There is one latent one: if anyone
ever configures with -DSTRATA_ROCBLAS_AVAILABLE, the 5.1 headers in /usr/include
would pair with librocblas.so.4 (4.1 from rocm-gfx906-xnack) - same class of bug.
ab3 happens to mask it by putting the 2.1 tree first. Worth a follow-up: a
configure-time check that the hipblas/rocblas header version equals the imported
target's library version, or drop the overlay and always pass the ROCm include.

Runtime note (not the fix, but the next boot must not fool anyone): ld.so.conf
lists /opt/rocm-6.4.4 (/etc/ld.so.conf.d/10-rocm-opencl.conf), so a bare `ldd`
resolves libhipblas.so.2/libamdhip64.so.6/librocblas.so.4 to 6.4.4. 6.4.4's
hipblas is also 2.1.0 with the same two symbols, so the _v2 binary resolves
correctly either way, but the engine must be booted with the machine-facts env
and asserted via /proc/<pid>/maps as the pin README already says.

## c. Second latent skew in the ab/ab2 configure? One of the same class, not live

Full CMAKE_CACHE diff ab2 vs the working build-906, filtered to flags/paths:

- CMAKE_HIP_FLAGS - the known one.
- C/CXX compilers: build-906 configured with /usr/bin/cc and /usr/bin/c++
  (gcc-14), ab2 with gcc-15/g++-15. Not a header/library skew for ROCm (both HIP
  TUs use --gcc-install-dir=.../15), but it is a second variable between the
  "working" and "failing" builds. Say so in the write-up instead of implying
  ab2 differs from build-906 only in the hipblas line.
- STRATA_BUILD_TESTS / STRATA_BUILD_RAM_POOL_TEST on vs off; STRATA_NATIVE_MOE_EXP=ON
  (the intended ab delta). Nothing else that touches headers, link paths or ROCm.
- STRATA_PREFILL_MMQ=OFF in the cache but the TU is built with
  **-DSTRATA_PREFILL_MMQ=1** (CMakeLists.txt:3093, unconditional in the gfx906
  branch). So "ab2 defines: PREFILL_MMQ=OFF" describes a cache value, not what
  the compiler saw; the engine logs "prefill mmq: off (env=0) [built=1]" for the
  same reason. ab3 matches ab2 here, so the fix is unaffected, but the wording
  will confuse the next reader.

Also worth recording: the window's first two A0 attempts (02:23:53 and 02:37:51,
both on d270c778) did **not** die of the GEMM bug - they died with
"prefill: the expert source could not copy experts ... of layer 0"
(A0-r1-engine.log:119-120). Only the 02:59:23 leg (pin c09c8a3a) ends in
"cublasGemmEx f16 out: cuBLAS status 10" (A0-r1-engine.log:318). The status-10
series is real (A1/A2/A3 logs too), but those two legs belong to a different
fault and should not be counted as GEMM evidence.

## d. The two probe corrections: the withdrawal is right, the reason is wrong

The "61-token probe passed" is real and was **not** a cache hit, and it was not
"served before the first GEMM" on some other build:

- A0-engine.log:133 - "prompt 61 tokens = 0 reused + 61 read in 1475 ms
  (41.3 tok/s), 17 generated". Zero reused: the prompt was prefilled.
- The binary behind that boot is d270c778 = /mnt/srcds/Strata/build-cast-native-906-ab/strata
  (ab-window-run.log:11 want_sha=d270c778...; logs/TEST-AB-ENGINE-identity.txt).
- d270c778 has the **same skew**: its CMakeCache CMAKE_HIP_FLAGS is the overlay
  line with no /opt/rocm-6.1.0/include, and nm shows **U hipblasGemmEx**.

So a skewed binary prefilled 61 tokens without hitting the error. The statement
"every hipblasGemmEx in these binaries returns 10, whatever T/N/K - consistent
with all observed legs" is true about the call, but the size-independence
conclusion drawn from it is not: at request level the 61-token case escapes.

Why (best available, not proven): the small prompt did not run the GEMM prefill
path. A0-engine.log has no "strata prefill timing" line (only "decode timing",
:132), while the working 5252-token run prints them (TEST-FSCLAMP-engine.log:82-87);
and 41.3 tok/s is decode-level, not the 123.6 tok/s the same box reached on the
5252-token prefill (TEST-FSCLAMP-engine.log:103). kGemmT=8
(src/qwen35/q36_engine.cu:1565) would still put T=61 on the GEMM route, so the
gate is somewhere above that (server-side small-prompt handling). I did not pin
it; do not assert a threshold until someone measures one.

Consequences:
- N2: rewrite the withdrawal as "the probe ran d270c778, a build with the same
  skew, with 0 reused; it passed because a small prompt does not take the GEMM
  prefill path (unverified exactly where)". Drop "cache hit" and drop
  "size-independent" as written; keep "no hipBLAS size limit".
- A short-prompt smoke test can pass on a broken build. Never validate this fix
  with a 61-token request; validate with nm plus a chunk-scale leg.
- The 5252-token 11-23 success is fully consistent: that binary is _v2
  (4b8251e9, nm verified). Nothing there needs correcting.

## Mandatory corrections before these documents are cited

1. N1 - bisect §3: the /usr/include hipBLAS is **3.1.0**, not 3.6.
2. N2 - diagnosis "probe-note correction": the 61-token pass was on a skewed
   binary (d270c778) with 0 reused; it is not a cache hit, and the failure is
   not size-independent at request level. Add the short-prompt validation rule.
3. Optional but cheap - say that build-906 differs from ab2 in the C/CXX
   compiler as well as the HIP flags, and that the ab/ab2 "PREFILL_MMQ=OFF" is a
   cache value while the TUs compile with -DSTRATA_PREFILL_MMQ=1.
4. Follow-up (not this window) - drop the /tmp overlay (byte-identical to
   /opt/rocm-6.1.0/include/hip) and add a configure-time header-vs-library
   version check for hipblas and rocblas.

Fix verdict: correct, complete for this window, and confirmed by nm on ab3
(28c31860..., U hipblasGemmEx_v2). Re-pin and fire the A0 leg.
