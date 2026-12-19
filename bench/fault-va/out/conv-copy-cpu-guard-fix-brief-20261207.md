# [Engine] build: the CPU test target silently rots - conversation_copy.hpp demands the CUDA toolkit
(fix brief 2026-12-07; ruled a NEW defect lane by the anchor oracle round 3; parent-verified facts)

## The defect
src/core/conversation_copy.hpp includes <cuda_runtime.h> UNCONDITIONALLY at :9 (landed in
commit 7799b8cd39, dated 2026-10-09, "conversation snapshot/checkpoint copies: private
non-blocking stream instead of the legacy stream (HIP capture conflict)"). Any CPU-only TU
that includes it needs the CUDA/HIP toolkit; the standard CPU regression path
(build-cpu-tests) has not built since - its binaries are stale from 2026-11-20. The guards
the anchor lane added DEPEND on that path (the fixer had to configure a private
build-conv-tests with -I/usr/local/cuda/include + -lcudart as a workaround).

## The verified surface (why "guard the include" is not a one-line wrap)
- The header does not merely include <cuda_runtime.h>: it USES CUDA types in its own inline
  machinery - cudaStream_t / cudaEvent_t vectors at :35-36 ("streams"/"events" pools), plus
  64 CUDA-symbol matches across the file. Wrapping only the #include breaks the types below it.
- Includers (6): src/core/conversation_validation_test.cpp, conversation_snapshot.cpp,
  conversation_copy_streams_test.cpp, conversation_state.cpp, src/program/generate.cpp, and
  include/strata/program/conv_cache.hpp - a PUBLIC header, so the toolkit requirement
  propagates to everything that pulls the conversation-cache API.
- The CPU-side consumers (validation/copy-streams tests, conversation_state) want the
  bookkeeping/validity logic, not the device streams.

## Fix candidates (the oracle rules; the fixer implements)
- C1: a STRATA_NO_CUDA-style guard macro around the CUDA-dependent region (the streams/
  events pools + every CUDA-symbol use) with a CPU fallback (e.g. the pools compile to empty
  / no-op types behind the guard) - the header stays self-contained for CPU TUs; the guard
  must default ON for CUDA (no behavior change on any GPU build) and be opt-in for CPU-only
  builds (the build-cpu-tests target defines it). Risk: the fallback types must not silently
  change behavior for the GPU path - byte-identity gate required.
- C2: move the streams/events machinery into a compiled TU (src/core/conversation_copy.cpp,
  new or existing) with the header exposing only opaque handles - the bigger refactor; kills
  the propagation at the root (conv_cache.hpp includers stop needing the toolkit) but touches
  the public header shape.
- C3 (minimal, honest): keep the include but make the CPU test targets link/find the toolkit
  the way build-conv-tests does (configure-time CUDA::cuda_runtime target if found) - fixes
  the rot without any header change, but does NOT remove the toolkit dependency (the rot
  returns wherever the toolkit is absent).

## Validation (CPU-side, the fixer lane's own scope)
- build-cpu-tests builds green from a clean configure with NO toolkit env hacks (the exact
  thing that is stale since 11-20).
- The anchor lane's guards still pass in build-conv-tests (31/31) AND in the repaired
  build-cpu-tests.
- GPU path byte-identity: build-906/strata sha unchanged (the CURRENT pin 37963ec2d8584560, moved 2026-12-07 by the F1/F2 reword lane, then again by the P8 wave64 lane; was f2d6d2369b8fb983 at that lane - the
  header is compiled into the engine; C1's guard must not alter the CUDA build's bytes).
- ctest -N lists the CPU conversation tests in build-cpu-tests.

## Constraints
- QUEUED behind the P2a fixer on helper-ipc-diet (same branch write scope); [Engine] prefix;
  incremental commits; the parent pushes; no GPU, no boots.
- One problem per PR: this lane touches ONLY the CPU-build rot, nothing else riding those
  files.

## ROUND 1 RULING (oracle, 10:0x - CHANGES; parent-verified IN THE WORKTREE /mnt/srcds/Strata-wt-helper-ipc - the lane's write scope; the main checkout predates 2998f9be26, so its tree cannot arbitrate this lane. THIS SECTION GOVERNS THE FIXER SPEC)

### The corrected surface (the brief's analysis was one file too high)
- THE REAL BLOCKER is src/core/conversation_file.cpp: it includes conversation_copy.hpp
  at :3 and ITSELF calls CUDA directly at ~25 sites (:1770-1944; 38 cuda* mentions
  parent-verified; odr-uses thread_copy_handles() at :1893). Guarding the HEADER alone
  leaves the .cpp uncompilable - C1 is insufficient BY CONSTRUCTION.
- The public-header propagation is FICTION: conv_cache.hpp includes only <cstddef>
  <cstdint> <cstdlib> (:27-29); conversation_copy.hpp appears only in comments (:82/:84).
  C2 is dead (its sole justification does not exist). 4 real includers (snapshot :4,
  file :3, copy_streams_test :4, state :3), not 6 (validation_test is a comment :27).
- TWO commits, not one: 7799b8cd39 (2026-10-09, the header's include) +
  2998f9be26 (2026-11-28, the CPU-path onset: added the include AND the ~25 CUDA calls
  to conversation_file.cpp). The defect report names BOTH.
- The link-level proof: build-conv-tests' conversation_file.cpp.o has 9 undefined cuda*
  symbols and links libcudart; the stale 11-19 build-cpu-tests .o has 0 (it predates
  2998f9be26). Configure is FINE (CMakeCache 12-07 04:20); the COMPILE fails at
  conversation_file.cpp.o.
- The engine pin (f2d6d2369b at that lane; 37963ec2d8584560 since 2026-12-07, moved by the F1/F2 reword lane then the P8 wave64 lane) is WORKTREE-SCOPED and P2a-OWNED (the main checkout's
  build-906 is a different binary) - it is NOT this lane's gate.

### THE RULING: C4 - extend the existing, house-sanctioned test-only shim
- The precedent is ON DISK: tests/core/cuda_runtime.h (the dflash lane's shim, landed
  58034069bb) + its CMakeLists documentation (:555-563): "pin_budget.hpp includes
  <cuda_runtime.h> unconditionally, so a minimal test-only shim lives in tests/core and
  is provided on this target's include path; production builds use the real headers."
- The fix: extend the shim to the ~26 symbols the header PARSES + conversation_file.cpp's
  direct set, and add tests/core BEFORE include on the 5 CPU targets (CMakeLists :255,
  :262, :269, :276, :291). NO production file, NO header, NO engine file - the GPU build
  is untouched BY CONSTRUCTION (zero byte delta, no rebuild, the pin holds trivially).
- C3 rejected (it is the build-conv-tests workaround already - 113 /usr/local/cuda hits
  in its build.ninja; it preserves the rot). C1-plus-25-guards rejected (it touches the
  hot production TU).

### Validation (run + record; never cite)
- rm -rf build-cpu-tests && cmake -S . -B build-cpu-tests -G Ninja
  -DSTRATA_BUILD_CONVERSATION_TESTS=ON; ninja green.
- grep -c /usr/local/cuda build-cpu-tests/build.ninja MUST BE 0 (the rot's signature).
- ctest --output-on-failure in BOTH build-cpu-tests and build-conv-tests - MEASURE the
  counts (the 31/31 claim is unverifiable from disk: no LastTest.log; do not cite it).
- THE PIN GATE for this lane: git diff --name-only touches ONLY CMakeLists.txt +
  tests/core/cuda_runtime.h (no src/, no include/ => the engine bytes cannot move; do
  NOT rebuild or sha build-906).
- THE SHIM-SHADOWING GATE: tests/core goes on -I for the CPU targets ONLY, never global
  (the shim's own header documents the shadowing hazard for GPU targets; the dflash
  lane's 58034069bb fixed exactly that - do not reintroduce it).

### Sequencing
- P2a lands FIRST (it owns build-906 and the engine pin - 37963ec2d8584560 since 2026-12-07, was f2d6d2369b at that lane); this lane REBASES onto it.
- HARD CONSTRAINT: this lane never invokes cmake in build-906.

### THE FIXER SPEC
- ONE commit: "[Engine] build: a CPU-only CUDA shim so the conversation test targets
  build without the toolkit" - the shim extension (the ~26-symbol list: cudaError_t,
  cudaSuccess, cudaErrorMemoryAllocation, cudaStream_t, cudaEvent_t, cudaGetDevice,
  cudaStreamCreateWithFlags, cudaStreamNonBlocking, cudaMemcpyAsync, cudaMemcpyDefault,
  cudaStreamSynchronize, cudaMemGetInfo, cudaEventCreateWithFlags,
  cudaEventDisableTiming, cudaEventRecord, cudaStreamWaitEvent + conversation_file's
  direct set: cudaSetDevice, cudaGetLastError, cudaEventSynchronize, cudaEventDestroy,
  cudaHostRegister, cudaHostRegisterPortable, cudaHostUnregister) + the 5 include-dir
  lines + a comment at CMakeLists :241 naming the defect and the 2998f9be26/7799b8cd39
  pair. Do NOT touch conversation_copy.hpp, conversation_file.cpp, conv_cache.hpp, or
  build-906.
