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
- GPU path byte-identity: build-906/strata sha unchanged (pinned f2d6d2369b8fb983... - the
  header is compiled into the engine; C1's guard must not alter the CUDA build's bytes).
- ctest -N lists the CPU conversation tests in build-cpu-tests.

## Constraints
- QUEUED behind the P2a fixer on helper-ipc-diet (same branch write scope); [Engine] prefix;
  incremental commits; the parent pushes; no GPU, no boots.
- One problem per PR: this lane touches ONLY the CPU-build rot, nothing else riding those
  files.
