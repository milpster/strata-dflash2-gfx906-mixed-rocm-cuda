2026-12-05 - helper-ipc-diet round 2, correction 5: dflash_head_bf16_test is not a round-1 regression

Measured, not inferred.

Reproduction: clean detached worktree at 6ca510b9f2 (/mnt/srcds/Strata-wt-dflashhead-6ca510),
same compiler and flags as build-906 - 11 errors, identical to the current tree:
cudaGetDeviceCount / cudaStream_t / cudaStreamCreate / cudaMalloc / cudaMemcpy* / cudaFree
all "not declared in this scope".

Cause (proved by include-path experiments, not guessed): a CPU-only stub header
tests/core/cuda_runtime.h (added by 7baf1501c3, 2026-11-19, for native_mlock_test) SHADOWS
include/strata/platform/hip_compat/cuda_runtime.h. dflash_head_bf16_test carries
-I<src>/tests/core (CMakeLists.txt:2092), and -I paths are searched before -isystem paths
regardless of order, so the stub always wins. The stub declares only the host API
(cudaHostAlloc/cudaFreeHost/cudaHostRegister/cudaHostUnregister/cudaGetLastError) and no
device API.

Proof: (a) the preprocessor's dependency list names tests/core/cuda_runtime.h, not
hip_compat's; (b) reordering so hip_compat comes first still gives 11 errors (the -I wins by
the search rules); (c) dropping tests/core from the include path gives 0 errors.

Attribution: PRE-EXISTING at 6ca510b9f2. NOT caused by round 1, and not explained by
889d81c016 either - that commit adds dflash_tap_collect_test, which has the same
-I tests/core (CMakeLists.txt:2100) and the same failure for the same reason (verified: it
fails on cudaMemcpy/cudaMemcpyDeviceToHost today). Both targets were broken when their include
directory was wired; neither was ever compiled by a full build until now. Not a boot blocker
(neither target is in the default build set). Not fixed here: renaming the stub or dropping the
include dir is a separate change.
