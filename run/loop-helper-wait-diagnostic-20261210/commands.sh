#!/usr/bin/env bash
# Diagnostic build lane for 8d5e967d1b (helper wait trace). Offline: compile + link only.
# Workdir: /mnt/srcds/Strata/run/loop-helper-wait-diagnostic-20261210
set -euo pipefail
RUN=/mnt/srcds/Strata/run/loop-helper-wait-diagnostic-20261210
BASE=/mnt/srcds/Strata-wt-looped

# 1. source snapshot (no Git state mutation)
mkdir -p "$RUN/src" "$RUN/objects" "$RUN/logs"
git -C "$BASE" archive 8d5e967d1b | tar -x -C "$RUN/src"

# 2. patch: $RUN/helper_wait_trace.patch (apply-check: git -C "$BASE" apply --check ...)
# 3. compile the one changed TU with build-looped's exact Release flags
ccache /usr/bin/c++ \
 -DSTRATA_ENABLE_DFLASH2=1 -DSTRATA_HIP_GFX906=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=8 -DSTRATA_VERSION=\"0.1.57\" -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 \
 -I"$RUN/src/include" -I"$BASE/build-looped/_deps/strata_llamacpp-src/ggml/src/../include" -isystem "$RUN/src/include/strata/platform/hip_compat" -isystem /opt/rocm-6.1.0/include \
 -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror=return-type \
 -MD -MT "$RUN/objects/remote_experts.cpp.o" -MF "$RUN/objects/remote_experts.cpp.o.d" \
 -o "$RUN/objects/remote_experts.cpp.o" -c "$RUN/src/src/core/remote_experts.cpp"

# 4. replace the archive member in a COPY (the audited build dir stays read-only)
cp "$BASE/build-looped/libstrata_engine.a" "$RUN/objects/libstrata_engine_trace.a"
ar r "$RUN/objects/libstrata_engine_trace.a" "$RUN/objects/remote_experts.cpp.o"

# 5. link the diagnostic engine from build-looped (cwd) with every other object read-only
cd "$BASE/build-looped"
/opt/rocm-6.1.0/llvm/bin/clang++ \
 --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include -O3 -DNDEBUG --offload-arch=gfx906 \
 CMakeFiles/strata.dir/src/program/generate.cpp.o \
 "$RUN/objects/libstrata_engine_trace.a" libstrata_prefill.a libstrata_spec.a "$RUN/objects/libstrata_engine_trace.a" \
 libstrata_kernels.a libstrata_core.a libstrata_kernels_cpu.a ggml/src/libggml-cpu.a \
 /opt/rocm-6.1.0/lib/libhipblas.so.2.1.60100 libstrata_mmq.a /opt/rocm-6.1.0/lib/libamdhip64.so.6.1.60100 \
 /opt/rocm-6.1.0/lib/libamdhip64.so.6.1.60100 ggml/src/libggml-base.a -lm -lgcc -lgcc -lgcc -lgcc \
 -o "$RUN/strata-helper-wait-trace"
