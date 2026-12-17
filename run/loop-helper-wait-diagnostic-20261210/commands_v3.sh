#!/usr/bin/env bash
# v3 diagnostic build lane for base 8d5e967d1b (helper wait trace). Offline: compile + link only.
# Workdir: /mnt/srcds/Strata/run/loop-helper-wait-diagnostic-20261210
# Every step logs the exact command line and its exit status, plus whatever the tool printed.
set -euo pipefail
RUN=/mnt/srcds/Strata/run/loop-helper-wait-diagnostic-20261210
BASE=/mnt/srcds/Strata-wt-looped

DEFS=(-DSTRATA_ENABLE_DFLASH2=1 -DSTRATA_HIP_GFX906=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=8 -DSTRATA_VERSION=\"0.1.57\" -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1)
INCS=(-I"$RUN/src/include" -I"$BASE/build-looped/_deps/strata_llamacpp-src/ggml/src/../include" -isystem "$RUN/src/include/strata/platform/hip_compat" -isystem /opt/rocm-6.1.0/include)
FLAGS=(-O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror=return-type)

run_logged() {
  local log="$1"; shift
  {
    printf 'cwd=%s\n$' "$PWD"
    printf ' %q' "$@"
    printf '\n--- compiler/tool output ---\n'
    "$@" 2>&1
    local rc=$?
    printf '\n--- exit=%d ---\n' "$rc"
    exit "$rc"
  } | tee "$log"
}

echo "== compile remote_experts.cpp =="
run_logged "$RUN/logs/compile-remote_experts-v3.log" \
  ccache /usr/bin/c++ "${DEFS[@]}" "${INCS[@]}" "${FLAGS[@]}" \
  -MD -MT "$RUN/objects/remote_experts.cpp.o" -MF "$RUN/objects/remote_experts.cpp.o.d" \
  -o "$RUN/objects/remote_experts.cpp.o" -c "$RUN/src/src/core/remote_experts.cpp"
echo "remote_experts logged above"

echo "== compile expert_helper_socket.cpp (-mavx2) =="
run_logged "$RUN/logs/compile-expert_helper_socket-v3.log" \
  ccache /usr/bin/c++ "${DEFS[@]}" "${INCS[@]}" "${FLAGS[@]}" -mavx2 \
  -MD -MT "$RUN/objects/expert_helper_socket.cpp.o" -MF "$RUN/objects/expert_helper_socket.cpp.o.d" \
  -o "$RUN/objects/expert_helper_socket.cpp.o" -c "$RUN/src/src/core/expert_helper_socket.cpp"
echo "expert_helper_socket logged above"

echo "== archive copy + replace both members =="
cp "$BASE/build-looped/libstrata_engine.a" "$RUN/objects/libstrata_engine_trace_v3.a"
ar r "$RUN/objects/libstrata_engine_trace_v3.a" "$RUN/objects/remote_experts.cpp.o" "$RUN/objects/expert_helper_socket.cpp.o"
echo "ar exit=$?"

echo "== link v3 binary =="
cd "$BASE/build-looped"
run_logged "$RUN/logs/link-strata-helper-wait-trace-v3.log" \
  /opt/rocm-6.1.0/llvm/bin/clang++ \
  --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include -O3 -DNDEBUG --offload-arch=gfx906 \
  CMakeFiles/strata.dir/src/program/generate.cpp.o \
  "$RUN/objects/libstrata_engine_trace_v3.a" libstrata_prefill.a libstrata_spec.a "$RUN/objects/libstrata_engine_trace_v3.a" \
  libstrata_kernels.a libstrata_core.a libstrata_kernels_cpu.a ggml/src/libggml-cpu.a \
  /opt/rocm-6.1.0/lib/libhipblas.so.2.1.60100 libstrata_mmq.a /opt/rocm-6.1.0/lib/libamdhip64.so.6.1.60100 \
  /opt/rocm-6.1.0/lib/libamdhip64.so.6.1.60100 ggml/src/libggml-base.a -lm -lgcc -lgcc -lgcc -lgcc \
  -o "$RUN/strata-helper-wait-trace-v3"
echo "link logged above"
