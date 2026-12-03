// hip_module_probe.cpp - the cheapest GPU discriminator for the gfx906
// "invalid device function" blocker.  Standalone: no strata headers, no build
// system.  It answers ONE question that static analysis cannot:
//
//   does the gfx906 code object that the failing guard carries LOAD and RESOLVE
//   in this runtime, when loaded directly?
//
//   hipModuleLoadData on the extracted object == hipSuccess
//   hipModuleGetFunction(mangled name)      == hipSuccess
//     -> the code object and the name are good; the defect is in the executable's
//        registration path, not in what was compiled.
//   either fails
//     -> the code object itself is rejected by the loader; the registration path
//        is not the problem.
//
// Build (no GPU needed to build).  Verified on this box 2026-12-03: builds and links, NEEDED
// libamdhip64.so.6 resolved from /opt/rocm-6.1.0/lib, nothing not-found.  The two flags that
// matter are both machine-facts traps, not style:
//   --gcc-install-dir  the default gcc-16 libstdc++ does not compile with clang 17's HIP wrapper
//   -L /opt/rocm-6.1.0/lib  without it the link picks up /opt/rocm's libamdhip64.so.7
//   /opt/rocm-6.1.0/bin/hipcc --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 \
//     --offload-arch=gfx906 -O2 -L/opt/rocm-6.1.0/lib -Wl,-rpath,/opt/rocm-6.1.0/lib \
//     -o hip_module_probe hip_module_probe.cpp
//
// Run (prod must be down; GPU0 free; BOTH visibility vars cleared):
//   env -u CUDA_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES \
//     LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib \
//     HSA_OVERRIDE_GFX_VERSION=9.0.6 \
//     ./hip_module_probe guard.gfx906.o
//
// argv[1] may be either the unbundled gfx906 ELF object (extracted with
// clang-offload-bundler from .hip_fatbin) or the raw .hip_fatbin section dump;
// hipModuleLoadData takes the code object, so pass the unbundled .o.
//
// Also run it against dequant_s2_parity's extracted .o as the control: same
// shell, same env, one PASS and one FAIL is the split we are looking for.

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const char* KERNEL =
    "_ZN6strata7kernels20native_gu_lds_kernelILi22ELi1ELb1EEEvPKyPKiS5_S5_"
    "PK10block_q8_1NS0_18NativeExpertLayoutEPfSA_";

#define CHK(expr)                                                              \
    do {                                                                       \
        hipError_t e_ = (expr);                                                \
        std::printf("  %-46s %s\n", #expr, hipGetErrorString(e_));             \
        if (e_ != hipSuccess) return 2;                                        \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <code-object.o> [mangled-name]\n", argv[0]);
        return 64;
    }
    const char* name = argc > 2 ? argv[2] : KERNEL;

    int dev = 0;
    hipError_t e = hipGetDevice(&dev);
    if (e != hipSuccess) {
        std::printf("hipGetDevice: %s\n", hipGetErrorString(e));
        return 2;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess)
        std::printf("agent %d: %s   gcnArchName %s\n", dev, prop.name, prop.gcnArchName);

    std::FILE* f = std::fopen(argv[1], "rb");
    if (!f) {
        std::perror(argv[1]);
        return 2;
    }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::rewind(f);
    std::vector<char> buf((size_t) n);
    if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) {
        std::fclose(f);
        return 2;
    }
    std::fclose(f);
    std::printf("code object %s, %ld bytes\n", argv[1], n);

    std::printf("-- hipModuleLoadData\n");
    hipModule_t mod = nullptr;
    CHK(hipModuleLoadData(&mod, buf.data()));

    std::printf("-- hipModuleGetFunction\n");
    hipFunction_t fn = nullptr;
    CHK(hipModuleGetFunction(&fn, mod, name));

    std::printf("-- hipFuncGetAttributes\n");
    hipFuncAttributes attr{};
    hipError_t ea = hipFuncGetAttributes(&attr, (const void*) fn);
    std::printf("  attributes: %s  lds=%zu  regs=%d  maxThreads=%d\n",
                hipGetErrorString(ea), attr.sharedSizeBytes, attr.numRegs, attr.maxThreadsPerBlock);

    std::printf("RESULT: code object loads, function resolves, attributes %s\n",
                ea == hipSuccess ? "readable" : "NOT readable");
    (void) hipModuleUnload(mod);
    return ea == hipSuccess ? 0 : 3;
}
