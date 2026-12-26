// engine/src/nemochonk/nc_arch_policy.cuh - Pure host GPU route-selection policy for the nc engine.
// No CUDA or HIP headers here on purpose: nc_classify_device() is a pure function of the values the runtime probe
// reads, so it stays unit-testable on a machine with no GPU (nc_arch_policy_test.cpp).
#pragma once

#include <cstddef>
#include <string_view>

namespace strata::nemochonk {

// Which product kernel the prefill / dense-GEMM routes take on a device, resolved once per device.
struct NcDeviceCaps {
    int sm = 80;                 // major*10+minor as the runtime reports it (HIP: a GCN stand-in, see below)
    bool bf16_tc = true;         // BF16 tensor-core GEMM route (cublasGemmEx with CUDA_R_16BF) is available
    bool fp32_prefill = false;   // lossless FP32-SIMT prefill route instead of the BF16 / FP16 routes
};

// Case-insensitive prefix match against the Vega20/MI50/MI60 gfx names (silicon has no BF16 matrix unit).
inline bool nc_is_vega20_arch(std::string_view base) noexcept {
    for (const std::string_view name : {"gfx900", "gfx902", "gfx904", "gfx906"}) {
        if (base.size() < name.size()) continue;
        bool same = true;
        for (size_t i = 0; i < name.size(); ++i) {
            char a = base[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (a != name[i]) { same = false; break; }
        }
        if (same) return true;
    }
    return false;
}

// HIP reports GCN parts with an NVIDIA-shaped compute capability: gfx906 comes back as "9.0", so an sm >= 80
// test reads it as an Ampere-class card and selects a BF16 tensor-core GEMM the silicon cannot run. Only the
// families below are re-read from gcnArchName; every other backend, and every HIP family without device
// evidence in the installed rocBLAS/Tensile library, keeps the historical sm rule untouched.
//   gfx900 gfx902 gfx904 gfx906 : Vega20/MI50/MI60 - no BF16 matrix unit, so the FP32 route takes over
//                                  (rocBLAS 6.1 ships tuned SS kernels for gfx900/gfx906; gfx902/gfx904 share
//                                  the family, no separate library entries observed).
//   gfx908 gfx90a gfx940 gfx942 : BF16 matrix units exist; unchanged.
//   gfx1030 gfx1100 gfx1201 ... : RDNA; unchanged (historical rule, no device evidence to change it).
inline NcDeviceCaps nc_classify_device(bool hip_backend, int major, int minor, std::string_view gcn_arch) noexcept {
    NcDeviceCaps caps;
    caps.sm = major * 10 + minor;
    caps.bf16_tc = caps.sm >= 80;
    caps.fp32_prefill = caps.sm < 70;
    if (!hip_backend) return caps;

    std::string_view base = gcn_arch;  // "gfx906:xnack-" -> "gfx906"
    const size_t colon = base.find(':');
    if (colon != std::string_view::npos) base = base.substr(0, colon);
    if (nc_is_vega20_arch(base)) {
        caps.bf16_tc = false;
        caps.fp32_prefill = true;
    }
    return caps;
}

}  // namespace strata::nemochonk
