// engine/src/nemochonk/nc_dflash2_hproj_device.cuh
//
// Bounded CUDA/HIP DFlash2 selector hidden-projection launcher. Projects the 15
// draft slots from activation row 1 through the dense BF16
// candidate_selector.hidden_projection.weight [256, 3072] into hid rows 0..14
// with one M=15 nc_linear call.
//
// Validation runs before any launch through
// dflash2_hproj_launch_args() (nc_dflash2_hproj_launch.hpp), which applies the
// approved nc_dflash2_hproj_plan.hpp checks to the actual pointers and weight
// view: the manifest-feeding config fields (tap count/target layer ids, hidden
// and intermediate size, q/kv and conv widths, layer count, selector rank,
// draft vocabulary, dtype and the causal/bias/tie flags), dense BF16
// [256, 3072] weight contained at the manifest slab offset, input/output
// presence, 16-byte alignment and declared byte capacities, overflow-checked
// offsets, per-row 16-byte alignment and pairwise disjoint accessed ranges. Only
// those accessed ranges are checked; allocator slack, unused declared capacity,
// input row 0 and other tensors in the slab remain caller preconditions.
//
// Arguments: a = input + 6144 (contiguous [15, 3072] BF16 row-major), c =
// output + 0 (contiguous [15, 256] BF16 row-major), M=15, N=256, K=3072,
// scratch=nullptr, A_act_img=nullptr, act_scratch=nullptr, scratch_elems=0.
// This is the mandatory null-scratch policy; no scratch can be passed and no
// scratch conversion path is reachable.
//
// The cublas handle is required: nc_bf16_linear calls cublasSetStream before
// choosing the BF16-tensor-core, WMMA or chunked-GEMV route. A null stream is
// the default stream, matching the other draft device launchers.
//
// Numerical route (M=15 > 6, W.bf16 non-null, scratch=nullptr): the M <= 8 GEMV
// early return and both scratch staging branches are skipped, so nc_bf16_linear
// runs cuBLAS BF16 GEMM when caps.bf16_tc, else CUDA WMMA when sm >= 70 with
// K % 32 == 0 and 16-byte-aligned A/W (both guaranteed by the validated plan),
// else chunked 4-row GEMV (15 => 4+4+4+3). HIP compiles the WMMA branch out.
// On CUDA sm_70/sm_75 the WMMA route stages every A and W element as FP16, which
// is exact only for |x| in [2^-14, 65504]: larger values saturate to +-65504,
// smaller ones lose mantissa bits as FP16 subnormals and round to zero below
// about 2^-25, and NaN becomes -65504 through the clamp. Outputs can therefore
// differ from the cuBLAS BF16 route and from the pinned TensorFold GEMV path;
// gfx906 classifies as no-BF16-TC and takes the chunked GEMV fallback. No
// GPU-bit parity is claimed on any route.
//
// nc_linear returns void and its kernels are asynchronous. A true return means
// validation passed and the single nc_linear call was invoked; it does not mean
// any launch was accepted, ran or succeeded. This launcher does not
// synchronize, poll or query CUDA/HIP errors, allocates nothing and wires no
// engine runtime. The caller owns the handle, stream, buffers, weight slab and
// weight storage, must keep all of them valid until the stream completes, and
// must check the stream error at the stream boundary. No GPU-bit parity with
// the pinned TensorFold route is claimed.
#pragma once

#include "strata/nemochonk/nc_dflash2_hproj_launch.hpp"
#include "nc_kernels.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace strata::nemochonk {

bool nc_dflash2_hproj_project_bf16(
    cublasHandle_t handle,
    const Dflash2Config& cfg,
    const __nv_bfloat16* input,
    uint64_t input_bytes,
    __nv_bfloat16* output,
    uint64_t output_bytes,
    const NcLinearWeight& weight,
    const void* weight_slab,
    uint64_t weight_slab_bytes,
    cudaStream_t stream,
    std::string* err = nullptr);

} // namespace strata::nemochonk
