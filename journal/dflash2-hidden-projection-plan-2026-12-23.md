2026-12-23 DFlash2 selector hidden projection validation/plan (host header + host test only)

Scope: host-only validation/planning for pinned 15-row selector hproj (x row 1, hidden 3072, rank 256, output 15x256 BF16); no device launch, runtime allocation/wiring, selector implementation, hidden chunking or other runtime behavior changes.

Files:
- engine/include/strata/nemochonk/nc_dflash2_hproj_plan.hpp (new)
- engine/tests/nemochonk/test_dflash2_hproj_plan.cpp (new)
- engine/CMakeLists.txt (register test_dflash2_hproj_plan)
- engine/src/nemochonk/pack/CMakeLists.txt (register test_dflash2_hproj_plan)

Plan behavior:
- Pins block_size 16, hidden 3072, rank 256; input row start 1, 15 contiguous rows (input required capacity 16 rows = 98304 B), output 15x256 (7680 B); dense BF16 weight [256, 3072] = 1572864 B.
- Reuses published config constants and dflash2_weight_plan_build() to locate candidate_selector.hidden_projection.weight, validate shape/size/manifest offset (94371840 B after fc.weight) and require the actual BF16 weight view at slab + manifest offset.
- Validates weight slab (present, 16-byte aligned, positive capacity, range overflow) and weight actuals (qtype BF16, !is_fp8, dims, non-null, 16-byte aligned, slab-contained); input/output presence, 16-byte alignment, capacities (>= 98304/7680), overflow-checked element/byte offsets and every accessed row pointer; pairwise disjoint accessed ranges (input rows 1..15, output rows 0..14, weight). Only accessed ranges checked; input row 0, allocator slack, unused capacity and other slab tensors remain caller preconditions.
- Rejects non-null scratch or nonzero scratch_elems to enforce the M=15 scratch=nullptr nc_linear policy. Documents merge route: nc_linear M>6 BF16 -> nc_bf16_linear(..., scratch); scratch=nullptr skips M<=8 GEMV and FP32/F16 scratch conversion; bf16_tc -> cuBLAS BF16 GEMM (F32 compute), else non-HIP CUDA sm>=70 K%32==0 A/W 16-aligned -> WMMA, else chunked 4-row GEMV (15 => 4+4+4+3); HIP has no WMMA branch so without bf16_tc falls to chunked GEMV.
- Documents pinned route/differences: pinned encodeDf2Dense rows=15 N=256 K=3072 fails WMMA64 gate (N<4096) -> nc_layers.encodeDense; N=256>16, rows=15 -> multiIdx(15) if present in runtime pipes table (nemochonk_pipes.zig/spv.zig absent from pin, unverified), else concurrent 8+7 GEMV path. No GPU-bit parity claimed.
- Fail closed: local plan assigned only on success; output untouched on rejection.

Focused validation:
- cmake -S /mnt/srcds/land-nemochonk/merge/engine -B /mnt/srcds/land-nemochonk/verify_st/build-cpu-check: exit 0.
- cmake --build /mnt/srcds/land-nemochonk/verify_st/build-cpu-check --target test_dflash2_hproj_plan -j 4: exit 0.
- /mnt/srcds/land-nemochonk/verify_st/build-cpu-check/test_dflash2_hproj_plan: exit 0, PASS 1/6..6/6.
- ctest --test-dir /mnt/srcds/land-nemochonk/verify_st/build-cpu-check -R '^test_dflash2_hproj_plan$' --output-on-failure: exit 0, 1/1 passed.

Hashes:
- nc_dflash2_hproj_plan.hpp e373bfb596a721196daf7797425ff2d9340c3b3bb319f4034d7314b9f05ec7ec
- test_dflash2_hproj_plan.cpp cf7f8781f4725333868163bc5e245a490ebc9e55ee0635cf4fe3aa182f7e5bbf
- engine/CMakeLists.txt 7264640d89b670366671e96f3b09544ef71b8b8f1b39538bba4ddcdc665611b8
- engine/src/nemochonk/pack/CMakeLists.txt 8907117a5d751c9eeeb2b4a7e06e3dc59e7638060277b1359254343a0809a6fd

Skips: pack build target not built in the initial CPU-only run (CPU build dir has STRATA_BUILD_NEMOCHONK_PACK=OFF); no GPU runtime/device/prod/network/staging/commit; pinned pipes.zig/spv.zig unavailable so multiIdx(15)/SPIR-V semantics remain unverified.

Follow-up 2026-12-23 (independent audit ses_d630761c3ffeMd0uEsjzJeTytc):
- Header includes nc_dflash2_buffers.hpp and calls dflash2_buffer_detail::validate_published_geometry() before planning, pinning tap_mode, tap count/target layer ids, conv/head/layer/vocab/dtype/layer schedule and all published fields feeding dflash2_expected_tensors()/dflash2_weight_plan_build(); keeps explicit block_size 16 check (not covered by the helper), manifest shape/size and manifest byte offset (94371840 B) checks.
- Wording states host-only validation/planning; M=15 scratch-null route statements are source-derived from nc_kernels.cu and do not claim launch/runtime execution.
- Test adds rejection of extra target tap (unsupported target tap count), changed target_layer_ids[1]=11 (unsupported target_layer_ids), num_target_layers=39 (unsupported num_target_layers), and shifted weight manifest offsets (slab base, +256) with sentinel preservation.
- Checks: CPU build target test_dflash2_hproj_plan exit 0; direct run exit 0 PASS 1/6..6/6; CPU ctest -R '^test_dflash2_hproj_plan$' exit 0 1/1 passed; pack cmake configure exit 0; pack build target test_dflash2_hproj_plan exit 0; pack direct run exit 0 PASS 1/6..6/6; pack ctest -R '^test_dflash2_hproj_plan$' exit 0 2/2 passed (nc_make_fixtures + test_dflash2_hproj_plan).
- Hashes: header 81c0bcbcd821ba7d457e6eee64cb1cd5642eabd949d3b635bdcd718a4786624b; test 146628342125a98524cf8831752550277345efedf0a30e9c56f7c335fea10a51; engine/CMakeLists.txt 7264640d89b670366671e96f3b09544ef71b8b8f1b39538bba4ddcdc665611b8; pack/CMakeLists.txt 8907117a5d751c9eeeb2b4a7e06e3dc59e7638060277b1359254343a0809a6fd.

2026-12-23 DFlash2 selector hidden projection standalone device launcher (runtime-unwired, no CMake)

Scope: one minimal M=15 BF16 nc_linear launcher for hproj using the approved nc_dflash2_hproj_plan.hpp; no allocations, runtime wiring, selector code or CMake edits (CMake owned by another writer).

Files (new, untracked):
- engine/include/strata/nemochonk/nc_dflash2_hproj_launch.hpp (CUDA-free launch-argument adapter; host-testable)
- engine/src/nemochonk/nc_dflash2_hproj_device.cuh
- engine/src/nemochonk/nc_dflash2_hproj_device.cu
- engine/tests/nemochonk/test_dflash2_hproj_launch.cpp
- out/nc_dflash2_hproj_launcher_validation.log

Behavior: dflash2_hproj_launch_args() runs the approved plan against actual pointers, NcLinearWeight and slab facts, then derives A = input + 6144 B (x row 1), C = output + 0, M=15/N=256/K=3072, scratch=nullptr and scratch_elems=0; it re-checks the pinned geometry and null-scratch policy and fails closed without touching outputs. The device launcher requires a non-null cublas handle (nc_bf16_linear calls cublasSetStream), accepts a null stream as the default stream, validates before any launch and then makes exactly one nc_linear call. No synchronization or error query; true means validation passed and the call was invoked, not that the launch was accepted/ran/succeeded. Caller keeps handle, stream, buffers, slab and weight storage alive until stream completion and checks stream errors.

Checks:
- c++ -std=c++20 -O2 -Wall -Wextra -Werror -I engine/include engine/tests/nemochonk/test_dflash2_hproj_launch.cpp: exit 0; direct run exit 0, PASS 1/4..4/4.
- nvcc -std=c++17 -O2 -arch=sm_80 and -arch=sm_75 -c nc_dflash2_hproj_device.cu: exit 0.
- hipcc (ROCm 6.1.0, clang 17) --offload-arch=gfx906 with the default host toolchain: exit 1, failing inside libstdc++ 16/clang 17 STL parsing of the host plan headers. The same failure reproduces for a trivial std::vector/std::string TU and for the previously-passing nc_dflash2_head_device.cu, so it is an environment/toolchain defect (hipcc auto-selects GCC 16 headers), not this launcher.
- hipcc with --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13: exit 0 for nc_dflash2_hproj_device.cu and for the nc_dflash2_head_device.cu control.
- Trivial TU: gcc 13/14/15 headers exit 0, default GCC 16 headers exit 1.

Hashes: launch hpp 8aeabdaced5a208d06b7ef7a90d5b22b6945e535d8449a09840bcd1a1e8d6a26; device cuh 56043387c5e126e4d7f0d9bb5943201393900098d7b33d37eb5cb7d07b6a0032; device cu 52eb81166c38c20ef2dc0c4e76980c18ca9b5c7191831b47a2417dac4f8bd59d; launch test b34e0a06ab2d985a5a7cc6fb680076924eb9a06e84769dd63f94116ebcf3f110; plan hpp unchanged 81c0bcbcd821ba7d457e6eee64cb1cd5642eabd949d3b635bdcd718a4786624b.

Skips: no CPU/pack CMake registration (CMake owned by another writer); no GPU runtime/device/prod/network/staging/commit.

2026-12-23 Audit recheck (explorer ses_d630761c3ffeMd0uEsjzJeTytc): sm_70/75 FP16 staging accuracy + config comment scope
Scope: documentation only in nc_dflash2_hproj_plan.hpp and nc_dflash2_hproj_device.cuh; no behavior change, no CMake edit, no GPU runtime, no prod, no network, no staging, no commit.

1) sm_70/sm_75 FP16 staging now stated accurately (source: nc_kernels.cu k_bf16_gemm_wmma, nc_bf16_linear, nc_arch_policy.cuh).
- Route: M=15 skips the M<=8 GEMV return; scratch==nullptr skips both staging branches; sm_70/sm_75 have bf16_tc=false and fp32_prefill=false, so non-HIP CUDA with K%32==0 and 16B-aligned A/W enters WMMA. The plan already guarantees those conditions, so a plan-valid M=15 call on such a device takes k_bf16_gemm_wmma, never the chunked GEMV fallback. Stated as source-derived and conditional on the caller passing buffers on the device nc_bf16_linear probes.
- Precision: every staged A/W element is clamped to [-65504, 65504] and rounded BF16->FP16 in shared memory before the FP16 MMA. Exact only for normal FP16 range: >65504 saturates, |x|<2^-14 enters FP16 subnormals with a reduced mantissa grid, |x|<=2^-25 rounds to zero, NaN becomes -65504 through fmaxf/fminf.
- Measured with /usr/bin/x86_64-linux-gnu-g++-15 _Float16 round-to-nearest (probes/hproj_launcher_recheck_20261223/probe_fp16.cpp): 2^-25 -> 0, 2^-24 -> 5.96e-08, 1e-05 -> 1.00135803e-05, 70000 -> inf pre-clamp.

2) Overbroad config comment softened in the plan and the device header.
- Plan now names exactly the fields dflash2_buffer_detail::validate_published_geometry() pins: tap_mode, tap count and target_layer_ids, num_target_layers, hidden_size, intermediate_size, head counts and head_dim, conv_group_size/conv_kernel_size, num_hidden_layers, vocab_size/draft_vocab_size, selector_rank/selector_top_k, dtype, hidden_act, is_causal, attention_bias, tie_word_embeddings.
- block_size 16 is called out as a local check the helper does not perform. Fields this plan does not validate (mask_token_id, max_position_embeddings, sliding_window, rms_norm_eps, rope_theta, layer_types, no_rope_layers, model_type, cross-field consistency, parse-time block_size) are documented as the config parser's responsibility.

Evidence retained: probes/hproj_launcher_recheck_20261223 (run_checks.sh, summary.txt, statuses.txt, source_sha256.txt, head_control_sha256.txt, probe_trivial.cpp, probe_fp16.cpp, all objects and logs, no cleanup).
Compilers: /usr/bin/x86_64-linux-gnu-g++-15 15.2.0; /usr/local/cuda-13.1/bin/nvcc V13.1.115; /opt/rocm-6.1.0/bin/hipcc HIP 6.1.40091 / clang 17.0.0; /opt/rocm/bin/hipcc HIP 7.15.0 / clang 23.0.0git.
Statuses: host launcher compile+run 0 (PASS 1/4..4/4); host plan compile+run 0 (PASS 1/6..6/6); nvcc sm_75 0, sm_80 0, sm_70 1 ("Unsupported gpu architecture 'sm_70'", CUDA 13.1 lists only compute_75+); hipcc rocm 6.1 default 1, rocm 6.1 gcc13 0, current rocm (clang 23) 0; trivial std::vector/std::string TU default 1 and gcc13 0; head control nc_dflash2_head_device.cu current rocm 0 and rocm 6.1 default 1.
Toolchain defect retained, not withdrawn: rocm 6.1 hipcc auto-selects GCC 16 headers and fails inside libstdc++ 16 STL parsing; identical failures on a trivial vector/string TU and on the unchanged previously-passing head device source prove it is environmental. Error logs kept (04 22029 B, 07 5269 B, 11 22920 B).

Hashes now: plan 49ea5691b3c2907033cb838171990424132ed1408f888aee22d895de78555f30; launch hpp 8aeabdaced5a208d06b7ef7a90d5b22b6945e535d8449a09840bcd1a1e8d6a26; device cuh 5d90ba564e77bb749dce4a0ce178ec9cad389add7951b1af55b7b02c5fe15da7; device cu 52eb81166c38c20ef2dc0c4e76980c18ca9b5c7191831b47a2417dac4f8bd59d; launch test b34e0a06ab2d985a5a7cc6fb680076924eb9a06e84769dd63f94116ebcf3f110; head control 4a5cbe4a07facd954abe31a5e626e855a4c6cdc86bc3cfc410680cb7af7cf552. Earlier journal entry recorded cuh 56043387..., superseded by 5d90ba56....

Skips: no sm_70 object (CUDA 13.1 dropped it; sm_70 statement is source-derived), no GPU execution, no CMake edit, no commit.

2026-12-23 hproj device source wiring + host launch test registration (build only)
Scope: add nc_dflash2_hproj_device.cu to the sibling device source/HIP-language lists and register test_dflash2_hproj_launch in the engine CPU and pack suites. No runtime caller, no allocation, no GPU execution, no prod/network/staging/commit. Ring writer CMake entries preserved.

CMake (append beside siblings, nothing removed):
- engine/src/nemochonk/CMakeLists.txt: nc_dflash2_hproj_device.cu added to _nc_core_srcs and to the NEMOCHONK_HIP LANGUAGE HIP list, both right after nc_dflash2_block_device.cu.
- engine/src/nemochonk/hip/CMakeLists.txt: nc_dflash2_hproj_device.cu added to _nc_cu after nc_dflash2_block_device.cu.
- engine/CMakeLists.txt: test_dflash2_hproj_launch registered after test_dflash2_hproj_plan using the same guarded pattern (NOT TARGET + EXISTS, cxx_std_20, strata_warnings, MSVC defs, add_test).
- engine/src/nemochonk/pack/CMakeLists.txt: nemochonk_add_test(test_dflash2_hproj_launch) after test_dflash2_hproj_plan.
- nc_dflash2_hproj_device.cu top comment corrected from "not in any CMake target yet" to compiled into nemochonk_core without runtime caller or allocation.
- No runtime caller: nc_dflash2_hproj_project_bf16 appears only as the definition in nc_dflash2_hproj_device.cu plus the header declaration.

Host tests: CPU configure/build exit 0, test_dflash2_hproj_launch exit 0 PASS 1/4..4/4, ctest hproj_launch 1/1 and hproj_plan+hproj_launch 2/2 passed; pack build exit 0, direct run exit 0, ctest hproj_launch 2/2 (fixture+test) and both hproj tests 3/3 passed.

Core builds: main engine CUDA sm_90 target nemochonk_core exit 0 with hproj object built and 2 archive symbols; standalone CUDA sm_90 nemochonk_core exit 0 with object present; standalone gfx906 HIP with current ROCm 7.15.0/clang 23 nemochonk_core exit 0 with 1 archive symbol; standalone gfx906 HIP pinned ROCm 6.1.0 builds exit 0 only with -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/lib/llvm/bin/clang++ plus -DCMAKE_HIP_FLAGS='--gcc-install-dir=.../gcc-13 -isystem /opt/rocm-6.1.0/include'. Without those flags ROCm 6.1 fails on pre-existing HIP TUs (nc_dflash2_block_device.cu and 7 others) from a mixed clang-23-driver/6.1-headers and /usr/include/hip environment defect, not this file. Main engine gfx906 variant is rejected by engine/CMakeLists.txt:1578 (STRATA_BUILD_NEMOCHONK requires native CUDA, STRATA_HIP_GFX906 off), so standalone HIP is the project gfx906 path.

Hashes: nemochonk/CMakeLists 1ddb20969ddc90b372f31e874778ee465a26f61f5458a9984a02b48fb2d73976; hip/CMakeLists fda81288eb0231934b1ae9be238d1e4e00f3b5c5a0d19073f3d7317bccbc7ac4; engine/CMakeLists 5d2da1ce76e3b4eccc188fc7d781a815055cd39fdc1bb6fb4d0dfd16f1450234; pack/CMakeLists 3c3351b47fdaf96d8ac1cced1277b73bd7762526b1ec266a6aa3a7c67ebfb1d6; hproj device cu 21e70d76542c6a35781a19312ba3b4b027a90fc5a8bbe7fb8591fd7ae82f6c73; cuh 5d90ba56...; launch hpp 8aeabdac...; launch test b34e0a06... (last three unchanged).

Evidence retained: /mnt/srcds/land-nemochonk/probes/hproj_device_wiring_20261223 (logs 01-19, source_sha256.txt, summary.txt, build dirs, no cleanup).
Skips: no GPU execution, no runtime caller, no commit.
