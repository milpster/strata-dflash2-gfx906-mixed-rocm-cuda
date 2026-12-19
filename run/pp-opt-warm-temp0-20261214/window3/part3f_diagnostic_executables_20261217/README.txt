Part 3F — pinned gfx906 wave64 diagnostics
Status: built offline, not run. This package does not authorize a GPU window or serving.

Build results (SHA-256, bytes, configure exit, Ninja exit)
control/iq_parity (OFF)    d29cb6db41caa6dffe70e385761ee8cba70a35402f70a19c5a5d4a3eec4a8c21  11445584  0  0
candidate/iq_parity (ON)  5218ae8511008040c275a3f9b4306a59b8d71e5ab020a57af806f33778835ef6  11509952  0  0
Both configure steps were Release/gfx906/ROCm 6.1.0, and each build used Ninja -j2 with only iq_parity and hip_q2_zero requested. The whole sequential build returned 0. The vendor package's configure-time amdgpu-arch probe reported that it could not get a device count inside the sandbox, as recorded in the logs; gfx906 was specified explicitly. No diagnostics or engine were executed; the build sandbox had no network or GPU device nodes.

The two iq_parity files have different hashes and sizes. Neither matches the existing wave64 serving-reference strata, SHA-256 89afe1696114b4f990426d54e57b45b6ad4276879f9e31c0249bf16a2afa42b4, 50647928 bytes, verified from the compile-only engine record and its local executable. This is not a claim about live production. Both diagnostics share the same repair and fixture source; the deliberate compile-time difference is STRATA_IQ_DEQUANT_GFX906_PAIRS=OFF vs ON. The generated ON build graph adds the =1 definition only to iq_kernels.cu; OFF has no such definition. This compiles the paired route for eligible positive even counts only in ON; OFF uses the original route. It does not establish actual device dispatch behavior.

Source: c0a5b11fdae64a69302e580a8f914fddc91168d7 (tree 4ab54ccccc0f9c59cc6c6131b334a48b590ad5a8), from git archive; accepted repair 73d9dcb4ff2119be5a6e735a91cedb8b0febf6a3205f619608e7c90d1f91db98, then the derived CMake and de3a1d3577 test-source patches pinned by PATCHES.sha256, then fixture overlay e81b62ddb2059ae3952a810358ee08aef5df54708f3242d2b79069ef4ad4e088. All patches applied with zero fuzz. The staged kernel and final probe matched the accepted offline-check file hashes; llama.cpp was clean at 3cf03257f219afbe7334045ff7c6a06ac68c627d. The package and device runbook checksum checks passed.

Relocation: /mnt/srcds/Strata/build-3f-wave64-diagnostic/ now holds work/ (source and both Ninja trees), the original build script, logs, exit files, and the required standalone companions. This is an archive of the completed build, not a relocatable CMake cache: old absolute paths are preserved. No rebuild, relink, or rewrite occurred. Post-move SHA-256 and byte sizes matched all four pre-move pins; both delivered binaries also match their archived build copies byte-for-byte.
The archive verifies the original build outputs and their relocation; no independent rebuild was performed to establish byte-for-byte reproducibility.

Companions, relative to the relocated tree (required by the runbook, not extra package files):
control/hip_q2_zero    cd6e3a2b91a13b29e4b243d249842e2e67a5e6ed0de9c3d5b8cb4acac30b881f  5951712
candidate/hip_q2_zero  55083ed3006be6f72cc06da63b43cba0128522486717a0363a946d9050b89d56  6016128
Each archived arm's SHA256SUMS pins the two exact absolute paths it will launch. The package SHA256SUMS covers its six other files. Run sha256sum --check SHA256SUMS from this package directory.

SERVING_BUILD_COMMANDS.txt records the unexecuted fresh build recipe, expected outputs, and checks required to establish fixture exclusion. RUNBOOK_COMMANDS.txt records diagnostic path bindings and commands; the device runbook supplies no serving launch command. NAMED_GAPS.txt lists what needs an approved window or remains unproven. Independent Oracle approval of this delivery is not claimed.
