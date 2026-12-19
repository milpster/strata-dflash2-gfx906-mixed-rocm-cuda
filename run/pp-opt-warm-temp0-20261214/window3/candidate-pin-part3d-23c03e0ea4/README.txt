candidate-pin-part3d-23c03e0ea4 - staged 2026-12-14 by fixer subagent

Provenance
- source worktree: /mnt/srcds/Strata-wt-stack-part3d-atomics (branch stack-part3d-atomics)
- commit: 23c03e0ea4438dafd55afd086793106bd45b5136 (Part 3D engine, verified by parent session)
- build dir: /mnt/srcds/Strata-wt-stack-part3d-atomics/build-part3d-hip

Configure flags (per AGENTS.md, machine GUAM):
PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S . -B build-part3d-hip -G Ninja -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include" -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF
(DFLASH2 pair present per AGENTS.md; build was performed and verified by the parent session.)

Build logs: /mnt/srcds/Strata-wt-stack-part3d-atomics/build-part3d-hip (Ninja build logs in that build dir)

Contents
- rpcw-hip/strata - Part 3D engine
  sha256 ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891 (50,653,920 bytes)
- rpcw-cuda/strata-expert-helper - production helper, copied unchanged from
  /mnt/srcds/Strata/run/candidate-pin-20261210-elide-devbuf/rpcw-cuda/strata-expert-helper
  sha256 bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b
- SHA256SUMS - relative paths, verified with sha256sum -c (both OK)

ldd on the STAGED copy rpcw-hip/strata, under
LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib:
  libhipblas.so.2 => /opt/rocm-6.1.0/lib/libhipblas.so.2
  librocblas.so.4 => /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4 (xnack build with gfx906 Tensile kernels)
  libamdhip64.so.6 => /opt/rocm-6.1.0/lib/libamdhip64.so.6
Matches the expected production soname set from AGENTS.md. No wrong sonames.

Status
- Nothing ran. No GPU work, no boot, no port touch (nothing on :8009 or elsewhere).
- This pin is a staged candidate only. No promotion, no PINS.json update.
- PINS.json update happens when the Part 3D window is scheduled.
