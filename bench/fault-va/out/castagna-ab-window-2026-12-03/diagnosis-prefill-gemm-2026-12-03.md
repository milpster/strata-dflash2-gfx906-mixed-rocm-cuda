# castagna ab window 2026-12-03 — the prefill-GEMM blocker diagnosis (settled)

verdict anchor: the exact 11-23 pair replica PASSED.
  engine run/fsclamp-ref-pin-20261203/rpcw-hip/strata sha 4b8251e9e06334a8 (built Nov 21 23:39)
  helper run/fsclamp-bin/rpcw-cuda/strata-expert-helper-patient sha 9d16742d5f30e9c1
  config bench/ab-v0210/rpcprof/out/port-ab-20261123/configs/W1-A-pp-r0.json verbatim, sockets repointed to run/trial-spill40(.sock/-2.sock), cold cache
  leg tg120k ctx663838 exit 0, wall_s 480.743, full record with memory fields, engine alive, 400/434 MiB free (the 11-23 numbers)
  record bench/fault-va/out/castagna-ab-window-2026-12-03/records/TESTREPLICA/TESTREPLICA-tg120k.json
=> machine, ROCm stack, corpus, driver, harness all reproduce the 11-23 working run.

ROOT CAUSE (the bisect, bench/fault-va/out/gemm-regression-bisect-2026-12-03.md, parent-verified via nm):
  NOT a source regression. The GEMM call sites are textually identical 564e1dbbea -> 321023f602 (gemm.cu 9-line native_mmq hunk only; all 28 gemm.* call lines in prefill.cpp identical).
  THE BUG IS THE BUILD CONFIG: build-native-906-ab/ab2 CMAKE_HIP_FLAGS="-I/tmp/opencode/hip610-overlay --gcc-install-dir=... -Xcompiler -fPIC" has no /opt/rocm-6.1.0/include path, and the overlay carries hip/ ONLY (no hipblas/) — so src/prefill/gemm.cu compiled against /usr/include/hipblas (hipBLAS 3.1 headers: modern hipblasGemmEx, hipDataType values) while the binary LINKS /opt/rocm-6.1.0/lib/libhipblas.so.2.1.60100 (2.1: the legacy hipblasGemmEx taking the 150+ hipblasDatatype_t enum). The engine's dtype values 14 (16BF) / 2 (16F) / 0 (32F) are not in the legacy enum -> HIPBLAS_STATUS_INVALID_ENUM = 10 -> ck() std::exit(1) -> the server 503s the leg.
  STATUS 10 = HIPBLAS_STATUS_INVALID_ENUM (not NOT_SUPPORTED=7): /opt/rocm-6.1.0/include/hipblas/hipblas.h:404-415.
  parent's nm proof: U hipblasGemmEx in the failing pin (castagna-ab-pin-20261203); U hipblasGemmEx_v2 in every working binary (fsclamp-ref-pin, and the 11-23/12-02 build-906-era builds).
  size-INDEPENDENT: every hipblasGemmEx call in the skewed binaries dies, whatever T/N/K — consistent with all observed legs.
  the working builds (fsclamp 11-21, build-906, build-906-stage3 12-02) all had the header path (isystem /opt/rocm-6.1.0/include or --rocm-path) — the skew entered with the ab/ab2 configure (Dec 2 ~19:56, the /tmp/opencode/hip610-overlay attempt covering hip/ but not hipblas/).

falsified hypotheses (all tested 2026-12-03, artifacts in window logs/):
  1 ROCm runtime loading wrong — falsified: ldd + live /proc/<pid>/maps show xnack rocblas 4.1 + /opt/rocm-6.1.0 hip stack, correct LD_LIBRARY_PATH. (The library side was always right; the HEADER side was the skew.)
  2 the ROCm stack changed since 11-23 — falsified: librocblas.so.4.1 dated Jul 17, /opt/rocm-6.1.0 libs dated Apr 2024; replica passes on them tonight.
  3 lineage (main-tree only) — falsified: worktree helper-ipc-diet binary fails identically (both lineages built with the same skewed configure).
  4 champion env keys — falsified: the 11-23 env (minus the 10 champion-only keys) on the combined binary fails identically.
  5 STRATA_HIP_PROMPT_F16 — falsified: f16=0 -> the plain bf16 cublasGemmEx (gemm.cu:~1165) ALSO status 10 (same legacy enum converter).
  6 STRATA_PREFILL_MMQ=1 — falsified: grouped GEMMs go MMQ (the mmq config line) but any remaining hipblasGemmEx still dies.
  7 the full knob combo MMQ=1 + DENSE_MMQ=1 + F16=0 — falsified: no runtime combination avoids hipblasGemmEx at chunk scale on gfx906 (the bisect's call-graph table; STRATA_RDNA2_SGEMM=all only partially, and still leaves the direct Gemm::bf16 sites).
  8 the 11-23 binary + CURRENT helper (2204741d) — invalid pair (helper protocol moved): passes 4k, dies at tg120k in DECODE with GPU memory-access fault AFTER surviving the 663k prefill. cross-era pair never valid; the era-correct pair (9d16742d) passes end-to-end.
  probe-note correction (bisect): the "61-token probe passed" on a failing binary could not have reached a hipblasGemmEx call (size-independence says it would die) — likely a cache hit or served before the first GEMM; do not cite it as a size cliff. The size-cliff story is WITHDRAWN.

main-tree binary's EARLIER failure (copy_blobs abort prefill.cpp:861) is a separate main-tree issue (out-of-memory class), not the GEMM bug; the window never ran on main-tree binaries.

THE FIX (no source change): rebuild with the ab2 configure VERBATIM + "-isystem /opt/rocm-6.1.0/include" appended to CMAKE_HIP_FLAGS (build dir build-native-906-ab3, worktree 321023f602), verify nm shows U hipblasGemmEx_v2, ldd per machine facts, re-pin run/castagna-ab-pin-20261203-fix1 with the current helper (2204741d). The fixer lane (session ses_dc60f9b07ffezqCgtiKbeUOG8x) owns the rebuild; the parent validates with the A0 leg. Configure record: window dir rebuild-ab3-configure-2026-12-03.md.
