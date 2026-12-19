# fixer dispatch briefing — the prefill-GEMM regression patch (staged 2026-12-03, dispatch when the bisect report lands)

context: bench/fault-va/out/castagna-ab-window-2026-12-03/diagnosis-prefill-gemm-2026-12-03.md (the settled cascade) + bench/fault-va/out/gemm-regression-bisect-2026-12-03.md (the explorer's bisect, the ranked deltas).

the bug: every current-source binary dies at tg120k prefill with cuBLAS status 10 (NOT_SUPPORTED) from cublasGemmEx in src/prefill/gemm.cu (bf16 call ~:1165, f16-out call ~:1337); ck() (~:149) std::exit(1)s. the 11-23-era source passed the identical leg tonight (replica record TESTREPLICA-tg120k.json).

the patch direction (pick per the bisect's #1 delta):
  a restore the 11-23-era call parameters on the changed call site(s); or
  b route the off-table shapes to a path the gfx906 custom rocBLAS supports; and
  c ck() on GEMM failure must NOT std::exit(1) — degrade or error-return (the 11-23 semantics if different).

constraints: work in the worktree /mnt/srcds/Strata-wt-helper-ipc on branch helper-ipc-diet (tip 321023f602, unpushed; the parent pushes); build with the machine-facts configure into build-native-906-ab2 (PATH=/opt/rocm-6.1.0/bin, CMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++, PREFIX_PATH=/opt/rocm-6.1.0); commit incrementally; NO boots, NO GPU work, nothing touching :8009 — the parent validates with the A0 leg after re-pin; re-pin via stage4_makepin.sh into a NEW pin dir (run/castagna-ab-pin-<date>-fix1) with the current helper 2204741d (v0211 rpcw-cuda strata-expert-helper) — the helper pairs with current engine; report the engine sha16.
