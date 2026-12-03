# castagna native A/B window record — 2026-12-03 (GUAM, 2x Radeon VII gfx906 + RTX 3080 helper)

regime (operator-locked): greedy temp 0 (the frozen port-ab request template 1367e0c0...), n=2 legs/arm, shape tg120k ctx 663838 (corpus sha c773f0e4...), keep gate >= +2.0% gen_tps with the completion sha byte-equal to A0's, memory fields beside every rate. engine always :8009.

## 1. what ran

seven arms A0..A6 on one pinned engine, 14 boots (r1+r2, A0 interleaved first), ab_window_runner.sh (rounds=2, per-boot: cache cleared, diag_boot health gate, sha assert, knob+environ proofs from /proc, ab9_driver leg, diag_stop, progress TSV row).
  arms binary: worktree helper-ipc-diet @ 321023f602 (the castagna gates cherry-pick 1c7f201ab8, prefill repairs intact), built build-native-906-ab3, pinned run/castagna-ab-pin-20261203-fix1.
  engine sha256 28c318602f3461a583a5aeaa1acbd01aa78d230742720743ff0dc842ef079db4, helper 2204741d231232d6... (current v0211, pairs with the engine line).
  A0 = champion env, no knobs; A1 STRATA_NATIVE_MOE_LPR=1; A2 RG=4; A3 GRID_STRIDE=1; A4 GRID_STRIDE=1+GY=8; A5 LPR=1+RG=4+GRID_STRIDE=1+GY=8; A6 STRATA_HIP_SWIGLU_FUSED=1.
  all 7 arm configs carried the VRAM reserve patch (vram-reserve-mib 256->512, later 192->818; the engine's own #2065 advice; identical on all arms so the A/B stays paired; headroom 282/142 -> 538/766+ MiB free; see vram-reserve-patch-2026-12-03.md).

## 2. the guard findings (BLOCK 1/2/4)

gfx906 parity-guard binaries (12-02 and the fresh -ab) FAIL with 'invalid device function', env-independent; the 12-02 console-only PASS is NOT reproducible (record material, still open). sm_86 CUDA guard PASSED on the 3080 (71 match lines, all arms bitwise, teed); sm_89 failed the expected arch mismatch. machine-facts ldd + live /proc maps verified on every pin (xnack rocblas 4.1, 6.1.0 hip stack).

## 3. the blocker and its root cause (the full cascade: diagnosis-prefill-gemm-2026-12-03.md)

every first-attempt leg 503'd. falsified one by one: ROCm loading (live maps correct), ROCm stack changed (libs Jul 17/Apr 2024, the 11-23 replica passes tonight), lineage, champion env, STRATA_HIP_PROMPT_F16 (bf16 gemm also dies), STRATA_PREFILL_MMQ=1, the full MMQ+DENSE_MMQ+F16=0 combo (no runtime path avoids hipblasGemmEx at chunk scale on gfx906), the cross-era pair (old engine + current helper dies in decode; era-correct pair passes).
  THE ANCHOR: the exact 11-23 pair replica (fsclamp engine 4b8251e9 + helper 9d16742d + the W1-A config verbatim, trial sockets, cold cache) PASSED the full tg120k leg (exit 0, 480.7 s, engine alive) — machine, stack, corpus, driver, harness all reproduce the working run.
  ROOT CAUSE (the bisect, gemm-regression-bisect-2026-12-03.md, oracle-reviewed APPROVED-WITH-NOTES): NOT a source regression — the GEMM call sites are textually identical 564e1dbbea->321023f602. The ab/ab2 builds' CMAKE_HIP_FLAGS carried -I/tmp/opencode/hip610-overlay (hip/ only, NO hipblas/) and no /opt/rocm-6.1.0 include path, so gemm.cu compiled against /usr/include/hipblas (3.1: modern hipblasGemmEx, hipDataType values) while linking libhipblas.so.2.1.60100 (2.1: the legacy 150+ enum variant) -> HIPBLAS_STATUS_INVALID_ENUM (10; NOT 'not supported') -> ck() std::exit(1) -> the 503s. nm proof: U hipblasGemmEx (failing pins) vs U hipblasGemmEx_v2 (every working binary).
  THE FIX (no source change): build-native-906-ab3 = the ab2 configure verbatim + '-isystem /opt/rocm-6.1.0/include' (the castagna gate define STRATA_NATIVE_MOE_EXP=ON kept); nm -> hipblasGemmEx_v2; ldd with the runtime env matches the machine-facts contract exactly; repinned fix1. configure provenance + the nm gate recorded in rebuild-ab3-configure-2026-12-03.md so the next build cannot repeat the skew.
  oracle corrections folded in: /usr/include hipblas is 3.1.0 (not 3.6); the earlier '61-token probe passed' on a skewed binary was REAL (a short-prompt smoke test can pass on a broken build — validate with nm + a chunk-scale leg); build-906 also differs in gcc 14 vs 15; the window's first two A0 attempts died of the copy_blobs abort, not status 10; /opt/rocm-6.4.4 sits in ld.so.conf so bare ldd misleads (the runtime env is the contract check).

## 4. the arms — ALL 14 LEGS PASSED, THE GATE REJECTS EVERY ARM

AMENDMENT (2026-12-03 evening, operator-directed): the A1..A5 TG/PP numbers in this section are INVALID as benchmark results, pending the native_moe_decode_parity check. the measured facts stay (the tables are evidence, not results); the gate verdicts stay (every arm was REJECTED — correct either way); A0's numbers stand (the release path, byte-stable across boots); A8 (section 5) stands.
  why: the arms' sha non-conformance contradicts the new kernel's own design contract. iq_kernels.cu (the STRATA_NATIVE_MOE_EXP block) states the mapping knobs (lpr/rg/gs/gy) only move which warp computes a row — each (row, entry) sum keeps the release kernel's k range and its warp butterfly, "so every output must be BITWISE equal - native_moe_decode_parity checks it". under that contract all ten A1..A5 legs should have byte-matched A0 at temp 0; measured, 3 of 10 matched and 7 diverged, boot-correlated (A1: dfbc3bf43f65 then 2b268ae56a24 — same binary, same config, two boots). a mapping-only change cannot do that. per the operator rule (a temp-0 sha reproducibility failure where reproducibility was expected is a BUG to investigate and fix, never an accepted outcome), the divergence is filed as a DEFECT REPORT against native_moe on gfx906 — not an arm property.
  mechanically, setting any knob routes the decode expert GEMMs from the release kernel to the new native_moe_gu/down LDS kernels (gates_off() -> false, iq_kernels.cu launch_gu); A0 never runs the new kernel ("with every gate unset the launchers return false ... the release path runs unchanged by construction"). the A/B therefore measured release-kernel vs new-kernel, and the new kernel's speed claim (A3's +1.52% TG) is unearned until its correctness contract holds — a kernel violating its contract cannot be benchmarked (a racy kernel can look fast by skipping work).
  A6 (SWIGLU_FUSED) diverges by design — the fusion changes intermediate precision/order, so it could never pass the sha gate — but it rides the same new kernel, so its speed shares the defect question.
  discriminator: the gfx906 parity guard (BLOCK 1, section 2) must first be fixed and run. PASS = the kernel is bitwise-clean and the divergence lives elsewhere (expert sourcing / harness); FAIL = a real native_moe defect on gfx906, and this window's P1..P5 answer changes. until then the arms' speed numbers are suspect data.
  the contrast that frames it (measured, parity-guard-cuda-sm86.log): the SAME guard on CUDA sm_86 (the 3080, 2026-12-03 02:11) ran the same geometry (IQ2_S/IQ4_NL 24x1, 12x4, 9-mixed; IQ3_XXS/Q2_0; IQ3_S/IQ4_NL; IQ4_XS) and ALL 71 arm-geometry lines came out 'bitwise' - 'native_moe_decode_parity: PASS (every delta bitwise the release)'. so the design contract HOLDS on CUDA and the guard runs there; the divergence appears only on gfx906/HIP (and there the guard cannot even launch, BLOCK 1). the defect question is therefore gfx906-specific in symptom - pointing at the HIP codegen path (the guard's gfx906 launch failure and the arms' boot-correlated divergence are plausibly one root cause).

the official ledger read (records.py, read-only; bench/ab-v0210/rpcprof/records.py):
  A0: rd_tps 516.7/515.1, gen_tps 33.9/33.9, sha dfbc3bf43f65 BOTH legs (A0 is output-deterministic).
  the gate table (request-0 generation tps from the per-leg engine logs, the honest comparable; memory maxima per arm):
    A0  tps0 32.90 (legs 32.7/33.1), wall 278.0 s, sha dfbc3bf43f65 both legs (deterministic).
    A1  tps0 32.50 (-1.22%)  sha byte-equal: NO   -> REJECT
    A2  tps0 32.55 (-1.06%)  sha byte-equal: NO   -> REJECT
    A3  tps0 33.40 (+1.52%)  sha byte-equal: NO   -> REJECT (below the +2.0% gate even before the sha)
    A4  tps0 32.65 (-0.76%)  sha byte-equal: NO   -> REJECT
    A5  tps0 30.25 (-8.05%)  sha byte-equal: NO   -> REJECT
    A6  tps0 32.25 (-1.98%)  sha byte-equal: NO   -> REJECT
    memory (maxima across each arm's legs): rss 35.6-35.8G, min_avail 13.5-14.7G, swap 4471-4472, per-card vram 16084/15612/7145 — uniform across all arms (the VRAM patch held).
  VERDICT: REJECT all six arms. best tps delta A3 +1.52% (below the +2.0% gate); none byte-equal. the arms' completions are NOT output-deterministic run-to-run (A1-r1, A4-r2, A5-r2 reproduced A0's completion byte-exact by chance; the other 9 legs diverged) — per the AMENDMENT above, a DEFECT REPORT against native_moe on gfx906: the mapping knobs are bitwise-equal by design, so the earlier 'changes numerics per run' mechanism story is RETRACTED as unconfirmed (it contradicts the design contract). A5/A6's faster walls came from SHORTER generations (fewer tokens), not speed — tps is the comparable metric, walls are not (the standing rule, demonstrated again).
  the pre-fix failed legs (02:27-03:07 rows, leg_rc=1 norec) are kept in window-progress.tsv for the record.

## 5. A8 — PASS

arm B (port0218-nohuge-bin, engine 15d330ea..., helper 58c3ae02...), the W2t-B-sht-r0 config args VERBATIM (deviation: my first A8 config clobbered --gpu — the B-era config has no --conversation-cache-dir; rebuilt with args untouched, only log/sockets/I8 knob redirected), STRATA_PROD_WORK=port0218-server, STRATA_EXPERT_I8=0 proven in /proc.
  the line: 'strata: prompt kernels: every chunk runs 48 of 48 layers on the FP16 path.' (the int8 line absent).
  the metric: trace batched reads 94->5343.8 ms, 113->5355.3 ms vs the B baseline 2652.7/3085.3 ms (+101%/+74%, far beyond the ~10% fail band). ttft3 leg exit 0, record with memory fields (rss 41.7G, swap 4471, vram 16194/16155/7591), engine alive.

## 6. confounds (per boot, same-day windows throughout)

no game running all window; mem_available ~55G at every boot; the pair quiet-verified before each boot (diag_stop); boot ~90 s each; the 02:27-03:07 pre-fix attempts and the 04:48-06:18 fixed-binary window are separate boot-state epochs (named here). samples/A*-r*.jsonl captured per leg by the runner's sampler. swap steady 4471-4472 across all legs.

## 7. verdict + what is left to the operator

no arm keeps (the gate rejects all six; the arms' speed numbers are INVALID pending the parity check — section 4's amendment — and buy < 2% on their face). A8 passes (the FP16 path is the B tree's own line, reads rise as expected with I8 off). prod was down for the whole window per the rule and is restored after this commit. open follow-ups unchanged: the gfx906 verify-curve/parity-guard 'invalid device function' finding, the E0-E2 discriminators, the a1 VRAM-underflow accounting, Strata #7279 correction, the guard's duplicate-arms finding, ptrace_scope=1 restoration.
