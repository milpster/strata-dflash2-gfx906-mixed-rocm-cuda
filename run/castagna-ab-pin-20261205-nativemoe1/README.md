# NATIVEMOE1 pin - the castagna P1 native-MoE re-scope REMEASURE

Frozen binaries for the 2026-12-05 re-measure of the castagna native-MoE arms (A0..A6) after the
2026-12-03 window was invalidated (7 of 10 legs diverged at temp 0, boot-correlated token-count
divergence). Trial artifact: never promoted, never replaces a prod pin - promotion is the
operator's word alone. The agent promotes nothing.

## Why this pin exists

The 2026-12-03 window measured one binary (28c31860) across seven env arms, but 7 of 10 A1..A5 legs
diverged from A0 at temp 0 on a token-count divergence. Per the operator rule (a temp-0 sha
reproducibility failure where reproducibility was expected is a BUG, never an accepted outcome),
that window's speed numbers are INVALID and the native_moe gfx906 defect report stays OPEN.

The validity condition for a re-measure is the ATOMICS PIN: STRATA_PREFILL_ATOMICS=not_allowed on
the prompt GEMM handle, so the prefill-atomics race cannot poison the numbers again. RACEIDS2 proved
8/8 identical temp-0 reply shas + 8/8 identical ids digests with the pin ON (RETRY COUNT 0). Every
arm config in this re-measure carries the pin; it is the single variable that makes the arm
comparison valid, and it is identical across all arms, so the A/B stays paired.

## The binaries

| file | sha256 | sha16 | bytes |
|---|---|---|---|
| rpcw-hip/strata (strata-engine is the same file) | 0b0d0cc0b191a7b8b666c0e983bd5c0041d909ab198945c59b30c84c6c182b35 | 0b0d0cc0b191a7b8 | 50712280 |
| rpcw-cuda/strata-expert-helper (strata-expert-helper-patient is the same file) | 2204741d231232d64752998894d6f33d998032195501212dbc608e20dd3168d1 | 2204741d231232d6 | 53399600 |

- engine: /mnt/srcds/Strata-wt-helper-ipc/build-native-906-nativemoe1/strata
- helper: COPIED unchanged from run/castagna-ab-pin-20261204-atomics1/rpcw-cuda/strata-expert-helper
  (the pair rule: the change under test is engine-side only, so the helper is REUSED, not rebuilt;
  the same 2204741d... that pairs with the 12-03 engine line and the RACEIDS2 pin).
- source: helper-ipc-diet @ c1b754e9c2 (the worktree tip). This tip carries BOTH the atomics pin
  (src/prefill/gemm.cu:687-706) AND the native-MoE re-scope code (src/kernels/cuda/iq_kernels.cu
  :6060-6344, runtime knobs STRATA_NATIVE_MOE_LPR / _RG / _GRID_STRIDE / _GY behind the
  -DSTRATA_NATIVE_MOE_EXP=ON compile define).

## The build (one binary, all seven arms; only env differs)

    cd /mnt/srcds/Strata-wt-helper-ipc
    nice -n 10 env CC=/usr/bin/cc CXX=/usr/bin/c++ PATH=/opt/rocm-6.1.0/bin:$PATH \
      cmake -S . -B build-native-906-nativemoe1 -G Ninja \
        -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
        -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ \
        -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
        -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF \
        -DSTRATA_NATIVE_MOE_EXP=ON -DSTRATA_PREFILL_MMQ=OFF -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_HIP_FLAGS="-isystem /opt/rocm-6.1.0/include --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15"
    nice -n 10 env PATH=/opt/rocm-6.1.0/bin:$PATH ninja -j16 -C build-native-906-nativemoe1 strata

- configure exit 0 (177.0 s); build [177/177] Linking HIP executable strata, FAILED count 0.
- The -isystem /opt/rocm-6.1.0/include is the ab3 header-skew fix carried forward: without it gemm.cu
  compiles against /usr/include/hipblas (3.1) and links libhipblas 2.1 -> HIPBLAS_STATUS_INVALID_ENUM
  at the first prefill GEMM. The symbol check below proves the fix is in.
- The DFlash pair is the serving tuple (ON/OFF), not the link-only pair (OFF/ON).

## The identity checks (run before any leg fires)

1. THE LDD ARBITER, under LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib:
   libhipblas.so.2 -> /opt/rocm-6.1.0/lib; libamdhip64.so.6 -> /opt/rocm-6.1.0/lib;
   librocblas.so.4 -> /home/srcds/rocm-gfx906-xnack/lib; not-found 0.
2. THE GEMM SYMBOL: nm -D --undefined-only | grep hipblasGemmEx -> U hipblasGemmEx_v2 (never the
   legacy U hipblasGemmEx).
3. THE STRINGS CHECK: STRATA_PREFILL_ATOMICS 3 hits; 'atomics disallowed' 1;
   'the pin FAILED, the library default stands' 1; 'the pin is OFF' 1;
   STRATA_NATIVE_MOE_LPR / _RG / _GRID_STRIDE / _GY 1 hit each.
4. THE KERNELS ARE IN: nm -C | grep -c native_moe_gu_lds_kernel|native_moe_down_lds_kernel = 48;
   native_moe_armed = 1.

## THE ARM TABLE (verbatim from the sources)

Source: castagna-native-p1-rescope-lane-report-2026-12-02.md:184-190 (the arms);
castagna-ab-window-2026-12-03/window-record-2026-12-03.md:10 (the env spelling actually run) and
:44-53 (the gate table, now INVALID). Gate: :195 (lane report) = :3 (window record regime);
adoption plan :108.

| arm | STRATA_NATIVE_MOE_* | what it tests | old tps0 (INVALID) | old sha vs A0 |
|---|---|---|---|---|
| A0 baseline | none - the release LDS kernels | the control; same build, every gate unset | 32.90 (legs 32.7/33.1), wall 278.0 s | dfbc3bf43f65 both legs (deterministic) |
| A1 | LPR=1 | one row a warp: twice the warps' rows, half the rows' reuse per warp | 32.50 (-1.22%) | NO |
| A2 | RG=4 | 4 warps (128 threads), 64 rows a block in 8 passes of 8 instead of 4 of 16 (NPASS = 64/(RG*LPR)) | 32.55 (-1.06%) | NO |
| A3 | GRID_STRIDE=1 | the group stride: kills the empty block rows a low-group call launches | 33.40 (+1.52%) | NO |
| A4 | GRID_STRIDE=1 GY=8 | the stride with an 8-row group grid | 32.65 (-0.76%) | NO |
| A5 | LPR=1 RG=4 GRID_STRIDE=1 GY=8 | all-on | 30.25 (-8.05%) | NO |
| A6 context | STRATA_HIP_SWIGLU_FUSED=1 | not this lane's work: the already-present fusion, the honest yardstick | 32.25 (-1.98%) | NO (by design) |

Old verdict: REJECT all six (window record :53) - best A3 +1.52% is below the +2.0% gate, and none
byte-equal. The tps0 values are kept as EVIDENCE, not results: the 12-03 AMENDMENT (:19-38) marks
A1..A5 INVALID pending the correctness contract.

## The validity condition and the gate

- EVERY arm config carries STRATA_PREFILL_ATOMICS=not_allowed (the pin). It is identical across arms
  and is not an arm variable - it is the condition under which the arm comparison is admissible.
- Keep gate (lane report :195, unchanged): >= +2.0% TG with the greedy sha byte-equal to A0's.
  A gate below +1% on its own is dropped rather than carried. Revert on any fault class or sha
  divergence. The re-measure ADDS the sha-stability requirement the old window lacked: the same arm
  must reproduce its own sha across its legs before its speed number is read at all.

## Boot gate (from the atomics1 pin README, unchanged)

One tr -d '\0' pass over the elog:
- 'STRATA_PREFILL_ATOMICS=not_allowed:' exactly 2 (one per init_prompt_paths call on a 2-GPU split).
- 'the pin FAILED' 0 - any hit VOIDS the window.
- 'the pin is OFF' 0 - non-zero means the arm config's value did not land.
- the armed line at 4 or 6 is NOT a pass: a chunk step-down re-entered init - the window is VOID.
