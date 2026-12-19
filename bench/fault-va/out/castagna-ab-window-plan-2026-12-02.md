# Castagna native A/B window plan — 2026-12-02 (pre-staged, not yet run)

The go: the operator ruled D-AB at the 2026-12-02 window close — the next GPU window, after the
prep-close batch push. This file pre-stages the verified facts so the window opens executable.

## 1. The precondition and its first step (the F6 fix)

The parity guard PASSED on GPU0 (gfx906) during the stage-4 window: bitwise, exit 0, the 10
enumerated arms (native_moe_decode_parity.cpp:247-256). That PASS lives in the parent console only —
no on-disk artifact. The window's FIRST step is therefore the re-run, teed to a file:

    LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib     HSA_OVERRIDE_GFX_VERSION=9.0.6     build-cast-native-906/native_moe_decode_parity 2>&1 |     tee bench/fault-va/out/castagna-ab-window-2026-12-02/parity-guard-gfx906.log

Exit 0 + the bitwise lines in the file = the gate observed, not just claimed.

## 2. The A/B engine build (the re-scope §5 command, round-16-fixed)

    cmake -S . -B build-cast-native-906-ab -G Ninja       -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906       -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++       -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0       -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF       -DSTRATA_NATIVE_MOE_EXP=ON -DCMAKE_BUILD_TYPE=Release       -DCMAKE_HIP_FLAGS="-I/tmp/opencode/hip610-overlay --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -Xcompiler -fPIC"

The DFlash pair is ON/OFF — the serving tuple (the §4 link-proof build's OFF/ON is wrong for A/B).
ldd check per the machine facts: libhipblas.so.2 + libamdhip64.so.6 -> /opt/rocm-6.1.0/lib;
librocblas.so.4 -> /home/srcds/rocm-gfx906-xnack/lib.

## 3. The seven arms (the re-scope §5 table)

| arm | STRATA_NATIVE_MOE_* | what it tests |
|---|---|---|
| A0 baseline | (none — the release LDS kernels) | the control; same build, every gate unset |
| A1 | LPR=1 | one row a warp: twice the warps' rows, half the rows' reuse per warp |
| A2 | RG=4 | 4 warps (128 threads): 8 passes of 8 rows instead of 4 of 16 |
| A3 | GRID_STRIDE=1 | kills the empty block rows a low-group call launches |
| A4 | GRID_STRIDE=1 GY=8 | the stride with an 8-row group grid |
| A5 | LPR=1 RG=4 GRID_STRIDE=1 GY=8 | all-on |
| A6 context | STRATA_HIP_SWIGLU_FUSED=1 | the already-present fusion, same-day yardstick |

## 4. The protocol (the campaign's paired form)

- n>=3 same-day legs per arm, interleaved with A0; one build env only (every arm = env vars on the
  SAME binary — the A0 control included).
- The sha-guarded ledger arbitrates (the ab-v21 rpcprof records pattern); the driver records the
  memory rows per leg (max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib) — a
  speed claim is never reported apart from its memory cost.
- Keep rule: >= +2.0% TG with the greedy sha identical. Revert on any fault class or a sha
  divergence. A gate below +1% on its own is dropped rather than carried.
- Soak discipline unchanged: temp 1.0 / top_k 20 / min_p 0 / repetition_penalty 1.0, cap 1024.

## 5. The fold-ins riding the window

- The CUDA guard's sm_86 build (build-cast-native-cuda with the 3080-Laptop's arch added): a
  build-env follow-up, NOT a parity issue and NOT a blocker (the gfx906 PASS already met the
  precondition).
- Confounds named per boot (game state, swap residue, loadavg); the boots parent-only per the
  serving-lane rules (:8009, stop/boot separate, on-disk kill scripts, elogs tr -d '\0').

Status at write time: NOT RUN. The stage-4 window record (the stall finding) and the two
investigation reports land first; nothing in this plan depends on them.
