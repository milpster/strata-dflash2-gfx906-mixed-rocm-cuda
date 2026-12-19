# ATOMICS1 pin - the STRATA_PREFILL_ATOMICS validation window (RACEIDS2)

Frozen binaries for the castagna-fix validation window. Trial artifact: never promoted, never
replaces a prod pin - promotion is the operator's word alone. The agent promotes nothing.

- engine: rpcw-hip/strata = /mnt/srcds/Strata-wt-helper-ipc/build-906/strata, sha256
  7908b99240bb14118c189354008afd84e5ed357a287bc01771663e5f28fb072c, sha16 7908b99240bb1411,
  50310056 B (strata-engine is the same file; the flat copies keep the s2 pin's layout).
- helper: rpcw-cuda/strata-expert-helper = COPIED from run/castagna-ab-pin-20261204-s2 (the pair
  rule: the helper binary is REUSED, not rebuilt - the change under test is engine-side only),
  sha256 2204741d231232d64752998894d6f33d998032195501212dbc608e20dd3168d1, sha16 2204741d231232d6,
  53399600 B (strata-expert-helper-patient is the same file).
- source: helper-ipc-diet at c1b754e9c2 (the tip, pushed to fork 2bc3112b16..c1b754e9c2), the
  three atomics commits: bac4098227 (the pin call), 04d99625a1 (F1+F2), c1b754e9c2 (F3).
- THE EFFECTIVE DELTA in one line (oracle condition C4): source 2bc3112b16..c1b754e9c2; on gfx906
  F1 and F2 are INERT (build-906 compiles against include/strata/platform/hip_compat, which already
  had both symbols and forwards to real hipBLAS 2.1; F2's branch is dead at hipBLAS 2.1), so the
  change under test is THE PIN CALL + THE F3 LINE - the single variable this window measures against
  the evidence engine c10130e5.
- build: the MACHINE-FACTS recipe (PATH=/opt/rocm-6.1.0/bin first; STRATA_HIP_GFX906=ON,
  CMAKE_HIP_ARCHITECTURES=gfx906, CMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++,
  CMAKE_PREFIX_PATH=/opt/rocm-6.1.0, STRATA_ENABLE_DFLASH2=ON, STRATA_HAVE_DFLASH2=OFF; ninja -C
  build-906 strata, exit 0, [29/29]; /opt/rocm 7.x never linked or run).
- THE IDENTITY CHECKS, three legs, run before any leg fires:
  1. THE LDD ARBITER, under LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
     (a bare ldd shows /opt/rocm 6.4.4 and is a false alarm, as the s2 README warns):
     libhipblas.so.2 and libamdhip64.so.6 -> /opt/rocm-6.1.0/lib; librocblas.so.4 ->
     /home/srcds/rocm-gfx906-xnack/lib; not-found 0.
  2. THE STRINGS CHECK: the binary carries the three literals once each - 'atomics disallowed',
     'the pin FAILED, the library default stands', 'the pin is OFF'; and nm -D shows
     U hipblasSetAtomicsMode (the pin is really linked).
  3. THE MECHANISM CHAIN (oracle condition C3): hipblas.h:847 exports hipblasSetAtomicsMode;
     libhipblas.so.2 calls rocblas_set_atomics_mode@plt (objdump: imported UND); the runtime
     rocm-gfx906-xnack/lib/librocblas.so.4 exports and implements it (:4716ff0, the handle's
     atomics field then log_arguments). The pin is not decorative on this box.
- THE F1 PROOF (oracle condition C1 - record the 7-vs-6 DELTA at gemm.cu:696, never a 20-vs-20
  count): an in-tree attribution run using the generic build's real compile command with ONLY
  cublas_v2.h shadowed to the pre-F1 version (2bc3112b16's): PRE = 7 errors (L685/L722/L780
  hipblasSetWorkspace; L1184/L1270/L1352 hipblasGemmEx; L696 CUBLAS_ATOMICS_NOT_ALLOWED); HEAD =
  the same 6 with no L696. The delta is exactly one error and it is F1's. The isolated TU: pre-F1
  fails with 'use of undeclared identifier CUBLAS_ATOMICS_NOT_ALLOWED' against BOTH the 6.1.0 and
  the 7.x headers; post-fix that error is gone from both (the 2 residuals are an ambient
  libstdc++/clang-16 stl_iterator.h incompatibility, present pre and post, not attributable).
- THE HONEST RESIDUAL (oracle condition C2): the generic-HIP backend CANNOT compile gemm.cu on
  this box at all - ROCm 6.1.0's hipBLAS declares hipblasSetWorkspace nowhere (7.x has it at :386),
  and the 7.x device headers do not compile under the 6.1.0 clang. Pre-existing since 5ed82b9292,
  out of scope for this change, NOT a green build. Do not claim 'generic-HIP builds green'.
- THE BOOT GATE (the oracle's exact greps, one tr -d '\0' pass over the elog):
  - 'STRATA_PREFILL_ATOMICS=not_allowed:' exactly 2 (one per init_prompt_paths call: the later
    stage then the primary; a 2-GPU split gives 2 calls).
  - 'the pin FAILED' 0 - any hit VOIDS the window. Match THIS string, not the note() 'status 2'
    line (the 0.54 path prints its own note first, which is not a gate hit).
  - 'the pin is OFF' 0 - a non-zero count means the arm config's value did not land.
  - the armed line at 4 or 6 is NOT a pass: a --prefill-head-alias rebuild or a chunk step-down
    retry re-entered init - the window is void, and say why.
- THE PASS SIGNAL (the oracle's ruling, updated this round): 8/8 identical reply shas + 8/8
  identical ids digests + RETRY COUNT 0 - a retry pass means a prefill produced non-finite logits
  (the race firing): ANY RETRY = FAIL regardless of sha equality. The per-send pass selection is
  'the last pass'. Same regime as RACEIDS1W: the frozen template, the tg120k prompt, greedy temp 0,
  one boot, ~95-100 min, prod down; a fail narrows (non-atomic rocBLAS solution variance or a
  non-GEMM source), it does not refute the design.
  THE VOID RULE (oracle D4): the parser attributes a retry to the LAST send; the analyzer
  names the send it saw from the counters. IF THE TWO NAMES DISAGREE the window is VOID -
  the disagreement is the mid-file-retry detector neither tool has.
- THE ARM CONFIG: bench/fault-va/out/divergence-withinboot-20261203/configs/RACEIDS2A.json =
  RACEIDS1.json (be77f265) + env STRATA_PREFILL_ATOMICS=not_allowed + the STRATA_DBG_FEAT dump
  path re-pointed to /home/srcds/strata-window-dumps/RACEIDS2-feat.bin (a fresh dump: RACEIDS1-
  feat.bin is the 8-send evidence and the engine's fopen is append-mode, so it must never be
  re-pointed at). THE FILE IS NAMED RACEIDS2A.json BECAUSE THE ARM CONFIG'S BASENAME MUST DIFFER
  FROM THE KEY: the runner writes its boot config to configs/<KEY>.json, and a same-named arm
  config is self-truncated to 0 bytes by that write (the 00:35 refusal; the runbook's 3a
  documents the identical RACEIDS1 event).
  Launch (env -u SEVEN leak vars - the four standing plus STRATA_HELPER_WT, STRATA_PROD_TREE,
  STRATA_ROCM_ROOT, named by the runner's own leak check):
  env -u STRATA_AI_DIR -u STRATA_DATA_DIR -u STRATA_DEV_TREE -u STRATA_DFLASH2_DIR
  -u STRATA_HELPER_WT -u STRATA_PROD_TREE -u STRATA_ROCM_ROOT bash
  bench/fault-va/out/divergence-withinboot-20261203/run_withinboot_repeat.sh
  --arm-config bench/fault-va/out/divergence-withinboot-20261203/configs/RACEIDS2A.json
  --key RACEIDS2 --sends 4 --aux-dumps off --pin run/castagna-ab-pin-20261204-atomics1
  --want-sha 7908b99240bb...072c --want-helper-sha 2204741d2312...168d1.
