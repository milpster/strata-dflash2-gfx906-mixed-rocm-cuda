# GPU window runbook (2026-12-07, machine idle per the operator)

Fires when the helper-mandatory fixer lane completes (prod never goes down mid-turn).
Order: stop-prod -> P2a -> steps 0/0b -> the 2*lent tps leg -> restore-prod.
The engine always serves on :8009 (prod and every window arm alike; the 8019 port is retired).

## 1. Stop prod (proven mechanics from the phase-1 window, 19:09)
- TERM the supervisor via its state file FIRST (never pkill -f; kill logic lives in on-disk
  scripts only): run/prod-swift15-f16kv-mixed-supervisor.json, then stop-prod.sh / stop-all.sh
  (stop-all.sh TERM's both supervisors via state files and verifies 20 s of quiet).
- Verify 0 strata processes and quiet before the first leg.

## 2. P2a - the FREE baseline measurement (no code; feeds the P2b gate, plan F5)
Binaries (worktree build-906, verified 2026-12-06 14:32): mmvq_multi_parity (11.4 MB),
iq_multi_parity (11.5 MB).
- Leg P2a-1: /mnt/srcds/Strata-wt-helper-ipc/build-906/iq_multi_parity --bench
  (per-column-decode OLD vs decode-once NEW timings; n_in 2560 x n_out 8192, 200 iters,
  types {16,17,18,21,22,29} incl. ncols 1..8 and 11; "idle GPU assumed" - the operator
  confirmed idle; parity contract BITWISE old-vs-new with a double-reference gross-error guard).
- Leg P2a-2: ctest --test-dir build-906 -R mmvq_multi_parity (ncols==1 layout vs
  multi-column bitwise parity; plus STRATA_MMVQ_WAVE=0 form = the CUDA-layout ctest).
- Record: every timing table verbatim in the journal; P2b's gate = does the n4/n8 per-round
  cost fall >= 5% on the S0 spine (NOT the microbench - the microbench only justifies the port).

## 3. Head-alias steps 0/0b (parent-owned boots; the round-10 brief's first lines)
- Step 0: ONE boot with STRATA_COLD_FILL=2 (evictable pins, generate.cpp:17269).
  Arm 3 is arithmetically UNSATISFIABLE (pinned 25595 + lent 6667 + ring 21 + re-acquire
  6667 = 38950 > 32746 usable) - it is to be TESTED, not fixed. Watch: arm-2 fills,
  refusal lines, dump_pool_at_refusal output.
- Step 0b: ONE boot with STRATA_COLD_FILL_SLACK_MIB ~ 7000 (the env is floored only at
  325 MiB). Exact figures: cap 18.61 GiB, free at fill end 13.37 GiB, pinned ~19055 MiB,
  arm-3 total 32410 MiB -> 336 MiB spare. The margin is THIN. A step-0b failure is NOT
  evidence against the code fix (a slack setting, not the reserve arithmetic). COST:
  fewer resident experts -> more decode misses - a TRADE, not a free win.
- Boots use the boot_arm pattern (phase-1 harness, run-s1s3-ab-window.sh) with the
  round-4 pin engine... NO: these boots test the NEW engine sha b71b8c831c... (the
  head-alias fix IS the 2*lent reserve) - boot from
  /mnt/srcds/Strata-wt-helper-ipc/build-906/strata with the prod launch env
  (LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib,
  HSA_OVERRIDE_GFX_VERSION=9.0.6).

## 4. The measured tps leg that gates the 2*lent default
One serving leg (the s1s3 ab window driver, pp80k, helper-ON champion shape) on the NEW
engine b71b8c831c... - tps + the exact-sha identity check (helper-ON is the 13/13 clean
path, ad834eb054... the expected sha). The leg compares against the champion tps recorded
same-protocol. The 2*lent default's fate rides on this leg + steps 0/0b (a refusal-free
boot AND no tps regression = the default stays; any regression = the reserve returns to
the operator for a decision).

## 5. Restore prod (proven mechanics, 20:22-20:24)
- Boot through the prod launcher (never inline): the champion pair engine 6e2b48f4 +
  helper 9d16742d, clean env; health 200; probe with a REAL completion (parse BOTH content
  and reasoning_content - the reasoning model with small max_tokens puts text in the latter).
- THE LAUNCHER IS NAMED (incident 2026-12-07 17:5x: an unnamed restore step got mis-fired as
  the STALE swift15 launcher, which crash-loops): launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh
  (engine 6e2b48f4, run/candidate-pin-20261201-upstream-ports; the anchor env is the operator-authorized
  prod state). Verify the fired launcher against the champion log's LAST 'engine started' boot line AND
  the pin sha BEFORE detaching; NEVER launch-prod-swift15-f16kv-dflash-w4-q4_0-mixed.sh (its own header
  says STALE 2026-11-21). Re-check the pin path sha after the window (the 07:57 intruder incident).
- After the window: leave prod up only if the next lane needs it; the standing rule is
  prod-up only for subagent turns.

## Confound discipline
Machine idle per the operator (2026-12-07 0x:xx) - the FIRST speeds this box has produced
that are trusted since the phase-1 window's confound. If the operator touches the machine
mid-window, name the affected legs and untrust their speeds (sha identity is load-insensitive).
