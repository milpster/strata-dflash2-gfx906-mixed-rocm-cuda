# upstream-ports promotion 2026-12-01

Operator order ~13:5x "Promote now (Recommended)" after the gate-question answers; the R5 window 17:46-18:11 (the 17:45 take-down order freed the lane gate).

## The tuple
- Engine 6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c (run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata; build-ports in the helper-ipc worktree; SHA256SUMS in the pin).
- Source: branch fixer/upstream-ports-20261130 @ dcc35064f4 = the poolfix champion 7f68dd9db7 + 7 upstream serve/setup ports (P0 f16b07b3cd the seam server.py; 99b1 9d86385127; 89ef 65979ff786; cb275 547469c031; 33cf 7d2b228192; 3b835 d4d2d2f301; the rollup). 6520 041d636a64 verified-equivalent, NOT applied. src/ byte-identical to the champion.
- Helper 9d16742d5f30e9c1 (unchanged, symlinked). Config prod-config-champion-20261201-ports.json sha e984da2a = the poolfix prod config + exe + trial_note + the reasoning settings (high/60000).

## The gate ladder (all PASS)
G0 build clean (the DFlash2 flags, the ldd identity); G1 456/456; G2 70 failures set-identical to the carrier (0 port-caused); G3 run-mode TSVs byte-identical (KL 0.00000, 4995 positions) + the prompt path at the champion's own noise floor; G4 cold 274.817 / warm 25.076 in the n=9 band; G5 read 576.5 tok/s (-1.40%); G6 69+ min sustained load 0 faults (the old binary faulted every 10-22 min); G7 memory +0.04%. Records: upstream-ports-g0-g2-2026-12-01.md, upstream-ports-g3-20261201/GATE.md, upstream-ports-window-20261201/GATES.md + VERDICT.md.

## The R5 window (17:46-18:11)
- stop 17:46; the champion boot (b118f63c exact) 17:48; THE DET-TWIN MATCH: d8da0c01a517f12c7e0a80ac141094b12f6702ebbe2df4afd9ecfd98b930b5bb on BOTH sides (the byte-identity supplementary item closed; records/det-twin-champion.json); stop 17:50.
- The promoted boot, FIRST attempt: crash-looped to gen 8 - my error: reasoning_effort "xhigh" is rejected by the config-path validator (serve/server.py:9448 accepts none/low/medium/high only); serve/frontend.py:135 maps "high" -> "xhigh" anyway. Stopped 18:03, the config fixed ("high" + 60000, sha e984da2a), the retry clean: health 72 s, gen 1 (pid 302787), /proc sha 6e2b48f4 EXACT, thinking budget 60000 live, the sampler attached, the probe "promoted ok" (HTTP 200, 2.36 s).
- ROW2 (the fresh-boot G5 repeat, the supplementary item closed): cold 285.349 s (+0.46% over the n=9 band top 284.037 - a boot-state confound: a fresh boot with 12 GiB swap in flight; warm 24.09 s inside 20.718-26.870). The memory trail in samples/row2.mem.log.

## The reasoning settings (operator orders 17:38)
reasoning_effort "high" (the config-path maximum; the template's xhigh sentence per frontend.py EFFORT) + reasoning_budget_tokens 60000 (of 65536; the old 2000 capped thinking at ~3% - the G6 lane hit the cap twice). LESSON: "xhigh" as a config spelling is invalid and crash-loops the boot; "high" IS xhigh on this family.

## The 17:06 incident (recorded: upstream-ports-window-20261201/engine-sigbus-gpu-reset-20261201-1706.md)
gen 1 died SIGBUS (exit -7) with a GPU fence-fallback + reset on 09:00.0 (Radeon VII) mid-lane-turn, ~13.1 h in; NOT the fixed XDMA class (0 page faults; the sampler's capture-20261201-170701 = a gen jump, no fault address; no OOM-kill); the supervisor respawned gen 2 in 5 s (the same binary, /proc-verified); the G2 swift lane survived its mid-turn death (11+ turns on gen 2). Watched, no action. First occurrence of the class on this tuple.

## Rollback (NEVER roll to a pre-poolfix engine - the XDMA fault returns)
One boot: STRATA_PROD_BIN=run/champion-pin-20261130-poolfix STRATA_PROD_CONFIG=prod-config-champion-20261130-poolfix.json STRATA_PROD_HELPER_FILL_MIB=7500 ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh

## What remains
R5b the live server.py deploy (the UNION build, every deployment act operator-signed - the plan's MUST-FIX3); the G2 investigation resumption (parked on the operator's 17:45 order, the session retained); the ADOPT-3 lanes (#6471 > #6107 > #7546-A, the briefs execution-ready); the prod performance-profile investigation (the operator's 03:2x order).
