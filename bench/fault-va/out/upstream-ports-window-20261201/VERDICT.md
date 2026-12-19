# upstream-ports window VERDICT 2026-12-01

The full gate ladder for the candidate 6e2b48f4 (the port branch fixer/upstream-ports-20261130 @ dcc35064f4 = the promoted champion 7f68dd9db7 + 7 serve/setup port legs + the 6520 verify-only). Operator window grant ~02:2x; stop 02:38; the candidate booted 04:02:24 (engine pid 2306980, gen 1).

| gate | verdict | evidence |
|---|---|---|
| G0 build | PASS | ninja strata 79/79 exit 0; the DFlash flags ON/OFF in the cache (the da0749c7 lesson applied); ldd identical to the champion (plain-env cache artifact on both; runtime env resolves per the machine facts); src/ byte-identical to the carrier |
| G1 serve units | PASS | 456 tests, 0 failures, 7 files (test_server 372 incl. the full families + the 4 new leg tests) |
| G2 terminal+setup | PASS (attribution) | 70 failures SET-IDENTICAL at the carrier (0 port-only, 0 carrier-only) — environmental/pre-existing, none in the port diff; the port branch runs 42 MORE green |
| G3 logprob parity | PASS | run-mode TSVs BYTE-IDENTICAL (sha d6d875bc both arms, 4995 pos, KL 0.00000); prompt path at the champion own-noise floor (KL max 5e-5 vs the champion run-to-run 1.27e-2) |
| G4 sanity row | PASS | COLD 274.817 s / WARM 25.076 s in the n=9 champion band (275.124-284.037 / 20.718-26.870); max_rss +0.04%; VRAM inside |
| G5 cold-fill read | PASS | read 576.5 tok/s (-1.40% vs R3c), disk miss 204.68+199.96 GiB (+~1%); the boot fill 14.86 GiB / 11.7 s (R3c: 14.88/11.3) |
| G6 sustained load | PASS | 69+ min growing-context agent traffic (the swift load agent, load from ~04:21); ZERO faults: 0 kernel faults, the ROCr abort total UNCHANGED at 8 (all pre-window), engine gen 1 pid 2306980 no respawn; decode ~33 tok/s avg (comparable to the champion soak 29.7-30.2); expert cache 93.9-95.7% |
| G7 memory trail | RECORDED | per-leg in G3/GATES.md; the G6 span: VmHWM/avail/swap/VRAM captured at the close (below) |

G6 memory at the close (05:3x): captured inline at write time [M].

TO-RUN (both supplementary, both fold into the R5 relaunch moment): (1) the det-twin CHAMPION side — the candidate twin is deterministic (sha d8da0c01); the champion needs to serve once (the exact command in GATES.md); the compute-side twin already stands (G3 byte-identical). (2) the fresh-boot G5 repeat — the in-place leg passed; the blocked command is in GATES.md.

VERDICT: the candidate PASSES the full gate ladder. The R5 promotion (config repoint + relaunch + the records) is the operator decision. Rollback = one boot to the champion poolfix pin (STRATA_PROD_BIN=run/champion-pin-20261130-poolfix STRATA_PROD_CONFIG=prod-config-champion-20261130-poolfix.json).
