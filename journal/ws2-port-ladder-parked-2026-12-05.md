# WS2 port ladder - PARKED 2026-12-05 14:12:00 (operator order: "do the wrapper promotion and park this plan now")

## Where left off - resume map

DONE AND STANDING:
- WS0 complete (baseline + rollback + freeze; oracle ruling applied d33070b868).
- The v0.2.20 port CODE-COMPLETE on port-0220 @ 6eaa8a10c4 (pushed): the merge 8acce7a252,
  the guard re-apply 27af4629ed + the oracle's fix round b74fbed5ff (M1-M3) + 4b46d0e2dc
  (M4-M7) + the records 6eaa8a10c4; DSV41 dropped e1765101b0; builds green.
- The FIXED pin pair: run/port-0220-pin-20261205/ = engine ee39d5182b126be7...aa573d +
  helper fb1230985162...da432e (champion pin untouched).
- Rung 0 verified (pin shas + ldd trio + strings: "HIP staging buffer is too small" present,
  ATOMICS absent). Rung 3 green on the fixed sources (PAIR=lane 47/47 + 5 skips; default
  43/43, 0 failed). Rung 1 re-run green on ee39d518 (boot 130 s, health 200, smoke COLD GATE
  PASS; response sha c03d1a42... byte-identical to the pre-fix build on the same prompt).
  Rung 2 evidence: drafts accepted 153/240 continuation (drafter live; band check pending
  rung 6).
- Rung 4 arbitration: the 20 serve failures are PORT-SIDE (test_internal_error_500 6/6 passes
  on the db5bc3ab10 baseline; the merged tree fails it; seam: _post svc.check_model vs the
  fork's test fakes). FIXER ROUND 7 IN FLIGHT on this (ses_dba78f5b1ffeUL1RdpfhvMWiJo).
- ORACLE round-6 confirmation IN FLIGHT (read-only; the M1-M8 faithfulness verdict).

RUNG 4 CLOSED (15:03, round 7 + the parent spot-check): the honest gate was "no failures
beyond the baseline's 14" and the merged tree MEETS IT EXACTLY - merged 14 failed / 2161
passed vs baseline 55 failed (38 ids + 17 SUBFAILED from the deleted DSV41 tests) / 2157
passed, same command (python3 -m pytest serve/ -q); merged failures are a STRICT SUBSET of
the baseline's; 24 baseline ids fixed by the merge. Only 6 of the original 20 were port
regressions (both #6621 check_model fakes, fixed in da9dfa8681: test_internal_error_500 6/6,
test_hy4_serve_e2e 14/14, parent-verified 20/20); the other 14 are inherited (dflash
drafting.suggest mock x6, ds_parallel fake-engine rid= x7, telemetry_adl box-dependent x1 -
all fail identically on db5bc3ab10). The old "94/6" record is UNREPRODUCIBLE (2218 collected
at its own commit; the 6 is verifiable, the 94 is not) - recorded unverified in PORT-NOTES
(66627394ca, pushed). No server runtime behavior changed (server.py untouched).

REMAINING WHEN RESUMED (in order):
1. ~~Land round 7 + re-run rung 4~~ DONE (rung 4 closed above).
2. Rung 5: the quality KL window - REF (champion engine, config
   bench/ab-v0210/rpcprof/out/ws2-quality-20261205/quality-ref-champion.json) + RUN (same
   config, exe -> the port pin), tools/quant_quality.py compare, gate KL 0.00000 bitwise.
3. Rung 6: the two-arm A/B, ALTERNATING order pp8k A,B; pp80k A,B; tg120k B,A; tg200k B,A,
   per-leg cold boots via run-ws2-port-ab-window.sh (PORT_* env -> the pin pair); gates = the
   WS0 floor (per-shape observed max n=1: pp8k 1.10 / pp80k 0.22 / tg120k 0.22 / tg200k 0.08;
   dTG <= 0.6) + the 1.5x re-run rule; analyze compare-ws2-port-ab.py.
4. WS1 (dashboard take + expert_heat + telemetry + unload auth; profile_save OFF; the KaTeX
   re-apply step EMPTY - the plan's claim is stale for this tree).
5. WS7 (records) - then the operator's adoption decision.

ORACLE ROUND-6 CONFIRMATION (post-park, 14:4x): APPROVED-WITH-CHANGES - M1-M8 approved,
the pin ee39d518 BOOT-CLEARED (the 14:04 rung-1 live boot proved it). HARD RULE for the
resume: the pin path is the ONLY boot source; NEVER rebuild from build-0220-dflash (it was
reconfigured to the resting pair at 14:03; a rebuild there compiles out the dflash2 selector).
The 434 test count is correct (430 + 4 ENABLE-gated = 434); PORT-NOTES carries a stale
build-pair line + three unverified counters (fixer round 7 is landing those doc fixes). The
R1-R4 residual diagnostic hunks (inert without STRATA_PTR_GUARD) are resume-queue items.

RUNBOOK: journal/ws2-port-ladder-2026-12-05.md (all rungs pinned, alternating order +
re-run rule inside). Baseline: journal/ws0-baseline-2026-12-05.md.

NOTES: prod stayed the champion tuple throughout (restored + sha-verified after every
window; last verify 14:11). The 10:31 stray-leg confound (a ~44k-token conversation parked
in prod's cache) still stands for near-term prod measurement. The wrapper promotion
(operator-approved) executes AFTER this park record - it swaps serving server.py, so any
resumed ladder rung that measures serve-layer latency must record the wrapper as a regime
change (or STRATA_TOOL_MARKUP_RETRY=0 during windows).
