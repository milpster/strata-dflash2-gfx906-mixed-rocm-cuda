# Engine-code optimization program plan — 2026-12-01 (the operator's order)

The operator ordered the engine-code levers tested ("yes we want to test those code ones, with swift as the
only implementer agent", 22:0x). Swift 1.5 (local prod) is the ONLY implementer; every lane rides the prod
engine, so one lane at a time, queued behind the R5b fold + deploy. The flag legs (#1/#1b/#2/#3/#4) run as
the separate prod-down testing run — this program is the CODE side only.

## The levers, in execution order

| # | Lever | The code | The gate | Why this order |
|---|---|---|---|---|
| 0a | U1 instrumentation: make the prefill-timing host/MMQ counters real (they print 0 today) | the prefill timing path | a cold-row trace leg vs the promoted engine | pure measurement, no behavior change; decides whether the read-window sweep alone moves PP |
| 0b | U6 instrumentation: the jobs decode-timing correlation (19.5-79 ms/window variance) | the pl decode loop timing | a soak trace leg | pure measurement; names the jobs-issuer driver before (c) is attempted |
| 1 | #5 the pipeline-windows x helper exclusion lift (generate.cpp:1481-1484 + the two-stage decode path) | overlap stage 0's window K+1 with stage 1's window K, coexisting with helper-async returns | its own trial-pin ladder: parity + fault legs offline first, then decode soaks; 160 MiB expert cache per card | the +36% family lever (upstream 2x MI50); the biggest measured upside |
| 2 | The jobs-issuer batching (post-0b) | the per-layer host dispatch | depends on 0b's finding | the structural TG cost: only ~21-24 ms of a 100-184 ms window is GPU-reachable |
| 3 | The T-lane arena-population fix | the window reads must populate the arena (the refill/restaging root cause) | short-prompt PP legs (S214/S1k rows) vs the T4 winner | the 2.2x short-prompt win is proven twice; the source work makes it default |

## The rules (fixed)

- Swift-only implementation; the single local-backend slot — one lane at a time, after R5b steps 5-7.
- Every lever lands as a TRIAL PIN (build in the worktree, pin, measure); the agent promotes nothing —
  every promotion is the operator's decision.
- The A/B references: the promoted engine (6e2b48f4) for engine-side levers; the stock pin c159f56b for
  engine-only comparisons (no stock helper exists).
- Builds: the machine-facts configure line, ninja CPU-headroom, ldd identity verified per pin.
- Measurement discipline: same-day windows, sha-guarded, one variable, :8009, the full memory trail.
- Incremental commits on the engine branch in the worktree; the parent pushes.

## Sequencing

1. R5b completes (the fold + G1 + the deploy + the smoke).
2. Lane 0a+0b (one swift lane, the instrumentation groundwork, measurement legs on the trial pin).
3. The operator reviews 0a/0b's findings -> lane 1 (#5) starts with its gate ladder.
4. Lanes 2-3 per their gates, in this order, each on the operator's settled verdicts.
