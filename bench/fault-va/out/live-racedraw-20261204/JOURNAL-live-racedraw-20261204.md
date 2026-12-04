
## THE LIVE RACE-DRAW LEG LIVE-L1 (2026-12-04 13:24-13:30, parent-run on the LIVE prod boot)

The operator ordered work onto prod NOW; the parent launched the exact gate driver protocol
against the live engine (guards PASS: template 1367e0c0 verified, prompt c773f0e4 verified):
kind=tg (the req0 cold + req1 warm pair), tg120k corpus, fresh key LIVE-L1, MemSampler on the
engine pid, a NEW window dir (out/live-racedraw-20261204 - nothing in the restored n=2 tree).
RESULT: req0 cold wall 255.4 s sha d230cbea94..., req1 warm wall 40.6 s sha 5aa571eee8... -
COLD != WARM, the known B0-class within-leg divergence reproduced ON THE LIVE BOOT.
Memory beside speed: max_rss 36530 MiB, min_avail 9481 MiB, max_swap 4109 MiB.
CORRECTION of my in-flight estimate: the cold prompt is 119919 tokens ~= 8 chunks (chunk 8 was
near the END, not 8 of 41); the ctx 663838 is the engine capacity flag, not the prompt size.
Confounds named: the live boot is the default adaptive config (B0-class), 7.5h warm boot state,
no --prompt-cache 0, no STRATA_ROUTE_STATS, swap residue 4109 MiB, VRAM near-full (a 69 MiB
free warning at request start). This leg is ONE race draw on the live boot; more draws follow
(fresh keys) to sample the race on the serving engine. The recon explorer rides prod between
its turns (its small requests visible in the engine log).


## THE LIVE-DRAW SERIES CORRECTED + STOPPED (2026-12-04, ~13:35, the operator's challenge)

The operator called out the collision: the recon agent's turns AND the parent's driver legs were
interleaved on the same prod engine. Own faults, both:
1. THE INTERLEAVING IS A CONFOUND ON BOTH LEGS: the agent's 64-token requests appear between the
   legs' prefill chunks (the engine log shows them); the legs' walls carry agent-turn interference
   and the agent's turns were slowed by the legs. The clean windows never had concurrent load;
   LIVE-L1's 255.4s/40.6s walls are therefore NOT comparable to the gate legs' walls (confound
   named; the shas remain observed draws on the live boot, with concurrent-load as a further
   named caveat - the group-split race could itself be load-sensitive).
2. LIVE-L2 WAS NOT A COLD DRAW: its "req0" wall was 45.0s - the engine's CONTENT-KEYED prompt
   cache reused ~119914 tokens from LIVE-L1's sends (the DC window used --prompt-cache 0 exactly
   because of this; the parent should have foreseen it). LIVE-L2's two shas (528fc0e1/60d4be3f)
   are warm-read observations, NOT race draws. On the live boot (prompt cache on, the default)
   there is ONE true cold draw per prompt per boot: LIVE-L1 (d230cbea).
CONSEQUENCES: the live-boot draw series is STOPPED (no LIVE-L3; the parent launched L2 in error).
The clean cold race sampling needs the DC-style dedicated boot (--prompt-cache 0,
STRATA_ROUTE_STATS=1) - a PROD-DOWN WINDOW, the operator's decision alone. Until then the recon
agent stays the one prod-riding lane; the parent runs NO further sends against :8009.


## MODEL-ROUTING CORRECTED + THE PROD LANE PROPERLY OCCUPIED (2026-12-04, ~13:5x, the operator)

The operator corrected a repeated parent error: SURPLUS AND DEEPSEEK RUN REMOTE - they do NOT
ride prod. Consequences, now on record:
- The recon lane (surplus/deepseek-v4.1-flash#high) is a REMOTE lane; every earlier claim of
  the recon "riding prod" was WRONG, and the small 64-token requests in the engine log were
  WRONGLY attributed to it (their origin is not the recon; no attribution without evidence).
- The one-subagent-on-prod slot was EMPTY, not occupied.
- The PROD lane in opencode is the llamacpp provider (llamacpp/swift-1.5-iq3_xxs,
  llamacpp/ud-iq3_xxs - the swift-1.5 the :8009 health reports). Dispatched on it:
  ses_dbee9e6a3ffeoSSKrFZWBgxR2N, an explorer running the serve/-LAYER COUNTER TRACE - a main-work
  slice disjoint from the remote recon's C++-engine scope (where the counter lines are emitted
  from serve/, the engine->serve/ handoff, whether serve/ itself can interleave identical
  requests, which layer produces the DC dump line shape). Its report file is
  out/live-racedraw-20261204/prod-lane-serve-counter-trace-2026-12-04.md and it appends after
  EVERY step (the prod lane is content-unusable - the on-disk file is the deliverable, so the
  value survives a no-content wake).
Current lanes: the remote recon (C++ side) + the prod lane (serve/ side), disjoint scopes; the
parent sends nothing further to :8009; the candidate-fix design stays parked on the recon's wake.

