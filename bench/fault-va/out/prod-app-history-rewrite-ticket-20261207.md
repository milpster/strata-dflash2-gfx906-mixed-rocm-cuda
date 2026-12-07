# [App] The production app rewrites conversation history in the prompt body (anchor/cache reuse floor)

FOR THE OPERATOR - draft (2026-12-07); the tuple table lands when the log extraction finishes.

## Finding (every fact verified on-disk this session)
The engine's conversation-cache reuse on prod tops out at the 16k-ladder rung (e.g. prompt
73952 -> 59696 reused + 14256 re-read; ~13745 of those sit between the rung and the true
shared prefix). This is NOT an engine consume defect:
1. The gen-end anchor (T=74657) is structurally unconsumable for any next prompt shorter
   than T (best()'s p < n gate) - by design the anchor only serves LONGER continuations.
2. Two independent published generations fail the token test at the SAME floor (59696) and
   conv-808's own 73947 checkpoint was rejected BELOW 73947: the incoming prompt diverges
   INSIDE THE PROMPT BODY, before the assistant reply boundary.
3. Live counter-proof (the faithful soak on the same engine, 2026-12-07): a client that
   re-sends history verbatim (assistant reply content-only) gets 80073 of 80224 tokens
   reused (99.8%, wall 14.1 s vs 165.0 s cold) - the engine reuses exactly what the client
   preserves, turn after turn (3/3 turns).
=> The production app's history is NOT byte-stable between turns: candidates are history
compaction/summarization, system-prompt or tool-list churn (counted in the prompt),
or non-deterministic history reconstruction. Only the app can fix what it no longer sends.

## Cost on prod (measured)
Every divergent turn re-reads the gap at ~200-524 tok/s: the 14256-token gap cost ~71 s
on the observed turn. Also the parks churn the 24576 MiB conversation-cache disk budget
(generations=4: the champion conversation evicts itself within ~4 divergent turns).

## What the app should do (candidates for the app maintainer)
- Keep each turn's history byte-stable once sent (append-only; no re-compaction of already
  sent turns; stable system/tool prefix ordering).
- If compaction is required, compact at TURN BOUNDARIES ONLY and never rewrite tokens
  below the previous turn's end - the engine checkpoints the turn boundary and can resume
  from it (proven live).
- Note: the engine's 16k checkpoint ladder still catches the longest stable prefix, so the
  app keeps partial reuse even while rewriting - the loss is bounded by the ladder gap.

## Engine-side companion work (separate lane, not a blocker for the app fix)
- M1/M2: an opt-in DiskCache::best() trace printing T, n, shared, the first differing
  index K (the measurement vehicle that will name the app's exact divergence point in live
  traffic, with the decoded tokens at K).
- Guards: the park->restore->park nested-vector regression test + the turn-boundary
  invariant test (in the anchor lane's fixer scope, oracle-reviewed).
