# [App] The production app rewrites conversation history in the prompt body (anchor/cache reuse floor)

FOR THE OPERATOR - final (2026-12-07). The tuple table landed and was parent-verified:
/home/srcds/.local/share/opencode/files/docs/2026-12-07_prod_app_park_restore_tuples.md
(246717 bytes, md5 c033dd58; the full 1746-row table). Method: the source log is LIVE, so all
numbers come from one frozen NUL-stripped snapshot (engine-prod-champion-20261129_snapshot.log,
58583 lines, md5 b1af0ccd); every line number refers to that snapshot.

## The measured picture (1746 parks, every one consumed by a following request)
- 58 parks structurally unconsumable (anchor >= n). 1688 consumable turns (A < n).
- 1657 of 1688 consumable turns (98.2%) reused LESS than the anchor depth: avg gap 12852
  tokens/turn; avg reuse fraction R/n = 0.785; 106 turns reused NOTHING (R=0).
- Only 89 of 1688 turns (5.3%) mounted a disk checkpoint (the restore path); 1657 ran the live
  path. 80 turns show the LADDER GAP (checkpoint mount L far below the parked anchor A,
  shortfall >= 1000 tokens; worst ~21.5k tokens, e.g. A=179731 mounted L=158203,
  snapshot lines 44713/44732).
- THE WORST gaps are NOT the ladder: the top-5 (gaps 206687..231034 tokens, snapshot lines
  40585/39283/39171/43414/47006) are FULL cache misses (R=0) at ~200k-token conversations
  where the anchor sits JUST BELOW n (n = A+5). Two candidate mechanisms, distinguishable
  with the engine's new STRATA_DISK_BEST_TRACE (=1) in a diagnostic boot: (a) the
  conversation evicted itself (generations=4 churn; a 200k-token .sess is ~5 GB class) before
  the next turn arrived; (b) an identity mismatch between the parked vector and the next
  prompt. The trace prints which bound rejected each generation - it will name the bucket.
- The previously-proven cases stand: the prompt-body divergence (conv-808's 73947 checkpoint
  rejected below 73947; two generations failing at the same 59696 floor) and the 16k ladder
  gap (the 14256 re-read on the observed turn, ~71 s at the measured rate).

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

## The 106 R=0 turns - CLASSIFIED (2026-12-17 frozen-snapshot forensics; full table + method in
## files/docs/2026-12-07_prod_app_no_reuse_turns_classification.md, 106 rows)
VERDICT: 106/106 = the LIVE WAKE reads 0 against an INTACT PUBLISHED DISK GENERATION - no restore
fired on the turn. Classes b/c/d are REFUTED (no boot in the gap - park and consumer are ADJACENT
lines, 106/106; n-anchor is {5,7} - same conversation, a 5/7-token turn; prefix intact). The
"eviction" label is BY ELIMINATION + the circumstantial over-512MiB disk-only signature (89/106);
there is NO per-turn eviction marker, and park-line counters are near-identical between R=0 and
reuse turns (disk-only 88/101 vs 1358/1624) - a reuse turn ALSO parks to disk-only and still
reuses. COUNTER-EVIDENCE: conv-185 has evicted=0 sidecars=36 yet R=0 -> eviction is NOT the
trigger; conv-244's checkpoint restore fires one turn late at 43419 -> the copy IS restorable.
38/106 wakes are followed within 60 lines by a restorable checkpoint of the same kind. The disk-
consuming path is the checkpoint-mount; these 106 took the live path and never consulted the
published .sess. COST: 4.21 GPU-hours of cold host reads; 0 engine errors, 0 timeouts/fallbacks
on any consumer line. CANDIDATE REMEDIATIONS (unimplemented): a per-conversation pin of the
just-published generation against the generations=4 LRU until the same conversation's next turn;
the live wake consulting a matching published .sess when the prompt anchor matches a published
generation. A bigger generations count is NOT supported by the evidence.
