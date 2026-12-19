# Anchor-consume fix brief, round 2 (2026-12-07; oracle round-1 CHANGES applied, P1-P6)

## VERDICT THIS LANE NOW SEEKS (made reachable by the evidence)
The production "anchor never consumed" is NOT an anchor-consume defect; the disk-path
turn-boundary question is OPEN. Live proof (2026-12-07 soaks, the anchored prod): a faithful
client (full history re-sent, assistant reply content-only) gets 80073 of 80224 tokens reused
(99.8%; wall 14.1 s vs 165.0 s cold) - the engine reuses the turn-boundary checkpoint FROM
THE IN-SESSION CHAIN (live/checks; the 80073 pair restored from the draft ring, champion log
58093). ZERO DiskCache restores occur in the soak window (champion log 58070-58120; the last
disk restore in the whole log is 57064): the DISK consume path was NOT exercised and remains
UNMEASURED. The production app diverges inside the PROMPT BODY (conv-808's own 73947
checkpoint rejected BELOW 73947; two independent generations fail at the same floor 59696),
i.e. client-side history rewriting (compaction, system-prompt/tool-list churn, or
non-deterministic history) - that explains why the anchor (T) is worthless; it does NOT
explain why the turn boundary is unreachable from disk, which is the open engine question.
Soak facts also recorded: the turn-boundary checkpoint at 80073 CARRIES A PAIR (58093 - the
tail checkpoint gets one, de-risking C2), and the 33x non-prefix refusal family REPRODUCES
in the faithful soak too (58092, conversation_state.cpp:99) - not only in the divergent
app's traffic.

## CORRECTED root cause (supersedes round 1's)
- The gen-end anchor T=74657 fails p<n against the next prompt 73952: for ANY next prompt
  shorter than T the anchor is structurally unconsumable (conversation_disk_cache.hpp:231).
- The measured loss is the LADDER GAP: 14256 re-read of which ~13745 sit between the 59696
  rung and the true shared prefix. A consumable anchor could not have recovered them.
- Aggravator (a) of round 1 is RETRACTED: "advanced 0 of 4096" means live==published - the
  gain gate working, not a freeze.

## Remaining unknown: K (the first differing index) in LIVE app traffic
Only the production app's traffic shows K. The existing trace (generate.cpp:19944-19962)
compares live, not the published file, and only when live_ok is false - it cannot answer
the publish-gate question. The measurement vehicle (fixer lane 1, tiny, opt-in):
- M1: an opt-in trace in/after DiskCache::best() printing per generation: T, n, shared, the
  first differing index, AND WHICH BOUND REJECTED IT (p>=n / p>shared / p>T / image horizon)
  - without the failed bound the trace cannot separate "anchor too long" from "divergence
  below". Approx. 10 lines, gated on an env knob, off by default; byte-identical default path
  - a CPU test asserts the park plan is unchanged with it off.
- M2: allowlist the trace env at diag_boot.sh:124 (the STRATA_GEN_ANCHOR precedent).
- M3: with the trace armed, K must come from a DISK RESTORE (a session replacement, a
  restart, or a conversation switch) - best() is not called on the live path, so live traffic
  prints nothing. Decode the tokens at K in both vectors (the trace carries both token ids)
  to classify: reply boundary vs prompt body rewrite vs system-prompt churn. The soak's two
  reproduced facts anchor the expectation: the 80073 pair (58093) and the 58092 non-prefix
  refusal.

## The recoverable-value candidate (only if K justifies it; not before)
The deepest prefix any content-only rewrite preserves is the end of the user-prompt region -
the turn boundary. The chain already cuts a checkpoint there (generate.cpp:22180 cuts
{..., n-1}; :22318 makes it). CANDIDATE C2: capture + pair + PUBLISH + PIN the
turn-boundary checkpoint so a client that rewrites its recent turns still reuses everything
up to the last boundary it preserved. CONSTRAINTS that gate C2 (priced):
- --prompt-cache-spread evicts the tail first (generate.cpp:15913) - the tail checkpoint IS
  the turn-boundary one; C2 must pin it or the spread eats it.
- Publish price, measured: 2211 ms for a 74657-token park (champion log 57083); ~1.75 GiB
  per write (conv-1.sess class) against the 24576 MiB disk budget = ~14 writes; with
  generations=4 the champion conversation evicts itself within 4 divergent turns.
- W2 parity compares the mount-boundary hash at the same L on BOTH builds; a fix that moves
  which L is selected must pin L for the comparison or it passes vacuously.
- The 33x "checkpoint is not a live token prefix" refusals (conversation_state.cpp:99) are
  the same divergence family (they reproduce in the faithful soak too, 58092): a reported
  metric in every leg, never silently moved.
- The faithful soak proves IN-SESSION reuse only; it does not validate park->restore across
  a session replacement - the disk path stays unmeasured until M3 runs.
- Rejected outright (round 1, kept rejected): A (no implementation site; disk_park runs at
  end-of-request with no incoming prompt; where live==published it is a no-op) and B as
  written (built bodies above target_ckpt are never written - :15265 - so removing the
  :15315 resize advertises checkpoints with ZEROED gdn/ple/tails and a later mount installs
  them silently; a correct B needs lazy re-read from the file - a large change, not minimal).

## Guards (round-1 P5 applied)
1. (restated) next turn's reused == the deepest checkpoint that is a genuine prefix of the
   incoming prompt (NOT "== prior anchor" - that fails by construction for shorter prompts).
2. (demoted to confirmatory) best() selects T when nested: tests/core/
   conversation_disk_cache_test.cpp:270-273 already asserts it; passes on today's build.
3. (mandatory) park->restore->park soak asserting .sess vectors are NESTED: park [500,1000],
   restore at 500, park again -> must publish [500] only (this reproduces the ratchet class).
4. (new) turn-boundary invariant: an explicit park/restore test at the prompt-end prefix -
   the deepest checkpoint a content-only rewrite can use is the turn-boundary one - AND it
   asserts the boundary checkpoint's PAIR is published and restored with it (evidenced live:
   the 80073 pair, champion log 58093).

## Governance
- STRATA_GEN_ANCHOR stays opt-in until the W2 parity window (STRATA_GEN_ANCHOR=1 +
  STRATA_STATE_HASH=1 + STRATA_CKPT_REREAD=1, --adapt-swaps 0, same-L mount-boundary hash)
  passes; the default flip (conv_cache.hpp:135) only after that.
- C2 ships opt-in behind its own knob; the default path stays byte-identical to the last
  release; the operator promotes nothing automatically.
- The app-side finding (client rewrites history in the prompt body) goes to the operator as
  an app-side ticket with the K/decoded-region evidence once M3 runs.

## Lane constraints (hard, unchanged)
Fixer lane: code + builds + guards only; no boots, no GPU work, nothing on :8009 or its
processes. [Engine] commits on helper-ipc-diet in /mnt/srcds/Strata-wt-helper-ipc; the
parent pushes to fork, never the fixer. Commit incrementally.
