# Oracle review round 2 — helper PP + TG viability plan — 2026-12-01 (fast pass)

Input: rev 2 of bench/fault-va/out/helper-pp-tg-viability-plan-2026-12-01.md (commit 86a3c5f4c5, 1 file,
+12/-2). Scope: re-run the round-1 fix list (bench/fault-va/out/helper-pp-tg-viability-plan-oracle-review-round1-2026-12-01.md,
commit a21f5ca31f) against rev 2. Read-only; no builds, no boots, no :8009 touches.

## The 3 advisory items — resolution verdicts

| # | round-1 advisory | rev 2 resolution | verdict |
|---|---|---|---|
| 1 | Lever cross-numbering at §2.2 option (A) ("lever #5 of the opt program" vs stage 4's "lever #1") | Line 72 now reads "the opt program's lever 1 — the perf analysis's proposal #5 — ABSORBED here"; the stale text's count in the file is 0; the wording now matches stage 4's convention and the opt program's own row 1 (which itself carries the perf-analysis "#5" label) | RESOLVED |
| 2 | Name MIXED_GPU_HELPER.md:8/:19 as stale 2026-10-28-era status lines superseded by the doc's own socket2 section | New callout at section 0 (lines 20-24) quotes both stale lines verbatim, names :129-137 as the superseding socket2 section, cites the config + generate.cpp:12858 / prefill.cpp:5384 as what settles it, and scopes the doc's own update to a separate docs lane | RESOLVED — accurate to the doc's actual lines (round-1 verified: line 8 = "Prompt prefill is not offloaded and no prefill offload is claimed", line 19 = "Batched prompt prefill uses a separate engine path and does not call it"; the socket2 prompt-tier text is at :129-137; the code cites were verified at the declared wt tree @ dcc35064f4) |
| 3 | Name STRATA_PREFILL_HELPER_SOURCE as the in-tree precedent for stage 2's blob-supply seam | Stage 2's design paragraph (lines 107-111) names the knob, cites generate.cpp:12010-12027, quotes the code comment ("the prompt path may take a blob a helper's VRAM cache already holds from that cache instead of reading the files"), states default off, and positions it as the SOURCE-layer precedent the kBlob wire/2b build on | RESOLVED — accurate to the code: the comment block at wt generate.cpp:12010-12014 reads "...already holds from that cache instead of reading the files again. ... Default off: the prompt path's source is srcp" (the plan's quote drops only the trailing word "again"; meaning unchanged). Tagged [S]. |

## Diff-scope check

git show 86a3c5f4c5: exactly 1 file (the plan record), +12/-2 — matches the fix round's claim. The three
hunks are: the section-0 callout (pure addition), the §2.2 option (A) row's lever naming (in-place reword;
the what-it-is / expected-gain / risk columns are byte-identical), and the stage-2 precedent paragraph
(pure insertion before the existing "Sizing:" sentence). No decision, gate, leg, falsifier or file target
was altered; no other file touched.

## Re-affirmations (spot-check)

The substance the round-1 A-E passes rested on is untouched by the diff (the diff is wording + two pure
insertions), so A-E stand: premise correction (config + JOURNAL:207-215 + the doc's own :129-137), the TG
facts and the 5297 cite (correct at the declared wt tree — round 1's reversal of the parent's drift flag
stands; 5228 is the main tree), the code cites, the lever absorption, the style. Nothing new found for
the parent.

## FIX LIST

Empty.

## Overall verdict

APPROVED — the fix list is empty; the iterate loop can close at this round.
