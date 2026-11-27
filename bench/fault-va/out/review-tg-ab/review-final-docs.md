# Review: settled promotion/A-B docs — ec6f3f0240 + ccfdd95d08 (CPU-only)

Subjects: `ec6f3f0240` (journal/fault-cause-2026-11-26.md, +54) and `ccfdd95d08`
(journal/optimisation-report-2026-11-25.md, +74/-30). Read-only; no GPU, no boots, no signals,
no completions. Prod on :8009 was not touched. Logs under bench/fault-va/out/review-tg-ab/.

## Verdict: REPAIR (documentation only; the primary numbers all re-derive)

All the headline figures below match the primary logs verbatim. Four wording/evidence defects
remain, none of which changes a measured number.

## Verified against primary artefacts

| claim | primary source | result |
|---|---|---|
| engine/helper pins | run/staged-fix-pin/{rpcw-hip/strata,strata-expert-helper-patient} | 20b86c87… and 9d16742d… confirmed by sha256 |
| pool_bytes 34359738368 | logs/engine-prod-staged-fix.log | line matches; 36864-4096 MiB = 32768 MiB = 34359738368 |
| KV 262144 of 262144 (3.1 GiB) | same | verbatim |
| 3699 auto slots, pre-filled 4951/4951, 10.0 s, 982 MB/s | same | verbatim |
| helper listening x2, preflight 7569/7842, 3655 slots 6.83 GiB, fill-mib, 567 MiB free | prod-swift15-…-2126895-helper.log | verbatim |
| probe judge 102 = 55 reused + 47 read, 5 generated, 44.4/5.8 tok/s | engine-prod-staged-fix.log | verbatim |
| 0 non-finite/#879 | all three prod logs | count 0 each |
| ENGINE-PIN line 107 | bench/fault-va/out/diag/ENGINE-PIN.txt | matches |
| A/B 0 pairs, 2-judge window rejections, boot 4 policy | 20261127-193112.json/.md, direct-b2 runner.log | INCOMPLETE, formed 0/2, rc 1, "34.3 GiB < 40 GiB" |
| prefill 324.1 / 319.9 / 325.5; TG 25.6 / 25.9 / 24.5 | per-boot ptrguard-*.engine.log | verbatim; recomputed 239393/738.668 = 324.1 etc. |
| continuation 239,388 + 535, 11.7/11.7/11.8 s, 45.7/45.8/45.3, 494 gen | same | verbatim |
| 514+494 = 1008 | same | 1008 |
| drafts ~396-398 of 408-417, 394 of 396 | same | 397/408, 398/417, 396/413; 394/396 |

## Repairs (routed to the original owners)

1. **`journal/optimisation-report-2026-11-25.md:482-483`** — "every rate in this report was
   measured on the A/B arm pins listed at the top, not on the promoted tuple" is false for the
   practical 240k row added by this commit: staged 324.1/325.5 is **20b86c87** (the promoted
   engine) and direct 319.9 is c21bba2c. Fix: add "except the practical 240k row (§9), measured on
   20b86c87 (now the promoted engine) against the pre-fix c21bba2c". (owner : ses_de28c0307)
2. **The 48-read total** — `journal/fault-cause-2026-11-26.md:881` and
   `journal/optimisation-report-2026-11-25.md:495,510,651`. "48 clean cold 58k reads" is a
   cross-window/cross-binary/cross-guard count (W9 12 on 5241c3d1 guard on; W10 12, W11 12, W12 12
   on 20b86c87, guard on/off/off), while the same document says "no cross-window accounting"
   (fault-cause:852-854) and withdrew the 24-read arithmetic. The journal sentence also reads
   self-contradictory ("~30 bar not met: 48 clean reads"); the report has the per-class gloss, the
   journal does not. Fix: give the per-window counts with engine/guard, state "no single class
   reaches 30", and label the total as observations, not a denominator or probability; or drop it.
   Also list W11 in the report:495 enumeration (the 48 includes it). (fault journal : ses_de7a953c;
   report : ses_de28c0307)
3. **The two-judge-line cause** — `journal/fault-cause-2026-11-26.md:891-894` and
   `journal/optimisation-report-2026-11-25.md:622`. The split is not a property of "practical
   mode": the boot log (`boots/20261127-193112-staged-b1/logs/W8-A-pp-r0-boot.log:17`) says
   "thinking capped at 512 of max_tokens 1024 (budget 2000)", and the first request produced 514
   tokens (512 thinking + wrapping) followed by a KV-reusing answer continuation (#615). Fix: name
   the thinking cap as the cause and say the queued window-check fix must accept N judge lines for
   any multi-request read. The "514+494=1008, which is why two judge lines" sentence
   (fault-cause:907) is a non-sequitur (1008 < 1024) and should be reworded the same way.
4. **"2 clean 240k legs"** — `fault-cause:881`, `optimisation-report:510,651`. Three clean cold
   240k reads ran (staged b1, direct b1, staged b2). If the count is for the promoted engine, say
   "2 staged 240k legs (plus the pre-fix direct leg)"; otherwise say 3. (both owners)
5. **`fault-cause:864`** — "config … (… fill 7000 …)": fill-mib is the helper argv cap
   (helper log: "fill-mib cap 7000"), not a config key. Move it to the helper row. (fault journal)

Optional: the probe response text `promotion-probe-ok` is parent-attested only (the table says
"(parent check)"); no readable log carries the text, only the judge line. State that explicitly.

## What did not regress

No speedup/no-cost/eradication claim was added; "no cost proven" is explicitly absent; the 16.9 GB
figure stays an estimate; the caveats (fork lineage, per-class bar, open fault families, mode A)
are present. The A/B is correctly labelled not a paired comparison.

## Addendum (settle re-check: ea14313d8f + d3c3551462)

All five findings above are closed:

- R1 arm-pins exception: optimisation-report:482-484 now excepts the practical 240k row (staged 20b86c87, direct c21bba2c). Closed.
- R2 cross-window 48: fault-cause:879-890 is a per-window table (W9 12 on 5241c3d1 guard on; W10/W11/W12 12 each on 20b86c87, guard on/off/off), labelled observations, "not a denominator, a rate or a probability", not pooled, "no single class reaches 30". Report repeats the four 12-read observations with W11 listed (:493, :510-514, :657-659). Closed.
- R3 thinking-cap cause: fault-cause:904-908 and optimisation-report:624-631 name "thinking capped at 512 of max_tokens 1024", require N judge lines, and reword the "514+494=1008 -> two lines" non-sequitur. Closed.
- R4 240k count: "2 staged 240k legs (plus the pre-fix direct leg)" in both. Closed.
- R5 fill 7000: now a helper argv note (fault-cause:863-865), removed from the config tuple. Closed.

**Remaining (small wording, not a re-open): the cold "TG" column label.** fault-cause:912 and optimisation-report:634 head the column "TG" with 25.6/25.9/24.5. report:628 states 514 = 512 thinking + wrapping; fault-cause:907 says "514 generated for the cold 240k" without the 512-thinking breakdown, so 25.6 can be read as answer generation. Minimum fix (owner ses_de7a953c; optional for ses_de28c0307): head the column "TG (thinking segment)" or add one sentence: "25.6 is the decode rate of the 514-token thinking segment (512 thinking + wrapping); the answer is the continuation, 494 tokens at ~25.1."

Checks: read-only diffs of both commits; no GPU, no boots, no signals; prod on :8009 untouched. No new overclaim: observations-only 48, parent-attested probe text, no speedup/no-cost/eradication claim.
