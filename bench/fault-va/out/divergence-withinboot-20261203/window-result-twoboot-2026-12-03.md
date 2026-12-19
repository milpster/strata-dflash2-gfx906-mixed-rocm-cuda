# Window result - two boots, DIV-A1-LG and DIV-A1-AD0 (2026-12-03 20:43-21:05)

Scope: the two-boot window designed in oracle-redesign-window-knob-2026-12-03.md s4 and s8.
Boot 1 = instrumented A1, default `--adapt-every`. Boot 2 = A1 + `--adapt-every 0`, the causal arm.
Read-only: nothing was run, no process touched, :8009 not contacted. One file written (this one).

**Verdict in one line: boot 2 PASSES the pre-registered criterion - 21 of 21 warm-warm first-logits
pairs byte-identical, 28 of 28 including the cold row - against boot 1's 0 of 21. `--adapt-every 0`
removes the within-boot divergence completely, so **the adaptive tier is NECESSARY for it**. The
swap is the leading carrier, not yet separated from the tier-off placement (oracle review O1).**

## 1. Window identity

| field | boot 1 | boot 2 | source |
|---|---|---|---|
| key | DIV-A1-LG | DIV-A1-AD0 | logs/boot-DIV-A1-LG.env:1; logs/boot-DIV-A1-AD0.env:1 |
| pin | castagna-ab-pin-20261203-fix1, engine sha256 28c31860...79db4 | same | logs/DIV-A1-LG-identity.txt:5; logs/DIV-A1-AD0-identity.txt:5 |
| helper | rpcw-cuda sha 2204741d..., live sha matches | same | identity.txt:6-7 in both |
| config | configs/DIV-A1-LG.json sha d033467d | configs/DIV-A1-AD0.json sha 6b8a8425 | boot env:2-3 |
| arm | A1 verbatim (STRATA_NATIVE_MOE_LPR=1), no `--adapt-every` in .args | A1 + `--adapt-every 0`; source configs/A1-adapt0.json sha 1a7921cb | DIV-A1-LG-engine.log:6 (no flag); DIV-A1-AD0-engine.log:6 (flag); window-progress.tsv:23 |
| request template | sha 1367e0c0...8abd, temperature 0, enable_thinking false, max_tokens 1024 | same | logs/DIV-A1-LG-run1-driver.log, "request.template_sha256" |
| sends | 8 (4 driver calls DIV1..DIV4), 1 cold + 7 warm, greedy | same | LG-analysis:8-19; AD0-analysis:8-19 |
| conversation cache | /home/srcds/strata-window-caches/DIV-A1-LG, generations=0 bytes=0 (fresh) | .../DIV-A1-AD0, generations=0 bytes=0 (fresh) | LG-engine.log:76; AD0-engine.log:76 |
| steps | 11 of 11 rc=0 (20:43:42-20:53:55) | 12 of 12 rc=0 (20:54:38-21:05:01, incl. the armconfig row) | window-progress.tsv:12-22; :23-34 |
| dump | /home/.../DIV-A1-LG-logits.bin 6.75 GiB | .../DIV-A1-AD0-logits.bin 8.11 GiB | window-progress.tsv:21,33; LG-analysis:183; AD0-analysis:155 |
| prod after | restored, health 200, engine 6e2b48f4 | - | JOURNAL, "THE TWO-BOOT WINDOW - DECISIVE" (run report, no on-disk artifact) |
| confounds | **boot order**: boot 1 ran first and boot 2 second on the same evening, one boot per arm, so an order / page-cache effect cannot be excluded; env snapshots otherwise identical (card2 700 MHz, card3 808 MHz manual; mem_available 51934 / 52018 MiB) | same | boot env:7-10 in both; oracle-review-window-result s1 (O7) |
| why order is unlikely | boot 1 reproduced the earlier DIV-A1 window's 0/21 and its cold reply 0ea5d1a6 | - | LG-analysis:82-92, :69-75; window-verdict-2026-12-03 s2.1 |
| env leak | STRATA_AI_DIR / STRATA_DATA_DIR reported unset before both boots (the harness's own leak warning is the check) | same | run report; oracle-review-window-harness s4 C8 |

Fresh `/home` caches per boot come from the runner's `--key NAME` path derivation (JOURNAL, "--key NAME"),
so boot 2's send 1 is a true cold prefill and boot 1's artifacts are untouched.

Two deviations from the design, both recorded and neither weakening the result:

| # | design (oracle s4.3) | what ran | effect |
|---|---|---|---|
| D1 | boot 2 = control with **no** STRATA_LOGITS_DUMP | boot 2 carried the dump too (8.11 GiB) and produced the full per-record section | Boot 1 carried the identical dump and still diverged 21/21, so the per-window host copy is **not** the suppressor of the race. Boot 2 also gains the per-record equality (303/303). The pre-registered criterion is measured on DUMP_FIRST_LOGITS, present in both boots |
| D2 | boot 2 env delta = ROUTE_STATS only | ROUTE_STATS=1 in **both** boots' configs | No effect on the verdict; see 2.4 - it printed nothing in either boot |

Both boots also share `STRATA_ROUTE_TAIL_SKIP=7` ON (default), which "answers differ slightly"
(LG-engine.log:78; AD0-engine.log:78). It is identical in both, so it is a shared constant, not a confound.

## 2. The result, in the oracle's read order

### 2.1 Reply shas

Boot 1, DIVERGENT - 8 sends, 8 distinct replies (the DIV-A1 0/21 null reproduced):

| send | request | kind | sha16 | generated |
|---|---|---|---|---|
| s1 | run1/DIV1/req0 | cold | 0ea5d1a684a4997c | 526 |
| s2 | run1/DIV1/req1 | warm | dfbc3bf43f655348 | 799 |
| s3 | run2/DIV2/req0 | warm | fc7110101d1b1952 | 644 |
| s4 | run2/DIV2/req1 | warm | 91d27ad54bb6d984 | 612 |
| s5 | run3/DIV3/req0 | warm | 550ffb9f7193a6fd | 514 |
| s6 | run3/DIV3/req1 | warm | 331af8d30885a72d | 552 |
| s7 | run4/DIV4/req0 | warm | 9bd340d312e295b9 | 512 |
| s8 | run4/DIV4/req1 | warm | bc4089fc126cb17e | 480 |

Source: LG-analysis:8-19 (shas, generated), :82-92 ("8 sends -> 8 distinct replies: DIVERGENT",
"7 -> 7 distinct replies: warm-to-warm DIVERGENT").

Boot 2, IDENTICAL - 8 sends, 1 distinct reply 2c7ecaacf8d9230d, 844 generated in all 8
(AD0-analysis:8-19, :80-83: "8 sends -> 1 distinct reply: IDENTICAL", "warm-to-warm IDENTICAL").
Corroboration: the spec trace is identical in every round for 7 sends (301 rounds each) and for
s8 over its 274 rounds, where only the length differs (AD0-analysis:131-152).

**Pre-registered criterion (oracle s4.3): PASS = 21 of 21 warm-warm first-logits pairs byte-identical.**
Boot 2: 21 of 21 identical in all 303 records; 28 of 28 including the cold row
(AD0-analysis:171-196). Boot 1: 21 of 21 pairs differ, first at record 0
(LG-analysis:199-223). **PASS.**

### 2.2 First logits

Boot 1 (10 dumps, .5 and .8 are wrap re-reads of a different prompt and excluded): 21 warm-warm
pairs, none byte-equal, max|delta| 0.58-1.53, top-5-restricted delta <= 0.4784, argmax 760 in all
21, margin 5.5954-5.9870 (LG-analysis:94-158; the per-pair table starts at :107). Every one of the
21 is labelled "margin>delta: argmax stable by margin".

Boot 2: 8 dumps, every one sha 8b2eb9b47cdc353b, 993280 bytes / 248320 floats; all 28 pairs
`eq yes`, max|delta| 0, top5|d| 0, margin 5.8787 in every dump (AD0-analysis:85-130).

One cross-boot fact follows directly: boot 1's cold first-logits dump .0 is **also**
8b2eb9b47cdc353b (LG-analysis:96) - this artifact is the first-token logits, i.e. dump record 1
(pos 119918, T=1), not record 0 - so the cold first-token logits are byte-identical in both boots.
Boot 2's eight dumps equal boot 1's cold dump, and boot 1's warm dumps are the ones that moved.

### 2.3 G1 / G2 / G3 / G4 on boot 1's logits dump

**Record alignment (oracle review s2).** Every request opens with the 5-token read split into two
records: record 0 = pos 119914 T=4, record 1 = pos 119918 T=1. Generation round k is therefore
**record (segment start + 2 + k)**, and a round's committed ids are the argmaxes at rows
0..len(ids)-1 of its record - **not** the record's last row. Verified on the dump: records 0-5 are
pos 119914/119918/119919/119922/119924/119925 with T 4/1/5/5/1/5, and s1 record 2's row argmaxes are
1156, 682, 3766 = spec-trace round 0's committed ids (trace at LG-analysis:159-180).

G1 live-ness: 21 of 21 warm pairs differ at record 0, and 21 of 21 differ at some record
(LG-analysis:222-223). The race is live in the dump - so the dump's per-window sync does not
suppress it, and "deterministic under per-window sync" is not the reading of boot 1.

G2 first differing position: for all 21 warm pairs, first differing (rec,row,col) = r0 row0 col0
(LG-analysis:200-221) - inside the 4-token read record itself.

G3 consistency: **PASSES** on the aligned mapping - 179 of 179 rounds for send 1 and 299 of 299 for
send 2, comparing the last committed id to the argmax at row len(ids)-1 (oracle review s2). The
analysis file's G3 block prints "r0 dump 198 vs trace 3766" for every send because it compares
record 0 (the 4-token read) with round 0; that is the two-record offset, not a mapping failure
(LG-analysis:226-236). **The record->round mapping is exact**, and the earlier draft's "G3 FAILED,
G2's round reading void" is withdrawn.

G4 near-tie prediction (oracle s4.2), read at the flipped row of the aligned record:

| send | first id split | aligned record (pos, T) | flipped row | margin s1 / send | max abs delta at that row |
|---|---|---|---|---|---|
| s2 | round 20 | 203 (119967, 3) | 2 | 0.0154 / 0.0325 | 0.6041 |
| s3 | round 8 | 492 (119938, 4) | 0 | 0.1340 / 0.0290 | 0.2636 |
| s4 | round 1 | 726 (119922, 5) | 1 | 0.0091 / 0.0352 | 0.4844 |
| s5 | round 20 | 980 (119967, 3) | 2 | 0.0154 / 0.0090 | 2.9912 |
| s6 | round 20 | 1306 (119967, 3) | 2 | 0.0154 / 0.0694 | 0.7707 |
| s7 | round 29 | 1509 (119995, 3) | 2 | 0.0660 / 0.0053 | 0.5695 |
| s8 | round 38 | 1847 (120022, 3) | 2 | 0.1158 / 0.1395 | 0.7042 |

Source: oracle-review-window-result-2026-12-03.md s2, re-derived from the dump. The s3 row was
independently re-checked here: s1 record 10 (pos 119938, T=4) row 0 argmax 24297 margin 0.1340;
s3 record 492 row 0 argmax 10968 margin 0.0290; max abs delta at that row 0.2636 - matching the
review.

**The prediction holds 7 of 7.** Every flip is a thin-margin flip at the flipped row: margins
0.0053-0.1395, deltas at that row 0.26-2.99, and the perturbation exceeds the margin in both runs
(delta/margin 2x-332x). No flip needs a thick margin.

**The stronger test also passes (oracle review s2).** Over the pre-split committed rows of s7 and
s8 - 161 rows compared where the window shapes match - **0 rows flipped while max abs delta <
margin**, and every observed flip had |delta| >= margin. That is the near-tie prediction in its
exact form, and it is falsifiable; it had not been tested before the review.

The round-20 clustering is not a special round: s2, s5 and s6 all split at the same position
119967, whose committed-row margin in s1 is 0.0154 - a thin-margin position in the prompt.

Correction to the earlier draft, kept for the record: it read the margin at nominal record k (i.e.
round k-2) and at the record's LAST row, which produced a spurious "3 of 7 below the ceiling, 4
above at 5.6-10.9". Those above-ceiling margins belong to the wrong record (its s3 0.2728 is
record 490 = round 6; round 8's record is 492) and are **void**.

Boot 2's G4 for completeness: no committed-id split in any of the 8 sends (301/301/.../274 rounds);
near-row counts identical in all 8 sends (112 of 1096 rows), smallest margin identical to 4 decimals
(0.0001 at r288 row4) - a single deterministic trajectory (AD0-analysis:159-170, :210-220).

### 2.4 Route stats (G5)

`STRATA_ROUTE_STATS=1` was set in **both** boots (configs/DIV-A1-LG.json and DIV-A1-AD0.json, env),
but **no usable route-stats output exists**. The report string "routed experts per window width"
appears 0 times in either elog (grep count 0 on both files).

Proximate reason, from the read sites: the print is
`if (!rs.empty()) std::printf("routed experts per window width:\n%s", rs.c_str());` at
**generate.cpp:26062 @ 321023f602** - stdout, gated on route_stats_report() being non-empty, which
needs rs_on_ from verify.cpp:1147-1155, :2706-2731. The elog carries stderr only, so the same
block's "rounds of", "verify window", "dispatch" and "adaptive tier" lines are equally absent (grep
count 0 on both elogs), as are "routed experts per window width" and "GPU stages per window width"
in the boot consoles and the launcher logs (oracle review s4, O5). The counters may well have been
collected and simply never reached a captured stream. Whether `rs_on_` was set cannot be decided
from these artifacts.

Consequence: **G5 is unanswered.** There is no routing evidence on the warm path from this window,
and no route-stats number should be cited from it.

Not worth a dedicated window (oracle review s4): the carrier is established causally, and routing
evidence would only name which experts moved. The cheap move is to **capture the engine's stdout
into the elog** in the boot path (one redirect), so the next leg produces ROUTE_STATS and
VERIFY_PROFILE for free.

## 3. What the knob establishes

`--adapt-every 0` eliminates the within-boot divergence entirely, on the same pin, same template,
same 8-send protocol, and a fresh cache:

| | boot 1 (default `--adapt-every`, 4) | boot 2 (`--adapt-every 0`) |
|---|---|---|
| reply shas | 8 distinct | 1 distinct (2c7ecaac) |
| warm-warm first-logits | 0 of 21 byte-equal | 21 of 21 byte-equal |
| per-record equality | 21 of 21 pairs differ at r0 row0 | 303/303 records equal for all 21 pairs |
| swaps/window | 4.6-11.3, e.g. 10.6 on the first warm send | 0.0 |
| CPU experts per layer-window | 0.48-0.99 (0.56-1.19 entries) | 1.97 (2.89 entries), constant |
| adapt wait | 0.11 ms/window | 0.00 |
| cache hit rate | 96.6-98.3% | 91.1%, constant |

Sources: LG-engine.log:162,171,179,187,195,213,221,229,234,242 (decode timing, swaps, CPU experts);
LG-engine.log:163-246 (hit rates); AD0-engine.log:162-223 (0.00 adapt wait, 0.0 swaps, 1.97 CPU
experts, 91.1%); LG-analysis:82-92,199-223; AD0-analysis:80-83,171-196.

What this measures, exactly: **the adaptive tier is NECESSARY for the within-boot divergence.**
Two variables move together with the flag, and this window does not separate them (oracle review
O1, s1):

| variable | tier on (boot 1) | tier off (boot 2) |
|---|---|---|
| swap schedule | 4.6-11.3 swaps/window, adapt wait 0.11 ms/window | no swap round, adapt wait 0.00 |
| placement state | 0.48-0.99 CPU experts per layer-window (average), hit rate 96.6-98.3% | 1.97 CPU experts per layer-window (constant), hit rate 91.1% |

`--adapt-every 0` disables the whole tier (`adaptive = adapt_every > 0 && adapt_swaps > 0`,
generate.cpp:11741) and the initial placement changes with it. So the correct statements are: the
adaptive tier is necessary (measured); the swap is the leading carrier (not yet separated).

The elog evidence that made the swap the leading candidate: "per layer-window: CPU experts 0.87
(1.04 entries), VRAM hits 33.83, PCIe 0.00; 10.6 swaps/window" (LG-engine.log:162), and 33745 of
335040 routed rows served over PCIe or from the other GPU (LG-engine.log:166). The swap is the only
mechanism in the measured chain that changes the arithmetic evaluating a given routed expert run to
run (oracle-redesign s2.3, s2.4 rank 1); the tier-off placement is a different, static arithmetic
path.

**The separating arm (oracle review O1, s5):** `--adapt-every 100000` - the tier stays on, so the
initial placement is the tier-on one, but no swap round fires in a ~300-round send. It is the value
the source's own identity gates use ("The identity gates run with `--adapt-every 100000`",
include/strata/core/adapt_async_default.hpp:14), and it is the only arm that can plausibly keep the
baseline cold reply (0ea5d1a6) while being reproducible - which is what a keep-gate's sha clause
needs.

Note what the knob does NOT do: it does not remove CPU experts - it fixes them at a higher count
(1.97 vs 0.48-0.99) and drops the hit rate to 91.1%. So the defect is not "experts on the CPU"; on
this evidence it is the *changing* of tier between evaluations of the same expert. That distinction
is what the fix work has to respect.

## 4. The cold-sha observation

| fact | value | source |
|---|---|---|
| A1-r1 baseline cold reply | 0ea5d1a684a4997c | AD0-analysis:67-73; LG-analysis:69-75 |
| boot 1 cold reply | **0ea5d1a684a4997c**, and 16 of 16 pass-0 counter keys identical to A1-r1 | LG-analysis:69-75 ("A1-r1/A1 16 0 - identical") |
| boot 1 cold first-token logits | 8b2eb9b47cdc353b | LG-analysis:96 |
| boot 2 cold reply | **2c7ecaacf8d9230d** (differs), 844 generated vs boot 1's 526 | AD0-analysis:9,80 |
| boot 2 cold counters vs A1-r1 | **16 of 16 identical** ("A1-r1/A1 16 0 - identical") | AD0-analysis:67-73 |
| boot 2 cold first-token logits | 8b2eb9b47cdc353b - the same bytes as boot 1's | AD0-analysis:87; LG-analysis:96 |

Precision on the artifact: 8b2eb9b4 is the FIRST_LOGITS dump, which is **dump record 1** (pos
119918, T=1, the first-token logits), not record 0 (the 4-token read) - which is why "first window"
and "token 1" are the same thing for this file (oracle review s3a).

Both facts stand: boot 1's cold send reproduced the A1-r1 baseline exactly, counters and reply.
Boot 2's cold send is deterministic (it equals its own 7 warm sends) but its reply differs from the
baseline - so the adapt path shapes the cold generation too, even though the cold prefill counters
are byte-identical to the baseline's.

Where the two cold boots part, localised on the dumps (oracle review s3a; re-checked here):

| dump record | position | T | boot 1 vs boot 2 |
|---|---|---|---|
| 0 | 119914 | 4 | byte-equal |
| 1 | 119918 | 1 | byte-equal |
| 2 | 119919 | 5 | byte-equal |
| 3 | 119922 | 5 | byte-equal |
| 4 | 119924 | 1 | byte-equal |
| **5** | **119925** | **5** | **FIRST DIFFERENCE, max abs delta 0.6977** |
| 6 | 119930 | 3 | differs |

Records 0-4 are byte-equal; **record 5 = round 3 (pos 119925) is the first difference**. The first
committed-id difference is at **round 20 (pos 119967)** - the same thin-margin position as the warm
splits. So the adapt path's action window is between round 2 and round 3 of the cold send, and its
first committed consequence lands 17 rounds later at a near-tie. (The earlier draft's "later in the
decode" understated a fact that was in hand.)

Two consequences, both measured:

1. The cold reply difference is **not** at token 1: the first-token logits are byte-identical
   (8b2eb9b4) and the records agree through round 2. The replies part from round 20 on (844 vs 526
   generated).
2. The cold MMQ pass-0 counters are **insensitive** to the adapt knob (0 differing keys in both
   boots against A1-r1), yet the replies differ. So counter equality certifies the **prefill
   fingerprint within one tier setting**: it does not certify generation, and it does not cross the
   tier setting. That is narrower than "same arm". The noise report's 2x2 is over all 16 cold
   comparisons **including cross-arm ones** (A2-r1 vs A0-r1, A3-r2 vs A0-r1, A4-r1, A5-r1, A6-r2 and
   so on; firstlogit-noise-and-counter-correlation s5), and boot 2 is a 17th: counters 16/16
   identical, reply different. **The 2x2 becomes 16 of 17** - 6 counters-same/reply-same, 1
   counters-same/reply-drift (boot 2), 0 the other way, 10 counters-drift/reply-drift. The direction
   "counter drift => reply drift" survives 10/10; "counter equality => reply equality" now has one
   boundary, and that boundary is the tier setting (oracle review O4, s3b).

**Retraction owed to the noise report (oracle review s3b).** Its s6 reads the within-boot warm
divergence as "per-launch numeric noise on the cache-resume / generated-token path" and calls the
warm path "always-noisy". Boot 2 measured 21 of 21 warm-warm pairs byte-equal across seven separate
HTTP requests with the tier static. **The warm path is not per-launch noisy; it is
tier-schedule-driven, and that clause is withdrawn for the warm path.** Nothing in the 14-leg table
moves.

## 5. What this window does NOT answer

| # | open question | why this window cannot answer it | what would |
|---|---|---|---|
| Q1 | Is the cross-boot counter/reply drift (A1-r2, A2..A6) the same adapt mechanism acting at prefill? | boot 2's cold send matched A1-r1 on 16 of 16 pass-0 counters under a static tier, which is strong evidence that A1-r2's prefill drift is tier-schedule-driven - but it is not the separating measurement (one cold prefill per boot, and the arms differ) | no longer on the critical path: run the noise report's **same-boot double cold prefill with MMQ logging on** (firstlogit-noise-and-counter-correlation s6) only if the 100000 arm fails to reproduce the baseline sha (oracle review s5) |
| Q2 | Does `--adapt-every 0` cost throughput, and can any arm keep the baseline reply? | adapt exists for speed; nothing was measured for a speed claim - one boot each, both with the dump on, no repetition. Note also that `--adapt-every 0` changes the completion sha by construction, so the keep-gate's sha clause cannot pass it | the B0 / F1 (`--adapt-every 100000`) / F2 keep-gate window, n=2 legs per arm, gen_tps + ttft + sha + memory per leg (oracle review s5) |
| Q3 | Where in the forward pass does the swapped-tier arithmetic differ (kernel, layer)? | no depth dump on this pin under `--layer-split 30` (oracle-redesign s4.1) | a build-side hidden-state tap, fixer work |
| Q4 | Does the fixed layout (1.97 CPU experts, 91.1% hit rate) itself change the reply? | it does: boot 2's reply is 2c7ecaac, not the baseline 0ea5d1a6 | already answered as a fact; the *consequence* for output identity is a product decision |

Raw observations that bear on Q2 but are not a speed claim: warm wall 21.9-50.1 s (boot 1) vs
25.7-27.4 s (boot 2), and decode 84.0-97.2 ms/window (boot 1) vs 84.2-89.8 ms/window (boot 2), all
with the dump active (LG-analysis:8-19; AD0-analysis:8-19; LG-engine.log:162-242; AD0-engine.log:162-223).
Adapt wait is 0.11 ms/window, so the adapt path is nearly free in time on this config while buying
hit rate; no tps number is claimed here.

## 6. Provenance

| claim | file:line |
|---|---|
| pin, engine and helper shas, live match | logs/DIV-A1-LG-identity.txt:5-7; logs/DIV-A1-AD0-identity.txt:5-7 |
| config paths and shas; no / with `--adapt-every 0` in args | logs/boot-DIV-A1-LG.env:2-3; logs/boot-DIV-A1-AD0.env:2-3 |
| engine command lines | DIV-A1-LG-engine.log:6; DIV-A1-AD0-engine.log:6 |
| arm config sha 1a7921cb | window-progress.tsv:23 |
| template sha 1367e0c0, temperature 0 | logs/DIV-A1-LG-run1-driver.log (request.template_sha256, request.settings) |
| boot 1 sends, shas, verdicts | logs/DIV-A1-LG-analysis.txt:8-19, :82-92 |
| boot 2 sends, shas, verdicts | logs/DIV-A1-AD0-analysis.txt:8-19, :80-83 |
| boot 1 pairwise first logits | logs/DIV-A1-LG-analysis.txt:94-158 |
| boot 2 pairwise first logits (all zero) | logs/DIV-A1-AD0-analysis.txt:85-130 |
| G1/G2 boot 1 | logs/DIV-A1-LG-analysis.txt:199-236 |
| G3 passes on the aligned mapping (179/179, 299/299) | oracle-review-window-result-2026-12-03.md s2 (corrects LG-analysis:226-236) |
| G4 boot 1 aligned table, 7/7 flips, 161-row stronger test | oracle-review-window-result-2026-12-03.md s2 |
| record alignment +2 (pos 119914 T=4, 119918 T=1, 119919 T=5, ...) | re-checked on /home/srcds/strata-window-dumps/DIV-A1-LG-logits.bin record headers; oracle review s2 |
| cold divergence at record 5 (pos 119925, 0.6977), first id diff round 20 | oracle-review-window-result-2026-12-03.md s3a; re-checked on both dumps |
| 8b2eb9b4 = FIRST_LOGITS = dump record 1 (pos 119918) | oracle-review-window-result-2026-12-03.md s3a |
| boot 2 per-record equality, G4 | logs/DIV-A1-AD0-analysis.txt:159-196, :210-220 |
| boot 2 spec trace identical | logs/DIV-A1-AD0-analysis.txt:131-152 |
| cold vs A1-r1 in both boots (16/16 identical) | LG-analysis:69-75; AD0-analysis:67-73 |
| swap/CPU-expert/hit-rate numbers | DIV-A1-LG-engine.log:162-246; DIV-A1-AD0-engine.log:162-223 |
| route-stats print site and its guard | src/program/generate.cpp:26062 @ 321023f602 (not :25193); src/core/verify.cpp:1147-1155, :2706-2731 |
| tier on/off condition | src/program/generate.cpp:11741 |
| 100000 is the identity-gate value | include/strata/core/adapt_async_default.hpp:14 |
| cache dirs fresh (generations=0) | DIV-A1-LG-engine.log:76; DIV-A1-AD0-engine.log:76 |
| steps, rc, times, dump sizes | window-progress.tsv:12-22, :23-34 |
| prod restored, 6e2b48f4, health 200 | JOURNAL, "THE TWO-BOOT WINDOW - DECISIVE" (run report, no on-disk artifact) |
| design: two boots, G1-G6, pass criterion, carrier hypothesis | oracle-redesign-window-knob-2026-12-03.md s2.3, s4.2, s4.3, s8 |
| 2x2 population (cross-arm), 16/17, warm-path retraction | firstlogit-noise-and-counter-correlation-2026-12-03.md s5, s6; oracle-review-window-result-2026-12-03.md s3b (O4) |
| carrier wording, boot-order confound, L8-L10, next leg | oracle-review-window-result-2026-12-03.md s1, s5, s6, s8 |

## 7. Limits

| # | limit | consequence |
|---|---|---|
| L1 | one boot per arm | the elimination is demonstrated once. 21/21 bounds the per-pair divergence rate under adapt-off at <= 14.3% (95%, rule of three: 3/21); it is not a rate estimate |
| L2 | the analysis file's G3/G4 block is misaligned by two records and reads the record's last row | G3 passes and the G4 flips are 7/7 thin-margin once corrected (oracle review s2); anyone reading LG-analysis:226-248 without the +2 offset reproduces the wrong table, so the alignment rule and the hard G3 gate must land in analyze_withinboot.py (fixer, CPU only) |
| L3 | the corrected G4 table is the review's re-derivation | the s3 row was re-checked here against the dump (margins 0.1340/0.0290, delta 0.2636); the other six rows and the 161-row stronger test rest on the review's re-derivation alone |
| L4 | G5 produced nothing | no routing evidence on the warm path; the mechanism is established causally (the knob) but not measured at the router |
| L5 | dump-to-send mapping is by prompt-line count, marked UNCERTAIN in both analysis files | for boot 1 only .0 (the first dump, cold) is load-bearing, and for boot 2 all 8 shas are equal, so the mapping cannot change either verdict |
| L6 | both boots ran with the full logits dump | per-window sync is excluded as a suppressor by boot 1's 21/21 divergence under the same instrumentation, but neither boot measures the undumped timing |
| L7 | no speed measurement | no tps claim, in either direction |
| L8 | no second adapt-off boot (oracle review s6) | the boot-level determinism claim is n=1; the within-boot 21/21 is a real bound, a "deterministic boot" reading is not |
| L9 | no `--adapt-every 100000` arm (oracle review s6) | swap and tier-off placement are unseparated, so "the swap is the carrier" is a leading hypothesis, not a measurement |
| L10 | the noise report's "per-launch numeric noise on the cache-resume path" reading is left standing in that report (oracle review s6) | this window contradicts it for the warm path (s4 retraction); the noise report needs the same edit before either document is cited alone |
| L11 | boot order: boot 1 ran before boot 2, one boot per arm | an order / page-cache effect is not excluded (oracle review O7); boot 1 reproducing the earlier DIV-A1 0/21 and 0ea5d1a6 makes it unlikely |
