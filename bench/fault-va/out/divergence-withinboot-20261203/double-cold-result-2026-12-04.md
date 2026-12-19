# Double-cold result - the same-boot separating measurement, DC-DC1 (2026-12-04 00:28-01:10)

Scope: the measurement the noise report proposed and three reviews kept open - two (here, eight) cold
prefills of the SAME prompt INSIDE ONE BOOT, with expert-group split counters and completion shas
both recorded. The counters are the FP16 expert-group path: MMQ is frozen OFF in this pin and set to
0 in both the arm and boot configs (s1). Read-only over the artifacts; documents only.

Revised against oracle-review-double-cold-result-2026-12-04.md: R1-R10 (commit 5cf6d9a9aa) and the
amendment s10.1-10.6 (commit e2832523cd, which withdraws R10 and leaves D1-D3).

**Verdict in one line: the cold prefills inside one boot DISAGREE - 4 distinct replies in 8 cold
sends, and the prefill counters differ in exactly the pairs whose replies differ. The source ACTS
PER PREFILL: a race in the prefill path, not state fixed at load.**

## 1. Window identity

| field | value | source |
|---|---|---|
| boot | DC-DC1, one engine process, engine_pid 2879509 | logs/DC-DC1-run.log (launcher/identity block); window-progress.tsv:39 |
| pin | castagna-ab-pin-20261203-fix1, engine sha256 28c31860...79db4, MATCHES | DC-DC1-run.log (pin line, identity block) |
| helper | rpcw-cuda sha 2204741d..., live sha matches; log .../prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261204-002829-2876185-helper.log | DC-DC1-run.log (helper identity check) |
| helper fill | filled 3599 slots (6.70 GiB), stopped: budget, device free 697 MiB of 7842 MiB | DC-DC1-run.log (fill lines) |
| config | configs/DC-adapt0-promptcache0.json sha256 8310ebb03c0bd0a1433f47e0471a977064936433290a34a7291e2a0e011f1183 | DC-DC1-run.log (armconfig line); sha recomputed here, match |
| config content | A1 base + exactly two arg pairs: `--adapt-every 0`, `--prompt-cache 0`; the .env block is byte-identical to A1.json | diffed here against castagna-ab-window-2026-12-03/configs/A1.json (arg-pair diff: only those two added, nothing removed; env equal); DC-DC1-run.log "0 env key(s) differ" |
| boot config | configs/DC-DC1.json sha256 8b90bced..., built from the arm config | DC-DC1-run.log; logs/boot-DC-DC1.env:3 |
| request template | sha 1367e0c0...8abd, temperature 0, enable_thinking false, max_tokens 1024 | records/DC-DC1/run1/DIV1-tg120k.json (.request.template_sha256, .settings) |
| prompt | tg120k, ctx 663838, prompt sha256 c773f0e4..., 663838 bytes | DC-DC1-run.log (prompt line) |
| sends | 8 (4 driver calls DIV1..DIV4, two identical bodies each), all under the bypass | DC-DC1-run.log ("sends attempted: 4 of 4 driver calls (8 requests)") |
| engine address | 127.0.0.1:8009; port 8009 in the config | logs/boot-DC-DC1.console; config .port |
| order | sequential in one boot, 00:28:29-01:09:26 | DC-DC1-run.log timestamps; window-progress.tsv:35-45 |
| quiet box | quiet check ":8009 health code 000 (nothing listening)" before the boot; loadavg 1.18 1.75 3.44; mem_available 51480 MiB | DC-DC1-run.log (quiet check line); logs/boot-DC-DC1.env:10-11 |
| prod | stopped before, restored + verified after: health 200, engine 6e2b48f4, real completion ok | JOURNAL-2026-12-03-withinboot-window-setup.md, "THE DOUBLE-COLD MEASUREMENT RAN" entry |
| cache | /home/srcds/strata-window-caches/DC-DC1, cleared before the boot; dump to /home, 102 GB free | DC-DC1-run.log (cache/dump/free-space lines) |
| static placement confirmed | every decode-timing line reads "adapt wait 0.00 ... 0.0 swaps/window"; engine warns "conversation caching is disabled by --prompt-cache 0" | logs/DC-DC1-engine.log:156, 211, 265, 319, 373, 427, 481, 535, 589; :9 |
| MMQ | frozen OFF in the pin (tools/mixed_gpu/golden/rpcw-hip.cmake:164) and set to 0 in both configs; the env var is the runtime switch, so this boot ran the FP16 expert-group path | configs/DC-adapt0-promptcache0.json:105; configs/DC-DC1.json:105; oracle review s7 item 4 |
| unrecorded but non-neutral env | `STRATA_ROUTE_STATS=1` in the boot config but NOT in the arm config; read at src/core/verify.cpp:1148, gated at :2272, printed in the bench-only block src/program/generate.cpp:25193. An extra per-window GPU kernel ran in this boot and in the DIV boots, and not in the six gate legs | configs/DC-DC1.json:124; configs/DC-adapt0-promptcache0.json (absent); oracle review s7 item 5 |
| env-leak warning | DC-DC1-run.log:16-17 lists STRATA_DEV_TREE / STRATA_DFLASH2_DIR / STRATA_HELPER_WT / STRATA_PROD_TREE / STRATA_ROCM_ROOT as present in the shell but not the config. Zero reads found in src, include, metal, sycl - inert for values, but unrecorded state (L4) | logs/DC-DC1-run.log:16-17; grep over src/ include/ metal/ sycl/ |

Confounds: two opencode host restarts interrupted only the parent's monitoring loops. The runner ran
under nohup and survived both; the parent verified it alive after each (JOURNAL, same entry). No
other confound is recorded: the box was quiet, both cards stayed at their fixed clocks (card2 700
MHz, card3 808 MHz manual) and the guest load was idle (boot-DC-DC1.env:8-11).

This boot is the **F2** arm (static placement: `--adapt-every 0`), never B0, as the oracle required
(oracle-review-gate-result-2026-12-03.md s5, requirement D3).

## 2. D1-D4 satisfaction

The four requirements are the oracle's (oracle-review-gate-result-2026-12-03.md s5, table D1-D4).

| # | requirement | what the run shows | source |
|---|---|---|---|
| D1 | name the bypass, so both sends are true cold prefills | `--prompt-cache 0` in the arm config (the oracle's named alternative to `--conversation-cache-slots 0`). Every send's prompt line reads **reused=0 read=119919**: 8 of 8 true cold prefills. The analysis's own note reads "cold sends with request-0 pass-0 counters: 8 of 8; warm sends without: 0 of 0" | configs/DC-adapt0-promptcache0.json (.args); DC-DC1-analysis.txt, prompt-lines table and notes; DC-DC1-engine.log:9 |
| D2 | measure BOTH halves (counters and completion) | counters: all 8 sends print a request-0 pass-0 set (16 keys each). completion: a sha per send, 4 distinct. Both are compared, and the counter grouping and the sha grouping agree on all 28 pairs (s4) | DC-DC1-analysis.txt, requests table + prompt lines + counter comparison + response shas |
| D3 | host it in a static-placement boot (F1/F2, never B0) | `--adapt-every 0`; "0.0 swaps/window" and "adapt wait 0.00" on every decode-timing line | DC-DC1-engine.log:156-589 |
| D4 | capture the helper | helper sha, live-match, log path and the three fill lines are in the identity block. The hlog slice itself is empty because the driver's offset was stale (1310/1310), but the engine's own per-send helper counters are complete: `helper=reqs=... timeouts=0 fallbacks=0` on all eight prompt lines plus the wrap, summing to the helper log's own "40988 windows served" | DC-DC1-run.log (identity block); DC-DC1-engine.log:158, 213, 267, 321, 375, 429, 483, 537, 591; helper log tail; oracle review s5 |

One D1 detail worth keeping: the bypass covers the wrap-up read too. Send 4's second prompt line is
`total=120449 reused=0 read=120449` - a full cold re-read, not a cache hit
(DC-DC1-analysis.txt, prompt lines).

## 3. The per-send table

Every row is record-backed: the sha16, wall and elog window were re-read here from
records/DC-DC1/run{1..4}/DIV*-tg120k.json (.requests[].response_sha256, .wall_s,
.elog_start/.elog_end) and match the analysis file exactly, 8 of 8.

| send | label | kind | wall_s | sha16 | counters | generated |
|---|---|---|---|---|---|---|
| 1 | run1/DIV1/req0 | cold | 261.859 | bf97972348ad748f | 16+0+0w | 496 |
| 2 | run1/DIV1/req1 | cold | 255.286 | bf97972348ad748f | 16+0+0w | 496 |
| 3 | run2/DIV2/req0 | cold | 272.294 | bf97972348ad748f | 16+0+0w | 496 |
| 4 | run2/DIV2/req1 | cold | **525.984** | c814f46b003c3b96 | 16+0+**16w** | 513 (+ wrap 146) |
| 5 | run3/DIV3/req0 | cold | 254.727 | d0d31761b6b08dc8 | 16+0+0w | 482 |
| 6 | run3/DIV3/req1 | cold | 253.511 | bf97972348ad748f | 16+0+0w | 496 |
| 7 | run4/DIV4/req0 | cold | 254.445 | bf97972348ad748f | 16+0+0w | 496 |
| 8 | run4/DIV4/req1 | cold | 267.580 | b6d9c861b687acab | 16+0+0w | 527 |

Source: DC-DC1-analysis.txt (requests table, prompt lines); shas re-verified against the records here.

Send 4 is anomalous and is the one row that is not a plain cold send. Its wall is 525.984 s against
a 253.5-272.3 s band, and its elog window is 65124..99119 - about twice the others. It produced two
prompt lines: the cold 119919-token prefill (513 generated) and a thinking wrap-up re-read of 120449
tokens (146 generated). That wrap is why it carries 16 wrap-request keys (16w) in addition to its
request-0 pass-0 set. Its 525.984 s wall and doubled elog window are consistent with two cold
prefills, so its counter set is one sample of a different object (L7). The wrap counters are
reported, never compared against a cold send's pass 0 (DC-DC1-analysis.txt, requests and prompt
lines; the wrap section is empty because only one send has a wrap).

The first-token logits corroborate the sha grouping exactly. Nine first-logits dumps exist (the
ninth is send 4's wrap). The five sends whose reply is bf97972 all dump sha **db9b5dd77462b7cd**;
send 4 dumps 8d5349263e294e9f, send 5 c09dc0d5ae89b72f, send 8 3ddb30ddcab0628b
(DC-DC1-analysis.txt, first-logits dumps and pairwise table). So the divergence is already present in
the first window's forward pass of the diverging sends.

**The wrap's first window is a different prompt, not a per-prefill replicate.** Its dump is
bf79561818114c02 with argmax 40, against 760 for every cold first window - eight wrap-vs-cold pairs
show ARGMAX DIFFERS. That comparison does **not** measure state movement on identical input: the wrap
first window sits at **position 120448 of a 120449-token prompt**, while a cold first window sits at
**position 119918 of a 119919-token prompt**. The wrap prompt is the cold prompt plus 513 generated
tokens plus 17 wrap-instruction tokens - **530 tokens of different input**. An argmax difference
between the last positions of two different prompts is the expected consequence of that different
input. The eight pairs are therefore not per-prefill replicates and are not counted as evidence of
per-prefill state movement; the verdict rests on the shas and counters above
(DC-DC1-analysis.txt, first-logits dumps and pairwise table; oracle amendment s10.3).

On the DIV control: the earlier version of this section cited the DIV window without naming which
boot, and that was too loose. DIV-A1-AD0 returned
**8/8 identical** first logits (sha 8b2eb9b4) and 1 distinct reply; only DIV-A1-LG showed the
distinct-per-send pattern (8 distinct replies, 10 dumps). The DIV window cited for the 10-distinct
behaviour is LG, and AD0 is its contrasting control
(logs/DIV-A1-LG-analysis.txt:91-101; logs/DIV-A1-AD0-analysis.txt:82-90; oracle review s7 item 1).

## 4. The counter comparisons

28 pairs, each over 16 request-0 pass-0 keys (DC-DC1-analysis.txt, "prefill counter comparison").

| pairs | n | keys differing | first differing |
|---|---|---|---|
| inside {1,2,3,6,7}: s1-s2, s1-s3, s1-s6, s1-s7, s2-s3, s2-s6, s2-s7, s3-s6, s3-s7, s6-s7 | 10 | **0** | identical |
| {1,2,3} vs 4: s1-s4, s2-s4, s3-s4 | 3 | 14 | chunk 2 gpu 0 |
| {1,2,3} vs 5: s1-s5, s2-s5, s3-s5 | 3 | 11 | chunk 3 gpu 1 |
| {1,2,3} vs 8: s1-s8, s2-s8, s3-s8 | 3 | 13 | chunk 2 gpu 0 |
| 4 vs {5,6,7,8}: s4-s5, s4-s6, s4-s7, s4-s8 | 4 | 14 | chunk 2 gpu 0 |
| 5 vs {6,7}: s5-s6, s5-s7 | 2 | 11 | chunk 3 gpu 1 |
| s5-s8, s6-s8, s7-s8 | 3 | 14, 13, 13 | chunk 2 gpu 0 |

**These 28 pairs are not 28 independent tests.** Group A has five copies, so the 10 identical pairs
are C(5,2) comparisons of one reply, and "18 of 28 pairs differ" describes the pair set, not 18
independent trials. What the counters establish is a **group-level** statement: every copy of A
agrees with every other copy, and no copy agrees with a send outside A. The counter grouping and the
sha grouping agree on all 28 pairs without exception.

**Chunk shapes are identical across all eight sends.** There is no `chunk shape` row anywhere inside
the 28-pair block; the only two such rows in the analysis file are in the A1-r2 baseline block
(tokens 5230 vs 5226). So this is a routing-count difference on identical token sets, and the
chunk-composition confound that muddied the A1-r2 baseline is absent here
(DC-DC1-analysis.txt, 28-pair block vs baseline block; oracle review s2 item 2).

The signature is the per-(chunk,gpu) expert group split. Four counts move together and in the same
direction - `groups_gu`, `groups_dn`, `ngx_gu`, `ngx_dn` - so the prefill's expert group split
itself wobbles between prefills of the same tokens. The first-differing keys:

| pair | key | move (s1 -> other) |
|---|---|---|
| s1 vs s4 | chunk 2 gpu 0 | groups_gu/dn 8408 -> 8411; ngx_gu/dn 8408 -> 8411; maxr_gu/dn 4907580 -> 4907520; helper_pairs 220 -> 216 |
| s1 vs s4 | chunk 2 gpu 1 | groups_gu/dn 5799 -> 5694; ngx_gu/dn 5799 -> 5694 |
| s1 vs s5 | chunk 3 gpu 1 | groups_gu/dn 5780 -> 5776; ngx_gu/dn 5780 -> 5776 |
| s1 vs s8 | chunk 2 gpu 0 | groups_gu/dn 8408 -> 8402; ngx_gu/dn 8408 -> 8402; helper_pairs 220 -> 223 |
| s1 vs s8 | chunk 2 gpu 1 | groups_gu/dn 5799 -> 5778; ngx_gu/dn 5799 -> 5778 |

The remaining keys of each pair follow the same pattern at later chunks; the analysis prints five
keys and "... N more" for each (DC-DC1-analysis.txt). maxr appears only in the s4 pairs, and there it
moves in both directions: chunk 2 gpu 0 4907580 -> 4907520 (down 60) and chunk 3 gpu 0 4907609 ->
4907610 (up 1). That is the maxr-class change the leg table already flagged as a chunk-composition
candidate, not just a routing count.

Against the stored baselines (a different tier setting, so read as context only): the window's cold
s1 matches A1-r1 on all 16 routing keys ("identical routing; 2 chunk-shape key(s) not counted") while
its reply differs, and it differs from A1-r2 on 6 keys with two chunk-shape keys noted (tokens 5230
vs 5226) but not counted as routing differences (DC-DC1-analysis.txt, cold vs baselines).

## 5. The verdict

Read against the oracle's outcome table (oracle-review-gate-result-2026-12-03.md s5), quoted
verbatim:

| outcome | meaning |
|---|---|
| two cold prefills differ (counters and/or completion) | the source acts per prefill - a race in the prefill path, and a runtime fix could in principle remove it |
| two cold prefills agree | the source is fixed before any request (load, fill, page cache, helper) - the fix is in the load path, and no serving-side knob can remove it |

**The data selects the first row.** Eight cold prefills of one prompt inside one boot produce 4
distinct completions and a counter grouping that matches the sha grouping group-for-group. The second
row is excluded on **load and fill**: the load and the helper fill (3599 slots, once, before the
first send) are boot-level and identical for all eight sends, so no fixed load-or-fill state can
produce four different replies from one prompt. The engine's per-send helper counters also account
for every helper window with zero timeouts and zero fallbacks (L3), so helper-request variability is
not supported either; helper-internal state between requests remains unmeasured. Page-cache state is
the one candidate not pinned per send (L4) - it too would be a per-prefill variable, so it cannot
move the verdict to the second row; it is a competing account of *which* per-prefill input varies,
not of *whether* the source acts per prefill.

So the source **acts per prefill**. It is a race in the prefill path, and a runtime fix could in
principle remove it. Which component inside prefill is the next question, not this report's claim.

## 6. The intermittency structure

| group | sends | sha16 | generated | counters vs s1 |
|---|---|---|---|---|
| A | 1, 2, 3, 6, 7 | bf97972348ad748f | 496 each | identical (0 keys) |
| B | 4 | c814f46b003c3b96 | 513 + wrap 146 | 14 keys differ |
| C | 5 | d0d31761b6b08dc8 | 482 | 11 keys differ |
| D | 8 | b6d9c861b687acab | 527 | 13 keys differ |

Source: DC-DC1-analysis.txt (response shas, prompt lines, counter pairs).

The race fires sometimes, not always. 5 of 8 sends are byte-identical to each other and 3 of 8
diverge, so the frequency on this sample is **3/8 = 37.5%** (Wilson 95% interval 13.7%-69.4%, n=8).

The identical runs are consecutive at the start (1, 2, 3) and again later (6, 7); send 4 breaks the
first run, send 5 sits alone, and send 8 closes the boot. Consecutiveness is consistent with a
per-prefill race whose outcome is not a smooth function of send index - but with 8 draws the run
structure is a description, not a rate law.

The diverging sends also differ in completion length: 496 tokens on all five identical sends, against
513 + 146 wrap, 482 and 527 on the three that diverge. The first committed-id split lands at spec
round 20 (send 4), round 8 (send 5) and round 29 (send 8) - recurring round numbers, and the same
round numbers the DIV window split at, though at different sends. That decode-level observation is
what survives unchanged.

The margin at those rounds is **not** settled, because the dump alignment is open (L6, s9 item 3):

| send | split round | G4 block g[k] as printed | L6-correct g[k+2] |
|---|---|---|---|
| s4 | 20 | 0.7748 (above) | 0.5579 (above) |
| s5 | 8 | 2.3952 (above) | **0.3538 (below 0.48)** |
| s8 | 29 | 0.6898 (above) | 0.7325 (above) |

At the block's own index all three clear 0.48; at the L6-correct index s5's margin falls to 0.3538,
below the ceiling. Which alignment is physically right is exactly the open item in s9 item 3, so this
report does not claim the split is margin-driven - nor that it is margin-independent. Only the rounds
and the split are asserted (DC-DC1-analysis.txt, spec trace and G4 read; oracle amendment s10.4).

## 7. The consequence

Per-prefill variation inside one boot is now measured. It is **sufficient** to explain the cross-boot
inequality. It is not shown to be the only source, and the report no longer claims it is.

1. **Within a boot this is measured, not inferred.** Eight draws inside one process give 4 outcomes
   (s6). Nothing boots between them.
2. **Per-prefill variation is sufficient, not exclusive.** A boot-level source "not requiring adapt
   events" (oracle-review-gate-result s6, B1/B2) is not *needed* to explain the between-boot sha
   inequality, because per-prefill variation already produces inequality between sends inside one
   boot. It is not *excluded* either: a boot-level source and a per-prefill source can coexist, and
   this run does not measure boot-level variation.
3. **A single cross-boot sha pair carries no information about the mechanism.** With p =
   (5,1,1,1)/8, two independent draws land equal with probability sum(p^2) = 28/64 = **0.4375**, so
   cross-boot equality is expected in ~44% of pairs - unremarkable. It is also observed: B0's cold
   reply 0ea5d1a6 came back in 3 of 4 boots of the 12-04 re-run (B0-L1/L3/L4; B0-L2 gave ee4cebc0),
   and in the 12-03 n=2 legs F1-L1 and F2-L2 both returned 2c7ecaac (the F1-L1 figure is from commit
   7fcf722a4a - its working-tree record now holds 12-04 data, s9). Equality and inequality are both
   expected, so neither supports nor refutes a per-boot source. The two-boot pair
   (2c7ecaac vs this boot's bf97972) is not usable evidence either: it differs by an arm argument
   (`--prompt-cache 0`) as well as by a draw.
4. **The gate legs are one cold draw each.** Each F1/F2 leg's second send is a 5-token warm cache
   read (F1-L1: "0 reused + 119919 read", then "119914 reused + 5 read"), so a two-send leg
   contributes one cold prefill, not two. A leg whose two sends agree is one draw, not evidence of
   determinism; with equality at ~44% per pair, agreement is the common case.

What this report does **not** localize: which component inside prefill races. The measured signature
is the per-(chunk,gpu) group-split count, and chunk shapes are identical across all eight sends
(s4). The router kernel is deterministic given its input (oracle-redesign-window-knob-2026-12-03.md
s2.2: exact fmax tree, one serial ascending double sum on lane 0, total-order argmax with
lowest-index ties, no atomics and no order-dependent reduction). A deterministic function of an
identical input cannot return a differing group count, so the differing `groups_*`/`ngx_*` counts
imply the routed ids differed, and **the next question is upstream of the router's input** - the
activation, or its quantisation, that feeds the router - not the group-split step. That is a
hypothesis from identical chunk shapes plus router determinism, not a measurement, and it is what s9
asks for next.

## 8. Limits

| # | limit | consequence |
|---|---|---|
| L1 | one boot, one arm | the race is demonstrated inside one boot on the F2 static-placement arm. Its behaviour under B0's adaptive tier is not measured here |
| L2 | n=8 cold sends | 3/8 has a 95% interval of 13.7%-69.4%. Treat it as an existence proof with a rough frequency, not a rate |
| L3 | the helper's per-request activity is accounted for at the engine, not in the helper log | the hlog slice is empty because the driver's offset was stale (hlog_start == hlog_end == 1310 in all 8 records), not because the helper was idle. The engine's per-send counters are complete: 4996x5 + 4105 + 4856 + 5600 + wrap 1447 = **40988**, equal to the helper log's own "40988 windows served", with **timeouts=0 fallbacks=0** on all nine lines, and they track the sha grouping exactly (all five identical sends carry 4996 / 31290 / 320409600). A helper-request race is therefore not supported; helper-internal state *between* requests remains unmeasured |
| L4 | unrecorded state is not fully pinned | page-cache state is uncontrolled - the cold prefills read the same files eight times, so warmth changes between send 1 and send 8. `STRATA_ROUTE_STATS=1` ran an extra per-window GPU kernel in this boot and in the DIV boots, and not in the gate legs. Five env-leak vars (STRATA_DEV_TREE, STRATA_DFLASH2_DIR, STRATA_HELPER_WT, STRATA_PROD_TREE, STRATA_ROCM_ROOT) reached the engine with zero reads found in src, include, metal, sycl |
| L5 | walls are not the comparable metric | prefill walls range 253.5-272.3 s except send 4's 525.984 s. The shas are the metric; no tps claim is made here |
| L6 | this analysis file's G3/G4 blocks use the unshifted record mapping | the dump carries two read-tail records per request, so generation round k = record (segment+2+k); the G3 block and the G4 record indices are therefore off by two and are not used for record-level localization. The offset **is** verdict-relevant for the near-tie check: at the block's index s4/s5/s8 print 0.7748 / 2.3952 / 0.6898 (all above 0.48), and at the L6-correct index they are 0.5579 / **0.3538** / 0.7325 - s5 below the ceiling. Which alignment is physically right is open (s9 item 3), so s6 asserts neither margin-driven nor margin-independent. The reply shas, counters, spec-trace rounds and first-logits dump shas are unaffected (oracle-review-window-result-2026-12-03.md s2; oracle amendment s10.4) |
| L7 | send 4 is a mixed send | it carries a wrap-up re-read, so it is one sample of "cold prefill + a second cold prefill in the same request service". Its 16w counters are reported separately and never compared against a pass-0 set |
| L8 | the 5.0G logits dump (5322027024 bytes) is kept as primary evidence | the dump is on /home, not in git; the report's first-logits claims rest on its per-record shas as printed in the analysis file |

## 9. Next

| # | item | owner / note |
|---|---|---|
| 1 | the n=4 gate window | the operator's choice. Four legs per arm **improves the sample size** over two, but it is **not decisive** for the +2% bar. With per-leg SD s on tps, a 4-leg arm mean has 95% half-width 1.96\*s/2 = **0.98\*s**, and resolving a 2% difference needs n >= 9604\*s^2 legs per arm. The per-leg spread measured on byte-identical work on this box was 6.8-13.7%, i.e. s ~ 3-7%, so n=4 gives a half-width of roughly **3-7%** and **9-47 legs per arm** would be needed for the 2% bar (a two-arm difference may need more). n=4 doubles n and leaves the bar an order of magnitude away. A single cross-boot sha pair is not a pass/fail test (s7 item 3); the within-arm repeat shas are the race-frequency measurement across arms. Nothing here is a fresh speed claim or a gate approval. The agent promotes nothing |
| 2 | the fix-path proposal | goes to the operator after this report is signed off. The measured signature plus router determinism puts the next question **upstream of the router's input** (s7), not at the group-split step |
| 3 | the G3/G4 alignment repair in analyze_withinboot.py | fixer lane, CPU only: add the +2 record offset and make the G3 check a hard gate (already required by oracle-review-window-result s7) |

**Records status (temporary working-tree collision, not a loss).** The live n=4 gate runner writes
the same L1/L2 record paths the 12-03 n=2 legs used. In the working tree that is exactly 16 modified
tracked files in four directories - B0-L1, B0-L2, F1-L1, F1-L2 - with no deletions; B0-L3 and B0-L4
are new directories from the n=4 run that do not exist in HEAD, and F2-L1/F2-L2 still hold the
12-03 records (d02d3f77 / 2c7ecaac). The 12-03 originals are intact and recoverable from frozen
commit 7fcf722a4a: B0-L2's cold sha there is 317b5816, where the 12-04 re-run gives ee4cebc0, and
F1-L1 there is 2c7ecaac, where the working tree now holds a949bae8. The parent will archive the n=4 records separately and
restore the tracked n=2 originals from that commit once the runner exits. Some uncommitted boot
sidecars of the 12-04 run were lost in the same collision; no committed record was. The 3-of-4 B0
figure above rests on the 12-04 working-tree records and is temporary until that restore
(records/gate/; git status over records/gate; git show 7fcf722a4a:.../records/gate/B0-L2/B0-L2-tg120k.json;
gate-progress.tsv).

Every number above is from the files named beside it: logs/DC-DC1-analysis.txt (per-send table,
prompt lines, counter pairs, first-logits, spec trace), logs/DC-DC1-run.log (identity, config sha,
sends attempted), logs/DC-DC1-engine.log (placement, adapt and helper-counter lines),
configs/DC-adapt0-promptcache0.json and records/DC-DC1/run1..run4 (shas re-verified here),
window-progress.tsv (steps, dump size), records/gate/ and commit 7fcf722a4a (gate records), and the
oracle documents named in place.

STATUS: pending final oracle sign-off.
