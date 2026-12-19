# IDS-DUMP WINDOW PACKAGE - the STRATA_DBG_FEAT routing-window design (2026-12-04)

Package for the operator's authorization memo. Written from the design doc
(candidate-fix-design-2026-12-04.md, oracle-APPROVED) and the pinned source/engine (helper-ipc-diet @ 321023f602,
pin run/castagna-ab-pin-20261203-fix1). Nothing here is authorized: the agent promotes nothing and boots nothing.
The operator decides the prod-down windows.

## ORACLE-REVIEW CORRECTIONS (mid-flight)

Applied to this package as it was drafted; all three are in force below and in the design doc.

1. **The rebuild cannot boot through the harness as it stands.** The runner hardcodes the pin path and sha and
   dies on any other engine (run_withinboot_repeat.sh:70-72 the PIN/EXE/WANT_SHA constants, :205-210 the pin check,
   post-boot re-identity and diag_boot.sh:92-94 the same assertion - design doc "S2 also changes the engine
   identity"). Under the rebuild option the new binary gets a **new pin sha**, the harness's PIN and WANT_SHA must
   be re-pointed (a harness edit, costed in section 4), and **the ids window then runs a different engine from
   DC-DC1: its counters and shas are comparable within that boot only, never against DC-DC1's records.** The
   window's question (does send A differ from send B inside one boot) does not need DC cross-comparison.
2. **The order is explicit: BUILD first, then a 1-SEND REHEARSAL on the rebuilt binary (parseability + the pos
   chain), then the 8-send window.** A rehearsal before the rebuild only re-demonstrates the interleaving blocker;
   it is at most one cheap negative control, not a gate (design doc, recommendation paragraph).
3. **The suffix fix is bigger than naming.** The dump handle is one function-static std::FILE* opened once
   (prefill.cpp:5025 at the pin) and shared by both stage threads of the layer split (the DC arm runs
   layer_split 30: configs/DC-DC1.json:138, DC-adapt0-promptcache0.json:134); each record is three unsynchronized
   fwrites (:5062-5064), so a two-stage dump INTERLEAVES and is not parseable. A naive "add .{stage}" suffix still
   yields one file because the static is initialized once by whichever stage thread wins. The real fix is a small
   **env-gated code change: per-stage file storage + a flush**, inside the block already gated by STRATA_DBG_FEAT
   (:5022), mirroring the repo's earlier per-stage fix for STRATA_PREFILL_DUMP_R (:7305-7311). Section 4 costs it
   that way.

The round-1 corrections (8 sends not 4; keys in the config not the shell; send-count rationale 3/8) are already in
the approved design doc and are reflected in sections 2-4.

## 1. GOAL

One boot, eight identical cold sends of the frozen prompt, with the routed **ids and weights dumped per MoE layer
per chunk** (STRATA_DBG_FEAT, ids+weights only, STRATA_DBG_FEAT_LAYERS=-1 so no router-input rows), answering one
question inside one boot: **does the routing itself differ between identical sends, and if so where** - which chunk,
which layer, ids or only weights. That locates the per-prefill race between the three candidates (chunk-1
aliasing / the expert GEMM values / the router's own logits), which the reply-sha measurements cannot separate.

## 2. WORK THAT MUST LAND BEFORE ANY BOOT (all of it off prod; none of it is a prod-down minute)

| # | work | shape | gate it must pass |
|---|---|---|---|
| W1 | **engine change (S2)**: per-stage dump file storage + a flush, inside the block gated by `STRATA_DBG_FEAT` (`prefill.cpp:5022`); replaces the function-static `std::FILE*` (`:5025`) that both stage threads share (`:5062-5064` three unsynchronized fwrites). Mirrors the repo's own fix for `STRATA_PREFILL_DUMP_R` (`:7305-7311`, one file per stage, `{dump}.{stage_lb_}`) | a small env-gated code change on `helper-ipc-diet`; **default path byte-identical by construction** (the touched block is opt-in research code the default boot never enters) | a strings/diff proof that with `STRATA_DBG_FEAT` unset nothing changed on the default path |
| W2 | **rebuild + re-pin**: gfx906 ninja build of the pin tree (the `build-906` recipe, the ROCm 6.1.0 userspace link rule); the new engine gets a **NEW PIN SHA** and lands as a new pin dir next to `run/castagna-ab-pin-20261203-fix1` (pair rule: the pin must also ship `rpcw-cuda/strata-expert-helper`) | build artifact only; the helper binary is reused, the engine is not | pin sha printed and recorded next to the helper sha |
| W3 | **harness re-point**: `run_withinboot_repeat.sh` hardcodes `PIN`/`EXE`/`WANT_SHA` (`:70-72`), dies on any other engine (`:205-210`), re-checks the live process after boot (design doc cites `:424-425`), and `diag_boot.sh:88-95` asserts the same sha. Either edit the constants or add `--pin DIR --want-sha SHA` overrides | a harness edit, reviewed like any harness change | a dry-run that prints the new pin and sha and the sha guard still firing on a wrong value |
| W4 | **a sends flag** (for the rehearsal only): the send loop is hardcoded `for i in 1 2 3 4` (`run_withinboot_repeat.sh:458`, one call = two identical bodies, `ab9_driver.py:352,`:364`). **The 8-send window needs no change** - four calls is the default; the flag exists so the rehearsal can send 1-2 | small runner change; default path unchanged | `--dry-run` prints the shortened call list |
| W5 | **drop the logits dump**: the runner always injects `STRATA_LOGITS_DUMP` (~0.5-0.8 GB per send, ~5 GB per window, `run_withinboot_repeat.sh:112,`:173,`:312,`:216`) plus `STRATA_SPEC_TRACE`, `STRATA_DUMP_FIRST_LOGITS` and `STRATA_ROUTE_STATS=1`. The ids window does not read any of them; they are removed from the injection block for this key | runner edit, opt-out flag | dry-run boot config shows none of the four keys |
| W6 | **ids parser + comparison** (new script): read the per-stage binary dump, segment, sha per (layer, chunk), compare across the 8 sends | new file under `divergence-withinboot-20261203/` | runs on the rehearsal's files and prints the pos-chain proof |

**Fixture-gap caveat, and its closure (2026-12-04).** The W6 case suite is synthetic: `make_synthetic_fixtures.py`
defaults to `K = 16` and generates the ids+weights it then parses, so a case written at the K it is parsed at
self-agrees **by construction** - a K mismatch cannot show up in it. That is why all seven original cases passed
while the real dump's K was misassumed: the suite validated the parser against its own writer, not the engine.

**The closure is `case_kmismatch`:** one case written at K=10 and parsed with `--topk 16`, which MUST fail loud
(rc=2 TORN) - the only closed-loop breaker in the suite. The generator now takes K as a parameter (`k=`,
defaulting to 16 so every committed fixture regenerates byte-identical). The suite's documented invocations all
pass `--topk 16` explicitly, since the fixtures are written at 16:

| case | invocation | expected |
|---|---|---|
| case_match | `feat.bin --sends 2 --chunks 2 --topk 16` | rc=0 |
| case_diverge | `feat.bin --sends 4 --chunks 2 --records records/ --topk 16` | rc=0 |
| case_torn | `feat.bin --sends 2 --chunks 2 --topk 16` | rc=2 TORN |
| case_trunc_tail | `feat.bin --sends 2 --chunks 2 --topk 16` | rc=0 |
| case_monotonic | `feat.bin --sends 2 --chunks 4 --topk 16` | rc=0 |
| case_router | `feat.bin --sends 2 --chunks 2 --router-input-elems 8 --topk 16` | rc=0 |
| case_router (no flag) | `feat.bin --sends 2 --chunks 2 --topk 16` | rc=4 USAGE |
| case_hole | `feat.bin --sends 2 --chunks 2 --topk 16` | rc=3 |
| case_kmismatch | `feat.bin --sends 2 --chunks 2 --topk 16` | rc=2 TORN (written at K=10) |

## 3. THE BOOT (exact shape; the operator runs it, the agent never does)

| item | value | source |
|---|---|---|
| runner | `bash run_withinboot_repeat.sh --key RACEIDS1 --arm-config configs/RACEIDS1.json` (plus `--pin/--want-sha` per W3) | the established within-boot runner, unchanged pattern |
| arm config | `DC-adapt0-promptcache0.json` plus **exactly two env keys in the config, not the shell**: `STRATA_DBG_FEAT=/home/srcds/strata-window-dumps/RACEIDS1-feat.bin`, `STRATA_DBG_FEAT_LAYERS="-1"` | design doc boot shape; both key strings verified present in the pinned binary (measured here: `strings` count 1 and 1) |
| why the config not the shell | the boot config is derived from the arm config, any shell `STRATA_*` var absent from the config reaches the engine **unrecorded** (`run_withinboot_repeat.sh:278-291`), and the window's identity proof is the config digest | design doc, same rule |
| what stays byte-same as DC | `--prompt-cache 0`, `--adapt-every 0`, `layer_split 30`, `gpu [0,1]` (`DC-adapt0-promptcache0.json:134`), the frozen tuple: template `1367e0c0`..., prompt `c773f0e4`... (tg120k, ctx 663838), greedy temp 0, port 8009 | DC arm config; the within-boot header |
| what is removed vs DC | `STRATA_LOGITS_DUMP`, `STRATA_SPEC_TRACE`, `STRATA_DUMP_FIRST_LOGITS`, `STRATA_ROUTE_STATS=1` (runner-injected, `run_withinboot_repeat.sh:312`); the ids window reads none of them (W5) | design doc harness table |
| quiet check | the runner refuses unless :8009 answers health code 000; the parent stops prod BEFORE invoking it; this window boots and stops nothing outside `diag_boot.sh`/`diag_stop.sh` | runner header, serving-lane rules |
| engine identity | after boot: pid + live exe sha re-read from `/proc` and compared to the new pin sha; a mismatch stops the window | `run_withinboot_repeat.sh:205-210` and the post-boot re-check |
| the dump | ids + weights only (`LAYERS=-1`), ~640 KiB per layer per chunk, ~246 MB per send, ~2 GB per 8-send window, on /home (56 GB free measured today, `df -h /home`) | design doc size control; measured here |

## 4. THE LEGS (exact driver shape, from the runner's own loop)

One boot. Four driver calls (`:458` `for i in 1 2 3 4`), each = two identical bodies = 8 sends total:

```
PY .venv/bin/python  bench/ab-v0210/rpcprof/ab9_driver.py
  --arm DIV1..DIV4  --leg tg120k  --kind tg  --ctx 663838  --max-tokens 1024
  --prompt-file  bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/tg120k.ctx663838.bin
  --prompt-sha256 c773f0e412ebdc8b3815b59cf9a4f8601c6c2c6757d717d2c1f2c1a101919b36
  --out records/RACEIDS1/runN  --texts-dir <same>
  --elog <elog>  --hlog <helper log from the supervisor state>  --engine-pid <pid>
  --request-template bench/ab-v0210/rpcprof/out/port-ab-20261123/request-template.json
  --request-template-sha256 <digest, asserted at :1367e0c0...>
```

**Memory sampling per leg is automatic and needs no flag**: the driver's sampler records
`max_rss_mib` (VmHWM, reset at leg start), `min_avail_mib`, `max_swap_used_mib` and per-card VRAM into every
record's `.mem` block (`ab9_driver.py:248-289,`:407-411`) - the operator's "no speed without its memory cost"
rule is already enforced by the driver. Reply shas come from the same records.

## 5. COMPARISON PROCEDURE (new script W6; the analysis that decides the window)

The dump is binary, self-describing records: 4 x int32 header {layer, pos, T, has_router_input}, then T*K u16 ids,
then T*K u16 weights (`prefill.cpp:5061-5064`); with `LAYERS=-1` there is no router-input payload.

**K is the engine's routing topk, i.e. the served model's `n_expert_used` (`src/program/generate.cpp:5585`
`int64_t K = g.n_expert_used`), which is 10 for this model.** 16 was an unvalidated assumption, and a K=16
stride (16 + 16384x64 = 1,048,592 bytes) reads record 2 of a clean dump as a corrupt header - a false TORN,
which is exactly what the 2026-12-04 rehearsal's first parse gate hit. The true stride is 16 + 16384x40 =
655,376 bytes. The parser's `--topk` default is now **10** (erratum amended 2026-12-04, oracle ruling: the
default must be right for the production path; it was 16), and every parse invocation still passes `--topk 10`
explicitly so a future default change cannot silently break the gate. The procedure:

1. **per-stage files first** (`<feat_path>.{stage_lb_}` under W1's fix — the split_at values, so `.0` and `.30` on this window's shape; W2's build verified, erratum 2026-12-04: an earlier draft said `.0`/`.1`). Parse each stage's file alone. A record that
   fails to chain `pos -> pos + T` within its layer, or a file whose last record is short, is a **torn file**: the
   rehearsal fails and nothing else is measured (this is the check that catches a naive suffix-only patch).
2. **send segmentation per layer** (erratum 2026-12-04, engine-verified): the engine's `posl[64]` is a running
   function-static (`prefill.cpp:5060`; `posl[l&63] += T` at `:5078-5079`; reset by nothing — `Prefill::reset()`
   rebuilds `Impl` but `posl` lives outside it), so `pos` within a layer is MONOTONIC across all sends: a send
   boundary is NOT a pos regression (the original draft's rule was wrong). Segment per layer by consecutive
   groups of the `chunks` records in FILE ORDER (stride); `pos -> pos + T` stays solely the torn/gap check of
   step 1. Assert exactly
   48 layers x 8 chunks x 8 sends records per stage (layers are split 0-29 / 30-47 across stages,
   `DC-DC1-engine.log:72`); a count mismatch is reported, never silently skipped.
3. **sha per (layer, chunk) per send** over the ids bytes, and separately over the weights bytes (two digests, so
   "ids differ" and "only weights differ" separate cleanly).
4. **first divergence**: for every pair of sends, walk (chunk 1 layer by layer, then chunk 2 ...) and report the
   first (send-pair, chunk, layer, ids-or-weights) difference, plus which sends' reply shas (from the driver
   records) fall in which group. This reproduces DC's grouping picture at layer resolution.
5. **free second detector**: the reply shas and the prefill counters stay as in DC - the ids result is read beside
   them, never instead of them.

## 6. ORDER, COST, AND WHAT IS PROD-DOWN TIME

| order | step | prod-down? | cost basis |
|---|---|---|---|
| 1 | W1 engine change + its proof | no | CPU work |
| 2 | W2 build + re-pin | no | build time; nothing on :8009 |
| 3 | W3/W4/W5 harness edits | no | CPU work |
| 4 | **1-SEND REHEARSAL on the rebuilt binary**: one boot, ONE driver call (two identical bodies, which is the minimum the driver can send), parse both stage files, prove the pos chain and the record count | **yes, ~12 min** (boot 1m51s + the first two-send leg 8m37s + stop 26 s, all measured in DC; the parse check itself is CPU-only) | `window-progress.tsv:35,`:38,`:40,`:46` (armconfig 00:28:29 -> boot 00:30:20 -> first call done 00:38:57 -> stop 01:10:12); cold-send walls 253.5-272.3 s (`double-cold-result-2026-12-04.md` s3) |
| 5 | **THE 8-SEND WINDOW**: four driver calls, 8 sends, dump + comparison | **yes, ~42 min** measured shape | DC-DC1 end-to-end 41.7 min (`window-progress.tsv:35,`:46`: 00:28:29 armconfig -> 01:10:12 stop), boot 1m51s, 4 calls 00:38:57/00:52:15/01:00:44/01:09:26, stop 26 s |
| 6 | restore + verify prod, report | - | the standing rule |

**Why 8 sends, not 4**: the event is 3/8 (4 distinct replies from 8 sends in DC-DC1); 4 sends agree by chance
15.3%, 8 sends 2.3% (design doc, `double-cold-result` s7.3). 8 is also the DC sample size, so the grouping
statistics come out the same shape as the measurement this window explains.

**A rehearsal BEFORE the rebuild is not in this sequence**: on the current two-stage binary it can only re-demonstrate
the interleaving blocker (a cheap negative control at most), it cannot gate the fix (design doc; oracle round-2).

## 7. THE DECISION TREE (the reading of one window)

| observable (first divergence, chunk 1 before chunk 2) | what it means | what it licenses next |
|---|---|---|
| chunk-1 **ids** differ, at the **first routed layer** | the very first router in the model already routed two identical sends apart | **candidate 3 (chunk-1 aliasing) confirms at the entry layer**; the next probe is one layer upstream of L (the embedding / the first block's attention) |
| chunk-1 **ids** differ at a later layer L, not the first routed | L's router read L-1's expert output through attention, so a difference at L is **inherited, not originated** | this **localizes the ENTRY LAYER to L** - it does NOT confirm candidate 3; candidate 1 (the expert GEMM one layer earlier, at L-1) stays live, and the next probe is the (layer L-1, chunk 1) record pair |
| chunk-1 ids identical, **weights** differ | the routing decision agrees, its logits do not | a **fourth candidate**: the router's own gate GEMM (`bf16_proj`, `prefill.cpp:5015`); the next window is a router-projection parity probe |
| chunk-1 clean; first difference at **chunk 2**, layer L | chunk 1's routing was stable, the values it wrote were not | **candidate 1 strengthens** (the FP16-out expert GEMM); the arm `STRATA_HIP_PROMPT_F16=0` (design doc (b)) becomes the confirmatory window, and the fix design's atomics pin is the candidate fix |
| all 8 sends identical in ids and weights, all 48 layers x 8 chunks | **weaker than it looks**: the dump itself inserts a `cudaStreamSynchronize` per layer per chunk (`prefill.cpp:5054`) - a perturbation inside the very timing-sensitive path under test (design doc R7) | not a negative. Repeat with the sync cost named in the record; if it repeats clean, the honest claim is "not under the dump", and the next step is a dump-free parity window (F16=0) instead |

## 8. WHAT THIS WINDOW CANNOT DECIDE (stated up front, with its sources)

| limit | why | source |
|---|---|---|
| candidate 2 (the helper) is **untouched** | the ids dump lives in the main engine; the helper runs as a separate process on the 3080. This window can neither confirm nor exclude it - only the helper=0 arm can | design doc s2(c) |
| sub-bf16 differences are invisible | the dump stores weights as bf16 truncation | `prefill.cpp:5060`; design doc R6 |
| a clean result under the dump is weaker than a clean result without it | the per-layer sync is itself a perturbation | design doc R7 |
| **no cross-window numeric comparison to DC-DC1** | under option (b) the window runs a **different engine** (new pin sha): its counters, walls and shas are comparable **within that boot only**, never against DC-DC1's records | design doc, "S2 also changes the engine identity"; the sha guards at `run_withinboot_repeat.sh:205-210`, `diag_boot.sh:88-95` make the two engines provably distinct |
| the atomics pin is not validated here | this window localizes; the pin's own validation window is a later, separately authorized one | design doc s3.1 |
| walls and memory under the dump are new numbers | the DC walls quoted in section 6 are from the DC engine; the rebuilt engine's walls are measured only by this window | DC-DC1 record |

The operator's rules this package honors: **prod-down windows are authorized by the operator alone** (design doc R3);
the agent schedules none and **promotes nothing**; the regime is unchanged (the frozen tuple, the standing 8009 rule,
stop/launch only through `diag_boot`/`diag_stop` in separate invocations); every pin identity is sha-asserted at
pre-flight, after boot, and in `diag_boot`; and the default path stays byte-identical because W1 edits only
opt-in research code.

## 9. SOURCES

| claim | where |
|---|---|
| the blocker, options (a)/(b)/(c), the order build -> rehearsal -> window, the engine-identity consequence, 8 sends, keys in the config, the harness work table | `candidate-fix-design-2026-12-04.md` sections 2(a) (blocker table, recommendation, "The hook, line by line", "Harness work this window needs") and 5 |
| the hook's code shape: static FILE*, three fwrites, record format, sync, the per-stage precedent | `prefill.cpp:5022, 5025, 5052-5054, 5060-5069` (record u16 ids + u16 weights), `:7305-7311` (`STRATA_PREFILL_DUMP_R` per-stage fix) at the pin |
| the two-stage boot that breaks it | `configs/DC-adapt0-promptcache0.json:134` (`layer_split: 30`), `configs/DC-DC1.json:138`, `logs/DC-DC1-engine.log:72` (layers 0-29 / 30-47) |
| harness identity gates | `run_withinboot_repeat.sh:70-72` (PIN/EXE/WANT_SHA), `:205-210` (refuses a foreign engine), `:278-291` (env-leak warning), `:458` (`for i in 1 2 3 4`), `diag_boot.sh:88-95` |
| the driver call and the memory fields | `ab9_driver.py:352,`:364` (two identical bodies per call), `:248-289,`:407-411` (VmHWM / meminfo / per-card VRAM into `.mem`) |
| the 41.7-minute measured shape and the walls inside it | `window-progress.tsv:35,`:38,`:40-43,`:46` (armconfig 00:28:29, boot 00:30:20, calls 00:38:57/00:52:15/01:00:44/01:09:26, stop 01:10:12); `double-cold-result-2026-12-04.md` s3 (cold-send walls 253.5-272.3 s, one 526 s anomaly) |
| the 3/8 event and the 15.3% / 2.3% agreement rates | `candidate-fix-design-2026-12-04.md` (s2 cost baseline; `double-cold-result` s7.3) |
| measured for this package on 2026-12-04 | `strings` of the pinned engine: `STRATA_DBG_FEAT` x1, `STRATA_DBG_FEAT_LAYERS` x1 (both key strings real in the binary); pin engine sha `28c31860...79db4`, helper sha `2204741d...68d1`; `/home` 56 GB free |
