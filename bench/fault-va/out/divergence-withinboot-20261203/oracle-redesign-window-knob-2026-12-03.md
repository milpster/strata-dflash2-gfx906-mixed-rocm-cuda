# Oracle redesign - the next GPU window after the FIT17 knobs were found dead

Supersedes s4.2/s4.3 of oracle-review-window-verdict-2026-12-03.md (commit 01b8841161). Written
against knob-existence-finding-2026-12-03.md (116e096c45) and logs/DIV-A1-analysis-passfix.txt
(4b691acc). Read-only source work at the pin's build commit 321023f602: no GPU, no build, no boot,
no process touched, nothing on :8009. I re-verified the finding independently (see s1) and read the
read sites of every live selection knob on the pin.

**Ruling in one line:** the FIT17 arm is dead *and* was mis-aimed - the six live STRATA_TOPK* keys
select the QSA indexer's KV blocks, not the MoE router's experts - so the next window is **not a
knobs-only bisect**. It is an instrumented repeat that uses two dumps the pin already carries
(per-window full-vocab logits, per-window-width routing fingerprint) to localize the first
difference in *record and row*, followed by one causal arm (adaptive placement off). The new build
is **rejected for now**, with the conditions for revisiting it named in s5.

## 1. The finding is confirmed, and it is bigger than "dead keys"

Verified on this box, not taken from the finding:

| check | result |
|---|---|
| `sha256sum run/castagna-ab-pin-20261203-fix1/rpcw-hip/strata` | 28c31860...79db4 - the recorded pin |
| `strings | grep STRATA_GFX906` | only ATTN_QUERY_SWIZZLE, ATTN_QUERY_SWIZZLE_TRACE, ATTN_REDUCE12, ATTN_REDUCE12_TRACE. **No TOPK_FIT17, no TOPK_REG, no GFX906_TOPK form at all** |
| `strings | grep TOPK` | exactly the six the finding lists |
| `git merge-base --is-ancestor 53f5d5dfd7 321023f602` | NOT-ANCESTOR (321023f602 is on helper-ipc-diet only) |
| `git show 53f5d5dfd7 --stat` | +70 lines in **src/kernels/cuda/qsa_select.cu**, `static_assert(PER == 17, "FIT17 requires 17 keys per thread")`, read at qsa_select.cu:483-484 |

So the FIT17/TOPK_REG pair was not only dead, it was **misfiled**: even on the branch that carries
it, FIT17 is a QSA indexer block-top-k variant specialised for gfx906 wave64, not a MoE router
top-k. My earlier sub-candidate (arms review s8, repeated in my s3.2 and s4.3) called it "a
gfx906-specific top-k kernel selection ... the router's top-k". That was wrong twice. The
correction is in s6.

**One correction to the finding itself.** Its inventory is complete for keys *named* TOPK, but the
MoE router's selection path has two more switches on the pin that the strings sweep missed because
they carry no TOPK token: `STRATA_HIP_ROUTER_FAST` and `STRATA_ROUTER_BLOCK` (router_top10.cu:429,
:462). A bisect that ignores them bisects the attention indexer and never touches the router. See
s2.2.

## 2. Knob inventory on this pin, ranked by what it can actually move

### 2.1 The six STRATA_TOPK* keys - all QSA indexer block selection, none of them the router

Read sites and defaults at 321023f602; "path" is the code path the key selects.

| # | key | read site | default when unset | path selected | which selection |
|---|---|---|---|---|---|
| T1 | `STRATA_TOPK_OLD` | qsa_select.cu:2909, :3121 - `getenv(...) != nullptr`, so **any** value including "0" turns it on | off | `qsa_block_topk_ref`: the original 256-thread radix kernel, one shared histogram, keys re-read every pass | QSA indexer KV-block top-k |
| T2 | `STRATA_TOPK_STREAM` | qsa_select.cu:2977 - `v==nullptr || v[0]!='0'` | **on** | off: `block_topk_reg_kernel<33|66>`; on: `block_topk_wide_kernel` for the counted prompt call past 22,528 blocks | QSA indexer, prompt path only |
| T3 | `STRATA_TOPK_REG_MIN_BLOCKS` | qsa_select.cu:2953 | **7168** (4096 is the gfx1151 arch-table entry, arch_defaults.cpp:76 - not gfx906) | `too_small = counted && reach < k` -> ref radix | QSA indexer, prompt path only |
| T4 | `STRATA_DFLASH2_SERIAL_TOPK` | dflash_inco.cu:200 | off | DFlash2 draft incoherence serial top-k | draft selection, not router |
| T5 | `STRATA_DFLASH2_TILED_TOPK` | dflash_inco.cu:204 | off | the tiled variant | draft selection, not router |
| T6 | `STRATA_LOGPOS_TOPK` | verify.cpp:3862 | 0 | **not a selection at all**: prints the top-K ids and log-probs in the teacher-forced read dump (gated by STRATA_LOGPOS) | output only, no numerics |

**Computed dispatch for A1's own geometry** (--max-context 262144, kv-resident 262144, idx_block 4,
so max_blocks 65538; TK_T 1024, TK_PER 33, TK_PER_MAX 66 on HIP, qsa_select.cu:700-708):

| call | counted? | reach | branch taken today | key that would change it |
|---|---|---|---|---|
| cold prompt, 119919 tokens, chunked | yes, active 29980 | 29980 | `counted && reach > 22528` -> **wide kernel** | T2=0 -> reg<66>; T3>29980 -> ref; T1 -> ref |
| warm 5-token read / decode window | no (active_blocks omitted) | 65538 | `reach > TK_T*TK_PER` -> **reg<66>** | T1 -> ref (T2/T3 are inert, they need `counted`) |

Two useful consequences: the two paths on this pin run *different* select kernels, so a knob that
moves one and not the other is attributable; and T2/T3 cannot touch the warm path at all.

### 2.2 The two router switches the finding's inventory missed

| # | key | read site | default on gfx906 | path selected |
|---|---|---|---|---|
| R1 | `STRATA_HIP_ROUTER_FAST` | router_top10.cu:429 - `old = getenv(...) == nullptr` | **unset -> old -> `router_top10_wave_kernel`**, one wavefront per token | =1 -> `router_top10_fast_kernel` (the S6 wave32-shaped kernel, comment: "only runs here on request until it is measured on this card") |
| R2 | `STRATA_ROUTER_BLOCK` | router_top10.cu:462 | unset -> wave kernel when `n_expert <= 64*RW_PER` = 512 | set -> `router_top10_kernel` (block kernel, threads = min(n_expert,512)) |

**The default router kernel is deterministic by construction.** router_top10.cu:189-280: the max is
an fmax tree (exact, order-free), the exponentials are one expression each, **the sum is a single
serial ascending double scan on lane 0**, and the argmax is a butterfly over a *total order* with
lowest-index ties. There is no atomic and no order-dependent reduction. The same holds for the
block kernel (comment: same ids, the sum deliberately left serial "and therefore the last bits
identical"). So **no router-dispatch knob can manufacture a changed expert set from identical
input**: a changed `groups/ngx` count implies the input logits row differed. R1/R2 are equivalence
tests, not mechanism tests - and R1 additionally changes ids if it is buggy, which would confound
the reply. Source reading of the whole kernel, not disassembly.

### 2.3 The only reachable knobs that change the *arithmetic* of MoE experts

The DIV-A1 engine log says the warm/decode path does not evaluate every expert the same way:

```
strata decode timing: ... per layer-window: CPU experts 0.87 (1.04 entries), VRAM hits 33.83, PCIe 0.00; 10.6 swaps/window
strata serve: decode expert cache hit rate: 97.0% ... 33745 more read by the GPU over PCIe or from another GPU
```

Three tiers serve the same (token,layer,expert) row - VRAM pool, host/CPU threads
(`STRATA_AUX_CPUS=3,5,7,9,11,13,15`), and PCIe/other-GPU - and which tier serves a row changes as
the adaptive tier swaps. This is the only place in the measured chain where **the same routed
expert is evaluated by different arithmetic**, and it is reachable without a build
(`--adapt-every`, default 4, generate.cpp:1009). It is also the answer to the open question "why do
groups/ngx vary between boots: thread scheduling" that the verdict left standing.

| # | knob | effect | cost |
|---|---|---|---|
| P1 | `--adapt-every 0` | no swap rounds: the tier layout stops evolving, so placement is fixed per boot | throughput, not correctness; a measurable speed loss |
| P2 | `--expert-cache` / `--pcie-frac` | changes which tier serves rows | larger venue change, keep out of the first test |

### 2.4 Ranking

| rank | candidate | why | as a window arm? |
|---|---|---|---|
| 1 | **P1 adaptive placement (CPU/host vs VRAM tier)** | only knob class that changes MoE arithmetic; log shows CPU experts and 10.6 swaps/window on every layer-window; explains per-launch, per-boot and thread-scheduling variance at once | yes, causal arm (boot 2) |
| 2 | T1 `TOPK_OLD=1` | the only switch that changes a *selection computation* on both the prompt and the window path; QSA selection is upstream of the router's input | deferred, conditional on boot 1 |
| 3 | T2 `TOPK_STREAM=0` | prompt path only (wide -> reg<66>); good isolation if boot 1 shows the difference is in the read path | deferred |
| 4 | T3 `REG_MIN_BLOCKS` | prompt only -> ref; overlaps T1 with less coverage | no |
| 5 | R2 `ROUTER_BLOCK=1` | router dispatch; default wave kernel deterministic by construction (s2.2) | no - equivalence test only |
| 6 | R1 `HIP_ROUTER_FAST=1` | same, plus unmeasured on gfx906 and id-changing if buggy | no |
| 7 | T4/T5 dflash2 top-k | draft only; a wrong draft is harmless under greedy verify unless the rewind is wrong | no |
| 8 | T6 `LOGPOS_TOPK` | output formatting; no numerics | no - exclude, say so |

## 3. Why not a knobs-only bisect (the argument, so it is not re-litigated)

Three measured facts constrain it:

1. **The deltas are large, the margins are not.** The passfix analyzer puts the warm-warm top-1
   margin at 5.5954-5.9870 and the top-5-restricted max-abs-delta at <= 0.4784 (full max-abs-delta <=
   1.529). A byte difference in a logits row is therefore *visible* but *cannot flip token 1*: a
   flip needs a delta 4-12x the observed band. That matches the spec trace, where token 1 never
   differs and the first committed-id split is at rounds 1/8/20/29/38.
2. **Every live selection kernel is deterministic given its input** (s2.1 s2.2). The selection is a
   total order with lowest-index ties in all of them. So a different expert set is not a kernel
   race; it is a different *input row*.
3. **The one place inputs differ between launches with identical prompts is the expert tier
   layout** (s2.3), and it is measured changing every window.

A one-key flip on a deterministic dispatch is a coin that pays only if the dispatch is not
equivalent - so a 6-arm, 6-boot bisect buys at most one 1-in-6 shot, on the wrong subsystem in 6 of
6 cases for the router evidence. The instrumented repeat answers a strictly larger question for one
boot.

## 4. The redesigned window - DIV-A2, two boots (instrumented, then causal)

### 4.1 What the pin already gives us that was never used

| artifact | read site | what it adds |
|---|---|---|
| `STRATA_LOGITS_DUMP=<path>` | verify.cpp:3673-3700 | **one record per verify window**: `{magic,T,n_vocab,record,position}` then T x n_vocab f32 rows, appended and flushed per record. Every window of every request, so the 5-token read window (record 0 of a warm send) and every decode window. This is the per-round, per-row localizer that s4.1 of my review wrongly called build-only |
| `STRATA_ROUTE_STATS=1` | verify.cpp:1147, report at generate.cpp:26058 | per window width, the routed experts per layer: distinct and new-per-row. Routing evidence **on the warm path**, the gap s4 Q3 named |
| `STRATA_SPEC_TRACE` (already on) | generate.cpp:23129 | committed ids per round - now a *consistency check* for the dump |

Not available on this pin, and worth recording so nobody re-plans it: `STRATA_TAP_FILE` (per-layer
hidden states) is disabled when `lb_!=0 || le_!=n_layers` (verify.cpp:987-990), and A1 runs
`--layer-split 30`; so **depth (which layer) still needs a build**. `STRATA_DUMP_MOE_INPUT`
(prefill.cpp:5788) dumps one layer of the first chunk only, i.e. cold-only and one layer per boot.

### 4.2 Boot 1 - instrumented A1 (no knob, no config change)

| field | value |
|---|---|
| arm | A1.json **verbatim** via the runner's default path (no `--arm-config`) - the only arm with both a clean cold baseline (0ea5 = A1-r1) and a measured warm divergence |
| env delta over A1.json | `STRATA_LOGITS_DUMP=<abs>/logs/DIV-A2-logits.bin`, `STRATA_ROUTE_STATS=1`. Both exist in the pin's strings; the runner's dead-key guard will confirm. The runner already sets SPEC_TRACE, DUMP_FIRST_LOGITS, PREFILL_TIMING, DECODE_TIMING |
| sends | 8 (4 driver calls), 1 cold + 7 warm, same template sha 1367e0c0, greedy |
| dump budget | ~1 MB per dumped position; a send dumps its 5 read positions + ~500-800 generated = **0.5-0.8 GB per send, ~5 GB for the window**. **Write it to /home (117 GB free), never to /mnt (7.7 GB free, 100%)** |
| predump | `rm -f` the logits file with the traces (the runner clears SPEC_TRACE/FIRST_LOGITS; add this one) |

**Pass/fail (pre-registered):**

| # | test | outcome that counts |
|---|---|---|
| G1 | live-ness positive control | at least one warm-warm pair differs at record 0 (record 0 = the 5-token read). If **all** 21 pairs are byte-identical at every record, the per-window host copy and fflush have suppressed the race - report "deterministic under per-window sync" and lean on boot 2; **never** claim determinism from it |
| G2 | first-differ localization | for each warm pair: the first differing (record, row) and the byte offset. Two readings matter: (i) record 0 rows 0-4 = the read/restore path; (ii) the first differing decode record and the first differing row inside it |
| G3 | consistency | the dumped argmax at each record's last row must equal the spec trace's committed id for that round. If it does not, the record->round mapping is wrong and G2 is void |
| G4 | near-tie detector | per record, the last row's top-1 margin; count rows with margin < 0.48 (the top-5 delta ceiling). Prediction: the first committed-id split occurs at the first round whose margin is below the delta at that row. This is the testable form of the round-20 clustering (R5) |
| G5 | routing on the warm path | `ROUTE_STATS` lines for two identical warm sends. Differing distinct/new-per-row counts = routing differs on the warm path (closes the s4 Q3 gap at low resolution) |
| G6 | no speed claim | timing from this boot is not comparable to anything (every window serialises); do not cite tps |

### 4.3 Boot 2 - the causal arm (mandatory, it is also the control for G1)

| field | value |
|---|---|
| arm | `configs/A1-adapt-off.json` = A1.json with `"--adapt-every","0"` appended to args (new file; the runner's dead-key guard covers env keys, the arg change is recorded in the trial note) |
| env delta | none beyond boot 1's `ROUTE_STATS`; **no LOGITS_DUMP** (that is the control) |
| sends | same 8 |
| pass/fail | **PASS = 21 of 21 warm-warm first-logits pairs byte-identical** on the DUMP_FIRST_LOGITS artifact - the same artifact and the same null as DIV-A1 (0/21). PASS means adaptive placement is the carrier: the tier swap is the defect surface, and the follow-up is a kernel/numerics fix in the CPU/host expert path, not a knob hunt. FAIL = placement is excluded and the build (s5) is justified |

### 4.4 Sequencing and cost

1. Boot 1 (~15 min: 5-6 boot + 4.5 cold + 2.5 warm + the dump's per-window copies). Read G1..G6.
2. Boot 2 (~13 min). Read the 21-pair equality count.
3. Order is fixed: boot 1 needs the untouched tuple to be comparable to DIV-A1; boot 2 changes a
   venue (throughput) and would poison the localizer's interpretation if it ran first.

### 4.5 Preconditions before any boot

| # | item | why |
|---|---|---|
| A1 | **free space**: /mnt has 7.7 GB free at 100% used; A1's `--conversation-cache-disk-mib` is 24576 and the window writes its cold park there | the cold park can fail or truncate and silently change the tuple. Free >= 40 GB on the window filesystem, or point `--conversation-cache-dir` at /home |
| A2 | analyzer work (fixer, CPU only): a `--logits-dump` parser in analyze_withinboot.py - records in order, per (record,row) byte compare, margin/top-5/delta-at-argmax, and the G3 cross-check against the spec trace - with a self-test over a synthetic two-record file | the dump is 5 GB of binary; without the parser the boot produces nothing readable. **Do not boot until the self-test passes** |
| A3 | `rm -f` the logits dump next to the traces | the file is opened "wb" once per process; a stale file from a re-run would mix boots |
| A4 | record the free-space and dump-path facts in the JOURNAL | the s3 "quiet box" provenance gap from my earlier review must not repeat |

## 5. The new-build option (a pin containing 53f5d5dfd7): ruled OUT for this window

**Not now**, for three reasons in order of weight:

1. It does not change the subsystem. FIT17 lives in qsa_select.cu and is another gfx906-shaped QSA
   *block*-top-k variant; the router evidence and the counter evidence are MoE-expert evidence.
2. It breaks comparability with everything: a different binary sha than all 14 castagna legs and
   every DIV-A1 artifact, so no sha, no counter and no first-logits file can be compared to the
   0/21 null. It would need its own baseline boot(s) before any arm means anything.
3. Boot 1 and boot 2 test the leading candidate for a fraction of that cost.

**What the operator must be told before any such build** (so it is not invented later): the new
pin's sha must be recorded at pin time and named as a *different binary* in every report; the
0/21 null does not transfer; the A-prefix comparisons do not transfer; and the build's own first
boot is a baseline, not an arm. What a FIT17 pin *could* conclude: whether the gfx906 FIT17 QSA
select is bit-identical to the existing selection on this card (an equivalence test, i.e. exactly
the class of test s2.2 says cannot explain a changed expert set). What it *could not* conclude:
anything about the router, and anything comparable to the measured legs.

**What would justify it:** boot 1 showing the first byte difference inside the *read/indexer* rows
(G2 case i) together with T1/T2 failing to remove it - i.e. the QSA select path localized and still
divergent.

## 6. What changes in my earlier review because FIT17 was dead

| earlier claim | status now |
|---|---|
| s3.2/s3.5 sub-candidate "STRATA_GFX906_TOPK_FIT17/TOPK_REG is the cheapest thing to bisect and points at the router's top-k" | **RETRACTED, twice wrong**: dead on the pin, and (upstream) a QSA indexer variant, not the router. The vote for the bisect was cast on a mislabelled candidate |
| s4.3 "arm: A1 + TOPK_FIT17=0" | **VOID** (no-op). Replaced by s4.2/s4.3 here |
| s4.1 "true kernel-level first-flip localization needs a build" | **WRONG for position/round**: `STRATA_LOGITS_DUMP` gives per-window, per-row full-vocab logits on this pin. Still TRUE for depth (layer), because `STRATA_TAP_FILE` is disabled under `--layer-split` |
| s3.2 "the counter is a routing symptom, not MMQ kernel variance" | **HOLDS and is reinforced**: the router kernel that produced those counts is deterministic by construction (s2.2), so the counts are evidence about the router's *input*, not about the router or the MMQ grouping pass |
| the A-series / 14-leg interpretation (my arms review s4, the clean set) | **UNCHANGED**. The dead keys were inert in all 14 legs, so the clean/dirty split was always boot-level; A1's live key was `NATIVE_MOE_LPR=1`, not anything TOPK. Nothing in the 14-leg table or its clean set moves |
| my s2 4/5 pooling of the canonical cold value | **UNCHANGED** |

One consequence to state in the arms report: the A-series has **no live top-k arm at all**. Any
sentence that reads the A-series as evidence about top-k kernels (mine, or the arms map's s8) must
be deleted.

## 7. Addendum - the passfix analyzer (4b691acc) and the margin evidence

The C8 pass-keying fix and C9 statistic landed and are parent-verified; DIV-A1's raw output is
untouched. What changed for this design:

| item | effect |
|---|---|
| C8 | the s1-vs-s5 false divergence is gone (s5 has no request-0 pass-0 counters); A1-r1 (0 keys) and A1-r2 (8 keys, first chunk 5 gpu 0) baselines unchanged; A6-r2 is 4 keys, as I ruled. **My L1 analyzer defect is closed** - it is no longer a precondition for the next counter comparison |
| C9 | warm-warm margin 5.5954-5.9870 vs top-5 max-abs-delta <= 0.4784, full <= 1.529: argmax 760 is stable **by margin**, not luck; 0 marginal pairs among the 28 non-wrap pairs, all 17 argmax-differing pairs are wrap-vs-main and excluded |
| consequence | the primary metric stays **byte equality** (argmax agreement is now known to be a weak test at token 1), and the near-tie detector becomes a *prediction* (G4) rather than a post-hoc note |
| consequence for the localizer | because token 1 cannot flip at 5.6 margin, the informative question is not "did token 1 flip" but "at which record does the first byte difference appear, and does the observed first committed-id split land where the margin is thin". That is exactly G2 + G4, and it needs the per-record dump |

I agree with the addendum's reading, including that a single routing flip at token 1 would need
4-12x the observed delta. Note what that implies for the near-tie test: the flips that *do* happen
must be at positions whose margin is of the same order as the delta (~0.1-0.5), so G4 is
falsifiable and cheap.

## 8. The recommended next GPU window (executable, <=10 lines)

1. Preconditions: free >= 40 GB on the window fs (or move the cache dir to /home); analyzer
   `--logits-dump` parser + self-test passing; `rm -f` the dump with the traces.
2. **Boot 1**: runner default arm (A1.json verbatim, no knob), env delta ONLY
   `STRATA_LOGITS_DUMP=/home/srcds/div-a2-logits/DIV-A2-logits.bin` and `STRATA_ROUTE_STATS=1`;
   8 sends = 1 cold + 7 warm, same 1367e0c0 template, greedy, ~5 GB dump to /home.
3. Read: G1 live-ness (any warm pair differing at record 0), G2 first differing (record,row),
   G3 dump-vs-spec-trace argmax identity, G4 margin<0.48 rows per record vs the observed first
   split, G5 routing lines of two identical warm sends, G6 no speed claim.
4. **Boot 2**: `--arm-config configs/A1-adapt-off.json` (A1 + `--adapt-every 0`), no logits dump.
5. Pass/fail boot 2: **PASS = 21/21 warm-warm FIRST_LOGITS pairs byte-identical** (DIV-A1 null
   0/21) -> adaptive CPU/host/VRAM placement is the carrier -> fix the expert-path numerics.
   FAIL = placement excluded -> the build is justified.
6. If boot 1 puts the first difference in the read rows and boot 2 fails: then, and only then, arm
   `STRATA_TOPK_OLD=1` (QSA select family, both paths) as boot 3.
7. Do not add router switches (R1/R2) as arms: equivalence tests on a deterministic kernel.
8. Do not build a FIT17 pin before boot 1 and boot 2 have reported.
9. Report the dump's size and the free space it used; no tps from boot 1.
10. Both boots on the unchanged pin 28c31860; nothing on :8009 outside the boot window.
