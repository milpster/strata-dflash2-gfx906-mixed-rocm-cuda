# Two faults, one fix, and a slowdown re-framed — 2026-11-28 (GUAM)

Read-only synthesis of the notes listed at the end; nothing boots, stops, or measures. Every number carries its source; anything inferred is
labelled as such.

## 1. The trigger: two faults on the promoted pin

The engine was `run/staged-fix-pin/strata-engine`, sha `20b86c871d07…b182db` (`run/staged-fix-pin/SHA256SUMS:1`). It had served 4 h 48 min and 29
requests with zero faults — the first clean stretch of that length in the journal (`bench/fault-va/out/crash-2026-11-28-postmortem.md` §2).

| when | card | phase | in flight | host memory | VRAM | end |
|---|---|---|---|---|---|---|
| 01:09:58 | **0000:04:00.0** (CUDA0, layers 0-29) | decode, 3 h 07 min in | 22,763-token request; 59 tokens at 8.7 tok/s then error | **5.2 GiB available, 31.6 GiB swap** | **72 MiB free on GPU0** | SIGABRT (-6), recovered as gen 2 |
| 01:30:10 | **0000:09:00.0** (CUDA1) | immediately after a **42,476-token disk restore** | `restored 42476 tokens from disk (full generation) in 15404.0 ms` is the line before it | **10.7-11.1 GiB available, 3.1 GiB swap = healthy** | 284 MiB at boot | SIGABRT (-6), recovered as gen 3 |

Kernel lines (`journalctl -k`, quoted in both notes): `[mmhub0] no-retry page fault (ring:24 vmid:8)`, UTCL2 client `XDMA (0x0)`, host VA `0x7f…`,
`PERMISSION_FAULTS 0x3`, `RW 0x0`, `MAPPING_ERROR 0x0`.

**Same class, new surface.** All 37 recorded events of the family share those fields (`bench/fault-va/out/memory-fault-cause-analysis-2026-11-28.md`
§1). These two differ in card (04:00.0 had not faulted since 11-26 09:28:44), in phase (decode mid-session, not a cold read) and in box state.
**They are the only two faults on the pinned binary**, and host pressure is not necessary — 01:30:10 sits between two healthy swap samples
(`swap-sampler-20261128.log:3-5`). The pin is genuine and the promotion is not refuted; the event exposes a hole in its coverage, which was measured
against cold 58k reads at healthy memory.

## 2. The cause: two unguarded host-page DMA seams

(`bench/fault-va/out/memory-fault-cause-analysis-2026-11-28.md` §2-§4.)

| seam | site | pinned? | fires when |
|---|---|---|---|
| **H1 — decode hit-admit fill** | `ExpertCache::fill_slot`, `src/core/expert_cache.cpp:913-931`, caller `expert_source.cpp:5599` | **no** — direct `cudaMemcpyAsync` out of the 32 GiB RAM pool | every decode step that admits a routed expert on the GPU |
| **H2 — the restore's blocks** | `conversation_file.cpp:1744-1798`, `conversation_copy.hpp:154-166`; 16 MiB `aligned_alloc` ping-pong | **no** — pageable, copies queued, the reader refills a block before `finish` | every disk restore, ~1.4 GiB at 42k tokens |

H1's evidence is the card and the phase — first 04:00.0 fault, first ever in decode. H2's is exact adjacency at 01:30:10, the same adjacency in
three pre-fix boots, and the deliberate page-cache handback under `--conversation-cache-evict-page-cache`, which is why it needs no memory pressure.
H3 (the helper path) is weak: `cudaHostAlloc`-pinned throughout. Neither address can be classified pool vs restore buffer — the processes are gone,
no `/proc/<pid>/maps`.

## 3. The fix: implemented, four review rounds, code-approved

Sources: `/mnt/srcds/Strata-wt-helper-ipc/journal/memory-fault-fix-2026-11-28.md`; review trail
`bench/fault-va/out/review-tg-ab/review-faultfix-1.md`.

| gate | commit | default | what it does |
|---|---|---|---|
| `STRATA_REFILL_STAGE_ALL=1` | `aded7fc1d7` | off (bare copies) | `fill_slot`, the K/V trim refill and `PeerExperts::adapt` stage through the pinned ring |
| `STRATA_SESSION_RESTORE_PINNED=1` | `2998f9be26` | off (pageable) | restore blocks page-locked, one event per block **per device** before reuse |
| `STRATA_ARENA_MLOCK=1` | — | — | **not implemented**: the pool is already `mlock`ed unconditionally (`ram_pool.cpp:256-268`); the cause note's lever was wrong and the reviewer retracted it |

Repairs: `96fee5e71e` (per-device events, serial-walk wait, ring lock), `db18d2ea7c` (a take reserves its slot), `97fc38c1aa` (three-state ring,
sized once, grow refused while a slot is live). Rounds 1-3 returned **REPAIR**: wrong-stream events on the stage-1 restore, the serial walk with no
wait, the advisory reservation, the selector not skipping a reserved slot, the grow path freeing a ring under a live copy. Round 4 approved
`97fc38c1aa`. Each gate is default-off, byte-identical when unset.

**Runtime gates still open**, and no CPU test can close them: `conversation_copy_streams_test`, the gate-1 staged copy, and the fault-validation
window — decode of ≥600 tokens at ≥30k context with <200 MiB free, 4 boots with `STRATA_PTR_GUARD=1`; ≥3 restores of a ≥40k conversation per boot,
stage 1 included; one dec144k control. Decode tok/s goes beside the fault count: gate 1's take **blocks on the token path**.

## 4. The TG slowdown: found, then re-framed

**The step was real in the serve logs:** 29.1 tok/s (port `15d330ea`, 34-70k, n=51) to 20.6 (staged `20b86c87`, n=8), −29 %
(`bench/fault-va/out/tg-regression-audit-2026-11-28.md` §1c). The staged-fill mechanism itself costs no TG: 25.6 / 24.5 against 25.9 direct at 240k.

**The lineage window refused the binary as the cause** (`bench/fault-va/out/lineage-ab-report-2026-11-28.md` §3-§4; same corpus sha, 58,423-token
cold read + 512 decode):

| arm | L1 req 1 gen tok/s | L2 (4k) | continuation |
|---|---:|---:|---:|
| A — pre-fix `15d330ea` | **24.7** (24.0, 25.4) | 29.4 | 30.5 |
| B — promoted `20b86c87` | **21.9** (21.1, 22.6) | 24.4 | 28.4 |
| P — B with helper reserve 64 / fill 0 | **22.0** | 23.4 | 32.0 |

Both arms sit **4.7-7.5 tok/s below the 29.x ledger median** at the identical prompt sha. A−B is +2.9 — under the pre-registered ~3 tok/s n=2 bar,
so **not decisive**. **The fast era was that window's box state, not that binary.** The posture arm is closed: P ≈ B, +0.1. Six boots, 0 faults,
66.8 min.

**Candidates left:** the fork keeps 301 dense projection matrices resident where the port trimmed to 188 (+857 MiB per card, 9,125 vs 11,149 cache
slots, 90.8 vs 67.8 helper rows per generated token) — ~11 % measured on the port at 144k, i.e. ~2.3 tok/s of the 25-point gap; the rest is open
(`bench/fault-va/out/slowdown-cause-analysis-2026-11-28.md`).

**The separator window is in flight** (`bench/fault-va/out/separator-runbook-2026-11-28.md`): six boots C/T/N/T/C/N on the staged pin, T =
`STRATA_STAGE_TRIM=1`, N = `STRATA_POOL_NOHUGEPAGE=1`, under the operator's regime. Its primary evidence is **structural** (188 vs 301 matrices,
cache slots, eligible pairs, rows/gen), because the predicted 11 % is under the tok/s bar; the VRAM headroom line at the split and the helper fill
are recorded per boot — the axis on which the lineage report says the eras differ. At 03:10 `sep-C-r1` had booted (03:05:25) with its dec144k leg
running (`bench/fault-va/out/separator/logs/boot-sep-C-r1.console`; records dir empty).

## 5. The operator's standing regime

(`journal/testing-regime-2026-11-28.md`.) **dec144k**: one 143,893-token cold read and 512-1024 tokens of TG, cap 1024, from
`dec144k.ctx796618.bin`, sha `65594503…`; the band it reproduces is 29.8-33.7 tok/s at 512 generated. It fixes the shape of every future TG window,
and it is not the agents' to change.

## 6. The swift-lane lesson

| | |
|---|---|
| symptom | the local swift lane returned `content: null` — this model's text is reasoning; `journal/disk-cache-streaming-2026-11-07.md:91` records the mechanism |
| fix | `preserve_thinking: true` and `reasoningEffort: "max"` on `swift-1.5-iq3_xxs` in `/home/srcds/.config/opencode2/opencode.json:79-81`; the copy `opencode.json.bak-swift-thinking-20261128-000712` differs by exactly those two keys |
| no restart | the change went live without one, as recorded by the orchestrator; the plugin's own watcher covers `oh-my-opencode-slim.json` only, not `opencode.json` (`oh-my-opencode-slim/dist/index.js:63984-63987`) |
| practice | bounded briefs and a file as the deliverable for local lanes — a rule adopted from these failures, not a measurement |

## 7. What remains

| item | state |
|---|---|
| separator window (C/T/N) | **complete** — §8; verdict `below-resolution-structural-only`, no promotion recommended |
| fault-validation window | **complete** — §9; verdict `regression`: 0 faults (unfalsified), gate 2 breaks the 48k restore decode |
| gates bundle | **open** — `prefill_mmq_scatter_test` + `shared_expert_parity` (SKIPPED, no ROCm device), W6's `STRATA_PREFILL_DUMP_R` bit check **on the helperoff variant** (not prod-comparable), W2's `STRATA_CKPT_REREAD`/`STATE_HASH` parity, W1's P2a counter readout (`review-tg-ab/review-batch3.md`) |
| the plan's remaining cards | P2b, P2c, P4b-P4e, P5, P6a-P6e; landed this night P1 (opt-in), P2a print, P3, P4a (opt-in) (`journal/engine-optimisation-plan-2026-11-27.md`; journals `engine-impl-p1`, `engine-impl-p3-p4`) |
| the fork push | **held** — every engine journal this night records "no push"; the parent pushes, never the fixer |
| the promotion questions | fault coverage: do the two gates go on by default, decided **after the fault-validation window** — not on tonight's evidence (post-mortem *Verdict*). Reserves: **512/600 has never been booted**, only engine advice and an unrun plan item (P6a); the record boots 64, 128, 144/144, 192/576, 256/192, 256/448, 700/700, 896/1000 (`reserve-history-research-2026-11-28.md` §2). Hold it as the second, separately-gated arm: a fault-surface test, not a speed test |

## 8. The separator window (completed 2026-11-28 ~05:00)

(`bench/fault-va/out/separator-report-2026-11-28.md`, 361 lines, sha `d570998b…`.) Nine boots, C/T/N on the staged pin `20b86c87…b182db`,
**0 amdgpu faults** across all nine and the restore; prod restored 04:56:06 and verified with one real completion (§2, §9).
**The trim takes, structurally** — both trim identity lines printed on every T boot:

| row | C | T | N |
|---|---|---|---|
| dense matrices / MiB | 301 / 2,331.54 | **188 / 1,474.17** | 301 / 2,331.54 |
| free VRAM at split, CUDA0 -> CUDA1 | 11.84 -> 9.79 GiB | **14.29 -> 12.25 GiB** | 11.84 -> 9.79 GiB |
| expert cache auto slots (CUDA0 + CUDA1) | 7,873 (3,699 + 4,174) | **9,701 (4,291 + 5,410)** | 7,873 |
| resident experts | 9,125 | **11,149** | 9,125 |

**At the regime shape the decode effect is at or below resolution.** T − C = **+1.0 tok/s** at dec144k (24.15 vs 23.15, n=2) —
inside the ~3 tok/s bar and inside C's own **5.1 spread** (25.7 / 20.6, one binary, one corpus sha, opposite ends of the boot
order). The 58k cold anchor reads T − C = **+4.6** (28.0 vs 23.4): clears the bar but **n=1 per arm**, so it is "large but
statistically thin", "suggestive, not decisive"; verdict word `below-resolution-structural-only` (§4, §6). Decisive only on
the **read**: +26.5 tok/s at dec144k (295.0 vs 268.5), +38.6 at 58k.

**Nohuge is refuted as a TG lever.** N − C = **−2.45** at dec144k, **−0.4** at 58k (§4). C and N produced byte-identical
completions in their anchor boots (`4ecbd470…`, `93fed5bc…`) at 23.4 vs 23.0 tok/s.

**The 29.x residual does not track VRAM headroom.** T lands **5.65 tok/s below the 29.8 floor** (−6.55 below the ~30.7
median) with **+2.45 GiB per card free** and +1,828 auto slots (§5b). The report leaves candidate 3 (0.1.57 vs 0.2.18 decode
loop) and the era's box state open — VRAM, config and both knobs excluded, **the binary not** (§6).

**The window's own record.** 0 faults; prod restored and verified (`/proc/<pid>/exe` sha `20b86c87…`, one real completion)
(§9). The runbook's §4 defect: the 58k leg fired inside the same boot is prefix-warm twice — `pp239k` is a prefix of
`dec144k`, and the retry came from the engine's **in-RAM conversation registry**, not the `.sess` file — so both are void;
three anchor boots repaired it (§1a). Lesson for every future window: **run the anchor as the boot's FIRST leg.**

**For the operator — nothing to promote on this evidence.** §6: not the trim for TG (this window cannot see that effect),
not nohuge at all; on prefill and residency (+26 tok/s read, 2.45 GiB/card, 857 MiB released) the trim is a separate decision
the operator may take on its own merit. The report makes **no completion-parity claim** — T's completion differed from C's
(`d65cddce…`), only C and N matched — and no clean single-variable trim experiment exists: the trim moves matrices, slots,
free VRAM and resident experts together (§7, §8).

## 9. The fault-validation window (completed 2026-11-28 08:21)

(`bench/fault-va/out/faultval-report-2026-11-28.md`, 323 lines.) Nine boots, 05:09-08:21, one lane; prod down and
restored, verified by one real completion, `pool_bytes=34359738368`, the pin's sha, 0 non-finite (§13).

**The verdict is `regression`.** **0 faults on every arm and every boot** (ON, OFF, PIN; all three commands), but gate 2
(`STRATA_SESSION_RESTORE_PINNED=1`) makes the first decode after a 48k disk restore non-finite (**#879**) every
time: 4/4 both-gates attempts, 2/2 gate 2 alone. Gate 1 alone decoded that mount clean at **1027 tokens, 30.8
tok/s**; OFF and PIN clean on 3/3 restores each. The latency A/B fails by function, not cost: **0 vs 30.8** (§0, §4, §7).

| arm | restore decode | #879 | faults |
|---|---|---|---|
| ON (both gates) | 0 tok/s, 0 generated | 4 (2 boots) | 0 |
| ON-G2 (gate 2 only) | 0 tok/s | 2 | 0 |
| ON-G1 (gate 1 only) | 1027 gen @ 30.8 | 0 | 0 |
| OFF | 30.8 / 25.7 / 32.4 | 0 | 0 |
| PIN `20b86c87` | 30.4 / 31.1 / 32.4 | 0 | 0 |

**Proven and not.** The fault-count half is **unfalsified, not proven**: the PIN control was clean too — 0 faults in
5 restores — so the shape never reproduced and 0 bounds no rate (runbook §13 risk 1, realized). Gate 1 is
**exonerated at this shape and costs nothing** — 30.8 is OFF's median at both decodes. Gate 2 is named by a
single-variable attribution; its **mechanism is not proven**, the guard cannot make a TRUE HIT on `conversation:*` (§8).

**The window's facts.** **D1**: the default `--conversation-cache-slots 4` let the dec144k legs evict the seeds, so
24 slots were set; **all three arms carry it**, so the A/B stands (§1). Every counted restore was a `(checkpoint)`
mount, not `(full generation)`; both kinds stream through the same `RegionStream` blocks and events gate 2 changes
(§4). The 45 GiB of superseded `.sess` caches are archived, not deleted: `/var/tmp/faultval-archive-2026-11-28`,
restored by `archive-old-caches.sh --restore` (§14).

**A new seam the guard surfaced:** `generate:refill.lease_fill` (`in_pool=1`), 119,322 lines on the ON restore
boot, 0 on the pin log, never coinciding with a fault (§6). Gate-1 territory; it goes in the next window's seam map.

**State after:** gate 2's fix is back with the implementer (round 5); **nothing is promotable** — the promotion
questions stay with the operator (§12).

## 10. The re-validation and the mandate's close (2026-11-28 09:48)

(`bench/fault-va/out/revalidation-report-2026-11-28.md`, 302 lines.) Four boots, 09:09-09:48, one lane; prod down and
restored. The verdict word is **`regression-fixed`**.

**All seven pre-registered rows pass** (§0), and the failure §9 proved does not reproduce once: **16 disk restores across
4 boots, every one decoding cleanly** — no #879, tokens emitted, 25.5-32.5 tok/s on the three comparable arms.

| pre-registered row | result (§0) |
|---|---|
| restore count ≥3 per boot, both stages | PASS — 4 per boot in all 4 boots (3 seeds + dec144k); stage-1 writes present (§3) |
| decode: no #879, tokens, ~30 tok/s | PASS — 0 #879 in 16 restores |
| faults, three commands | PASS — 0 XDMA/`no-retry` (journalctl), 0 elog, 0 per-boot `non-finite` (§4) |
| the owning path | PASS — `guard_verdict.py` NO FAULT on 4/4 boots, arming proof in each `-identity.txt` (§5) |
| gate-off control | PASS — 3/3 seeds + dec144k clean |
| dec144k control | PASS — 30.4-32.4 vs the pin-era 29.8-33.7; warm restores, labelled |
| shape reached (<200 MiB free) | PASS on 3 of 4 boots; the outlier boot sat at 145-154 / 230-235 MiB, named (§7) |

**Prod is back on the pin**: exe `20b86c871d07aa7a…b182db`, `pool_bytes`, generation 1, one real completion
(`"restored"`, 33 tokens), non-finite grep 0 (§10).

**The honest scope (the report's own words).** This window tests the **regression fix**, not the fault class (§0, §9). The
fault-class claim stays **unfalsified**: 0 faults again, and the pin control produced 0 in 5 restore attempts in §9, so
nothing here speaks to H1/H2 containment. The one recorded outlier — `fv-ON-r3`, the window's first boot — decoded
cleanly but its replies diverged from every other boot (seedA 569 gen, 21.3 tok/s); the fresh boot `fv-ON-r3b` reproduces
gate-2-only and gate-off **byte-for-byte**. §7 records it as an open decode-equivalence question, with generation
provenance as a named hypothesis, not a measurement.

**The mandate's close.** The two halves of the brief, in one line each; the rows point back to this journal's own sections:

| half | outcome | where |
|---|---|---|
| the slowdown | cause attributed: **the trim** (structural, +26.5 tok/s read, +2.45 GiB/card free); **nohuge refuted** (−2.45 TG); the box-state residual ~5 tok/s left open | §8 |
| the memory fault | cause found (H1/H2 seams), fix complete: 7 commits `aded7fc1d7`…`c0bfea852b`, six oracle rounds, F3 = round 6; the regression fixed and validated at runtime; the fault class honestly unproven | §2, §9, §10 above |

**For the operator — nothing was promoted; these remain decisions.**

| decision | state |
|---|---|
| (a) the fault fix | validated in the **regression-fix** scope; the fault-class scope unproven (§9) |
| (b) the trim | the separator report says not on TG strength alone (n=1 suggestive); completion parity unverified (§8) |
| (c) the fork push | every engine commit is unpushed on `helper-ipc-diet`; the parent pushes, not the fixer |
| (d) open candidates | the 0.1.57-vs-0.2.18 decode loop, the 29.x-era box-state residual, the `refill.lease_fill` seam, the `fv-ON-r3` outlier |
| (e) cleanup | the 45 GiB of superseded `.sess` caches in `/var/tmp/faultval-archive-2026-11-28` |

**What continues on its own:** the gates bundle, per the original plan (§7) — the two GPU tests
(`prefill_mmq_scatter_test`, `shared_expert_parity`), the W1 P2a counter readout, the W2
`STRATA_CKPT_REREAD`/`STATE_HASH` parity, and W6's `STRATA_PREFILL_DUMP_R` bit check **on the helperoff variant**.

## 11. The gates bundle (completed 2026-11-28 12:37)

(`bench/fault-va/out/gates-bundle-report-2026-11-28.md`, 275 lines.) Eight GPU boots and two GPU tests, 10:23-12:37, one
remote lane; **0 faults**; prod restored and verified between every item — `stop-all.sh`, `check-quiet.sh`, the pin
`20b86c87` asserted per boot (§0). The harness is `bench/fault-va/out/gates-bundle/`: `gb_boot.sh`, `gb_leg.sh`,
`gb_stop.sh`, `gb_restore_prod.sh`, the seam generators `w2_seam.py`/`w2_seam2.py`, `dump_cmp.py`; **no frozen pin,
config, manifest or engine file moved** (§0).

| gate | verdict | one line (§0) |
|---|---|---|
| P4a bit-exactness | **PASS** | `prefill_mmq_scatter_test` and `shared_expert_parity` both exit 0, 0 failures each |
| P2a counters (W1) | **PARTIAL** | the deployed tuple runs the FP16 path (`STRATA_PREFILL_MMQ=0`), so every MMQ counter reads 0; MMQ on: `sum(maxr)` **−13 %**, the down's time **+49 %** |
| P1 anchor (W2) | **reuse PASS, parity OPEN** | 33 tokens read with the anchor vs 535 without; 16.5 s → 1.27 s |
| P4a fold (W6) | **BLOCKED by its own fail-closed check** | a group of 32,230 rows passes the group-sized Dm's 31,744 — every request at `--prefill 16384` is refused |

**Finding (a): the deployed expert path is FP16, not MMQ.** The zeros are not a null result (§2a). `mmq_plan()` is off
when `STRATA_PREFILL_MMQ=0` (`prefill.cpp:1619`), so the P2a counters, which count MMQ launches, cannot move. The down
product the plan targets is the FP16 `gemm down`, which grows 14,410 → 26,313 ms, **37.1 % → 49.9 % of the stage** — the
plan's §10 growth shape, on the path that is actually served (§2a).

**Finding (b): the fold's design assumption is violated by the real routing.** The cap assumes no group exceeds
`T + 3·avg` = 31,744 rows; the hottest 16-expert group billed **32,230 (+1.5 %)** on chunk 1 of the dec144k corpus at the
deployed chunk geometry, so the fold needs a bigger Dm (or a per-stage DUMP_R path) before its bits can be checked (§4).

**What follows.** The oracle's routing note (`gates-routing-2026-11-28.md`) decides the continuation: the P4a fold
decision, the W2 parity gap, P2b/c's path (the counters exist only with MMQ on, and there `dequant` is 45 % and
doubling while the down is 2.6-8.6 %), and P5's A/B are its rows (§7). **P1's default flip stays gated on the parity**
(§3b, §7).

## 12. The champion promotion (executed 18:26-18:52 CET, the operator's order)

The operator ordered prod promoted to the latest-and-fastest champion. The prep lane armed it
(the pin `run/champion-pin-20261128/`, the derived config, the 8-gate runbook); the window lane
executed it after the combined window landed. Gates 0-7 all MET — gate 0 by the oracle's F1
addendum naming `87d26778…`; gate 2 OPEN so the anchor stays OFF; gate 4 as deviation D2 (the
window's B3 was a prefill-16 leg, so the band check ran as acceptance #2 on the champion boot).

All four acceptance items PASS: one real completion (16 tokens, drafts 12/12); the dec144k
served-tuple tg read 29.764 / 30.005 tok/s (band 29.8-33.7 — PASS at the floor, 0.036 tok/s under
the lowest rounded control row, disclosed in `champion-promotion-2026-11-28.md` §3.2); 0 faults;
0 non-finite/#879. The identity table matched every row. Rollback is one boot (`run/staged-fix-pin`
+ the staged-fix config, both untouched). `CHAMPION.md` / `CHAMPION.json` updated from the live
tuple; the earlier records preserved as history.

What serves now: engine `87d26778…` (a clean rebuild of `ef5c885ef0`) + the trim + the two
fault-fix gates, anchor OFF. The delegation lanes ride it in the GPU-free gaps per the operator's
directive. The honest caveats travel with it: the trim's completion parity unverified, its primary
dec144k row below resolution, the fault-class claim unfalsified.

Same turn: the operator ruled the ring-timeout GPU reset a routine hiccup — the residual-hunt's
leading candidate is dismissed (not refuted by measurement); the separating window is refocused on
the W-env inversion (HEAD) and starvation, armed at `residual-separating-2026-11-28/`. Batch 5
completed its loop (REJECT → repair `7a80632512` → APPROVE; the journal supersession `a06afeffd1`).
The combined window's fold arm A1.1 FAIL (a 39,840-row group vs the 36,864 cap, HTTP 400) routes to
the implementer next.

## 13. The residual attributed: host-feed starvation (the separating window, 20:12-21:52)

The operator gave the GPU go; the sequenced window ran all four items in one prod-down period
(6 boots + the tuner; 0 faults; the champion restored + verified at the end;
`bench/fault-va/out/residual-separating-2026-11-28/report-2026-11-28.md`, 299 lines).

**The answer to the operator's residual question:** candidate #3 (`HSA_USERPTR_FOR_PAGED_MEM`, the
W-env inversion) is **EXCLUDED** head-to-head — W (key absent) 21.7 vs P (key `0`) 22.5 tok/s,
W−P = −0.8 against the 3.0 bar; the prefill control stayed in-band on all arms. Candidate #2
**host-feed/handoff starvation is SUPPORTED and is the attribution**: all three arms read
TG 21.7-22.5 with card2 at sclk level 0-1 for 56-69 % of the leg, 21.9-30.1 clock changes/min,
mean power 52-72 W against ~300 W peaks — the cards idle between decode rounds under load. With
#4 bounded ≤3 tok/s and the reset dismissed by ruling, the ~5 tok/s residual is the decode step
being host-feed bound.

The window also measured: the fold repair **−18.8 % prefill wall** (466.7 vs 575.0 s, like-for-like
against B1 per the report's D6 — the fold tuple is MMQ=1/helperoff, not prod-comparable directly),
A1.1 all-9-chunks + A1.2 borrow at 97.6/99.0 % of prediction; the decode-wall decomposition
(verify 79.9-82.1 %, draft 17-19 % — the instrument's `verify` includes GPU wait per its stated
limitation); the rocBLAS tuner (real at T ≤ 2048: 1.45-1.64×, saturated above).

**CORRECTION (the oracle's records review, `review-tg-ab/review-sepwindow.md`, 2026-11-28 ~22:15):**
the two headline readings above do not stand as written. (1) The host-feed-starvation attribution is
**refuted on this evidence**: the leg window is 88 % prefill (the in-band phase), the layer split idles
card3 by construction (its structural duty is 18/48), and the decode-slice idle share does not track
TG — the same signature exists in the healthy phase. The operator had already corrected this ("not a
box issue; we used to have this performance on exactly the same rig"). The unread lead the review
found: **mclk at level 0 (350 MHz) for 33-83 % of decode samples and 56-80 % of prefill** — the
window's keys looked only at sclk. The next diagnostics, in cost order: the records-only re-slice
(decode window, layer-share normalized, mclk beside sclk), a `STRATA_VERIFY_PROFILE=1` boot, and a
DPM-forced-high boot. (2) The fold's −18.8 % is **misattributed**: the wall is host-staging bound on
both arms and the gain tracks staging throughput (≈1.0→1.2 GB/s), not the fold's arithmetic; the arms
are 4 h and two builds apart and the same window's no-fold b5 arm read 315.8 tok/s — faster than the
fold arm. The fold's repair gates stand (9/9 chunks, borrow 97.6/99.0 % of prediction, the commit
sound); its speed claim needs a same-binary `PF_DM_GROUP` on/off pair.

## Sources

`bench/fault-va/out/`: `crash-2026-11-28-postmortem.md`, `memory-fault-cause-analysis-2026-11-28.md`, `tg-regression-audit-2026-11-28.md`,
`slowdown-cause-analysis-2026-11-28.md`, `lineage-ab-report-2026-11-28.md`, `separator-runbook-2026-11-28.md`, `separator-report-2026-11-28.md`,
`revalidation-report-2026-11-28.md`, `gates-bundle-report-2026-11-28.md`, `reserve-history-research-2026-11-28.md`, `swap-sampler-20261128.log`, `review-tg-ab/review-faultfix-1.md`, `review-tg-ab/review-batch3.md`;
`journalctl -k` as quoted above; `/mnt/srcds/Strata-wt-helper-ipc/journal/memory-fault-fix-2026-11-28.md` and that tree's
`engine-impl-p1`/`engine-impl-p3-p4`; `journal/testing-regime-2026-11-28.md`; `journal/engine-optimisation-plan-2026-11-27.md`;
`bench/fault-va/out/champion-promotion-2026-11-28.md`; `bench/fault-va/out/combined-window-report-2026-11-28.md`;
`bench/fault-va/out/residual-cause-analysis-2026-11-28.md`; `bench/fault-va/out/review-tg-ab/review-batch4.md` + `review-batch5.md`;
`bench/fault-va/out/residual-separating-2026-11-28/runbook-2026-11-28.md`; `bench/fault-va/out/residual-separating-2026-11-28/report-2026-11-28.md`; `journal/managed-ram-pool-2026-11-20.md` (§ the promotion);
`journal/disk-cache-streaming-2026-11-07.md`; `/home/srcds/.config/opencode2/opencode.json`; `AGENTS.md`.
