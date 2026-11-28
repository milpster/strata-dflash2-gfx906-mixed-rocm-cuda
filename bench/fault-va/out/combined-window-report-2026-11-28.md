# The combined validation window — B1, B2, B3, B5, B6 (B4 dropped)

**Date:** 2026-11-28, 16:30-18:12 CET. **Executor:** a remote lane (never on prod :8009 for its own work).
**Runbook:** `bench/fault-va/out/combined-window-runbook-2026-11-28.md` (401 lines), **as dispatched with B4
dropped**. **Boots:** 5 (B1, B2, B3, B5, B6). **Promotions: none.**

**Artifact under test (see D1):** `/mnt/srcds/Strata-wt-batch4/build-906/strata`,
sha256 `87d267784ae66fb444bc6fe12efa782219fd27560e995d7989aa40ce84b576b4`, HEAD `ef5c885ef0`, built 16:51:21.
Cross-checked byte-identical against the champion-promotion prep lane's own pin
(`run/champion-pin-20261128/SHA256SUMS: strata-engine 87d26778…`) — two independent clean builds of the same
commit agree.

**Approval basis:** the oracle's round-2 bring-back pre-committed "F1 (bound or refuse), then batch 4 is
approved; B4 dropped". Its formal addendum is **pending** and is being instructed to name `87d26778…`
(the promotion runbook's gate 0). Gate 1.1 is therefore *pending*, not satisfied on disk — see D1.

## 0. Verdicts

| item | boot(s) | one-line verdict | its acceptance |
|---|---|---|---|
| **1. W6 re-run, the fixed cap** | B1 (control), B2 (fold) | **FAIL — the fold refuses again**: "a group of 39840 rows passes the group-sized Dm's 36864 rows". The cap `T+4*avg` is still below the shape's skew. The cap bump's **static** gain is real: the boot-time borrow falls 654 / 604 slots, predicted 654.9 / 608.5 (−0.1 % / −0.7 %). | A1.1 FAIL; A1.2 PASS; A1.3, A1.4, A1.5 not measurable |
| **2. P4a FP16 arm** | B3 (control) | **DROPPED at dispatch.** B3 ran as the served-tuple control only: 560.22 s, 0 reused, 0 faults. Its control role for B4 is void. | n/a (B4 dropped) |
| **3. W2 parity pair** | B5 (anchor off), B6 (anchor on) | **OPEN — criterion A3.1 unmeasurable, A3.2's discriminator not met.** Neither boot printed `STATE_HASH at=mount` (0 lines each): both continuations mounted from the **disk** tier, and the batch-4 hash call sites are on the RAM-restore branch only. Both arms' continuation read **33** tokens; B5 did **not** reproduce the unanchored hundreds. | A3.1 not measurable (A3.4's case); A3.2 FAIL as stated, the ≤64 anchored gate met in both |

**Faults: 0.** No `Memory access fault`, no `no-retry page fault`, no `the engine reported an error` in any of
the five boots' engine logs, nor in prod after the restore.

## D1 — deviation: the dispatched artifact did not exist on disk

The dispatch pinned the binary at `2cede6a2c204ea3a…`, HEAD `ef5c885ef0`. At pre-flight that sha existed
**nowhere** on the box, and the tree had moved:

| fact | evidence |
|---|---|
| the pin is absent | `find /mnt/srcds /home/srcds -maxdepth 7 -type f -name 'strata*' -size +30M -newermt 2026-11-28` → one hit, `df78f580f92763e2…` |
| the only artifact was rebuilt with uncommitted batch-5 code | `build-906/strata` mtime 16:22:21; `src/program/generate.cpp` mtime 16:19:48; `.ninja_log`: generate.cpp.o compiled 16:20:08→16:22:20; strings at that moment carried the `DecTimer`/`kVerify` symbols |
| the tree advanced mid-pre-flight | `git log -1` at 16:32 = `4336e9bded [Engine] batch 5: STRATA_DECODE_TIMING` (committed 16:30:16); the dispatch's HEAD was `ef5c885e` |

**Resolution (ratified by the orchestrator):** a clean build of the approved commit in an **isolated worktree**,
never touching the other lane's tree or build dir —
`git worktree add --detach /mnt/srcds/Strata-wt-batch4 ef5c885e`, `build-906`, the machine-facts flags
(`-DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++`
`-DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF`
`-DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include"`).
The first configure failed on gcc-16 headers; the deployed cache's `--gcc-install-dir 15` was the fix.

**Verification of the artifact (all five boots re-proved it per boot from `/proc/<pid>/exe`):**

| check | result |
|---|---|
| sha256, measured | `87d267784ae66fb444bc6fe12efa782219fd27560e995d7989aa40ce84b576b4`, 50,273,736 B, 16:51:21 |
| batch-5 symbols | `DecTimer` / `host-wall decomposition` / `kVerify` → **0** matches |
| batch-4 gate strings | `STRATA_PF_DM_GROUP_F16`, `STRATA_PREFILL_DUMP_R`, `STRATA_PF_GROUP_CAP`, `STRATA_GEN_ANCHOR`, `STRATA_CKPT_REREAD`, `at=mount`/`mount` → all present |
| F1 bound | `strata prefill: P4a: Dm holds %lld rows (one expert group's), …` present |
| ldd | `libhipblas.so.2`, `libamdhip64.so.6` → `/opt/rocm-6.1.0/lib`; `librocblas.so.4` → `/home/srcds/rocm-gfx906-xnack/lib` (machine facts) |
| worktree state | detached at `ef5c885e`, `git status --short src/ include/ serve/` empty |

`STRATA_DECODE_TIMING` **is** present in this binary, and that is correct: the env var predates batch 5 (it is in
`generate.cpp` at `ef5c885e`); batch 5 added the `DecTimer` structure around it, and that structure is absent.

## 1. Identity — per boot

| boot | key | generation | engine exe (sha) | helper sha | knobs proved in `/proc/<engine>/environ` | `--adapt-swaps` | stage pins | load / mem at boot |
|---|---|---|---|---|---|---|---|---|
| B1 | W6ctl | 1, attached | 87d26778… (match) | 9d16742d… | `PREFILL_HELPER=0`, `PREFILL_CPU_SHARE=0`, `PREFILL_MMQ=1`, `PREFILL_TIMING=1`, `PREFILL_DUMP_R=…/W6ctl/r.bin` | absent (not asked) | 3,5,7,9,11,13,15 applied | — / 52.5 GiB avail |
| B2 | W6fold | 1 → 2 (engine died on the refusal) | 87d26778… (match) | 9d16742d… | B1 + `PF_DM_GROUP=1` | absent | applied | — |
| B3 | P4aC | 1, attached | 87d26778… (match) | 9d16742d… | `PREFILL_TIMING=1` only (served tuple: HELPER=1, CPU_SHARE=auto, MMQ=0) | absent | applied | — |
| B5 | W2off | 1, attached | 87d26778… (match) | 9d16742d… | `STATE_HASH=1`, `CKPT_REREAD=1`, `GEN_ANCHOR=0` | **present in argv** (`… --spec-min-p 0.5 --adapt-swaps 0 --max-context …`) | applied | — |
| B6 | W2on | 1, attached | 87d26778… (match) | 9d16742d… | B5 with `GEN_ANCHOR=1` | **present in argv** | applied | — |

Every boot's `identity.txt` carries the `engine sha256: … (want 87d26778…)` line with a match, the requested-knob
proof loop, and the `engine started:` argv. No boot was refused by `gb_boot.sh` (no exit 5).

## 2. Item 1 — the W6 re-run (the fixed cap, MMQ=1 helperoff)

### Acceptance (verbatim from the runbook §4.1, as it stood at this run)

> The runbook's §4.1 was amended on 2026-11-28 after this run, per the fold-review's N1
> (`review-tg-ab/review-foldfix.md` §1): the refusal match was re-pointed at the live `an expert of …` shape and
> A1.1 now accepts on completion, since the repaired binary splits over-cap groups instead of refusing. The quote
> below is the gate this run was judged by, and the FAIL stands as the record of the pre-repair binary.

> **A1.1 The fold runs.** Neither stage's log contains the refusal line … All 9 chunks complete; request 1
> finishes `finish=length`. **A1.2 Borrow falls by the predicted slots** … each delta within **±10 % of the
> prediction recomputed from the shipped cap**. **A1.3 CUDA1's wait copy falls proportionally** …
> ≤ 0.935 × B1's (median over chunks). **A1.4 Wall by ≥ half of that.** **A1.5 The DUMP_R bit check** …
> verdict in {`BIT-IDENTICAL`, `ASSOCIATION-ONLY`}, never `STRUCTURAL`.

### A1.1 — FAIL

The fold engaged (the boot line printed on **both** stages) and then refused at chunk 3:

```
strata prefill: P4a: Dm holds 36864 rows (one expert group's), each group folded into the output as its down product lands
strata serve: prefill: STRATA_PF_DM_GROUP=1: a group of 39840 rows passes the group-sized Dm's 36864 rows
```

The request returned **HTTP 400** after **chunks 1-3 of 9** (8 chunk lines = the tokens + MMQ pair on both
stages; the fold's dump holds one full chunk's 256 positions), no record was written, and the supervisor rolled
to generation 2. The refusal is the fail-closed path (0 faults: the engine refused rather than
overran). **The cap `T + 4*avg` = 36,864 is still 2,976 rows below what this shape's skew produces.**

### A1.2 — PASS (the boot-time allocation, which is measurable even though the fold dies)

| card | B1 borrow | B2 borrow | measured Δ | prediction (cap 36,864; dDm 1,300.2 MB; price from B1's own line) | rel. |
|---|---|---|---|---|---|
| CUDA0 | 4067 slots (7.52 GiB) | 3413 slots (6.31 GiB) | **−654** | 654.9 (price 1,938.8 KB/slot) | **−0.1 %** |
| CUDA1 | 3779 of 4174 (7.52 GiB) | 3175 of 4174 (6.31 GiB) | **−604** | 608.5 (price 2,086.6 KB/slot) | **−0.7 %** |

Both cards fall, both inside ±10 %. The runbook's 610-670 band was priced at 1.94/2.13 MB per slot; recomputing
from B1's own borrow line lands almost exactly on the measurement.

### A1.3 — not measurable

The fold died at chunk 3, so one wait-copy sample exists for B2 (`11,978 ms, 31.9 %` on its first full chunk)
against B1's nine (`15,720 / 16,723 / 16,503 / 15,894 / 16,324 / 15,719 / 16,271 / 15,694` ms per full chunk and
`13,954 ms` on the final 12,816-token chunk). A median-over-chunks test needs the fold to finish.

### A1.4 — not measurable

No completed request-1 wall for the fold (the leg returned 400). B1's is **575.04 s**.

### A1.5 — not measurable; the comparison is void, not a pass

`dump_cmp.py --d 10240` on `W6ctl/r.bin.30` vs `W6fold/r.bin.30`: `common=0 onlyA=201 onlyB=256` — the two
arms' dumps cover **disjoint** position sets (B1's file holds its final chunk, B2's an earlier chunk), so the
`BIT-IDENTICAL` verdict over an empty intersection is vacuous. **Not a pass.**

**Dump-scope finding (harness fact, independent of the fold):** the per-stage dump does not produce the
2,248-row/92 MB pair the runbook expects. `r.bin.0` is **never written** — the non-last stage `continue`s at the
hand-off before the dump block (`prefill.cpp:7234-7249` is reached only by the last stage) — and the last stage
opens `"wb"` whenever `c0 == 0`, which left **201 whole rows** (the final chunk, 12,816/64) rather than the
runbook's whole-corpus set. Tonight's control showed the same 8,234,568 B; the batch-4 per-stage suffix fixed the
*interleaving*, not the *coverage*.

## 3. Item 2 — the P4a FP16 arm (B4), dropped

Not run, per the dispatch and the oracle pre-commitment ("B4 dropped"). B3 was fired only as the served-tuple
control the runbook lists:

| B3 (P4aC, served tuple, no gates) | value |
|---|---|
| request-1 wall | **560.22 s** |
| judge line | `prompt 143893 tokens = 0 reused + 143893 read in 555974 ms (258.8 tok/s), 12 generated in 755 ms (15.9 tok/s), drafts accepted 7 of 9`, `finish=length` |
| borrow | CUDA0 4029 slots (7.45 GiB), CUDA1 3743 of 4174 (7.45 GiB) |
| faults / coldness | 0 / `0 reused` |

**The band:** the MMQ=1 helperoff control (B1, 575.04 s) is **2.6 % slower** than the served tuple (B3,
560.22 s) at the same corpus and cap — inside the 3 % ledger band, i.e. the helperoff arm is not distinguishable
from the served arm on wall at n = 1.

**Honest scope:** the FP16 fold is **inert on the served tuple** until the conversion follow-up; the fold's
borrow deltas reported in §2 are the **MMQ-path** numbers and say nothing about the FP16 path.

## 4. Item 3 — the W2 parity pair

### Acceptance (verbatim from the runbook §4.3)

> **A3.1 The mount-boundary hashes are equal at the same L** … must have the **same `L`** and **byte-identical**
> fields … Different `L` ⇒ the comparison is void. **A3.2 The anchored line reads ~20 fresh tokens** … B6's
> `read` ≤ 64 and B6's `reused` strictly greater than B5's by at least the reply's generated token count minus 64;
> B5 must reproduce the unanchored shape (read in the hundreds). **A3.3 No criterion is placed on answer text.**

| | B5 (W2off, anchor 0) | B6 (W2on, anchor 1) |
|---|---|---|
| req 1 cold | `143893 = 0 reused + 143893 read in 599815 ms (239.9 tok/s), 537 generated (23.3 tok/s)`, 356/536 drafts | `143893 = 0 reused + 143893 read in 567554 ms (253.5 tok/s), 638 generated (21.3 tok/s)`, 403/599 drafts |
| anchor line | none (`GEN_ANCHOR=0`) | `STRATA_GEN_ANCHOR: anchor at 144530 tokens (deepest was 143888: 642 tail tokens a continuation re-reads no more; pair captured) in 204.2 ms` |
| park | `disk park streamed 144429 tokens idle … anchor=143888 pair=143888` | `disk park streamed 144530 tokens idle … anchor=144530 pair=144530` |
| continuation | wall **54.13 s**; `144462 = 144429 reused + 33 read (5.5 tok/s), 32 generated (29.5 tok/s)` | wall **54.79 s**; `144563 = 144530 reused + 33 read (5.3 tok/s), 33 generated (31.6 tok/s)`, `finish=length` |
| `STATE_HASH at=mount` | **0 lines** | **0 lines** |
| `STATE_HASH at=end` | 3 lines, first `L=144429 gdn=005ac4f4… ple=cf0bcb0c… tail=bcdc1dbe… pooled=c06f6648… kv=ff05837a…` | 3 lines, first `L=144530 gdn=ed9897da… ple=4dc93149… tail=fad6fa7d… pooled=dc918fa4… kv=d8ee8ba5…` |

**A3.1 — not measurable.** Neither boot printed the mount-boundary hash. Both continuations were served by the
**disk tier** ("disk park streamed … tokens idle", then `reused`), and the batch-4 `print_state_hash(resume, "mount")`
calls sit inside the **RAM-restore** branch, immediately after `conversation cache: restored %lld tokens (live|checkpoint)`
(`generate.cpp:20238-20244`, and the second branch at `:20289`) — a line neither boot printed. This is exactly
runbook A3.4's named case; **the pair must be widened to print the mount hash on the disk-mount path** (one
addition), or run on a boot whose continuation restores from RAM.

**A3.2 — FAIL as stated, with a new datum.** Both arms' continuation reads **33** tokens:
- B6's read ≤ 64: **met** (33; tonight's anchored baseline was also 33).
- B5 must reproduce the unanchored hundreds: **not met** — 33, not ~535.
- B6 reused − B5 reused = **101**; the rule asks for at least reply-generated − 64 (**473** on B5's 537). **Not met.**

The reading: with **`--adapt-swaps 0`** in argv (the parity condition itself), the disk park publishes the
session through the reply's last committed window in **both** arms (B5's park at 144,429 ≈ 143,893 + 537), so the
anchor no longer decides the read count — it moves the park from the last commit boundary (143,888 + tail) to the
true end (144,530), a **101-token** coverage gain. Tonight's 33-vs-535 contrast did not reproduce because tonight's
runs lacked `--adapt-swaps 0`. **The anchor is not the discriminator at this tuple; the swap setting is.**

**A3.3** — honoured: the answer text was recorded but not compared, and the cross-path answer difference stays a
named confound.

## 5. Traffic during the window (operator on :8009, ~18:04)

**What happened:** the operator connected to `:8009` at ~18:04, during/after the W2on arm, and observed ~1 tok/s TG.

**Whether any leg was contaminated: no.**

| check | evidence |
|---|---|
| foreign requests in the W2on engine log | exactly **3** `prompt N tokens =` lines, all mine: 143,893 (cold), 144,563 (continuation), 144,613 (draft continuation) |
| when my legs landed | `W2on/records/GB-seam2.json` and the seam2 transcript both written **18:03:44** |
| when the boot died | engine log ends **18:05:03** with `expert-helper: channel closed` (my `gb_stop.sh` at 18:05:27) |
| other boots | B1, B3, W2off each show only their own request lines; B2 wrote none (refusal) |

So the operator's request arrived **after both W2on legs completed** and was cut off by the window's stop. No
hash, wall or token count in this report is affected. **The ~1 tok/s observation is an anecdote, not a data
point** — it had no controlled prompt, no wall measurement, and the engine was being torn down underneath it. It
is weak evidence about the W-env arm's interactive feel only, and must not be cited as a measurement.

## 6. Memory ledger (every leg; operator directive 2026-11-12)

| boot | leg | `max_rss_mib` | `min_avail_mib` | `max_swap_used_mib` | VRAM card3 / card2 / nvidia0 (MiB) | wall |
|---|---|---|---|---|---|---|
| B1 | dec144k prefill 16 | 36,935 | 10,145 | 3,668 | 16,244 / 16,343 / 7,313 | 575.04 s |
| B2 | dec144k prefill 16 | — (no record; refusal) | — | — | — | 400 |
| B3 | dec144k prefill 16 | 37,149 | 9,690 | 3,665 | 16,246 / 16,344 / 7,313 | 560.22 s |
| B5 | seam2 req1 + cont | 37,273 | 9,542 | 3,665 | 16,246 / 16,338 / 7,313 | 647.54 s + 54.13 s |
| B6 | seam2 req1 + cont | 37,241 | 8,763 | 3,810 | 16,245 / 16,338 / 7,313 | 622.88 s + 54.79 s |

No speed number in this report is stated without its memory row. (cards 2/3 are the Radeon VIIs, `nvidia0` the
3080 helper, `card4` the iGPU 487-488 MiB.)

## 7. Confounds

| # | confound | where it bites |
|---:|---|---|
| 1 | `STRATA_PREFILL_TIMING=1` on B1, B2, B3 | instrumentation is not free; all three carry it, so the B1-vs-B3 band is like-for-like but neither is a clean serving wall |
| 2 | the helperoff tuple is not prod-comparable | B1/B2 vs B3 changes helper, CPU share and MMQ together; only the B1↔B2 pair isolates the fold |
| 3 | n = 1 per arm | no repetition, no variance; every delta is a single observation |
| 4 | swap residue and page-cache state | `max_swap_used_mib` 3,665-3,810 across boots; `min_avail` 8,763-10,145 MiB because the engine held 36.9-37.3 GiB RSS |
| 5 | B1's request started with 284 MiB VRAM free | the engine's own warning ("below 512 MiB … decode falls to a few tok/s"); it did **not** stall this prefill, but it is a boot-state confound on B1's wall |
| 6 | the `T + 4*avg` cap is a heuristic, not a bound | now **proven** by this window: the shape's skew needs ≥ 39,840 rows against a 36,864 cap |
| 7 | cross-path answer differences (W2) | temperature 0 but not reproducible across prompt-cache paths; named, never a criterion |
| 8 | the operator's :8009 traffic at ~18:04 | after both W2on legs completed; no effect on any number here (§5) |

## 8. Not measured

- **B4 (the P4a FP16 arm)** — dropped; the FP16 fold is inert on the served tuple until the conversion follow-up.
- **A1.3 / A1.4** — the fold's wait-copy and wall deltas: the arm never completed a request.
- **A1.5** — the fold/control bit comparison: disjoint position sets, and the dump covers only the last stage's
  final chunk (see §2's dump-scope finding).
- **A3.1** — the mount-boundary hash: no `at=mount` line on the path both boots take (disk tier).
- **The fold's speed at prod shape** (helper on): only the helperoff variant was attempted, and it refused.
- **n > 1** for every arm; **the cross-path bit parity** (B2 fold vs a B4 fold — B4 dropped anyway).
- **`--short-read 160`** — excluded from this window by the routing; the operator's own call.

## 9. What each verdict decides (routing; no promotions)

| verdict | decides |
|---|---|
| **Item 1 FAIL — the cap still refuses** | the next step is **sub-ranging** (routing §1 item 1), **not a bigger constant**: the shape's skew needs ≥ 39,840 rows; the Dm-carve borrow math is now confirmed to 1 % on both cards, so the *sizing model* is right and only the *bound* is wrong. A constant large enough for dec144k would give back most of the 654/604-slot gain. |
| **Item 1 A1.2 PASS** | the fold's static memory win is real and priced correctly (1,938.8 / 2,086.6 KB per slot); any future cap proposal can be scored against these two numbers without a boot. |
| **Item 3 OPEN** | the W2 parity datum the operator's P1 flip needs **does not exist yet**. Two concrete gaps: (a) print `STATE_HASH at=mount` on the disk-mount branch; (b) re-measure the anchor contrast at a tuple where the unanchored path actually re-reads (without `--adapt-swaps 0`, or with a park that does not cover the tail). |
| **Item 3's new datum** | at the parity tuple, the **swap setting, not the anchor**, decides the read count (33 in both arms); the anchor's gain is 101 tokens of park coverage. This should be weighed before P1 is flipped on anchor grounds. |
| **all items** | nothing promotes. P1's flip, the cap's replacement, MMQ adoption and `--prefill` shapes remain the operator's. |

## 10. Harness deltas (declared, this window only)

| file | delta | sha256 after |
|---|---|---|
| `make_gates_config.py` | runbook **Delta 2** `--arg-insert FLAG VALUE` (asserts the flag absent, inserts after `--spec-min-p 0.5`, asserts `len+2`); **`--exe PATH`** (point at the isolated artifact, refuse a non-executable); **`GB_OUT`** output root; `--override` now covers the W6 arms' tuple changes (the base carries HELPER=1 / CPU_SHARE=auto / MMQ=0, so the runbook's "every knob is an add" held only for the timing/dump knobs) | `472bcaad…` (pre-window copy `9bb74303…` kept as `.pre-window`) |
| `gb_boot.sh` | `GB_OUT`; the want-sha string updated to `87d26778…` (gate 1.3) | `ad54cb6d…` |
| `gb_leg.sh` | `GB_OUT` | `111fdd1b…` |
| `gb_stop.sh`, `gb_restore_prod.sh`, `w2_seam2.py`, `dump_cmp.py` | **verbatim** (`b58a2e49`, `0357a5df`, `109ccae9`, `b99611cd`) | unchanged |

## 11. Phase 3 — prod restored and verified

| check | result |
|---|---|
| engine exe sha | `20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db` (**the promoted pin**) |
| helper exe sha | `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2` |
| `/health` | `{"status": "ok", "max_context": 262144, "model": "swift-1.5-ud-iq3xxs-managed", …, "loaded": true}` after ~110 s |
| one **real completion** | `POST /v1/chat/completions` → 12 completion tokens, `prompt 57`, `predicted_per_second 27.0`, `finish_reason=length` |
| supervisor | generation 1, state `attached` |
| pool | `/metrics`: `expert_slots 9125`, `expert_cache_mib 17882`, primary 4951 / 9390 MiB |
| non-finite | **0** lines in the prod engine log |
| faults | **0** `Memory access fault` / `no-retry page fault` / `the engine reported an error` |

Consoles: `logs/prod-restore-20261128-180628.console`, engine `logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261128-180649-3002565.log`.

## 12. Evidence index

```
bench/fault-va/out/combined-window-report-2026-11-28.md      # this report
bench/fault-va/out/combined-2026-11-28/
  preflight.txt                                              # the 12 gates, the D1 record, the pinned artifact
  build-batch4.sh, build-batch4.log                          # the isolated clean build
  <KEY>/<KEY>-config.json, identity.txt, engine-<KEY>.log, boot-<KEY>.console, records/
  arms/<KEY>-{boot,leg,seam2}.log                            # per-step transcripts
  tables/W6ctl-phases.txt, tables/W6fold-refusal.txt         # extracted tables
  aborted/                                                   # B1's first attempt, killed by a session restart (no record, truncated dump)
```

## 13. Reproduce

```sh
O=bench/fault-va/out/combined-2026-11-28; H=bench/fault-va/out/gates-bundle; EXE=/mnt/srcds/Strata-wt-batch4/build-906/strata
git worktree add --detach /mnt/srcds/Strata-wt-batch4 ef5c885ef08b8d1682da5a3ab2cd95d24c27d178
bash $O/build-batch4.sh                      # configure + ninja -j12; sha must be 87d26778…
bash $H/gb_stop.sh && bash /tmp/opencode/rpc-head/check-quiet.sh
cd $H && GB_OUT=$PWD/../combined-2026-11-28 python3 make_gates_config.py W6ctl  $O/W6ctl/W6ctl-config.json \
  --override STRATA_PREFILL_HELPER=0 --override STRATA_PREFILL_CPU_SHARE=0 --override STRATA_PREFILL_MMQ=1 \
  --exe $EXE STRATA_PREFILL_TIMING=1 STRATA_PREFILL_DUMP_R=$PWD/$O/W6ctl/r.bin      # …and the 4 other arms (see arms/*.log)
GB_OUT=$O bash $H/gb_boot.sh W6ctl $O/W6ctl/W6ctl-config.json STRATA_PREFILL_HELPER=0 STRATA_PREFILL_CPU_SHARE=0 \
  STRATA_PREFILL_MMQ=1 STRATA_PREFILL_TIMING=1 STRATA_PREFILL_DUMP_R=…/W6ctl/r.bin
GB_OUT=$O bash $H/gb_leg.sh  W6ctl $O/W6ctl/W6ctl-config.json prefill 16
python3 $H/dump_cmp.py $O/W6ctl/r.bin.30 $O/W6fold/r.bin.30 --d 10240     # void here: common=0
bash $H/gb_stop.sh;  rm -rf $O/<KEY>/cache                                # after every boot
# W2: boot W2off/W2on (--arg-insert --adapt-swaps 0), then
python3 $H/w2_seam2.py --elog … --hlog … --out $O/<KEY>/records --engine-pid $PID --prompt-file …dec144k… \
  --prompt-sha256 65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0 --reply-cap 1024 --cont-cap 64
bash $H/gb_restore_prod.sh                  # Phase 3: 20b86c87 + health + a real completion
```
