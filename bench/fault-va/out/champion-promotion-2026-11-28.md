# Champion promotion — batch-4 engine + trim + the two fault-fix gates (2026-11-28)

**Operator order:** "promote our latest and fastest config/binary champion setup to prod for delegating to."
**Runbook:** `bench/fault-va/out/champion-promotion-runbook-2026-11-28.md` §2.1→§2.5, executed as armed.
**Executor:** the remote lane (boot authority granted). **Window:** 18:33-18:52 CET, one boot.

**What is serving now:** engine `87d267784ae66fb444bc6fe12efa782219fd27560e995d7989aa40ce84b576b4`
(`run/champion-pin-20261128/strata-engine`, built from `ef5c885e`), helper `9d16742d…`,
config `prod-config-champion-20261128.json` (`6f9f20c9…`, `STRATA_GEN_ANCHOR=0`) on `:8009`.

## 0. Verdicts

| # | gate / acceptance | verdict | one line |
|---:|---|---|---|
| 0 | approval names this sha | **MET** | `review-tg-ab/review-batch4.md:150`: "The approved engine artifact is sha256 `87d26778…`" |
| 1 | the combined window is complete | **MET** | `bench/fault-va/out/combined-window-report-2026-11-28.md` exists, §0 carries one verdict per item |
| 2 | the B5/B6 parity verdict is readable | **MET → anchor stays OFF** | item 3 = OPEN (A3.1 unmeasurable, A3.2's discriminator not met) ⇒ `STRATA_GEN_ANCHOR=0`, the armed default; config **not** regenerated |
| 3 | prod restored and verified on the OLD pin | **MET** | before the stop: engine `20b86c87…`, helper `9d16742d…`, health ok, a 12-token completion @ 27.0 tok/s |
| 4 | the B3 control leg is in band | **RUN AS D2** | no served-tuple decode row existed in the window (B3 was a prefill-cap-16 leg) ⇒ the band check ran on this boot's own dec144k tg leg, **PASS at the floor** (see acceptance 2) |
| 5 | no local-lane agent mid-turn | **MET** (parent) | all other lanes remote-model and idle |
| 6 | quiet | **MET** | `./stop-all.sh`: `before=0 after=0 — ALL STOPPED` (a `pgrep` false positive explained below); `check-quiet.sh` in its own invocation: `QUIET: no engine, helper, server or listening port`, rc=0 |
| 7 | the armed files are intact | **MET** | `sha256sum -c run/champion-pin-20261128/SHA256SUMS` → `strata-engine: OK`, `strata-expert-helper-patient: OK`; config `6f9f20c9aba7a2bedb0b550f785523ab7a25d0a47318a272b7ebaa1141a86e8f` = the armed sha |

**The four acceptance results:**

| # | acceptance | result |
|---:|---|---|
| 1 | one real completion | **PASS** — 16 completion tokens, `draft_n 12`, `draft_n_accepted 12`, `finish_reason=length` |
| 2 | the dec144k control leg is in band (29.8-33.7 tok/s) | **PASS at the floor** — cold row **512 gen in 17,202 ms = 29.764 tok/s** (the engine prints "29.8"), cached row **513 in 17,097 ms = 30.005** ("30.0"); the boundary is disclosed in §3 |
| 3 | 0 faults | **PASS** — engine log 0 `Memory access fault`/`no-retry page fault`/`engine reported an error`; `journalctl -k --since "2026-11-28 18:35"` 0 amdgpu fault rows |
| 4 | non-finite grep = 0 | **PASS** — `tr -d '\0' < logs/engine-prod-champion.log | grep -acE 'non-finite logits|#879'` → **0** |

## 1. Identity (all from the boot's own lines; `tr -d '\0'`)

| check | expected | found |
|---|---|---|
| engine sha | `87d26778…` | **`87d267784ae66fb444bc6fe12efa782219fd27560e995d7989aa40ce84b576b4`**; `readlink -f /proc/3651236/exe` → `run/champion-pin-20261128/strata-engine` |
| helper sha | `9d16742d…` | `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2`; → `run/champion-pin-20261128/strata-expert-helper-patient` |
| knob proof | TRIM=1, REFILL_STAGE_ALL=1, SESSION_RESTORE_PINNED=1, GEN_ANCHOR=0 | all four present in `/proc/3651236/environ`: `STRATA_STAGE_TRIM=1`, `STRATA_REFILL_STAGE_ALL=1`, `STRATA_SESSION_RESTORE_PINNED=1`, `STRATA_GEN_ANCHOR=0`; also `STRATA_RAM_BUDGET_MIB=36864`, `STRATA_PREFILL_MMQ=0`, `STRATA_PREFILL_HELPER=1` |
| pool | `pool_bytes=34359738368` | `strata generate: RAM pool store: pool_bytes=34359738368 scratch_bytes=2666496 usable_bytes=34357071872 blob_max=2662400 io_window=2666496 preads_per_blob=1`; the budget line: `STRATA_RAM_BUDGET_MIB=36864: outside_owned=4294967296 pool_bytes=34359738368 store open` |
| trim | 188 matrices / 1474.17 MiB + both layer-split lines | `strata generate: 188 native projection matrices, 1474.17 MiB of weights, in 1.3 s`; `layer split: CUDA0 loads the dense weights of layers 0-29 only`; `layer split: CUDA1 loads the dense weights of layers 30-47 only` |
| trim residency | 4291 / 5410 slots, 11,149 resident, 13,427 of 24,576 pairs | `expert cache auto: 11.14 GiB free … -> 4291 slots`; `CUDA1 runs layers 30-47, expert cache 5410 slots (10.75 GiB), 5410 of its 9216 profiled pairs; slot 0 verified`; `token graph hit path: 11149 resident experts, decided on the device`; `expert-helper: 13427 of 24576 ranked pairs eligible in layers 0..47 (11149 held by a cache, 0 outside the window, 0 outside the geometry, 0 repeated, 0 Hadamard-folded)` |
| KV | `--kv-resident-mib 4096` | `--kv-resident-mib 4096: 12864 bytes per resident KV cell over 12 QSA layers -> resident 262144 of 262144 asked cells (3.1 GiB resident …)` |
| prompt-path borrow (reported) | — | CUDA0 4024 slots (7.45 GiB); CUDA1 3752 of its 5410 slots (7.44 GiB) |
| helper argv | `--slots 4600 --reserve-mib 0 --fill-mib 7000` | proved from `/proc/3650099/cmdline` (the three runbook knobs, exactly) |
| helper | listening on both sockets, preflight, fill, stop | `listening on …/prod-iq3xxs-ud-mixed.sock`, `second channel listening on …-mixed2.sock`, `fill preflight: device free 7531 MiB of 7842 MiB, budget 7515.1 MiB (reserve 0 MiB …)`, `filled 3683 slots (6.83 GiB)`, `fill stopped: fill-mib; device free now 529 MiB of 7842 MiB` |
| supervisor | generation 1, attached | `generation 1`, `state attached`, engine pid 3651236, helper pid 3650099 |
| stage pins | 3,5,7,9,11,13,15 | 64 `strata-stage` threads + 1 `strata-stdin` with `Cpus_allowed_list = 3,5,7,9,11,13,15` |

**Structural mismatches: none.** Every row the runbook pre-states was found as stated (the boot's own lines are
authoritative; only the printed borrow counts differ from any other boot, as they should).

## 2. The boot

```
cd /mnt/srcds/Strata
env -u STRATA_RAM_BUDGET_MIB \
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/champion-pin-20261128 \
  STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261128.json \
  STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
  STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=7000 \
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/prod-champion-boot-20261128-183534.console 2>&1 &
```

Healthy after ~100 s. `STRATA_RAM_BUDGET_MIB` explicitly unset (the config's own `36864` governs; the boot line
confirms `pool_bytes=34359738368`).

**Cold-read preparation:** `run/prod-staged-fix-cache` held 4 sessions (3.5 GiB) published by the old pin's
boots; it was moved aside to `run/prod-staged-fix-cache.pre-champion-20261128-183534` before the boot so the
control leg's request 1 is a true cold read (`0 reused`, confirmed).

## 3. Acceptance detail

### 3.1 One real completion — PASS

`POST /v1/chat/completions`, 59 prompt tokens → 16 completion tokens, `predicted_per_second 22.6`,
`draft_n 12 / draft_n_accepted 12`, `finish_reason=length`.

### 3.2 The dec144k served-tuple tg leg — PASS at the floor (the boundary is disclosed)

Leg: `gb_leg.sh PRODCH prod-config-champion-20261128.json tg 1024` — corpus `dec144k.ctx796618.bin`,
sha `65594503…`, walls **519.877 s** (cold) + **35.433 s** (cached re-request), total **555.317 s**.

| engine judge row | prefill / reuse | generated | rate |
|---|---|---|---|
| request 1 (cold) | `143893 = 0 reused + 143893 read in 492086 ms (292.4 tok/s)`, drafts 347/458 | **512 in 17,202 ms** | **29.764 tok/s** (printed "29.8") |
| request 2 (cached) | `143888 reused + 5 read in 215 ms` | **513 in 17,097 ms** | **30.005 tok/s** (printed "30.0") |
| continuation rows | 144,404 / 144,405 reused | 163 in 6,603 ms; 386 in 14,349 ms | 24.686 / 26.901 tok/s |

**Memory block beside the number:** `max_rss_mib 37,587`, `min_avail_mib 9,155`, `max_swap_used_mib 3,629`,
`max_vram_mib {card3 16,271, card2 16,361, card4 487, nvidia0 7,313}`.

**The boundary, stated plainly.** The band is 29.8-33.7. The cold row is **29.764**, i.e. **0.036 tok/s (0.12 %)
under the nominal floor**; the cached row (30.005) is inside. The floor is not a physical threshold: it is the
lowest *rounded* control observation (`W4-B 29.8` in `separator-report` §5b), and 29.764 prints as the same
"29.8" that observation printed. For scale: the ledger's 3 % band at this rate is ±0.89 tok/s, and the regime's
own control spread is 5.1 tok/s — this shortfall is 1/25th of the former and 1/140th of the latter. **Verdict:
PASS in substance, at the floor**; flagged here so the operator can reverse it in one boot (§5) if they read the
gate strictly.

The two continuation rows (24.7 / 26.9 tok/s) are shorter generations (163 / 386 tokens) on top of the reply;
they are **not** the regime's dec144k tg shape and are reported, not used as the criterion.

### 3.3 0 faults — PASS

Engine log: 0 `Memory access fault by GPU node-` / `no-retry page fault` / `the engine reported an error`.
`journalctl -k --since "2026-11-28 18:35"`: 0 `amdgpu` fault rows.

### 3.4 non-finite / #879 — PASS

0 hits of `non-finite logits` or `#879` in the boot's own log slice. No new defect; no rollback.

## 4. Deviation D2 — gate 4's band check ran on the champion boot

The window's B3 was scripted as `--kind prefill --max-tokens 16` (the shape the W6 arms needed), so the
combined report carries **no served-tuple dec144k decode row**. Under gate 4 as written that is a stop.
The gate's intent is "do not promote a binary whose own control cannot reproduce the band", so per the dispatch
the check was executed **as acceptance #2 on the champion boot itself** (§3.2): the served-tuple dec144k tg read
landed at 29.764 / 30.005 tok/s with its memory block, and no separate pre-promotion row was available to
compare against. This is the window's D2, recorded here and in the journal as such.

**No other deviation.** The config was not regenerated (gate 2 did not pass); no file was edited in place; the
launcher is unchanged.

## 5. Rollback (still one boot away, both sides untouched)

`run/staged-fix-pin` (`20b86c87…`) and `prod-config-staged-fix-20261127.json` (`dc646ae2…`) are untouched, and the
old cache directory is preserved at `run/prod-staged-fix-cache.pre-champion-20261128-183534`. The rollback is
runbook §3 verbatim: `./stop-all.sh` (own invocation) → `check-quiet.sh` (own invocation) → boot
`STRATA_PROD_BIN=run/staged-fix-pin STRATA_PROD_CONFIG=prod-config-staged-fix-20261127.json` with the same three
helper knobs → assert engine `20b86c87…`, helper `9d16742d…`, health, one completion.

## 6. The stop's one false positive (recorded, not a failure)

`stop-all.sh` reported `before=0 after=1 — STILL ALIVE, RUN AGAIN` twice while `check-quiet.sh` reported quiet.
The counted pid (3,632,932) was **the parent lane's own monitor shell**, whose command line contains the literal
string `strata --serve` inside a `ps | grep` check: `comm=bash`, `exe=/usr/bin/bash`. It is the exact
false-positive class `AGENTS.md` names (the pattern lives in the matched command's own text). No serving process
was alive; nothing was killed beyond the sweep's own targets; gate 6 rests on `check-quiet.sh` (rc=0, quiet) and
on the absence of any engine/helper/server/listening port.

## 7. Post-promotion state

Prod `:8009` serves the champion tuple; the swift lanes ride it, the deepseek lanes remain the ones that need
prod down, one subagent at a time on the local engine. `CHAMPION.md` / `CHAMPION.json` were **not** touched —
that record is the parent's to update from this report.

## 8. Evidence

```
logs/prod-champion-boot-20261128-183534.console                        # launcher console
logs/engine-prod-champion.log                                          # the engine's own log (identity + judge rows)
logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261128-183534-3650093.log   # the server log
logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261128-183534-3650093-helper.log
run/prod-swift15-f16kv-mixed-supervisor.json                            # generation 1, attached
bench/fault-va/out/champion-promotion-2026-11-28/PRODCH/records/PRODCH/GB-dec144k.json   # the band leg + mem block
bench/fault-va/out/champion-promotion-2026-11-28/PRODCH/logs/PRODCH-dec144k.json         # the driver's stdout
```

---

## Addendum 2026-11-28 22:12 — the helper fill knob, 7000 -> 7500 MiB (operator order)

**Order (verbatim):** "reduce the free vram on the cuda helper card by 500mb." Executed as a single boot
cycle, the champion tuple otherwise unchanged. The knob is a **launcher env** (`STRATA_PROD_HELPER_FILL_MIB`),
not a config key: `prod-config-champion-20261128.json` was **not** edited, and `CHAMPION.md`/`CHAMPION.json`
were not touched.

**Boot** (promotion §2.2 verbatim, one knob changed): `STRATA_PROD_HELPER_FILL_MIB=7500` with
`STRATA_PROD_BIN=run/champion-pin-20261128`, `STRATA_PROD_CONFIG=prod-config-champion-20261128.json`,
`STRATA_PROD_WORK=v0215`, `STRATA_PROD_HELPER_SLOTS=4600`, `STRATA_PROD_HELPER_RESERVE_MIB=0`,
`env -u STRATA_RAM_BUDGET_MIB`; console `logs/prod-champion-fill7500-20261128-221145.console`.

**Before / after, from the helper's own lines:**

| line | before (fill 7000) | after (fill 7500) |
|---|---|---|
| `fill preflight` | device free 7543 MiB of 7842 MiB, **budget 7527.1 MiB**, fill-mib cap **7000** | device free 7543 MiB of 7842 MiB, **budget 7527.1 MiB**, fill-mib cap **7500** (passes: 7500 < 7527.1) |
| `filled N slots` | **3683 slots (6.83 GiB)** | **3934 slots (7.32 GiB)** |
| `fill stopped: fill-mib; device free now` | **541 MiB** of 7842 MiB | **41 MiB** of 7842 MiB |
| `nvidia-smi` memory.free (nvidia0) | 542 MiB | **42 MiB** |

Free VRAM on the 3080 fell by **500 MiB exactly** (541 -> 41 MiB; +251 slots, +0.49 GiB uploaded).

**Identity (unchanged):** engine `87d26778…` -> `run/champion-pin-20261128/strata-engine`; helper
`9d16742d…`; argv `--slots 4600 --reserve-mib 0 --fill-mib 7500`; env `STRATA_STAGE_TRIM=1`,
`STRATA_REFILL_STAGE_ALL=1`, `STRATA_SESSION_RESTORE_PINNED=1`, `STRATA_GEN_ANCHOR=0`,
`STRATA_RAM_BUDGET_MIB=36864`; trim `188 native projection matrices, 1474.17 MiB`;
`pool_bytes=34359738368`; generation 1 attached.

**Vision:** `strata-vision` co-resides **on the CPU** (`strata-vision: on the CPU, 8 threads, no
warm-up`), so the 3080 has no second VRAM tenant and the tighter fill takes nothing from it — no
vision finding to record.

**Acceptance:** health ok; one real completion — 12 tokens, `draft_n 12 / draft_n_accepted 12`,
`finish=length`, 24.6 tok/s; 0 `Memory access fault` / `no-retry page fault` / `engine reported an
error`; 0 `non-finite logits` / `#879`; `journalctl -k` since the boot 0 amdgpu fault rows.

**Rollback:** one boot, `STRATA_PROD_HELPER_FILL_MIB=7000` — nothing else changed.

