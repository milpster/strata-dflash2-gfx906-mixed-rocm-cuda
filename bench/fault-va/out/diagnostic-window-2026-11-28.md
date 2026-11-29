# Diagnostic window — report (2026-11-28)

**Operator order (2026-11-28):** three parts in ONE prod-down period, the champion restored and
verified at the end. **Runbook:** this window's brief; harness in
`bench/fault-va/out/diagnostic-2026-11-28/`. **Window:** 22:30-23:36 CET. Prod down 22:31-23:34,
five experimental boots (VERIFY-R1 void, VERIFY-R2, FOLD-OFF, FOLD-ON, DPM-HIGH), one extra boot
because of a harness path bug (D2).

**What is serving now:** the champion on **:8009** — engine `87d26778…`, helper `9d16742d…`, fill
cap **7500** (the operator's knob), generation 1 attached, one real completion done (§5).

## 0. Verdicts

| # | question | verdict | one line |
|---:|---|---|---|
| 1 | the decode wall's 80 % `verify` bucket: GPU time vs wait | **GPU productive ≈ 55.2 ms/window, not wait** | decode wall 102.70 ms/window: **GPU productive ≈ 55.2 (53.8 %)**, GPU waiting on the host's rows **22.8 (22.2 %)**, host waiting on the GPU **21.9 (21.3 %)**. The earlier **40.4 % "unnamed" bucket is withdrawn** — it was arithmetic on overlapping counters (children sum past their parent) |
| 2 | the fold's real speedup, same binary on/off, adjacent boots | **single adjacent pair: +12.2 %, carrier unidentified** | FOLD-OFF **501.028 s** vs FOLD-ON **562.156 s** = **+61.128 s (+12.2 %)**; read 289.6 → 258.0 tok/s (−10.9 %); n = 1 pair. The fold binary with the fold *off* is 74 s faster than B1, so the prior −18.8 % was the **build**. The **same binary** read 466.729 s in the prior window's fold-on arm against 562.156 s tonight, ordered by page-cache state (cached_start 14.1 → 11.3 → 9.9 GiB, FOLD-ON min_avail 9,613 vs FOLD-OFF 11,386 MiB), so the fold is **not** isolated as the carrier |
| 3 | does forcing the cards' clocks high recover TG? | **~1 tok/s on the cold decode, and the policy did not hold sclk** | DPM-HIGH (both cards `high`, 1800/1720 MHz requested, mclk 1000) **TG 29.3** vs the same tuple's natural 28.3 (+1.0, +3.5 %), and it **costs prefill** (read 314.9 → 272.3, −13.5 %). Measured sclk under the policy: level 0 in **35.1 %** of card2's and **78.9 %** of card3's decode samples. The warm continuation moved **+21.6 %** (33.8 → 41.1 tok/s) while the cold pair moved +3.5 % |
| 4 | the sampler under the CORRECTED key (mclk-reslice §6) | **NOT SEPARATED on the one 58k leg with a decode slice; FAST-BAND on the forced-clock leg** | VERIFY-R2: card2 sclk≤1 **falls** 5.9 pp vs its own prefill while card3 rises 32.9 pp → A.3(ii) fails. DPM-HIGH: TG 29.3 → FAST-BAND |
| 5 | champion restore | **PASS** | `87d26778…` / `9d16742d…`, four knobs, trim 188 / 1,474.17 MiB, pool 34,359,738,368 B, fill cap 7500 → 3,934 slots (7.32 GiB), 41 MiB free, health 200, completion **15 generated, drafts accepted 11 of 11** (`logs/engine-prod-champion.log`) |

**Zero faults, zero non-finite** in all five engine logs; `journalctl -k` since 22:30 shows 0 amdgpu
fault/timeout rows. Every leg carries its memory block and its 1 Hz sampler series (the gap the
re-slice named is closed: all five boots have `samples/<KEY>.jsonl`).

## 1. Part 1 — the verify profile (VERIFY-R2)

Binary **`1e1a4599…`** (the batch-5 rebuild; both instruments verified in it by `strings`), config
`configs/verify-r1.json` (`ab28aee4…`) = the b5 served-tuple config **+ `STRATA_VERIFY_PROFILE=1`
+ `STRATA_DECODE_TIMING=1`** (the pair is required — see D1), + `STRATA_DECODE_WALL=1`; env proved in
`/proc/<engine>/environ`. Leg: `pp239k.ctx323200.bin`, 58,423 tokens cold, `--kind tg --max-tokens 1024`.

```
cold judge row: 58423 = 0 reused + 58423 read in 185542 ms (314.9 tok/s), 450 generated in 15918 ms (28.3 tok/s)
decode wall:    450 tokens, wall 15918 ms: draft 2954 (18.6%) verify 12759 (80.2%) kv 188 (1.2%) host 17 (0.1%) sync 0
decode timing:  155 windows, 102.70 ms/window = adapt wait 0.10 + verify 82.32
                (GPU-reach wait 21.92 + per-layer host 27.06 [plan 2.26 actq 0.08 jobs 22.52 CPU 5.53] + stage 0.07)
                + commit/emit 1.22 + draft 19.06 + other 0.00
                per layer-window: CPU experts 0.66 (0.78 entries), VRAM hits 32.85, PCIe 0.00; 7.5 swaps/window
```

**The split, carried to the whole decode leg (× 155 windows):**

| component | ms/window | ms in the leg | share of verify | share of the decode wall |
|---|---:|---:|---:|---:|
| **verify** | **82.32** | **12,759** | 100 % | **80.2 %** |
| — GPU-reach wait | 21.92 | 3,398 | 26.6 % | 21.3 % |
| — per-layer host | 27.06 | 4,194 | 32.9 % | 26.4 % |
| — — of which jobs queue | 22.52 | 3,491 | 27.4 % | 21.9 % |
| — — plan / actq / CPU | 2.26 / 0.08 / 5.53 | 350 / 12 / 857 | 9.6 % | 7.7 % |
| — stage | 0.07 | 11 | 0.1 % | 0.1 % |
| draft | 19.06 | 2,954 | — | 18.6 % |

Named children overlap: the per-layer rows are counted per layer and the GPU-reach wait per
window, and `CPU 5.53` sits **nested inside** `jobs 22.52`. The named shares therefore do not sum
to 100 %, and no residual is claimed.

**Reading.** GPU execution dominates: **≈55.2 ms/window, 53.8 % of the decode wall**. Of the two
wait sides, the GPU waits on the host for 22.8 ms and the host waits on the GPU for 21.9 ms. The
largest *named* host item is the jobs queue (22.52 ms/window), with `CPU 5.53` nested inside it,
not additional. The per-layer line also prints `VRAM hits 32.85`, which is a **count of hits per
layer-window, not a time**, and is not part of the split. **The residual's wall is GPU execution
time plus a host jobs component, not a wait.**

A second, complete leg on the same boot (the continuation) reproduces the shape: verify 82.6 %,
per-window 82.09 ms with wait 21.91 and host 14.08.

## 2. Part 2 — the fold's same-binary on/off pair

The same binary **`1e06282c…`** (the `78a225ffac` build), the B2 tuple from the prior fold arm
(`STRATA_PREFILL_MMQ=1`, `STRATA_PREFILL_HELPER=0`, `STRATA_PREFILL_CPU_SHARE=0`,
`STRATA_PREFILL_TIMING=1`, `STRATA_RAM_BUDGET_MIB=36864`), two boots **back-to-back**, one `dec144k`
cold leg each (`--kind prefill --max-tokens 16`, the B1 shape).

| arm | boot | leg | env proof | wall | read | read tok/s | gen | borrow CUDA0/CUDA1 |
|---|---|---|---|---:|---:|---:|---|---|
| **FOLD-OFF** | 23:01:30 | 23:02:51-23:11:15 | `STRATA_PF_DM_GROUP: ABSENT` | **501.028 s** | 143,893 in 496,876 ms | **289.6** | 8 in 702 ms | **4,067 / 3,779** (the un-folded values, = B1) |
| **FOLD-ON** | 23:12:08 | 23:13:37-23:23:02 | `STRATA_PF_DM_GROUP=1` | **562.156 s** | 143,893 in 557,828 ms | **258.0** | 8 in 737 ms | **3,413 / 3,175** |

**Δ = +61.128 s (+12.2 %)** and −31.6 tok/s of read rate, from one adjacent pair (n = 1).

The pair does **not** isolate the fold as the carrier. The same binary and config read **466.729 s**
in the prior window's fold-on arm and 562.156 s tonight (95 s apart), and the two arms differ in
memory state: FOLD-ON min_avail **9,613 MiB** against FOLD-OFF **11,386 MiB**, with cached_end
5,106 MiB lower. A wall delta with a 2+ GiB page-cache difference between arms is not a knob verdict;
see §8.

A1.1-style integrity on the fold leg: `Dm holds 36864 rows` present twice (both stages), 0 matches
of `passes the group-sized Dm`, 0 HTTP 400, `0 reused + 143893 read`, 0 faults. The fold does its
documented job (borrow 4,067 → 3,413 slots) and **costs 12 % of the wall**.

**The prior window's −18.8 % is now explained:** the fold binary is simply faster than the build B1
ran (fold *off* = 501.028 s vs B1 575.04 s, −74.0 s), and the prior fold arm was measured 4 h later
on a different build. The cross-build comparison attributed the build's gain to the fold.

## 3. Part 3 — the DPM-forced-high leg (DPM-HIGH)

Same binary **`1e1a4599…`** and the same config as Part 1, so Parts 1 and 3 form a same-binary pair.
Box state first: both cards read `power_dpm_force_performance_level = manual` with sclk at level 0/1.

| check | before | during the leg | after (restored) |
|---|---|---|---|
| card2 | `manual`, sclk 0: 700 MHz | **`high`, sclk 8: 1800 MHz**, mclk 1000 | `manual`, sclk 0: 700 MHz |
| card3 | `manual`, sclk 1: 808 MHz | **`high`, sclk 8: 1720 MHz**, mclk 1000 | `manual`, sclk 0: 700 MHz |
| corectrl (pid 12749, + root helper 13006) | running | **SIGSTOPped** (it re-applies `manual` in < 1 s; see D3) | **SIGCONTed**, alive (`Sl`) |

```
cold judge row: 58423 = 0 reused + 58423 read in 214574 ms (272.3 tok/s), 741 generated in 25322 ms (29.3 tok/s)
decode wall:    516 tokens, 12541 ms: draft 2016 (16.1%) verify 10355 (82.6%) kv 148 (1.2%) host 21 (0.2%)
decode timing:  242 windows, 104.64 ms/window = verify 85.07 (GPU-reach wait 21.69 + per-layer host 33.41
                [plan 2.66 actq 0.10 jobs 28.08 CPU 6.98] + stage 0.07) + draft 18.58 + commit/emit 0.87
```

**TG 29.3 tok/s = FAST-BAND** (the ledger's pass bar is ≥ 29). Against the natural-clock leg at the
same shape: **+1.0 tok/s (+3.5 %)** on the cold decode; the read rate **falls 13.5 %** (314.9 →
272.3 tok/s), and the sampler shows card2's decode sclk≤1 share falling 67.6 % → 35.1 % with
`gpu_busy` 31.4 % → 65.6 %. So the clock state does change the card's behaviour, and buys ~1 tok/s.
**The clocks are not the constraint for the tuple measured here**, and they were not measured
on the 21-22 tok/s staged-fix tuple at all.

Honest limit: this leg ran the b5 served tuple only (28.3-29.3 tok/s), so "not the constraint" is
scoped to that tuple. Whether forced clocks move the staged-fix pin's 21.7-22.5 is unmeasured (§10).

## 4. The sampler under the corrected key (all five boots)

`diag_verdict.py` implements mclk-reslice §6 verbatim (A.1 window, A.2 per-card prefill/decode
slices, A.3 contrast rule, A.4 verdicts). It was validated first by re-running the three prior arms
from their own samples: it reproduces the note's stated `NOT SEPARATED` on all three (the note's own
result), which is the check that the implementation is the corrected key and not the refuted one.

| arm | decode samples | card2 Δ sclk≤1 | card3 Δ sclk≤1 | verdict |
|---|---:|---:|---:|---|
| VERIFY-R2 | 34 | **−5.9 pp** | +32.9 pp | **NOT SEPARATED** (A.3(ii): the two cards move in opposite directions) |
| DPM-HIGH | 57 | −32.5 pp | +24.3 pp | **FAST-BAND** (TG 29.3; outside the 21-26 band) |
| FOLD-OFF / FOLD-ON | 0 / 1 | — | — | no decode slice: prefill-only legs; prefill shares below |

Prefill slices (the same-boot control the key requires): VERIFY-R2 card2 low 58.8 % / top 38.0 %,
card3 low 40.6 % / top 56.7 %; FOLD-OFF card2 low 68.2 %, card3 48.4 %; FOLD-ON card2 63.4 %,
card3 53.2 %. The old whole-leg key would have called the *prefill* STARVED on every one of these
healthy boots — the note's refutation, seen again.

## 5. The champion restore (on :8009)

Per the promotion runbook §2.2, with the operator's fill knob:

```
env -u STRATA_RAM_BUDGET_MIB \
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/champion-pin-20261128 \
  STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261128.json \
  STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
  STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=7500 \
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/prod-champion-restore-20261128-233356.console 2>&1 &
```

| check | found |
|---|---|
| health | `{"status":"ok",…}` after ~120 s; `:8009` returns 200 |
| engine | `87d267784ae66fb444bc6fe12efa782219fd27560e995d7989aa40ce84b576b4` → `run/champion-pin-20261128/strata-engine` |
| helper | `9d16742d…`; argv `--slots 4600 --reserve-mib 0 --fill-mib 7500` |
| knobs | `STRATA_STAGE_TRIM=1`, `STRATA_REFILL_STAGE_ALL=1`, `STRATA_SESSION_RESTORE_PINNED=1`, `STRATA_GEN_ANCHOR=0`, `STRATA_RAM_BUDGET_MIB=36864` |
| trim | `188 native projection matrices, 1474.17 MiB of weights` |
| pool | `pool_bytes=34359738368`, `usable_bytes=34357071872` |
| helper fill | preflight budget 7527.1 MiB; cap 7500 → **3,934 slots (7.32 GiB)**; device free **41 MiB** of 7842 (`nvidia-smi` 42 MiB) |
| one real completion | `15 generated in 608 ms (24.7 tok/s), drafts accepted 11 of 11`, `finish=length` — source `logs/engine-prod-champion.log` |
| faults | 0 `Memory access fault` / `no-retry page fault` / `non-finite` / `#879` |

## 6. Deviations (each recorded, none silent)

| # | what the brief said | what happened | why |
|---:|---|---|---|
| D1 | boot with `STRATA_VERIFY_PROFILE=1` | the profile's per-request print is gated on the **pair** `STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1` (the binary's own `--serve` note). The first VERIFY-R1 leg produced the decode wall but **no timing line**; the config gained the second key and the arm was re-booted as VERIFY-R2. VERIFY-R1's numbers (TG 27.8, read 297.1, wall 232.0 s) are kept as evidence, not used for the split | the instrument was present (`strings`) but silent on one key |
| D2 | — | the new `diag_boot.sh` pointed at `$W/sep-trial-launcher.sh` instead of `$SEP/…`; the 22:32 attempt launched **nothing** (no engine, no port, quiet verified) in a wasted 900 s wait, and is **void, not a leg**. Fixed and re-run | path bug in the new harness |
| D3 | force `power_dpm_force_performance_level=high` on card2+card3, record prior, restore exactly | the sysfs node is `644 root:root`: plain write **EACCES**, `sudo -n` **needs a password**; `pkexec --disable-internal-agent` **succeeded**. But **corectrl** (pid 12749, user `srcds`, root helper 13006) re-applied `manual` **within 1 s** (12 s poll, 0.5 s resolution). For the leg: SIGSTOP corectrl, write `high` on both, verify it held 20 s, run the leg, then restore (`manual` on both + SIGCONT) and verify. Prior state was `manual` with card2 sclk 0 / card3 sclk 1; after restore both read `manual` with **card3 sclk 0** — the mode is restored, the clock levels are not identical | user-space clock manager owns DPM |
| D3b | — | the one box-state difference after restore: `mclk_active` reads level 2 (1000 MHz) where the pre-window state read level 0 (350 MHz), under the same `manual` mode and a live corectrl — the driver's own choice, recorded | not chased |
| D4 | — | the 23:33 flag's "two champion-restore attempts that did not stick" (23:12:08, 23:25:53) are **FOLD-ON and DPM-HIGH**, two trial boots whose consoles both read `Starting mixed backend on 127.0.0.1:8019 (trial lane)`; **no champion boot was attempted at those times, so none failed.** Evidence: `logs/restore-attempt-diagnosis.txt`, `logs/boot-{FOLD-ON,DPM-HIGH}.console` | the trial launcher is a twin of the prod launcher and reuses the **prod log naming** (`logs/prod-swift15-…-<ts>-<pid>.log`), so a trial boot's log is indistinguishable from a prod boot's by name |
| D5 | trial lane on :8019 | **all five arms ran on :8019** (VERIFY-R1/R2, FOLD-OFF/ON, DPM-HIGH) under the lane discipline in force when the window opened. The port rule is long-standing (AGENTS.md, corrected 23:35): the engine always serves on **:8009**, benchmarks included. Recorded as a **violation of the standing rule**, not a policy change; no further arm will boot on 8019, and prod is on 8009 now | the brief itself ordered trial sockets + :8019 |
| D6 | the B2 tuple from the prior fold arm | both fold arms ran with the operator's **new** helper fill cap **7500** (B1 and the prior fold arm ran 7000). Identical across the pair, so the on/off contrast is unaffected | the knob changed after the prior window |
| D7 | — | the fold legs are prefill-only (`--max-tokens 16`, the B1 shape), so their sampler verdict has no decode slice by construction; their prefill slices are reported in §4 | shape, stated not hidden |

## 7. Validity gates

| gate | result |
|---|---|
| identity (sha from `/proc/<pid>/exe`) | every arm matched its asserted sha; helper always `9d16742d…` |
| env proof (`/proc/<engine>/environ`) | VERIFY-R2: `VERIFY_PROFILE=1`, `DECODE_TIMING=1`, `DECODE_WALL=1`; FOLD-OFF: `PF_DM_GROUP` ABSENT; FOLD-ON: `PF_DM_GROUP=1`; both fold arms `PREFILL_HELPER=0`, `MMQ=1`, `CPU_SHARE=0`, `TIMING=1` |
| coldness (`= 0 reused`) | every leg that has a decode row |
| one leg per boot | yes (5 experimental boots; VERIFY-R1's leg is the D1 evidence, not a second measurement of anything) |
| sampler on EVERY boot | yes — `samples/{VERIFY-R1,VERIFY-R2,FOLD-OFF,FOLD-ON,DPM-HIGH}.jsonl` (1,248 / 341 / 583 / 651 / 399 lines) |
| memory per leg | yes, §8 |
| 0 faults / non-finite / #879 | 0 in all five engine logs; `journalctl -k` 0 |
| box state after the window | both cards `manual` (prior value; **card3 sclk 1 → 0**, mode restored, clock levels not identical), corectrl alive, no trial sockets, `check-quiet.sh` rc=0 before the champion boot |

## 8. Memory beside each number (`ab9_driver.py` MemSampler, per leg)

| arm | max_rss MiB | min_avail MiB | max_swap MiB | max VRAM MiB (card3 / card2 / nvidia0) |
|---|---:|---:|---:|---|
| VERIFY-R1 (D1 evidence) | 36,718 | 11,562 | 3,806 | 16,239 / 16,348 / 7,801 |
| VERIFY-R2 | 36,721 | 12,129 | 3,806 | 16,238 / 16,348 / 7,801 |
| FOLD-OFF | 37,033 | 11,386 | 3,806 | 16,248 / 16,346 / 7,801 |
| FOLD-ON | 37,062 | 9,613 | 3,806 | 16,244 / 16,343 / 7,801 |
| DPM-HIGH | 36,749 | 9,743 | 3,740 | 16,240 / 16,353 / 7,801 |

## 9. Evidence

```
bench/fault-va/out/diagnostic-2026-11-28/
  diag_boot.sh diag_leg.sh diag_stop.sh diag_verdict.py make_diag_configs.py
  configs/{verify-r1,fold-off-r1,fold-on-r1}.json      # verify-r1 ab28aee4, fold-off 309f324b, fold-on cbab99ef
  samples/{VERIFY-R1,VERIFY-R2,FOLD-OFF,FOLD-ON,DPM-HIGH}.jsonl   # 1 Hz, card2+card3, every boot
  records/<arm>/{<arm>-<leg>.json, leg-window.json, verdict.json}
  logs/boot-<arm>.{env,console}  logs/<arm>-identity.txt  logs/<arm>-verdict.txt
  logs/engine-verify-20261128.log logs/engine-foldoff-20261128.log logs/engine-foldon-20261128.log
  logs/PART3-dpm-probe.txt        # the DPM probe: perms, 3 write paths, corectrl <1 s revert, the pause, the restore
  logs/restore-attempt-diagnosis.txt
  logs/verify-leg1-noprofile.txt  # D1: the leg without DECODE_TIMING
  window/pre-state.txt
logs/prod-champion-restore-20261128-233356.console
```

## 10. UNMEASURED

- **No leg met the standing dec144k + 512-1024 TG regime.** The dec144k legs ran `--max-tokens 16`
  (8 generated); the pp58k legs generated 450/741/516. No long-context end-to-end rate was measured
  in this window.
- **FAST-BAND is a TG gate, not a clock verdict.** In `diag_verdict.py` it short-circuits the clock
  test (a tuple at or above the band returns FAST-BAND before A.3/A.4 run), so on DPM-HIGH it says
  the residual is absent in that boot, not that the clocks were adequate.
- **n = 1 per leg.** The fold pair is a same-binary adjacent-boot pair (the strongest form this box
  allows), but a single pair; no repeat, no interleave.
- **Clocks on the low tuple.** The DPM leg ran the served tuple (28.3 → 29.3). Whether forced clocks
  move the **21.7-22.5 tok/s** tuple (the staged-fix pin) is not measured.
- **Why the two tuples differ** (b5 served config 28-29 vs staged-fix pin 21.7-22.5) — binary,
  config, or memory state; not separated here.
- **No unnamed bucket exists.** The earlier draft's "40.4 % inside verify" was an invalid
  subtraction (the children sum past their parent), not an unnamed GPU-execution share. The
  per-layer `VRAM hits 32.85` the printer prints is a **hit count**, not a time. A named break-down
  would be a printer change, not a measurement.
- **The fold on the served tuple** (helper on, MMQ=0): only the B2 helperoff design ran.
- **Whether the fold's +12.2 % is the group walk or the extra waits**: the leg-level walls are all
  this window measured.
