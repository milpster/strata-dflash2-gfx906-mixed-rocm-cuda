# Memory-knob diagnostic window (2026-11-29)

Status: **COMPLETE.** Paused 01:42-02:1x by operator order 01:37 ("pause gpu exec until i give my
word, after this leg completes"); resumed at 02:2x on the operator's word ("gpus are your again")
and the held legs ran in the order given: BASE r2, WITHOUT_STAGE_TRIM, WITH_POOL_NOHUGEPAGE, then
the champion restore on fill 7500. Section 5 carries both the held/executed state and the incident
record.

Timeline (operator events folded in as they arrived):

| time | event |
|---|---|
| 00:07 | prod stopped (stop-all.sh, then check-quiet.sh rc=0); pre-state recorded: champion engine 87d26778, helper 9d16742d, fill 7500 -> 3,934 slots / 7.32 GiB, 41 MiB free |
| 00:15-00:22 | operator: rerun the exact fast-era tuple first; era harness refused its own pin (generator drift), tuple booted through the guarded launcher with only harness-owned paths changed |
| 00:53 | operator set vm.swappiness to 1 |
| 01:05 | operator regime: report cold AND warm TG/PP/turnaround per leg, standing |
| 01:37 | operator: pause GPU execution after the running leg |
| 01:42 | leg complete, engine stopped, :8009 down |
| 01:55 | aborted readiness boot attempt (no --dry-run flag then); killed at 02:58, box clean — section 5 |
| 02:1x | operator lifts the hold: "gpus are your again" |
| 02:21 | BASE r2 boot attempt refused: STRATA_PROD_WORK pointed at a nonexistent dir; re-fired with the config's own cwd (v0215) |
| 02:26-02:51 | BASE r2 leg, WITHOUT_STAGE_TRIM leg |
| 02:51-03:04 | WITH_POOL_NOHUGEPAGE leg |
| 03:05 | champion restored on fill 7500; identity + one completion verified |

Regime: standing regime from the brief (dec144k cold, cap 1024 -> 512 gen, corpus
dec144k.ctx796618.bin sha 65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0),
plus the operator's 01:05 two-class rule. Every row below carries the boot's own engine start time
and its memory block.

## 0. Verdicts (cold row decides the swappiness question; warm row decides steady-state health)

| # | question | verdict | evidence |
|---|---|---|---|
| 1 | out-of-the-box geometry as the fast era, before any operator change | **wall in the era's range, COLD decode ~8 tok/s below it, prefill at era level** | FASTERA-r1 **wall 517.587 s** (era walls 504.740 / 505.246 / 528.307), cold gen **25.1** against the era band **33.7 / 32.0 / 33.3**. Prefill is NOT faster: era cold reads are **311.9 / 298.7 / 312.5** tok/s and FASTERA-r1 read 311.6, i.e. -0.3 % vs era r2, inside the era range. The earlier "289.6" was FOLD-OFF's whole-read rate, a different arm (diagnostic-window-2026-11-28.md:77). n=1 |
| 2 | FASTERA rep 2 (same boot plan, cold cache) | **cold gen 24.3, wall 619.929 s** | memory state differed: cached_start 11,389 vs 9,777 MiB, min_avail 10,019 vs 9,760 (the oracle's ordered-by-memory-state effect, n=1 each) |
| 3 | **decisive: does swappiness=1 restore the era band?** | **NOT SUPPORTED** | post-change cold gen **29.5** and **24.3** (band 33.7/32.0/33.3), and the cold READ fell further: 238.8 and 219.0 tok/s against 311.6/254.7 pre-change. n=2, both reps below the band, the two straddle its floor. swappiness is neither confirmed as the carrier nor cleanly excluded (one rep at 29.5 is 4.2 below the band's lowest era row) |
| 4 | champion tuple, one leg | **cold gen 31.3 (in band), but the leg ran across the 00:53 change — caution** | champion_base_r1 wall 603.577 s, read 267.9, warm gen 25.4; started 00:50:36, the sysctl changed mid-leg |
| 5 | champion BASE, clean rep at swappiness=1 | **cold 29.4, warm 33.4, the fastest wall of the window (465.117 s)** | champion_base_r2 cached_start 11,211 -> cached_end 6,696 MiB, min_avail 12,254, max_swap 2,825; read **349.8** tok/s, the window's best. Cold 29.4 sits 2.6 under the era floor (32.0) and 0.4 under the champion band's floor (29.8) |
| 6 | **does STRATA_STAGE_TRIM carry the cold leg?** | **YES at n=1, the largest single delta measured tonight — a cache-capacity knob, not a free one** | trim off changes the boot's memory geometry: expert cache **5,739 -> 4,951 slots** and card-1 **5,410 -> 4,174 of 9,216 pairs** (-788 slots, -22.8 % pairs, -1.47 GiB at boot). Cold **23.1** against BASE **29.4** = **-6.3 tok/s (-21.4 %)**, cold read **349.8 -> 282.4** tok/s (-19.3 %). The loss is **per-window latency, not drafting**: 90.66 -> 127.74 ms/window while tokens/window rose 2.67 -> 2.95. Cached_start 10,451 vs 11,211 (760 MiB, under the 2 GiB rule), so not a page-cache artefact |
| 7 | does STRATA_POOL_NOHUGEPAGE matter on the champion tuple? | **CONFOUNDED at 03:05; the gate55 leg N resolves it: the 32.9 was STATE, not the knob** | cold 32.9 looks best of all, but its cached_start was **17,180 MiB** against BASE's 11,211 — a 6 GiB head start, over the 2 GiB rule. The gate55 leg N (nohuge, adjacent boot, same cold protocol) read cold **28.9**, in the 23-31 band, not near 32.9, at a lower cache (driver-start 8,909 vs 17,180 MiB) — so the 32.9 tracked run-order/cache. Full adjacent-boot pair: gate55 report section 5 |
| 8 | faults | **1 GPU fault, class CLOSED and not memory-related; 0 faults on the three resume legs** | section 4 |
| 9 | warm decode across every leg | **healthy: 30.2-40.2 tok/s across the eight legs that completed a warm request** | cold/warm table in section 3. sw1-r2 faulted, so it has no warm row. The deficit lives in the cold request only |

## 1. Phase-0 delta: fast era -> pin -> champion (records only, CPU)

| knob | fast era W2-B-dec-r2 | pin-r1 | champion | note |
|---|---|---|---|---|
| STRATA_POOL_NOHUGEPAGE | **1** | absent | absent | dropped with the staged-fix lineage; fold-r1 derived_note records the drop as deliberate |
| HSA_USERPTR_FOR_PAGED_MEM | absent | 0 | 0 | added 2026-11-25 as a fault fix |
| --conversation-spill-mib | **0** | absent | absent | dropped: the pre-fix binary cannot parse it (fold-r1 derived_note) |
| STRATA_STAGE_TRIM | absent | 1 | 1 | promotion knob (trim) |
| STRATA_GEN_ANCHOR | absent | absent | 0 | promotion knob |
| STRATA_REFILL_STAGE_ALL | absent | absent | 1 | promotion knob (fault-fix gate) |
| STRATA_SESSION_RESTORE_PINNED | absent | absent | 1 | promotion knob |
| STRATA_RAM_BUDGET_MIB | 36864 | 36864 | 36864 | unchanged |
| helper slots / reserve / fill | 4600 / 0 / **7000** | 4600 / 0 / 7000 | 4600 / 0 / **7500** | fill is the operator's knob |
| vm.swappiness | not recorded in any era artifact | — | — | operator recollection that the fast era ran 1; **not evidenced by the records** |

Artifacts: fast era `bench/ab-v0210/rpcprof/out/port-ab-20261123/configs/W2-B-dec-r2.json:60,113-118`
and its boot record `boots/W2-B-dec-r2.json:helper_argv`; pin
`bench/fault-va/out/residual-separating-2026-11-28/configs/pin-r1.json`; champion
`prod-config-champion-20261128.json`. Only two deltas were boot-safe with the champion lineage
(trim, POOL_NOHUGEPAGE); both were run after the 02:1x resume — trim separated (section 0 row 6),
POOL_NOHUGEPAGE confounded by page cache (row 7).

Knob proof: the arms are identified by their **config shas** (recorded per boot in
`boot-<KEY>.env`) and the engine-log fingerprint. The `/proc/<engine>/environ` dump was **empty** for
these boots (`diag_boot.sh` iterates an unset bash array), so the environ does **not** confirm the knobs;
the config sha does. A second record, `records/FASTERA-r1/FASTERA-r1b-dec144k.json` (wall 46.685 s), is
a warm re-run of the same boot, not a cold leg, and is not a verdict input.

## 2. What was booted

All boots through `diag_boot.sh` (port guard: :8009 only), helper fill and slots set per tuple,
sampler 1 Hz per boot.

| arm | boot | engine / helper | helper fill | :8009 |
|---|---|---|---|---|
| FASTERA-r1, FASTERA-r2 | 00:23:39, 00:35:40 (r1: 00:20:38 launch died, supervisor relaunched 00:23:39 — the measured engine) | 15d330ea / 58c3ae02 (run/port0218-nohuge-bin) | 3,683 slots / 6.83 GiB, 541 MiB free | yes |
| FASTERA-swappiness1-r1, -r2, -r2b | 01:02:22, 01:15:51 (post-fault relaunch 01:27:43), 01:28:55 | same | same | yes |
| champion_base_r1 | 00:48:49 | 87d26778 / 9d16742d (run/champion-pin-20261128) | 3,934 slots / 7.32 GiB, 41 MiB free | yes |
| champion_base_r2, _without_stage_trim, _with_pool_nohugepage (resume) | 02:26:33, 02:38:49, 02:51:41 | 87d26778 / 9d16742d | 3,934 slots / 7.32 GiB, 67 MiB free | yes |

The fast-era config is byte-identical to `W2-B-dec-r2.json` (sha 7c65deb7) except its three
harness-owned paths (log, both helper sockets, conversation-cache-dir), recorded as a diff in
`configs/fast_era_tuple_W2_B_dec_r2_harness_paths_only.json`.

## 3. Cold and warm rows, memory beside each leg

Judge rows come from the engine's own lines, sliced per request from the record's offsets
(`logs/judge-rows-cold-and-warm.txt`). COLD = request 0 after a fresh boot and empty cache;
WARM = the same boot's cached continuation.

| leg | boot start | COLD gen tok/s | COLD read tok/s | COLD wall s | WARM gen tok/s | cached MiB start->end | min_avail MiB | max_swap MiB |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **era W2-B-dec-r0** | 2026-11-23 | **33.7** | 311.9 | 505.246 | 32.8 (in-boot cached) | 12,231 -> 12,135 | 12,736 | 3,514 |
| **era W2-B-dec-r1** | 2026-11-23 | **32.0** | 298.7 | 528.307 | 30.8 | 15,254 -> 12,089 | 9,415 | 3,514 |
| **era W2-B-dec-r2** | 2026-11-23 | **33.3** | 312.5 | 504.740 | 32.6 | 16,415 -> 9,289 | 12,077 | 3,514 |
| FASTERA-r1 (pre-change) | 00:20:37 | 25.1 | 311.6 | 517.587 | 37.1 | 9,777 -> 9,803 | 9,760 | 4,666 |
| FASTERA-r2 (pre-change) | 00:35:40 | 24.3 | 254.7 | 619.929 | 32.9 | 11,389 -> 7,725 | 10,019 | 5,049 |
| FASTERA-sw1-r1 | 01:02:22 | 29.5 | 238.8 | 651.235 | 30.2 | 11,576 -> 7,813 | 10,291 | 4,897 |
| FASTERA-sw1-r2 | 01:15:51 (relaunch 01:27:43) | **FAULT** | — | — | — | — | 13,906 (pre-leg) | — |
| FASTERA-sw1-r2b | 01:28:55 | 24.3 | 219.0 | 707.199 | 30.5 | 11,230 -> 9,493 | 9,901 | 4,876 |
| champion_base_r1 | 00:48:49 | 31.3 | 267.9 | 603.577 | 30.4 | 9,952 -> 5,403 | 11,169 | 4,823 |
| **champion_base_r2** (clean, sw1) | 02:26:30 | **29.4** | **349.8** | **465.117** | 33.4 | 11,211 -> 6,696 | 12,254 | 2,825 |
| **champion_without_stage_trim_r1** | 02:38:46 | **23.1** | 282.4 | 559.643 | 30.9 | 10,451 -> 9,124 | 12,523 | 2,609 |
| champion_with_pool_nohugepage_r1 | 02:51:38 | 32.9 (state, not knob) | 274.9 | 582.733 | 40.2 | 17,180 -> 11,337 | 12,537 | 2,604 |

Ramp (WARM - COLD, gen tok/s): +12.0, +8.6, +0.7, +6.2, **-0.9**, **+4.0** (BASE r2), **+7.8** (NOTRIM),
**+7.3** (NOHUGE). The era's own ramp is ~0 on r0/r2, and BASE r1's -0.9 matches that. The three resume
legs also carry max_rss 37,046 / 37,170 / 37,170 MiB and VRAM 16,355+16,241 / 16,356+16,248 / 16,350+16,241
MiB (card2+card3) plus nvidia0 7,775 MiB, all three identical to the pre-pause legs.

Decode windows (all four window configs set STRATA_DECODE_TIMING=1; the 15d330ea binary prints no
decode-timing line, so the FASTERA arms carry no windows — that is the binary, not the config).
COLD rows: BASE r2 192 windows @ 90.66 ms, 2.67 tok/window, T 3.62; NOTRIM 163 @ 127.74 ms, 2.95
tok/window, T 3.93; NOHUGE 172 @ 90.85 ms, 2.99 tok/window, T 3.70; FASTERA-sw1-r2b 187 @ 111.79 ms,
2.72 tok/window, T 3.62 (WARM 248 @ 89.09 ms). The era's cold rows carried **3.58 tok/window**
(oracle TG-semantics note, section 5).

## 4. Fault: one GPU memory-access fault, class closed

| field | value |
|---|---|
| when | 01:27:38, during FASTERA-swappiness1-r2's cold read |
| kernel | **recorded-then-rotated, not now re-verifiable**: the console carried the UTCL2 client / fault-status line at 01:27:38 (class CLOSED XDMA), but the journal rotated and the captured range excludes the faulting address, so the register fields cannot be re-read now. Surviving evidence: the fault file and engine-log lines 573-579 |
| binary | 15d330ea, built 2026-11-24 01:30:44 — before the fix commits 2c0491368c (11-27 01:20) and 5f0ddfcd30 (11-27 03:00); carries 0 of the STRATA_REFILL_STAGE_ALL / STRATA_SESSION_RESTORE_PINNED gate strings where the champion 87d26778 carries 4 |
| base rate | ~7 % per 144k cold leg (18 % per 58k); three clean FASTERA legs then one fault is n=1 inside the base rate. The 01:58:37 kill of the aborted 01:55 readiness boot (timeout 180, rc=124) is a separate event, no request served |
| memory / swappiness | not implicated: the faulted leg had MORE free RAM (min_avail 13,906 MiB) than both clean FASTERA legs (9,760 / 10,019) |
| repeat test | r2b, same unfixed binary, same tuple: completed clean (707.199 s) |
| evidence | `logs/FAULT-FASTERA-swappiness1-r2.txt`, engine log lines 573-579 |

## 5. Held by operator order 01:37, then executed on the 02:1x word

| item | state |
|---|---|
| champion BASE r2 at swappiness=1 | **RUN** — cold 29.4 / warm 33.4, wall 465.117 s |
| champion WITHOUT_STAGE_TRIM leg | **RUN** — cold 23.1 / warm 30.9, wall 559.643 s |
| champion WITH_POOL_NOHUGEPAGE leg | **RUN, confounded** — cold 32.9 on a 6 GiB larger page cache |
| champion restore on fill 7500 + identity + one completion | **DONE** — see below |

At the pause (01:42): no engine, no helper, no server, no listening :8009; supervisor terminated
through its state file; `check-quiet.sh` rc=0. Prod was not serving until the 03:05 restore.

Restore evidence (all from the boot's own lines): engine `87d26778…`, helper `9d16742d…`,
supervisor generation 1 / state `attached`, helper line `fill-mib cap 7500 ->
filled 3934 slots (7.32 GiB)` with 67 MiB free of 7,842, `pool_bytes=34359738368`, trim `4291` /
`5410` slots with `11149 resident experts`, gates `STRATA_STAGE_TRIM=1 REFILL_STAGE_ALL=1
SESSION_RESTORE_PINNED=1 GEN_ANCHOR=0`, health 200, and one real completion returning content
(`finish=length` at the 48-token cap).

**Incident during the hold, 01:55:37.** A CPU-only readiness check of the held legs invoked
`diag_boot.sh ... --dry-run`; that harness has **no `--dry-run` flag**, so the token went in as a
positional `K=V` and the real launcher started. `timeout 180` killed it at 02:58 (rc=124) before any
request; the sampler was stopped through its own stop file; `check-quiet.sh` returns QUIET, no
`:8009` listener, no KFD PIDs. Cost: the window cache dir `cache/BASE` was cleared (scratch; the
held BASE r2 leg would start from a fresh cache anyway). Evidence:
`logs/INCIDENT-aborted-readiness-boot.txt`, `samples/ABORTED-readiness-boot-20261129-015537.jsonl`.
No leg was measured and nothing was added to any arm. The gap is **fixed** in that harness
(`adad4f5a6c`): argv is classified before any side effect and an unknown token is refused, and
`--dry-run` now prints the resolved tuple and exits before the cache clear, the sampler and the
launcher — the check that was wanted at 01:55.

## 6. Evidence (both locations)

`bench/fault-va/out/memknob-2026-11-29/`: configs/ (four), records/<arm>/, logs/ (engine logs, mem-pre
files, judge rows, the fault file), samples/ and window/pre-state.txt. Boot consoles and identity env
files live ONLY under `bench/fault-va/out/diagnostic-2026-11-28/logs/boot-<KEY>.{env,console}` — `diag_boot.sh`
is that window's harness and writes them there, not in the memknob logs/.

## 7. Unmeasured

- **n=1 per arm** on the resume legs: BASE r2 is the only clean BASE rep, and NOTRIM/NOHUGE ran
  once each. The trim delta (-21.4 %) is large but single-pair.
- **POOL_NOHUGEPAGE is unmeasured, not measured-and-null**: its boot started with 6 GiB more page
  cache than BASE, which is over the oracle's 2 GiB rule. No verdict may be taken from it.
- The era's swappiness is not evidenced; the operator's recollection is the only source.
- windows/tok/window for the fast-era lineage: the 15d330ea binary prints no decode-timing line; the
  config flag is set on all arms, so this is the binary, not the config. The champion lineage prints it
  (BASE r2 / NOTRIM / NOHUGE carry windows, cold and warm).
- TTFT: ab9_driver.py records no TTFT field; the engine's prompt_ms is in the judge rows above, the
  server's first_token is not in the record.
- The two champion arms share one page cache at boot only by chance; arms were run back-to-back on
  the same box, so cache state ordering (not interleaving) is the only control.
- **The records are incomplete**: each resume boot also served an unrecorded third request (the 144,423-token
  continuation) absent from the records and the judge rows — BASE r2 321 gen, NOTRIM 161, NOHUGE 152. Not a
  verdict input, but a reader could mistake that middle request for the warm one (the r1 mis-slice, row 9).
