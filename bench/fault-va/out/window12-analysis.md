# Window 12 analysis — staged fill (read/prefill speed), `--guard off`

Run stamp `20261127-163000`, 2026-11-27 16:27:07 → 17:18:07. Engine sha256
`20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db`.
Config: `--guard off`, no `STRATA_REFILL_BLOCKING` (default staged path), 4 boots x 3 cold
reads, corpora seeds 1730–1732, 323,200-byte (58.4k token) reads, `--max-tokens 16`.

**Status: COMPLETE, 4/4 boots clean.** Harness exit 0 on all four boots, no lost tails, no
failed boots, no unknown boots.

## What is verified, and from what

| claim | value | source |
| --- | --- | --- |
| boots / reads | 4 / 12 | `validation/20261127-163000.json` (`reads_requested` 3, `failed_boots` []) |
| kernel fault lines | 0 in every boot | each boot log: `reads fired: 3; guard lines: 0; kernel fault lines: 0` |
| cold reads | 12/12 `0 reused` | judge line in each boot's own engine log |
| per-boot read means | 243.5 / 269.0 / 286.4 / 255.2 tok/s | json boots[].read_tps_mean |
| per-leg min avail (pooled) | 8,237 MiB | records, lowest of 12 legs |
| per-leg max swap (pooled) | 5,714 MiB | records, highest of 12 legs |
| max RSS (pooled) | 37,396 MiB | records, highest of 12 legs |

Judge lines, quoted verbatim from each boot's own engine log (the per-stamp
`ptrguard-W8-A-pp-r0-20261127-<stamp>.engine.log`, not the shared, overwritten
`W8-A-pp-r0.engine.log` that the record's `elog` field names):

- boot 1 (`162708`): 286.5 / 228.8 / 215.2 tok/s, each `0 reused`
- boot 2 (`164055`): 295.1 / 253.5 / 258.4 tok/s, each `0 reused`
- boot 3 (`165322`): 320.3 / 282.6 / 256.4 tok/s, each `0 reused`
- boot 4 (`170504`): 295.2 / 250.4 / 219.9 tok/s, each `0 reused`

## Table — this window beside the direct-copy control

Memory columns are **per-leg driver fields only**. Idle `/proc/meminfo` readings are not used
anywhere here: an idle reading is taken with no engine holding the pool, so it is not comparable
to a per-leg value.

| boot | W12 reads | W12 fault lines | W12 tok/s | W12 min avail MiB | W12 max swap MiB | W12 max RSS MiB | CTRL tok/s | CTRL min avail | CTRL max swap | CTRL max RSS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 0 | 243.5 | 8,345 | 3,588 | 36,780 | 204.9 | 11,946 | 2,785 | 36,802 |
| 2 | 3 | 0 | 269.0 | 8,237 | 5,714 | 37,325 | 236.1 | 11,945 | 2,784 | 36,737 |
| 3 | 3 | 0 | 286.4 | 8,716 | 5,066 | 36,827 | 204.4 | 11,915 | 2,783 | 36,818 |
| 4 | 3 | 0 | 255.2 | 9,194 | 4,995 | 37,396 | 205.6 | 11,550 | 2,782 | 36,923 |
| **pooled** | 12 | 0 | **263.5** | **8,237** | **5,714** | **37,396** | **212.7** | **11,550** | **2,785** | **36,923** |

Per-leg `min_avail_mib` span, W12: 8,237–10,742 across 12 legs. Control: 11,550–12,080 across
its 11 fired reads (10 records; boot 2's read 2 faulted before writing one).

Per-card VRAM, per boot (MiB):

| boot | card2 | card3 | card4 | nvidia0 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 16,340 | 16,241 | 463 | 7,301 |
| 2 | 16,340 | 16,241 | 502 | 7,636 |
| 3 | 16,340 | 16,241 | 460 | 7,301 |
| 4 | 16,344 | 16,245 | 470 | 7,301 |
| CTRL b1–b4 | 16,367 / 16,352 / 16,367 / 16,367 | 16,294 / 16,274 / 16,294 / 16,294 | 390 | 7,301 |

The 3080 (nvidia0) reads 7,636 on boot 2 only; every other boot and the control read 7,301.

## Per-position check (the only fair pass-to-pass comparison)

Read position dominates speed in both windows (later reads in a boot are slower), so the whole
"pooled mean" is not a like-for-like figure on its own.

| position | W12 mean tok/s | spread | CTRL mean tok/s | spread | W12 vs CTRL |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (seed 1730) | 299.3 | 286.5–320.3 | 239.4 | 236.1–242.0 | +25.0 % |
| 2 (seed 1731) | 253.8 | 228.8–282.6 | 194.5 | 192.8–196.4 | +30.5 % |
| 3 (seed 1732) | 237.5 | 215.2–258.4 | 179.8 | 179.2–180.5 | +32.1 % |

The +25.0 / +30.5 / +32.1 % figures are **descriptive only**: they are not a causal effect of the
staged path, because the clocks are unproven and the builds differ (see Verdict).

At every position the two windows' ranges are disjoint, and so are the per-boot means: W12's
lowest boot (243.5) is above the control's highest (236.1). Within-window per-read spread is
large (W12 sd 31.5 tok/s on a 263.5 mean, 12 %; boot means span 42.9 tok/s), so the *ordering*
is robust but a precise effect size is not.

## Verdict

**This window is a clean descriptive recovery, not a measured speedup of the fix.** On paper the
staged path reads 58.4k tokens at 263.5 tok/s against 212.7 tok/s for the guard-off direct-copy
control, and every position-matched read of the 12 is faster than every control read at that
position. That ordering is consistent across all four boots, so it is very unlikely to be
per-read noise. It is still **not evidence that staged fill is faster**, because nothing here
holds a second factor fixed:

- **Different engine build.** Control sha `083942f6…`, this window `20b86c87…`. The delta is
  "staged fill plus whatever else changed between those builds", not staged fill on its own.
- **Different day and box state.** Control ran 2026-11-26 21:24–22:30; this window 2026-11-27
  16:27–17:18, on a box with a live desktop: `prereq0` snapshots record non-engine RSS
  9.78 → 8.25 → 7.18 → 7.02 GiB and loadavg 1.56/2.36/5.61 → 4.55/6.65/6.9 across the four
  boots. No `prereq0` snapshot exists for the control window, so its box state is unevidenced.
- **Clock regime is not provable from any artefact.** No file written by either window records
  sclk/mclk, and no engine log line mentions clocks (`grep -iE 'clock|sclk|mclk'` on this
  window's engine log: no match). "Same clocks" is a claim about the launcher's environment, not
  something the records can confirm. Treat the two windows as *unverified* on clocks.
- **Memory columns are not comparable.** Every W12 leg ran with 2.4–3.8 GiB less available
  system memory than any control leg (8.2–10.7 GiB vs 11.6–12.1 GiB) and with 1.1–2.9 GiB more
  swap in use (3.1–5.7 GiB vs 2.78–2.79 GiB). Two contributors are plausible but both are
  **unmeasured here**: the staged path's own host-side copies, and ~7–9.8 GiB of resident
  non-engine desktop RSS recorded in this window's `prereq0` snapshots. This window does not
  attribute any share of the 2.4–3.8 GiB gap to either, and no decomposition is claimed; the
  earlier phrase "part path cost, part desktop" is withdrawn as an unsupported allocation.
  Peak RSS is nearly identical (37.4 vs 36.9 GiB), and per-card VRAM is within 30 MiB on cards
  2/3, so the difference is in host memory headroom, not model placement.
  Within W12, availability and speed correlate (Pearson r = 0.76 over 9 legs), i.e. the legs
  with the most headroom were fastest — the direction of the confound argues *against* the
  faster window being handicapped by memory.
- **The extra host copy is not bounded here.** At an assumed 10 GB/s a 10 GB read costs about
  1.7 s. That is an estimate for orientation only; this window does not establish any upper
  bound on the copy cost, and not "< 1 %".

So: staged fill **completed cleanly and did not regress**, and it measured faster under
different build/day/memory conditions. A causal "faster" or "free" claim needs an **interleaved
A/B** — staged and direct copy alternating boot-by-boot on the same build, same clocks, same box
state — which has not been run.

## Caveats and flags

1. **Fault denominator, no cross-regime pooling.** 0 faults / 12 reads in this window is one
   regime (guard off, staged path, engine `20b86c87…`). The control's 1/11 is a different
   regime (guard off, direct copy, engine `083942f6…`); W11's `2016…`/0/12 a third. These are
   never pooled. No cumulative "N clean reads" is asserted across windows, and no independence
   probability is computed from within-boot reads: reads in one boot share a pool, a cache state
   and a warm-up, so they are correlated, not independent draws.
2. **Control's 212.7 is itself biased upward.** Its boot 2 faulted at read 2 and contributed a
   single position-1 read (236.1), which pulls the mean of boot means up. Clean-control-boot
   pooled mean is 204.96; per-read mean over its 10 good reads is 208.07. The position table
   above is the fairer reference. The brief's 212.7 is quoted for continuity, not because it is
   the best control figure.
3. **Decode was short (EOS/budget), 12/12 reads.** `--max-tokens 16` but every read generated 8
   tokens, except boot 1 read 3 and boot 4 read 3 which generated 12. Decode throughput
   (10.9–20.8 tok/s) is therefore not usable for TG pricing; the prefill figure is unaffected.
4. **Boot 1 and boot 3 differ by 43 tok/s** (243.5 vs 286.4) on identical corpora. That is real
   boot-to-boot variation on this box, not a corpus effect, and it is why a single pooled mean
   should not be read as a precise number.
5. **Box-state change inside the window:** availability rose 44.91 → 50.11 GiB and non-engine
   RSS fell 9.78 → 7.02 GiB between boot 1 and boot 4, and swap in use rose 2.82 → 4.96 GiB.
   The window was not state-stationary; gate `failures` were empty at every boot.
6. **`ENGINE-PIN.txt` carries a broken line and must not be quoted.** Line 98 reads
   `box: MemAvailable 45982 MiB, swap used -193723 MiB, loadavg 1.44`. The negative swap is an
   arithmetic error in the launch record (parent's awk read `SwapTotal`/`SwapFree` in the wrong
   order), not a measurement. Nothing in this note uses it.
7. **A record's `elog` path is a trap.** Records point at the shared
   `logs/W8-A-pp-r0.engine.log`, which the last boot overwrites; slicing it with an earlier
   boot's `elog_start/end` returns the *last* boot's judge lines. Per-read judge evidence is
   taken from the per-stamp `ptrguard-…-<stamp>.engine.log` files instead. Anyone re-deriving
   these numbers must use the per-stamp file.
8. **W11 (`20261127-142500`, 190.6 tok/s, 6,552 / 4,170 / 37,410) is not a third arm here.**
   It is a different engine sha and a different memory regime (6,552 MiB min avail). It is cited
   only to show the box's spread across the day; it is not compared with W12.

## Evidence

- Summary: `bench/fault-va/out/diag/validation/20261127-163000.{md,json}` (written 17:18)
- Run log: `bench/fault-va/out/diag/logs/validate-w12-20261127-163000.log`
- Boot logs: `bench/fault-va/out/diag/logs/validate-20261127-163000-boot{1,2,3,4}-20261127-{162708,164055,165322,170504}.log`
- Engine logs (judge lines): `bench/fault-va/out/diag/logs/ptrguard-W8-A-pp-r0-20261127-{162708,164055,165322,170504}.engine.log`
- Driver records: `bench/fault-va/out/diag/records/A-cold{1,2,3}-20261127-{162708,164055,165322,170504}.json`
- Box state: `bench/fault-va/out/diag/prereq0-20261127-{162712,164059,165326,170508}.json`
- Control: `bench/fault-va/out/diag/validation/20261126-212400.{md,json}`,
  `records/A-cold*-20261126-{212847,214502,215545,221152}.json`

Validation commands used (all read-only; no boot, no signal, no GPU query):

```sh
# completion and per-boot status/means/memory
python3 -c 'import json;d=json.load(open(".../validation/20261127-163000.json"));print(d["complete"],d["failed_boots"]);[print(b["boot"],b["status"],b["read_tps_mean"],b["mem"]) for b in d["boots"]]'
# cold evidence + per-read judge lines, per boot
tr -d '\0' < .../logs/ptrguard-W8-A-pp-r0-20261127-162708.engine.log | grep -oE 'prompt [0-9]+ tokens = [0-9]+ reused \+ [0-9]+ read in [0-9]+ ms \([0-9.]+ tok/s\)'
# fault lines, per boot
grep -oE 'reads fired: [0-9]+; guard lines: [0-9]+; kernel fault lines: [0-9]+' .../logs/validate-20261127-163000-boot1-*.log
```

Exit status of every command above: 0.

## Validation evidence (frozen)

The checks behind the numbers above were first run as inline reads during the window; their
stdout lived only in the session transcript. To make them auditable they were re-run read-only
(no boot, no signal, no GPU query, no build) and persisted on 2026-11-27T17:22:51+01:00 to:

`bench/fault-va/out/window12-validation.log`

Each block of that log ends with the exit status of its command; every one is `EXIT_*=0`, and
the writing command itself returned 0. What each block establishes:

| block | command | result | exit |
| --- | --- | --- | --- |
| A | `python3` read of `validation/20261127-163000.json` | `complete True`, `failed_boots []`, 4 boots `harness_rc 0` `status clean`, reads 3 each, `faults 0`, `fault_lines 0`, `guard_lines 0`, `lost_tail False` | `EXIT_A=0` |
| B | `tr -d '\0' < logs/ptrguard-…-<stamp>.engine.log | grep -cE 'prompt [0-9]+ tokens = 0 reused \+ …'` | 3 + 3 + 3 + 3 = **12** `reused 0` judge lines, against 12 judge lines total, so no read was warm | `EXIT_B=0` |
| C | `grep -oE 'reads fired: …; guard lines: …; kernel fault lines: …'` per boot log | `reads fired: 3; guard lines: 0; kernel fault lines: 0` on all four boots | `EXIT_C=0` |
| C2 | word-boundary grep for a ring artefact | no ring fault/corruption/overflow artefact; the word appears only in config text (`ring 128` staging depth, "ring sidecars"). **A first pass with `grep -i ring` was a false positive** (substrings of "capturing"/"firing"); the log keeps both passes and labels the first as superseded | `0` |
| D | `python3` over the 12 `records/A-cold*-20261127-1[67]*.json` | per-leg `max_rss_mib`, `min_avail_mib`, `max_swap_used_mib` and per-card `max_vram_mib`, every leg `engine_sha256 20b86c871d07…`; avail 8,237–10,742, swap 3,079–5,714, RSS 36,651–37,396 | `EXIT_D=0` |
| E | `python3` read of the control json + `ls` of its boot-2 read-2 record | control boot 2 `status faulted`, `reads_fired 2`, `faulted_read 2`, address `0x7f95ecfe9000`, `tps values present: [236.1, None]`; `records/A-cold2-20261126-214502.json` does not exist (the faulted read wrote no record) — this is why 212.7 rests on a single position-1 read for boot 2 | `EXIT_E=0` |
| F | `grep -rilE 'sclk|mclk|gpu.*clock'` over this window's four `prereq0` snapshots and four engine logs | no match — **no clock evidence exists in any persisted artefact of either window**, so "same clocks" is unverified from records | `0` |

Two honesty notes on method. First, block B reads the per-stamp `ptrguard-W8-A-pp-r0-20261127-<stamp>.engine.log`
files, not the `elog` path named inside each record: that path is the shared
`W8-A-pp-r0.engine.log`, overwritten by the last boot, and slicing it with an earlier boot's
`elog_start/elog_end` silently returns boot 4's judge lines (it did, with identical values for
three stamps, before this was caught). Second, the record's `ring`-named config line is a
staging-depth description and carries no fault meaning; the only fault evidence in this window
is the harness line in block C, and with `--guard off` no guard lines exist by construction, so
"0 guard lines" is an absence of instrumentation, not a measurement of a pointer guard.
