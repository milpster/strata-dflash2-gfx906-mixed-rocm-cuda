# A fabricated page-cache delta, kept beside the honest one — 2026-11-25

Two W4 boots ran on 2026-11-25 and their evidence files were twice rewritten with numbers that
were not theirs. This note keeps both versions visible, because the fabricated numbers look
entirely plausible and that is exactly why they were dangerous.

Boots: `W4-A-dec-r1` (engine A + server B, 11:46:31 → 12:08:00) and `W4-B-dec-r1` (engine B +
server B, 12:40:51 → 12:59:05).

| field | first rewrite (12:35) | honest rewrite (16:5x) |
|---|---|---|
| `cached_delta_mib` | **−14200** | `None` |
| `majfault_delta` | **182278** | `None` |
| `cached_mib_now` | 9935 | `None` |
| `collected_at_window` | absent | **false** |
| `boot_age_at_check_s` | absent | 17000 / 13936 |
| `cached_mib_at_boot` | 24135 | 24135 (kept — from the boot record) |
| `written_by` | `port_ab_legs.py --check` | `port_ab_legs.py --check` |

## Why the 12:35 numbers are wrong

`page_cache_now()` describes **the moment of the check**. `boot_checks` subtracted the boot-time
reading from it, so the file claimed a −14 GiB page-cache drop across a 22-minute boot. It was
the box at 12:35 against the box at 11:46. The `W4-B` file is worse: written at 12:35:14 for a
boot that did not begin until 12:40:51, so its "now" reading predates the boot it describes.

A −14 GiB drop reads like real page-cache churn, which is what a reader would have concluded.

## The three fixes it produced

| commit | fix |
|---|---|
| `a2d4b7a960` | an existing evidence file is kept unless `--refresh-evidence` is passed |
| `17b0338685` | regression tests for that, mutation-checked (3 of 6 fail without the guard) |
| `2f9aec6d45` | a delta is computed only while the boot is fresh (`PAGE_CACHE_FRESH_S`, 1 h); otherwise `collected_at_window: false` with the age and a warning |

The kernel fingerprint needed no change: `boot_window_end` bounds it by the boot's own
`ended_epoch` or the next boot's start, never `time.time()`, so it cannot drift.

## What is where

| item | path | tracked |
|---|---|---|
| the honest evidence files (no delta, honest ages) | `bench/ab-v0210/rpcprof/out/port-ab-20261123/boots/W4-{A,B}-dec-r1.evidence.json` | yes (`960843251b`) |
| the boot records themselves | same dir, `.json` without `.evidence` | yes (`5f631b6118`) |
| the fabricated 12:35 copies | `bench/fault-va/out/w4-evidence-stale-20261125/` | **no** — that tree is gitignored; this note is the tracked record |
| W2 window evidence, restored and untouched | `boots/W2-*.evidence.json` | yes; `W2-A-dec-r1` still reads `written_at 2026-11-24T19:45:31`, delta 6138 |

## Consequence for the numbers

None for the rates: the 144k figures (279.2 and 285.7 tok/s) come from each leg's own engine
judge line, not from the evidence file. But **both boots are excluded from any claim that needs
page-cache or kernel-fingerprint evidence**, because neither has a window-time reading. They are
re-run as W4 cells 3–4 with `--server-arm` derived from the schedule, so nothing rests on them.

Also worth keeping in view: `W4-B-dec-r1` was booted as a **native B control** under a
cross-cell key (its record says `server_arm B`), which is where a published wrong conclusion
came from. See `journal/harness-and-evidence-corrections-2026-11-25.md`.
