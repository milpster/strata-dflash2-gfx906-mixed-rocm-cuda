# Cold 58k prefill on HSA_USERPTR_FOR_PAGED_MEM=0: 10 of 10 clean — 2026-11-25 02:05

Task (parent): the userptr0 arm's previous window was a 40-minute soak that never exceeded a 14,489-token
prompt, so it could not touch the shape that actually faults. Run the cold-58k shape on the same tuple and
count attempts. Baseline: **4 faults in 9 cold-prefill attempts** at this shape (0.444/attempt).

**Result: 10 cold 58k prefills, 0 faults, 0 GPU resets, 0 amdgpu lines of any kind, engine never respawned.
P(0 of 10 | 0.444) ≈ 0.003.** This is the first arm to clear the fifth mechanism by measurement rather than
by a window too short to reach it.

## 1. Gates (all passed before the window started)

| gate | reading |
|---|---|
| preflight | no supervisor/engine, `:8009` free, cards 0+1 = 21.95 MB used, disk 70 GiB, 52 GB RAM available |
| variable in the **ENGINE** environ | `HSA_USERPTR_FOR_PAGED_MEM=0` (pid 3511531, `/proc/3511531/environ`) |
| 2 GPUs | `[strata] layer split across GPUs [0, 1] (30)` in the boot log |
| no abort | `parking does not support` count in **this boot's** log = 0 (the 24 in the accumulated engine log are older boots) |
| engine | `run/port0218-nohuge-bin/rpcw-hip/strata`, sha256 `15d330ea…` |
| sampler | `maps_sampler.sh` 3 s interval, **776** snapshots, started before the first attempt |

## 2. Harness correction — prod_soak.sh cannot produce this shape

The brief's arithmetic was right (323,200 B → 58,423 tok, 5.527 B/tok) but **`prod_soak.sh` cannot deliver
cold prefills**, despite every soak line showing a reuse count. `ab9_driver.build_prompt` puts its identity
tag at the **TAIL**; its own docstring says the tag "does NOT force a fresh prefill: the leading tokens still
match". Measured on the soak exactly as specified:

| soak attempt | judge line | cold? |
|---|---|---|
| 1 | `58423 tokens = 0 reused + 58423 read` | yes |
| 2 | `58423 tokens = 49152 reused + 9271 read` | **no — 49,152 served from cache** |
| 3 | `58423 tokens = 49152 reused + 9271 read` | **no** |

So the prescribed 50-minute soak would have yielded **1 real attempt**, then nine cached re-reads, and a
naive reading ("all lines say 58,423") would have reported them as attempts. The "every soak line shows
0 reused" premise is false for any ctx > 0 on a second request.

Replacement (on disk, reusable): `bench/fault-va/out/b58_prepare.py` builds one prompt per attempt with the
tag at the **HEAD** (the documented cold mechanism, `champions_prepare.build_paired_prompt`), and
`bench/fault-va/out/b58_loop.sh` drives one attempt per file. Every attempt then reads `0 reused`.

## 3. The window

| field | value |
|---|---|
| shape | 323,200 B prompt → **58,419–58,420 tokens**, `max_tokens 1024`, thinking on (prod shape) |
| start → end | 01:07:33 → 01:50:01 (42.5 min of attempts; stopped at 10 clean) |
| attempts | **10 cold (0 reused), all 58,419–58,420 tokens** |
| kernel `no-retry page fault` | **0** |
| `GPU reset begin` | **0** |
| any `amdgpu` kernel line at all | **0** |
| engine pid changes | **none** (3511531, 63 min uptime through teardown) |
| memory | avail 10.3–10.7 GiB throughout; max_swap_used ~11.8 GiB (flat, boot residue); max_rss 38.0 GiB |

| # | tokens | reused | read ms | prefill tok/s | gen tok | decode tok/s (context only) |
|---|---|---|---|---|---|---|
| 1 | 58,419 | 0 | 244,921 | 238.5 | 653 | 30.8 |
| 2 | 58,419 | 0 | 231,232 | 252.6 | 512 | 31.1 |
| 3 | 58,419 | 0 | 233,015 | 250.7 | 725 | 32.1 |
| 4 | 58,419 | 0 | 232,001 | 251.8 | 458 | 30.8 |
| 5 | 58,419 | 0 | 232,175 | 251.6 | 374 | 31.4 |
| 6 | 58,419 | 0 | 233,169 | 250.5 | 394 | 30.4 |
| 7 | 58,419 | 0 | 233,835 | 249.8 | 704 | 29.2 |
| 8 | 58,419 | 0 | 233,486 | 250.2 | 309 | 27.1 |
| 9 | 58,420 | 0 | 233,914 | 249.8 | 488 | 31.8 |
| 10 | 58,420 | 0 | 234,651 | 249.0 | 799 | 29.3 |

Prefill pooled **249.9 tok/s** (238.5–252.6), no downward drift across 10 attempts. No generation reached
1,000 tokens, so **there is no reportable tg rate from this window** — the decode column is context only.

## 4. Statistical read

Baseline 4/9 = 0.444 faults per cold attempt at this shape:

| clean attempts | P(0 of n | 0.444) |
|---|---|---|
| 6 | 0.021 |
| 8 | 0.008 |
| **10** | **0.003** |

10 clean is evidence against the fault firing under this variable. It is not proof of a cause: the arm is
n = 1 system state, and the previous stop-the-fault observation (THP/compaction sysctls, 4 clean boots,
P = 0.095) also looked clean and was later partially retracted when the pool was found mlocked
unconditionally. What is different here: the mechanism is a single documented env key
(HSA_USERPTR_FOR_PAGED_MEM=0, disabling ROCclr's pageable→userptr conversion), the shape is the one that
faults, and n = 10 rather than 4.

## 5. Confounds named

| confound | effect |
|---|---|
| the fixer agent's own turns are served by this engine | produced one warm line (`58949 = 58930 reused`) inside the window. Excluded by the 0-reuse test; it adds decode load only, never a cold attempt. |
| fewer cold attempts per boot than the 4-in-9 baseline came from | the baseline mixed boot-to-first-prefill cases. Here all 10 are on **one** long-lived engine (63 min), so "faults on a freshly booted engine" and "faults after a reboot" are not separated by this window. |
| one engine, one boot | a mechanism that only fires on first-touch after boot would be invisible here. The baseline's faults were all at 251–282 s after boot, i.e. first cold prefill — this window's attempt 1 was that case and was clean. |

## 6. Teardown and restore

| step | result |
|---|---|
| soak/sampler/loop/driver stopped by exact name | `pgrep` after = **0** |
| `bash stop-prod.sh` | `done — 0 strata prod processes remain` |
| prod restored | `prod-config-port0218-nohuge.json` (promoted tuple) |
| engine | pid 2253910, `port0218-nohuge-bin`, environ `STRATA_POOL_NOHUGEPAGE=1`, `HSA_USERPTR_FOR_PAGED_MEM` **absent** |
| supervisor | generation 1, `attached` |
| health | ok, max_context 262144 |
| real completion | 87 tokens, `finish: stop`, correct "1..15" output |

## 7. Files

| file | what |
|---|---|
| `bench/fault-va/out/b58_prepare.py` | head-tagged per-attempt prompts (the cold mechanism) |
| `bench/fault-va/out/b58_loop.sh` | one attempt per prompt file; flags nonzero reuse |
| `bench/fault-va/out/b58_attempts.py` | per-attempt table from the window's elog offset; excludes warm and off-shape lines |
| `bench/fault-va/out/b58_monitor.sh`, `b58_poll.sh` | status lines (faults, pid change, cold count) |
| `bench/fault-va/out/stop_b58.sh` | exact-name stop for soak + sampler |
| `bench/fault-va/out/corpus-b58/` | 12 prompts at 323,200 B, 12 distinct head tags + manifest |
| `bench/fault-va/out/records/prod-b58/` | 10 driver records with engine sha256 and memory block |
| `bench/fault-va/out/maps-b58/` | 776 pre-fault-capable snapshots + per-VMA huge-page state |
| `bench/fault-va/out/logs/loop-b58-window-010733.log` | the window's loop log |

## 8. Not done

No commit, no push, nothing promoted. The soak tool was **not** patched: `prod_soak.sh` still uses the
tail-tagged builder and will still under-deliver cold attempts. That is a separate change for the owner.
