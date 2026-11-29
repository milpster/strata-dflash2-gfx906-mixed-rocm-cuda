# answer_room seam D1 - GPU validation leg, 2026-11-29

Branch `fixer/answer-room-seam-20261129` @ `ca478b17c7`. Window: prod stopped 22:43, engine booted
22:44:47, leg fired 22:51, forced-budget arm 23:02, trial stopped 23:07:00, champion restored 23:07:26,
healthy 23:08:41. Engine served on `:8009` only; stop and boot were separate invocations through the
on-disk scripts; no pattern kills.

## Verdict

**Mechanism: PASS (on a forced-budget arm, not on the R2 replay).** The R2 replay did **not** fire the
continuation: its thinking ended at **277 tokens**, well under the 512-token budget cap, so no answer-room
continuation existed to inspect. A second arm on the same engine, same prompt file, same cache directory,
with `reasoning_budget_tokens=64` forced the budget stop deterministically and showed every mechanism
signal.

| # | signal | expected | measured | verdict |
|---|---|---|---|---|
| 1 | continuation `prompt_read` | ~19 (1 anchor + 18 wrap) | **19** (`143987 = 143968 reused + 19 read`) | PASS |
| 2 | `RESUME` / live parked point | 144,406 in the R2 arithmetic | **143968** = 143905 + 64 - 1 (same construction, shorter first prompt) | PASS (structure) |
| 3 | "does not extend this prompt" trace | absent | **0 occurrences** | PASS |
| 4 | continuation event cost | 10.53 s (0.35 + 6.86 + 3.32 park) | **0.297 s prefill + 4.12 s gen**, park 3.360 s streamed separately | PASS |
| 5 | cold wall | 296.5 s | **288.19 s** read + 3.00 s gen (the arm's own wall 299.08 s) | PASS (shorter prompt set) |
| 6 | keep confirmation printed | `continuation stop keeps the generated tail live: N` | **present**: `... 143968 tokens` | PASS |

Pre-fix the same continuation read **535** tokens in **9.83 s** (R2). Post-fix it read **19** tokens in
**297 ms**. That is the seam fix's whole claim, and it is measured.

### Why the R2 replay did not reproduce the event

The round-2 driver invocation is unchanged (same prompt file, sha `6559450342…`, same `--kind tg
--max-tokens 1024`, no request template → the driver's own body). In R2 that body's first request ran to
the 512-token budget cap (`514 generated`) and produced the internal continuation. In this replay the same
request **stopped on its own at 451 generated**, its thinking having ended at 277 tokens:

```
strata serve: prompt 143893 tokens = 0 reused + 143893 read in 271555 ms (529.9 tok/s), 451 generated in 12722 ms
strata serve: prompt 143893 tokens = 143888 reused + 5 read in 210 ms (23.8 tok/s), 649 generated in 16219 ms
```

Only two prompt lines, both 143893: no second (continuation) prompt, no park-gain advance past 144343, no
event. The same engine, prompt and cache produced a different generation than R2 (different reply text and
shas), so the budget cap is a sampling lottery on this tuple, not a pinned outcome. Recorded as an
inconclusive replay, not as a seam failure.

## The forced-budget arm (the seam exercised)

`bench/fault-va/out/answer-room-seam-leg-2026-11-29/force_budget_arm.py`, budget 64, max_tokens 1024,
thinking ON (no `enable_thinking` field), `temperature 0`. Record:
`records/SEAM/SEAM-force-budget.json`.

Engine lines for that arm only:

```
strata serve: continuation stop keeps the generated tail live: 143968 tokens
strata serve: conversation cache: disk park streamed 143968 tokens idle ... in 3360.0 ms; ... anchor=143900 pair=143900
strata serve: prompt 143905 tokens = 0 reused + 143905 read in 288187 ms (499.3 tok/s), 64 generated in 2996 ms (21.4 tok/s)
strata serve: prompt 143987 tokens = 143968 reused + 19 read in 297 ms (64.0 tok/s), 117 generated in 4120 ms (28.4 tok/s)
```

- The stop kept the tail live at **143968** = 143905 prompt + 64 generated - 1 (the stop token is the
  continuation's, as the fix specifies).
- The continuation prompt is **143987** = 143968 live + **19** read: 1 unfed anchor + 18 wrap, exactly the
  predicted `prompt_read`. Nothing re-read; no rewind refused; no mismatch trace.
- Server side: `thinking budget reached (64 tokens): wrapping up the thinking` then `answering: ...`,
  `done: 199 tokens in 299 s`. Reply 524 chars in content + 317 chars of reasoning, both well-formed.

## Memory (leg record, ab9_driver sampler)

| field | value |
|---|---|
| max_rss_mib | 37116 (R2: 37209) |
| min_avail_mib | 13162 (R2: 13155) |
| max_swap_used_mib | 4499 (R2: 3051) - higher, cold page cache at boot |
| max_vram_mib card2 / card3 | 16354 / 16362 (R2: 16354 / 16241) |
| max_vram_mib nvidia0 | 7801 (R2: 7775) |

Boot-state confounds: cold page cache after the prod stop (cached 9973 -> 9050 MiB during the leg), swap
residue 4499 MiB peak. Same-day window as R2, same driver protocol.

## Build and identity

| item | value |
|---|---|
| build | `ninja -C build-906 strata`, EXIT=0, 1 link step after the object was already current |
| engine sha256 | `4eac3718994e24bac8f272fedd6e1933a9078ac7863cd0078d31674b76a70c42` |
| ldd | `libhipblas.so.2`, `libamdhip64.so.6` -> `/opt/rocm-6.1.0/lib`; `librocblas.so.4` -> `/home/srcds/rocm-gfx906-xnack/lib` (exact, no extra sonames) |
| helper | champion patient helper, sha `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2` |
| config | `configs/SEAM.json`, sha `f3f5e95f05ad85676d2760ce9792054d2cf11e492f84292ba590fa7ddbbdf499` - R2 byte-identical except `exe`, `log`, `--conversation-cache-dir` |
| server code | branch `serve/server.py` via `STRATA_PROD_WORK=/mnt/srcds/Strata-wt-merge` (proved from `/proc/<pid>/environ`) |
| boot identity | `engine sha256=4eac3718…` asserted by `diag_boot.sh`; healthy after ~90 s; `fill-mib cap 7500`, 3934 slots |

## Timeline

| time | event |
|---|---|
| 22:43:52 | `stop-prod.sh` -> 0 prod processes; VRAM drained to 21.8 MB |
| 22:44:47 | `diag_boot.sh SEAM` with `WANT_SHA=4eac3718…` |
| 22:46:07 | healthy on :8009, engine sha asserted, `STRATA_COLD_FILL=3` |
| 22:46–22:51 | R2 replay leg (cold 143893 read, 451 gen, warm 649 gen) - seam not fired |
| 23:02–23:04 | forced-budget arm (budget 64) - seam fired, all signals pass |
| 23:07:00 | `diag_stop.sh SEAM` -> quiet, no port |
| 23:07:20 | VRAM drained |
| 23:07:26 | champion launcher started with the exact `STRATA_PROD_*` env |
| 23:08:41 | champion healthy; engine sha `6bb8a506…`, `STRATA_COLD_FILL=3`, fill cap 7500 / 3934 slots |
| 23:12 | completion probe: content `ready`, 28 completion tokens |

## Caveats

- The R2 replay's event is **not** reproduced; the seam was validated on a second arm whose only difference
  is `reasoning_budget_tokens=64`. That arm's first prompt is 143905 (thinking template) rather than
  143893, so its absolute live point is 143968, not 144,406. The `prompt_read=19` and the keep-live
  construction are the criterion, and both match.
- The model's generation is not reproducible at `temperature 0` on this tuple (R2: 514 gen, different
  text; replay: 451 gen). The 512-token budget stop therefore cannot be relied on for a single-shot leg;
  a replay of the R2 event needs the budget forced.
- Swap peak is higher than R2's (4499 vs 3051 MiB); the window started from a cold page cache. Speed
  comparisons against R2 stay on event-free terms.
- Only `:8009` was used; no promotion, no push, no merge from this lane. Champion restored to
  `champion-pin-20261129` (sha `6bb8a506…`).
