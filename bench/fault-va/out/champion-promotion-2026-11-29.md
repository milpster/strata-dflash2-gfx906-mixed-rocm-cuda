# Champion promotion 2026-11-29 - the R3 cold-fill tuple serves prod

Operator decision 2026-11-29 (15:1x): promote the round-3 tuple. Executed 15:20-15:31. The GPU
hold was lifted by the same decision, and the prod-down window is his authorization.

Engine **6bb8a5067b8d2ae5e5086ee6a33e44c82c7fb45b68bacd4d25a8beb3a6bf5fbf**, helper
**9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2** (unchanged), config
`prod-config-champion-20261129.json`, :8009 only, every boot and stop through the on-disk
scripts as separate invocations.

## 1. The tuple, and what differs from the 2026-11-28 champion

| | 2026-11-28 champion | 2026-11-29 promoted |
|---|---|---|
| engine | 87d26778 (batch-4 F1) | **6bb8a506** (sized cold-fill cap, evictable pins, pool dump at every refill refusal) |
| helper | 9d16742d | 9d16742d (same file, re-pinned) |
| config | prod-config-champion-20261128.json | prod-config-champion-20261129.json |
| env | - | **+ STRATA_COLD_FILL=3, STRATA_POOL_READ_WINDOW=8** |
| measurement | - | + STRATA_PREFILL_TIMING=1, STRATA_DECODE_TIMING=1 |

The source is `0d0fa01a3f` in the `helper-ipc-diet` worktree (7 files: the cold-fill cap, the
evictable pins, the refusal dump); the two commits after it are journals and touch no source. The
pin is `run/champion-pin-20261129/` (`rpcw-hip/strata`, `rpcw-cuda/strata-expert-helper`,
`SHA256SUMS`). `ldd` matches the machine facts: `libhipblas.so.2` and `libamdhip64.so.6` ->
`/opt/rocm-6.1.0/lib`, `librocblas.so.4` -> `/home/srcds/rocm-gfx906-xnack/lib`. Nothing linked
against the 7.x tree.

The config is the champion config plus **four env keys** and nothing else: `make_prod_config.py`
asserts every other key byte-identical and refuses to write on any drift. The two timing keys are
there because the verified round-3 arms ran with them; they emit log lines and change no behaviour.
`prod-config-champion-20261128.json` is untouched (sha checked before and after).

## 2. Identity, from the boot's own lines

| item | value |
|---|---|
| engine sha (`/proc/PID/exe`) | 6bb8a5067b8d2ae5... |
| pool | pool_bytes=34359738368 usable_bytes=34335739904, read_window=8 |
| cold fill | cap **14.86 of 31.98 GiB** usable (lent 14.89 + ring 1.90 + blob 0.00 reserved, slack 325 MiB, requested 0, floor 325) |
| filled | **7,879 pairs = 14.86 GiB in 10.5 s (0 refused, 1 skipped)**, HARD pins |
| prompt-path borrows | CUDA0 4,024 slots (7.45 GiB); CUDA1 3,752 of 5,410 (7.44 GiB) |
| helper | preflight budget 7,527.2 MiB, **3,934 slots / 7.32 GiB**, free 41 MiB of 7,842 |
| health | ok, max_context 262,144 |

**The cold-fill line is character-identical to the R3c leg's** (same cap print, 7,879 pairs, 0
refused, 1 skipped). The expected "14.88 of 32.00" is the older formula's rounding of the same
reserve; the arm that was verified prints 14.86 of 31.98, and prod now prints the same.

## 3. Completion and probe

One completion: `{"content": "2 + 2 = 4", "finish_reason": "stop"}`, 32 tokens, matching the
champion's own record.

**Probe: one divergence in the first pair, then three identical.** The first pair returned 83 and
80 characters; three repeats afterwards returned `4bfca41d` at 80/80, the sha rounds 2 and 3
reported. The cause is in the instrument, not the engine: `probe_text.py` sends max_tokens 32 with
`enable_thinking: false, reasoning_effort: low`, the OpenAI frontend does not read the top-level
`enable_thinking`, and `reasoning_effort: low` *enables* thinking, so the reply is truncated inside
the thinking block and the probe falls back to `reasoning_content`. The recorded texts are
"The user wants me to reply with exactly..." - thinking, not the answer. The host says so itself:
`done: 16 tokens ... (length)` + `the reply reached max tokens while still thinking, so it has no answer`.

So the probe measures **truncated-thinking parity, not answer parity**, and that truncation point
can move by one token. Rounds 2 and 3 ran the same instrument, so their "5/5 identical" is the same
quantity. Test debt: the probe needs a max_tokens above the thinking block, or the template body.
It does not block the promotion - the evidence here is the committed answers and the engine lines.

## 4. The same-day dec144k sanity row, against the round-3 band

`sanity1`: the round-3 request template (thinking off, sha 3a30fb4675c5), corpus dec144k
(sha 6559450...), max_tokens 1024, one cold request then the same prompt warm, 1 Hz sampler.

| | measured | round-3 band | verdict |
|---|---|---|---|
| cold prefill | **253,851 ms = 566.7 tok/s** (143,865 read, **0 reused**) | 535.7 (D) - 584.7 (R3c) | in band |
| cold wall | **281.73 s** | 271.7 (R3c) - 296.3 (D) | in band |
| decomposition | 253.851 read + 24.545 gen + 3.234 park = 281.630 vs wall 281.729, **residual 0.099 s** | 0.1 s in every leg | matches |
| warm | 24.64 s; 143,858 reused + 7 read in 275 ms; 793 gen | R3c 21.2 / R3 37.4 | in band |

566.7 sits between R2c (538.2) and R3c (584.7): +5.3 % on R2c, -3.1 % on R3c. That is **one boot**,
not a replacement for the =3 arm's three boots (537.4 / 538.2 / 535.7, 0.47 %). It says the promoted
binary with these two knobs, serving from the pin, is the arm that was measured.

## 5. Does the thinking wrap-up fire on the promoted tuple?

**No, not on these rows.** `wrapup1` ran the **default prod body** (no template, so thinking on)
with the same corpus. The host logged `thinking capped at 512 of max_tokens 1024 to leave room for
the answer (budget 2000)`, the model thought ~375 of 512 tokens, then answered, and each request
produced **one** generation ending `stop`:

| row | engine lines | finish |
|---|---|---|
| wrapup1 cold | 1 prompt line, 532 generated in 14,983 ms (35.5 tok/s) | `done: 532 tokens (stop)` |
| wrapup1 warm | 1 prompt line, 843 generated in 23,190 ms (36.4 tok/s) | `done: 843 tokens (stop)` |

No second native generation, so **no event cost: 0 s**. The event is a lottery on whether the
thinking runs out of room (absent in R0/R1 in round 3), and at this prompt it did not fire. The
continuation path itself is live and visible on the 32-token probe ("the reply reached max tokens
while still thinking, so it has no answer"), so the path exists; the 20 s shape did not trigger here.

The row is **not** a cold row and its wall is not comparable: the prefix was still in the
conversation cache from `sanity1`, so the engine restored 143,888 tokens **from the disk checkpoint
in 20,769 ms** (counted in the engine's "read" at 0.2 tok/s) and read 5 tokens. Its 39.4 s wall is
that restore, not a prefill. Residual 0.086 s.

## 6. Memory beside the row, and the confound

| row | driver 1st page-cache sample MiB | max_rss MiB | min_avail MiB | max_swap MiB | VRAM CUDA0 / CUDA1 / helper MiB |
|---|---:|---:|---:|---:|---|
| sanity1 | 13,021 (end 7,374) | 37,105 | **9,267** | **4,414** | 16,358 / 16,265 / 7,801 |
| wrapup1 | 7,620 (end 7,696) | 36,457 | 9,504 | 4,407 | 16,365 / 16,269 / 7,801 |

The round-3 legs ran at min_avail 13,318-13,839 and max_swap 3,043. This window ran ~4 GiB lower on
available memory and ~1.4 GiB higher on swap: two boots of the tuple, both rows, and a resident
`strata-vision` process (977 MiB) that the round-3 window did not have. **The row landed in band
under a worse memory state than the legs were measured in** - disclosed, not counted as a win.

## 7. The outgoing tuple's last state (preserved)

Captured 15:20:17 before the stop: engine pid 1,487,513, `/proc/exe` = `87d26778...b576b4` (the
2026-11-28 champion), helper pid 1,486,741, health ok, context 262,144, fill 3,934 slots (7.32 GiB),
67 MiB free of 7,842. `run/champion-pin-20261128` and `prod-config-champion-20261128.json` are
untouched, so rollback is one boot.

## 8. Deviations, reported as they are

1. **Two boots, not one.** The first (15:21:20) verified identity but carried only the two knobs; the
   verified arms also ran STRATA_PREFILL_TIMING/STRATA_DECODE_TIMING, so prod was stopped and
   re-booted at 15:26:38 with the config that equals the arm. The second boot is the live one
   (healthy 15:28:28). `logs/boot.log` is the first, `logs/boot2.log` the second.
2. **The helper build reference "381fa4c9" does not exist on this box** (no artifact hashes to it).
   The helper every round-2/round-3 boot ran, that CHAMPION.json records, and that now serves is
   `9d16742d`. Promoted as `9d16742d`; if 381fa4c9 is a different build, it is not the one the
   measurements were taken with.
3. **The probe divergence** in section 3 - instrument, not engine; test debt.
4. Nothing else deviated: every fault class 0, `pool at the refusal` 0, refusals 0, cold-fill line
   byte-identical to the verified leg.

## 9. Files

`bench/fault-va/out/promotion-20261129/`: `make_prod_config.py`, `sanity_row.sh`,
`wrapup_row.sh`, `summarize_promotion.py`, `summary.json` (every number above, derived),
`records/sanity1`, `records/wrapup1`, `samples/`, `logs/` (`boot.log`, `boot2.log`,
`identity-lines.txt`, `old-tuple-last-state.txt`, `sanity-run.log`, `wrapup-run.log`, probes).
