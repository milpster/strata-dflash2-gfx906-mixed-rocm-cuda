# #879 non-finite logits on the seam candidate - diagnostic window, 2026-11-29 23:43 - 2026-11-30 00:09

Diagnosis only: no code change, no rebuild, the faulting binary kept its sha. Window: prod stopped
23:43:33, seam pin booted three times, four sanity rows (two cold, two warm), champion restored
00:08:45.

## Verdict: INTERMITTENT (lottery), not deterministic [D]

| row | boot | cache | prompt read | generated | result |
|---|---|---|---|---|---|
| seam1 (re-pin, 23:23) | 1 | cold | 143865 @ 563.4 tok/s, 255.33 s | **0** | **#879 x2, 503** |
| seam2, 23:45 | 2 | cold | 143865 @ 561.9 tok/s, 256.05 s | 745 | clean |
| seam3, 23:51 | 2 | warm | 143858 reused + 7 | 65 | clean |
| seam4, 23:54 | 3 | warm (disk restore) | 143858 reused + 7 (24.8 s restore) | 610 | clean |
| seam5, 00:00 | 4 | **cold, empty cache dir** | 143865 @ 561.4 tok/s, 256.25 s | 591 | clean |

**1 fault in 3 cold reads** (~33 %), 0 in 2 warm reads. The fault is not a deterministic property of
the binary or the prompt; the same binary, config, fill and prompt produced a clean 745-token reply
22 minutes after failing. The cold read rate and read wall are inside 1 % of the clean rows and of
the champion's 15:26 row (566.7 tok/s / 253.85 s), so the read itself is healthy up to the fault
point.

## The fault's character [D]

Position: **143858**, i.e. the first token of the prompt's final **7-token chunk** (143865 - 143858),
row 0.

```
strata prefill timing: 143858 tokens, GPU timeline 206947 ms, wall 209079 ms ... (the clean part)
strata serve: non-finite logits (#879) in a prompt window at position 143858 (row 0): its tokens are not emitted, the request ends (DONE nonfinite) and the next request reads its prompt from token 0
strata serve: non-finite logits (#879) context: host available 13.1 GiB, swap in use 4.4 GiB of 192.0, 213 MiB of VRAM free at the request's start, 0 expert pairs file-served
strata serve: prompt 143865 tokens = 0 reused + 143858 of 143865 read in 250950 ms (573.3 tok/s), 0 generated in 0 ms, 6 checkpoints (cancelled)
strata serve: after non-finite logits (#879): dropped the live session, 6 checkpoints, 0 parked conversations and 0 idle slots ...
strata serve: after non-finite logits in a prompt window (#3465): this request reads its whole prompt through the batched path, none of it through the verify windows
--- retry (server-side) ---
strata serve: non-finite logits (#879) in a first decode window at position 143864 (row 0): ... 69 MiB of VRAM free
strata serve: prompt 143865 tokens = 0 reused + 143865 read in 255331 ms (563.4 tok/s), 0 generated in 58 ms
```

So the first attempt died at the head of the last chunk (before it emitted anything); the retry read
the whole prompt through the batched path and died at the **last prompt token / first decode
window** (143864). Two different windows, both at the very end of the prompt - the retry moves the
failure to the margin between prefill and decode, not to a fixed token.

Server side, twice: `logits became non-finite again on the retry (#879)` -> `503: ... (NaN) twice in a
row (#879); the engine has dropped its cached state`. Client: 0 tokens, HTTP 503, driver exit 1.

## Memory state: not the differentiator [D]

| row | max_rss MiB | min_avail MiB | max_swap MiB | VRAM card2/card3 MiB |
|---|---|---|---|---|
| fault (seam1) | n/a (no record; 503) | 13.1 GiB (elog) | 4.4 GiB (elog) | 213 -> 69 free |
| seam2 (clean) | 36959 | 12875 | 4483 | 16357 / 16359 |
| seam5 (clean, cold) | 36983 | 12905 | 4471 | 16356 / 16358 |

The clean rows ran with the *same* host availability, swap and VRAM envelope as the faulting one
(within 1-3 %). Host-available 13.1 GiB and 69-213 MiB free VRAM are the normal envelope for this
tuple (#2065's low-VRAM warning appears on every 144k row, including clean ones). No memory signal
separates the fault.

## Control

The champion (6bb8a506) was not re-booted for a fresh control this window (window length); the
historical same-day control stands: its sanity row at 15:26 on the identical prompt and thinking-off
template read 143865 at 566.7 tok/s / 253.85 s and generated 795 tokens, clean, with 0 `#879` in
that log slice. The champion is serving now (pid 3494876, health ok, probe `ready`).

## Attribution read

**[S] The candidate binary is not "champion + seam".** `run/champion-pin-20261129` was built from
`Strata-wt-helper-ipc/build-906` at helper-ipc-diet `0c6b2dde97`; the seam binary is main at
`bc168f6c31`, and `git diff 0c6b2dde97..bc168f6c31` is **1030 commits, 40 engine/server files,
~3,359 insertions** (`src/prefill/prefill.cpp` 107 lines, `moe_mmq.cu` 6, `kernels.cu` 2,
`qwen35/q36_engine.cu` 13, `program/generate.cpp` 216, `serve/server.py` and others). The seam's own
engine commits touch only the STOP/keep/READY lanes of `generate.cpp` (plus the server's drain); they
do not touch the prefill or GEMM numerics where this fault lands.

**[S] The fault is in the prefill path, which the seam patch does not modify** - so the seam diff is
not the direct cause of this window position.

**[U] But the fault cannot be attributed to "the wider delta" with certainty either**, because the
candidate carries that whole delta. One commit in it is a plausible lead rather than a cause:
`1e8d8b0b60 engine: f32 -> bf16 conversions in PLE and prefill keep a NaN a NaN` (a NaN is now
propagated where an older conversion may have produced garbage instead), alongside the MMQ row-id
margin commits (`6591725a90`, `86ab69094f`) and the prefill read-window change (`5d04b0e30d`).
Whether the NaN originates upstream (experts/KV) or in these conversions is not established.

## Recommended next step [U]

1. **Do not promote `4eac3718`** as-is; the #879 is on the shared prefill path and the candidate
   bundles ~3.4k engine lines that were never A/B'd against the champion on this row.
2. **Build the seam-only candidate**: the champion's source `0c6b2dde97` + the four seam engine
   commits (`ae1e78de84`, `b38e939c58`, `577600d5dc`, `010c03285c`; the docs commits are inert).
   That binary isolates the seam from the main delta and answers the promotion question directly.
3. **Pin the fault rate on whichever binary is tested**: 6-10 cold rows (fresh cache dir per boot,
   as seam5) to give the lottery a denominator; 1-in-3 is too few.
4. **Instrument, do not guess**: on a reproducing run, dump the non-finite source (the elog already
   names the window and position; a logits dump of the offending window at the last chunk boundary
   would separate expert/KV NaN from the bf16 conversion).
5. Only after (2) or a bisect: reconsider the wider main delta as a separate promotion with its own
   validation row.

## Files

`bench/fault-va/out/seam-repin-2026-11-29/`: `logs/faultA-elog-context.txt` (the fault's elog
slice), `records/seam2..seam5/` (four rows with memory), `logs/seam1-dec144k.json` (the 503),
`samples/seam2.jsonl`, `samples/seam5.jsonl`. The shared engine log is
`logs/engine-prod-champion-20261129.log`.
