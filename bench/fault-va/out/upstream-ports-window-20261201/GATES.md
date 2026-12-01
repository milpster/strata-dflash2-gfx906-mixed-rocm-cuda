# upstream-ports window G4 + G5 — sanity row and cold-fill read leg 2026-12-01

Candidate 6e2b48f4 serves :8009 (engine pid 2306980, gen 1, booted 04:02:27, passive sampler pid 333724
untouched). This record is CLIENT-side only: no boots, no stops, no kill commands, no :8009 process touched.
Row script: sanity_row_ports.sh, the adapted copy of the PINNED precedent
bench/fault-va/out/seam-promotion-2026-11-30/sanity_row_promotion.sh (precedent untouched; diff = the four
constants + the sampler block only). Corpus dec144k.ctx796618.bin sha 65594503429e…, template
request-template.json sha 3a30fb4675c5…, tg cap 1024, thinking off — all unchanged from the precedent [M].

## G4 — sanity row

| item | value |
|---|---|
| identity gate | serving /proc/2306980/exe sha256 6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c = WANT; config exe == run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata; boot env STRATA_COLD_FILL=3, STRATA_POOL_READ_WINDOW=8, STRATA_RAM_BUDGET_MIB=36864, STRATA_SWAPIN_DEPTH=64 [M] |
| command | bash bench/fault-va/out/upstream-ports-window-20261201/sanity_row_ports.sh row1 |
| driver exit | 0; window 04:11:22..04:16:22; record records/row1/row1-dec144k.json [M] |
| COLD request | wall 274.817 s; engine line: prompt 143,865 tok = **0 reused** + 143,865 read in 249,546 ms (**576.5 tok/s**), 683 generated in 21,776 ms (**31.4 tok/s**), drafts 390/625 [M] |
| WARM request | wall 25.076 s; 143,858 reused + 7 read in 327 ms, 793 generated in 21,332 ms (**37.2 tok/s**), drafts 481/708 [M] |
| cold completion | 2809 chars, sha256 d78e864e2841915a… |
| warm completion | 3201 chars, sha256 5b55abf95fdf51ee… |

Champion band (cold then warm walls, same row, same script, pin 36c450bc = the seam pin directly under the
promoted poolfix champion's source; no dec144k row exists for b118f63c — its window was an agent-load window,
poolfix-promotion-2026-11-30.md §3 [M]):

| source | legs | COLD wall s | WARM wall s |
|---|---|---|---|
| seam-isolation-20261130 (rows 1-8) | n=8 | 277.097 - 284.037 | 20.718 - 26.870 |
| seam-promotion promo2 | n=1 | 275.124 | 21.791 |
| **band used** | **n=9** | **275.124 - 284.037** | **20.718 - 26.870** |
| seam-promotion promo1 — EXCLUDED | 1 | 25.670 | 4.261 |

promo1 exclusion [M]: its elog slice is 1,707 B and reads "prompt 143865 tokens = **143858 reused** + 7 read in
21738 ms" — a conversation-cache row, not a cold row (a full cold prefill logs 9 chunk lines per strand, ~17 KB).
Its 25-char answer is the cached-prefix path. Both of its numbers are therefore out of class, not out of band.

| gate | candidate | band | verdict |
|---|---|---|---|
| COLD wall | 274.817 s | 275.124 - 284.037 (n=9) | inside: 0.11 % below the fastest champion row — at the low edge, far inside the ±8 % rule; the champion's own boot-to-boot spread on judged terms was 0.2-0.5 % (coldfill-round3 §0.3) [M]/[D] |
| WARM wall | 25.076 s | 20.718 - 26.870 | inside [M] |
| max_rss | 37,072 MiB | 36,555 - 37,056 (rows), promo2 37,056 | +0.04 % over the highest champion row; RAM cost unchanged [M] |
| max VRAM | card2 16,343 / card3 16,262 / nvidia0 7,801 / card4 455 MiB | coldfill window: 16,350-16,356 / 16,239-16,241 / 7,775 / 425-480 | inside [M] |

**G4 verdict: PASS** — cold and warm both in the champion band; memory cost unchanged.

### Default-path byte identity (the plan's G4 add-on)

Two facts, both measured:

1. **The row's completion hash is NOT a byte-identity oracle.** The champion's own 9 comparable rows on one pin
   produce 9 different completion hashes (row1..row8: e348e956, c444a4b2, 5f5caa44, a9f4268a, 9c765242,
   73cf5233, d0a5903a, 9ee04474, plus promo2 d3b62912), with answer lengths 2789-3444 chars on the same corpus
   and template. temperature 0 is the engine's greedy default (serve/server.py:806-807: temperature=0 is "not
   forwarded", absent temperature = greedy), so the spread is in the prod decode path (dflash verify windows /
   expert-tier state), not in the request. The plan's "byte-identical to the pre-campaign binary on the sanity
   row" therefore cannot be evaluated with this row's hash [M].
2. **A deterministic twin is reproducible on the candidate.** det_twin.py (fixed 141-byte prompt, greedy, plain
   request, no hold, no early-end, plain close) sent twice: 2/2 identical, 289 chars, sha256
   d8da0c01a517f12c7e0a80ac141094b12f6702ebbe2df4afd9ecfd98b930b5bb, engine sha 6e2b48f4…
   (records/det-twin-candidate.json) [M].

**Status: candidate side DONE; champion side is a TO-RUN item for the parent** (it needs the champion serving on
:8009 — no stop from here). Exact command for the twin:
`.venv/bin/python bench/fault-va/out/upstream-ports-window-20261201/det_twin.py --out bench/fault-va/out/upstream-ports-window-20261201/records/det-twin-champion.json`
then compare request 0's sha256 in det-twin-champion.json against d8da0c01…. The compute-side twin already
stands from G3: run-mode logprob TSVs byte-identical (sha d6d875bc…, KL 0.00000 over 4995 positions).

## G5 — cold-fill 8-wide read leg

The R3 tuple is COLD_FILL=3 + READ_WINDOW=8 (coldfill-round3-2026-11-29 configs R3c; the round-1/2 context is
coldfill-2026-11-29.md). The serving candidate already runs exactly that tuple [M: /proc/2306980/environ and the
boot line]. An in-place leg is therefore a genuine cold-fill-tuple read — with 0 reused on the prompt.

| term | candidate (row1 cold) | baseline R3c (6bb8a506, =3 + win8) | Δ | baseline round-2 R3 (thinking on) | Δ |
|---|---|---|---|---|---|
| COLD wall s | 274.817 | 271.69 | +1.15 % | 265.93 | +3.34 % |
| read tok/s | 576.5 | 584.7 | -1.40 % | 586.1 | -1.64 % |
| gen tok/s | 31.4 | 32.6 | -3.68 % | 32.6 | -3.68 % |
| disk gpu0 (miss) GiB | 204.68 | 202.50 | +1.08 % | 202.19 | +1.23 % |
| disk gpu1 (miss) GiB | 199.96 | 198.19 | +0.89 % | 198.49 | +0.74 % |
| chunks / strand | 9 + 9 (0 reused) | 9 + 9 | — | 9 + 9 | — |

Disk terms are the elog's per-chunk "pool hit / miss … this chunk" sums over the driver's own elog slice
(2521573..2539256): hit 135.26/132.03 GiB, miss 204.68/199.96 GiB — the round-3 review's judged instrument
(disk = miss, never acquired) [M].

Boot-time fill of the serving candidate, read from its own boot (04:02:27) in the engine log [M, no boot by me]:

| instrument | candidate boot | R3c / D |
|---|---|---|
| read_window | 8 | 8 |
| fill cap | 14.86 of 31.98 GiB usable (lent 14.89 + ring 1.90 + blob 0.00 reserved, slack 325 MiB) | 14.88 of 32.00 |
| filled | 7,879 pairs = 14.86 GiB in 11.7 s (0 refused, 1 skipped) | 7,889 pairs = 14.88 GiB in 11.3 s |

**G5 verdict: PASS on the read/wall/disk terms** (worst term 1.4 % against the ±8 % rule the round-3 review
used; the champion's own three-boot spread was 0.2-0.5 %), **plus** the boot-time fill measured at 04:02 by the
parent's boot. **Blocked-needs-parent:** a FRESH-BOOT repeat of this leg (a second cold row on this engine is
impossible in place — the corpus prompt is now in the conversation cache and returns reused=143,858, exactly the
promo1 pattern). The command such a leg would run, unchanged from the precedent:
`bash bench/fault-va/out/coldfill-round3-2026-11-29/run_leg3.sh R3c`
with its boot pinned to the candidate: copy configs/R3c.json to the window, set `$W/logs/pin.txt` to
`sha256 6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c` and `bin
run/candidate-pin-20261201-upstream-ports` (run_leg3.sh boots via diag_boot.sh with WANT_SHA and refuses a
mismatch). Boot/stop stay separate invocations, parent's call.

## Memory trail (G7: every leg with its cost)

| leg | VmHWM (driver, engine pid) | min MemAvailable | max swap used | max VRAM |
|---|---|---|---|---|
| row1 (sampler, 58 rows @5 s) | 37,072 MiB | 11,775 MiB | 3,999 MiB | card0 16,343 / card1 16,263 MiB |
| row1 (driver's own per-leg sampler) | 37,072 MiB | 11,759 MiB | 3,998 MiB | card2 16,343 / card3 16,262 / nvidia0 7,801 / card4 455 MiB |
| det twin (2 requests) | n/a (2.6 s + 1.5 s) | — | — | — |

Both instruments agree. Boot-state confounds named: the engine had been serving since 04:02:27 (a completion
probe before this window) but its expert tier was untouched by any 144k prompt — the cold row read 0 reused and
streamed all 9 chunks per strand [M]; swap carried ~4.0 GiB from the boot (champion rows 4,445-4,458 MiB, so the
candidate is lower); page cache held the corpus from the G3 window and from the boot's own reads; the iGPU
(card4) sat at 455 MiB throughout [M].

## Deviations and skips

| item | detail |
|---|---|
| D1 sampler block | the adapted script starts the 5 s pid-stopped mem_sampler.sh (this window's copy) instead of the precedent's stop-file sep_clk_sampler.py, per the brief; the precedent file is untouched and the driver's own per-leg sampler still records VmHWM/avail/swap/VRAM independently |
| D2 G5 shares G4's cold request | no second cold row is possible in place (conversation-cache reuse, promo1 evidence); the fresh-boot repeat is the blocked item above |
| D3 no dec144k row exists for b118f63c | the band is the seam pin 36c450bc (n=9, same script/corpus/template), which is the poolfix champion's direct predecessor source; the poolfix window recorded an agent-load profile instead (poolfix-promotion-2026-11-30.md) |
| D4 promo1 excluded | 143,858 reused from the conversation cache (elog 1,707 B) — a cache row, not cold [M] |
| not done | no boots, no stops, no kill commands; the only process started was the 5 s sampler (pid 2508238, exited when its pid was TERMed). G6/G7 sustained load remain the parent's |
