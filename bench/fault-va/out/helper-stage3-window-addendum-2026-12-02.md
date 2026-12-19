# Stage-3 addendum — the confirmation window + the tg200k series (2026-12-02, 15:05-16:57)

Operator-ordered follow-up to the base window (records in this directory): confirm the tg120k TG signal with repeats (n=2), add s6, and extend to 200k ctx ("TG across the board"). Same pin, same driver, same day; fresh boot per cold leg; temperature 1.0, cap 1024. Arms: s0 tier-OFF, s1 the bare tier (= the live champion tuple), s3 PIPE alone, s6 Q8_K+PIPE+DT 16384.

## Corrections to the base record (oracle round-1 FIX-LIST, all landed)

1. The base record's tg120k row for s0 was one of TWO s0 reference legs: the second (STAGE3-s0-tg120k-b, 15:06-15:11, fresh engine pid 2917235, exit 0, mem block present) measured PP 537.1 / TG 33.5 / wall 265.9. s0 tg120k is n=2: TG 37.2 and 33.5 — the reference itself swings -10% run-to-run at fixed config, the cleanest noise evidence in the window.
2. Knob provenance reworded: knob state is proven per arm from the arm configs and, for s0, the prompt tier's 0-requests close line; the /proc environ capture printed ABSENT for every arm (a broken BOOTENV loop in diag_boot.sh:144-145) — the base record's environ claim came from the parent's own out-of-band /proc reads (narrative, not an artifact in the evidence tree); the artifact-backed proof is the arm configs.
3. Memory floor: max_rss lower bound 36,484 MiB (not 36,520); card3 spans 16,235-16,236.
4. The tg120k corpus is 119,919 tokens (the serve-line fact; the base record's ~119,998 estimate came from the wrong byte/token ratio).
5. dec144k s6 dPP is -3.0%, not -2.9%.

## tg120k with n=2 (cold 119,919-token reads)

| arm | TG r1 | TG r2 | mean | dTG vs s0 mean | PP r2 | read r2 (s) |
|---|---|---|---|---|---|---|
| s0 | 37.2 | 33.5 | 35.4 | — | 537.1 | 223.3 |
| s1 | 42.8 | 40.9 | 41.9 | +18.4% | 515.6 | 232.6 |
| s3 | 43.9 | 40.7 | 42.3 | +19.7% | 539.8 | 222.2 |
| s6 | 31.5 | 35.9 | 33.7 | -4.7% | 543.3 | 220.7 |

Both s1 draws beat both s0 draws; same for s3. The no-Q8K arms' +15-18% from the first pass is REAL (reproduced on fresh boots); s6's dec144k +19.0% did NOT reproduce (four further draws, all in the pack) — that reading was a noise draw.

## tg200k (cold 202,277-token reads, n=2 per arm)

Corpus: tg200k.ctx1119819.bin = dec144k + newline + pp239k concatenated (1,119,819 bytes, sha256 5d0f4edd1ac27e469d5ca87a4f666c0cd3df3e2b8e280524f3bbe361f8b5682f, true count 202,277 tokens, fits max_context 262,144). Corpus fault: the first attempt cut pp239k to 270,445 bytes on its header's claimed ratio, but the asset's real ratio is 5.537 B/token — it tokenized to 48,860 tokens. The bad-corpus run (15:11-15:21, between s0-tg120k-b and the rebuilt s0-tg200k-r1) fired twice on the same boot: one attempt cancelled mid-read (48,855 of 48,860 read in 106.9 s, 0 generated, 3 checkpoints cancelled) and one attempt completed (48,860 read in 109.5 s = 446.2 tok/s, 513 generated = 32.9 tok/s, 3 checkpoints) — BOTH discarded, no data taken into any table; the driver then also fired a warm follow-up pair on that prompt. No leg record with ctx 270445 exists; the attempt left elog lines only.

| arm | PP r1/r2 (mean) | dPP | TG r1/r2 (mean) | dTG | read mean (s) | d read |
|---|---|---|---|---|---|---|
| s0 | 576.1/583.6 (580.0) | — | 32.9/31.5 (32.2) | — | 348.9 | — |
| s1 | 584.3/589.7 (587.0) | +1.2% | 32.5/33.3 (32.9) | +2.2% | 344.6 | -1.2% |
| s3 | 588.8/591.0 (589.9) | +1.7% | 31.9/39.2 (35.6) | +10.4% | 342.9 | -1.7% |
| s6 | 586.8/576.6 (581.7) | +0.3% | 33.7/31.8 (32.8) | +1.7% | 347.7 | -0.3% |

TG falls for every arm at 200k vs 120k (decode slows with context). s3's TG spread is wide (31.9 to 39.2, the 39.2 draw generated 512 tokens vs 774 on r1); s1 is tight. s6-r2 had a self-recovered hiccup: one 202,277-token read cancelled at 340.5 s (0 generated, 6 checkpoints cancelled — the same silence-watchdog class as the s4 120k incident), the driver's retry landed at 350.8 s; PP/TG from the retry are valid, the wall (735.1 s) is not comparable.

## Verdict

- The tier-on TG gain at 120k ctx is CONFIRMED: the bare tier and PIPE both +18-19% vs tier-off, reproducible across fresh boots. s1's config IS the live champion tuple, so this is the tier's value, not a new win over prod.
- PIPE (s3) over the champion (s1): never worse anywhere measured, best at long ctx (+1.7% PP, -1.7% read, +10.4% TG mean at 200k — TG spread wide). A zero-cost env-var upgrade recommendation for the operator; NOT promoted (the agent promotes nothing).
- s6 (DEEP_TOK 16384) eliminated: no reproducible TG gain; the dec144k +19.0% was noise.
- Q8_K remains TG-harmful at long ctx: every Q8K arm trails the no-Q8K arms at 120k; Q8_K is not in any recommended config.
- The no-lever recommendation from the base record is REVISED: stage 3 now has a candidate — s3 (PIPE=1, no Q8_K) — pending the operator's promotion decision. F4 (PP) remains unmet; TG is the confirmed win axis; stage 4 (F3) still governs the architecture path.

## Memory trail (the 12 confirmation legs)

max_rss 36,484-37,548 MiB; max swap 2,056-2,632 MiB; min_avail 9,187-11,943 MiB; VRAM card2 16,339 / card3 16,235-16,236 / nvidia0 7,143 MiB — identical profile to the base window; no lever shifts it.

Evidence: records/STAGE3-{s0,s1,s3,s6}-tg120k-b, -tg200k-r{1,2} under bench/fault-va/out/diagnostic-2026-11-28/records/; engine elogs under helper-stage3-window-20261202/logs/ (serve lines quoted above, read with tr -d '\0'); the discarded bad-corpus attempt is evidenced by the s0 elog's 48,860-token serve lines (the cancelled read, the completed read, and the warm follow-ups) — no leg record exists for it. Delta conventions: dTG cells use unrounded means against s0's unrounded mean (s0 tg120k 35.35; s3 +19.7%, s1 +18.4% = 41.85/35.35 rounded to the table's means, s6 -4.7%); tg200k d-read/d-PP likewise on unrounded means.
