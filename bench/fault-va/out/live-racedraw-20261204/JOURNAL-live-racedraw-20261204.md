
## THE LIVE RACE-DRAW LEG LIVE-L1 (2026-12-04 13:24-13:30, parent-run on the LIVE prod boot)

The operator ordered work onto prod NOW; the parent launched the exact gate driver protocol
against the live engine (guards PASS: template 1367e0c0 verified, prompt c773f0e4 verified):
kind=tg (the req0 cold + req1 warm pair), tg120k corpus, fresh key LIVE-L1, MemSampler on the
engine pid, a NEW window dir (out/live-racedraw-20261204 - nothing in the restored n=2 tree).
RESULT: req0 cold wall 255.4 s sha d230cbea94..., req1 warm wall 40.6 s sha 5aa571eee8... -
COLD != WARM, the known B0-class within-leg divergence reproduced ON THE LIVE BOOT.
Memory beside speed: max_rss 36530 MiB, min_avail 9481 MiB, max_swap 4109 MiB.
CORRECTION of my in-flight estimate: the cold prompt is 119919 tokens ~= 8 chunks (chunk 8 was
near the END, not 8 of 41); the ctx 663838 is the engine capacity flag, not the prompt size.
Confounds named: the live boot is the default adaptive config (B0-class), 7.5h warm boot state,
no --prompt-cache 0, no STRATA_ROUTE_STATS, swap residue 4109 MiB, VRAM near-full (a 69 MiB
free warning at request start). This leg is ONE race draw on the live boot; more draws follow
(fresh keys) to sample the race on the serving engine. The recon explorer rides prod between
its turns (its small requests visible in the engine log).

