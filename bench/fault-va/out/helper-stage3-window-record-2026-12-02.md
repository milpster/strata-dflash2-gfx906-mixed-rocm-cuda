# Stage-3 window record — the helper claim-tier levers on the champion tuple (2026-12-02)

Window 12:48-14:49, prod-down, parent-run. Driver: the diagnostic harness (diag_boot/diag_leg/diag_stop), one leg per arm per series, champion sampling defaults (temperature 1.0), cap 1024. Pin: stage3-pin (rpcw-hip sha 3efc369b..., exact every boot, recorded per leg; helper rpcw-cuda sha 2204741d...). Base: the LIVE champion tuple (prod-config-champion-20261201-ports.json; 4-shard --native, kv int8, dflash-block 7) after the 821bc45245 generator/validator repoint. The engine served on :8009 for every arm and every leg.

Levers (env-only on the frozen pin; no engine code change): Q8_K image wire (STRATA_EXPERT_HELPER_Q8K), PIPE async claim lane (STRATA_PREFILL_HELPER_PIPE), DEEP_TOK (STRATA_PREFILL_HELPER_DEEP_TOK — a token cutoff; chunks at/below it take the deep claim caps, above it the run-1 shallow 256/256/64 caps; compiled default 2048; prefill.cpp:5477).

Arms: s0 tier OFF (reference) / s1 tier on, today's tuple / s2 Q8_K / s3 PIPE / s4 Q8_K+PIPE (DT 2048) / s5 + DT 8192 / s6 + DT 16384. Knob state proven per arm from the engine environ (s0/s1/s3 Q8K absent; s2/s4/s5/s6 Q8K=1; PIPE=1 on s3-s6; DT per arm).

## dec144k series (cold 143,893-token read; TG at 144k ctx)

| arm | PP tok/s | dPP | TG tok/s | dTG | read s |
|---|---|---|---|---|---|
| s0 | 587.3 | — | 35.7 | — | 245.0 |
| s1 | 585.7 | -0.3% | 35.4 | -0.8% | 245.7 |
| s2 | 579.0 | -1.4% | 33.3 | -6.7% | 248.5 |
| s3 | 584.9 | -0.4% | 35.1 | -1.7% | 246.0 |
| s4 | 587.4 | +0.0% | 36.9 | +3.4% | 244.9 |
| s5 | 588.4 | +0.2% | 34.7 | -2.8% | 244.6 |
| s6 | 569.9 | -2.9% | 42.5 | +19.0% | 252.5 |

## tg120k series (cold 119,919-token read; the operator-ordered 120k ctx regime)

Corpus: tg120k.ctx663838.bin — a newline-cut prefix of the dec144k corpus, ~119,998 tokens by the corpus byte/token ratio, sha256 c773f0e412ebdc8b3815b59cf9a4f8601c6c2c6757d717d2c1f2c1a101919b36; wired as the diag_leg.sh tg120k case.

| arm | PP tok/s | dPP | TG tok/s | dTG | read s |
|---|---|---|---|---|---|
| s0 | 532.7 | — | 37.2 | — | 225.1 |
| s1 | 531.3 | -0.3% | 42.8 | +15.1% | 225.7 |
| s2 | 513.1 | -3.7% | 37.0 | -0.5% | 233.7 |
| s3 | 542.1 | +1.8% | 43.9 | +18.0% | 221.2 |
| s4-r2* | 506.8 | n/a | 34.5 | -7.3% | 204.3 |
| s5 | 520.3 | -2.3% | 33.2 | -10.8% | 230.5 |
| s6 | 530.5 | -0.4% | 31.5 | -15.3% | 226.0 |

*s4-r2: the rerun after the hiccup; its 120k read reused 16,384 parked conv-cache tokens (so the 0-reused grep does not match it), making its read/PP NOT a clean cold number — excluded from the dPP column.

## Verdict — the operator's three-axis criterion (PP AND TG% AND turnaround)

- PP: flat-to-negative in both series; the best arms (+0.2% s5 @144k, +1.8% s3 @120k) sit inside the day's run-to-run variance. F4's +5% gate is met by NO arm in either series.
- TG: the two series DISAGREE on the winner — dec144k crowns s6 (+19.0%), tg120k crowns s3 (+18.0%) while s6 is the WORST arm there (-15.3%). With temperature-1.0 legs and generated counts varying 445-751 across legs, the TG arm-to-arm deltas are within run noise: NO lever delivers a reproducible TG gain. The dec144k "+19% TG at -2.9% PP" trade read did not survive the second series.
- Turnaround: a -1.7%..+3.8% band; s2 (Q8_K alone) is the consistent loser (+1.4% @144k, +3.8% @120k); no arm improves the read reproducibly.
- Conclusion: at this tuple the claim tier is a net cost on all three axes and the levers are at their ceiling. No adoptable lever config from stage 3. PP viability ends here (F4 fired; stage 2 already dead by F1); TG moves to stage 4, where F3 governs. The helper itself worked throughout (helper=reqs 4,022-6,993 per cold 120k leg, rows ~28k-40k) — the tier serves, but nothing it serves converts into a reproducible wall-clock win.

## Incidents

- 14:19, the first s4 tg120k attempt: the engine stalled mid-120k-read with Q8_K+PIPE on; the server's 300 s silence watchdog ended the engine (issue #481; no kernel OOM/segv in dmesg; the supervisor respawned the pair). The operator called it a GPU hiccup; the 14:30 rerun on the fresh generation completed clean (246.53 s wall). One occurrence, not classified as a lever fault per the operator's call; the rerun's conv-cache residue is flagged above.
- The window's first boot attempts failed (the arm generator/validator still pointed at the stale swift15 base whose pack-dir-symlink-only --native killed the engine at startup); fixed by repointing at the live champion tuple — committed 821bc45245 on helper-ipc-diet.

## Memory trail (per leg, the driver's mem block)

max_rss 36,520-37,183 MiB; max swap 1,773-2,518 MiB; min_avail 9,582-11,707 MiB; VRAM identical across every arm: card2 16,339 / card3 16,235 / nvidia0 7,143 MiB. No lever shifts the memory profile; the 37,183 MiB peak is the s4 post-respawn generation.

## Boot-state confounds

Cards idle at 700 MHz between arms (manual dpm, printed per boot console); loadavg 2.8-7.9 across the window; swap residue 1.8-2.5 GiB as named in the memory trail; no game running this window.

Evidence: records/STAGE3-* under bench/fault-va/out/diagnostic-2026-11-28/records/ (both series, per-leg mem blocks, elog slices, engine shas); engine elogs under bench/fault-va/out/helper-stage3-window-20261202/logs/ (the serve lines quoted above, read with tr -d '\0').
