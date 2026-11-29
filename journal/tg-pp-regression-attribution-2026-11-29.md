2026-11-29 (00:00-05:00) TG/PP regression attribution, GUAM mixed-GPU lane
Four windows, all dec144k cold (sha 65594503...) + 512-1024 gen, engine judge field, cold+warm rows per operator 01:05. Champion 87d26778 restored on fill 7500 at 04:39, verified.

TG COLD DEFICIT (era band 29.8-33.7; tonight 23.1-31.3; warm never regressed 30.2-40.2 on 8 legs — cold-request only)
carrier: STRATA_STAGE_TRIM (champion runs it on). Trim off: cold 29.4 -> 23.1 (-21.4 %), wall 465.1 -> 559.6 s. Mechanism is cache capacity, not free speed: expert cache 5,739 -> 4,951 slots, card-1 pairs 5,410 -> 4,174 of 9,216 (-22.8 %), cold windows 90.66 -> 127.74 ms (2.67 vs 2.95 tok/window).
not the carrier: swappiness=1 (split n=2: r1 29.5 with the era draft counter 369/452, r2b 24.3 divergent; oracle verdict not supported); POOL_NOHUGEPAGE (the 03:05 32.9 was a state artifact — gate55 leg N adjacent-boot 28.9, not reproduced; N ran 3.4 GiB LESS cache and was FASTER, i.e. cache-insensitive); RAM+2 GiB (STRATA_RAM_BUDGET_MIB=38912: pool_bytes 36,507,222,016 = +2.00 GiB exactly, no clamp; cold 26.5 vs 29.4; the pool is a decode-time warm store and boots empty; +2.0 GiB RSS, ~1.5 GiB less free RAM; no promotion).

PP (no regression vs the 11-23 era: matched pair 312.5 vs 311.6; all 24 dec144k records 222.8-322.4)
the ~2x vs October 573-611: October = the RAM-arena engine 0.1.45 (outgrown at 46.84 GiB needed vs 43.10 available, engine printed the fallback), 11-18 = session-warmed repeats; the tonight-vs-era gap = the monotone per-chunk decay.
carrier after gate55: THE STAGING PATH (experts_host 93-99.99 % of every chunk wall), cache-INSENSITIVE (291.9-300.0 tok/s across a 7.6 GiB cached_start range; B2, an engine restart with the page cache kept, still read cold 27.6 == A 27.7; B literal impossible — SESSION_RESTORE_PINNED keeps the session in-process). Chunk shape leg-independent: c1 ~500 -> c8 ~322 -> c9 (the 12,816-token chunk) snaps back to ~522 tok/s — the unpriced anomaly.
the 55 % io-prefetch gate: upstream (a561ec504f, Niko1221 2026-10-20, RTX 3060, 43 GB pack, decode +20..34 % measured); decode-only for us — leg C (STRATA_IO_PREFETCH=1) vs A: PP identical (298.2 vs 296.5, walls 502.5 vs 503.8); TG 26.0 vs 27.7 NOT isolated at n=1 (draft-acceptance 66.8 vs 75.4 % explains the delta; C windows cheapest 105.10 ms, prefetch-off N second 106.74).

FAULTS (class closed)
one event 01:27:38, FASTERA-r2 cold read, pid 163446: the prior class on every field (XDMA 0x0, PERMISSION_FAULTS 0x3, MAPPING_ERROR 0x0, RW 0x0, status 0x00800031, 10 sequential 4 KiB pages), on the UNFIXED era binary 15d330ea (built 11-24, before 2c0491368c/5f0ddfcd30; 0 fix gate strings vs the champion's 4). r2b repeat clean; 0 faults on every later boot; memory not implicated (the faulted leg had MORE free RAM).

INSTRUMENTATION now standing
STRATA_PREFILL_TIMING + STRATA_DECODE_TIMING + the 1 Hz sampler on every diag leg; diag_boot.sh refuses unknown argv and has a real --dry-run (adad4f5a6c — the 01:55 incident's fix: a --dry-run token read as K=V and booted during the hold; killed at 180 s, zero measurement impact).

COMMITS 2b7576dcdf memknob, cd937de749 gate55, 27ac46488c ramplus2, 251f20d427 memknob corrections, 489820cbc6 journal, 0580623ef0 + 5b70533150 oracle reviews, adad4f5a6c guard fix. Reports: bench/fault-va/out/{memknob,gate55,ramplus2}-2026-11-29.md + review-tg-ab/. Gate55 corrections in flight (04:4x dispatch).

REMAINS the cold-fill of the ~12.4 GiB deterministic working set into the 32 GiB pool (no code path exists; the biggest PP lever); the c9 snap-back anomaly; STRATA_SWAPIN_DEPTH / STRATA_STAGER_BATCH (untested); the helper-ipc host-row decode lane (GPU-idle-on-host 21 % per window); the warm-decode prefetch candidate (not isolated, n=1); boot hygiene (swap residue and cache state — the best separator all night, rho -0.85).
