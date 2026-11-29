# io-prefetch / 55% gate window + NOHUGE attribution (2026-11-29)

Champion tuple (engine 87d26778, helper 9d16742d), fill 7500, swappiness=1, dec144k cold + warm,
PREFILL_TIMING + DECODE_TIMING, 1 Hz sampler, :8009 only via diag_boot/diag_stop.

Static prediction tested: src/prefill/ has zero io_prefetch refs; only call site generate.cpp:8438 plus
per-16-window gate_capacity(); boot line "room for ~N% (helps from 55%)". Gate defaults ON when
STRATA_IO_PREFETCH=1 (expert_source.cpp:1211); STRATA_IO_PF_GATE=0 turns it off. The boot line's
"(STRATA_IO_PF_GATE=0: always)" suffix is fixed text, not the knob's value.

Rows (COLD gen / read tok/s / wall s | WARM gen | cached start->end MiB):
  A  prefetch off (gate default)  room 41%  27.7 / 296.5 / 503.818 | 32.2 | 12,308->4,637
  B  same-boot conv clear         INVALID (143,888 reused; SESSION_RESTORE_PINNED keeps session in-process)
  B2 restart, page cache kept 4,652           27.6 / 300.0 / 499.329 | 35.4 | 8,358->8,662
  N  POOL_NOHUGEPAGE=1 adjacent boot room 40% 28.9 / 291.9 / 514.246 | 32.4 | 8,909->12,838
  C  IO_PREFETCH=1 (gate on)      io prefetch ON  26.0 / 298.2 / 502.527 | 38.1 | 8,710->6,059
All legs max_rss ~37.1 GiB, VRAM card2/3 ~16.35 GiB + nvidia0 7,775 MiB. 0 faults on all three boots.

Verdicts (pre-committed rules):
  Residency vs read path: B-in-boot impossible; B2 (page cache preserved) decays like A (27.6 vs 27.7)
    => READ PATH, not RAM residency.
  Gate decode-only: C vs A per-chunk PP identical (298.2 vs 296.5 tok/s; 502.5 vs 503.8 s) and TG moved
    (26.0 vs 27.7) => gate is decode-only for us, static analysis confirmed; prefetch at 41% room did
    not help cold TG (below the 55% threshold).
  NOHUGE 32.9 at 03:05: N cold 28.9 (inside 23-31 band, not ~32.9) => the 32.9 was STATE, not the knob.
    Pair weak: pre-boot Cached 24,076 (A) vs 11,434 (N) = 12.6 GiB drift (> 3 GiB rule); n=1 adjacent-boot,
    strongest form the box allows. N ran at LOWER cache than 03:05 (8,909 vs 17,180 driver-start) and still
    did not reproduce 32.9, reinforcing state/run-order. memknob NOHUGE row gets "state artefact" attached.

Not run: C2 (IO_PREFETCH=1 + IO_PF_GATE=0) and the second A+B rep — cut first per the brief; C-vs-A already
answers the decision rule.

Fix during the window: the first A boot died 12 generations because I wrote the --conversation-cache-dir as a
relative path; with cwd=v0215 it pointed at a nonexistent tree. Fixed to absolute paths, dirs created, re-booted.

Freed 21 GiB of transient *.sess session cache (disk 31G -> 50G) after extracting rows; caches are regenerable,
not evidence. Engine logs hold the raw lines; records hold the offsets.

Report: bench/fault-va/out/gate55-2026-11-29.md. Commit cd937de749 (no push).

Champion restored 04:16 on fill 7500: gen 1 attached, engine 87d26778, helper fill 3934 slots / 7.32 GiB
(67 MiB free), pool_bytes=34359738368, 11,149 resident experts, completion returns content (2+2 is 4, length).
