# addendum 2026-12-03 ~13:00 — the containment remeasure: the class match is now COMPLETE BY MEASUREMENT

the remeasure (the parent, :8009, the exact faulting tuple): the repro pair was re-pinned (engine 4b8251e9 + helper 2204741d, run/fsclamp-prefault-pin-20261203), booted cold per attempt, the tg120k leg fired under the passive maps probe (bench/fault-va/fault_maps_probe_passive.py, armed with the NEW --supervisor flag so it watched the TRIAL elog — the oracle's live blocker: the probe's hardcoded prod supervisor had it blind; fixed this day).

attempts: leg 1 clean (exit 0, 424.3 s), leg 2 cache-reused (not a valid attempt), boot-2 cold leg clean (429.0 s), then the bounded loop (prefault_repro_loop.sh, on-disk): FAULT REPRODUCED on loop boot 1 (engine 3933314, leg rc=1, died in the leg).

THE CAPTURE (bench/fault-va/out/fault-maps-passive-20261203/capture-20261203-124316.md):
  the new fault VA 0x7f5349be7000 (GPU node-2, 'Page not present or supervisor privilege') sits at offset 0x42cde7000 inside the 32768.00 MiB rw-p [anonymous] VMA (0x7f4f1ce00000-0x7f571ce00000) — THE MANAGED POOL — present in 240 of 240 pre-fault ring snapshots (outcome STABLE), VmSwap 0, VmRSS 38.3 GiB at the last pre-fault snapshot.
  the kernel side: 10 no-retry faults at 12:43:15, the same signature field-for-field (mmhub0, ring:24, XDMA UTCL2 client, IH 0x12 VMC, PERMISSION_FAULTS 0x3, read), pid 3933314.
  => the 03:44 fault and this repro are the SAME, MEASURED class: the old pool->copy fault (an expert blob from the 32 GiB unregistered pool mmap handed to a copy engine; the transient userptr mapping torn down under a second queued transfer -> permission fault on a present page). Gate PASS.
  archived: journalctl-kernel-20261203.log (both fault blocks: 03:44 pid 474397 + 12:43 pid 3933314, 20 fault lines).

the oracle review (APPROVED-WITH-NOTES, oracle-review-fault-recurrence-2026-12-03.md) — its corrections, folded into the record:
  1 the helper-pair story (xmda-fault-recurrence-2026-12-03.md section 3.2) is DEMOTED to 'an uncontrolled difference between the two boots, direction unproven': the report's 314-more-candidates arithmetic was contradicted by its own logs (the faulted boot had 13,873 eligible pairs vs the passed boot's 15,451 — the PASSED boot had 1,578 MORE). The helper slot delta (3599 vs 3913) is a fact, but it is not a per-window copy-in count.
  2 the 03:44 kernel block is 10 faults in 64 KiB across TWO clusters (be6000..be9000 + bf5000..bf7000 at the 12:43 repro; the 03:44 block clusters be7000..bed000 + bf5000..bf7000) — the report's '9 pages in 36 KiB' and the ..bef000 endpoint are wrong.
  3 phase row: the 11-30 band correlated with prefill; tonight's faults land right after the decode window graph captures (verify.cpp:2849/2996) — same class, different phase entry point; the copy-ins that fault run in the decode/verify phase.
  4 naming: the ARM BINARIES are 28c31860 (fix1) and 1d9362ef; 321023f602 is the SOURCE COMMIT. The old-binary tree's citations verified clean (every seam + every current-tree guard, incl. the extra fill_slot_queued unconditional-staging guard at :1054-1096 the report should have listed).
  5 the fsclamp-ref-pin README's provenance line ('source: 321023f602' for the 4b8251e9 engine) is WRONG — do not cite it; the binary's own mtime + the 11-21 journal are the provenance.

what this settles:
  a tonight's 03:44 fault was NOT a new memory problem and NOT a regression of the current binary: it was the PRE-FIX binary (4b8251e9, built 11-21, six days before the first fix) re-faulting its known fault, on a boot that was never the pair it was labelled with (the silent prod-helper fallback).
  b the current arm binary (28c31860, source 321023f602) carries all six fix commits; 14 window legs + the A8 boot ran clean on it; no unguarded pool->copy seam found in it (oracle-verified; residual: the guard is pool-scoped only).
  c the window's measurements stand: no arm keeps, A8 PASS.
fixes landed this day (the operator's ask): the diag_boot guard (5ef1f33d46: a pin without its helper REFUSES loudly; the booted helper's sha is asserted against the pin's) and the probe --supervisor flag (bench/fault-va/fault_maps_probe_passive.py). The old binary should not be booted again outside a fault-repro context; its pin is kept for exactly that.
