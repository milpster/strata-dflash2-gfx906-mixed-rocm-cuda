memory-knob and swappiness window 2026-11-29 (paused incomplete)

Regime: dec144k cold, cap 1024, champion/era tuples, all boots on :8009 through diag_boot.sh.
Operator events: 00:15 rerun the fast-era tuple first; 00:53 vm.swappiness 1; 01:05 report cold AND
warm per leg (standing); 01:37 pause GPU exec after the running leg.

Phase 0 (records only). Fast era W2-B-dec-r2 vs the pin/champion differs in exactly four knobs:
POOL_NOHUGEPAGE 1 -> absent, --conversation-spill-mib 0 -> absent, plus the promotion's
STAGE_TRIM=1 / GEN_ANCHOR=0 / REFILL_STAGE_ALL=1 / SESSION_RESTORE_PINNED=1. RAM budget 36864 and
helper slots 4600 are unchanged; fill is 7000 (era, pin) vs 7500 (champion, operator knob).
vm.swappiness is in no era artifact; the fast era's 1 rests on the operator's recollection only.

Era harness limit: port_ab_boot refuses tonight's own frozen pin (derived config d1eafb4e vs pinned
7c65deb7 - generator drift, config untouched), and a new out dir cannot match a pin that embeds the
per-boot cache path. The exact tuple was therefore booted through the guarded launcher with only the
three harness-owned paths changed (log, sockets, cache dir), diffed and kept in the window configs.

Cold gen tok/s, era band 33.7 / 32.0 / 33.3:
  FASTERA pre-change          25.1 (r1) and 24.3 (r2), walls 517.587 / 619.929 s, reads 311.6 / 254.7
  FASTERA at swappiness=1     29.5 (r1) and 24.3 (r2b), walls 651.235 / 707.199 s, reads 238.8 / 219.0
  champion BASE, one leg      31.3, wall 603.577 s, ran across the 00:53 change
Warm gen tok/s on every leg: 30.2-37.1. The deficit is cold-request only; prefill was faster than the
era on the pre-change legs. swappiness=1 is NOT supported as the carrier: read rate fell further and
both cold rows stayed below the band, though one rep (29.5) sits 4.2 under the band floor, so it is
not cleanly excluded either.

Fault: one GPU memory-access fault at 01:27:38 on the unfixed 15d330ea binary (XDMA 0x0,
PERMISSION_FAULTS 0x3, MAPPING_ERROR 0, RW 0, status 0x00800031, 10 sequential 4 KiB pages, pid 163446,
cold-read phase). Binary predates the 11-27 fix commits and carries 0 of the four fix gate strings.
Base rate ~7 % per 144k cold leg, so 3 clean + 1 fault is n=1 inside it. The faulted leg had MORE free
RAM than both clean legs, so memory and swappiness are not implicated. Repeat on the same binary (r2b)
completed clean.

Paused 01:42: engine stopped via diag_stop.sh, supervisor TERM'd through its state file, check-quiet
rc=0, :8009 not serving. Held at that point: BASE r2, WITHOUT_STAGE_TRIM, WITH_POOL_NOHUGEPAGE, the
champion restore on fill 7500.

RESUME (operator 02:1x "gpus are your again"), all on the champion 87d26778 tuple, fill 7500, sw1:
  BASE r2            cold 29.4 (read 349.8), warm 33.4, wall 465.117 s, min_avail 12,254, swap 2,825
  WITHOUT_STAGE_TRIM cold 23.1 (read 282.4), warm 30.9, wall 559.643 s, min_avail 12,523, swap 2,609
  WITH_POOL_NOHUGEPAGE cold 32.9 (read 274.9), warm 40.2, wall 559.592 s, min_avail 12,537, swap 2,604
Trim is the carrier at n=1: -6.3 tok/s cold (-21.4 %) and -19.3 % on the cold read, with the two
arms 760 MiB apart in page cache (under the 2 GiB rule). POOL_NOHUGEPAGE is confounded, not null:
its boot had 6 GiB more page cache than BASE, so its 32.9 may not be read as a knob effect.
BASE r2's 465.117 s is the window's fastest wall and its 349.8 tok/s the best cold read; the cold
decode is still 2.6 under the era floor. Warm stays healthy on every leg (30.2-40.2).
Resume-leg faults: 0. The 01:55 aborted readiness boot is recorded in the report (harness had no
--dry-run; fixed in adad4f5a6c).
Champion restored on fill 7500 at 03:05: engine 87d26778, helper 9d16742d, gen 1 attached,
pool_bytes 34359738368, trim 4291/5410 slots, 11,149 resident, gates present, completion returns
content.
Report: bench/fault-va/out/memknob-window-2026-11-29.md (COMPLETE).
