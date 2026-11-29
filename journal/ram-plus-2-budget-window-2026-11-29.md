# RAM +2 GiB budget window (2026-11-29)

Champion tuple (engine 87d26778, helper 9d16742d), fill 7500, swappiness=1, dec144k cold+warm, timings
armed, 1 Hz sampler, :8009 only. Single delta from champion BASE: STRATA_RAM_BUDGET_MIB 36864 -> 38912.

Boot 04:19:40, gen 1 attached. Pool line: STRATA_RAM_BUDGET_MIB=38912: outside_owned=4294967296
pool_bytes=36507222016. pool = 38912 MiB (40802189312) - outside_owned 4096 MiB (4294967296) = 36507222016.
NO clamp. The brief's expected 36566238208 is 56.3 MiB higher (implies outside_owned ~4044 MiB); the +2 GiB
landed as +2.00 GiB on the champion 34359738368, i.e. 36507222016 exactly. Recorded, not forced.
Fill 3934 slots / 7.32 GiB, 67 MiB free. resident experts 11149 (same as champion). Gate line room 36%.

Rows (champion BASE r2 control in the report):
  COLD gen 26.5 (read 293.6 tok/s, 490181 ms), COLD wall 509.316 s, total 524.679 s
  WARM gen 38.6 (15.359 s)
  cached 8846 -> 1757 MiB, min_avail 10748, max_swap 2597, max_rss 39079, VRAM card2/3 16351+16242, nvidia0 7775
  COLD windows 92 @ 104.92 ms, 2.78 tok/win; WARM 86 @ 77.16 ms, 2.98 tok/win
  0 faults.

Framing: the +2 GiB pool costs +2.0 GiB RSS and ~1.5 GiB free RAM and did NOT lift the cold leg (26.5 vs
29.4, -2.9; read -56). The pool store booted empty (resident_pairs=0, hits=0, misses=0), so a cold boot uses
the same 11149 GPU-resident experts and cannot use the RAM tier. The pool is a decode-time warm-store
capacity; the warm row is higher (38.6 vs 33.4) but n=1 and a different cache state. n=1, state-ordered,
honest: no promotion on this row.

No memory pressure (swap flat 2597, min_avail 10748, no fault, disk fine).

Report: bench/fault-va/out/ramplus2-2026-11-29.md.
