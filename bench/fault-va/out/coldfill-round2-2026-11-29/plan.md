# cold-fill round 2 - leg matrix and admissibility (prepared, not run)

Engine: 0d0fa01a3f (helper-ipc-diet), built gfx906 sha 6bb8a5067b8d2ae5..., ldd verified
(libhipblas.so.2 + libamdhip64.so.6 -> /opt/rocm-6.1.0/lib, librocblas.so.4 -> rocm-gfx906-xnack).
The parent pins the binary into run/round2-20261129/ and records logs/pin.txt before any leg;
run_leg.sh refuses without it, and diag_boot.sh asserts the sha from /proc/PID/exe.

| leg | knobs | what it answers | pass |
|---|---|---|---|
| R0 | none (fill off, window 1) | same-day control; boot cache within 2 GiB of the first-leg reference | request completes; binding-strand disk bytes identical to C0's chunk fingerprint |
| R1 | STRATA_COLD_FILL=2 (evictable pins), MAX_MIB 17203 | liveness, and the hit rate that survives eviction | completes; disk bytes <= 0.75 x R0 |
| R2 | STRATA_COLD_FILL=3 (hard pins), same cap | sized hard pin vs evictable at one size | completes; disk bytes <= R1 |
| R3 | R1/R2 winner + STRATA_POOL_READ_WINDOW=8 | do the two levers interact (W2 never ran) | completes; non-binding excess <= +8 %; binding identical |

Order: R0, R1, R2, then the winner with window 8. Four boots; R3 conditional. R3's config carries R1
(STRATA_COLD_FILL=2) as the placeholder winner - if R2 wins, set R3's STRATA_COLD_FILL=3 in make_configs.py,
regenerate, and record the new config sha in the leg's notes before booting it.

Admissibility (review 2026-11-29 section 5.1)
1. Boot-start page cache within 2 GiB of R0, else re-run and do not judge (logs/<KEY>-boot-cache.txt,
   extract.py checks it).
2. Routing: binding-strand per-chunk expert counts and disk bytes identical to R0 - the same work must
   be asked; extract.py prints both and flags a mismatch.
3. Non-binding strand: duplicate-read excess is an expected cost, bounded at +8 %, reported not a stop.
4. Stop only on: a fault, a refusal, a request that does not complete, or a routing mismatch.

Decision rules, in order (review section 6)
1. a leg that cannot finish the cold request is not a measurement;
2. judge disk reads (miss bytes), never hit+miss;
3. keep a pin only if disk bytes fall >= 25 % with cold TG flat (<= +/-3 %);
4. the probe must be identical within the boot, and any per-leg probe diff against R0 explained before
   a promotion.

Instruments
- extract.py KEY [REF]: per-chunk disk bytes per strand (gpu=%d labeled), routing fingerprint, boot-cache
  delta vs REF, the fill line (cap and its lent/ring/blob reservation), every "pool at the refusal" dump,
  refusals/faults, probe determinism, and the vs-REF disk delta with the -25 % bar.
- Engine boot lines this window relies on: the fill line now prints the cap's terms
  (`lent A + ring B + blob C GiB reserved`) and the arms (`evictable pins` / `HARD pins`).
- Any refusal prints one line: `strata generate: pool at the refusal (<where>): usable=... pinned=...
  lent=... ring=... free=... largest_free=... MiB | capacity=... scratch=... resident_pairs=...
  resident=... hits=... misses=... evictions=... err=...`.

Scripts
- make_configs.py: writes configs/R0..R3.json + manifest.json from the readknob K0 control with per-key
  guards (only exe/log/cache-dir/knobs differ).
- run_leg.sh KEY: boot (diag_boot.sh, WANT_SHA, identity lines incl. the fill cap) -> leg -> probe -> stop.
- extract.py KEY REF: the per-leg verdict rows above.
- probe_text.py: reused from bench/fault-va/out/coldfill-2026-11-29/ (not copied).
