REPORT - round readiness ruling applied, 2026-12-08

Scope: bench/fault-va/out/run_lent_ab_driver_20261208.sh (driver) and
bench/fault-va/proof_round_readiness_r1r3_20261208.sh (proof harness, CPU only).
Baseline for "before" = 3602732612, the last commit that touched the driver before this work.

FIVE CORRECTIONS (ruling 2026-12-08)

a) Hard switch covers MemAvailable only; no swap abort branch, ever.
   before: box_state_gate lines 80-83 aborted when swap in use > 0.
   after:  box_state_gate lines 102-127 has no swap branch; line 121-123 says swap is
           printed and never gated. The switch (line 53) is avail-floor only.

b) Flag the per-leg swap DELTA, not occupancy; no threshold.
   before: lines 80-83 threshold on occupancy (sw_mib > 0), no delta stored.
   after:  mem_snapshot 134-141 (occupancy + pswpin/pswpout); contamination_note 147-215
           writes contamination.swap_at_start_mib, swap_at_end_mib, swap_delta_mib,
           pswpin_delta, pswpout_delta (lines 182-191); printed in the note (168-170) and
           per leg in the verdict. No comparison on swap anywhere.

c) START gate 13,312 MiB at the ENGINE-DOWN point, before prep, once per round and before
   each arm; never at leg time.
   before: one gate before the loop (line 107), loop at 110.
   after:  round gate line 280; per-arm gate line 289 (previous arm's stop has run, so the
           read is engine-down and before prep). 13,312 appears only in MEMAVAIL_MIN_MIB.

d) The flag must not reuse .INVALID.
   before: no post-leg flag at all (success just continued).
   after:  distinct contamination field (line 182); .INVALID is written only when
           LENT_AB_ENFORCE_LEG_INVALID=1 AND record min_avail < 11,264 (line 205).
           Default writes no marker for any leg.

e) Verdict prints the flag and splits per leg-pair.
   before: no verdict function; only the runner's step verdict.
   after:  round_verdict 217-247, called at 325; prints each leg's min_avail, swap_delta,
           flagged, then pair A (leg1 k2 vs leg2 k1), pair B (leg3 k2 vs leg4 k1) and an
           AGREE/DISAGREE line on the two delta signs.

R3 (stands): DRY_RUN exits non-zero when the start gate would refuse.
   before: local_rc (92-93) then exit 0 (103).
   after:  gate_rc (258), READY/NOT READY, exit "$gate_rc" (275). Touches nothing.

CONSTANTS AND DERIVATION

MEMAVAIL_MIN_MIB=13312 (line 41) - START gate only, engine-down.
  Bad round starts read 11,000 MiB (19:03 preflight) and 8,200 MiB; passing starts read
  17,057 and 20,291 MiB. 13,312 excludes both bad starts by >=2.3 GiB and sits 3.7 GiB
  under the lowest pass. Never at leg time: it would refuse 5 of 6 clean arms
  (spec4 12,829, spec8 13,137, tile32 12,764, tile64 12,818, lent2 12,767).

MEMAVAIL_FLAG_MIB=11264 (line 47) - leg floor, read from the leg record.
  Worst clean leg 12,764 (1,500 MiB margin); best degraded banked leg 10,799 (465 margin);
  hunt legs 10,100/10,228. 11,264..13,312 is the normal clean band: admitted, unflagged.

LEG_ENFORCE_INVALID (line 53) = ${LENT_AB_ENFORCE_LEG_INVALID:-0} - 0 = record and flag
  (default, no marker); 1 = min_avail < 11,264 is marked .INVALID and the round fails.
  Covers the avail floor only. No swap constant exists.

PROOF (bench/fault-va/proof_round_readiness_r1r3_20261208.sh, PROOF_RC=0)
  PASS bash -n driver + harness
  PASS real DRY_RUN passes today's start gate -> zero (rc=0) :: MemAvailable 16722 MiB, swap in use 1448 MiB, READY
  PASS DRY_RUN fixture under 13,312 -> non-zero + NOT READY :: rc=1, MemAvailable 11000 MiB
  PASS DRY_RUN clean fixture -> zero + READY + 4 legs
  PASS 12,900 leg: admitted, NOT flagged, no marker, rc0 :: flagged=False
  PASS 11,000 leg: banked WITH contamination flag, NO .INVALID, rc0 :: flagged=True
  PASS positive swap delta recorded (delta=512, occupancy max=2460 untouched), no marker, rc0
  PASS untouched fixture valid: numbers preserved (min_avail 14000), no marker, rc0
  PASS switch ON: 11,000 leg -> .INVALID + rc1
  PASS switch ON + swap delta only: NO .INVALID, rc0 (swap has NO hard path)
  PASS verdict prints leg flags, both pair deltas, and a positive swap delta
       leg2 ... swap_delta=512 flagged=True; pair A -5.000 s; pair B -4.000 s; AGREE

HASHES
  driver  7128990fcba33cb2813b39d991b9efb9
  harness 1d8ccfbd374c18b145f5574c98c43bca
  commits 0cf6d478689c2d4c6b744463f166ce727476bce9 (driver + R1-R3 + harness)
          0e314705db6392230a0ddb01b3e9a6977a533e4d (harness verdict case)
  No re-pin: the only live md5 pin is the unchanged runner 5842b68d8d2ba922735f138f4af766b4
  at driver:29 and lent_ab_preflight_20261208.sh:9; both still match.

ANSWER: Can any hard path still invalidate a leg on swap alone? NO. Swap is recorded only
(occupancy at start/end, delta, pswpin/pswpout delta); the switch can only invalidate on
min_avail < 11,264.

LIMIT: this cannot detect a leg contaminated without a record min_avail below 11,264 and
without swap growth attributable to the leg (system-wide pswpin/pswpout cannot be
attributed to one process).