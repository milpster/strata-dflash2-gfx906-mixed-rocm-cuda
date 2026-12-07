# W2 anchor-parity window runbook (2026-12-07 draft; fired when the branch + lanes settle)

## The contract (from journal/harness-w2-anchor-w6-variant-2026-11-28.md + the 11-28 journal cites)
Parity tuple: STRATA_GEN_ANCHOR=1 + STRATA_STATE_HASH=1 + STRATA_CKPT_REREAD=1 with
--adapt-swaps 0; compare the MOUNT-BOUNDARY HASH at the SAME L on both ARMS (anchor on/off,
the SAME build - "both builds" was the stale W6-variant remnant; PINNED 2026-12-07 per the
--set-arg oracle Q4; the W2 contract's own language: "0 is the control arm", truthy-only)
(the oracle round-2 rule: pin L, else the comparison is vacuous). W2 has NEVER run - no leg
carries STATE_HASH.

## Route (the journal's own ruling: C is the only route that works today)
- NOT route A/B (a new window id or WINDOW_ENV re-pinning moves the frozen W2 manifest
  pins - completed evidence - and port_ab_boot_plan.py refuses).
- ROUTE C: the diagnostic boot, diag_boot.sh --set-env. ALL FOUR keys are now LANDED
  (2026-12-07): STRATA_GEN_ANCHOR (0|1, atoi-truthy), STRATA_DISK_BEST_TRACE (0|1,
  atoi-truthy, 05:4x), STRATA_STATE_HASH and STRATA_CKPT_REREAD (07:2x - PRESENCE-parsed in
  the engine: getenv(...) != nullptr at generate.cpp :23226/:19857, so any set value
  including 0 ARMS them; the arm accepts ONLY 1).
  THE CONTROL ARM SHAPE (the --set-arg oracle Q4 CORRECTION, 2026-12-07 - the run as
  previously described was BLOCKED: arm 2 with NO env keys prints NO state hash at all - every
  hash print gates on STRATA_STATE_HASH presence (generate.cpp:20061, prints at
  :20592/:20637/:24224) - so the parity datum never exists): the treatment variable is
  STRATA_GEN_ANCHOR ONLY; the instruments - STRATA_STATE_HASH=1, STRATA_CKPT_REREAD=1,
  STRATA_DISK_BEST_TRACE=1 - are IDENTICAL in both arms. ARM 1: GEN_ANCHOR=1 + the three
  instruments + --set-arg=--adapt-swaps=0. ARM 2 (control): GEN_ANCHOR=0 + the SAME three
  instruments + the SAME --set-arg.
  Route C is FULLY ARMED - no harness work remains before a W2 boot.
- THE --adapt-swaps 0 INJECTION (the gap found + closed 2026-12-07, commit 28d3918490): the
  engine default is 96 (generate.cpp:1048) and the derived tuple carries no flag, so route C
  had NO path to the W2 tuple until diag_boot gained --set-arg. USAGE: the argparse '=' form
  is REQUIRED for values starting with '-' (--set-arg=--adapt-swaps=0; the bare form
  mis-parses); APPEND-ONLY in the patcher; allowlisted (only --adapt-swaps, 0..1024); the
  ARG OVERRIDE is recorded in trial_note. Dry-run verified: args tail [..., "--adapt-swaps",
  "0"].
- Boot shape: the proven diag_boot pair-boot (champion-helper pin class), port 8009,
  trial sockets; the parity leg = a prompt leg long enough for a gen-end anchor
  (>=16384 + generation), then a RESTART-style restore (a second request after the park,
  on the SAME conversation) so the DISK mount-boundary path actually runs - the round-2
  lesson: the soak proved in-session only; W2 must force the disk restore.
- Compare: the mount-boundary hash line at the SAME L on both arms (anchor on/off),
  --adapt-swaps 0 in both, same corpus, same boot protocol.

## Gates
- Both allowlist keys present + dry-run shape checks pass BEFORE any boot.
- The disk-restore line must EXIST in the W2 leg window (else the leg did not exercise
  the path - void, rerun with a real conversation restart).
- The hash comparison is the verdict: identical at same L = parity holds; divergence =
  a defect, escalated to the oracle before any default flip.
- The 2*lent tps-leg verdict rides WITH this: the default flip (conv_cache.hpp:135) needs
  BOTH the parity pass AND the operator's 2*lent decision.

## Preconditions
- The anchor fixer lane landed + verified (the trace knob exists: M1 - it feeds the same
  boot, one window can carry both measurements).
- Prod window discipline: stop-prod -> W2 legs -> restore-prod (the runbook's standing
  order; the machine stays untouched mid-window).
