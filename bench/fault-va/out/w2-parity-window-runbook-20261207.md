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
- THE LEG-2 VEHICLE (PINNED 2026-12-07 21:1x - the journal's earlier "leg-2 fires ab9_driver
  --prompt-file directly" is WRONG for leg 2 and superseded): ab9_driver CANNOT send the
  faithful multi-turn shape - its --request-template guard REFUSES any template carrying
  "messages" (ab9_driver.py:472-476) and --prompt-file sends a single user message; a single
  concatenated message is the content-only rewrite the conv-copy guards proved mounts a LOWER
  rung. THEREFORE: LEG 1 rides ab9_driver --prompt-file <corpus> --text-out <reply-file> (a
  single user message - the correct shape for leg 1 - with the generated text saved). LEG 2,
  after the re-boot, rides bench/fault-va/w2_leg2_body_20261207.py <corpus> <reply-file> |
  curl -sS -X POST http://127.0.0.1:8009/v1/chat/completions -H 'Content-Type: application/json'
  -d @- (the FAITHFUL [user, assistant, user] array; the engine's prefix match then mounts the
  parked conversation from disk). The leg gate is unchanged and observable: the DISK_RESTORE
  line ("conversation cache: restored N tokens from disk") fires in the leg window or the leg
  is VOID and rerun (server.py:897). Verify at window time that the server accepts the bare
  body (no driver parity pins) - it is the same /v1/chat/completions endpoint with server-side
  defaults; if it refuses a field, mirror the driver's legacy parity body pins.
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

## Residual hazards + leg protocol requirements (the --set-arg oracle Q5, dispositioned 2026-12-07)
- H1 (high): the RE-BOOT (boot 2) goes through port_ab_boot.sh --pair-child DIRECTLY - diag_boot's
  preflight refuses the non-empty cache the leg REQUIRES - so boot 2 gets NO arming proof, NO
  /proc/environ check, NO SANCTIONED gate, NO argv proof from the harness. THE LEG PROTOCOL MUST
  RUN THEM MANUALLY on boot 2: (a) the /proc/<pid>/environ check (the four route-C keys present
  in the engine process), (b) the /proc/<pid>/cmdline argv proof (--adapt-swaps 0 present
  exactly once in the tail), (c) the P_CONFIG sha verified against the plan file (child mode
  never checks it - port_ab_boot.sh:34-41 checks existence only; a stale config would boot
  silently).
- H3 (medium): the VERDICT LINE is the DISK restore line (generate.cpp:20637), NOT the RAM park
  (:20592). STRATA_CKPT_REREAD changes the RAM-checkpoint mount path (:20714-20722 - reads
  again INSTEAD of restoring); it is safe as a SYMMETRIC instrument, set identically in both
  arms.
- H4 (medium): the guard/fault counters are WHOLE-FILE on the append-only log - boot 1's fault
  must not stop boot 2. Segment the evidence on the LAST "engine started:" line.
- H5 (medium): the SAME-L gate is EXPLICIT and MANUAL - assert L_mount == L_reread before the
  hash comparison (nothing in the harness pins L; the round-2 rule, else the comparison is
  vacuous).
- H8 (low): the GUARD setting must be IDENTICAL in both arms (guard on by default costs ~1/3
  of read time + ~100k log lines per read; --guard off is defensible IFF both arms match).
- H2 (high): the W2 legs run under --adapt-swaps 0 - the adaptive tier is FROZEN and the
  residency trajectory differs from prod's 96 (window_pair.py:170-178). W2's tps numbers are
  NEVER presented as the 2*lent verdict (that verdict has its own prod-shaped measurement:
  +4.24% slower, identity-matched, journaled 03:2x).
