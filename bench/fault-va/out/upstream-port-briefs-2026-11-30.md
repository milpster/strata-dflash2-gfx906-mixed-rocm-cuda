# Upstream port briefs 2026-11-30 — execution-ready per-commit reference for the take-set campaign

Documentation only: no code changes, no merges, no builds, no boots, no :8009. The porter executes
from this file; every claim is [M] read from an artifact (git object, tree state) or [D] derived.
Inputs: upstream-update-plan-2026-11-30.md (the approved plan, 2 themes, 6 effective commits + P0),
upstream-analysis-2026-11-30.md (phase 1).

## Method + refs

- Upstream refs: NO separate upstream checkout exists — phase 1 ran "read-only git research on the
  main tree" [M phase-1 header]; the upstream tip 8db8753d IS remotes/origin/main in /mnt/srcds/Strata
  (remote origin = https://github.com/Niko1221/Strata.git, verified 2026-11-30). All git show/diff
  commands below run there against the sha; they are exact regardless.
- Carrier (dry-run target): afb8a50553 = fixer/seam-only-20261130 = the promoted pin's source
  (generate.cpp seam, NO server.py seam). A scratch read-only worktree was used for the dry-runs:
  git worktree add --detach /tmp/opencode/port-briefs-carrier afb8a50553 (removed after the briefs;
  it never touched :8009, the repo refs, or any prod path).
- Our champion source for context: 0c6b2dde97 in /mnt/srcds/Strata-wt-helper-ipc (carrier's base;
  the seam symbols live only on afb8+P0, never on 0c6b2 — plan MUST-FIX1).
- Dry-run rule: rewrite the patch headers through the plan's mapping table, then
  git apply --check <patch> from the carrier worktree; PASS = applies with no fuzz/conflict.
  Nothing was applied to the carrier.
- Commit procedure (corrected per plan round-2 FIX2 — 'git commit -c <sha> -x' is invalid):
  apply rewritten patch -> git add -> git commit -c <sha>, editing the message to append
  "ported from <sha> (path-rewritten)". Provenance rule per plan S2.
- Order (plan S2): P0 first (creates the seam server.py side), then the serve fixes (legs 3-6),
  then the gfx906 slice (legs 1-2) — the brief sections follow the campaign order P0, 89ef, cb27,
  99b1, 33cf, 6520, 3b83. (The plan's table numbers legs 1-6 by theme; legs 3/4 (cb27, 89ef)
  collide with P0's regions, so P0 must precede them; the rest is order-independent.)
- Seam symbols that must survive every leg (plan S3): take_drained_tokens, can_keep, stop_keep,
  keep_on_stop, the stdin-STOP keep parse, the READY 'stop keep' line, per-request
  _keep_on_stop/_drained_tokens, the "STOP keep\n" send, the <|im_end|>+REASONING_CLOSE pin.

## Leg P0 — the seam server.py hunks (hand-apply, not a cherry-pick)

| field | value |
|---|---|
| source | bc168f6c31 (fixer/answer-room-seam-20261129 tip); delta = git diff afb8a50553 bc168f6c31 -- serve/ [M] |
| shape [M] | 4 files, 315+/7-: serve/server.py 65+/4-; serve/test_abort_sync.py +70; serve/test_server.py +99/2; serve/test_stop_closed_pipe.py +84 (new file) |
| lands in | serve/server.py + the 3 test files (carrier has none of the seam server.py side: can_keep 0 hits at afb8 [M plan V2]) |
| path rewrite | none — both sides of this diff are our old layout (serve/...) [M] |
| dry-run | PASS — git apply --check of the 470-line afb8..bc168 serve/ patch on the carrier worktree, exit 0 (clean by construction: the diff starts at the carrier; recorded as the artifact command) |
| validation | G1 direct (this leg's own tests ARE three G1 gates); G3 (continuation-prompt content changes = G3's named target); G4 default-path byte-identity (seam fires only on continuation paths) |

### server.py logic deltas (7 hunks) [M git diff afb8..bc168 -- serve/server.py]

1. StrataEngine.__init__ (~1249): +self.can_keep=False (READY 'stop keep' capability);
   +self._keep_on_stop=False and +self._drained_tokens=[] (per-request seam state, beside can_stop).
2. READY parse (~1339): +self.can_keep = "keep" in f[2:] — set-membership parse, same line as
   can_stop = "stop" in f[2:]. (This is the line S3.2 later converts to the token-set parse.)
3. New methods before generate(): keep_on_stop() arms _keep_on_stop for the next early stop;
   take_drained_tokens() swaps-and-returns _drained_tokens.
4. generate() entry (~2862): per-request reset _keep_on_stop=False; _drained_tokens=[] — the
   engine-side twin of S3 blk 22581's reset discipline.
5. finally/early-stop block (~3001): proc = self.proc captured local; send = stop_line, upgraded
   to "STOP keep\n" iff self._keep_on_stop and self.can_keep and rid is None and
   stop_line == "STOP\n"; _keep_on_stop reset after arming read; write guarded
   self.can_stop and proc is not None, except (OSError, ValueError). NOTE: the proc-local +
   ValueError catch already carries HALF of #5573's hazard logic (tolerates Engine.close() closing
   stdin before clearing proc) — cb275901bb adds the other half (the proc0 identity guard).
6. drain-to-DONE loop (~3036): lines "T <tok>" -> int appended to _drained_tokens (continue).
7. Service continuation loop (~6601-6842): two getattr-guarded closures — keep_for_continuation()
   (engine.keep_on_stop) and collect_drained() (engine.take_drained_tokens -> seg+raw_ids extend).
   Call sites: the held-</think> stop-id break (#537; also raw_ids.append(t)+seg.append(t) so the
   forced call token enters the exact prefix); the finish="stop" break (seg.append(t); plus
   keep_for_continuation() when self.reasoning_close_retry and parser.state=="reasoning" — the
   #1053 close-then-continue path); the forced-budget wrap break (thought>=budget && parser.clean
   && not detok.pending()); the force/opens break. collect_drained() runs at BOTH prompt-rebuild
   points (the length-continue and the loop bottom) before prompt = prompt + seg + extra.

### Test bundle (travels with P0, plan FIX1 precision) [M]

- test_abort_sync.py: class StopKeepDrain — test_ready_advertises_keep;
  test_a_continuation_stop_keeps_the_tail_and_drains_it; test_a_plain_stop_is_not_upgraded.
- test_server.py: AnswerRoomSeam (+MockEngine RunAheadEngine) —
  test_the_continuation_prompt_carries_the_engine_run_ahead (the drained-token prefix contract).
- test_stop_closed_pipe.py (NEW): StopOnAClosedPipe — test_stdin_closed, test_proc_gone,
  test_broken_pipe_still_quiet, test_open_pipe_gets_the_stop (the STOP-send failure-mode home;
  the cb275901bb leg folds INTO this file — md5 rule per plan: ours(=bc168's copy) wins, upstream's
  variant is diffed and its missing case (test_restart_does_not_stop_the_successor) folded in).

### Collisions

None at base — this leg CREATES the seam side. It pre-shapes exactly the four regions S3 merges
INTO at legs cb275901bb/89ef8456aa: blk 1242 (can_keep coexists with their can_hold/can_hold_batch),
blk 1341 (our keep parse joins their hold/holdb parse -> token-set), blk 3217 (per-request
_keep_on_stop/_drained_tokens vs their batch branch — coexist), blk 3370 (our "STOP keep\n" send +
their proc0 guard — union, guard picks the target, payload carries keep). Test side: the tail region
gains AnswerRoomSeam beside the existing ReasoningCloseRetry/stop-keep tests (plan S3 test home).

### Validation for P0 specifically

- G1: test_abort_sync.py green (carries StopKeepDrain); serve/test_server.py full green including
  ForcedToolChoice (the 5559 <|im_end|>+REASONING_CLOSE pin — P0 must not move it) and AnswerRoomSeam;
  test_stop_closed_pipe.py green. The new keep-capability round-trip test (S3) builds on these.
- G3: the continuation prompt CONTENT changes (run-ahead tokens now enter the prefix), so the
  logprob-TSV-vs-same-pack is the compute twin gate: default path byte-identical, continuation path
  changed only per the seam contract.
- G4/G7: sanity row on the UNION file's boot; byte-identity of the DEFAULT path (no continuation,
  plain STOP) vs the pre-campaign binary — P0's closures are getattr-guarded no-ops when the
  continuation loop never fires [D].
- R5b: P0's server.py is half the UNION file; the other half is legs 3-6 folded in.

