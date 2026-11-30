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
## Leg 89ef8456aa — #7060 READY wait moves with slow disk (leg 4 in plan order)

| field | value |
|---|---|
| upstream | 89ef8456aa 2026-11-24 "fix(serve): the engine's READY wait moves while the engine shows it is working, so a slow disk is not cut off at 15 minutes (#7060)" [M git show] |
| files [M --stat] | terminal/serve/server.py +69/-4; terminal/serve/test_ready_deadline.py +170 (NEW); docs/DETAILS.md +3/-1 |
| path rewrite [MUST-FIX2] | terminal/serve/server.py -> serve/server.py; terminal/serve/test_ready_deadline.py -> serve/test_ready_deadline.py (NEW in our tree [M plan table]); docs/DETAILS.md -> docs/DETAILS.md = OPTIONAL doc hunk, [D] skip per plan (our DETAILS.md carries our measured rows) |
| lands in | serve/server.py (engine start/wait path) + new serve/test_ready_deadline.py |
| expected collision [plan §2] | "COLLIDES — S3.2 READY parse region" — see dry-run: the measured failure is NOT the parse region |
| validation [plan §4] | G1 (test_ready_deadline.py — the leg's own unit suite); G2 (pytest tests/terminal); G3/G4 unaffected on compute (start-only, no prompt/continuation change — see below) |
| dry-run | FAIL at default context; PASS with ordering fix (99b1 first) or fuzz. Detail below. |

### server.py logic deltas (4 hunks) [M git show -- terminal/serve/server.py]

1. New constants + class after ENGINE_READY_S (~460 upstream): READY_CEILING_S=7200.0,
   READY_POLL_S=5.0, and class ReadyDeadline(window_s, probe, now=time.monotonic, ceiling_s).
   __init__: start=now(); deadline=start+window; hard=start+max(ceiling,4*window); seen=_look().
   _look(): tuple(probe()) or None on any Exception. left(): look(); if counters grew
   (any(c>s)) move deadline=min(now+window, hard) when later (sets .moved); return deadline-now.
   elapsed(): now-start. Meaning: ENGINE_READY_S becomes "time without a sign of life", not total.
2. StrataEngine.start READY loop (~887 upstream / 1315 our afb8): ready_deadline =
   ReadyDeadline(ENGINE_READY_S, self._ready_signs) replaces time.monotonic()+ENGINE_READY_S;
   left=ready_deadline.left(); ready_q.get(timeout=min(left, READY_POLL_S)) — the 5 s poll is what
   re-evaluates the moving deadline. (Our afb8 line is 1315 'ready_deadline = ... time.monotonic()
   + ENGINE_READY_S' [M].)
3. Start-failure message (~970 upstream / 1396 our afb8): 'why' uses ready_window; when
   ready_deadline.moved appends "of its last sign of life (it ran Ns in all)" + the
   engine_ready_s / STRATA_ENGINE_READY_S hint sentence.
4. New method _ready_signs() (~1236 upstream / 1610 our afb8, before _ready_pump): returns
   (os.path.getsize(self.log_path), psutil.Process(self.proc.pid).io_counters().read_bytes),
   each 0-guarded — the two counters ReadyDeadline polls.

### Collision points vs the carrier (measured)

- NO overlap with the seam. P0's can_keep parse ('self.can_keep = "keep" in f[2:]') sits at
  server.py ~1342 in the READY capability parse; this leg's hunks are the READY WAIT MECHANICS
  (start loop 1315, why-message 1396, _ready_signs 1610) — a different, earlier block. They do not
  touch the parse line or blk 1341/1242. The plan's "S3.2 READY parse" collision label is
  conservative: the real risk it guards (a strict-parser on the capability line) is untouched here
  because 89ef never parses the READY capability tokens. So the S3.2 token-set union is exercised
  by the P0/cb275901bb pair, NOT by this leg.
- Intra-campaign ordering dependency (NEW, not in plan §2 order): hunk #1's trailing context is the
  line 'PEER_STALL_S = _timeout_env("STRATA_PEER_STALL_S", 120.0)', which exists in the upstream
  base (post-#4759) but NOT at afb8. PEER_STALL_S is introduced by leg 99b1b27b18. If legs run in
  the plan's order (89ef #4 BEFORE 99b1 #5), hunk #1 cannot apply at context 3. Fix: land 99b1
  before 89ef, or apply 89ef with patch -F2 (verified). Named in dry-run below.

### Dry-run result [M]

- git apply --check of the rewritten (serve/) patch on the carrier (raw afb8): FAIL, exit 1.
- patch -p1 --dry-run -F0: Hunk #1 FAILED at 460 (missing PEER_STALL_S context); hunks #2/#3/#4
  succeed at offsets +468/+467/+417 (the layout-move line shift); test_ready_deadline.py applies
  clean. patch -F2 and -F3: all 4 hunks succeed (#1 with fuzz 2). git apply --check -C2: still FAIL
  (the blank-line + PEER_STALL_S context mismatch survives context reduction).
- Carrier + 99b1-server.py applied first (ordered scratch /tmp/opencode/port-briefs-order):
  git apply --check EXIT 0, patch -F0 all hunks succeed at offsets +471/+470/+420. => RECOMMENDED
  porter action: reorder so 99b1b27b18 lands before 89ef8456aa, then git apply --check is clean
  with no fuzz. Do NOT rely on fuzz for the constant/class hunk (a fuzzed class insert near a
  missing constant is exactly the "dead path" failure plan MUST-FIX2 step 5 warns about).

### Validation specifics

- G1: this leg's deliverable test serve/test_ready_deadline.py (fake-clock: silent / log-growth /
  disk-reads / ceiling / failing-probe) lands as a NEW file and must run green; it is self-contained
  (imports psutil optionally). No seam assertion in it — it does not gate the seam, only the timer.
- G2: pytest tests/terminal must stay green (the leg is serve-side, so this is a no-regress check).
- G3/G4: the leg changes only the engine START wait, not the prompt/continuation/compute path, so
  the G3 logprob TSV must be byte-identical to the same-pack baseline [D]; G4 sanity row must pass
  on the boot, but the leg cannot change generation. Memory: _ready_signs adds one psutil
  io_counters() poll per 5 s during start only — no steady-state request-path cost [D].



