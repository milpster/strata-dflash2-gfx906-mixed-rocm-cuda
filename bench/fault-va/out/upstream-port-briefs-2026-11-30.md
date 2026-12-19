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

## Leg cb275901bb — #5573 early-end STOP hits only its engine (leg 3 in plan order)

| field | value |
|---|---|
| upstream | cb275901bb 2026-11-17 "serve: a request that ends early stops only the engine it ran on, never the engine that replaced it (#5573)" [M git show] |
| files [M --stat] | serve/server.py +3/-0 (2 hunks); serve/test_stop_closed_pipe.py +17/-0 (1 new test) |
| path rewrite | none — pre-move commit, paths already serve/... [M plan MUST-FIX2 table] |
| lands in | serve/server.py (generate() request-start + early-stop finally) + serve/test_stop_closed_pipe.py |
| expected collision [plan §2] | COLLIDES — S3.5, union at the STOP send site. CONFIRMED: both server.py hunks fail context-3. |
| validation [plan §4] | G1 (test_stop_closed_pipe.py test_restart_does_not_stop_the_successor; the STOP-send region is the seam's); G3/G4: default-path byte-identity — the guard only nulls proc on a successor, plain STOP on the same engine is unchanged |
| dry-run | server.py FAIL context-3 on BOTH raw afb8 and afb8+P0 (real shape misses, not offsets — see below). test file: FAIL on raw afb8 (file absent at afb8), PASS on afb8+P0. Porter hand-unions. |

### server.py logic deltas (2 hunks) [M git show -- serve/server.py]

1. generate() request-start (~2772 upstream): +proc0 = self.proc — the engine this request runs
   on, captured at start so a later restart can be detected. Anchor line (upstream):
   'lines_q, stop_line = self.lines, "STOP\n"'.
2. early-stop finally (~2891 upstream): after 'proc = self.proc', insert
   'if proc is not proc0: proc = None' — if a restart replaced the engine, don't STOP the
   successor's request. Precondition in upstream's context: 'proc = self.proc' + the ValueError
   comment + 'if self.can_stop and proc is not None:' (upstream ALREADY carries this proc-local /
   ValueError pre-refactor; our afb8 raw does NOT).

### Why both hunks fail context-3 (measured [M patch --dry-run])

- Raw afb8: Hunk #1 FAILED at 2772, Hunk #2 FAILED at 2890 (2/2 fail). -F3 "succeeds" — a TRAP:
  fuzz drops to 1-line context and inserts against non-matching neighbours; the plan's step 5
  (verify the region marker is LIVE not dead-path) is the mandatory backstop.
- afb8+P0 (port-briefs-p0): SAME 2/2 fail at -F0. The failures are lineage shape, not the P0 edit:
  - Hunk #1 anchor diverges: our tree merged the request-id into the same tuple —
    'rid, lines_q, stop_line = None, self.lines, "STOP\n"' (afb8 line 2855 [M]) — and carries an
    extra 'self.disk_io = None' line. Upstream's 3-line context
    (self.progress.../self.prefill_tok_s_mean = None/lines_q, stop_line = self.lines, "STOP\n")
    matches none of ours verbatim => real miss, not an offset.
  - Hunk #2: after P0 the finally already reads (port-briefs-p0 lines 3007-3012 [M]):
    'proc = self.proc' / 'send = stop_line' / keep-upgrade / 'if self.can_stop and proc is not None:'.
    Upstream's hunk expects a simpler finally (its own pre-union form), so context-3 misses.

### The pre-decided union this becomes (plan §3 blk 3370)

Guard-then-payload: their proc0 guard picks the target, our payload carries keep. Concrete merged
region on top of afb8+P0:

    # at request start, after: rid, lines_q, stop_line = None, self.lines, "STOP\n"   (afb8 ~2855)
    proc0 = self.proc            # #5573: the engine this request runs on; a restart is detected at the send

    # in the early-stop finally (post-P0 3007..3012), insert the guard right after 'proc = self.proc':
        proc = self.proc
        if proc is not proc0:            # #5573: a restart replaced the engine; never STOP the successor
            proc = None
        send = stop_line
        if self._keep_on_stop and self.can_keep and rid is None and stop_line == "STOP\n":
            send = "STOP keep\n"
        self._keep_on_stop = False
        if self.can_stop and proc is not None:
            ... proc.stdin.write(send) ...

proc0 is in scope at the finally (set at request start) [D]. The proc-local + ValueError pre-refactor
is already in the tree from P0, so #5573 adds only the identity guard — the two fixes compose cleanly
with no double-guard.

### Test side (clean union post-P0)

serve/test_stop_closed_pipe.py does NOT exist at afb8 (raw dry-run: "No such file or directory"), but
P0 creates it (the seam-branch copy, 4 tests incl. test_open_pipe_gets_the_stop + run_case(broken)).
On afb8+P0 the cb27 test hunk applies CLEAN (git apply --check exit 0 [M]) — it inserts
test_restart_does_not_stop_the_successor (+17) into StopOnAClosedPipe before test_open_pipe_gets_the_stop.
No duplicate/shadow: after P0 there is one file, and #5573 adds its one method. (The plan's md5 note
2ad1c64a/9ef1f503 is the residual-lane collision; at this port base the seam copy wins and #5573
contributes only the new test.)

### Validation specifics

- G1: test_restart_does_not_stop_the_successor MUST be green (it is the direct proof the proc0 guard
  landed live); it sits with the other four in test_stop_closed_pipe.py and with the seam
  keep tests — the whole STOP-send family runs together.
- G4 byte-identity: for the DEFAULT path (same engine, plain STOP, no continuation) proc0 == proc so
  the guard is a no-op and send stays "STOP\n" => byte-identical to pre-campaign [D]. Only a
  mid-request restart changes behavior (the intended fix).
- Order dependency: cb275901bb must land AFTER P0 (P0 provides the finally pre-refactor + the test
  file). It has NO dependency on 89ef8456aa or 99b1b27b18.

## Leg 99b1b27b18 — #4759 stalled peer frees the handler (plan order 5; RUN IT BEFORE 89ef8456aa)

| field | value |
|---|---|
| upstream | 99b1b27b18 2026-11-16 "serve: a stalled peer does not hold a handler or the engine's turn (#4759, #2916)" (Amit Tsur; itself a cherry-pick of PR #4759 head eafc55779, based on #2916) [M git show] |
| files [M --stat] | serve/server.py +9/-2 (3 hunks); serve/test_connection_deadline.py +132 (NEW) |
| path rewrite | none — pre-move commit, paths already serve/... [M] |
| lands in | serve/server.py (module constants; make_handler/Handler; the SSE write-timeout block) + new serve/test_connection_deadline.py |
| expected collision [plan §2] | "low; near continuation region" — CONFIRMED CLEAN: zero collision on both bases |
| validation [plan §4] | G1 (test_connection_deadline.py, new file); G3/G4: no request/compute path touched |
| dry-run | PASS on the pristine carrier (git apply --check EXIT 0; hunks at offsets -11/+81/+68 [M patch -F0]) AND on afb8+P0 (EXIT 0). test_connection_deadline.py: new file, applies as-is (absent at afb8 — confirmed by the clean add). |

### server.py logic deltas (3 hunks) [M git show -- serve/server.py]

1. Module constants (~402 upstream / afb8 ~392, right after ENGINE_READY_S):
   PEER_STALL_S = _timeout_env("STRATA_PEER_STALL_S", 120.0) — comment: a stalled peer must
   release the request turn; 0 preserves unbounded socket waits (a test knob, no user setting).
2. Handler class head in make_handler (~7619 upstream / ~7700 ours): +timeout = PEER_STALL_S —
   BaseHTTPRequestHandler.timeout, a per-socket-operation stall bound on EVERY handler socket op
   (an idle connection can no longer hold a handler thread forever).
3. SSE stream setup (~8666 upstream / ~8738 ours, after end_headers): the stream-write bound
   becomes the MIN of the two rules — 'limits = [x for x in (STREAM_WRITE_TIMEOUT_S, self.timeout)
   if x]' replaces 'if STREAM_WRITE_TIMEOUT_S > 0:', and 'self.connection.settimeout(min(limits))'
   replaces 'settimeout(STREAM_WRITE_TIMEOUT_S)'. (#4271 semantics kept: a stuck write still ends
   as OSError: disconnected.)

### Collision points vs the carrier

None — all three regions are untouched by seam code (the generate() STOP site, the continuation
loop, the READY parse all live elsewhere; hunk 3's SSE block is in the HTTP layer, downstream of
the engine iterator). Measured: clean apply on raw afb8 AND on afb8+P0. The plan's "low; near
continuation region" is accurate but conservative: no overlap exists at all.

ORDERING ROLE (ties to the 89ef8456aa brief): this leg CREATES the PEER_STALL_S constant that is
hunk #1's trailing context for 89ef8456aa at afb8 — land 99b1b27b18 FIRST, then 89ef8456aa applies
at context-3 with no fuzz. This leg itself depends on no other leg.

### Validation specifics

- G1: serve/test_connection_deadline.py (new, 132 lines) lands as-is and must run green — the
  direct proof the timeout wiring is live.
- G3/G4 byte-identity [D]: with defaults limits = (STREAM_WRITE_TIMEOUT_S=60, PEER_STALL_S=120)
  → min = 60 = the old single timeout, so the streaming-write path is byte-identical until someone
  sets STRATA_PEER_STALL_S below 60. Behavior deltas off the default path: a peer whose single
  socket op stalls > 120 s is dropped (the fix's purpose); per-OP, not per-request.
- No G2 surface (nothing in tests/terminal/setup touches these regions).

## Leg 33cfc83aa8 — #5924 fit_max_tokens never shortens below answer room (leg 6 in plan order)

| field | value |
|---|---|
| upstream | 33cfc83aa8 2026-11-16 "serve: fit_max_tokens never shortens max_tokens below room for an answer; below it, the context 400 (#5924 part 1)" [M git show] |
| files [M --stat] | serve/server.py +22/-2 (3 hunks); serve/test_context_overflow.py +39 (1 new test in the EXISTING file) |
| path rewrite | none — pre-move commit, paths already serve/... [M] |
| lands in | serve/server.py (constants block; ContextOverflow; the Service room-clamp) + serve/test_context_overflow.py (exists at afb8) |
| expected collision [plan §2] | "low; S3.6 thinking/continuation neighborhood" — MEASURED: NO continuation-region overlap at all; the one dry-run failure is our DS41 constant churn (see below) |
| validation [plan §4] | G1 (test_context_overflow.py in full — the new fit test + test_one_token_of_room_still_answers next-door; ForcedToolChoice untouched); G4 byte-identity on the sanity-row default path (ample room => new branch never taken [D]); the plan's "take_drained_tokens must still hold" — see ordering |
| dry-run | server.py: FAIL context-3 — Hunk #1 FAILED at 224, #2 OK (offset -6), #3 OK (offset +101) [M patch -F0]. Test file: PASS (git apply --check EXIT 0). Hand-union needed ONLY at hunk 1. |

### server.py logic deltas (3 hunks) [M git show -- serve/server.py]

1. Constants (~224 upstream): FIT_MIN_ROOM = 1024 and def fit_floor(ctx) =
   max(1, min(FIT_MIN_ROOM, (ctx - CTX_SLACK) // 4)) — the least room a fit-shortening may leave
   (a quarter of a small context; big contexts get the full 1024). CTX_SLACK exists at afb8 (294) [M].
2. ContextOverflow (~312): __init__ gains min_room=None kwarg (stored); anthropic_text() gains the
   FIRST branch: if min_room -> 'prompt is too long: P tokens > (context-CTX_SLACK-min_room)
   maximum; <strata sentence>' — the wording Claude Code compacts on, ahead of both existing shapes.
3. Service room-clamp (~6080 upstream / 6174 afb8, the 'elif max_new > room:' branch): when
   fit_max_tokens AND room < fit_floor(ctx): forget_prompt + raise ContextOverflow with min_room=
   floor BEFORE anything is generated ("the prompt (N tokens) leaves R of the C-token context,
   fewer than the F an answer needs ... send max_tokens R or less"). The old shortening survives
   when room >= floor; the old 'not fit_max_tokens' 400 follows unchanged.

### Collision points vs the carrier (measured)

- Hunk #1 fails for a NON-seam reason: between ANSWER_ROOM_MIN_CAP and ANSWER_RESERVE_MIN our tree
  carries two DeepSeek-V4.1 constants afb8 lines 223-224: DS41_DEFAULT_BUDGET, DS41_SMALL_CAP_MIN
  [M] that upstream's context doesn't have — our-side churn in the same 3-line window. patch -F2
  inserts "succeeded at 223 with fuzz 2" (position correct but fuzz-matched). Porter rule (plan
  MUST-FIX2 step 3 forbids a fuzzed landing on a silent success): hand-insert the 7 lines right
  after ANSWER_RESERVE_MIN (line 225), before the '# #123' comment, then grep 'def fit_floor' to
  prove it is live.
- Hunk #2 (ContextOverflow) and #3 (room-clamp 6174) apply CLEAN on raw afb8 (offsets -6/+101) and
  are identical on afb8+P0 — no P0 interaction [M].
- Ordering vs the seam (the plan's S3.6 worry, resolved by measurement [M]): the room-clamp sits at
  6174, the continuation loop's keep-closure region at 6568+ — 394 lines apart, different
  functions of Service. The hunk is a PRE-generation gate: it can only refuse a request (400)
  before tokens flow; take_drained_tokens/_keep_on_stop bookkeeping is untouched. Residual
  behavior note [D]: a continuation re-issue builds 'prompt + seg + extra' and re-enters the
  request path, so a grown continuation whose room fell below the floor now 400s where it used to
  shorten to ~221 and truncate — that is the fix's intent, but G1's continuation tests must stay
  green because of it.

### Test side (clean)

serve/test_context_overflow.py at afb8 is BYTE-IDENTICAL to 33cfc83aa8~1's copy (md5 b30fc5e1…
both [M]) — the +39 test fits_never_shortens_below_room_for_an_answer applies CLEAN (EXIT 0), no
fold-in rule needed, no shadow risk (unlike test_stop_closed_pipe.py). The test itself imports
FIT_MIN_ROOM/fit_floor (so it doubles as the hunk-1 live-landing grep) and asserts all three API
dialects incl. the Anthropic 'prompt is too long' prefix and the responses context_length_exceeded.

### Validation specifics

- G1: whole test_context_overflow.py green (new fit test + neighbors test_one_token_of_room_still_answers...
  /test_default_service_shortens_an_overshooting_budget — hunk #3 sits on their path); the seam
  continuation tests (AnswerRoomSeam, RunAheadEngine) re-run to prove the pre-generation gate did
  not disturb continuation re-issues.
- G4 byte-identity: the sanity row leaves room >> floor, so hunk #3 is never entered => default path
  byte-identical [D]. G3: nothing on the compute path; TSV unchanged.
- No G2 surface.

## Leg 6520778870 — #6246 gfx906 HIP-compat stream-priority names (gfx906 slice, plan order 1)

| field | value |
|---|---|
| upstream | 6520778870 2026-11-19 "gfx906 build: the HIP compat layer maps the two stream-priority CUDA names (#6246, also #5233, #3986, #4766)" [M git show] |
| files [M --stat] | engine/include/strata/platform/hip_compat/strata_hip.h +2/-0 |
| path rewrite [MUST-FIX2] | engine/include/strata/platform/hip_compat/strata_hip.h -> include/strata/platform/hip_compat/strata_hip.h (exists at afb8 [M]) |
| lands in | include/strata/platform/hip_compat/strata_hip.h (the cuda->hip #define blocks) |
| expected collision [plan §2] | "none (our tree has no upstream HIP-compat churn)" — MEASURED: no upstream churn in our copy, but OUR OWN copy already contains this exact fix (below) |
| validation [plan §4] | G0 (the build IS the gate: dflash2.cpp/verify.cpp/mtp.cpp compile against the compat header); G2 test_gfx906_build_files; G1/G3/G4: zero surface |
| dry-run | FAIL at git apply --check (exit 1) — and this is the CORRECT outcome: the change is ALREADY PRESENT at the carrier. Port = verify-only, NEVER force. |

### Logic delta [M git show]

Two object-like macros in the compat header's device/stream groups:
+#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange (peer-access group)
and +define cudaStreamCreateWithPriority hipStreamCreateWithPriority (stream-create group).
Reason [M commit msg]: the gfx906 source build (-DSTRATA_HIP_GFX906=ON) died in
dflash2.cpp/verify.cpp on the undeclared CUDA names; the compat-layer fix covers all callers
(mtp.cpp too), unlike the #5233/#3986/#4766 variants that patched one file.

### Why this leg is ALREADY-PRESENT at the carrier — do not apply [M]

- Both defines exist at afb8 in include/strata/platform/hip_compat/strata_hip.h, lines 158-159,
  with our comment citing the hip_4.2 exports — added on our lineage via 10715d856d ("gfx906
  (HIP wave64) builds again: ... cuBLAS calls the compat layer does not map") [M]. Occurrence
  count of the two mappings: ours 2 = upstream-tip 2 (nothing missing, nothing extra) [M grep -c].
- Dry-run measured: git apply --check (paths rewritten) EXIT 1. patch -F0: Hunk #1 "succeeds at
  120" ONLY because our placement differs (line 159, not inside the peer-access group) — applying
  would create a DUPLICATE #define; Hunk #2 FAILED (our define at 158 breaks upstream's expected
  adjacency). Forcing is exactly the dead-path/shadow failure plan MUST-FIX2 step 5 exists to catch.
- Porter action: SKIP apply; run the equivalence gate instead —
  grep -c 'hipStreamCreateWithPriority\|hipDeviceGetStreamPriorityRange' over the two #defines == 2,
  and the G0 build compiles the three callers. Record "already present via 10715d856d" as the leg result.
- test_gfx906_build_files [plan: "take with 6246"]: the file EXISTS at afb8
  (tools/test_gfx906_build_files.py [M ls-tree]) and OUR copy already asserts the exact mapping at
  its line 93 [M]. Upstream-tip's variant diverges 16+/77- vs ours [M diff] — its new checks target
  the post-0.2.16 tree we lack (engine/cmake/*.cmake split, strata_pf_own macro, MMQ-out-of-tree)
  and do NOT port onto our layout. Do NOT take upstream's file; run OURS as the G2 gate.

### Validation specifics

- G0: nothing to land — the gate re-proves current truth: the candidate gfx906 build compiles
  (the promoted 36c450bc… pin already carries these defines).
- G2: python tools/test_gfx906_build_files.py (ours) green.
- G1/G3/G4: no surface (build-time #defines only).

## Leg 3b8355b4b4 — #4153 MI50/MI60/Radeon VII recognised in setup (gfx906 slice, plan order 2)

| field | value |
|---|---|
| upstream | 3b8355b4b4 2026-11-19 "setup: the Instinct MI50 / MI60 / Radeon VII (gfx906) is recognised as a card, and setup says what it does not do for it (#4153)" [M git show] |
| files [M --stat] | terminal/setup.py +16/-3 (3 hunks); terminal/tools/test_setup_amd.py +6/-0 (1 hunk) |
| path rewrite [MUST-FIX2] | terminal/setup.py -> setup.py; terminal/tools/test_setup_amd.py -> tools/test_setup_amd.py (both exist at afb8 [M]) |
| lands in | setup.py (AMD card lists + rocm_root wheel-stop) + tools/test_setup_amd.py |
| expected collision [plan §2] | "none; terminal surface, harmless" — MEASURED: hunks 1-2 DO fail, from our-side lineage (no gfx1032), not seam; hunk 3 + test clean |
| validation [plan §2/§4] | G2: python tools/test_setup_amd.py (the setup self-test, runs without a GPU per AGENTS.md) + pytest tests/terminal; G1/G3/G4: none — the terminal setup surface is not on the serving lane |
| dry-run | FAIL at git apply --check (exit 1): setup.py Hunk #1 FAILED@4138, Hunk #2 FAILED@4173, Hunk #3 OK (offset -115); tools/test_setup_amd.py OK (offset +1) [M patch -F0]. Hand-union at hunks 1-2 (below), hunks 3 + test apply as-is. |

### Logic deltas [M git show]

1. AMD_ARCHS (~4138 upstream / 4050 ours): +"gfx906" appended to the arch tuple, with a comment:
   MI50/MI60/VII runs from a source build on a system ROCm 6.x (last line with gfx906 libraries;
   AMD's wheels hold 7.x families only) — setup lists the card but does not drive that build
   (docs/AMD_HIP.md, gfx906 section).
2. AMD_NAMES (~4176 upstream / 4084 ours): +"gfx906": "AMD Instinct MI50 / MI60 / Radeon VII
   (gfx906)" dict entry. AMD_CARDS (~4181 upstream / 4085 ours): the user-visible card-list sentence
   gains the gfx906 clause ("source build on a system ROCm 6.x, setup does not drive it,
   docs/AMD_HIP.md").
3. rocm_root() (~5210 upstream / 5090 ours): +missing_wheels = [a for a in archs if a not in
   ROCM_INDEXES]; if any -> fail("no ready-made ROCm wheels for ...: this card runs from a source
   build, which setup does not drive" / "build the engine per docs/AMD_HIP.md (the gfx906 section)
   against a system ROCm 6.x"). One plain sentence, per #4153's design.
4. tools/test_setup_amd.py test_rocm_index_per_family: gfx906 skipped in the has-wheels loop,
   +assertNotIn("gfx906", ROCM_INDEXES), +assertIsNone(amd_problem({"arch": "gfx906"})).

### Collision points vs the carrier (measured) + the hand-union

- Hunk #1 fails because our AMD_ARCHS (afb8 line 4050 [M]) is
  ("gfx1100","gfx1101","gfx1102","gfx1200","gfx1201","gfx1030","gfx1031","gfx1151") — we never
  merged 0.2.16's gfx1032 addition that upstream's context carries. Our own commit message says the
  upstream patch was itself "merged by hand with the gfx1032 additions that 0.2.16 made to the same
  lines"; our side sits pre-#4153 AND pre-gfx1032.
- Hunk #2 fails on the AMD_CARDS text: our sentence (4085-4088 [M]) lacks the gfx1032 clause
  ("...and the RX 6600 / 6600 XT / 6650 XT (gfx1032), all unvalidated,") that upstream's context has;
  the AMD_NAMES context lines (gfx1150/gfx1152/gfx1103) themselves match.
- Hunk #3 (rocm_root) and the test hunk: clean at offsets — apply as-is.
- Porter hand-union on OUR text, gfx1032 NOT imported (different feature, not ours to land):
  - line 4050: append ,"gfx906" before the closing ) of the tuple: ...,"gfx1151", "gfx906") and add
    the 3-line comment above it;
  - line 4084: change the gfx1103 entry's terminating "}" to "}," and append
    '"gfx906": "AMD Instinct MI50 / MI60 / Radeon VII (gfx906)"}';
  - line 4088: extend the closing sentence from "...docs/STRIX_HALO.md)") to
    "...docs/STRIX_HALO.md), and the Instinct MI50 / MI60 / Radeon VII (gfx906: source build on a
    system ROCm 6.x, setup does not drive it, docs/AMD_HIP.md))";
  - grep gate after landing (plan step 5): grep -c '"gfx906"' setup.py == 2 (tuple + dict).

### Lane truth (why this is cosmetic here) [D]

This box was NOT built by setup.py (source build, ROCm 6.1.0 userspace per AGENTS.md), so the leg
changes nothing the serving lane runs: no serve/, no engine, no runtime. Its value is the Terminal
surface (a VII owner gets the card named + the honest stop message instead of a wheel-index crash)
and keeping the two AMD lists honest for future backports. Upstream flags the text as user-visible
(TEXT-PENDING) — our port keeps upstream's wording verbatim.

### Validation specifics

- G2: python tools/test_setup_amd.py green (incl. the amended test_rocm_index_per_family);
  pytest tests/terminal unchanged but in the same gate run.
- No G1/G3/G4 surface (setup never runs on the serving lane); G0 unaffected (no CMake/engine file).

## Execution rollup — order, dry-run verdict, porter action

Land order (dependency-safe; differs from the plan's numeric order only by moving 99b1 before 89ef):

    P0  ->  99b1b27b18  ->  89ef8456aa  ->  cb275901bb  ->  33cfc83aa8  ->  6520778870(verify)  ->  3b8355b4b4

| leg | dry-run (git apply --check on carrier afb8) | action |
|---|---|---|
| P0 seam server.py | PASS (clean from the carrier) | apply the afb8..bc168 serve/ delta (4 files) |
| 99b1b27b18 #4759 | PASS | git apply + commit -c |
| 89ef8456aa #7060 | FAIL on raw afb8 (hunk #1 needs PEER_STALL_S); PASS after 99b1 | apply AFTER 99b1; drop the docs hunk |
| cb275901bb #5573 | FAIL (both hunks, shape miss) | hand-union the proc0 guard + keep-payload (blk 3370); test hunk applies post-P0 |
| 33cfc83aa8 #5924 | FAIL hunk #1 only (DS41 churn); #2/#3/test PASS | hand-insert fit_floor block; apply #2/#3/test; test_context_overflow.py byte-identical base |
| 6520778870 #6246 | FAIL — ALREADY PRESENT at afb8 | VERIFY-ONLY: grep == 2 + G0 build; do NOT apply |
| 3b8355b4b4 #4153 | FAIL hunks #1/#2 (our pre-gfx1032 lists); #3/test PASS | hand-union AMD_ARCHS/NAMES/CARDS; apply rocm_root + test hunks |

Net: 4 legs apply mechanically (P0, 99b1, 89ef-after-99b1, + the mechanical hunks of 33cf/3b83),
2 need hand-unions on named lines (cb27, 33cf-#1, 3b83-#1/2), 1 is verify-only (6520). No leg lands
on a dead path; every FAIL above has a named root cause and a named hand action.

Cross-cutting facts for the porter:
- 4 of 6 server.py seams (P0, cb27, + the two context-3 survivors of 33cf) touch the request path
  every prompt takes — plan V4-gap-2 byte-identity (G4 default path + G3 same-pack TSV) is the gate.
- Only cb275901bb and 89ef8456aa sit in the plan's S3 collision blocks; cb27 = blk 3370 (union),
  89ef = the blk 1341 neighborhood but never edits the capability parse (no S3.2 edit needed).
- The campaign's server.py deliverable is the seam+fix UNION file (plan R5b); none of these legs
  reach the live :8009 file on their own — engine-pin promotion never does [plan V3/MUST-FIX3].
- All dry-runs ran in /tmp/opencode scratch worktrees at afb8a50553, read-only; nothing was applied
  to the repo tree, no ref moved, no :8009 contact.














