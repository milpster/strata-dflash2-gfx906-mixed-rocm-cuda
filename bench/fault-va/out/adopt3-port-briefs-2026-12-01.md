# ADOPT-3 port briefs 2026-12-01 — execution-ready per-commit reference for the next take-set (#6107, #6471, #7546)

Documentation only: no code changes, no merges, no builds, no boots, no :8009, no run/, no push. The porter
executes from this file; every claim is [M] read from a git object / tree state, [D] derived from our code,
[S] static analysis not run, [U] unresolved. Format follows upstream-port-briefs-2026-11-30.md.

## Method + refs

- Survey source: bench/fault-va/out/upstream-prs-survey-2026-12-01.md — the three ADOPT rows and their premises.
- PR heads (all OPEN upstream, refs/pull/N/head; gh unauth on this box [M], used git ls-remote + git fetch in the
  main tree /mnt/srcds/Strata, remote origin = https://github.com/Niko1221/Strata.git [M]):
  - #6107 2cd8402263 2026-11-16 florian862-art "serve: a stalled request body ends the request, not the handler thread"
  - #6471 82ece4eba6 2026-11-21 Llr "[Engine] serve: send STOP when closing a batch admission mid-prompt"
  - #7546 ace96811eb 2026-11-30 s.anastasiou "serve: preserve tool prefix and suppress calls for tool_choice none"
  All three fetched clean; diffs held at bench/fault-va/out/adopt3-scratch/pr{6107,6471,7546}.patch (scratch, not committed).
- Carrier (dry-run target, the port branch the take-set lands on): dcc35064f4 = fixer/upstream-ports-20261130
  ("upstream-ports-20261130: rollup of the G0 phase-1 port campaign onto carrier 7f68dd9db7") [M git rev-parse].
  This tree ALREADY carries the 6 promoted ports (P0 seam, 99b1 PEER_STALL_S, cb275901bb proc0 guard, ...), so the
  ADOPT-3 premises and collisions below are stated AGAINST dcc35064f4, not the bare champion.
- Scratch worktree (read-only, removed after): git worktree add --detach /tmp/opencode/adopt3-carrier dcc35064f4.
  Never applied, never touched :8009 / refs / prod. Same lane pattern as the 2026-11-30 briefs.
- Path map (identical to the 2026-11-30 briefs MUST-FIX2 table): upstream `terminal/serve/<f>` -> our `serve/<f>`;
  `engine/...` -> `(include|src|metal)/...`. #6107 is a PRE-move commit (paths already serve/...) -> NO rewrite.
  #6471 and #7546 are POST-move (terminal/serve/...) -> rewrite terminal/serve/ -> serve/ before apply. Rewritten
  patches built with sed 's#terminal/serve/#serve/#g' (verified: all diff headers read a/serve/, none read terminal/).
- Dry-run rule: rewrite headers through the map, then `git apply --check <patch>` from the carrier worktree.
  PASS = applies with no fuzz/conflict. For the FAILs, `patch -p1 --dry-run -F0` gives the per-hunk verdict and offset.
  Nothing was applied to the carrier.
- Order independence [D]: the three are surface-orthogonal (#6107 = HTTP layer/handler socket; #6471 = the batch
  admission finally in StrataEngine; #7546 = the tool_choice path in frontend/responses/server routes), so they may
  land in any order EXCEPT that #6107 and the already-landed 99b1 collide on the single Handler.timeout attribute —
  see the #6107 collision block; that is a union against LANDED code, not a #6107-vs-#6471-vs-#7547 ordering issue.

## #6107 — a stalled request body ends the request, not the handler thread (HTTP body deadline)

| field | value |
|---|---|
| source | 2cd8402263 (refs/pull/6107/head) [M git fetch+log] |
| shape [M --stat] | 2 files, 90+/3-: serve/server.py +25/-3 (5 hunks); serve/test_body_timeout.py +68 (NEW) |
| path rewrite | NONE — pre-move commit, paths already serve/... [M diff headers a/serve/...] |
| lands in | serve/server.py (CHUNKED_BODY_MAX constants block; make_handler's Handler class; _read_chunked; _body) + new serve/test_body_timeout.py |
| dry-run | **git apply --check EXIT 0 (PASS, all 5 hunks at offsets +293/+294 [M patch -F0])** — BUT the PASS is a trap: it collides with the already-landed 99b1 (see Collisions). Porter must hand-union one line, not blind-apply. |
| validation | G1 (serve/test_body_timeout.py, NEW self-contained suite); G4 default-path byte-identity (the deadline binds only a stalled/half-open client — a normal request is unchanged [D]); G3/G2 unaffected (HTTP layer, no prompt/compute/terminal change). |

### server.py logic deltas (5 hunks) [M git show -- serve/server.py]

1. Constants (~7536 upstream / our 7831): after `CHUNKED_BODY_MAX = 256 << 20` add
   `HTTP_BODY_S = _timeout_env("STRATA_HTTP_BODY_S", 60.0)` with the 5-line comment. `_timeout_env` exists at
   carrier line 352 [M]; returns the float, or None when the env is 0 (= old unbounded behaviour). This is the SAME
   env helper 99b1 used for PEER_STALL_S.
2. Handler class head in make_handler (~7566 upstream / our 7864, after `DRAIN_SECONDS = 5`):
   +`timeout = HTTP_BODY_S` + 2 comment lines — BaseHTTPRequestHandler.timeout, the per-socket-OPERATION deadline
   put on every handler connection (every header read, every body read, and the SSE writes carry it).
3. _read_chunked chunk-header loop (~7605 upstream / our 7893): wrap `line = self.rfile.readline(1025)` in
   `try: ... except (TimeoutError, OSError) as e: raise BadBody(408, "the chunked request body stopped arriving") from e`.
   Our site is byte-identical at carrier 7893 [M].
4. _read_chunked body loop (~7631 upstream / our 7916): wrap `piece = self.rfile.read(min(left, 1 << 20))` the same way.
   Byte-identical at carrier 7916 [M].
5. _body Content-Length read (~7658 upstream / our 7940): wrap `return self.rfile.read(length)` with the same except,
   but also `self.close_connection = True` before the raise (the Content-Length path is non-chunked, so the connection
   ends). Byte-identical at carrier 7940 [M]. Three `except (TimeoutError, OSError) -> BadBody(408)` sites total [M].

### Premise in OUR tree (checked against carrier dcc35064f4, refined vs the survey) [D]/[M]

- The survey's premise "our server has no handler timeout at all" was measured on the PRE-port residual tree. On
  THIS carrier 99b1 (landed) ALREADY set `timeout = PEER_STALL_S` on the Handler class (server.py:7855) [M]. So the
  literal thread-pinning defect (#6107's "blocked in rfile.read() for the life of the server") is **already closed by
  99b1**: a stalled body read now raises socket.timeout after PEER_STALL_S=120 s, not forever.
- What #6107 still adds on top of 99b1 [D]: (a) the stalled read currently surfaces as an UNHANDLED OSError (the
  400/413 BadBody sites exist but there is **no BadBody(408) anywhere in our tree** [M grep]; so a stalled body today
  is a raw socket.timeout / 500-class, not a clean 408 the client can distinguish), and (b) a dedicated, SHORTER,
  separately-tunable body deadline (60 s) decoupled from the 120 s peer-stall. The 408 wording is the user-visible win.
- Handler.timeout is ONE class attribute: 99b1 occupies it with PEER_STALL_S(120). #6107 hunk #2 wants to occupy it
  with HTTP_BODY_S(60). Two `timeout =` lines in one class body -> Python keeps the LAST, so a blind apply makes the
  handler socket deadline 60 s and silently overrides 99b1's 120 s (see collision).

### Collisions (vs the LANDED 99b1 — the named interaction) — MUST hand-union one line

- **Handler.timeout double-assign** (server.py class head): after a blind apply the class reads
  `timeout = PEER_STALL_S` (carrier 7855, from 99b1) then, 9 lines lower, `timeout = HTTP_BODY_S` (from #6107 hunk #2).
  Last-wins -> effective deadline 60 s. [D]
- Downstream, 99b1's SSE write bound at server.py:8892 reads `limits = [x for x in (STREAM_WRITE_TIMEOUT_S, self.timeout)
  if x]` [M]. With self.timeout flipped to 60, the SSE stream-write bound min(60, 60)=60 drops 99b1's intended 60-vs-120
  separation and its comment ("the connection's own PEER_STALL_S deadline stays the ...") becomes false. So a blind apply
  quietly re-tunes a G4-validated 99b1 behaviour. [D]
- **Recommended union (porter, decision flagged for the operator):** keep the body deadline as the single class value is the
  simplest byte-honest union only if PEER_STALL_S is raised to the SAME env; otherwise pick ONE attribute source. Concrete
  low-risk options, either [D]:
  (A) adopt #6107 hunk #2 verbatim and DELETE the 99b1 `timeout = PEER_STALL_S` line, accepting 60 s as the unified
      per-op deadline (and edit 99b1's :8892 comment); OR
  (B) keep PEER_STALL_S on the class (do NOT apply #6107 hunk #2), apply #6107 hunks 1,3,4,5 (the constants + the three
      BadBody(408) read-wraps) only — you then get the clean 408 semantics (the real user-visible fix) at the existing
      120 s; OR
  (C) hand-union: `timeout = min(...) of PEER_STALL_S and HTTP_BODY_S` with both envs live. None of the three is a clean
      git-apply; hunk #2 is the only contested line.
  This is the single place #6107 needs a human call; hunks 1,3,4,5 apply as-is (they are the three byte-identical read
  sites + one constant line).

### Test side

serve/test_body_timeout.py is NEW at the carrier (ABSENT [M ls]) and self-contained: it sets STRATA_HTTP_BODY_S=2 in
os.environ BEFORE import, drives a real serve() with MockEngine, sends a half-body and asserts the handler thread count
returns below baseline within HTTP_BODY_S+8 s (import HTTP_BODY_S is also its live-landing grep for hunk #1). Applies as
a plain new file (no shadow). NOTE: the test asserts the DEADLINE releases the thread, so it pins whichever value the
porter chose above — under union (B) the class timeout is PEER_STALL_S, not HTTP_BODY_S, and the test's `self.assertIsNotNone(HTTP_BODY_S)`
still passes but the release would take 120 s unless the porter also sets the class timeout; flag under validation.

### Validation for #6107 specifically

- G1: serve/test_body_timeout.py green (the BodyTimeout suite — the direct proof the deadline is live and the thread is
  given back). Run with STRATA_HTTP_BODY_S=2 as the file sets it.
- G4 byte-identity [D]: on the default path (a client that sends its whole body, then waits for the answer) no read
  stalls, so the wraps never fire and the request is byte-identical to the pre-#6107 carrier — PROVIDED the union keeps
  the class deadline >= the old effective value or the request completes before any deadline. The sanity row must not
  straddle the chosen deadline.
- G3: nothing on the compute/prompt path (HTTP socket layer only); TSV unchanged [D].
- Not touched: the continuation loop, the STOP-keep finally, the READY parse, the tool_choice path — #6107 is fully in
  the HTTP handler.

## #6471 - send STOP when closing a batch admission mid-prompt (BGEN admission abort)

| field | value |
|---|---|
| source | 82ece4eba6 (refs/pull/6471/head) [M git fetch+log] |
| shape [M --stat] | 2 files, 34+/1-: serve/server.py +4/-1 (1 hunk); serve/test_stream_ownership.py +31 (1 new test in an EXISTING file) |
| path rewrite [MUST] | POST-move commit: upstream terminal/serve/server.py -> serve/server.py; terminal/serve/test_stream_ownership.py -> serve/test_stream_ownership.py. Built with sed 's#terminal/serve/#serve/#g' [M verified: all diff headers read a/serve/...] |
| lands in | serve/server.py, StrataEngine.generate_batched()'s finally (the phase "solo"/"admit" early-stop block, carrier 2763-2774) + serve/test_stream_ownership.py (BatchOwnership class, exists at 604 lines) |
| dry-run | server.py: FAIL (git apply --check EXIT 1; patch -F0 Hunk #1 FAILED at 2267) - two named shape misses, hand-union. test_stream_ownership.py: PASS (git apply --check --include=... EXIT 0) - clean new-method insert. |
| validation | G1 (serve/test_stream_ownership.py::BatchOwnership::test_closing_an_admission_mid_prompt_sends_stop - the direct proof); G4 default-path byte-identity (the STOP fires only when a consumer closes a BGEN admission before its first token; a normal completion never enters it [D]); G3 unaffected (control-line ordering only, no prompt/compute change). |

### Logic delta (1 hunk, two changes) [M git show -- terminal/serve/server.py]

In generate_batched()'s finally, the early-stop block:

- Change 1 (solo branch): upstream rewrites "self._send(\'STOP\')" -> "self._send_for(born, \'STOP\')" (route the STOP
  through the #4451 born-identity guard so a restart cannot make this STOP hit a successor's slot).
- Change 2 (admit branch): BEFORE "line = self._drain_control(\"BADM\", born=born, lines_q=lines_q)" insert
  "if len(out) == adm_from:" / "self._send_for(born, \"STOP\")" - a consumer that left the admission while the engine was
  still READING the prompt (no admission token yet) must send STOP so the engine aborts the read instead of reading the
  whole abandoned prompt while holding the control lines. _send_for exists at carrier 1960 [M]; born and out are in scope
  at the finally [M].

### Premise in OUR tree (carrier dcc35064f4) - CONFIRMED, and two divergences that force a hand-union [M]/[D]

Our finally block (carrier 2763-2774):

    2763  if phase in ("solo", "admit") and self._ctl_erred:
    2764      phase = "none"                      # #1059
    2765  if phase == "solo":
    2766      self._send("STOP")                                  # matches upstream BEFORE line exactly
    2767      if self._drain_control("DONE", born=born, lines_q=lines_q) is None and self.gen == born and self.alive():
    2768          undrained = "DONE"
    2769  elif phase == "admit":
    2770      line = self._drain_control("BADM", born=born, lines_q=lines_q)
    2771      if line and line.startswith("BADM ") and line.split()[2:3] == ["1"]:
    2772          phase = "slot"                                  # MERGED form (upstream uses a split admission_pending)
    2773      elif line is None and self.gen == born and self.alive():
    2774          undrained = "BADM"

The BGEN admission defect is byte-present: a consumer leaving a phase "admit" batch request never sends STOP; it only
drains BADM [D - the survey premise holds verbatim]. Two divergences make a mechanical apply fail:

- Divergence A - adm_from does not exist in our tree (grep -c adm_from == 0 [M]). Upstream's guard "len(out) == adm_from"
  reads a variable that records how many tokens were already generated when THIS admission began, so "len(out) == adm_from"
  is its test for "still reading the prompt, no admission token yet". Our tree has no such marker; the admission's own
  first token is instead marked later at carrier 2695 "gen0 = len(out) - 1" AFTER the BADM/slot transition. Porter MUST
  introduce the marker: add "adm_from = len(out)" immediately before "phase = \"admit\"" (carrier 2633, the admit boundary,
  right after "self.slot_held[slot] = []"), so out is captured at the exact moment the prompt read starts [D]. This is the
  only new symbol the port needs.
- Divergence B - merged BADM test: upstream's context after the BADM drain reads
  "if line and line.startswith(\"BADM \"):" then "admission_pending = line.split()[2:3] == [\"1\"]" (split form), while our
  tree already merged it into "if line and line.startswith(\"BADM \") and line.split()[2:3] == [\"1\"]: phase = \"slot\"" (2771)
  [M]. That trailing context line is what git apply chokes on. DO NOT import upstream's split admission_pending form - keep
  our merged line untouched; the port adds nothing there.

### The hand-union (porter action - the only FAIL that needs one new symbol + one guard)

    # at the admit boundary (carrier 2631-2633), before phase = "admit":
                    self.slot_held[slot] = []               # existing
                    adm_from = len(out)                      # #6471: output length when the prompt read begins (NEW)
                    phase = "admit"                          # existing

    # solo branch (carrier 2766): route through the born guard (upstream change 1):
                        self._send_for(born, "STOP")         # was self._send("STOP")

    # admit branch (carrier 2769-2770), insert before the BADM drain (upstream change 2):
                elif phase == "admit":
                    if len(out) == adm_from:                 # still reading the prompt (no admission token yet)
                        self._send_for(born, "STOP")         # abort the read; the engine stops instead of reading it all
                    line = self._drain_control("BADM", born=born, lines_q=lines_q)
                    if line and line.startswith("BADM ") and line.split()[2:3] == ["1"]:   # our merged form, UNCHANGED
                        phase = "slot"
                    elif line is None and self.gen == born and self.alive():
                        undrained = "BADM"

After landing, grep-gate: grep -c adm_from serve/server.py == 2 (the capture + the guard) and grep -c 'len(out) ==
adm_from' == 1 - proves the new symbol is LIVE, not dead-path (plan MUST-FIX2 step-5 discipline).

### Collisions - NONE vs the landed P0/cb275901bb (named and cleared)

- This is generate_batched()'s finally (method def at carrier 2427), NOT generate()'s finally. P0's "STOP keep" payload +
  cb275901bb's proc0 identity guard live in generate()'s finally (carrier 3085-3092, the stop_line/_keep_on_stop/proc0
  block) - a DIFFERENT method [M]. The two finally blocks never overlap, so #6471 composes with the whole landed seam with
  zero textual collision. The shared concept is "a STOP must respect the engine it was born on"; #6471 applies it to the
  batch admission path via _send_for, the same tool the seam uses - consistent, not conflicting.
- The _send -> _send_for change in the solo branch is upstream's own edit and lands on text our tree matches verbatim
  (2766), so no extra work; it only strengthens the existing #4451 discipline.

### Test side

serve/test_stream_ownership.py exists at the carrier (604 lines; class BatchOwnership at 384; helpers start_busy@401,
finish@410, Client/foreign/expected_reply present [M]). The new test test_closing_an_admission_mid_prompt_sends_stop
applies CLEAN (git apply --check --include=serve/test_stream_ownership.py EXIT 0 [M]) as a method before __main__. It
spies _send and asserts the send order is exactly ["BGEN","STOP"] when gen.close() fires on a None heartbeat of a
SLOWPREFILL admission - so it is the direct proof both that STOP is now sent AND that the port introduced it (a bare
apply that skipped the adm_from capture would NameError here, so the test doubles as the live-landing gate).

### Validation for #6471 specifically

- G1: whole serve/test_stream_ownership.py green, incl. the new test and its BatchOwnership neighbours (STOP now goes out
  for the closed admission; a sibling admission B still gets its exact reply; no foreign tokens). Run it as the leg gate.
- G4 byte-identity [D]: the admit-STOP only fires when phase == "admit" (consumer left before the admission's first token).
  A request that reaches phase "slot"/"done" never enters the changed branch, and the solo branch's _send_for equals _send
  while the engine is the born one (no restart) => default path byte-identical to the carrier.
- G3: nothing on the compute/prompt path; TSV unchanged. G2 (tests/terminal): no terminal/setup surface.
