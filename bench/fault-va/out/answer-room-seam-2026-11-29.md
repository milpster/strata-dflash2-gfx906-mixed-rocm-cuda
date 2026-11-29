# answer_room wrap-up seam - D1 engine reuse (2026-11-29)

Branch fixer/answer-room-seam-20261129 off main cc5c1543f0 (merge worktree). CPU-only lane:
no boots, no GPU work, nothing touched :8009.  The review at
bench/fault-va/out/review-tg-ab/review-answer-room-seam-2026-11-29.md (d5dad9c818) is applied; the
per-item status is the last section.

## Root cause (measured, not inferred)

R2.engine.log (coldfill-round2): the continuation prompt is 144,423 = 143,893 + 512 thinking + 18 wrap.
After the first generate the engine's committed live frontier is 144,406 = 143,893 + 513 (the last emitted
token is the unfed anchor; the DONE said 514 generated, the idle park said 144,406 tokens). So
live[0:144,405] equals the continuation prompt, and live[144,405] is the 513th generated token where the
prompt has the first wrap token. starts_with(live) fails on that one token, the ladder drops to the
turn-boundary checkpoint at 143,888, and the request cold-reads 535 tokens in 9.83 s. R3 read only 18 tokens
(0.36 s) because it found a checkpoint that ended exactly at the server's prefix - that is the shape the fix
targets. The engine retained the live tail all along; the server's prompt was one or two tokens shorter than
the engine's committed frontier.

## What changed

Server (serve/server.py) - this is the load-bearing fix:
- :2846 keep_on_stop(), :2852 take_drained_tokens(); :3009 sends "STOP keep" when the engine advertised it
  (can_keep, :1252/:1342); :3041 collects the T lines the engine had already emitted past the read point.
- :6604 keep_for_continuation()/collect_drained(); calls at the four continuation breaks - opens at a stop id
  (:6658), close_retry (:6664), wrap (:6711), opens from content (:6718); :6811/:6845 append the unread
  tokens to seg before prompt = prompt + seg + extra.
- :6657/:6662 the stop token that triggers the opens-at-stop-id and close_retry continuations is now put
  into seg (it was in raw_ids only, or nowhere).  Before this, those two continuations omitted the token the
  engine already held, so their prompts could never be a live prefix.  This is a real prompt change for those
  two paths: the model now continues after the end-of-turn token it wrote instead of after the token before
  it.  close_retry is opt-in and off by default; the opens-at-stop-id path (a forced tool call where the
  thinking ended exactly at the stop id) is the other.  serve/test_server.py's ForcedToolChoice prompt
  expectation is updated to the new shape.

Engine (src/program/generate.cpp) - insurance + observability, NOT load-bearing:
- :17175 StdinShared.stop_keep; :17325 the stdin reader accepts "STOP keep" (plain "STOP" unchanged);
  :19072 the flag is reset between requests; :17567 READY advertises "keep".
- :23979 a stop during DECODE reaches the !cancelled branch, which already did live.swap(consumed) before
  this branch existed.  stop_keep there only prints "continuation stop keeps the generated tail live: N
  tokens" when live_ok (a request with no usable live state prints nothing).  The old cancelled-branch copy
  of the keep (:23981) is REMOVED: a decode stop leaves
  cancelled=false, so it could never run (review check 2).  The state retention is pre-existing; the engine
  change does not alter it.
- The STOP keep contract remains an explicit, tested signal and the log confirmation.  A server without
  can_keep sends plain STOP and gets today's re-read.

Effect: the continuation prompt now contains the engine's already-emitted tokens, so the live session
(144,406) is an exact prefix.  from_live is taken (resume = 144,406), and the second generate reads the one
unfed anchor plus the wrap (~19 tokens, ~0.35 s) instead of 535 (9.83 s).

Why this is D1, not D7: the budget and wrap arithmetic are untouched (the answer_room block in _run and the
REASONING_WRAP_UP continuation are byte-identical); this is the seam's re-prefill from
bench/fault-va/out/optimisation-research-decode.md D1.  D7 (the reserve/gate) is not touched.

## Output-identity note (flagged conflict; accepted by the review)

The prompt now includes the 1-2 tokens the engine had already emitted past the 512th.  The client-visible
reasoning is unchanged (those tokens are not fed to the parser; no events), but the answer conditions on
them.  The review accepted this as a coherence repair: the pre-fix prompt spliced the wrap at the 512th
token while the model was already at the 514th, so it asked the model to continue from a position it had
moved past.  Strict byte-identical answer text is not achievable with live-state reuse (the committed
frontier is 1-2 tokens ahead of the budget point and the recurrent state cannot be rewound).  Recording it in
the release note is enough; no gate is warranted.

## CPU validation (this box, no GPU, no boot)

| command | result |
|---|---|
| python3 -m pytest serve/test_server.py serve/test_reasoning_loop_recovery.py -q | 394 passed in 129.09 s, exit 0 (393 before + AnswerRoomSeam) |
| python3 -m pytest serve/test_server.py::ThinkingBudget serve/test_server.py::ReasoningCloseRetry serve/test_server.py::ForcedToolChoice -q | 39 passed in 22.69 s, exit 0 |
| python3 -m pytest serve/test_server.py::AnswerRoomSeam serve/test_abort_sync.py -q | 7 passed in 1.74 s, exit 0 (1 AnswerRoomSeam + 6 StopKeepDrain/AbortSync) |
| python3 -m pytest serve/test_dsv41.py -q -k 'SmallCap or small_cap or small' | 7 passed in 8.91 s, exit 0 |
| python3 -m pytest tests/tuning/test_tune_engine.py -q | 30 passed in 2.01 s, exit 0 |
| ninja -C build-906 CMakeFiles/strata.dir/src/program/generate.cpp.o | exit 0 (object built; 150 pre-existing warnings, no errors) |
| python3 -m py_compile serve/server.py serve/test_server.py | exit 0 |

The new tests:
- AnswerRoomSeam (serve/test_server.py): a fake engine advertising keep, with take_drained_tokens returning
  two unread ids.  Asserts prompt2 == prompt1 + read tokens + run-ahead + wrap; that the engine's live
  frontier (prompt + all but the last emitted token) is a prefix of prompt2; that the delta is 1 + len(wrap)
  (the real tokenizer's wrap is 18 tokens, i.e. the ~19-token leg; ByteTokenizer is one byte per token); and
  that the drained tokens never appear in reasoning_content.
- StopKeepDrain (serve/test_abort_sync.py): a fake engine process printing "READY 4096 stop keep".  Asserts
  can_keep, that keep_on_stop() makes the server send "STOP keep", that the two run-ahead T lines are drained
  and taken once, and that a plain STOP is not upgraded.

## Not done

- Seam (b): no reserve/gate change; the answer_room budget block is untouched.  Follow-up only.
- No boot, no GPU validation, no engine run; build-906 was used only to compile the changed object.
- Batch (--batch) and DeepSeek --parallel do not collect the run-ahead (generate_batched and the ds4_main
  STOP <rid> path are unchanged); the seam keeps today's checkpoint re-read there.  One release-note sentence:
  parallel/batch requests still re-prefill.

## Validation leg for the parent (operator-approved window)

Same 144k thinking re-prefill shape as coldfill-round2 R2: max_tokens 1024, thinking on, ~143.9k prompt.

Pass criteria (the observable, passable signals - not the log line):
- the continuation DONE line's prompt_read (field 15, server.py:1691) is ~19, not 535;
- the engine RESUME is ~144,406 (the live frontier), not 143,888;
- STRATA_TRACE shows no "live state at ... does not extend this prompt" mismatch at the seam;
- the event costs ~10.5 s (was 20.00 s) and the wall ~296.5 s (was 306.0 s).

The engine log line "continuation stop keeps the generated tail live" may now appear on the real decode
path (it is printed from the !cancelled branch), but it is a confirmation, not the criterion.

Corrected park arithmetic (one park remains, not zero):
The event's 20.00 s = 16.688 s (prefill 9.83 + gen 6.86) + 3.3165 s (the EVENT conversation's own disk park,
144,700 tokens).  The other 3.3214 s park in R2's cold slice is the COLD conversation's, a separate wall term
outside the event.  The seam collapses only the 9.83 s prefill to ~0.35 s; the event's own 3.3165 s park
STAYS and there is no second "switch park" inside the event to remove.  Post-fix event = 0.35 + 6.86 + 3.32
= 10.53 s; wall = 306.008 - 9.48 = 296.53 s (the review's ~296.2 assumes a slightly larger prefill
saving; the round-2 decomposition gives 296.53).  R3's
event (4.93 = 0.36 + 4.57) contains no park and does not improve: it stays ~4.92 s.

Also run a non-wrap control (max_tokens 1024, thinking bounded well below 512): one engine prompt, no seam,
the same answer shape as before.

Split the answer check: reasoning text identical to the pre-fix run; the answer may differ by a few tokens
(the 1-2 already-emitted tokens now in the prompt).

## Review corrections applied

| # | item | status |
|---|---|---|
| 1 | tuner READY regex | relaxed to accept flag-shaped trailing tokens ("stop keep", "multi=N") and reject garbage; 2 tests in tests/tuning/test_tune_engine.py (30 passed) |
| 2 | leg criterion | replaced with prompt_read ~19 / RESUME 144,406 / no mismatch trace / event ~10.5 s |
| 3 | park arithmetic | corrected: one park remains (the event's own 3.3165 s), event 10.53 s, wall ~296.5 s; R3 unchanged at ~4.92 s |
| 4 | drain test | AnswerRoomSeam (prompt/prefix/reasoning) + StopKeepDrain (can_keep, STOP keep send, drained once) |
| 5 | 6655/6660 token | fixed: seg gets the triggering stop token at both sites; prompt change documented; ForcedToolChoice and ReasoningCloseRetry (exact full-prompt equality) updated |
| 6 | 23981 dead site | removed; the !cancelled branch prints the keep confirmation instead |
