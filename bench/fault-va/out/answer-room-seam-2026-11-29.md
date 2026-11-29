# answer_room wrap-up seam - D1 engine reuse (2026-11-29)

Branch fixer/answer-room-seam-20261129 off main cc5c1543f0 (merge worktree). CPU-only lane:
no boots, no GPU work, nothing touched :8009.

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

Engine (src/program/generate.cpp):
- :17175 StdinShared.stop_keep; :17325 the stdin reader accepts "STOP keep" (plain "STOP" unchanged);
  :19072 the flag is reset between requests; :23981 the cancelled branch keeps the verifier's committed
  frontier (live.swap(consumed)) when stop_keep is set and generated tokens exist, instead of truncating to
  pp_reached; :17567 the READY line advertises "keep" so a server sends it only to an engine that knows it.
- The current decoder already keeps the tail on a plain STOP (cancelled stays false for a decode stop), so the
  flag makes the contract explicit and covers the cancelled path.

Server (serve/server.py):
- :2846 keep_on_stop(), :2852 take_drained_tokens(); :3009 sends "STOP keep" when the engine advertised it
  (can_keep, :1252/:1342); :3041 collects the T lines the engine had already emitted past the read point.
- :6602 keep_for_continuation()/collect_drained(); calls at the three continuation breaks - opens (:6651),
  close_retry (:6652), wrap (:6702); :6807/:6841 append the unread tokens to seg before
  prompt = prompt + seg + extra.

Effect: the continuation prompt now contains the engine's already-emitted tokens, so the live session
(144,406) is an exact prefix. from_live is taken (resume = 144,406), and the second generate reads only the
18 wrap tokens (~0.36 s) instead of 535 (9.83 s). park_current is skipped when from_live, so the 3.32 s
switch park also leaves the event.

Why this is D1, not D7: the budget and wrap arithmetic are untouched (the answer_room block in _run and the
REASONING_WRAP_UP continuation are byte-identical); this is the seam's re-prefill from
bench/fault-va/out/optimisation-research-decode.md D1. D7 (the reserve/gate) is not touched.

## Output-identity note (flagged conflict)

The prompt now includes the 1-2 tokens the engine had already emitted past the 512th. The client-visible
reasoning is unchanged (those tokens are not fed to the parser; no events), but the answer conditions on
them. Strict byte-identical answer text is not achievable with live-state reuse: the engine's committed
frontier is 1-2 tokens ahead of the 512 budget point and the recurrent (GDN) state cannot be rewound. Two
choices: accept the 1-2 token conditioning (this branch), or align the frontier with a seam-(b)-style
earlier wrap, which is a policy change and was not taken.

## CPU validation (this box, no GPU, no boot)

| command | result |
|---|---|
| python3 -m pytest serve/test_server.py serve/test_reasoning_loop_recovery.py -q | 393 passed in 118.34 s, exit 0 |
| python3 -m pytest serve/test_server.py::ThinkingBudget serve/test_server.py::ReasoningCloseRetry serve/test_server.py::ForcedToolChoice -q | 39 passed in 21.19 s, exit 0 |
| python3 -m pytest serve/test_dsv41.py -q -k 'SmallCap or small_cap or small' | 7 passed in 8.69 s, exit 0 |
| ninja -C build-906 CMakeFiles/strata.dir/src/program/generate.cpp.o | exit 0 (object built; 150 pre-existing warnings, no errors) |
| python3 -m py_compile serve/server.py | exit 0 |

The seam tests (test_server.py:4411-4432 and neighbours) pin 2 engine prompts for the wrap and pass. The
fake engines have no keep_on_stop/take_drained_tokens, and the hasattr guards leave the default path
byte-identical; can_keep is False for "READY 4096 stop", so no new STOP form reaches a test engine.

## Not done

- Seam (b): no reserve/gate change; the answer_room budget block is untouched. Follow-up only.
- No boot, no GPU validation, no engine run; build-906 was used only to compile the changed object.
- Batch (--batch) and DeepSeek --parallel do not collect the run-ahead (generate_batched and the ds4_main
  STOP <rid> path are unchanged); the seam keeps today's checkpoint re-read there.

## Validation leg for the parent (operator-approved window)

Same 144k thinking re-prefill shape as coldfill-round2 R2: max_tokens 1024, thinking on, ~143.9k prompt.

Expect:
- continuation prompt ~144,425 = 143,893 + 514 emitted + 18 wrap (was 144,423 with 512 + 18);
- engine RESUME ~144,406 (the live frontier), read ~19 tokens, prefill ~0.3-0.4 s (was 9.83 s / 535 read);
- event ~10.5 s (was 20.00 s): the prefill collapses, gen 6.86 s and the event conversation's own 3.32 s
  park remain; the 3.32 s switch park should be gone;
- the R3 cached-prefix shape (4.93 s) goes lower (its prefill was already 0.36 s; the switch park leaves).
Memory: the live state stays mounted across the seam instead of being parked and restored, so peak usage is
not higher. Engine log should show "continuation stop keeps the generated tail live" and a RESUME from the
live frontier (not 143,888). Compare answer text against the pre-fix run: expect the 1-2 thinking-token
difference noted above; client reasoning text and finish reason should be unchanged.
