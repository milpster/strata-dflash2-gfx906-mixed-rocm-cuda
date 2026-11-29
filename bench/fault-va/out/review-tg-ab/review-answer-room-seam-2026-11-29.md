# Review: answer_room seam D1 (STOP keep + run-ahead inclusion)

Audit of /mnt/srcds/Strata-wt-merge, branch fixer/answer-room-seam-20261129 @ 956e9a2b27
(ae1e78de84 engine, 010c03285c run-ahead, 956e9a2b27 report). Records and source only: no GPU work, no
:8009 traffic, no boots. Re-ran the CPU suite it cites (39 passed in 21.29 s).
Tags: [M] measured, [D] derived, [S] source/config, [U] unknown.

## 0. Verdicts

| # | check | verdict |
|---|---|---|
| 1 | conditioning change | ACCEPT, no gate. It is a coherence fix, not only a speed fix: the pre-fix prompt spliced the wrap at the 512th token while the model was already at the 514th. "Visible reasoning unchanged" is true [M]. It adds no new determinism class |
| 2 | STOP keep protocol | THE ENGINE DIFF IS NOT LOAD-BEARING, AND ONE SITE IT TOUCHES IS BROKEN. The new branch (generate.cpp:23981) is unreachable on the seam path because a decode stop leaves cancelled=false, so the pre-existing 23971-23978 !cancelled branch already keeps the frontier. The READY token (17567) breaks strata_control/tune_engine.py:101 [S], and the report's own acceptance line (23990) can never print [D] |
| 3 | ladder/prefix exactness | EXACT for the wrap path [M]: prompt 144,425 vs live 144,406, delta 19 (= 1 unfed anchor + 18 wrap). The pre-fix numbers reproduce from the same arithmetic (535 = 144,423 - 143,888). No off-by-one. But 2 of the 4 keep sites omit the triggering token, so only one of the three continuations can use the seam |
| 4 | test honesty | NO TEST CHANGES ON THIS BRANCH. 393/39/7 are the pre-existing suite, not new coverage. No test sets can_keep, so STOP keep + drain have zero unit coverage; all fixtures print "READY 4096 stop" and take the hasattr fallback. The "2 new tests" (391->393) do not exist here |
| 5 | validation-leg design | ARITHMETICALLY SELF-CONTRADICTORY. The event holds exactly one park (its own 3.3165 s, round-2). 0.35 + 6.86 + 3.32 = 10.53 supports "~10.5" only if that park STAYS, yet the same bullet says "the 3.32 s switch park should be gone". And its primary acceptance signal is a log line that cannot print |
| 6 | batch/parallel gap | ACCEPTABLE and correctly disclosed: generate_batched and the ds4 STOP <rid> path unchanged, ds4_main.cpp:517/519 still advertise plain stop, prod runs the C++ engine with no --parallel/--batch so the seam applies there. Say it in the release note |

Call: **promotable after a GPU leg, not fundamentally unsound** - the server-side drain is the right and
sufficient fix, and it is a correctness improvement. But the leg as written cannot pass: fix the acceptance
criterion and the tuner regex first (section 7).

## 1. The conditioning change (check 1)

What the model's input now contains: the two tokens it had already emitted past the 512-token budget point,
before the wrap text. 143,893 + 514 + 18 = 144,425 instead of 143,893 + 512 + 18 = 144,423 [D, from the
report's own decomposition and the round-2 log].

The important point the report under-sells: **the pre-fix prompt was the less faithful one.** The server cut
the segment at 512 tokens and pasted the wrap there, while the engine had already committed two more. The old
continuation asked the model to continue from a position it had moved past; the new one continues from where it
actually was. That is why accepting the change costs nothing in quality - it is not a compromise, it is the
repair of a splice.

- "Visible reasoning unchanged" holds [M]: the drained tokens go into seg and raw_ids only
  (server.py:6611-6620); they are never fed to the parser/detokeniser, so the 512 reasoning tokens, the wrap
  events and finish_reason stream identically.
- Determinism: no new class. The answer was already a function of the thinking stream, which is the
  nondeterministic part (the 1-in-8 divergence of the promotion). The seam extends that prefix by two of the
  model's own greedy tokens; it neither adds nor removes nondeterminism. The 2026-11-29 gate's finding
  (engine arithmetic pinned) and tonight's thinking-stream finding are about different paths.
- It does change the answer of wrap-firing requests relative to the pre-fix binary, once, by a token or two.
  That belongs in the release note, not in a gate.
- No existing gate covers this path: the quality gate ran prompt-cache 0 with no wrap and would never enter
  it. Building a gate for a two-token prompt difference on a synthesised continuation is not worth it.
- One consequence worth knowing, not a defect: raw_ids now carries the drained tokens, so a later
  reasoning_loop_recovery prompt includes them - closer to the engine's state than before.

## 2. The STOP keep protocol (check 2)

Four sites where the flag is set, and what they can actually reach:

| site | triggering token in seg? | seam usable? |
|---|---|---|
| 6655 opens, from the held <｜ref｜> at a stop id | **no** (not in raw_ids either) | no - prompt omits a token live has |
| 6660 reasoning_close_retry | **no** (raw_ids only) | no. Opt-in, off by default (10487) |
| 6707 wrap (budget) | yes | **yes, exact** - this is the target shape |
| 6714 opens, from force/content | yes | yes |

Then the engine side: stop_keep is consulted in exactly one place, 23981, inside the **cancelled** branch.
cancelled is set only at 22219 (non-finite logits) and 22241 (stop during the prompt read). A stop during
*decode* - the seam's shape - leaves cancelled=false, so control takes 23971-23978, which already did
live.swap(consumed) before this change (the request's normal end state). The new branch also requires
produced_n > 0, which a stop inside the prompt read cannot supply. So:

- **stop_keep is never consulted on the seam path; the engine diff cannot change the outcome there.**
  The whole effect comes from the server including the two unread tokens.
- The report's claim "the flag covers the cancelled path" is defensible as intent, but it is not exercised,
  and the report should say the engine diff is insurance rather than describe it as part of the effect.

Two consequences of that:

1. **The leg's acceptance criterion cannot fire.** "Engine log should show 'continuation stop keeps the
   generated tail live'" (report, validation leg) is the 23990 line, which only prints in the cancelled
   branch. A successful seam prints nothing of the kind, so the leg would be judged a failure on its own
   instruction.
2. **The READY advertisement breaks a first-party client** [S]. generate.cpp:17567 now prints
   "READY <ctx> stop keep". strata_control/tune_engine.py:101 is
   `_READY = re.compile(r"^READY\s+(\d+)\s+(\S+)\s*$")` and parse_ready (:145-149) raises
   MeasurementError; EngineHarness._await_ready (:464-469) calls it, so `strata tune` / tune_api fail to
   boot against a rebuilt engine with "not a READY line: 'READY 65536 stop keep'". It is the only strict
   READY parser in the repo (grep '^READY'), and every test fixture prints "READY 4096 stop", so the 393
   pass is blind to it. One-line fix: drop the `\s*$` anchor or accept trailing tokens.

Cleanup is fine: if no continuation ever comes, live is the ordinary post-request frontier, the idle save
parks it (24092), and stop_keep is cleared between requests (19072) before the next request is read. The
late-STOP race (a STOP arriving after DONE) is pre-existing for plain STOP and only sets a flag the next
request clears.

Recommendation: either keep both (and fix the tuner regex), or drop the READY token and the 23981 branch -
the server change alone carries the seam, with two fewer moving parts. If both are kept, the report must say
the engine side is insurance.

## 3. Ladder/prefix exactness (check 3)

| | continuation prompt | live frontier | first mismatch | read |
|---|---|---|---|---|
| pre-fix | 143,893 + 512 + 18 = **144,423** | 143,893 + 513 = **144,406** | at 144,405 (generated token vs first wrap token) | drop to the 143,888 checkpoint, 535 = 144,423 - 143,888 (9.83 s @ 54.4 tok/s) |
| post-fix | 143,893 + 514 + 18 = **144,425** | 144,406 | none | 19 = 1 unfed anchor + 18 wrap, 0.35 s |

Every number reproduces: 19/54.4 = 0.349 s matches R3's measured 18 tokens / 0.36 s, and 535/54.4 = 9.83 s
matches the round-2 event prefill. So the ~19-token read is the true delta, not an off-by-one that silently
re-reads more [D].

One guard worth citing: starts_with requires 1 <= live < prompt length (19751), so a prompt exactly equal to
live would be dropped. 144,406 < 144,425 leaves 19, fine.

The caveat is the table in section 2: at 6655 and 6660 the triggering token never enters seg, so the
continuation prompt cannot extend live and the seam silently misses (no log line distinguishes it from a
normal re-read). Pre-existing shape, not a regression, but "the three continuation breaks" is really one.

## 4. Tests (check 4)

- `git diff --stat cc5c1543f0 956e9a2b27` is generate.cpp +47/-11, server.py +55, the report +87. **No test
  file is touched**, so 393/39/7 are the pre-existing suite. I re-ran the 39 (21.29 s) - green, and blind to
  the new code.
- grep for can_keep / keep_on_stop / take_drained_tokens / "STOP keep" in serve/test_*.py: nothing. Every
  fake engine prints "READY 4096 stop", so can_keep is False and the seam branch never executes under test.
  The seam tests at test_server.py:4411-4432 still pin 2 prompts because they take the fallback, not because
  the seam works.
- The lane's "CPU tests cannot run the real engine" is true and does not apply: the seam logic is pure
  Python in Service._run and is testable exactly the way the existing 39 are - a fake engine exposing
  can_keep=True, keep_on_stop() and take_drained_tokens() returning two ids, then assert
  prompt2 == prompt1 + [513, 514] + wrap and that the reasoning events are unchanged. One test, cheap.
- No unit test for the drain's ordering (drained before extra, 6807/6841). That order is what makes the
  prefix exact - worth pinning.

## 5. The validation leg (check 5)

The event's decomposition (coldfill-round2, its own arithmetic): 20.00 = 16.688 (prefill 9.83 + gen 6.86) +
3.3165 (the event conversation's own park). The cold conversation's 3.3214 s park is a separate wall term,
outside the event. So:

- post-fix expectation = 0.35 + 6.86 + 3.32 = **10.53 s** - which is what the report says, and that is only
  true because **one park remains**.
- The same bullet's "the 3.32 s switch park should be gone" is therefore wrong: there is no second park
  inside the event to remove. The 9.83 s prefill is the entire gain.
- R3's event (4.93 = 0.36 + 4.57) contains no park, so the report's "R3 goes lower" is also wrong; it stays
  at ~4.92.

Missing from the leg:

1. The real acceptance signals [M]: DONE field 15 `prompt_read` ~= 19 (server.py:1691-1692), RESUME 144,406,
   and the absence of "live state at ... does not extend this prompt" (19874) under STRATA_TRACE.
2. A non-wrap control (cap 1024, thinking bounded well below 512) to show the normal path is unaffected -
   the only thing standing in for the missing unit test.
3. A park-line inventory for the leg so the -9.5 s is attributed from the log, not assumed from the table.
4. The answer check it already has (compare against the pre-fix run) should be split into two claims:
   reasoning text identical, answer differs by at most a few tokens. One sha over content would hide which.

## 6. Batch and parallel (check 6)

Fine as a cut, and correctly disclosed in "Not done". generate_batched and the ds4_main STOP <rid> path are
untouched, and ds4_main.cpp:517/519 plus src/split/tools/sfnx.cpp:1153 still advertise plain "stop", so
can_keep is False there and those requests keep today's re-read. Prod is the C++ engine
(/mnt/srcds/Strata/run/champion-pin-20261129/rpcw-hip/strata, --pack/--native) with no --parallel or --batch,
so the seam does apply to prod. Put one sentence in the release note: parallel/batch requests still re-prefill.

## 7. What to do before the leg

1. Relax strata_control/tune_engine.py:101 to accept trailing READY tokens (or drop the READY token and the
   unreachable 23981 branch).
2. Rewrite the leg's criterion: `prompt_read` ~= 19 / RESUME 144,406 / no mismatch trace / event ~10.5 s.
   The "continuation stop keeps the generated tail live" line will not appear.
3. Fix the report's park arithmetic: one park remains, 10.5 s; R3 does not improve.
4. Add the drain unit test (fake engine advertising keep, two unread tokens, assert the prompt and the
   reasoning events).
5. Say the engine diff is insurance; the fix that matters is the two-token inclusion.

None of that changes the design. With the leg's criterion corrected and the tuner regex relaxed, this is
promotable on a ~10.5 s R2 replay (event 20.00 -> 10.5, wall 306.0 -> ~296.2) provided the reasoning text
matches the pre-fix run and the park lines are accounted for.

## 8. Confirmation pass on the correction delta (956e9a2b27..f9baf98866)

Same branch, six correction commits. Claims re-read from the diff, not taken from the commit messages.
Re-ran independently: tests/tuning/test_tune_engine.py 30 passed (1.85 s); AnswerRoomSeam + ForcedToolChoice +
ThinkingBudget + serve/test_abort_sync.py 42 passed (22.44 s).

| fixer claim | verdict | evidence |
|---|---|---|
| 1 tuner regex | **CONFIRMED** | tune_engine.py:101 is now `^READY\s+(\d+)\s+([A-Za-z][\w=.-]*)(?:\s+[A-Za-z][\w=.-]*)*\s*$`. Accepts "stop", "stop keep", "stop multi=8", "stop keep multi=2"; still raises on "READY", "READY 32768", "READY 32768 !!", "READY 32768 stop -x", "READY stop keep". Only letter-led tokens are allowed, so a garbage tail stays an error. A truncated flag ("READY 32768 sto") is accepted, exactly as the old `\S+` did - no regression. Both directions are pinned by the two new tests |
| 2 leg criterion | **CONFIRMED** | report now names prompt_read field 15 (~19), RESUME ~144,406, no "does not extend this prompt" trace, event ~10.5 s, wall ~296.5 s, and demotes the engine log line to a confirmation. All four are observable; none depends on the old unreachable print |
| 3 park arithmetic | **CONFIRMED, and it corrects me** | 10.53 = 0.349 + 6.86 + 3.3165 and 306.008 - 9.48 = 296.53 are internally consistent; the event's own park stays, the cold conversation's 3.3214 is named as the separate wall term, R3's 4.93 (no park) is explained as unimproved. My "~296.2" in section 5 used a rounder delta; **296.53 is the right figure** |
| 4 drain tests | **CONFIRMED, not shallow** | AnswerRoomSeam pins the exact list: `second == first + emitted[:512] + drained + wrap`, the RESUME precondition (`live = first + emitted[:513]`, `second[:len(live)] == live`), the delta `1 + len(wrap)` (the 19-token shape), `kept == 1`, and `reasoning_content == decode(emitted[:512]) + wrap` - the last one is the never-parsed assertion. StopKeepDrain drives the **real** StrataEngine against a fake process that advertises `READY 4096 stop keep`, prints two run-ahead T lines only on "STOP keep": drain == [201, 202], taken once, and plain STOP yields [] (so an upgrade would fail the test). Unit and integration halves are both real |
| 5 6655/6660 token | **CONFIRMED, disclosure honest** | server.py:6657 and :6662 append the triggering stop token to seg; seg is read only by the two continuation prompts (6811/6845), so nothing client-visible moves. The report says it in the right words: "a real prompt change ... the model now continues after the end-of-turn token it wrote instead of after the token before it", and names close_retry as opt-in/off. ForcedToolChoice's new expectation inserts `<|im_end|>` between the thought and the call opening - which is the token the engine committed, so the expectation is correct, not merely green |
| 6 23981 removal | **CONFIRMED, nothing dangling** | the final engine delta vs main is 24+2: the stop_keep field, the STOP parse, the between-request reset, the READY token, and the confirmation print, which now sits in the reachable !cancelled branch and reads the frontier the normal swap just installed. The #1620 cancelled branch is byte-identical to main again. The report labels the engine side "insurance + observability, NOT load-bearing", which is now accurate |

Two nits, neither blocking:

1. The confirmation print is not gated on `live_ok` (generate.cpp:23979), so with `--prompt-cache 0` or after
   non-finite logits it would still say "keeps the generated tail live" while the next request drops it.
   One word: `&& live_ok`.
2. The close_retry site's new token is not pinned: ReasoningCloseRetry only asserts the prompt *endswith*
   "</think>\n\n", so it stays green with or without the inserted token mid-prompt. The opens-at-stop-id
   path is pinned exactly by ForcedToolChoice. A one-line equality would close it; the path is opt-in and off.

## 9. Final call (supersedes section 7)

**Ready for the operator's promotion + validation-window decision.** Every correction I demanded is landed and
verifiable in the source, the leg now has pass criteria that can actually fire, and the two new test files
cover the load-bearing path (the server drain) at both unit and process level. The two nits above are
polish, not gates. What the window still has to prove is unchanged: prompt_read ~19, RESUME ~144,406, event
~10.5 s, reasoning text identical to the pre-fix run and the answer within a few tokens.


## 10. Merged main: topology confirmation (cc5c1543f0 -> bc168f6c31)

Read-only check of the promotion in /mnt/srcds/Strata-wt-merge, after main was fast-forwarded to the branch
tip. Tags as before.

| check | result |
|---|---|
| 1 pure fast-forward | **CONFIRMED** [M]. cc5c1543f0 is an ancestor of bc168f6c31: 14 commits ahead, **0 merge commits**, and `rev-list --count bc168f6c31..cc5c1543f0` = **0**, so nothing from the prior main is missing. main's tree `a43eaec076` is **identical** to `fixer/answer-room-seam-20261129`'s tree. The range is 11 files, every one the seam branch's own: generate.cpp +27/-2, server.py +59, tune_engine.py +5, the three test files, and four bench/out documents (report, leg report, leg scripts, this review). Nothing unrelated moved |
| 2 reviewed state at the tip | **CONFIRMED**. stop_keep (17175/17183/17329/19072); the confirmation print now gated `&& live_ok` (23979); keep_on_stop / take_drained_tokens / can_keep (2846/2852/1252/1342); tuner regex (104); RunAheadEngine / AnswerRoomSeam (4264/4360); StopKeepDrain (test_abort_sync.py:142); ReasoningCloseRetry is now an **exact equality** carrying `<|im_end|>` + REASONING_CLOSE (test_server.py:4327-4341). Both section-8 nits are closed in the tree. Re-ran: **56 passed** in 14.02 s |
| 3 push state | **CONFIRMED**. fork/main = `bc168f6c3132fd3890f939e017a668e14fb5fdd2` = the local tip, and no other head moved. One wording correction: fork's `fixer/residual-separating-20261128` is at **922866df2b**, one commit past the brief's 55ae75bf05 - 55ae is its parent ("[Benchmark] refusal instrument..."), the tip is the subsequent "[Benchmark] upstream check..." commit. The records are present either way |
| 4 records topology | **CORRECT AS INTENDED, no action**. The bench branch's merge-base with main is `c36f4109fd`, so the two branches are *divergent* - neither contains the other, and neither can fast-forward into the other. main carries the code **and** the seam's own evidence (report, leg, review); the night's other records (quality gates, greedy divergence, refusal instrument, coldfill rounds, the promotion documents) stay on the bench branch. That is the right split: those records describe engines and runs main's tree does not contain, so moving them onto main would file measurements next to code they do not describe |

The seam's own leg also landed on main (bc168f6c31) and it is honest: six signals PASS on a **forced-budget
arm** (reasoning_budget_tokens 64), while the **R2 replay is recorded as inconclusive** - its thinking ended
at 277 tokens, under the 512 cap, so no continuation existed to inspect. Its measured numbers match section 3
exactly: `143987 = 143968 reused + 19 read` (19 = 1 anchor + 18 wrap) and live `143968 = 143905 + 64 - 1`.
main therefore carries measured proof of the mechanism, not only its unit tests; what remains unmeasured is
the *natural* 144k event, which no leg has reproduced.

## 11. Call

**main at bc168f6c31 is sound as the base for the prod re-pin**: a pure fast-forward, tree identical to the
reviewed branch, both nits closed, the push matching, and the records split intentional and clean.

