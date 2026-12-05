# wrapper tool-markup lane report 2026-12-04

The Dec 1 server swap (r5b folded union) shipped a wrapper with none of the one-shot
tool-markup reissue path. This lane restores it and adds the terminal marker
strata_tool_markup_retry. No deploy, no restart, nothing written to the live serve dir,
no GPU or model traffic.

## Identity

| item | value |
|---|---|
| worktree | /mnt/srcds/Strata-wt-toolmarkup-20261204 |
| branch | fixer/wrapper-toolmarkup-20261204 (unpushed; parent owns push) |
| base | eea0fbfa7c70981a5d1046c572b20629f365de0f |
| promotable target | bench/fault-va/out/upstream-ports-window-20261201/union-server.py |
| target before | sha256 cbc17be71d57693b35ee7be2c7129dbeb748886c3e884375abe9e38ce6446332 (= the live serve/server.py, the r5b deploy source) |
| target after | sha256 61007d57a23d83d17957104324fcc9fcc65fbeab1637e27423027b4dce337ff3 (review round 2; 7ace1e62a5f7 was the first port) |
| diff size | 266 insertions, 10 deletions (vs base) |

Commits:

| sha | subject |
|---|---|
| 572ffdf225dfc7bc3deaa4dd3327e62a82c06246 | [Bench] wrapper: port the one-shot ToolMarkupHold/reissue path into the folded union |
| cb99a9f8e6879b2df8b3a80c42e1e0862bdb2dfa | [Bench] wrapper test: extend the scripted-engine harness with the reissue contract |
| 50afc6788d9bf49d882f6e8ffe33af98851d37cf | [Bench] wrapper regression evidence: the reissue contract A/B against the deployed wrapper |
| 8ab51db760 | [Bench] wrapper report: reword C3 to what the Responses route actually does |
| 4426fc3437 | [Bench] wrapper test: cover the no-retry-after-real-tool-activity guard's consequence |
| 3028e17398 | [Bench] wrapper: a failed retry keeps the old field, and the unread marker follows the switch |
| c1e07cbe8b | [Bench] wrapper test: pin the old field on a failed retry, and the unread field's absence on rollback |
| (this file) | [Bench] wrapper lane report |

## What was ported

Reference: e05e6e0ccc; the pre-deploy pair at
run/port0218-server/serve/backup-20261201-220912/server.py lines 5532, 5890-5935, 6153-6168.

The live tree is split (serve/server_parts/core.py holds the feature); the folded union is
monolithic, so the port inlines instead of copying a module:

| element | what |
|---|---|
| imports | CALL_END, CALL_START, FUNC_END, FUNC_START from serve.frontend |
| Service.tool_markup_retry | default on; STRATA_TOOL_MARKUP_RETRY=0 and config "tool_markup_retry": false are the rollback |
| ToolMarkupHold | the hold: armed, preface, calls, finished, release() |
| dead_markup_tail / markup_names / tool_retry_note / TOOL_RETRY_MIN_ROOM | beside closest_declared |
| cut() -> cut() + _cut() | every emission path now goes through the hold; _cut keeps the stop strings |
| retry block | before "if not (wrap or opens)": one retry inside the same request, preface held, asks for the call again through a real declared tool |
| counter | strata:tool_markup_retries_total |
| finalization | parser_done, hold.release(), hold.armed = False |

Semantics kept as the reference: the valid tool/permission path is untouched, raw markup is
never executed, a rejected name is never auto-mapped to the closest declared name (the hint
stays a hint), one retry only, and no retry after real tool activity (hold.calls).

## Marker contract

strata_tool_markup_retry = {"outcome": "failed", "names": [...]}

- on the last streamed [OI] Chat Completions chunk and in the non-streaming body
- emitted only after an actual server retry that produced no declared structured tool call
  (including a prose-only retry)
- names = the original endpoint-rejected names, capped at five, may be empty
- absent on a successful retry
- strata_rejected_tool_calls and strata_unread_tool_markup unchanged

## Regression table

Both arms are the same read-only rsync copy of run/port0218-server/; only serve/server.py
differs. Arm A = the deployed wrapper cbc17be71d57; arm B = this branch's wrapper 7ace1e62a5f7.

| # | check | command | arm A rc / result | arm B rc / result | decisive line |
|---|---|---|---|---|---|
| 1 | feature present | python3 -m unittest serve.test_tool_markup_retry | rc=1 ImportError | rc=0 OK | A: "cannot import name 'ToolMarkupHold' from 'serve.server'"; B: "Ran 23 tests ... OK" |
| 2 | abort sync | python3 -m unittest serve.test_abort_sync | rc=0 | rc=0 | "Ran 3 tests ... OK" both |
| 3 | stop closed pipe | python3 -m unittest serve.test_stop_closed_pipe | rc=0 | rc=0 | "Ran 5 tests ... OK" both |
| 4 | connection deadline | python3 -m unittest serve.test_connection_deadline | rc=0 | rc=0 | "Ran 4 tests ... OK" both |
| 5 | context overflow | python3 -m unittest serve.test_context_overflow | rc=0 | rc=0 | "Ran 6 tests ... OK" both |
| 6 | full serve suite | python3 -m unittest serve.test_server | rc=1 445 tests, 14F/17E | rc=1 445 tests, 14F/17E | 28 unique failing names IDENTICAL, diff empty -> pre-existing |
| 7 | compile | python3 -m py_compile union-server.py test_tool_markup_retry.py | - | COMPILE_OK | - |

Logs: bench/fault-va/out/upstream-ports-window-20261201/regression-20261204/
test_server-deployed.log and test_server-ported.log (null bytes stripped for grep).

Harness cases in arm B (23): the 15 pre-existing scripted-engine tests plus ReissueContract:
prose + complete rejected <function=tools.write> keeps the preface and yields exactly ONE real
execute call with no raw markup leaked and no auto-mapping; a rejected name is never run under
the closest declared one; second rejection -> terminal marker, one retry only; prose-only retry
-> terminal marker, no further generation; unnamed failure -> names []; names capped at five;
normal declared call -> no retry, no marker; Anthropic carries the marker.

Two measured harness notes: write must not be declared, or tools.write is an unambiguous alias
of it (serve/frontend.py #4751) and the call is valid rather than rejected; and the first pass
needs the </think> prefix or the reply is still reasoning and the guard correctly refuses.

## Conflicts and alternatives (each marked)

| # | finding | status |
|---|---|---|
| C1 | Two candidate sources existed: run/.../server.py (live, cbc17be71d57), the backup-20261201-220912 pair, and bench/fault-va/out/.../union-server.py. | RESOLVED: the union is the r5b deploy source (run/r5b-deploy-folded-union.sh copies it to the live path), so it is the only promotable target. The backup is the reference, not the deliverable. |
| C2 | The live tree is split and the union is monolithic, so a straight file copy of the reference feature is impossible. | RESOLVED: inlined (see the ported element table). |
| C3 | /v1/responses marker: the retry does happen on every route and the done dict carries tool_markup_retry on every route, but serve/responses.py does not copy it onto the response object (it copies strata_rejected_tool_calls at :849-850 and strata_unread_tool_markup at :851-852, and has zero tool_markup_retry hits). A Responses client therefore sees the retry with no marker. | OPEN - deferred follow-up, out of this lane's scope. The fix is ~4 lines beside live serve/responses.py:851 (copy done["tool_markup_retry"] the way its two neighbours are copied), but responses.py is NOT one of the two files the r5b deploy ships (union-server.py + expert_heat.py), so it would be a third deploy file and the operator decides. The spec asks for [OI] Chat Completions only, so the harness asserts Chat Completions + Anthropic and does not force Responses. |
| C4 | Harness first pass without the </think> prefix left the reply in reasoning, so the retry guard refused and the test failed. | RESOLVED - harness bug, not a wrapper bug; the test now sends the prefix. |
| C5 | Declaring write in the harness tool list made tools.write a valid alias (frontend.py #4751), i.e. the valid-call path instead of the rejected one. | RESOLVED - the harness omits write deliberately. |
| C6 | serve/test_server.py shows 445 tests, 14F/17E on BOTH arms; the r5b record says 372 tests / 0 failures. | RESOLVED as pre-existing drift: the 372 figure is the older pre-drift tree. The 28 unique failing names are set-identical across the two arms (missing engine/config fixtures: KeyError 'max_model_len', stream-usage chunk shape, alias order), so none is a port regression. |
| C7 | serve/test_ready_deadline.py and serve/test_setup_amd.py named in the r5b G1 list are absent from this tree (the latter lives at tools/test_setup_amd.py). | RECORDED - the gate set run here is the four present serve units plus test_server; the absent two were not substituted. |

## What the port ships, and the deploy surface

The port ships **two behaviours**, not one, and they are separable:

| behaviour | field | where it lives |
|---|---|---|
| the one-shot retry | the retry itself, strata_tool_markup_retry on failure | server.py (inside the two-file deploy) |
| the unread marker | strata_unread_tool_markup | server.py (inside the two-file deploy) |

Both fields are **new against the deployed wrapper**: grep of the live server.py (cbc17be71d57)
and of the pre-port base union (eea0fbfa7c) gives 0 occurrences of unread_tool_markup and 0 of
ToolMarkupHold in each; strata_rejected_tool_calls is pre-existing (9 hits in both). So the
rollback switch has to restore the old response shape, not only the old text: with
STRATA_TOOL_MARKUP_RETRY=0 the unread marker is now not emitted at all (the block is gated on
the switch), and the rollback test asserts its absence.

serve/responses.py is **not** ported (see C3), so the /v1/responses route retries but carries no
marker: a Responses client sees the retry with no strata_tool_markup_retry. This is the one
place where the port's behaviour and its signalling disagree, and it is why C3 stays open.

## Review round 2 (2026-12-05): the old field on a failed retry

The independent review found one must-fix: the retry replaces the parser (union-server.py
:7112-7116), so the first pass's refusal is not in the final parser and finalize's rejected list
(:7307-7337) is empty on a prose-only retry. The old field therefore disappeared exactly when it
was needed, and a client that knows only strata_rejected_tool_calls would have read a clean prose
answer with no signal at all - the 2026-12-04 silent failure in its exact form. The pre-deploy
reference behaves the same way, so it was inherited, but it is a regression against the deployed
file, and the deploy order was the only thing hiding it.

Fixed: on a failed retry the first pass's refused names are written beside the new marker, with
reason "undeclared" and closest_declared recomputed for the field's old shape, never duplicating
an entry the final parser already produced. Never on a successful retry, where the visible call
contradicts the field. The unread metric keeps counting.

Two recommended items, both taken: the failure marker now has the same cancel guard as its
neighbour (a cancel is not a failure), and the unread marker is gated on the retry switch (above).

## Review round 3 (2026-12-05): the names came from the wrong place

The round-2 fix sourced the old field from markup_retried["names"], which is the TRAILING dead
block's names (markup_names(hold.text)), not the first pass's refused names. The parser holds the
full list in unread_names (capped at 5 by frontend.py:2781-2782 in the live tree, which is what deploys,
and :1816-1817 in the worktree tree - the same code, different line numbers because the two trees have
drifted). A compound reply - a mid-answer <function=tools.write> then a trailing
<function=tools.edit> - therefore lost the mid-answer refusal: the deployed wrapper answers
[tools.write, tools.edit], round 2 answered [tools.edit].
The skip-known set was near-inert too, because after the retry the final parser holds only the
retry's names.

Fixed: the first parser's refusal list is recorded at union:7104-7105, BEFORE the retry replaces
the parser at :7117, as markup_retried["refused"]; finalize iterates that list (capped at 5, the
parser's own cap), keeps the trailing-block names as the fallback for a parser without
unread_names, recomputes closest_declared per name and skips names already present. The marker's
own names stay the trailing block's, which is what the marker always meant.

3-row A/B, both wrappers in scratch roots, scripted engine, port 0, same input (probe:
ab_old_field_3row.py):

| row | input | deployed cbc17be7 | ported round 2 | ported round 3 |
|---|---|---|---|---|
| 1 | bare trailing tools.write | old field null, no marker, 1 prompt | [tools.write], marker, metric 1 | [tools.write], marker, metric 1 |
| 2 | wrapped trailing tools.write | [tools.write], no marker, 1 prompt | [tools.write], marker, metric 1 | [tools.write], marker, metric 1 |
| 3 | wrapped MID tools.write + trailing tools.edit | [tools.write, tools.edit] | [tools.edit] (the loss) | [tools.write, tools.edit] |

Row 3's marker names stay ["tools.edit"] (trailing block only) while the old field carries both.

The docstring of the old-field test said the deployed wrapper answers "this exact text" with the
field; that is true of the WRAPPED form only. The test sends the BARE form, which the deployed
wrapper answers with null (its parser records only a wrapped block as unread), so on that form the
port is STRONGER than the deployed wrapper. Corrected in the test.

## Known limits

| limit | status |
|---|---|
| stream propagation of strata_rejected_tool_calls on a failed retry | CLOSED EMPIRICALLY BY THE ORACLE. openai_collect (def union:7858) is built from openai_chunks (def union:7758, called at union:9301), and openai_collect is what both paths use: the non-streaming return at union:9306 and the buffered path at union:7986. The streaming path and the non-streaming body therefore share one builder, so the streaming test covers the body path. Its probe saw the old field on the LAST chunk only (chunk 45 of 46, the finish chunk with finish_reason set, one carrier, no streamed tool_calls, 2 prompts). Not re-measured here; recorded as the oracle's result. |
| /v1/responses carries no marker | OPEN (C3): serve/responses.py is not ported, so the route retries without the marker. Operator's follow-up ticket. |
| Anthropic streaming path | NOT TESTED, non-gating; the oracle ruled it stays as is. |
| hold_end / HOLD_KEY dead code | PRE-EXISTING in the base union, its own ticket; not touched. |

## Integrity

| check | result |
|---|---|
| live serve/server.py sha256 | cbc17be71d57693b35ee7be2c7129dbeb748886c3e884375abe9e38ce6446332 (unchanged) |
| live serve/expert_heat.py sha256 | a88146be9533806ec17848c179d1df53e3021c99e8e1917af8704814b306399c (unchanged) |
| live serve/server.py mtime | 2026-12-01T23:09:12 (unchanged) |
| :8009 listener | still listening (pid 2508999), never touched |
| GPU / model traffic | none |
| temp trees | /mnt/srcds/Strata-wt-toolmarkup-abdeployed and -scratch removed; only the lane worktree remains |

Rollback for the promoted wrapper, when it is promoted, is the deploy script's own timestamped
backup plus STRATA_TOOL_MARKUP_RETRY=0 (or config "tool_markup_retry": false) to disable the
retry without reverting the file.

Nothing was pushed. Promotion and every prod-down window are the operator's decision.
