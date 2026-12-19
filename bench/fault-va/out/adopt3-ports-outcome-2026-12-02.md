adopt3-ports-outcome-2026-12-02.md

The ADOPT-3 take-set executed 2026-12-02 (three lanes, one swift slot, prod up
throughout; the oracle reviews on glm-5.3 via surplus). All three loops APPROVED.

1. #6107 (the HTTP body deadline) - commit 3eff6ac7c2 (serve/server.py +25/-3,
   serve/test_body_timeout.py +68). A faithful port: hunk-for-hunk identical to the
   upstream patch at offset +145. The brief's 99b1 collision was VACUOUS on this
   branch (99b1 not an ancestor, no PEER_STALL_S). Loop: round 1 FIX-LIST (the
   message claimed a union that did not happen) -> message-only amend -> APPROVED.
2. #6471 (STOP on a mid-prompt admission close) - commit 02443bbfb2 (serve/server.py
   +5/-1, serve/test_stream_ownership.py +31). A textbook hand-union per the brief's
   divergence blocks (adm_from introduced at :2549; our merged BADM form untouched).
   No collision: the generate() stop_line block is a different method. Loop: round 1
   FIX-LIST (the message named the upstream sha cb275901bb as 'the landed') ->
   message-only amend -> APPROVED.
3. #7546-A (keep the tools in the prompt for tool_choice "none") - commit 6750412f53
   (server.py, responses.py, test_server.py +201, test_mcp.py, test_responses.py;
   +272/-31). A RE-IMPLEMENTATION, not a port: the upstream Json/Hy4/Inkling layer is
   absent on our 0.2.11 tree. The mechanism is our parser's own tools=None off-switch;
   frontend.py untouched (B parked), no opener ban (C parked) - both on operator
   scope, per the brief. APPROVED round 1, no fixes. The commit message names NO
   shas at all (an earlier draft note said otherwise - corrected here).

Guards across all three: tests/terminal -k serve 119 passed / 6 failed / 16 errors /
2 skipped - byte-identical to the pre-set baseline throughout (the failures:
window_pair x4, pair_supervisor, drafting; the errors the known textual-absence
family). Zero new failures. The new tests: test_body_timeout (13 with the
chunked-body neighbour), the stream-ownership set (16), the #7546-A proofs
(22 + 56 subtests, the touched files 456/0, the tool-bearing suites 643/1).
Guards ran on pyenv python 3.11.9 (.venv has no pytest).

THE LESSON (cost each of the first two lanes one amend round): never name a sha as
'landed' in a commit message without an ancestry check on THIS branch - a fetched
upstream object is not an ancestor. #6107's original message claimed a 99b1 union;
#6471's claimed 'the landed cb275901bb'. Both amended message-only (zero remotes
contained them; the content diffs byte-empty).

CARRIER-MERGE REMINDERS (for whoever merges this branch with the carrier):
- #6107: the Handler.timeout union question (the brief's operator A/B/C deadline
  decision) resurfaces at the merge - it was vacuous here.
- #6107: idle keep-alive connections now close at 60s (the default per-read body
  deadline's connection-level side effect; STRATA_HTTP_BODY_S=0 restores the old
  behaviour exactly) - name this in the promotion record.
- #6471: the no-collision argument is method-boundary based and holds carrier-side
  per the brief's carrier-scoped lines; on THIS branch the generate() stop_line block
  is the DeepSeek --parallel lineage (e3b6b9178a/ca89975ec1), not the P0 seam.
7546-B/C stay parked on operator scope.
