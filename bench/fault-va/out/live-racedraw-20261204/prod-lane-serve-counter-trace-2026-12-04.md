# serve/ PYTHON layer trace: expert group-split counter emission, handoff, concurrency

Lane: PROD-RIDING MAIN-WORK. Scope: serve/ python only (src/, metal/, sycl/ excluded, owned by remote C++ lane).
Read-only except this file. Started 2026-12-04. Session may die; findings appended after every step.

## STEP 1 — Where do groups_gu / groups_dn / ngx_gu / ngx_dn / ROUTE_STATS come from in serve/?

(in progress)

ANSWER: serve/ NEVER mentions these names. grep -rn 'groups_gu|groups_dn|ngx_gu|ngx_dn|ROUTE_STATS' serve/ -> exit 1, zero hits.
Broader case-insensitive 'groups_g','ngx_g','route_stats','group.split','expert.count' -> zero hits. No emission/format/parse in python.
serve/ is the engine's parent + passive stderr tee:
- serve/server.py:1271  self.log = open(log,"a")   (engine log file opened by serve/)
- serve/server.py:1302-1303  popen("the Strata engine",[exe,"--serve",*args], stdin=PIPE, stdout=PIPE, stderr=self.log)
  -> every engine stderr line (incl. counter dumps) lands in the log file unfiltered; serve/ never reads stderr back.
- Engine stdout is the pipe protocol read by one reader thread/_pump; serve/ parses only selected protocol stat lines:
  serve/server.py:1258-1261 (PP progress, RESUME reused, DCACHE disk-io), serve/server.py:1679 (drafts_accepted/offered/reused),
  serve/split.py:480 (reused). None are expert group-split counters.
CONCLUSION step 1: the groups_gu/ngx_gu lines are ENGINE stderr output; serve/ only redirects them to file. Emission site is NOT in python.

## STEP 2 - handoff: NO handoff exists. serve/ never receives these counter values.
Raw counter lines (verified present in logs/DC-DC1-engine.log, null bytes stripped):
  strata prefill timing: chunk 1 gpu=0 MMQ groups gate/up 10239 down 10239 | sum(maxr) gate/up 4907520 down 4907520 | sum(ngx) gate/up 10239 down 10239 | experts 13779 blobs ... | helper-held 248 pairs ... | gpu ms: ...
- grep -rn 'prefill timing' serve/ -> zero hits (serve/ never echoes, parses, or serves these lines).
- The ONLY thing serve/ does with them: it holds the FILE HANDLE. serve/server.py:1271 opens the log; serve/server.py:1303 stderr=self.log. File-descriptor handoff only - not a response field, not a log-parse, not a stats endpoint.
- serve/ parses engine STDOUT (the pipe protocol) for its own progress fields only: server.py:1258-1261 (PP/RESUME/DCACHE), server.py:1679 (drafts/reused), serve/split.py:480 (reused). Counters are NOT among them; they never reach the request path or any API response.
- The values reach the analysis file through a THIRD layer, the bench python: bench/fault-va/out/divergence-withinboot-20261203/analyze_withinboot.py:83-88 COUNTER_RE (regex over the raw 'strata prefill timing:' lines), :97-98 FIELDS=(groups_gu, groups_dn, maxr_gu, maxr_dn, ngx_gu, ngx_dn, experts, helper_pairs, tokens), parse_counters at :132.
- Emission gate (per evidence, engine side, remote lane owns): STRATA_ROUTE_STATS=1 in configs/DC-DC1.json:124, read at src/core/verify.cpp:1148, gated :2272, printed src/program/generate.cpp:25193 (double-cold-result-2026-12-04.md s1 'unrecorded but non-neutral env' row).

## STEP 3 - serve/ ordering & concurrency; can serve/ inject per-request variability?
HTTP layer is threaded: ThreadingHTTPServer imported serve/server.py:55, class Server serve/server.py:9166, per-connection Handler serve/server.py:7731 -> parsing of two identical requests CAN overlap in serve/. The overlap is harmless: parsing builds the token list; nothing touches the engine yet.
Engine handoff is a mutex, not a free-for-all:
- serve/server.py:1195 docstring: 'Requests are serialized by the service's FIFO, so one pipe is enough'; batch default 0 = 'one request at a time' (serve/server.py:1205).
- _take_control (serve/server.py:2188) queues every request (wait_lens under slot_cv Condition, serve/server.py:1463-1469) and grants ownership of the control lines via self.ctl = threading.Lock (serve/server.py:1471): SOLO mode = request B physically cannot write its GEN line until A's DONE releases ctl. Two identical sends therefore NEVER interleave at the engine pipe in solo mode; the engine sees complete GEN...DONE exchanges one at a time.
- Waiter order: default whoever gets the lock first; STRATA_ADMIT_SHORT_FIRST admits shortest-first, ties in arrival order, with max-wait aging (_admit_next, serve/server.py:2313-2321).
- Overlap exists only in the parallel modes: --batch slots take generate_batched (serve/server.py:2851-2853) and multi (--parallel) assigns a per-request rid (serve/server.py:2860-2862); then two GEN lines can be live in different engine slots. Writes are single-under-wlock (lock created serve/server.py:1479, write serve/server.py:1871) so lines cannot splice mid-line.
Per-request variability inside what the engine receives:
- Sampling keys ride the GEN line (serve/server.py:1198-1199): temperature=0 is NOT forwarded (engine default = greedy); seed forwarded only when the client itself passes an int seed>0 (serve/server.py:1791-1793). So serve/ adds no randomized seed.
- The rid counter reaches the GEN line ONLY in multi/batch modes (rid_key in the head built near serve/server.py:2860-2885); absent in solo.
- uuid ids and timestamps (serve/server.py:188 session filename, :5035 instance_id, :6498 request_id, :6557 admitted_at, :2192 arrival) stay in serve/'s telemetry/records/session bookkeeping - never written into engine stdin.
CONCLUSION step 3: for the DC-DC1 regime (sequential temp-0 sends, identical bodies), serve/ writes byte-identical GEN lines to the engine and cannot be the source of the counter wobble; in solo mode it cannot even reorder or interleave them mid-exchange.

## STEP 4 - line shape attribution
- Raw shape: ENGINE layer. Prefix 'strata prefill timing:' is the engine's own stderr banner; zero occurrences of that string in serve/. serve/ only redirects the byte stream (server.py:1303).
- The exact 'groups_gu 8408->8411' key/value shape in DC-DC1-analysis.txt is the BENCH ANALYZER's vocabulary, not serve/'s and not the engine's: analyze_withinboot.py names positional regex groups 3..9 (comment at :175 'groups 3..9 are groups_gu, groups_dn, maxr_gu, maxr_dn, ngx_gu, ngx_dn, experts'). The 's1 vs sN ... chunk 2 gpu 0: groups_gu 8408->8411' detail lines are produced by analyze_withinboot.py's comparison code.
- Summary: engine emits; serve/ tees the file; bench names the fields and prints the comparison lines.
