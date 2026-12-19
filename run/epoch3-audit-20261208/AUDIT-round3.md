EPOCH-3 AUDIT (read-only, 2026-12-08) - combined pristine+CUDA window
Sources: bench/fault-va/out/pristine-20261208/{records,logs,bootcfg,run,cuda-tests},
logs/fire-pristine-cuda-combined-20261208.out, script d14aa9795a,
bench/ab-v0210/rpcprof/out/ws0-baseline-20261205 (Dec-5 cell), run/epoch2-audit-20261208/AUDIT-round2.md,
ab9_driver.py, records.py, speed_compare_20261209.sh, /proc boot facts.

VERDICTS
A1 EPOCH CLOSED .............. APPROVED with one framing correction (see C1)
A2 BYTE-IDENTITY ............. CORRECTED (scope; warm-pass sha not measured)
A3 SPEED ..................... APPROVED (no speed claim; n=1, warm box)
A4 ANOMALIES ................. APPROVED (hlog by design; identity sufficient)
A5 ctest FAILURES ............ APPROVED (facts only, one assert x3)

A1 evidence
- sha: cmp-prev-p1-pp80k.json and cmp-champ-p1-pp80k.json both
  ad834eb0548476cf472bd9c217105344f6415f976271dd5064f4b232d42b60db
  = ws0 Dec-5 CHAMP-A-pp80k.json and CHAMP-B-pp80k.json (full 64 hex, exact).
- acceptance: elog :445 both arms "drafts accepted 174 of 212"; Dec-5 pp80k-A/B :444 same.
- fill: run/cmp-prev.env and cmp-champ.env P_HELPER_ARGV --fill-mib "7500" both;
  helper logs both "filled 3934 slots (7.32 GiB)" (byte 1584/1587) = Dec-5 resident set.
- identity: records engine_sha256 prev 6e2b48f4...70c, champ 76fdc2f4...46ba;
  boot log prints /proc/PID/exe + sha256sum match + P_CONFIG sha match.
- ring/mount: 0 lines in both elogs (only the STRATA_ROUTE_TAIL_SKIP banner :78 matches).
  Boot logs contain no mount/restore lines.
- boot facts: uname 7.3.8-x64v3-xanmod1, boot_id cff0d8f2..., uptime since 2026-12-07 17:17
  => both arms same boot, post-reboot kernel; no reboot between arms.
- held-equal check vs Dec-5: argv/env delta is cache dir + 2 helper sockets + log path +
  SPEC_TRACE absent-vs-empty + trial_note only (diff_bootcfg.py). Different between arms:
  engine (intended), cache dir path (both wiped), sockets/logs, cached_start_mib 16061 vs
  18014 (page cache), boot order. Not held equal vs Dec-5: kernel 7.3.8 vs 7.3.7, swap
  ~2096 vs 1241 MiB (both arms equal) - the class returned anyway, which strengthens A1.
- survives: request-order (any prior request, even the 2k warm pair) is the discriminator;
  the Dec-5 cell and this cell were both first-request, same time-of-day (~09:xx).

C1 CORRECTION (framing): "41-class" here means the Dec-5/6 OUTPUT signature
(sha ad834eb0 + 174/212 + 3.10 tok/window), NOT the 41 tok/s speed class. This window
measured 36.8 (prev) / 38.3 (champ) gen tok/s and 84.18 / 80.88 ms/win, vs Dec-5
41.1-41.2 tok/s and ~75-76.6 ms/win at identical 3.10 tok/window. Same binary 6e2b48f4:
41.2 -> 36.8 tok/s with acceptance/sha restored. So the epoch's OUTPUT class is closed
(protocol, not kernel, not engine); the EPOCH'S SPEED COMPONENT (~+11% ms/window) is
NOT closed by this window and is box-level, not engine. "No engine change ever occurred"
is true for the binaries; it must not be read as "nothing other than protocol changed".
Mechanism ("via the verify path") is NOT measured: round-2 refuted the RTL-skip coupling;
acceptance->class is a measured correlation, cause unknown.

A2 evidence + correction
- Only ONE client request per arm (ab9_driver runs=1 for prefill, :351; record requests
  array len 1; temperature 0 hardcoded :89, no request-template in the window scripts).
- Cold 80066 completion sha: identical full 64 hex both arms (records). Acceptance 174/212
  both. Warm/replay 80340 pass: the engine's in-request replay (records.py:63
  PREFILL_ENGINE_REPLAYS=1); its completion is never returned/hashed. The "sha" printed on
  the warm row is the LEG sha reused for every pass (records.py:168, 271-274), i.e. same by
  construction, not a measurement.
- What IS measured across binaries on the warm pass: acceptance 120/172, gen 188 tokens,
  judge-line tps (elogs :451). Not a response sha.
- As written, A2's consequent is inverted: identical sha means the promotion did NOT change
  temp-0 numerics (on this corpus/protocol). Scope: pp80k prompt e0f53e97, ab9_driver
  warm+prefill max_tokens 512, temperature 0, one pair per arm.

A3 evidence
- cold pair only: champ 38.3 vs prev 36.8 gen (+4.1%), rd 534.5 vs 536.2 (-0.32%).
- reasons to doubt: n=1, prev-then-champ order (champ on warmer box, cached_start
  18014 vs 16061 MiB), and the warm replay reverses the gen delta (35.9 champ vs 36.1 prev).
- "not a speed claim" is correct; ledger AT PAR +-2% unchanged.

A4 evidence
- hlog_start==hlog_end (1889 prev / 1892 champ) is correct bookkeeping: ab9_driver records
  os.stat(hlog).st_size at request start and end (:353,365,375-377). The helper log carries
  lifecycle only; per-request rows ride the socket and appear in the elog checkpoint line
  (helper=reqs=2407 rows=15095). Exit lines "exiting cleanly" (1942) and "4539 windows"
  (2042) land AFTER the window. Dec-5 baseline has the same empty range (1784/1784).
  No integrity weakening.
- bootcfg exe-without-sha: sufficient. Identity is the runtime proof (readlink /proc/PID/exe
  + sha256sum matched against P_ENGINE_SHA in the plan) plus the record's independent
  engine_sha256 measured after the run. Both arms match the intended tuple.

A5 evidence
- cuda-tests/*.out: each 1/1 test failed, same single line
  "FAIL: head-restored K/V equals the whole restore's prefix", rc=8, 0.33/0.50/0.42 s.
- the sync test also prints "B1 async coverage SKIPPED (needs STRATA_CKPT_ASYNC=1...)"
  - informational skip, not a second failure.
- md5 gate 74a1ab87d224... still matches the live binary now.
- nothing else failed/errored differently; no fix attempted.

OTHER FACTS
- window log 09:06:19 -> 09:15:09 (8m50s); prod restored healthy, trap no-op confirmed.
- 2 judge lines per elog => zero foreign passes; analyzer foreign 0.
- both arms: max_swap 2098/2096 MiB, max_vram identical (card3 16235, card2 16339,
  nvidia0 7775, card4 310); max_rss 36338/36330.

BOTTOM LINE
"EPOCH CLOSED, no engine regression ever, promotion output-identical" is safe ONLY as:
the output class (ad834eb0/174-212) is protocol-dependent on both binaries; the promotion
did not change the single temp-0 completion on this corpus/protocol (one pair per arm);
the 41->37 tok/s cost shift is still open and is not an engine matter.
