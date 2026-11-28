TG FIELD SEMANTICS CHECK - FASTERA-r1 judge 25.1 vs operator live ~33 (records + source only, no boots, no GPU)
Date 2026-11-29. Reviewer oracle. Every number cites file:line or a record path.

1. SIDE BY SIDE, ONE REQUEST
source of each number, all for FASTERA-r1 request 0 (bench/fault-va/out/memknob-2026-11-29/records/FASTERA-r1/FASTERA-r1-dec144k.json)
  driver wall           493.222 s   record requests[0].wall_s
  engine judge (call A) 512 generated in 20406 ms = 25.1 tok/s   logs/FASTERA-r1.engine.log:200
  engine judge (call B) 202 generated in 6973 ms = 29.0 tok/s    logs/FASTERA-r1.engine.log:204
  server done           732 tokens in 493 s (26.1 tok/s)         logs/prod-...-002336-3157248.log:97
  operator's 33         implies 512 tokens in 15.5 s
  wall identity         461843 (read) + 20406 + 6973 = 489.222 s; wall 493.222 -> 4.000 s outside every engine bracket
The done line's rate is NOT tokens/wall: serve/server.py:6992-7000 answer_speed = produced / engine decode_ms.
26.1 = 714 / 27.379 s = the two engine calls summed ((512+202)/(20.406+6.973)). So server, engine and judge share ONE definition.

LOG ATTRIBUTION: the 00:20 boot served nothing. Its engine log has no serve: prompt line between :6 and :90, and its server log
(logs/prod-...-002038-3087540.log) has no done line, only the stop traceback at :26-47. The leg's requests were served by the
00:23:36 boot: record hlog = prod-...-002336-3157248-helper.log, record elog_start 23374 = line 169 = inside the 00:23:39 engine
boot at :91, elog_end 28258 = line 214. The done lines for the leg are therefore :97 (732/26.1) and :120 (717/34.5); :144 (731/32.9)
and :163 (618/35.2) belong to FASTERA-r1b (walls 25.614/21.066), which ran in the same boot.

2. WHAT THE JUDGE LINE BRACKETS (src, same text in era and today)
start: d0 = Clock::now() at src/program/generate.cpp:21565. It is taken AFTER prompt_ms closes at :21485 and after the host-side
per-request setup at :21496-21564 (source vectors, suffix/lookup appends). Prompt reading is outside.
end: decode_ms = now - d0 at src/program/generate.cpp:23049, printed "generated in %.0f ms" at :23525-23528.
inside: every decode window, including the first (T=1, or the merged prompt tail per :22352/:22340; not in the timed-round
statistics per :22411), the per-window accept/commit/sampling, and the adaptive-tier joins (:22946-22958).
outside: prompt read (prompt_ms :21485), conversation-cache checkpoints (6 of them, :23496-23504), the ~4 s of server work.
Both lines date to commit e5d588c8cc (2026-09-24, git blame), older than the era legs and today's leg, so the two builds bracket
the same span. Pre-first-token work inside the bracket is one window plus the window-graph captures: the 10 capture lines at
logs/FASTERA-r1.engine.log:179-198 total 170.9 ms, and no capture line appears between the request start and the judge line.
So the "a live watcher excludes pre-first-token overhead" artefact is <1% of 20.4 s, not 20%.

3. DECISIVE: THE SAME BOOT'S OWN LIVE SERIES
serve/server.py:5789 prints generated/(now-first_token) every few seconds. For request 0 that series reads 23.1, 23.4, 23.9, 24.2,
24.6, 24.7, 25.2, 25.0, 25.3 (thinking, -002336 log :80-91), then 21.9, 22.4, 22.6, 23.1, 23.2, 23.1, 23.4 (answering, :92-96), and
ends at done 26.1. It never reaches 33. A live watcher of THIS request could not have read 33.
Where 33 lives: the same boot's cached reruns, engine judge 34.0 (:217), 35.2 (:225), 37.1 (:209) and server done 34.5 (:120),
32.9 (:144), 35.2 (:163); their live series climbs 27.2 -> 37.5 (:99-110).
Note the wall trap: 512 / 24.36 s (the cached rerun's driver wall) = 21.0 tok/s, while the engine's own rate is 37.1. Anyone
dividing tokens by the driver's wall understates by the constant ~4.09 s of server-side work per request.

4. ERA COMPARISON (same binary, so this is a state comparison)
era W2-B-dec-r0/r1/r2 and today's FASTERA-r1 run engine_sha256 15d330ea..., the same portable binary at
run/port0218-nohuge-bin/rpcw-hip/strata, engine 0.1.64, same pack, same dflash artifact, same prompt_sha256 65594503..., same
max-context, and a byte-identical --args list (diff: only the cache dir, the socket paths and the log path). Both are the boot's
first request (0 reused + 143893 read).
  leg          boot        judge cold rep        ms/window   tok/window   drafts accepted
  W2-B r0      11-24 18:18  512 in 15191 = 33.7      106.2        3.58        369 of 452
  W2-B r1      11-24        512 in 16024 = 32.0      112.1        3.58        369 of 452
  W2-B r2      11-24        512 in 15388 = 33.3      107.6        3.58        369 of 452
  W2-A r0      11-24        513 in 18072 = 28.4      133.9        3.80        378 of 431
  FASTERA-r1   11-29 00:23  512 in 20406 = 25.1      109.7        2.75        326 of 479
  FASTERA-r2   11-29 00:35  680 in 27959 = 24.3      117.0        2.85        441 of 662
ms/window and tok/window are DERIVED as generated-accepted = windows (1 token plus accepted drafts per window, generate.cpp:22105,
22735), so each is +-1 window (2-5%). windows are NOT printed in either era: STRATA_DECODE_TIMING was unset in both, so both logs
lack the decode timing line - that is the first thing to fix, not a conclusion.
Era judge vs era live: no era live series exists (the port-ab legs drive the engine through the server but only the engine log was
kept), so the era's own cold-vs-cached pair is the proxy: W2-B cold 33.7/32.0/33.3 against its own continuation 29.7/28.6/28.9.
Era spread across three boots 1.7 tok/s; today's spread across two boots 0.8. Neither is noise at the 25-vs-33 scale.

5. VERDICT
Not a measurement-semantics artefact. The bracket excludes prompt reading, adds <1% pre-token work, and the server's own live
series for that request tops out at 25.3 - the judge's 25.1 is what that request did. The operator's 33 is real too, but it is a
different request: the cached rerun in the same boot (34.5 done, 34.0-37.1 judge).
Real, cold-start-specific signal. Against the same binary, same args, same prompt, same boot position, the era's first request ran
at 32.0-33.7 and today's at 24.3-25.1 (-25%), while today's cached rerun (34.5-37.1) matches or beats the era's cold number. The
carrier is draft yield, not emission time: per-window cost is unchanged (106-112 era vs 110-117 today), tokens/window fell 3.58 ->
2.75-2.85, and the era's three runs were counter-identical (369 of 452 each) where today's three 512-token reps in one boot diverge
(326/479, 371/444, 321/489) at temperature 0. Something in the cold path (drafter policy reset per request, generate.cpp:21527,
plus a cold expert cache: 97.3% hit on the cold rep against 98.1-98.6% on the reruns, engine log :201/:210/:218/:226) now yields
fewer tokens per accepted window than it did on 11-24.
Not supported by these records: "TG regressed 25%" (the warm state did not), "the judge overstates by 20%" (it does not), and any
attribution of the remaining 4 s outside the engine brackets to decode.

6. WHAT THE WINDOW'S REPORT MUST PRINT
a) TG as a PAIR per boot: first request of the boot, then the cached rerun, each with the boot's engine start time. One tok/s per
   leg is not reportable for this tuple.
b) Per request: generated, decode_ms, tok/s, windows, tok/window, drafts accepted/offered %, and the engine's expert-cache hit
   rate for that request. windows and tok/window from STRATA_DECODE_TIMING=1, which the leg must set; until then they are derived
   and must be labelled so.
c) TTFT apart from decode: prompt_ms (already printed) and the server's first_token (serve/server.py:2610,6345) recorded into the
   leg JSON - ab9_driver.py records no TTFT today.
d) The server's own done line and live series, captured from the SAME boot file the record's hlog points at (see the attribution
   note in 1).
e) The ~4 s of per-request server work (wall minus read minus every engine decode call) as its own line, so nobody divides tokens
   by the wall again.

7. COMMANDS (all read-only, rc0)
grep/sed over bench/fault-va/out/memknob-2026-11-29/{logs,records} and logs/prod-...-002336-3157248.log
python3 json reads of bench/fault-va/out/memknob-2026-11-29/records/{FASTERA-r1,FASTERA-r2} and
  bench/ab-v0210/rpcprof/out/port-ab-20261123/records/{W2-A-dec-r*,W2-B-dec-r*}
config diff: bench/fault-va/out/memknob-2026-11-29/configs/fast_era_tuple_W2_B_dec_r2_harness_paths_only.json against
  bench/ab-v0210/rpcprof/out/port-ab-20261123/configs/W2-B-dec-r2.json -> only --conversation-cache-dir, the two socket paths, log
git blame -L 21565,21565 and -L 23049,23049 src/program/generate.cpp -> e5d588c8cc, 2026-09-24
source read: generate.cpp :21485-21565, :22300-22360, :23049, :23525-23528; server.py :5789, :6880, :6992-7000
No boot, no GPU, no request to :8009.
