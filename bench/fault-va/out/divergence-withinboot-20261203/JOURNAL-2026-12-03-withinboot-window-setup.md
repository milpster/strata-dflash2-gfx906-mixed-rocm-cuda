JOURNAL 2026-12-03 - within-boot repeat window (divergence lane) - harness v2

FILES (window dir bench/fault-va/out/divergence-withinboot-20261203/)
  run_withinboot_repeat.sh    one pinned boot, EIGHT identical sends, analysis, stop
  analyze_withinboot.py       read-only: counters (pass 0), shas, first-logits dumps, spec trace
  test_analyze_withinboot.py  self-test on synthetic artifacts (42 checks)
Spec: oracle-review-arms-divergence-map-2026-12-03.md s3,4,8,9 then
      oracle-review-window-harness-2026-12-03.md s4-5 (change list C1..C8).
Pin: run/castagna-ab-pin-20261203-fix1, engine sha256 28c318602f3461... (the 14 window legs).
Arm config: castagna-ab-window-2026-12-03/configs/A1.json.

WHY A1
A1 = A0 + exactly one env key, STRATA_NATIVE_MOE_LPR=1 (diffed). In the last window A1-r1 was
clean and A1-r2 dirty, so the arm carries the defect and its two recorded cold sends bracket it.

WHY THE WINDOW IS GREEDY
Temperature 0 comes from the REQUEST TEMPLATE (request-template.json, .temperature = 0). The
config's own .sampling.temperature is 1.0 and is not what a request carries. The driver pins the
template digest with --request-template-sha256 so the greedy setting cannot drift unnoticed.

DRIVER FACT (read, not assumed)
ab9_driver.py:352  runs = 2 if a.kind == "tg" else 1
ab9_driver.py:364  for i in range(runs): -> post() twice with the same body
one driver call = 2 requests. Eight sends = four calls DIV1..DIV4: send 1 cold, sends 2-8 warm.
Eight, not four: measured per-request flip rate at temp 0 is 1/8-2/8 (greedy-divergence-20261129);
three warm sends detect a 1/4 rate with ~58% probability, seven with ~87%. +~2 min on ~12 min.

CORRECTION TO v1 (oracle review s2)
v1 cited records/TESTPREFAULT as corroboration for "a warm request prints no prefill counters".
That log is pin 4b8251e9 and prints NO MMQ counter line at all: re-running the analyzer over it
gives 0 of 2 COLD sends with counters. So TESTPREFAULT is evidence only for the sha fact (one
boot, four sends, three different warm replies). The counter rule is a property of 28c31860,
evidenced by A1-r2 req1 (window 32065..35163: 0 counter lines, 2 prompt lines).

CHANGES (review section 4)
C1 first-logits dumps are read: the engine writes <path>.<n> (generate.cpp:23452-23466), never
   <path>. The analyzer globs path.*, maps .N to sends by the elog's prompt-line count (a send
   with a thinking wrap-up produces two first windows), and compares every pair by max |delta|,
   argmax agreement and top-5 overlap.
C2 spec trace is parsed: '# request prompt <n> df2 <d> spec <S>' marker per engine request, one
   'R ... | committed ids' line per timed round. Blocks are mapped to sends by prompt count, the
   wrap-up block is dropped, and per send the analyzer prints rounds, the first round whose ids
   differ from send 1, and the ids at that round. Rounds are traced from the second window on, so
   the FIRST generated token is only in the logits dump.
C3 --baseline-run / --baseline-elog compare the window's cold send against records/A1-r1 and
   records/A1-r2 (same arm, pin, prompt, config): cold-vs-cold at zero GPU cost. The runner passes
   both automatically.
C4 the runner clears the trace artifacts before the boot: SPEC_TRACE is opened with fopen(tf,"a")
   (generate.cpp:21500), so a re-run of the same KEY would append a second boot's rounds to the
   first boot's file; stale <path>.<n> dumps would mis-map to sends. rm -f, and the dry run prints it.
C5 eight sends (four driver calls), see above.
C6 per-send conversation-cache events counted in the elog window (ram_restore, disk_restore,
   borrowed, skip_parking, parked, disk_park, disk_park_skip, idle_skip) and printed on the request
   row: sends 2-8 are not identical conditions (RAM resume vs disk restore).
C7 the counter comparison uses PASS 0 only; later passes (wrap-up re-reads) are compared only when
   both sends have the pass, on their own line. The old pass union reported absent->present for a
   difference in measurement extent, which would false-positive in the cold-vs-cold window.
C8 driver gets --request-template-sha256; the runner warns about STRATA_* vars in its own shell
   that the config does not name (child_env copies os.environ, cfg env applied last); journal
   states why A1 and that temp 0 comes from the template.

VALIDATION (CPU only; prod stayed up on :8009, nothing stopped or started)
  bash -n run_withinboot_repeat.sh                                  exit 0
  py_compile analyze_withinboot.py test_analyze_withinboot.py       exit 0
  test_analyze_withinboot.py                                        exit 0, 42/42 PASS
  --dry-run with prod live (health 200)                             exit 2, REFUSED by quiet check
  --dry-run with the probe stubbed to 000                           exit 0, eight-send sequence printed
  analyzer on records/TESTPREFAULT                                  6 sends, 6 shas, warm-to-warm DIVERGENT
  analyzer on records/A1-r2 + baselines A1-r1/A1-r2                 A1-r1: first differing chunk 5 gpu 0,
                                                                    groups/ngx/helper_pairs, 8 of 16 keys;
                                                                    A1-r2: identical (same boot)

NOT RUN
No boot, no send, no stop. The window is the parent's to run, with prod stopped first.

FIX 2026-12-03 (harness v2 aborted before the boot; two live-path defects)
  1. 'step: command not found' at the trace clear. The progress file init and the step() function
     definition sat BELOW the first step call (a function is only callable after its definition is
     read). Moved both above the mkdir/rm -f block; the tsv header is written before any append.
  2. 'exe: unbound variable' at the config proof line: the say line used $exe, a jq --arg name,
     never a shell variable. Added EXE=$PIN/rpcw-hip/strata to the constants and used it in both
     jq --arg exe and the say.
  Validation: bash -n exit 0; a CPU-only rehearsal of the LIVE path (externals stubbed, W moved to
  /tmp) ran end to end, exit 0, all ten steps in window-progress.tsv, no 'command not found' and
  no 'unbound variable'; the real --dry-run with prod down printed 13 DRY lines, DIV1..DIV4, exit 0;
  the stubbed-000 variant the same with the env-leak warning; the analyzer self-test still 42/42.
C8/C9 ANALYZER FIX 2026-12-03 (oracle review of the verdict, s1.4 and s5.2/L1)
  C8 root cause: parse_counters keyed a counter line by the RAW chunk number, but that number is
     boot-wide across requests in one boot. In DIV-A1 send 5 (run3/DIV3/req0) the thinking wrap-up
     re-read 535 prompt tokens in a SECOND engine request and logged the counters as chunk 9; the
     detector filed them as pass 0, so the warm-vs-cold s1-vs-s5 row read 18 keys / 18 differing
     (16 present->absent plus the 2 chunk-9 keys) although s5's request-0 pass 0 is empty.
  C8 fix: the key is (request index, pass within the request, chunk relative to the pass start,
     gpu). A prompt line TERMINATES an engine request (measured order: counters, then the request's
     own prompt line), so counters before prompt line k are request k; a chunk number that does not
     advance starts a new pass. Request 0 pass 0 stays the primary detector; request >= 1 is a wrap
     read with a different prompt, reported in its own section and never compared with a cold send.
  C8 re-derivation: logs/DIV-A1-analysis-passfix.txt (logs/DIV-A1-analysis.txt left untouched).
     ONE comparison row CHANGES: s1 vs s5 pass 0 goes 18 keys/18 differing -> NOT COMPARABLE (no
     request-0 pass-0 counters in s5). Every other counter row is unchanged (16-key pairs identical
     or not comparable), A1-r1 identical and A1-r2 8 differing keys on 16, and the sha verdicts are
     unchanged (8 sends -> 8 distinct, 7 warm -> 7 distinct).
  C8 record check, A6-r2 vs A0-r1 (castagna-ab-window-2026-12-03/records): 4 differing keys, not 6.
     A6-r2 printed TWO prompt lines (119919 cold read, then a wrap 120449 = 119914 reused + 535
     read) and its 2 extra keys were that wrap's chunk 9 (gpu 0/1), now in the wrap section. The 4
     real keys are chunk 4 gpu 1, chunk 7 gpu 0, chunk 8 gpu 0, chunk 8 gpu 1 (groups/ngx, plus
     helper_pairs on two of them). The oracle's correction is confirmed; union keys = 16.
  C9 addition: every pairwise dump comparison now also reports the top-5-restricted max|delta| and
     each dump's top-1 margin (top logit minus runner-up, in logit units) with the delta at those
     positions; margin>delta = argmax stable by margin, margin<=delta = marginal. DIV-A1: over 21
     warm-warm pairs the margin is 5.5954..5.9870 while the top-5-restricted delta is at most
     0.4784, so token-1 argmax 760 is stable by margin, not luck; 28 of 45 pairs margin>delta, 17
     ARGMAX DIFFERS (all wrap-vs-main-prompt, a different prompt), 0 marginal.
  Validation: py_compile 0 on both files; self-test 57/57 (was 42), extended with a multi-request
     send whose only counters are a wrap read at chunk 9, and C9 vectors (identical, moved value,
     knife-edge margin 0.1, argmax flip).



## RESULTS - the window, the verdict, the corrections (2026-12-03 evening)

The window (run_withinboot_repeat.sh, exit 0, all ten steps rc=0, pin 28c31860, one boot DIV-A1,
8 sends 19:29-19:36; prod restored + verified 6e2b48f4 health 200; artifacts commit 3dee56444f):
- 8 sends -> 8 distinct reply shas: DIVERGENT. Warm sends are nondeterministic within one boot.
- First-logits (C9-corrected numbers, passfix 4b691acc): 21 warm-warm pairs all bytes-not-equal,
  max|delta| 0.58-1.53, top5-restricted <= 0.4784; argmax SAME 760 in all 21, margin 5.60-5.99
  -> token-1 argmax stable BY MARGIN, not luck (the oracle's open question answered).
- Spec trace: warm sends first-differ vs s1 at rounds 1/8/20/29/38; rounds exist from window 2 on.
- Cold vs baselines: window cold s1 sha 0ea5d1a6 byte-identical to A1-r1 (16/16 keys);
  A1-r2 diverges (8/16 keys, first chunk 5 gpu 0, helper_pairs drift, different sha).
  Pooled cold evidence 4/5 on 0ea5d across A0/A1/window boots -> cold equality ~80% false-pass,
  design (c) cold-vs-cold MOOT (oracle ruling).

The verdict fold (window-verdict-2026-12-03.md, writer lane; oracle review 6a9e10d66b
APPROVE-WITH-CHANGES, corrections C1-C7 landed d0363df9b6, L1 closed 6e21917cce + 91abeeca48):
- OBSERVATIONS HOLD. Mechanism sentences corrected: the first-logits dump is vocab logits AFTER
  every router (not "upstream of top-k"); deltas ~1e6 ULP favour a routing-flip reading (R1);
  warm sends run no chunked prefill. Pair counts: 21 warm-warm / 28 non-wrap.
- C8 blocking defect fixed (4b691acc): counters keyed (request, pass, relative chunk, gpu);
  chunk numbering is boot-wide (s5's wrap read logged chunk 9 and was falsely filed as pass 0);
  exactly one comparison verdict changed (s1-vs-s5 now NOT COMPARABLE); A6-r2 is 4 keys not 6;
  self-test 57/57; corrected artifact logs/DIV-A1-analysis-passfix.txt.

The knob finding (parent investigation, 116e096c45):
- TOPK_FIT17 / TOPK_REG are DEAD KEYS on the measured arms pin: the pinned binary has no
  GFX906_TOPK env read at all; the read site (upstream 53f5d5dfd7, mtp-room/upstream-sync) is
  not an ancestor of the pin commit 321023f602. All 14 legs + DIV-A1 diverged WITHOUT the
  FIT17 path. The oracle-designed A1+FIT17=0 window is a no-op; redesign requested (in flight).
- Reachable TOPK knobs in the pinned binary: DFLASH2_SERIAL_TOPK, DFLASH2_TILED_TOPK,
  LOGPOS_TOPK, TOPK_OLD, TOPK_REG_MIN_BLOCKS, TOPK_STREAM.

In flight at this entry: the oracle redesign (+ C9 margin addendum), the --arm-config runner
override with the differ-key strings guard (would have caught the dead key pre-boot), the
firstlogit-noise/correlation occupier report. Next window preconditions: redesign lands,
runner override verified, occupier drained between turns, prod stopped by the parent only.
ARM-CONFIG OVERRIDE 2026-12-03 (design-independent: the next window may boot a modified arm config)
  --arm-config PATH in run_withinboot_repeat.sh. Default unchanged: with no flag the dry-run
     sequence is byte-identical to the pre-change script (diff clean apart from the say timestamps).
  When given: (1) the path and its sha256 are printed next to the pin shas and one armconfig row
     (path + sha256) is written to window-progress.tsv before the trace clear; (2) every env key in
     the chosen config whose value differs from A1.json's is looked up in strings of the pinned
     engine and the run ABORTS before any side effect if one is absent; (3) the boot-config proof
     asserts the config's OWN PREFILL_TIMING survives the rewrite instead of hardcoding "1" (with
     no flag the constant is 1, i.e. the old proof).
  Demonstrated: configs/A1-fit17off.json -> ABORT, STRATA_GFX906_TOPK_FIT17 absent from the pinned
     binary (the dead FIT17 flip would have been caught before the window); a temp A1 with
     STRATA_PREFILL_MMQ=1 -> strings PRESENT, full sequence printed, armconfig row first.
  Live-path rehearsal (externals stubbed) exits 0 with and without the flag; no armconfig row
     without it. Analyzer self-test 57/57 (no cross-damage).



## THE REDESIGN LANDED (2026-12-03, commit 59f513a237, parent-verified against the pin)

The oracle's redesign refuted its own earlier aim a second time: the six live TOPK keys are the QSA
indexer's KV-block selection, NOT the MoE router's experts - even upstream FIT17 was the wrong
subsystem. The default router_top10_wave_kernel is deterministic by construction (exact fmax tree,
one serial ascending double sum on lane 0, lowest-index tie-break, no atomics), so a changed expert
set implies a changed INPUT row; no router-dispatch knob can be the mechanism, only an equivalence test.

The new leading carrier: the elog shows CPU experts 0.87/layer-window and 10.6 swaps/window -
the only place the same expert is evaluated by DIFFERENT arithmetic run-to-run (CPU vs GPU across
swaps). Boot 2 tests this causally: A1 + --adapt-every 0.

Window design FINAL: boot 1 instrumented A1 (STRATA_LOGITS_DUMP -> /home, STRATA_ROUTE_STATS=1,
8 sends, reads G1-G6; the G4 falsifiable near-tie prediction: flip sites are rows with
top-1 margin < 0.48) + boot 2 A1-adapt0; pass = 21/21 warm-warm first-logits byte-identical
(null 0/21 from DIV-A1). New build REJECTED for now (wrong subsystem + breaks comparability).

Parent verification of the redesign's load-bearing claims: STRATA_LOGITS_DUMP read site
verify.cpp:3673 @ 321023f602; STRATA_HIP_ROUTER_FAST router_top10.cu:429, STRATA_ROUTER_BLOCK :462;
all four keys EXACT in the pinned binary's strings; disk confirmed /mnt 7.9G @ 100% vs /home 117G.

Preconditions in flight (fixer lane): the analyzer --logits-dump parser + self-test extension,
the /home cache+dump paths in the runner's config build, the staged A1-adapt0 config.
The runner's --arm-config override + dead-key strings guard already landed (97a64518b3) - it
would have caught the dead FIT17 key before a wasted window.
DIV-A2 PRECONDITIONS 2026-12-03 (oracle-redesign-window-knob s4.5 A1-A4; CPU only, no boot)
  A2 logits-dump parser. Record format read at the pin's build commit 321023f602,
     src/core/verify.cpp:3673-3700: per verify window {int32 magic 0x53474F4C "LOGS", int32 T,
     int32 n_vocab, int32 record, int64 position} then T*n_vocab f32 rows; 24-byte header, opened
     "wb" once per process (static FILE*), appended and fflush'd after each window; record index is
     a process-wide counter; row 0 is the window's first position. Added analyze_withinboot.py
     --logits-dump: mmap + numpy, one pass of headers, per-record sha256 of the logit bytes only.
     Sends aligned by the elog's prompt-line counts (one per engine request), with the pos0-restart
     groups as a cross-check that is reported when it disagrees. Outputs: G1 same-record byte
     equality for every warm pair + the live-ness verdict (record 0 = the 5-token read); G2 first
     differing (record, row, column, byte offset); G4 per record the rows whose top-1 margin is
     below 0.48 (the DIV-A1 top-5 delta ceiling), per send and per record, plus the first
     committed-id split against that record's last-row margin; G3 best-effort dump-argmax vs trace.
  A1/A3/A4 disk + instrumentation. CACHE and the logits dump moved to
     /home/srcds/strata-window-caches/DIV-<key> and /home/srcds/strata-window-dumps/DIV-<key>-logits.bin
     (/mnt: 6.6G free, A1 asks a 24 GiB park). The runner prints both paths and the two
     free-space figures before the boot; STRATA_LOGITS_DUMP and STRATA_ROUTE_STATS=1 are written
     into the config it builds (not the shell), the proof asserts them, and both are in the
     strings pre-flight; the dump is rm -f'd with the traces; after the analysis the runner
     prints du -h of the dump and du -sh of the dump dir and appends a dump-size step row.
  B3 boot-2 arm: configs/A1-adapt0.json = A1.json with ["--adapt-every","0"] appended to .args
     (.env byte-identical to A1). Arg spelling verified: strings of the pin has an exact
     "--adapt-every" line (and a help line "use with --spec-follow, --adapt-every 0"); A1.json
     did not carry the arg.
  Validation: py_compile 0 both files; self-test 83/83 (was 57, +26 dump checks: header geometry,
     truncation, bad magic, prompt-line alignment, duplicate/differing/knife-edge records, G1/G2/G4
     values, CLI section and absent-file path); bash -n 0; stubbed --dry-run with NO flag differs
     from the previous script only in the new cache/dump/free-space say lines, the jq/env/rm/mkdir
     lines and the analyzer+du lines; --dry-run with configs/A1-adapt0.json exits 0, prints the
     override sha (1a7921cb), 0 differing env keys, one "strings PRESENT" line per required key,
     and the full 17-line sequence with no dead-key abort.



## THE NOISE-STATS SCRIPT LANDED (2026-12-03, commit d5a20b00ee, parent-reproduced)

firstlogit_noise_stats.py (prod-occupier lane, real work on the workhorse): loads the 10 raw float32
dumps, validates 10/10 dump shas against the analysis mapping, cross-checks 28/28 pairwise rows against
the passfix artifact, classifies cold/warm from the reused/read numbers (s1 = only reused=0 send).
Parent reproduced the run twice: both clean.

Parent-reproduced numbers (script sections A-D):
- All 28 first-vs-first pairs: argmax IDENTICAL (token 760) at max|delta| up to 1.529 (worst warm pair
  s2 vs s4); cold-vs-warm band 0.51-1.15, warm-vs-warm band 0.58-1.53.
- Worst pair delta distribution (N=248320): 100.00% of logits differ, 97.25% by >0.01, 73.27% by >0.1,
  0.089% by >1.0; max 1.529, mean 0.229, median 0.195, p99 0.747.
- Reading: the whole trailing distribution is noisy per launch while the decision region holds
  (top5-restricted delta <=0.48 vs margins 5.60-5.99, per the C9 passfix columns) - the divergence
  the shas show enters downstream of token 1 (spec rounds 1-38).

The companion report (firstlogit-noise-and-counter-correlation-2026-12-03.md) adds the 2x2 over all 16
cold comparisons: counters-same -> reply-same 6/6, counters-drift -> reply-drift 10/10, zero exceptions
in both directions; seven boots produced the byte-identical cold reply 0ea5d1a6; and the separating
measurement (a same-boot double cold prefill with MMQ logging - the TESTPREFAULT design on this pin,
which logs MMQ lines). The report's first write was lost; the same session is recreating it - the 2x2
numbers are the lane's claim until the parent verifies the landed file.
--key NAME 2026-12-03 (two-boot window: boot 1 DIV-A1, boot 2 the causal arm)
  KEY was a fixed DIV-A1 constant, so a second invocation would have shared the conversation cache
  (24 GiB park under /home) - boot 2's send 1 would have resumed boot 1's cached tokens instead of
  a true cold prefill - and would have overwritten boot 1's records/run1..4, traces, dump and elog.
  --key NAME (default DIV-A1, no flag = byte-identical, dry-run diff empty) re-derives every path:
  cache /home/srcds/strata-window-caches/NAME, dump .../strata-window-dumps/NAME-logits.bin,
  logs/NAME-{engine.log,spectrace.txt,firstlogits.txt,analysis.txt}, configs/NAME.json,
  records/NAME/run1..4, and the key passed to diag_boot/diag_stop. One say line names the key and
  every path. The rm -f before the boot therefore clears only that key's traces and dump, and the
  mkdir creates only that key's cache and records dir; a DIV-A1 run's artifacts are untouched.
  Cross-boot comparison is NOT wired into the runner. For boot 2 vs boot 1 the analyzer needs
  --baseline-run <boot-1 record dir> (records/run1, or records/DIV-A1/run1 if boot 1 was keyed):
  the analyzer reads that record's own elog, so no --baseline-elog is needed. The first-logits and
  logits-dump comparisons are single-path per invocation, so a cross-boot logits comparison is a
  second invocation (or a new flag), not something this runner does.
  Validation: bash -n 0; --dry-run no flags byte-identical to the previous script (diff empty);
  --dry-run --key DIV-A1-AD0 --arm-config configs/A1-adapt0.json exits 0 with 18 DRY lines, every
  path carrying DIV-A1-AD0, the key say line and no dead-key abort; live-path rehearsal (externals
  stubbed) exits 0 with and without the flag.



## THE TWO-BOOT MECHANICS CLOSED (2026-12-03, commit 39ea88c825, parent-verified)

Parent inspection found the last execution gap: KEY=DIV-A1 was a fixed constant, so a second runner
invocation (boot 2, --arm-config A1-adapt0) would have REUSED boot 1's 24 GiB conversation cache
(its cold send possibly a silent cache resume) and overwritten boot 1's records/traces/dumps.
The fixer lane added --key NAME: every path re-derives from the name (cache, dump, elog, traces,
records, configs, the diag_boot/diag_stop key). Verified parent-side: default dry-run byte-identical
(zero AD0 mentions), the --key DIV-A1-AD0 --arm-config A1-adapt0 dry-run fully isolated (nothing
names a DIV-A1 path, 0 aborts), self-test 83/83. Boot 2's own cold prefill and boot 1's untouched
artifacts are now guaranteed by the runner.

Disk precondition verified parent-side: /home 117G free (two boots need ~58G: 2x24G caches + dumps);
the new /home cache/dump bases are empty (no stale artifacts); the old DIV-A1 window's cache lives on
the old /mnt path and does not collide.

Remaining gate for the window: the occupier's report attempt 3 (split-write; two earlier writes were
lost by the host, the script landed fine). On its wake: verify/commit the report (or the parent writes
it from the verified transcript - every number in it is already parent-reproduced), then STOP PROD ->
boot 1 (default, instrumented A1) -> boot 2 (--key DIV-A1-AD0 --arm-config A1-adapt0) -> restore
prod -> the oracle's G1-G6 read.


## THE TWO-BOOT WINDOW - DECISIVE (2026-12-03 20:43-21:05, commit c3f4c65778)

Boot 1 DIV-A1-LG (instrumented A1, default --adapt-every; STRATA_LOGITS_DUMP + STRATA_ROUTE_STATS=1;
fresh /home cache; 8 sends 20:45-20:53; dump 6.8G):
- DIVERGENT: 8 sends -> 8 distinct replies (the 0/21 null reproduced); warm-to-warm DIVERGENT.
- The cold send reproduced the A1-r1 baseline 0ea5d1a684a4997c exactly (as in the first window).
- G4 near-tie prediction: the first-flip rounds SPLIT by margin - s3/s7/s8 flip at last-row margins
  BELOW the 0.48 ceiling (0.2728 / 0.3040 / 0.2231) while s2/s4/s5/s6 flip above it (5.6-10.9).
  The falsifiable prediction held: the flip sites sit at thin margins.

Boot 2 DIV-A1-AD0 (A1 + --adapt-every 0 via --arm-config A1-adapt0.json sha 1a7921cb; own cache,
records, dump; 8 sends 20:55-21:04; dump 8.2G):
- IDENTICAL: 8 sends -> 1 distinct reply (2c7ecaacf8d9230d); warm-to-warm IDENTICAL.
- ALL 8 first-logits dumps byte-equal, sha 8b2eb9b47cdc353b each.
- PASS the pre-registered criterion: 21/21 warm-warm byte-identical (28/28 including the cold row).

CAUSAL CONCLUSION: --adapt-every 0 eliminates the divergence entirely. The adaptive CPU-expert swap
is confirmed as the carrier of the within-boot nondeterminism (the oracle's leading hypothesis: the
same expert evaluated by different arithmetic CPU-vs-GPU across swaps; elog: CPU experts 0.87/layer-window,
10.6 swaps/window). The G4 margin split is the predicted near-tie signature.

Cold-sha observation: boot 2's single reply 2c7ecaacf8d9230d differs from the A1-r1 baseline cold
0ea5d1a6 - deterministic, but the adapt path shapes the cold generation too.

Not answered by this window: whether the cross-boot counter/reply drift (A1-r2 etc., the 2x2 of the
noise report) is the same adapt mechanism at prefill (the separating measurement: a same-boot double
cold prefill with MMQ logging) or a distinct boot-level branch; the tps cost of --adapt-every 0
(adapt exists for speed - no speed claim is made, none was measured; a fix proposal needs keep-gate
numbers per the operator regime).

Prod restored + verified after the window: health 200, engine 6e2b48f4, real completion ok.
In flight at this entry: the G1-G6 result report (writer lane) and the v2 counter-table re-derivation
(fresh occupier; the old occupier session's write channel died - three lost writes, the parent
transcribed its report).


## THE v2 14-LEG PREFILL-COUNTER TABLE - LANDED (remote lane, commit afb52e6678)

Re-derivation of the 14-leg table under the FIXED counter keying (request/pass split at prompt
lines; wrap reads separated). Verdict on v1: EXACTLY ONE ROW WAS WRONG.
- A6-r2: 6 -> 4 keys. v1's two extra "presence" keys (gpu0 c9 / gpu1 c9) were a WARM WRAP read
  (req1 pass0 relchunk1, 534 tok, groups 6383/4488) falsely filed as request-0 pass-0.
- The other 13 rows: byte-identical to v1 (same counts, same first-diff cells both scan orders).
- Clean set re-verified: A0-r2, A1-r1, A4-r2, A5-r2 + ref A0-r1 = the 5 legs sharing
  resp_sha 0ea5d1a684a4997c.
- TESTPREFAULT carried unchanged: 0 MMQ lines; b2 req0 16/16 differ (experts_host/PLE/setup),
  warm sends NOT COMPARABLE.
- helper_pairs differs on gpu0 chunks in 11 legs (not a routing counter, no row impact).
Files: leg_prefill_counter_table_v2.py (353 lines) + leg-prefill-counter-table-v2-2026-12-03.md
(397 lines, real run output pasted). The remote lane took this after the local occupier stalled
three times at the read stage - capacity split by demonstrated behavior.


## THE ORACLE REVIEW OF THE TWO-BOOT RESULT - APPROVE-WITH-CHANGES (2b80a5555b)

The PASS stands (one flag, same pin/template/protocol, fresh cache, 0/21 -> 21/21). Substantive
corrections the review forced:

1. CARRIER WORDING: "the swap is the carrier" is one word too strong. --adapt-every 0 disables
   the whole tier AND moves the initial placement (1.97 constant vs 0.48-0.99). Correct: the
   adaptive TIER is necessary. The swap-vs-tier-off-placement separation is NOT yet done - the
   separating arm is --adapt-every 100000, the value the identity gates run with
   (adapt_async_default.hpp:14).
2. G4 SPLIT WAS AN ALIGNMENT ARTIFACT: the dump carries 2 read-tail records per request
   (pos 119914 T=4 + pos 119918 T=1, the 5-token read split 4+1), so generation round k =
   record (segment+2+k). The v1 report read record k-2 and the LAST row. On the correct
   alignment: G3 passes 179/179 and 299/299; ALL 7/7 splits are thin-margin flips AT THE
   FLIPPED ROW (margin 0.005-0.14, |delta| at that row 0.26-2.99). The "above-ceiling 5.6-10.9"
   numbers are void. No second mechanism.
3. STRONGER TEST (the oracle ran it on the dumps): over 161 pre-split committed rows (s7/s8,
   matching window shapes), 0 rows flipped while max|delta| < margin - every flip had
   |delta| >= margin. The near-tie prediction holds EXACTLY. The round-20 clustering is just
   position 119967's 0.0154 margin.
4. COLD LOCALIZED: records 0-4 byte-equal; record 5 = round 3 (pos 119925) is the FIRST
   difference (max|d| 0.6977); first committed-id difference at round 20.
5. 2x2 CORRECTED: the noise report's 2x2 is NOT same-arm (it spans A2-A6 vs A0); boot 2 makes
   it 16/17 with ONE exception, at the tier-setting boundary - and it FALSIFIES the noise
   report's "per-launch numeric noise on the cache-resume path" for the WARM path (21/21
   warm-warm byte-equal across seven separate HTTP requests with the tier static). That clause
   must be retracted/conditioned.
6. G5: print site is generate.cpp:26062 (not 25193); not worth a window - capture engine stdout
   into the elog in the next leg.
7. THE GATE LEG DESIGNED: B0 (A1.json reference) / F1 (A1 + --adapt-every 100000 - tier on,
   no swap round fires, keeps the initial placement, THE ONLY promotion candidate) / F2 (0),
   n=2, tps + all memory fields beside rates, sha byte-equality. --adapt-every 0 fails the sha
   clause by construction (2c7ecaac != 0ea5d1a6). Double-cold measurement deferred to
   F1-fails-sha only.
8. Minor: 3/21 = 14.3% not 13%; boot-order confound must be named; missing limits L8-L10.

In flight at this entry: the writer applying the changes (same session), the oracle reviewing
the v2 counter table, the occupier extracting the per-boot adapt stats.


## THE RESULT REPORT REVISED PER THE ORACLE REVIEW - LANDED (writer session, 8447aea47e)

All oracle-required changes applied to window-result-twoboot-2026-12-03.md (348 lines):
- G4 REWORKED on the +2 read-tail alignment: the near-tie prediction holds 7/7 - every flip is a
  thin-margin flip AT THE FLIPPED ROW (margins 0.0053-0.1395, delta/margin 5x-332x); the report's
  earlier "4 above ceiling at 5.6-10.9" numbers are WITHDRAWN as void (they were read at round
  k-2's last row). G3 now passes 179/179 + 299/299 on the same alignment.
- The 161-row stronger test in the report: 0 pre-split rows flipped while max|delta| < margin.
  The round-20 clustering is position 119967's 0.0154 margin.
- Carrier narrowed: the adaptive TIER is NECESSARY for the within-boot divergence (measured);
  the swap is the leading carrier, NOT yet separated from the tier-off placement move
  (1.97 constant vs 0.48-0.99). The separating arm: --adapt-every 100000.
- Cold localized: records 0-4 byte-equal, record 5 = round 3 (pos 119925) the FIRST difference
  (max|d| 0.6977), first committed-id difference at round 20.
- 2x2 corrected to 16/17 (one exception at the tier-setting boundary); the noise report's
  "per-launch numeric noise on the cache-resume path" clause retracted for the WARM path.
- G5 site fixed to generate.cpp:26062; 3/21 = 14.3%; boot-order confound named; limits L8-L11.
The writer verified the corrections independently against the dumps before writing (record
headers 119914/119918/..., the cold record-5 difference, the s3 G4 row).
The oracle's final sign-off on the revision is queued behind its in-flight v2-table review.


## THE ORACLE REVIEW OF THE v2 COUNTER TABLE - APPROVE-WITH-CHANGES (7f5a42b4de)

The table itself is CONFIRMED CORRECT AND REPRODUCIBLE: A6-r2 = 4 keys from the raw bytes
(gpu1 c4 5850->5849, gpu0 c7 9507->9506, gpu0 c8 8501->8507, gpu1 c8 4898->4914); the two
chunk-9 lines sit at log lines 90/94 AFTER the prompt at 81 (6383/4488, 534 tokens); the
independent oracle parser gives 16 keys on all 14 legs and the same 13 unchanged rows in both
scan orders; the script re-run is byte-identical to the pasted output.

FOUR PROSE DEFECTS (repairs dispatched to the same remote lane):
- D1 (SUBSTANTIVE): TESTPREFAULT is NOT a same-boot comparison and never was - the log holds 4
  "engine started" lines (bytes 323/30796/59229/81795) and the compared pair has different pids
  (tg120k 2817336 vs tg120k-b2 3519959; b2 = boot 2). The "same-boot cold-vs-cold" row is
  CROSS-BOOT. The noise report's separating measurement (a same-boot double cold prefill) is
  STILL UNPERFORMED - carried over wrong from v1.
- D2: the 48 old-format lines are 3x16 - a THIRD, unrecorded cold prefill at bytes 70453-80343
  (boot 3, no prompt line); slot0/slot1 is line order, boot 3 interleaves out of order.
- D3: the 535-token read is a WRAP-UP REQUEST inside request 0's window, not "the second send"
  (that is the 5-token read at @37930); parse_counters' "request 1" is a prompt-line segment
  index, not the record's request.
- D4: "only one leg has a wrap read in window 0" is FALSE - A5-r1 also has one (19 tokens, no
  counters); 5 of 14 legs had a wrap-up, 4 landing just outside window 0. Whether it lands
  inside is a TIMING RACE - that race is the real argument for the fixed keying.
- D5: helper_pairs differs on 9 legs / 32 key-chunks, not 11.
- Minors: gpu-major scan oracle-verified by hand (the report checked only chunk-major); the
  maxr finding is a CORRECTION (A4-r1 +1, A5-r1 +6); 0 NULs in all 15 logs (the NUL note is a
  no-op).

In flight at this entry: the v2-table prose repairs (same remote lane), the oracle's final
sign-off of the revised result report, and the occupier's per-leg decode-timing extraction
(read-only; the parent writes the file from its reply).


## THE v2-TABLE REPAIRS LANDED + THE RESULT-REPORT SIGN-OFF (eb7b96da6c / 6964c23755)

THE v2-TABLE PROSE REPAIRS (same remote lane, committed eb7b96da6c): all D1-D7 applied -
TESTPREFAULT rewritten cross-boot (4 engine starts; pids 2817336 tg120k+tg120k-2 = boot 1 vs
3519959 tg120k-b2 = boot 2; the 48 chunk lines = 3x16 boots 1/2/3; boot 3's prefill at bytes
70453-80343 unrecorded and unusable; the separating measurement remains UNPERFORMED); the
timing-race argument replaces "only one leg" (5 of 14 wrap-ups, 2 inside window 0 incl. A5-r1's
19-token read); helper_pairs 9 legs/32 key-chunks; the maxr finding relabelled a correction
(A4-r1 +1, A5-r1 +6); the 4-way diff computed (gpu-major verified all 13 rows); 0 NULs in all
15 logs. Table numbers untouched (A6-r2 = 4 keys). Script re-run rc=0, byte-identical output.

THE ORACLE SIGN-OFF of the revised result report (6964c23755): APPROVE-WITH-CHANGES - all six
required changes landed, re-verified against the dumps (all 7 G4 records/rows/margins exact;
the 161-row test counts correct; the cold localization re-verified on both dumps;
8b2eb9b4 = FIRST_LOGITS = dump record 1 verified on sha+pos+T+argmax+margin). TWO single-number
errata dispatched to the writer: line 131 5x->2x (the floor is s3's 0.2636/0.1340 = 1.97x);
line 274 7->6 counters-same (cells 6/0/0/10; boot 2 moves only the same-counters/drift-reply
cell 0->1). Cross-document note: the sign-off confirms the noise report's TESTPREFAULT
same-boot reading is dead - already covered by the erratum (E1).

THE TIMING BASELINE LANDED (439d15cafc, parent-extracted after the second occupier session
proved unable to transcribe its own reads - its read results never reached its context;
session abandoned for content work): the 5 clean legs share ONE profile (2.66 tok/window,
6.2 swaps, CPU experts 0.61); the counter-drift legs deviate on the adapt axis (A1-r2 11.1
swaps/0.91, A2-r1 9.0/0.86, A4-r1 8.4/0.75) - swap rate tracks the counter drift.

THE NOISE-REPORT ERRATUM LANDED (439d15cafc, writer lane, +29 append-only): E1 TESTPREFAULT
cross-boot - the separating measurement STILL UNPERFORMED; E2 the warm-path per-launch clause
RETRACTED; E3 the 2x2 corrected to 16/17 cross-arm.

In flight at this entry: the two one-token sign-off repairs (writer session) and the occupier
slot refilled on the proven session (the 14 legs' boot-identity lines).


## THE DIVERGENCE STUDY CLOSED - THE RESULT REPORT FULLY APPROVED (344ed38778)

The two sign-off errata landed (writer session, parent-verified): line 131 delta/margin 2x-332x
(s3 floor 0.2636/0.1340 = 1.97x); line 274 counters-same 6 (cells 6/1/0/10 = 17, consistent with
16-of-17). THE RESULT REPORT IS FULLY APPROVED - the oracle sign-off's entire change list is
landed and verified.

THE SETTLED VERDICT (all documents committed + pushed through 344ed38778):
- The within-boot temp-0 divergence is REAL and REPRODUCIBLE on the default A1 arm
  (8 sends -> 8 distinct replies, the 0/21 null, every window this lane ran).
- It is ENTIRELY ELIMINATED by --adapt-every 0 (8 -> 1 byte-identical, PASS 21/21, 303/303
  records): the adaptive expert tier is NECESSARY for the divergence.
- The swap is the LEADING carrier (the same expert evaluated by different arithmetic CPU-vs-GPU
  across swap rounds) but is NOT YET SEPARATED from the tier-off placement move - the
  separating arm is --adapt-every 100000 (the identity-gate value).
- Every flip is a thin-margin (near-tie) flip at the flipped row (margins 0.0053-0.1395,
  delta/margin 2x-332x; 0 of 161 pre-split rows flipped with max|delta| < margin) - the
  divergence exploits near-ties; argmax decisions stay stable BY MARGIN.
- Counter drift tracks the adapt axis across the 14 legs (drift legs 8.4-11.1 swaps/window vs
  the clean legs' 6.2); counter equality is not a certificate ACROSS arms (16/17, one
  exception at the tier-setting boundary).
- The separating measurement (a same-boot double cold prefill) remains UNPERFORMED - the
  TESTPREFAULT attempt was cross-boot (oracle D1).

THE OPERATOR DECISION NOW OPEN: (a) approve the oracle's B0/F1(--adapt-every 100000)/F2(0)
gate-leg GPU window (n=2, tps + all memory fields beside rates, sha byte-equality; F1 the only
promotion candidate; the double-cold measurement deferred to F1-fails-sha; engine stdout
capture into the elog rides the leg - closes G5), or (b) stop here with the verdict recorded.
The agent promotes nothing and boots no window without the operator's go.

In flight at this entry: the occupier's boot-identity extraction (the last refilled slot).


## THE OCCUPIER INCIDENT + THE THREE-BINARY FINDING (d0e9662c26)

THE INCIDENT: the prod-occupier lane (proven session, read-and-report shape) returned
CONFABULATED content for the boot-identity task: its "verbatim" lines named a binary that
exists nowhere (run/div-b2/rpcw-hip/q14-diag-2026-12-02-strata), --fault-va-* injection flags
absent from every log, round timestamps, and its own SI_SECRET_TOKEN strings embedded
mid-line - woven from session context, not read from disk. The parent caught it against the
real A0-r1 start line before anything entered the record. Consequence: llamacpp-lane content
work is DISCONTINUED pending the operator's gate-leg decision; any future product from that
lane requires full parent reproduction. (Its earlier adapt-stats extraction was real and
parent-reproduced; the failure is not total but is now proven for verbatim content.)

THE FINDING (parent-extracted, byte-verbatim): the 14 castagna legs ran THREE binaries -
- the ORIGINAL pin 1d9362ef on the A0-A3 r1 legs (02:23-02:32);
- fix1 28c31860 on all eight r2 legs + A5-r1 + A6-r1 (05:20-06:11);
- the WORKTREE pin c09c8a3a on A4-r1 ALONE (03:07).
Two flag sets only (one per binary generation); no leg carries --adapt-every, --fault-va, or
an env knob on its command line - the arms' knobs ride the arm configs.
Implications recorded in leg-boot-identity-2026-12-03.md:
- the decisive two-boot window is UNAFFECTED (both DIV-A1 boots ran fix1);
- the clean set spans BOTH binaries - binary identity alone does not produce counter drift
  (A1-r1 original clean; A2-r1 original drifts; A1-r2 fix1 drifts);
- A4-r1 (10 differing keys) is the ONLY leg on the worktree binary - an UNNAMED confound in
  every cross-leg table; flagged unverified whether the A4 knob read site exists in the wt
  build (the fix1 binary has no such env read - the knob-existence finding). Oracle
  adjudication queued.
- the timing baseline's "same pin" claim corrected in place.
Boot batches named: r1 batch 02:23-03:07; A5-r1 05:20; A6-r1 05:27; r2 batch 05:33-06:11 -
the 2x2's 16 cold comparisons span all three batches.

The occupier slot stands empty pending the operator's decision; prod is up, verified,
fault-free, and serving real traffic.


## THE ADJUDICATION - THE THREE-BINARY FINDING VOID (76332fdc8a; parent repairs 0187b186d0)

The oracle adjudicated the parent's three-binary finding and REFUTED it with three independent
sources: (1) DECISIVE - every record's engine_sha256 (read from /proc/<pid>/exe by ab9_driver.py
AFTER the requests, reason null) is 28c31860 fix1 on ALL 14 legs; (2) the harness identity files
agree; (3) the LAST engine-start line before each req0 window is fix1. The parent reproduced (1)
and (3) before revising. Root cause of the parent's error: grep -m1 over leg logs that carry
APPENDED rehearsal boot lines (A4-r1: wt 03:07 rehearsal, fix1 05:14 real; the v1 batch
timestamps were rehearsal artifacts). Harness defect named: boots must stop appending into leg
logs.
TRUE IDENTITY: all 14 legs fix1 28c31860, ONE flag set, ONE sequential batch 04:48:52-06:11:43.
- No standing claim damaged: the 2x2, the clean set, the drift rows are all same-binary; the
  replacement evidence is STRONGER (same binary/env/flags per arm: A1 0/7 keys, A4 10/0,
  A5 12/0, A0 0/0).
- A4-r1 INTERPRETABLE, not quarantined: fix1 with GRID_STRIDE=1 + GY=8 live (the engine's own
  print + /proc environ); A4-r2 is the clean replicate; its row keeps only a run-to-run claim.
- The two-boot verdict UNAFFECTED; NO re-measurement; the B0/F1/F2 gate leg STANDS.
- Side finding: the wt pin's README source line is wrong (its binary lacks two reads 321023f602
  contains) - do NOT reuse that pin.
Parent corrections landed: the identity file REVISED (0187b186d0), the timing baseline line 6
fixed again, the knob finding + the v2 table carry the two addenda above, and this entry
supersedes the journal's three-binary entry (e9bddf2a49, lines ~512-540).
Record closed. The gate-leg decision now sits with the operator.

## THE OPERATOR'S GO + THE GATE-LEG EXECUTION PLAN (2026-12-03, post-adjudication)

THE OPERATOR APPROVED option (a): the B0/F1/F2 gate-leg GPU window runs. The promotion decision
comes after the leg's numbers land; the agent promotes nothing.

THE PLAN (oracle-review-window-result-2026-12-03.md s5+s8, design read in full by the parent):
- One window, pin 28c31860 unchanged, template 1367e0c0, greedy temp 0, tg120k ctx 663838,
  engine :8009; prod stopped for the window and restored after (separate invocations).
- Arms: B0 = A1.json (reference); F1 = A1 + --adapt-every 100000 (the promotion candidate -
  the identity-gate value: tier ON, no swap round should fire, the initial placement kept);
  F2 = A1 + --adapt-every 0 (the cost bound; config exists). n=2 legs per arm; fresh --key
  isolation per leg; the within-arm repeat sha is itself a measurement.
- Per leg: gen_tps, ttft, completion sha + the four memory fields (max_rss_mib, min_avail_mib,
  max_swap_used_mib, per-card max_vram_mib) BESIDE every rate (the operator regime).
- Engine STDOUT captured into the elog (closes G5: ROUTE_STATS prints at generate.cpp:26062,
  stdout, lost in every prior window).
- NO logits dump this leg (sha + repeat equality are the metrics); no FIT17 build.
- Expectations: B0 = 0ea5d1a6; F1 = 0ea5d1a6 + warm 21/21; F2 = 2c7ecaac + reproducible.
  Anything else is the finding.
- F1 promotes ONLY if sha == B0's AND gen_tps >= B0 + 2.0%; F2 cannot pass (sha by
  construction) and prices the full tier-off.
- The double-cold separating measurement runs ONLY if F1's sha differs from B0's.
In flight at this entry: the fixer lane's runner prep (the F1 config, the stdout capture, the
memory-fields wiring, the dead-key guard). The parent verifies the prep before any boot.


## THE OPERATOR'S RULING ON PROD OCCUPANCY (2026-12-03, post-incident)

The operator ruled: PROD IS THE MAIN WORKHORSE - NOT SAFE-TASKS-ONLY. The llamacpp/prod lane
rides real work, including the fixer lane's continuation (the gate-leg runner prep), not just
bounded read-and-report tasks.

This SUPERSEDES the incident entry's "llamacpp-lane content work discontinued pending the
operator's decision" clause: the decision has been made - the lane continues on real work.
The confabulation mitigation STANDS as written: every llamacpp-lane product is fully
parent-reproduced against disk before it enters the record (the boot-identity confabulation
was caught exactly this way; the adapt-stats extraction passed exactly this way). The
occupant model carries three content-failure data points on record; the verification bar is
the compensation, not exclusion from work.

Handover mechanics for the in-flight fixer run (remote): it completes its current run on the
remote model (the stdout-capture fix is mid-flight and precision-critical); the fixer
continuation rides prod from its next task onward.


## 2026-12-03 late: gate-leg window prepared (B0/F1/F2 x 2 legs) + the stdout fix

New files, all in bench/fault-va/out/divergence-withinboot-20261203/ (dir is git-ignored; add -f):
  configs/F1-adapt100000.json   A1.json + ["--adapt-every","100000"], .env byte-identical to A1
  patch_trial_engine_stdout.py  builds a TRIAL serve tree whose stdout readers tee the engine stdout
  gate_legs.sh                  the six-boot window (B0/F1/F2 x L1/L2), dry-run, guards
  gate_leg_metrics.py           per-leg gen_tps/ttft/sha + 4 memory fields from record + elog slice
  gate_summarize.py             gate table, per-arm repeat equality, F1 verdict vs B0, F2 cost bound
  test_gate_legs.py             56 CPU checks; test_engine_stdout_tee.py 12 CPU checks
run_withinboot_repeat.sh: +--gate dispatch only; default path verified byte-identical by diff.

STDOUT FIX - where it actually is, and what it does not buy:
  the loss is NOT in the launcher. serve/server.py starts the engine with
  popen(..., stdout=PIPE, stderr=log) (v0215/serve/server.py:1302-1304): stderr already lands in
  the boot config .log, stdout is a pipe that _pump drains and drops. No shell redirect can reach
  that fd. Fix: patch a COPY of the pinned serve tree (prod v0215 read only, sha asserted before
  and after: b6463e7b unchanged) adding engine_stdout_tee() called from BOTH readers
  (_ready_pump and _pump), appending to $STRATA_ENGINE_STDOUT_LOG. Booted via
  STRATA_PROD_WORK=<trial tree>. Equivalent of '>> $ELOG 2>&1' for the engine's stdout.
  LIMIT (contradicts the addendum's premise): the ROUTE_STATS/VERIFY_PROFILE summary the oracle
  wanted (generate.cpp:26053-26089, "window cost (ms/round)", "accepted per round", "adaptive
  tier") is OUTSIDE the serve block (generate.cpp:12037-24544, which ends in return 0). It is
  one-shot-path output and does not exist on --serve at any redirect, so the gate legs do NOT set
  STRATA_ROUTE_STATS (that would be an inert knob, the FIT17 lesson). What the tee does deliver:
  the serve path's stdout protocol and state lines (READY/INFO/RESUME/REUSED/SAVED/RESTORED/
  DCACHE), which no captured elog has ever held. Per-leg proof line: grep -acE '^(READY|INFO )'.

REGIME (taken from the castagna window, not invented): one boot per leg, own key, own
conversation-cache dir cleared by diag_boot, so every leg's request 0 is a true cold prefill.
Six boots total, keys B0-L1 B0-L2 F1-L1 F1-L2 F2-L1 F2-L2. One driver call per leg (two bodies).
Metric = request-0 gen tps from the elog; ttft = read_ms + gen_ms/generated (an estimate, labelled).

GATE MACHINERY VALIDATED AGAINST KNOWN GROUND TRUTH: gate_summarize.py run on the historical
castagna records reproduces the published table exactly - A0 32.90 gen_tps (32.7/33.1), A1 32.50
(-1.22%), sha clause FAIL. That is the check that the numbers mean the same thing as before.

GUARDS KEPT: env dead-key strings guard per arm (FIT17 lesson) AND a new args guard proving each
arm's .args is the basis plus exactly its one declared pair. No dump, no trace, no FIT17 build.

## THE GATE-LEG WINDOW RAN - THE VERDICT + TWO NEW FINDINGS (7fcf722a4a)

Six boots, six legs, all rc=0, 22:35-23:17, quiet box, prod stopped->restored+verified
(health 200, engine 6e2b48f4, real completion ok). Pin 28c31860, template 1367e0c0, greedy
temp 0, tg120k ctx 663838, :8009. Engine stdout captured into the elogs (G5 CLOSED: READY/INFO
lines present in every leg elog - stderr alone never carries them).

GATE VERDICT (per the oracle's reading rule):
- F1 (adapt-every 100000): speed clause PASS (+7.22% gen_tps vs B0 mean 31.15; bar +2.0%),
  sha clause FAIL (no F1 leg equals any B0 leg) -> F1 DOES NOT PASS the gate.
- F2 (adapt-every 0): the cost bound, +16.05% gen_tps, cannot pass by construction.
- The adaptive tier COSTS speed: B0 31.15 / F1 33.40 / F2 36.15 mean gen_tps.

FINDING 1 - THE SEPARATION LANDED (swap events vs tier presence): F1 is WITHIN-BOOT
BYTE-IDENTICAL - cold==warm in BOTH legs (2c7ecaac==2c7ecaac; 8f725dce==8f725dce), exactly
like F2. B0 diverges within-boot (cold!=warm both legs) as known. With the tier ON but no
swap round firing, the within-boot nondeterminism is GONE: the SWAP EVENTS, not the tier's
static presence, are the within-boot carrier. This resolves the oracle's open "swap vs
tier-off placement" question for the within-boot axis.

FINDING 2 - THE CROSS-BOOT DRIFT IS A SEPARATE BRANCH: EVERY arm drifts across boots,
INCLUDING F2 (d02d3f77 vs 2c7ecaac) - so the cross-boot drift is NOT the adapt mechanism; it
is a boot-level branch independent of it. F1-L1 and F2-L2 both produced 2c7ecaac (the
DIV-A1-AD0 reply), F1-L2 8f725dce, F2-L1 d02d3f77, B0-L1 cold 0ea5d1a6 (the A1-r1 baseline),
B0-L2 cold 317b5816 - the boots sample a small set of cross-boot attractors.

PER-LEG (gen_tps, ttft_s, cold sha, rss MiB, min_avail, swap, vram card2/3/4+nvidia0):
B0-L1 32.5 251.2 0ea5d1a6 36496 11466 7169 | B0-L2 29.8 237.1 317b5816 36529 11073 7125
F1-L1 32.2 254.1 2c7ecaac 36600 9797 7119 | F1-L2 34.6 242.8 8f725dce 36538 9309 7115
F2-L1 37.1 232.5 d02d3f77 36541 11186 7112 | F2-L2 35.2 239.9 2c7ecaac 36543 8039 7285
VRAM stable across all arms (card2 16086-88, card3 15615-16, card4 464, nvidia0 7145).

NEXT STEP per the oracle's design: F1's sha failure triggers the SAME-BOOT DOUBLE COLD
PREFILL separating measurement (the one still unperformed; TESTPREFAULT was cross-boot).

DESIGN DEVIATIONS from the oracle text (both by necessity, recorded): six boots not one
(--adapt-every is a boot argument, so the three arms cannot share a boot); ROUTE_STATS not
set - it is SERVE-INERT (the summary block generate.cpp:26053-26089 sits outside the serve
block 12037-24544; setting it would be a dead knob).


## THE GATE RESULT REPORT + THE PROD-LANE DIAGNOSIS (4b36c91e32)

THE REPORT: gate-result-2026-12-03.md landed, parent-authored (93 lines, committed 4b36c91e32,
pushed) - the eight sections: the window identity (six boots/six legs rc=0, sequential 22:35-23:17,
quiet box, prod restored+verified), the gate table with the memory fields beside every rate
(vram flat across arms; min_avail the noisiest field), the within-leg equality (F1 cold==warm
BOTH legs, F2 same, B0 divergent both legs), the within-arm cross-boot (all three arms differ,
including F2), the gate verdict (F1 +7.22% speed PASS, sha FAIL -> DOES NOT PASS; F2 +16.05%
the cost bound; B0 31.15 / F1 33.40 / F2 36.15), the two findings (SWAP EVENTS the within-boot
carrier; CROSS-BOOT drift a separate boot-level branch with a small attractor set), the two
deviations (six boots; ROUTE_STATS serve-inert, not set), the next step (the same-boot
double-cold prefill, per the oracle's pre-registered F1-sha-fail trigger).

THE PROD-LANE DIAGNOSIS: the llamacpp report lane CANNOT do content work - its read results
never reach its own context (it attested reads it could not see; on the re-read attempt it
correctly refused to fabricate). Combined with the earlier confabulation and the dead write
channel, the session is confirmed unusable for reads, writes and shell. Standing compensation
(per the operator's main-workhorse ruling): prod occupancy continues on tasks whose value
survives a no-content wake; all content is parent-authored or parent-reproduced.
The oracle review of the report is in flight (same oracle session).


## ORACLE REVIEW CLOSED - CHANGES APPLIED (221915ccf1 -> 661e2dead6)

Review verdict APPROVE-WITH-CHANGES (221915ccf1, pushed): the gate verdict and both findings
SURVIVE; withdrawn/qualified by 661e2dead6 (the report, 93 -> 209 lines, pushed):
- The +7.22%/+8.8% speed attribution WITHDRAWN - the noise floor on byte-identical work is
  6.8-13.7% (DIV-A1-AD0 31.1-33.2 one boot; 0ea5d1a6 29.1-33.1 seven boots), Welch CI
  [-17.7%,+32.2%]; adapt cost measured 0.11 ms/window = 0.14%; B0 verify 71.52 < F1 76.97.
- G5 OPEN, not closed: the captured READY/INFO lines are the serve handshake, not routing
  evidence; ROUTE_STATS is unreachable on --serve.
- B4 added: B0 fails the sha clause against itself (0ea5d1a6 vs 317b5816) -> cross-boot sha
  equality is unsatisfiable by ANY arm; "F1 does not pass" is not evidence about F1; the
  cold reply is a per-boot draw (the oracle's own F1=0ea5d1a6 prediction recorded refuted).
- Finding 1 premise kept and marked MEASURED (B0 10.6/8.8 swaps per window + adapt wait
  0.11/0.12 ms; F1/F2 0.0/0.00): the SWAP EVENTS are the within-boot carrier; wording now
  "state drift between the two sends". Finding 2 kept; "boot-level branch" demoted untested.
- The double-cold measurement keeps the oracle's four fixes D1-D4: the bypass named
  (--prompt-cache 0 / --conversation-cache-slots 0, generate.cpp:4199/4646), counters AND
  sha (DIV showed first diff at round 3), a static-placement boot (F1/F2, never B0), helper
  log capture (hlog empty 1310/1310 in all six records); cost one boot (~5 min).
- STRUCTURAL POINT for the operator: the +2.0% gate bar is below this box's noise floor -
  the gate is undecidable at n=2; needs >=4-6 legs/arm or per-window timing (180-300
  windows/leg). M1-M6 kept.

Parent verification before push: the frozen section-2/3 numbers byte-checked (8/8 rows, all
12 shas, means 31.15/33.40/36.15, +7.22%/+16.05%); the three remaining withdrawal-grep hits
are the withdrawal statements themselves (lines 110/121/175). Fork tip 661e2dead6.

NEXT: the operator decision package - double-cold scope, gate redesign, G5 open, no
promotion by the agent.


## OPERATOR DECISIONS 2026-12-04

1. THE DOUBLE-COLD MEASUREMENT: GO - run now (one boot, ~5 min window, oracle D1-D4 scope:
   the named cache bypass, counters AND sha, static-placement boot F1/F2 never B0, helper
   log captured).
2. THE GATE REDESIGN: n=4 legs/arm (the operator's explicit choice) - 12 boots total,
   request-level tps as before, decidable against the noise floor. This window runs AFTER
   the double-cold; the agent promotes nothing, as standing.


## THE DOUBLE-COLD MEASUREMENT RAN - THE SOURCE ACTS PER PREFILL (a7d40e0d7e)

One boot, 8 cold sends (the runner's full DIV sequence under --prompt-cache 0), pin 28c31860,
static-placement F2 arm (A1 + adapt-every 0 + prompt-cache 0, config sha 8310ebb0), 00:28-01:10,
prod stopped -> restored + verified (health 200, engine 6e2b48f4, real completion ok). Confound:
server restarts interrupted only the parent's monitoring loops - the nohup'd runner was untouched
(verified alive after both).

D1 CONFIRMED: every send's prompt line is reused=0 read=119919 - all 8 are true cold prefills.
D2 both halves measured (prefill counters AND completion sha). D3 static-placement boot. D4 helper
log captured (fill 3599 slots, 6.70 GiB; identity block in the run log).

VERDICT per the oracle's outcome table: cold prefills INSIDE ONE BOOT DISAGREE ->
the source ACTS PER PREFILL (a race in the prefill path; a runtime fix could in principle remove
it), NOT fixed at load (load/fill/helper/page-cache would make ALL sends identical).

The disagreement is INTERMITTENT with structure:
- shas: bf97972348ad748f x5 (sends 1,2,3,6,7), c814f46b (send 4), d0d31761 (send 5),
  b6d9c861 (send 8) - 4 distinct in 8 cold sends.
- prefill counters (request-0 pass-0, 16 keys each): s1-vs-s2, s1-vs-s3, s6-vs-s7 IDENTICAL
  (0 differing keys); s1-vs-s4 14 keys, first at chunk 2 gpu 0 (groups_gu/dn 8408->8411,
  ngx_gu/dn); s5-vs-s8/s6-vs-s8/s7-vs-s8 13-14 keys; s5-vs-s7 11 keys.
- the diverging sends also differ in completion length (496 tokens on the identical five vs
  513+146-wrap on send 4, 482 on send 5, 527 on send 8); send 4 is the anomalous one (wall 526s,
  a thinking wrap-up re-read).
- the counter signature is the per-(chunk,gpu) groups_gu/groups_dn/ngx_gu/ngx_dn split counts -
  the prefill's expert group split itself wobbles.

CONSEQUENCE (ERRATUM 2026-12-04, per the oracle-approved DC report's final wording - the
original entry overclaimed): the double-cold measurement PROVES the source acts per prefill
WITHIN one boot (8 cold sends, 4 distinct shas, the group-split counter signature). The
cross-boot drift is CONSISTENT with the same per-prefill race - each leg's cold send is one
draw, so cross-boot inequality needs no boot-level branch - but "the SAME axis, necessarily"
is NOT established: the dump alignment is unresolved (DC limit 3), so margin-driven vs
margin-independent is not determined, and a boot-level component alongside the race is not
excluded. The "cross-boot attractor set" reading of the 12-03 gate window stands as an
observation; the stronger SAME-axis necessity claim of the original entry is withdrawn.

NEXT: the report (writer lane) + oracle review; then the n=4 gate window (the operator's choice)
- which the race verdict re-frames: the gate's sha clause is UNRELIABLE cross-boot under the race
(each cold send is one draw; equality is possible - sum(p^2) ~44% per pair - not guaranteed,
so the clause cannot be counted on at any n; the original "unsatisfiable BY THE RACE" was
an overclaim, withdrawn per the DC review's R1), so the n=4 window's within-arm repeat
shas are themselves the race-frequency measurement.


## THE n=4 GATE PREP (9cb2239dba)

The operator's gate-redesign choice (n=4 legs/arm) prepped, parent-direct (a one-line LEGS
extension in gate_legs.sh; the fixer lane idle, the change mechanical, context held):
LEGS=(L1 L2 L3 L4) -> 12 boots total (B0/F1/F2 x L1-L4, fresh keys; the spent L1/L2 caches
were cleared 2026-12-03). Dry-run verified with prod live: pin 28c31860 + template 1367e0c0 +
all three arm guards pass (B0 identical to the f470e80e basis; F1 +adapt-every 100000, F2
+adapt-every 0, both strings-proven), the trial-serve + stdout-fix dry lines print, and the
port guard still REFUSES while prod answers :8009 (the designed safety).
The reframing stands per the double-cold verdict: the within-arm repeat shas double as the
per-prefill race-frequency measurement. THE WINDOW ITSELF fires only after the double-cold
report is oracle-approved (in flight): the review's (b) adjudication (SAME-axis vs an
additional boot-level component) decides whether the 12 boots need a cross-boot addition.


## THE n=4 GATE WINDOW RAN - THE OPERATOR'S REDESIGN MEASURED (2026-12-04)

Twelve boots, twelve legs (B0/F1/F2 x L1-L4, fresh keys), all rc=0, 01:54-03:14 2026-12-04,
pin 28c31860, template 1367e0c0, greedy temp 0, tg120k ctx 663838, :8009. Prod stopped ~01:52
-> restored + verified 05:43 (health 200, engine 6e2b48f4, real completion ok). Confounds:
quiet box, sequential boots; swap residue notably LOWER than the 12-03 gate window
(4062-4300 MiB vs 7112-7285 - a boot-state difference between the two windows; ERRATUM 2026-12-04: the earlier 7100-7169 was wrong, the ledger's 12-03 values are 7169/7125/7119/7115/7112/7285); a prod-down gap
03:14-05:43 (the runner exited at 03:14; the parent's session gap delayed the restore - named);
the runner's own say line still reads "six boots, six legs" (a stale cosmetic string in
gate_legs.sh; the actual run was 12/12 and the ledger proves it).

THE GATE VERDICT (the runner's own summary, at n=4):
- F1 (adapt-every 100000): speed clause +9.19% vs B0 (bar +2.0%) PASS, sha clause FAIL
  -> F1 DOES NOT PASS the gate.
- F2 (adapt-every 0): +11.09%, the cost bound, cannot pass by construction.
- The speed clause at n=4 is still NOT decisive evidence: the oracle's power note
  (9-47 legs/arm at this box's 6.8-13.7% spread) stands; the +9.19% is a 4-leg point estimate.

PER-LEG gen_tps (the 12-04 ledger rows; rss 36493-36618 MiB, min_avail 10802-12900,
swap 4062-4300):
B0-L1 32.9  B0-L2 32.4  B0-L3 33.1  B0-L4 33.2   (mean 32.9)
F1-L1 34.7  F1-L2 36.4  F1-L3 36.1  F1-L4 36.5   (mean 35.925)
F2-L1 37.6  F2-L2 36.1  F2-L3 36.4  F2-L4 36.1   (mean 36.55)

WITHIN-ARM REPEAT SHAS (the ledger's sha column, req1; the per-request detail goes to the
report lane): B0 dfbc3bf4 x3 + ff7406f7 (B0-L2); F1 a949bae8 / 4d057a8e / 2c7ecaac / c5781955
(four distinct in four legs); F2 3d7007e1 / 2c7ecaac x2 / 688b0981. Read against the
double-cold verdict (the source acts per prefill): the within-arm repeats sample the
per-prefill race; the cross-arm sha clause is UNRELIABLE cross-boot at any n (ERRATUM 2026-12-04:
this line's original "unsatisfiable-by-this-mechanism at any n, exactly as the DC report's limits
state" was wrong on both halves - the DC report's limits do not say "unsatisfiable", and cross-boot
equality IS achievable: B0-L1's n=2 and n=4 shas are identical (0ea5d1a6/dfbc3bf4), the adaptive arm
holding equality across two boots, and the clause as coded passes ~0.32 by chance per pair under the
DC frequencies. Same correction as the report's D1, oracle review 3ddf022864).

THE ARTIFACT PROVENANCE EVENT: the n=4 run REUSED the L1/L2 artifact paths of the frozen n=2
window (gate_legs.sh keys legs by ARM-Lk only), overwriting the six working-tree copies; the
n=2 originals are committed (7fcf722a4a) and recoverable; the n=4 evidence is archived
(divergence-withinboot-20261203-n4-20261204: 237 files, MANIFEST fa139d2e, 12 repointed
records, 12+6 helper logs; the live window re-verified unchanged after the copy). The six
uncommitted n=2 boot sidecars (boot-*.json/.env/.console, sampler-*.console for the reused
keys) are permanently lost - they were never committed. The n=2 -> n=1 restore (git restore
from 7fcf722a4a, the 57-path allow-list) is GATED on the oracle review of the fixer's
archive script (in flight).


## THE COMPLETION PHASE RECORD (through 480c5f2118)

- The n=4 archive COMMITTED to git (8b3de30a8a, 240 files) - the evidence is durable regardless
  of the restore outcome. The restore (--restore-originals, the 57-path allow-list from
  7fcf722a4a) is GATED on the oracle review of the fixer's archive script (in flight, confirmed
  running via task_status after its wake was late; the session died once before on a stream
  error, so the health check was warranted).
- The n=4 REPORT landed (writer lane 3a9334ba26, gate-n4-result-2026-12-04.md, 238 lines,
  parent-verified against the pinned per-request sha reference: all per-arm req0 sets match;
  the verdict block, the power note, the two-axes race reading, the provenance note all
  record-backed from the immutable archive). Its oracle review is queued behind the
  archive-script review in the same oracle session.
- The writer caught a PARENT error: my journal's 12-03 swap range 7100-7169 was wrong (the
  ledger's values are 7169/7125/7119/7115/7112/7285 -> 7112-7285). Erratum committed
  (9d839680d1); the report cites the ledger values.
- The stale "six boots" strings in gate_legs.sh FIXED (480c5f2118): all count references now
  twelve/L1-L4; the design note keeps its authority (one boot per leg, the castagna regime)
  with the count history named; bash -n clean. The n=4 window's say-lines were the journal's
  named cosmetic defect.
- Prod supervised clean throughout (6e2b48f4, health 200, the 3-process set; 05:51).


## THE n=2 RESTORE APPLIED (parent, 2026-12-04 ~06:1x)

The archive-script ORACLE REVIEW landed: APPROVE-WITH-CHANGES (ff87579883, pushed) - allow-list
exact (57 paths, digest 8f05e2ea..., all inside the window prefix), copy/repoint sound (237/237
digests re-verified; 159 archived window files byte-identical to live; only elog/hlog differ in
the repointed records), verify_archive sufficient. TODAY'S RESTORE SAFE AS VERIFIED - the three
named defects are latent/unreachable today (detached writers invisible to the needles;
verified_window proves where not which; n2_commit never cross-checked). The three changes are
required BEFORE REUSE as a gate, not for this restore; they go through the same fixer session.

THE RESTORE (dry run -> apply, the verified script eb1e4fe206, --archive-dir anchored):
restoring 57 paths from commit 7fcf722a4a -> git restore --source 7fcf722a4a --worktree --
liveness guard passed (no runner active). Verified after: all 57 allow-list paths match
7fcf722a4a (the script's own check); the ledger is the n=2 form (7 lines, zero 2026-12-04 rows;
the summary header back to the n=2 wording); the archive re-verifies 7 ok / 2 refuse / 0
mismatch (the refuses are the live-vs-archive window checks after the restore - expected);
unrelated live telemetry untouched (K3.jsonl, fault-maps-passive, ramplus2 log - pre-existing
churn). Post-7fcf722a4a additions (the DC window artifacts, the journal, the reports) stay
live - they are outside the allow-list by design. THE n=4 EVIDENCE IS IN THE ARCHIVE
(8b3de30a8a, MANIFEST fa139d2e) - analysis reads records-repointed/, never the live tree.

REVIEW NOTE (e), recorded here because the archive is manifest-pinned: the /home dump (5.0 GB)
is omitted from the archive AND unmentioned in its README - a completeness gap the review
named. The dump exists outside the repo; it was not destroyed. The six uncommitted n=2 boot
sidecars remain permanently lost (never committed - stated correctly in the README).


## THE GUARD-HARDENING LANDED (a998095883, pushed; the confirm round in flight)

The oracle's three required-before-reuse changes + the README fix applied by the SAME fixer
session, parent-verified and pushed (fork tip a998095883):
(1) live_runners names the three real writers (sep_clk_sampler.py, sep-trial-launcher.sh,
ab9_driver.py) + a /proc fd scan with write intent - the fd target resolves inside the window
BEFORE any fdinfo read (cheap: no blind fdinfo reads); read-only fds never block; stops at
first match. Catches the setsid-detached engine the argv scan cannot see.
(2) the allow-list is bound under the archive's own VERIFIED.json window - a second valid
archive of an idle window refuses at exit 2 before any git restore.
(3) VERIFIED.json n2_commit cross-checked against --n2-commit (exit 2 on disagreement; an
explicit "not possible" line when the archive records none).
(4) the archive-time README template states the ~5 GB /home dump is NOT archived and the six
n=2 sidecars are permanently lost; the PINNED COMMITTED ARCHIVE untouched by the commit
(verified: zero archive paths in its diff).
Parent verification: scope exactly the two files (+324/-9); MY OWN run of the test suite
ALL PASS (116 checks); py_compile clean; the fork tip matches local HEAD.
A confirm round is in flight in the same oracle session that prescribed the changes; its
wake closes (or routes back through the fixer) the archive-script lineage.

RESTORE-NUANCE recorded: the n=2 restore committed NOTHING - correctly: the 57 n=2
originals were already the committed content at HEAD (the n=4 L1/L2 overwrite lived only in
the working tree), so the git restore returned the tree TO HEAD; the e56dbf5d4a journal
commit is the restore's only commit. Prod supervised throughout (6e2b48f4, health 200,
06:17).


## THE ARCHIVE-SCRIPT LINEAGE CLOSED (the confirm round SATISFIED)

The same oracle session that prescribed the changes confirmed a998095883: all four correctly
implemented, read-only CPU verification + direct code probes. Highlights: the fd scan measures
~327 ms per full /proc pass on this box and runs only when the argv pass found nothing; the
inherited-append-fd probe (the engine's exact shape, start_new_session) is CAUGHT via the
[fd -> ... (flags ...)] line; the allow-list binding runs before the dry-run print and the git
restore, and --window can only add constraint, never move the target; sibling-prefix escapes
(-other, -030) refuse; the n2_commit cross-check exits 2 before the allow-list is even computed.
Residual escape surfaces (named, none present here): unreadable /proc/<pid>/fd (pidns/hidepid),
O_PATH/read-only fds (cannot write), and " (deleted)" targets (benign - the restore recreates
the path).
One docs-only note applied by the parent (0d0f507402, pushed): the committed archive's README
predated the new template and lacked the /home-dump and sidecars sentences; README.md is OUTSIDE
MANIFEST.sha256 (parent-verified before the edit), and the archive re-verifies 0 mismatch after.
The lineage: script f6a399b7d1 -> guard eb1e4fe206 -> review ff87579883 (APPROVE-WITH-CHANGES,
the restore safe today) -> the restore applied + verified -> hardening a998095883 -> confirm
SATISFIED. CLOSED.


## THE n=4 REPORT REVIEW LANDED - APPROVE-WITH-CHANGES, THE REPAIR ROUND IN FLIGHT (3ddf022864, pushed)

The same oracle lineage reviewed the report: (a) and (b) PASS CLEAN - all 12 per-leg rows, all
12 VRAM blocks, the arm means 32.9000/35.9250/36.5500, the deltas +9.19%/+11.09% re-verified
exact; the manifest 237 OK, fa139d2e matches VERIFIED.json; the measurement and the gate
outcome STAND - no re-run needed. Nine defects, all text:
- D1 (SUBSTANTIVE, s5b): the "cannot be satisfied / no arm can hold sha equality" claim is
  REFUTED BY THE ARCHIVE ITSELF - B0-L1's n=2 and n=4 shas are identical (0ea5d1a6 both
  windows, the ADAPTIVE arm), so cross-boot equality IS achievable and the clause would pass
  ~0.32 by chance per pair. The correct statement: the clause is UNRELIABLE (race-dependent),
  not unsatisfiable - the same correction the DC review's R1 imposed; the withdrawn claim
  must not come back.
- D2: B0-L1 mislisted as differing from its n=2 counterpart - it is IDENTICAL.
- D3: the lost sidecars are 24 FILES (six boots x four sidecar types), not six.
- D4: loadavg 1.77, not 1.75. D5: L5 names the wrong block. D6: the missing req1 dfbc3bf4
  3/4 recurrence + B0's 2-value reference set (the observed equality D1 rests on). D7: the
  wrong citation block. D8: a stale journal quote. D9: the stale restore status (the restore
  WAS applied, journal e56dbf5d4a; the live tree is the n=2 originals).
The repair round is in flight in the SAME writer session (D1-D9, the footer flipped to
"revised per 3ddf022864; pending re-review"); on its wake: parent verify each fixed line ->
push -> the approval round in the same oracle session. The decision package stays DRAFT until
that approval (its facts do not change; only the report's citation status does).


## THE n=4 REPORT REPAIR COMPLETE - THE APPROVAL ROUND IN FLIGHT (6ae81fc359, pushed)

The same writer session fixed all nine defects in one commit; parent-verified before pushing:
- D1: the s5b unsatisfiability claim WITHDRAWN, replaced with the review's arithmetic (no arm
  satisfied the clause AT n=4; sum(p^2)=0.4375; B0-L1 identical across windows 0ea5d1a6; the
  clause ~0.32 by chance per pair; FAIL is weak evidence about F1). The word "unsatisfiable"
  appears nowhere in the report (grep-verified).
- D2: B0-L1 to the identical list (with F2-L2); the differing legs now B0-L2, F1-L1, F1-L2, F2-L1.
- D3: 24 lost sidecar files (four per reused key, six keys) in both places.
- D4: loadavg 1.43 1.77 3.02 cited to the run log. D5: the req1-column clarification + the
  gate_summarize.py:128 req0-coding note. D6: the req1 dfbc3bf4 3/4 recurrence + B0's two-value
  req0 reference set. D7: re-cited the across-leg block. D8: the 9d839680d1 erratum citation.
- D9: the restore APPLIED AND VERIFIED at all spots (the live tree = the n=2 originals; the
  n=4 evidence in the archive; the README note 0d0f507402) + the revised-status footer.
- The 12 per-leg table rows and the verdict block BYTE-INTACT (diff-verified: zero table or
  verdict lines moved). The writer also landed the two unnumbered review items: L4's tps/walls
  wording, and a JOURNAL ERRATUM correcting this journal's own "unsatisfiable-by-this-mechanism
  at any n" line - parent-inspected: a proper correction, both halves named wrong, the
  0ea5d1a6/dfbc3bf4 cross-window equality cited; the pattern of the earlier errata.
The approval round is in flight in the same oracle session (D1-D9 re-verified against its own
review + the archive + the two unnumbered items + no new errors in the rewritten s5b). Its
APPROVED wake closes the report lineage; the decision package finalizes then (the facts are
settled - only the report's citation status changes).


## THE n=4 REPORT LINEAGE CLOSED - THE WINDOW'S RESULT STANDS (85b731c822, pushed)

The round-2 re-review: APPROVED. All nine defects confirmed fixed at the oracle's named
requirement (D1's arithmetic present: 0.4375, ~44%, B0-L1 0ea5d1a6 across windows,
(6/8)^4=0.3164->0.32; D2 re-checked against 7fcf722a4a; D3-D9 all at requirement); both
unnumbered items landed; the rewritten s5b re-checked against the records; the 12 per-leg
rows and the verdict block untouched; the manifest 237 OK with README outside it; all cited
commits exist. NO NEW ERROR. Three cosmetic notes only (the journal's "~0.32 per pair"
wording - the per-pair figure is 0.4375, 0.32 is the four-leg clause probability; the report's
:195 "every draw staying equal" looseness; a docstring line citation) - none blocks the report
standing; recorded here in lieu of a further edit round (the oracle marked them optional).
THE WINDOW'S FULL EVIDENCE CHAIN NOW: the divergence study (approved) -> the double-cold
measurement (b9cbfdf18a APPROVE, limits 1-10) -> the n=4 window (12/12 rc=0; F1 speed +9.19%
but sha FAIL -> does not pass; F2 +11.09% the cost bound) -> the archive (8b3de30a8a, verified)
-> the n=2 restore (e56dbf5d4a) -> the report (3a9334ba26 -> the repair 6ae81fc359) -> the
review 3ddf022864 -> the re-review 85b731c822 APPROVED. The decision package is FINAL
(operator-decision-gate-n4-2026-12-04.md) and goes to the operator now: the promotion/fix-path
decision (A pursue the deterministic prefill group-split / B accept-and-document / C both) -
the agent promotes nothing; prod verified 6e2b48f4 throughout (last check 06:32).


## THE OPERATOR DECISION: PURSUE THE FIX NOW (2026-12-04, ~06:4x)

The operator answered the decision package (operator-decision-gate-n4-2026-12-04.md, FINAL
through 650b8cce38): **A - pursue the fix now** - the deterministic prefill group-split, with
the documentation to follow the fix. The plan this authorizes:
1. EVIDENCE-RECON (read-only): locate the group-split counter emission + the code path that
   computes the expert group split at prefill; enumerate and rank every input that can vary
   between IDENTICAL cold prefills in one boot, against the DC evidence (per-(chunk,gpu)
   granularity; the 8408->8411-class small deltas; the first divergence at chunk 2 gpu 0;
   identical inputs, same process, full prefills apart; F2 with adaptation off).
2. THE CODE-PATH INVESTIGATION -> the candidate fix design (deterministic ordering / race
   removal), oracle-reviewed before any build.
3. THE BUILD (gfx906 per MACHINE FACTS: ROCm 6.1.0 userspace, never /opt/rocm 7.x) in the
   fixer worktree on helper-ipc-diet; the parent pushes.
4. THE VALIDATION WINDOW (parent-run, the operator informed of the prod-down span): temp-0
   sha equality as the pass signal, the same regime (greedy temp 0, template 1367e0c0, :8009,
   memory fields beside speed).
The agent still promotes nothing; the operator decides every promotion and prod-down window.


## LANE DISCIPLINE CORRECTED (2026-12-04, ~13:2x, the operator's directive)

The operator ordered "cancel one lane and occupy prod!!!" -> the evidence-recon explorer was
cancelled, and I misread the second half as "keep :8009 warm with anything useful": a
fixed-prompt temp-0 sha-watch occupier (one small completion every ~45s). The operator
rejected it: "why are you filling prod with non-main-workhorse related activity?" - the watch
was CANCELLED after 1 send (a single-row tsv left as harmless residue).
THE DIRECTIVE, RECORDED: prod is THE MAIN WORKHORSE - occupancy means MAIN-WORK lanes only
(the fix-path investigation and its successors), never filler probes or synthetic load.
The main-work recon (the group-split race: the ROUTE_STATS/groups_gu/groups_dn/ngx_gu/ngx_dn
emission site, the ranked same-process variation sources, the top-3 discriminating
experiments) was RESUMED in the retained session and is the one active lane. The
candidate-fix design and the build+validation window stay parked behind it; the agent still
promotes nothing.


## BUILD-LANE READINESS VERIFIED (2026-12-04 13:21, parent, read-only)

The fixer worktree /mnt/srcds/Strata-wt-helper-ipc is on helper-ipc-diet (tip 05c7817339) - the
lane the engine fix commits will go on (the parent pushes, per the lane rules). The pinned build
dirs exist in the main checkout (build-906, build-mixed-gpu); the ROCm 6.1.0 userspace
(/opt/rocm-6.1.0/lib) and the xnack tree (/home/srcds/rocm-gfx906-xnack/lib) are both present -
the only valid link targets per MACHINE FACTS (/opt/rocm 7.x stays a syntax-check host only).
Disk: 11G free on /mnt/srcds - workable for the incremental build, tight for a from-scratch one;
noted as a constraint if the candidate fix touches many TUs.

