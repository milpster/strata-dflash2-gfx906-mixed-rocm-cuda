# Oracle review - the within-boot repeat window harness (2026-12-03)

Review of commit d1cb01de9e (run_withinboot_repeat.sh 280 lines, analyze_withinboot.py 291 lines,
test_analyze_withinboot.py 214 lines, JOURNAL-2026-12-03-withinboot-window-setup.md) against the
spec in oracle-review-arms-divergence-map-2026-12-03.md sections 3, 4, 8, 9. Read-only: no GPU
work, no build, no process touched, nothing on :8009. Everything below is from files on disk plus
a CPU-only re-run of the analyzer and its self-test.

VERDICT: **APPROVE-WITH-CHANGES**. The mechanics are sound and I could not break them; the window
is worth a GPU slot. But as built it would return a result it cannot interpret: the decisive
artifact is written by the engine and reported ABSENT by the analyzer, the spec trace is only
sized and never parsed, and the primary detector has one sample and no comparator inside the
window. Four small changes (two of them ~30 lines of analyzer) make it interpretable.

Ruling on the design question: **run (a), amended - one boot, the warm-vs-warm sha comparison,
the one cold send as a bonus - and do not build (b) at all (it cannot work as stated). Keep (c)
as the second window, conditional on the warm sends coming back identical.** Detail in section 3.

## 1. What is verified (the mechanics hold)

| # | check | evidence |
|---|---|---|
| 1 | quiet check refuses unless :8009 answers 000 | run:99-104; the launcher has a second, independent guard (sep-trial-launcher.sh:82 refuses an occupied :8009) |
| 2 | pin sha is the 14 legs' binary | run:46,106-114; I recomputed 28c318602f3461...db4 - MATCHES |
| 3 | pair rule (pin must ship the helper) | run:112-114 and diag_boot's own PAIR RULE; helper present, 2204741d2312...68d1, executable |
| 4 | port is not retargetable | run:86 + diag_boot's STRATA_PORT guard |
| 5 | diag_boot argv rule | called with exactly 4 positionals (run:193), no K=V tokens - no exposure |
| 6 | jq rewrite matches the proven step-1 pattern | run:164-176 is ab_window_runner.sh:182-184 (`.log`, the `--conversation-cache-dir` arg, `.exe`) plus two env keys; the proof at run:177-186 asserts PREFILL_TIMING=1, both trace keys, .exe, .log, the cache arg |
| 7 | boot and stop are separate invocations | run:193, run:268 - the serving-lane rule is honored |
| 8 | identity after boot | run:210-228: EPID/HLOG from the supervisor state, sha from /proc/<pid>/exe, abort through diag_stop on any mismatch |
| 9 | driver facts cited are exact | ab9_driver.py:352 `runs = 2 if a.kind == "tg"`, :364 the loop, :153-154 `size()` (so elog_start/end are RAW byte offsets), --texts-dir writes one text + one .meta.json per request (:131-149) |
| 10 | analyzer slices raw bytes then strips nulls | analyze:57-68 - correct; stripping first would shift every later offset |
| 11 | analyzer self-test | I ran it: 22/22 pass, exit 0 |
| 12 | analyzer on real data | re-ran over records/TESTPREFAULT: 6 sends, 6 distinct replies, warm-to-warm DIVERGENT - the fixer's sha numbers reproduce exactly |
| 13 | the window is greedy | the request template carries temperature 0 (jq .temperature = 0); the config's own .sampling.temperature = 1.0 is not what the request carries |
| 14 | the two trace env keys reach the engine | config .env -> serve/server.py:4527 child_env() -> the engine child. The launcher unsets STRATA_DUMP_* from ITS shell (sep-trial-launcher.sh:100), which does not touch the config env. Both names are in the pinned binary |
| 15 | A1 is a defensible venue | A1.json = A0.json + STRATA_NATIVE_MOE_LPR=1 (diffed); in the last window A1-r1 was clean and A1-r2 dirty |

Section 9 of my earlier review, point by point: 1 (request as unit) implemented; 2 (counters
primary) implemented but defined on 1 of 4 sends; 3 (SPEC_TRACE + FIRST_LOGITS) wired but not
read; 4 (like with like) half - warm-vs-warm yes, cold-vs-cold no; 5 (drop n=6 boots) honored;
6 (TOPK bisect) and 7 (parity gy=8) correctly left out of this window.

## 2. The finding I have to correct first: TESTPREFAULT does not support the counter rule

The fixer's headline - "a warm request prints NO per-chunk prefill counters" - is TRUE for the
pinned binary, and I verified it independently: records/A1-r2 req1 (elog window 32065..35163) holds
0 "chunk N gpu=G MMQ groups" lines and 2 prompt lines (119919 = 119914 reused + 5 read, then the
wrap-up 120449 = 120430 reused + 19 read).

But the journal's corroboration from TESTPREFAULT is not evidence for it. TEST-PREFAULT ran on
pin 4b8251e9 (record engine_sha256 4b8251e9e0633...), and that build prints NO MMQ counter line at
all: 0 occurrences in the whole 93 KB log, while it prints 102 "strata prefill timing" chunk lines.
So its COLD sends have empty counter maps too - I reproduced the analyzer's output over it: 0 of 6
sends with counters, including both cold ones (reused 0, read 119919).

Consequence: the design premise is a property of 28c31860, not a law about warm requests, and the
only valid evidence for it is the 28c31860 window. Nothing in the design breaks - but the journal
must stop citing TESTPREFAULT for the counter rule (cite it only for the 4-sends/3-warm-replies
sha fact, which is exact). This is also a methodology item: a counter line absent from a log is
evidence about the BUILD until the build is pinned.

## 3. Ruling on the design question

**Run (a) as the first window. Reject (b) as stated. Hold (c) as the second window.**

### 3.1 (b) cannot be built as described

A warm send resumes because the prompt's token ids prefix-match the live session:
`if (o.prompt_cache > 0 && want_cvec == cvec_cached) { if (live_ok && starts_with(live, live_imgs)) resume = live.size(); }` (generate.cpp:19831-19834). The parked-conversation and disk tiers are
more of the same content match. Deleting the cache directory's `.sess` files cannot force a cold
read while the engine holds the session in RAM, and diag_boot already clears them at boot anyway.
The only two ways to a cold send are (i) an engine restart or (ii) `--prompt-cache 0`, which
zeroes the ConversationCache (generate.cpp:13662) and with it the checkpoint mechanism - and
checkpoints are saved DURING the cold prefill ("6 checkpoints" in every leg's prompt line). So the
cheap cold-everywhere variant would also delete part of the environment the divergence was
measured in. That is a real confound, not a detail.

### 3.2 A warm send is not a decode-only test, so (a) is informative

I traced the read path. `windows_ok` returns true only for reads of at most --short-read tokens
(default 64, generate.cpp:1131,20784-20786); the 119919-token cold read therefore goes through
read_part -> Prefill::run (the chunked path that prints the counters), and the warm send's 5-token
tail goes through read_windows -> `ver.run(T, win, ...)` (generate.cpp:20907-20960), the same
Verifier that decode uses - attention, MoE and ROUTING included. So:

| send | chunked prefill (counters) | router exposure | decode |
|---|---|---|---|
| cold (send 1) | yes, 8-9 chunks x 2 gpus | ~119919 tokens | yes |
| warm (sends 2-4) | no | 5 tokens (window read) | yes, ~512 |

A warm-vs-warm divergence is therefore a PER-LAUNCH nondeterminism observed at a ~5-token
exposure. That is a stronger and more actionable claim than "the chunked prefill is
nondeterministic": it points at a kernel that runs on any prompt, which is exactly the
STRATA_GFX906_TOPK_FIT17/TOPK_REG sub-candidate my section 8 named, not at chunk scheduling.

And the prior measurement says that exposure is enough. bench/fault-va/out/greedy-divergence-20261129/
(pin PROD-4172487, one boot, 8 repeats per prompt, temp 0): "2+2=" gave 2 distinct replies in 8
(1/8), `def add(a, b): return` gave 2 in 8 (2/8), "echo" and "prose" gave 1 in 8. Those prompts are
4-10 tokens: no chunked prefill, no 120k context, and the divergence is still there. The defect
does not need the prefill.

### 3.3 What the cold send is worth

It is not a wasted sample if it is compared against the same arm on the same pin already on disk:
A1-r1 (clean, 16 counters / 8 chunks) and A1-r2 (dirty, 16/8) in the castagna window. That is a
cold-vs-cold comparison whose second boot is already recorded - provided the analyzer can take a
baseline (change C3). It cannot today, so as built the cold send's 16 counters sit uncompared.

### 3.4 What I would change to catch the first flip

All three artifacts answer different questions and none replaces another; the fix is to make all
three readable, not to pick one:

| rank | artifact | question it answers | as built |
|---|---|---|---|
| 1 | DUMP_FIRST_LOGITS `<path>.<n>` | are the first window's logits already different, and is the argmax token different? | engine writes it (generate.cpp:23452-23466); analyzer reports it ABSENT |
| 2 | SPEC_TRACE per-round ids | from window 2 on, which round first commits a different token? | engine writes it with a per-request marker (generate.cpp:23129); analyzer only sizes the file |
| 3 | cold counters | which (chunk, gpu) first routes a different number of (layer,expert) pairs? | printed, parsed, but 1 sample per boot and no comparator |

Note the two trace artifacts are complementary by construction: rounds are traced only from the
second window (`timed_round = !first_window`, generate.cpp:23240), so the FIRST generated token
appears in the logits file and not in the trace. If the flip is the very first token, only
FIRST_LOGITS sees it.

### 3.5 When (c) becomes right

If the warm sends come back identical on 28c31860, the warm path is clean on this pin and the only
remaining axis is the chunked prefill; then 2 boots x 1 cold send (cache on, tuple faithful) is
~22 min for one comparable pair, and 3 boots ~33 min for three. That is the window that tests
candidate 1 with no confound. Do not spend it now.

## 4. Changes (each with its cost)

### C1 - analyzer: read the first-logits files (MUST)
analyze_withinboot.py:271-277 checks `os.path.isfile(path)`. The engine writes `<path>.<n>`
(generate.cpp:23457-23459, n incrementing per request), never `<path>`, so a successful dump is
reported ABSENT. Fix: glob `path.*`, list each with its size, and compare them pairwise (max
|delta|, argmax agreement, and the top-5 overlap). Map .N to a send by order: a send with a
thinking wrap-up produces two first-windows, and the elog's two prompt lines (119919 then 120449)
say which is which. Cost: ~30 lines. Value: the decisive artifact of the window.

### C2 - analyzer: parse the spec trace (MUST)
The file has a per-request marker `# request prompt <n> df2 <0|1> spec <S>` (generate.cpp:23129)
and one line per timed round ending in the committed token ids (generate.cpp:23830-23840). Split
by marker, drop the wrap-up markers by their prompt count, and report per send: rounds, first
round whose committed ids differ from send 1, and the ids at that round. Cost: ~40 lines. Without
it the file the runner paid to enable is only a byte count.

### C3 - analyzer: a baseline comparison for the cold send (SHOULD)
Add repeatable `--baseline-run DIR --baseline-elog PATH`. Run the cold send against
records/A1-r1 (clean) and records/A1-r2 (dirty) - same arm, same pin, same prompt, same config.
That converts the single cold sample into the cold-vs-cold comparison section 9.4 asked for, at
zero GPU cost. Cost: ~30 lines.

### C4 - runner: clear the trace artifacts before boot (MUST)
SPEC_TRACE is opened with `fopen(tf, "a")` (generate.cpp:22295): a re-run of the same KEY appends
a second boot's rounds to the first boot's file, and nothing says so. The logits files are
overwritten from n=0 each process, so they are consistent, but the trace is not. Fix: `rm -f "$SPEC_TRACE" "$FIRST_LOGITS".*` next to the mkdir (run:156), or refuse if they exist. Cost: 3
lines.

### C5 - runner: 8 sends, not 4 (SHOULD)
The measured per-request flip rate at temp 0 is 1/8-2/8 (section 3.2). Three warm sends detect a
1/4 rate with ~58% probability; seven detect it with ~87%. Warm sends cost 14-27 s (measured
A1-r2 26.6 s, A6-r2 13.7 s); the boot (5-6 min) and the one cold send (252-400 s) dominate. Four
driver calls instead of two: +~2 min on a ~12 min window. Keep send 1 cold. Cost: the DIV1..DIV4
loop in the dry run and the send loop; ~10 lines.

### C6 - analyzer: per-send park/restore counts (SHOULD)
Sends 2-4 are not three identical conditions: send 2 restores from the RAM tier, a later one may
restore after a disk park (--conversation-cache-disk-idle-save is on). Count, per elog window,
`conversation cache: parked|restored|borrowed|skip parking|disk park` and print it on the request
row. All those strings are in the pinned binary (checked). Without it a warm sha difference cannot
be attributed to a path. Cost: ~15 lines.

### C7 - analyzer: compare pass 0, report the rest (MUST before any cold-vs-cold window)
analyze:226 unions ALL passes: `keys = set(ca) | set(cb)`. A chunk present in one send and not the
other becomes `absent -> present` (analyze:119-124), i.e. a divergence report for a difference in
measurement extent. It does not fire in this window (I checked: every cold send in the castagna
window has exactly one pass; the wrap-up's 19-token read goes through the window path and prints
no counters), but it WILL fire in the cold-vs-cold window, where a wrap-up re-reads the whole
prompt and adds 16-18 keys. Fix: compare pass 0; report pass >= 1 only when both sides have it,
on its own line. Cost: ~8 lines + 1 self-test case.

### C8 - minor
- Pin the template digest: the driver already accepts --request-template-sha256; the template is
  what makes the window greedy and it is only printed today. 1 line.
- Env-leak warning: child_env copies os.environ and then applies the config env, so any STRATA_*
  var the config does not name reaches the engine from the runner's shell. The launcher unsets only
  STRATA_DF_*/DFLASH_*/DUMP_*/WINDOW_*/PREFILL_HELPER. Print a warning listing STRATA_* vars in the
  runner's own env that the config does not set. ~8 lines.
- Journal: say why A1 (A1 = A0 + STRATA_NATIVE_MOE_LPR=1; clean 1 of 2 in the last window), and
  say that temperature 0 comes from the request template while the config's .sampling.temperature
  is 1.0, or a reader will think the window is not greedy.

## 5. Things that would invalidate the result (answers to task 3)

| # | risk | status |
|---|---|---|
| R1 | env leak: unnamed STRATA_* vars in the invoking shell reach the engine | REAL, unguarded (C8). Config-named keys are safe: child_env applies cfg env last |
| R2 | trace append across re-runs of the same KEY | REAL (C4) |
| R3 | the driver writes the record json only after ALL sends of a call (ab9_driver.py:~430), so a failure in send 2 of run1 loses send 1's elog window and sha - the only cold send | REAL, accept. The texts survive (written per request); the 1800 s timeout at ctx>=80000 makes a mid-call failure unlikely. A driver change is out of scope |
| R4 | sends 2-4 are not the same condition (RAM restore vs disk restore) | REAL, affects attribution (C6) |
| R5 | pass-union comparison false positive | LATENT (C7), not live in this window |
| R6 | DUMP_FIRST_LOGITS runs inside the first window (copy_logits + a ~600 KB write, generate.cpp:23452-23466) and so serializes the window it measures | REAL, accept: identical for every send, so the comparison stays fair - but a clean result could in principle be masked by the dump's sync. The env is read once (static), so it cannot be toggled per send without a reboot |
| R7 | SPEC_TRACE has no fflush (no fflush(df2_trace) in the file); up to 4 KB of the tail can be lost if the engine dies by TERM | SMALL: the first divergence is early; only the tail is at risk |
| R8 | diag_stop.sh hardcodes its W, so its stop log lands in the diagnostic dir, not the window | SMALL, provenance nit |

## 6. What I would run, in order

1. This window, amended (C1, C2, C4, C5, C6; C3 if the analyzer change is cheap today). ~13 min.
2. Read it in this order: warm-to-warm shas -> the first-logits pairwise deltas -> the trace's first
   differing round -> the cold counters against A1-r1/A1-r2. A warm divergence with identical first
   logits means the flip is downstream of the first window (decode/draft/verify), not in the
   prompt path.
3. Only if the warm sends are identical: the cold-vs-cold window (3 boots x 1 cold send, cache on,
   tuple faithful), with C7 in place. If that is also identical, the arm/pin combination does not
   carry the defect and the next step is the knob bisect (TOPK_FIT17=0 / TOPK_REG=1), not more
   boots of the same tuple.

## 7. Uncertainties in this review

- The read-path attribution (cold -> Prefill::run, warm tail -> ver.run) is from the worktree source
  the pin was built from (/mnt/srcds/Strata-wt-helper-ipc), not from disassembly. The log evidence
  (0 counter lines on every warm window, 16 on every cold one) is independent of that reading.
- "TEST-PREFAULT prints no MMQ counter line" is measured (0 in 93 KB with 102 chunk lines). The
  cause - a build difference - is an inference from the different pin sha; I did not disassemble
  4b8251e9 to confirm which source it lacks.
- The 1/8-2/8 flip rate comes from a different pin (PROD-4172487) and short prompts. It is the best
  available estimate of the per-request rate at temp 0 and the reason I ask for 8 sends, not a
  prediction for 28c31860.
- I did not run anything on the GPU, did not touch :8009, and did not test whether the dump's sync
  suppresses the first-window divergence.
