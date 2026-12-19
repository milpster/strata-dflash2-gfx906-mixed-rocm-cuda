# Real-workload speed by serving binary, 2026-12-01 to 2026-12-03 18:46

Question: did the wrongly-pinned champion (pre-fix pin, sha 15d330ea) make **real
workload** slower than the fault-fixed champion (sha 6e2b48f4)?

Measured on: GUAM, 2x Radeon VII (gfx906) + RTX 3080 expert helper, engine 0.1.57,
prod on :8009, model Qwen3.8-Flash-Next-UD-IQ3_XXS with inco-dflash2-q4_0.
All numbers come from the engine's own log lines. Nothing was re-run for this report.
This is log recon only: no GPU work, nothing on :8009 was touched.

## 1. Answer in one line

On the real-workload lines that exist, the pre-fix pin **was slower**: about 13 % slower
at writing a tool call, about 13 % slower at generating, and about 2x slower at reading
the prompt. The two groups do differ in shape (context sizes, thinking budget), but the
pre-fix group had the *smaller* contexts and was still slower, so context size does not
explain the gap. The pre-fix sample is small: 41 real requests in 4 boots.

## 2. Sources

| what | file |
|---|---|
| engine stderr, champion-era boots | logs/engine-prod-champion-20261129.log |
| engine stderr, pre-fix pin boots | logs/engine-prod-port0218.log |
| launcher stdout per boot (thinking and tool-call progress lines) | logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-YYYYMMDD-HHMMSS-PID.log |
| supervisor state and restart events | run/prod-swift15-f16kv-mixed-supervisor.json, run/prod-swift15-f16kv-mixed-supervisor-events.log |
| binary hashes | run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata = 6e2b48f4..., run/port0218-nohuge-bin/rpcw-hip/strata = 15d330ea... |

Two log layers, and they do not carry the same lines:

* The **launcher** log carries `[strata] thinking: ... tok/s` and
  `[strata] writing a tool call: ... tok/s`. It carries **no** `strata serve: prompt` lines.
* The **engine stderr** log carries `strata serve: prompt ... generated in ... ms (X tok/s)`.
  It carries **no** `[strata] thinking` lines.

So a boot needs both files. They were joined by boot time (launcher file name timestamp vs
the `engine started` timestamp, always within 3 s).

Engine logs contain null bytes. Every read strips them first.

## 3. Boot attribution, 2026-12-01 00:00 to now

The `engine started: <path> <args>` line is the attribution. It exists in both engine
stderr logs for every boot that reached the engine.

**This corrects the working assumption.** The pre-fix pin did **not** serve prod from 06:23
to 17:59 on Dec 3. It was *launched* at 06:23-06:40 (33 boots, every 33 s, all died before
serving) and it actually served only from 15:59 to 17:21. From 06:50 to 15:29 the engine
that booted was the fault-fixed champion.

| boot (engine started) | binary | engine log + line | real workload? |
|---|---|---|---|
| 12-01 04:02:27 | candidate-pin 6e2b48f4 | champion log 11236 | yes, 13 h continuous to 17:07 |
| 12-01 17:07:00 | candidate-pin 6e2b48f4 | champion log 14713 | yes, 16 requests |
| 12-01 17:50:23 .. 18:03:26 (10 boots) | candidate-pin 6e2b48f4 | champion log 15252-15900 | no, restart churn |
| 12-01 18:04:21 | candidate-pin 6e2b48f4 | champion log 15946 | yes |
| 12-01 23:13:13 | candidate-pin 6e2b48f4 | champion log 18753 | yes |
| 12-02 01:19:43 | candidate-pin 6e2b48f4 | champion log 20074 | no |
| 12-02 01:27:54 | candidate-pin 6e2b48f4 | champion log 20165 | yes |
| 12-02 06:07:28 .. 06:55:09 (5 boots) | stage1-measure-pin-20261202 | champion log 22923-23167 | excluded, different binary (bench pin) |
| 12-02 07:13:47 | candidate-pin 6e2b48f4 | champion log 25689 | yes |
| 12-02 14:50:46, 16:59:06 | candidate-pin 6e2b48f4 | champion log 28445, 28557 | no |
| 12-02 17:06:11 | candidate-pin 6e2b48f4 | champion log 28663 | yes |
| 12-02 23:06:02 | candidate-pin 6e2b48f4 | champion log 30823 | yes |
| 12-03 06:23:22 .. 06:40:39 (33 boots) | **port0218-nohuge-bin 15d330ea** | per-boot launcher logs only | **no, all died: "conversation parking does not support a layer split on one GPU", exit 2** |
| 12-03 06:50:45, 07:02:25 | candidate-pin 6e2b48f4 | champion log 32851, 32957 | no, health probes only |
| 12-03 12:48:20, 12:59:35 | candidate-pin 6e2b48f4 | champion log 33059, 33161 | no |
| 12-03 15:16:58, 15:29:04 | candidate-pin 6e2b48f4 | champion log 33243, 33345 | no |
| 12-03 15:59:01, 16:13:52 | **port0218-nohuge-bin 15d330ea** | port0218 log 5947, 6032 | no |
| 12-03 16:19:41 | **port0218-nohuge-bin 15d330ea** | port0218 log 6117 | yes |
| 12-03 16:37:28 | **port0218-nohuge-bin 15d330ea** | port0218 log 6255 | yes |
| 12-03 16:58:26 | **port0218-nohuge-bin 15d330ea** | port0218 log 6434 | no |
| 12-03 17:03:27 | **port0218-nohuge-bin 15d330ea** | port0218 log 6519 | yes |
| 12-03 17:21:08 | **port0218-nohuge-bin 15d330ea** | port0218 log 6663 | yes |
| 12-03 18:07:47 (current) | candidate-pin 6e2b48f4 | champion log 33429 | no, bench replay only (see section 6) |

No boot was left unattributed. Every boot that served traffic has an `engine started`
line naming its binary.

The 12-03 06:23-06:40 boots are the only ones whose `engine started` line appears in the
per-boot launcher log and not in an engine stderr log. They never became ready, so they
contributed no speed line. They are named here for completeness, not used in any average.

## 4. Exclusion rule (bench traffic out, real traffic in)

Three rules, applied per line:

1. **Bench prompt sizes.** Drop any request whose prompt token count is exactly
   **119,919** (tg120k) or **143,893** (dec144k). These are the synthetic replay sizes.
   6 serve lines dropped.
2. **Bench/probe harness marker.** Inside a launcher log, a request that opens with
   `thinking capped at 512 of max_tokens 1024` is a bench leg; a request capped at
   `8 of 16`, `32 of 64` or `150 of 300` is a health probe. All thinking and tool-call
   lines from such a request are dropped (1599 thinking lines, 2 tool-call lines).
   Real coding sessions in these logs cap at `49152 of max_tokens 65536`.
3. **Probes and empties.** Drop serve lines with prompt < 1000 tokens (209 lines) and
   serve lines with 0 generated (6 lines, cancelled).

No bench-driver user agent is recorded in any prod launcher log (searched for ab9,
user-agent, openai-python, litellm, httpx: no hits). Rules 1 and 2 are the only
identification available, and they are unambiguous where they fire.

## 5. The result

Groups: **A** = pre-fix pin 15d330ea, Dec 3 16:19-17:21. **B** = champion 6e2b48f4,
Dec 1 04:02 - Dec 2 23:06. **C** = champion 6e2b48f4, Dec 3 18:07 boot.

| group | category | n | mean | median | p10 | p90 |
|---|---|---|---|---|---|---|
| A pre-fix 15d330ea | thinking tok/s | 854 | 24.0 | 24.6 | 18.6 | 28.7 |
| A pre-fix 15d330ea | tool-call writing tok/s | 321 | 24.4 | 24.4 | 21.1 | 28.4 |
| A pre-fix 15d330ea | generated tok/s (serve line) | 41 | 25.2 | 25.9 | 21.2 | 29.7 |
| B champion 6e2b48f4 | thinking tok/s | 26828 | 24.3 | 25.8 | 15.7 | 30.8 |
| B champion 6e2b48f4 | tool-call writing tok/s | 8831 | 28.0 | 28.6 | 21.5 | 33.8 |
| B champion 6e2b48f4 | generated tok/s (serve line) | 964 | 29.4 | 29.6 | 23.5 | 35.6 |
| C champion, Dec 3 18:07 | thinking tok/s | 0 | - | - | - | - |
| C champion, Dec 3 18:07 | tool-call writing tok/s | 0 | - | - | - | - |
| C champion, Dec 3 18:07 | generated tok/s (serve line) | 0 | - | - | - | - |

Unit note: one thinking or tool-call line is one progress update inside one request, not one
request. n is therefore large and the values inside a request are autocorrelated. The serve
line is one value per request.

### Matched context: the same comparison at equal prompt size

This is the fair comparison, because a 130k prompt reads slower than a 25k prompt.

| prompt band | A pre-fix, median generated tok/s | B champion, median generated tok/s |
|---|---|---|
| 1k - 60k | 26.6 (n=15) | 30.2 (n=310) |
| 60k - 100k | 24.6 (n=15) | 30.6 (n=180) |
| 100k - 140k | 24.4 (n=11) | 29.4 (n=148) |
| 140k+ | no data | 28.5 (n=326) |

At every band where both have data, A is 13 % to 20 % slower. A has no request above
140k, so the top band cannot be compared.

### Prompt reading (prefill) is the big gap

| prompt band | A pre-fix, median read tok/s | B champion, median read tok/s |
|---|---|---|
| 1k - 60k | 99.1 (n=13) | 171.1 (n=256) |
| 60k - 140k | 76.3 (n=20) | 154.4 (n=257) |
| all | 85.5 (n=33) | 177.3 (n=756) |

A reads the prompt at roughly half B's rate. On a 121,010-token request that is about
24 minutes of prompt reading at 85 tok/s against about 11 minutes at 177 tok/s. This is
larger than the decode gap and it is what a coding session feels.

### Per-boot medians, generated tok/s (to show spread)

A: 16:19 boot 28.1, 16:37 boot 24.6, 17:03 boot 24.8, 17:21 boot 23.9.
B: 12-01 04:02 30.1, 12-01 17:07 17.9, 12-01 18:04 27.2, 12-01 23:13 26.9,
12-02 01:27 28.4, 12-02 07:13 32.1, 12-02 17:06 30.0, 12-02 23:06 31.6.

B's 12-01 17:07 boot (17.9) is an outlier; the supervisor began restarting it at 17:46:10 and ran nine recoveries to 18:03:49 (supervisor-events log).
Excluding it, B boots run 26.9 to 32.1 and A boots run 23.9 to 28.1.

## 6. Group C cannot answer the "does today match Dec 1-2" question

The current boot (12-03 18:07:47, launcher log
prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261203-180745-2567651.log, last write 18:33)
served exactly 4 requests, all synthetic:

* two 8-of-16-token health probes, 40.2 and 38.7 tok/s;
* one 143,893-token prompt with `thinking capped at 512 of max_tokens 1024`: 492 tokens in
  267 s, 33.4 tok/s;
* one continuation of it, 762 tokens in 21 s, 36.8 tok/s.

143,893 is the dec144k bench size and 512-of-1024 is the bench marker, so all four are
excluded. **There is no real-workload line from the fault-fixed binary after 2026-12-02
23:06.** The champion's Dec 1-2 record therefore cannot yet be confirmed or refuted for
today. A real coding session on the current boot is what is needed.

The champion also served on Dec 3 from 06:50 to 15:29 and produced **zero** real-workload
requests: every boot in that window got a health probe and then either stalled or was
restarted. So that window says nothing about speed either.

## 7. Confounds, explicitly

| confound | A pre-fix | B champion | does it explain the gap? |
|---|---|---|---|
| median prompt tokens (real requests) | 76,712 (p10 19,895, p90 128,048) | 97,709 (p10 23,411, p90 203,384) | No. A had smaller contexts, which is the faster side. The gap survives matching on prompt band. |
| thinking budget | 850 of 854 thinking lines at budget 2000, 2 at 65536 | 17,515 at 49152, 6,163 at 2000, rest spread over many per-request budgets | Partial. A's session ran a 2000-token budget, B's ran 49152. Different agent configuration, different request mix. This is a real shape difference and it is not corrected for. |
| draft acceptance rate | median 64.2 % (n=41) | median 63.6 % (n=964) | No. Essentially identical, so spec decoding is not the mechanism. |
| decode expert cache hit rate | median 94.3 %, mean 92.7 %, min 72.0 % | median 94.3 %, mean 93.7 %, min 61.2 % | No. Identical medians. |
| engine args | `--conversation-spill-mib 0`, cache dir run/prod-port0218-cache | no spill flag, cache dir run/prod-staged-fix-cache | Minor and unnamed. This is the only config difference; every other flag matches byte for byte, including `--spec 5`, `--spec-min-p 0.5`, `--dflash-block 7`, `--prefill 16384`, `--kv int8`, `--expert-helper-slots 4600`, `--layer-split 30`. |
| sample size | 41 requests, 4 boots, 321 tool calls | 964 requests, 8 boots, 8831 tool calls | Yes, a limit on confidence. A is one afternoon session. |
| low VRAM warning | in every A boot: "CUDA1: 436 MiB of VRAM free ... a full card can stall a request" (e.g. port0218 log 5809, 6024, 6109, 6194, 6332, 6511, 6596, 6740) | in every late B boot: "CUDA1: 362 MiB of VRAM free ... LOW" (e.g. champion log 28739, 30899, 32927, 33319, 33421) | No, both sides are equally full. |
| restarts and faults in the window | events log: 12-03 16:12:59 stop, 16:19:06 stop, 16:37:22 engine exited, 16:57:32 stop, 17:03:06 stop, 17:21:02 engine exited, 17:59:42 stop, 17:59:51 launcher exited + failed | events log: 12-01 17:52:11 to 18:03:49 nine recoveries; 12-02 01:19:38 engine exited | Yes for boot boundaries, not for the rate. Every A request in the table completed normally. |
| OOM | none found | none found | - |
| page cache / swap state | not recorded per boot in these logs | not recorded per boot in these logs | Unknown. Cannot be ruled out. |

The engine's own prompt-stall fault is visible in the same window and is worth naming
because it is the reason so little data exists: run/prod-swift15-f16kv-mixed-supervisor-events.log
records "prompt read stalled at 50 of 55 tokens for 600s without progress" at 12-03 07:02:19,
12:59:29 and 15:28:58. That is on the champion boots of Dec 3 daytime, not on the pre-fix
boots.

## 8. Verdict

**The pre-fix pin was slower on real workload.** Tool-call writing 24.4 against 28.6 tok/s
(-15 %), generated rate 25.9 against 29.6 tok/s (-13 %), prompt reading 85.5 against
177.3 tok/s (-52 %). Thinking is close to flat at 24.6 against 25.8 tok/s (-5 %).

The shapes differ, and the honest statement is: the pre-fix group is smaller in sample and
ran a different thinking budget, but it had the smaller contexts, so its speed disadvantage
is not an artifact of longer prompts. The one thing the logs cannot settle is the
`--conversation-spill-mib 0` difference and the unrecorded page-cache state.

What is still missing: any real-workload line from the fault-fixed binary after Dec 2 23:06.
The current boot has only served a dec144k bench replay.

## 9. How to reproduce

```
tr -d '\0' < logs/engine-prod-port0218.log    | grep -n "engine started"
tr -d '\0' < logs/engine-prod-champion-20261129.log | grep -n "engine started"
tr -d '\0' < logs/engine-prod-port0218.log | sed -n '6663,$p' | grep "^strata serve: prompt "
```
Segments are the line ranges between consecutive `engine started` lines. Thinking and
tool-call lines come from the launcher log whose file-name timestamp is within 3 s of the
segment's `engine started` timestamp.
