# AUDIT: pair-supervisor stall-watchdog fix 26871a8e73 (2026-12-08)

Subject: `26871a8e73a77d26614b7eba55ffc2c866e7a2cb` on `fixer/castagna-p1-p5-20261202`
(`tools/mixed_gpu/pair_supervisor.py` +22/-1, `tests/mixed_gpu/test_pair_supervisor.py` +43/-0).
Auditor: read-only; no GPU, no boot, no :8009 request, no kill. CPU-only tests and one worktree
(`/mnt/srcds/Strata-wt-audit-20261208`, created at parent `9058458da3`, **removed** — `git worktree list` confirmed).

Machine facts used: prod config `prod-config-20261208-park-gain-60000-ram-2048-armed.json`,
live supervisor pid 409512 (started 19:37:19), live engine pid 691283 (started 19:49:51),
event log `run/prod-swift15-f16kv-mixed-supervisor-events.log`.

## Verdict per check

| # | Check | Verdict |
|---|---|---|
| 1 | Emitter truth (each pattern vs the real line) | **CONFIRMED** (one branch has no live instance tonight, format-string exact) |
| 2 | Wedge detection preserved | **CONFIRMED** (pure insertion; arming + timeout decision byte-identical) |
| 3 | Tests / pre-existing failure / fail-without-fix | **CONFIRMED** (44 tests: 43 pass, 1 pre-existing fail; 3 new tests fail on old code) |
| 4 | No false-disarm surface | **CONFIRMED**, with one FLAGGED trade-off rated **low–medium** (and the fixer's re-arm claim is only half true) |
| 5 | Scope | **CONFIRMED** (2 files, 2 hunks; nothing else in the tree moved) |
| 6 | Live deployment exposure | **CONFIRMED** — residual risk is narrow and named at the end |

## 1. Emitter truth

Shipped patterns (quoted from `tools/mixed_gpu/pair_supervisor.py`):

```
45  DONE = re.compile(r"^\[strata\] done: ")
51  GENERATION_TICK = re.compile(
52      r"^\[strata\] (?:[^\n]+: [0-9,]+ of (?:budget|max) "
53      r"|thinking limited to [0-9,]+ of max_tokens [0-9,]+ so the answer has room"
54      r"|thinking capped at [0-9,]+ of max_tokens [0-9,]+ to leave room for the answer"
55      r" \(budget [0-9,]+\))")
39  REQUEST_DONE = re.compile(r"strata serve: prompt [0-9,]+ tokens")
40  READ_TICK = re.compile(r"reading the prompt: ([0-9,]+ of [0-9,]+) tokens")
```

| Pattern | Emitter (cited) | Real line from tonight | Match |
|---|---|---|---|
| `REQUEST_DONE` | `src/program/generate.cpp:23524` `"strata serve: prompt %lld tokens = %lld reused + %s read in ..."` | `strata serve: prompt 161199 tokens = 145941 reused + 15258 read in 60307 ms (253.0 tok/s), 4343 generated ...` | **yes** (3,305 such lines in `logs/engine-prod-champion-20261129.log`) |
| `READ_TICK` | `serve/server.py:6378` `print(f"[strata] reading the prompt: {done} tokens{split}, {el:.0f} s so far")` | `[strata] reading the prompt: 53 of 58 tokens, 1 s so far` | **yes** |
| `GENERATION_TICK` br. 1 | `serve/server.py:6384`, limit built `:6381-6383` (`f"budget {budget} (max {max_tokens})"` / `f"max {max_tokens}"`) | `[strata] thinking: 30 of budget 49152 (max 65536) tokens, 30.5 tok/s, 71 s` | **yes** (2,284 in gen-2 log) |
| br. 2 `thinking limited to ...` | `serve/server.py:6422` (answer_room, `max_new <= 32768`) and `:6430` (deepseek41 small cap) | none tonight: config carries `reasoning_budget_tokens: 60000`, so `budget` is truthy and both branches are skipped | **format-string exact**, no live instance |
| br. 3 `thinking capped at ... (budget N)` | `serve/server.py:6437` | `[strata] thinking capped at 4 of max_tokens 8 to leave room for the answer (budget 60000)` | **yes, byte for byte** (present in gen 1 and gen 2 logs) |
| `DONE` | `serve/server.py:6900` `print(f"[strata] done: {n} tokens in {el:.0f} s ...")` | `[strata] done: 4 tokens in 1 s (42.9 tok/s) (length, cancel=False), expert cache 91.2% hit (+11.8% of the routed experts over PCIe)` | **yes** |

Script `run/a1-audit-20261208/regex_vs_logs.py` (kept) runs every shipped pattern over the real
gen-1, gen-2 and engine logs. Result: `DONE`/`NEW_GEN` matches are confined to the three emitters
(0 stray matches); `REQUEST_DONE` = 3,305 in the engine log, 0 in the per-generation logs.

**The `:506` scan site reads the per-generation launcher log**, `server_tail = LogTail(Path(peers["engine_log"]))`
with `peers["engine_log"] = logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261208-194950-690315.log`
(177 read ticks, 24 done lines, **0** serve summaries). That is the right file for `DONE`; adding
`REQUEST_DONE` there is harmless but cannot fire.

## 2. Wedge detection preserved

Hunk 2 is a pure 6-line insertion before the existing tick parse (`:503-511`).
Parent `:486-499` and fixed `:498-518` are otherwise identical — verified by diffing the region:

- arming stays `tick = READ_TICK.search(line); if tick and (reading is None or tick.group(1) != reading[0]): reading = (tick.group(1), time.monotonic())`
- decision stays `if reading is not None and time.monotonic() - reading[1] > args.stall_timeout: reason = f"prompt read stalled at ..."`
- `test_frozen_read_ticker_restarts_the_pair` (:248, passes) still covers the frozen-ticker case.

So a read ticker that stops without any completion line still restarts the pair. **CONFIRMED.**

## 3. Tests (run by me, this session)

| Run | Result |
|---|---|
| fix commit, `python -m pytest tests/mixed_gpu/test_pair_supervisor.py -q` | **43 passed, 1 failed in 37.24s** (44 collected) |
| parent `9058458da3` in worktree, same command | **40 passed, 1 failed in 33.21s** (41 collected) |
| 3 new tests, **old** supervisor, fixed test file (worktree) | **0 passed, 3 failed in 3.01s** |

The one failure in both runs is the same test:
`LauncherTests.test_real_launchers_supervise_by_default_and_single_run_is_explicit`,
`assertEqual(len(launchers), 7)` → `8 != 7` (fix `:751`, parent `:708`). **Pre-existing: CONFIRMED.**
The three new tests exist and each fails without the fix (`(1, 'recovering') != (1, 'attached')`,
i.e. the watchdog killed and rebuilt the pair): **live proof, not static analysis.**

## 4. False-disarm surface

(i) **`done:` emitters.** The only producer of `[strata] done: ` is `serve/server.py:6900`
(`grep -rn '\[strata\] done'` over `serve/ tools/ src/ include/`: one hit; `tools/strata_bench.py:830`
only filters it out). Engine stderr has 0 such lines. Pattern is `^`-anchored. No unrelated line can match.

(ii) **Anchoring of the new generation branches.** The truncated line the suite already writes
(`test_thinking_budget_preamble_does_not_disarm_read_stall_tracking`, :349-356:
`[strata] thinking capped at 49152 of max_tokens 65536 to leave room for the answer` **without**
`(budget N)`) must still arm a kill, and it does. Adversarial set `run/a1-audit-20261208/adversarial_lines.py`
(17 lines, 0 mismatches): truncated capped line, `thinking limited to N of max_tokens M` without the
suffix, mid-suffix truncation, the post-done advisory, read ticks and `strata serve: prompt chunk ...`
all correctly do **not** disarm. `[strata] done:` bare prefix does disarm — acceptable, it is the
emitter's own first write.

(iii) **FLAGGED trade-off. Severity: low–medium, no change required.**
- True: `reading` is one variable for the whole generation, and a *concurrent* request's `done`,
  capped or limited line clears it. This class already existed: any concurrent request's phase tick
  cleared it (unchanged behaviour). The fix adds one more frequent clear (per request end).
- The fixer's "the next read tick re-arms it" is only half true: after a read completes the ticker
  prints nothing until the **next request's** read, and the exact wedge this watchdog hunts (frozen
  ticker) prints no next tick at all. So a genuine wedge overlapped by another request's completion
  is cleared and then never re-armed; it is then only visible as a hung client.
- Why still acceptable: the mask is bounded by concurrent traffic (a hung client cancels or times
  out), it is the same coarse-clear surface that existed before, and the alternative is the proven
  live false kill. Worth one line in the journal as a known limitation, not a blocker.

## 5. Scope

`git show --numstat 26871a8e73`: `43 0 tests/...`, `21 1 tools/...`. `git diff --stat 9058458da3 26871a8e73`:
same two files. Hunk headers: `@@ -38,7 +38,21 @@` and `@@ -486,6 +500,12 @@` — two hunks, one removal
(the old `GENERATION_TICK` line). A filter over the diff body shows **no changed line outside those
hunks**. Counts of `stop_group`, `engine_process`, `STAGE_ATTEMPTS`, `stage_affinity`, `append_event`,
`stop_timeout`, `helper_degraded` are identical parent vs fix, and both hunks sit outside them.
Restart/refill path, stop/TERM ordering, state-file writes, stage affinity and `--stall-timeout`
semantics are untouched. **CONFIRMED.**

## 6. Live exposure while the old code still runs

| Fact | Value / source |
|---|---|
| supervisor pid / start | 409512, Tue Dec 8 19:37:19 |
| live generation / engine | gen 2, engine 691283 started 19:49:51 |
| supervisor script mtime | 21:06:46; fix commit 21:08:44 → **the running process holds the OLD code** |
| stall timeout | `--stall-timeout 600` (ps args of 409512) |
| `tail` file (config "log") | `logs/engine-prod-champion-20261129.log` (3,305 summaries) |
| `server_tail` file (peers engine_log) | `logs/...-20261208-194950-690315.log` |

How a small request arms the tracker (evidenced, no :8009 traffic):
gen-1 log (`...-20261208-193720-409516.log`, 24 lines) holds exactly one request:
`thinking capped at 4 of max_tokens 8 ... (budget 60000)` → `reading the prompt: 53 of 58 tokens, 1 s so far`
→ `done: 4 tokens in 1 s (42.9 tok/s)`. That request wrote **no** `strata serve: prompt` summary
(the only summary in the whole engine log with a 4-token generation is a different, 57-token prompt
with a 2,090 ms read, while the read ticker prints every 1.0 s — `serve/server.py:6361 every=1.0` —
and gen-1 shows a single 1 s tick). So the old `REQUEST_DONE` scan had nothing to match, the ticker
stopped, the generation went idle, and 600 s later the armed read was declared a stall at 19:49:47.

Residual risk, stated for the parent: **a small capped request that is the last request before
≥ 600 s of idle still kills the pair.** Gen 2 already served the identical request twice
(log lines 17-19 and 644-646: `capped at 4 of max_tokens 8`, `done: 4 tokens`, 42.4 / 41.1 tok/s)
and survived only because later traffic wrote disarm lines into the champion log within the 600 s.
Traffic masks it; a quiet window does not.

## Adjudication: parent vs fixer

| Claim | Verdict | Evidence |
|---|---|---|
| Parent (a): `REQUEST_DONE` scanned **only in the helper log**, therefore dead code | **REFUTED — parent is wrong** | The `:400` scan sits in the `else` of `if peers.get("helper_pid") == 0` and runs on `tail` = `LogTail(engine_log)`, `engine_log = cwd / config["log"]` (`:295`), i.e. the engine stderr log; that file holds **3,305** `strata serve: prompt` lines, not 0 |
| Parent (b): `GENERATION_TICK` cannot match the engine's real capped-generation wording | **REFUTED as worded — but it points at a real gap** | It **does** match the capped phase tick (`[strata] thinking: 30 of budget 49152 (max 65536) tokens ...`, 2,284 hits). It cannot match the `thinking capped at 4 of max_tokens 8 ...` preamble or the `done:` line — which is the actual gap the fix closes |
| Fixer (a'): not dead code; a tiny capped request writes no summary (1 of 3,301 has a 4-token generation) | **CONFIRMED** | 3,305 summaries now; exactly **1** has `4 generated` (line 71,446, a 57-token prompt); gen-1's request left no summary |
| Fixer (b'): "agrees" that the old pattern cannot match the real wording | **Imprecise** | The old pattern does match the phase tick; what it misses is the preamble and `done:` |

**Journal correction required: YES.** The entry in `bench/fault-va/out/live-racedraw-20261204/JOURNAL-live-racedraw-20261204.md`
(and the operator report table, lines 40-41) must be corrected in two places:

1. Replace "REQUEST_DONE scanned only in the HELPER log (:400-402) … grep of the live engine log = 0 matches = dead code" with:
   **"REQUEST_DONE is scanned on the engine stderr log (`config.log`), which holds 3,305 `strata serve: prompt` summaries; it is not dead code. It failed to disarm because a tiny capped request prints no summary at all (1 of 3,305 summaries has a 4-token generation, and that one is a different request)."**
2. Replace "GENERATION_TICK requires the label-colon form, which the real capped/small-generation lines do not have" with:
   **"GENERATION_TICK does match the normal generation phase tick (`[strata] thinking: N of budget M (max K) tokens`, 2,284 in the live log); it does not match the request's `thinking capped at N of max_tokens M ... (budget K)` preamble or the request-end `[strata] done:` line, which is what a 4-token generation emits instead of a tick."**

Also cosmetic: the journal quotes "`done: 4 tokens in 2 s (37.4 tok/s)`"; the live gen-1 line is
`4 tokens in 1 s (42.9 tok/s)` — quote the real line.

Correction of the fixer's own report line: "the next read tick re-arms it" is only true while the
ticker is alive; the wedge case it targets prints no next tick.

## Reproduction artefacts (kept, project path)

- `run/a1-audit-20261208/regex_vs_logs.py` — every shipped pattern vs the real gen-1/gen-2/engine logs
- `run/a1-audit-20261208/adversarial_lines.py` — 17-line disarm/no-disarm set, 0 mismatches

SUPERVISOR FIX: APPROVED

Journal correction owed: yes — the parent's (a) and (b) are both wrong as written; correct statement: **REQUEST_DONE was already scanning the engine stderr log (3,305 matches) and the old GENERATION_TICK does match the normal phase tick; the real gap is that a tiny capped request prints neither a serve summary nor a phase tick, only `thinking capped at ...` and `[strata] done:`, which nothing disarmed.**
