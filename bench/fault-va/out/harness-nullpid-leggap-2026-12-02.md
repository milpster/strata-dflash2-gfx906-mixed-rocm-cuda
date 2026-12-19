# Harness null-pid leg gap — a0b legs 2-5 (stage-4 window, 2026-12-02)

Read-only investigation. No code changed. Findings cite files on disk.

## TL;DR

The leg runner fires each leg by re-reading the live pair-supervisor state file and
handing its `engine_pid` to the driver. When the pair is mid-respawn the state file has
NO `engine_pid` key yet, so `jq -r .engine_pid` prints the string `null`, which is fed to
`--engine-pid` and rejected by `argparse` as `invalid int value: 'null'`. The crash is the
symptom. The real gap is that `diag_leg.sh` has no wait for the pair to come back, unlike
`diag_boot.sh` and the `w*_window.sh` runners, which all gate on `/health` before reading
the pid.

## (a) Failure sequence, with file:line

Per-leg read and the failing argument:
- `bench/fault-va/out/diagnostic-2026-11-28/diag_leg.sh:11` — `S=run/trial-spill40-supervisor.json` (the state file read each leg).
- `diag_leg.sh:17` — `EPID=$(jq -r .engine_pid "$S"); HLOG=...` — read with NO health gate and NO respawn wait.
- `diag_leg.sh:35` — `--engine-pid "$EPID"` — `$EPID` passed straight to the driver.

Driver rejects the string:
- `bench/ab-v0210/rpcprof/ab9_driver.py:304` — `ap.add_argument("--engine-pid", type=int, ...)`.
- `ab9_driver.py:318` — `engine_pid = a.engine_pid if a.engine_pid is not None else find_engine_pid()` — a `find_engine_pid()` fallback DOES exist (`ab9_driver.py:194`), but it is unreachable here: `ap.parse_args()` exits on the bad int before line 318. "Given but not an int" is fatal; "not given" would self-heal.

Where the null appears (respawn gap):
- `tools/mixed_gpu/pair_supervisor.py:347-350` — at the start of every new generation it writes `publish = dict(supervisor_pid=..., launcher_pid=child.pid, generation=generation, state="starting", timestamp=...)` and `write_json(args.state, publish)`. This is a fresh `dict(...)`, so the previously-present `engine_pid` key is DROPPED.
- `pair_supervisor.py:381` — `reason = "engine exited"` (stall/freeze teardown).
- `pair_supervisor.py:386` — `publish.update(engine_pid=engine[0], engine_start=engine[1])` — `engine_pid` is re-added ONLY once the new generation's engine attaches; `state="attached"` follows at `:435-436`.
- Between `:350` (key absent) and `:386` (key present) the state file has no `engine_pid`. `jq -r .engine_pid` on a missing key prints `null` (exit 0) — confirmed on this box: `echo '{"state":"starting"}' | jq -r .engine_pid` → `null`.

Why fatal instead of waiting: `diag_leg.sh` reads and fires immediately. The sibling runners all gate on health FIRST:
- `diag_boot.sh:128-135` — a `curl /health` loop (up to 90×10 s) BEFORE `EPID=$(jq -r .engine_pid "$S")`.
- `w1f_window.sh:29-41` and `w3b_window.sh:26-34` — same `curl -fsS .../health` wait before firing.
`diag_leg.sh` omits this gate, so a leg can fire into the respawn gap.

Observed timeline (from `bench/fault-va/out/helper-stage4-window-20261202/logs/a0b-legchain.log`):
| time | leg | symptom | cause |
|---|---|---|---|
| 21:33:16 | chain start | "engine pid 1604298" (captured at start, valid) | attached gen |
| 21:42:01 | tg120k (leg1) | RemoteDisconnected, "driver exit 1", "done rc=0" | model FROZE (not null-pid); chain ignored the failure |
| 21:42:02 | tg200k (leg2) | `invalid int value: 'null'`, exit 2 | engine_pid key ABSENT mid-respawn → jq prints `null` |
| 21:42:05 | dec144k (leg3) | `invalid int value: 'null'`, exit 2 | same |
| 21:42:08 | pp58k (leg4) | URLError Connection refused, exit 1 | engine_pid now numeric (gen2 attached) but `:8009` not listening yet |
| 21:42:11 | tg120k -B (leg5) | URLError Connection refused, exit 1 | pair still restarting |
| 21:42:14 | COMPLETE | — | — |

So legs 2-3 died on the null-pid `argparse` crash; legs 4-5 died on Connection refused.
Same root cause (firing into the restart window), different symptom. NOTE: the task brief
said "legs 2-5 = null-pid"; on-disk evidence is legs 2-3 null-pid, legs 4-5 refused
(`STAGE4-A0B-tg200k.json`/`-dec144k.json` = argparse usage dump; `-pp58k.json`/`-B-tg120k.json`
= `urllib.error.URLError ... Connection refused`).

Stall proof for leg1: `logs/a0b-gen2-stallwatch.log` = `STALL-599s: /proc mtime frozen`;
`stage4-window-record-2026-12-02.md` §3 "the token count stops and no token follows" (freeze).

## (b) Smallest safe fix (proposal only — NOT implemented)

The null-pid crash is one line of missing logic in `diag_leg.sh`. The durable fix matches the
pattern already on disk in `diag_boot.sh`/`w1f_window.sh`: gate on health, THEN read the pid.

Recommended (fixes legs 2-3 AND 4-5). Insert before `diag_leg.sh:17`, mirroring
`diag_boot.sh:128-134` / `w1f_window.sh:29-35`:
```
# Gate on the pair being up before reading its pid. Mid-respawn the state file has
# state="starting" and NO engine_pid key, so jq prints "null" and argparse rejects it.
ok=0
for i in $(seq 1 ${DIAG_HEALTH_WAIT:-90}); do
  curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
  sleep 10
done
[[ $ok -eq 1 ]] || { echo ":$PORT not healthy after $((i*10))s; pair still down (state=$(jq -r .state "$S"))" >&2; exit 3; }
```
and change `diag_leg.sh:17` to read only the helper log (engine_pid now guaranteed present
because the server is answering):
```
HLOG=$(jq -r .helper_log "$S")
```
`EPID=$(jq -r .engine_pid "$S")` then stays valid. If the pair never returns, the leg exits 3
cleanly instead of firing a doomed request.

Bare-minimum null-guard (fixes only legs 2-3, not the refused legs). Bounded retry on the pid
before line 17:
```
for i in $(seq 1 ${DIAG_PID_WAIT:-90}); do
  EPID=$(jq -r .engine_pid "$S" 2>/dev/null)
  [[ "$EPID" =~ ^[0-9]+$ ]] && [[ -e /proc/$EPID ]] && break
  sleep 5
done
[[ "$EPID" =~ ^[0-9]+$ ]] || { echo "no numeric engine_pid in $S after $((i*5))s (state=$(jq -r .state "$S"))" >&2; exit 3; }
```
This clears the `argparse` crash but leaves legs 4-5 failing on Connection refused (a numeric
pid in a live `/proc` can still precede HTTP readiness), so it is a partial fix.

Alternative to AVOID on this box: drop `--engine-pid` when it is not numeric so the driver's
`find_engine_pid()` fallback (`ab9_driver.py:318`, `:194`) auto-discovers. Do NOT use here:
`find_engine_pid()` returns the first `/strata ... --serve` match, and this is a mixed-GPU box;
first-match can pin the wrong engine and break the "pid pinned, never first-match" contract
stated at `ab9_driver.py:305`. Prefer the health gate, which keeps pid pinning intact.

## (c) Which arms were affected

- The null-pid path hit ONLY arm a0b. `grep -rln 'invalid int value'` over both window trees
  returns only: `helper-stage4-window-20261202/logs/a0b-legchain.log`,
  `diagnostic-2026-11-28/logs/STAGE4-A0B-tg200k.json`,
  `diagnostic-2026-11-28/logs/STAGE4-A0B-dec144k.json`. No `a0/a2/a3` file carries it.
- Why only a0b: the a0b pair RESPAWNED (gen2 attached — its engine_pid reappeared by legs 4-5),
  and its leg chain kept firing after leg1's failure. The other windows arms (a2/a0/a3) have no
  `*-legchain.log` and only one stall event each.

Was a2/a0/a3's one-leg result the same bug or by design? NOT the null-pid bug.
- Each of a2/a0/a3 died on its FIRST leg (tg120k) from the model stall itself: server ended the
  engine after 300 s silence, driver got HTTP 503 (`stage4-window-record-2026-12-02.md` §3 table:
  a2 31 tok, a0 46 tok, a3 114 tok; "driver 503"). No `invalid int value` in their logs.
- Planned leg count per arm = 5 shapes (tg120k, tg200k, dec144k, pp58k, tg120k-repeat "-B").
  Evidence: the clean comparator a1 has records for all five
  (`diagnostic-2026-11-28/records/STAGE4-A1/` = tg120k/tg200k/dec144k/pp58k + logs
  `STAGE4-A1-B-tg120k.json`), and a0b's chain ATTEMPTED all five. The record dirs for
  A0/A0B/A2/A3 contain only `leg-window.json` (every leg failed, no driver record written).
- The window record states: "no windows arm ever ran pp58k, dec144k or tg200k"
  (`stage4-window-record-2026-12-02.md:287`). So a2/a0/a3 stopping at one leg was NOT the
  null-pid crash; it was the first-leg model stall.

## (d) Not verified / limits (unconfirmed)

- UNCONFIRMED — the leg-chain wrapper that printed "a0b leg chain start (engine pid 1604298)"
  and "leg tg200k firing". It is NOT on disk: `grep -rn 'chain start'` matches only this log,
  `docs/MULTI_GPU.md`, and caches — no `.sh`/`.py` in `bench/`. It appears to have been run as
  an inline command by the orchestrating session, so its exact loop/stop logic per arm could not
  be read. Consequently: WHY a0b's chain continued to legs 2-5 while a2/a0/a3 chains did not is
  not determinable from on-disk code (operator stop after the recognized pattern, or a chain that
  halted on first failure) — I confirmed only that it was NOT the null-pid crash for those arms.
- UNCONFIRMED — whether `engine_pid` was ever a literal JSON `null` vs simply an absent key.
  In `pair_supervisor.py` it is absent during "starting"/"recovering" (fresh `dict(...)` at
  `:347`), and `jq -r` yields `null` for either, so the driver-facing value is identical.
- The port rule check (`diag_leg.sh:15`, refuses non-8009) passed; not implicated.
- All cited numbers are read off logs, not re-measured (no GPU work done, per lane rules).

## Files inspected
- `bench/fault-va/out/diagnostic-2026-11-28/diag_leg.sh` (the per-leg runner)
- `bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh` (health-gate reference pattern)
- `bench/fault-va/w1f_window.sh`, `w3b_window.sh` (health-gate reference pattern)
- `bench/ab-v0210/rpcprof/ab9_driver.py` (argparse + find_engine_pid fallback)
- `tools/mixed_gpu/pair_supervisor.py` (state publish/respawn)
- `bench/fault-va/out/helper-stage4-window-20261202/logs/a0b-legchain.log`, `a0b-gen2-stallwatch.log`
- `bench/fault-va/out/diagnostic-2026-11-28/logs/STAGE4-A0B-{tg200k,dec144k,pp58k,B-tg120k}.json`
- `bench/fault-va/out/diagnostic-2026-11-28/records/STAGE4-*` (leg-window.json, per-arm leg sets)
- `bench/fault-va/out/stage4-window-record-2026-12-02.md` (arm plan + stall table)
- `run/prod-swift15-f16kv-mixed-supervisor.json`, `run/trial-spill40-supervisor.json` (state shape)

---

## Addendum — the GLM-5.3 oracle round (2026-12-03, the operator's swift-output judgement)

Provenance: the swift session's report write never landed on disk — the GLM-5.3 oracle round
(searches: the full tree, the git history, the touched-files window) found this file ABSENT;
whether never-written or written-then-lost is unconfirmable from disk. The parent re-materialized
the report above VERBATIM from the session's captured final output (the write-call payload),
which is why this file exists at all. The round's verdict: the analysis SOUND (every load-bearing
claim re-verified exact, cite by cite, against disk), the deliverable FAILED to land.

Two findings the round adds to the record above:
1. `run/trial-spill40-supervisor.json` currently has `engine_pid` ABSENT (the key dropped, not
   null-valued) — confirming the dropped-key branch of the report's second unconfirmed marker.
2. The leg-chain wrapper printed "done rc=0" for legs that exited 1/2/2/1 — the chain's own rc
   tracking was rc-blind, a SECOND harness bug in the same failure (the wrapper was an inline
   parent command, not on disk; any future chain script must propagate the leg's exit code).

Model verdict (swift-1.5, iq3_xxs, high effort, on this box's local prod): the reasoning and
citation fidelity are strong — including the brief-correcting 2+2 split, corroborated
independently by the stage-4 record; the artifact discipline is not (the one required write did
not land). Local-prod lanes stay on fact-gathering with the parent capturing output until
swift-1.5 demonstrates the file lands; report-writing lanes stay on the bigger remote models.

The fix proposal in §(b) was judged sound by the round: the health-gate pattern kills both
failure classes (the null pid AND the Connection-refused legs) with one loop, and the
first-match warning matches the driver's own pinned-never-first-match contract.
