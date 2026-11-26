# Why the fork engine (0.1.57) collapses under the port server (0.2.18), and the port engine (0.1.64) does not

**UNCONFIRMED STATIC ANALYSIS** — everything below is read from source, logs and leg records. Nothing was
built, booted or re-measured for this note; no engine, GPU or port :8009 was touched.

Trees compared: `v0215/serve` (fork server, 10,687-line single `server.py`) vs
`run/port0218-server/serve` (upstream 0.2.18 split server: 9,027-line `server.py` + `server_parts/`,
`strata_control/speed_switches.py`, `strata_control/childenv.py`). Both spawn the engine themselves
(`$PY $TREE/serve/server.py --engine strata --config <cfg> --port <port>`, `port_ab_boot.sh:69-76`).

---

## 1. Short answer

The two server trees contain **no mechanism in the request path** that can slow the engine's own prefill.
Prompt submission, stream reading, admission, batching, chunking and the engine's argv are byte-for-byte
equivalent, and the measured counters in the two cross logs are *identical* — same 143,893 tokens, same
16,384-token chunk boundaries, same 4,951 cache slots, same helper request/row counts, same draft accepts.
The engine did exactly the same work in the same order and reported a slower wall clock.

What the trees *do* differ in, on the one channel that reaches the engine child (its environment), is
three variables, of which exactly one can produce a **constant, per-step cost**:

| # | delta the port server makes to the engine child | fork tree | port tree | expected effect at 144k |
|---|---|---|---|---|
| 1 | `MALLOC_ARENA_MAX=2` (glibc arenas capped) | absent — `env = dict(os.environ)` | present | **the only constant-cost candidate**; unmeasured anywhere |
| 2 | `STRATA_ROUTE_TAIL_SKIP=0` | absent (engine default 7) | set to `0` | **0** — the gate is closed by the helper either way (proof below) |
| 3 | `GGML_NO_BACKTRACE=1` | absent | present | 0 (crash path only) |

The mechanism I believe explains the effect is **(1)**: the port server is the only one of the two that caps
the engine's glibc arenas at two, and that cap is paid on every allocation from the engine's ~30 threads
(7 pool workers on CPUs 2,4,…,14, aux threads on 3,5,…,15, host on 0) — a constant factor, not a
per-chunk or per-request one, which is what the data shows (see §4). It is **unproven**: no measurement of
`MALLOC_ARENA_MAX` against either engine exists (grep of `docs/`, `journal/`, `src/`, `include/`: no hits),
and the engine source in this checkout (0.1.57) has no malloc in the helper hot path, so the cap would have
to bite through the CPU expert pool's per-phase allocations. If the arena cap is not it, the cause is **not
in either server tree** (see §5) and must be looked for on the host side.

---

## 2. The request path is identical — measured, not argued

Both servers write the whole prompt as **one line, one write, one flush**:

- fork: `v0215/serve/server.py:2881-2882` — `self.proc.stdin.write(f"{head} {','.join(ids)}\n"); flush()`
- port: `run/port0218-server/serve/server.py:2591-2593` — `self.proc.stdin.write(line); flush()`, with
  `line = f"{head} {','.join(ids)}\n"` built at 2589

The `head` is the same `GEN <max_new><sampling_keys>`; `sampling_keys` differs only by keys that are absent
here (`hold=`, `image=`; `run/port0218-server/serve/server.py:1370-1456` vs `v0215/serve/server.py:1757-1845`).

Measured confirmation from the rpcprof engine logs (`W3s-A-spans-r0`, `W3s-B-spans-r0`, `STRATA_ENGINE_SPANS=1`):
`intake_us` for a 16,384-token chunk is **23.7 ms / 33.2 ms at chunk 1** and **0.4-4 ms** at every later chunk,
against `walk_us` of 26-72 s. The prompt is not chunked, pipelined or dribbled by either server, and no
server-side read loop backpressures the engine. The engine's own chunking (`--prefill 16384`, from the config)
is identical in both cells: the boot logs show the same 16,384 / 32,768 / … / 143,888 progress boundaries.

Other suspects, all **negative**:

| suspect | fork tree | port tree | verdict |
|---|---|---|---|
| read/listen loop backpressure | `for line in proc.stdout` → `lines.put` (`server.py:1483-1547`) | same, plus an `ERR ` echo (`server.py:1098-1160`) | equivalent; no backpressure |
| streaming chunk size / socket buffers | per line; engine sets its own 8 MiB helper buffers | identical | no difference |
| admission / short-first / coalesce | `ADMIT_SHORT_FIRST=0`, `COALESCE_PREFILL=0` (`server.py:364,372`) | same defaults (`server.py:447`, `server_parts/base.py:280`) | single request: unused |
| batch / parallel / slots | `--batch` not in argv | `--batch` not in argv | unused |
| engine argv | config's `args` verbatim | same verbatim (see `W4-B-dec-r2.engine.log` header; identical flag list to `W2-A-dec-r1`) | no rewrite |
| env from the config | applied | applied | identical (`W2-A` and `W4-A` configs differ only in paths) |

---

## 3. The env deltas, with proof that #2 is inert

**#2 `STRATA_ROUTE_TAIL_SKIP`.** Port: `run/port0218-server/serve/server.py:3903-3905` calls
`speed_switches.engine_env_defaults(env)`, which writes `ENGINE_START_DEFAULTS = {"STRATA_ROUTE_TAIL_SKIP": "0"}`
(`strata_control/speed_switches.py:174,177-186`). Fork: no such call, so the engine resolves its own default —
which is 7 (`src/program/generate.cpp:15720`, `if (tail_default_ok) set_tail_skip_rank(7)`).

That difference is visible as a banner in the fork cell and its absence in the port cell:
`W2-A-dec-r1.engine.log` has *"STRATA_ROUTE_TAIL_SKIP=7 is suspended: a helper expert tier is registered…"*
(`src/program/generate.cpp:15739`); `W4-A-dec-r2.engine.log` has no such line. It is a **marker, not a
mechanism**: `tail_skip_gate(rank, peer, remote_count, helper_env)` returns false whenever a helper tier is
registered and `STRATA_TAIL_SKIP_HELPER` is unset (`include/strata/core/tail_skip.hpp:35-38`), which is the
case in both cells. Both engines ran with the skip **off**. Expected effect at 144k: **0**.

**#1 `MALLOC_ARENA_MAX=2`.** Port: `run/port0218-server/serve/server.py:3892`
`env = arena_env(quiet_crash_env(dict(os.environ)))` → `strata_control/childenv.py:27-33` sets
`MALLOC_ARENA_MAX=2` on Linux unless already set. Fork: `v0215/serve/server.py:4515-4544` `child_env()` is
`env = dict(os.environ)` + visible devices + config `env` + lib dirs — **no arena cap anywhere in the fork
tree** (grep `MALLOC` over `v0215/` and the repo's `serve/`: no hits). The fork engine under the fork server
therefore keeps glibc's default (8 arenas per core); under the port server it gets 2.

---

## 4. What the numbers actually support (this is the part that matters for the claim)

From the leg records and engine logs (`legs/*.out`, `logs/*.engine.log`), the same cells the parent quoted:

| cell | engine | server | prefill s | tok/s | decode tok/s | drafts | helper reqs/rows |
|---|---|---|---|---|---|---|---|
| W2-A-dec-r1 | A | A | 446.3 | 322.4 | **30.1** | 378/431 | 4753/32973 |
| W2-A-dec-r2 | A | A | 451.2 | 318.9 | **30.0** | 378/431 | 4753/32973 |
| W2-A-dec-r0 | A | A | 474.5 | 303.2 | 28.4 | 378/431 | 4753/32973 |
| W4-A-dec-r1 | A | **B** | 515.4 | 279.2 | **25.5** | 378/431 | 4753/32973 |
| W4-A-dec-r2 | A | **B** | 613.2 | 234.7 | **25.5** | 378/431 | 4753/32973 |
| W2-B-dec-r0/r1/r2 | B | B | 461.4 / 481.8 / 460.5 | 311.9 / 298.7 / 312.5 | 33.7 / 32.0 / 33.3 | 369/452 | 4200/33993 |
| W4-B-dec-r1 | B | B | 503.6 | 285.7 | — | — | — |
| W4-B-dec-r2 | B | **A** | 503.5 | 285.8 | 31.9 | 373/452 | 4200/33993 |

Two things follow.

**(a) At 144k prefill the -26.8 % is not separable from this box's own variance.** The same cell's two reps
differ by 19 % (515.4 s vs 613.2 s), and per-chunk cadence shows why: W4-A-r1 runs at 49 s per 16,384-token
chunk — inside the native A+A range of 43-46 s — with only a slow first chunk (71 s vs 57 s), while W4-A-r2
runs at 60 s per chunk. The B engine is noisier still at 58k (239-314 tok/s, `W1f-B-pp-r0..r3`). Any claim of
the form "the server costs the fork engine 27 %" needs the missing cell — **A engine + A server, same hour** —
because the published baselines were measured on 2026-11-24 18:48-19:18 and the cross cells on 2026-11-25
11:46-12:08 and 23:36-00:55.

**(b) The decode rate is where a real, stable effect shows.** A engine: 28.4 / 30.1 / 30.0 with the fork server
vs **25.5 / 25.5** with the port server (−13..−15 %, and identical in both reps). B engine: 32.0-33.7 with the
port server vs 31.9 with the fork server (−3 %). Draft acceptance (378/431) and helper rows (32973) are
*identical* between the two A cells, so the token sequence and the work per step are identical: this is a
constant cost per step, not a feeding or scheduling artefact of the prompt. A constant factor that follows the
engine is exactly the shape of an allocator or CPU-share change, and the only such change reachable from the
diff is the arena cap.

---

## 5. If it is not the arena cap, it is not in the two trees

I looked for anything else that runs *while a request is in flight* in either tree and found nothing that
could take a core or a GPU slice:

- no busy loops (smallest sleeps are 10 ms in the burst-hold path, identical in both: `v0215:2281`,
  `run/port0218-server/serve/server.py:1921`);
- `start_telemetry()` is called unconditionally by `serve()` in **both** (`v0215:9398`,
  `run/port0218-server/serve/server.py:8137`) and the driver never polls `/metrics` (`ab9_driver.py` has no
  HTTP status polling), so both run the same 1 Hz sampler;
- no control-line traffic during a request in either: `engine.vram()` is called at boot and from `/vram` only
  (`v0215:5346-5589`, `run/port0218-server/serve/server.py:4427-4697`);
- the progress lines both trees print every 10 s come from the same `_progress()` (byte-identical bodies:
  `v0215:6351-6370`, `run/port0218-server/serve/server.py:5451-5470`);
- no per-request thread pinning, no `setrlimit`, no `nice` change that differs (`engine_nice` in both,
  `STRATA_ENGINE_NICE=0` in the config).

So the alternatives left, in the order I would test them, are all **outside** the diff:

1. the engine child's environment (§3, #1) — still the cheapest to test;
2. a host-side competitor for the engine's CPUs. The engine claims **every** logical CPU: pool workers on
   2,4,…,14, aux threads on 3,5,…,15, host on 0 (`7 pool workers on logical processors 2,4,…,14, the host
   thread on 0 (draining too)` in all four cells). One fully-occupied core out of ~8 is 12.5 % — which is
   very close to the stable −13 % decode loss. Anything on the box that spins during the leg (khugepaged on
   the 32 GiB RAM pool, which arm A does *not* map `MADV_NOHUGEPAGE` while arm B does — `W4-B-dec-r2.engine.log`
   prints `mapping: transparent huge pages off (MADV_NOHUGEPAGE; STRATA_POOL_NOHUGEPAGE)`, arm A's log has no
   such line) would produce this;
3. the helper pairing — but the helper binary (`9d16742d`) and its work (4753 reqs / 32973 rows / 0 timeouts)
   are identical between W2-A and W4-A, so the helper cannot explain a difference between those two cells.

---

## 6. Cheapest tests (no build, no config edit)

| test | what it changes | what it separates |
|---|---|---|
| `MALLOC_ARENA_MAX=8` exported in the boot environment for one **A engine + port server** 144k cell | one env var; `childenv.arena_env` keeps an explicit value (`strata_control/childenv.py:28` "unless it is already there") | env vs everything else. Read **decode tok/s** (25.5 vs 28-30), not prefill |
| `taskset -c 1 <python> serve/server.py …` for the port server (and the fork server as control) | the server process's own CPU placement, off the engine's 0,2..14 / 3..15 | server-process contention vs child environment |
| re-run **A engine + A server (v0215)** in the same hour as an A engine + port server rep | closes the day/noise confound | whether -26.8 % exists at all beyond variance |
| log `/proc/<engine_pid>/task/*/stat` CPU time plus `perf stat -e page-faults` for one rep | adds the per-thread accounting the leg records lack | arena/malloc vs core stealing |

---

## 7. What I could not verify

- **`MALLOC_ARENA_MAX=2` was never measured against either engine.** No hit in `docs/`, `journal/`, `src/`,
  `include/`; `childenv.py` cites a *server* soak (RSS growth), never an engine throughput number.
- **No 0.1.64 engine source in this checkout.** `port-0218` carries `engine/src/...`, but I did not diff its
  expert/decode lanes against `src/` (0.1.57), so I cannot say *why* 0.1.64 would be insensitive to an arena cap.
- **No per-process CPU accounting for the server during a leg**, and no `/proc` snapshot of the engine's ~30
  threads; the supervisor's affinity snapshot files for W4 have been removed from `run/`.
- **The engine log for W4-A-dec-r2 is missing its first ~11 KB** (no `[strata] … engine started: <argv>` header,
  no `load_hparams` lines), so the engine's argv in that cell is inferred from the config and from W4-B's
  header rather than read. Both servers write that line (`v0215:1284`, `run/port0218-server/serve/server.py:894`);
  the loss is a log-file write race, not an argv difference.
- **The 144k cross-cell claim rests on one rep per cross cell**, and the fork engine's own two reps under the
  port server differ by 19 %.
