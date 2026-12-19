# Windows-2 decode stall: defect investigation (2026-12-02 window)

Status: READ-ONLY code investigation. No boots, no GPU, no builds, :8009 not contacted, run/ not
touched, nothing committed. Engine under investigation: pin 3a29ea6e = /mnt/srcds/Strata-wt-helper-ipc
@ helper-ipc-diet (1ef4da78c8 + stage-4 e4dc29d701 / 58433c8c55 / 1ef4da78c8). Line numbers below are
that tree's, and they are **src/core/verify.cpp (5,460 lines, the HIP/CUDA backend these arms ran)** and
src/program/generate.cpp. The SYCL twin (sycl/src/core/verify.cpp) carries its own `pl_commit_async` at
:4109, so no cite here transfers to it.

Scope of this note: explain the 5/5 --pipeline-windows 2 decode stall, name the mechanism, and give the
cheapest measurement that confirms or refutes each candidate. Item numbers in brackets refer to the
investigation brief.

---

## 0. The readout in four lines

| finding | evidence |
|---|---|
| **The engine's own watchdog could not have fired: the arms ran STRATA_WATCHDOG_S=900** (default 60), so the engine's stall report/abort (generate.cpp:17471-17521) never ran in any of the five. What ended 4 of the 5 is the **server's** `engine_silence_s` = 300 s (serve/server.py:326 in the worktree, :317 in the main tree); a0b r1 the operator stopped first (the last thinking line is at 511 s and the token counter had frozen at 244 by 220 s, so ~291 s of silence = 511-220, not 522-511; the interrupt reached the server at 522 s of the leg → "[strata] stopped"). The freeze is silent **engine-side** only: the server prints at 90 s and at 300 s, the engine prints nothing. | configs/stage4-{a0b,a1,a2,a0,a3,p0}.json: "STRATA_WATCHDOG_S": "900"; serve/server.py:326 `ENGINE_SILENCE_S = 300.0`, :366 `ENGINE_STALL_S = 90.0` (worktree; :317 / :357 in the main tree); stage4-window-record-2026-12-02.md:107-111 (r1's operator stop against the four 300 s endings) |
| **Every stall leaves CUDA0 (the first Radeon VII, stage 0's card) at gpu_busy 100 %, ~29 W, sclk 1800 MHz, mclk_active 800 MHz (350 MHz is the idle level) - for 255-300 s.** The clean arm a1 never holds that state for more than 1 s. | sampler-STAGE4-*.console, longest run of (card2 busy=100, power<60 W, sclk>1.6 GHz): a0b 255 s, a0b-R2 299 s, a2 300 s, a0 300 s, a3 299 s; **a1 1 s**. Normal decode on the same card: median 183-203 W, peak 316-331 W |
| 100 % busy at 29 W with mem_busy_percent 0-4 is a *spinning / parked* work item, not compute (a real window is 180-330 W and moves memory). Card 1 is 0 % and at idle clocks the whole time. | same samplers; the transition is one 1 Hz sample |
| Nothing in the engine errors, times out or logs during the freeze - not even the 40 s verify-window timeout - so the host thread was **not** polling that window (or was parked inside a blocking API). | see §3.1 |

Two facts follow and they carry the whole report: (1) the freeze is a **host/device stand-off on stage 0**,
not a slow path, not disk, not the helper; (2) the silence is a **configuration artefact**, so the
instrument to name the wait is already in the tree (one config line, §6).

---

## 1. What the flag actually arms (gated paths) [1][6]

| gate | where | what it does in decode |
|---|---|---|
| `--pipeline-windows 2` | generate.cpp:4245 (parse), 13026 (`pipe`), 13512 (the boot line) | `pipe = pipeline_windows>0 && n_stages>=2 && !split_same && stages.size()==n_stages-1`; creates one extra stream per card, a second Verifier per stage, per-parity GDN snapshots |
| `pipe` → pipelined decode | generate.cpp:13022-13575 (arming), 13577-13598 (`pl_drain`), **22427 `pl_want`**, 22713 `while(true)` | the whole decode loop below replaces the serial loop |
| `mtp.set_force_capture(true)` + `prepare_chain` | generate.cpp:7941-7942, 13563 | captures the MTP **chain** graphs (round + per-step) - the chain is *only* used here (mtp.hpp:183-191), never on the `--mtp`-without-windows path |
| `STRATA_HELPER_PIPELINE_WINDOWS=1` | generate.cpp:5298-5336 | arms the coexistence: the helper's window channel may hold 2 outstanding requests (expert_helper_socket.cpp:293, kMaxWindowSlots=2, expert_helper_socket.hpp:340). Without it the engine refuses `--pipeline-windows>=2` + helper (the p0 arm) |
| `STRATA_MTP_STAGE0` | generate.cpp:6547, 6671 | drafter placement only (first vs last card). a0 vs a0b; both stall, so it is not the mechanism |
| every `STRATA_PIPELINE_*` knob | generate.cpp:574-577 `pipe_dbg_env` | **all pipeline diagnostics and debug knobs are inert unless STRATA_PIPELINE_DEBUG=1**. The six arm configs do not set it - hence no per-window lines in any elog |

a1's whole delta is therefore: no `pipe`, no second verifier, no per-parity snapshots, no chain graphs, no
pipelined decode loop. **The drafter's card differs too**: `mtp_first` is gated on `o.pipeline_windows < 2`
(generate.cpp:6669-6670), so a1's drafter stays on the last card while a0b's moves to the first - which is
why **a0 vs a1, not a0b vs a1, is the single-variable comparator** (a0 sets `STRATA_MTP_STAGE0=0`, so both
keep the drafter on the last card). Everything else (pin, MTP tuple, sockets, sampling, expert cache, R4
hit path, tail-skip, PLE) is identical.

---

## 2. The decode loop, as the code actually runs it [1][3]

Per iteration (generate.cpp:22713-22960):

1. `pump0(D)/pump0(A)/pump0(B)` (lambda at 22532, the call at 22732) - `v.service()` serves the layers whose doorbell rang; `v.done()` polls the window's event; `v.pl_finish()` reaps it. **Both `service` and `done` carry a 40 s no-progress bound** (verify.cpp:586 `kGpuProgressTimeout`, checked at 5333 and 5381).
2. the last stage: `V1(A).service/done/pl_finish` (22902-22910).
3. `if (!A.s1_done) continue;` (22910) - the loop re-enters and re-pumps.
4. the drafter chain is read without blocking: `chain_outputs_ready` / `chain_poll` are event *queries* (mtp.cpp:2001-2032).
5. launches: front stage A (22856 `pl_launch`), speculative B behind it (22870-22890: `cudaStreamWaitEvent(cs, sn.ev[A.seq&1])` → `pl_commit_async(A)` → `snap_take(st,B)` → `pl_launch(B)` at 22886), last stage A (22905).
6. the verdict, the token emit (22940 `progress_beat`), the accept path `A=B` or the rollback path `doomed/D/undo` (22960-23000).

Two structural properties matter for every hypothesis below:

* **Both parities of a stage share one stream** (`stage_ver_p(st,par).set_stream(pl_stream[st])`, generate.cpp:13045). The launch order is fixed by generate.cpp:22856-22890 (A's `pl_launch`, then `pl_commit_async(A)`, then B's `pl_launch`), so the stage's stream carries: window K (parity p) → **commit K** → window K+1 (parity 1-p) → **commit K+1** → ... A commit is therefore queued behind **its own parity's window** - the one it commits - and the other parity's next window is queued behind that commit, not the reverse.
* **The window graph spins on host memory.** `stage_inputs` zeroes `h_seq_/h_flag_/h_flagA_/h_flagB_` (verify.cpp:3096-3105); the graph's per-layer kernels ring `h_seq_` and wait for `h_flag_` (raised only by `Verifier::service`, verify.cpp:5330-5352). If nobody calls `service`, the kernel spins on mapped host memory forever: 100 % busy, ~30 W, mem_busy_percent 0-4, mclk_active at its 800 MHz level (350 MHz is idle, and the card does not drop to it). **That is the state every stalled arm ends in.**

---

## 3. The evidence that constrains the mechanism

### 3.1 The 40 s bound did not fire - and that is the strongest single clue

`service()` sets err on 40 s of no progress (verify.cpp:5333-5336) and `done()` on 40 s of a finished-
looking window (5378-5386); `pump0` turns either into `die()` → `strata serve: pipelined decode: ...` on
stderr + `ERR` on stdout (generate.cpp:22508-22526). **No such line exists in any arm's elog, and no
`verify: timed out`/never-rang line either.** Therefore, during the freeze the host was *not* inside
`service()/done()` for the spinning window. Its thread was somewhere else, in a call with no timeout.

### 3.2 The helper is exonerated, twice over

* The engine's window-reply read has a deadline and *logs the death of the channel* on a miss: "expert-helper: the reply missed its N ms deadline ... closing the channel" (expert_helper_socket.cpp:497-505). Absent in all six elogs (grep count 0 for "missed its|reading the reply failed|refused a window|reply rejected").
* The helper is in the *begin-wait* at teardown (a0b r1 served 3 992 windows / 240 prompt rows, then waited) - i.e. it has no outstanding request of ours. The engine is not waiting on it.
* a2 (helper tier detached, 0 windows served) stalls identically. The helper cannot be the cause; its begin-wait is a consequence.

### 3.3 The freeze point is a single clean event, not a slow-down [5]

The thinking counter is flat (244 at 220 s and 244 at 511 s; 114 from 221 s on). The "monotonic decay to
0.1 tok/s" is the server dividing a stale token count by growing elapsed time - the freeze itself is one
instant. So the accumulator story ("something builds up per token") is not what the numbers show; the
29-244 spread is an **interleaving/state-trigger spread**, not a leak curve.

### 3.4 What accumulates per token in the windows path (checked, for completeness) [5]

| candidate | verdict |
|---|---|
| window graphs captured on first use per size | no: every verifier's sizes 1..5 are captured up front by `pl_prepare`/`capture_all` (generate.cpp:13554-13572) at the first **window launch**, before the first token is emitted: a1 10 lines = 2 verifiers x 5 sizes (elog:375-393, immediately before the request summary at elog:397); the windows arms 20 per generation (a0b 40 over two). 5-100 ms each |
| GDN snapshots | 2 buffers per front stage, reused by parity (generate.cpp:13455-13510); no growth |
| foresight swap / resident admissions | `pending`, `pl_landed`, `exch_wait` do accumulate (generate.cpp:22635-22675) but a stuck exchange only *stops* adapting (`pl_apply` returns early while `exch_wait`); it cannot freeze the loop |
| conversation cache park/restore | per request, not per token |
| helper window slots (kMaxWindowSlots=2) | see H4; real hazard, but a2 stalls with no helper rows at all |
| R4 hit path / token-graph / tail-skip | identical in a1; event *queries* only, no blocking wait (expert_source.cpp:5655-5670) |

### 3.5 Why the server's 90 s stall check did not end the engine either

`ENGINE_STALL_S` (90 s; serve/server.py:366 worktree, :357 main tree) is **not** a silence limit. `_stall_check`
(serve/server.py:3159-3186; the def is at :3159) ends the engine only when psutil can read it, **no GPU is working**, and its CPU
and I/O counters did not move; when a GPU *is* busy it sets `gpu_working`, suppresses the frozen verdict, and
only prints "the engine has said nothing for 90 s but is still working; it is not ended" - which is exactly
the a0b r1 pair-log line. So that warning is **not** host-CPU evidence and not a second, independent hint: the
100 %-busy card is what stopped the check from ending the engine. The 300 s `engine_silence_s` path has no
such guard, which is why that one is what ends the arms.

---

## 4. Ranked hypotheses

### H1 (primary). Host/device stand-off on stage 0: the host parks in an unbounded wait while a stage-0 window kernel spins on a doorbell nobody raises

**Mechanism.** The pipeline issues a host-side call that has no timeout and whose completion requires the
very stage-0 stream that holds the spinning window. From then on the loop never reaches `service()`
again, the flag is never raised, and the GPU spins forever. Nothing bounded ever runs: the 40 s check lives
inside the parked thread, and the engine watchdog (900 s) is longer than the server's 300 s silence limit.

The three host-side parking sites reachable from the decode loop, all with no timeout:

| site | code | why it can park |
|---|---|---|
| **previous-commit event spin** | verify.cpp:5426-5430 `if (commit_live_) { while ((q = cudaEventQuery(ev_commit_)) == cudaErrorNotReady) strata_cpu_pause(); }` | the spin waits on `ev_commit_`, the event of *this verifier's own previous commit* (same parity, same stream). By the order above (generate.cpp:22856-22890) that commit sits behind **the same parity's previous window**, and the other parity's next window sits behind the commit. The loop closes when the host spins here while that previous same-parity window has been launched and has not retired: it needs `service()`, and the host is in the spin. **This is the only unbounded host spin in the hot path and it is windows-only.** |
| drain sync | generate.cpp:13577-13598 (`pl_drain`: 10^7 `service` rounds, then unbounded `cudaStreamSynchronize` on each stage stream and the drafter's) | reached on `ending` (last token / context edge, 22765); if any window is still in flight and cannot be serviced, the sync never returns |
| `cudaGraphLaunch` of a commit/window on a stream whose head is a spinning kernel | verify.cpp:5270 (window), 5435 (commit) | a driver-side serialization can block the caller for good; the tree already carries the precedent: "issue #31's thread dumps show the host stuck in that cudaMemcpyAsync on a driver lock for good" (generate.cpp:13456-13460) |

The GPU-side spin kernel that pairs with it is a stage-0 window: it rings `h_seq_` per layer and waits on
`h_flag_` (verify.cpp:3096-3105, 5330-5352). A commit graph contains no host-flag wait (capture_commit,
verify.cpp:2942-3080, is pure compute), so a commit can only hang behind a window, never on its own.

**Why it matches every observable.**

| observable | how |
|---|---|
| freeze with no error | every path in the cycle has no timeout; the 40 s verify bound is in the thread that is parked |
| engine stops sending helper windows | the pool is only asked from `service()`; no service, no requests. Helper then sits in begin-wait - exactly as logged |
| helper in begin-wait | same |
| 100 % busy at 29 W on CUDA0, card 1 idle | a resident spin kernel on stage 0's card; card 1's window is never launched because stage 0 never finishes |
| 29-244 token variance | which window is in flight when the parking call is issued, and whether that parity's previous window has already been served, is an interleaving race |
| first-leg-only | one shape was run (tg120k, cold cache); the later legs died on the harness bug, so the bound is untested, not proven |
| a1 clean | a1 has no `commit_live_` event gate, no second parity sharing a stream, no pipelined loop at all (the serial path uses `run()`'s own commit, verify.cpp:3917) |

**Unconfirmed static analysis:** I could not construct a *provable* interleaving that leaves the
`commit_live_` spin waiting on an incomplete event (every commit I traced is queued behind **its own
parity's** window, and by the time the host spins on that commit it has already served that window). The
hypothesis is ranked first because it is the only unbounded host wait in the path and because the GPU state
is a spin, not compute - not because I closed the proof.

**Discriminators (cheapest first).** See §6: E1 (`STRATA_WATCHDOG_S=45`) names the stage and the window in
one run, and its #267 release line splits H1 (a doorbell - "finished in N ms") from H2 (its own spin - "did not
finish within 5 s"); E0 (a `gdb -p` thread dump during the freeze) is the only thing that separates H1/H2 from
H3 and H5 - the 1 Hz /proc CPU-time fallback cannot, because a condvar or I/O wait (H3) also shows no CPU.

### H2. A kernel that never terminates: the freeze is *inside* the GPU, and the host is merely waiting on it

**Mechanism.** A window graph or the commit graph (GDN batched commit: `gdn_commit_layers`,
verify.cpp:2976-2990; or a window's doorbell/PCIe-wait kernel) enters a loop bound that a rare data
condition breaks (a routing-dependent count, a tail-skip boundary, an empty group). The kernel runs
forever; the host waits in `pl_commit_async`'s `cudaEventQuery` spin or a `cudaStreamSynchronize`, so
again nothing bounded runs. The host is not in the loop, so no 40 s check.

**Why it matches.** GPU 100 % at 29 W is *literally* a spinning kernel; the freeze point depends on the
token stream (data-dependent bound) which explains 29-244; the second card is idle because stage 1 waits
for the hand-off; a1 never runs a window/commit on the same stream pattern (its commit is not awaited on
the host) and is clean.

**Weaker point.** A pure infinite loop inside a window kernel should *also* be reachable in a1 (same window
kernels) - unless only the pipelined arming reaches that size/plan boundary (T from the chain, the
"empty plan" service call for a doomed window `v.service(skip ? nullptr : &drive_pool_split, ...)`,
generate.cpp:22540-22552, or a 1-token window).

**Discriminator.** Same E0/E1, and E1's #267 release line is the direct one. Additionally
`STRATA_PIPELINE_DOOM_SKIP=0` and `STRATA_PIPELINE_THETA=1.01` isolate the empty-plan and the
speculation-boundary cases (E3; there is no `--spec 1` control on this pin - see §6).

### H3. The host is parked inside `service()` itself, past the timeout check

**Mechanism.** `service()` checks the 40 s bound at the top of its while loop, then calls
`pool(user, ...)` (verify.cpp:5347) and `gather_ple()` (lambda at 5298-5306, called at 5309 and 5365). A block inside either (a
condition-variable wait in the expert pool, a swap admission waiting for RAM, a PLE row read on the file
tier) is invisible to the bound: the check is behind it.

**Why it matches.** GPU 100 % at 29 W (the kernel waits for the flag service has not raised yet); no log;
no timeout; variance from pool/IO timing. It also survives a2 (no helper).

**Against.** The same pool and the same PLE gather run in a1 and never wedge; nothing in the evidence
points at RAM pressure (a1 was the memory-poorest arm and was clean). Ranked third.

**Discriminator.** E1 (the stall report prints `diag_pool_fn` - the pool's queue/workers - and the
pipeline state; a pool block shows as `pipelined loop: N iterations` frozen with a window IN FLIGHT and
`served k/total` stuck mid-window).

### H4. Helper window-slot accounting leak (explains a0b/a0/a3 only, not a2)

**Mechanism.** `free_window_slot()` returns -1 when both `kMaxWindowSlots` slots are `used || parked_ok`
(expert_helper_socket.cpp:461-468); a claim that never frees leaves the next window claim waiting. Stage 4
(2/3, 3/3) added exactly this bookkeeping (b4602a0674, d5e993f2c0), and the doomed/undone window is the
kind of window that could fail to release a claim.

**Against - decisive.** a2 stalls with the helper tier detached and 0 windows served; and the engine's
reply read has a logging deadline that never fires, and the helper is in begin-wait, i.e. it received
every begin the engine sent. So the leak cannot be the cause of these five stalls. It stays on the list
only because it would reproduce the *same* surface (silent freeze, helper waiting) in a future armed run.

**Discriminator.** `STRATA_HELPER_PIPELINE_WINDOWS=1` with the window channel *disabled* at the client
(no window socket, keep `--expert-helper-socket`) - but this alone cannot fix a2-type stalls, so it is not
the first experiment.

### H5. Orphaned in-flight window (loop bookkeeping hole)

**Mechanism.** A `PW` with `fl==true` is dropped from the loop's tracking (`B = PW{}` at 22996 and
23010, `A = nA` at 23024), so no `pump0` ever services it. The window spins, and the 40 s bound never runs
because it is checked only from `pump0`. GPU state and silence match exactly.

**Against.** I traced every drop: all keep launched windows in `A`, `B` or `D` (the "B is D now (or
dropped)" comment at 23008 and the `doomed/D` machinery are sound on paper). **Unconfirmed static
analysis** - the report of one run (E1) either shows a verifier `IN FLIGHT` with `iters` racing (orphan)
or is idle with `iters` frozen (parked host), which separates H5 from H1 immediately.

---

## 5. Ruled out (with the reason)

| candidate | reason |
|---|---|
| drafter placement / STRATA_MTP_STAGE0 | a0 (last card) and a0b (first card) both stall |
| helper channel count | a3 (one channel) stalls |
| helper attachment / the 3080 | a2 (detached, 0 rows) stalls |
| VRAM headroom / paging (#2065 style) | a1 was the *poorest* arm **after loading** (CUDA1 **142 MiB** free, elog:80) and is clean, while a2 (448 MiB, elog:76), a0b (448 MiB, elog:981) and a3 (448 MiB, elog:84) all stalled; a0 had 228 MiB (elog:86). The "12.25 GiB free" is the **pre-load** plan, not the loaded state, and it is not even uniform: a2/a0b/a0/a3 print 12.25 GiB, while a1 and a0 print **11.43 GiB** for their own plans (a1 elog:43, a0 elog:46 "room for experts 10.74"). So paging cannot be the trigger - though those elogs' own "LOW: ... a full card can stall a request" line shows the margin is real |
| graph capture on a full card | `pl_prepare` ran to completion before the first window launch in every arm (a1 10 capture lines = 2 verifiers x 5 sizes; the windows arms 20 per generation, a0b 40 over two; all "upload no error, sync no error") |
| the MTP chain / drafter lane as such | chain graphs are windows-only (mtp.cpp:1947-2032) but a1's drafter does the same heavy lifting; and a0 hangs a card the chain never touches |
| the helper protocol | see §3.2 |
| disk / swap | no file-tier activity in the stalled window's sampler neighbourhood; the freeze is instantaneous with the counter flat |
| the pin, the tuple, the model | identical in a1 |

---

## 6. The measurements that settle it (cheapest first)

| # | measurement | cost | what it decides |
|---|---|---|---|
| **E0** | During a stall (engine alive, request open): `gdb -p <engine_pid> -batch -ex "thread apply all bt"`. The cheap fallback is a 1 Hz sample of `/proc/<engine_pid>/stat` utime+stime, but it only separates "the host is busy in our loop" from "the host is waiting at all": a condvar or I/O wait (H3) and a CUDA wait (H1/H2) both show **no** CPU | ~0 GPU time, 1 boot | **Only the backtrace separates H1/H2 from H3.** Host in a CUDA symbol (`cudaGraphLaunch`/`cudaEventQuery`/`cudaStreamSynchronize`) → H1/H2. Host in the pool/PLE/condvar → H3. Host burning a core in `generate.cpp` decode symbols → H5. The /proc sample alone can only rule H5 in or out |
| **E1** | Re-run one stalled arm (a2 is the cleanest: no helper dependency) with `STRATA_WATCHDOG_S=45` and `STRATA_WATCHDOG_IO_S=0` | one prefill (~210 s) + 50 s | the engine itself prints `stall report` → `pipelined loop: N iterations; A seq .. [R-L-F-C-S-V] B [..] D [..]; chain kind k live l; doomed d ending e` + **per verifier** `stage 0 even: IN FLIGHT T=.. pos .. served k/total; GPU rang R, flags served F A a B b; window event done/PENDING, commit event done/PENDING (commit launched 1)` + the pool diag, twice 2 s apart (generate.cpp:1992-2010, verify.cpp:5161-5172). This *names the exact wait*. It also splits **H1 from H2 for free**: on the way out the engine calls `release_gpu_waits` (through `release_live_verifiers`) and prints "strata: released the verify window's GPU waits (#267): the GPU finished in N ms" or "did not finish within 5 s" (verify.cpp:556-568). "**finished in N ms**" after the release means the kernel was only waiting for our doorbell (**H1**); "**did not finish within 5 s**" means it spins on its own (**H2**) |
| **E2** | same run + `STRATA_PIPELINE_DEBUG=1 STRATA_PIPELINE_LOG=1` | free (same boot) | per-window lines survive the kill: the last verdict says whether the freeze follows an ON path, a rollback (`doomed`) or a gated B. Also arms every knob below (they are inert without DEBUG) |
| **E3** | one boot each, in this order: `STRATA_PIPELINE_SNAP_OVERLAP=0`, `STRATA_PIPELINE_PRESTAGE=0`, `STRATA_PIPELINE_THETA=1.01` (no speculative B at all), `STRATA_PIPELINE_DOOM_SKIP=0` | 4 boots (~25 min) | bisects the windows machinery: snapshot side-stream vs prestage vs speculation/rollback vs the doom skip |
| **E5** | `STRATA_SPEC_WATCH=<s>` (ungated - not behind STRATA_PIPELINE_DEBUG; generate.cpp:25597-25620, getenv at :25599). The arms do not set it | free with E1 | a second, independent stall reporter: it prints "strata generate: no progress for N s (...)", the stall report and the #267 release line, then aborts - so it survives even if the 900 s watchdog and the pipeline knobs are both wrong |

Note for whoever re-runs: `STRATA_PIPELINE_TRACE=<file>` **cannot** help here - the trace is accumulated in
memory and written only after `pl_drain()` (the drain at generate.cpp:23031, the write at 23042-23046), so
a killed engine loses it. `STRATA_DECODE_JOBS_TRACE=1` (ungated, getenv at 22382) prints per decoded window and
survives.

**There is no chain-free windows mode on this pin** (this was E4, dropped because it cannot run), so a
`--spec 1` (or no-`--mtp`) control is not usable:
generate.cpp:6531 turns the flag off ("it needs the MTP drafter (--mtp, --spec)") and :6540 zeroes
`o.pipeline_windows`, so that boot would quietly serve the **serial** loop and a "no stall" outcome would be
misread as evidence. The closest control is E3's `STRATA_PIPELINE_THETA=1.01` with
`STRATA_PIPELINE_PRESTAGE=0`: both parities, both verifiers and both streams stay, and only the speculative B
window stops launching (the gate at generate.cpp:22870).

---

## 7. Which hypothesis I would bet on, and why

**H1 - a host/device stand-off on stage 0, entered through the pipeline's own unbounded wait, with
`Verifier::pl_commit_async`'s previous-commit event spin (verify.cpp:5426-5430) as the single most likely
parking site.**

Why: the measured end state is not "slow", it is *stage 0 resident and spinning at ~29 W with the memory
clock held at its 800 MHz level while card 1 is untouched* - which is only produced by a window graph whose
doorbell nobody raises, or by a kernel that never terminates. The 40 s verify bound proves the host was not polling that window, and the 900 s watchdog
setting proves the silence is a harness artefact rather than evidence of a clean block. Of the unbounded
host calls in the decode loop, the commit-event spin is the only one that is (a) windows-only, (b) issued
by design while its own parity's previous commit is still in flight - and that commit sits behind that same
parity's previous window on the shared stream (generate.cpp:22856-22890, verify.cpp:5421-5430) - and (c) able
to keep the loop from ever servicing a window it has not retired. The residual risk in this bet is honest and
specific: I could not prove an interleaving in which the awaited commit event is itself behind an unretired
window of its own parity, so H2 (a kernel that never terminates) is nearly as likely - and H1 versus H2 is
exactly what E1's #267 release line decides, while E0 decides H1/H2 against H3/H5.

Whatever the winner, the defect is *contained*: `--pipeline-windows` is absent from prod, prod is on the
champion (6e2b48f4, no `--mtp`, no `--pipeline-windows`), and the feature is an opt-in armed path behind
STRATA_HELPER_PIPELINE_WINDOWS. Nothing here argues for a change to a default.
