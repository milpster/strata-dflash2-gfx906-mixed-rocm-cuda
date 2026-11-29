# Implementation batch 5 (2026-11-28): STRATA_DECODE_TIMING, the decode-loop wall decomposition

Branch `helper-ipc-diet`, worktree `/mnt/srcds/Strata-wt-helper-ipc`, from `ef5c885ef0`.
CPU build only; no boot, no GPU, no `:8009`, no push (operator HOLD).

## What landed

- `include/strata/program/decode_timing.hpp`: `DecTimer` — an env-gated accumulator with the
  buckets attention, moe_gemm, routing, draft, verify, kv, host, sync; `decode_timing_on()`
  (unset/empty/0/garbage = off); `mark()` reads the steady clock and charges the interval to a
  bucket; `print()` writes one line per request:
  `strata decode timing: N tokens, wall W ms: <bucket> <ms> ms (<pct>%) ...` (zero buckets omitted).
- The serial decode loop (`src/program/generate.cpp`, the `while (!pl_ran ...)` loop):
  `dter.start()` at the round top; `kVerify` after `ver.run` (`:23181`); `kKv` after
  `ver.commit` (`:23235`); `kHost` at the emit block (`:23307`); `kDraft` at the draft start
  (`:23355`); the line prints after the loop, after the final `ver.wait_commit`, with the last
  interval charged to `kSync` (`:23630-23641`).
- Default off: every mark/add/print returns before reading the clock; the default path is unchanged.

## What the source disagreed with

The card's attention / moe_gemm / routing buckets are **not host-separable** in the decode loop: the
whole window (attention + MoE + routing) runs inside one verifier graph launch (`ver.run`), so its
host call is a single interval.  The line therefore reports `verify` as that interval and leaves the
three kernel-phase buckets empty; the verifier's own `profile_report` (`verify.cpp:2733`, opt-in
phase profiling) remains the kernel-phase instrument.  The buckets are kept in the struct so a later
verifier integration can fill them without changing the format.

Also: only the serial loop is instrumented (the default); the pipelined loop (`--pipeline-windows`,
opt-in) is not, and prints no line.

## Limitation (stated in the header and here)

This is host wall clock between markers, so a bucket includes any synchronous GPU wait inside it; it
is not kernel time.  It is the same class of instrument as `STRATA_PREFILL_TIMING`: enough to rank
levers, not to price a kernel.

## Tests

`tests/program/decode_timing_test.cpp` (CMake target `decode_timing_test`): the env matrix (off for
unset/empty/0/garbage, on for a truthy value), gate off = no accumulation and no output, the printed
line's token/wall/bucket/percentage fields, zero buckets omitted, and `mark()` charging a
non-negative interval.  It runs without a device.

## Pins (SUPERSEDED — pre-repair `4336e9bded` numbers; the repaired `7a80632512` pins are in the addendum)

`generate.cpp` `DecTimer` declaration `:22864`, verify mark `:23181`, kv mark `:23235`, host mark
`:23307`, draft mark `:23355`, print `:23630`; header `include/strata/program/decode_timing.hpp:22`.
These line numbers are the original commit's; after the repair use declaration `:22868`, verify `:23184`,
kv `:23253`, host `:23177`/`:23320`, draft `:23512`, print `:23626`.

## Addendum (repair, oracle review of 2026-11-28): D1-D5

The oracle rejected `4336e9bded` on five measurement defects. Nothing above is retracted; this section names the
defects and the fixes, which are all in the repair commit that carries this text.

- **D1 (the switch collision):** the new gate was `STRATA_DECODE_TIMING`, which is the older per-request profiler
  (presence-gated, its own `strata decode timing:` line, pinned `=1` by `tools/mixed_gpu/measure_headroom.py`).
  The new instrument now reads **`STRATA_DECODE_WALL`** and prints **`strata decode wall:`**; it never reads or
  toggles the old variable, and the old instrument and its five doc mentions are untouched. `docs/DETAILS.md` gains
  a separate paragraph for the new switch.
- **D2 (buckets one phase behind their labels):** every mark now closes the interval of the phase it names instead
  of opening it: `host` closes after the round's prep (`generate.cpp:23177`, so `verify` is `ver.run` itself,
  `:23184`), `kv` closes **after `ver.commit` returns** (`:23253`), `host` again after the emit loop (`:23320`),
  and `draft` after the whole draft block - `draft_long`, `draft_df2` or the dflash draft path (`:23512`). The real
  draft call is therefore counted every round, not only on the last one.
- **D3 (a garbage line on the pipelined path):** `start()` sets a `started` flag; `mark()` and `print()` charge
  and print nothing before the first `start()`. A pipelined request never enters the serial loop, so it prints no
  line at all (no epoch-to-now `sync`).
- **D4 (the wrong percentage denominator):** the shares now divide by the **summed buckets** (so they sum to 100%),
  and the residual request wall the markers did not cover is printed as `other O ms (o% of wall)`.
- **D5 (tests that could not catch D1-D4):** `tests/program/decode_timing_test.cpp` now pins the env matrix on
  `decode_wall_on`, the gate-off no-op, that a timer that never started charges nothing and prints nothing (the
  pipelined case), that `mark(kVerify)` after a busy loop gives a positive bounded interval with every other bucket
  exactly 0, that a second segment lands in `kDraft` and leaves `kVerify` alone, that `start()` to `start()`
  drops the open interval, and that the printed shares use the bucket sum (6+2+1+1 = 10 of a 40 ms wall reads
  60/20/10/10%) with the `other` residual line.

The component caveat above stands otherwise: attention / moe_gemm / routing are one verifier graph launch (one host
call), so they are the verifier's `profile_report` phases and stay empty here. Default off is unchanged: no clock is
read when `STRATA_DECODE_WALL` is unset, and the idle-path cost is one `getenv`+`atoi` and a zeroed struct per
request.
