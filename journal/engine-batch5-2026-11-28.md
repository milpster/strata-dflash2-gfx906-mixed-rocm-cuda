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

## Pins

`generate.cpp` `DecTimer` declaration `:22864`, verify mark `:23181`, kv mark `:23235`, host mark
`:23307`, draft mark `:23355`, print `:23630`; header `include/strata/program/decode_timing.hpp:22`.
