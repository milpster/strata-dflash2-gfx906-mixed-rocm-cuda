# xfer-threshold trial: the tuple cannot boot (enumeration, not the fault) — 2026-11-24 23:4x

Task (parent): test whether `GPU_PINNED_MIN_XFER_SIZE=1000000` stops the recurring
`[mmhub0]` amdgpu no-retry permission fault, via `prod-config-port0218-xfer.json`.
Hypothesis: the pool copies 2.54 MiB pageable blobs; ROCclr pin-in-place for pageable
sources >= 1 MiB (`src/program/generate.cpp:3783-3786`); raising the threshold above the
blob makes ROCclr stage through its own pinned buffers instead of pinning our pool pages.

## Result: the test could not be run. The value breaks device enumeration.

Not a fault result, and not a VRAM-contention result: cards were free (21.9 MB used on
cards 0+1) for every reading below.

| reading | how | result |
|---|---|---|
| `hipGetDeviceCount()` unset | ctypes on `libamdhip64.so.6` | rc=0, **count=2** |
| " " `=0` | " | rc=0, **count=2** |
| " " `=1` | " | rc=0, **count=2** |
| " " `=65536` | " | **rc=100 (hipErrorNoDevice), count=0** |
| " " `=1000000` | " | **rc=100, count=0** |

Engine boot with the exact xfer argv (`bench/fault-va/out/enum_probe.sh`):

| value | outcome |
|---|---|
| unset | `layer split across 2 GPUs (split 30)` -> `READY 262144` |
| 0 | 2 GPUs -> READY |
| 1 | 2 GPUs -> READY |
| 65536 | exit 2, `parking does not support a layer split on one GPU` |
| 2662401 (blob+1) | exit 2, same |
| 3000000 | exit 2, same |
| 100000000 | exit 2, same |
| 1000000 (as specified) | exit 2, same |

## Why this is decisive

The guard at `generate.cpp:4625-4630` fires when `split_devs.size()==1 && split_devs[0]==0`,
and `split_devs` is built from `cudaGetDeviceCount()` at `:4602-4607`. So the abort text is
a reading of `n_dev==1`, and the ctypes numbers show the runtime report is `0` (rc=100) —
the guard sees one card because enumeration failed.

**The threshold cannot be set above the blob without breaking enumeration.** Any value the
mechanism needs (>= 2,662,400 B) is inside the broken regime, which starts at 65536. So the
hypothesis as written is untestable on this ROCm 6.1.0 + xnack-6.1.0 runtime, not merely
unpromising.

This independently reproduces the repo's own 2026-11-20 finding, in
`bench/ab-v0210/rpcprof/out/arena54-boot-diagnosis-20261120/diagnosis.md`: `pin-only`
(no ARENA_MMAP) "REPRODUCED", i.e. the same abort. That journal's note "the knob is a perf
wash (49.06 vs 49.16 ms/window)" is unchanged by tonight's work.

The engine `setenv` at `generate.cpp:3786` is `overwrite=0`, so an explicit
`GPU_PINNED_MIN_XFER_SIZE=0` wins — that is the existing workaround when ARENA_MMAP forces
the knob (commit f0b075e7a3).

## Consequence for the fault question

The variable reached the engine only in the sense that it is in the config `env`; `server.py`
re-applies the config `env` block to the child (`serve/server.py:3901-3902`), which is why the
launcher's `env -u GPU_PINNED_MIN_XFER_SIZE` (`launch-prod-...-mixed.sh:135`) does not cancel
it. But no engine survived long enough to hold it, so there is no fault-arm data at all.

**Sibling knob, verified available as a different experiment (not run unasked):**
`HSA_USERPTR_FOR_PAGED_MEM=0` disables the pageable -> userptr conversion, i.e. attacks the
pin-in-place path itself rather than its size threshold. Measured: preserves 2 GPUs and
reaches `READY 262144` at both 0 and 1. It is a different key than the one assigned.

## Housekeeping

- A leftover supervisor from an earlier attempt at this same test was found flapping
  (generation 8, "helper, server exited", cycles from 23:40, all gens dying at the same
  guard). Stopped with `bash stop-prod.sh` -> "0 strata prod processes remain".
- Prod **restored** on the promoted tuple (`prod-config-port0218-nohuge.json`), engine pid
  `4027849`, `0.2.18 nohuge` binary, supervisor generation 1 `attached`, health ok,
  and a real completion served (92 tokens, finish=stop).
  Engine environ: `STRATA_POOL_NOHUGEPAGE=1`, `GPU_PINNED_MIN_XFER_SIZE` absent (correct
  for the promoted tuple).
- The short probe generations after boot (12/92/460 tokens) are **not** tg rates: under the
  >= 1000-token rule they are context only.

## Files

| file | what |
|---|---|
| `bench/fault-va/out/enum_probe.sh` | boots the xfer argv with one env value varied; prints the decisive lines |
| `bench/fault-va/out/hip_devcount.py` | `hipGetDeviceCount()` for the current environment |
| `bench/fault-va/out/logs/enum-probe-<value>.log` | per-arm engine logs |
| `bench/fault-va/out/logs/prod-restore-2352.log` | restore boot log |

## Not done

No soak, no fault arm, no sampler, no window harness touched, no commit, no push. The
40-minute window was not spent because the tuple cannot reach serving.
