# Decision sheet: the 58k first-touch fault — 2026-11-26

One page, so this can be settled without re-reading the night. Every number is from the engine logs
in `bench/ab-v0210/rpcprof/out/port-ab-20261123/logs/`.

## What is established

| fact | evidence |
|---|---|
| The fault is a **boot's first large prefill**, not steady state | 10 of 12 faulted boots had **no** completed request before the fault; the other 2 hit the boot's first 58k after only 144k |
| Steady state is nearly clean | **2 faults in 213 completed requests = 0.9 %** |
| It is a **shape** effect, not an env effect | 58k: 21 % (19 boots, no env) and 33 % (6 boots, with env). Other shapes: **4 %** (51 boots) |
| The production env does **not** measurably help at 58k | 2/6 with it against 4/19 without; p ≈ 0.6, point estimate in the wrong direction |
| It is not one bad card | faults name `GPU node-1` and `node-2` |

**Consequence for measurement:** at 58k expect roughly **one void boot in three to five**. Each void
boot costs its full boot+leg time (~2 min at 144k, ~6 min at 58k) and is already reported by name
(`LEG INVALID … no readable leg record`, and the window exits non-zero).

## The options

| # | option | what it costs | effect on sample validity |
|---|---|---|---|
| **A** | **Accept it and budget for it** — declare one spare rep per arm on 58k windows | nothing to build; a 6-boot window becomes 8 | **clean.** Void boots are void, never quietly retried. The only change is planned cost |
| **B** | ~~Prime at the leg's own size~~ **withdrawn 2026-11-26** | **it cannot work**: a prime from the same corpus is necessarily **warm** (58,932 of 58,951 tokens reused — the generator emits one word stream per byte size), so it never performs the cold first read it was meant to absorb | n/a — a real prime needs a different word stream, i.e. a new generator seed and a new window (D2) | (`b58_loop.sh`, one engine pid, 63 min), which is precisely "the second read of a size is safe". The prime must match the leg's size — a warmup at another size does not protect it, as W3s showed |
| **C** | **Extend the env harness-wide** | re-pins all 87 configs | **bad.** It buys no measured 58k benefit (above) and it invalidates the byte-identical invariant every completed window's evidence relies on |
| **D** | **Chase the mechanism** — the env is not it; the shape is | open-ended engine work | neutral; worth doing eventually, not to unblock measurement |

## Recommendation

**A now, D2 if you want the fault explained, C not at all. B is withdrawn.**

Reasoning, briefly: **A** costs nothing, is honest, and needs no new work — a void boot is void and
the only change is planned cost. **B** was the attractive mechanism and the run of 2026-11-26 killed
it: a prime from the same corpus is warm by construction, so it cannot absorb a cold first read.
**D2** — a corpus with a genuinely different word stream, so a real prime or a clean size-vs-corpus
test becomes possible — is the only route that could both explain and remove the fault; it is a new
window plus a seed parameter, not a research project. **C** stays rejected: no measured 58k benefit,
and it would invalidate every existing pin.

## What is already in place for either choice

- `W8` exists: 58k TG at a 2,048 cap, both arms, pinned, with `HSA_USERPTR_FOR_PAGED_MEM=0` as a
  declared env. It produced A 1,201 @ 24.7–24.8 tok/s and B 1,536 @ 27.8–27.9 at 58k prefill
  ~245 tok/s, and its two clean arms differ by ~2 % on prefill and ~12 % on TG.
- `w_knobs.sh` drives W6, W7 and W8, and `--check` decides each window's own criterion.
- A void boot is always named: `leg exited 1`, then `LEG INVALID … no readable leg record`, then the
  window exits non-zero. Nothing is silently counted.
