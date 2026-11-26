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
| **B** | **Prime with a seed-varied corpus** (a same-seed corpus is warm and useless): serve one throw-away cold 58k read, then the measured leg | +1 cold 58k read per boot (~4 min) | **viable, tested n=1**: with `seed=1730` the prime was genuinely cold (`58400 tokens = 0 reused`, 235,575 ms) and the measured `pp239k` read was cold too (`58423 tokens = 0 reused`, 292,168 ms), both fault-free in one boot. Against a 14 % per-boot rate that is consistent with priming, not proof of it — it needs several boots |
| **C** | **Extend the env harness-wide** | re-pins all 87 configs | **bad.** It buys no measured 58k benefit (above) and it invalidates the byte-identical invariant every completed window's evidence relies on |
| **D** | **Chase the mechanism** — the env is not it; the shape is | open-ended engine work | neutral; worth doing eventually, not to unblock measurement |

## Why D2 is not worth the GPU time (settled 2026-11-26, no operator call needed)

D2 asks whether the seed-1729 word stream faults more than other content at the same 58k size. The
measured rate is what decides its cost. Across every cold 58k read attempted tonight the rate is
**3 faults in 16 reads ≈ 19 %** (Wilson 95 % 7–43 %), so a two-arm comparison needs this many reads to reach a verdict:

| cold reads per arm | expected faults, seed-1729 / others | Fisher p | wall time |
|---|---|---|---|
| 10 | 1.1 / 0 | 0.50 | ~2.3 h |
| 20 | 2.2 / 0 | 0.24 | ~4.5 h |
| 40 | 4.4 / 0 | 0.06 | ~9.0 h |
| 60 | 6.6 / 0 | 0.01 | ~13.5 h |

**~13.5 hours of GPU for a decisive answer**, and a merely suggestive one still costs ~9 h — against
option A, which costs nothing. The hypothesis is also weak a priori: both corpora are random 9-word
lines drawn from the same word list, so seed 1729 has no structural property the others lack, and
the case for it rests only on "pp239k is the corpus that has always been used".

**So A is the answer, and there is no fork to hand over.** D2's machinery is committed and costs
nothing to keep, but it should only be run if the fault later shows content sensitivity — for
example if a fault ever lands on a non-pp239k corpus.

## Recommendation

**B is back on the table (tested n=1); A is the no-work default; D2 explains the fault; C stays rejected.**

Reasoning, briefly: **B** now has one clean boot behind it — a genuinely cold seed-varied 58k prime
followed by a cold measured read, both fault-free — which is the mechanism that could remove the
fault rather than budget for it; it needs a few more boots before anyone relies on it. **A** costs
nothing and is honest, and remains the fallback for any window that must run today. **D2** is now
implemented (`build_paired_prompt(seed=...)`, default frozen at 1729, all five corpora byte-identical)
and is what makes B possible at all. **C** stays rejected: no measured 58k benefit, and it would
invalidate every existing pin.

## What is already in place for either choice

- `W8` exists: 58k TG at a 2,048 cap, both arms, pinned, with `HSA_USERPTR_FOR_PAGED_MEM=0` as a
  declared env. It produced A 1,201 @ 24.7–24.8 tok/s and B 1,536 @ 27.8–27.9 at 58k prefill
  ~245 tok/s, and its two clean arms differ by ~2 % on prefill and ~12 % on TG.
- `w_knobs.sh` drives W6, W7 and W8, and `--check` decides each window's own criterion.
- A void boot is always named: `leg exited 1`, then `LEG INVALID … no readable leg record`, then the
  window exits non-zero. Nothing is silently counted.
