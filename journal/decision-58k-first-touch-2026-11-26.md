# Decision sheet: the 58k first-touch fault — 2026-11-26

One page, so this can be settled without re-reading the night. Every number is from the engine logs
in `bench/ab-v0210/rpcprof/out/port-ab-20261123/logs/`.

## What is established

| fact | evidence |
|---|---|
| The fault is **a cold 58k read at any position in a boot** — and five boots faulted with no read at all | 10 of 12 faulted boots had **no** completed request before the fault and the other 2 hit the boot's first 58k after only 144k, but the prime repeats then faulted a boot's **second** cold read after a clean cold prime. Across every cold 58k read attempted, 10 of 55 faulted, 18 % (Wilson 95 % 10-30 %); the 29 warm 58k repeats never faulted. The rate rises by position - 6 in 42, 1 in 8, 1 in 3, 2 in 2 - but positions 3 and 4 rest on the three diagnostic catch boots alone, with n = 3 and 2. The fault does not need a read in flight: five boots faulted inside the engine's own `strata verify` self-test before any request existed, so the per-read rate describes reads, not boot risk |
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
| **B** | **Prime with a seed-varied corpus** (a same-seed corpus is warm and useless): serve one
throw-away cold 58k read, then the measured leg | +1 cold 58k read per boot (~4 min) | **REFUTED 2026-11-26, n=4**: three boots were clean pairs, then the fourth faulted on the **second** cold read after its prime had already come through cold and clean (`0 reused`). A prime cannot absorb a risk that attaches to every cold read |
| **C** | **Extend the env harness-wide** | re-pins all 87 configs | **bad.** It buys no measured 58k benefit (above) and it invalidates the byte-identical invariant every completed window's evidence relies on |
| **D** | **Chase the mechanism** — the env is not it; the shape is | open-ended engine work | neutral; worth doing eventually, not to unblock measurement |

## Why D2 is not worth the GPU time (settled 2026-11-26, no operator call needed)

D2 asks whether the seed-1729 word stream faults more than other content at the same 58k size. The
measured rate is what decides its cost. Across every cold 58k read attempted, 10 of 55 faulted,
18 % (Wilson 95 % 10-30 %); the 29 warm 58k repeats never faulted. The rate rises by position - 6 in
42, 1 in 8, 1 in 3, 2 in 2 - but positions 3 and 4 rest on the three diagnostic catch boots alone,
with n = 3 and 2. (172 judge lines of other lengths were excluded: 2,057-2,170 ×65, 8,032 ×12, the
59,989 prompt ×13, 143,893/144,423 ×82, plus `W5-A-dec-r4`, whose fault was mid-prefill at
checkpoint 131072 inside a 144k read.)

**The fault does not need a read in flight:** five boots faulted inside the engine's own
`strata verify` self-test before any request existed, so the per-read rate describes reads, not boot
risk. All five faulted between two `captured the N-token window` lines with 0 judge lines and no leg
fired: `W3-A-pp-r0`, `W3t-B-pp-r1`, `W3t-B-pp-r2`, `W7-B-dec-r0` and `W8-A-pp-r2` b0, and
they are excluded from the 10-in-55 rate. `W8-A-pp-r2` b0 is the boot an earlier table wrongly
counted as a read.

**The expected-fault column below was computed at the then-measured 11 % rate, and the table is
retained as history.**

| cold reads per arm | expected faults, seed-1729 / others | Fisher p | wall time |
|---|---|---|---|
| 10 | 1.1 / 0 | 0.50 | ~2.3 h |
| 20 | 2.2 / 0 | 0.24 | ~4.5 h |
| 40 | 4.4 / 0 | 0.06 | ~9.0 h |
| 60 | 6.6 / 0 | 0.01 | ~13.5 h |

**What the measured 18 % changes, qualitatively:** at the same read count the expected faults rise
proportionally, so a decisive comparison would need **fewer** reads per arm than this table implies —
and its p-values move with the rate as well. The exact figure is **not** stated here: it must be
recomputed before any D2 run is authorised, and neither the "~13.5 h" below nor the table's p-values
should be quoted as current.

**~13.5 hours of GPU for a decisive answer** at the table's 11 % basis (pending recomputation at the
measured 18 %), and a merely suggestive one still costs ~9 h — against option A, which costs
nothing. The hypothesis is also weak a priori: both corpora are random 9-word
lines drawn from the same word list, so seed 1729 has no structural property the others lack, and
the case for it rests only on "pp239k is the corpus that has always been used".

**So A is the answer, and there is no fork to hand over.** D2's machinery is committed and costs
nothing to keep, but it should only be run if the fault later shows content sensitivity — for
example if a fault ever lands on a non-pp239k corpus.

## Recommendation

**A is the answer. B is refuted by counterexample, D2 is costed out, C stays rejected, and the
mechanism is now located rather than hunted.**

**A** costs nothing and is honest: budget a spare rep per 58k arm. **B** is refuted, not merely
unproven - across four boots its three clean prime/measured pairs were followed by a fault on the
second cold read of a boot whose prime had already succeeded, so a prime cannot absorb a risk that
attaches to every cold read. **D2** needs ~13.5 h of GPU for a decisive answer on its 11 % basis —
fewer reads would be needed at the measured 18 %, so the costing is pending recomputation (above) —
and should run only if a fault ever lands on a corpus other than `pp239k`. **C** stays rejected.

### Update 2026-11-26 15:40 - the fault is located

Three diagnostic boots caught it in the act (details: `journal/fault-cause-2026-11-26.md`):

* every faulting address is **inside the engine's own 32 GiB RAM-pool mapping** (`pool_bytes=`
  `34359738368` exactly), at 14.3 / 21.7 / ~21.5 GiB into it;
* at fault time that mapping is **Rss 32.00 GiB, Locked 32 GiB, AnonHuge 30.58 GiB, VmSwap 0** -
  the pages are present and unevictable, so this is not the kernel taking them;
* the pool store carries **no GPU registration at all**, so it is not a registration gap: the GPU
  is dereferencing host memory that should only ever have been a copy *source*;
* the trigger is **positional/cumulative** - runs faulted on the 4th, 4th and 3rd cold read of a
  boot, and changing the seed order moved the fault earlier, so it is not the prompt.

**Practical consequence for planning:** the risk rises with position, but positions 3-4 rest on
only five reads (n = 3 and 2), so the rise past the second read is not measured. Batch a window at
2-3 cold reads per boot and treat any 3rd or 4th read as uncertain; expect a re-boot for anything
longer. This is a batching rule, not a measured safe count. An env-gated pointer guard is being built to name the call site that
hands the GPU a pool address.

## What is already in place for either choice

- `W8` exists: 58k TG at a 2,048 cap, both arms, pinned, with `HSA_USERPTR_FOR_PAGED_MEM=0` as a
  declared env. It produced A 1,201 @ 24.7–24.8 tok/s and B 1,536 @ 27.8–27.9 at 58k prefill
  ~245 tok/s, and its two clean arms differ by ~2 % on prefill and ~12 % on TG.
- `w_knobs.sh` drives W6, W7 and W8, and `--check` decides each window's own criterion.
- A void boot is always named: `leg exited 1`, then `LEG INVALID … no readable leg record`, then the
  window exits non-zero. Nothing is silently counted.
