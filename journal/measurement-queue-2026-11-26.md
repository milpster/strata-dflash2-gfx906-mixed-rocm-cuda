# Measurement queue — 2026-11-26

Everything below needs the **GPU to itself**. Prod is currently UP on :8009 serving the local
swift-1.5 agent, so none of this can run until prod is down — and prod may only be taken down
**between** subagent turns, never while that agent is mid-turn.

## The two states, and what belongs in each

| state | what runs | why |
|---|---|---|
| **prod UP** (now) | the local swift-1.5 agent; read-only lanes; any code or document work | the local model needs :8009 |
| **prod DOWN** | the measurement windows below | the gate refuses a pre-boot window while a serving lane is alive, and the legs need the cards and the RAM |

Taking prod down: only the parent does it, only between turns. Bringing it back is the same
launcher (`launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh`, promoted tuple
`prod-config-port0218-userptr0.json`), and "back" means a real completion, not `/health`.

## Queue, in the order the dependencies allow

| # | Window | Runner | Needs | Answers |
|---|---|---|---|---|
| 1 | ttft3 with `STRATA_TRACE=1` | `bench/fault-va/w_ttft_trace.sh` (lane) | the contract capability from the same lane | which term the 6.9 s vs 3.6 s inter-turn gap sits in: drain, read, windows, sync, save, evict or rest |
| 2 | TG leg at `max_tokens 2048` | `bench/fault-va/w_tg2048.sh` (lane) | the contract capability from the same lane | **the first legitimate TG rate on this box** — every existing decode figure is under the 1,000-token floor |
| 3 | 58k fault re-check, both arms | needs the `HSA_USERPTR` decision first | operator answer | whether the harness should run the memory path prod runs; also W3s' first claim leg |
| 4 | 144k noise floor, interleaved | `bench/fault-va/w_noise144k.sh` (lane) | nothing beyond a clean box | whether **any** engine delta exists at 144k, with swap held constant |
| 5 | B short boots (pp2k/pp8k/ttft3 → n=3) | `bench/fault-va/w_short_b.sh` (lane) | nothing | whether the +13.6…15.7 % short-shape lead survives a second and third boot |
| 6 | `STRATA_EXPERT_I8=0` on B | a knob leg | a declared env pair | the kernel half of the short-shape lead |
| 7 | `--no-trim-stage-weights` on B at 144k | a knob leg | a declared flag | the residency half |
| 8 | helper swap | pending the feasibility finding | a compatible helper binary | the last unseparated axis in the A-vs-B pair |

## What each item is allowed to claim

- **1** names a term; it is a mechanism, not a rate. One pair of boots.
- **2** is the only item that can produce a TG number, and it must clear 1,000 generated tokens
  or it reports nothing.
- **4** and **5** are the only items that can decide an arm difference; at 3 v 3 the minimum
  exact two-sided p is 0.10, so even then the result is descriptive.
- **6**, **7** and **8** isolate axes; each is one or two boots.

## Before every window

1. `./bench/fault-va/w4_preflight.sh` must print READY (no serving lane, port free, VRAM
   released, disk ≥ 40 GiB, gate OPEN).
2. Prod must be **down**, with no supervisor alive: `ps -eo args= | awk '/rpcw-hip\/strata/ &&
   $2=="--serve"'` empty.
3. VRAM must have dropped below ~2 GB before the first boot, or the engine sees one GPU and
   refuses the layer split.
4. Every leg reports `max_swap_used_mib` beside its rate. A leg more than ~2 GiB away from the
   run's first leg is OUT-OF-BAND and is not pooled.


## Two windows the runners need, and why they must be declared

The noise-floor and short-B runners default to window ids that do not exist yet (`W5` and
`W2b`), and they refuse (exit 3) rather than booting into a window with the wrong shape set.
Refusing is correct; the windows are the missing piece. This is the specification to implement,
not a guess:

| window | group / shapes | boots | why it must be its own window |
|---|---|---|---|
| **W5** (144k noise floor) | one group, **`dec144k` only** | 4–5 claim boots per arm, interleaved A B B A … | `W2` cannot serve: its claim rows carry `pp2k/pp8k/ttft3`, and the noise runner measures exactly `[dec144k]`. Reusing `W2` would boot a short-shape pair and mislabel it as a 144k noise sample |
| **W2b** (B short-shape continuation) | `sht` group, `pp2k/pp8k/ttft3` | B r3, r4 and A r3, r4 (B is short by one, not two: `W2-B-sht-r1` is the dead boot) | `W2`'s claims are r1/r2 and are frozen evidence; a continuation must add `r3/r4` under its own window so the pooling is explicit and the frozen window is untouched |

Both must leave every existing window byte-identical: same additive-only rule that `W2t`/`W3t`
followed, verified by re-deriving the six representative configs (W2 A/B dec, W2 A sht, W4 A/B
dec, W3s B spans) and comparing to the pinned files.

### The dead B slot, precisely

`W2-B-sht-r1` records `engine exited` and never wrote pp8k or ttft3; `W2-B-sht-r2` is the valid
B short boot. So B needs **two** replacement boots, not three, and the continuation order must
not reuse the dead key.

### ttft3 will stay a NOTE, and that is the honest outcome

Every `ttft3` record in `W2` carries `engine_sha256: None`. The harness treats that as
"informational only — a weaker record, not a failed one" (`engine_identity_problems`,
`port_ab_legs.py:757-759`), so those legs cannot be pooled into a claim sample. Unless the new
boots write an engine sha for ttft3, the short-B continuation can produce a `pp2k` and a `pp8k`
delta and only a NOTE for ttft3. That is worth having, but nobody should expect the ttft3 figure
to graduate from NOTE in this pass.


## The arena test's mechanism, verified end to end (no GPU needed)

`w_arena.sh` is only worth a boot if the exported value actually reaches the engine child. The
chain, checked in source:

| hop | what happens | verdict |
|---|---|---|
| `w_arena.sh` exports `MALLOC_ARENA_MAX=8` | before the boot | — |
| `port_ab_boot.sh:70` | `env -u CUDA_VISIBLE_DEVICES -u STRATA_ARENA_MMAP -u GPU_PINNED_MIN_XFER_SIZE -u HSA_USERPTR_FOR_PAGED_MEM -u LD_PRELOAD` | **`MALLOC_ARENA_MAX` is not stripped** — it survives |
| server process | inherits the exported value | — |
| `childenv.arena_env()` | sets `2` **only when the key is absent** (`if ARENA_VAR not in target`) | an explicit `8` is kept |
| engine child | inherits the server's environment | gets `8` |

So the test is a real test and not a placebo. `w_arena.sh` also reads
`/proc/<engine pid>/environ` after the boot and refuses to trust the number if the value is not
what it exported — because a placebo that measures cleanly is worse than no test.

## The knob legs need two more windows, and the same declared-rule treatment

These are the last two ranked actions without a home. Both are one declared difference on arm B,
and both need a pass criterion that cannot be faked:

| window | declared difference | shapes | pass criterion (must be checked, not assumed) |
|---|---|---|---|
| **W6** (kernel axis) | env `STRATA_EXPERT_I8=0` | `pp2k`, `pp8k`, `dec144k` | the boot line `prompt kernels: … 48 of 48 layers on the int8 kernels` must **change or disappear**; if it still says 48 of 48, the knob did not bind and the leg is void |
| **W7** (residency axis) | flag `--no-trim-stage-weights` | `dec144k` | the dense-matrix count must move off B's 188 / 1,474.17 MiB toward A's 301 / 2,331.54 MiB; if it does not, the flag did not bind |

Without those two checks a null result is indistinguishable from a knob that never applied — the
same trap as the mmq `built=` flag, which looked like a difference and was a compile-time constant.

## Known trap, paid for twice

Do not test liveness with `kill -0` on a process owned by another user: it returns EPERM, which
reads as "gone". Use `ps -p <pid>`. And never `pgrep -f` a pattern that appears in your own
command line.
