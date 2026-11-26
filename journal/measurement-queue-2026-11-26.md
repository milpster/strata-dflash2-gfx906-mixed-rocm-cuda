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

## Known trap, paid for twice

Do not test liveness with `kill -0` on a process owned by another user: it returns EPERM, which
reads as "gone". Use `ps -p <pid>`. And never `pgrep -f` a pattern that appears in your own
command line.
