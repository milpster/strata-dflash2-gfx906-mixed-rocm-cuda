# Overnight measurement session — 2026-11-25 23:36 → 2026-11-26 12:30

Prod was brought up at 01:20 to serve a local swift-1.5 agent, then taken down at 01:51 between
that agent's turns. Everything below ran with prod down, on the promoted tuple's binaries, through
window-specific runners that each verify their boot's identity before firing a leg.

## What each window settled

| window | question | answer | verdict |
|---|---|---|---|
| **W4** rep-2 | engine vs server, cross-paired | A engine + B server 234.7 *(later re-read 249.9, see below)*; B engine + A server 285.8; both at swap 0 | `--check W4` **PASS**, claim-n 2/2 |
| **arena** | is the decode penalty the allocator? | `MALLOC_ARENA_MAX=8` recovers **~20–32 %** of the gap (26.4 / 22.2 / 26.3 against 25.5 / 21.1–21.8 / 24.9–25.6) | one contributor, **not** the cause |
| **W2t** | where does the inter-turn 3.5 s go? | the per-turn **batched conversation re-read**: A 6.16/6.07 s, B 2.76/2.66 s. Checkpoints 0–9 ms, windows ~100–200 ms | mechanism **identified** |
| **W3t** | can a TG rate clear the floor? | **yes** — warmup generated **1,536 tokens at 30.6 tok/s**. Both claim boots then hit the 58k XDMA fault | cap proven, claim sample lost |
| **W5** | is there any arm effect at 144k? | **no** — A 256.20 (spread 2.07 %), B 251.30 (1.27 %), delta −1.91 %, inside A's noise. All legs in a 1.9–2.2 GiB band | **settled: no arm effect** |
| **W2b** | does B's short-shape lead survive? | **yes** — ttft3 2 v 2: A 23.16 s vs B 15.66 s, **−32.40 %**, ranges 23.14–23.18 / 15.64–15.67 | **confirmed, equal counts** |
| **W6** | kernel axis | disabling B's int8 kernels (FP16 path) costs −6.5 % pp2k, −2.3 % pp8k, −7.5 % 144k | `--check W6` **PASS**, knob bound |
| **W7** | residency axis | giving B arm A's dense set (301/2,331 vs 188/1,474) costs **~11 %** at 144k | `--check W7` **PASS**, knob bound |

## The two findings that matter most

1. **No arm effect at 144k, and the absolute level is session state.** W5 held swap at 1.9–2.2 GiB,
   interleaved 4 claims per arm, and found −1.91 % against a 2.07 % within-arm spread. Both arms
   read ~20 % *below* W2's numbers while swapping *less*, so the 20 % is the box or the session, not
   memory and not the arm. Consequence: **W2's absolute rates are not comparable with tonight's.**

2. **B's advantage is real on everything a user feels, and the mechanism is the re-read.** TTFT
   −32.4 % at 2 v 2 with tight ranges; pp2k/pp8k faster in every leg; and W2t shows the TTFT gap is
   the per-turn batched re-read (A 2.2× slower on that one step). The remaining decode gap is ~10 %
   after the allocator is accounted for.

## Faults, and what they cost

| shape | attempts | faults |
|---|---|---|
| 144k prefill (dec144k) | ~30 legs across W4/W5/W6/W7/arena | **2** (`W7-B-dec-r0`, plus W4-A's earlier interrupted attempt) |
| 58k spans / 58k TG | 7 | **4** (`W3s-A r1`, `W3s-B r0`, `W3t r1`, `W3t r2`) |
| 2k / 8k short | ~14 | **1** (`W2b-B-r1`, a GPU reset: `ring page1 timeout`) |

All are the same XDMA permission fault, and **the promoted fix was not in force**: `port_ab_boot.sh`
runs the engine under `env -u HSA_USERPTR_FOR_PAGED_MEM` and none of the harness configs carries it,
while the prod tuple sets 0. The 58k shape is unusable without it, which is now the single largest
obstacle to any further long-context measurement. **Corrected later the same day: that last sentence
overstates it.** At boot level the env shows no demonstrated 58k benefit (2 of 6 boots faulted with
it, 4 of 19 without, Fisher p ≈ 0.6), and its 10/10 evidence is ten reads inside one boot, which the
competing models predict at 86 % vs 31 % and which therefore separates nothing. It was withdrawn as
insufficiently evidenced as a fix, not as harmful; the settled plan is mode A
(`journal/decision-58k-first-touch-2026-11-26.md`).

## Defects found and fixed in the harness tonight

| defect | consequence | fix |
|---|---|---|
| `boot_prefix` read **0 bytes** for every ttft leg (no `elog_start`) | 18 of 20 problem lines on W2t were spurious; W2's ttft legs read as broken | read the whole file when a record has no window (`2d6125bc0c`) |
| `w_knobs` compared a 12-char sha prefix against a full digest | every W6 boot reported a false identity mismatch; three good boots lost | prefix-vs-prefix (`ad04e852cc`) |
| the arena test reused the `W4-A-dec-r2` result key | that key's record now holds the arena leg (249.9); the cross-cell 234.7 survives only in the shared engine log | documented in the report's table; **a variant boot must have its own key** |
| prereq interval rule was twice the contract's threshold | refused a legitimate boot on a gnome-terminal thread | `SAMPLE_CPU_S = core_hot_fraction * lag` (`c77887e250`) |
| `--check` rewrote finished windows' evidence with current box state | twelve W2 evidence files replaced on 2026-11-25 | immutable + freshness guard + tests |

## After this journal was first written (07:55 onwards)

Everything below happened after the section above was drafted; the earlier text is kept as written.

| window / work | result |
|---|---|
| **W8** 58k TG, both arms, with the production memory env | A prefill 247.1/247.7, B 242.5/245.1 (level within ~2 %); TG **A 1,201 @ 24.7–24.8, B 1,536 @ 27.8–27.9** (B ~12 % faster, and B reaches the cap where A stops early). 2 of 6 boots faulted |
| **prime experiment**, 4 boots | a seed-varied cold 58k prime then the measured cold read: 3 clean pairs, then **a fault on the second cold read after a clean prime** — priming refuted |
| **`build_paired_prompt(seed=…)`** | default 1729, so all five frozen corpora stay byte-identical; a different seed gives genuinely different words (7.0 % body overlap instead of 100 %) |
| **W6, W7** | committed earlier in the night; `--check` PASS on both, knobs proved to bind |

### The fault model, as it now stands (three revisions in one night)

1. "The first large prefill of a boot" — **10 of 12 faults had nothing completed before them**, and
   the other two hit a boot's first 58k after only 144k. Looked conclusive.
2. **Refuted by W3s:** one boot served 143k cold, then faulted on 58k — so the unit was a *size*, not
   a boot. The rates also are not monotonic in size: 2k/8k 0 %, 58k 14 %, 144k 8 % — a mid-band effect.
3. **Refuted again by the prime repeats:** a boot faulted on its **second** cold read after a clean
   cold prime. So the risk is simply a cold 58k read, wherever it falls: across every cold 58k read
   attempted, 10 of 55 faulted, 18 % (Wilson 95 % 10-30 %); the 29 warm 58k repeats never faulted.
   The rate rises by position - 6 in 42, 1 in 8, 1 in 3, 2 in 2 - but positions 3 and 4 rest on the
   three diagnostic catch boots alone, with n = 3 and 2. The fault does not need a read in flight:
   five boots faulted inside the engine's own `strata verify` self-test before any request existed,
   so the per-read rate describes reads, not boot risk (`W3-A-pp-r0`, `W3t-B-pp-r1`,
   `W3t-B-pp-r2`, `W7-B-dec-r0`, `W8-A-pp-r2` b0 — the last being the boot an earlier table wrongly
   counted as a read). **Superseded:** the intermediate counts of 3 in
   16 ≈ 19 % (window and prime legs, counted per boot: the file's own total is NOT a boot outcome - at
   13:44 I read one wrongly and reported a clean boot as faulted), 6 in 27 ≈ 22 % (adding the catch
   boots), and 6/39 / 1/5 (window and prime boots only) all excluded the W1/W1d/W3/W3p family of 58k
   boots or took a boot-stage fault as a read; do not use any of them. The "0.9 % steady state"
   figure is about *warm* requests and does not describe cold 58k reads.

**Where it lands:** three diagnostic boots then caught it in the act — every faulting address
inside the engine's own 32 GiB RAM-pool mapping, which is Rss 32.00 GiB and locked with `VmSwap 0`,
and the pool store carries no GPU registration at all. The located-region result and what it rules
out are in `journal/fault-cause-2026-11-26.md`.

**Settled decision (A):** accept the measured per-read rate (10 of 55 = 18 %, Wilson 95 %
10-30 %, rising by position) and budget a spare rep per arm; batch 2-3 cold reads per boot and treat
a 3rd/4th read as uncertain, since positions 3-4 rest on five reads. D2 (is it the corpus bytes?) was
costed at **~13.5 h of GPU for a decisive answer** on the then-measured 11 %, which is pending
recomputation at the 18 % now measured — fewer reads would be needed — and is not worth it either
way; its once-suggested mechanism, "prime at the leg's own size", is refuted. See
`journal/decision-58k-first-touch-2026-11-26.md`.

### Harness defects found after 07:55

| defect | consequence |
|---|---|
| `prime_test.sh` read the last judge line of the shared engine log | reported "both legs WARM, INCONCLUSIVE" when both were cold — inverted its own result (fixed: per-record windows) |
| `prime_repeat.sh` printed `exit=$?` after a pipe | reported sed's status, so a failing repeat logged exit=0 (fixed: per-repeat log + own status) |
| `w_knobs.sh` compared a 12-char sha prefix to a full digest | reported BOOT-IDENTITY-MISMATCH on every boot and lost three good ones (fixed) |
| my own `alt58k` corpus was written into the **frozen** W2 corpus dir | moved out; the dir again holds only the five pinned corpora |

Any reader of the harness should take one lesson from four repeats of the same bug: **a leg's
numbers come from that leg's recorded byte window, never from the tail of a shared, appended log.**

### Rank 2 settled, and it was a mis-attribution in the report

The largest measured effect in the dataset — A's −32.4 % turn-1 TTFT and a 3.5 s per-turn penalty —
had been explained as "the engine re-reading the conversation prefix at ~2.2× B's rate". That is
wrong, and the trace itself says so:

| arm | fit over 12 batched reads: ms = fixed + k × tokens | at 94 tok | at 2,052 tok |
|---|---|---|---|
| A | **5,043 + 10.38** × tokens | 6,019 | 26,346 |
| B | **1,749 + 9.90** × tokens | 2,680 | 22,069 |

**The trace prints 94 and 113 tokens, not 2,052** — 2,052 is the *reused* count on the following
`prompt … = 2052 reused + 99 read` line. Read correctly, per-token cost differs by **4.6 %** and A
pays **3,294 ms more of fixed charge** per prefill run; the prefix is never re-read on either arm.
The fixed term is 77 % of the gap at 2,052 tokens and 99 % at 94, which is why A loses most on short
turns and least at 144k (3.3 s is 1.3 % there).

Mechanism, still **unconfirmed static analysis**: below the 1,024-token stream floor both arms take
the same staged walk, but A has no int8 expert prompt kernels and its fused int8 path is unreachable
below the floor, so it dequantises each routed expert to FP16 with a 2-expert ring and a per-expert
stream wait. A 94-token chunk already routes ~84 % of each layer's experts, so that cost saturates
by ~100 tokens — a constant, as measured.

**Caveat that keeps this open:** W6 disabled B's int8 kernels and cost only 6.5 % at pp2k, where
A's deficit at the same shape is 19.4 %, so the int8 path cannot be the whole 3.3 s. One boot of
`STRATA_EXPERT_I8=0` on B at the short shape separates the rest. Report §6 rows 9/9b.

## State at close (12:30)

Prod **down** (0 engines, 0 supervisors, 458 MiB VRAM). **57 commits local, not pushed** (operator
instruction). **15 windows** declared and pinned (W1 W1d W1f W2 W2b W2t W3 W3p W3s W3t W4 W5 W6 W7
W8), **87 pinned configs**, and every script used tonight is on disk and committed.

## What is left, and whose it is

| item | owner |
|---|---|
| **push** | **operator** — withheld ("dont push rn"); 57 commits on `recovery-startup-watchdog` |
| 58k fault: mode **A** (budget a spare rep) is the settled plan; nothing is waiting on a decision | none — the fork was costed and dissolved |
| A's 3,294 ms fixed prefill charge: one boot of `STRATA_EXPERT_I8=0` on B at the short shape (report §6 row 9) | unstarted; the candidate cause is unconfirmed static analysis |
| the ~10 % of the *decode* gap the arena cap does not explain | engine work, unstarted; report §6 row 10 |
| W3t claim sample / W3s claim leg | would need fresh boots at 58k; per mode A those boots will sometimes be void |

## GPU hold 20:26-20:39, and window 6 after it

The operator instructed at about **20:26** that the GPUs were not to be touched until they said so, after
diagnostic window 5 closed cleanly at 20:06:38. The instruction was honoured: no boot and no GPU query, and
nothing of ours was on the cards (no engine or supervisor process; ports 8009 and 8019 closed). Both lanes
then running were told the rule reached them too, and both stated afterwards that nothing they ran had
touched a GPU.

| fact | value |
|---|---|
| harness dry runs during the hold (~20:27) | the boot path was checked from source and contains **no GPU query** at all (`diag_boot.sh`, `test_diag_boot.sh`, `port_ab_prereq0.py`, `port_ab_boot.sh`: zero matches for `rocm-smi`, `amdsmi`, DRM or PCI device paths). The dry runs were refused by the preflight's box-state gates because the box was in use by the operator's own programs, which were not touched |
| CPU-only work during the hold | harness `03669af018` (`STRATA_REFILL_BLOCKING` allowlist, `--guard off`, self-describing environment report), one blocking item found (an ambient-environment bypass) and repaired in `043141c809`, approved on confirmation; validation runner `e50d9ed484`, 31 passing fixtures, review **not** approved, repair in progress; verdict-tool manifest check `c67ed66397` on the window-5 log (31,088 fill lines across 48 layers match the model pack, 0 mismatches); the window-5 journal entry, `5bbec63d50` |
| release | about **20:39**; box verified clear at **20:39:54** (no process at or above 2 GiB, ports 8009 and 8019 closed, cards idle) |
| first window after the hold | **window 6**, launched **20:51:32**: the causal test with `STRATA_REFILL_BLOCKING=1`, so refills copy through pinned memory and no pool pointer reaches the GPU. Every launch gate passed; it runs from `043141c809`, approved by review at about 20:50 |

**No measurement was affected:** no window ran during the hold, and production was down throughout, as it
had been.
