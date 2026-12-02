# Stage-4 window record - the MTP-draft tuple, the helper x pipeline-windows coexistence (2026-12-02)

Window 21:11-23:06 local (the operator's GPU go ~21:02), prod-down, parent-run. Driver: the diagnostic
harness (diag_boot / diag_leg / diag_stop, bench/fault-va/out/diagnostic-2026-11-28/), one boot per arm,
one leg per shape, champion sampling (temperature 1.0 / top_k 20 / min_p 0 / repetition_penalty 1.0), cap
1024. Every arm served on :8009. This record was written CPU/disk-only: no boot, no GPU work, :8009 not
contacted, run/ not changed.

**Readout in one line: --pipeline-windows 2 stalls decode on this pin in every configuration tried (5/5),
so the F3 number (A0b-vs-A1) and the design-target check (A0b-vs-A2) are both unmeasurable; the same pin
without the flag decodes cleanly at 35.3-40.4 tok/s, and the gfx906 parity guard passes bitwise.**

## 0. The short readout

| question | answer | where |
|---|---|---|
| does the feature arm run? | **No.** a0b stalled twice: 244 thinking tokens then a monotonic decay, and 29 tokens on the respawn | pair logs 212941 / 214201 |
| is it the feature or the tuple? | **The feature.** The same pin + same MTP tuple + same sockets without --pipeline-windows (a1) is clean on all five legs | a1 leg records |
| is it placement / channels / helper / VRAM? | **No.** a0 (last-card drafter), a3 (one channel), a2 (helper tier detached) all stall; a1 is clean with the *least* free VRAM | elogs, section 3.3 |
| the F3 number | **Does not exist.** a0b produced no completed leg; a0b-vs-a1 cannot be read | section 3.4 |
| the +10% claim | **Unreachable by construction** (F3 doc) and untestable this window | section 3.4 |
| the parity guard (castagna A/B precondition) | **PASS, bitwise, exit 0** on gfx906; the CUDA build carries sm_89 only, so the 3080 laptop run is an arch mismatch, not a parity failure | section 5 |
| close-out | prod restored on the champion pin (engine sha 6e2b48f4..., no mtp/pipeline-windows flags), healthy 23:06, sampler re-armed | section 9 |

## 1. The setup, cited

Pin **/mnt/srcds/Strata-wt-helper-ipc/run/stage4-pin** (README.md, SHA256SUMS, made by
bench/ab-v0210/rpcprof/stage4_makepin.sh):

| item | value |
|---|---|
| engine | run/stage4-pin/strata-engine, sha256 3a29ea6eb0f8f00fde5444b7bb0a79055c7848406e96cc4b6709d219610f9529, 50,307,832 B, mtime 2026-12-02 19:38:35 +0100 |
| engine source | helper-ipc-diet @ 1ef4da78c8, built STRATA_HIP_GFX906=ON / gfx906 / ROCm 6.1.0 / DFLASH2 ON+HAVE OFF |
| helper | strata-expert-helper-patient, sha256 2204741d231232d64752998894d6f33d998032195501212dbc608e20dd3168d1, 53,399,600 B - **the LIVE prod helper**, copied, not rebuilt (stage 4 changes engine-side client code only) |
| identity pair vs prod | the pin's engine is **3a29ea6e**, the live champion's is **6e2b48f4** (run/candidate-pin-20261201-upstream-ports). The pair is **by design**: the trial boots the worktree engine; the champion pin is never touched |
| boot assert | diag_boot.sh asserts the engine sha256 against /proc/&lt;pid&gt;/exe on every boot (WANT_SHA from the pin's SHA256SUMS) |

The harness **bench/fault-va/out/diagnostic-2026-11-28/**: diag_boot starts a 1 Hz sysfs sampler per key
(the sampler-*.console files, ~1 s mono deltas), and **clears the conversation cache at every boot**
(`rm -f "$CACHE"/*.sess`, diag_boot.sh:105). The cache-cold effect this creates is named in section 8: no
arm inherits another arm's cached prefix, and each arm's first leg (the tg120k leg every time, ctx 663838)
pays a cold conversation cache.

The six configs **bench/fault-va/out/helper-stage4-window-20261202/configs/stage4-<arm>.json**, generated
by ab9_mkarms4.py `--boot`; their sha256s match the values recorded in each boot's env file:

| arm | config sha256 (boot-recorded) | delta against the champion tuple |
|---|---|---|
| a0b | 14df2f4d... | + --mtp / --mtp-draft-vocab / --pipeline-windows 2, - --dflash / --dflash-block, env STRATA_HELPER_PIPELINE_WINDOWS=1 STRATA_MTP_STAGE0=1 |
| a1 | f06a1d96... | the MTP tuple, **no --pipeline-windows**, no coexist env, STRATA_MTP_STAGE0=1 (inert) |
| a2 | 60afd904... | a0b minus the socket keys and the four relief args (no helper tier attached) |
| a0 | 9153e61a... | a0b with STRATA_MTP_STAGE0=0 (drafter on the LAST card) |
| a3 | fc196979... | a0b without --expert-helper-socket2 (one channel) |
| p0 | 1969b167... | a0b with STRATA_HELPER_PIPELINE_WINDOWS unset (the refusal arm) |

Every arm pins STRATA_CACHE_SPILL=0 (the F3 doc's silent-degradation guard). All six socket-bearing configs
name the **main-tree** trial pair (/mnt/srcds/Strata/run/trial-spill40.sock / -2.sock) - that is the fix of
section 2.

Per-arm boot expectations and the checker: **bench/ab-v0210/rpcprof/stage4-arm-expectations.json** read by
**stage4_check_expect.py**. Re-run for this record, read-only, against each arm's engine elog + helper log +
pin sha: **all six PASS, exit 0** (section 4). Authority: **bench/fault-va/out/stage4-f3-armset-2026-12-02.md**
(oracle round 6 SOUND); plan: **bench/ab-v0210/rpcprof/stage4-arm-notes.md**.

## 2. The boot-1 failure and its fix - a named event

The generator's `--boot` repoint wrote the **worktree** socket paths
(/mnt/srcds/Strata-wt-helper-ipc/run/trial-spill40.sock) while sep-trial-launcher.sh's helper listens under
the **main** tree: the launcher resolves `ROOT=${STRATA_PROD_TREE:-/mnt/srcds/Strata}` and binds
`$ROOT/run/trial-spill40.sock` (sep-trial-launcher.sh:37, 61-62). The engine reads the path from the config;
the helper listens where its launcher put it. They cannot meet.

What the evidence shows (not a footnote - the first hour of the window):

| item | count / value | source |
|---|---|---|
| generations lost to the loop | **14** (generation 1 at 21:11:50 through generation 14 at 21:27:08) | boot-STAGE4-A0B.console: 14 `engine helper degraded` lines |
| the failure line | `expert-helper: connect to /mnt/srcds/Strata-wt-helper-ipc/run/trial-spill40.sock failed: helper connect failed (start the helper before the engine; the CPU path stays in use)` | stage4-a0b-engine.log, 14 occurrences, all the worktree path |
| a 15th boot | 21:28:28, cut off during weight load when the fix was applied | stage4-a0b-engine.log:881 |
| first attached boot | 21:29:44 engine start; identity `gen: 1 state: attached` at 21:31:01 | STAGE4-A0B-identity.txt |

(The window brief said 13 generations; the boot console and the elog both carry 14.)

**Fixed twice over.** (1) The parent patched the five socket-bearing configs by hand. (2) The generator fix
landed @ **bbab2eb85c** on helper-ipc-diet: `LAUNCHER_TREE = pathlib.Path(os.environ.get("STRATA_PROD_TREE",
"/mnt/srcds/Strata"))` - the same root and the same override the launcher uses - so `--boot` now writes the
main-tree sockets. The regenerated config is byte-identical to the patched one (both carry the sha256s in
the table above). The cost of the incident: ~18 minutes of the window, 14 engine loads, and the helper fill
re-run on each generation.

## 3. The headline: --pipeline-windows 2 stalls decode (5/5)

Every windows-2 configuration stalled. Five stalls over four arms (a0b twice, by respawn):

| arm | configuration | what the server printed | outcome |
|---|---|---|---|
| **a0b** run 1 | windows 2, helper 2 channels, drafter on the FIRST card | 244 thinking tokens; 36.4 tok/s at 217 s, then 13.9 at 230 s and a monotonic decay to 0.8 tok/s at 511 s | server's own stop path ran (lifeline request_stop -> KeyboardInterrupt, `[strata] stopped`); driver RemoteDisconnected; leg window 1796243596..1796244118 = **522 s** |
| **a0b** run 2 (respawn) | same | 29 tokens; 20.3 tok/s at 343 s, 2.4 at 355 s, decay to 0.1 tok/s | `the engine said nothing for 300 s during the request; the server ended the engine`; `done: 29 tokens in 645 s (0.1 tok/s)`; driver HTTP 503 |
| **a2** | windows 2, helper tier NOT attached | 31 tokens; 22.8 tok/s at 216 s, 2.7 at 226 s, decay to 0.1 tok/s | server ended the engine (300 s silence); `done: 31 tokens in 516 s (0.1 tok/s)`; driver 503 |
| **a0** | windows 2, drafter on the LAST card | 35 tokens at 36.7 tok/s at 212 s; 46 at 222 s (4.1 tok/s); decay to 0.2 tok/s | server ended the engine; `done: 46 tokens in 512 s (0.2 tok/s)`; driver 503 |
| **a3** | windows 2, ONE helper channel | 35 tokens at 34.0 tok/s at 209 s; 81 at 210 s (39.5 tok/s); 114 at 221 s (9.0 tok/s); decay to 0.4 tok/s | server ended the engine; `done: 114 tokens in 511 s (0.4 tok/s)`; driver 503 |

Sources: the pair logs (the thinking/reading lines live there, never in the elogs - the elogs carry engine
stderr; the decode tps lines go to the server console) and the driver failure outputs. The a0b run-1 driver
window is from a0b-legchain.log; the others are the server's own `done:` lines and the driver's 503
tracebacks.

### 3.1 The common stall signature

- The monotonic tok/s decay-to-halt begins in the first ~30-250 thinking tokens and never recovers.
- The engine goes **silent**: no engine-side error in any elog. In the a0b elog all 54 matches for
  error/failed/abort/assert are the `upload no error, sync no error` verify lines plus the 14 pre-fix
  `helper connect failed` lines; a2/a0/a3 have 20 each, all the verify lines. The a0b elog's last lines at
  teardown are the two `channel closed after 0 requests` notices.
- The engine process is alive but frozen: a0b-gen2-stallwatch.log records `STALL-599s: /proc mtime frozen`
  for the respawned generation.
- The helper is **not** the failing side: it served continuously (a0b 3,992 windows / 240 prompt rows; a0
  762 / 240; a3 1,691 / 240; a1 70,465 / 870) and reported no error. At teardown a0b's and a1's helper log
  end in `SIGTERM/SIGINT during the begin-wait`; a0's and a3's end in `helper channel closed; exiting` -
  in both cases it was waiting on the engine, not the other way round.
- Prefill is healthy on every stalled arm: the 119,919-token read completed at 208-215 s (arithmetic:
  ~558-577 tok/s) and the first thinking line follows immediately.
- The pair supervisor respawns the pair on the engine death (boot consoles: `generation 1: engine exited;
  restart/refill in 2s` for a0b 21:42:01, a2 22:31:58, a0 22:43:42, a3 22:55:10).

### 3.2 The isolation

| variable changed | arm | result |
|---|---|---|
| the flag itself (same pin, same MTP tuple, same sockets, same boot recipe) | a1, no --pipeline-windows | **clean** (section 3.3) |
| drafter placement (first vs last card) | a0b vs a0 | both stall |
| channel count (2 vs 1) | a0b vs a3 | both stall |
| helper tier attached vs detached | a0b vs a2 | both stall |
| VRAM headroom | a1 (the clean arm) had the **least** free VRAM: CUDA1 142 MiB free with everything loaded, 73 MiB at a request start | clean at 35.3-40.4 tok/s |

The feature is the killer. The engine, the pin, the tuple, the drafter and the helper all work in a1.

### 3.3 The clean comparator: a1 (same pin, MTP tuple, no --pipeline-windows)

| leg | walls s (req 1 / req 2) | total s | decode tok/s (req 1 / req 2) | tokens (req 1 / req 2) |
|---|---|---|---|---|
| tg120k | 268.607 / 16.978 | 285.593 | 39.6 / 36.3 | 661 / 504 |
| tg200k | 199.537 / 23.816 | 223.357 | 35.3 / 36.5 | 633 / 694 |
| dec144k | 78.041 / 21.250 | 99.295 | 36.8 / 38.6 | 895 / 668 |
| pp58k | 143.246 / 16.201 | 159.449 | 36.6 / 40.4 | 581 / 566 |
| tg120k repeat (A1-B) | 251.839 / 36.439 | 288.290 | 36.8 / 40.1 | 936 / 883 |

Walls and totals from the leg records; decode rates from the server's `done:` lines in the a1 pair log
(peak thinking rate seen: 42.6 tok/s). The pair stayed at generation 1 for all five legs (one boot,
21:59:35; identity attached 22:00:45).

Per-leg memory, the driver's mem block (MiB):

| leg | max_rss | min_avail | max_swap_used | card2 | card3 | card4 | nvidia0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| tg120k | 36535 | 12389 | 2612 | 16338 | 16354 | 373 | 7143 |
| tg200k | 37219 | 11541 | 2612 | 16338 | 16354 | 373 | 7143 |
| dec144k | 36846 | 11682 | 2612 | 16338 | 16354 | 373 | 7143 |
| pp58k | 36808 | 11748 | 2609 | 16339 | 16354 | 373 | 7143 |
| tg120k-B | 37295 | 11492 | 2608 | 16339 | 16354 | 373 | 7143 |

card2/card3 are the two Radeon VII, nvidia0 is the 3080 (7,143 MiB = the helper fill), card4 is a third
device the driver samples (373 MiB, constant). These are the only complete leg records in the window.

### 3.4 The F3 readout: there is no number

- **a0b-vs-a1 (the F3 number) cannot be measured**: a0b never completed a leg. Its two attempts produced
  244 and 29 tokens before the wall.
- **a0b-vs-a2 (the design target) cannot be measured** either: a2 stalled on its only leg.
- **The +10% gate is unreachable by construction** (F3 doc: the gate's denominator is the champion's dflash
  rows, 42.3 / 35.6 tok/s, on a different drafter; MTP is ~half the dflash rate). This window adds the
  second, harder fact: on this pin the windows arm does not decode at all.
- What a1 does establish: on the same pin and tuple, the feature-off form decodes at **35.3-40.4 tok/s**
  across 120k-200k context and five legs. Any future windows-2 leg must beat that on the same pin; the
  observed 0.1-0.4 tok/s is 88x-400x below that.

## 4. What the arms' own words say (checker)

Re-run read-only for this record (`stage4_check_expect.py <arm> --console <arm>-engine.log --helper
<helper.log> --engine-sha 3a29ea6e...`): **six PASS, exit 0.**

| arm | the lines that prove the arm | verdict |
|---|---|---|
| a0b | ARMED (line 10), SERVE (972), MTP_LOAD (24), both helper listen lines; no one-channel / refusal / serial fallback / placement note / drafter-off | PASS |
| a1 | MTP_LOAD, both helper listen lines; **no** ARMED, SERVE, refusal, placement note, serial fallback | PASS |
| a2 | SERVE (67), MTP_LOAD, both helper listen lines; no ARMED (correct: no socket), no placement note | PASS |
| a0 | ARMED, SERVE, MTP_LOAD, **placement note** (line 19), helper lines | PASS |
| a3 | ARMED, SERVE, MTP_LOAD, **one-channel warning** (line 11), helper lines | PASS |
| p0 | **the refusal** `--expert-helper-socket: --pipeline-windows>=2 is excluded (two decode stages, one channel)` (line 10), no ARMED/SERVE/warning/note | PASS |

p0's exit 2 is the engine's, recorded in the pair log: `the engine process ended: exit code 2` + EngineDied
in prod-...-20261202-225654-3006988.log, and the refusal repeats every generation (the supervisor respawns
the pair on any peer death - the loop was stopped by diag_stop.sh, by design). No serial-fallback line
appears on any arm: the feature never silently degraded to serial; it armed and then stalled.

## 5. The parity guard (the castagna A/B precondition)

Run in this window on **GPU0 (gfx906)**, LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib,
HSA_OVERRIDE_GFX_VERSION=9.0.6, binary build-cast-native-906/native_moe_decode_parity:

| property | result |
|---|---|
| verdict | **PASS, bitwise, exit 0** |
| coverage | every lpr / rg / grid_stride / gy combination x the shape set (IQ2_S/IQ3_XXS gate-up against IQ4_NL/Q2_0 down, plus IQ3_S and IQ4_XS; group shapes 24x1, 12x4, and the mixed short-chunk pattern) |
| contract | every buffer (gate, up, h, hq, out) `memcmp`-identical: `every delta bitwise the release` |

The run itself was parent-run in this window; its output is not in the tree (the guard's build log is
/tmp/opencode/b-hip-parity.log). The coverage row is the guard's design table from the rescope lane report
(section 3-4); the binary's arch set was re-checked for this record with `cuobjdump`.

The CUDA-side attempt on this box's 3080 **Laptop** GPU failed with `no kernel image is available`. That is
an **arch mismatch, not a parity failure**: the guard binary carries only `sm_89`
(`cuobjdump --list-elf build-cast-native-cuda/native_moe_decode_parity` -> `native_moe_decode_parity.1.sm_89.cubin`),
while the 3080 Laptop is sm_86. Name it as a build-env follow-up (add sm_86 to the CUDA guard target); it has
no bearing on the gfx906 A/B gate, which is what the castagna arms run on.

## 6. The P5 TTFT baseline (by reference)

The window took the P5 baseline before the teardown: **bench/fault-va/out/p5-ttft-baseline-2026-12-02.md**
@ 3fab6ee7ef - the champion's inter-turn TTFT is **mean 5.8525 s** (5.479-6.409, n=6, one boot, one
binary), the >=1% keep-gate is below the metric's resolution at any affordable n, and the record
**recommends parking** the merge-first residual; it also names the **3.37 s arm-level (binary/tree) gap** on
an identical cached-prefix turn as the TTFT prize. That record's tables stand; this one does not repeat them.

## 7. Memory cost (named per the plan, verified against the boot lines)

| item | plan budget (stage4-arm-notes.md) | what the elogs show |
|---|---|---|
| second verifier + GDN snapshots, per stage card | 160 MiB + 96 MiB = 256 MiB | `--pipeline-windows 2: 303 MiB of CUDA0 kept out of the expert cache (the second verifier, the GDN snapshots)` on a0b, a2, a0, a3 |
| the drafter | 1000 MiB (kDrafterMib), first card on a0b/a2/a3/p0, last card on a0/a1 | `strata mtp: draft layer loaded, 837 MiB of VRAM (experts 675, dense 111)` on every non-p0 arm (835 MiB on a1) |
| the draft head | not priced in the plan | `strata mtp: draft head over 106299 tokens (212.9 MiB)` on a0b, a2, a0, a3, a1 |
| placement, as printed | first vs last card | a0 prints the placement note (drafter off the first card); a0b/a2/a3 do not |
| the window terms' cost on the first card | - | a1 (no window terms): 11.14 GiB free -> 4291 cache slots; a0b: 10.31 GiB free (+220 MiB draft head) -> 3751 slots, before the cold fill |

A speed claim is never reported apart from its memory cost; here there is no speed claim to attach - the
stall arms have **no leg records at all** (the legs never completed), so their numbers are the thinking-line
decays above, not driver leg records. The a1 memory rows are in section 3.3.

One correction to the arm plan: the plan said a2 "still runs the helper PROCESS ... the 3080 keeps its
fill". The evidence says otherwise for a2: its helper log is 712 B (listen lines, `engine connected (peer
uid -1)`, SIGTERM, `0 windows served, 0 prompt row requests`) with **no fill preflight and no fill lines**,
and a2's identity record has no fill lines either. So a2 was windows-2 without the helper tier *and*
without the 3080's fill; its stall is not explained by the 3080 at all.

## 8. Confounds and limits

| item | what the evidence shows |
|---|---|
| venue | **the game was DOWN the whole window** - this is not the game-coexistence venue. The arms were meant to coexist with the helper windows; the helper-attached vs detached verdicts stand, the coexistence verdict does not |
| swap residue | the P5 record (21:08, immediately before this window) names **5.07-5.32 GiB of swap in use as residue from earlier windows**; the a1 leg records show max_swap_used **2608-2612 MiB** during the legs, i.e. swap was falling through the window. The window brief's 5.1-5.3 GiB start figure is carried from the P5 record, not re-measured here |
| load | per-boot 1-minute loadavg **5.92 -> 2.37** across the window (table below); the brief's "~0.9" is not in the boot records |
| n | **one boot per arm**; a0b has two legs by respawn. One leg per shape; a1 is the only complete set |
| stall-arm numbers | no leg records - the thinking-line decays from the pair logs (section 3) |
| cache | the conversation cache is cleared per boot (diag_boot.sh:105), so every arm's first leg is cold; the tg120k leg was first every time (ctx 663838), so the shapes are like-for-like |
| brief corrections carried | the boot loop was 14 generations, not 13; a2 **does** print the CUDA1 448-MiB LOW line (its elog line 76) and the 12.25 GiB CUDA1 free figure is the pre-fill line every a0b/a2/a3 boot prints, not an a2-specific fact; the VRAM-exhaustion theory dies instead on a1, the clean arm, at 142 MiB free on CUDA1 |

Per-boot confounds as diag_boot recorded them (all six: uptime since 2026-12-02 01:24:01, kernel
7.3.6-x64v3-xanmod1, cards in manual dpm at 700/808 MHz before load):

| arm | loadavg (1/5/15) | mem_available MiB | gen_before | boot env |
|---|---|---:|---:|---|
| a0b | 3.30 / 3.45 / 3.93 | 53313 | 15 | boot-STAGE4-A0B.env |
| a1 | 5.92 / 9.69 / 10.27 | 54525 | 3 | boot-STAGE4-A1.env |
| a2 | 4.65 / 9.14 / 10.36 | 53546 | 1 | boot-STAGE4-A2.env |
| a0 | 4.62 / 6.02 / 8.23 | 53678 | 2 | boot-STAGE4-A0.env |
| a3 | 2.37 / 5.06 / 7.26 | 53651 | 2 | boot-STAGE4-A3.env |
| p0 | 3.73 / 4.86 / 6.38 | 53903 | 3 | boot-STAGE4-P0.env |

## 9. Close-out state

| item | verified value | source |
|---|---|---|
| prod restore | 23:06:00, launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh with STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261202-pipe.json | logs/prod-...-20261202-230600-3610331.log; launcher env (/proc/3610331/environ) |
| health | ready on :8009, two probe requests 45.6 and 37.5 tok/s | same log |
| engine identity | /proc/3612909/exe -> run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata, sha256 **6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c** (the champion pin) | readlink + sha256sum of /proc/3612909/exe |
| flags | cmdline carries --dflash / --dflash-block 7; **no --mtp and no --pipeline-windows** (grep count 0) | /proc/3612909/cmdline |
| supervisor | state `attached`, generation 1, engine_pid 3612909, stage_affinity applied (CPUs 3,5,7,9,11,13,15) | run/prod-swift15-f16kv-mixed-supervisor.json |
| sampler | 1 Hz proc sampler running (pid 3770865, `run/stage1-proc-sampler.py --state-file run/prod-swift15-f16kv-mixed-supervisor.json --out run/samples/STAGE1.jsonl --interval 1`) | ps |

The pin, the configs and the window logs are left in place as trial artifacts. Nothing was promoted.

## 10. Operator decisions at close

1. **The P5 residual's fate** - the baseline record recommends parking the merge-first residual without
   spending the A/B leg (the >=1% gate is below the metric's resolution at 5.85 s).
2. **The castagna native A/B go** - the gfx906 parity guard passed bitwise, so the precondition is met.
3. **The windows-2 stall now needs a defect investigation lane** before any re-run of this window. The
   feature does not decode on this pin in any configuration; a re-run without a fix would only re-measure
   the stall.

## 11. Evidence map

| what | where |
|---|---|
| driver failure outputs (a0b, a0b-R2, a2, a0, a3) | bench/fault-va/out/diagnostic-2026-11-28/logs/STAGE4-{A0B,A0B-R2,A2,A0,A3}-tg120k.json |
| a1 leg records (walls, shas, mem blocks) | bench/fault-va/out/diagnostic-2026-11-28/records/STAGE4-A1/*.json and records/STAGE4-A1-B/STAGE4-A1-B-tg120k.json (copies under logs/) |
| pair logs (thinking / reading / done lines) | logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261202-{212941-1601758,214201-2425027,222141-672468,223329-1453585,224453-2209662,225654-3006988}.log (+ -helper.log twins) |
| window engine elogs | bench/fault-va/out/helper-stage4-window-20261202/logs/stage4-{a0b,a1,a2,a0,a3,p0}-engine.log |
| boot consoles + envs | .../logs/boot-STAGE4-*.console and .env |
| identity records | .../logs/STAGE4-*-identity.txt |
| samplers | .../logs/sampler-STAGE4-*.console |
| the stall watch | .../logs/a0b-gen2-stallwatch.log; .../logs/a0b-legchain.log |
| parity guard source + design | src/kernels/native_moe_decode_parity.cpp; bench/fault-va/out/castagna-native-p1-rescope-lane-report-2026-12-02.md (section 3-4) |
| P5 baseline | bench/fault-va/out/p5-ttft-baseline-2026-12-02.md @ 3fab6ee7ef |
