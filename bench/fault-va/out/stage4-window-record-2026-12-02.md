# Stage-4 window record - the MTP-draft tuple, the helper x pipeline-windows coexistence (2026-12-02)

Window 21:11-23:06 local (the operator's GPU go ~21:02), prod-down, parent-run. Driver: the diagnostic
harness (diag_boot / diag_leg / diag_stop, bench/fault-va/out/diagnostic-2026-11-28/), one boot per arm,
one leg per shape, champion sampling (temperature 1.0 / top_k 20 / min_p 0 / repetition_penalty 1.0), cap
1024. Every arm served on :8009. This record was written CPU/disk-only: no boot, no GPU work, :8009 not
contacted, run/ not changed. Oracle round 17 reviewed this record; its 9 blocking findings and 16 NICEs are
folded below, and the operator's three rulings replace the earlier recommendation list in section 10.

**Readout in one line: --pipeline-windows 2 stalls decode on this pin in every configuration tried (5/5
stalls, all on the tg120k first leg - the token count freezes and no token follows), so the F3 comparison
(A0b-vs-A1) and the design-target check (A0b-vs-A2) cannot be measured; the same pin without the flag
decodes cleanly at 35.3-40.4 tok/s, and the gfx906 parity guard passes bitwise (the parent's console
result; no on-disk artifact yet).**

## 0. The short readout

| question | answer | where |
|---|---|---|
| does the feature arm run? | **No.** a0b stalled twice: the token count froze at 244 and again at 29 | pair logs 212941 / 214201 |
| is it the feature or the tuple? | **The feature.** a0 (a1's drafter placement plus the flag) stalls; a1 is clean on all five legs | section 3.2 |
| is it placement / channels / helper / VRAM? | **No.** a0 (last-card drafter), a3 (one channel), a2 (helper tier detached) all stall; the clean a1 hit **0 MiB** of VRAM free on two window captures (elog:376, :380) and still decoded | elogs, section 3.2 |
| the F3 number | **Cannot be measured.** a0b produced no completed leg | section 3.4 |
| the +10% gate | **The gate values sit 7-16% above a1's best per-shape rate, and the windows-2 tuple cannot measure them** (not an MTP-is-half-rate story) | section 3.4 |
| the parity guard (castagna A/B precondition) | **PASS, bitwise, exit 0** on gfx906 - the parent's console result only; no file on disk carries it; the tee'd re-run is D-AB's first step | sections 5, 10 |
| close-out | prod restored on the champion pin (engine sha 6e2b48f4..., no mtp/pipeline-windows flags), healthy 23:06, sampler re-armed | section 9 |
| defect | the windows-2 stall | D-DEFECT (section 10), investigation lane in flight |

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
(rm -f "$CACHE"/*.sess, diag_boot.sh:105). The cache-cold effect this creates is named in section 8: no arm
inherits another arm's cached prefix, and each arm's first leg (the tg120k leg every time) pays a cold
conversation cache. The "ctx 663838" the leg records carry is the tg120k prompt's **byte count** (a
~120k-token text, 119,919 tokens as the server prints it), not a context length.

The six configs **bench/fault-va/out/helper-stage4-window-20261202/configs/stage4-<arm>.json**, generated
by ab9_mkarms4.py --boot; their sha256s match the values recorded in each boot's env file:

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

The generator's --boot repoint wrote the **worktree** socket paths
(/mnt/srcds/Strata-wt-helper-ipc/run/trial-spill40.sock) while sep-trial-launcher.sh's helper listens under
the **main** tree: the launcher resolves ROOT=${STRATA_PROD_TREE:-/mnt/srcds/Strata} and binds
$ROOT/run/trial-spill40.sock (sep-trial-launcher.sh:37, 61-62). The engine reads the path from the config;
the helper listens where its launcher put it. They cannot meet.

What the evidence shows (not a footnote - the first hour of the window):

| item | count / value | source |
|---|---|---|
| generations lost to the loop | **14** (generation 1 at 21:11:50 through generation 14 at 21:27:08) | boot-STAGE4-A0B.console: 14 "engine helper degraded" lines |
| the failure line | "expert-helper: connect to /mnt/srcds/Strata-wt-helper-ipc/run/trial-spill40.sock failed: helper connect failed (start the helper before the engine; the CPU path stays in use)" | stage4-a0b-engine.log, 14 occurrences, all the worktree path |
| a 15th boot | 21:28:28, cut off during weight load when the fix was applied | stage4-a0b-engine.log:881 |
| first attached boot | 21:29:44 engine start; identity "gen: 1 state: attached" at 21:31:01 | STAGE4-A0B-identity.txt |

(The window brief said 13 generations; the boot console and the elog both carry 14.)

**Fixed twice over.** (1) The parent patched the five socket-bearing configs by hand. (2) The generator fix
landed @ **bbab2eb85c** on helper-ipc-diet: LAUNCHER_TREE = pathlib.Path(os.environ.get("STRATA_PROD_TREE",
"/mnt/srcds/Strata")) - the same root and the same override the launcher uses - so --boot now writes the
main-tree sockets. The regenerated config is byte-identical to the patched one (both carry the sha256s in
the table above). The cost of the incident: ~18 minutes of the window, 14 engine loads, and the helper fill
re-run on each generation.

## 3. The headline: --pipeline-windows 2 stalls decode (5/5)

Every windows-2 configuration stalled, and every stall was on its **tg120k first leg** (the 119,919-token
prompt). What the logs show is a **freeze, not a slowdown**: the token count stops and no token follows it.
The server's printed tok/s is a cumulative average measured from the request's first token, so it decays
arithmetically after the freeze while the actual post-freeze rate is zero. The arithmetic below reproduces
the printed final averages from the frozen count over the elapsed decode time - which is what identifies a
freeze rather than a decay.

| arm | configuration | tokens (frozen by) | the printed average, decaying (divisor = the last printed thinking line: 511 / 645 / 506 / 502 / 501 s, not the wall) | elapsed, wall s | outcome |
|---|---|---|---|---|---|
| **a0b** run 1 | windows 2, helper 2 channels, drafter on the FIRST card | **244** (between 220 s and 230 s) | 13.9 at 230 s, 8.8 at 240 s, 0.8 at 511 s; 244/(511-212.9) = 0.82 | 522 s (leg window 1796243596..1796244118) | an interrupt reached the server's lifeline handler (lifeline.py:327 -> KeyboardInterrupt -> "[strata] stopped"); driver RemoteDisconnected |
| **a0b** run 2 (respawn) | same | **29** (by 345 s) | 2.4 at 355 s, 0.1 at 645 s; 29/(645-343) = 0.096 | 645 s | "the engine said nothing for 300 s during the request; the server ended the engine"; "done: 29 tokens in 645 s (0.1 tok/s)"; driver HTTP 503 |
| **a2** | windows 2, helper tier NOT attached | **31** (by 226 s) | 2.7 at 226 s, 0.1 at 506 s; 31/(506-215) = 0.11 | 516 s | server ended the engine (300 s silence); "done: 31 tokens in 516 s (0.1 tok/s)"; driver 503 |
| **a0** | windows 2, drafter on the LAST card | **46** (by 222 s) | 4.1 at 222 s, 0.2 at 502 s; 46/(502-211) = 0.16 | 512 s | server ended the engine; "done: 46 tokens in 512 s (0.2 tok/s)"; driver 503 |
| **a3** | windows 2, ONE helper channel | **114** (by 221 s) | 9.0 at 221 s, 0.4 at 501 s; 114/(501-208) = 0.39 | 511 s | server ended the engine; "done: 114 tokens in 511 s (0.4 tok/s)"; driver 503 |

Sources: the pair logs (the reading / thinking lines live there, never in the elogs - the elogs carry engine
stderr; the decode tps lines go to the server console) and the driver failure outputs. The a0b run-1 driver
window is from a0b-legchain.log; the others are the server's own "done:" lines and the driver's 503
tracebacks. The freeze times are read off the last two thinking lines of each request. The decay
formulas divide the frozen token count by (last printed thinking line - prefill time), never by the wall:
511 / 645 / 506 / 502 / 501 s. The wall column is there because the server's "done:" line and the driver's
failure output are stated in wall seconds, and it is the larger number in four of the five rows (a0b run 2
reached its last thinking line and its "done:" line at the same 645 s).

### 3.1 The common stall signature

- **No token after the freeze** (244 / 29 / 31 / 46 / 114), and the printed average decays from there; the
  post-freeze rate is **zero**. No engine-side error appears in any elog: in the a0b elog all 54 matches for
  error/failed/abort/assert are the "upload no error, sync no error" verify lines plus the 14 pre-fix
  "helper connect failed" lines; a2/a0/a3 have 20 each, all the verify lines.
- The engine process is alive but frozen: a0b-gen2-stallwatch.log records "STALL-599s: /proc mtime frozen"
  for the respawned generation.
- The helper is **not** the failing side: it served continuously and reported no error. Per generation: a0b
  run 1 served 3,992 windows / 240 prompt rows and ended in "SIGTERM/SIGINT during the begin-wait"; a0b
  run 2 has its **own** helper log (480 windows) and ended in "helper channel closed; exiting"; a0 762 / 240
  "channel closed"; a3 1,691 / 240 mixed; a1 70,465 / 870 begin-wait.
- The server-side order on the 300-s path: the engine is silent -> the server ends the engine -> the
  channel closes -> the helper exits. The supervisor names the peer it observed first, so its line reads
  "generation 1: engine exited" for a0b and a2 but "generation 1: helper exited" for a0 and a3 (boot
  consoles, boot-STAGE4-{A0B,A2,A0,A3}.console). The boot consoles carry no timestamps, so where this record
  identifies a boot it uses the **pair-log filename stamp** of the arm's own server log (the
  prod-...-20261202-{214201,222141,223329,224453}-*.log files listed in section 11) - the log's own start
  stamp, not the death time.
- Prefill was healthy on the stall arms - the last "reading the prompt" line and the first thinking line:
  **a0b r1 213 s -> 214 s, a0b r2 342 s -> 343 s, a2 215 s -> 216 s, a0 211 s -> 212 s, a3 208 s -> 209 s**.
  a1's first leg printed its last reading line at **238 s** (a1 pair log: 209 / 219 / 221 / 231 / 238 s,
  then thinking at 239 s; a1 elog:397 "read in 238286 ms (503.3 tok/s)") and its first thinking line at
  **239 s** - the **slowest first leg to first token** of the set - and still decoded.
- Every arm, including clean a1, prints the #2065 warning ("only 378 MiB of VRAM free at the start of this
  request (below 512 MiB): ... decode falls to a few tok/s and a window may never finish"; a1's reads
  284 MiB), so the warning is **non-discriminating** in this window.

### 3.2 The isolation

| variable changed | arm pair | result |
|---|---|---|
| **the feature, at equal drafter placement** | **a0 (last-card drafter + windows) vs a1 (last-card drafter, no flag)** - they differ in the feature: the --pipeline-windows flag *and* its arming env STRATA_HELPER_PIPELINE_WINDOWS=1. STRATA_MTP_STAGE0 also differs (0 on a0, 1 on a1) but is inert without the flag (a1 prints no placement note) | **a0 stalls; a1 is clean.** This is the single-variable pair at the feature level |
| drafter placement (first vs last card) | a0b vs a0 (both windows) | both stall |
| channel count (2 vs 1) | a0b vs a3 | both stall |
| helper tier attached vs detached | a0b vs a2 | both stall |
| VRAM headroom | a1 (clean) hit **0 MiB of VRAM free** on two window captures - the 4-token capture (a1 elog:376) and the 1-token capture (:380) - and still decoded at 35.3-40.4 tok/s | not the cause |

a1 is **not** a single-variable control against a0b as such: it differs in two things (the feature - the
flag plus its arming env - and the drafter's placement, since without the flag the drafter sits on the
last card: a1's CUDA1 cache holds 5,485 slots / 10.89 GiB against a0b's 5,822 / 11.56). The inference
survives through **a0**: a0 is the windows arm at a1's placement, and it stalls. The feature is therefore
sufficient on its own.

### 3.3 The clean comparator: a1 (same pin, MTP tuple, no --pipeline-windows)

| leg | walls s (req 1 / req 2) | total s | decode tok/s, server decode-phase (req 1 / req 2) | tokens (req 1 / req 2) |
|---|---|---|---|---|
| tg120k | 268.607 / 16.978 | 285.593 | 39.6 / 36.3 | 661 / 504 |
| tg200k | 199.537 / 23.816 | 223.357 | 35.3 / 36.5 | 633 / 694 |
| dec144k | 78.041 / 21.250 | 99.295 | 36.8 / 38.6 | 895 / 668 |
| pp58k | 143.246 / 16.201 | 159.449 | 36.6 / 40.4 | 581 / 566 |
| tg120k repeat (A1-B) | 251.839 / 36.439 | 288.290 | 36.8 / 40.1 | 936 / 883 |

Walls and totals from the leg records; rates from the server's "done:" lines, which are the **decode-phase
rate** (tokens over decode time, prefill excluded - e.g. "661 tokens in 269 s (39.6 tok/s)" prints the leg
wall 269 s, but 39.6 is the decode phase's rate, not 661/269). The thinking-budget lines ("N of budget
512") span **26.2-47.1 tok/s, n=107, median 38.0**. The four post-budget transition lines ("530 of max
1024") print **23.5, 31.4, 21.5, 23.1 tok/s** - a 21.5-31.4 spread, three of the four in 21.5-23.5 (they are
cumulative lines printed just after the budget is spent, so each includes the thinking phase in its
average).
The pair stayed at generation 1 for all five legs (one boot, 21:59:35; identity attached 22:00:45).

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

### 3.4 The F3 readout: there is no number, and the gate framing changes

- **a0b-vs-a1 (the F3 number) cannot be measured**: a0b never completed a leg. Its two attempts froze at
  244 and 29 tokens.
- **a0b-vs-a2 (the design target) cannot be measured** either: a2 stalled on its only leg.
- **The "MTP is ~half the dflash rate" premise is stale.** It came from the F3 doc's 2026-10-24 one-shot
  (MTP 13.16 vs dflash 25.35 tok/s). This window's a1 measures **39.6 / 36.3 tok/s (tg120k)** and
  **35.3 / 36.5 (tg200k)** against the champion's dflash rows **42.3 / 35.6** (F3 doc:118) - near parity,
  not half.
- **The gate values sit 7-16% above a1's best per-shape rate, and the windows-2 tuple cannot measure
  them.** The gates are 46.5 (tg120k) and 39.2 (tg200k) (F3 doc:118). Against a1's best per-shape
  done-rate - 40.1 (tg120k repeat) and 36.5 (tg200k) - they sit **16.0%** and **7.4%** above (arithmetic;
  against tg120k's 39.6 it is 17.4%). "The windows-2 tuple cannot measure the gate" therefore means *the
  windows-2 tuple cannot produce a decode number at all*, not that the tuple is half-rate. A merged windows
  tuple might close a 7-16% gap; here it produced **zero tokens after the freeze**.
- What a1 does establish: on the same pin and tuple, the feature-off form decodes at **35.3-40.4 tok/s**
  across 120k-200k context. Compare the windows arms against that: their post-freeze rate is **zero**, and
  zero is not a rate to be placed on a percentage scale against 36-40 tok/s - the arms produced no decode
  throughput after the freeze at all.

## 4. What the arms' own words say (checker)

Re-run read-only for this record (stage4_check_expect.py <arm> --console <arm>-engine.log --helper
<helper.log> --engine-sha 3a29ea6e...): **six PASS, exit 0.**

| arm | the lines that prove the arm | verdict |
|---|---|---|
| a0b | ARMED (line 10), SERVE (972), MTP_LOAD (24), both helper listen lines; no one-channel / refusal / serial fallback / placement note / drafter-off | PASS |
| a1 | MTP_LOAD, both helper listen lines; **no** ARMED, SERVE, refusal, placement note, serial fallback | PASS |
| a2 | SERVE (67), MTP_LOAD, both helper listen lines; no ARMED (correct: no socket), no placement note | PASS |
| a0 | ARMED, SERVE, MTP_LOAD, **placement note** (line 19), helper lines | PASS |
| a3 | ARMED, SERVE, MTP_LOAD, **one-channel warning** (line 11), helper lines | PASS |
| p0 | **the refusal** "--expert-helper-socket: --pipeline-windows>=2 is excluded (two decode stages, one channel)" (line 10), no ARMED/SERVE/warning/note | PASS |

p0's exit 2 is the engine's, recorded in the pair log: "the engine process ended: exit code 2" + EngineDied
in prod-...-20261202-225654-3006988.log, and the refusal repeats every generation (the supervisor respawns
the pair on any peer death - the loop was stopped by diag_stop.sh, by design). No serial-fallback line
appears on any arm: the feature never silently degraded to serial; it armed and then stalled.

## 5. The parity guard (the castagna A/B precondition)

**Result: PASS, bitwise, exit 0** on GPU0 (gfx906), LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib,
HSA_OVERRIDE_GFX_VERSION=9.0.6, binary build-cast-native-906/native_moe_decode_parity.

**Provenance, stated plainly: this is the parent's console output only. No file on disk carries the guard's
run output.** (/tmp/opencode/b-hip-parity.log is the build log of iq_moe_decode_parity in a build-cast-hip
tree - zero occurrences of "native_moe_decode_parity" - and is not this guard's result.) D-AB makes the
re-run, with its output teed to a file, the first step of the A/B window.

| property | value |
|---|---|
| what it does | one native_expert_grouped call per arm, every gate set through native_moe_set; the release run has every gate unset |
| what is compared | the scratch's gate, up, h, hq and the out tensor, memcmp per float, plus hq bytes |
| contract | bitwise on every buffer - the result string is "every delta bitwise the release" |
| arms | **10 enumerated arms** (native_moe_decode_parity.cpp:247-256): lpr=1, lpr=2, rg=4, rg=8, grid_stride, grid_stride gy=1, grid_stride gy=2, lpr=1+rg=4+grid_stride, lpr=2+rg=8+grid_stride, all on - each over the shape set (IQ2_S/IQ3_XXS gate-up against IQ4_NL/Q2_0 down, plus IQ3_S and IQ4_XS; group shapes 24x1, 12x4, and the mixed short-chunk pattern) |

The CUDA-side attempt on this box's 3080 **Laptop** GPU failed with "no kernel image is available". That is
an **arch mismatch, not a parity failure**: the guard binary carries only sm_89
(cuobjdump --list-elf build-cast-native-cuda/native_moe_decode_parity -> native_moe_decode_parity.1.sm_89.cubin),
while the 3080 Laptop is sm_86. Name it as a build-env follow-up (add sm_86 to the CUDA guard target); it has
no bearing on the gfx906 A/B gate, which is what the castagna arms run on. The arch check above was run for
this record and is the only guard-related fact with an on-disk witness.

## 6. The P5 TTFT baseline (by reference)

The window took the P5 baseline before the teardown: **bench/fault-va/out/p5-ttft-baseline-2026-12-02.md**
@ 3fab6ee7ef - the champion's inter-turn TTFT is **mean 5.8525 s** (5.479-6.409, n=6, one boot, one
binary), the >=1% keep-gate is below the metric's resolution at any affordable n, and the record
**recommends parking** the merge-first residual; it also names the **3.37 s arm-level (binary/tree) gap** on
an identical cached-prefix turn as the TTFT prize. The operator has ruled: parked, with a localization lane
for the gap (D-P5). That record's tables stand; this one does not repeat them.

## 7. Memory cost (named per the plan, verified against the boot lines)

| item | plan budget (stage4-arm-notes.md) | what the elogs show |
|---|---|---|
| second verifier + GDN snapshots, per stage card | 160 MiB + 96 MiB = 256 MiB | "303 MiB of CUDA0 kept out of the expert cache (the second verifier, the GDN snapshots)" on a0b, a2, a0, a3 - **303 observed vs 256 planned, +47 MiB / +18%** |
| the drafter | 1000 MiB (kDrafterMib), first card on a0b/a2/a3/p0, last card on a0/a1 | "strata mtp: draft layer loaded, 837 MiB of VRAM (experts 675, dense 111)" on every non-p0 arm (835 MiB on a1) |
| the draft head | not priced in the plan | "strata mtp: draft head over 106299 tokens (212.9 MiB)" on a0b, a2, a0, a3, a1 |
| placement, as printed | first vs last card | a0 prints the placement note (drafter off the first card); a0b/a2/a3 do not |
| the window terms' cost on the **first** card (CUDA0) | - | **the window terms cost slots on CUDA0.** a1 (no window terms): "expert cache auto: 11.14 GiB free, 256 MiB reserved (**+0 MiB** for the draft head, +256 MiB for what is allocated after the cache) -> **4,291 slots**" (a1 elog:36). a0b (windows 2, drafter on the first card): "10.31 GiB free, 256 MiB reserved (**+220 MiB** for the draft head, +256 MiB ...) -> **3,751 slots**" (a0b elog:38, identical at :99). So the first card loses **540 slots** and 0.83 GiB of free VRAM against the no-terms arm; 303 MiB of that is the printed window term and 220 MiB the draft head (523 MiB, the rest not itemized). The CUDA1 figures (a1 5,485 slots / 10.89 GiB vs a0b 5,822 / 11.56) measure the **drafter's placement**, not the window terms, and are cited only in section 3.2 |

A speed claim is never reported apart from its memory cost; here there is no speed claim to attach - the
stall arms have **no leg records at all** (the legs never completed), so their numbers are the thinking-line
freezes above, not driver leg records. The a1 memory rows are in section 3.3.

One correction to the arm plan: the plan said a2 "still runs the helper PROCESS ... the 3080 keeps its
fill". The helper log says otherwise (712 B: listen lines, "engine connected (peer uid -1)", SIGTERM, "0
windows served, 0 prompt row requests", no fill lines). But a2's **engine** log carries the substance: the
same **15.64 GiB local fill** (13,733 streamed, 8,528 filled, "**0 helper-resident excluded**" - against
3,606 excluded on a0b and on a3). So a2 ran with the same local cache and **zero rows from the 3080** -
which is what makes the a2 isolation strong: its stall cannot be the helper tier, because the tier
contributed nothing.

## 8. Confounds and limits

| item | what the evidence shows |
|---|---|
| venue | **the game was DOWN the whole window** - this is not the game-coexistence venue. Pointer: the operator's window brief (the go at ~21:02 said game down) and the P5 baseline's regime row (21:08, immediately before); no in-window artifact records the game's state (the samplers watch the two Radeon VII cards' sysfs only, not the iGPU the game runs on) |
| shape coverage | **every stall was the tg120k first leg**; no windows arm ever ran pp58k, dec144k or tg200k. a0b's legs 2-5 produced no data and none of them stalled on a decode: two died on argparse (--engine-pid: invalid int value: 'null' -> the usage dump, STAGE4-A0B-tg200k.json / STAGE4-A0B-dec144k.json, 739 B each; a0b-legchain.log) and two on **Connection refused** (no server listening while the pair was down, STAGE4-A0B-pp58k.json / STAGE4-A0B-B-tg120k.json). **The cheapest discriminating next measurement is pp58k on a windows arm**: a short, cold read that a stalled engine can still finish if the defect is context-length- or window-count-dependent |
| swap residue | the P5 record (21:08, immediately before this window) names **5.07-5.32 GiB of swap in use as residue from earlier windows**; the a1 leg records show max_swap_used **2,608-2,612 MiB** during the legs, i.e. swap was falling through the window. The window brief's 5.1-5.3 GiB start figure is carried from the P5 record, not re-measured here |
| load | per-boot 1-minute loadavg **spans 2.37-5.92 across the arms** (a0b booted at 3.30, a1 at 5.92, a3 at 2.37) - a spread across arms, not a falling trend; the brief's "~0.9" is not in the boot records |
| n | **one boot per arm**; a0b has two legs by respawn. One leg per shape; a1 is the only complete set |
| stall-arm numbers | no leg records - the thinking-line freezes from the pair logs (section 3) |
| cache | the conversation cache is cleared per boot (diag_boot.sh:105), so every arm's first leg is cold; the tg120k leg was first every time, so the shapes are like-for-like |
| brief corrections carried | the boot loop was 14 generations, not 13; a2 **does** print the CUDA1 448-MiB LOW line (its elog line 76) and the 12.25 GiB CUDA1 free figure is the pre-fill line every a0b/a2/a3 boot prints; the VRAM-exhaustion theory dies instead on a1, the clean arm, at 0 MiB free during a capture |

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
| prod restore | 23:06:00, launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh (the script exists in the tree) with STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261202-pipe.json | logs/prod-...-20261202-230600-3610331.log; launcher env (/proc/3610331/environ) |
| health | ready on :8009, two probe requests 45.6 and 37.5 tok/s | same log |
| engine identity | /proc/3612909/exe -> run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata, sha256 **6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c** (the champion pin) | readlink + sha256sum of /proc/3612909/exe |
| flags | cmdline carries --dflash / --dflash-block 7; **no --mtp and no --pipeline-windows** (grep count 0) | /proc/3612909/cmdline |
| supervisor | state "attached", generation 1, engine_pid 3612909, stage_affinity applied (CPUs 3,5,7,9,11,13,15) | run/prod-swift15-f16kv-mixed-supervisor.json |
| sampler | 1 Hz proc sampler running (pid 3770865, run/stage1-proc-sampler.py --state-file run/prod-swift15-f16kv-mixed-supervisor.json --out run/samples/STAGE1.jsonl --interval 1) | ps |

The pin, the configs and the window logs are left in place as trial artifacts. Nothing was promoted.

## 10. Operator decisions (ruled 2026-12-02, after the oracle round)

Rulings received after the oracle round; they replace this record's earlier recommendation list. IDs follow
the F3 doc's D-numbering convention.

| id | decision | basis | status |
|---|---|---|---|
| **D-P5** | the P5 merge-first residual is **PARKED**; the ~3.5 s binary-level inter-turn TTFT gap gets a **localization lane** | bench/fault-va/out/p5-ttft-baseline-2026-12-02.md @ 3fab6ee7ef (mean 5.8525 s; the >=1% gate under the metric's resolution; the 3.37 s arm-level gap) | **RULED** - the lane is dispatched tonight; report in flight at bench/fault-va/out/p5-ttft-gap-localization-2026-12-02.md |
| **D-AB** | the castagna native A/B window is a **GO** - the next GPU window, after the close-out push | the gfx906 parity guard PASSED bitwise (section 5); the precondition is met | **RULED** - first step of that window: **re-run the parity guard with the output teed to a file** |
| **D-DEFECT** | the windows-2 stall gets a **defect investigation lane** before any re-run of this window | the 5/5 stall, placement/channel/helper-independent, feature-only (sections 3.1-3.2) | **RULED** - the lane is dispatched tonight; report in flight at bench/fault-va/out/windows2-stall-defect-investigation-2026-12-02.md |

Carried, not ruled here: D1 (the MTP fetch + pack) was executed before the window
(bench/fault-va/out/mtp-layer-fetch-record-2026-12-02.md @ 65ba091c99). **D2 (the F3 gate) is not settled** -
this window revises its premise: the F3 doc's D2 sentence still says the gate is "unreachable by
construction", which section 3.4 now refutes (the gates sit 7-16% above a1's best per-shape rate, and
"the windows-2 tuple cannot measure them" is the honest form). The F3 doc's D2 sentence needs correcting -
a follow-up document edit, not a decision taken here.

One engine-side defect is folded to D-DEFECT's scope: a1's elog lines 384/388/392 print
"17592186044276 MiB of VRAM free" (an unsigned underflow) on three window-capture lines. It is not this
record's error and it did not affect the a1 legs; it is an accounting bug for the defect lane.

## 11. Evidence map

| what | where |
|---|---|
| driver failure outputs (a0b, a0b-R2, a2, a0, a3) | bench/fault-va/out/diagnostic-2026-11-28/logs/STAGE4-{A0B,A0B-R2,A2,A0,A3}-tg120k.json |
| the four **harness** failures that explain the missing shapes | bench/fault-va/out/diagnostic-2026-11-28/logs/STAGE4-A0B-{tg200k,dec144k}.json (null --engine-pid usage dumps) and STAGE4-A0B-{pp58k,B-tg120k}.json (Connection refused); a0b-legchain.log |
| a1 leg records (walls, shas, mem blocks) | bench/fault-va/out/diagnostic-2026-11-28/records/STAGE4-A1/*.json and records/STAGE4-A1-B/STAGE4-A1-B-tg120k.json (copies under logs/) |
| pair logs (reading / thinking / done lines) | logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261202-{212941-1601758,214201-2425027,222141-672468,223329-1453585,224453-2209662,225654-3006988,215935-3410855}.log (+ -helper.log twins) |
| window engine elogs | bench/fault-va/out/helper-stage4-window-20261202/logs/stage4-{a0b,a1,a2,a0,a3,p0}-engine.log (a0b's appends across ~15 generations; its tail lines at :1816 belong to the last, request-free generation, not to the stall) |
| boot consoles + envs | .../logs/boot-STAGE4-*.console and .env |
| identity records | .../logs/STAGE4-{A0,A0B,A1,A2,A3}-identity.txt - five, not six: **p0 has none** (it never attached) |
| samplers | .../logs/sampler-STAGE4-*.console |
| the stall watch | .../logs/a0b-gen2-stallwatch.log; .../logs/a0b-legchain.log |
| parity guard source + design | src/kernels/native_moe_decode_parity.cpp (the 10 arms at :247-256); bench/fault-va/out/castagna-native-p1-rescope-lane-report-2026-12-02.md (sections 3-4) |
| P5 baseline | bench/fault-va/out/p5-ttft-baseline-2026-12-02.md @ 3fab6ee7ef |
