# Oracle review — gfx906 BLOCK 1 visibility root cause and the parity verdict (2026-12-03)

Review of guard-visibility-root-cause-parity-verdict-2026-12-03.md against the probe-battery logs, the
corrected runner, the two earlier guard reports, the amended window record, and — new in this review — the
window's own per-leg artifacts (logs/A*-r*-leg.json, logs/A*-r*-engine.log, window-progress.tsv).
Read-only: no GPU work, nothing touched on :8009, no build. Everything below is from files on disk.

VERDICT: **ACCEPTED for the root cause and the guard fix; REJECTED for the parity verdict's use as an
exoneration of the kernel, and for consequences (b) and (c).** The visibility trap is real, measured and
reproducible, and CUDA_VISIBLE_DEVICES=0,1 is the right fix. But the canonical PASS is a **single-run**
bitwise-contract check, and the window's own leg data shows the arms' divergence is **same-config,
boot-to-boot nondeterminism confined to the knob path, with A0 byte-stable**. That is the signature of a race
in the new kernel path, not of expert sourcing. The kernel is not exonerated; the native_moe defect report
stays open.

## 1. The root cause: the trigger is proven, the mechanism sentence is not

What the logs prove, in order:

| claim | evidence | status |
|---|---|---|
| unset visibility -> 3 HSA GPU agents | guard-amd-log-level3.log:2 "Enumerated GPU agents = 3"; three "Gfx Major/Minor/Stepping: 9/0/6" blocks (:8, :13, :18) | PROVEN |
| the third agent is the iGPU | its SDMA masks are 0x1/0x1 (:18-19) vs 0x3/0x3 for the two Radeon VIIs; dev 0 is a Radeon VII (regprobe-guard.log:1) | PROVEN (identity), see §1c for numbering |
| the failure is at fatbin registration, before any launch | hip_fatbin.cpp:254/:109/:112 then hip_platform.cpp:703 hipErrorNoBinaryForGpu (guard-amd-log-level3.log:20-24); the same-TU probe kernel quantize_q8_1_rows also fails (:66) | PROVEN |
| the whole fatbin is unbound, so no parity arm ever ran in that env | probe line "quantize_q8_1_rows: invalid device function"; dequant likewise (see §1d) | PROVEN |
| the code object itself is good | regprobe-guard.log: hipModuleLoadData "no error", hipModuleGetFunction "no error" | PROVEN |
| the engine never hit it | zero "Cannot find CO" in every logs/*-engine.log (68 fatbins each) | PROVEN |
| 0,1 visibility -> pass | guard-vis01.log and native_moe_decode_parity_canonical.log identical except one trailing hip_fatbin line; exit 0 + PASS | PROVEN |

### 1a. Why the iGPU matters even though the guard launches on dev 0

It never reaches a launch on dev 0. Registration is process-wide: __hip_module_ctor runs from .init_array,
iterates the process's agents, and a missing code object for **any** of them returns hipErrorNoBinaryForGpu
and leaves the module unbound (guard-amd-log-level3.log:20-24; the "continue parsing remaining modules" at
:24 is the module-level bail-out). That is why the plain 1-row probe kernel in the same TU fails too (:66).
The report's "the guard launches on dev 0" framing is therefore misleading; the correct sentence is "the
module is never bound, so no launch on any device is a kernel result".

### 1b. The ISA-matching story is internally inconsistent — rewrite it

The report says the iGPU "cannot be matched by the bare 'amdgcn-amd-amdhsa--gfx906' triple"
(report:13-17). That cannot be the discriminator as stated:

- the bundle target really is bare: clang-offload-bundler --list on regprobe/guard.hipfb prints exactly
  `hipv4-amdgcn-amd-amdhsa--gfx906` (one bundle), and strings on guard/dequant/engine show only
  bare gfx906 (2 / 2 / 136 occurrences; no feature-qualified triple anywhere);
- dev 0 demands `amdgcn-amd-amdhsa--gfx906:sramecc+:xnack-` (canonical log:2) and **matches** that bare
  bundle when the iGPU is hidden. So HIP's matcher already tolerates a feature-qualified agent against a bare
  bundle. Under the same rule the iGPU would match too;
- the missing-ISA set printed at hip_fatbin.cpp:109/:112 has **one** entry, and it is the same string dev 0
  reports. If the iGPU's ISA string differed (e.g. sramecc-), :112 would list a second line. It does not.

So the log does not identify which agent failed, and the bare-vs-qualified mismatch is not the differentiator.
What is proven is: **the presence of a third GPU agent makes registration fail**. Two coherent candidate
mechanisms remain, and the report picks neither with evidence:

1. the iGPU is a true gfx900 agent; the override re-labels it gfx906 for HIP's property/ISA-name path, but the
   loader still rejects a gfx906 code object for the real gfx900 agent, and the message shows the overridden
   name;
2. an agent-composition/count effect inside ROCclr's registration that is not ISA-string matching.

Both are cheap to split, and the split is worth one run because it decides whether the trap is "the iGPU" or
"more than one GPU agent". Do it with AMD_LOG_LEVEL=3 and the probe's device name printed:

| run | expected if the iGPU is the trigger | expected if agent count is |
|---|---|---|
| CUDA_VISIBLE_DEVICES=0 | pass (1 Radeon VII) | pass |
| CUDA_VISIBLE_DEVICES=2 | fail, "Cannot find CO" | pass |
| CUDA_VISIBLE_DEVICES=0,2 | fail | fail |

Also: with 0,1 the passing run has **no measured agent count** (the canonical and vis01 logs are at default
log level). "Enumerated GPU agents = 2" is inferred, not shown. One AMD_LOG_LEVEL=3 run in the canonical env
closes it; the guard should also print hipGetDeviceCount and each device's name, which would have made this
trap visible on day one.

### 1c. Agent numbering: the report's "agent 0 = iGPU" is not HIP's numbering

rocminfo's agent 0 is the iGPU, but HIP's device 0 is a Radeon VII (regprobe-guard.log:1;
A0-r1-engine.log:27 "GPU 0: AMD Radeon VII"; device 1 also gfx906). The engine's 0,1 are the two Radeon VIIs.
Say "the iGPU is the third GPU agent in HIP's enumeration", not "agent 0", or the 0,1 fix reads as
"Radeon VII + iGPU".

### 1d. The dequant falsification is real, and it is stated correctly for the unset env

dequant-amd-log-level3.log:40 hipLaunchKernel "Returned hipErrorInvalidDeviceFunction", then the memcpy back
and "10735816 mismatched" with "first mismatch at element 0 (block 0, offset 0): cpu -0 gpu 0" — the output is
the untouched memset pattern. Round 1's "dequant launches (content mismatch only)" is dead. Scope it: this
was the unset-visibility env; nobody ran dequant under 0,1 in this window, so do not generalise to "dequant
never launches".

## 2. The parity PASS: valid for the contract, not for the arms

The canonical run is a valid discriminator for three things and an invalid one for a fourth:

| question | canonical PASS answers it? | why |
|---|---|---|
| is the guard runnable on gfx906 at all | YES | exit 0, probe launched, PASS line |
| is the visibility env the trigger | YES (with §1b caveat) | identical binary/libs, only visibility differs |
| is the mapping contract bitwise on the tested geometries, one run | YES | 70 arm lines + PASS, reproduced twice byte-identically (canonical vs vis01 differ by one trailing log line) |
| does the arms' sha divergence live outside the kernel | **NO** | see §3 and §4 |

The guard covers 7 quant/geometry pairs x 10 knob configs, including the 4-entry LDS_NT chunk
(native_moe_decode_parity.cpp:399-410). It does **not** run the model: no expert routing, no 48-layer stack,
no real KV, no speculative-verification batch, and each arm is run **once**. A race that manifests on some
boots is exactly what a single run misses.

## 3. The arms' divergence is a token-count divergence, and the "3 of 10 matched" are the 526/799 legs

This is the finding that reverses consequence (b). From each leg's elog slice (elog_start/elog_end in the leg
json), the generated-token counts:

| leg | req0 tokens | req1 tokens | sha | == A0 |
|---|---|---|---|---|
| A0-r1 | 526 | 799 | dfbc3bf43f65 | yes |
| A0-r2 | 526 | 799 | dfbc3bf43f65 | yes |
| A1-r1 | 526 | 799 | dfbc3bf43f65 | yes |
| A1-r2 | 564 | 512+344 | 2b268ae56a24 | no |
| A2-r1 | 724 | 512+259 | 7a1ebec45840 | no |
| A2-r2 | 548 | 759 | 1f33d57b5c8e | no |
| A3-r1 | 583 | 710 | a45fb08e82bf | no |
| A3-r2 | 765 | 690 | 1c40a85c31dd | no |
| A4-r1 | 591 | 512+350 | b7dbc851920a | no |
| A4-r2 | 526 | 799 | dfbc3bf43f65 | yes |
| A5-r1 | 512 | 302+442 | b58eecc37d07 | no |
| A5-r2 | 526 | 799 | dfbc3bf43f65 | yes |
| A6-r1 | 636 | 814 | 08d9c48830e3 | no |
| A6-r2 | 516 | 490 | b08d17238593 | no |

The sha equals A0's **iff** the leg generated 526/799. Every diverging leg stopped at a different EOS. The
window record's "3 of 10 matched" is exactly those three legs; its own note that A5/A6 were faster because of
shorter generations is the same fact, not a separate one. The sha gate as implemented is therefore a
stop-point gate, not a bitwise comparison of equal-length completions. That does not make the divergence
benign — a different EOS at temp 0 still means the logits diverged at some token — but it changes what the
guard must be compared against.

## 4. Same config, two boots, different output: the kernel is NOT exonerated

All 14 recorded legs are identical except the knob:

| property | value in all 14 legs |
|---|---|
| engine binary | run/castagna-ab-pin-20261203-fix1/rpcw-hip/strata, sha 28c31860 |
| args | --vram-reserve-mib 512 --vram-reserve-later-mib 818, --mmap-experts path, 4190 slots |
| derived cache | "expert cache auto: 11.14 GiB free ... -> 4190 slots" in every log |
| helper | 4600 slots, 7500 MiB fill; "13873 of 24576 ranked pairs eligible (10703 held by a cache)" in every log |
| expert path | mmap in every leg (the "arena / 256 MiB" lines belong to the failed 02:27-03:07 pre-fix boots appended earlier in the same logs) |

Within that identity, A0 is byte-stable across its two boots (526/799, dfbc, and identical hit counts
463716/473925, identical 54075 PCIe reads), while the knob arms flip: A1-r1 526/799 -> A1-r2 564/512+344;
A4-r1 591/512+350 -> A4-r2 526/799; A5-r1 512/302+442 -> A5-r2 526/799. A4 and A5 are clean same-config pairs
(both rounds mmap/512). So: **same binary, same args, same env, same cache, two boots, different output, only
when a knob is set.**

That is nondeterminism on the knob path, and the release path is stable across the same window. The
report's consequence 2 ("the KERNEL is exonerated; the cause lives in expert sourcing / harness / arms env")
is the opposite of what the leg data says: there is no expert-sourcing, harness or env variable left between
the legs — they are byte-identical in config, and A0 is stable across it. The only remaining variables are the
boot and the kernel path. Parsimony points at the kernel path.

Residual confound to name, not to hide: the 3080 helper is a separate process restarted per boot; its
internal fill timing could in principle vary. A0's identical hit counts across two boots argue against it
affecting the numerics, but it is not formally excluded for the knob legs.

What would settle it (all cheap, none run here):

1. **Repeat the guard N times (e.g. 20) in the canonical env** and compare. One MISMATCH confirms a race in
   the kernel; 20 identical runs is meaningful evidence against one.
2. **Repeat one knob arm twice in the same boot** (two identical requests back-to-back). Same boot, different
   output = within-boot race; same output = boot-state.
3. **Run one knob arm with --spec 0** to remove the draft/verify path from the variable set.
4. In the driver, record per-request generated-token count and the **first differing token index** vs A0, not
   just the sha. "Diverges at token 137" is actionable; "sha differs" is not. Record the stop reason (EOS vs
   max_tokens vs stop string) beside it.

## 5. Consequences: what stands and what falls

| # | report's claim | verdict |
|---|---|---|
| a | the guard never showed a kernel defect; parity PASS | **PARTIAL.** PASS on one run per geometry; "never showed a defect" is true but weak. Scope the design-contract claim to "one deterministic run, 7 synthetic geometries". |
| b | the arms' divergence is real but the KERNEL is exonerated; cause is expert sourcing / harness / arms env | **REJECTED.** §4: identical config across all 14 legs, A0 stable, knob path unstable. The kernel path is the leading suspect. |
| c | the INVALID amendment's premise (a native_moe defect report) is falsified; the INVALID verdict stands | **REJECTED as stated.** The INVALID verdict stands, but the premise is **not** falsified: a single PASS does not clear nondeterminism, and the same-config divergence supports the defect report. The report is open. |
| d | round-1's ISA-repair commits (d9fd3c900b, 14b9b45db0) are moot | **ACCEPTED.** The ISA story is dead; keep only the 77-skip/ISA-print hygiene, and credit 18a2755/05c7817's in-run probe — that probe is what made this diagnosis possible (its "PROBE ... launched" line is in the passing log). |
| e | the 12-02 console PASS is consistent with a console that had visibility set | **ACCEPTED as an unconfirmed hypothesis only.** Keep the record's "NOT reproducible"; do not let it carry weight. Note it would have shown 70 arm lines, not 71. |

## 6. The 71/71 figure is wrong: it is 70/70, and the runner's own grep is the source

grep -c 'bitwise' returns 71 in all three logs because the **PASS line itself contains the word**
("PASS (every delta bitwise the release)"). The arm-line count is 70 in all three:

| log | indented arm lines | 'bitwise' grep hits |
|---|---|---|
| native_moe_decode_parity_canonical.log | 70 | 71 |
| guard-vis01.log | 70 | 71 |
| parity-guard-cuda-sm86.log | 70 | 71 |

The report states "71/71 arm-geometry lines" (report:46) and "71/71 there too" (report:50); the commit
message 7a24eecf9c repeats "PASS 71/71 bitwise". This is exactly the error both round 2 (round2:135-140) and
my round-1 review (§10) warned against, and it propagated because run_parity_guard_gfx906.sh:24 prints
`grep -ac 'bitwise'` = 71. The PASS verdict is unaffected; the count is not, and a number that is copied from
the wrong grep undermines the report that certifies it.

## 7. Provenance: the canonical PASS names no binary

The report certifies a PASS without the guard's sha, and the runner prints the sha **before** the tee
(runner:15 vs :19-20), so it never enters the log. The binary on disk now is
build-native-906-ab3/native_moe_decode_parity = 4c448747405a0d9e..., mtime 15:40:26 (round 2 saw it rebuilt
four times today). Round 1's review flagged the opposite failure (certifying a sha that did not run); this is
the same defect with the sign flipped. Pin the sha in the report and put it inside the tee.

## 8. The earlier reports need banners the parent's list does not cover

- guard-invalid-device-function-root-cause-2026-12-03.md:8 banners the ISA claim, but **line 25 still reads
  "dequant_s2_parity | 0 | kernel LAUNCHES (content mismatch only)"**, and §0 does not cover it. Add: "§1's
  dequant row is superseded: in the unset-visibility env dequant does not launch; hipLaunchKernel returned
  hipErrorInvalidDeviceFunction and the 10,735,816 mismatches are the memset pattern
  (dequant-amd-log-level3.log)."
- guard-invalid-device-function-round2-2026-12-03.md:134 and
  guard-invalid-device-function-root-cause-2026-12-03.md:93 both **prescribe the failing env** ("BOTH
  visibility vars must be cleared"). That instruction is now known to be wrong and must be struck, not just
  superseded by the runner. Round 2's §5 probe list is otherwise still the right method.
- The report's line 63 ("the only guard that seemed to launch (dequant) checks return values") is wrong: the
  dequant log proves the launch return was not acted on — it printed a 10.7M-element mismatch and carried on.
  Drop the contrast; the reporting asymmetry is real but dequant is not an example of return-value checking.

## 9. The runner: right variable, wrong hygiene

Current env (runner:19): `env -u HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES=0,1 LD_LIBRARY_PATH=... HSA_OVERRIDE=9.0.6`.

| item | verdict |
|---|---|
| CUDA_VISIBLE_DEVICES=0,1 | **RIGHT.** It is the engine's own env (configs/A0.json:80), and it is the only delta against every failing run. |
| also set HIP_VISIBLE_DEVICES=0,1? | **NO.** One source of truth. ROCclr's precedence between the two is version-dependent; setting both hides a precedence difference instead of mirroring the engine. Keep only CUDA_VISIBLE_DEVICES=0,1. |
| ROCR_VISIBLE_DEVICES | **NOT CLEARED.** Round 1 §10 and round 2 §6 both said to clear it; the runner inherits it. Add `-u ROCR_VISIBLE_DEVICES`. |
| sha in the log | **MISSING.** Move sha256sum inside the tee (§7). |
| bitwise count | **WRONG HELPER.** :24 counts 71 (PASS line). Use `grep -acE '^  .*bitwise$'` = 70, and print the PASS line separately. |
| exit 77 | **UNLABELLED.** It propagates, but the message says only "exit=$RC". Print "SKIP, never pass". |
| proof of visibility | **ABSENT.** Add one documented AMD_LOG_LEVEL=3 run and grep "Enumerated GPU agents = 2", or have the guard print the device count. |

## 10. Exact edits the window record needs (window-record-2026-12-03.md)

The parent's proposed second correction ("premise falsified") is the wrong one. The INVALID verdict stands
**and so does the premise**. The edits:

1. **:15 (§2).** Replace "FAIL ... env-independent" with the measured truth: the guards fail when the process
   sees all three HSA GPU agents (CUDA_VISIBLE_DEVICES unset; the iGPU is the third) and pass with the
   engine's visibility (0,1): native_moe_decode_parity_canonical.log, 70/70 arm lines + the PASS line; the
   trap is registration-wide (guard-amd-log-level3.log). Keep "the 12-02 console-only PASS is NOT
   reproducible"; add "consistent with a console that had visibility set — unconfirmed".
2. **:15.** Correct "71 match lines" to 70 arm lines (the 71st grep hit is the PASS line).
3. **:28 (§4 AMENDMENT).** Do not say the premise is falsified. Add: the guard PASS clears the mapping
   contract for 7 synthetic geometries in one run; it does not clear nondeterminism. All 14 recorded legs ran
   the same binary (28c31860), args (512/818, mmap, 4190 slots, 13873/10703) and env; A0 is byte-stable
   (526/799 both boots) while the knob arms flip (A1, A4, A5 pairs as in §3/§4). Same config, different
   output = nondeterminism on the knob path; the defect report stays OPEN.
4. **:28.** Correct "3 of 10 matched": those three are exactly the legs that generated A0's 526/799 tokens;
   the other seven stopped at different token counts. Record the token count beside every sha; a length
   mismatch is a different outcome from a bit mismatch.
5. **:31.** Replace "PASS = the kernel is bitwise-clean and the divergence lives elsewhere" with "PASS = the
   mapping contract holds in one run; the divergence question needs repeated guard runs and a same-boot arm
   repeat".
6. **:28 or §2.** Add the dequant falsification (round-1's "dequant launches" is false in the failing env; the
   mismatches are the memset pattern).
7. **§6 confounds.** Add: (i) the visibility trap — unset CUDA_VISIBLE_DEVICES gives 3 agents and an unbound
   fatbin, parity must use 0,1, never unset, and an empty string is worse; (ii) the engine logs are
   **appended** across boots — the first "engine started" line in A*-r1-engine.log is the failed 02:27-03:07
   pre-fix boot, and the recorded leg is the **last** boot (slice by the leg json's elog_start/elog_end); this
   review nearly mis-read it, a reader will too; (iii) all 14 legs share the derived cache (4190 slots) and
   helper eligibility (13873/10703), so expert sourcing is not a between-leg variable in this window.
8. **:60 (§7).** Close the "gfx906 parity-guard invalid device function" follow-up as an env trap; add
   "guard PASS 70/70 (one run); repeat the guard for nondeterminism; the native_moe defect report stays open".

## 11. Salvage list

KEEP
1. The visibility root cause and the 0,1 fix — measured, reproducible, and the correct operator action.
2. The dequant falsification — correct and important (scope it to the unset env).
3. The whole-fatbin-unbind reading (probe kernel + registration log) — this is the clean part of the diagnosis.
4. The regprobe result (load + resolve succeed) — the code object is good.
5. The lib-version and override controls — both exclude their variables, with the caveat that the "override
   unset" run is weak because the binary re-applies the override (guard-no-override.log:1).
6. 18a2755/05c7817 (in-run probe, drain) — the instrumentation that found this.

DROP / REWRITE
1. "the iGPU cannot be matched by the bare triple" — unproven and inconsistent with the single missing-ISA
   entry and dev 0's own bare-bundle match. Rewrite as "a third GPU agent poisons registration", then run the
   three splits in §1b.
2. "71/71" — it is 70/70; fix the report, the record and commit 7a24eecf9c's message.
3. "the KERNEL is exonerated" and "the cause lives in expert sourcing / harness / arms env" — rejected by the
   leg data (§4).
4. "the INVALID amendment's premise is falsified" — rejected; the premise stands and the defect report is open.
5. "the only guard that seemed to launch (dequant) checks return values" — false (dequant log).
6. "agent 0 = the iGPU" — not HIP's numbering; the iGPU is HIP device 2.
7. Round 2's "clear BOTH visibility vars" instruction and round 1's "dequant launches" row — banner both.
