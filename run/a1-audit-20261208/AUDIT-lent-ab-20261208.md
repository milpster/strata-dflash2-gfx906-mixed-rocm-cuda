# LENT A/B AUDIT — k1-vs-k2 (2*lent) re-fire, 2026-12-08 19:03:39–19:20:49

Auditor: read-only re-derivation from disk. No :8009 request, no boot, no kill.
Subject adjudication under test: **VOID / non-reproducing (contaminated)**, parent commit `3fb5b4c8f4`.

Legend: <span style="color:#1a7f37">**CONFIRMED**</span> · <span style="color:#c00">**REFUTED**</span> · <span style="color:#b58900">**PARTLY**</span>

---

## 1. ARMS AND IDENTITY

| Check | Evidence | Verdict |
|---|---|---|
| runner md5 | `8993f796f8b127ed7b6ce5fdd16449aa` = wanted | <span style="color:#1a7f37">CONFIRMED</span> |
| lent2 = control k=2 | record + boot log: `.../rpcw-hip/strata` sha `643e8ef16f67…`; variants.json "default" | <span style="color:#1a7f37">CONFIRMED</span> |
| lent1 = treatment k=1 | record + boot log: `.../k1/strata` sha `76fdc2f4f5bac…46ba`; variants.json "lent1" | <span style="color:#1a7f37">CONFIRMED</span> |
| differ ONLY by LEND_K | `diff` of bootcfg speed-lent1.json / speed-lent2.json = paths only (conv-cache dir, exe, sockets, log, trial_note); no knob differs. Pin README + SHA256SUMS + variants.json: k1 "differs from default ONLY by the define" `STRATA_COLD_FILL_LEND_K=1` | <span style="color:#1a7f37">CONFIRMED</span> (pin-doc; binaries not bin-diffed) |
| fill regime | both plans: `--fill-mib "7000"` | <span style="color:#1a7f37">CONFIRMED</span> |
| identity + config-sha | window log: both boots print `/proc/<pid>/exe`, `engine sha OK`, `P_CONFIG sha verified` | <span style="color:#1a7f37">CONFIRMED</span> |
| no retries | window log: both `ARM … OK` first pass; no FAILED/retry line | <span style="color:#1a7f37">CONFIRMED</span> |

Limit: I did not disassemble/diff the two binaries; "only the define" rests on the pin provenance docs (static).

---

## 2. NUMBERS (re-derived from serve lines + records)

Re-fire `speed-lent{1,2}.engine.log`, in-range serve lines and record JSON:

| Metric | lent2 (k=2) | lent1 (k=1) | Source offset (lent2 / lent1) |
|---|---|---|---|
| prefill read | **479.0** tok/s / 167166 ms | **535.0** / 149650 ms | @168629 / @168811 |
| fresh TG | 27.5 (258 gen) | 29.1 (259 gen) | same |
| cached TG | 29.0 (162 gen) | 30.1 (171 gen) | @178584 / @178770 |
| drafts fresh/cached | 174/234, 106/154 | 177/227, 108/173 | same |
| wall_s | 424.995 | 417.825 | records |
| reply sha | `c055ff51fa2d8408…` | `d3ad10917e200653…` | records |

Parent arithmetic re-checked:
- k2→k1 prefill `535.0/479.0-1 = +11.69%` → **+11.7%** <span style="color:#1a7f37">CONFIRMED</span>
- TG fresh `29.1/27.5-1 = +5.82%` → **+5.8%** <span style="color:#1a7f37">CONFIRMED</span>
- TG cached `30.1/29.0-1 = +3.79%` → **+3.8%** <span style="color:#1a7f37">CONFIRMED</span>
- control collapse `479.0/524.0-1 = -8.59%` → **-8.6%** <span style="color:#1a7f37">CONFIRMED</span>
- treatment `535.0/537.2-1 = -0.41%` → **-0.4%** <span style="color:#1a7f37">CONFIRMED</span>

<span style="color:#b58900">**Provenance caveat**</span>: "cached TG" and the second drafts figure come from the **80340-token follow-up request**, which is **not in the leg record** (each record has exactly one `requests[]` entry). That follow-up appears identically in every arm (tile32/tile64/spec4/spec8 too), so it is part of the leg shape and is consistently present frozen-vs-refire — but it is not the driver's recorded request.

Frozen reference values themselves re-confirmed: `524.0` / `537.2` at log line 530 (both arms), matching git records below.

---

## 3. THE THREE RED GATES

Frozen records recovered from git (the on-disk lent records were **overwritten by the re-fire** — same filenames):
- `git show 80dda60925:bench/fault-va/out/speed-window-20261208/records/speed-lent2-speed-lent2-pp80k.json`
- `git show d6d3cdf314:…/speed-lent1-speed-lent1-pp80k.json`

| Gate | Re-fire | Frozen | Verdict |
|---|---|---|---|
| (a) reply byte-identity | `c055ff51…` ≠ `d3ad1091…` | both `3a34f959…` (git) | <span style="color:#1a7f37">CONFIRMED</span> all three differ |
| (b) acceptance identity | 174/234, 177/227 | **161/243 on both** (log line 530; git sha 3a34f959 both) | <span style="color:#1a7f37">CONFIRMED</span> |
| (c) max_swap_used_mib | **3027 both** | **0 both** (git; also tile32/tile64/spec4/spec8 records) | <span style="color:#1a7f37">CONFIRMED</span> |

---

## 4. CONTAMINATION EVIDENCE

| Claim | Evidence | Verdict |
|---|---|---|
| (i) foreign lines inside ranges | lent2: `72046 tokens … 1008 generated` at byte **@130494**, range **91860..178980**; lent1: `73208 … 1653` at **@130584**, range **91906..179169** | <span style="color:#1a7f37">CONFIRMED</span> |
| (ii) driver = one request/leg | `runs = 2 if kind=="tg" else 1`; runner passes `--kind prefill` → 1; one `post()` in the loop; record `requests` length 1 | <span style="color:#1a7f37">CONFIRMED</span> |
| (iii) attribution | prompt sizes (72046/73208) ≠ ours (80066); generation 1008/1653 ≠ ours 258/259; **differs per arm**; served on the :8009 the box's agents ride while prod was down | <span style="color:#b58900">PARTLY</span> |

Attribution, stated plainly: the evidence supports **another local client on :8009 (an agent session)**, not our driver and **not a proven external source** (the engine log records no peer address). "Foreign" is fair as "not ours"; "external" is unsupported.

Extra finding (parent undercounted): the leg ranges also contain **systematic non-driver follow-ups** — `2107 = 2052 reused + 55` and `80340 = … reused + 279/18` — in **every** arm (tile32/tile64/spec4/spec8 too). These are harness/serve-level, not the big foreign pair; the parent's "four foreign serve lines" counts checkpoint/park/prompt lines of the two big requests, so the count is imprecise.

Timing: the 72046/73208 request ran **before** our prefill (sequential queue), so it did not GPU-contend our read directly, but it inflated leg wall (~425 s wall vs 167 s read) and left cache/swap state. Frozen pass had no 72046/73208.

---

## 5. MEMORY-STATE INCONSISTENCY — resolved

Driver sampler (`bench/ab-v0210/rpcprof/ab9_driver.py` `MemSampler._poll`):
- `max_swap_used_mib = (SwapTotal - SwapFree)/1024` from `/proc/meminfo` → **SYSTEM-WIDE**, not per-process.
- `min_avail_mib` = `MemAvailable` → **system-wide**. `max_rss_mib` = engine `VmHWM` → per-process.

Consequences:
- Both arms reading **3027 is expected**, not suspicious — one system counter.
- Preflight logged **4.2 GiB swap already in use**; 3027 MiB is **below** that. So the legs did **not** raise swap above the pre-window level → "the leg caused swap pressure" is **not** proven by `max_swap`. <span style="color:#b58900">Parent overstated</span>.

| Confound | Status |
|---|---|
| min_avail 10587/10799 vs frozen 12767/13322 (git) | <span style="color:#1a7f37">CONFIRMED</span> (~2 GiB lower) |
| swaps/window churn | <span style="color:#1a7f37">CONFIRMED</span> elevated: ours **16.4** (lent2) / **15.1** (lent1) vs frozen **8.3** / **7.3** |
| "9.2 / 16.4 swap events per window" | <span style="color:#c00">**mis-cited**</span>: 9.2 is the **foreign 72046** decode (@1068); 16.4 is ours (@1411) — both from lent2. Our two legs are 16.4 / 15.1. |
| "only 282 MiB / 125 MiB VRAM free" | <span style="color:#b58900">real but mis-cited</span>: lines 81–83 are **boot**, 125 MiB lines 155–167 are verify-window capture — all **before** the leg byte ranges. Tight-VRAM boot state is real; "at the start of this request" is the boot request. |
| 2 steam instances | <span style="color:#1a7f37">CONFIRMED</span> (preflight boot-state capture) |

---

## 6. VERDICT

<span style="color:#1a7f37">**VOID is the correct adjudication.**</span> The window fails same-state on three independent gates (reply sha, acceptance, swap/avail) and carries in-range non-driver traffic; it therefore **neither establishes nor refutes** the k1-vs-k2 delta, and the frozen record stands (recovered intact from git).

Where a parent reason is weak (conclusion unaffected):
- "Control collapsed because of the box" is a plausible **hypothesis**, not established: lent1 also had foreign traffic (73208) yet did not collapse (−0.4%). n=1 per arm, sequential (not interleaved).
- "Swap pressure" via `max_swap=3027` is **overstated** (system-wide counter; below the 4.2 GiB preflight). The real churn evidence is swaps/window.
- "9.2/16.4" conflates a foreign request with ours.

Clean-window preconditions — corrected/extended:

| Precondition | Gateable today? |
|---|---|
| swap in use ≤ threshold (0 ideal) | check yes (free/swapon); force no |
| min_avail ≥ ~13 GiB | <span style="color:#1a7f37">yes</span> (free) |
| no steam | <span style="color:#1a7f37">yes</span> (`ps -C steam`) |
| exclusive :8009, agent traffic blocked | check partial (`ss` established conns); **blocking is aspirational** (needs firewall/port isolation) |
| same-boot interleaved arms | **aspirational / impossible** for two different binaries — realizable as **interleaved across boots (A,B,A,B) same day** |
| n ≥ 2 | yes (needs GO) |
| **in-range serve lines == driver's only** (abort/void if any non-driver line) | <span style="color:#1a7f37">yes</span> — `lent_ab_evidence_20261208.py` already extracts the slice; add the assertion |
| **frozen record archived from git** (same-filename reuse overwrote it) | <span style="color:#1a7f37">yes</span> — pin the frozen JSON to a distinct path |

---

## 7. SEPARATE PROD ITEM — gen-1 stall

<span style="color:#c00">**OPEN DEFECT / regression risk — needs a ticket.**</span> Not benign.

- Gen-1 engine log `20261208-193720-409516.log`: `[strata] reading the prompt: 53 of 58 tokens, 1 s so far` → `[strata] done: 4 tokens in 1 s (42.9 tok/s)`. The request **completed in 1 s**.
- Supervisor (`tools/mixed_gpu/pair_supervisor.py:486–498`) arms `reading` at the read tick and clears it **only** on `REQUEST_DONE = "strata serve: prompt N tokens"`, a new `READ_TICK`, or `GENERATION_TICK = ^\[strata\] .+: N of (budget|max) `.
- This engine logs `[strata] thinking capped at 4 of max_tokens 8…` ( **no colon** → GENERATION_TICK miss) and `[strata] done:` (not REQUEST_DONE). So the watchdog stayed armed and SIGTERMed a healthy generation after 600 s.
- Same class as the 2026-11-07 false prefill-watchdog event; fix `88f6bced4d` (journal `journal/supervisor-stall-2026-11-07.md`) is **present** in the deployed supervisor (lines 41,490) but **does not match this engine's wording** → residual gap.
- Gen-2 attached (supervisor json: engine_pid 691283, exe 76fdc2f4…) and gen-2 log shows a real 77,718-token request progressing, so it recovered — but the same idle-after-request pattern will re-arm after 600 s of quiet.

One-line recommendation: **watch / investigate-now → open a ticket** to extend `GENERATION_TICK` for "thinking capped at N of max_tokens" and add `[strata] done:` to `REQUEST_DONE`.

---

## 8. TEMP-0 NOTE

<span style="color:#1a7f37">**Agree with the parent.**</span> A temp-0 reply-sha mismatch is a bug-class result, never noise. Here three different shas (frozen, control, treatment) with identical prompt bytes `e0f53e97…` under a define documented as compute-neutral means either the define is not compute-neutral or box state changed routing — an open bug-class signal this window **cannot** settle. It is neither explained nor retired here.

---

## OVERALL

Every **load-bearing** reason re-derives from disk: identity/fill clean, numbers and deltas exact, all three red gates real, and the two big foreign requests genuinely inside the recorded byte ranges from a non-driver source. Two subsidiary citations are imprecise (swap "pressure" via a system-wide counter; 9.2/16.4 conflating a foreign decode; VRAM warning is boot-time), and the "control-collapse" mechanism is unproven — **none of these change the conclusion**. The window leaves the k1-vs-k2 delta unsettled and the frozen record intact. The gen-1 stall is a real, separate open defect.

LENT-A/B AUDIT: SUSTAINED
