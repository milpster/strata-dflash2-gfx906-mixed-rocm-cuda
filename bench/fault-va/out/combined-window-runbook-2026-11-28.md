
# Runbook — the combined validation window (W6 re-run + P4a FP16 arm + W2 parity pair)

**Status:** plan only, written read-only on 2026-11-28. Nothing here was booted, no GPU work, nothing on
`:8009`, no source edits. **Executor:** a remote lane, **after batch 4 is oracle-APPROVED** (the approval note
cited in §1). The binary is a **placeholder** here: `<BATCH4_SHA>`, pinned at dispatch (§1.3).

**Authority.** The routing note's item 4 (`bench/fault-va/out/gates-routing-2026-11-28.md` §5, row 4) and the
plan's §3.2 discipline (`journal/engine-optimisation-plan-2026-11-27.md:405-427`) and §4.8 (one problem per
window, acceptance before numbers, nothing promotes). Every number below is cited to tonight's record or to a
source line; accepted where measured, called *predicted* where not.

**The three items, one boot budget:**

| # | item | batch-4 code it rides | tuple | legs | own ledger |
|---:|---|---|---|---|---|
| 1 | **W6 re-run** — the fixed cap | item 1: `group_cap_rows` -> T + 4*avg (`prefill.cpp:1742`) + the per-stage `STRATA_PREFILL_DUMP_R` path (`:7155-7170`) | MMQ=1, helperoff (`STRATA_PREFILL_HELPER=0`, `STRATA_PREFILL_CPU_SHARE=0`) | 2 dec144k legs (control, fold) | `records/W6ctl`, `records/W6fold` |
| 2 | **P4a FP16 arm** — the fold on the served path | item 2: `STRATA_PF_DM_GROUP_F16=1` (the FP16 group-sizing patch + its fail-closed check) | the **served** tuple (helper on, `STRATA_PREFILL_MMQ=0`) | 2 dec144k legs (control, fold) | `records/P4aC`, `records/P4aF` |
| 3 | **W2 parity pair** | item 3: `print_state_hash(L=resume)` at the mount site | served tuple, `--adapt-swaps 0` | 2 boots, seam2 each (anchor on / off) | `records/W2off`, `records/W2on` |

**Excluded on purpose:** the routing's `--short-read 160` arm (§4 there) is the **operator's [config]** call. It is
**not** an arm of this window. It is a rider the operator may authorise separately: one boot, the W8 shapes
(94 / 2,052 / 58k cold, `STRATA_PREFILL_RING` 8 / 64 / 256), acceptance per plan P5 (`:306-348`).

---

## 1. Pre-flight — hard gates, each must PASS before boot 1

Every gate is a refusal, not a warning. Tonight's harness already refuses this way (`gb_boot.sh:74-78` refuses
a requested knob absent from `/proc/<engine>/environ`; `make_gates_config.py:42-49` refuses an overlay that
edits the tuple).

| # | gate | how it is proved | refuse if |
|---:|---|---|---|
| 1.1 | **batch 4 APPROVED** | the oracle's approval note **cited by path + sha256 in the report's §0**, naming the binary sha it approved | no note, or the note's sha != the built binary's sha |
| 1.2 | the tree is the approved one | `git -C /mnt/srcds/Strata-wt-helper-ipc status --short` shows **no** modified `src/` file beyond the approved commit; `git log -1 --format=%H` = the approved HEAD | tracked dirt in `src/`, `include/`, `serve/` |
| 1.3 | **pin the binary** | `sha256sum /mnt/srcds/Strata-wt-helper-ipc/build-906/strata` -> write it as `<BATCH4_SHA>` into this runbook, into `gb_boot.sh`'s "want" string (today `f7cd2f81...`, `gb_boot.sh:60`) and into every arm's identity file | built binary older than the approval, or its sha != the approved one |
| 1.4 | the three code sites exist in the binary | `prefill.cpp` `T + 4 * avg` (`:1742`), the `.{stage_lb_}` dump suffix (`:7155-7170`), a `print_state_hash` call at the mount site where `restored N tokens (live|checkpoint)` prints (`generate.cpp:20152-20162`) | any missing: stop, the arm cannot be asked |
| 1.5 | **prod up and verified serving** | `/health` **and** one real completion (`POST /v1/chat/completions`, ~8 tokens) — health alone is not enough (lane rule: "health-ok is not enough; probe with a real completion") | no completion, or the supervisor state file `state` != `attached` |
| 1.6 | no local-lane agent mid-turn | the operator/parent confirms; this window **stops prod** (`gb_stop.sh`) for its whole duration | a subagent riding `:8009` |
| 1.7 | corpus | `sha256sum bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin` = `65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0` (796,618 B, 143,893 tokens) | sha != — no leg fires |
| 1.8 | **disk headroom** | `df -B G /mnt/srcds` **>= 20 GB free** before **every** boot; each boot's `cache/` is `rm -rf`'d after its leg is collected | < 20 GB. Measured today: **45 GB free (96 % used)** while `--conversation-cache-disk-mib 40960` allows 40 GB of parked sessions per boot (tonight 35 GB were collected and removed) |
| 1.9 | box state | `cat /proc/loadavg`, `awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo` ~ 54-55 GiB (tonight 54,945-55,103 MiB at boot), no game running that is not the operator's own profile | memory below ~45 GiB available, or an unaccounted load |
| 1.10 | quiet | `gb_stop.sh` has run and `/tmp/opencode/rpc-head/check-quiet.sh` reports quiet (no engine, no supervisor, no helper) | anything alive |
| 1.11 | harness present | `gb_boot.sh`, `gb_leg.sh`, `gb_stop.sh`, `gb_restore_prod.sh`, `make_gates_config.py`, `w2_seam2.py`, `dump_cmp.py`, `ab9_driver.py`, `records.py`, `stop-all.sh`, `check-quiet.sh` all readable | a script is missing or changed from tonight's sha (the harness is reused verbatim, §3) |
| 1.12 | prod pin for the restore | `gb_restore_prod.sh` asserts engine `20b86c87...` (`:34`) and helper `9d16742d...` | prod cannot come back -> the window's exit condition fails |
| 1.13 | **the fold repair is in the binary** (added 2026-11-28, the fold-review's N1) | `strings /mnt/srcds/Strata-wt-helper-ipc/build-906/strata \| grep -c 'an expert of'` >= 1 — the refused-shape text only the sub-range repair emits (`78a225ffac`) — and that binary's sha256 is the one the approval note names as `<BATCH4_SHA>` | the string is absent: a pre-repair binary, whose A1.1 would be judged by a refusal that is a cap finding, not a fold result |

**Pre-flight artefacts:** `bench/fault-va/out/combined-2026-11-28/preflight.txt` — the 13 gates, each with its
command and its output, plus the batch-4 approval note's path and sha256, and `<BATCH4_SHA>`.

---

## 2. Boot budget, order, and cost

### 2.1 The measured cost basis (tonight, same box, same harness)

| element | measured | source |
|---|---|---|
| boot -> `/health` ok | **50-60 s** | `window-04-w6c2-boot.log` 12:19:23->12:20:13; `window-04-w6f2-boot.log` 12:30:44->12:31:34 |
| dec144k **prefill** leg (cap 16, one request) | **527 s** | `window-04-w6c2-leg.log` (`wall_s 527.26`) |
| dec144k **tg** leg (cap 1024, request 1 + cached 2) | **565-604 s** | `window-02-w1-leg.log` (547.1 + 18.4 = 565.5); `window-04-w6c-leg.log` (548.6 + 55.1 = 603.7) |
| one boot + one leg + stop/drain | **~12 min** | 12:19:23 -> 12:30:44 spans boot + 527 s leg + `gb_stop.sh` |
| one W2 seam boot (read + park + continuation) | **~14-15 min** | `window-03-w2c-boot.log` 11:34:51 -> next boot 11:49:12 |
| the whole gates bundle | **8 boots, 7 legs, 134 min** | report header: 10:23-12:37 CET |

### 2.2 The six boots, in order

Order rationale: the two W6 arms are one shape and must be adjacent (same binary, same tuple, back-to-back);
the FP16 pair likewise; the W2 pair last so that any late harness change cannot invalidate the two GPU items
already collected. `gb_stop.sh` after **every** boot. Prod is restored **once at the end** (lane rule: prod comes
back up only right before a subagent is needed), except that the parent may ask for `gb_restore_prod.sh` between
items — in which case it is a full stop + boot + sha assert, ~2 min.

| boot | key | config (derived, §3.1) | tuple + knobs (all proved in `/proc/<engine>/environ` except the argv change) | leg |
|---:|---|---|---|---|
| **B1** | `W6ctl` | `W6ctl-config.json` | helperoff: `STRATA_PREFILL_HELPER=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_PREFILL_MMQ=1`, `STRATA_PREFILL_TIMING=1`, `STRATA_PREFILL_DUMP_R=<out>/W6ctl/r.bin`; fold **off** | `gb_leg.sh W6ctl ... prefill 16` |
| **B2** | `W6fold` | `W6fold-config.json` | B1 + `STRATA_PF_DM_GROUP=1` | `gb_leg.sh W6fold ... prefill 16` |
| **B3** | `P4aC` | `P4aC-config.json` | **served** tuple (base env unchanged: `HELPER=1`, `CPU_SHARE=auto`, `MMQ=0`), `STRATA_PREFILL_TIMING=1`, `STRATA_PREFILL_DUMP_R=<out>/P4aC/r.bin`; fold off, F16 gate off | `gb_leg.sh P4aC ... prefill 16` |
| **B4** | `P4aF` | `P4aF-config.json` | B3 + `STRATA_PF_DM_GROUP_F16=1` (and `STRATA_PF_DM_GROUP=1` **iff** the batch-4 code requires both — the approved note says which; the boot's `/proc/environ` proof must show exactly that set) | `gb_leg.sh P4aF ... prefill 16` |
| **B5** | `W2off` | `W2off-config.json` | served tuple + `STRATA_STATE_HASH=1`, `STRATA_CKPT_REREAD=1`, `STRATA_GEN_ANCHOR=0`; args **+ `--adapt-swaps 0`** (§3.2) | `w2_seam2.py` (reply cap 1024, cont cap 64) |
| **B6** | `W2on` | `W2on-config.json` | B5 with `STRATA_GEN_ANCHOR=1` | `w2_seam2.py` (same) |

**Estimated wall:** 2 x ~12 min (W6) + 2 x ~12 min (FP16) + 2 x ~14.5 min (W2) = **~78 min of boots**, + pre-flight
~10 min + final prod restore ~5 min => **~95 min** (range **85-115 min** on tonight's spread). The estimate is
measured, not assumed: it is tonight's 8-boot/134-min bundle scaled to 6 boots with the W2 boots at their
measured 14.5 min.

### 2.3 Legs — exactly one per boot, and why

The regime is operator-set (`journal/testing-regime-2026-11-28.md` §1-§2): corpus `dec144k`, sha
`65594503...`, 143,893-token infill, cap 1024, shape `tg`. **Coldness forces one cold read per boot** (the
boot's own conversation cache is empty; a second read in the same boot is a restore, `reused > 0`). Items 1 and 2
therefore use `--kind prefill --max-tokens 16` — the shape tonight's W6 used (`window-04-w6c2-leg.log`,
`kind=prefill cap=16`): it produces the full cold prefill, the per-chunk phase table, the per-stage dump and
request-1 wall, and costs 527 s against the tg leg's 604 s. It is a `dec144k` leg (same corpus/sha); it is not a
TG row and is never billed as one (`records.py` keys it `0gen`).

Reps: **n = 1 per arm**. The plan's W6 asks 2-3 cold reads (`:405-427`), but tonight's bundle spent 134 min on
8 boots and each rep costs a boot; one control and one fold arm at the same shape, same night, same binary is
the comparable pair §4 needs. A second rep is a rider the operator may fund (+2 boots, +~25 min).

---

## 3. Harness reuse — verbatim, plus three declared deltas

Reused **unchanged** (the exact files, `bench/fault-va/out/gates-bundle/`):

| script | what it does | reuse |
|---|---|---|
| `gb_boot.sh` | boots one item through the prod launcher in supervisor mode, waits for `/health` (1200 s cap), writes `identity.txt` (engine + helper sha from `/proc/<pid>/exe`, requested-knob proof from `/proc/<engine>/environ`, the `STRATA_*` prompt-path env, the boot lines), then applies the stage pinning 3,5,7,9,11,13,15 via `tools/mixed_gpu/staging_affinity.py` | verbatim |
| `gb_leg.sh` | fires the standing dec144k leg through `ab9_driver.py` (`--arm GB --leg dec144k --ctx 796618 --prompt-file ... --prompt-sha256 65594503... --timeout 3600`) into the boot's own `records/<KEY>` | verbatim |
| `gb_stop.sh` | `stop-all.sh` (supervisors first, 20 s quiet) -> `check-quiet.sh` -> VRAM drain report | verbatim |
| `gb_restore_prod.sh` | restores the deployed tuple and asserts engine `20b86c87...` + helper `9d16742d...` | verbatim |
| `make_gates_config.py` | derives a boot config from `prod-config-staged-fix-faultval-work.json`; changes only `log`, the `--conversation-cache-dir` argument, the declared env knobs (added, never edited) and `trial_note`; **asserts** the base's own diffs from prod (`--conversation-cache-dir`, `24576`) | verbatim |
| `w2_seam2.py` | request 1 cold + the park wait + the continuation with **both** `reasoning_content` and `content` (v1's text-only continuation re-encoded to ~311 of 611 tokens — report §3) | verbatim |
| `dump_cmp.py` | per-position bit compare of two `STRATA_PREFILL_DUMP_R` files; refuses a file that is not whole rows and a position that appears twice; verdict `BIT-IDENTICAL` / `ASSOCIATION-ONLY (<=64 ULP)` / `STRUCTURAL` | verbatim, **with `--d 10240`** (delta 3) |

### 3.1 Delta 1 — the config derivation for each boot

```sh
O=bench/fault-va/out/combined-2026-11-28
python bench/fault-va/out/gates-bundle/make_gates_config.py W6ctl  $O/W6ctl/W6ctl-config.json \
    STRATA_PREFILL_HELPER=0 STRATA_PREFILL_CPU_SHARE=0 STRATA_PREFILL_MMQ=1 \
    STRATA_PREFILL_TIMING=1 STRATA_PREFILL_DUMP_R=$PWD/$O/W6ctl/r.bin
```

No `--override` is used anywhere: the base already carries the D1 cache sizing
(`--conversation-cache-slots 24`; `make_gates_config.py:24-27` re-asserts it) and every arm's knob is an
**add**. A boot whose knob is absent from `/proc/<engine>/environ` exits 5 (`gb_boot.sh:74-78`) and **no leg is
fired** — "the boot worked, the question was not asked".

### 3.2 Delta 2 — `--adapt-swaps 0` is an **argv** change (W2 pair only)

The base config has no `--adapt-swaps`; it is an engine argument, not an env knob, so `make_gates_config.py`
cannot express it. Required harness addition, one function, same style as `uninsert()`:

```
--arg-insert --adapt-swaps 0     # asserts the key is absent in the base argv, inserts exactly two elements
                                 # after --spec-min-p 0.5, and asserts len(before) + 2 == len(after)
```

`gb_boot.sh` already prints the `engine started:` line (`:66-69`), so the **boot's own argv is the proof**: the
identity file must contain `--adapt-swaps 0`. If it does not, the boot happened and the parity condition was not
asked — refuse the arm (the engine names `--adapt-swaps 0` as CKPT_REREAD's parity condition, report §3b).

### 3.3 Delta 3 — the dump row width

`D = N * HC = 2560 * 4 = 10,240` floats (`prefill.cpp:219`), so a dump row is `8 + 4*D = 40,968 B`.
`dump_cmp.py`'s default `--d 2560` is **wrong for this model** and would exit on the length assert. Every call
carries `--d 10240`. (Tonight's control dump, 8,234,568 B = 201 rows, was truncated/interleaved by the two
stages writing one path — `fopen(dump, c0 == 0 ? "wb" : "ab")`, `prefill.cpp:7151-7162`; that is the bug the
per-stage path fixes.)

### 3.4 File layout

```
bench/fault-va/out/combined-2026-11-28/
  preflight.txt
  <KEY>/{<KEY>-config.json, identity.txt, engine-<KEY>.log, boot-<KEY>.console, r.bin.0, r.bin.30, cache/}
  <KEY>/records/<KEY>/*.json          # the leg's ledger row(s)
  <KEY>/logs/*.json                   # the driver's own stdout
  arms/<KEY>-<item>.log               # the command transcript, one per boot
  window-NN-*.log                     # the per-step window logs (tonight's pattern)
  dump/*.txt                          # dump_cmp.py output, one per comparison
  report-2026-11-29.md                # §7
```

The dump suffix is the stage's layer base (`stage_lb_`, `prefill.cpp:7160`): a 2-stage split at
`--layer-split 30` yields `r.bin.0` and `r.bin.30`. Both must exist and both must parse as whole rows;
a missing stage file is a harness failure, not a result.

---

## 4. Acceptance — stated before any number is read

Rules that apply to **every** arm, checked before its own acceptance:

| gate | rule | source |
|---|---|---|
| boot identity | engine sha from `/proc/<pid>/exe` = `<BATCH4_SHA>`; helper sha = `9d16742d...`; the boot's `engine started:` argv carries the arm's flags | `gb_boot.sh:55-69`; regime §4 |
| **coldness** | request 1 reads `= 0 reused`; a `reused > 0` read is **rejected**, never averaged | `port_ab_legs.py:1245-1249`; regime §4 |
| no refusal, no fault | no `the engine reported an error`, no `Memory access fault`, no `no-retry page fault` in either stage's log | regime §4; report §0 |
| no supervisor restart | supervisor `generation` unchanged across the boot's leg | `gb_boot.sh:41-43` |
| memory beside speed | every leg reports `max_rss_mib`, `min_avail_mib`, `max_swap_used_mib`, `max_vram_mib` (`ab9_driver.py` MemSampler) | regime §4 |
| ledger | same corpus sha only; verdicts carry the 3 % band | `records.py:113-115,131` |

### 4.1 Item 1 — W6 re-run, the fixed cap (fold on the MMQ=1 helperoff variant)

**A1.1 The fold runs — and completes.** The fold leg completes **all 9 chunks** and request 1 finishes
`finish=length`; no chunk returns **HTTP 400**. Neither stage's log carries a refusal of **either** shape — the dead
group-level `a group of N rows passes the group-sized Dm's M rows` (`prefill.cpp:6673-6678`, unreachable under the
arm since `78a225ffac`) and the live lone-expert `an expert of N rows passes the group-sized Dm's M rows`
(`prefill.cpp:6583-6585`) — so `grep -c 'passes the group-sized Dm' <stage log>` = 0 on both stages. The boot line
appears on **both** stages as `strata prefill: P4a: Dm holds 36864 rows (one expert group's), each group folded into
the output as its down product lands` (`prefill.cpp:2357`; 31,744 was the old cap — report §4).

**Completion is the gate**, because the refusal it replaces is gone by construction: the repaired walk splits a
group whose rows pass the cap into sub-ranges (`group_sub_ranges`, `caps.hpp:36-49`) instead of refusing, and
`78a225ffac` prints **no line of its own** for a split — and the live refusal is a belt too (one expert holds at
most T = 16,384 rows, below the 36,864 cap, `prefill.cpp:1717`), so neither match can fail on a working build.
Pre-fix, this same leg stopped at **chunk 3 of 9** with HTTP 400 (`a group of 39840 rows … 36864`, report §2).
The sub-range path's evidence is therefore three things together:
the chunk that refused now completes; **A1.2**'s borrow delta (Dm holds one group's rows, not the chunk's); **A1.5**'s
dump verdict (a split that dropped or double-counted rows reads `STRUCTURAL`, not `ASSOCIATION-ONLY`). **Reported
beside it, never accepted:** the per-chunk `MMQ groups gate/up N` count (`STRATA_PREFILL_TIMING=1`) — one launch per
sub-range on B2 (`prefill.cpp:6601`) against one per group on B1 (`:6661`), so a chunk that splits sits above B1 by
its split count, but routing moves it by ±1 at ulp ties (tonight's chunk-1 counts, same binary: 671 control vs 670
fold), so it is a cross-check, not a gate.

*Amended 2026-11-28 on the fold-review's N1 (`bench/fault-va/out/review-tg-ab/review-foldfix.md` §1: "the runbook's
A1.1 gate is now vacuous … the string cannot appear even if the fold is broken").* Two matches were wrong against
the binary: the refusal was the group-level shape only, which the sub-range fix made unreachable, and the `Dm holds`
line was quoted with a `STRATA_PF_DM_GROUP=1:` prefix the engine never prints (`prefill.cpp:2357`). Both now match
the repaired binary at `78a225ffac`; its line numbers are the ones cited here.

**A1.2 Borrow falls by the predicted slots.** The boot line `strata serve: the prompt path borrows N CUDA0 cache
slots (X GiB)` / `CUDA1 prompt path borrows M of its 4174 slots (...)` (`generate.cpp:24278-24294`) is read on
**B1 and B2**, and compared to **B1** — the same binary, same tuple, same night — never to tonight's w6f2/w6c2
numbers, which are a different binary.

Prediction, from the code and the measured slot price:
- `Dm` unfolded = `T*K` rows x N x 4 B = 163,840 x 2,560 x 4 = **1.678 GB**; folded at the shipped cap
  (36,864 rows) = **0.377 GB**; **dDm = 1.299 GB**.
- slot price measured on the helperoff boot: 6.26 GiB / 3,387 slots (CUDA0) = **1.94 MB**, and 6.26 GiB / 3,150
  (CUDA1) = **2.13 MB** (`window-04-w6f2-boot.log` leg of the same night).
- => **predicted dborrow ~ 610-670 slots per card** (CUDA1 610, CUDA0 670).

Acceptance: **both cards' borrow counts fall**, and each delta is within **+/-10 % of the prediction recomputed
from the shipped cap** (`d = (163,840 - cap_rows) * 2,560 * 4 B / slot_bytes`, slot_bytes re-derived from B1's own
borrow line). Direction and magnitude both matter; a fall of the wrong size is a finding, not a pass.
(The plan's older `~760 slots` figure, `prefill.cpp:1745-1749`, prices a different cap and is not the
acceptance number here. The +52.4 MB / ~25 slots per card noted at `prefill.cpp:1742` is the cost of the constant
bump itself.)

**A1.3 CUDA1's wait copy falls proportionally.** From the per-chunk phase table (`STRATA_PREFILL_TIMING=1`,
`kPfWaitCopy`, `prefill.cpp:3282-3287`), per chunk, both stages, B1 vs B2: the wait copy must fall by **at least
the byte cut**. The byte cut is Dm's share of the streamed pairs: `1,520 of 23,223` pairs ~ **6.5 %** (plan
`:235-305`; report §2a: 23,223 pairs / 45.3 GiB per chunk). Acceptance: **CUDA1's per-chunk wait copy
<= 0.935 x B1's** (median over chunks, not one chunk).

**A1.4 Wall by >= half of that.** Request-1 wall (the leg's `walls[0]`) must fall by **>= 0.5 x (B1's wait-copy
seconds - B2's wait-copy seconds)**, summed over stages. Reported with the memory fields; never as aggregate
tok/s alone (plan §4.8).

**A1.5 The DUMP_R bit check (§5).** Control = B1's `r.bin.0` / `r.bin.30`; fold = B2's. Acceptance per stage
file: **identical position sets** (`onlyA = onlyB = 0`) and verdict in {`BIT-IDENTICAL`, `ASSOCIATION-ONLY`}
— **never `STRUCTURAL`**. `ASSOCIATION-ONLY` is the expected verdict: the fold's only change is the summation
order (group order instead of `moe_combine`'s k order, review-batch3 "P4a kernel"). A `STRUCTURAL` verdict is an
overrun or a wrong-index finding and stops the window.

### 4.2 Item 2 — the P4a FP16 arm (the fold on the served tuple)

**A2.1 The fold engages on the FP16 path.** The boot shows, on **both** stages, the group-sized `Dm` line for the
FP16 gate (the batch-4 code's own line; it must state the gate, the row count and the layers/entries it covers) —
and `/proc/<engine>/environ` shows exactly the gate set the approved note specifies. The served tuple is
otherwise unchanged (`HELPER=1`, `CPU_SHARE=auto`, `MMQ=0`); B3 is its control.

**A2.2 The fail-closed check is present.** Proved by: the oracle note's citation of the check on whichever FP16
branch keeps **group-relative** rows (routing §1 item 2; the per-expert branch indexes `Dm` by the chunk-global
`m.off[e]`, `prefill.cpp:6637`, and must be either converted or excluded), **plus** the run's own evidence:
no refusal, no fault, no `STRUCTURAL` dump. **The old optional negative test is withdrawn (2026-11-28, the
fold-review's N1):** it forced `STRATA_PF_GROUP_CAP=16384` and expected a refusal, but since `78a225ffac` that knob
reaches neither P4a cap (the fold's is `dm_cap_rows`, `prefill.cpp:5919`; the FP16 walk's is `lm_group_bound`,
`:8072-8074`) and a smaller cap now forms more, smaller groups instead of refusing (`lm_group_bound`, `caps.hpp:22-26`). The belt is
instead verified by reading (`prefill.cpp:8080-8084`: an entry above the bound still refuses) and by the arm's
own evidence above — completion, no fault, no `STRUCTURAL` dump.

**A2.3 The DUMP_R comparison, where comparable.** B4 vs **B3** (its own control, same tuple, same binary):
identical position sets per stage and verdict in {`BIT-IDENTICAL`, `ASSOCIATION-ONLY`}. **The comparison
against the MMQ fold (B2) is informational only, never a criterion**: the two arms put different products through
`Dm` (MMQ quantized vs FP16 GEMM), so a bit comparison across them is not defined; report the position sets, the
relative L2 of the delta and the ULP distance as **information**, labelled "cross-path, not a parity claim".

**A2.4 Reported, not accepted.** B3 vs B4 borrow counts (delta, with the covered-layer share named) and
request-1 wall. If the batch excludes the per-expert FP16 branch, the fold covers a **subset** of layers and both
the dDm and the wall gain are partial — that is the finding to report, not a failure of A2.1-A2.3.

### 4.3 Item 3 — the W2 parity pair (anchor on/off at the same tuple)

Same corpus/sha, cap 1024, claim settings (temperature 0, thinking off, `w2_seam2.py`'s `SETTINGS`), both boots
`STRATA_STATE_HASH=1`, `STRATA_CKPT_REREAD=1`, **`--adapt-swaps 0` in argv**; B5 `STRATA_GEN_ANCHOR=0`,
B6 `STRATA_GEN_ANCHOR=1`.

**A3.1 The mount-boundary hashes are equal at the same L.** The new `STATE_HASH` line printed **at the restore
site, before the first decode**, with `L = resume` (batch 4 item 3; the site at `generate.cpp:20152-20162`),
must have the **same `L`** and **byte-identical `gdn/ple/tail/pooled/kv` fields** in B5 and B6. Different `L` =>
the comparison is void (tonight's w2c `L=144569` vs w2d `L=144633` were uncomparable for exactly this reason,
report §3b). The request-end hash is recorded beside it but is **not** the criterion.

**A3.2 The anchored line reads ~20 fresh tokens.** B6's continuation judge line must read `reused ~ (conversation end
- ~20)`, `read ~ 20 +/- 10`; tonight's anchored reads were **33** in three boots against **535** without the
anchor (report §3a: 1.27 s vs 16.5 s). Concretely: B6's `read` <= 64 (the default `--short-read` gate,
`generate.cpp:1115`) and B6's `reused` strictly greater than B5's by at least the reply's generated token
count minus 64; B5 must reproduce the unanchored shape (`reused` ~ the deepest prompt checkpoint, read in the
hundreds).

**A3.3 No criterion is placed on answer text.** The cross-path answer difference (269 B cold vs 258 B warm at
temperature 0, report §3b) stays a **named confound**. A3.1/A3.2 are the only criteria; `reused + read` is read
from the judge line, which is the measurement (`w2_seam2.py` docstring: "the engine judge lines are the
measurement, never this script").

**A3.4 If the batch prints the mount hash only on the disk-mount branch**, the pair as specified
(`CKPT_REREAD=1`) compares the re-read's boundary in both boots; the anchor's contribution is then read from
A3.2 and the `STRATA_GEN_ANCHOR` lines. If the oracle note instead requires the **restore** (live) branch, that is
a variant of the same pair (one env line) and the operator's decision, not a silent substitution.

---

## 5. The dump methodology (per-stage files)

1. **Shape.** `STRATA_PREFILL_DUMP_R=<path>` writes, after each chunk, the final residual `m.R` for every 64th
   position: `int64 position` + `D` float32 (`D = 10,240`; `prefill.cpp:219`), appended across chunks
   (`prefill.cpp:7155-7170`). With the batch-4 suffix the files are `<path>.0` and `<path>.30` at
   `--layer-split 30` — one pair per boot, ~2,248 rows each (143,893 / 64), **~92 MB per stage file**.
2. **Same binary, same shape, same corpus.** Only a control/fold pair from the **same binary, same night, same
   cap** is compared: B1<->B2 (MMQ), B3<->B4 (FP16). Never a cross-binary or cross-shape comparison.
3. **Command, per comparison:**
   ```sh
   python bench/fault-va/out/gates-bundle/dump_cmp.py \
       $O/W6ctl/r.bin.0  $O/W6fold/r.bin.0 --d 10240 | tee $O/dump/W6-stage0.txt
   python bench/fault-va/out/gates-bundle/dump_cmp.py \
       $O/W6ctl/r.bin.30 $O/W6fold/r.bin.30 --d 10240 | tee $O/dump/W6-stage30.txt
   ```
   and the same for `P4aC`<->`P4aF`.
4. **What each field decides.** `common` / `onlyA` / `onlyB` = the position sets (must be equal within a pair:
   same corpus, same chunking); `bit-identical rows`; `differing elements`; `max |delta|`; `relative L2 of
   delta`; `max ULP distance`; `verdict`. `ASSOCIATION-ONLY` = every differing element within 64 ULP
   (fp32 accumulation order); `STRUCTURAL` = beyond 64 ULP.
5. **Refusals are results.** A file that is not whole rows, or a position that appears twice, makes
   `dump_cmp.py` exit — the comparison is **not** made, and the harness fault is reported as such (tonight's
   control was exactly that case, report §4).
6. **The cross-path pair** (B2's fold vs B4's fold) is computed and printed **last**, with the header
   "cross-path, not a parity claim" — different products through `Dm`.

---

## 6. Failure paths (each one written into the window log verbatim)

| branch | trigger | action | what goes in the report |
|---|---|---|---|
| **the fold refuses again** | any `passes the group-sized Dm's` line in either stage's log: live shape `an expert of N rows …` (`prefill.cpp:6583-6585`); the old `a group of N rows …` shape cannot be emitted since `78a225ffac`, so a hit means a stale binary — refuse the arm on the engine sha. (A fold that completes and then reads `STRUCTURAL` in A1.5 is the other failure path, below.) | stop the arm; no numbers from it; keep the log slice | the refusal verbatim (rows, cap), the `/proc/<pid>/exe` sha, and that a live `an expert of` hit is a **cap** or helper finding (a lone expert holds at most T = 16,384 rows, below 36,864), not a routing one |
| **the FP16 gate is absent** | `gb_boot.sh` exit 5, or no group-sized `Dm` line on the served tuple | stop; the arm was not asked | "boot worked, question not asked" plus the environ dump |
| **engine fault** | any `Memory access fault` / `no-retry page fault` / engine error | **abort the window** (regime §4); do not retry into an average; keep logs + the maps/dmesg window | the fault lines verbatim, the leg void, box state (avail/swap/VRAM) |
| **not healthy in 1200 s** | `gb_boot.sh` health loop | tail the boot console, `gb_stop.sh`, no leg | console tail, mem/load at boot |
| **coldness fails** | request 1 shows `reused > 0` | reject the leg; do **not** average it; re-boot with a clean cache dir if a rep is still affordable | the row, labelled warm |
| **identity mismatch** | `/proc/<pid>/exe` sha != `<BATCH4_SHA>`, or helper sha moved | refuse to fire | the two shas |
| **`--adapt-swaps 0` absent** | the argv proof (§3.2) | refuse the W2 arm | the boot's argv line |
| **dump not whole rows / duplicate position** | `dump_cmp.py` exit | no comparison; harness fault | the exit line, the file sizes |
| **disk below 20 GB** | pre-boot `df` | clean the finished boot's cache dir; if still low, stop the window | `df` before/after |
| **prod cannot be restored** | `gb_restore_prod.sh` sha assert fails | stop; escalate to the operator (prod is the local model lane) | the shas and the console |

**Stop discipline (hard-won, `AGENTS.md`):** kill logic only through `stop-all.sh` (which TERMs the pair
supervisors via their state files and verifies 20 s of quiet) and `check-quiet.sh`. **Never** `pkill -f` /
`pgrep -f` from an inline command (the pattern is in the command's own cmdline). Engine logs contain null bytes —
always `tr -d '\0'` when reading them (`gb_boot.sh`, `gb_leg.sh` already do).

---

## 7. Report requirements

One report at `bench/fault-va/out/combined-2026-11-28/report-2026-11-29.md`, structured as tonight's
(`gates-bundle-report-2026-11-28.md`):

1. **§0 verdicts table** — one row per item (1, 2, 3), each **one line**, each with its own acceptance verdict.
   The batch-4 approval note's path + sha256 sits in the header, with `<BATCH4_SHA>`.
2. **Identity table** — per boot: `generation`, engine exe + sha, helper exe + sha, the arm's knobs as read from
   `/proc/<pid>/environ`, `--adapt-swaps` presence, stage pinning, load/mem at boot.
3. **§1-§3, one per item** — **acceptance stated first** (verbatim from §4 here), then the numbers, then the
   verdict. Item 1: borrow counts (both cards, delta vs prediction), the per-chunk wait-copy table (both stages,
   B1 vs B2), request-1 wall. Item 2: the engagement line, the covered layers, the dborrow ("reported, not
   accepted"), the dump table. Item 3: the two `L` values, the two mount hashes field by field, the judge lines'
   `reused + read`, the two walls, the replies' token counts.
4. **§4 the dump table** — per comparison: file sizes, rows, `common/onlyA/onlyB`, bit-identical rows, differing
   elements, max |delta|, relative L2, max ULP, verdict; the cross-path row labelled as information.
5. **§5 memory table** — per leg `max_rss_mib`, `min_avail_mib`, `max_swap_used_mib`, per-card `max_vram_mib`
   (every leg, no exceptions — operator directive 2026-11-12).
6. **§6 confounds** — at minimum: `STRATA_PREFILL_TIMING=1` on both W6 arms and both FP16 arms (instrumentation is
   not free and not neutral, plan §5 item 3 / report §5); the helperoff tuple is not prod-comparable (report §5);
   n = 1 per arm; the served tuple's FP16 arm changes no serving shape but the fold is opt-in; answers are not
   reproducible across prompt-cache paths (W2); swap residue and page-cache state at boot
   (`max_swap_used_mib ~ 5,252` tonight); the game/coexistence state; the T + 4*avg cap is a heuristic, not a
   bound (routing §1).
7. **§7 not measured** — e.g. the fold's speed at prod shape (helper on) if only the helperoff variant was run;
   n > 1; the cross-path bit parity; the `--short-read 160` arm (excluded, operator's).
8. **§8 evidence index** — every boot's directory and every window log, by path.
9. **§9 reproduce** — the exact command sequence that produced the window (the §3.1/§3.2 derivation, `gb_boot`,
   `gb_leg` / `w2_seam2`, `gb_stop`, `dump_cmp`, `records.py`).
10. **Promotions: none.** No default flip, no config change, no [config] decision. The W2 result is a **parity
    datum** for the operator's P1 flip decision (routing §3 "Operator's call"); the P4a results are **gate
    results**; P1's flip / `--short-read 160` / MMQ adoption / `--prefill` shapes stay the operator's alone
    (`gates-routing-2026-11-28.md` §5 row 6).

---

## 8. Sources (every script and number above)

**Routing and plan.** `bench/fault-va/out/gates-routing-2026-11-28.md` §1 (the cap, the FP16 patch, the per-stage
dump), §3 (the mount-boundary hash, `--adapt-swaps 0`), §4 (`--short-read 160` = operator's), §5 (order table);
`journal/engine-optimisation-plan-2026-11-27.md` P1 (`:111-132`), P4 (`:235-305`), P5 (`:306-348`), §3.2
(`:405-427`), §4.8 (`:455-457`).

**Tonight's bundle.** `bench/fault-va/out/gates-bundle-report-2026-11-28.md` §0, §2a (the FP16 phase table, borrow
4,029/3,743 = 7.45 GiB), §2b (MMQ counters), §3a (33 vs 535 read; 1.27 s vs 16.5 s), §3b (parity OPEN, `L`
mismatch, the 269/258 B probe, `--adapt-swaps 0` missing), §4 (the refusal `32230 vs 31744`, the interleaved dump
8,234,568 B), §5 (confounds), §8-§9. Harness and logs: `bench/fault-va/out/gates-bundle/` `gb_boot.sh`,
`gb_leg.sh`, `gb_stop.sh`, `gb_restore_prod.sh`, `make_gates_config.py`, `w2_seam.py`, `w2_seam2.py`,
`dump_cmp.py`, `window-02-w1-leg.log`, `window-03-w2c-boot.log`, `window-04-w6c2-{boot,leg}.log`,
`window-04-w6c-leg.log`, `window-04-w6f2-boot.log`.

**Regime and gates.** `journal/testing-regime-2026-11-28.md` §2 (corpus, sha, cap 1024) and §4 (identity,
coldness, ledger, memory, faults); `bench/fault-va/out/fast-era-testing-regime-2026-11-28.md` §3
(`port_ab_legs.py:1245-1252,1322`); `bench/ab-v0210/rpcprof/records.py:113-131`; `ab9_driver.py` (MemSampler).

**Code (worktree, read at `c0bfea852b` + the batch-4 working diff).** `src/prefill/prefill.cpp:219`
(`D = N*HC = 10,240`), `:1733-1745` (`group_cap_rows`, the batch-4 `T + 4 * avg`), `:1746-1775`
(`pf_dm_group`, `dm_rows`), `:2208-2215` (`Dm` carve), `:2302` (the Dm boot line), `:3282-3287` (phases),
`:6574-6600` (the fail-closed check), `:6637` (the per-expert FP16 chunk-global index), `:7155-7170` (the
per-stage dump), `:8120-8140` (the FP16 group-relative super-chunk path); `src/program/generate.cpp:20152-20162`
(the restore site), `:23699-23807` (the hash block batch 4 factors), `:24278-24294` (the borrow line);
`include/strata/prefill/kernels.hpp:121`; `bench/fault-va/out/review-tg-ab/review-batch3.md` (F1's fail-closed
check, "association only"), `review-batch2.md` (R1/R2: opt-in until W2 parity).

**Machine facts.** `AGENTS.md` — ROCm 6.1.0 userspace, gfx906, `LD_LIBRARY_PATH`, stage pins
3,5,7,9,11,13,15, kill logic on disk only, null bytes in elogs.
