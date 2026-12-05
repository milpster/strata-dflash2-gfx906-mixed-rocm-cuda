# Native-MoE re-scope REMEASURE — window run plan (paper only) — 2026-12-05

Staged by the fixer lane: builds, configs and guards only. **No boot, no GPU work, nothing touched
`:8009`, no process, no push.** The PARENT runs this window on the operator's go.

Operator order: "weren't there also other changes from castagna we wanted to remeasure? do those too."

## 0. Why this window exists

The 2026-12-03 A/B of the native re-scope arms was INVALIDATED: 7 of 10 A1..A5 legs diverged at temp 0
(`castagna-ab-window-2026-12-03/window-record-2026-12-03.md:19-38`), and the divergence is a
**boot-correlated generated-token-count divergence**, not an arm property (`:28-36`). The lane's
defect report against native_moe on gfx906 stays OPEN (`:7`), and the A1..A5 speed numbers are suspect
data (`:38`). This window re-measures the same seven arms under the one condition that makes the
comparison admissible: **the prefill-atomics pin**.

RACEIDS2 proved the pin's effect: 8/8 identical temp-0 reply shas + 8/8 identical ids digests, RETRY
COUNT 0 (`run/castagna-ab-pin-20261204-atomics1/README.md`). Every arm here boots with
`STRATA_PREFILL_ATOMICS=not_allowed`, so a re-run of the same arm can be compared to itself before its
speed is read.

## 1. What is staged

| item | path |
|---|---|
| engine + helper pin | `run/castagna-ab-pin-20261205-nativemoe1/` (README + SHA256SUMS + rpcw-hip/strata + rpcw-cuda/strata-expert-helper) |
| arm configs (7) | `bench/fault-va/out/castagna-native-moe-remeasure-20261205/configs/A0.json … A6.json` |
| config generator | `bench/fault-va/out/castagna-native-moe-remeasure-20261205/make_arm_configs.sh` |
| pin boot gate | `bench/fault-va/out/castagna-native-moe-remeasure-20261205/pin_guard.sh` (+ 5 fixtures in `tests/`) |
| window runner | `bench/fault-va/out/castagna-native-moe-remeasure-20261205/ab_window_runner.sh` (12-03 runner, W+PIN repointed, step 6b added) |

Engine sha256 **0b0d0cc0b191a7b8b666c0e983bd5c0041d909ab198945c59b30c84c6c182b35**.
Helper sha256 **2204741d231232d64752998894d6f33d998032195501212dbc608e20dd3168d1** (reused unchanged
from the atomics1 pin — the change under test is engine-side only).

## 2. THE ARM TABLE (verbatim from the sources)

Arms: `castagna-native-p1-rescope-lane-report-2026-12-02.md:184-190`. Env spelling as actually run:
`window-record-2026-12-03.md:10`. Old numbers: `window-record-2026-12-03.md:44-53` (marked INVALID).

| arm | env knobs | what it tests | old tps0 (INVALID) | old sha vs A0 |
|---|---|---|---|---|
| **A0** | *(none)* | the control: the release LDS kernels, every gate unset | 32.90 (legs 32.7/33.1), wall 278.0 s | `dfbc3bf43f65` both legs |
| **A1** | `STRATA_NATIVE_MOE_LPR=1` | one row a warp | 32.50 (−1.22%) | NO |
| **A2** | `STRATA_NATIVE_MOE_RG=4` | 4 warps a block, 8 passes of 8 rows | 32.55 (−1.06%) | NO |
| **A3** | `STRATA_NATIVE_MOE_GRID_STRIDE=1` | the group stride (kills empty block rows) | 33.40 (+1.52%) | NO |
| **A4** | `STRATA_NATIVE_MOE_GRID_STRIDE=1` + `GY=8` | the stride with an 8-row group grid | 32.65 (−0.76%) | NO |
| **A5** | `LPR=1` + `RG=4` + `GRID_STRIDE=1` + `GY=8` | all-on | 30.25 (−8.05%) | NO |
| **A6** | `STRATA_HIP_SWIGLU_FUSED=1` | context arm, not this lane's work | 32.25 (−1.98%) | NO (by design) |

All seven also carry `STRATA_PREFILL_ATOMICS=not_allowed` (the validity condition, identical across
arms, not an arm variable) and the VRAM reserve patch `--vram-reserve-mib 512
--vram-reserve-later-mib 818` inherited from the base config.

## 3. The gates

| gate | rule | source |
|---|---|---|
| keep | **≥ +2.0% gen_tps** AND the completion sha byte-equal to A0's | lane report `:195`; window record `:3` |
| drop | a gate below +1% on its own is dropped, not carried | lane report `:196` |
| revert | any fault class, or a sha divergence | lane report `:195` |
| **NEW: sha stability** | the same arm must reproduce **its own** sha across its two legs before its speed number is read at all | this lane — the 12-03 window lacked exactly this |
| **NEW: pin validity** | every boot must pass `pin_guard.sh` (pin line exactly 2, `the pin FAILED` 0, `the pin is OFF` 0, no re-init) or the leg is discarded | atomics1 README boot gate |

Reading rule for a re-measure: **A0 is the anchor.** If A0 itself fails its own two-leg sha match, the
window is VOID before any arm is read (the release path was deterministic on 12-03 — `:29` — so an
A0 instability points at the boot state, not the arms).

## 4. The legs

Per the 2026-12-03 regime (`window-record-2026-12-03.md:3`), unchanged:

| field | value |
|---|---|
| rounds | **n = 2** legs per arm |
| arm order | A0 first in **every** round, then A1..A6 |
| shape | `tg120k`, ctx 663838, corpus sha256 `c773f0e412ebdc8b3815b59cf9a4f8601c6c2c6757d717d2c1f2c1a101919b36` |
| sampling | greedy temp 0 via the frozen template `bench/ab-v0210/rpcprof/out/port-ab-20261123/request-template.json` (sha256 `1367e0c041b3e7e6abceef27587f9ffbb8ff1d8b2ea4cc7d0141d9e945a18abd`) |
| max tokens | 1024 |
| boots | 14 (7 arms × 2 rounds) |

Boot sequence per leg (each is a separate invocation — the rule):

1. rewrite `configs/boot-<key>.json` from the arm config (`.log`, cache dir, `.exe` only)
2. `diag_boot.sh --dry-run` then `diag_boot.sh <key> <cfg> <pin> <sha>` (health gate inside, 900 s)
3. `wait_health` on `:8009`
4. engine sha asserted from `/proc/<pid>/exe`
5. arm-key env proof from `/proc/<pid>/environ`
6. **`pin_guard.sh` (step 6b) — the atomics-pin gate; a failure VOIDs the leg**
7. `ab9_driver.py` leg → `records/<key>/`
8. knob proof re-read after the leg (gates print at first use)
9. `diag_stop.sh <key>` → `stop-all.sh` → `check-quiet.sh`
10. progress row in `window-progress.tsv`

## 5. Boot protocol (the parent's part)

Prod is down for the whole window. Exactly one subagent at a time. `:8009` only.

```sh
cd /mnt/srcds/Strata
# 1. prod down and quiet, port free
bash run/stop-all.sh          # supervisors via their state files, then the sweep
bash bench/ab-v0210/rpcprof/check-quiet.sh
ss -H -ltn 'sport = :8009'    # must be empty

# 2. the window, with the SEVEN leak vars unset (the runner's own leak check names them)
env -u STRATA_AI_DIR -u STRATA_DATA_DIR -u STRATA_DEV_TREE -u STRATA_DFLASH2_DIR \
    -u STRATA_HELPER_WT -u STRATA_PROD_TREE -u STRATA_ROCM_ROOT \
  bash bench/fault-va/out/castagna-native-moe-remeasure-20261205/ab_window_runner.sh \
    0b0d0cc0b191a7b8b666c0e983bd5c0041d909ab198945c59b30c84c6c182b35
```

Optional first: `… --dry-run` prints the full sequence and creates nothing.

**PRECONDITION, not a step to skip: the parity guard must PASS on a card before any leg.** The 12-03
run passed once (70/70 arm-geometry lines bitwise, `native_moe_decode_parity_canonical.log`), but the
defect report is open because one synthetic-geometry pass does not exclude the legs' token-count
divergence. The parent runs it; the guard binary for this pin is
`/mnt/srcds/Strata-wt-helper-ipc/build-native-906-nativemoe1/native_moe_decode_parity`
(sha256 `d31000bfbb99d4293075f52be6afa24bd9ac3b2b498902a2fe35d03eec430519`, built here, never run).
Visibility matters: `CUDA_VISIBLE_DEVICES=0,1` — with it unset the iGPU agent poisons fatbin
registration and every launch dies `invalid device function` (window record `:13-17`).

## 6. Reading the window

| step | action |
|---|---|
| 1 | `pin_guard.sh` verdict per boot: any VOID discards that leg |
| 2 | A0 two-leg sha match? If NO → **window VOID**, stop, report the boot state |
| 3 | per arm: two-leg own-sha match? If NO → arm's speed is **unreadable** (a defect signal, not a result) |
| 4 | arms that pass (2) and (3): gen_tps vs A0, gate ≥ +2.0% |
| 5 | memory fields beside every rate: `max_rss_mib`, `min_avail_mib`, `max_swap_used_mib`, per-card `max_vram_mib` |
| 6 | the sha-guarded ledger (`bench/ab-v0210/rpcprof/records.py`) arbitrates |

`tps` is the comparable metric; walls are not (a shorter generation has a faster wall —
`window-record-2026-12-03.md:53`).

## 7. What this plan does NOT do

- It does not run anything. No boot, no leg, no GPU, no `:8009`.
- It does not claim any arm keeps. The 12-03 numbers are carried as evidence only, and they are
  marked INVALID in their own record.
- It does not close the gfx906 defect. The re-measure tells us whether the pin removes the divergence;
  if the arms still diverge under the pin, the defect is confirmed independent of the prefill race and
  the arms stay unmeasurable.