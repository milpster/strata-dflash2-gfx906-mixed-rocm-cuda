# Champion promotion — runbook (ARMED 2026-11-28, nothing executed)

**Operator order (2026-11-28):** "promote our latest and fastest config/binary champion setup to
prod for delegating to."

**Prepared by:** the fixer lane. CPU only: no boot, no GPU work, nothing on `:8009`, no push, no
champion file edited in place. **Executor:** the parent, after the combined window has landed and
prod is restored and verified.

**Authority for each element** (report + line, nothing here is a guess):

| # | element | value | source |
|---:|---|---|---|
| 1 | engine | `run/champion-pin-20261128/strata-engine` = `87d267784ae66fb444bc6fe12efa782219fd27560e995d7989aa40ce84b576b4`, built from `ef5c885e` | this pin's README; fault fix approved through 6 oracle rounds (`c0bfea852b` trail, `review-tg-ab/review-faultfix-1.md`); regression fixed and runtime-validated 16/16 restores clean (`revalidation-report-2026-11-28.md` §0) |
| 2 | trim env | `STRATA_STAGE_TRIM=1` | `separator-report-2026-11-28.md` §4-§5: T−C **+4.6 tok/s** at the 58k cold anchor, **+5.75** at the 144k continuation (decisive at n=2), +26.55 / +38.6 tok/s cold read, 188 vs 301 matrices, 1,474.17 vs 2,331.54 MiB |
| 3 | fault-fix gates | `STRATA_REFILL_STAGE_ALL=1` + `STRATA_SESSION_RESTORE_PINNED=1` | gate 1 alone **30.8 tok/s = OFF's 30.8** (`faultval-report-2026-11-28.md` §7); the pair revalidated **16/16 restores clean, 0 #879, 0 faults** (`revalidation-report-2026-11-28.md` §0) |
| 4 | anchor | `STRATA_GEN_ANCHOR=1` **only if B5/B6 parity PASSES** | `combined-window-runbook-2026-11-28.md` §4.3 A3.1 (byte-identical `STATE_HASH at=mount` fields at the same `L`). Default in the armed config: **0** (off) |

## 0. The honest caveats (read before promoting)

| caveat | what it means |
|---|---|
| **trim completion parity unverified** | T's anchor replies differed from C's (`separator-report-2026-11-28.md` §7), and temperature-0 replies are not reproducible across prompt-cache paths (269 vs 258 B, gates-bundle §3b). No parity claim is made either way. The operator was told and ordered "fastest" anyway. The trim is the one element here with no parity datum. |
| **trim's primary row is below resolution** | At the regime shape (dec144k request 1) T−C = **+1.0 tok/s**, inside control's own 5.1 tok/s spread. The trim is promoted for the measured prefill/residency gain and the two secondary decode rows, not for a decisive primary-row gap. |
| **the binary is a rebuild, not the dispatched file** | `2cede6a2…` does not exist on this box (the worktree's 16:22 `build-906/strata` = `df78f580…` carries batch-5 code). This pin is a fresh build of the approved commit `ef5c885e`. **The approval record must name `87d26778…`** — gate 0 below refuses until it does. |
| **fault-class claim stays unfalsified** | 0 faults in the revalidation; the PIN control produced 0 in 5 restore attempts. The gates are insurance, not a proven fault barrier. |
| **two pre-fix unguarded faults are unexplained**; boot-stage faults uncovered; ~30-read bar not met | carried from `run/staged-fix-pin/PROMOTION-PLAN.md`; unchanged by tonight's work. |
| **the champion records are stale vs what serves** | `CHAMPION.md` says the 2026-11-23 promotion (engine `936efcc7…`, `prod-config-port0218.json`); `CHAMPION.json` (updated 2026-11-21) says `a506e620…` + `prod-config-ud-iq3xxs-dflash-w4-q4_0-mixed.json`; the launcher defaults name `port0218-nohuge-bin` + `prod-config-port0218-userptr0.json`; what actually serves (2026-11-27/28) is `run/staged-fix-pin` + `prod-config-staged-fix-20261127.json`. This runbook derives from the **live** tuple, and the records are the operator's to update after §2.4. |
| **flush/rollback is one boot away** | the old pin (`run/staged-fix-pin`, `20b86c87…`) and `prod-config-staged-fix-20261127.json` (`dc646ae2…`) are untouched. |

---

## 1. Preconditions — every one must hold before boot 1 (each is a refusal)

| # | gate | how it is proved | refuse if |
|---:|---|---|---|
| **0** | **the approval names this sha** | the batch-4 approval note (or the operator) cites `87d267784ae66fb444bc6fe12efa782219fd27560e995d7989aa40ce84b576b4` | it cites `2cede6a2…` or anything else -> stop; the approval must be re-issued for the built artifact |
| **1** | the combined window is COMPLETE | the window's report exists (`bench/fault-va/out/combined-2026-11-28/report-2026-11-29.md` per its runbook §7; `bench/fault-va/out/combined-window-report-2026-11-28.md` if the executor named it that), and its §0 carries one verdict per item (1, 2, 3) | no report -> the anchor stays OFF and the anchor branch of §2 is skipped; **the promotion may still proceed on elements 1-3** |
| **2** | the B5/B6 parity verdict is readable | the report's §3 item 3 states A3.1 PASS/FAIL with the two `L` values and the mount-hash fields | FAIL or "uncomparable `L`" -> `STRATA_GEN_ANCHOR=0` (the armed default), promote elements 1-3 only |
| **3** | prod restored and verified on the OLD pin | `/proc/<engine>/exe` sha = `20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db`, helper = `9d16742d…`, `/health` ok, **one real completion** (`POST /v1/chat/completions`, ~8 tokens) | prod not up / not on the old pin -> the window's exit condition failed; escalate, do not promote over a broken restore |
| **4** | the B3 control leg is in band | the report's B3 (P4a control, served tuple) served-tuple dec144k **gen tok/s** is inside the pin-era band **29.8 - 33.7 tok/s** (`separator-report` §5b, `revalidation-report` §0 gate 6). The window's B3 as scripted is a `--kind prefill --max-tokens 16` leg: if the report carries no decode row for it, use the served-tuple dec144k decode row the window records for B3's boot; if there is none | outside the band, or no in-band served-tuple decode row anywhere in the report -> **STOP and report**; do not promote a binary whose own control cannot reproduce the band |
| **5** | no local-lane agent mid-turn | the operator/parent confirms | a subagent riding `:8009` |
| **6** | quiet | `stop-all.sh` has run and `check-quiet.sh` reports quiet | anything alive |
| **7** | the armed files are intact | `sha256sum -c run/champion-pin-20261128/SHA256SUMS`; `prod-config-champion-20261128.json` sha = `6f9f20c9aba7a2bedb0b550f785523ab7a25d0a47318a272b7ebaa1141a86e8f` (anchor OFF) — **regenerate with `--anchor on` only on a gate-2 PASS** | the sha moved; a champion file was edited in place |

If gate 2 PASSES: regenerate the config (identical except one env value) and record the new sha:

```sh
cd /mnt/srcds/Strata
python bench/fault-va/out/make_champion_config.py --anchor on
sha256sum prod-config-champion-20261128.json   # write the new sha beside this line before booting
```

---

## 2. Execution

### 2.1 Stop prod (two separate invocations, never one command)

```sh
cd /mnt/srcds/Strata
./stop-all.sh                       # TERMs the pair supervisors via run/*-supervisor.json, 20 s quiet
```
```sh
bench/ab-v0210/rpcprof/check-quiet.sh    # separate call; must report no engine, no supervisor, no helper
```
Never `pkill -f`/`pgrep -f` inline (the pattern sits in the command's own cmdline).

### 2.2 Boot the champion pin

```sh
cd /mnt/srcds/Strata
STRATA_PROD_BIN=/mnt/srcds/Strata/run/champion-pin-20261128 \
STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261128.json \
STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=7000 \
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh \
  > logs/prod-champion-boot-$(date +%Y%m%d-%H%M%S).console 2>&1 &
```

Why each override: `STRATA_PROD_BIN` (launcher line 36) puts the pinned engine + helper in the
launcher's layout; `STRATA_PROD_CONFIG` (line 39) is the derived config; `STRATA_PROD_WORK`
(line 21) must equal the config's `cwd` (`v0215`) or the server tree and the engine tree disagree;
the three helper knobs (lines 101-102) reproduce the helper argv every measured 2026-11-27/28 boot
ran (slots 4600, reserve 0, fill cap 7000 -> `fill stopped: fill-mib`, 6.83 GiB). Without
`STRATA_PROD_HELPER_FILL_MIB=7000` the launcher default is `0` (no cap) and the helper is not the
tuple the evidence was taken on. Do **not** set `STRATA_RAM_BUDGET_MIB`: the config's own `env`
carries `36864` and the launcher's line 37 only defaults when unset.

### 2.3 Boot identity checks (all from the boot's own lines; `tr -d '\0'` on the engine log)

| check | expected | where |
|---|---|---|
| engine sha | `87d26778…` | `sha256sum /proc/<engine>/exe`; also `readlink -f` -> `run/champion-pin-20261128/strata-engine` |
| helper sha | `9d16742d…` | `sha256sum /proc/<helper>/exe` |
| knob proof | `STRATA_STAGE_TRIM=1`, `STRATA_REFILL_STAGE_ALL=1`, `STRATA_SESSION_RESTORE_PINNED=1`, `STRATA_GEN_ANCHOR=0` (or 1 on a parity PASS) | `tr '\0' '\n' < /proc/<engine>/environ \| grep ^STRATA_` |
| pool | `RAM pool store: pool_bytes=34359738368` (= (36864-4096) << 20; the boot's line is authoritative) | engine log |
| trim | `188 native projection matrices, 1474.17 MiB of weights` + both `layer split: CUDA0/CUDA1 loads the dense weights of layers 0-29 only / 30-47 only` | engine log |
| trim residency | `expert cache auto ... -> 4291 slots` (CUDA0) and `5410 slots` (CUDA1); `11,149 resident experts`; `13,427 of 24576 ranked pairs eligible` (`separator-report` §2) | engine log |
| KV | the `--kv-resident-mib 4096` line | engine log (argv + config) |
| helper | `expert-helper: listening on` (both sockets), `fill preflight:`, `filled N slots`, `fill stopped: ...` | `logs/engine-prod-champion.log` helper section / the helper log |
| supervisor | `generation` 1, state `attached` | `run/prod-swift15-f16kv-mixed-supervisor.json` |
| stage pins | 3,5,7,9,11,13,15 applied | `tools/mixed_gpu/staging_affinity.py` output |

Numbers are **expected**; the boot's own lines are authoritative. A structural row that does not
match means the wrong binary or the wrong config booted — stop, do not "fix" it live.

### 2.4 Acceptance (all four, before the promotion is called done)

1. **ONE REAL COMPLETION** — a short chat request returns content (health is not enough).
2. **the dec144k control leg is in band** — a dec144k served-tuple tg read inside **29.8 - 33.7
   tok/s**, with its memory block (`max_rss_mib`, `min_avail_mib`, `max_swap_used_mib`,
   per-card `max_vram_mib`) recorded beside it. Out of band -> roll back (§3).
3. **0 faults** — `journalctl -k --since <boot>` has no `amdgpu` fault / `no-retry page fault`;
   the engine log has no `Memory access fault by GPU node-`.
4. **non-finite grep = 0** — `tr -d '\0' < logs/engine-prod-champion.log \| grep -acE 'non-finite logits|#879'`
   on the boot's own slice. **Any hit is a NEW defect**: roll back, hand it to the operator, do not
   retry into an average.

### 2.5 Record

Append the boot's identity table, the four acceptance results and the memory blocks to
`bench/fault-va/out/champion-promotion-2026-11-28.md` (one report, its §0 verdicts first), and
journal it in `journal/managed-ram-pool-2026-11-20.md`.

---

## 3. Rollback (one boot away, both sides intact)

The old tuple is untouched and needs no rebuild:

```sh
./stop-all.sh                        # own invocation
```
```sh
bench/ab-v0210/rpcprof/check-quiet.sh
```
```sh
STRATA_PROD_BIN=/mnt/srcds/Strata/run/staged-fix-pin \
STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-staged-fix-20261127.json \
STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=7000 \
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/prod-rollback-$(date +%Y%m%d-%H%M%S).console 2>&1 &
```
then assert engine `20b86c87…`, helper `9d16742d…`, `/health`, one completion.

The rollback is total: no config file was edited, no pin was overwritten, no default changed.

---

## 4. Post-promotion: delegation

With the promotion in place, **prod `:8009` serves the champion tuple** — the batch-4 engine with
the trim and the two fault-fix gates — for the **GPU-free-gap lanes** (the operator's directive:
subagents run while the box is otherwise idle). Consequences for the lanes:

- **swift lanes** (`llamacpp/swift-1.5-iq3_xxs`) ride this tuple; they die with the engine, as before.
- **deepseek lanes** (`tokenharbor/deepseek-v4.1-flash-1017`) remain the lanes for work that needs
  prod down.
- one subagent at a time on the local engine, unchanged.
- the next window that needs the box stops this prod per §2.1 and restores it per §3 (old pin) or
  §2.2 (champion pin) at the end.
- `CHAMPION.md` / `CHAMPION.json` are **not** updated by this runbook: that is the operator's
  record of what is serving, and it moves only after §2.4 passes. The parent updates it then
  (engine path `run/champion-pin-20261128/strata-engine`, sha `87d26778…`, config
  `prod-config-champion-20261128.json`, the four env additions, and the trim's parity caveat).

---

## 5. Files this runbook depends on

| file | role |
|---|---|
| `run/champion-pin-20261128/` | the pin: `strata-engine` (`87d26778…`), `strata-expert-helper-patient` (`9d16742d…`), `SHA256SUMS`, `README.md` (provenance), the launcher-layout symlinks |
| `prod-config-champion-20261128.json` | the derived config (anchor OFF), sha `6f9f20c9aba7a2bedb0b550f785523ab7a25d0a47318a272b7ebaa1141a86e8f` |
| `prod-config-staged-fix-20261127.json` | the **live** base, untouched (`dc646ae2…`) |
| `bench/fault-va/out/make_champion_config.py` | the generator; asserts the diff is exactly the declared env additions + exe + log |
| `bench/fault-va/out/champion-build-batch4.sh` + `bench/fault-va/out/logs/champion-build-batch4.log` | how the engine was built |
| `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` | the launcher (unchanged; overridden by env, never edited) |
| `stop-all.sh`, `bench/ab-v0210/rpcprof/check-quiet.sh` | stop discipline |
| `bench/fault-va/out/combined-2026-11-28/report-2026-11-29.md` | gate 1/2 (the window's parity verdict) |
| `bench/fault-va/out/separator-report-2026-11-28.md`, `revalidation-report-2026-11-28.md`, `faultval-report-2026-11-28.md` | the measured evidence for each element |
