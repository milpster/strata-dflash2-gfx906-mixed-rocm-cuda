# SEPARATOR window — trim / nohuge / control on the staged-fix pin (2026-11-28)

**Status: READ-ONLY PREP.** This note plans a window; it boots nothing, stops nothing, sends no
traffic to `:8009`, touches no GPU. It is executed by a **remote lane**, only **after the lineage
window** (`bench/fault-va/out/lineage-ab-runbook-2026-11-28.md`, sha
`fa1dbbdcce6de44bf3a8ccd047c973280822fd6d9384e82f46223ad95a32f647`) **has restored prod and
verified it** (health + one real completion, `AGENTS.md`). One subagent at a time; nobody stops
`:8009` while a subagent is mid-turn.

**The question.** The 29.1 -> 20.6 tok/s step inside the fork, at the operator's standing regime
(`journal/testing-regime-2026-11-28.md`, sha
`27ad636a5bfc5a85b8c40a74b746c24512c1e638d7247d99c2e5deb7cf3f7b9b`): **which knob inside the
promoted fork costs the TG** — the missing per-stage dense-weight trim, or the two config deltas.
Design source: `bench/fault-va/out/slowdown-cause-analysis-2026-11-28.md` (sha
`df709e795943d02ffcfd44bee94a13cd712b4845ea865b6eb4d0b477308ef635`), section "What can separate".

**Arms (all on the staged-fix pin — the fork tuple, unchanged except one injection each).**

| arm | tuple | injection | hypothesis it tests |
|---|---|---|---|
| **C** | fork as promoted | none | the control (reproduces the running window's B rows) |
| **T** | fork as promoted | `STRATA_STAGE_TRIM=1` in the boot env | candidate 1: no per-stage dense-weight trim (301 vs 188 matrices) |
| **N** | fork as promoted | `STRATA_POOL_NOHUGEPAGE=1` in the boot env | candidate 2: THP on the 32 GiB expert pool |

---

## 1. Pins, configs, corpora (all verified on disk 2026-11-28 02:20 CET)

| item | path | sha256 / value | source of the value |
|---|---|---|---|
| engine (all three arms) | `run/staged-fix-pin/strata-engine` (via `rpcw-hip/strata`) | `20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db` | `sha256sum` re-run today; equals `run/staged-fix-pin/SHA256SUMS` |
| helper (all three arms) | `run/staged-fix-pin/strata-expert-helper-patient` | `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2` | same |
| config (C/N/T base) | `prod-config-staged-fix-20261127.json` | `dc646ae275e0083247d81da95aabbe29a3651416bbea4e069e7924ce3cd18abb` | `sha256sum` today |
| config (window copy) | `prod-config-staged-fix-separator.json` (derived, §2c) | recorded at generation | one string differs from the base |
| work tree | `v0215` | must equal the config `cwd` | `prod-config-staged-fix-20261127.json` `cwd` |
| engine log (append) | `logs/engine-prod-staged-fix.log` | append; driver records byte offsets | config `log` |
| corpus, regime dec | `bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin` | `65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0`, 796,618 B, 143,893 tokens | `sha256sum`/`stat` today; regime §2 |
| corpus, 58k anchor | `bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/pp239k.ctx323200.bin` | `210b16b32b8658e68b863442d3c2d9ebde7eb3c9d50b0cea8c28e7d045c0ea68`, 323,200 B, 58,423 tokens | `sha256sum` today; lineage runbook §3 |
| launcher | `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` | `STRATA_PROD_BIN` :36, `STRATA_PROD_CONFIG` :39, `STRATA_PROD_WORK` :21, helper knobs :114-115, engine env :135-137 | read |
| supervisor state | `run/prod-swift15-f16kv-mixed-supervisor.json` | `engine_pid`, `generation` | read |

The config names `layer_split` **30**, and the server appends `--layer-split 30` to the engine
argv (seen in the boot's own `engine started:` line, `logs/engine-prod-staged-fix.log:6`). This
matters: the trim is silently **ignored** without an explicit split
(`strata generate: --trim-stage-weights needs a layer split across GPUs (ignored)`, fork
`src/program/generate.cpp:5797`).

---

## 2. The two injection points — exact, and why no frozen config is edited

### 2a. Trim: `STRATA_STAGE_TRIM=1` (env), not `--trim-stage-weights` (argv)

The switch has two spellings and they are the same switch:

- argv: `--trim-stage-weights` -> `o.trim_stage_weights = true`
  (`/mnt/srcds/Strata-wt-helper-ipc/src/program/generate.cpp:4109`; the option is declared
  `bool trim_stage_weights = false;` at `:953` — the line the slowdown note cites. The main
  checkout `/mnt/srcds/Strata/src/program/generate.cpp:943` is a different tree at a shifted
  line, same code.)
- env: `STRATA_STAGE_TRIM` (any value but `0`/empty), read in the same statement:
  `bool trim_asked = o.trim_stage_weights || [] { const char* v = std::getenv("STRATA_STAGE_TRIM");
  return v != nullptr && v[0] != 0 && std::string(v) != "0"; }();` (`:5671-5676`; comment "the
  same switch as STRATA_STAGE_TRIM=1 (PR #639)" at `:5670`).
- It is applied only with an explicit split: `stage_trim = trim_asked && multi_gpu && !split_auto
  && !split_at.empty()` (`:5778`), and the trimmed boot prints its own identity line,
  `strata generate: layer split: CUDA0 loads the dense weights of layers 0-%lld only` (`:5825`).

**Injection chain (verified in the source, not assumed):**

1. the boot env is inherited by `pair_supervisor.py` (`environment = dict(os.environ,
   STRATA_PAIR_RECORD=...)`, `tools/mixed_gpu/pair_supervisor.py:318`) and by the launcher;
2. the launcher passes its env to `serve/server.py` and unsets only
   `CUDA_VISIBLE_DEVICES STRATA_ARENA_MMAP GPU_PINNED_MIN_XFER_SIZE HSA_USERPTR_FOR_PAGED_MEM
   LD_PRELOAD` (`launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh:135-137`) — `STRATA_STAGE_TRIM`
   and `STRATA_POOL_NOHUGEPAGE` are not in that list;
3. `child_env()` starts from `dict(os.environ)` and then overlays the config's `env` map
   (`v0215/serve/server.py:4518, 4527`); the pinned config's 27-entry env carries **neither** key,
   so both survive untouched;
4. the engine is spawned with that env (`popen(... env=env ...)`, `v0215/serve/server.py:1302`)
   and reads it with `std::getenv`.

So the **minimal injection is one env assignment on the boot command; the frozen config is not
edited**. `--trim-stage-weights` would mean adding an argv element to the config's 73-arg array —
strictly worse, and the same switch.

Both knobs are present in the **pinned binary itself**, not just the source:
`strings run/staged-fix-pin/strata-engine` contains `--trim-stage-weights`, `STRATA_STAGE_TRIM`,
`layer split: CUDA0 loads the dense weights of layers 0-%lld only`,
`STRATA_POOL_NOHUGEPAGE` and the pool mapping line.

### 2b. Nohuge: `STRATA_POOL_NOHUGEPAGE=1` (env)

Presence-based knob on the RAM pool (worktree `src/core/ram_pool.cpp:10, 237-245`:
`if (std::getenv("STRATA_POOL_NOHUGEPAGE") != nullptr)` -> `MADV_NOHUGEPAGE`); same env chain as
2a. Its identity line is `strata: RAM pool: %.1f MiB (%llu bytes) mapping: transparent huge pages
off (MADV_NOHUGEPAGE; STRATA_POOL_NOHUGEPAGE)` (`ram_pool.cpp:245`) — present in the port era
(`logs/engine-prod-port0218.log:5171`) and absent from every promoted-fork boot (no such line in
`logs/engine-prod-staged-fix.log`).

**Not reachable: the helper.** The launcher scrubs the helper's env (`env -i` with a fixed list,
`launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh:109-112`: `STRATA_HELPER_REPLY_TIMEOUT_MS PATH HOME
TERM` + three profile vars), so nohuge cannot be given to the helper without editing the launcher.
The arm targets the **engine's** pool; say so in the report.

### 2c. One necessary deviation from the lineage runbook: a window-owned conversation cache

**Finding, measured in the running window today:** the prod conversation cache
(`run/prod-staged-fix-cache`, 4096 MiB RAM + 24,576 MiB disk) persists across boots, so the
**second boot of the same corpus comes back warm and the leg is void** by the coldness gate:

| record (running lineage window) | request 1 wall | judge line |
|---|---|---|
| `bench/fault-va/out/lineage-ab/records/A-r1/A-pp58k-tg.json` | 272.98 s | `= 0 reused + 58423 read` — cold, counts |
| `bench/fault-va/out/lineage-ab/records/A-r2/A-pp58k-tg.json` | 14.62 s | `= 58418 reused + 5 read` — **warm, void** |
| `bench/fault-va/out/lineage-ab/records/B-r1/B-pp58k-tg.json` | 274.75 s | `= 0 reused` — cold |
| `bench/fault-va/out/lineage-ab/records/B-r2/B-pp58k-tg.json` | 40.94 s | `= 58418 reused` — **warm, void** |

Both rep-2 rows of the running window are rejected by the coldness gate
(`prod_soak.sh:259-300`; lineage runbook §3, §7c). The separator window would repeat that on all
six boots, because it re-reads **one identical corpus**.

**Consequence — two things the parent must accept before the lane boots anything:**

1. **2 reps cannot share one boot.** A second driver call in the same boot reads the conversation
   it just built. So "3 boots x 2 reps" is not achievable at this corpus; the window is **6 boots,
   one rep each**, in exactly the note's `C/T/N/T/C/N` order (rep 1: C, T, N; rep 2: T, C, N).
   If the operator insists on 3 boots, the second rep per arm is warm and voids — say so, do not
   average it.
2. **The cache must be fresh per boot.** Default (no operator waiver needed): generate a derived
   config `prod-config-staged-fix-separator.json` = the base config with **exactly one** string
   changed, the argument after `--conversation-cache-dir` (args index 47) ->
   `/mnt/srcds/Strata/run/separator-cache`, and `rm -f run/separator-cache/*.sess` before each
   boot. It is a cache directory, it is window-owned, and the difference from the promoted tuple is
   one path that no TG measurement reads. Produce it with an on-disk script
   (`bench/fault-va/make-separator-config.py`, the `bench/fault-va/out/lineage-ab/gen-4k-corpus.py`
   pattern), record its sha256 and a `python3 -m json.tool` diff against the base in the window
   log. Alternative, **operator's word only** (lineage §7c): keep the prod cache dir and clear
   `run/prod-staged-fix-cache/*.sess` before each boot.
   **Never** copy a cache forward between boots.

A warm leg is **rejected, never averaged and never retried in the same boot** (§9c).

---

## 3. Harness reused — nothing new is written except the derived config

| purpose | on-disk piece | invocation | live output |
|---|---|---|---|
| readiness gate (pre-boot) | `bench/fault-va/w4_preflight.sh` | `./bench/fault-va/w4_preflight.sh` | `bench/fault-va/out/separator/logs/preflight.log` |
| prerequisite 0 | `bench/ab-v0210/rpcprof/port_ab_prereq0.py` | `--out bench/fault-va/out/prereq-separator --cache-dir bench/ab-v0210/rpcprof/out/port-ab-20261123 --waive-nonengine` | `bench/fault-va/out/logs/prereq-separator-<stamp>.log` |
| host-state snapshot | `bench/ab-v0210/rpcprof/mem-baseline.sh` | `mem-baseline.sh separator-<phase>` | `bench/ab-v0210/rpcprof/out/mem-separator-<phase>-<stamp>.txt` |
| the leg + its memory | `bench/ab-v0210/rpcprof/ab9_driver.py` | §4 — one call per leg, one `--out records/<KEY>` per boot | one JSON per leg |
| the ledger | `bench/ab-v0210/rpcprof/records.py` | `--update bench/fault-va/out/separator/records` | stdout table; `bench/ab-v0210/rpcprof/records.json` |
| whole-window swap attribution | `bench/fault-va/swap-sampler-20261128.sh` | `nohup ... &`, stop file `run/swap-sampler.stop` | `bench/fault-va/out/swap-sampler-20261128.log` |
| stop + 20 s quiet | `stop-all.sh` | `bash stop-all.sh` | `.../logs/stop-<KEY>.log` |
| quiet proof | `bench/ab-v0210/rpcprof/check-quiet.sh` | `bash check-quiet.sh` (exit 0 = quiet) | stdout |
| fault detector | `journalctl` | `journalctl -k --since '@<boot epoch>' --no-pager \| grep -cE 'amdgpu.*fault\|no-retry page fault'` | leg log |

Not usable, for the same reasons as the lineage runbook §2: `port_ab_boot.sh` /
`port_ab_legs.py` (the frozen manifest has no `20b86c87` arm and fails closed),
`bench/fault-va/tg_ab.sh` (diagnostic tuple), `bench/fault-va/prod_soak.sh` (single arm, no
interleave).

`bench/fault-va/monitor-prod-20261128.sh` **must be stopped** with `touch run/prod-monitor.stop`:
it sends real `:8009` traffic and would contaminate every leg. Note the last round in its log.

---

## 4. The leg set (per boot: two legs)

```sh
# L1  the standing-regime dec144k leg (the decisive number)
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm <C|T|N> --leg dec144k --kind tg --ctx 796618 --max-tokens 1024 \
  --prompt-file bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin \
  --prompt-sha256 65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0 \
  --timeout 1800 --engine-pid "$EPID" \
  --out bench/fault-va/out/separator/records/<KEY> \
  --elog /mnt/srcds/Strata/logs/engine-prod-staged-fix.log --hlog "$HLOG" \
  2>&1 | tee bench/fault-va/out/separator/logs/<KEY>-dec144k.json

# L2  the 58k continuity anchor (ties these boots to the running window's rows and the fast-era
#     W3 reference band 29.4-35.5 tok/s; lineage runbook §6)
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm <C|T|N> --leg pp58k-tg --kind tg --ctx 323200 --max-tokens 1024 \
  --prompt-file bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/pp239k.ctx323200.bin \
  --prompt-sha256 210b16b32b8658e68b863442d3c2d9ebde7eb3c9d50b0cea8c28e7d045c0ea68 \
  --timeout 1800 --engine-pid "$EPID" \
  --out bench/fault-va/out/separator/records/<KEY> \
  --elog /mnt/srcds/Strata/logs/engine-prod-staged-fix.log --hlog "$HLOG" \
  2>&1 | tee bench/fault-va/out/separator/logs/<KEY>-pp58k.json
```

`EPID=$(jq -r .engine_pid run/prod-swift15-f16kv-mixed-supervisor.json)`;
`HLOG=$(ls -t logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-*-helper.log | head -1)`.
Record names are `<arm>-<leg>.json` (`ab9_driver.py:392`), so **one `--out` subdirectory per
boot** or the next boot's same-named leg overwrites it (`records/sep-C-r1/`, `records/sep-T-r1/`,
...). `records.py` pools over the parent directory.

**Why the dec leg runs first in a boot:** its rows must match `W5-B-dec-*`, which were each a
boot's first (and only) leg. The 58k anchor runs after it and is labelled as such.

**Coldness gate, per leg, before it counts:** judge line reads `= 0 reused` (regime §4;
`prod_soak.sh:259-300`). `reused > 0` -> the leg is void.

---

## 5. The window — 6 boots, order C/T/N/T/C/N

| # | KEY | arm | engine | config | boot env addition | legs |
|---|---|---|---|---|---|---|
| 1 | `sep-C-r1` | **C** control | `20b86c87` | `prod-config-staged-fix-separator.json` | — | L1, L2 |
| 2 | `sep-T-r1` | **T** trim | same | same | `STRATA_STAGE_TRIM=1` | L1, L2 |
| 3 | `sep-N-r1` | **N** nohuge | same | same | `STRATA_POOL_NOHUGEPAGE=1` | L1, L2 |
| 4 | `sep-T-r2` | **T** trim | same | same | `STRATA_STAGE_TRIM=1` | L1, L2 |
| 5 | `sep-C-r2` | **C** control | same | same | — | L1, L2 |
| 6 | `sep-N-r2` | **N** nohuge | same | same | `STRATA_POOL_NOHUGEPAGE=1` | L1, L2 |

The `C/T/N/T/C/N` order spreads boot-order drift (disk tier, page cache, thermals) across the
arms; it is the running window's contract interleave pattern (`w2_finish.sh:47-53`) with one rep
per boot.

### 5a. Boot command (one command per boot, detached, its own console log)

Common block — identical for C, T and N except the marked line:

```sh
cd /mnt/srcds/Strata
setsid nohup env \
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/staged-fix-pin \
  STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-staged-fix-separator.json \
  STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
  STRATA_RAM_BUDGET_MIB=36864 \
  STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=7000 \
  ARM_ENV_LINE \
  ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh \
  >> bench/fault-va/out/separator/logs/boot-<KEY>.console 2>&1 < /dev/null &
```

> Note (2026-12-09): harness scripts now default to the prod value `7500` via `${STRATA_PROD_HELPER_FILL_MIB:-7500}`; this block keeps `7000` as historical record only.

| arm | `ARM_ENV_LINE` |
|---|---|
| **C** | *(absent)* |
| **T** | `STRATA_STAGE_TRIM=1` |
| **N** | `STRATA_POOL_NOHUGEPAGE=1` |

`STRATA_PROD_WORK` must equal the config's `cwd` (`v0215`), or the server tree and the engine
tree disagree (`run/staged-fix-pin/PROMOTION-PLAN.md`, *Boot command*). Before each boot:
`rm -f run/separator-cache/*.sess`; `stop-all.sh` has already removed `run/prod-iq3xxs-ud-mixed*.sock`,
and the launcher refuses to boot over a live socket or a busy `:8009`.

### 5b. Wait for health (poll, do not sleep blindly)

```sh
for i in $(seq 1 50); do
  h=$(curl -fsS -m 2 http://127.0.0.1:8009/health 2>/dev/null | head -c 40) && { echo "healthy after ~$((i*10))s: $h"; break; }
  sleep 10
done
```

Startup watchdog 900 s (`--startup-timeout 900`, launcher :72). Measured boot -> health 55-80 s.

### 5c. Identity checks per arm — from the boot's own lines, before any leg fires

Every boot appends to `logs/engine-prod-staged-fix.log`; the boot's slice starts at its
`[strata] ... engine started:` line.

| check | C expected | T expected | N expected | where |
|---|---|---|---|---|
| engine exe / sha | `run/staged-fix-pin/strata-engine`, `20b86c87...` | same | same | `sha256sum /proc/$(jq -r .engine_pid ...)/exe` |
| helper sha | `9d16742d...` | same | same | `sha256sum /proc/$(jq -r .helper_pid ...)/exe` |
| argv | 73 config args + `--layer-split 30` + the two sockets | same | same | `engine started:` line |
| **dense matrix line** | `301 native projection matrices, 2331.54 MiB of weights` | **`~188 ... ~1474 MiB`** (the port's trimmed figure) | `301 ... 2331.54 MiB` | `strata generate: %zu native projection matrices` (fork `:5893`) |
| **trim identity line** | absent | **`layer split: CUDA0 loads the dense weights of layers 0-29 only`** | absent | fork `:5825` |
| **pool mapping line** | absent | absent | **`RAM pool: ... transparent huge pages off (MADV_NOHUGEPAGE; STRATA_POOL_NOHUGEPAGE)`** | `ram_pool.cpp:245` |
| pool bytes | `pool_bytes=34359738368` | same | same | `RAM pool store:` line |
| expert cache slots | 4951 (CUDA0) + 4174 (CUDA1) = **9125** | **~+800 total** (expect ~11,100-11,150) | 9125 | `expert cache auto: ... -> N slots`, `expert cache N slots` |
| eligible pairs | `15451 of 24576 ranked pairs eligible` | **~13,4xx** | 15451 | `expert-helper: asking ... of N eligible` |
| resident experts | `token graph hit path: 9125 resident experts` | ~11,1xx | 9125 | same |
| free VRAM at the split | `11.84 GiB free` -> `9.79 GiB free` (CUDA1) | **+~857 MiB on each card** | as C | `layer split: CUDA1 holds its weights` |
| helper fill | `filled 3655 slots (6.83 GiB)`, `3655 rows ... device free at hello 7569 MiB` | may rise (more free VRAM) | as C | that boot's `-helper.log` |

Baseline values are the promoted 2026-11-27 boot (`logs/engine-prod-staged-fix.log:14, 26, 34, 36,
44, 45` and the helper log of the same boot). They are **identity checks and recorded confounds**,
not pass/fail thresholds — write each boot's own numbers into the report either way.

A mismatch of the **matrix / trim / pool** lines means the injection did not take: stop the pair,
do not fire the legs, record it. A failed injection is **not** a refuted hypothesis (§7).

---

## 6. Choreography

### Phase 0 — pre-flight (prod UP and verified by the lineage window; nothing touched)

1. The lineage window has restored prod **and verified it**: health plus one real completion
   (`AGENTS.md`: health alone is not serving), `/proc/<pid>/exe` sha `20b86c87...`.
2. No subagent mid-turn, and none is spun up until this window ends (AGENTS.md, serving lane).
3. Samplers stopped by their stop files: `touch run/prod-monitor.stop run/swap-sampler.stop`;
   quote the last round of each log. (The monitor sends `:8009` traffic and contaminates legs.)
4. `bash bench/ab-v0210/rpcprof/mem-baseline.sh separator-pre` -> record MemAvailable, swap used,
   page cache, `pgmajfault`, per-card VRAM.
5. `cd run/staged-fix-pin && sha256sum -c SHA256SUMS` (passes today); record
   `sha256sum prod-config-staged-fix-20261127.json` = `dc646ae2...`.
6. Generate the derived config and the separator cache dir (§2c); record its sha256 and the
   one-string diff.
7. Both corpora present with the pinned shas (§1); `records/separator` and `logs` created.
8. Disk: >= 40 GiB free on `bench/ab-v0210/rpcprof/out` (prereq-0 gate) and >= 25 GiB for the
   window cache dir.
9. Game / desktop state named (`ps -eo pid,rss,args | grep -iE 'game|steam|wine'`), as §9d.
10. `logs/engine-prod-staged-fix.log` size noted (append-only; the driver records offsets).

### Phase 1 — prod down (its own invocation)

```sh
cd /mnt/srcds/Strata && bash stop-all.sh 2>&1 | tee bench/fault-va/out/separator/logs/stop-prod.log
sleep 20; bash bench/ab-v0210/rpcprof/check-quiet.sh      # exit 0, "QUIET: ..."
```

`stop-all.sh` is the verb for this launcher: it TERMs every supervisor through its state file,
sweeps `launch-prod-`/`strata --serve`/`strata-expert-helper`, removes
`run/prod-iq3xxs-ud-mixed*.sock`, and proves 20 s of quiet. `stop-prod.sh` leaves the sockets and
the next boot refuses with `REFUSING: existing socket`.

### Phase 1b — readiness gate

```sh
./bench/fault-va/w4_preflight.sh 2>&1 | tee bench/fault-va/out/separator/logs/preflight.log
```

Exit 0 required. Its unwaivable per-process rule can be the agent host measuring itself — a parent
decision, never a lane waiver.

### Phase 2 — per boot (6x; boot and stop are SEPARATE invocations)

1. prove quiet (§1b output, plus `ss -H -ltn 'sport = :8009'` empty);
2. `rm -f run/separator-cache/*.sess` (§2c);
3. boot (§5a) -> health poll (§5b);
4. identity checks (§5c) — **before any leg**;
5. fire L1 then L2 (§4), each into its own `records/<KEY>`;
6. acknowledge each leg: judge line present, `= 0 reused` on request 1, `gen_tok >= 400`,
   `mem.max_rss_mib`, `mem.min_avail_mib`, `mem.max_swap_used_mib`, `mem.max_vram_mib` all
   non-null, `engine_sha256 == 20b86c87...`;
7. `bash stop-all.sh` + `sleep 20; bash check-quiet.sh`; record
   `jq .generation run/prod-swift15-f16kv-mixed-supervisor.json` before and after the boot (a bump
   inside a boot voids that boot).

### Phase 3 — restore prod (exactly the promoted tuple, no arm env)

```sh
cd /mnt/srcds/Strata
setsid nohup env \
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/staged-fix-pin \
  STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-staged-fix-20261127.json \
  STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
  STRATA_RAM_BUDGET_MIB=36864 \
  STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=7000 \
  ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh \
  >> logs/prod-restore-$(date +%Y%m%d-%H%M%S).console 2>&1 < /dev/null &
```

> Note (2026-12-09): harness scripts now default to the prod value `7500` via `${STRATA_PROD_HELPER_FILL_MIB:-7500}`; this block keeps `7000` as historical record only.

Note the restored config is the **base** file, not the window copy, and the cache dir is prod's.
Then PROMOTION-PLAN *Verification checklist* 1-3, 5, 6: health, **one real completion**,
`pool_bytes=34359738368`, `/proc/<pid>/exe` sha `20b86c87...`, and
`grep -aE 'non-finite|nonfinite|#879'` over the new boot's logs (any hit is a new defect: stop and
hand it to the operator). Only then may a subagent be spun up.

### Phase 4 — ledger

```sh
.venv/bin/python bench/ab-v0210/rpcprof/records.py --update bench/fault-va/out/separator/records \
  2>&1 | tee bench/fault-va/out/separator/logs/ledger.log
```

The dec144k sha `65594503...` is the fast era's own corpus sha, so the ledger prints the reference
band (W2-B 33.7/32.0/33.3, W5-B 30.9/30.4/30.4/30.7/30.3, W4-B 29.8/31.9; regime §3) in the same
table as this window's rows. The pp239k sha pools with `W3-B` (29.4/35.5/32.5).

---

## 7. The discriminator and the decisive rule (stated before the numbers exist)

**Primary metric:** TG `gen_tps` from the judge line of L1 request 1, per arm, same corpus sha.

| comparison | what it says |
|---|---|
| **T vs C** | the trim's price. Structurally confirmed if T prints `188 / ~1474 MiB`, the `CUDA0 loads the dense weights of layers 0-29 only` line, ~+800 cache slots, eligible ~13,4xx, and rows/gen falling from ~90.8 toward ~67.8 |
| **N vs C** | the nohuge price. Its signature is **per-row helper latency** with rows/gen **unchanged** (a pool page/TLB effect, not a cache-size effect): tps up while `rows/gen` stays ~90.8 => per-row latency fell (rows/s = rows/gen x gen_tps) |
| C vs the running window's B rows and the fast-era band | the control must reproduce ~20.6 tok/s at dec144k (fork) and 20.8-24.7 at 58k (W8). A C far off either means the box moved, not the arm |

**The decisive rule (pre-registered).** Call a difference decisive only if the two arm medians
differ by more than the larger within-arm spread. At n=2 that means **a gap under ~3 tok/s is NOT
decisive** and the report must say so (the lineage runbook's rule; the fast era's own within-arm
spread at one cap was 28.9-35.5). Then note the arithmetic the rule bites on: the trim's measured
price on the port was ~11 % (W7: 222.8/225.4 vs 251.3 at 144k), and **11 % of ~21 tok/s is ~2.3
tok/s — inside the 3 tok/s bar**. Therefore:

- the **structural** identity lines (188 vs 301 matrices, cache slots, eligible pairs, rows/gen) are
  what *confirm or refute the mechanism*, independent of sample size;
- the tok/s rows give the *size*; a T-C gap in (0, 3) tok/s is **"trim present, effect at or below
  this window's resolution"**, not "refuted". If that happens, the tiebreak is the same 6 boots
  with one more rep per arm, or the pp58k anchor promoted to a second decisive leg — a parent
  decision, since either doubles the wall.

**Verdict phrasing (one of four; mechanics first, speed second):**

| verdict | condition | what it means for the promotion decision |
|---|---|---|
| **trim-confirmed** | T shows the trim lines **and** T-C > spread at dec144k (and/or at the 58k anchor) | the fork's TG gap is the missing trim. Ship it: put `STRATA_STAGE_TRIM=1` in the promoted config's `env` (or backport the port's `trim_stage_weights = true` default), then re-run the regime. What is left of the fork-vs-port gap after T-C is the residual for the next window |
| **trim-refuted** | T shows the trim lines **but** T-C <= spread at dec144k with rows/gen unchanged | the trim changes VRAM, slots and rows/gen but not the TG: candidate 1 is **not** the TG cause. The next window goes at candidate 3 (0.1.57 vs 0.2.18 decode loop) and no config knob is recommended |
| **nohuge-matters** | N-C > spread **with** rows/gen unchanged and per-row latency down | a one-line config fix on the promoted tuple (`STRATA_POOL_NOHUGEPAGE=1`), no build. Recommend it together with its memory cost (§8) |
| **neither** | both T-C and N-C inside the spread | the gap lives in candidate 3, or in the ~1.6 GiB of unattributed footprint the slowdown note names. Report the structural rows anyway — they are the next window's evidence |

If the injection did not take (identity lines wrong), the arm is **void**: report "injection
failed", never a verdict.

---

## 8. Memory discipline (beside every number, without exception)

Every leg reports `max_rss_mib`, `min_avail_mib`, `max_swap_used_mib` and
`max_vram_mib.{card2,card3,nvidia0}` from the driver's sampler (`ab9_driver.py` MemSampler;
operator directive 2026-11-12). No speed number appears without its memory block, and the boot's
own free-VRAM / slot / helper-fill lines go beside it. A T result is reported as "+X tok/s **and**
+~857 MiB free VRAM per card / +N cache slots / helper fill M rows", never as tok/s alone.

---

## 9. Failure paths

### 9a. A fault mid-window (the amdgpu family)

Detect in three independent places: `journalctl -k --since '@<boot epoch>' | grep -E
'amdgpu.*fault|no-retry page fault'`; `tr -d '\0' < logs/engine-prod-staged-fix.log | grep -aE
'Memory access fault by GPU node-|non-finite'`; a record missing, `content_from: "empty"`, or a
wall past the timeout.

**Do:** record the fault verbatim (time, boot key, kernel line, engine line, leg in flight);
**abort the window** — no retry in the same window; go to **Phase 3, restore prod**, verify it,
then report the legs collected so far as INCOMPLETE and the fault in "not measured". The pinned
build already carries two XDMA faults in its own record (`bench/fault-va/out/memory-fault-cause-analysis-2026-11-28.md`
§1, sha `9ef2d8b5ab5682aec13b9b455eaec5c383c23ff8bba58db5602996610806535f`: 01:09:58 and
01:30:10), and the dec144k cold read faulted 2 in ~30 legs (~8 %), so a six-boot dec144k window is
exposed. A fault **completes the fault story**; it does not invalidate other boots' TG rows.

### 9b. An outlier tps

Check the **sha** first, not the number: `prompt_sha256` must equal the pinned corpus sha and
`engine_sha256` the pin. A sha mismatch is a different input or binary -> the leg is **void**,
never averaged. A value inside the arm's own spread is a sample, not an outlier. Outside every
recorded row: ask whether the leg was warm (`reused>0`), whether `min_avail_mib` fell under ~8 GiB
or swap passed ~8 GiB (the post-mortem's 103.3 -> 45.2 tok/s collapse at 5.2 GiB available), and
whether anything else reached `:8009` during the leg.

### 9c. A warm leg (`reused > 0`)

Reject it; never re-run it in the same boot (a second attempt on the same conversation is
definitionally warm); find out why. In this window the answer is the window cache dir, and §2c is
the fix. Record the cache dir's state and the judge line.

### 9d. Confounds to name, every boot, every time

| confound | how |
|---|---|
| game running | `ps -eo pid,rss,args | grep -iE 'game|steam|wine'`; iGPU, ~3-5 GiB of system RAM |
| swap residue | `free -m`; the 11-28 01:09 fault had 31.6 GiB in use |
| page cache | `mem-baseline.sh` + the record's `cached_start_mib`/`cached_end_mib` |
| loadavg | `/proc/loadavg` at each boot |
| VRAM headroom at the split | the boot's own `expert cache auto ... -> N slots` and `layer split: CUDA1 ... free` |
| helper fill | `filled N slots (X GiB)`, `device free now N MiB` |
| other requests during a leg | say "none" only if the monitor was stopped and the swap sampler's log proves it |
| boot order / disk tier | the C/T/N/T/C/N sequence is part of the record; name the effect |
| **window cache cleared** | state, per boot, that `run/separator-cache` was emptied before the boot |

---

## 10. What the report must contain

1. The six boots' identity tables (§5c) — actual lines, per boot, not "verified".
2. Every leg's `gen_tps` + `read_tps` + memory block, per arm, per rep, with the corpus sha and
   the cold/warm judge status.
3. **The two decisive comparisons** — T vs C and N vs C — with the within-arm spreads and the
   decisive rule applied explicitly (n=2; say so).
4. The per-arm structural rows: matrix count/MiB, cache slots, eligible pairs, resident experts,
   helper fill, free VRAM at the split, rows/gen.
5. The verdict, phrased as one of §7's four, with its promotion consequence spelled out.
6. The pp58k anchor rows beside the running window's and the fast-era W3 band (29.4-35.5).
7. Every confound in §9d, populated; the derived config's sha and its one-string diff.
8. Everything not measured, in its own list: candidate 3 (decode loop), the helper's own page
   behaviour (unreachable through the launcher's `env -i`), the `HSA_USERPTR_FOR_PAGED_MEM` axis
   (no arm here), and any arm left unmeasured after a fault.
9. The measured wall against §12's estimate, so the next estimate is calibrated.

---

## 11. What stays confounded (say it before someone else does)

- The trim arm changes **residency** (matrix count, free VRAM, cache slots); the nohuge arm changes
  **page mapping** (THP). Neither is a clean single-variable TG experiment — they are the two knobs
  the promotion record says differ, tested one at a time. That is the point, and it is all this
  window can do: the port era differs by several knobs at once, and candidate 3 has no arm here.
- `STRATA_POOL_NOHUGEPAGE` reaches the **engine's** pool only; the helper's env is scrubbed.
- The derived config's cache-dir path is a difference from the promoted tuple; it exists to keep
  the coldness gate honest and no TG path reads it. Name it in every row's provenance.
- The trim's own ~857 MiB/card may change the helper fill, so T's tps is "trim + the fill it
  enables", not the trim alone — report the helper fill so a reader can see both.

---

## 12. Wall estimate (from measured boot costs, not guesses)

| item | measured | source |
|---|---|---|
| boot -> `/health` | 55-80 s | lineage runbook §4 |
| one dec144k leg (request 1 + continuation) | 578.9 / 601.5 / 600.5 / 597.6 / 594.9 s + ~21 s | `records/W5-B-dec-r0..r4/B-dec144k.json` `walls` |
| one pp58k leg (request 1 + continuation) | 206.5-274.8 s + 27.2 s | `records/W3-B-pp-r*/B-pp239k.json`; `records/B-r1/B-pp58k-tg.json` |
| one 144k boot end-to-end | 11.2-11.6 min (03:02:52->03:14:04 etc.) | `boots/W5-A-dec-r{0,1,2}.json` |
| stop + 20 s quiet + cache prune | ~1 min | lineage runbook §4 |

Per boot the lane spends ~1.5 min boot + ~10.3 min dec144k + ~4-5 min pp58k + ~1 min stop
= **~17 min**. Six boots **~1 h 45 min**; plus Phase 0/1 (~10 min) and Phase 3 restore + verify
(~5 min): **~2 hours; range 1 h 45 - 2 h 15**. State it as an estimate, never a promise. A pp58k
anchor on the rep-1 boots only would save ~12 min; not done by default.

---

## 13. Risks this runbook flags

1. **The decisive bar swallows the predicted effect.** 11 % of ~21 tok/s is ~2.3 tok/s against a
   ~3 tok/s n=2 bar. The structural identity lines are therefore the primary evidence, and the
   report must not call the trim "refuted" on a 2 tok/s gap — that is the resolution, not the
   answer (§7). This is the single riskiest thing in the window's interpretation.
2. **The warm-leg trap is real and already observed** (A-r2/B-r2 of the running window read 58,418
   reused). Without §2c's fresh window cache, two of six boots void and arms fall to n=1.
3. **The pinned build faults** (2 XDMA events on it; ~8 % per dec144k cold read). A fault ends the
   window (§9a); the six-boot plan is exposed.
4. **`ab9_driver` overwrites records per (arm, leg)** — one `--out` dir per boot, or the next
   boot's same-named leg replaces it (`ab9_driver.py:392`).
5. **The launcher's helper env is `env -i`** — a helper-side knob cannot be run without editing
   the launcher; not attempted here.
6. **A generation bump inside a boot** voids that boot's legs; record `jq .generation` at boot and
   at stop.

---

## 14. Board state at the time this note was written (read-only, 2026-11-28 02:20 CET)

- The lineage window is **running**: `bench/fault-va/out/lineage-ab/records/` holds `A-r1`,
  `A-r2`, `B-r1`, `B-r2`; `run/prod-swift15-f16kv-mixed-supervisor.json` reads
  `state: "stopped"`, `reason: "launcher exited"`, generation 1 — prod is down for that window.
- That window's `A-r2`/`B-r2` 58k legs read `58418 reused` (warm, void) — the finding §2c acts on.
- `run/staged-fix-pin` `sha256sum -c` passes; engine `20b86c87...`, helper `9d16742d...`.
- Both corpora carry the pinned shas (§1). This prep changed nothing except this file.

---

## 15. AFTER THE FIX APPROVAL (design only — a different window, not these 6 boots)

**Gate: only after the operator approves the memory-fault fix, and only on a worktree build that
actually contains it. It does not today:**

- `STRATA_REFILL_STAGE_ALL` exists **only in the worktree source, uncommitted**
  (`/mnt/srcds/Strata-wt-helper-ipc/src/core/expert_cache.cpp:923, 941`,
  `src/core/peer_experts.cpp:380`, `src/program/generate.cpp:11589`; `git status` there shows four
  modified files) — and **neither built binary contains the string** (`strings | grep -c
  REFILL_STAGE_ALL` = 0 for both `run/staged-fix-pin/strata-engine` and
  `Strata-wt-helper-ipc/build-906/strata`; that build's mtime is 2026-11-28 01:24:27, older than
  the source edits at 02:19). A rebuild and a new pin are prerequisites.
- `STRATA_SESSION_RESTORE_PINNED` **does not exist in the tree at all** (fix proposal item 3,
  `memory-fault-cause-analysis-2026-11-28.md` §5) — the restore leg below cannot be gated on it
  until it lands.

**Its legs** (the shapes that actually faulted; the dec144k regime covers neither — same note §6):

| leg | shape | why |
|---|---|---|
| F1 | decode of a >= 600-token reply at >= 30k context with **< 200 MiB free VRAM**, 4 boots | the 11-28 01:09:58 shape (decode, near-full card, slot recycling) |
| F2 | **>= 3 park/restore cycles of a >= 40k-token conversation per boot** | the 11-28 01:30:10 shape (fault immediately after `restored 42476 tokens from disk`) |
| F3 | the standing dec144k cold read, once per boot | proves the prefill band is unchanged (the regime's own row) |

**Its gate:** zero faults per shape per arm, with `STRATA_PTR_GUARD=1` proving no pool pointer
reached any copy source on the decode arm, and the memory ledger (`max_rss_mib`/`min_avail_mib`/
`max_swap_used_mib`/per-card VRAM) beside every leg. Arm A = the fixed worktree build, arm B = the
current pin `20b86c87`, interleaved as §5. That window gets its own runbook once the fix is
approved and the build is pinned; these six boots do not exercise the fault band and must not be
reported as if they did.
