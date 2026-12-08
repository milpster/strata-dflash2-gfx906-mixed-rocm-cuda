# FAULT-VALIDATION window — the two memory-fault gates at the fault shapes (2026-11-28)

**Status: READ-ONLY PREP.** This note plans a window; it boots nothing, stops nothing, signals
nothing, touches no GPU, sends no traffic to `:8009`. It is executed by a **remote lane**, only
**after the separator window has finished and prod is restored and verified** (health **and** one
real completion, `AGENTS.md`). One subagent at a time; nobody stops `:8009` while a subagent is
mid-turn. **This window never overlaps another GPU window.**

**What it is.** The runtime gate for the code-approved memory-fault fix
(`aded7fc1d7`/`2998f9be26`/`96fee5e71e`/`db18d2ea7c`/`97fc38c1aa`;
`bench/fault-va/out/review-tg-ab/review-faultfix-1.md` round 4, **APPROVE**, sha
`8cf1aac01bcd`). It must show that the two gates
(`STRATA_REFILL_STAGE_ALL=1`, `STRATA_SESSION_RESTORE_PINNED=1`) kill the fault class **at the
shapes that actually faulted**, and it must record gate 1's latency cost, because its ring take
**blocks on the token path** (`expert_cache.cpp:639`, quoted in the review's "A/B cost the
validation window must record").

**Spec sources (read, sha256 recorded 2026-11-28).**

| source | sha256 | what it fixes |
|---|---|---|
| `bench/fault-va/out/memory-fault-cause-analysis-2026-11-28.md` | `9ef2d8b5ab56…` | the fault band, §5-§6: the required shapes |
| `bench/fault-va/out/review-tg-ab/review-faultfix-1.md` | `8cf1aac01bcd…` | item 9 (runtime requirements) + the A/B cost note |
| worktree `journal/memory-fault-fix-2026-11-28.md` | `9e98c13d7165…` | the validation section |
| `bench/fault-va/out/separator-runbook-2026-11-28.md` | `cf98d09f5b1d…` | the harness pattern reused verbatim |
| `bench/fault-va/out/lineage-ab-runbook-2026-11-28.md` | `fa1dbbdcce6d…` | the harness pattern reused verbatim |
| `journal/testing-regime-2026-11-28.md` | `27ad636a5bfc…` | the standing dec144k leg |

---

## 1. Pins, configs, corpora (verified on disk 2026-11-28, re-run by Phase 0)

| item | path | sha256 / value | evidence |
|---|---|---|---|
| **Arm ON / OFF** engine | `/mnt/srcds/Strata-wt-helper-ipc/build-906/strata` | **`69ac59a4ebe48e36108b75a01a432feeaa7346beb11d3ee1066ebea2b4c237af`** | `sha256sum` today; equals review round 4 |
| worktree HEAD | `/mnt/srcds/Strata-wt-helper-ipc` @ `97fc38c1aa` | branch `helper-ipc-diet` | `git log --oneline -1` |
| gate strings in that binary | — | `STRATA_REFILL_STAGE_ALL` x1, `STRATA_SESSION_RESTORE_PINNED` x3, `STRATA_PTR_GUARD` x4 | `strings -a … \| grep -c` today |
| **Arm PIN** engine | `run/staged-fix-pin/strata-engine` (via `rpcw-hip/strata`) | `20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db` | `sha256sum` today |
| helper (**all three arms, unchanged**) | `run/staged-fix-pin/strata-expert-helper-patient` (via `rpcw-cuda/strata-expert-helper`) | `9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2` | `sha256sum` today |
| base config | `prod-config-staged-fix-20261127.json` | `dc646ae275e0083247d81da95aabbe29a3651416bbea4e069e7924ce3cd18abb` | `sha256sum` today |
| derived configs (work / pin) | §2b | recorded at generation | generator asserts its own diff |
| regime corpus (control) | `bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin` | `65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0`, 796,618 B, 143,893 tokens | `sha256sum`; regime §2 |
| seed corpora A/B/C (NEW inputs) | `bench/fault-va/out/fault-val/corpus/fv-seed-{A,B,C}.ctx265540.bin` | pinned at generation (§3c) | generator prints sha |
| window engine logs | `logs/engine-prod-faultval-work.log`, `logs/engine-prod-faultval-pin.log` | append; driver records byte offsets | derived config `log` |
| launcher | `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` | `STRATA_PROD_BIN`:36, `HELPER="$BIN/rpcw-cuda/…"`:42, `STRATA_PROD_CONFIG`:39, `STRATA_PROD_WORK`:20, env scrub :88-90, engine env :135-137 | read |
| stop / quiet / pre-flight | `stop-all.sh`, `bench/ab-v0210/rpcprof/check-quiet.sh`, `bench/fault-va/w4_preflight.sh` | — | read |

### 1a. The launcher and a worktree binary — how it actually works (and the gotchas)

**`STRATA_PROD_BIN` does not select the engine.** It is a **directory** and the launcher uses it
for the **helper** only — `HELPER="$BIN/rpcw-cuda/strata-expert-helper"` (`:42`) — plus an
existence test on `"$BIN/rpcw-hip/strata"` (`:78`). The **engine path is the config's `exe`**
(`prod-config-staged-fix-20261127.json` → `run/staged-fix-pin/rpcw-hip/strata`), which
`serve/server.py` spawns with `--engine strata`. So:

| gotcha | consequence | what this window does |
|---|---|---|
| **G1. `exe` is the engine, not `STRATA_PROD_BIN`** | pointing `STRATA_PROD_BIN` at the worktree would boot the **pin**, silently — the exact wrong-tuple class of incident `AGENTS.md` names | keep `STRATA_PROD_BIN=/mnt/srcds/Strata/run/staged-fix-pin` (helper unchanged) and put the worktree binary in the derived config's `exe` |
| **G2. `$BIN/rpcw-cuda/…` must exist** | `build-906/` has **no** `rpcw-*` layout (`ls \| grep rpcw` = empty) → the launcher exits 2 "Missing executable" | never set `STRATA_PROD_BIN=…/build-906` |
| **G3. `STRATA_PROD_WORK` must equal the config's `cwd`** | server tree ≠ engine tree | keep `v0215` (config `cwd`) — the engine binary and the server tree are independent by design |
| **G4. `BUILD.json` beside `exe`** | `server.py:1265` reads `Path(exe).parent/BUILD.json` inside `try/except (OSError, ValueError)`; `build-906/BUILD.json` does **not** exist (and neither does the pin dir's) | version reports `None`; harmless, name it in the report, do not "fix" it |
| **G5. ldd must resolve to the 6.1.0/xnack userspace** | `ldd` **without** `LD_LIBRARY_PATH` shows `/opt/rocm-6.4.4` + `/opt/rocm` — a misbuild signature | with the launcher's own `LD_LIBRARY_PATH` the worktree binary resolves **identically to the pin**: `libhipblas.so.2`, `libamdhip64.so.6`, `librocsolver.so.0`, `libamd_comgr.so.2`, `libhsa-runtime64.so.1` → `/opt/rocm-6.1.0/lib`, `librocblas.so.4` → `/home/srcds/rocm-gfx906-xnack/lib`. **Verified today**; Phase 0 re-runs it and refuses on any other line |
| **G6. argv/env compatibility** | the config's 73 args were validated on the pin; the worktree is the same fork +5 commits (diff confined to `expert_cache.{cpp,hpp}`, `conversation_file.cpp`, tests, journal — review round 4) | no new/removed option; the three gate envs are **not** in the launcher's scrub list (`:88-90` unsets `STRATA_DF_*`/`STRATA_DFLASH_*`/`STRATA_DUMP_*`/`STRATA_WINDOW_*`/`STRATA_PREFILL_HELPER`) and **not** in the config's 27-entry `env` → they reach the engine (proved per boot from `/proc/<pid>/environ`, §6 Phase 2c) |
| **G7. the pin binary ignores the gates** | `strings run/staged-fix-pin/strata-engine \| grep -c STRATA_REFILL_STAGE_ALL` = **0** | the PIN arm boots with the gates **unset**; setting them there would prove nothing |

---

## 2. The injections — exact, and why no frozen config is edited in place

### 2a. The three env knobs (one env assignment per boot, nothing else moves)

| knob | arm | effect | parser |
|---|---|---|---|
| `STRATA_REFILL_STAGE_ALL=1` | ON | the three pool→device copies the staged fix missed (`fill_slot`/R4 hit-admit, `kvg_trim`, `PeerExperts::adapt`) go through the cache's three-state pinned queued ring | `refill_stage_all_on()`, `expert_cache.hpp:87-89` |
| `STRATA_SESSION_RESTORE_PINNED=1` | ON | the disk restore's two 16 MiB blocks are `cudaHostRegister`-ed and each block's queued copies are ordered by one event **per block per device** before reuse | `session_restore_pinned_on()`, `session_restore_knobs.hpp:12-14` |
| `STRATA_PTR_GUARD=1` | **ON, OFF and PIN** | arms the pointer guard (§5) | `ptr_guard_enabled()`, `ptr_guard.cpp:184` |

Unset = exactly today's path (gate-off branch is the identical `cudaMemcpyAsync`, review "all three
sites route through the gate"). Never set `STRATA_PTR_GUARD_ABORT` here: an abort mid-leg would end
the boot without the fault it is meant to classify. `STRATA_PTR_GUARD` is on **both** A/B arms so
the latency pair is guard-neutral.

### 2b. The two derived configs — four documented strings each, asserted by the generator

Write `bench/fault-va/make-faultval-config.py` (on disk, not a heredoc) with this body before
Phase 0:

```python
#!/usr/bin/env python3
"""Derive the FAULT-VALIDATION configs from prod-config-staged-fix-20261127.json.

Work copy (arms ON/OFF): exe -> the worktree binary, log -> the window log,
conversation-cache-dir -> the window cache, conversation-cache-disk-mib 24576 -> 40960.
Pin copy  (arm PIN):     log and conversation-cache-dir only; exe stays the promoted pin.
Every other key and argv element is asserted unchanged.
Runbook: bench/fault-va/out/fault-validation-runbook-2026-11-28.md sec 2b.
"""
import json
BASE = "/mnt/srcds/Strata/prod-config-staged-fix-20261127.json"
WORK = "/mnt/srcds/Strata/prod-config-staged-fix-faultval-work.json"
PIN  = "/mnt/srcds/Strata/prod-config-staged-fix-faultval-pin.json"
LOGW = "/mnt/srcds/Strata/logs/engine-prod-faultval-work.log"
LOGP = "/mnt/srcds/Strata/logs/engine-prod-faultval-pin.log"
CACHE = "/mnt/srcds/Strata/run/fault-val-cache"

def derive(out, exe, log, cache, disk_mib):
    base = json.load(open(BASE))
    cfg = json.loads(json.dumps(base))
    args, want = cfg["args"], {}
    def setarg(key, val):
        i = args.index(key); want[i + 1] = val; args[i + 1] = val
    if exe: cfg["exe"] = exe
    if log: cfg["log"] = log
    if cache: setarg("--conversation-cache-dir", cache)
    if disk_mib: setarg("--conversation-cache-disk-mib", disk_mib)
    diffs = [i for i, (a, b) in enumerate(zip(base["args"], cfg["args"])) if a != b]
    assert sorted(diffs) == sorted(want), diffs          # only the intended args moved
    for k in set(base) | set(cfg):
        if k != "args":
            assert (base[k] == cfg[k]) == (k not in ("exe", "log")), k
    json.dump(cfg, open(out, "w"), indent=2)
    print("wrote", out, "changed args", sorted(diffs))

derive(WORK, "/mnt/srcds/Strata-wt-helper-ipc/build-906/strata", LOGW, CACHE, "40960")
derive(PIN,  None, LOGP, CACHE + "-pin", "40960")
```

| diff | from → to | why it must move | risk it introduces |
|---|---|---|---|
| `exe` (work copy) | `run/staged-fix-pin/rpcw-hip/strata` → `/mnt/srcds/Strata-wt-helper-ipc/build-906/strata` | G1: this is the only way the launcher boots another engine | none on the fault shape; identity check proves it took (§6 2c) |
| `log` | `logs/engine-prod-staged-fix.log` → the window log | the guard verdict and the harness **segment a log by engine start**; a window-owned log keeps the evidence clean and short | the append-only prod log is not touched at all |
| `--conversation-cache-dir` | `run/prod-staged-fix-cache` → `run/fault-val-cache` (-pin) | the window must never write the prod cache; and the restore shape needs a **persistent** dir (§3b) | a difference from the promoted tuple, named in every leg's provenance |
| `--conversation-cache-disk-mib` | 24576 → 40960 | the dir must hold 3 seeds (~1.6 GiB each) + up to 4 dec144k generations (~5.2 GiB each) = ~26 GiB, over 24576 MiB → an LRU eviction could take a seed | needs **≥80 GiB free** on that filesystem (Phase 0 gate; §9) |

**Everything else is byte-identical**, including `--layer-split 30`, `--vram-reserve-mib 256`,
`--vram-reserve-later-mib 192`, `--conversation-cache-mib 4096`,
`--conversation-cache-min-tokens 2048`, `--conversation-cache-park-gain 4096`,
`--conversation-cache-ram-mib 512`, `--conversation-cache-disk-idle-save`,
`--conversation-cache-evict-page-cache`, `--kv-resident-mib 4096` and the 27-entry `env`.

`--conversation-cache-evict-page-cache` is **why the restore is a real disk read**: the tier hands
the generation's pages back (`posix_fadvise DONTNEED`, `generate.cpp:1071-1077`), so a restore
cannot silently be served from the page cache — the same property the 01:30 fault had (cause note
§4 H2).

---

## 3. The shapes, and how this window reaches them

### 3a. Q1 — how to drive decode at ≥30k context with <200 MiB free VRAM

**Answer: the disk restore is the loader. No long conversation build-up is needed.**

Evidence, all measured:

| fact | value | source |
|---|---|---|
| a prod boot's own layer-split headroom | **284 MiB free (CUDA0) / 360 MiB (CUDA1)** | `logs/engine-prod-staged-fix.log` 11-27 boot, lineage §5 2c |
| during a 42,476-token disk restore on that tuple | **~127-180 MiB free** | cause note §1 row 37 (`elog :621`, `:790`) |
| the ledger's own 58k legs already ran near the band | `max_vram_mib` **16,315 / 16,273** of **16,368** per card → **53 / 95 MiB free** | `bench/fault-va/out/lineage-ab/records/A-r1/A-pp58k-tg.json`; `/sys/class/drm/card{2,3}/device/mem_info_vram_total` = 16,368 MiB |
| the 01:09:58 fault itself | decode, 22,763-token request, **72 MiB free**, 3 h 07 min in | cause note §1 row 36 |

So the fault band's "near-full card" is this box's **normal** serving state, not a state that needs
three hours to build: mounting a 48k conversation grows the elastic K/V (it takes slots back from
the expert cache — the boot's own `K/V grown to N cells … the expert cache gave N slots` line), and
the per-card free-VRAM figure lands under 200 MiB **within the first two minutes of a boot**. The
leg that reaches it is §4's restore-decode leg; the acceptance for "shape reached" is measured, not
assumed: `16368 − mem.max_vram_mib.cardN < 200` on the stage's own card, and the boot's own
`foresight swap` / `K/V grown` lines quoted beside it (§6 2e).

**What a build-up would cost and why it is not used:** a 3-hour conversation is not reproducible on
demand, and the post-mortem's own driver (`ab9_driver.py`) sends a **single user message** (no
conversation id, no multi-turn history), so "grow a chat for 3 hours" has no harness. `prod_soak.sh`
does not build conversations either: its "multi-turn park/restore" is `--kind tg` (the same prompt
twice), and a same-prompt repeat cannot restore from disk (§3b) — it is served from a checkpoint.

### 3b. Q2 — how to force ≥3 park + disk restores per boot, stage 1 included

The mechanics, from the source (all quoted in the review's and this note's pins):

| mechanism | rule | source |
|---|---|---|
| park to disk | a parked conversation is streamed to a generation in `--conversation-cache-dir`; `--conversation-cache-disk-idle-save` publishes the **active** one at a complete-request boundary, gated by `--conversation-cache-park-gain` | `generate.cpp:1047-1077` |
| **disk-only park** | a snapshot **over `--conversation-cache-ram-mib` (512 MiB)** goes to disk **only** — no host copy is built; "the published generation serves the next restore" | `generate.cpp:15342-15355` |
| a 48k conversation's snapshot | ~1.6 GiB ≫ 512 MiB → **always disk-only** | `generate.cpp:15348-15355` |
| **when a disk restore happens** | `disk_wins = disk_tokens > max(resume, slot_tokens, parked.tokens)`: the file only mounts when it is **deeper than every start this session already holds** (live session, prompt-cache checkpoints, batch slots, the RAM cache) | `generate.cpp:19735-19748` |
| **a fresh boot holds none of them** | resume = 0, slot = 0, parked = 0 → the first request on a seeded conversation **always** mounts from disk | same |
| a same-prompt repeat inside one boot | resume = the prompt's own length (= `disk_tokens`) → **not deeper → no disk restore**; it is a checkpoint resume | same |
| one image per stage on a split | a layer-split park writes one image per stage, and a stage-1 region's write runs under `OnDevice(disk_dev(1))` — the R1 target | `generate.cpp:14844-14905`, `review-faultfix-1.md` R1 |

**Therefore the cycle is a cross-boot hop, exactly as prod lived it** (the cause note's H2: a 22.7k
conversation parked, restored on the next boot; `restored 42476 tokens from disk (full generation) in
15404.0 ms` was the line directly before the 01:30:10 fault):

1. **prime boot** — three cold 48k-token reads, one per seed corpus A/B/C, each generating 1024
   tokens; each ends with `disk park streamed N tokens …` and/or `parked to disk only (N tokens,
   snapshot … over the 512 MiB RAM ceiling; the published generation serves the next restore …)`.
2. **each following boot** — request A, then B, then C at the same byte-identical prompt; each
   opens with `conversation cache: restored N tokens from disk (full generation|checkpoint) in X ms:
   …` and then **decodes 1024 tokens at ~48k context with <200 MiB free VRAM**. That single leg is
   F1 and F2 at once — the 01:30 shape (restore, then decode on the card it landed on).
3. three seeds → **≥3 parks (prime boot) and ≥3 disk restores (every later boot)**, each writing all
   stage images, stage 1 included (the split is `--layer-split 30`: CUDA0 = layers 0-29 = stage 0,
   CUDA1 = stage 1).

`--conversation-cache-park-gain 4096` is why a restore boot does **not** re-park: the session
advances 1,024 tokens past the generation, under the 4,096 gain → `disk park skipped`. That is
correct and expected; the seed stays published for the next boot. Report the skip line, do not
treat it as a shape miss.

### 3c. The seed corpora (CPU-only, before prod goes down; **new inputs**, pinned)

`champions_prepare.build_paired_prompt(work, pair, ctx)` is deterministic and **head-tagged**
(diverges at token zero). Its own docstring records that at one `ctx` two corpora share ~all body
bytes, so pass a **distinct `seed`** per conversation (`seed=1729+pair`) — a new input, pinned, never
pooled:

```
.venv/bin/python - <<'PY'
import hashlib, pathlib, sys
sys.path.insert(0, "bench/ab-v0210/rpcprof")
import champions_prepare
for pair, name in enumerate("ABC"):
    ctx = 265540                      # = 48,000 tokens at 5.5321 B/token (measured ratio)
    blob = champions_prepare.build_paired_prompt("faultval-seed" + name, pair, ctx, seed=1729 + pair)
    dest = pathlib.Path("bench/fault-va/out/fault-val/corpus/fv-seed-%s.ctx%d.bin" % (name, ctx))
    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(blob)
    print(name, len(blob), hashlib.sha256(blob).hexdigest())
PY
```

Record the three shas in the window log and pass them as `--prompt-sha256`. **Never regenerate
between boots** (a regenerated file with the same name is byte-identical, but a changed `work`/`ctx`
silently gives a new conversation and voids the restore).

---

## 4. The legs — exact commands

```
KEY=<arm>-r<N>            # e.g. fv-ON-r2, fv-OFF-r1, fv-PIN-r2
ELOG=/mnt/srcds/Strata/logs/engine-prod-faultval-work.log     # -pin.log for PIN
HLOG=$(ls -t logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-*-helper.log | head -1)
EPID=$(jq -r .engine_pid run/prod-swift15-f16kv-mixed-supervisor.json)
OUT=bench/fault-va/out/fault-val/records/$KEY
```

**F1+F2 (every boot) — three restore-decode legs, one per seed. Boot 1 of an arm runs the same three
without prior seeds: that is the prime (`park`) half, and its judge line must read `= 0 reused`.**

```
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm <ON|OFF|PIN> --leg seed<A|B|C> --kind prefill --ctx 265540 --max-tokens 1536 \
  --prompt-file bench/fault-va/out/fault-val/corpus/fv-seed-<A|B|C>.ctx265540.bin \
  --prompt-sha256 <pinned for that seed> --timeout 1800 --engine-pid "$EPID" \
  --out "$OUT" --elog "$ELOG" --hlog "$HLOG" \
  2>&1 | tee bench/fault-va/out/fault-val/logs/$KEY-seed<A|B|C>.json
```

**Why `--max-tokens 1536`:** the server's answer-room rule leaves
`cap − min(max(512, cap//4), cap//2)` for the reply (`v0215/serve/server.py:225`;
`journal/testing-regime-2026-11-28.md` §2). At 1,536 that is `1536 − 512 = 1024` generated —
the cause note's `≥600` decode requirement. **A cap of 1,024 would produce 512 and fail the shape.**
This is a **diagnostic shape, not a TG claim**: the operator's regime row (dec144k, cap 1,024)
is untouched and this window makes no TG statement from an F1/F2 leg.

**F3 (control) — the standing dec144k leg, unchanged.**

```
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm <ON|OFF|PIN> --leg dec144k --kind tg --ctx 796618 --max-tokens 1024 \
  --prompt-file bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin \
  --prompt-sha256 65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0 \
  --timeout 1800 --engine-pid "$EPID" --out "$OUT" --elog "$ELOG" --hlog "$HLOG" \
  2>&1 | tee bench/fault-va/out/fault-val/logs/$KEY-dec144k.json
```

**Leg order inside a boot: F1+F2 (A, B, C) then F3.** The restores must happen on the coldest
possible session (a fresh boot: no live state, no checkpoints) — that is what makes `disk_wins` true
(`generate.cpp:19741`). Running the context-heavy dec144k leg first would load the session and could
turn a seed restore into a checkpoint resume.

**Known and accepted:** on boots **2-4** the dec144k corpus's own generation exists, so that request
is served by a ~143,893-token **disk restore** (`reused > 0`) instead of a cold read. Report it as
`warm (restore), not a control row`; it is extra restore evidence, never a prefill sample. The
**cold** control row is boot 1 of each arm (dir freshly cleared → no dec144k generation yet).

---

## 5. Q3 — the `STRATA_PTR_GUARD` discriminator, exactly

**What prints, where.** `ptr_guard.cpp` writes to **stderr**, which is the derived config's `log`
(the engine log the driver slices). Line form (`print_hit`, `ptr_guard.cpp:84-92`):

```
strata ptr-guard: HOST POINTER IN DEVICE PATH: where=<site> in_pool=0|1 ptr=<addr> offset=<n> \
  pool_base=<hex> pool_bytes=<n> detail=<role=- buf=- bytes=<n> | layer=<l> expert=<e> slot=<s> fill=<how> bytes=<n>>
```

| seam family | when it prints | what it means |
|---|---|---|
| `expert_source:hit_fill.blob` (`fill=hit_admit`), `kvg_trim`, `peer_experts:swap.fill`, `expert_source:plan.*` | **in-pool hits only**, lossless (`ptr_guard_check_fill`/`check`, `:196-231`) | the R4 hit-admit / trim / peer fill was handed a **pool** pointer — the H1 seam. `fill=hit_admit` names the decode path's caller (`expert_source.cpp:5596`) |
| `conversation:kv_stream_write`, `conversation:state_stream_write` (`role=src|dst buf=<part> bytes=<n>`) | **every operand, ungated** — `in_pool=0` is the interesting case (`ptr_guard_check_copy`, `:232-276`) | the restore's write sink was handed a pointer; the **16 MiB pageable block** is the H2 source |
| `pool_adapter:*`, `pool_store:acquire`, `expert_source:fetch.src`, `generate:pin_blobs.register`, `conversation:*` | known host handoffs (`check_expected`/`dedup`) | a match here is **never** a TRUE HIT (the verdict tool marks them expected) |

**The verdict line.** Run the on-disk tool, do not eyeball it:

```
python3 bench/fault-va/guard_verdict.py "$ELOG" --json bench/fault-va/out/fault-val/logs/$KEY-guard.json
```

| verdict | exit | how it is decided (`guard_verdict.py` docstring) | reading for this window |
|---|---|---|---|
| **TRUE HIT** | 3 | some **unexpected**-seam line's `ptr` **equals** the kernel's fault address | H1 proven: the pointer handed to that copy **is** the faulting address. The line's `where=`/`detail=` names the call site |
| **CONTAINED** | 3 | no exact match, but a line with `bytes=<n>` printed **before** the fault satisfies `ptr ≤ addr < ptr+n` | **which line contains it decides the hypothesis**: a `fill=hit_admit`/`kvg_trim`/`peer_experts:swap.fill` range ⇒ **H1**; a `conversation:kv_stream_write`/`state_stream_write` range (role=src) ⇒ **H2** |
| **OUTSIDE GUARDED RANGES** | 4 | ranges were testable and none contains the address | neither H1 nor H2 reproduced on this shape: the fault class has another seam. The next window's evidence |
| **NO FAULT** | 0 | no fault **and** arming proven | the gates held (only valid with the arming proof, §6 2c) |
| **GUARD ABSENT** | 5 | the fault's own boot has no guard evidence | instrument not armed: **no result either way** |

**Arming proof is mandatory, and it is not the guard's own output.** No gate prints an identity line
on success (`dma_from_host` prints nothing; `pin_block`/`warn_record_fail` warn only on failure).
Proof per boot: `tr '\0' '\n' < /proc/$EPID/environ | grep -E
'STRATA_(PTR_GUARD|REFILL_STAGE_ALL|SESSION_RESTORE_PINNED)='` — and for the PIN arm the same
command must show `PTR_GUARD=1` alone. A boot without that proof cannot report NO FAULT.

**Two honest limits of the tool.**
1. `guard_verdict.py`'s `SUMMARY_RE`/`REPEATED_RE` expect an older summary spelling
   (`distinct where+offset=` / `repeated: where=… offset=…`); `ptr_guard.cpp` at
   `1bf637d4bc` prints `dedup summary: distinct=…` and `repeated: where=… ptr=…`, and the
   conversation summary (`distinct_tuples=`) is likewise reported **UNPARSED**. This is cosmetic:
   the hit lines, the ranges and every verdict parse (verified today on a synthetic log). Report it,
   never let it weaken a verdict.
2. A **TRUE HIT is impossible for the restore seam** — `conversation:*` is an expected prefix — so
   H2 can only ever be **CONTAINED**. Say that in the report; it is the tool's design, not a gap.

---

## 6. The arms and the boot plan

| arm | engine | boot env additions | boots | why this n |
|---|---|---|---|---|
| **ON** | worktree `69ac59a4eb` | `STRATA_REFILL_STAGE_ALL=1 STRATA_SESSION_RESTORE_PINNED=1 STRATA_PTR_GUARD=1` | **4** | the cause note §5 fixes 4 boots with `PTR_GUARD`; this arm carries the fault claim |
| **OFF** | worktree `69ac59a4eb` | `STRATA_PTR_GUARD=1` | **4** | the A/B latency pair needs the same n and the same interleave; also the second control (gate-off = the bare copies) |
| **PIN** | `run/staged-fix-pin` `20b86c87` | `STRATA_PTR_GUARD=1` (gates unset — G7) | **2** | the fault-rate control on the **deployed** binary. Two boots can only show whether the shape reproduces at all (its record holds 2 XDMA faults, cause note §1); it cannot establish a rate. **Runs last**, so a control fault never costs the fix's boots |

**Boot order (interleaved, the contract's `A/B/B/A` pattern with one rep per position):**

```
ON-r1  OFF-r1  ON-r2  OFF-r2  ON-r3  OFF-r3  ON-r4  OFF-r4  PIN-r1  PIN-r2
```

`r1` of ON and OFF are the **prime** boots (3 cold 48k reads = the parks); `r2-r4` are the
**restore** boots. PIN-r1 primes, PIN-r2 restores.

### 6a. Wall estimate — from measured costs, not guesses

| item | measured | source |
|---|---|---|
| boot → `/health` | **55-80 s** | lineage §4 |
| a 48k cold read + 1024 decode (prime leg) | **~3.2-3.6 min** (prefill 253-312 tok/s derived: 143,893 tok in 461-568 s ⇒ 48,000 tok = 154-190 s; decode 1,024 tok at 20.6 tok/s ≈ 50 s) | regime §3; separator §7 |
| a 48k disk restore + 1024 decode (restore leg) | **~1.1-1.3 min** (restore 15,404 ms measured for 42,476 tokens ⇒ ~17 s at 48k; + ~50 s decode) | cause note §1 row 37 |
| dec144k leg (2 requests) | **10.0-10.4 min** (578.9-601.5 s + ~21 s) | separator §12 |
| stop + 20 s quiet + engine-log handover | **~1 min** | lineage §4 |
| identity checks + leg acknowledgements | **~1 min** | — |

| boot class | arithmetic | wall |
|---|---|---|
| prime boot (3 prime legs + control) | 1.25 + 1 + 3×3.4 + 10.3 + 1 | **~26 min** |
| restore boot (3 restore legs + control) | 1.25 + 1 + 3×1.2 + 10.3 + 1 | **~18 min** |

**Total: 3 × 26 + 7 × 18 ≈ 204 min ≈ 3 h 25 min**, plus Phase 0/1 (~10 min) and Phase 3 restore +
verify (~5 min) and the guard verdicts/ledger (~10 min) → **~3 h 50 min; range 3 h 30 - 4 h 30.**
State it as an estimate, never a promise.

**Reconciling the cause note's "×4 boots" with the ~11-13 min/boot budget:** the 11-13 min figure is
a **dec144k-only** boot (separator §12: 1.5 boot + 10.3 leg + 1 stop). The fault-shape boots are
**not** that boot — each carries three 48k legs beside the control, so ×4 boots per arm is **~80 min**,
not 45-52 min. Two parent decisions that shorten it, if the window must fit a tighter room:
(a) drop the control leg from boots 2-4 (control n=1 cold row per arm; the prefill band is already
poolable from 24 records at the same sha) → saves **3 × 10.3 × 3 ≈ 93 min**, total **~2 h 15**;
(b) prime legs at `--max-tokens 64` (the park needs the prompt, not the decode) → saves ~2.5 min per
prime boot, **~7 min**. Neither is taken by default; both change what is measured.

---

## 7. Choreography

### Phase 0 — pre-flight (prod UP and verified; nothing touched)

1. **The separator window is COMPLETE and prod is restored and verified**: `/health` **and one real
   completion** (`AGENTS.md`: health alone is not serving), `/proc/<pid>/exe` sha `20b86c87…`.
   This window never overlaps another GPU window.
2. No subagent mid-turn, and none is spun up until this window ends.
3. Samplers stopped **by their stop files**: `touch run/prod-monitor.stop run/swap-sampler.stop`;
   quote the last round of each log. (The monitor sends real `:8009` traffic.)
4. `bash bench/ab-v0210/rpcprof/mem-baseline.sh faultval-pre`; record MemAvailable, swap used, page
   cache, `pgmajfault`, per-card VRAM.
5. `cd run/staged-fix-pin && sha256sum -c SHA256SUMS`; `sha256sum prod-config-staged-fix-20261127.json`
   = `dc646ae2…`; `sha256sum /mnt/srcds/Strata-wt-helper-ipc/build-906/strata` = `69ac59a4eb…`;
   `git -C /mnt/srcds/Strata-wt-helper-ipc log --oneline -1` = `97fc38c1aa`; `git status --short`
   shows no change under `src/`, `include/`, `tests/`.
6. **G5 re-run**: `LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib ldd
   /mnt/srcds/Strata-wt-helper-ipc/build-906/strata` must show `hipblas.so.2`/`amdhip64.so.6` from
   `/opt/rocm-6.1.0/lib` and `rocblas.so.4` from `/home/srcds/rocm-gfx906-xnack/lib`. Any other
   line = **stop the window** (AGENTS.md machine facts).
7. Run `make-faultval-config.py` (§2b); record both derived shas and both changed-arg lists.
8. Generate the three seed corpora (§3c); pin the three shas; `dec144k` present with `65594503…`.
9. Disk: **≥80 GiB free** on the filesystem holding `run/` and `bench/ab-v0210/rpcprof/out`
   (4 the cache budget + 4 the prereq-0 gate); create `bench/fault-va/out/fault-val/{records,logs,corpus}`.
10. Name the card ↔ CUDA mapping rather than assume it:
    `for c in 2 3; do echo card$c $(readlink -f /sys/class/drm/card$c/device); done` (the boot's own
    `layer split: CUDA0 …`/`CUDA1 …` lines are the engine's half of the proof).
11. Game / desktop state named (`ps -eo pid,rss,args | grep -iE 'game|steam|wine'`).
12. Note the sizes of both window logs (append-only; the driver records offsets).

### Phase 1 — prod down (its own invocation)

```
cd /mnt/srcds/Strata && bash stop-all.sh 2>&1 | tee bench/fault-va/out/fault-val/logs/stop-prod.log
sleep 20; bash bench/ab-v0210/rpcprof/check-quiet.sh      # exit 0, "QUIET: …"
```

`stop-all.sh` — **not `stop-prod.sh`** — is the verb for this launcher: it TERMs every supervisor
through its state file, sweeps `launch-prod-`/`strata --serve`/`strata-expert-helper`, removes
`run/prod-iq3xxs-ud-mixed*.sock`, and proves 20 s of quiet (lineage §10 risk 2).

### Phase 1b — readiness gate

```
./bench/fault-va/w4_preflight.sh 2>&1 | tee bench/fault-va/out/fault-val/logs/preflight.log
```

Exit 0 required. Its unwaivable per-process rule can be the agent host measuring itself — a parent
decision, never a lane waiver.

### Phase 2 — per boot (10×; boot and stop are SEPARATE invocations)

**2a. Arm start (once per arm): clear the window cache.** `rm -rf run/fault-val-cache` (or
`run/fault-val-cache-pin`) and re-create it empty. This **diverges deliberately** from the
separator's "clear per boot": the restore shape needs a dir that persists across boots inside an arm
and starts empty at its first boot. Record the state per boot.

**2b. Boot (one command, detached, its own console log).**

```
cd /mnt/srcds/Strata
setsid nohup env \
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/staged-fix-pin \
  STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-staged-fix-faultval-work.json \
  STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
  STRATA_RAM_BUDGET_MIB=36864 \
  STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=7000 \
  <ARM_ENV_LINE> \
  ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh \
  >> bench/fault-va/out/fault-val/logs/boot-<KEY>.console 2>&1 < /dev/null &
```

> Note (2026-12-09): harness scripts now default to the prod value `7500` via `${STRATA_PROD_HELPER_FILL_MIB:-7500}`; this block keeps `7000` as historical record only.

| arm | `ARM_ENV_LINE` | config |
|---|---|---|
| ON | `STRATA_REFILL_STAGE_ALL=1 STRATA_SESSION_RESTORE_PINNED=1 STRATA_PTR_GUARD=1` | `-faultval-work.json` |
| OFF | `STRATA_PTR_GUARD=1` | `-faultval-work.json` |
| PIN | `STRATA_PTR_GUARD=1` | `-faultval-pin.json` |

**2c. Wait for health, then verify the boot's identity from its own lines — before any leg.**

```
for i in $(seq 1 50); do
  h=$(curl -fsS -m 2 http://127.0.0.1:8009/health 2>/dev/null | head -c 40) && { echo "healthy after ~$((i*10))s: $h"; break; }
  sleep 10
done
```

| check | ON/OFF expected | PIN expected | where |
|---|---|---|---|
| engine path in the boot line | `engine started: /mnt/srcds/Strata-wt-helper-ipc/build-906/strata --serve …` | `… run/staged-fix-pin/rpcw-hip/strata …` | `[strata] … engine started:` in the window elog |
| engine sha | `sha256sum /proc/$(jq -r .engine_pid run/prod-swift15-f16kv-mixed-supervisor.json)/exe` = `69ac59a4eb…` | `20b86c87…` | `/proc` |
| helper sha | `9d16742d…` | same | `/proc/<helper_pid>/exe` |
| **gate arming** | `/proc/<engine>/environ` carries **`STRATA_REFILL_STAGE_ALL=1 STRATA_SESSION_RESTORE_PINNED=1 STRATA_PTR_GUARD=1`** | `STRATA_PTR_GUARD=1` only | §5 |
| argv | 73 config args + `--layer-split 30` + the two sockets | same | `engine started:` line |
| dense matrices | `301 native projection matrices, 2331.54 MiB of weights` | same | `strata generate:` |
| pool | `pool_bytes=34359738368` | same | `RAM pool store:` |
| expert cache / split | `expert cache auto: … -> N slots`, `4951` CUDA0 + `4174` CUDA1 = `9125`; `token graph hit path: 9125 resident experts`; `layer split: CUDA1 … free` | same | boot lines |
| **disk tier** | `conversation cache: disk tier ON at /mnt/srcds/Strata/run/fault-val-cache (direct I/O, budget 40960 MiB): generations=…` (and `disk inventory: …` only when the tier refused something) | `…-cache-pin …` | `generate.cpp:14123-14138` |
| helper fill | `filled N slots (X GiB)`, `device free now N MiB` | same | that boot's `-helper.log` |

**A mismatch of the engine path, the engine sha or the arming line is a hard stop** — stop the pair,
do not fire the legs, record why. Free-VRAM/slot/fill figures are identity + recorded confounds, not
thresholds; write the boot's own numbers in either way.

**2d. Fire the legs** (A, B, C, then dec144k) per §4, each into `records/<KEY>`. `ab9_driver`
overwrites records per (arm, leg) — **one `--out` directory per boot** or rep 2 silently replaces
rep 1.

**2e. Acknowledge each leg before it counts.**

| leg | required |
|---|---|
| prime (F1/F2 on a fresh dir) | judge line present, `= 0 reused`, `gen_tok ≥ 600`; the elog slice contains `disk park streamed …` and/or `parked to disk only (… over the 512 MiB RAM ceiling; the published generation serves the next restore …)` |
| restore (F1/F2) | judge line present, **`reused ≥ 40000`**; the elog slice contains **`conversation cache: restored <N≥40000> tokens from disk (…)`**; `gen_tok ≥ 600`; **free VRAM < 200 MiB** on the stage's card (`16368 − mem.max_vram_mib.cardN`, both cards reported) |
| control (F3) | boot 1 of an arm: `= 0 reused`; boots 2-4: `reused > 0` → label `warm (restore)`, not a control row |
| all | `max_rss_mib`, `min_avail_mib`, `max_swap_used_mib`, `max_vram_mib` non-null; `engine_sha256` equals the arm's pin; the elog slice has **no** `disk restore skipped` |

**A `disk restore skipped (<why>); rereading the prompt` line is a shape miss, not a pass.** Record
the reason verbatim; the boot's restore legs are INCOMPLETE. (Its pre-mutation refusals — a damaged
file, a foreign layout, a ring horizon outside the retained history, a K/V that cannot grow — are all
*safe misses*, `generate.cpp:20130-20158`.)

**2f. Stop (SEPARATE invocation) and prove quiet; then the per-boot guard verdict.**

```
bash /mnt/srcds/Strata/stop-all.sh 2>&1 | tee bench/fault-va/out/fault-val/logs/stop-<KEY>.log
sleep 20; bash /mnt/srcds/Strata/bench/ab-v0210/rpcprof/check-quiet.sh
python3 bench/fault-va/guard_verdict.py <window elog> --json bench/fault-va/out/fault-val/logs/<KEY>-guard.json
```

Record `jq .generation run/prod-swift15-f16kv-mixed-supervisor.json` **before and after** each boot:
a bump inside a boot voids that boot's legs.

### Phase 3 — restore prod (exactly the promoted tuple, no arm env, base config)

```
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

Then PROMOTION-PLAN *Verification checklist* 1-3, 5, 6: health, **one real completion**,
`pool_bytes=34359738368`, `/proc/<pid>/exe` sha `20b86c87…`, and
`grep -aE 'non-finite|nonfinite|#879'` over the new boot's logs (any hit is a new defect: stop and
hand it to the operator). Only then may a subagent be spun up.

### Phase 4 — ledger

```
.venv/bin/python bench/ab-v0210/rpcprof/records.py --update bench/fault-va/out/fault-val/records \
  2>&1 | tee bench/fault-va/out/fault-val/logs/ledger.log
```

Declare the shape classes explicitly to the tool's output: F1/F2 legs (ctx 265540, cap 1536) are a
**diagnostic** class and never pool with `dec144k`; the F3 rows pool on `65594503…` and are compared
only to each other and to the ledger's pin-era band (29.8-33.7 tok/s, regime §3).

---

## 8. Pass / fail — pre-registered, before the numbers exist

| gate | rule | where the number comes from |
|---|---|---|
| **1. faults, per shape, per arm** | **0** XDMA/`no-retry page fault` events in the ON arm's 4 boots, and **0** in OFF's 4, for both shapes. Any fault in ON = the fix **failed** at that shape: stop the arm, verdict the log, and hand the operator the finding (no retry in the same window) | `journalctl -k --since '@<boot epoch>' \| grep -E 'amdgpu.*fault\|no-retry page fault'`; `tr -d '\0' < <elog> \| grep -aE 'Memory access fault by GPU node-\|non-finite'`; a record missing / `content_from: "empty"` |
| **2. the owning path** | ON arm: `guard_verdict.py` returns **NO FAULT** for every boot **and** the arming proof is on file. A fault's verdict must name the containing line: `fill=hit_admit`/`kvg_trim`/`peer_experts:swap.fill` ⇒ **H1**; `conversation:kv_stream_write`/`state_stream_write` ⇒ **H2**; OUTSIDE GUARDED RANGES ⇒ neither, name the seam | §5 |
| **3. the shapes were actually reached** | every restore leg: `restored ≥40000 tokens from disk`, `gen_tok ≥ 600`, free VRAM < 200 MiB; every prime boot: a park line per seed. A boot that misses a shape is **INCOMPLETE**, never a pass | §6 2e |
| **4. the latency cost (mandatory, beside the fault count)** | decode tok/s from the F1/F2 restore legs' judge lines, medians of n=12 per arm, **and** the dec144k TG rows. **Bar:** `median(ON) ≥ median(OFF) − max(spread_ON, spread_OFF, 1.5 tok/s)`, where spread = max−min within the arm. A drop inside that bar = "no material decode cost"; a drop beyond it is a **real latency cost** and must be reported as such (it does not refute the fix — the fail-closed ring blocks only when it must) | judge lines |
| **4b. the memory cost** | every latency number is reported with `max_rss_mib`, `min_avail_mib`, `max_swap_used_mib`, per-card `max_vram_mib`, **and** the ring's own pinned footprint (~18.7 MiB per cache, cause note §2) beside the gate-off figure | records + boot lines |

**Why that bar and not the regime's 3 tok/s.** The regime's decisive rule (separator §7) exists for
TG claims at n=2. Here the metric is a diagnostic decode rate with n=12 per arm; the ledger's
tightest within-arm spread at one cap is **0.6 tok/s** (W5-B 30.3-30.9, 5 boots) and its widest
**2.1** (W4-B 29.8/31.9). A fixed ±1.5 tok/s is therefore the floor, not the rule: the measured
spread sets the bar, and 1.5 tok/s is what the window must resolve to call a cost immaterial.
**Guard caveat that travels with every tok/s number:** `STRATA_PTR_GUARD=1` prints one line per
in-pool fill (`ptr_guard_check_fill` is lossless) and `expert_source:hit_fill.blob` fires on the
decode path, so the guarded rate is **not** comparable to the ledger's unguarded rows — only ON vs
OFF, both guarded. If the guarded spreads are too wide to resolve 1.5 tok/s, the extension is one
unguarded pair (ON-r5/OFF-r5, +36 min) — a parent decision.

---

## 9. The fault branch

1. **Detect** in the three independent places of §8 gate 1.
2. **Record verbatim** into the window log: time, KEY, the kernel line (with `GPU node-N` and the
   address), the engine line, the leg in flight, `jq .generation` before/after, and free VRAM +
   swap at the moment.
3. **Run `guard_verdict.py` on that boot's log** — the verdict and its containing line are the whole
   point of the window. `CONTAINED` at a `conversation:*` seam ⇒ H2 still live; at a `fill=*` seam ⇒
   H1 still live (the gate did not cover that caller: name the `where=`).
4. **ON arm:** the arm stops — the fix failed at a shape. Do not retry the same arm in the same
   window. Report the legs collected so far as INCOMPLETE.
5. **OFF / PIN arm:** the fault is the **control signal**. PIN faults and ON does not ⇒ the shape
   reproduces and the gates hold — the strongest single result this window can produce. OFF faults
   and ON does not ⇒ the same claim on the worktree binary. Record and continue at the parent's word.
6. Any fault = the pair restarted (generation bump) = that boot's legs are **void**; go on to
   Phase 3 (restore prod) and verify it before anything else.

---

## 10. Confounds to name, every boot, every time

| confound | how |
|---|---|
| game running | `ps -eo pid,rss,args \| grep -iE 'game\|steam\|wine'`; iGPU, ~3-5 GiB of *system* RAM |
| swap residue | `free -m`; the 11-28 01:09 fault had 31.6 GiB in use |
| page cache | `mem-baseline.sh` + the record's `cached_start_mib`/`cached_end_mib` |
| loadavg | `/proc/loadavg` at each boot |
| VRAM headroom at the split, and the K/V growth | the boot's own `expert cache auto … -> N slots`, `layer split: CUDA1 … free`, `K/V grown to N cells … the expert cache gave N slots`, `foresight swap` |
| helper fill | `filled N slots (X GiB)`, `device free now N MiB` |
| other requests during a leg | say "none" only if the monitor was stopped and the sampler's log proves it |
| boot order / disk tier | the ON/OFF interleave is part of the record; a warm disk across boots is real |
| **window cache state** | per boot: seeds present (by `disk inventory:`), the dir emptied only at the arm's start (§7 Phase 2a) |
| **the guard itself** | armed on every arm; its printed fill lines and its dedup tables cost CPU and log bytes — state it beside every rate |
| **the derived config** | four strings differ from the promoted tuple (exe, log, cache dir, disk budget); name them in every row's provenance |
| the dec144k rows on boots 2-4 | warm (restore) by design — labelled, never billed as a cold control |

---

## 11. What stays confounded, and what this window cannot say

- **A checkpoint mount is not a full-generation mount.** With single-turn prompts the file's depth
  (48,000 + 1,024) always exceeds the prompt (48,000), so every restore is a *checkpoint* mount
  (`(checkpoint)`), not the 01:30 fault's `(full generation)`. Both stream the generation through
  the **same** `RegionStream` blocks and the same per-block-per-device events — the R1/R2 target — but
  the report must say which mount each row was. A full-generation mount needs multi-turn traffic and
  has **no harness** today (`ab9_driver` sends one user message).
- **The 01:09:58 shape's other half — session age (3 h 07 min) — is not reproduced.** The context
  (48k vs 22.7k) is deeper and the VRAM band is matched; the age is not. Say so.
- **Two boots of the PIN arm cannot establish a fault rate.** They can show a shape reproduces; they
  cannot bound a rate. If both are clean the report says "shape not proven hot on the pin", which is
  weaker than a pass and must not be written as one.
- **`ForesightSwap::fill_loop` (`expert_source.cpp:7577`) stays ungated** (review R5). Prod reports
  `0 copies` every request; it is a named residual, not a tested path.
- **R8's non-blocking observation** (`close()` during an active fill) is untouched; the window does
  never close an engine mid-fill except through a stop, which is the documented lifecycle.
- The helper is unchanged across all arms, so nothing here speaks to helper-side faults (H3).

---

## 12. What the report must contain

1. The ten boots' identity tables (§6 2c) — actual lines, per boot, **including the `/proc/environ`
   arming proof**, not "verified".
2. Every leg's `gen_tps` + `read_tps` + the memory block, per arm, per boot, with the corpus sha and
   the shape label (prime / restore / warm-restore / control).
3. The **per-shape fault count** per arm with the three detection commands' output quoted.
4. **`guard_verdict.py`'s verdict per boot**, its containing line where it names one, the seam mix,
   and the two tool limits of §5 named.
5. The restore rows: `restored N tokens from disk (…)` verbatim, the park rows verbatim, the free-VRAM
   figures per card, and the stage-1 evidence (the split identity line + the per-restore write lines).
6. **The latency A/B** — ON vs OFF decode medians with within-arm spreads, the bar applied explicitly,
   and every number beside its memory cost.
7. Every confound in §10, populated.
8. The verdict, phrased as one of: *gates-hold-at-both-shapes* / *gate-N-fails-at-shape-X (with the
   owning path)* / *shape-not-reached* / *control-did-not-reproduce* — never a mixture.
9. Everything not measured, in its own list (§11).
10. The measured wall against §6a, so the next estimate is calibrated.

---

## 13. Risks this runbook flags

1. **The shape may not reproduce on the control.** The pin's record holds exactly **two** XDMA faults
   (cause note §1) and the cold-read rate is ~8 % per dec144k leg; two PIN boots may both be clean,
   leaving "0 faults on the ON arm" unfalsifiable. That is the single riskiest thing in the window's
   interpretation, and the report must say which of the four verdicts it actually earned.
2. **A seed can be evicted or refused.** `disk restore skipped` voids the leg; the disk budget was
   raised to 40,960 MiB for this reason and the `disk inventory:` line is checked per boot. A re-seed
   boot costs ~26 min.
3. **The gate-1 latency cost may be unresolvable under the guard** (lossless fill lines on the token
   path). The fallback is one unguarded pair; the bar (§8) is pre-registered so nobody moves it
   after the numbers exist.
4. **The dec144k control is cold only on boot 1 of each arm** — the design's honest cost of the
   restore shape. Control n=1 per arm; the report must not present the warm rows as controls.
5. **`ab9_driver` overwrites records per (arm, leg)** — one `--out` dir per boot.
6. **A generation bump inside a boot voids that boot** — record `jq .generation` at boot and at stop.
7. **The worktree binary is not the deployed one.** Nothing here promotes it; the window produces
   measurements and a report, and the operator decides.

---

## 14. Board state at the time this note was written (read-only, 2026-11-28)

- The worktree is at `97fc38c1aa` (review round 4 **APPROVE**), binary `69ac59a4eb…`, and the
  gates are in it (`strings` counts 1/3/4); the pin `20b86c87…` has none of gate 1 or 2.
- `ldd` of the worktree binary under the launcher's `LD_LIBRARY_PATH` is **identical** to the pin's
  (rocm-6.1.0 + xnack rocblas). Without it, the binary's RUNPATH points at rocm-6.4.4 — G5.
- The launcher's `STRATA_PROD_BIN` selects the **helper**; the engine is the config's `exe` — G1.
- `build-906/` has no `rpcw-*` layout and no `BUILD.json` — G2, G4.
- The prod tuple that must come back in Phase 3 is `prod-config-staged-fix-20261127.json`
  (`dc646ae2…`) with helper `9d16742d…`, verified by PROMOTION-PLAN's checklist.
- This prep changed nothing: it wrote this file only. No boot, no GPU, no `:8009`, no signal.
