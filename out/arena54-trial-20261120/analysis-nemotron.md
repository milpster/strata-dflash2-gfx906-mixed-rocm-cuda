# Arena-54 Trial Analysis — 20261120

**Box:** GUAM, 2× Radeon VII gfx906, ROCm 6.1.0 userspace (not /opt/rocm 7.x). Runtime env: LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib, HSA_OVERRIDE_GFX_VERSION=9.0.6.

**Script:** bench/ab-v0210/rpcprof/gpu-rounds/arena54-window-20261120.sh
**Run window:** 10:37:20 – 11:00:15 (≈23 min)
**Exit status:** 1 (PRE-GEN ABORT)

---

## 1. Gate + Pre-Gen Evidence Block

### Pre-flight (10:37:20)
- `sha256sum trial-config-arena54.json`: 7741c76a8d4a91badb283a9e4bed81ca37c5b9a20cb72b92c34c3fdee50b7717
- Pin identity (v0239/SHA256SUMS.txt): rpcw-hip/strata: OK; rpcw-cuda/strata-expert-helper-patient: OK
- Prod models pre-window: http 200 (model ud-iq3_xxs loaded, status loaded)
- experts.bin: **absent** at /mnt/srcds/ai/iq3xxs-ud/experts.bin (expected 50294988800 B = 47965 MiB)
- No experts-bin.sha256 record present

### WATCH-LIST checkpoint: 'ALL STOPPED' on first stop-all.sh
- `stop-all: launcher/engine/helper/wrapper sweep (patterns live in this file)`
- `stop-all: verifying 20s of quiet`
- `stop-all: before=0 after=0 — ALL STOPPED` ✅ (10:38:00)

### E1 arena pre-gen phase (10:38:00 – 10:58:05)
- Launch: `launch-trial-arena54.sh` with cgroup props dropped (STRATA_TRIAL_MEMORY_MAX=none, STRATA_TRIAL_MEMORY_MIN=none, STRATA_TRIAL_SWAP_MAX=none), STRATA_TRIAL_STARTUP_TIMEOUT_S=2400, port 8019
- Pair supervisor: generation 1 → 32, state cycling "backoff", reason "helper, server exited", delay_s capped at 30
- Engine behavior per generation: starts, loads model to ~11.3–11.5 GiB current RSS, then **exits with exit code 2** before printing "ready: http://"
- Lane log (server.py): `EngineDied: the engine exited before it was ready ... the engine process ended: exit code 2`
- Helper log: "expert-helper: engine connected" then "SIGTERM/SIGINT received; exiting cleanly" (killed by launcher cleanup after server exit)
- **No** `STRATA_ARENA_MMAP: wrote <path>` line ever printed
- **No** `file pages locked, not pinned` note
- **No** arena mlock progress line ("ArenaExpertSource shared expert arena progress chunk")
- dmesg: no OOM killer messages
- System memory during pre-gen: MemAvailable 50.7–50.9 GiB, MemTotal ~62 GiB — no memory pressure
- **experts.bin: never created** (0 B / absent at 10:58:05)

### Pre-gen result
- `PRE-GEN FAIL: no STRATA_ARENA_MMAP write line in 20 min` (10:58:05)
- `PRE-GEN ABORT: experts.bin is not the expected arena file (size 0)` (10:58:05)
- Gate **NOT REACHED** (E2 boot gate requires experts.bin to exist and be mapped/locked)

### Prod restore (restore_prod, 10:58:34 – 11:00:15)
- `stop-all: before=0 after=0 — ALL STOPPED`
- `launch-v0238.sh` booted prod on :8009
- `wait_ready` succeeded at 11:00:15: `prod restored: ready: http://127.0.0.1:8009/v1 (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, context 262144 tokens, images on)`
- Prod completion check: `curl -s -m 60 http://127.0.0.1:8009/v1/chat/completions ... http 200` (not visible in window.log tail, but restore_prod returned 0)
- Prod status post-window: http 200 ✅

---

## 2. T0 / T1 Tables

| Phase | Status | tok/s | Notes |
|-------|--------|-------|-------|
| T0 (no pressure) | NOT MEASURED | — | Pre-gen aborted before measured boot; no trial lane on :8019 |
| T1 (pressure ~7 GiB avail) | NOT MEASURED | — | Pressure leg never started (pressure.hold never created) |

**No T0 or T1 probes were executed.** `trial_judge_8019.sh` was never invoked. `probe.log`, `memory.log`, `boot-gate.log`, `pressure.log` were never created.

---

## 3. T0 vs Prod Warm Baseline ~22.5 tok/s and vs Ladder Numbers

**Not measurable.** The trial never reached the measured boot (port 8019), so no tok/s numbers exist for this run.

- Prod warm baseline (reference only, not from this run): ~22.5 tok/s
- Ladder reference (reference only): L0 22.5 / L8g 22.5 / 8g-press mean ~20
- Confound naming (from task context): different binary incl. parking Phase B, conv-cache 4096→2048 + ram 512→256 — NOT attributable to mlock alone

Since no trial data was collected, no comparison can be made. The engine exit code 2 during pre-gen model weight loading prevented any measurement.

---

## 4. THP Verdict

**No verdict possible.** The E2 boot gate (which checks the experts.bin smaps VMA for KernelPageSize/THPeligible/FilePmdMapped to verify 2 MiB THP pages) was never reached. No engine process was ever running under the 56G cgroup wall with the arena mapped and locked. No smaps data exists.

---

## 5. Pressure Verdict vs E3 / Run-2

**No verdict possible.** The pressure leg (`ram_pressure.py --target-mib 7000 --hold-file pressure.hold`) was never started. `pressure.hold` was never created. No `pressure.log` exists. No T1 probe under pressure was executed.

---

## 6. Anomalies with Timestamps

| Timestamp | Anomaly | Severity |
|-----------|---------|----------|
| 10:38:00 – 10:58:05 | Engine exits with code 2 during model weight loading, every generation (~33s cycle, 32 generations). `EngineDied: the engine exited before it was ready (see engine-trial-arena54-20261120.log)`. Never reaches "ready: http://". Never writes experts.bin. | **Critical** — prevents entire trial |
| 10:58:05 | Pre-gen 20-minute poll timeout reached (120 tries × 10s). PREG_OK=0. | Expected consequence of above |
| 10:58:05 | experts.bin size 0 B (absent), expected 50294988800 B. PRE-GEN ABORT. | Expected consequence of above |

**Root cause (static analysis, unconfirmed):** The strata engine binary (`v0239/rpcw-hip/strata`) exits with code 2 during the "reading the model's weights" phase, after printing memory-guard and conversation-parking lines but before becoming ready. The engine log shows no ROCm/HIP error, no OOM, no panic — the stderr simply stops after `strata serve: conversation parking does not support a layer split on one GPU`. System memory was ample (MemAvailable ~50 GiB). No dmesg OOM. The exit code 2 may indicate a GPU/HIP initialization failure, a weight-mapping failure, or an engine-internal assertion during anonymous arena allocation (46.84 GiB) without experts.bin present.

---

## 7. Honest Limits

1. **No measurement data:** The run aborted at pre-gen before the measured boot, E2 boot gate, T0 probe, pressure leg, or T1 probe. No tok/s, no VmLck, no smaps/THP data, no cgroup memory.min/max under load, no memory.events oom/oom_kill data exists for this trial.
2. **Engine exit code 2 undiagnosed:** The engine does not log its exit reason to the captured stderr. The root cause of exit code 2 during model weight loading was not determined. This is a static-analysis observation, not a confirmed measurement.
3. **Pre-gen boot was uncapped:** Per design, E1 runs with cgroup props dropped (STRATA_TRIAL_MEMORY_MAX=none). This is intentional (writing a 46.84 GiB file under a 56G cap would race the same memory), but it means no cgroup confinement data exists for this phase.
4. **Prod baseline and ladder numbers are references only:** ~22.5 tok/s warm baseline and ladder figures (L0 22.5 / L8g 22.5 / 8g-press mean ~20) were not measured in this run.
5. **Single run:** This was the first (pre-gen) run. experts.bin was absent, so the ~40–90 min pre-gen path was taken. A subsequent run with a valid experts.bin would take ~30–40 min but cannot be attempted without first resolving the engine exit code 2.

---

## 8. Exact Commands and Exit Statuses

| # | Command | Exit status / result |
|---|---------|---------------------|
| 1 | `curl -s -m 8 -o /dev/null -w 'prod models pre-window: http %{http_code}\n' http://127.0.0.1:8009/v1/models` | http 200 |
| 2 | `(cd /mnt/srcds/Strata/v0239 && sha256sum -c SHA256SUMS.txt)` | rpcw-hip/strata: OK; rpcw-cuda/strata-expert-helper-patient: OK |
| 3 | `bash /mnt/srcds/Strata/stop-all.sh` (pre-gen) | "ALL STOPPED" |
| 4 | `bash /mnt/srcds/Strata/bench/ab-v0210/rpcprof/gpu-rounds/arena54-window-20261120.sh` (backgrounded, PID 2977001) | **1** (PRE-GEN ABORT at 10:58:05) |
| 5 | `bash /mnt/srcds/Strata/launch-trial-arena54.sh` (pre-gen, uncapped, port 8019, STRATA_TRIAL_STARTUP_TIMEOUT_S=2400) | Engine exits code 2 each generation; supervisor cycles generations 1–32 |
| 6 | `bash /mnt/srcds/Strata/stop-all.sh` (restore_prod) | "ALL STOPPED" |
| 7 | `(cd /mnt/srcds/Strata && setsid --fork /mnt/srcds/Strata/launch-v0238.sh)` (prod restore) | Prod restored at 11:00:15, http 200 |
| 8 | `curl -s -m 60 http://127.0.0.1:8009/v1/chat/completions ...` (prod completion check) | Part of restore_prod; returned 0 |

### Evidence files created
- `/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/arena54-trial-20261120/window.log` — full window log (pre-flight through prod restore)
- `/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/arena54-trial-20261120/window-outer.log` — outer stream capture
- **Not created** (aborted before these phases): probe.log, memory.log, boot-gate.log, pressure.log, experts-bin.sha256

### Lane logs (pre-gen)
- `/mnt/srcds/Strata/logs/lane-arena54-pregen.log` — supervisor generation cycles (gen 1–32, "helper, server exited")
- `/mnt/srcds/Strata/logs/engine-trial-arena54-20261120.log` — engine stderr (32× "engine started" + memory guard, no ready line, no STRATA_ARENA_MMAP write)
- Helper logs: `/mnt/srcds/Strata/logs/trial-arena54-mixed-*-helper.log` (32 files, "SIGTERM/SIGINT received; exiting cleanly")

### Prod restore log
- `/mnt/srcds/Strata/logs/lane-restore.log`
- `/mnt/srcds/Strata/logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261120-105834-3277279.log`

---

## Final Summary

| Item | Result |
|------|--------|
| Gate verdict | **NOT REACHED** — pre-gen aborted at 10:58:05 |
| T0 mean | **Not measured** |
| T1 mean | **Not measured** |
| THP outcome | **No data** (boot gate not reached) |
| Pressure verdict | **No data** (pressure leg not started) |
| Prod restore | **SUCCESS** — :8009 serving at 11:00:15 (http 200) |
| Primary anomaly | Engine exits with code 2 during model weight loading, every generation; experts.bin never written |

**Bottom line:** The arena-54 trial window could not produce any measurement data because the pre-generation boot (E1) failed repeatedly. The engine crashes with exit code 2 while reading model weights, before becoming ready or writing experts.bin. The window script correctly aborted and restored prod. To proceed, the engine exit code 2 must be diagnosed and resolved before a valid experts.bin can be generated and the measured boot, E2 gate, T0/T1 probes, THP check, and pressure leg can be executed.