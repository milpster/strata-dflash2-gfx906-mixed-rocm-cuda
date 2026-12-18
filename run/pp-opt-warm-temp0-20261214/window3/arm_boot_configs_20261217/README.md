# Window 3 arm boot configs — offline

**BOOTABLE** means the recorded PAIR route can express and enforce this boot profile on an engine that has already served through that route. It does not mean the new arm was exercised, selector engagement was witnessed, or a production window is approved. **NOT BOOTABLE** candidates must not be dispatched. These profiles derive from the recorded five-leg baseline, not the production template.

| Arm | Config | Engine SHA-256 prefix · bytes | Only arm-specific change | Status / launcher assumed |
|---|---|---|---|---|
| `01_attention_all_off_control` | `01_attention_all_off_control.config.json` | `d995df88` · 50,649,640 | Common all-off environment; no override | **BOOTABLE** on `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh`; historical PAIR binding. |
| `02_selector_mode_zero_control` | `02_selector_mode_zero_control.config.json` | `d995df88` · 50,649,640 | `STRATA_SELECT_SIMT=0` vs 01 | **BOOTABLE** on `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh`; mode-0 engagement not observed. |
| `03_down_projection_default_control` | `03_down_projection_default_control.config.json` (staged only) | `ac44ee86` · 50,653,920 | Build changes vs 01; `STRATA_PREFILL_ATOMICS=not_allowed`; table absent | **NOT BOOTABLE**; `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` is a candidate assumption, not a recorded invocation for this engine. |
| `04_simt_mode_1` | `04_simt_mode_1.config.json` | `d995df88` · 50,649,640 | `STRATA_SELECT_SIMT=1` vs 01 | **BOOTABLE** on `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh`; mode-1 engagement not observed. |
| `05_simt_mode_2` | `05_simt_mode_2.config.json` | `d995df88` · 50,649,640 | `STRATA_SELECT_SIMT=2` vs 01 | **BOOTABLE** on `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh`; mode-2 engagement not observed. |
| `06_down_projection_table_on` | `06_down_projection_table_on.config.json` (staged only) | `ac44ee86` · 50,653,920 | `STRATA_ROCBLAS_TUNING=/mnt/srcds/Strata/tuning/gfx906-down-dense-v1.txt` vs 03 | **NOT BOOTABLE**; `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` is a candidate assumption, not a recorded invocation for this engine. |
| `07_wave64` | None | `89afe169` · 50,647,928 | No switch; compiled into the binary | **NOT BOOTABLE**; no serving launcher binding for the exact compile-only pin. |

The exact saved `args` and expected effective `args` vectors for every config are in its `.record.json`. They are identical across all six configs. The effective vector appends the recorded `--layer-split 30` and helper socket/timeout tokens. The exact child command is `[exe, "--serve", *effective_args]` (baseline server:1440–1462). There are no new engine flags.

## What enforced the historical regime

Here, **B** is `../speed_five_warm_legs_d995df88_e4863709_fresh_20261217`, **C** is `B/fastest_looped_speed/window-config.json`, and **R** is `../fastest_atom_pin_evidence_draft_20261217/run_warm_temp0_ladder.boundary_candidate.py`.

| Setting | Where it was established | Exact evidence |
|---|---|---|
| Conversation cache off | Engine argv | R:1350–1356 drops the other tiers and writes `args += ["--conversation-cache-mib", "0"]`; C:43–44 and `B/fastest_looped_speed/records/boot_log_markers.txt:1` show the result. |
| Prompt cache off | Engine argv | R:1359 writes `args += ["--prompt-cache", "0"]`; C:66–67 and the same boot marker show the result. The retained `--prompt-cache-spread` does not replace the explicit zero. |
| Model loop passes = 2 | Engine argv and boot read-back | C:62–65, `"--loop-adapter"` then its pinned path, `"--loop-passes"`, `"2"`; `boot_identity.json:28–34` reports `loop depth fixed T=2 (adapter declares 1)`. |
| Sampling temperature = 1.0 | Client request | R:82–84 sets `REGIME_SPEED_REQUEST_TEMPERATURE = 1.0`; R:868–872 writes `"temperature": temperature`; C:139–146 also stores the server default. Temperature is distinct from loop depth. |
| Five graded warm legs | Client driver | R:87–94 specifies that warmup is graded, then lists `warmup` and `warm_repeat_1` through `warm_repeat_4`. |
| Zero benchmark retries | Observed client outcome; enforce in the new driver | `B/ladder_verdict.json:659–665`: `"retries_used": 0` and `"transient": 1`. R:757–775 can retry. Do not execute its full ladder as a zero-retry dispatcher. The new sidecar `client_contract` requires the window driver to send one attempt with no retries. |
| Helper on | Engine env and launcher | C:104 `"STRATA_PREFILL_HELPER": "1"`; launcher:120–127 starts the helper; `boot_identity.json:33–39` records positive mirrored rows. |

Before dispatch, verify the exact frozen 154,734-token prompt against its baseline identity; token count alone is not enough. Keep the existing prompt and generation throughput metrics and report memory beside every speed number. This package publishes no speed results. The saved runner checks the started-line flags (R:1988–2005); both engine worktrees parse the cache and loop flags at `src/program/generate.cpp:4225–4242,4347–4348`.

## Launch binding and boundaries

- The executable launcher is `/mnt/srcds/Strata/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh`. R:49 and R:2009–2022 record `setsid nohup {LAUNCHER} > {adir / 'logs/boot-window.log'} 2>&1 & echo $!` through `bash -c`, `cwd=str(ROOT)`, `start_new_session=True`, and the `STRATA_PROD_BIN`, `STRATA_PROD_CONFIG`, `STRATA_PROD_WORK`, `STRATA_LOG_TOKENS`, and `STRATA_DISK_BEST_TRACE` overrides. The sidecar gives the exact launcher argv and working directory, engine working directory, and parent set/unset map for each new file. The runner must own launcher output capture. Use the pinned baseline server selected by `STRATA_PROD_WORK`, not the launcher's default server. Launcher:20–21,42,47–50,74–80,120–127,144–151 selects the workdir, pin directory, JSON, helper, CPU pins, and port 8009. Baseline server:11049–11051 selects the JSON `exe`; :4156–4162 starts from JSON `args`; :1460–1462 spawns the engine. Each sidecar pins launcher, server and helper bytes.
- The launcher run is recorded at `B/fastest_looped_speed/logs/boot-window.log:1`; the exact engine argv is in `records/boot_log_markers.txt:1`; `records/boot_identity.json:4–5,24–26` binds engine, helper and server. The recorded teardown used `stop-all.sh` (R:3026–3031); `B/records/checked_restore_evidence.json` records drain true and stop exit 0. Before any trial boot, end production supervisor state through the approved production teardown path, run `stop-prod.sh` as a separate standalone operation, and verify 20 seconds of quiet. Historical `stop-all.sh` evidence does not satisfy this gate. This package invokes neither stop command.
- The historical PAIR launcher hardcodes production helper sockets. Do not dispatch these profiles as trials until a reviewed binding uses the required `run/trial-spill40.sock` trial socket path and keeps the engine on port 8009. The historical boot is evidence, not permission to reuse production sockets. The PAIR supervisor also has its own recovery lifecycle. The launcher environment sets `STRATA_START_RETRIES=0` for the server startup retry counter (baseline server:819–821), not for supervisor recovery or client work. The window runner must close the run on restart/identity change and never use a new boot to retry a benchmark leg. Treat sidecar launch overrides and client requirements as mandatory, not suggested defaults.
- Arms 03 and 06 transfer the cache/loop flags and working directory, use the same helper bytes staged beside the replacement engine, and pin both arm environments. The exact missing evidence is a serving start of `ac44ee86` with this helper and server, matching actual argv/env, two-pass loop and helper read-back, and the applicable atomics evidence at its source-defined phase. For 06, table engagement requires the separate tuned-launch evidence from `../direct_sequence_window_plan_20261217/SEQUENCE_SPEC_v2.txt:70–77`. Both configs are staged for review only; the verifier refuses them as unreleased. Standalone Wave64 diagnostics are not a serving route (`../wave64_device_gate_plan_revision2_20261217/WAVE64_DEVICE_GATE_RUNBOOK.txt:12`).

## Line-by-line config changes

| Baseline line(s) | 01 | 02, 04, 05 vs 01 | 03 vs 01 / 06 vs 03 |
|---|---|---|---|
| C:2–68 `args` | Unchanged byte for byte | Unchanged | Unchanged |
| After C:114 `env` | No value added | Append only `STRATA_SELECT_SIMT` = `0`, `1`, or `2`, respectively | 03 appends `STRATA_PREFILL_ATOMICS=not_allowed`; 06 appends only `STRATA_ROCBLAS_TUNING` to 03. |
| C:117 `exe` | Unchanged | Unchanged | 03 replaces the executable path; 06 matches 03. |
| C:133 `log` | New arm-specific path in the same project; no write into archived evidence | Arm-specific filename only | Arm-specific filename only |
| C:168–174 `env_unset` | Preserve baseline exclusions, append common attention, selector override and rocBLAS verbose exclusions | Unchanged; selector mode itself is scrubbed at the launcher environment and set in JSON | 03 removes only the atomics key from this list so the explicit atomics value survives; 06 matches 03. |
| C:176–183 `engine` | Unchanged | Unchanged | 03 updates provenance metadata to the staged engine; 06 matches 03. |

The pinned server copies the launcher environment, overlays JSON `env`, then drops each `env_unset` key (baseline server:4774–4788). All six launch maps remove inherited `STRATA_SELECT_SIMT`, `STRATA_ROCBLAS_TUNING` and `STRATA_PREFILL_ATOMICS` before launch; the JSON sets only the required values. This is how mode absence and mode zero stay distinct without changing any sibling field other than the arm environment and operational filenames.

- `d995df88`: `/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin/rpcw-hip/strata`, SHA-256 `d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2`. Source worktree: `/mnt/srcds/Strata-wt-stack-s123-r2`, `c0a5b11fdae64a69302e580a8f914fddc91168d7`. Attention defaults/off are in `src/kernels/cuda/qsa_decode_attn.cu:841–848,918–935,969–975,995–1006`. HIP selector reads `STRATA_SELECT_SIMT` using `getenv` at `src/kernels/cuda/qsa_select.cu:2211–2258` (gfx906 falls back to mode 0 when absent). No argv alias was used.
- `ac44ee86`: `../candidate-pin-part3d-23c03e0ea4/rpcw-hip/strata`, SHA-256 `ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891`. Source worktree: `/mnt/srcds/Strata-wt-stack-part3d-atomics`, `23c03e0ea4438dafd55afd086793106bd45b5136`. `src/prefill/gemm.cu:470–484,720` parses `STRATA_ROCBLAS_TUNING` and `STRATA_PREFILL_ATOMICS`; missing table selects default. Table SHA-256 `1d3a9254ed6a14b818650331a9ee7b643e030340fda2fd5d11cccd2292a52346`. Both helper binaries hash to `bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b`.
- `89afe169`: `/mnt/srcds/Strata/v0240_iq_odd_tail_parity_20261217/revision_even_pairs_gfx906/engine_compile/build/strata`, SHA-256 `89afe1696114b4f990426d54e57b45b6ad4276879f9e31c0249bf16a2afa42b4`. Not a serving-qualified pin.

## Offline verifier

`python3 -B verify_boot_identity.py PID CONFIG SIDECAR` reads the engine child's `/proc` files, not the HTTP server's. It refuses on exact cmdline, executable bytes/path/size, JSON digest, or required environment mismatches. `null` in the environment contract means actual absence. It checks stable process start ticks and does not fetch URLs or start anything. Supply the trusted sidecar, not one inferred from the process; protect it with the package digest or an equivalent release pin. This is identity evidence, not proof of feature engagement. Launcher, helper, GPU and client workload still need window-runner checks.

`python3 -B -m unittest -v test_verify_boot_identity` passed 20 tests (exit 0) using synthetic procfs and staged files. The three check-removal probes deleted the argv, engine digest, and JSON digest checks independently in memory; each corresponding refusal test failed as expected. No production contact, engine start, GPU use, port binding, signals, commit, or push.
