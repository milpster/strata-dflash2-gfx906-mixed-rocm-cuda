# Held-arm diagnostic collector package (window3, 2026-12-20)

Offline, reviewable collector for the arm 06 strict verbose/dispatch witness and the arm 07 OFF/ON device-gate plus served a0fe evidence. Nothing in this package runs a GPU boot, contacts production or promotes anything by itself. Every live stage refuses unless the frozen pins match, port 8009 has no listener, no serving/helper process or residual state/socket is present, and no STOP request exists.

## Files

| File | Purpose |
| --- | --- |
| `collector_pins.py` | Frozen package/file/manifest/device/runtime pin verification and harness loader (fail closed on drift). |
| `collector_common.py` | Owner-controlled output helpers, STOP control, bounded process-group runner, prod-idle/listener/state checks, trial-lane launch/stop, local HTTP, device/env capture. |
| `collector_arm06.py` | 65-token rendered prompt (`max_tokens: 1`) verbose probe config, stock-log parser, pinned-review observer witness/parity builder with live-log binding, fail-closed `coverage_unobservable` verdict, wall-time/memory sampling, per-arm `case-verdicts.tsv`, live probe stage. |
| `collector_arm07.py` | Raw OFF/ON capture runner (pinned stdbuf + pinned `/usr/bin/timeout`, independent child exit/signal/timeout provenance), independent EOF drain/pipeline self-check, marker-bounded `rocclr_native_serial_case_markers_v1` packet/case attribution (fail-closed inconclusive otherwise), exact-mode proof from pinned ELF, checked-probe fixture completion from the probe result inside the matching marker interval, comparator parity gated by capture status, a0fe trial-lane serving probe with live `/proc` identity, wall-time/memory sampling, per-arm `case-verdicts.tsv`, gate bundle writer validated by `hq_evidence.validate_arm07_bundle`. |
| `collector_main.py` | CLI: `plan`, `arm06-offline-report`, `arm06-diagnostic`, `arm07-offline-preflight`, `arm07-gate`, `restore-verify`. |
| `test_collector_offline.py` | Mocked offline tests (no GPU, no boot, no port bind, no prod contact). |
| `SHA256SUMS` | Digests of the six Python files and this README. |

## Safety gates (all stages)

- Pin drift (frozen manifests, binaries, configs, fixtures, engine/helper/server/table, runtime libraries, stdbuf, pinned `/usr/bin/timeout` path/SHA-256/version, stop/restore controls) raises `REFUSE_PACKAGE_DRIFT` / `REFUSE_BINDING_DRIFT` / `REFUSE_PRESTART` before any side effect (`collector_pins.py:132`, `collector_pins.py:168`, `collector_pins.py:187`, `collector_pins.py:259`, `collector_pins.py:320`, `collector_pins.py:365`). `verify_live_prerequisites()` calls `verify_frozen_packages()` before any arm pin or live action (`collector_pins.py:365`).
- Live stages refuse when production is listening on 8009, any prod/trial supervisor state is live, a residual socket exists, or a serving/helper/launcher process is present (`collector_common.py:358`). They never stop production themselves.
- Outputs are written only under the supplied `--out` owner-controlled directory, never inside frozen packages. Existing files are not overwritten (`collector_common.py:56`, `collector_common.py:97`).
- STOP: send SIGINT/SIGTERM or create the `--stop-file` path (default `<OUT>/STOP`). `StopControl` is checked at launch boundaries and inside bounded waits/captures; a bounded capture terminates its process group with TERM/KILL grace (`collector_common.py:162`, `collector_common.py:218`).
- Exit codes: 0 pass/ok, 2 refused/drift, 3 stopped by STOP, 4 fail (including `coverage_unobservable` and gate fail). Status JSON is written to `<OUT>/records/collector_run_status.json`.

## Offline checks (no live action)

Run from this package directory:

```sh
cd /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/held_arm_diagnostic_collector_20261220
PYTHONDONTWRITEBYTECODE=1 python3 -B test_collector_offline.py
PYTHONDONTWRITEBYTECODE=1 python3 -B collector_main.py plan --out <PLAN_OUT>
PYTHONDONTWRITEBYTECODE=1 python3 -B collector_main.py arm06-offline-report --out <ARM06_OFFLINE_OUT>
PYTHONDONTWRITEBYTECODE=1 python3 -B collector_main.py arm07-offline-preflight --out <ARM07_PREFLIGHT_OUT>
```

Expected: all 31 tests pass; `plan` and `arm07-offline-preflight` exit 0; `arm06-offline-report` exits 4 and records `coverage_unobservable` without writing witness/parity. No `__pycache__` or `.pyc` is created by any command.

## Diagnostic-stage runbook (operator-approved exclusive GPU window only)

This is the exact stage sequence for the held-arm diagnostic collector. It is not authorization to stop production or to run the GPU diagnostics; the designated window owner must hold the operator-approved stop window and restore approval. The device gate requires exclusive GPU use and must never run beside a serving engine (`WAVE64_DEVICE_GATE_RUNBOOK.txt:3`). Use only the fixed on-disk control scripts below; never use inline `pkill -f`/`pgrep -f`, and never unlink sockets by hand.

### 1. Stop production through the fixed script

```sh
bash /mnt/srcds/Strata/stop-prod.sh
```

Require exit 0 and the final line `stop-prod: done — 0 strata prod processes remain` (`stop-prod.sh:1-31`). Verify there is no listener on 8009 and no residual prod/trial state or socket; the collector repeats these checks and refuses otherwise.

### 2. Arm 06 strict verbose stage

```sh
cd /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/held_arm_diagnostic_collector_20261220
PYTHONDONTWRITEBYTECODE=1 python3 -B collector_main.py arm06-diagnostic --out <ARM06_OUT>
```

- Boots the pinned arm 06 config (`ac44ee86` engine + `bd0e9971` helper from `candidate-pin-part3d-23c03e0ea4`), literal `STRATA_ROCBLAS_VERBOSE=1` in the derived probe config and effective engine child env, a 65-token rendered prompt with `max_tokens: 1`, request-1 binding, fresh teardown (`collector_arm06.py:76`, `collector_arm06.py:460`).
- Live identity comes from `/proc/<pid>/exe` and `/proc/<pid>/cmdline`, hashing the actual executable/helper; engine child env and device provenance are captured while the engine is live immediately after identity/env verification and before teardown, used in the request record, and the sampler device is assigned before `stop()`, never constants (`collector_common.py:743`, `collector_common.py:766`, `collector_arm06.py:152-166`, `collector_arm06.py:543-544`).
- Fail-closed strict result: stock verbose stderr on `ac44ee86` records cache insertions only and cannot establish complete per-dispatch/cached-hit coverage; without a separately reviewed complete observer the verdict is **failed** with `coverage_unobservable` (`VERBOSE_ENGAGEMENT_ADDENDUM.txt:19`; `collector_arm06.py:351`). Witness/parity are not fabricated; a fail-closed `case-verdicts.tsv` and `window_measurements.json` are written and validated before exit.
- An observer artifact is accepted only after its pinned SHA-256 and pinned approval JSON pass `verify_arm06_observer_approval()`, its rows' log references are bound to the live engine log (path/SHA/offset/device/inode) and its provenance matches the live device/handle capture `collector_arm06.py:189`, `collector_pins.py:201`. Unreviewed or mismatched observers refuse/fail closed.
- Even with an observer, standalone arm 06 cannot manufacture the arm 03 matched-control observation required by the qualification harness (`hq_evidence.py:849`, `hq_evidence.py:1104`); a strict pass is only possible inside the approved qualification window context.
- Add `--stop-file <PATH>` to use a different STOP path. To supply an already-reviewed complete observer artifact for validation, pass `--reviewed-observer <PATH>`; the collector reconciles it against the stock log and frozen table replay before writing witness/parity. No approved observer artifact exists on disk, so the default live path fails closed.

### 3. Arm 07 OFF/ON device gate plus a0fe serving evidence

Choose a fresh run id matching `^[a-zA-Z0-9_-]+$` (the results path `/mnt/srcds/Strata/v0240_iq_odd_tail_parity_20261217/results/<RUN_ID>` must not exist):

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B collector_main.py arm07-gate \
  --out <ARM07_EVIDENCE_BUNDLE_DIR> --run-id <FRESH_RUN_ID>
```

Sequence (`collector_arm07.py:1487`, `collector_arm07.py:1158`, `collector_arm07.py:827`):

1. Refuses on any pin drift or non-idle production/trial state; verifies the pinned physical gfx906 device. Before capture it proves exact mode and emitted-symbol coverage from the pinned OFF/ON `iq_parity` and `hip_q2_zero` ELFs (`collector_arm07.py`): `g_multi_exact` default byte `0x01`, getter references/calls with the setter never called, and every required emitted mangled kernel symbol plus its `.kd` descriptor present (OFF 78, ON 81 for `iq_parity`; OFF `dequant_flat_kernel<__half>`, ON `dequant_flat_pairs_kernel<__half>` for `hip_q2_zero`). Both proof records are required and must be `proved` in each dispatch and in the verdict/bundle validation; missing, unproven or tampered proof fails closed.
2. For the OFF control arm then the ON candidate arm, runs `hip_q2_zero` (60 s bound, 5 s kill grace) and `iq_parity "$R/fixtures/iq_fixture"` (300 s bound, 5 s kill grace) as fresh processes through pinned `/usr/bin/stdbuf -oL -eL` and the pre-verified pinned `/usr/bin/timeout --preserve-status --kill-after=5s` (uutils coreutils 0.10.0, `f84e76ea…`), with `LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib`, `HSA_OVERRIDE_GFX_VERSION=9.0.6`, `AMD_LOG_LEVEL=4`, `AMD_LOG_MASK=65672`, and `AMD_LOG_LEVEL_FILE` unset (`collector_arm07.py:65`, `collector_arm07.py:702`, `collector_arm07.py:827`).
3. Opens a fresh raw capture per invocation (`control|candidate / iq_parity.raw.log`, `hip_q2_zero.raw.log`), independently drains the capture file to actual EOF, runs a pipeline ordering self-check, hashes raw bytes, records collector status/integrity separately from probe outcome, and derives child exit/signal/timed-out distinctly from the timeout wrapper rc (`collector_arm07.py:710`, `collector_arm07.py:778`, `collector_arm07.py:793`). Copies raw bytes into comparator `.log` plus an independent `iq_parity exit <n>` / `hip_q2_zero exit <n>` line (runbook §4 `WAVE64_DEVICE_GATE_RUNBOOK.txt:115`). Incomplete EOF/order -> INCONCLUSIVE; non-clean captures fail closed and preserve artifacts.
4. Parses flushed `case begin <ID>` / `case end <ID>` markers from the patched diagnostic probes (10 fixtures in fixture order, 16 synthetics in `E.CASE_IDS` order, one `hip_q2_zero` pair), `ShaderName :` lines and `Dispatch Header` type=2 packets. Exactly one begin/end pair per expected case in exact order is required; missing/duplicate/reordered/nested/unknown/malformed markers or a result line outside its matching marker interval are INCONCLUSIVE, and old probes without markers fail closed. Each case is attributed by `rocclr_native_serial_case_markers_v1` (contract below): within the matching marker interval, ShaderName and type=2 packet lines pair one-to-one in FIFO order on the same PID/TID, and the exact observed symbol must decode to the frozen expected route for the case/arm. Missing/extra/ambiguous pairing or an unaccepted symbol fails closed as INCONCLUSIVE. Packets crossing a marker boundary are INCONCLUSIVE; packets outside every case interval are excluded only when their exact symbol positively identifies a non-dequant kernel, while dequant/unexplained/unpaired outside packets are INCONCLUSIVE. Raw correlation evidence (marker/shader/packet byte ranges, PID/TID, HWq, kernel object, kernarg address, completion signal, observed symbol, decoded route, method and basis) is preserved in the raw packet reference and case report. Fixture launch/sync/readback status comes only from the probe's checked HIP API/launch/sync/readback result line inside its matching marker interval; external fixture-completion evidence is ignored and cannot substitute (`collector_arm07.py` marker parser and `evaluate_iq_capture` / `evaluate_q2zero_capture`; `WAVE64_DEVICE_GATE_RUNBOOK.txt:20,39,43-45,145`).
5. Runs pinned `40_compare_results.sh <RUN_ID> even-pairs` and writes `parity.json`; comparator success cannot override any FAIL/INCONCLUSIVE capture status (`collector_arm07.py:1180`). Boots the pinned arm 07 a0fe qualification config through the frozen trial lane on 8009, verifies health, live engine/helper/server identity via `/proc/<pid>/exe`+`/proc/<pid>/cmdline` and hashes the live server script, checks env, sends one 65-token rendered prompt with `max_tokens: 1` to `http://127.0.0.1:8009/v1/chat/completions` with model `swift-1.5-ud-iq3xxs-managed`, records HTTP status/response digest/usage, drains and stops the trial lane (`collector_arm07.py:1298`).
6. Writes and validates the exact gate bundle expected by `hq_qualify.py`: `verdict.json`, `off_dispatch.json`, `on_dispatch.json`, `parity.json`, `serving_evidence.json`, plus `<arm>/{iq_parity,hip_q2_zero}.raw.log`, `<arm>/*_collector_integrity.json`, `<arm>/case-verdicts.tsv`, and window measurements/records; validates through `hq_evidence.validate_arm07_bundle` before returning pass (`collector_arm07.py:1421`, `collector_arm07.py:1487`). A failing bundle is preserved for review and the command exits 4.

### 4. Restore production and verify with one real Swift completion (success or failure)

Launch only through the fixed fastest-on-record launcher and pinned config (foreground supervisor; detach with `setsid nohup` if needed, `launch-prod-fastest-on-record-6e2b48f4-9d16742d.sh:25,53,60,87-94`):

```sh
setsid nohup /mnt/srcds/Strata/launch-prod-fastest-on-record-6e2b48f4-9d16742d.sh \
  > /mnt/srcds/Strata/logs/restore-launcher-20261220.log 2>&1 < /dev/null &
```

The pinned restore config is `/mnt/srcds/Strata/prod-config-fastest-on-record-6e2b48f4-9d16742d.json` (`STRATA_RAM_BUDGET_MIB=36864`, port 8009, host 127.0.0.1, engine `6e2b48f4`, helper `9d16742d`, server `2d6f2f6b`). Wait for the supervisor state and `ss -H -ltnp 'sport = :8009'` to show the server, then send exactly one real Swift completion and record the HTTP status and response:

```sh
curl -sS -o <RESTORE_RECEIPT_DIR>/restore-completion.json \
  -w '%{http_code}\n' -X POST http://127.0.0.1:8009/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"swift-1.5-ud-iq3xxs-managed","messages":[{"role":"user","content":"Reply with one short sentence confirming service is ready."}],"max_tokens":64,"temperature":0.0,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}'
```

Require HTTP 200 and a non-empty `choices[0].message.content` (same recovery check as `window_runner.py:1617-1631`). Do not close the window without this verified restore. Do not promote anything.

The package can perform the same one-completion check and record restore timing (and update `records/window_measurements.json` when present):

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B collector_main.py restore-verify \
  --out <ARM07_EVIDENCE_BUNDLE_DIR> \
  --stop-started-unix <EPOCH_WHEN_STOP_BEGAN> \
  --window-started-unix <EPOCH_WHEN_WINDOW_BEGAN>
```

`restore-verify` sends one `swift-1.5-ud-iq3xxs-managed` completion (max_tokens 64, temperature 0.0), writes `records/restore-serving-verification.json`, and records `records/restore_timing.json` with `stop_to_verified_restore_seconds` and `whole_window_seconds`; it refuses (exit 2) if the completion does not verify (`collector_common.py:607`, `collector_common.py:647`). Launching/stopping production remains the approved window owner's action through the fixed scripts; the collector does not stop or start production.

### 5. Offline qualification plan command (no stops, no launches)

This is the exact frozen-harness plan command (from `held_arm_qualification_harness_20261220/README.md:94-108`, run from the harness directory). Substitute the operator's approval/evidence paths; arm 06/07 pinned config paths and engine SHAs are listed below.

```sh
cd /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/held_arm_qualification_harness_20261220
PYTHONDONTWRITEBYTECODE=1 python3 -B hq_qualify.py --plan \
  --host GUAM \
  --expected-live-config /mnt/srcds/Strata/run/prod-config-fastest-on-record-6e2b48f4-9d16742d.json \
  --out /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/held_arm_qualification_20261220 \
  --graded-out /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/graded_ten_arm_window_20261220 \
  --window-id 20261220a1b2c3d4e5f60718293a4b5c \
  --restore-disposition <QUAL_APPROVAL_DIR>/qualification-restore-approval.json \
  --arm-authorization <AUTH_OUT_DIR>/arm-authorization.json \
  --arm /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/combined_window_seven_arm_bindings_20261217/03_down_projection_default_control.qualification.config.json ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891 \
  --arm /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/combined_window_seven_arm_bindings_20261217/06_down_projection_table_on.qualification.config.json ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891 \
  --arm /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/combined_window_seven_arm_bindings_20261217/07_wave64.qualification.config.json a0fe216e61caf4acab90310a88267c16f662ffd8711dda132f238eaee8c15e35 \
  --arm /path/08_query_swizzle.qualification.config.json <D995_SHA> \
  --arm /path/09_query_swizzle_reduce12.qualification.config.json <D995_SHA> \
  --arm /path/10_lane_cell_on.qualification.config.json <D995_SHA> \
  --arm06-witness <WITNESS_JSONL> --arm06-parity <PARITY_JSON> \
  --arm07-evidence <GATE_BUNDLE_DIR>
```

Preflight refuses before any stop if arm 06 witness/parity or arm 07 bundle are missing or drift (`hq_qualify.py:436,459`; `hq_evidence.py:220,349,1351`).

### Arm 07 correlation contract (`rocclr_native_serial_case_markers_v1`)

1. Each expected case is bounded by flushed `case begin <ID>` and `case end <ID>` lines on the same merged stdout+stderr capture. Expected IDs and order are fixed: the 10 fixture names in fixture order, then the 16 synthetic IDs in `E.CASE_IDS` order for `iq_parity`, and exactly one `hip_q2_zero` pair for `hip_q2_zero`. Marker IDs are verbatim with no extra tokens. The probe emits one checked serial submission sequence inside the interval.
2. Within the matching marker interval, each type=2 dispatch packet pairs one-to-one in FIFO order with the immediately preceding unconsumed `ShaderName` line on the same PID/TID. More than one pending ShaderName, an unconsumed ShaderName, a packet without a preceding ShaderName, or a malformed packet fails closed.
3. The exact observed symbol and its decoded route are recorded, and the decoded route must equal the frozen expected route for that case and arm. The route mapping is accepted only from the written ROCm 6.1.0 logger emission-order and symbol-to-object basis in `WAVE64_DEVICE_GATE_RUNBOOK.txt:20,39`. Substring heuristics, proximity alone, PID/TID alone or launch dimensions alone are never accepted as attribution.
4. If pairing, ordering or route decoding is not satisfied, the packet is marked `attributable=False`, `link='unproven'`, the capture is INCONCLUSIVE, no packet is assigned to a route and no fallback to intended launch dimensions is made.
5. Raw packet references and case reports preserve the marker range, ShaderName line range, packet line range, PID/TID, HWq, kernel object, kernarg address, completion signal, raw grid/workgroup, normalized grid only by exact positive workgroup division, exact observed symbol, decoded route, correlation method string and basis. Existing raw schema fields required by the frozen validator are unchanged.

### Emitted-symbol and submit-context proof (offline static analysis; no live trace executed)

1. **Emitted form.** The pinned `libamdhip64.so.6.1.60100` (`b1b098b5...`, 28039680 bytes) emits `ShaderName : %s` at format address `0x3ae26f`; its sole xref is `0x357ace` inside `0x357630..0x3589c1` with the logger call at `0x357af3` (level 3, file `rocvirtual.cpp`, line `0xbc8` = 3016; source `rocclr/device/rocm/rocvirtual.cpp:3016`). The `%s` argument is the mangled kernel symbol from the COMGR mangled-name map (`0x178 populate_mangled_names` called at `0x32fee1/0x32ffa6`, `0x180 get_mangled_name` at `0x2a8200`); the COMGR demangle slot `0x170` is never called in the pinned library, and the diagnostic binaries contain only mangled `_ZN6strata7kernels...` kernel symbols. The raw observed symbol is preserved in `observed_symbol` and as `shader_name`; `decoded_route` is acceptance-only.
2. **Explicit coverage.** `SYMBOL_TO_ROUTE` (81 entries, mirrored by `hq_evidence.ARM07_EMITTED_SYMBOL_TO_ROUTE` and asserted equal in offline tests) maps only exact emitted mangled symbols: 6 dequant kernels (3 pairs kernels ON-only), 1 `quantize_q8_1_kernel`, 42 `mmvq_multi_kernel` (types 16/17/18/21/22/29; ncols 1..6 `false,true` and ncols 8 `false,false`), and 32 `native_mmvq_wave_kernel` (traits IQ4NL/IQ4XS/Q20/Q3K; ncols 1..8). Demangled names, host wrappers and unmapped forms are rejected. `emitted_symbol_proof()` parses the embedded ET_DYN ELF symbol tables of both pinned `iq_parity` binaries at run time (required sets: OFF 78 excluding only the 3 ON-only pairs kernels, including all 32 wave symbols; ON 81) and requires every accepted symbol plus its `.kd` descriptor to be present. It also records the per-arm `hip_q2_zero` emitted-symbol proof for the expected `dequant_flat_kernel<__half>` (OFF) or `dequant_flat_pairs_kernel<__half>` (ON) symbol and its `.kd` descriptor. `prepare_offline_report()` embeds this proof; the live gate refuses unless proved and both dispatch/verdict records carry the proved proofs.
3. **Symbol-to-object / submit context.** The type=2 `Dispatch Header` format at `0x3ae520` is logged from the same synchronous submit path (`0x3589e0 -> 0x357630` ShaderName; `0x3555f0 -> 0x35b1a0` and `0x35c050 -> 0x35c0db -> 0x35b1a0` Dispatch Header; source `rocvirtual.cpp:898,932,934`). Pairing is per PID/TID in deterministic FIFO logger order; each probe case is one checked serial submission inside its flushed marker interval and every runtime launch inside the intervals is inspected. Pinned `libamdhip64` emits no shared dispatch-id string; when both lines carry a dispatch id they must be equal, and any mismatch, one-sided id, ambiguous pending ShaderName, or unpaired line fails closed.
4. **Live-only remainder.** No live `AMD_LOG_LEVEL=4` trace has been executed. Still unverified live: actual trace bytes from both pinned diagnostics on gfx906, that live emitted symbols match the pinned table, and that exactly one attributable dequant packet appears per case (plus all support kernels inside the marker intervals). The frozen validator now validates the raw emitted symbol's slice against `ShaderName : <observed_symbol>`, the explicit symbol-to-route mapping, the symbol-to-object mapping fields and dispatch-id linkage; it no longer assumes the decoded route is the logged string.

## Implemented vs unbuilt/unverifiable

| Item | Status | Evidence |
| --- | --- | --- |
| Frozen pin verification, fail-closed drift refusals, harness loader, pinned timeout path/SHA-256/version, frozen-package check inside `verify_live_prerequisites` | implemented | `collector_pins.py:132-380` |
| Prod-idle/listener/socket/residual-state refusal, STOP, bounded process-group deadlines, live `/proc/<pid>/exe`+`cmdline` identity hashing | implemented | `collector_common.py:162-383`, `collector_common.py:743-786` |
| Arm 06 probe config `STRATA_ROCBLAS_VERBOSE=1`, 65-token rendered prompt with `max_tokens: 1`, stock log parse, live device/handle provenance capture, pinned-approval observer witness/parity builder with live-log binding, fail-closed `coverage_unobservable` verdict, sampler, `case-verdicts.tsv` | implemented; live run not executed | `collector_arm06.py:38-690`, `collector_pins.py:201`; blocker `VERBOSE_ENGAGEMENT_ADDENDUM.txt:19`, `VERBOSE_ENGAGEMENT_ADDENDUM.txt:31` |
| Arm 06 complete per-dispatch/cached-hit coverage from stock verbose log | genuinely unverifiable without a separately reviewed complete observer; no approved observer artifact or approval JSON exists on disk, and approval pins require operator/reviewer action | `VERBOSE_ENGAGEMENT_ADDENDUM.txt:19`; `collector_pins.py:201`; no approved observer artifact exists on disk |
| Arm 06 matched arm 03 control in standalone stage | unbuilt in standalone collector (requires qualification-window arm 03 observation/pass) | `hq_evidence.py:849`, `hq_evidence.py:1060-1105`, `hq_qualify.py:683` |
| Arm 07 raw capture runner (fresh files, pinned stdbuf + pinned timeout, independent EOF drain/pipeline self-check, child exit/signal/timeout distinction, comparator log copy with exit line) | implemented; live GPU run not executed | `collector_arm07.py:702-919`, `collector_arm07.py:1158`; contract `WAVE64_DEVICE_GATE_RUNBOOK.txt:33,115` |
| Arm 07 marker-bounded parsing and attribution (`rocclr_native_serial_case_markers_v1`: flushed case markers, FIFO same-PID/TID ShaderName-to-type=2 packet pairing, exact symbol-to-route decoding, fail-closed interval/boundary/outside-packet rules, checked-probe fixture completion from the result inside the matching marker interval), exact-mode proof from pinned ELF, expected route/block/grid matrix, 16 synthetic + 10 fixtures + hip_q2_zero, bundle validation | implemented and mocked-tested; native `AMD_LOG_LEVEL=4` capture content not verified live; correlation proof is static/offline only and awaits Oracle review of the written submission-context and symbol-to-object basis before the first live trace | `collector_arm07.py`, `test_collector_offline.py`; `WAVE64_DEVICE_GATE_RUNBOOK.txt:12-13,20,39` |
| Arm 07 a0fe trial-lane serving probe (`swift-1.5-ud-iq3xxs-managed`, HTTP 200, non-empty content, response digest, live server script hash/env/identity checks, sampler, drain/stop) | implemented; not executed on GPU/prod | `collector_arm07.py:1298-1419`; pins `collector_pins.py:61-68`; expected fields `hq_qualify.py:617,842-853` |
| Arm 07 live device-gate run and passing bundle | genuinely unbuilt offline: no GPU window was opened and no passing bundle exists yet | `part3f_diagnostic_executables_20261217/NAMED_GAPS.txt:1-8`; `WAVE64_DEVICE_GATE_RUNBOOK.txt:3,139` |
| Wall-time/memory sampler (`ResourceSampler`, `validate_measurement_record`), per-arm `case-verdicts.tsv` validated before gate closure, whole-window/restore timing records | implemented; live sampling not executed | `collector_common.py:542-606`, `collector_common.py:647-700`, `collector_common.py:860`, `collector_arm06.py:309`, `collector_arm07.py:1073`, `collector_arm07.py:1487-1595` |
| Prod restore one-completion verification and timing CLI | implemented (`restore-verify`); launching/stopping prod through fixed launcher/scripts remains the approved window owner's action | `collector_common.py:607-700`, `collector_main.py:101`; `launch-prod-fastest-on-record-6e2b48f4-9d16742d.sh:13,53,60,87-94`; `window_runner.py:1617-1631` |
| Offline mocked tests (drift, prod-up/listener/socket/state, STOP, bounded timeout, timeout pin/child signal, exact-mode and emitted-symbol proofs for 78/81 plus hip_q2_zero coverage, proof fail-closed dispatch/verdict/bundle and integrity tamper cases, parser matrix/refusals, WO-07 marker/pairing/interval/route fail-closed cases, checked fixture success, old-probe-without-markers refusal, drain/pipeline self-check, observer approval/log binding, comparator gating, sampler/restore timing, ST-validated arm06/arm07, no pycache) | implemented and passing (31 tests) | `test_collector_offline.py` |

## Citations

- `VERBOSE_ENGAGEMENT_ADDENDUM.txt` lines 18-19, 26, 29, 31 (arm 06 strict coverage, records, blockers); `PART3F/NAMED_GAPS.txt` lines 1-8.
- `WAVE64_DEVICE_GATE_RUNBOOK.txt` lines 3, 12-13, 20, 33-47, 39, 113-125, 139, 144-146, 169.
- `held_arm_qualification_harness_20261220/hq_evidence.py` lines 220-366 (arm06 witness/parity), 849, 1060-1105 (matched 03 control), 1316-1420 (arm07 bundle/dispatch/serving).
- `held_arm_qualification_harness_20261220/hq_qualify.py` lines 436, 459, 617, 842-853, 1133-1148 (preflight and serving evidence fields).
- `combined_window_nine_arm_integrated_20261218/window_runner.py` lines 79, 1617-1631 (Swift restore probe); `trial-launcher.sh` lines 1-46, 86-118 (trial lane port 8009, helper/engine, server).
- `stop-prod.sh` lines 1-31 and `launch-prod-fastest-on-record-6e2b48f4-9d16742d.sh` lines 11-25, 53, 60, 87-94 (fixed prod controls).
- `v0240_iq_odd_tail_parity_20261217/scripts/40_compare_results.sh` (comparator lines/exits); `v0240_iq_odd_tail_parity_20261217/revision_even_pairs_gfx906/offline_check/src/kernels/iq_parity.cpp` and `src/control/tests/hip/q2_zero.cpp` (exact emitted result lines).
