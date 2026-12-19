#!/usr/bin/env python3
"""Rewrite PINS.json from the files actually on disk.

preflight() requires flat, top-level entries for every loaded/executed file, and
re-verifies any other top-level entry that names a path and a sha256.  This
generator computes each hash and size now, so a stale pin cannot survive.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pin(p, **extra):
    p = Path(p)
    assert p.is_file(), f"missing pin file: {p}"
    return {"path": str(p), "sha256": sha(p), "size": p.stat().st_size, **extra}


pins = {
    "purpose": "isolated round root for PP-optimization A/B; clean (no old runs/)",
    "created": "2026-12-12",
    "round_root": str(ROOT),
    "isolation": {
        "no_live_prod_touch": "port 8009 live prod is never started/stopped by this prep",
        "no_gpu_reads": "harness --no-gpu-smi runs ZERO rocm-smi/amd-smi/GPU sysfs reads",
        "detached_harness": "run_phase0_window.py, phase0_window.py, run_arm.py are local copies; edits never leak back into shared repos",
        "token_log_injected": "run_arm injects --no-gpu-smi and a mandatory --token-log (<out>/tokens.txt) on every run",
    },
    # --- flat entries required by run_arm.required_pin_files() -------------
    "launcher": pin("/mnt/srcds/Strata/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh",
                    note="prod launcher (out of scope; read-only pin)"),
    "server": pin("/mnt/srcds/Strata/run/port0218-server/serve/server.py",
                  note="live WORK server the launcher runs; read-only pin"),
    "server_isolated": pin(ROOT / "serve" / "server.py",
                           note="round copy with the STRATA_LOG_TOKENS hook; run via STRATA_PROD_WORK"),
    "run_arm": pin(ROOT / "run_arm.py"),
    "run_phase0_window": pin(ROOT / "run_phase0_window.py"),
    "runner": pin(ROOT / "run_phase0_window.py"),
    "phase0_window": pin(ROOT / "phase0_window.py"),
    "read_solo_trace": pin(ROOT / "read_solo_trace.py"),
    "solo_trace_selector": pin(ROOT / "solo_trace_selector.py"),
    "selftest_safety": pin(ROOT / "selftest_safety.py"),
    "sess_token_compare": pin("/mnt/srcds/Strata/tools/sess_token_compare.py"),
    "ab9_driver": pin("/mnt/srcds/Strata/bench/ab-v0210/rpcprof/ab9_driver.py",
                      note="per-leg memory sampler source (MemSampler via importlib)"),
    # This generator pins itself; verify_pins.py lists "write_pins" as required, so
    # an edit to it after the pin is a stale-pin failure, never a silent re-bless.
    "write_pins": pin(ROOT / "write_pins.py",
                      note="PINS.json generator; pinned so an edit to it is caught"),
    # --- runtime BLAS contract (operator-verified prod parity) --------------
    "custom_rocblas": pin("/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1",
                          note="prod custom rocBLAS 4.1.0; the window engine must map it"),
    "rocm_userspace": {"path": "/opt/rocm-6.1.0",
                       "note": "ROCm 6.1.0 userspace the custom rocBLAS pairs with"},
    # --- flat engine/adapter pins (verified by _check_pins_files) -----------
    "stage0_engine": pin(ROOT / "pins" / "stage0-gate" / "rpcw-hip" / "strata",
                         note="Stage #0 binary under test",
                         source="/mnt/srcds/Strata-wt-pp-opt/build-pp-opt/strata"),
    "stage0_helper": pin(ROOT / "pins" / "stage0-gate" / "rpcw-cuda" / "strata-expert-helper"),
    "loop_two_pass_engine": pin(ROOT / "pins" / "loop-two-pass" / "rpcw-hip" / "strata",
                                note="loop-two-pass baseline reference (188c2852)"),
    "loop_two_pass_helper": pin(ROOT / "pins" / "loop-two-pass" / "rpcw-cuda" / "strata-expert-helper"),
    "adapter_safetensors": pin(ROOT / "adapter" / "ckpt_final.safetensors"),
    "adapter_json": pin(ROOT / "adapter" / "ckpt_final.json"),
    "stage2_engine": pin(ROOT / "pins" / "stage2-widening" / "rpcw-hip" / "strata",
                         note="prebuilt Stage #2 widening engine (no build run)",
                         source="/mnt/srcds/Strata-wt-pp-stage2/build-stage2/strata"),
    "stage2_helper": pin(ROOT / "pins" / "stage2-widening" / "rpcw-cuda" / "strata-expert-helper"),
    "stage1_engine": pin(ROOT / "pins" / "stage1-bracket" / "rpcw-hip" / "strata",
                         note="prebuilt Stage #1 engine; source tree clean at 4b7489b833",
                         source="/mnt/srcds/Strata-wt-pp-stage1/build-stage1/strata"),
    "stage1_helper": pin(ROOT / "pins" / "stage1-bracket" / "rpcw-cuda" / "strata-expert-helper"),
    "stage3_engine": pin(ROOT / "pins" / "stage3-bracket" / "rpcw-hip" / "strata",
                         note="prebuilt Stage #3 engine; source tree clean at de2bbe28ed; corrects the stale 9c0ab1e8 pin",
                         source="/mnt/srcds/Strata-wt-pp-stage3/build-stage3/strata"),
    "stage3_helper": pin(ROOT / "pins" / "stage3-bracket" / "rpcw-cuda" / "strata-expert-helper"),
    "make_stage_brackets": pin("/mnt/srcds/Strata/run/pp-opt-isolated-20261212/make_stage_brackets.py",
                               note="frozen-packet-only file; pinned at its frozen path"),
    "verify_stage_brackets": pin("/mnt/srcds/Strata/run/pp-opt-isolated-20261212/verify_stage_brackets.py",
                                 note="frozen-packet-only file; pinned at its frozen path"),
    "stage_bracket_a": pin(ROOT / "arms" / "stage_bracket_a.json"),
    "stage1_bracket": pin(ROOT / "arms" / "stage1_bracket.json"),
    "stage2_bracket": pin(ROOT / "arms" / "stage2_bracket.json"),
    "stage3_bracket": pin(ROOT / "arms" / "stage3_bracket.json"),
    "atomics_unset_repeat_probe": pin(ROOT / "arms" / "atomics_unset_repeat_probe.json"),
    "part3c_simt1": pin(ROOT / "arms" / "part3c_simt1.json"),
    "part3c_simt2": pin(ROOT / "arms" / "part3c_simt2.json"),
    "part3d_down_dense_tuned": pin(ROOT / "arms" / "part3d_down_dense_tuned.json"),
    "part3e_swizzle": pin(ROOT / "arms" / "part3e_swizzle.json"),
    "part3e_swizzle_reduce12": pin(ROOT / "arms" / "part3e_swizzle_reduce12.json"),
    "stage0_repro_gate": pin(ROOT / "arms" / "stage0_repro_gate.json",
                             note="Stage #0 repro gate arm; the only arm that carries the health precondition"),
    # --- grouped human-readable references (not re-verified: no top-level path) ---
    "stage0-gate": {
        "note": "our Stage #0 pinned binary under test",
        "engine": pin(ROOT / "pins" / "stage0-gate" / "rpcw-hip" / "strata"),
        "helper": pin(ROOT / "pins" / "stage0-gate" / "rpcw-cuda" / "strata-expert-helper"),
        "build_json": "absent: pins/loop-two-pass source had no BUILD.json; none staged (server.py treats a missing BUILD.json as version=None)",
    },
    "loop-two-pass": {
        "note": "baseline reference pin retained alongside stage0",
        "engine": pin(ROOT / "pins" / "loop-two-pass" / "rpcw-hip" / "strata"),
        "helper": pin(ROOT / "pins" / "loop-two-pass" / "rpcw-cuda" / "strata-expert-helper"),
    },
    "stage2-widening": {
        "note": "prebuilt Stage #2 widening engine and its helper; staged by copy only",
        "engine": pin(ROOT / "pins" / "stage2-widening" / "rpcw-hip" / "strata",
                      source="/mnt/srcds/Strata-wt-pp-stage2/build-stage2/strata"),
        "helper": pin(ROOT / "pins" / "stage2-widening" / "rpcw-cuda" / "strata-expert-helper"),
        "build_json": "absent: no BUILD.json staged; server.py treats a missing BUILD.json as version=None",
    },
    "new_switches": {
        "no_gpu_smi": "runner --no-gpu-smi: skips rocm-smi/amd-smi/GPU sysfs reads; /proc handle scan, PID, :8009, socket, /health, SHA256 gates stay enforced. run_arm injects it on every run unless --allow-gpu-smi (diagnostic-only) is passed.",
        "token_log": "runner+h/s --token-log PATH: each leg records token_ids, token_ids_count, token_ids_sha256 from the leg's byte range of the STRATA_LOG_TOKENS sidecar, and only when attribution == unique-prompt-in-range. run_arm defaults it to <out>/tokens.txt.",
        "arm_env": "run_arm --arm-env KEY=VAL / --arm-env-file JSON merges into the derived window config env; PROFILE_VARS and STRATA_HELPER_WAIT_TRACE refused at parse time and asserted absent on speed legs in prepare_window()",
        "health_precondition": "harness --health-precondition: gate/determinism only; records raw dmesg pre and every 30 s during, GPU sysfs pp_dpm/hwmon pre and post, helper nvidia-smi, and a PASS/SUSPECT/FAIL verdict written before any token comparison. Default off; verify_stage_brackets rejects a bracket arm that carries it, and run_arm keeps --no-gpu-smi on every arm without it.",
    },
}

out = ROOT / "PINS.json"
tmp = out.with_suffix(".json.tmp")
tmp.write_text(json.dumps(pins, indent=1) + "\n", encoding="utf-8")
tmp.replace(out)
for name in ("launcher", "server", "server_isolated", "run_arm", "run_phase0_window",
             "phase0_window", "read_solo_trace", "solo_trace_selector", "selftest_safety",
             "sess_token_compare", "write_pins", "custom_rocblas", "stage0_engine", "stage0_helper",
             "loop_two_pass_engine",
             "loop_two_pass_helper", "adapter_safetensors", "adapter_json",
             "stage2_engine", "stage2_helper", "stage1_engine", "stage1_helper",
             "stage3_engine", "stage3_helper", "make_stage_brackets",
             "verify_stage_brackets", "stage_bracket_a", "stage1_bracket",
             "stage2_bracket", "stage3_bracket", "atomics_unset_repeat_probe",
             "stage0_repro_gate",
             "part3c_simt1", "part3c_simt2", "part3d_down_dense_tuned",
             "part3e_swizzle", "part3e_swizzle_reduce12"):
    e = pins[name]
    print(f"{name:22} {e['sha256']}  {e['size']:>10}  {e['path']}")
print(f"wrote {out}")