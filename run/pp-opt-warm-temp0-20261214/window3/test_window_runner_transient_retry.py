from __future__ import annotations

import importlib.util
import inspect
import json
import shutil
import struct
import sys
import time
import types
from argparse import Namespace
from pathlib import Path

W = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3")
RUNNERS = {
    "boundary": W / "run_warm_temp0_ladder.boundary_candidate.py",
    "draft_on": W / "run_warm_temp0_ladder.draft_on.py",
    "part3d": W / "run_part3d_tuned_table_window.py",
}
PRE = W / "retry_spec_pre_snapshots"
VOCAB = 8
ROW = struct.pack("<6q", VOCAB, 1, 0, 0, 0, 42) + struct.pack("<8f", *([0.5] * VOCAB))

results = []

def check(name: str, ok: bool) -> None:
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)

def load(path: Path, tag: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(f"wr_{tag}_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.time = types.SimpleNamespace(sleep=lambda s: None, time=time.time,
                                     strftime=time.strftime)
    mod.subprocess = types.SimpleNamespace(
        run=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError(f"forbidden subprocess call: {a}")))
    return mod

def scratch(tag: str) -> Path:
    d = W / f"scratch_retry_{tag}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return d

def make_leg(name: str, valid: bool = True, status=200, err: str = "",
             same_process: bool = True) -> dict:
    return {"leg": name, "valid": valid, "http_status": status,
            "http_error": err, "same_process": same_process, "mem": {},
            "token_count": 10, "completion_tokens": 10, "cached_tokens": 0,
            "prompt_tokens": 154734, "retry_markers": [],
            "completed_serve_lines": [], "token_ids_sha256": "x" * 64,
            "payload_sha256": "x" * 64, "prompt_lines": [], "proc_before": {}}

def write_capture(adir: Path) -> None:
    rec = adir / "records"
    rec.mkdir(parents=True, exist_ok=True)
    (rec / "first-logits.1").write_bytes(b"a" * 64)
    (rec / "first-logits.2").write_bytes(b"b" * 64)
    (rec / "second-token-logits.bin").write_bytes(ROW * 3)
    (rec / "spec-trace.txt").write_text("trace\n")
    for leg in ("warmup", "warm_repeat_1", "warm_repeat_2"):
        (rec / f"leg_{leg}.engine-log.txt").write_text("strata prefill: GDN_HASH d=1\n")

def install(mod: types.ModuleType, sc: dict, out: Path, counters: dict) -> None:
    mod.OUT = out
    if hasattr(mod, "ENGINE") and getattr(mod, "ENGINE", None) is None:
        mod.ENGINE = out / "rpcw-hip" / "strata"
        mod.ENGINE_SHA = "a" * 64
        mod.HELPER = out / "rpcw-cuda" / "strata-expert-helper"
    mod.drain_ok = lambda: sc.get("drain_ok", True)
    mod.wait_health = lambda t: (True, "ok")
    mod.http_post_chat = lambda *a, **k: (counters.__setitem__("http", counters["http"] + 1)
                                          or (200, {}, "", 0.0))
    mod.engine_pid = lambda *a, **k: None
    mod.restore = lambda: counters.__setitem__("restore", counters["restore"] + 1)
    mod.pin_scan = lambda p: dict(sc.get("pin_scan", {}))
    mod.pin_evidence_gates = lambda b, a: {"stub": True}
    mod.stop_stack = lambda: (counters.__setitem__("stop", counters["stop"] + 1)
                              or sc.get("stop_stack_rc", 0))

    def boot(adir, variant):
        seq = sc.get("boot_seq")
        b = seq[min(counters["boot_i"], len(seq) - 1)] if seq else sc.get("boot", "ok")
        counters["boot_i"] += 1
        if sc.get("clean_capture"):
            write_capture(adir)
        if b == "port":
            raise mod.PortOccupied("something already serves :8009 before the window boot")
        if b.startswith("bootfail:"):
            raise mod.BootFailed(b.split("bootfail:", 1)[1])
        if b == "exception":
            raise FileNotFoundError("staged engine tree vanished")
        counters["boot"] += 1
        return {"pin_scan": dict(sc.get("pin_scan", {}))}

    def run_legs(adir):
        counters["legs"] += 1
        if sc.get("stop_file_after_leg"):
            (mod.OUT / "STOP").touch()
        idx = min(counters["legs"] - 1, len(sc["legs"]) - 1)
        recs = sc["legs"][idx]
        if sc.get("write_leg_logs"):
            (adir / "records").mkdir(parents=True, exist_ok=True)
            for r in recs:
                (adir / f"records/leg_{r['leg']}.engine-log.txt").write_text(
                    "strata serve: prompt 1 tokens = 0\n")
        return [dict(r) for r in recs]

    def judge(records, adir):
        seq = sc.get("evidence_seq")
        ev = seq[min(counters["legs"] - 1, len(seq) - 1)] if seq else sc.get("evidence", True)
        return {"one_engine_process_all_legs": {"pass": sc.get("one_proc", True)},
                "evidence": {r["leg"]: {"stub": ev}
                             for r in records},
                "evidence_missing_legs": [],
                "warm_gate_repeat1_vs_repeat2": {"pass": sc.get("gate", True)},
                "repeat_gate_repeat1_vs_repeat2": {"pass": sc.get("gate", True)}}

    mod.boot = boot
    mod.run_legs = run_legs
    mod.judge = judge

def run_case(runner: str, tag: str, sc: dict, lost_reruns: int = 1) -> tuple[dict, dict]:
    mod = load(RUNNERS[runner], f"{tag}_{runner}")
    counters = {"boot": 0, "boot_i": 0, "legs": 0, "restore": 0, "stop": 0, "http": 0}
    counters["mod"] = mod
    out = scratch(f"{tag}_{runner}")
    install(mod, sc, out, counters)
    if runner == "boundary":
        mod.BOUNDARY_CAPTURE = bool(sc.get("capture"))
        mod.BOUNDARY_VARIANT = "helper_mt_min_cpu0" if sc.get("capture") else None
        mod.DRAFTING = "on"
        args = Namespace(drafting="on", lost_reruns=lost_reruns,
                         variants="helper_mt_min_cpu0")
    else:
        args = Namespace(lost_reruns=lost_reruns)
    mod.run_ladder(args)
    vj = out / "ladder_verdict.json"
    summary = json.loads(vj.read_text()) if vj.exists() else {"variants": []}
    return summary, counters

def vout(summary: dict) -> dict:
    return summary["variants"][-1] if summary.get("variants") else {"status": "stopped"}

def att_summary(variant_outcome: dict) -> list:
    return [{k: a.get(k) for k in ("attempt", "real_attempt", "fail_class",
                                   "retry_of", "status")}
            for a in variant_outcome.get("attempts", [])]

LEGS_OK = [make_leg(n) for n in ("warmup", "warm_repeat_1", "warm_repeat_2")]
LEGS_CRASH = [make_leg("warmup", valid=False, status=503,
                       err="the engine stopped unexpectedly (exit code 139)",
                       same_process=False),
              make_leg("warm_repeat_1"), make_leg("warm_repeat_2")]
LEGS_TIMEOUT60 = [make_leg("warmup", valid=False, status=None,
                           err="request timed out after 60 s"),
                  make_leg("warm_repeat_1"), make_leg("warm_repeat_2")]

def scenario_v1():
    return {"legs": [LEGS_OK], "gate": True, "evidence": True,
            "clean_capture": True, "pin_scan": {"tuned_solution_lines": ["x"]}}

def strip_known(d: dict) -> dict:
    d = json.loads(json.dumps(d))
    for k in ("retries_used", "burns", "budgets", "bucket_used", "cap", "last_fail", "dir"):
        d.pop(k, None)
    for a in d.get("attempts", []):
        for k in ("real_attempt", "fail_class", "signature", "retry_of",
                  "gpu_error_lines", "drain", "dir"):
            a.pop(k, None)
    return d

for runner in ("boundary", "draft_on", "part3d"):
    r = runner

    summary, c = run_case(r, "v1", scenario_v1())
    v = vout(summary)
    check(f"V1_{r}_pass_one_attempt", v["status"] == "pass"
          and len(v["attempts"]) == 1 and v["retries_used"] == 0
          and v["burns"] == 0 and c["boot"] == 1 and c["restore"] == 1)

    sc = dict(scenario_v1(), boot_seq=["port", "ok"], legs=[LEGS_CRASH, LEGS_OK])
    summary, c = run_case(r, "v2", sc)
    v = vout(summary)
    atts = att_summary(v)
    check(f"V2_{r}_burn_crash_pass", v["status"] == "pass"
          and len(v["attempts"]) == 3
          and atts[0]["real_attempt"] is False
          and atts[1]["fail_class"] == "transient_engine_crash"
          and atts[2]["retry_of"] == {"attempt": 1, "fail_class": "transient_engine_crash"}
          and v["burns"] == 1 and v["retries_used"] == 1)

    sc = dict(scenario_v1(), legs=[LEGS_CRASH, LEGS_CRASH])
    summary, c = run_case(r, "v3", sc)
    v = vout(summary)
    check(f"V3_{r}_crash_crash_lost", v["status"] == "lost"
          and len(v["attempts"]) == 2
          and v["lost_cause"]["fail_class"] == "transient_engine_crash")

    sc = dict(scenario_v1(), capture=True, boot_seq=["port", "ok"],
              evidence_seq=[False, True], legs=[LEGS_OK, LEGS_OK])
    summary, c = run_case(r, "v4", sc)
    v = vout(summary)
    check(f"V4_{r}_burn_evidence_clean", v["status"] in ("pass", "diagnostic_complete")
          and len(v["attempts"]) == 3
          and att_summary(v)[1]["fail_class"] == "invalid_evidence")

    sc = dict(scenario_v1(), gate=False)
    summary, c = run_case(r, "v5", sc)
    v = vout(summary)
    check(f"V5_{r}_mismatch_single_attempt", v["status"] == "completed_mismatch"
          and len(v["attempts"]) == 1)

    sc = dict(scenario_v1(), boot_seq=["port", "ok"])
    summary, c = run_case(r, "v6a", sc)
    sc2 = dict(scenario_v1(),
               boot="bootfail:identity gate: STRATA_IQ_MT_MIN readback mismatch",
               legs=[LEGS_OK, LEGS_OK])
    summary2, c2 = run_case(r, "v6b", sc2)
    v6a, v6b = vout(summary), vout(summary2)
    check(f"V6_{r}_lost_replay_bucket_only",
          att_summary(v6a)[0]["real_attempt"] is False and v6a["status"] == "pass"
          and v6b["status"] == "lost"
          and att_summary(v6b)[0]["fail_class"] == "deterministic_config_or_gate"
          and v6b["lost_cause"]["fail_class"] == "deterministic_config_or_gate"
          and v6b["retries_used"] == 1 and v6b["burns"] == 0)

    sc = dict(scenario_v1(),
              boot="bootfail:health timeout: timeout; tail: ... No such file or directory")
    summary, c = run_case(r, "v7a", sc)
    v = vout(summary)
    check(f"V7a_{r}_path_config", v["status"] == "lost"
          and att_summary(v)[0]["fail_class"] == "deterministic_path_or_config"
          and v["lost_cause"]["fail_class"] == "deterministic_path_or_config")

    sc = dict(scenario_v1(),
              boot="bootfail:health timeout: timeout; tail: HW Exception by GPU 0")
    summary, c = run_case(r, "v7b", sc)
    v = vout(summary)
    check(f"V7b_{r}_gpu_transient",
          att_summary(v)[0]["fail_class"] == "transient_boot_launch"
          and v["lost_cause"]["fail_class"] == "transient_boot_launch")

    sc = dict(scenario_v1(), boot="bootfail:health timeout: timeout; tail: ")
    summary, c = run_case(r, "v7c", sc)
    v = vout(summary)
    check(f"V7c_{r}_unknown_transient",
          att_summary(v)[0]["fail_class"] == "infra_unknown")

    sc = dict(scenario_v1(), boot="bootfail:engine pid not found")
    summary, c = run_case(r, "v8", sc)
    v = vout(summary)
    check(f"V8_{r}_pid_not_found_transient",
          att_summary(v)[0]["fail_class"] == "infra_unknown")

    sc = dict(scenario_v1(), boot_seq=["exception", "ok"], legs=[LEGS_OK, LEGS_OK])
    summary, c = run_case(r, "v9", sc)
    v = vout(summary)
    check(f"V9_{r}_unexpected_exception_retried", v["status"] == "pass"
          and len(v["attempts"]) == 2
          and att_summary(v)[0]["fail_class"] == "infra_unknown")

    sc = dict(scenario_v1(), stop_stack_rc=1, legs=[LEGS_CRASH])
    summary, c = run_case(r, "v10", sc)
    v = vout(summary)
    check(f"V10_{r}_drain_failed_no_boot", v["status"] == "lost"
          and v["lost_cause"]["fail_class"] == "infra_drain_failed"
          and c["boot"] == 1 and c["restore"] == 1 and c["stop"] == 3)

    sc = dict(scenario_v1(), boot="port")
    summary, c = run_case(r, "v11", sc)
    v = vout(summary)
    check(f"V11_{r}_burn_burn_lost", v["status"] == "lost"
          and len(v["attempts"]) == 2 and c["boot"] == 0
          and v["lost_cause"]["fail_class"] == "port_occupied_burn")

    sc = dict(scenario_v1(), capture=True, boot_seq=["port", "ok"],
              evidence_seq=[True, False], legs=[LEGS_CRASH, LEGS_OK, LEGS_OK])
    summary, c = run_case(r, "v12", sc, lost_reruns=0)
    v = vout(summary)
    real = [a for a in v["attempts"] if a.get("real_attempt")]
    check(f"V12_{r}_lost_reruns_0", len(real) == 2 and v["status"] == "lost"
          and v["retries_used"] == 1 and v["burns"] == 1
          and v["lost_cause"]["fail_class"] == "invalid_evidence")

    sc = dict(scenario_v1(), stop_file_after_leg=True, legs=[LEGS_CRASH, LEGS_OK])
    summary, c = run_case(r, "v13", sc)
    check(f"V13_{r}_stop_before_retry", summary.get("status") == "stopped"
          and len(summary.get("variants", [])) == 1
          and summary["variants"][0].get("status") == "stopped"
          and c["restore"] == 1)

    sc = dict(scenario_v1(), legs=[LEGS_TIMEOUT60, LEGS_OK])
    summary, c = run_case(r, "v14", sc)
    v = vout(summary)
    restore_src = inspect.getsource(c["mod"].restore)
    check(f"V14_{r}_timeout60_transient",
          att_summary(v)[0]["fail_class"] == "leg_timeout"
          and v["status"] == "pass" and c["http"] == 0
          and "http_post_chat" not in restore_src)

    sc = dict(scenario_v1(), capture=True,
              boot_seq=["bootfail:identity gate: X",
                        "bootfail:health timeout: tail: HW Exception by GPU 1", "ok"],
              evidence_seq=[False], legs=[LEGS_OK, LEGS_OK, LEGS_OK])
    summary, c = run_case(r, "v15", sc)
    v = vout(summary)
    real = [a for a in v["attempts"] if a.get("real_attempt")]
    classes = att_summary(v)
    check(f"V15_{r}_three_real_attempts", len(real) == 3 and v["status"] == "lost"
          and classes[0]["fail_class"] == "deterministic_config_or_gate"
          and classes[1]["fail_class"] == "transient_boot_launch"
          and classes[2]["fail_class"] == "invalid_evidence"
          and v["lost_cause"]["fail_class"] == "invalid_evidence")

for runner, path in RUNNERS.items():
    src = path.read_text()
    harness_src = Path(__file__).read_text()
    pat_a = "pge" + "rep"
    pat_b = "pki" + "ll"
    check(f"V16_{runner}_no_pattern_kills",
          pat_a not in src and pat_b not in src
          and pat_a not in harness_src and pat_b not in harness_src)

for runner in ("boundary", "draft_on", "part3d"):
    summary, c = run_case(runner, "v17", scenario_v1())
    patched_v = vout(summary)
    pre_path = PRE / RUNNERS[runner].name
    mod = load(pre_path, f"v17pre_{runner}")
    counters = {"boot": 0, "boot_i": 0, "legs": 0, "restore": 0, "stop": 0, "http": 0}
    out = scratch(f"v17pre_{runner}")
    install(mod, scenario_v1(), out, counters)
    if runner == "boundary":
        args = Namespace(drafting="on", lost_reruns=1, variants="helper_mt_min_cpu0")
    else:
        args = Namespace(lost_reruns=1)
    mod.run_ladder(args)
    vj = out / "ladder_verdict.json"
    pre_summary = json.loads(vj.read_text())
    pre_v = vout(pre_summary)
    check(f"V17_{runner}_verdict_fields_identical",
          strip_known(patched_v) == strip_known(pre_v)
          and patched_v["status"] == pre_v["status"] == "pass")

for d in W.glob("scratch_retry_*"):
    shutil.rmtree(d, ignore_errors=True)

print(f"TOTAL {len(results)} checks, {sum(1 for _, o in results if o)} passed, "
      f"{sum(1 for _, o in results if not o)} failed")
sys.exit(0 if all(o for _, o in results) else 1)
