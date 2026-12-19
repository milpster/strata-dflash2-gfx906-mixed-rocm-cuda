import importlib.util, json
from pathlib import Path

W3 = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3")
PID, TICKS = 424242, 777

def probe(runner, label, seq_cov, single_cov, leg_text):
    spec = importlib.util.spec_from_file_location("p_" + label.replace(" ", "_"), runner)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.STEP2_TRACE_COVERAGE = seq_cov
    m.SINGLE_ARM_TRACE_COVERAGE = single_cov
    d = W3 / "scratch_range_fix/probe_gate_dir"
    (d / "records").mkdir(parents=True, exist_ok=True)
    (d / "records/leg_warmup.engine-log.txt").write_text(leg_text)
    rec = {"leg": "warmup", "same_process": True,
           "proc_before": {"pid": PID, "stat_start_ticks": TICKS},
           "proc_after": {"pid": PID, "stat_start_ticks": TICKS}}
    ident = {"engine": {"pid": PID, "stat_start_ticks": TICKS},
             "pin_scan": dict(across=[], dense=[], on_readback=[], pin_failed=[], refusal_lines=[]),
             "started_lines": []}
    g, c = m.boundary_leg_gates(d, "helper_mt_min_cpu0", [rec], ident, {})
    gate = g["warmup"]
    return dict(range_known=gate.get("step2_claim_range_known"),
                complete=gate.get("step2_trace_layers_complete"),
                expected=c.get("warmup_claim_trace_expected_layers"))

old = W3 / "scratch_range_fix/runner_at_f94666ee17.py"
new = W3 / "run_warm_temp0_ladder.boundary_candidate.py"
for runner, tag in ((old, "f94666ee17"), (new, "HEAD")):
    print(tag)
    print("  sequence flag, empty leg log:", json.dumps(probe(runner, tag + " seq", True, False, "")))
    print("  single-arm flag, empty leg log:", json.dumps(probe(runner, tag + " single", False, True, "")))
    print("  sequence flag, no-marker log:", json.dumps(probe(runner, tag + " seqnm", True, False, "strata serve: done\n")))
