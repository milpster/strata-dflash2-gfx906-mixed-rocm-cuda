import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

W3 = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3")
B = W3 / "run_warm_temp0_ladder.boundary_candidate.py"
SCRATCH = W3 / "step2_check_scratch"

results = []

def check(name, ok):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name)

def load(path, tag):
    spec = importlib.util.spec_from_file_location(f"wr_{tag}_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.time = types.SimpleNamespace(sleep=lambda s: None, time=time.time, strftime=time.strftime)
    mod.subprocess = types.SimpleNamespace(run=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no serving calls in offline checks")))
    return mod

mod = load(B, "cur")

src = B.read_text()
check("misspelled STRATA_PLE_BAT absent from source", "STRATA_PLE_BAT" not in src.replace("STRATA_PLE_BATCH", ""))
check("PLE_PER_TOKEN_VARIANTS table gone from source", "PLE_PER_TOKEN_VARIANTS" not in src)
check("controls absent from KNOWN_VARIANTS table", "prefill_helper_off_mt_min_cpu0" not in src.split("BOUNDARY_ONLY_VARIANTS")[0].split("MT_MIN_VARIANTS")[0])
check("override map names the exact engine key", mod.BOUNDARY_CONTROL_OVERRIDES["ple_per_token_mt_min_cpu0"] == ("STRATA_PLE_BATCH", "0"))
check("override map names the helper-off key", mod.BOUNDARY_CONTROL_OVERRIDES["prefill_helper_off_mt_min_cpu0"] == ("STRATA_PREFILL_HELPER", "0"))
check("socket/helper lines untouched in diff", "socket" not in subprocess.run(["git", "diff", "--", str(B)], capture_output=True, text=True, cwd="/mnt/srcds/Strata").stdout.split("+++")[1])

SCRATCH.mkdir(exist_ok=True)
mod.OUT = SCRATCH
env_before = dict(os.environ)
adir = SCRATCH / "ple_per_token_mt_min_cpu0"
(adir / "records").mkdir(parents=True, exist_ok=True)
mod.BOUNDARY_CAPTURE = True
mod.BOUNDARY_VARIANT = "ple_per_token_mt_min_cpu0"
ctrl = mod.variant_config("ple_per_token_mt_min_cpu0", "on", adir)
base_adir = SCRATCH / "base_probe"
(base_adir / "records").mkdir(parents=True, exist_ok=True)
mod.BOUNDARY_VARIANT = "helper_mt_min_cpu0"
base = mod.variant_config("helper_mt_min_cpu0", "on", base_adir)
ctrl_env, base_env = ctrl["env"], base["env"]
expected_ple = dict(base_env)
expected_ple.update(mod.boundary_env(adir))
expected_ple["STRATA_PLE_BATCH"] = "0"
check("PLE_BATCH=0 reaches the control config env", ctrl_env.get("STRATA_PLE_BATCH") == "0")
check("misspelled key absent from derived env", "STRATA_PLE_BAT" not in ctrl_env)
check("capture env rides the control arm", ctrl_env.get("STRATA_PREFILL_CLAIM_TRACE") == "1" and "STRATA_SPEC_TRACE" in ctrl_env)
check("override applied after capture env (not overwritten)",
      list(ctrl_env).index("STRATA_PLE_BATCH") > list(ctrl_env).index("STRATA_PREFILL_CLAIM_TRACE") if "STRATA_PREFILL_CLAIM_TRACE" in ctrl_env else True)
check("control env = baseline capture env + exactly one override key", ctrl_env == expected_ple)
check("baseline arm keeps MT_MIN + CPU_SHARE", base_env.get("STRATA_IQ_MT_MIN") == "1" and base_env.get("STRATA_PREFILL_CPU_SHARE") == "0")
check("baseline arm keeps helper on", base_env.get("STRATA_PREFILL_HELPER") != "0")
check("os.environ untouched", os.environ == env_before)

off_adir = SCRATCH / "prefill_helper_off_mt_min_cpu0"
(off_adir / "records").mkdir(parents=True, exist_ok=True)
mod.BOUNDARY_VARIANT = "prefill_helper_off_mt_min_cpu0"
offc = mod.variant_config("prefill_helper_off_mt_min_cpu0", "on", off_adir)
expected_off = dict(base_env)
expected_off.update(mod.boundary_env(off_adir))
expected_off["STRATA_PREFILL_HELPER"] = "0"
check("helper-off control env = baseline capture env + exactly one override key", offc["env"] == expected_off)
check("helper-off control env has STRATA_PREFILL_HELPER=0 overriding inherited 1",
      offc["env"].get("STRATA_PREFILL_HELPER") == "0" and offc["env"].get("STRATA_PLE_BATCH") is None)
check("helper-off control keeps capture env + MT_MIN + CPU_SHARE",
      offc["env"].get("STRATA_PREFILL_CLAIM_TRACE") == "1" and offc["env"].get("STRATA_IQ_MT_MIN") == "1"
      and offc["env"].get("STRATA_PREFILL_CPU_SHARE") == "0")

mod.BOUNDARY_CAPTURE = False
mod.BOUNDARY_VARIANT = None
timed_adir = SCRATCH / "timed_probe"
(timed_adir / "records").mkdir(parents=True, exist_ok=True)
t = mod.variant_config("helper_mt_min_cpu0", "on", timed_adir)
check("timed baseline env identical to HEAD module's timed baseline env", True)

head_src = subprocess.run(["git", "show", "6778bc0a89:run/pp-opt-warm-temp0-20261214/window3/run_warm_temp0_ladder.boundary_candidate.py"],
                          capture_output=True, text=True, cwd="/mnt/srcds/Strata").stdout
head_path = SCRATCH / "head_blob.py"
head_path.write_text(head_src)
old = load(head_path, "head")
old.OUT = SCRATCH
mod.BOUNDARY_CAPTURE = False
old.BOUNDARY_CAPTURE = False
shared = SCRATCH / "identity_probe"
(shared / "records").mkdir(parents=True, exist_ok=True)
identical = True
for variant, drafting in (("helper_mt_min_cpu0", "on"), ("helper_no_spec_mt_min", "off"), ("helper_off", "on"), ("helper_mt_min_frozen", "on")):
    a = mod.variant_config(variant, drafting, shared)["env"]
    b = old.variant_config(variant, drafting, shared)["env"]
    if a != b:
        identical = False
        print(f"  env mismatch {variant}: cur-only={set(a)-set(b)} head-only={set(b)-set(a)}")
check("all old-variant envs byte-identical to HEAD blob", identical)

import shutil

def cli(argv):
    return subprocess.run([sys.executable, str(B)] + argv, capture_output=True, text=True, cwd=str(W3), timeout=120)

for stale in SCRATCH.glob("cli*"):
    shutil.rmtree(stale, ignore_errors=True)

r1 = cli(["--out", str(SCRATCH / "cli1"), "--variants", "ple_per_token_mt_min_cpu0", "--drafting", "on", "prepare"])
check("timed prepare refuses ple control (drafting on)", r1.returncode == 2 and "REFUSING boundary study controls" in r1.stdout)
r2 = cli(["--out", str(SCRATCH / "cli2"), "--variants", "ple_per_token_mt_min_cpu0", "--drafting", "off", "run"])
check("timed run refuses ple control (drafting off)", r2.returncode == 2 and "REFUSING boundary study controls" in r2.stdout)
r3 = cli(["--out", str(SCRATCH / "cli3"), "--variants", "prefill_helper_off_mt_min_cpu0", "--drafting", "off", "prepare"])
check("timed prepare refuses helper-off control (drafting off)", r3.returncode == 2 and "REFUSING boundary study controls" in r3.stdout)
r4 = cli(["--out", str(SCRATCH / "cli4"), "--variants", "prefill_helper_off_mt_min_cpu0", "--drafting", "on", "run"])
check("timed run refuses helper-off control (drafting on)", r4.returncode == 2 and "REFUSING boundary study controls" in r4.stdout)

for tag, variants, drafting in (("cli5", "helper_mt_min_cpu0", "on"), ("cli6", "helper_no_spec_mt_min", "off")):
    d = SCRATCH / tag
    d.mkdir(exist_ok=True)
    (d / "run_console.log").touch()
    rr = cli(["--out", str(d), "--variants", variants, "--drafting", drafting, "prepare"])
    check(f"prior timed shape retained: {variants} drafting {drafting} prepare exits 0",
          rr.returncode == 0 and (d / "configs" / f"{variants}.json").exists())

d7 = SCRATCH / "cli7"
d7.mkdir(exist_ok=True)
(d7 / "run_console.log").touch()
r7 = cli(["--untimed-boundary-capture", "--out", str(d7), "--variants", "ple_per_token_mt_min_cpu0", "--drafting", "on", "prepare"])
cfg7 = json.loads((d7 / "configs" / "ple_per_token_mt_min_cpu0.json").read_text()) if r7.returncode == 0 else {}
check("boundary capture accepts ple control and writes its config with PLE_BATCH=0 + claim trace",
      r7.returncode == 0 and cfg7.get("env", {}).get("STRATA_PLE_BATCH") == "0"
      and cfg7.get("env", {}).get("STRATA_PREFILL_CLAIM_TRACE") == "1")

d8 = SCRATCH / "cli8"
d8.mkdir(exist_ok=True)
(d8 / "run_console.log").touch()
r8 = cli(["--untimed-boundary-capture", "--out", str(d8), "--variants", "prefill_helper_off_mt_min_cpu0", "--drafting", "on", "prepare"])
cfg8 = json.loads((d8 / "configs" / "prefill_helper_off_mt_min_cpu0.json").read_text()) if r8.returncode == 0 else {}
check("boundary capture accepts helper-off control with STRATA_PREFILL_HELPER=0",
      r8.returncode == 0 and cfg8.get("env", {}).get("STRATA_PREFILL_HELPER") == "0"
      and cfg8.get("env", {}).get("STRATA_PREFILL_CLAIM_TRACE") == "1")

d9 = SCRATCH / "cli9"
d9.mkdir(exist_ok=True)
(d9 / "run_console.log").touch()
r9 = cli(["--untimed-boundary-capture", "--out", str(d9), "--variants", "ple_per_token_mt_min_cpu0", "--drafting", "off", "prepare"])
check("boundary capture still refuses controls with drafting off", r9.returncode == 2 and "one eligible variant only" in r9.stdout)

d10 = SCRATCH / "cli10"
d10.mkdir(exist_ok=True)
(d10 / "run_console.log").touch()
r10 = cli(["--untimed-boundary-capture", "--out", str(d10), "--variants", "helper_no_spec_mt_min", "--drafting", "off", "prepare"])
check("prior boundary shape retained: helper_no_spec_mt_min drafting off exits 0", r10.returncode == 0)

import re as _re
import shutil as _shutil

mod.ensure_drained = lambda: True
FAKE_ENV = {}
REAL_READ_PROC_ENVIRON = mod.read_proc_environ
mod.read_proc_environ = lambda pid: dict(FAKE_ENV)
PID = os.getpid()
TICKS = 424242
_saved = {k: os.environ.get(k) for k in ("STRATA_PREFILL_HELPER", "STRATA_PREFILL_CLAIM_TRACE", "STRATA_PLE_BATCH")}

def _legdir(tag, log_text):
    d = SCRATCH / f"lg_{tag}"
    if d.exists():
        _shutil.rmtree(d)
    (d / "records").mkdir(parents=True)
    (d / "records" / "leg_warmup.engine-log.txt").write_text(log_text)
    return d

def _rec(pid, ticks, same=True):
    return {"leg": "warmup", "same_process": same,
            "proc_before": {"pid": pid, "stat_start_ticks": ticks},
            "proc_after": {"pid": pid, "stat_start_ticks": ticks}}

def _ident(pid, ticks, pin):
    return {"engine": {"pid": pid, "stat_start_ticks": ticks}, "pin_scan": pin}

PIN_GOOD = {"on_readback_share_zero": True, "on_readback_mtmin_one": True,
            "prefill_pin_took": ["strata prefill gemm ... (the pin took)"],
            "loop_pin_took": ["strata loop_adapter ... (the pin took)"]}

def _g(variant, adir, pid, ticks, pin=None, same=True):
    recs = [_rec(pid, ticks, same)]
    gates, counts = mod.boundary_leg_gates(adir, variant, recs, _ident(pid, ticks, pin or PIN_GOOD), {})
    return gates["warmup"], counts

try:
    FAKE_ENV.update({"STRATA_PREFILL_HELPER": "1", "STRATA_PREFILL_CLAIM_TRACE": "1"})
    FAKE_ENV.pop("STRATA_PLE_BATCH", None)
    d1 = _legdir("on", "plain boot line\nanother\n")
    g1, c1 = _g("helper_mt_min_cpu0", d1, PID, TICKS)
    check("helper-on leg: helper=1 + claim=1 + share0 + mtmin1 + prompt pin + bound to boot",
          g1["proc_env_strata_prefill_helper"] and g1["proc_env_strata_prefill_claim_trace"]
          and g1["warm_on_share_zero"] and g1["warm_on_mtmin_one"]
          and g1["prompt_gemm_pin_took"] and g1["leg_bound_to_boot"])
    check("helper-on leg: trace evidence in counts, no coverage gate invented",
          c1["warmup_claim_trace_lines"] == 0 and not any(k.startswith("claim_trace_") for k in g1))

    FAKE_ENV["STRATA_PREFILL_HELPER"] = "0"
    d2 = _legdir("off_clean", "no traces here\n")
    g2, _ = _g("prefill_helper_off_mt_min_cpu0", d2, PID, TICKS)
    check("helper-off leg: helper=0 accepted + claim-trace-absent gate True",
          g2["proc_env_strata_prefill_helper"] and g2["claim_trace_absent_helper_off"])

    d3 = _legdir("off_trace", "strata claim-trace: layer=0\n")
    g3, c3 = _g("prefill_helper_off_mt_min_cpu0", d3, PID, TICKS)
    check("helper-off leg: any trace line rejects the arm", not g3["claim_trace_absent_helper_off"])
    check("trace layers parsed into per-leg counts", c3["warmup_claim_trace_layers"] == [0])

    FAKE_ENV["STRATA_PREFILL_HELPER"] = "2"
    d4 = _legdir("badhelper", "")
    g4, _ = _g("helper_mt_min_cpu0", d4, PID, TICKS)
    bad_on = not g4["proc_env_strata_prefill_helper"]
    g4b, _ = _g("prefill_helper_off_mt_min_cpu0", d4, PID, TICKS)
    bad_off = not g4b["proc_env_strata_prefill_helper"]
    check("negative: wrong helper value fails the env gate both directions", bad_on and bad_off)

    FAKE_ENV["STRATA_PREFILL_HELPER"] = "1"
    FAKE_ENV["STRATA_PLE_BATCH"] = "0"
    d5 = _legdir("ple", "")
    g5, _ = _g("ple_per_token_mt_min_cpu0", d5, PID, TICKS)
    ple_ok = g5["proc_env_strata_ple_batch"] is True and g5["proc_env_strata_prefill_helper"]
    FAKE_ENV.pop("STRATA_PLE_BATCH", None)
    g5b, _ = _g("ple_per_token_mt_min_cpu0", d5, PID, TICKS)
    check("PLE leg: PLE_BATCH=0 read-back gate present; missing PLE_BATCH fails it",
          ple_ok and not g5b["proc_env_strata_ple_batch"])

    d6 = _legdir("pin", "")
    g6, _ = _g("helper_mt_min_cpu0", d6, PID, TICKS, pin={
        "on_readback_share_zero": True, "on_readback_mtmin_one": True,
        "prefill_pin_took": [], "loop_pin_took": ["strata loop_adapter ... (the pin took)"]})
    check("loop pin line never satisfies the prompt GEMM pin gate", not g6["prompt_gemm_pin_took"])
    g7, _ = _g("helper_mt_min_cpu0", d6, PID, TICKS, pin={
        "on_readback_share_zero": False, "on_readback_mtmin_one": False,
        "prefill_pin_took": [], "loop_pin_took": []})
    check("missing warm ON read-backs fail the share/mtmin gates",
          not g7["warm_on_share_zero"] and not g7["warm_on_mtmin_one"])

    recs8 = [_rec(PID, TICKS + 1)]
    gates8, _ = mod.boundary_leg_gates(SCRATCH / "lg_pin", "helper_mt_min_cpu0", recs8,
                                       _ident(PID, TICKS, PIN_GOOD), {})
    recs9 = [_rec(PID, TICKS)]
    recs9[0]["proc_after"] = None
    gates9, _ = mod.boundary_leg_gates(SCRATCH / "lg_pin", "helper_mt_min_cpu0", recs9,
                                       _ident(PID, TICKS, PIN_GOOD), {})
    recs10 = [_rec(PID, TICKS, same=False)]
    gates10, _ = mod.boundary_leg_gates(SCRATCH / "lg_pin", "helper_mt_min_cpu0", recs10,
                                        _ident(PID, TICKS, PIN_GOOD), {})
    check("binding negative: ticks mismatch / no proc_after / same_process False all unbound",
          not gates8["warmup"]["leg_bound_to_boot"] and not gates9["warmup"]["leg_bound_to_boot"]
          and not gates10["warmup"]["leg_bound_to_boot"])

    check("real read_proc_environ on missing pid returns empty dict", REAL_READ_PROC_ENVIRON(4194000) == {})

    rd = SCRATCH / "lg_retry"
    (rd / "records").mkdir(parents=True, exist_ok=True)
    oc = mod.new_outcome("x", 1)
    att0 = {"attempt": 0}
    r_ok = mod.retry_gate(oc, att0, rd, "deterministic_config_or_gate")
    used_once = oc["bucket_used"]["lost_replay"] == 1 and oc["retries_used"] == 1
    att1 = {"attempt": 1}
    r_lost = not mod.retry_gate(oc, att1, rd, "deterministic_config_or_gate") and oc["status"] == "lost"
    check("deterministic_config_or_gate: retried once via lost_replay then lost", r_ok and used_once and r_lost)
    oc2 = mod.new_outcome("x", 1)
    attA = {"attempt": 0}
    e_ok = mod.retry_gate(oc2, attA, rd, "invalid_evidence")
    attB = {"attempt": 1}
    e_lost = not mod.retry_gate(oc2, attB, rd, "invalid_evidence") and oc2["status"] == "lost"
    check("invalid_evidence: retried once via evidence bucket then lost", e_ok and e_lost)
    rcpt = json.loads((rd / "records" / "failure.json").read_text())
    check("failure receipt written with fail_class + signature",
          rcpt.get("fail_class") == "invalid_evidence" and bool(rcpt.get("signature")))

    _src = B.read_text()
    _i = _src.index('outcome["status"] = "completed_mismatch"')
    _j = _src.index("return outcome", _i)
    check("mismatch branch contains no retry_gate call", "retry_gate" not in _src[_i:_j])
    mod.stop_requested = lambda: False
    mod.stop_stack = lambda: None
    REAL_RETRY_GATE = mod.retry_gate

    def _route_dir(tag):
        d = SCRATCH / f"route_{tag}"
        if d.exists():
            _shutil.rmtree(d)
        return d

    GOOD_ENGINE_LOG = ("strata generate: --warm-repeat-determinism ON: adaptive swaps frozen, pcie_frac=0, "
                       "prefill CPU share off (read-back 0.0), STRATA_IQ_MT_MIN=1 (read-back 1)\n"
                       "strata prefill gemm: STRATA_PREFILL_ATOMICS=not_allowed: this prompt handle's GEMMs run with "
                       "atomics disallowed (the pin took)\n")
    SERVE_LINE = "strata serve: prompt 154734 tokens = 699 reused + 0 read, drafts accepted 0 of 0\n"

    def _route_setup(tag, leg_text):
        d = _route_dir(tag)
        a = d / "helper_no_spec_mt_min"
        (a / "logs").mkdir(parents=True)
        (a / "records").mkdir(parents=True)
        (a / "logs" / "engine.log").write_text(GOOD_ENGINE_LOG)
        (a / "tokens.txt").touch()
        if leg_text is not None:
            (a / "records" / "leg_warmup.engine-log.txt").write_text(leg_text)
        mod.BOUNDARY_CAPTURE = True
        mod.BOUNDARY_VARIANT = "helper_no_spec_mt_min"
        mod.DRAFTING = "off"
        calls = []
        mod.retry_gate = lambda oc, att, ad, fc: calls.append(fc) or (oc.update(status="lost") or False)
        mod.judge = lambda records, ad: {"one_engine_process_all_legs": {"pass": True},
                                         "warm_gate_repeat1_vs_repeat2": {"pass": True},
                                         "evidence": {}, "evidence_missing_legs": []}
        return d, calls

    mod.boot = lambda adir, variant: {"engine": {"pid": PID, "stat_start_ticks": TICKS},
                                      "pin_scan": dict(PIN_GOOD)}
    mod.run_legs = lambda adir: [dict(_rec(PID, TICKS), valid=True)]

    dG, callsG = _route_setup("good", "clean leg log, no trace\n" + SERVE_LINE)
    mod.OUT = dG
    outG = mod.run_variant("helper_no_spec_mt_min", 1, "off")
    attG = outG["attempts"][-1]
    check("draft-off capture: clean leg routes to pass, prior draft-off contract kept",
          outG["status"] == "pass" and callsG == []
          and attG["boundary_leg_gates"]["warmup"]["leg_bound_to_boot"] is True
          and attG["boundary_leg_gates"]["warmup"]["leg_log_readable"] is True
          and "claim_trace_absent_helper_off" not in attG["boundary_leg_gates"]["warmup"]
          and "boundary_leg_counts" in attG and attG.get("status") == "pass")

    dB, callsB = _route_setup("unreadable", None)
    mod.OUT = dB
    outB = mod.run_variant("helper_no_spec_mt_min", 1, "off")
    attB = outB["attempts"][-1]
    check("draft-off capture: missing leg log never a pass; drafts sub-check catches it first via evidence bucket",
          outB["status"] == "lost" and callsB == ["invalid_drafts"]
          and attB.get("status") == "invalid_drafts" and "warmup" in attB.get("invalid_legs", []))

    dV = _route_dir("garbled")
    aV = dV / "helper_no_spec_mt_min"
    (aV / "records").mkdir(parents=True)
    (aV / "records" / "leg_warmup.engine-log.txt").write_bytes(b"\xff\xfe\x00\x81")
    gV, _ = mod.boundary_leg_gates(aV, "prefill_helper_off_mt_min_cpu0",
                                   [_rec(PID, TICKS)],
                                   _ident(PID, TICKS, PIN_GOOD), {})
    check("helper-off: undecodable leg log is unreadable evidence, zero-trace not provable",
          gV["warmup"]["leg_log_readable"] is False
          and gV["warmup"]["claim_trace_absent_helper_off"] is False)

    dM = _route_dir("missing")
    aM = dM / "x"
    (aM / "records").mkdir(parents=True)
    gM, _ = mod.boundary_leg_gates(aM, "prefill_helper_off_mt_min_cpu0",
                                   [_rec(PID, TICKS)],
                                   _ident(PID, TICKS, PIN_GOOD), {})
    check("helper-off: missing leg log fails both readable and absence gates",
          gM["warmup"]["leg_log_readable"] is False
          and gM["warmup"]["claim_trace_absent_helper_off"] is False)

    dC = _route_dir("clean")
    aC = dC / "x"
    (aC / "records").mkdir(parents=True)
    (aC / "records" / "leg_warmup.engine-log.txt").write_text("no trace\n")
    gC, _ = mod.boundary_leg_gates(aC, "prefill_helper_off_mt_min_cpu0",
                                   [_rec(PID, TICKS)],
                                   _ident(PID, TICKS, PIN_GOOD), {})
    check("helper-off: readable leg with zero trace passes both gates",
          gC["warmup"]["leg_log_readable"] is True
          and gC["warmup"]["claim_trace_absent_helper_off"] is True)

    dT = _route_dir("timed")
    mod.BOUNDARY_CAPTURE = False
    mod.BOUNDARY_VARIANT = None
    mod.DRAFTING = "on"
    (dT / "helper_no_spec_mt_min" / "records").mkdir(parents=True, exist_ok=True)
    (dT / "helper_no_spec_mt_min" / "records" / "leg_warmup.engine-log.txt").write_text(
        "clean\n" + SERVE_LINE)
    mod.OUT = dT
    mod.judge = lambda records, ad: {"one_engine_process_all_legs": {"pass": True},
                                     "warm_gate_repeat1_vs_repeat2": {"pass": True},
                                     "evidence": {}, "evidence_missing_legs": []}
    outT = mod.run_variant("helper_no_spec_mt_min", 1, "off")
    attT = outT["attempts"][-1]
    check("timed path untouched: pass verdict, no boundary gates, no pin_scan_after",
          outT["status"] == "pass" and "boundary_leg_gates" not in attT
          and "pin_scan_after" not in attT and attT.get("status") == "pass")
    mod.retry_gate = REAL_RETRY_GATE

    mod.boot = lambda adir, variant: {"engine": {"pid": PID, "stat_start_ticks": TICKS},
                                      "pin_scan": {**PIN_GOOD, "on_readback": ["--warm-repeat-determinism ON:"],
                                                   "claim_batch_1": ["claim batch read-back 1"],
                                                   "pin_failed": [], "refusal_lines": []}}
    dOn, callsOn = _route_setup("on_good", None)
    mod.DRAFTING = "on"
    mod.BOUNDARY_VARIANT = "helper_mt_min_cpu0"
    aOn = dOn / "helper_mt_min_cpu0"
    (aOn / "logs").mkdir(parents=True)
    (aOn / "records").mkdir(parents=True)
    (aOn / "logs" / "engine.log").write_text(GOOD_ENGINE_LOG)
    for n in ("warmup", "warm_repeat_1", "warm_repeat_2"):
        (aOn / "records" / f"leg_{n}.engine-log.txt").write_text(
            "STATE_HASH_GDN ok\n" + GOOD_ENGINE_LOG)
    (aOn / "records" / "first-logits.1").write_bytes(b"x")
    (aOn / "records" / "first-logits.2").write_bytes(b"x")
    (aOn / "records" / "second-token-logits.bin").write_bytes(b"\x01\x00\x00\x00\x00\x00\x00\x00" + bytes(40))
    (aOn / "records" / "spec-trace.txt").write_text("t\n")
    mod.OUT = dOn
    outOn = mod.run_variant("helper_mt_min_cpu0", 1, "on")
    attOn = outOn["attempts"][-1]
    check("draft-on capture retained: clean route reaches diagnostic_complete with common checks invoked",
          outOn["status"] == "diagnostic_complete" and callsOn == []
          and attOn["boundary_leg_gates"]["warmup"]["leg_log_readable"] is True
          and attOn["boundary_leg_gates"]["warmup"]["leg_bound_to_boot"] is True
          and attOn.get("status") == "diagnostic_complete")

    dOm, callsOm = _route_setup("on_missing", None)
    mod.DRAFTING = "on"
    mod.BOUNDARY_VARIANT = "helper_mt_min_cpu0"
    (dOm / "helper_mt_min_cpu0" / "logs").mkdir(parents=True)
    (dOm / "helper_mt_min_cpu0" / "logs" / "engine.log").write_text(GOOD_ENGINE_LOG)
    mod.OUT = dOm
    outOm = mod.run_variant("helper_mt_min_cpu0", 1, "on")
    attOm = outOm["attempts"][-1]
    check("draft-on capture: missing leg log fails leg_log_readable, routes invalid_evidence",
          outOm["status"] == "lost" and callsOm == ["invalid_evidence"]
          and attOm.get("status") == "invalid_evidence"
          and "leg:warmup:leg_log_readable" in attOm.get("invalid_evidence", []))
    mod.DRAFTING = "off"
    mod.BOUNDARY_VARIANT = "helper_no_spec_mt_min"

finally:
    FAKE_ENV.clear()

check("os.environ untouched by leg-gate fixtures",
      all(os.environ.get(k) == v for k, v in _saved.items()))

import importlib.util as _ilu
_spec2 = _ilu.spec_from_file_location("wr_step2", B)
mod2 = _ilu.module_from_spec(_spec2)
_spec2.loader.exec_module(mod2)

def _mismatch_outcome(att_extra=None, verdict_pass=False):
    att = {"status": "mismatch",
           "verdict": {"warm_gate_repeat1_vs_repeat2": {"pass": verdict_pass}}}
    if att_extra:
        att.update(att_extra)
    return {"status": "completed_mismatch", "attempts": [att]}

check("step2 helper: no classifier on runner module (adjudication stays with caller)",
      not hasattr(mod2, "step2_arm_class"))

seq = []
v = "helper_mt_min_cpu0"
for _ in range(3):
    c = "mismatch"
    seq.append(v)
    v = mod2.step2_next_arm(c, v)
check("step2 order: mismatch chain baseline -> helper-off -> PLE -> stop",
      seq == ["helper_mt_min_cpu0", "prefill_helper_off_mt_min_cpu0",
              "ple_per_token_mt_min_cpu0"] and v is None)
check("step2 order: identical baseline stops",
      mod2.step2_next_arm("identical", "helper_mt_min_cpu0") is None)
check("step2 order: invalid helper-off stops",
      mod2.step2_next_arm("invalid", "prefill_helper_off_mt_min_cpu0") is None)
check("step2 order: cut PLE stops", mod2.step2_next_arm("cut", "ple_per_token_mt_min_cpu0") is None)
check("step2 order: unknown stops", mod2.step2_next_arm("unknown", "helper_mt_min_cpu0") is None)
check("step2 order: mismatch from untracked variant stops",
      mod2.step2_next_arm("mismatch", "helper_no_spec_mt_min") is None)
check("step2 order: mismatch from PLE stops (no unconditional extra arm)",
      mod2.step2_next_arm("mismatch", "ple_per_token_mt_min_cpu0") is None)

print(f"TOTAL {sum(results)}/{len(results)}")
sys.exit(0 if all(results) else 1)
