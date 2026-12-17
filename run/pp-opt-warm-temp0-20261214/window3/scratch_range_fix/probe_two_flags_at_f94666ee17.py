import importlib.util, json, io, types
from pathlib import Path

W3 = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3")
RUNNER = W3 / "scratch_range_fix/runner_at_f94666ee17.py"
LOG = W3 / "step2_sequence_20261215_2/helper_mt_min_cpu0_retry/logs/engine.log"
ADR = W3 / "scratch_range_fix/probe_attempt"
PID = 424242
TICKS = 777

spec = importlib.util.spec_from_file_location("probe_old", RUNNER)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

lines = LOG.read_bytes().replace(b"\x00", b"").decode().splitlines()
excerpt = [lines[n - 1] for n in (11, 19, 24, 26, 29, 54, 55)]
excerpt_log = W3 / "scratch_range_fix/probe_excerpt.log"
excerpt_log.write_text("".join(x + "\n" for x in excerpt))

pin = m.pin_scan(excerpt_log)
pin.update({"on_readback": ["--warm-repeat-determinism ON:"],
            "on_readback_share_zero": True, "on_readback_mtmin_one": True,
            "prefill_pin_took": ["p"], "loop_pin_took": ["l"],
            "claim_batch_1": ["claim batch read-back 1"],
            "tuned_solution_lines": ["t"], "pin_failed": [], "refusal_lines": []})
started = "strata --serve --gpu 0,1 --layer-split 30"
rng = m.step2_claim_range(pin, [started])
print("reader at f94666ee17 on verbatim excerpt:", json.dumps({k: rng[k] for k in ("known", "lo", "hi", "reason")}))
print("CUDA0 dense carriers in pin:", len([x for x in pin["split_dense_lines"] if "loads the dense weights" in x and "CUDA0" in x]))

def boot_probe(tag, sequence):
    if ADR.exists():
        import shutil
        shutil.rmtree(ADR)
    (ADR / "logs").mkdir(parents=True)
    (ADR / "records").mkdir()
    (ADR / "logs/engine.log").write_text("".join(x + "\n" for x in excerpt))
    b = importlib.util.spec_from_file_location("probe_boot_" + tag, RUNNER)
    mod = importlib.util.module_from_spec(b)
    b.loader.exec_module(mod)
    mod.STEP2_SEQUENCE = sequence
    mod.wait_health = lambda t: (t == 900, "offline stub")
    mod.engine_pid = lambda: PID
    mod.server_pid = lambda: None
    mod.proc_sha_and_ticks = lambda pid: {"sha256": mod.ENGINE_SHA, "exe": str(mod.ENGINE.resolve())}
    def fake_open(path, *a):
        s = str(path)
        if s == "/proc/%d/environ" % PID:
            return io.BytesIO(b"STRATA_POOL_SCAN_RESIST=0\0STRATA_PREFILL_ATOMICS=not_allowed\0"
                              b"HSA_OVERRIDE_GFX_VERSION=9.0.6\0STRATA_LOG_TOKENS=stub\0"
                              b"LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib")
        if s == "/proc/%d/maps" % PID:
            return io.StringIO(str(mod.ROCBLAS.parent))
        return open(path, *a)
    mod.open = fake_open
    mod.sha256_file = lambda p: mod.HELPER_SHA
    mod.variant_gates = lambda *a: []
    mod.http_get = lambda *a: (200, "offline stub")
    mod.pin_scan = lambda p: pin
    mod.log = lambda *a: None
    mod.subprocess.DEVNULL = None
    mod.subprocess.run = lambda *a, **k: types.SimpleNamespace(stdout="[strata] engine started: %s\n" % started)
    try:
        mod.boot(ADR, "helper_mt_min_cpu0")
        return "boot returned (no refusal)"
    except mod.BootFailed as e:
        return "BootFailed: " + str(e)[:160]

print("flag --step2-sequence (STEP2_SEQUENCE=True):", boot_probe("seq", True))
print("flag --require-trace-coverage (STEP2_SEQUENCE=False):", boot_probe("cov", False))

gate_mod = importlib.util.spec_from_file_location("probe_gate", RUNNER)
g = importlib.util.module_from_spec(gate_mod)
gate_mod.loader.exec_module(g)
rec = {"leg": "warmup", "same_process": True,
       "proc_before": {"pid": PID, "stat_start_ticks": TICKS},
       "proc_after": {"pid": PID, "stat_start_ticks": TICKS}}
ident = {"engine": {"pid": PID, "stat_start_ticks": TICKS}, "pin_scan": pin,
         "started_lines": [started]}
gd = ADR
(gd / "records").mkdir(parents=True, exist_ok=True)
(gd / "records/leg_warmup.engine-log.txt").write_text("strata claim-trace: layer=0 tok=1 pairs=1 rows=1 sel=1 cand=[0/c1/r0/h0/s1/x0]\n")
for label, seq_cov, single in (("sequence path (STEP2_TRACE_COVERAGE=True)", True, False),
                               ("single-arm path (SINGLE_ARM_TRACE_COVERAGE=True)", False, True)):
    g.STEP2_TRACE_COVERAGE = seq_cov
    if hasattr(g, "SINGLE_ARM_TRACE_COVERAGE"):
        g.SINGLE_ARM_TRACE_COVERAGE = single
    gates, counts = g.boundary_leg_gates(gd, "helper_mt_min_cpu0", [rec], ident, {})
    gate = gates["warmup"]
    print(label, "-> claim_range_known:", gate.get("step2_claim_range_known"),
          "trace_layers_complete:", gate.get("step2_trace_layers_complete"),
          "expected:", counts.get("warmup_claim_trace_expected_layers"))
