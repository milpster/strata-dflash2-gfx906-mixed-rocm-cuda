import importlib.util, json, subprocess, sys
from pathlib import Path

MOD = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/run_warm_temp0_ladder.boundary_candidate.py")
SCRATCH = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/fixcheck/swapgate_probe")

spec = importlib.util.spec_from_file_location("warm_ladder_probe", MOD)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

(SCRATCH / "records").mkdir(parents=True, exist_ok=True)
(SCRATCH / "records" / "leg_warmup.engine-log.txt").write_text("")

engine = {"pid": 4242, "stat_start_ticks": 999}
identity = {"engine": engine, "pin_scan": {}, "expected_vram_cards": ["card0"]}
proc = {"pid": 4242, "stat_start_ticks": 999}
peaks = {"bound": {"pid": 4242, "stat_start_ticks": 999},
         "max_rss_mib": 9000, "min_avail_mib": 50000,
         "max_swap_used_mib": 7930, "max_vram_mib": {"card0": 100}}
rec = {"leg": "warmup", "same_process": True, "proc_before": proc,
       "proc_after": proc, "mem_peaks": peaks}

gates, counts = mod.boundary_leg_gates(SCRATCH, "helper_mt_min_cpu0", [rec], identity, {})
g = gates["warmup"]

print(json.dumps({
    "gate_keys": list(g.keys()),
    "swap_zero_gate_present": "mem_peak_max_swap_zero" in g,
    "swap_numeric_gate": g.get("mem_peak_max_swap_used_mib_numeric"),
    "counts_swap_peak_still_recorded": counts["warmup_mem_peaks"]["max_swap_used_mib"],
    "counts_peak_keys": sorted(counts["warmup_mem_peaks"].keys()),
}, indent=1))

p = subprocess.run([sys.executable, str(MOD)], capture_output=True, text=True, timeout=120)
print("no-arg exit code:", p.returncode)
print("usage printed:", "usage: run_warm_temp0_ladder.py" in p.stdout)
print("stop-hint printed:", "STOP to end the ladder" in p.stdout)
print("stdout:", p.stdout.strip().replace("\n", " | "))
if p.stderr.strip():
    print("stderr:", p.stderr.strip())
