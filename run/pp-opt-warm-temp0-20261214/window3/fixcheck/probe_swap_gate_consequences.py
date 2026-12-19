import importlib.util, json
from pathlib import Path

MOD = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/run_warm_temp0_ladder.boundary_candidate.py")
SCRATCH = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/fixcheck/swapgate_probe")

spec = importlib.util.spec_from_file_location("wl_probe2", MOD)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

engine = {"pid": 4242, "stat_start_ticks": 999}
ident = {"engine": engine, "pin_scan": {}, "expected_vram_cards": ["card0"]}
proc = {"pid": 4242, "stat_start_ticks": 999}
peaks = {"bound": {"pid": 4242, "stat_start_ticks": 999}, "max_rss_mib": 19000,
         "min_avail_mib": 42000, "max_swap_used_mib": 0, "max_vram_mib": {"card0": 1}}
rec = {"leg": "warmup", "same_process": True, "proc_before": proc, "proc_after": proc,
       "mem_peaks": peaks}

gates, counts = mod.boundary_leg_gates(SCRATCH, "helper_mt_min_cpu0", [rec], ident, {})
g = gates["warmup"]
print("healthy leg: all gates true ->", all(g.values()), "| failing:", [k for k, v in g.items() if not v])

try:
    g["mem_peak_max_swap_zero"]
    print("test-file pointer B18_mem_peaks_numeric_on_healthy_leg: gate present, check still passes")
except KeyError:
    print("test-file pointer B18_mem_peaks_numeric_on_healthy_leg: KeyError on mem_peak_max_swap_zero")

swap_rec = dict(rec, mem_peaks=dict(peaks, max_swap_used_mib=7930))
g2, c2 = mod.boundary_leg_gates(SCRATCH, "helper_mt_min_cpu0", [swap_rec], ident, {})
print("leg with 7930 MiB machine-wide swap: all gates true ->", all(g2["warmup"].values()),
      "| peak recorded:", c2["warmup_mem_peaks"]["max_swap_used_mib"])
