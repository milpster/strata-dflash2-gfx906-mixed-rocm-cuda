import importlib.util
from pathlib import Path
W = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3")
spec = importlib.util.spec_from_file_location("dbg_real", W / "run_warm_temp0_ladder.boundary_candidate.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
log = W / "step2_sequence_20261215_2/helper_mt_min_cpu0_retry/logs/engine.log"
pin = m.pin_scan(log)
started = [ln for ln in log.read_bytes().replace(b"\x00", b"").decode().splitlines()
           if ln.startswith("strata --serve") or "engine started:" in ln]
print("started line found:", bool(started))
r = m.step2_claim_range(pin, started or ["strata --serve --gpu 0,1 --layer-split 30"])
print("known:", r["known"], "lo:", r["lo"], "hi:", r["hi"], "reason:", r["reason"])
print("source count:", len(r["source"]))
for ln in r["source"]:
    print("  ", ln)
