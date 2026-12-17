import importlib.util, json
from pathlib import Path
W = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3")
spec = importlib.util.spec_from_file_location("dbg_reader", W / "run_warm_temp0_ladder.boundary_candidate.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
log = W / "step2_sequence_20261215_2/helper_mt_min_cpu0_retry/logs/engine.log"
lines = log.read_bytes().replace(b"\x00", b"").decode().splitlines()
excerpt = [lines[n-1] for n in (11, 19, 24, 26, 29, 54, 55)]
tmp = W / "scratch_range_fix/engine_excerpt.log"
tmp.write_text("".join(ln + "\n" for ln in excerpt))
pin = m.pin_scan(tmp)
print(json.dumps({k: v for k, v in pin.items() if k.startswith("split")}, indent=1))
print(json.dumps(m.step2_claim_range(pin, ["strata --serve --gpu 0,1 --layer-split 30"]), indent=1))
