import importlib.util
import shutil
from pathlib import Path

W = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3")
spec = importlib.util.spec_from_file_location(
    "lb", W / "run_warm_temp0_ladder.boundary_candidate.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

scratch = W / "scratch_job5" / "lb"
shutil.rmtree(scratch, ignore_errors=True)
scratch.mkdir(parents=True)

excerpt = (W / "scratch_range_fix" / "engine_excerpt.log").read_text().splitlines()
started = "[strata] 2026-12-14 19:10:38 engine started: /x/strata --serve --gpu 0,1 --layer-split 30"

def boot(n):
    return [started] + excerpt

def scan(lines, tag):
    p = scratch / tag
    p.write_text("\n".join(lines) + "\n")
    return m.pin_scan(p)

one = scan(boot(1), "one.log")
print("one boot      :", one["split_across_lines"].__len__(), one["split_dense_lines"].__len__()),
r1 = m.step2_claim_range(one, [started])
print("  range       :", r1["known"], r1["lo"], r1["hi"], "|", r1["reason"])

two = scan(boot(2), "two.log")
print("two boots     :", len(two["split_across_lines"]), len(two["split_dense_lines"]))
r2 = m.step2_claim_range(two, [started, started])
print("  range       :", r2["known"], r2["lo"], r2["hi"], "|", r2["reason"])

nodense_last = [started] + excerpt + [started] + [l for l in excerpt if "dense weights" not in l]
nd = scan(nodense_last, "nodense.log")
rnd = m.step2_claim_range(nd, [started, started])
print("last no dense :", rnd["known"], "|", rnd["reason"])

bad_last = [started] + excerpt + [started] + excerpt + ["strata generate: layer split: CUDA0 runs layers 0-28"]
bl = scan(bad_last, "badlast.log")
rbl = m.step2_claim_range(bl, [started, started])
print("last disagree :", rbl["known"], "|", rbl["reason"])

real = W / "live_3" / "helper_no_spec_mt_min" / "logs" / "engine.log"
rp = m.pin_scan(real)
rr = m.step2_claim_range(rp, [started])
starts = [l for l in real.read_bytes().replace(b"\x00", b"").decode(errors="replace").splitlines() if "engine started:" in l]
print("real live_3   : starts", len(starts), "across", len(rp["split_across_lines"]), "dense", len(rp["split_dense_lines"]))
print("  range       :", rr["known"], "|", rr["reason"])
