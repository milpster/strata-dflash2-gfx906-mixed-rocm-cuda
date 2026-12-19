import importlib.util
import subprocess
from pathlib import Path

W = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3")
REPO = Path("/mnt/srcds/Strata")
REL = "run/pp-opt-warm-temp0-20261214/window3/run_warm_temp0_ladder.boundary_candidate.py"
WORK = W / "scratch_job5" / "mb"
WORK.mkdir(parents=True, exist_ok=True)

def load_from_git(commit, tag):
    src = subprocess.run(["git", "-C", str(REPO), "cat-file", "-p", f"{commit}:{REL}"],
                         capture_output=True, text=True, check=True).stdout
    p = WORK / f"runner_{tag}.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location(f"m_{tag}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

old = load_from_git("e20e7c4b9d", "job4")
new = load_from_git("HEAD", "job5")

def carriers(path):
    t = path.read_bytes().replace(b"\x00", b"").decode(errors="replace")
    lines = t.splitlines()
    starts = [l for l in lines if "engine started:" in l]
    a = [l for l in lines if l.startswith("strata generate: layer split across 2 GPUs")]
    d = [l for l in lines if l.startswith("strata generate: layer split: CUDA0 loads the dense weights")]
    return starts, a, d

def report(tag, path):
    starts, _, _ = carriers(path)
    print(f"--- {tag}: {path.name} ({len(starts)} started lines) ---")
    for name, m in (("job4 whole-log", old), ("job5 last-boot", new)):
        pin = m.pin_scan(path)
        r = m.step2_claim_range(pin, starts)
        print(f"    {name:16s} across={len(pin['split_across_lines']):2d} dense={len(pin['split_dense_lines']):2d}"
              f" known={r['known']!s:5s} range={(r['lo'], r['hi'])} | {r['reason'][:64]}")

live3 = W / "live_3/helper_no_spec_mt_min/logs/engine.log"
report("real 9-boot log, older engine without dense carrier", live3)

real = W / "live_5/helper_no_spec_mt_min/logs/engine.log"
raw = real.read_bytes()
doubled = WORK / "live_5_doubled_respawn.log"
doubled.write_bytes(raw + raw)
report("real 1-boot log doubled (a supervisor respawn)", doubled)

single = WORK / "live_5_single.log"
single.write_bytes(raw)
report("the same real log, single boot (control)", single)
