#!/usr/bin/env python3
# f5_stdout_probe_20261208.py - does the real engine's serve path ever write
# the end-of-run summary (window sizes / spec cost table) to stdout?
# One boot (the f5-arm-spec4 config, reserve 1024), one short GEN, then QUIT;
# every stdout line is captured with its phase (pre-DONE / post-DONE /
# post-QUIT). Decides where the F5 readout actually lives.
import json, os, subprocess, sys, time, pathlib

ROOT = "/mnt/srcds/Strata"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import importlib.util
spec = importlib.util.spec_from_file_location("qq", f"{ROOT}/tools/quant_quality.py")
qq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qq)

cfg = json.load(open("bench/fault-va/out/f5-s0spine-configs/f5-arm-spec4.json"))
st = json.load(open("data/quant_quality/v1/set.ids.json"))
seg_tokens = st["seg_tokens"]
args = qq.engine_args(cfg, None, seg_tokens)

env = dict(os.environ)
env.update(cfg.get("env", {}))
env["LD_LIBRARY_PATH"] = ":".join(cfg.get("lib_dirs", []) + [env.get("LD_LIBRARY_PATH", "")])

out = pathlib.Path("bench/fault-va/out/f5-s0spine-arms/diag/stdout-probe")
out.mkdir(parents=True, exist_ok=True)
errf = open(out / "stderr.txt", "w")
print("engine:", " ".join(args[:6]), "...", flush=True)
p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                      stderr=errf, text=True, cwd=cfg.get("cwd"), env=env, bufsize=1)

def drain_until(marker, phase, timeout=1800):
    lines, t0 = [], time.time()
    while time.time() - t0 < timeout:
        line = p.stdout.readline()
        if not line:
            lines.append(f"<<EOF at {phase}>>")
            break
        lines.append(line.rstrip("\n"))
        if line.startswith(marker):
            return lines, True
    return lines, False

ready, ok = drain_until("READY", "pre-ready")
(out / "stdout.pre.txt").write_text("\n".join(ready))
if not ok:
    print("NO READY; tail of pre lines:", ready[-5:], flush=True)
    p.kill(); sys.exit(1)
print(f"READY after {len(ready)} lines", flush=True)

ids = ",".join(map(str, st["segments"][0]["ids"][:16]))
p.stdin.write("GEN 1 " + ids + "\n"); p.stdin.flush()
gen_lines, done = drain_until("DONE", "in-gen")
(out / "stdout.gen.txt").write_text("\n".join(gen_lines))
print(f"GEN phase: {len(gen_lines)} lines, DONE seen: {done}", flush=True)

# post-DONE, pre-QUIT: does anything arrive?
time.sleep(2.0)
p.stdin.write("QUIT\n"); p.stdin.flush()
try:
    p.wait(timeout=600)
except subprocess.TimeoutExpired:
    p.kill(); p.wait()
tail = p.stdout.read()
(out / "stdout.postquit.txt").write_text(tail)
print(f"post-QUIT stdout bytes: {len(tail)}", flush=True)
if tail:
    print("--- post-QUIT stdout:", flush=True)
    print(tail[:2000], flush=True)
print(f"probe done; engine exit code: {p.returncode}", flush=True)