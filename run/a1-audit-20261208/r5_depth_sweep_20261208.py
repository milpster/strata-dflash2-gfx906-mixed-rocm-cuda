#!/usr/bin/env python3
"""r5_depth_sweep_20261208.py - where a deeply nested record stops being handled by the R5 guard."""
import json, os, subprocess, sys
CASE = "/mnt/srcds/Strata/run/a1-audit-20261208/r5-probe-cases"
GATE = "/mnt/srcds/Strata/run/a1-audit-20261208/r5-snapshot/bench/fault-va/speed_window_leg_gate.py"
LOG = os.path.join(CASE, "two-done.log")
def run(tag, payload):
    p = os.path.join(CASE, tag + ".json")
    for s in ("", ".INVALID"):
        try: os.remove(p + s)
        except FileNotFoundError: pass
    open(p, "w").write(payload)
    g = subprocess.run([sys.executable, GATE, "--record", p, "--blog", LOG, "--bs", "0",
                        "--be", str(os.path.getsize(LOG))], capture_output=True, text=True)
    blob = g.stdout + g.stderr
    print("%-18s rc=%d marker=%s traceback=%s last=%r" % (
        tag, g.returncode, os.path.exists(p + ".INVALID"), "Traceback" in blob,
        (blob.strip().splitlines() or [""])[-1][:110]))
run("int-number", "7")
run("depth-100", "[" * 100 + "]" * 100)
run("depth-500", "[" * 500 + "]" * 500)
run("depth-900", "[" * 900 + "]" * 900)
run("depth-1100", "[" * 1100 + "]" * 1100)
run("bom-object", "\ufeff" + json.dumps({"requests": []}))
