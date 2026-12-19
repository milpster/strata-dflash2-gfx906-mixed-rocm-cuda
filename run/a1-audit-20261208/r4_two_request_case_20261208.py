#!/usr/bin/env python3
"""Follow-up: 2-request record against a 2-completion log (fixture fix for the probe's
last case, whose slice still carried a third done line). CPU only."""
import json, os, shutil, subprocess, sys
ROOT = "/mnt/srcds/Strata"
GATE = ROOT + "/bench/fault-va/speed_window_leg_gate.py"
P = ROOT + "/run/a1-audit-20261208/probes-r1r4-20261208"
os.makedirs(P, exist_ok=True)
blog = P + "/two.log"
prefix = b"pre\n"
open(blog, "wb").write(prefix + b"[strata] done: a\n[strata] done: b\n")
rec = P + "/rec-two-clean.json"
json.dump({"arm": "cmp-prev", "leg": "p1-pp80k", "requests": [{}, {}]}, open(rec, "w"))
g = subprocess.run([sys.executable, GATE, "--record", rec, "--blog", blog, "--bs",
                    str(len(prefix)), "--be", str(os.path.getsize(blog))],
                   capture_output=True, text=True)
print("rc=%d marker=%s tb=%s" % (g.returncode, os.path.exists(rec + ".INVALID"),
                                 "Traceback" in g.stdout + g.stderr))
print((g.stdout + g.stderr).strip())
# marker content of a schema-invalid case, for the record
inv = P + "/rec-s.json.INVALID"
print("marker rec-s:", open(inv).read().strip())
