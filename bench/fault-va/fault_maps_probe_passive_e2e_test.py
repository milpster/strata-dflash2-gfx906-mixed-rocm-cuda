#!/usr/bin/env python3
"""End-to-end capture test: feed the sampler a synthetic engine stderr log and a fake pid, and
check that a capture doc and a ring dump are produced and classified correctly.
No engine, no GPU: the log is a temp file and the pid is this test process."""
import gzip
import importlib.util
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("passive", os.path.join(HERE, "fault_maps_probe_passive.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

tmp = tempfile.mkdtemp(prefix="sampler-e2e-")
elog = os.path.join(tmp, "engine.log")
open(elog, "w").write("boot ok\n")     # pre-existing content the sampler must NOT replay

class A(object):
    out_dir = tmp
    interval = 0.5
    flush_s = 5.0
    watch_s = 0.5
    ring = 240
    ring_dump = 60
    samples_log_mb = 16.0
    sampler_log_mb = 4.0
    min_free_mb = 1.0
    duration_s = 0
    selftest_reattach = False
    start = False
    discover_only = False

s = m.Sampler(A())
s.prepare()
s.log_path = elog
s.log_off = os.path.getsize(elog)      # as attach() does: skip old content
s.pid = os.getpid()
s.how = "test"
s.gen = 9

# a real-looking maps snapshot of THIS process, so classification has substance
blob = m.read_maps(os.getpid())
rows = m.parse_maps(blob)
assert rows, "no maps for the test pid"
s.ring = [(time.time() - 1.0 + i * 0.1, os.getpid(), rows) for i in range(5)]

FAULT = ("Memory access fault by GPU node-0 (Agent handle: 0x1) on address 0x%x. "
         "Reason: Page not present or supervisor privilege.\n")

fails = []
def check(name, cond, extra=""):
    print(("PASS  %s" if cond else "FAIL  %s " + str(extra)) % name)
    if not cond:
        fails.append(name)

# --- case A: address inside a real VMA of this process (STABLE) --------------
target = None
for r in rows:
    if (r["end"] - r["start"]) >= 4096 and r["perms"].startswith("r"):
        target = r["start"] + 0x100
        break
assert target is not None
with open(elog, "a") as fh:
    fh.write((FAULT % target).replace("\n", "\0\n"))   # null bytes, as the real elog has
faults = s._read_new_faults()
check("one fault parsed", len(faults) == 1, faults)
check("node parsed", faults and faults[0][0] == 0, faults)
check("addr parsed", faults and faults[0][1] == target, faults)
for node, addr, line in faults:
    s.capture(node, addr, line)
caps = sorted((f for f in os.listdir(tmp) if f.startswith("capture-")),
                  key=lambda f: os.path.getmtime(os.path.join(tmp, f)))
check("capture doc written", len(caps) == 1, caps)
if caps:
    text = open(os.path.join(tmp, caps[0])).read()
    check("classification STABLE", "STABLE" in text, text[:200])
    check("no null bytes leaked", "\0" not in text)
    check("vma range reported", "VMA range" in text)
rings = sorted((f for f in os.listdir(tmp) if f.startswith("ring-")),
                  key=lambda f: os.path.getmtime(os.path.join(tmp, f)))
check("ring dump written", len(rings) == 1, rings)
if rings:
    with gzip.open(os.path.join(tmp, rings[0]), "rt") as fh:
        d = json.load(fh)
    check("ring dump has snapshots", len(d["captures"]) == 5, len(d["captures"]))
check("ring cleared after capture", s.ring == [], len(s.ring))
check("pid cleared for re-attach", s.pid is None)

# --- case B: an address in no VMA (NONE) -------------------------------------
s.pid = os.getpid()
s.ring = [(time.time(), os.getpid(), rows)]
s.capture(1, 0x10, "Memory access fault by GPU node-1 on address 0x10.")
caps = sorted((f for f in os.listdir(tmp) if f.startswith("capture-")),
                  key=lambda f: os.path.getmtime(os.path.join(tmp, f)))
latest = os.path.join(tmp, caps[-1])
check("NONE classified", "NO SAMPLED VMA" in open(latest).read())

# --- case C: generation jump with no address --------------------------------
s.capture(None, None, "generation jump 9 -> 10")
caps = sorted((f for f in os.listdir(tmp) if f.startswith("capture-")),
                  key=lambda f: os.path.getmtime(os.path.join(tmp, f)))
check("jump capture written", len(caps) == 3, len(caps))
check("jump marked no-address", "no address to classify" in open(os.path.join(tmp, caps[-1])).read())

# --- case D: bounded footprint: rotation keeps two files --------------------
from importlib import reload
rl_path = os.path.join(tmp, "rot.log")
rl = m.RotatingLog(rl_path, 2048)
for i in range(400):
    rl.write("line %04d padding padding padding padding\n" % i)
rl.close()
sizes = [os.path.getsize(p) for p in (rl_path, rl_path + ".1") if os.path.exists(p)]
check("rotation bounded to two files", len(sizes) == 2, sizes)
check("rotation kept under cap+one line", max(sizes) <= 2048 + 64, sizes)

print()
print("out dir: %s" % tmp)
if fails:
    print("FAILURES: %d -> %s" % (len(fails), ", ".join(fails)))
    sys.exit(1)
print("all end-to-end checks passed")
