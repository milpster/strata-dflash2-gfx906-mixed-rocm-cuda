#!/usr/bin/env python3
"""Follow-up to adversarial_residuals: cases 2 and 4 used a base dir without the
records/ layout, so select_valid() was asked the wrong question. Re-run both with
the real layout (records/rec.json) and both readers. CPU only."""
import importlib.util, json, os, shutil, subprocess, sys
ROOT = "/mnt/srcds/Strata"
GATE = ROOT + "/bench/fault-va/speed_window_leg_gate.py"
RESOLVE = ROOT + "/bench/fault-va/leg_record_resolve.sh"
BASE = ROOT + "/run/a1-audit-20261208/adv-20261208"

spec = importlib.util.spec_from_file_location("lr", ROOT + "/bench/fault-va/leg_records.py")
lr = importlib.util.module_from_spec(spec); spec.loader.exec_module(lr)

def resolve(d):
    return subprocess.run(["bash", "-c", '. "$1"; leg_record_resolve "$2" rec.json',
                           "_", RESOLVE, d], capture_output=True, text=True)

def gate(rec, blog, bs, be):
    g = subprocess.run([sys.executable, GATE, "--record", rec, "--blog", blog,
                        "--bs", str(bs), "--be", str(be)], capture_output=True, text=True)
    return g.returncode

# ---- lowercase .invalid: only the exact .INVALID is the marker (case-sensitive) ----
d = os.path.join(BASE, "lower2"); shutil.rmtree(d, ignore_errors=True)
os.makedirs(d + "/records")
rec = d + "/records/rec.json"
json.dump({"arm": "cmp-A", "leg": "p1-pp80k", "requests": [{}, {}]}, open(rec, "w"))
open(rec + ".invalid", "w").write("{}")
blog = d + "/boot.log"
open(blog, "wb").write(b"".join(b"[strata] done: %d\n" % i for i in range(2)))
rc = gate(rec, blog, 0, os.path.getsize(blog))
sel, _ = lr.select_valid(d, "rec.json")
r = resolve(d)
print("lowercase .invalid: gate_rc=%d select_valid=%s resolver_rc=%d resolver_out=%s"
      % (rc, os.path.basename(sel) if sel else None, r.returncode, r.stdout.strip()))
print("VERDICT", "PASS (exact .INVALID only; gate+readers agree)" if
      (rc == 0 and sel == rec and r.returncode == 0) else "FAIL")

# ---- record path is a symlink inside records/ ----
d = os.path.join(BASE, "symlink2"); shutil.rmtree(d, ignore_errors=True)
os.makedirs(d + "/records")
real = d + "/real-target.json"
json.dump({"arm": "cmp-A", "leg": "p1-pp80k", "requests": [{}, {}]}, open(real, "w"))
link = d + "/records/rec.json"
os.symlink(real, link)
blog = d + "/boot.log"; open(blog, "wb").write(b"x\n")
rc = gate(link, blog, 0, 2)
sel, _ = lr.select_valid(d, "rec.json")
r = resolve(d)
print("symlink record: rc=%d link.INVALID=%s target.INVALID=%s select_valid=%s resolver_rc=%d"
      % (rc, os.path.exists(link + ".INVALID"), os.path.exists(real + ".INVALID"),
         sel, r.returncode))
print("VERDICT", "PASS (marker beside the path consumers glob; both readers refuse)" if
      (os.path.exists(link + ".INVALID") and sel is None and r.returncode != 0) else "FAIL")
