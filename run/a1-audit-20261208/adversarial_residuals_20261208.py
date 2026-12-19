#!/usr/bin/env python3
"""Oracle adversarial cases on top of the fixer proof (audit 2026-12-08, CPU only).

Covers: log truncated mid-read during the poll; a lowercase .invalid sibling; a
marker re-written twice; record path that is a symlink; a valid record replacing a
record that already has a .INVALID sibling. Fixtures only, under
run/a1-audit-20261208/adv-20261208/.
"""
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
from contextlib import redirect_stdout, redirect_stderr

ROOT = "/mnt/srcds/Strata"
GATE = ROOT + "/bench/fault-va/speed_window_leg_gate.py"
RESOLVE = ROOT + "/bench/fault-va/leg_record_resolve.sh"
BASE = ROOT + "/run/a1-audit-20261208/adv-20261208"
OUT = []

def load_gate():
    spec = importlib.util.spec_from_file_location("sg", GATE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def note(case, verdict, detail):
    OUT.append((case, verdict, detail))

def fixture(name="f"):
    d = os.path.join(BASE, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    prefix = b"pre\x00fix\n"
    blog = os.path.join(d, "boot.log")
    open(blog, "wb").write(prefix + b"".join(
        b"[strata] done: r%d\n" % i for i in range(3)))
    rec = os.path.join(d, "rec.json")
    json.dump({"arm": "cmp-A", "leg": "p1-pp80k",
               "requests": [{}, {}, {}]}, open(rec, "w"))
    return d, blog, len(prefix), os.path.getsize(blog), rec

def gate_run(rec, blog, bs, be=None, wait=None):
    args = [sys.executable, GATE, "--record", rec, "--blog", blog, "--bs", str(bs)]
    if be is not None:
        args += ["--be", str(be)]
    if wait is not None:
        args += ["--wait-seconds", str(wait)]
    g = subprocess.run(args, capture_output=True, text=True)
    return g.returncode, g.stdout + g.stderr

def main():
    shutil.rmtree(BASE, ignore_errors=True)
    os.makedirs(BASE)
    gate = load_gate()

    # 1. log truncated MID-READ during the poll: the file shrinks under the gate
    d, blog, bs, be, rec = fixture("trunc-poll")
    old = gate.os.path.getsize
    state = {"n": 0}
    def shrink(p):
        state["n"] += 1
        if state["n"] == 3:               # third poll: cut the file to 3 bytes
            with open(p, "r+b") as f:
                f.truncate(3)
        return old(p)
    gate.os.path.getsize = shrink
    buf = io.StringIO(); rc = None; tb = False
    sys.argv = ["gate", "--record", rec, "--blog", blog, "--bs", str(bs),
                "--wait-seconds", "0.2"]
    try:
        with redirect_stdout(buf), redirect_stderr(buf):
            rc = gate.main()
    except Exception:
        tb = True
    finally:
        gate.os.path.getsize = old
    marker = os.path.exists(rec + ".INVALID")
    note("truncated mid-read during poll",
         "PASS" if (not tb and rc in (3, 6) and marker) else "FAIL",
         "rc=%s marker=%s traceback=%s" % (rc, marker, tb))

    # 2. lowercase .invalid sibling: not the gate's marker (case-sensitive contract)
    d, blog, bs, be, rec = fixture("lower")
    open(rec + ".invalid", "w").write("{}")
    rc, blob = gate_run(rec, blog, bs, be)
    note("lowercase .invalid sibling (gate)",
         "PASS" if rc == 0 else "FAIL",
         "gate rc=%d (marker only exact .INVALID is the contract)" % rc)
    # resolver + leg_records must therefore still see it as valid
    r = subprocess.run(["bash", "-c",
                        '. "$1"; leg_record_resolve "$2" rec.json', "_", RESOLVE,
                        os.path.dirname(rec)], capture_output=True, text=True)
    spec = importlib.util.spec_from_file_location(
        "lr", ROOT + "/bench/fault-va/leg_records.py")
    lr = importlib.util.module_from_spec(spec); spec.loader.exec_module(lr)
    sel, _ = lr.select_valid(os.path.dirname(rec), "rec.json")
    note("lowercase .invalid sibling (readers)",
         "PASS" if (r.returncode == 0 and sel == rec) else "FAIL",
         "resolver rc=%d select_valid=%s" % (r.returncode, sel is not None))

    # 3. the marker is re-written by a second gate run (idempotent, no crash)
    d, blog, bs, be, rec = fixture("rewrite")
    open(rec + ".INVALID", "w").write("stale")
    open(blog, "wb").write(b"pre\x00fix\n[strata] done: only-one\n")
    rc, blob = gate_run(rec, blog, bs, os.path.getsize(blog))
    try:
        doc = json.load(open(rec + ".INVALID"))
        ok = isinstance(doc, dict) and doc.get("reason") == "missing-completions"
    except Exception:
        ok = False
    note("marker re-written on a second gate run",
         "PASS" if rc == 3 and ok else "FAIL",
         "rc=%d marker_json_ok=%s" % (rc, ok))

    # 4. the record path is a symlink
    d = os.path.join(BASE, "symlink"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    real = os.path.join(BASE, "real-target.json")
    json.dump({"arm": "cmp-A", "leg": "p1-pp80k", "requests": [{}, {}]}, open(real, "w"))
    link = os.path.join(d, "rec.json")
    os.symlink(real, link)
    blog = os.path.join(d, "boot.log"); open(blog, "wb").write(b"x\n")
    rc, blob = gate_run(link, blog, 0, 2)
    link_marker = os.path.exists(link + ".INVALID")
    target_marker = os.path.exists(real + ".INVALID")
    sel, _ = lr.select_valid(d, "rec.json")
    note("record path is a symlink",
         "PASS" if (link_marker and not target_marker and sel is None) else "FAIL",
         "rc=%d link.INVALID=%s target.INVALID=%s reader_refuses=%s"
         % (rc, link_marker, target_marker, sel is None))

    # 5. a VALID record later replaces one that already carries .INVALID
    d, blog, bs, be, rec = fixture("replace")
    open(blog, "wb").write(b"x\n")             # force INVALID (empty slice)
    rc1, _ = gate_run(rec, blog, 0, 0)
    json.dump({"arm": "cmp-A", "leg": "p1-pp80k", "requests": [{}, {}]}, open(rec, "w"))
    sel, _ = lr.select_valid(d, "rec.json")
    r = subprocess.run(["bash", "-c",
                        '. "$1"; leg_record_resolve "$2" rec.json', "_", RESOLVE, d],
                       capture_output=True, text=True)
    note("valid replacement after .INVALID (readers)",
         "PASS" if (rc1 == 6 and sel is None and r.returncode != 0) else "FAIL",
         "pre_rc=%d select_valid=%s resolver_rc=%d" % (rc1, sel, r.returncode))
    # and the gate on the replaced record with a good log
    blog2 = os.path.join(d, "good.log")
    open(blog2, "wb").write(b"".join(b"[strata] done: %d\n" % i for i in range(2)))
    rc2, _ = gate_run(rec, blog2, 0, os.path.getsize(blog2))
    stale = os.path.exists(rec + ".INVALID")
    note("gate CLEAN does not clear a stale marker",
         "PASS" if rc2 == 0 and stale else "FAIL",
         "rc=%d stale_marker_kept=%s (fail-closed: reader still refuses)" % (rc2, stale))

    w = max(len(x[0]) for x in OUT)
    for case, verdict, detail in OUT:
        print("%-*s | %-4s | %s" % (w, case, verdict, detail))
    print()
    print("PASS=%d FAIL=%d" % (sum(1 for x in OUT if x[1] == "PASS"),
                               sum(1 for x in OUT if x[1] == "FAIL")))
    return 0 if all(x[1] == "PASS" for x in OUT) else 1

if __name__ == "__main__":
    raise SystemExit(main())
