#!/usr/bin/env python3
# Read-only audit probe for commit 619378996e. CPU only, no :8009, no GPU.
# Compares OLD (pre-fix) vs NEW gate on inputs the lane named and did not name.
import json, os, shutil, subprocess, sys

ROOT = "/mnt/srcds/Strata"
D = os.path.join(ROOT, "run/a1-audit-20261208/parse_fix_audit")
OLD = os.path.join(D, "gate_old.py")
NEW = os.path.join(ROOT, "bench/fault-va/speed_window_leg_gate.py")
GOOD = os.path.join(ROOT, "bench/fault-va/out/speed-window-20261208/.gate-proof/dec08-lent2-prefill.json")
BLOG = os.path.join(ROOT, "bench/fault-va/out/speed-window-20261208/logs/speed-lent2-boot.log")

def run(gate, rec, blog=BLOG):
    p = subprocess.run([sys.executable, gate, "--record", rec, "--blog", blog,
                        "--bs", "0", "--be", "1"], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr

def case(name, payload, mode="wb"):
    p = os.path.join(D, name)
    for s in ("", ".INVALID"):
        try: os.remove(p + s)
        except FileNotFoundError: pass
    if payload is None:
        os.makedirs(p, exist_ok=True)
    else:
        with open(p, mode) as f:
            f.write(payload)
    return p

def report(label, path):
    for tag, gate in (("OLD", OLD), ("NEW", NEW)):
        try:
            rc, out, err = run(gate, path)
        except Exception as e:
            rc, out, err = "EXC", "", repr(e)
        mark = os.path.exists(path + ".INVALID")
        tb = "Traceback" in (out + err)
        print(f"{label:22s} {tag} rc={rc!s:4s} marker={mark!s:5s} traceback={tb!s:5s} :: {(err or out).strip().splitlines()[-1] if (err or out).strip() else ''}")
    print()

good = open(GOOD, "rb").read()

print("== named by lane ==")
report("truncated-json", case("c_trunc.json", good[:len(good)//2]))
report("invalid-utf8", case("c_utf8.json", good[:10] + b"\xff" + good[10:]))
report("deep-nesting", case("c_deep.json", b"["*2000 + b"]"*2000))

print("== NOT named by lane ==")
report("empty-0byte", case("c_empty.json", b""))
report("directory", case("c_dir.json", None))
report("bom", case("c_bom.json", b"\xef\xbb\xbf" + good))

print("== unreadable permission ==")
p = case("c_perm.json", good)
os.chmod(p, 0o000)
for tag, gate in (("OLD", OLD), ("NEW", NEW)):
    try:
        rc, out, err = run(gate, p)
    except Exception as e:
        rc, out, err = "EXC", "", repr(e)
    mark = os.path.exists(p + ".INVALID")
    tb = "Traceback" in (out + err)
    print(f"unreadable-record      {tag} rc={rc!s:4s} marker={mark!s:5s} traceback={tb!s:5s} :: {(err or out).strip().splitlines()[-1] if (err or out).strip() else ''}")
os.chmod(p, 0o600)
print()

print("== marker write failure: read-only containing dir ==")
ro = os.path.join(D, "ro_dir")
shutil.rmtree(ro, ignore_errors=True); os.makedirs(ro)
rp = os.path.join(ro, "trunc.json")
open(rp, "wb").write(good[:len(good)//2])
os.chmod(ro, 0o555)
for tag, gate in (("OLD", OLD), ("NEW", NEW)):
    rc, out, err = run(gate, rp)
    mark = os.path.exists(rp + ".INVALID")
    tb = "Traceback" in (out + err)
    last = (err or out).strip().splitlines()[-1] if (err or out).strip() else ""
    print(f"trunc-readonly-dir     {tag} rc={rc!s:4s} marker={mark!s:5s} traceback={tb!s:5s} :: {last}")
os.chmod(ro, 0o755)
print()

print("== write_invalid(record, None) marker shape ==")
sys.path.insert(0, os.path.join(ROOT, "bench/fault-va"))
import importlib.util
spec = importlib.util.spec_from_file_location("gate_new", NEW)
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
np = os.path.join(D, "none_rec.json")
open(np, "w").write("{}")
inv = g.write_invalid(np, None, "unparseable-record", "INVALID", 0, 0, BLOG, 0, 0)
print("marker path:", inv)
print("marker json:", json.load(open(inv)))
