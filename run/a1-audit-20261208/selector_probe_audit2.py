#!/usr/bin/env python3
"""Reader/selector audit @ 9ad942c5ba. CPU only. Builds a throwaway tree under the audit dir."""
import importlib.util, json, os, shutil, subprocess, sys, time

ROOT = "/mnt/srcds/Strata"
T = os.path.join(ROOT, "run/a1-audit-20261208/selector_cases")
shutil.rmtree(T, ignore_errors=True)
NAME = "speed-lent2-speed-lent2-pp80k.json"
def rec(p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").write(json.dumps({"arm":"a","leg":"l","requests":[{}],"wall_s":1}))

sys.path.insert(0, os.path.join(ROOT, "bench/fault-va"))
from leg_records import select_valid
LR = os.path.join(ROOT, "bench/fault-va/leg_records.py")

def sh(cmd):
    r = subprocess.run(["bash","-c",cmd], capture_output=True, text=True)
    return r.returncode, (r.stdout+r.stderr).strip()

fails = []
def ck(label, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + label + ((" | "+detail) if detail else ""))
    if not cond: fails.append(label)

# only invalidated -> refused
newinv = os.path.join(T, "records/20260101T000000-1", NAME)
rec(newinv); open(newinv+".INVALID","w").write("{}")
p,_ = select_valid(T, NAME)
ck("only-invalid select_valid returns None", p is None, str(p))
rc,out = sh(f"python3 {LR} --base {T} --name {NAME}")
ck("only-invalid CLI rc 2", rc == 2, f"rc={rc} {out}")

# valid older vs invalid newer, and deliberately invert mtimes
oldval = os.path.join(T, "records/20251231T000000-1", NAME)
rec(oldval)
os.utime(oldval, (time.time()+10000, time.time()+10000))   # valid is NEWER mtime
os.utime(newinv, (time.time()-10000, time.time()-10000))   # invalid is OLDER mtime
p,_ = select_valid(T, NAME)
ck("valid older run id wins over newer invalidated (mtime ignored)", p == oldval, str(p))
# invert again: valid older mtime, invalid newer mtime -> still oldval
os.utime(oldval, (time.time()-10000, time.time()-10000))
os.utime(newinv, (time.time()+10000, time.time()+10000))
p,_ = select_valid(T, NAME)
ck("mtime is not the criterion", p == oldval, str(p))

# legacy flat valid used only when no valid run record
T2 = os.path.join(T, "flat_only"); flat = os.path.join(T2,"records",NAME); rec(flat)
p,_ = select_valid(T2, NAME)
ck("flat valid selected when no run record", p == flat, str(p))
# flat invalid only -> refused
T3 = os.path.join(T, "flat_invalid"); fi = os.path.join(T3,"records",NAME); rec(fi); open(fi+".INVALID","w").write("{}")
p,_ = select_valid(T3, NAME)
ck("flat invalid refused", p is None, str(p))

# shell resolver parity
rc,out = sh(f'. "{ROOT}/bench/fault-va/leg_record_resolve.sh"; leg_record_resolve "{T}/records" "{NAME}"')
ck("leg_record_resolve returns valid older", rc == 0 and out == oldval, f"rc={rc} {out}")
rc,out = sh(f'. "{ROOT}/bench/fault-va/leg_record_resolve.sh"; leg_record_resolve "{T3}/records" "{NAME}"')
ck("leg_record_resolve fails on flat-invalid", rc != 0, f"rc={rc} {out}")

# the fire-script idiom: resolver || fallback-to-flat  ==  consumes the invalid flat record
idiom = (f'. "{ROOT}/bench/fault-va/leg_record_resolve.sh"; '
         f'rec=$(leg_record_resolve "{T3}/records" "{NAME}") || rec="{T3}/records/{NAME}"; '
         f'[ -f "$rec" ] && echo CONSUMED:$rec || echo MISSING')
rc,out = sh(idiom)
ck("fire-script ||fallback does NOT resurrect invalid flat", "CONSUMED" not in out, out)

# records.py loader must skip the invalid sibling (use the real recovered record shape)
T4 = os.path.join(T, "loader")
realblob = subprocess.run(["git","-C",ROOT,"show",
    "80dda60925:bench/fault-va/out/speed-window-20261208/records/speed-lent2-speed-lent2-pp80k.json"],
    capture_output=True, check=True).stdout
rv = os.path.join(T4,"records/20251231T000000-1",NAME); os.makedirs(os.path.dirname(rv)); open(rv,"wb").write(realblob)
ri = os.path.join(T4,"records/20260101T000000-1",NAME); os.makedirs(os.path.dirname(ri)); open(ri,"wb").write(realblob)
open(ri+".INVALID","w").write("{}")
spec = importlib.util.spec_from_file_location("rpc_records", os.path.join(ROOT,"bench/ab-v0210/rpcprof/records.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
legs = m.load_legs([__import__("pathlib").Path(T4)/"records"])
ck("records.load_legs skips invalidated run record", len(legs) == 1 and legs[0]["rec"]["arm"] == "speed-lent2", f"n={len(legs)}")

print("\nSELECTOR_FAILS=%d" % len(fails))
sys.exit(1 if fails else 0)
