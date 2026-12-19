#!/usr/bin/env python3
"""Independent adversarial probe for speed_window_leg_gate.py (CPU only, no fire, no :8009).
Cases the shipped proof does not cover: marker placement, NUL padding, slice boundaries,
short counts, zero-length slices, multi-request legs, missing records."""
import json, os, subprocess, sys

ROOT = "/mnt/srcds/Strata"
GATE = os.path.join(ROOT, "bench/fault-va/speed_window_leg_gate.py")
HERE = os.path.join(ROOT, "run/a1-audit-20261208/adversarial")
os.makedirs(HERE, exist_ok=True)
DONE = b"[strata] done: 8 tokens in 1 s (8.0 tok/s) (stop, cancel=False)\n"

def rec(name, nreq):
    p = os.path.join(HERE, name)
    with open(p, "w") as f:
        json.dump({"arm": "audit", "leg": name, "requests": [{"index": i} for i in range(nreq)]}, f)
    return p

def blog(name, body):
    p = os.path.join(HERE, name)
    with open(p, "wb") as f:
        f.write(body)
    return p

def gate(record, b, bs, be):
    r = subprocess.run([sys.executable, GATE, "--record", record, "--blog", b,
                        "--bs", str(bs), "--be", str(be)], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()

fails = []
def check(label, got, want, detail=""):
    ok = got == want
    print(("PASS " if ok else "FAIL ") + label + f"  rc={got} (want {want})" + (f" | {detail}" if detail else ""))
    if not ok: fails.append(label)

# 1) substring NOT at line start must not count
b = blog("substr.log", b"boot ok [strata] done: 1 tokens x\nplain [strata] done: y\n")
check("1 substring mid-line ignored", gate(rec("r1.json", 1), b, 0, os.path.getsize(b))[0], 0)

# 2) real done line hidden behind NUL padding must still count
pre = b"boot\n"; nul = b"\x00" * 400
b = blog("nul.log", pre + nul + DONE)
check("2 NUL-padded done counted", gate(rec("r2.json", 1), b, len(pre), os.path.getsize(b))[0], 0)
b = blog("nul2.log", pre + nul + DONE + DONE)
check("2b NUL-padded foreign counted", gate(rec("r2b.json", 1), b, len(pre), os.path.getsize(b))[0], 2)

# 3) boundaries: done line ending exactly at bs, and starting exactly at be
body = DONE + DONE + DONE
b = blog("bounds.log", body)
check("3a slice starts after first line", gate(rec("r3a.json", 1), b, len(DONE), 2*len(DONE))[0], 0)
check("3b slice excludes foreign after be", gate(rec("r3b.json", 2), b, 0, 2*len(DONE))[0], 0)

# 4) short count (fewer done than requests) -> rc 0 today
b = blog("short.log", DONE)
check("4 short-count passes (rc 0)", gate(rec("r4.json", 3), b, 0, os.path.getsize(b))[0], 0)

# 5) zero-length slice -> rc 0 (silent pass)
check("5 zero-length slice passes (rc 0)", gate(rec("r5.json", 1), b, 0, 0)[0], 0)

# 6) missing record -> rc 4
check("6 missing record rc 4", gate(os.path.join(HERE, "nope.json"), b, 0, os.path.getsize(b))[0], 4)

# 7) multi-request leg: 2 req / 2 done CLEAN, 3 done FOREIGN + record untouched
b = blog("multi.log", DONE + DONE + DONE)
r7 = rec("r7.json", 2)
before = open(r7, "rb").read()
rc, txt = gate(r7, b, 0, 2*len(DONE))
check("7a 2req/2done clean", rc, 0)
rc, txt = gate(r7, b, 0, os.path.getsize(b))
check("7b 2req/3done foreign", rc, 2, txt.splitlines()[-1][:90])
check("7c record untouched by gate", open(r7, "rb").read() == before, True)
check("7d .INVALID sibling written", os.path.exists(r7 + ".INVALID"), True)
inv = json.load(open(r7 + ".INVALID"))
check("7e .INVALID carries counts", (inv["requests"], inv["done_lines"]), (2, 3))

print("\nADVERSARIAL RESULT:", "ALL PASS" if not fails else f"{len(fails)} FAIL {fails}")
