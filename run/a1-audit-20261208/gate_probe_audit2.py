#!/usr/bin/env python3
"""Oracle audit-2 adversarial probe for speed_window_leg_gate.py @ e583017dae.
CPU only. No fire, no boot, nothing touches :8009.
Cases are the auditor's own, not the shipped proof's."""
import json, os, subprocess, sys, time, threading

ROOT = "/mnt/srcds/Strata"
GATE = os.path.join(ROOT, "bench/fault-va/speed_window_leg_gate.py")
HERE = os.path.join(ROOT, "run/a1-audit-20261208/gate_probe_audit2")
CASES = os.path.join(HERE, "cases")
os.makedirs(CASES, exist_ok=True)
DONE = b"[strata] done: 8 tokens in 1 s (8.0 tok/s) (stop, cancel=False)\n"

results = []
def rec(name, nreq=None, raw=None):
    p = os.path.join(CASES, name)
    if raw is not None:
        open(p, "wb").write(raw)
        return p
    d = {"arm": "audit2", "leg": name}
    if nreq is not None:
        d["requests"] = [{"index": i} for i in range(nreq)]
    open(p, "w").write(json.dumps(d))
    return p

def blog(name, body):
    p = os.path.join(CASES, name)
    open(p, "wb").write(body)
    return p

def gate(record, b, bs, be=None, wait=None):
    cmd = [sys.executable, GATE, "--record", record, "--blog", b, "--bs", str(bs)]
    if be is not None: cmd += ["--be", str(be)]
    if wait is not None: cmd += ["--wait-seconds", str(wait)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip().replace("\n", " | ")

def check(label, got, want, extra=""):
    ok = got == want
    print(("PASS " if ok else "FAIL ") + label + "  rc=%s want=%s" % (got, want) + ((" | " + extra) if extra else ""))
    results.append((label, ok, got, want))

# ---- claimed exit-code table ----
b = blog("clean.log", b"boot\n" + DONE)
check("clean done==expected", gate(rec("clean.json", 1), b, 0, os.path.getsize(b))[0], 0)
b = blog("two.log", DONE + DONE)
check("foreign done>expected", gate(rec("foreign.json", 1), b, 0, os.path.getsize(b))[0], 2)
b = blog("short.log", DONE)
check("short done<expected", gate(rec("short.json", 2), b, 0, os.path.getsize(b))[0], 3)
b = blog("some.log", b"boot bytes, no marker\n")
check("empty slice be==bs", gate(rec("empty.json", 1), b, 0, 0)[0], 6)
check("truncated be>size", gate(rec("trunc.json", 1), b, 0, os.path.getsize(b) + 500)[0], 6)
check("missing blog", gate(rec("mblog.json", 1), os.path.join(CASES, "nope.log"), 0, 0)[0], 5)

# ---- 1 marker at mid-line must not count ----
b = blog("midline.log", b"xxxx [strata] done: y\n" + b"prefix" + DONE)
check("mid-line marker ignored (requests=1, none valid)", gate(rec("mid.json", 1), b, 0, os.path.getsize(b))[0], 3,
      gate(rec("mid.json", 1), b, 0, os.path.getsize(b))[1][:100])
# marker after NUL but mid-line in raw stream: strip joins, must not become line start
b = blog("midnul.log", b"prefix" + b"\x00" + b"[strata] done: y\n")
check("NUL-joined mid-line marker ignored", gate(rec("midnul.json", 1), b, 0, os.path.getsize(b))[0], 3)

# ---- 2 NUL-padded lines count ----
b = blog("nul.log", b"boot\n" + b"\x00" * 300 + DONE)
check("NUL-padded real done counted", gate(rec("nul.json", 1), b, 0, os.path.getsize(b))[0], 0)
b = blog("nul2.log", b"boot\n" + b"\x00" * 300 + DONE + DONE)
check("NUL-padded foreign counted", gate(rec("nul2.json", 1), b, 0, os.path.getsize(b))[0], 2)

# ---- 3 slice ending exactly at last byte ----
b = blog("eof.log", DONE); sz = os.path.getsize(b)
check("slice ends exactly at EOF", gate(rec("eof.json", 1), b, 0, sz)[0], 0)
b = blog("before.log", DONE + DONE)
check("slice stops exactly before foreign line", gate(rec("before.json", 1), b, 0, len(DONE))[0], 0)

# ---- 4 bound start > end ----
b = blog("bound.log", DONE)
check("bs > be", gate(rec("bound.json", 1), b, len(b), 0)[0], 6)

# ---- 5 requests field shapes ----
b = blog("three.log", DONE + DONE + DONE); sz3 = os.path.getsize(b)
check("requests length 0", gate(rec("zero.json", 0), b, 0, sz3)[0], 6)
check("requests missing", gate(rec("missing.json", None), b, 0, sz3)[0], 6)
r = rec("strreq.json", raw=json.dumps({"arm":"a","leg":"l","requests":"abc"}).encode())
check("requests is string 'abc' (malformed) + 3 done", gate(r, b, 0, sz3)[0], 6)  # must be INVALID
r = rec("intreq.json", raw=json.dumps({"arm":"a","leg":"l","requests":5}).encode())
check("requests is int 5", gate(r, b, 0, sz3)[0], 6)
r = rec("dictreq3.json", raw=json.dumps({"arm":"a","leg":"l","requests":{"a":1,"b":2,"c":3}}).encode())
check("requests is dict len3 (malformed) + 3 done", gate(r, b, 0, sz3)[0], 6)  # must be INVALID

# ---- 6 unreadable blog ----
u = blog("unreadable.log", DONE)
os.chmod(u, 0o000)
try:
    check("unreadable (chmod 000) blog", gate(rec("unread.json", 1), u, 0, len(DONE))[0], 5)
finally:
    os.chmod(u, 0o644)

# ---- 7 blog appended while gate runs (poll mode) ----
grow = blog("grow.log", b"boot\n")
def appender():
    time.sleep(0.4)
    with open(grow, "ab") as f:
        f.write(DONE)
threading.Thread(target=appender, daemon=True).start()
rc, txt = gate(rec("grow.json", 1), grow, 0, None, 5)
check("appended-while-read poll", rc, 0, txt[:120])

# ---- 8 one completion split across the read boundary: counted once ----
split = blog("split.log", b"boot\n" + b"[strata] do")
def finisher():
    time.sleep(0.4)
    with open(split, "ab") as f:
        f.write(b"ne: 8 tokens in 1 s\n")
threading.Thread(target=finisher, daemon=True).start()
rc, txt = gate(rec("split.json", 1), split, 0, None, 5)
check("straddling line counted exactly once", rc, 0, txt[:120])

# ---- 9 record elog_end past file size: gate ignores elog, must still grade blog ----
r = rec("elogpast.json", 1)
d = json.load(open(r)); d["elog"]="/nonexistent"; d["elog_start"]=0; d["elog_end"]=10**9
open(r,"w").write(json.dumps(d))
b = blog("elogpast.log", DONE); szel = os.path.getsize(b)
check("elog_end > file size has no effect", gate(r, b, 0, szel)[0], 0)

# ---- 10 --be omitted, timeout, no marker: must be INVALID not pass ----
b = blog("timeout.log", b"boot only\n")
rc, txt = gate(rec("timeout.json", 1), b, 0, None, 0.2)
check("poll timeout with bytes but no marker", rc, 3, txt[:140])
b2 = blog("timeout0.log", b"")
rc, txt = gate(rec("timeout0.json", 1), b2, 0, None, 0.2)
check("poll timeout with zero-length log", rc, 6, txt[:140])

# ---- INVALID sibling presence ----
for nm, want in (("foreign.json",2),("short.json",3),("empty.json",6),("trunc.json",6),("zero.json",6),("unread.json",5)):
    p = os.path.join(CASES, nm)
    print(("PASS " if os.path.exists(p+".INVALID") else "FAIL ") + "INVALID sibling for " + nm)

fails = [r for r in results if not r[1]]
print("\nPROBE_TOTAL=%d PASS=%d FAIL=%d" % (len(results), len(results)-len(fails), len(fails)))
sys.exit(1 if fails else 0)
