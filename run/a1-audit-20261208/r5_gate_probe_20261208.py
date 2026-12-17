#!/usr/bin/env python3
"""r5_gate_probe_20261208.py - independent probes for commit 63d6d6db6c (R5 non-object record).
CPU only, no engine, no :8009. Runs the COMMIT gate blob (md5-pinned) from the r5-snapshot tree."""
import json, os, subprocess, sys, shutil

SNAP = "/mnt/srcds/Strata/run/a1-audit-20261208/r5-snapshot"
GATE = SNAP + "/bench/fault-va/speed_window_leg_gate.py"
CASE = "/mnt/srcds/Strata/run/a1-audit-20261208/r5-probe-cases"
LOG2 = CASE + "/two-done.log"
RESOLVE = "/mnt/srcds/Strata/bench/fault-va/leg_record_resolve.sh"
sys.path.insert(0, "/mnt/srcds/Strata/bench/fault-va")
import leg_records

def rc_gate(rec, blog=LOG2, bs=0, be=None):
    cmd = [sys.executable, GATE, "--record", rec, "--blog", blog, "--bs", str(bs)]
    if be is not None:
        cmd += ["--be", str(be)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr

def write(tag, data, mode="w"):
    p = os.path.join(CASE, tag + ".json")
    for s in ("", ".INVALID"):
        try: os.remove(p + s)
        except FileNotFoundError: pass
    if isinstance(data, bytes):
        with open(p, "wb") as f: f.write(data)
    else:
        with open(p, "w") as f: f.write(data if isinstance(data, str) else json.dumps(data))
    return p

def marker(p):
    m = p + ".INVALID"
    if not os.path.exists(m): return None
    try:
        with open(m) as f: return json.load(f)
    except Exception as e:
        return {"__UNPARSEABLE__": repr(e)}

def line(tag, ok, detail):
    print(("PASS " if ok else "FAIL ") + tag + " :: " + detail)
    return ok

def main():
    shutil.rmtree(CASE, ignore_errors=True); os.makedirs(CASE)
    with open(LOG2, "wb") as f:
        f.write(b"[strata] done: a\n[strata] done: b\n")
    be = os.path.getsize(LOG2)
    out = []
    # ---- (1) non-object shapes, incl. ones the proof does not cover ----
    shapes = [
        ("str", json.dumps("just-a-string"), "str"),
        ("list", json.dumps([1,2,3]), "list"),
        ("null", json.dumps(None), "NoneType"),
        ("bool-true", "true", "bool"),
        ("bool-false", "false", "bool"),
        ("number", "42.5", "float"),
        ("nested-list-50", json.dumps([[[[1]]]] * 1) if False else "[" * 50 + "]" * 50, "list"),
        ("utf8-odd", json.dumps("\u00e9\u4e2d\ud83d\ude00 a\tb\u0000"), "str"),
    ]
    for tag, payload, want in shapes:
        p = write("shape-" + tag, payload)
        rc, blob = rc_gate(p, be=be)
        m = marker(p)
        ok = (rc == 6 and m is not None and "not an object" in blob
              and want in blob and "Traceback" not in blob
              and isinstance(m, dict) and m.get("reason") == "malformed-record"
              and m.get("verdict") == "INVALID" and m.get("arm") is None and m.get("leg") is None)
        out.append(line("shape %s" % tag, ok, "rc=%s marker=%s msg=%r" % (rc, bool(m), blob.strip().splitlines()[-1][:150])))
    # ---- (2) over-rejection ----
    req = [{"prompt_tokens": 80000, "gen_tokens": 16}, {"prompt_tokens": 100, "gen_tokens": 2}]
    cases = [
        ("valid-min", {"requests": req}, 0, "CLEAN"),
        ("valid-extra-keys", {"requests": req, "unknown": {"x": 1}, "arm": "a", "leg": "l", "note": None}, 0, "CLEAN"),
        ("requests-dicts-extra", {"requests": [{"prompt_tokens": 1, "zzz": [1,2]}, {"q": {"n": 1}}]}, 0, "CLEAN"),
        ("requests-absent", {"arm": "a"}, 6, "no 'requests' field"),
        ("requests-null", {"requests": None}, 6, "no 'requests' field"),
        ("requests-empty", {"requests": []}, 6, "0 requests"),
    ]
    for tag, payload, want_rc, want_msg in cases:
        p = write("obj-" + tag, payload)
        rc, blob = rc_gate(p, be=be)
        m = marker(p)
        if want_rc == 0:
            ok = rc == 0 and "CLEAN" in blob and m is None and "Traceback" not in blob
        else:
            ok = rc == want_rc and m is not None and want_msg in blob and "Traceback" not in blob
        out.append(line("object %s" % tag, ok, "rc=%s marker=%s %r" % (rc, bool(m), blob.strip().splitlines()[-1][:150])))
    # ---- (3) marker validity + resolver on the non-object marker ----
    p = write("obj-marker-check", {"requests": [{"x": 1}]})
    os.remove(p + ".INVALID") if os.path.exists(p + ".INVALID") else None
    p = write("marker-nonobject", "[1,2]")
    rc, blob = rc_gate(p, be=be)
    m = marker(p)
    out.append(line("marker json well-formed+reason", rc == 6 and isinstance(m, dict)
                    and m.get("reason") == "malformed-record"
                    and m.get("record") == os.path.abspath(p)
                    and m.get("blog_range") == [0, be],
                    json.dumps(m)[:220] if m else "no marker"))
    base = os.path.join(CASE, "resolve-base")
    d = os.path.join(base, "records")
    os.makedirs(d, exist_ok=True)
    name = "rec-a.json"
    shutil.copyfile(p, os.path.join(d, name))
    shutil.copyfile(p + ".INVALID", os.path.join(d, name + ".INVALID"))
    sel, cands = leg_records.select_valid(base, name)
    out.append(line("leg_records refuses non-object-marked record", sel is None, "select_valid=%r" % (sel,)))
    cli = subprocess.run([sys.executable, "/mnt/srcds/Strata/bench/fault-va/leg_records.py",
                          "--base", base, "--name", name], capture_output=True, text=True)
    sh = subprocess.run(["bash", "-c",
                         '. "$1"; if r=$(leg_record_resolve "$2" "$3"); then echo "RESOLVED=$r"; else echo REFUSED; fi',
                         "_", RESOLVE, d, name], capture_output=True, text=True)
    out.append(line("leg_records CLI + resolver refuse, no crash",
                    cli.returncode == 2 and "REFUSED" in sh.stdout and "Traceback" not in (cli.stderr + sh.stderr),
                    "cli_rc=%s sh=%r" % (cli.returncode, sh.stdout.strip())))
    # ---- (4) one-way marker ----
    p = write("oneway", {"requests": [{"x": 1}, {"y": 2}]})
    open(p + ".INVALID", "w").write('{"verdict": "TRUNCATED"}')
    before = open(p + ".INVALID").read()
    rc, blob = rc_gate(p, be=be)
    after = open(p + ".INVALID").read() if os.path.exists(p + ".INVALID") else None
    sel2, _ = leg_records.select_valid(os.path.dirname(p) if False else base, name)
    out.append(line("CLEAN leaves pre-existing marker (one-way)",
                    rc == 0 and "CLEAN" in blob and after == before,
                    "rc=%s marker_kept=%s unchanged=%s" % (rc, after is not None, after == before)))
    # separate-path control: a sibling record with no marker still CLEANs
    q = write("oneway-control", {"requests": [{"x": 1}, {"y": 2}]})
    rc2, blob2 = rc_gate(q, be=be)
    out.append(line("other record path unaffected by neighbour marker",
                    rc2 == 0 and not os.path.exists(q + ".INVALID"), "rc=%s" % rc2))
    # ---- (5) residual: truncated JSON / bad bytes / directory / deep nesting ----
    p = write("res-truncated", '{"requests": [{"a": 1}')
    rc, blob = rc_gate(p, be=be)
    out.append(line("residual truncated JSON: rc + marker?", True,
                    "rc=%s marker=%s traceback=%s msg=%r" % (rc, os.path.exists(p + ".INVALID"),
                    "Traceback" in blob, blob.strip().splitlines()[-1][:140])))
    p = write("res-badutf8", b'{"arm": "\xff\xfe"}')
    rc, blob = rc_gate(p, be=be)
    out.append(line("residual invalid UTF-8: rc + marker?", True,
                    "rc=%s marker=%s traceback=%s msg=%r" % (rc, os.path.exists(p + ".INVALID"),
                    "Traceback" in blob, (blob.strip().splitlines() or [""])[-1][:140])))
    p = os.path.join(CASE, "res-directory.json"); os.makedirs(p, exist_ok=True)
    rc, blob = rc_gate(p, be=be)
    out.append(line("residual record is a directory", True,
                    "rc=%s marker=%s traceback=%s msg=%r" % (rc, os.path.exists(p + ".INVALID"),
                    "Traceback" in blob, (blob.strip().splitlines() or [""])[-1][:140])))
    p = write("res-deep", "[" * 1200 + "]" * 1200)
    rc, blob = rc_gate(p, be=be)
    out.append(line("residual deep-nested list (1200)", True,
                    "rc=%s marker=%s traceback=%s msg=%r" % (rc, os.path.exists(p + ".INVALID"),
                    "Traceback" in blob, (blob.strip().splitlines() or [""])[-1][:140])))
    p = write("res-deep-object", '{"requests": ' + "[" * 1200 + "]" * 1200 + "}")
    rc, blob = rc_gate(p, be=be)
    out.append(line("residual deep-nested OBJECT (1200): same gap?", True,
                    "rc=%s marker=%s traceback=%s msg=%r" % (rc, os.path.exists(p + ".INVALID"),
                    "Traceback" in blob, (blob.strip().splitlines() or [""])[-1][:140])))
    p = os.path.join(CASE, "res-missing.json")
    rc, blob = rc_gate(p, be=be)
    out.append(line("residual missing record (documented rc4, no marker)", True,
                    "rc=%s marker=%s msg=%r" % (rc, os.path.exists(p + ".INVALID"), blob.strip().splitlines()[-1][:140])))
    print()
    print("PROBE_FAILS=%d" % out.count(False))
    return 0 if all(out) else 1

sys.exit(main())
