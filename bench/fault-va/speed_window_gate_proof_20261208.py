#!/usr/bin/env python3
"""speed_window_gate_proof_20261208.py - dry-run proof of the record path, the fail-closed
leg gate, the .INVALID consumers, RUN_ID validation, warm-leg fail-hard and
refuse-to-overwrite for all three runners. NO fire, NO GPU, NO :8009.

It recovers the original Dec-08 leg record from git and runs the REAL gate helper, the REAL
record selector, the REAL runners' leg entry points and the REAL driver writer.

Cases
  (i)    CLEAN banked leg passes (rc 0, no .INVALID)
  (ii)   synthetic foreign `[strata] done:` -> FOREIGN-TRAFFIC (rc 2) + .INVALID, record untouched
  (iii)  second write to an existing record path refused (ab9_driver --refuse-existing)
  (iv)   truncated byte slice -> INVALID (rc 6)
  (v)    empty byte slice -> INVALID (rc 6)
  (vi)   done < expected -> INVALID (rc 3, missing completions)
  (vii)  wrong --blog: missing path -> INVALID (rc 5); existing empty log -> INVALID
  (viii) an invalidated leg is not consumable; a valid older run is preferred over a newer
         invalidated one (explicit, not by mtime)
  (ix)   RUN_ID "", ".", "..", "a/b", "a b" rejected by speed_window, speed_compare & fillcheck
  (x)    warm-leg failure fails the arm (shared leg_require_ok rule + runner wiring)
  (xi)   speed_compare & fillcheck refuse an existing record before touching the engine

Run from the repo root: python3 bench/fault-va/speed_window_gate_proof_20261208.py
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE = os.path.join(ROOT, "bench/fault-va/out/speed-window-20261208")
PROOF = os.path.join(BASE, ".gate-proof")
CASES = os.path.join(PROOF, "cases")
GATE = os.path.join(ROOT, "bench/fault-va/speed_window_leg_gate.py")
DRIVER = os.path.join(ROOT, "bench/ab-v0210/rpcprof/ab9_driver.py")
SPEEDWINDOW = os.path.join(ROOT, "bench/fault-va/speed_window_20261208.sh")
SPEEDCOMPARE = os.path.join(ROOT, "bench/fault-va/speed_compare_20261209.sh")
FILLCHECK = os.path.join(ROOT, "run/fillcheck_variant_20261208.sh")
LEGREC = os.path.join(ROOT, "bench/fault-va/leg_records.py")
BLOG = os.path.join(BASE, "logs/speed-lent2-boot.log")
DONE = re.compile(rb"(?m)^\[strata\] done: ")
BOOT0 = re.compile(rb"(?m)^\[strata\] sampling defaults from the config:")

FAILED = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ((" :: " + detail) if detail else ""))
    if not cond:
        FAILED.append(name)
    return cond


def recover():
    os.makedirs(PROOF, exist_ok=True)
    rec = os.path.join(PROOF, "dec08-lent2-prefill.json")
    if not os.path.exists(rec):
        blob = subprocess.run(
            ["git", "-C", ROOT, "show",
             "80dda60925:bench/fault-va/out/speed-window-20261208/records/"
             "speed-lent2-speed-lent2-pp80k.json"],
            capture_output=True, check=True).stdout
        with open(rec, "wb") as f:
            f.write(blob)
    return rec


def boot1_prefill_slice(raw):
    boots = [m.start() for m in BOOT0.finditer(raw)]
    cut = boots[1] if len(boots) > 1 else len(raw)
    spans = []
    for m in DONE.finditer(raw):
        if m.start() >= cut:
            break
        e = raw.find(b"\n", m.start())
        spans.append((m.start(), e + 1 if e >= 0 else len(raw)))
    assert len(spans) >= 2, "expected warm+prefill done lines in boot#1, got %s" % (spans,)
    return spans[0][1], spans[1][1]


def run_gate(record, blog, bs, be=None, wait=None):
    cmd = [sys.executable, GATE, "--record", record, "--blog", blog, "--bs", str(bs)]
    if be is not None:
        cmd += ["--be", str(be)]
    if wait is not None:
        cmd += ["--wait-seconds", str(wait)]
    return subprocess.run(cmd, capture_output=True, text=True)


def run_leg(script, args, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    return subprocess.run(["bash", script] + args, capture_output=True, text=True,
                          env=env, cwd=ROOT)


def fresh(rec, tag):
    """A private copy of the recovered record; drop any stale .INVALID sibling first."""
    os.makedirs(CASES, exist_ok=True)
    p = os.path.join(CASES, tag + ".json")
    for s in ("", ".INVALID"):
        try:
            os.remove(p + s)
        except FileNotFoundError:
            pass
    shutil.copyfile(rec, p)
    return p


def main():
    rec = recover()
    raw = open(BLOG, "rb").read()
    bs, be = boot1_prefill_slice(raw)
    r = json.load(open(rec))
    print("record: %s  arm=%s requests=%d" % (os.path.relpath(rec, ROOT), r["arm"],
                                              len(r["requests"])))
    print("boot#1 prefill call slice: %d..%d\n" % (bs, be))

    # (i) CLEAN
    p = fresh(rec, "clean")
    g = run_gate(p, BLOG, bs, be)
    check("(i) CLEAN passes", g.returncode == 0 and "CLEAN" in g.stdout, g.stdout.strip())
    check("(i) CLEAN writes no .INVALID", not os.path.exists(p + ".INVALID"))

    # (ii) FOREIGN
    junk = (b"[strata] done: 999 tokens in 1 s (999 tok/s) (length, cancel=False) "
            b"SYNTHETIC FOREIGN\n")
    synth = os.path.join(PROOF, "lent2-boot-with-foreign.log")
    with open(synth, "wb") as f:
        f.write(raw[:bs] + junk + raw[bs:])
    p = fresh(rec, "foreign")
    g = run_gate(p, synth, bs, be + len(junk))
    check("(ii) foreign traffic INVALID", g.returncode == 2 and "FOREIGN-TRAFFIC" in g.stdout,
          g.stdout.strip())
    check("(ii) foreign writes .INVALID", os.path.exists(p + ".INVALID"))
    check("(ii) gate leaves the record bytes untouched",
          open(p, "rb").read() == open(rec, "rb").read())

    # (iii) refuse-existing (driver)
    spec = importlib.util.spec_from_file_location("ab9_driver", DRIVER)
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)
    tdir = os.path.join(PROOF, "overwrite")
    os.makedirs(tdir, exist_ok=True)
    target = os.path.join(tdir, "speed-lent2-speed-lent2-pp80k.json")
    if os.path.exists(target):
        os.remove(target)
    drv.write_leg_record(target, {"first": True}, refuse_existing=True)
    refused = False
    try:
        drv.write_leg_record(target, {"second": True}, refuse_existing=True)
    except SystemExit:
        refused = True
    check("(iii) second write refused", refused and json.load(open(target)) == {"first": True})

    # (iv) truncated slice
    p = fresh(rec, "truncated")
    g = run_gate(p, BLOG, bs, os.path.getsize(BLOG) + 1000)
    check("(iv) truncated slice INVALID",
          g.returncode == 6 and "TRUNCATED" in g.stdout and os.path.exists(p + ".INVALID"),
          g.stdout.strip())

    # (v) empty slice
    p = fresh(rec, "empty")
    g = run_gate(p, BLOG, bs, bs)
    check("(v) empty slice INVALID",
          g.returncode == 6 and "EMPTY" in g.stdout and os.path.exists(p + ".INVALID"),
          g.stdout.strip())

    # (vi) done < expected
    p = fresh(rec, "short")
    d = json.load(open(p))
    d["requests"] = d["requests"] * 2
    json.dump(d, open(p, "w"))
    g = run_gate(p, BLOG, bs, be)
    check("(vi) done<expected INVALID",
          g.returncode == 3 and "MISSING-COMPLETIONS" in g.stdout
          and os.path.exists(p + ".INVALID"), g.stdout.strip())

    # (vii) wrong --blog path
    p = fresh(rec, "wrongblog-missing")
    g = run_gate(p, os.path.join(PROOF, "does-not-exist.log"), bs, be)
    check("(vii) missing --blog INVALID (rc 5)",
          g.returncode == 5 and os.path.exists(p + ".INVALID"), g.stdout.strip())
    empty = os.path.join(PROOF, "empty.log")
    open(empty, "w").close()
    p = fresh(rec, "wrongblog-empty")
    g = run_gate(p, empty, bs, wait=0)
    check("(vii) wrong/empty --blog INVALID",
          g.returncode != 0 and "INVALID" in g.stdout and os.path.exists(p + ".INVALID"),
          g.stdout.strip())

    # (viii) invalidated leg not consumable; valid preferred explicitly
    sys.path.insert(0, HERE)
    import leg_records
    tmp = os.path.join(CASES, "reader")
    shutil.rmtree(tmp, ignore_errors=True)
    name = "speed-lent2-speed-lent2-pp80k.json"
    newer_invalid = os.path.join(tmp, "records", "20260101T000000-1", name)
    os.makedirs(os.path.dirname(newer_invalid))
    shutil.copyfile(rec, newer_invalid)
    open(newer_invalid + ".INVALID", "w").write('{"verdict": "FOREIGN-TRAFFIC"}')
    path, _ = leg_records.select_valid(tmp, name)
    check("(viii) invalidated-only leg refused", path is None)
    cli = subprocess.run([sys.executable, LEGREC, "--base", tmp, "--name", name],
                         capture_output=True, text=True)
    check("(viii) selector CLI exits 2 when only invalidated", cli.returncode == 2,
          cli.stderr.strip())
    older_valid = os.path.join(tmp, "records", "20251231T000000-1", name)
    os.makedirs(os.path.dirname(older_valid))
    shutil.copyfile(rec, older_valid)
    path, _ = leg_records.select_valid(tmp, name)
    check("(viii) valid older run preferred over newer invalidated run", path == older_valid,
          str(path))

    # (ix) RUN_ID validation on all three runners
    for label, script, args in (
            ("speed_window", SPEEDWINDOW, ["leg", "lent2"]),
            ("speed_compare", SPEEDCOMPARE, ["leg", "prev", "1"]),
            ("fillcheck", FILLCHECK, ["leg", "prev", "1"])):
        for bad in ("", ".", "..", "a/b", "a b"):
            g = run_leg(script, args, {"RUN_ID": bad})
            ok = g.returncode == 2 and "invalid RUN_ID" in (g.stdout + g.stderr)
            check("(ix) %s rejects RUN_ID=%r" % (label, bad), ok,
                  "rc=%d" % g.returncode)

    # (x) warm-leg failure fails the arm
    out = subprocess.run(
        ["bash", "-c",
         '. "$1/bench/fault-va/leg_gate_outcome.sh";'
         'leg_require_ok warm 0 2; echo "g=$?";'
         'leg_require_ok warm 1 0; echo "d=$?";'
         'leg_require_ok warm 0 0; echo "ok=$?"', "_", ROOT],
        capture_output=True, text=True)
    check("(x) warm gate rc 2 fails arm (rc 2)", "g=2" in out.stdout, out.stdout.strip())
    check("(x) warm driver rc 1 fails arm (rc 1)", "d=1" in out.stdout)
    check("(x) warm success returns 0", "ok=0" in out.stdout)
    sw = open(SPEEDWINDOW).read()
    check("(x) speed_window wires the shared warm rule",
          'leg_require_ok "warm $ARM"' in sw)

    # (xi) speed_compare + fillcheck refuse an existing record (before the engine probe)
    for label, script in (("speed_compare", SPEEDCOMPARE), ("fillcheck", FILLCHECK)):
        tdir = os.path.join(CASES, "refuse_" + label)
        shutil.rmtree(tdir, ignore_errors=True)
        os.makedirs(os.path.join(tdir, "logs"))
        open(os.path.join(tdir, "logs", "cmp-prev-boot.log"), "w").close()
        os.makedirs(os.path.join(tdir, "records", "probe"))
        open(os.path.join(tdir, "records", "probe", "cmp-prev-p1-pp80k.json"), "w").write("{}")
        g = run_leg(script, ["leg", "prev", "1"], {"RUN_ID": "probe", "SCBASE": tdir})
        check("(xi) %s refuses an existing record" % label,
              g.returncode == 2 and "REFUSING" in (g.stdout + g.stderr),
              (g.stdout + g.stderr).strip().splitlines()[-1] if (g.stdout + g.stderr).strip() else "")

    print()
    if FAILED:
        print("PROOF FAILED: %d case(s): %s" % (len(FAILED), ", ".join(FAILED)))
        print("PROOF_RC=1")
        return 1
    print("PROOF OK: every fail-closed case holds")
    print("PROOF_RC=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())