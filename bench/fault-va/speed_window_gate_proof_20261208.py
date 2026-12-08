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
  (xii)  a malformed 'requests' field (string, dict, int) -> rc 6 + .INVALID, no traceback
  (xiii) a stat-able but unreadable boot log -> rc 5 + .INVALID, no traceback
  (xiv)  no fire_* fallback and no resolver path reaches an invalidated flat record
  (xv)   regress-table and the legacy flat-json analyzer reject an invalidated leg
  (xvi)  a record whose JSON is a scalar, list or null -> rc 6 + .INVALID, no traceback
  (xix)  a valid JSON object with a list of request dicts still CLEANs
  (xx)   the marker is one-way: a repaired-in-place record with an existing .INVALID is
         still refused by the resolver
  (xxi)  truncated record JSON -> rc 6 + well-formed .INVALID, resolver refuses, no traceback
  (xxii) invalid UTF-8 in the record -> rc 6 + well-formed .INVALID, resolver refuses,
         no traceback
  (xxiii) record nesting deeper than the decoder's recursion limit -> rc 6 + well-formed
         .INVALID, resolver refuses, no traceback
  (xxiv) truncated record in a READ-ONLY directory: the marker write itself fails ->
         one "CANNOT WRITE MARKER" line, rc 6 still, no traceback, no marker
  (xxv)  foreign traffic in a READ-ONLY directory: same failure, rc 2 still (not 6)
  (xxvi) 0-byte record in a READ-ONLY directory: same failure, rc 6 still
         xxiv-xxvi each carry a writable positive control: the same record still gets
         its normal rc and a well-formed marker

Labels (xvii) and (xviii) are unused: no case was ever given either label and no case was
removed - audit reports cite labels, so the numbering is not renumbered.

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

    # (xii) R4: malformed 'requests' types are INVALID (never CLEAN, never a traceback)
    for tag, bad in (("string", "abc"), ("dict", {"a": 1, "b": 2, "c": 3}), ("int", 3)):
        p = fresh(rec, "schema-" + tag)
        d = json.load(open(p))
        d["requests"] = bad
        json.dump(d, open(p, "w"))
        g = run_gate(p, BLOG, bs, be)
        blob = g.stdout + g.stderr
        check("(xii) requests as %s INVALID (rc 6 + marker, no traceback)" % tag,
              g.returncode == 6 and os.path.exists(p + ".INVALID")
              and "Traceback" not in blob and "INVALID" in blob, blob.strip().splitlines()[-1])

    # (xiii) R1: a stat-able but unreadable boot log -> rc 5 + marker, no traceback
    unreadable = os.path.join(PROOF, "unreadable.log")
    with open(unreadable, "wb") as f:
        f.write(raw[:be])
    os.chmod(unreadable, 0o000)
    try:
        p = fresh(rec, "unreadable-blog")
        g = run_gate(p, unreadable, bs, be)
        blob = g.stdout + g.stderr
        check("(xiii) unreadable boot log -> rc 5 + marker, no traceback",
              g.returncode == 5 and os.path.exists(p + ".INVALID")
              and "Traceback" not in blob, blob.strip().splitlines()[-1])
    finally:
        os.chmod(unreadable, 0o600)

    # (xiv) R2: a fire_* fallback cannot reach an invalidated flat record
    r2 = os.path.join(CASES, "r2")
    shutil.rmtree(r2, ignore_errors=True)
    os.makedirs(os.path.join(r2, "records"))
    flat = os.path.join(r2, "records", "cmp-prev-p1-pp80k.json")
    shutil.copyfile(rec, flat)
    open(flat + ".INVALID", "w").write('{"verdict": "FOREIGN-TRAFFIC"}')
    sh = subprocess.run(
        ["bash", "-c",
         '. "$1/bench/fault-va/leg_record_resolve.sh";'
         'if rec=$(leg_record_resolve "$2" "cmp-prev-p1-pp80k.json"); then echo "RESOLVED=$rec";'
         'else echo "REFUSED"; fi', "_", ROOT, os.path.join(r2, "records")],
        capture_output=True, text=True)
    check("(xiv) resolver refuses an invalidated-only flat record",
          "REFUSED" in sh.stdout and "RESOLVED=" not in sh.stdout, sh.stdout.strip())
    fallbacks = ('|| rec="$', '|| r="$', '|| RECA="$', '|| RECB="$', "printf '%s' \"$1/records")
    hits = []
    for f in (os.path.join(ROOT, "bench/fault-va/fire_boxspeed_costshift_window_20261208.sh"),
              os.path.join(ROOT, "bench/fault-va/fire_pristine_leg_window_20261208.sh"),
              os.path.join(ROOT, "bench/fault-va/fire_pristine_and_cuda_tests_window_20261208.sh"),
              os.path.join(ROOT, "bench/fault-va/fire_gpu_stage_profile_window_20261208.sh")):
        body = open(f).read()
        for fb in fallbacks:
            if fb in body:
                hits.append("%s: %s" % (os.path.basename(f), fb))
    check("(xiv) no fire_* carries a flat-record fallback", not hits, "; ".join(hits))

    # (xv) R3: regress-table and a legacy flat-json analyzer reject an invalidated leg
    import pathlib
    spec = importlib.util.spec_from_file_location(
        "regress_table", os.path.join(ROOT, "bench/ab-v0210/rpcprof/regress-table.py"))
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)
    rt_out = pathlib.Path(CASES) / "regress"
    shutil.rmtree(rt_out, ignore_errors=True)
    (rt_out / "records").mkdir(parents=True)
    warm = rt_out / "records" / "cmp-warm-p1-pp80k-warm.json"
    warm.write_text(json.dumps({"wall_s": 1.0, "walls": [1.0],
                                "mem": {"max_rss_mib": 1, "min_avail_mib": 1,
                                        "max_swap_used_mib": 0}}))
    (rt_out / "records" / (warm.name + ".INVALID")).write_text("{}")
    check("(xv) regress-table ignores an invalidated warm leg", rt.panel_warm(rt_out) is None)
    os.remove(rt_out / "records" / (warm.name + ".INVALID"))
    check("(xv) regress-table still reads a valid warm leg", rt.panel_warm(rt_out) is not None)

    ej_dir = os.path.join(CASES, "extract_judge")
    shutil.rmtree(ej_dir, ignore_errors=True)
    os.makedirs(ej_dir)
    elog = os.path.join(ej_dir, "e.log")
    line = (b"prompt 80000 tokens = 0 reused + 80000 read in 1000 ms (80.0 tok/s), "
            b"16 generated in 100 ms (160.0 tok/s)\n")
    open(elog, "wb").write(line)
    recj = {"kind": "prefill", "wall_s": 1.0, "elog": elog,
            "elog_start": 0, "elog_end": len(line)}
    for name in ("CHAMP-80000.json", "PORT-80000.json"):
        open(os.path.join(ej_dir, name), "w").write(json.dumps(recj))
    open(os.path.join(ej_dir, "PORT-80000.json.INVALID"), "w").write("{}")
    ej = subprocess.run([sys.executable,
                         os.path.join(ROOT, "bench/ab-v0210/rpcprof/extract_judge.py"), ej_dir],
                        capture_output=True, text=True)
    check("(xv) legacy analyzer reports the valid leg, not the invalidated one",
          "CHAMP-80000" in ej.stdout and "PORT-80000" not in ej.stdout, ej.stdout.strip())

    # ---- R5: the record must be a JSON object ------------------------------------
    # A scalar, list or null record used to raise AttributeError (rec.get) and exit
    # rc 1 with no marker. Each is now malformed code 6 + a .INVALID sibling, with a
    # one-line message naming the actual JSON type and no traceback.
    for tag, payload, want_type in (
            ("scalar", json.dumps("just-a-string"), "str"),
            ("list", json.dumps([1, 2, 3]), "list"),
            ("null", json.dumps(None), "NoneType")):
        p = os.path.join(CASES, "record-" + tag + ".json")
        for s in ("", ".INVALID"):
            try:
                os.remove(p + s)
            except FileNotFoundError:
                pass
        with open(p, "w") as f:
            f.write(payload)
        g = run_gate(p, BLOG, bs, be)
        blob = g.stdout + g.stderr
        check("(xvi) record JSON as %s -> rc 6 + .INVALID, no traceback" % tag,
              g.returncode == 6 and os.path.exists(p + ".INVALID")
              and "Traceback" not in blob and want_type in blob
              and "not an object" in blob,
              blob.strip().splitlines()[-1] if blob.strip() else "")

    # (xix) a valid JSON object with a list of dicts in 'requests' still CLEANs
    p = fresh(rec, "valid-object")
    g = run_gate(p, BLOG, bs, be)
    check("(xix) valid object still CLEANs", g.returncode == 0 and "CLEAN" in g.stdout
          and not os.path.exists(p + ".INVALID"), g.stdout.strip())

    # (xx) the marker is one-way: a repaired-in-place record carrying an existing
    # .INVALID is still refused. The gate grades it CLEAN but deliberately leaves the
    # sibling in place, so the selector/resolver keep refusing it.
    p = fresh(rec, "stale-invalid")
    open(p + ".INVALID", "w").write('{"verdict": "TRUNCATED"}')
    g = run_gate(p, BLOG, bs, be)
    still_marked = os.path.exists(p + ".INVALID")
    sh = subprocess.run(
        ["bash", "-c",
         '. "$1/bench/fault-va/leg_record_resolve.sh";'
         'if r=$(leg_record_resolve "$2" "$(basename "$3")"); then echo "RESOLVED=$r";'
         'else echo "REFUSED"; fi', "_", ROOT, os.path.dirname(p), p],
        capture_output=True, text=True)
    check("(xx) repaired-in-place record with an existing .INVALID is still refused",
          g.returncode == 0 and still_marked and "REFUSED" in sh.stdout
          and "RESOLVED=" not in sh.stdout,
          "gate_rc=%d marker=%s resolver=%s" % (g.returncode, still_marked,
                                                sh.stdout.strip()))

    # ---- xxi/xxii/xxiii: the record EXISTS but cannot be parsed -------------------
    # Truncated JSON used to exit 4 with no marker; invalid UTF-8 and decoder nesting
    # overflow used to traceback (rc 1) with no marker. All three are malformed records
    # (rc 6) with a well-formed .INVALID sibling the resolver refuses - never a crash
    # and never a silent pass. Code 4 stays reserved for a record that does not exist.
    good_bytes = open(rec, "rb").read()
    for cid, tag, payload in (
            ("xxi", "truncated-json", good_bytes[:len(good_bytes) // 2]),
            ("xxii", "invalid-utf8", good_bytes[:10] + b"\xff" + good_bytes[10:]),
            ("xxiii", "deep-nesting", b"[" * 2000 + b"]" * 2000)):
        p = os.path.join(CASES, "unparseable-" + tag + ".json")
        for s in ("", ".INVALID"):
            try:
                os.remove(p + s)
            except FileNotFoundError:
                pass
        with open(p, "wb") as f:
            f.write(payload)
        g = run_gate(p, BLOG, bs, be)
        blob = g.stdout + g.stderr
        marked = os.path.exists(p + ".INVALID")
        marker_payload = None
        if marked:
            try:
                marker_payload = json.load(open(p + ".INVALID"))
            except (OSError, ValueError):
                marker_payload = None
        wellformed = (isinstance(marker_payload, dict)
                      and marker_payload.get("verdict") == "INVALID"
                      and marker_payload.get("reason") == "unparseable-record"
                      and marker_payload.get("record") == os.path.abspath(p))
        sh = subprocess.run(
            ["bash", "-c",
             '. "$1/bench/fault-va/leg_record_resolve.sh";'
             'if r=$(leg_record_resolve "$2" "$(basename "$3")"); then echo "RESOLVED=$r";'
             'else echo "REFUSED"; fi', "_", ROOT, os.path.dirname(p), p],
            capture_output=True, text=True)
        refused = "REFUSED" in sh.stdout and "RESOLVED=" not in sh.stdout
        check("(%s) %s -> rc 6 + no traceback" % (cid, tag),
              g.returncode == 6 and "Traceback" not in blob
              and "cannot be parsed" in blob,
              "rc=%d stderr=%r" % (g.returncode, g.stderr.strip()[:160]))
        check("(%s) %s -> .INVALID written and well-formed" % (cid, tag),
              marked and wellformed, "marker=%s" % (marked,))
        check("(%s) %s -> resolver refuses the marked record" % (cid, tag), refused,
              sh.stdout.strip() or sh.stderr.strip())
        print("     %s %s: rc=%d marker=%s verdict=%s resolver=%s traceback=%s"
              % (cid, tag, g.returncode, "written" if marked else "absent",
                 (marker_payload or {}).get("verdict", "-"),
                 "REFUSED" if refused else "RESOLVED",
                 "yes" if "Traceback" in blob else "no"))

    # ---- xxiv/xxv/xxvi: the marker WRITE itself fails (read-only record dir) ------
    # Pre-existing hole: write_invalid's open() was unguarded, so every INVALID path -
    # foreign traffic included - raised PermissionError (rc 1, traceback, no message,
    # no marker) when the record's directory was not writable. write_invalid now prints
    # ONE line naming the record it could not mark and the gate keeps the exit code it
    # would have used, so the leg is still refused on the rc alone.
    ro_dir = os.path.join(CASES, "readonly-records")
    rw_dir = os.path.join(CASES, "writable-records")
    for d in (ro_dir, rw_dir):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    plan = (
        ("xxiv", "truncated-json", good_bytes[:len(good_bytes) // 2], BLOG, be, 6,
         "INVALID"),
        ("xxv", "foreign-traffic", good_bytes, synth, be + len(junk), 2,
         "FOREIGN-TRAFFIC"),
        ("xxvi", "zero-byte-record", b"", BLOG, be, 6, "INVALID"),
    )
    for cid, tag, payload, blog, sbe, want, want_verdict in plan:
        ro_p = os.path.join(ro_dir, tag + ".json")
        rw_p = os.path.join(rw_dir, tag + ".json")
        for q in (ro_p, rw_p):
            for s in ("", ".INVALID"):
                try:
                    os.remove(q + s)
                except FileNotFoundError:
                    pass
        for q in (ro_p, rw_p):
            with open(q, "wb") as f:
                f.write(payload)
        os.chmod(ro_dir, 0o500)
        try:
            g = run_gate(ro_p, blog, bs, sbe)
            ro_marker = os.path.exists(ro_p + ".INVALID")
        finally:
            os.chmod(ro_dir, 0o700)
        blob = g.stdout + g.stderr
        lines = [ln for ln in g.stdout.splitlines() if "CANNOT WRITE MARKER" in ln]
        check("(%s) read-only dir, %s -> rc %d, one marker-failure line, no traceback"
              % (cid, tag, want),
              g.returncode == want and len(lines) == 1 and "Traceback" not in blob
              and not ro_marker,
              "rc=%d line=%r" % (g.returncode, (lines[0] if lines else "")[:200]))
        g2 = run_gate(rw_p, blog, bs, sbe)
        m = rw_p + ".INVALID"
        mp = None
        if os.path.exists(m):
            try:
                mp = json.load(open(m))
            except (OSError, ValueError):
                mp = None
        okm = (isinstance(mp, dict) and mp.get("verdict") == want_verdict
               and mp.get("record") == os.path.abspath(rw_p))
        check("(%s) writable control, %s -> rc %d + well-formed marker"
              % (cid, tag, want),
              g2.returncode == want and okm
              and "CANNOT WRITE MARKER" not in (g2.stdout + g2.stderr),
              "rc=%d verdict=%s" % (g2.returncode, (mp or {}).get("verdict", "-")))
        print("     %s %s: readonly rc=%d marker=%s line=%s | writable rc=%d marker=%s"
              % (cid, tag, g.returncode, "written" if ro_marker else "absent",
                 "yes" if lines else "no", g2.returncode,
                 "written" if os.path.exists(m) else "absent"))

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