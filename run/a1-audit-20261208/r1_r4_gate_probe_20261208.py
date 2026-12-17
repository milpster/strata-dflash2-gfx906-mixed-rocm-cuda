#!/usr/bin/env python3
"""R1/R4 probe for bench/fault-va/speed_window_leg_gate.py (audit 2026-12-08).

CPU only. Fixtures live under run/a1-audit-20261208/probes-r1r4-20261208/ and are
copies made here; no banked record or engine log is touched.

Every case prints: CASE | rc | marker | traceback | reason | last output line.
Race cases (file deleted/truncated between stat and read) are done in-process by
patching os.path.getsize in the loaded gate module, so they are deterministic.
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
GATE = os.path.join(ROOT, "bench/fault-va/speed_window_leg_gate.py")
PROBE = os.path.join(ROOT, "run/a1-audit-20261208/probes-r1r4-20261208")
RESULTS = []

def load_gate():
    spec = importlib.util.spec_from_file_location("speed_gate", GATE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def setup():
    shutil.rmtree(PROBE, ignore_errors=True)
    os.makedirs(PROBE)
    prefix = b"boot prefix\x00padding\n"
    lines = b"".join(b"[strata] done: req %d\n" % i for i in range(3))
    blog = os.path.join(PROBE, "boot.log")
    with open(blog, "wb") as f:
        f.write(prefix + lines)
    rec = os.path.join(PROBE, "rec.json")
    with open(rec, "w") as f:
        json.dump({"arm": "cmp-prev", "leg": "p1-pp80k", "wall_s": 1.0,
                   "requests": [{"i": i} for i in range(3)]}, f)
    return blog, len(prefix), os.path.getsize(blog), rec

def fresh(rec, tag, mutate=None):
    p = os.path.join(PROBE, "rec-%s.json" % tag)
    with open(rec) as f:
        d = json.load(f)
    if mutate is not None:
        mutate(d)
    with open(p, "w") as f:
        json.dump(d, f)
    return p

def record(case, rc, marker, traceback, reason, last):
    RESULTS.append((case, rc, marker, traceback, reason, last))

def run_sub(case, rec, blog, bs, be=None):
    args = [sys.executable, GATE, "--record", rec, "--blog", blog, "--bs", str(bs)]
    if be is not None:
        args += ["--be", str(be)]
    g = subprocess.run(args, capture_output=True, text=True)
    blob = g.stdout + g.stderr
    marker = os.path.exists(rec + ".INVALID")
    reason = ""
    if marker:
        try:
            reason = json.load(open(rec + ".INVALID")).get("reason", "")
        except Exception:
            reason = "?"
    last = blob.strip().splitlines()[-1] if blob.strip() else ""
    record(case, g.returncode, marker, "Traceback" in blob, reason, last)

def run_inproc(case, gate, rec, blog, bs, be, patch):
    old = gate.os.path.getsize
    gate.os.path.getsize = patch(old)
    buf = io.StringIO()
    rc, exc, tb = None, "", False
    argv = ["gate", "--record", rec, "--blog", blog, "--bs", str(bs)]
    if be is not None:
        argv += ["--be", str(be)]
    old_argv = sys.argv
    sys.argv = argv
    try:
        with redirect_stdout(buf), redirect_stderr(buf):
            rc = gate.main()
    except Exception as e:  # an escaping exception is the failure under test
        exc, tb = repr(e), True
    finally:
        sys.argv = old_argv
        gate.os.path.getsize = old
    blob = buf.getvalue()
    marker = os.path.exists(rec + ".INVALID")
    reason = ""
    if marker:
        try:
            reason = json.load(open(rec + ".INVALID")).get("reason", "")
        except Exception:
            reason = "?"
    last = blob.strip().splitlines()[-1] if blob.strip() else exc
    record(case, rc if rc is not None else "EXC", marker, tb, reason, last)

def main():
    blog, bs, be, rec = setup()
    gate = load_gate()

    # ---- R1: unreadable / deleted / symlinks ----
    unread = os.path.join(PROBE, "unreadable.log")
    shutil.copyfile(blog, unread)
    os.chmod(unread, 0o000)
    try:
        run_sub("R1 unreadable blog (chmod 000)", fresh(rec, "unreadable"), unread, bs, be)
    finally:
        os.chmod(unread, 0o600)

    dead = os.path.join(PROBE, "dangling.log")
    if os.path.lexists(dead):
        os.unlink(dead)
    os.symlink(os.path.join(PROBE, "does-not-exist.log"), dead)
    run_sub("R1 dangling symlink blog", fresh(rec, "dangling"), dead, bs, be)

    live = os.path.join(PROBE, "live-symlink.log")
    if os.path.lexists(live):
        os.unlink(live)
    os.symlink(blog, live)
    run_sub("R1 symlink to valid blog (sanity CLEAN)", fresh(rec, "livesym"), live, bs, be)

    # deleted between stat and read (fixed-slice mode): first getsize unlinks, then raises
    def del_on_stat(old):
        calls = {"n": 0}
        def patched(p):
            calls["n"] += 1
            if calls["n"] == 1:
                n = old(p)
                os.unlink(p)
                return n
            return old(p)
        return patched
    race_blog = os.path.join(PROBE, "deleted.log")
    shutil.copyfile(blog, race_blog)
    run_inproc("R1 deleted between stat and read", gate, fresh(rec, "delrace"),
               race_blog, bs, be, del_on_stat)

    # deleted during poll (be omitted): the poll's getsize raises
    def del_on_first_poll(old):
        calls = {"n": 0}
        def patched(p):
            calls["n"] += 1
            if calls["n"] == 2:
                os.unlink(p)
            return old(p)
        return patched
    poll_blog = os.path.join(PROBE, "deleted-poll.log")
    shutil.copyfile(blog, poll_blog)
    run_inproc("R1 deleted during poll", gate, fresh(rec, "pollrace"),
               poll_blog, bs, None, del_on_first_poll)

    # truncated between stat and read: getsize reports full size, then file shrinks
    def shrink_on_stat(old):
        calls = {"n": 0}
        def patched(p):
            calls["n"] += 1
            n = old(p)
            if calls["n"] == 1:
                with open(p, "r+b") as f:
                    f.truncate(bs + 1)
            return n
        return patched
    shrink_blog = os.path.join(PROBE, "shrunk.log")
    shutil.copyfile(blog, shrink_blog)
    run_inproc("R1 truncated between stat and read", gate, fresh(rec, "shrink"),
               shrink_blog, bs, be, shrink_on_stat)

    # non-OSError-shaped escapes: record JSON that is not an object
    bad_rec = os.path.join(PROBE, "rec-list.json")
    json.dump([1, 2, 3], open(bad_rec, "w"))
    run_sub("EDGE record JSON is a list", bad_rec, blog, bs, be)
    bad_rec2 = os.path.join(PROBE, "rec-str.json")
    json.dump("abc", open(bad_rec2, "w"))
    run_sub("EDGE record JSON is a string", bad_rec2, blog, bs, be)

    # blog is a directory (stat-able, unreadable as a file)
    dblog = os.path.join(PROBE, "blogdir")
    os.makedirs(dblog, exist_ok=True)
    run_sub("EDGE blog is a directory", fresh(rec, "blogdir"), dblog, 0, None)

    # negative --bs
    run_sub("EDGE negative --bs", fresh(rec, "negbs"), blog, -5, None)

    # ---- R4: requests schema ----
    run_sub("R4 requests = list of 3 dicts (CLEAN)",
            fresh(rec, "good"), blog, bs, be)
    run_sub("R4 list of dicts with EXTRA keys (CLEAN)",
            fresh(rec, "extra", lambda d: [r.update({"unexpected": 1, "x": [1]})
                                           for r in d["requests"]]), blog, bs, be)
    run_sub("R4 requests = 'abc'", fresh(rec, "s", lambda d: d.update(requests="abc")),
            blog, bs, be)
    run_sub("R4 requests = dict of 3", fresh(rec, "d", lambda d: d.update(
        requests={"a": 1, "b": 2, "c": 3})), blog, bs, be)
    run_sub("R4 requests = int 3", fresh(rec, "i", lambda d: d.update(requests=3)),
            blog, bs, be)
    run_sub("R4 requests = list with one non-dict",
            fresh(rec, "mixed", lambda d: d.update(requests=[{"a": 1}, "x", {"b": 2}])),
            blog, bs, be)
    run_sub("R4 requests = list of lists",
            fresh(rec, "lists", lambda d: d.update(requests=[[1], [2], [3]])), blog, bs, be)
    run_sub("R4 requests absent", fresh(rec, "absent", lambda d: d.pop("requests")),
            blog, bs, be)
    run_sub("R4 requests = null", fresh(rec, "null", lambda d: d.update(requests=None)),
            blog, bs, be)
    run_sub("R4 requests = []", fresh(rec, "empty", lambda d: d.update(requests=[])),
            blog, bs, be)
    run_sub("R4 requests = 2 dicts, 2 done (CLEAN)",
            fresh(rec, "two", lambda d: d.update(requests=[{}, {}])), blog, bs, be - 1)

    w = max(len(r[0]) for r in RESULTS)
    print("%-*s | %-3s | %-6s | %-3s | %-18s | %s" % (w, "CASE", "RC", "MARKER",
          "TB", "REASON", "LAST LINE"))
    for case, rc, marker, tb, reason, last in RESULTS:
        print("%-*s | %-3s | %-6s | %-3s | %-18s | %s" % (w, case, rc,
              "yes" if marker else "no", "YES" if tb else "no", reason, last[:150]))
    fails = [r for r in RESULTS if r[3] or (r[0].startswith("R1") and r[1] == 1)]
    print()
    print("CASES=%d  ESCAPES/TRACEBACKS=%d" % (len(RESULTS), len(fails)))
    return 1 if fails else 0

if __name__ == "__main__":
    raise SystemExit(main())
