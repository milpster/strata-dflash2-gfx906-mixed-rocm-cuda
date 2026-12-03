#!/usr/bin/env python3
"""test_analyze_withinboot.py - self-test for analyze_withinboot.py on a synthetic elog.

The synthetic log is built byte for byte: a boot header, null bytes BEFORE the first request
window (so an analyzer that stripped nulls before slicing would shift every offset and read the
wrong lines), a cold request with two prefill passes, a warm request with no counters and nulls
inside its window, and a second cold request whose chunk 2 on gpu 0 differs by 2 routed pairs.

Asserts: counter parsing, pass detection, raw-byte window slicing, the pairwise first-differing
key, the not-comparable case for a warm request, the sha grouping, and the CLI end to end.

Run: python3 test_analyze_withinboot.py    (exit 0 = all checks passed)
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYZER = os.path.join(HERE, "analyze_withinboot.py")

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print("PASS %s" % name)
    else:
        print("FAIL %s %s" % (name, detail))
        FAILS.append(name)


def load_module():
    spec = importlib.util.spec_from_file_location("analyze_withinboot", ANALYZER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def counter_line(chunk, gpu, groups, maxr, ngx, experts, helper):
    return ("strata prefill timing: chunk %d gpu=%d MMQ groups gate/up %d down %d"
            " | sum(maxr) gate/up %d down %d"
            " | sum(ngx) gate/up %d down %d"
            " | experts %d blobs 27456793600 (26184.8 MiB)"
            " | pool hit 15817190400 miss 27888204800"
            " | helper-held %d pairs (398.5 MiB, not pool-counted) this chunk"
            " | gpu ms: wait-copy 215 gemm-gu 4657 gemm-dn 2339 dequant 643 grouping 321"
            % (chunk, gpu, groups, groups, maxr, maxr, ngx, ngx, experts, helper))


def cold_block(shift=0):
    """One prefill pass: chunks 1-3 on both gpus. shift moves gpu0 chunk 2's counters."""
    lines = []
    for chunk in (1, 2, 3):
        for gpu in (0, 1):
            groups = 10000 + chunk * 10 + gpu
            if chunk == 2 and gpu == 0:
                groups += shift
            maxr = 4907520
            ngx = groups
            lines.append(counter_line(chunk, gpu, groups, maxr, ngx, 13779, 210 + chunk))
            lines.append("strata prefill timing: chunk %d tokens 16384 wall 24181 ms gpu=%d"
                         " | experts_host 15068, PLE 0, host setup 6, host sync 269, host after 46"
                         % (chunk, gpu))
    return "\n".join(lines) + "\n"


def prompt_line(total, reused, read, gen):
    return ("strata serve: prompt %d tokens = %d reused + %d read in 208 ms (24.1 tok/s),"
            " %d generated in 13059 ms (39.2 tok/s), drafts accepted 351 of 470,"
            " 6 checkpoints helper=reqs=4941 rows=29726 bytes=304394240 timeouts=0 fallbacks=0\n"
            % (total, reused, read, gen))


def build_window(root):
    raw = b"strata engine: boot noise\n" + b"\x00" * 8
    spans = {}

    start = len(raw)
    raw += (cold_block(0) + prompt_line(119919, 0, 119919, 564)).encode()
    raw += (cold_block(0)).encode()          # the wrap-up prefill: a second pass, chunk 1 again
    spans["a"] = (start, len(raw))

    start = len(raw)
    raw += b"\x00" * 4
    raw += (prompt_line(119919, 119914, 5, 512)).encode()
    spans["b"] = (start, len(raw))

    start = len(raw)
    raw += (cold_block(2) + prompt_line(119919, 0, 119919, 588)).encode()
    raw += (cold_block(0)).encode()          # the same wrap-up pass as A, so only chunk 2 differs
    spans["c"] = (start, len(raw))

    start = len(raw)
    raw += (prompt_line(119919, 119914, 5, 512)).encode()
    spans["d"] = (start, len(raw))

    logdir = os.path.join(root, "logs")
    os.makedirs(logdir)
    elog = os.path.join(logdir, "DIV-A1-engine.log")
    with open(elog, "wb") as f:
        f.write(raw)
    return elog, spans


def write_record(run_dir, arm, requests):
    os.makedirs(run_dir, exist_ok=True)
    rec = {"arm": arm, "leg": "tg120k", "kind": "tg", "ctx": 663838,
           "max_tokens": 1024, "requests": requests}
    with open(os.path.join(run_dir, "%s-tg120k.json" % arm), "w") as f:
        json.dump(rec, f)
    # a per-request meta file must NOT be read as a record
    with open(os.path.join(run_dir, "%s-tg120k-req0.meta.json" % arm), "w") as f:
        json.dump({"index": 0, "arm": arm}, f)


def req(index, span, wall, sha):
    return {"index": index, "wall_s": wall, "response_sha256": sha,
            "elog_start": span[0], "elog_end": span[1]}


def main():
    mod = load_module()
    root = tempfile.mkdtemp(prefix="withinboot-selftest-", dir="/tmp/opencode")
    try:
        elog, spans = build_window(root)
        raw = mod.read_elog(elog)

        # --- window slicing: raw byte offsets, nulls stripped after the slice
        seg_a = mod.window(raw, *spans["a"])
        check("slice A starts after the pre-window nulls",
              seg_a.startswith("strata prefill timing: chunk 1 gpu=0"), repr(seg_a[:40]))
        seg_b = mod.window(raw, *spans["b"])
        check("nulls inside a window are stripped", "\x00" not in seg_b and "prompt" in seg_b)

        # --- counter parsing and pass detection
        ca = mod.parse_counters(seg_a)
        check("pass 0 has 6 counters (3 chunks x 2 gpus)",
              sum(1 for k in ca if k[0] == 0) == 6, str(sorted(ca)))
        check("second chunk 1 opens pass 1",
              (1, 1, 0) in ca and sum(1 for k in ca if k[0] == 1) == 6, str(sorted(ca)))
        check("counter tuple is groups_gu, groups_dn, maxr_gu, maxr_dn, ngx_gu, ngx_dn, experts, helper",
              ca[(0, 1, 0)] == (10010, 10010, 4907520, 4907520, 10010, 10010, 13779, 211),
              str(ca[(0, 1, 0)]))
        check("a warm window has no counters", mod.parse_counters(seg_b) == {})

        # --- prompt line
        pb = mod.parse_prompt(seg_b)
        check("warm prompt line parsed", pb == {"total": 119919, "reused": 119914,
                                               "read": 5, "generated": 512}, str(pb))

        # --- records + pairwise comparison
        run1 = os.path.join(root, "records", "run1")
        run2 = os.path.join(root, "records", "run2")
        write_record(run1, "DIV1", [req(0, spans["a"], 252.7, "a" * 64),
                                    req(1, spans["b"], 26.6, "b" * 64)])
        write_record(run2, "DIV2", [req(0, spans["c"], 20.1, "c" * 64),
                                    req(1, spans["d"], 18.4, "b" * 64)])
        sends = mod.collect([run1, run2], raw)
        check("four sends collected (meta files skipped)", len(sends) == 4, str(len(sends)))
        check("send 1 is cold", sends[0]["cold"] is True)
        check("send 2 is warm", sends[1]["cold"] is False)

        cc = sends[2]["counters"]
        keys = set(ca) | set(cc)
        diff = sorted((k for k in keys if ca.get(k) != cc.get(k)), key=lambda k: (k[1], k[0], k[2]))
        check("A vs C differs on exactly one key", len(diff) == 1, str(diff))
        check("first differing key is chunk 2 gpu 0", diff and diff[0][1:] == (2, 0), str(diff[:1]))
        fd = mod.field_diff(ca, cc, diff[0])
        check("the differing fields are groups/ngx only",
              len(fd) == 4 and all(x.startswith(("groups_", "ngx_")) for x in fd), str(fd))

        # --- sha grouping
        groups = {}
        for s in sends:
            groups.setdefault(s["sha"], []).append(s["n"])
        check("three distinct shas over four sends", len(groups) == 3, str(groups))
        check("the two warm sends share a sha", groups.get("b" * 64) == [2, 4], str(groups))

        # --- CLI end to end
        proc = subprocess.run([sys.executable, ANALYZER, "--elog", elog,
                               "--run", run1, "--run", run2],
                              capture_output=True, text=True)
        out = proc.stdout
        check("CLI exit 0", proc.returncode == 0, proc.stderr[-400:])
        check("CLI reports the first differing key", "chunk 2 gpu 0" in out, out[-800:])
        check("CLI reports the warm pair as not comparable", "NOT COMPARABLE" in out)
        check("CLI reports warm-to-warm IDENTICAL", "warm-to-warm IDENTICAL" in out)
        check("CLI reports DIVERGENT over all sends", "DIVERGENT" in out)
        check("CLI notes the trace files absent", "ABSENT" in out)

        # --- missing run dir is tolerated
        proc2 = subprocess.run([sys.executable, ANALYZER, "--elog", elog,
                                "--run", run1, "--run", os.path.join(root, "records", "nope")],
                               capture_output=True, text=True)
        check("a missing run dir is tolerated", proc2.returncode == 0 and "requests  2" in proc2.stdout,
              proc2.stdout[-400:])
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if FAILS:
        print("\n%d FAILED: %s" % (len(FAILS), ", ".join(FAILS)))
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
