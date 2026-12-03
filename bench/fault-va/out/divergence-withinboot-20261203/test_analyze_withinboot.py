#!/usr/bin/env python3
"""test_analyze_withinboot.py - self-test for analyze_withinboot.py on synthetic artifacts.

The synthetic window is built byte for byte: a boot header, null bytes BEFORE the first request
window (so an analyzer that stripped nulls before slicing would shift every offset and read the
wrong lines), and four sends in two run directories:

  s1  cold, thinking wrap-up: pass-0 AND pass-1 counters, two first-window dumps
  s2  warm: no counters, a RAM restore, one dump
  s3  cold: pass-0 counters identical to s1, NO pass-1 (the C7 case: the old pass-union compare
      reported absent->present for every wrap-up key)
  s4  warm: no counters, same reply sha as s2 (the warm-to-warm grouping)
  s5  cold with a wrap-up: pass-0 differs from s1 on ONE key (chunk 2 gpu 0), pass-1 identical

It also writes six <path>.<n> float dumps and a spec trace with one block per engine request
(six blocks, two of them wrap-ups), then checks: counter parsing, pass detection, raw-byte window
slicing, the pass-0-only comparison, later-pass reporting, the cache-event counts, the dump
mapping and the numeric comparison, the trace split/first-differing-round, the sha grouping and
the CLI end to end (including --baseline-run).

Run: python3 test_analyze_withinboot.py    (exit 0 = all checks passed)
"""
from __future__ import annotations

import array
import importlib.util
import json
import os
import shutil
import struct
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


def prefill_pass(shift=0):
    """One prefill pass: chunks 1-3 on both gpus. shift moves gpu0 chunk 2's counters."""
    lines = []
    for chunk in (1, 2, 3):
        for gpu in (0, 1):
            groups = 10000 + chunk * 10 + gpu
            if chunk == 2 and gpu == 0:
                groups += shift
            lines.append(counter_line(chunk, gpu, groups, 4907520, groups, 13779, 210 + chunk))
            lines.append("strata prefill timing: chunk %d tokens 16384 wall 24181 ms gpu=%d"
                         " | experts_host 15068, PLE 0, host setup 6, host sync 269, host after 46"
                         % (chunk, gpu))
    return "\n".join(lines) + "\n"


def prompt_line(total, reused, read, gen):
    return ("strata serve: prompt %d tokens = %d reused + %d read in 208 ms (24.1 tok/s),"
            " %d generated in 13059 ms (39.2 tok/s), drafts accepted 351 of 470,"
            " 6 checkpoints helper=reqs=4941 rows=29726 bytes=304394240 timeouts=0 fallbacks=0\n"
            % (total, reused, read, gen))


CACHE_SKIP = ("strata serve: conversation cache: skip parking (RAM floor after capture:"
              " 100 MiB needed, 90 MiB free)\n")
CACHE_BORROW = ("strata serve: conversation cache: borrowed 120000 tokens from a parked"
                " conversation, which stays parked, in 10.0 ms; parked=1 bytes=100 borrowed=1\n")
CACHE_RAM_RESTORE = ("strata serve: conversation cache: restored 119914 tokens (RAM) in 300.0 ms;"
                     " parked=1 bytes=100\n")
CACHE_DISK_RESTORE = ("strata serve: conversation cache: restored 119914 tokens from disk"
                      " (conv-2.sess) in 800.0 ms: ok\n")
CACHE_DISK_PARK = ("strata serve: conversation cache: disk park streamed 120430 tokens idle to"
                   " /tmp/x/conv-2.sess in 2800.1 ms; generations=2 bytes=4775 evicted=0\n")


def build_window(root):
    raw = b"strata engine: boot noise\n" + b"\x00" * 8
    spans = {}

    start = len(raw)
    raw += (prefill_pass(0) + prompt_line(119919, 0, 119919, 564) + CACHE_SKIP + CACHE_BORROW).encode()
    raw += (prefill_pass(0) + prompt_line(120449, 120430, 19, 344)).encode()   # the wrap-up
    spans["s1"] = (start, len(raw))

    start = len(raw)
    raw += b"\x00" * 4
    raw += (prompt_line(119919, 119914, 5, 512) + CACHE_RAM_RESTORE).encode()
    spans["s2"] = (start, len(raw))

    start = len(raw)
    raw += (prefill_pass(0) + prompt_line(119919, 0, 119919, 500) + CACHE_DISK_RESTORE
            + CACHE_DISK_PARK).encode()
    spans["s3"] = (start, len(raw))

    start = len(raw)
    raw += (prompt_line(119919, 119914, 5, 498)).encode()
    spans["s4"] = (start, len(raw))

    start = len(raw)
    raw += (prefill_pass(2) + prompt_line(119919, 0, 119919, 588)).encode()
    raw += (prefill_pass(0) + prompt_line(120449, 120430, 19, 300)).encode()
    spans["s5"] = (start, len(raw))

    logdir = os.path.join(root, "logs")
    os.makedirs(logdir)
    elog = os.path.join(logdir, "DIV-A1-engine.log")
    with open(elog, "wb") as f:
        f.write(raw)
    return elog, spans


BASE_VEC = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
WARM_VEC = [0.0, 1.0, 2.0, 3.5, 4.0, 5.0, 6.0, 7.0]      # index 3 moves: same argmax, same top5
FLIP_VEC = [0.0, 1.0, 2.0, 0.1, 4.0, 5.0, 7.5, 6.9]      # argmax 6 (not 7), top5 overlap 4, max|d| 2.9


def write_dump(base, n, vec):
    with open("%s.%d" % (base, n), "wb") as f:
        f.write(struct.pack("<%df" % len(vec), *vec))


def build_dumps(root):
    base = os.path.join(root, "logs", "DIV-A1-firstlogits.txt")
    # s1 first, s1 wrap, s2, s3, s4, s5 first, s5 wrap
    for n, vec in enumerate((BASE_VEC, BASE_VEC, WARM_VEC, BASE_VEC, BASE_VEC,
                             FLIP_VEC, BASE_VEC)):
        write_dump(base, n, vec)
    return base


def build_trace(root):
    path = os.path.join(root, "logs", "DIV-A1-spectrace.txt")
    rounds_a = ["1 2 3", "4 5", "6"]
    rounds_b = ["1 2 3", "4 9", "6"]
    blocks = [
        (119919, rounds_a), (120449, ["99"]),     # s1 + its wrap-up
        (119919, rounds_a),                       # s2
        (119919, rounds_b),                       # s3: round 1 differs
        (119919, rounds_a),                       # s4
        (119919, rounds_a), (120449, ["99"]),     # s5 + its wrap-up
    ]
    with open(path, "w") as f:
        for prompt, rounds in blocks:
            f.write("# request prompt %d df2 1 spec 5\n" % prompt)
            for r, ids in enumerate(rounds):
                f.write("R %d 8 %d 0 3.100 2 1 | 0.10 0.10 0.10 0.10 0.10 0.10 0.10"
                        " | 1 2 3 4 5 6 7 | 0 | %s\n" % (100 + r, len(ids.split()) - 1, ids))
    return path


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
        dumps_base = build_dumps(root)
        trace_path = build_trace(root)
        raw = mod.read_elog(elog)

        # --- window slicing: raw byte offsets, nulls stripped after the slice
        seg_a = mod.window(raw, *spans["s1"])
        check("slice starts after the pre-window nulls",
              seg_a.startswith("strata prefill timing: chunk 1 gpu=0"), repr(seg_a[:40]))
        seg_b = mod.window(raw, *spans["s2"])
        check("nulls inside a window are stripped", "\x00" not in seg_b and "prompt" in seg_b)

        # --- counter parsing and pass detection
        ca = mod.parse_counters(seg_a)
        check("pass 0 has 6 counters (3 chunks x 2 gpus)",
              len(mod.pass0(ca)) == 6, str(sorted(mod.pass0(ca))))
        check("the wrap-up pass is detected as pass 1",
              sorted(mod.later_passes(ca)) == [1] and len(mod.later_passes(ca)[1]) == 6,
              str(sorted(mod.later_passes(ca))))
        check("counter tuple is groups_gu, groups_dn, maxr_gu, maxr_dn, ngx_gu, ngx_dn, experts, helper",
              mod.pass0(ca)[(1, 0)] == (10010, 10010, 4907520, 4907520, 10010, 10010, 13779, 211),
              str(mod.pass0(ca)[(1, 0)]))
        check("a warm window has no counters", mod.parse_counters(seg_b) == {})

        # --- prompt lines (one per engine request)
        pa = mod.parse_prompts(seg_a)
        check("s1 has two prompt lines (own + wrap-up)", len(pa) == 2, str(pa))
        check("warm prompt line parsed", mod.parse_prompts(seg_b)[0] == {
            "total": 119919, "reused": 119914, "read": 5, "generated": 512},
            str(mod.parse_prompts(seg_b)))

        # --- cache events (C6)
        check("s1 cache events: skip_parking + borrowed",
              mod.parse_cache_events(seg_a) == {"borrowed": 1, "skip_parking": 1},
              str(mod.parse_cache_events(seg_a)))
        check("s2 cache events: a RAM restore only",
              mod.parse_cache_events(seg_b) == {"ram_restore": 1},
              str(mod.parse_cache_events(seg_b)))
        seg_c = mod.window(raw, *spans["s3"])
        check("s3 cache events: a DISK restore plus a disk park",
              mod.parse_cache_events(seg_c) == {"disk_restore": 1, "disk_park": 1},
              str(mod.parse_cache_events(seg_c)))

        # --- records + pass-0 comparison
        run1 = os.path.join(root, "records", "run1")
        run2 = os.path.join(root, "records", "run2")
        write_record(run1, "DIV1", [req(0, spans["s1"], 252.7, "a" * 64),
                                    req(1, spans["s2"], 26.6, "b" * 64)])
        write_record(run2, "DIV2", [req(0, spans["s3"], 20.1, "c" * 64),
                                    req(1, spans["s4"], 18.4, "b" * 64)])
        write_record(os.path.join(root, "records", "run3"), "DIV3",
                     [req(0, spans["s5"], 250.5, "e" * 64)])
        sends = mod.collect([run1, run2, os.path.join(root, "records", "run3")], raw)
        check("five sends collected (meta files skipped)", len(sends) == 5, str(len(sends)))
        check("send 1 is cold", sends[0]["cold"] is True)
        check("send 2 is warm", sends[1]["cold"] is False)
        check("send 4 is warm", sends[3]["cold"] is False)

        s1, s2, s3, s4, s5 = sends
        # C7: s1 and s3 have identical pass 0 but s3 has no wrap-up pass. The old union compare
        # reported absent->present for every pass-1 key; the pass-0 compare must say identical.
        check("C7: pass-0 of s1 and s3 is identical",
              mod.diff_map(mod.pass0(s1["counters"]), mod.pass0(s3["counters"]))[1] == [],
              str(mod.diff_map(mod.pass0(s1["counters"]), mod.pass0(s3["counters"]))))
        nkeys_full, diff_full = mod.diff_map(s1["counters"], s3["counters"])
        check("C7: the FULL maps differ only by the missing pass 1 (the false positive)",
              len(diff_full) == 6 and all(k[0] == 1 for k in diff_full), str(diff_full))
        nkeys, diff = mod.diff_map(mod.pass0(s1["counters"]), mod.pass0(s5["counters"]))
        check("s1 vs s5 pass 0 differs on exactly one key", len(diff) == 1, str(diff))
        check("that key is chunk 2 gpu 0", diff and diff[0] == (2, 0), str(diff[:1]))
        fd = mod.field_diff(mod.pass0(s1["counters"]), mod.pass0(s5["counters"]), diff[0])
        check("the differing fields are groups/ngx only",
              len(fd) == 4 and all(x.startswith(("groups_", "ngx_")) for x in fd), str(fd))
        check("s1 and s5 pass 1 is identical",
              mod.diff_map(mod.later_passes(s1["counters"])[1],
                           mod.later_passes(s5["counters"])[1])[1] == [])

        # --- first logits (C1)
        dumps = mod.find_dumps(dumps_base)
        check("seven dumps found in .n order", [i for i, _ in dumps] == list(range(7)),
              str([i for i, _ in dumps]))
        assign, note = mod.map_dumps(dumps, sends)
        roles = [(s["n"], role) for s, role, _, _ in assign]
        check("dumps mapped by prompt-line count (2,1,1,1,2)",
              roles == [(1, "first"), (1, "wrap"), (2, "first"), (3, "first"),
                        (4, "first"), (5, "first"), (5, "wrap")], str(roles))
        va, vb = mod.load_floats("%s.0" % dumps_base), mod.load_floats("%s.1" % dumps_base)
        maxd, ama, amb, ov, k = mod.compare_vectors(va, vb)
        check("identical dumps: max|delta| 0, same argmax, top5 5/5",
              maxd == 0.0 and ama == amb == 7 and (ov, k) == (5, 5),
              "%s %s %s %s %s" % (maxd, ama, amb, ov, k))
        maxd, ama, amb, ov, k = mod.compare_vectors(va, mod.load_floats("%s.2" % dumps_base))
        check("warm dump: max|delta| 0.5, same argmax, top5 5/5",
              abs(maxd - 0.5) < 1e-6 and ama == amb == 7 and (ov, k) == (5, 5),
              "%s %s %s %s %s" % (maxd, ama, amb, ov, k))
        maxd, ama, amb, ov, k = mod.compare_vectors(va, mod.load_floats("%s.5" % dumps_base))
        check("flip dump: argmax 7 vs 6, top5 overlap 4/5, max|delta| 2.9",
              abs(maxd - 2.9) < 1e-6 and (ama, amb) == (7, 6) and (ov, k) == (4, 5),
              "%s %s %s %s %s" % (maxd, ama, amb, ov, k))

        # --- spec trace (C2)
        blocks = mod.parse_trace(trace_path)
        check("seven trace blocks (two of them wrap-ups)", len(blocks) == 7, str(len(blocks)))
        check("round ids parsed from the last field",
              blocks[0]["rounds"] == [[1, 2, 3], [4, 5], [6]], str(blocks[0]["rounds"]))
        tassign, tnote = mod.map_blocks(blocks, sends)
        per_send = [(s["n"], len(got)) for s, got in tassign if s is not None]
        check("trace blocks mapped 2,1,1,1,2 to the sends",
              per_send == [(1, 2), (2, 1), (3, 1), (4, 1), (5, 2)], str(per_send))
        ref = tassign[0][1][0]["rounds"]
        s3_rounds = tassign[2][1][0]["rounds"]
        first_diff = next((r for r in range(min(len(ref), len(s3_rounds)))
                           if ref[r] != s3_rounds[r]), None)
        check("s3 first differing round is 1 with ids [4, 9]",
              first_diff == 1 and s3_rounds[1] == [4, 9], str(first_diff))

        # --- sha grouping
        groups = {}
        for s in sends:
            groups.setdefault(s["sha"], []).append(s["n"])
        check("four distinct shas over five sends", len(groups) == 4, str(groups))
        check("the two warm sends share a sha", groups.get("b" * 64) == [2, 4], str(groups))

        # --- CLI end to end, with a baseline
        baseline = os.path.join(root, "records", "baseline")
        write_record(baseline, "A1", [req(0, spans["s3"], 250.1, "d" * 64)])
        proc = subprocess.run([sys.executable, ANALYZER, "--elog", elog,
                               "--run", run1, "--run", run2, "--run", os.path.join(root, "records", "run3"),
                               "--spec-trace", trace_path,
                               "--first-logits", dumps_base,
                               "--baseline-run", baseline],
                              capture_output=True, text=True)
        out = proc.stdout
        check("CLI exit 0", proc.returncode == 0, proc.stderr[-400:])
        check("CLI reports the first differing key", "chunk 2 gpu 0" in out, out[-1500:])
        check("CLI reports the warm pair as not comparable", "NOT COMPARABLE" in out)
        check("CLI reports warm-to-warm IDENTICAL", "warm-to-warm IDENTICAL" in out)
        check("CLI reports DIVERGENT over all sends", "DIVERGENT" in out)
        check("CLI maps the dumps and compares them", "mapped by prompt-line count" in out
              and "same (7)" in out and "7 vs 6" in out, out[-2500:])
        check("CLI reports the trace's first differing round", "round 1" in out, out[-2000:])
        check("CLI prints the baseline comparison", "cold send vs baselines" in out
              and "baseline/A1" in out and "identical" in out, out[-1500:])
        check("CLI reports the cache events on the request rows", "skip_parking1" in out
              and "disk_restore1" in out, out[:2000])

        # --- a missing run dir is tolerated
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
