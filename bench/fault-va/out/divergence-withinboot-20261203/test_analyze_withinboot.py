#!/usr/bin/env python3
"""test_analyze_withinboot.py - self-test for analyze_withinboot.py on synthetic artifacts.

The synthetic window is built byte for byte: a boot header, null bytes BEFORE the first request
window (so an analyzer that stripped nulls before slicing would shift every offset and read the
wrong lines), and six sends in three run directories:

  s1  cold, wrap-up: request 0 has pass 0 AND a second pass, request 1 is the wrap read logged as
      absolute chunk 9 (534 tokens), two first-window dumps
  s2  warm: no counters, a RAM restore, one dump
  s3  cold: request-0 pass-0 counters identical to s1, no second pass (the C7 case)
  s4  warm: no counters, same reply sha as s2 (the warm-to-warm grouping)
  s5  cold with wrap: pass 0 differs from s1 on ONE key (chunk 2 gpu 0), wrap read at chunk 9
  s6  warm with wrap: the DIV-A1 send-5 shape - the ONLY counters are the wrap read's chunk 9,
      which the pre-C8 keying filed as pass 0 and compared against a cold send (18 false keys)

It also writes nine <path>.<n> float dumps (three deliberately different vectors, to exercise the
max|delta| / top-5-restricted delta / top-1 margin statistics) and a spec trace with one block per
engine request (nine blocks, three of them wrap-ups), then checks: counter parsing, the
(request, pass, relative chunk, gpu) keying, raw-byte window slicing, the request-0 pass-0
comparison, later-pass and wrap-request reporting, the cache-event counts, the dump mapping and
the C9 statistics, the trace split/first-differing-round, the sha grouping and the CLI end to end
(including --baseline-run).

Run: python3 test_analyze_withinboot.py    (exit 0 = all checks passed)
"""
from __future__ import annotations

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


def prefill_pass(first_chunk=1, size=16384, shift=0, chunks=3):
    """One prefill pass starting at an absolute chunk number (the number is boot-wide)."""
    lines = []
    for i in range(chunks):
        chunk = first_chunk + i
        tokens = size if i < chunks - 1 else size
        for gpu in (0, 1):
            groups = 10000 + i * 10 + gpu
            if i == 1 and gpu == 0:
                groups += shift
            lines.append("strata prefill timing: chunk %d tokens %d wall 24181 ms gpu=%d"
                         " | experts_host 15068, PLE 0, host setup 6, host sync 269, host after 46"
                         % (chunk, tokens, gpu))
            lines.append(counter_line(chunk, gpu, groups, tokens * 300, groups, 13779, 210 + i))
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


def wrap_read(first_chunk=9, tokens=534):
    return prefill_pass(first_chunk=first_chunk, size=tokens, chunks=1)


def build_window(root):
    raw = b"strata engine: boot noise\n" + b"\x00" * 8
    spans = {}

    start = len(raw)
    raw += (prefill_pass() + prefill_pass()          # request 0: pass 0, then a second pass
            + prompt_line(119919, 0, 119919, 564) + CACHE_SKIP + CACHE_BORROW).encode()
    raw += (wrap_read() + prompt_line(120449, 120430, 19, 344)).encode()   # request 1: the wrap
    spans["s1"] = (start, len(raw))

    start = len(raw)
    raw += b"\x00" * 4
    raw += (prompt_line(119919, 119914, 5, 512) + CACHE_RAM_RESTORE).encode()
    spans["s2"] = (start, len(raw))

    start = len(raw)
    raw += (prefill_pass() + prompt_line(119919, 0, 119919, 500) + CACHE_DISK_RESTORE
            + CACHE_DISK_PARK).encode()
    spans["s3"] = (start, len(raw))

    start = len(raw)
    raw += (prompt_line(119919, 119914, 5, 498)).encode()
    spans["s4"] = (start, len(raw))

    start = len(raw)
    # request 0: pass 0 differs from s1 on one key; pass 1 is identical to s1's pass 1, so the
    # later-pass comparison has a pair where BOTH sides have a pass >= 1.
    raw += (prefill_pass(shift=2) + prefill_pass()
            + prompt_line(119919, 0, 119919, 588)).encode()
    raw += (wrap_read() + prompt_line(120449, 120431, 18, 300)).encode()
    spans["s5"] = (start, len(raw))

    start = len(raw)
    raw += (prompt_line(119919, 119914, 5, 477)).encode()
    raw += (wrap_read(tokens=534) + prompt_line(120449, 119914, 535, 401)).encode()
    spans["s6"] = (start, len(raw))

    logdir = os.path.join(root, "logs")
    os.makedirs(logdir)
    elog = os.path.join(logdir, "DIV-A1-engine.log")
    with open(elog, "wb") as f:
        f.write(raw)
    return elog, spans


BASE_VEC = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
WARM_VEC = [0.0, 1.0, 2.0, 3.5, 4.0, 5.0, 6.0, 7.0]      # index 3 moves: same argmax, same top5
KNIFE_VEC = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.4, 6.5]     # argmax 7, margin 0.1: marginal
FLIP_VEC = [0.0, 1.0, 2.0, 0.1, 4.0, 5.0, 7.5, 6.9]      # argmax 6 (not 7), top5 overlap 4, max|d| 2.9


def write_dump(base, n, vec):
    with open("%s.%d" % (base, n), "wb") as f:
        f.write(struct.pack("<%df" % len(vec), *vec))


def build_dumps(root):
    base = os.path.join(root, "logs", "DIV-A1-firstlogits.txt")
    # s1 first, s1 wrap, s2, s3, s4, s5 first, s5 wrap, s6 first, s6 wrap
    vecs = (BASE_VEC, BASE_VEC, WARM_VEC, BASE_VEC, BASE_VEC,
            FLIP_VEC, BASE_VEC, KNIFE_VEC, BASE_VEC)
    for n, vec in enumerate(vecs):
        write_dump(base, n, vec)
    return base


# --- the logits dump (STRATA_LOGITS_DUMP, verify.cpp:3673 at 321023f602) -----------------
# V=8 rows, three rows per record: one clean set (every margin > 0.48) and one knife-edge set
# (two rows below 0.48), so G4 has a falsifiable fixture.
DUMP_CLEAN = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0],   # margin 9.0
              [0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0],       # margin 5.0
              [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]       # margin 1.0, argmax 7
DUMP_DIFF = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.5],       # differs at row 0, column 7
             [0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
             [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]
DUMP_KNIFE = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],       # margin 1.0: above the ceiling
              [0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 5.1, 0.0],       # margin 0.1: below
              [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 3.2]]       # margin 0.2: below, argmax 7


def dump_record(rec, pos, rows):
    """One STRATA_LOGITS_DUMP record, byte for byte as verify.cpp writes it."""
    V = len(rows[0])
    b = struct.pack("<iiiiq", 0x53474F4C, len(rows), V, rec, pos)
    for r in rows:
        b += struct.pack("<%df" % V, *r)
    return b


def build_logits_dump(root, name="DIV-A2-logits.bin"):
    """Nine records over six sends (2,1,1,1,2,2) aligned with this fixture's prompt lines.

    Warm sends: s2 and s4 are byte-identical (the duplicate pair); s3 differs at record 0 row 0
    column 7; s5 agrees at record 0 and differs at record 1 (the "record 0 agrees, a later record
    differs" case); s6 carries the knife-edge rows (G4).
    """
    # pos0 restarts at every send boundary, exactly as the engine does (each send begins again at
    # the prompt end), so the restart groups agree with the prompt-line counts.
    recs = [
        dump_record(0, 119919, DUMP_CLEAN),   # s1 (cold) own prompt
        dump_record(1, 120438, DUMP_CLEAN),   # s1 wrap
        dump_record(2, 119919, DUMP_CLEAN),   # s2
        dump_record(3, 119919, DUMP_DIFF),    # s3: record 0 differs
        dump_record(4, 119919, DUMP_CLEAN),   # s4: duplicate of s2
        dump_record(5, 119919, DUMP_CLEAN),   # s5 record 0: same as s2
        dump_record(6, 120440, DUMP_DIFF),    # s5 record 1 (wrap re-read): differs
        dump_record(7, 119919, DUMP_KNIFE),   # s6 record 0: knife-edge
        dump_record(8, 120440, DUMP_KNIFE),   # s6 record 1: knife-edge
    ]
    logdir = os.path.join(root, "logs")
    os.makedirs(logdir, exist_ok=True)
    path = os.path.join(logdir, name)
    with open(path, "wb") as f:
        f.write(b"".join(recs))
    return path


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
        (119919, rounds_a), (120449, ["99"]),     # s6 + its wrap-up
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
        logits_dump = build_logits_dump(root)
        raw = mod.read_elog(elog)

        # --- window slicing: raw byte offsets, nulls stripped after the slice
        seg_a = mod.window(raw, *spans["s1"])
        check("slice starts after the pre-window nulls",
              seg_a.startswith("strata prefill timing: chunk 1 tokens"), repr(seg_a[:40]))
        seg_b = mod.window(raw, *spans["s2"])
        check("nulls inside a window are stripped", "\x00" not in seg_b and "prompt" in seg_b)

        # --- counter parsing and the C8 keying
        ca = mod.parse_counters(seg_a)
        check("request 0 pass 0 has 6 counters (3 chunks x 2 gpus)",
              len(mod.primary(ca)) == 6, str(sorted(mod.primary(ca))))
        check("request 0 pass 1 is detected (the second pass in the same request)",
              len(mod.later_passes(ca).get(1, {})) == 6, str(sorted(mod.later_passes(ca))))
        check("the wrap read (absolute chunk 9) is request 1, not pass 0",
              list(mod.wrap_requests(ca)) == [1]
              and len(mod.wrap_requests(ca)[1][0]) == 2
              and all(k[0] == 1 for k in mod.wrap_requests(ca)[1][0]),
              str(mod.wrap_requests(ca)))
        check("the wrap read's relative chunk is 1 and its token count is 534",
              mod.wrap_requests(ca)[1][0][(1, 0)][-1] == 534, str(mod.wrap_requests(ca)[1][0][(1, 0)]))
        check("no chunk 9 key leaks into request-0 pass 0",
              all(k[0] <= 3 for k in mod.primary(ca)), str(sorted(mod.primary(ca))))
        check("counter tuple is groups_gu, groups_dn, maxr_gu, maxr_dn, ngx_gu, ngx_dn, experts,helper,tokens",
              mod.primary(ca)[(1, 0)] == (10000, 10000, 4915200, 4915200, 10000, 10000, 13779, 210, 16384),
              str(mod.primary(ca)[(1, 0)]))
        check("a warm window has no counters", mod.parse_counters(seg_b) == {})
        seg_f = mod.window(raw, *spans["s6"])
        check("C8: a warm send whose ONLY counters are the wrap read has an empty pass 0",
              mod.primary(mod.parse_counters(seg_f)) == {}
              and len(mod.wrap_requests(mod.parse_counters(seg_f))[1][0]) == 2,
              str(mod.parse_counters(seg_f)))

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

        # --- records + request-0 pass-0 comparison
        run1 = os.path.join(root, "records", "run1")
        run2 = os.path.join(root, "records", "run2")
        run3 = os.path.join(root, "records", "run3")
        write_record(run1, "DIV1", [req(0, spans["s1"], 252.7, "a" * 64),
                                    req(1, spans["s2"], 26.6, "b" * 64)])
        write_record(run2, "DIV2", [req(0, spans["s3"], 20.1, "c" * 64),
                                    req(1, spans["s4"], 18.4, "b" * 64)])
        write_record(run3, "DIV3", [req(0, spans["s5"], 250.5, "e" * 64),
                                    req(1, spans["s6"], 19.2, "f" * 64)])
        sends = mod.collect([run1, run2, run3], raw)
        check("six sends collected (meta files skipped)", len(sends) == 6, str(len(sends)))
        check("send 1 is cold", sends[0]["cold"] is True)
        check("send 2 is warm", sends[1]["cold"] is False)
        check("send 4 is warm", sends[3]["cold"] is False)
        check("send 6 is warm", sends[5]["cold"] is False)

        s1, s2, s3, s4, s5, s6 = sends
        # C7: s1 and s3 have identical request-0 pass 0 but s1 also has a second pass. A union over
        # the whole map reports absent->present; the pass-0 compare must say identical.
        check("C7: request-0 pass-0 of s1 and s3 is identical",
              mod.diff_map(mod.primary(s1["counters"]), mod.primary(s3["counters"]))[1] == [],
              str(mod.diff_map(mod.primary(s1["counters"]), mod.primary(s3["counters"]))))
        # the full map is restricted to request 0 here: s1 also has a wrap request, s3 does not,
        # and that difference is C8's subject, not the C7 false positive.
        r0a = {k: v for k, v in s1["counters"].items() if k[0] == 0}
        r0b = {k: v for k, v in s3["counters"].items() if k[0] == 0}
        _k, diff_full, _sh = mod.diff_map(r0a, r0b)
        check("C7: the request-0 maps differ only by the second pass (the old false positive)",
              len(diff_full) == 6 and all(k[1] == 1 for k in diff_full), str(diff_full))
        # C8: the DIV-A1 send-5 shape - s1 vs s6 is NOT COMPARABLE, not 18 false keys.
        check("C8: s1 vs s6 is not comparable (s6 pass 0 is empty), not a false divergence",
              mod.diff_map(mod.primary(s1["counters"]), mod.primary(s6["counters"]))[0] > 0
              and not mod.primary(s6["counters"]))
        _k, diff_old, _sh = mod.diff_map(s1["counters"], s6["counters"])
        check("C8: the old keying would have produced extra keys against s6",
              len(diff_old) > 0, str(diff_old))
        _nkeys, diff, _shape = mod.diff_map(mod.primary(s1["counters"]), mod.primary(s5["counters"]))
        check("s1 vs s5 pass 0 differs on exactly one key", len(diff) == 1, str(diff))
        check("that key is chunk 2 gpu 0", diff and diff[0] == (2, 0), str(diff[:1]))
        fd = mod.field_diff(mod.primary(s1["counters"]), mod.primary(s5["counters"]), diff[0])
        check("the differing fields are groups/ngx only",
              len(fd) == 4 and all(x.startswith(("groups_", "ngx_")) for x in fd), str(fd))
        check("s1 and s5 request-0 pass 1 is identical",
              mod.diff_map(mod.later_passes(s1["counters"])[1],
                           mod.later_passes(s5["counters"])[1])[1] == [])
        check("the wrap read of s1 and s6 is identical (same 534-token chunk)",
              mod.diff_map(mod.wrap_requests(s1["counters"])[1][0],
                           mod.wrap_requests(s6["counters"])[1][0])[1] == [])

        # --- first logits (C1) and the C9 statistics
        dumps = mod.find_dumps(dumps_base)
        check("nine dumps found in .n order", [i for i, _ in dumps] == list(range(9)),
              str([i for i, _ in dumps]))
        assign, note = mod.map_dumps(dumps, sends)
        roles = [(s["n"], role) for s, role, _, _ in assign]
        check("dumps mapped by prompt-line count (2,1,1,1,2,2)",
              roles == [(1, "first"), (1, "wrap"), (2, "first"), (3, "first"), (4, "first"),
                        (5, "first"), (5, "wrap"), (6, "first"), (6, "wrap")], str(roles))
        va = mod.load_floats("%s.0" % dumps_base)
        st = mod.logit_stats(va, mod.load_floats("%s.1" % dumps_base))
        check("C9: identical dumps: max|delta| 0, top5 0, margin 1.0, stable by margin",
              st["maxd"] == 0.0 and st["top5_maxd"] == 0.0 and abs(st["margin_a"] - 1.0) < 1e-6
              and st["verdict"].startswith("margin>delta"), str(st))
        st = mod.logit_stats(va, mod.load_floats("%s.2" % dumps_base))
        check("C9: warm dump: max|delta| 0.5, top5-restricted 0.5, margin 1.0 > delta",
              abs(st["maxd"] - 0.5) < 1e-6 and abs(st["top5_maxd"] - 0.5) < 1e-6
              and abs(st["margin_a"] - 1.0) < 1e-6 and "margin>delta" in st["verdict"], str(st))
        st = mod.logit_stats(va, mod.load_floats("%s.7" % dumps_base))
        check("C9: knife-edge dump: runner-up margin 0.1 <= delta 0.5 -> marginal",
              abs(st["margin_b"] - 0.1) < 1e-6 and abs(st["margin_a"] - 1.0) < 1e-6
              and abs(st["top5_maxd"] - 0.5) < 1e-6
              and st["verdict"].startswith("margin<=delta"), str(st))
        st = mod.logit_stats(va, mod.load_floats("%s.5" % dumps_base))
        check("C9: flip dump: argmax 7 vs 6, top5 overlap 4/5, max|delta| 2.9",
              abs(st["maxd"] - 2.9) < 1e-6 and (st["am_a"], st["am_b"]) == (7, 6)
              and (st["overlap"], st["k"]) == (4, 5) and st["verdict"] == "ARGMAX DIFFERS", str(st))

        # --- spec trace (C2)
        blocks = mod.parse_trace(trace_path)
        check("nine trace blocks (three of them wrap-ups)", len(blocks) == 9, str(len(blocks)))
        check("round ids parsed from the last field",
              blocks[0]["rounds"] == [[1, 2, 3], [4, 5], [6]], str(blocks[0]["rounds"]))
        tassign, tnote = mod.map_blocks(blocks, sends)
        per_send = [(s["n"], len(got)) for s, got in tassign if s is not None]
        check("trace blocks mapped 2,1,1,1,2,2 to the sends",
              per_send == [(1, 2), (2, 1), (3, 1), (4, 1), (5, 2), (6, 2)], str(per_send))
        ref = tassign[0][1][0]["rounds"]
        s3_rounds = tassign[2][1][0]["rounds"]
        first_diff = next((r for r in range(min(len(ref), len(s3_rounds)))
                           if ref[r] != s3_rounds[r]), None)
        check("s3 first differing round is 1 with ids [4, 9]",
              first_diff == 1 and s3_rounds[1] == [4, 9], str(first_diff))

        # --- logits dump: record scan, send alignment, G1/G2, G4 (C-2026-12-03 dump parser)
        raw_dump = mod.read_elog(logits_dump)
        drecs, dnote = mod.scan_logits_records(raw_dump)
        check("dump: nine records scanned with an empty note", len(drecs) == 9 and dnote == "",
              "%r %r" % (len(drecs), dnote))
        check("dump: record geometry is 24-byte header + T*V*4 body",
              all(r["data"] - r["off"] == 24 and r["bytes"] == r["T"] * r["V"] * 4 for r in drecs),
              str([(r["off"], r["data"], r["bytes"]) for r in drecs[:2]]))
        check("dump: magic, T, n_vocab and position parsed",
              (drecs[0]["T"], drecs[0]["V"], drecs[0]["pos"], drecs[0]["record"]) == (3, 8, 119919, 0),
              str(drecs[0]))
        check("dump: a truncated tail is reported, not silently dropped",
              mod.scan_logits_records(raw_dump + b"\x00" * 7)[0] and "trailing 7 byte(s)" in
              mod.scan_logits_records(raw_dump + b"\x00" * 7)[1],
              mod.scan_logits_records(raw_dump + b"\x00" * 7)[1])
        check("dump: a bad magic is reported",
              "bad magic" in mod.scan_logits_records(b"XXXX" + raw_dump)[1],
              mod.scan_logits_records(b"XXXX" + raw_dump)[1])
        dgroups, dg_note = mod.send_groups_for_dump(drecs, sends)
        check("dump: nine records align to six sends by prompt-line count",
              [len(g) for g in dgroups] == [2, 1, 1, 1, 2, 2], str([len(g) for g in dgroups]))
        check("dump: the alignment carries no uncertainty note", dg_note == "", dg_note)
        check("dump: the pos0 restart cross-check agrees (6 groups)",
              len(mod.split_send_groups(drecs)) == 6,
              str([[r["pos"] for r in g] for g in mod.split_send_groups(drecs)]))
        # groups are indexed by send: dgroups[0]=s1 ... dgroups[5]=s6
        digest = lambda r: mod.record_digest(raw_dump, r)
        check("dump: the duplicate record pair (s2/s4 record 0) has one digest",
              digest(dgroups[1][0]) == digest(dgroups[3][0]))
        check("dump: the differing pair (s2/s3 record 0) has two digests",
              digest(dgroups[1][0]) != digest(dgroups[2][0]))
        dd = mod.first_record_difference(raw_dump, dgroups[1][0], dgroups[2][0])
        check("dump: the first differing byte is row 0 column 7", dd is not None and dd[:2] == (0, 7),
              str(dd))
        check("dump: identical records report no difference",
              mod.first_record_difference(raw_dump, dgroups[1][0], dgroups[3][0]) is None)
        check("dump: s5 agrees at record 0 and differs at record 1 (the later-record case)",
              digest(dgroups[4][0]) == digest(dgroups[1][0])
              and digest(dgroups[4][1]) != digest(dgroups[1][0]))
        mc = mod.record_margins(raw_dump, dgroups[1][0])
        check("dump G4: the clean record has no row below 0.48 and margin 1.0 at the last row",
              mc["below"] == 0 and abs(mc["last_margin"] - 1.0) < 1e-6 and mc["rows"] == 3, str(mc))
        mk = mod.record_margins(raw_dump, dgroups[5][0])
        check("dump G4: the knife-edge record has 2 rows below 0.48 and last-row margin 0.2",
              mk["below"] == 2 and abs(mk["last_margin"] - 0.2) < 1e-5 and mk["last_argmax"] == 7,
              str(mk))
        check("dump G4: the smallest margin and its row are reported",
              abs(mk["min"] - 0.1) < 1e-5 and mk["min_row"] == 1, str(mk))
        # the CLI reports the dump section
        proc_d = subprocess.run([sys.executable, ANALYZER, "--elog", elog,
                                 "--run", run1, "--run", run2, "--run", run3,
                                 "--spec-trace", trace_path,
                                 "--first-logits", dumps_base,
                                 "--logits-dump", logits_dump],
                                capture_output=True, text=True)
        dout = proc_d.stdout
        check("CLI --logits-dump exit 0", proc_d.returncode == 0, proc_d.stderr[-400:])
        check("CLI states the dump record format", "int32 magic" in dout and "verify.cpp:3673" in dout,
              dout[-3000:])
        check("CLI reports the dump geometry", "9 record(s), 6 send group(s)" in dout, dout[-3000:])
        check("CLI reports G1/G2 pairs", "G1/G2: same-record byte equality" in dout, dout[-3000:])
        check("CLI reports the G2 first differing (rec,row,col)", "r0 row0 col7" in dout, dout[-3000:])
        check("CLI reports the G1 live-ness outcome", "G1 OUTCOME" in dout, dout[-3000:])
        check("CLI reports the G4 near-tie table", "G4 rows whose top-1 margin" in dout, dout[-3000:])
        check("CLI reports the G4 read against the first split", "G4 read: the first committed-id split" in dout,
              dout[-3000:])
        check("CLI reports the G3 cross-check against the trace", "G3: dump last-row argmax" in dout,
              dout[-3500:])
        proc_n = subprocess.run([sys.executable, ANALYZER, "--elog", elog, "--run", run1,
                                 "--logits-dump", os.path.join(root, "nope.bin")],
                                capture_output=True, text=True)
        check("CLI reports an absent dump file without failing",
              proc_n.returncode == 0 and "ABSENT: no such file" in proc_n.stdout, proc_n.stdout[-400:])

        # --- sha grouping
        groups = {}
        for s in sends:
            groups.setdefault(s["sha"], []).append(s["n"])
        check("five distinct shas over six sends", len(groups) == 5, str(groups))
        check("the two warm sends share a sha", groups.get("b" * 64) == [2, 4], str(groups))

        # --- CLI end to end, with a baseline
        baseline = os.path.join(root, "records", "baseline")
        write_record(baseline, "A1", [req(0, spans["s3"], 250.1, "d" * 64)])
        proc = subprocess.run([sys.executable, ANALYZER, "--elog", elog,
                               "--run", run1, "--run", run2, "--run", run3,
                               "--spec-trace", trace_path,
                               "--first-logits", dumps_base,
                               "--baseline-run", baseline],
                              capture_output=True, text=True)
        out = proc.stdout
        check("CLI exit 0", proc.returncode == 0, proc.stderr[-400:])
        check("CLI states the C8 keying", "C8: the chunk number is boot-wide" in out, out[:600])
        check("CLI reports the first differing key", "chunk 2 gpu 0" in out, out[-2500:])
        check("CLI reports the warm-wrap send as not comparable", "NOT COMPARABLE" in out)
        # s2 and s4 share a sha but s6 (also warm) does not, so over all three run dirs the
        # warm group is DIVERGENT; the IDENTICAL branch is exercised on run1+run2 below.
        check("CLI reports warm-to-warm DIVERGENT (s6 differs)",
              "warm-to-warm DIVERGENT" in out, out[-2500:])
        check("CLI reports DIVERGENT over all sends", "DIVERGENT" in out)
        check("CLI maps the dumps and compares them", "mapped by prompt-line count" in out
              and "margin>delta" in out and "ARGMAX DIFFERS" in out, out[-4000:])
        check("CLI reports the C9 columns", "top5|d|" in out and "marginD" in out, out[-4000:])
        check("CLI reports the trace's first differing round", "round 1" in out, out[-2500:])
        check("CLI prints the baseline comparison", "cold send vs baselines" in out
              and "baseline/A1" in out and "identical" in out, out[-2500:])
        check("CLI reports the cache events on the request rows", "skip_parking1" in out
              and "disk_restore1" in out, out[:2500])
        check("CLI reports the wrap-request counter section",
              "wrap-up request counters" in out and "request 1 prompt total" in out, out[2500:6000])

        # --- warm-to-warm IDENTICAL branch: run1 + run2 only (s2 and s4 share a sha)
        proc3 = subprocess.run([sys.executable, ANALYZER, "--elog", elog,
                                "--run", run1, "--run", run2,
                                "--spec-trace", trace_path,
                                "--first-logits", dumps_base],
                               capture_output=True, text=True)
        check("CLI exit 0 on the two-run set", proc3.returncode == 0, proc3.stderr[-400:])
        check("CLI reports warm-to-warm IDENTICAL when the warm shas agree",
              "warm-to-warm IDENTICAL" in proc3.stdout, proc3.stdout[-2500:])
        check("CLI still reports DIVERGENT over all sends on the two-run set",
              "4 sends -> 3 distinct replies: DIVERGENT" in proc3.stdout, proc3.stdout[-2500:])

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
