#!/usr/bin/env python3
"""analyze_withinboot.py - read-only analyzer for the within-boot repeat window.

usage: analyze_withinboot.py --elog PATH --run DIR [--run DIR ...]
                             [--spec-trace PATH] [--first-logits PATH]

Reads the engine log (null bytes stripped inside each request's byte window) and the driver
records of the two run directories, and reports:

  a. one row per request: label, response sha (16 chars), wall, elog window;
  b. the per-chunk prefill counters inside each request's elog_start/elog_end byte window,
     keyed (pass, chunk, gpu). The line shape is
       strata prefill timing: chunk N gpu=G MMQ groups gate/up X down Y | sum(maxr) ... |
       sum(ngx) ... | experts E blobs B ... | helper-held H pairs ...
     A pass is one prefill of one prompt; chunk 1 recurring for a gpu that already reported
     chunk 1 opens a new pass (the server's thinking-budget wrap-up is such a pass);
  c. every request pair compared on those counters: number of differing keys and the FIRST
     differing key (lowest chunk). This is the primary detector (oracle review section 4);
  d. the response shas grouped: identical vs divergent, all sends and warm sends separately;
  e. presence and size of the spec-trace and first-logits files.

Measured fact this file must handle: a warm request (conversation-cache restore) prints NO
per-chunk prefill counters, only "prompt N tokens = R reused + X read". Such a request has an
empty counter map and every pair with it is reported as NOT COMPARABLE rather than as equal.

Read-only: opens files for reading only. Never starts, stops or signals anything.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

COUNTER_RE = re.compile(
    r"strata prefill timing: chunk (\d+) gpu=(\d+) MMQ groups gate/up (\d+) down (\d+)"
    r" \| sum\(maxr\) gate/up (\d+) down (\d+)"
    r" \| sum\(ngx\) gate/up (\d+) down (\d+)"
    r" \| experts (\d+) blobs (\d+)"
)
HELPER_RE = re.compile(r"\| helper-held (\d+) pairs")
PROMPT_RE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read")

FIELDS = ("groups_gu", "groups_dn", "maxr_gu", "maxr_dn",
          "ngx_gu", "ngx_dn", "experts", "helper_pairs")


def read_elog(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def window(raw: bytes, start, end) -> str:
    """One request's slice of the RAW log, then the nulls stripped.

    The driver records elog_start/elog_end as os.stat().st_size values (ab9_driver.py:153-154),
    i.e. RAW byte offsets. Nulls are removed AFTER the slice, never before: stripping first would
    shift every later offset.
    """
    if start is None or end is None:
        return raw.replace(b"\0", b"").decode("utf-8", "replace")
    start = max(0, min(int(start), len(raw)))
    end = max(start, min(int(end), len(raw)))
    return raw[start:end].replace(b"\0", b"").decode("utf-8", "replace")


def parse_counters(text: str) -> dict:
    """(pass, chunk, gpu) -> the eight counters, for every prefill timing counter line."""
    out: dict = {}
    pass_idx = 0
    seen_chunk1: set = set()
    for line in text.splitlines():
        m = COUNTER_RE.search(line)
        if not m:
            continue
        chunk, gpu = int(m.group(1)), int(m.group(2))
        if chunk == 1 and gpu in seen_chunk1:
            pass_idx += 1
            seen_chunk1 = set()
        # groups 3..9 are groups_gu, groups_dn, maxr_gu, maxr_dn, ngx_gu, ngx_dn, experts
        # (group 10 is blobs, which the total-work reading does not need)
        vals = [int(m.group(i)) for i in range(3, 10)]
        hm = HELPER_RE.search(line)
        vals.append(int(hm.group(1)) if hm else -1)
        out[(pass_idx, chunk, gpu)] = tuple(vals)
        seen_chunk1.add(gpu)
    return out


def parse_prompt(text: str):
    """The request's own prompt line: total tokens, reused tokens, read tokens, generated."""
    m = PROMPT_RE.search(text)
    if not m:
        return None
    total, reused, read = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    gen = None
    g = re.search(r"(\d+) generated in", text[m.end():m.end() + 400])
    if g:
        gen = int(g.group(1))
    return {"total": total, "reused": reused, "read": read, "generated": gen}


def load_records(run_dir: str):
    """Every driver record json in a run directory (the per-request .meta.json files are not)."""
    recs = []
    if not os.path.isdir(run_dir):
        return recs
    for path in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        if re.search(r"-req\d+\.meta\.json$", path):
            continue
        try:
            with open(path) as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict) or "requests" not in rec:
            continue
        recs.append((path, rec))
    return recs


def collect(run_dirs, raw: bytes):
    sends = []
    n = 0
    for ri, rd in enumerate(run_dirs):
        for path, rec in load_records(rd):
            for q in rec.get("requests", []):
                n += 1
                seg = window(raw, q.get("elog_start"), q.get("elog_end"))
                counters = parse_counters(seg)
                prompt = parse_prompt(seg)
                if prompt is not None:
                    cold = prompt["reused"] == 0
                else:
                    cold = bool(counters)
                sends.append({
                    "n": n,
                    "label": "run%d/%s/req%s" % (ri + 1, rec.get("arm"), q.get("index")),
                    "arm": rec.get("arm"),
                    "record": path,
                    "index": q.get("index"),
                    "wall": q.get("wall_s"),
                    "sha": q.get("response_sha256") or "",
                    "start": q.get("elog_start"),
                    "end": q.get("elog_end"),
                    "counters": counters,
                    "prompt": prompt,
                    "cold": cold,
                })
    return sends


def field_diff(a: dict, b: dict, key) -> list:
    va, vb = a.get(key), b.get(key)
    if va is None:
        return ["absent -> " + ", ".join("%s=%s" % (FIELDS[i], vb[i]) for i in range(len(vb)))]
    if vb is None:
        return ["present -> absent"]
    return ["%s %s->%s" % (FIELDS[i], va[i], vb[i]) for i in range(len(va)) if va[i] != vb[i]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Read-only within-boot repeat analyzer: prefill counters, response shas.")
    ap.add_argument("--elog", required=True, help="the engine log the requests were measured in")
    ap.add_argument("--run", action="append", required=True, metavar="DIR",
                    help="a driver record directory (repeat for run1, run2, ...)")
    ap.add_argument("--spec-trace", help="STRATA_SPEC_TRACE file (default: <window>/logs/DIV-A1-spectrace.txt)")
    ap.add_argument("--first-logits", help="STRATA_DUMP_FIRST_LOGITS file (default: <window>/logs/DIV-A1-firstlogits.txt)")
    a = ap.parse_args(argv)

    if not os.path.isfile(a.elog):
        print("ERROR: no engine log at %s" % a.elog, file=sys.stderr)
        return 2
    raw = read_elog(a.elog)
    win = os.path.dirname(os.path.dirname(os.path.abspath(a.elog)))
    spec_trace = a.spec_trace or os.path.join(win, "logs", "DIV-A1-spectrace.txt")
    first_logits = a.first_logits or os.path.join(win, "logs", "DIV-A1-firstlogits.txt")

    sends = collect(a.run, raw)

    print("=== within-boot repeat analysis")
    print("elog      %s (%d bytes)" % (a.elog, len(raw)))
    print("run dirs  %s" % ", ".join(a.run))
    print("requests  %d" % len(sends))
    if not sends:
        print("NOTE: no driver records found; nothing to compare (did the sends run?)")
        return 0

    print()
    print("-- requests")
    hdr = "%-4s %-18s %-4s %9s %-17s %-18s %-9s %s" % (
        "send", "label", "kind", "wall_s", "sha16", "elog window", "counters", "prompt")
    print(hdr)
    for s in sends:
        chunks = sorted({k[1] for k in s["counters"]})
        counters = "%d/%dch" % (len(s["counters"]), len(chunks)) if s["counters"] else "none"
        if s["prompt"]:
            prompt = "reused %d read %d gen %s" % (
                s["prompt"]["reused"], s["prompt"]["read"], s["prompt"]["generated"])
        else:
            prompt = "-"
        print("%-4d %-18s %-4s %9s %-17s %-18s %-9s %s" % (
            s["n"], s["label"], "cold" if s["cold"] else "warm",
            s["wall"] if s["wall"] is not None else "NA",
            s["sha"][:16] or "NA",
            "%s..%s" % (s["start"], s["end"]),
            counters, prompt))

    print()
    print("-- prefill counter comparison (primary detector; key = pass, chunk, gpu)")
    print("%-12s %5s %9s %-24s %s" % ("pair", "keys", "differing", "first differing", "detail"))
    for i in range(len(sends)):
        for j in range(i + 1, len(sends)):
            sa, sb = sends[i], sends[j]
            tag = "s%d vs s%d" % (sa["n"], sb["n"])
            ca, cb = sa["counters"], sb["counters"]
            if not ca or not cb:
                missing = [x["label"] for x in (sa, sb) if not x["counters"]]
                print("%-12s %5s %9s %-24s %s" % (
                    tag, "-", "-", "-",
                    "NOT COMPARABLE: no prefill counters in " + ", ".join(missing)))
                continue
            keys = set(ca) | set(cb)
            diff = sorted((k for k in keys if ca.get(k) != cb.get(k)),
                          key=lambda k: (k[1], k[0], k[2]))
            if not diff:
                print("%-12s %5d %9d %-24s %s" % (tag, len(keys), 0, "-", "identical"))
                continue
            first = diff[0]
            detail = "pass %d chunk %d gpu %d: %s" % (
                first[0], first[1], first[2], "; ".join(field_diff(ca, cb, first)))
            print("%-12s %5d %9d %-24s %s" % (
                tag, len(keys), len(diff),
                "chunk %d gpu %d" % (first[1], first[2]), detail))
            for k in diff[1:6]:
                print("%-12s %5s %9s %-24s %s" % (
                    "", "", "", "chunk %d gpu %d" % (k[1], k[2]),
                    "; ".join(field_diff(ca, cb, k))))
            if len(diff) > 6:
                print("%-12s %5s %9s %-24s %s" % ("", "", "", "", "... %d more" % (len(diff) - 6)))

    print()
    print("-- response shas")
    groups: dict = {}
    for s in sends:
        groups.setdefault(s["sha"], []).append(s)
    for sha, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        print("%-14s %2d  %s" % (sha[:16] or "NA", len(members),
                                 ", ".join("s%d (%s)" % (m["n"], m["label"]) for m in members)))
    if len(groups) == 1:
        print("verdict: %d sends -> 1 distinct reply: IDENTICAL" % len(sends))
    else:
        print("verdict: %d sends -> %d distinct replies: DIVERGENT" % (len(sends), len(groups)))

    warm = [s for s in sends if not s["cold"]]
    if len(warm) >= 2:
        wg: dict = {}
        for s in warm:
            wg.setdefault(s["sha"], []).append(s)
        if len(wg) == 1:
            print("warm sends: %d -> 1 distinct reply: warm-to-warm IDENTICAL" % len(warm))
        else:
            print("warm sends: %d -> %d distinct replies: warm-to-warm DIVERGENT" % (len(warm), len(wg)))
    elif len(warm) == 1:
        print("warm sends: 1 (single warm send; no warm-to-warm comparison in this set)")

    print()
    print("-- trace artifacts")
    for name, path in (("spec trace", spec_trace), ("first logits", first_logits)):
        if os.path.isfile(path):
            print("%-13s %s  %d bytes" % (name, path, os.path.getsize(path)))
        else:
            print("%-13s %s  ABSENT" % (name, path))

    print()
    print("-- notes")
    colds = [s for s in sends if s["cold"]]
    warms = [s for s in sends if not s["cold"]]
    print("cold sends with prefill counters: %d; warm sends without: %d" % (
        len([s for s in colds if s["counters"]]), len([s for s in warms if not s["counters"]])))
    if warms and all(not s["counters"] for s in warms):
        print("warm requests print no per-chunk prefill counters (conversation-cache restore);")
        print("the counter detector is defined on cold requests, the shas cover the warm ones.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
