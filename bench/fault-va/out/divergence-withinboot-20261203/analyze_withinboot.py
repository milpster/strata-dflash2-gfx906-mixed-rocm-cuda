#!/usr/bin/env python3
"""analyze_withinboot.py - read-only analyzer for the within-boot repeat window.

usage: analyze_withinboot.py --elog PATH --run DIR [--run DIR ...]
                             [--spec-trace PATH] [--first-logits PATH]
                             [--baseline-run DIR [--baseline-elog PATH]] ...

Reads the engine log (null bytes stripped inside each request's byte window), the driver records
of every run directory, and the two trace artifacts the engine writes, and reports:

  a. one row per request: label, kind (cold/warm), response sha (16 chars), wall, elog window,
     prefill counter keys and the conversation-cache park/restore events in its window;
  b. the per-chunk prefill counters inside each request's elog_start/elog_end byte window, keyed
     (pass, chunk, gpu). The line shape is
       strata prefill timing: chunk N gpu=G MMQ groups gate/up X down Y | sum(maxr) ... |
       sum(ngx) ... | experts E blobs B ... | helper-held H pairs ...
     A pass is one prefill of one prompt; chunk 1 recurring for a gpu that already reported
     chunk 1 opens a new pass (the server's thinking-budget wrap-up is such a pass). Pass 0 is
     the request's own prompt; later passes are re-reads and are NOT compared as divergence;
  c. every request pair compared on the PASS-0 counters: number of differing keys and the FIRST
     differing key (lowest chunk). This is the primary detector (oracle review section 4);
     passes >= 1 are reported on their own line, only when both sides have that pass;
  d. the same pass-0 comparison against --baseline-run records (cold-vs-cold, section 3.3);
  e. the response shas grouped: identical vs divergent, all sends and warm sends separately;
  f. the first-logits dumps: the engine writes <path>.<n>, one per first window, so a send with a
     thinking wrap-up produces two. Each dump is listed with its size, and every pair is compared
     by max |delta|, argmax agreement and top-5 overlap (generate.cpp:23452-23466);
  g. the spec trace: per-request marker '# request prompt <n> df2 <d> spec <S>' and one line per
     timed round ending in the committed token ids. Per send: rounds, the first round whose
     committed ids differ from send 1, and the ids at that round (generate.cpp:23129, 22992-23002).
     Rounds are traced only from the second window, so the FIRST generated token is only in the
     logits dump, never in the trace.

Measured fact this file must handle: a warm request (conversation-cache resume) prints NO
per-chunk prefill counters, only "prompt N tokens = R reused + X read". Such a request has an
empty counter map and every pair with it is reported as NOT COMPARABLE rather than as equal.
That is a property of this pin (28c31860); do not read it as a law about warm requests.

Read-only: opens files for reading only. Never starts, stops or signals anything.
"""
from __future__ import annotations

import argparse
import array
import glob
import hashlib
import heapq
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
GEN_RE = re.compile(r"(\d+) generated in")

MARKER_RE = re.compile(r"^# request prompt (\d+) df2 (\d+) spec (\d+)\s*$")
ROUND_RE = re.compile(r"^R (\d+) (\d+) (\d+) (\d+) ([\d.]+) (\d+) (\d+) \|")

FIELDS = ("groups_gu", "groups_dn", "maxr_gu", "maxr_dn",
          "ngx_gu", "ngx_dn", "experts", "helper_pairs")

# the conversation-cache events that separate a RAM restore from a disk restore (the strings are
# in the pinned binary; sends 2..8 are not three identical conditions, see review C6)
CACHE_EVENTS = (
    ("ram_restore", re.compile(r"conversation cache: restored \d+ tokens \((?!from disk)")),
    ("disk_restore", re.compile(r"conversation cache: restored \d+ tokens from disk \(")),
    ("borrowed", re.compile(r"conversation cache: borrowed \d+ tokens")),
    ("skip_parking", re.compile(r"conversation cache: skip parking")),
    ("parked", re.compile(r"conversation cache: parked to disk only")),
    ("disk_park", re.compile(r"conversation cache: disk park streamed")),
    ("disk_park_skip", re.compile(r"conversation cache: disk park skipped")),
    ("idle_skip", re.compile(r"conversation cache: idle save skipped")),
)


# ----------------------------------------------------------------------------- log reading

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


def parse_prompts(text: str) -> list:
    """Every prompt line in the window: total tokens, reused, read, generated.

    One line per engine request, so a send with a thinking-budget wrap-up has two.
    """
    out = []
    for m in PROMPT_RE.finditer(text):
        tail = text[m.end():m.end() + 400]
        g = GEN_RE.search(tail)
        out.append({"total": int(m.group(1)), "reused": int(m.group(2)),
                    "read": int(m.group(3)), "generated": int(g.group(1)) if g else None})
    return out


def parse_cache_events(text: str) -> dict:
    counts = {}
    for name, rx in CACHE_EVENTS:
        n = len(rx.findall(text))
        if n:
            counts[name] = n
    return counts


def pass0(counters: dict) -> dict:
    """(chunk, gpu) -> tuple, for pass 0 only (the request's own prompt)."""
    return {k[1:]: v for k, v in counters.items() if k[0] == 0}


def later_passes(counters: dict) -> dict:
    """pass index (>=1) -> {(chunk, gpu): tuple}."""
    out: dict = {}
    for (p, chunk, gpu), v in counters.items():
        if p >= 1:
            out.setdefault(p, {})[(chunk, gpu)] = v
    return out


# ----------------------------------------------------------------------------- records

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
                prompts = parse_prompts(seg)
                if prompts:
                    cold = prompts[0]["reused"] == 0
                else:
                    cold = bool(pass0(counters))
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
                    "prompts": prompts,
                    "cache": parse_cache_events(seg),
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


def diff_map(a: dict, b: dict):
    """(n_keys, differing keys sorted by chunk then gpu)."""
    keys = set(a) | set(b)
    diff = sorted((k for k in keys if a.get(k) != b.get(k)),
                  key=lambda k: (k[0], k[1]))
    return len(keys), diff


def compare_counters(label: str, a: dict, b: dict, a_name: str, b_name: str):
    """Print one pass-0 comparison row (plus the first few differing keys)."""
    if not a or not b:
        missing = [n for n, m in ((a_name, a), (b_name, b)) if not m]
        print("%-28s %5s %9s %-24s %s" % (
            label, "-", "-", "-", "NOT COMPARABLE: no prefill counters in " + ", ".join(missing)))
        return None
    nkeys, diff = diff_map(a, b)
    if not diff:
        print("%-28s %5d %9d %-24s %s" % (label, nkeys, 0, "-", "identical"))
        return {"label": label, "keys": nkeys, "diff": 0, "first": None}
    first = diff[0]
    detail = "pass 0 chunk %d gpu %d: %s" % (
        first[0], first[1], "; ".join(field_diff(a, b, first)))
    print("%-28s %5d %9d %-24s %s" % (
        label, nkeys, len(diff), "chunk %d gpu %d" % (first[0], first[1]), detail))
    for k in diff[1:5]:
        print("%-28s %5s %9s %-24s %s" % (
            "", "", "", "chunk %d gpu %d" % (k[0], k[1]),
            "; ".join(field_diff(a, b, k))))
    if len(diff) > 5:
        print("%-28s %5s %9s %-24s %s" % ("", "", "", "", "... %d more" % (len(diff) - 5)))
    return {"label": label, "keys": nkeys, "diff": len(diff), "first": first}


# ----------------------------------------------------------------------------- first logits

def find_dumps(base: str):
    """Every <base>.<n> the engine wrote, in n order. The engine never writes <base> itself."""
    out = []
    for path in glob.glob(base + ".*"):
        m = re.search(r"\.(\d+)$", path)
        if m and os.path.isfile(path):
            out.append((int(m.group(1)), path))
    out.sort()
    if os.path.isfile(base):
        out.append((-1, base))
    return out


def load_floats(path: str):
    a = array.array("f")
    with open(path, "rb") as f:
        data = f.read()
    a.frombytes(data[:len(data) - (len(data) % 4)])
    return a


def compare_vectors(a, b):
    n = min(len(a), len(b))
    maxd = 0.0
    for i in range(n):
        d = a[i] - b[i]
        if d < 0:
            d = -d
        if d > maxd:
            maxd = d
    am_a = max(range(len(a)), key=a.__getitem__) if len(a) else -1
    am_b = max(range(len(b)), key=b.__getitem__) if len(b) else -1
    k = min(5, len(a), len(b))
    top_a = set(heapq.nlargest(k, range(len(a)), key=a.__getitem__))
    top_b = set(heapq.nlargest(k, range(len(b)), key=b.__getitem__))
    return maxd, am_a, am_b, len(top_a & top_b), k


def map_dumps(dumps, sends):
    """Assign each dump to a send, in order, by the number of prompt lines the send produced.

    A send with a thinking wrap-up is two engine requests and so two first windows. Returns
    (assignments, note) where assignments is a list of (send_or_None, role, index, path).
    """
    expected = sum(len(s["prompts"]) for s in sends)
    if dumps and expected == len(dumps):
        out = []
        k = 0
        for s in sends:
            for j in range(len(s["prompts"])):
                idx, path = dumps[k]
                k += 1
                out.append((s, "first" if j == 0 else "wrap", idx, path))
        return out, "mapped by prompt-line count (%d dumps = %d prompt lines)" % (len(dumps), expected)
    if dumps and len(dumps) == len(sends):
        out = [(s, "first", idx, path) for s, (idx, path) in zip(sends, dumps)]
        return out, ("mapped one dump per send (%d dumps, %d prompt lines: prompt-line count and "
                     "dump count disagree)" % (len(dumps), expected))
    out = []
    k = 0
    for s in sends:
        for j in range(len(s["prompts"])):
            if k >= len(dumps):
                break
            idx, path = dumps[k]
            k += 1
            out.append((s, "first" if j == 0 else "wrap", idx, path))
    while k < len(dumps):
        out.append((None, "unmapped", dumps[k][0], dumps[k][1]))
        k += 1
    return out, ("UNCERTAIN mapping: %d dumps vs %d prompt lines" % (len(dumps), expected))


# ----------------------------------------------------------------------------- spec trace

def parse_trace(path: str):
    """Blocks of the spec trace: one per engine request, in file order."""
    blocks = []
    cur = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            m = MARKER_RE.match(line)
            if m:
                cur = {"prompt": int(m.group(1)), "df2": int(m.group(2)),
                       "spec": int(m.group(3)), "rounds": []}
                blocks.append(cur)
                continue
            if cur is None or not ROUND_RE.match(line):
                continue
            parts = line.split("|")
            ids = parts[-1].split() if parts else []
            try:
                cur["rounds"].append([int(x) for x in ids])
            except ValueError:
                continue
    return blocks


def map_blocks(blocks, sends):
    """Assign trace blocks to sends in order, verifying against each send's prompt counts."""
    per_send = [len(s["prompts"]) for s in sends]
    expected = sum(per_send)
    note = ""
    if expected != len(blocks):
        note = ("UNCERTAIN: %d trace blocks vs %d prompt lines in the elog; assigning in order"
                % (len(blocks), expected))
    out = []
    k = 0
    for s, want in zip(sends, per_send):
        got = []
        for j in range(max(want, 1)):
            if k >= len(blocks):
                break
            got.append(blocks[k])
            k += 1
        out.append((s, got))
    while k < len(blocks):
        out.append((None, [blocks[k]]))
        k += 1
    return out, note


# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Read-only within-boot repeat analyzer: prefill counters, response shas, "
                    "first-logits dumps, spec trace.")
    ap.add_argument("--elog", required=True, help="the engine log the requests were measured in")
    ap.add_argument("--run", action="append", required=True, metavar="DIR",
                    help="a driver record directory (repeat for run1, run2, ...)")
    ap.add_argument("--spec-trace", help="STRATA_SPEC_TRACE file (default: <window>/logs/DIV-A1-spectrace.txt)")
    ap.add_argument("--first-logits", help="STRATA_DUMP_FIRST_LOGITS base path (default: <window>/logs/DIV-A1-firstlogits.txt)")
    ap.add_argument("--baseline-run", action="append", default=[], metavar="DIR",
                    help="a record directory to compare the window's cold send against "
                         "(repeatable; the elog comes from the record unless --baseline-elog)")
    ap.add_argument("--baseline-elog", action="append", default=[], metavar="PATH",
                    help="the engine log for the matching --baseline-run (repeatable, same order)")
    a = ap.parse_args(argv)

    if not os.path.isfile(a.elog):
        print("ERROR: no engine log at %s" % a.elog, file=sys.stderr)
        return 2
    if a.baseline_elog and len(a.baseline_elog) != len(a.baseline_run):
        print("ERROR: %d --baseline-run but %d --baseline-elog; give them in matching order"
              % (len(a.baseline_run), len(a.baseline_elog)), file=sys.stderr)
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
    print("%-4s %-24s %-4s %9s %-17s %-18s %-9s %s" % (
        "send", "label", "kind", "wall_s", "sha16", "elog window", "counters", "cache"))
    for s in sends:
        p0 = pass0(s["counters"])
        extra = sum(len(v) for v in later_passes(s["counters"]).values())
        counters = "%d+%d" % (len(p0), extra) if s["counters"] else "none"
        cache = ",".join("%s%d" % (k, v) for k, v in sorted(s["cache"].items())) or "-"
        print("%-4d %-24s %-4s %9s %-17s %-18s %-9s %s" % (
            s["n"], s["label"], "cold" if s["cold"] else "warm",
            s["wall"] if s["wall"] is not None else "NA",
            s["sha"][:16] or "NA",
            "%s..%s" % (s["start"], s["end"]),
            counters, cache))
    print("(counters = pass-0 keys + later-pass keys)")

    print()
    print("-- prompt lines per send (one per engine request; a thinking wrap-up adds one)")
    for s in sends:
        if not s["prompts"]:
            print("%-4d (no prompt line in the window)" % s["n"])
            continue
        for j, p in enumerate(s["prompts"]):
            print("%-4d %-24s %s total=%d reused=%d read=%d generated=%s" % (
                s["n"], s["label"], "prompt" if j == 0 else "wrap  ",
                p["total"], p["reused"], p["read"], p["generated"]))

    print()
    print("-- prefill counter comparison, PASS 0 only (primary detector; key = chunk, gpu)")
    print("%-28s %5s %9s %-24s %s" % ("pair", "keys", "differing", "first differing", "detail"))
    for i in range(len(sends)):
        for j in range(i + 1, len(sends)):
            sa, sb = sends[i], sends[j]
            compare_counters("s%d vs s%d" % (sa["n"], sb["n"]),
                             pass0(sa["counters"]), pass0(sb["counters"]),
                             sa["label"], sb["label"])

    print()
    print("-- later passes (wrap-up re-reads; compared only where BOTH sends have the pass)")
    any_later = False
    for i in range(len(sends)):
        for j in range(i + 1, len(sends)):
            sa, sb = sends[i], sends[j]
            la, lb = later_passes(sa["counters"]), later_passes(sb["counters"])
            for p in sorted(set(la) & set(lb)):
                any_later = True
                compare_counters("s%d vs s%d pass %d" % (sa["n"], sb["n"], p),
                                 la[p], lb[p], sa["label"], sb["label"])
    if not any_later:
        print("(no pass >= 1 in two sends of this window; nothing to compare here)")

    cold = next((s for s in sends if s["cold"]), None)
    if a.baseline_run:
        print()
        print("-- cold send vs baselines (cold-vs-cold, same arm/pin/prompt; PASS 0 only)")
        if cold is None:
            print("(the window has no cold send; nothing to compare against a baseline)")
        else:
            print("window cold send: s%d %s sha %s" % (cold["n"], cold["label"], cold["sha"][:16]))
            print("%-28s %5s %9s %-24s %s" % ("baseline", "keys", "differing", "first differing", "detail"))
            for bi, bdir in enumerate(a.baseline_run):
                belog = a.baseline_elog[bi] if a.baseline_elog else None
                recs = load_records(bdir)
                if not recs:
                    print("%-28s %s" % (os.path.basename(bdir), "no driver record in that directory"))
                    continue
                for path, rec in recs:
                    elog = belog or rec.get("elog")
                    label = "%s/%s" % (os.path.basename(bdir.rstrip("/")), rec.get("arm"))
                    if not elog or not os.path.isfile(elog):
                        print("%-28s no engine log (%s)" % (label, elog))
                        continue
                    braw = read_elog(elog)
                    q = (rec.get("requests") or [{}])[0]
                    seg = window(braw, q.get("elog_start"), q.get("elog_end"))
                    bmap = pass0(parse_counters(seg))
                    print("  (baseline %s: sha %s, elog %s)" % (
                        label, (q.get("response_sha256") or "NA")[:16], os.path.basename(elog)))
                    compare_counters(label, pass0(cold["counters"]), bmap,
                                     cold["label"], label)

    print()
    print("-- response shas")
    groups: dict = {}
    for s in sends:
        groups.setdefault(s["sha"], []).append(s)
    for sha, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        print("%-17s %2d  %s" % (sha[:16] or "NA", len(members),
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

    # --- first logits -------------------------------------------------------------------
    print()
    print("-- first-logits dumps (%s.<n>, one per first window)" % first_logits)
    dumps = find_dumps(first_logits)
    if not dumps:
        print("ABSENT: no %s.<n> file. Either the dump was not enabled for this boot, or the "
              "engine could not write it (see the elog for 'cannot write')." % first_logits)
    else:
        assign, note = map_dumps(dumps, sends)
        print("mapping: %s" % note)
        vectors = {}
        for s, role, idx, path in assign:
            vec = load_floats(path)
            vectors[idx] = vec
            who = ("s%d %s" % (s["n"], s["label"])) if s is not None else "(unmapped)"
            print("  .%-3s %-6s %-30s %9d bytes  %6d floats  sha %s" % (
                idx, role, who, os.path.getsize(path), len(vec),
                hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]))
        print()
        print("%-14s %-14s %11s %-16s %s" % (
            "pair", "bytes-equal", "max|delta|", "argmax", "top5 overlap"))
        idxs = [i for i, _ in sorted(vectors.items())]
        for x in range(len(idxs)):
            for y in range(x + 1, len(idxs)):
                ia, ib = idxs[x], idxs[y]
                va, vb = vectors[ia], vectors[ib]
                same = va == vb
                maxd, ama, amb, ov, k = compare_vectors(va, vb)
                print("%-14s %-14s %11.6g %-16s %d/%d" % (
                    ".%d vs .%d" % (ia, ib), "yes" if same else "no", maxd,
                    "same (%d)" % ama if ama == amb else "%d vs %d" % (ama, amb), ov, k))
        print("(a differing argmax or max|delta| > 0 means the first window's logits already "
              "differ, i.e. the flip is upstream of the second window)")

    # --- spec trace ---------------------------------------------------------------------
    print()
    print("-- spec trace (%s)" % spec_trace)
    if not os.path.isfile(spec_trace):
        print("ABSENT: no %s. Either the trace was not enabled for this boot, or nothing timed ran."
              % spec_trace)
    else:
        blocks = parse_trace(spec_trace)
        print("%d bytes, %d request block(s)" % (os.path.getsize(spec_trace), len(blocks)))
        assign, note = map_blocks(blocks, sends)
        if note:
            print("mapping: %s" % note)
        prim = {}
        for s, got in assign:
            if not got:
                continue
            if s is not None:
                prim[s["n"]] = got[0]
            print("  %-24s %d block(s): %s" % (
                ("s%d %s" % (s["n"], s["label"])) if s else "(unmapped)",
                len(got),
                "; ".join("prompt %d df2 %d spec %d rounds %d" % (
                    b["prompt"], b["df2"], b["spec"], len(b["rounds"])) for b in got)))
        first = next((s for s in sends if s["n"] in prim), None)
        if first is not None and prim[first["n"]]["rounds"]:
            ref = prim[first["n"]]["rounds"]
            print()
            print("reference: s%d first round commits %s" % (first["n"], ref[0][:12]))
            print("%-24s %6s %-14s %s" % ("send", "rounds", "first diff", "ids at that round"))
            for s in sends:
                b = prim.get(s["n"])
                if b is None:
                    print("%-24s %6s %-14s %s" % (s["label"], "-", "-", "no trace block"))
                    continue
                rounds = b["rounds"]
                fd = None
                for r in range(min(len(rounds), len(ref))):
                    if rounds[r] != ref[r]:
                        fd = r
                        break
                if fd is None and len(rounds) != len(ref):
                    fd = min(len(rounds), len(ref))
                if fd is None:
                    print("%-24s %6d %-14s %s" % (s["label"], len(rounds), "-",
                                                  "same as s%d in all %d rounds" % (first["n"], len(rounds))))
                else:
                    ids = rounds[fd] if fd < len(rounds) else None
                    print("%-24s %6d %-14s %s" % (
                        s["label"], len(rounds), "round %d" % fd,
                        ("%s (ref %s)" % (ids[:12], ref[fd][:12])) if ids is not None else "ref ran longer"))
        print("(rounds are traced from the second window on; the FIRST generated token is only in "
              "the logits dump)")

    print()
    print("-- notes")
    print("cold sends with pass-0 counters: %d of %d; warm sends without: %d of %d" % (
        len([s for s in sends if s["cold"] and pass0(s["counters"])]),
        len([s for s in sends if s["cold"]]),
        len([s for s in sends if not s["cold"] and not pass0(s["counters"])]),
        len([s for s in sends if not s["cold"]])))
    if any(not s["cold"] and not pass0(s["counters"]) for s in sends):
        print("warm requests print no per-chunk prefill counters on this pin (conversation-cache")
        print("resume); the counter detector is defined on cold requests, the shas cover the warm ones.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
