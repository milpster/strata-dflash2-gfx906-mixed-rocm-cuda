#!/usr/bin/env python3
# tg-window-quality-check.py - the quality gates over a clean-TG window dir (2026-12-05, operator-ordered).
# SECTION 1: per-leg judge-line counts from each request's elog byte range (a request that needed a
#            retry shows MORE prompt lines than requests).
# SECTION 2: the CROSS-ARM REPLY-SHA GATE - same shared prompt bytes + temp 0 -> per (leg, request)
#            the reply shas must MATCH between arms. MISMATCH = a temp-0 divergence between arms.
# SECTION 3: the anomalous ranges printed in full (any leg where a request's range carries > 1 prompt
#            line, or a sha mismatch).
# usage: tg-window-quality-check.py <window-dir>
import json, pathlib, sys
# R3: skip legs the gate invalidated (sibling .INVALID); reuse the existing selector.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "fault-va"))
from leg_records import is_invalidated  # noqa: E402
W = pathlib.Path(sys.argv[1])
legs = {}
for p in sorted(W.glob("*.json")):
    if is_invalidated(str(p)):
        continue
    try:
        d = json.loads(p.read_text())
    except Exception:
        continue
    if "arm" in d and "leg" in d and "requests" in d:
        legs[(d["arm"], d["leg"])] = d
arms = sorted({a for a, _ in legs})
by_leg = {}
for (a, l), d in legs.items():
    by_leg.setdefault(l, {})[a] = d

def elog_bytes(d):
    return pathlib.Path(d["elog"]).read_bytes().replace(b"\x00", b"")

def prompt_lines(d, req):
    blob = elog_bytes(d)
    seg = blob[req["elog_start"]:req["elog_end"]].decode("utf-8", errors="ignore")
    return [ln for ln in seg.splitlines() if "strata serve: prompt" in ln]

print("SECTION 1: judge lines per request (a retry shows >1)")
for l in sorted(by_leg):
    for a in arms:
        d = by_leg[l].get(a)
        if not d:
            print(f"  {l:8s} {a:20s} MISSING"); continue
        for req in d["requests"]:
            n = len(prompt_lines(d, req))
            flag = "  <-- ANOMALY" if n > 1 else ""
            print(f"  {l:8s} {a:20s} req{req['index']} lines={n}{flag}")
print()
print("SECTION 2: cross-arm reply-sha gate (shared bytes, temp 0)")
mism = 0; total = 0
for l in sorted(by_leg):
    for i in range(2):
        shas = {}
        for a in arms:
            d = by_leg[l].get(a)
            if d and i < len(d["requests"]):
                shas[a] = d["requests"][i].get("response_sha256")
        if len(shas) == 2 and all(shas.values()):
            total += 1
            ok = len(set(shas.values())) == 1
            if not ok: mism += 1
            v = "MATCH  " if ok else "MISMATCH"
            on = next((shas[a] for a in arms if a.endswith("ON-TG")), "?")
            off = next((shas[a] for a in arms if a.endswith("OFF-TG")), "?")
            print(f"  {l:8s} req{i}: {v} ON={on[:16]} OFF={off[:16]}")
print(f"  TOTAL compared={total} mismatches={mism}")
print()
print("SECTION 3: anomalous ranges in full")
for l in sorted(by_leg):
    for a in arms:
        d = by_leg[l].get(a)
        if not d: continue
        for req in d["requests"]:
            lines = prompt_lines(d, req)
            if len(lines) > 1:
                print(f"  --- {l} {a} req{req['index']} ({len(lines)} prompt lines):")
                for ln in lines: print(f"      {ln[:190]}")
