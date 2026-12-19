#!/usr/bin/env python3
"""Second pass: all decode-timing lines for the decisive legs (Dec 7 around the 35-class).
Read-only."""
import json, os, re, sys

ROOT = "/mnt/srcds/Strata"
rows = json.load(open(os.path.join(ROOT, "run/speed_changepoint_q2_allrows_20261207.json")))
dec = re.compile(r"strata decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window")
gen = re.compile(r"prompt (\d+) tokens = .*?, (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)(, drafts accepted (\d+) of (\d+))?")

want = sys.argv[1:]
seen = set()
for r in rows:
    name = r["src"]
    if not any(w in name for w in want):
        continue
    if name in seen:
        continue
    seen.add(name)
    d = json.load(open(name))
    elog = d.get("elog")
    if not elog or not os.path.exists(elog):
        print("MISSING elog", name); continue
    raw = open(elog, "rb").read().replace(b"\x00", b"").decode("utf-8", "replace")
    s, e = d.get("elog_start"), d.get("elog_end")
    seg = raw[s:e] if (s and e and e > s) else raw
    print("=" * 100)
    print(name.split("/")[-1], "engine", str(d.get("engine_sha256"))[:8], "ts", r["tsstr"])
    filled = [ln for ln in raw.splitlines() if "filled" in ln and "pairs" in ln]
    print("  fill:", filled[0][-110:] if filled else "none")
    for g in gen.findall(seg):
        dr = f"drafts {g[5]} of {g[6]}" if g[5] else "drafts -"
        print(f"  gen {g[1]:>4} tok {g[4]:>5} tok/s {dr}")
    for x in dec.findall(seg):
        print(f"  dec {x[0]:>3} win T {x[1]} {x[2]:>4} tok/win {x[3]:>7} ms/win")
