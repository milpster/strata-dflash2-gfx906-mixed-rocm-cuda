#!/usr/bin/env python3
"""Audit of the speed-changepoint analysis: re-derive TG / ms-per-window from records+elogs.
Read-only. Writes nothing."""
import json, os, re

ROOT = "/mnt/srcds/Strata"
ROWS = os.path.join(ROOT, "run/speed_changepoint_q2_allrows_20261207.json")
rows = json.load(open(ROWS))

def show(label, sel, limit=40):
    print("\n==", label)
    print(f"{'ts':17} {'arm':22} {'leg':26} {'sha':12} {'corp':8} {'tok':>4} {'tps':>5} {'swap':>6} {'cf':>5} {'drafts':>6}")
    n = 0
    for r in sorted(sel, key=lambda x: x["ts"]):
        print(f"{r['tsstr']:17} {r['arm'][:22]:22} {r['leg'][:26]:26} {str(r['sha'])[:12]:12} {str(r['corpus'])[:8]:8} "
              f"{r['gen_tok']:>4} {r['gen_tps']:>5} {str(r['swap']):>6} {str(r['cf']):>5} {str(r['drafts']):>6}")
        n += 1
        if n >= limit: break
    print("count:", n)

d6 = [r for r in rows if r["day"] == "2026-12-06" and (r["swap"] or 0) >= 3000]
show("Dec 6, swap>=3000 MiB", d6)
show("Dec 7 all", [r for r in rows if r["day"] == "2026-12-07"], 60)
show("Dec 6 after 19:00", [r for r in rows if r["day"] == "2026-12-06" and r["tsstr"] >= "2026-12-06 19:00"], 40)
show("any 40.5<=tps<=42.5 on Dec 6-7", [r for r in rows if r["day"] in ("2026-12-06","2026-12-07") and 40.5 <= r["gen_tps"] <= 42.5], 40)

keys = set()
for r in rows:
    keys |= set(r.keys())
print("\n== harvested-row keys:", sorted(keys))
rec_keys = set()
for src in {r["src"] for r in rows}:
    try:
        d = json.load(open(src))
    except Exception:
        continue
    rec_keys |= set(d.keys())
print("== record keys:", sorted(rec_keys))
print("== ms/window-ish fields in records:",
      [k for k in rec_keys if "ms" in k.lower() or "window" in k.lower() or "tok" in k.lower()])

dec = re.compile(r"strata decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window")
gen = re.compile(r"prompt (\d+) tokens = .*?, (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)(?:, drafts accepted (\d+) of (\d+))?")
FILL = b"filled 7889 pairs = 14.86"

def readlog(p):
    return open(p, "rb").read().replace(b"\x00", b"").decode("utf-8", "replace")

print("\n== ms/window harvest: Dec 6 high-swap legs + all Dec 7 legs")
targets = [r["src"] for r in rows if (r["day"] == "2026-12-06" and (r["swap"] or 0) >= 3000) or r["day"] == "2026-12-07"]
seen = set()
for src in targets:
    if src in seen:
        continue
    seen.add(src)
    try:
        d = json.load(open(src))
    except Exception as exc:
        print("  unreadable", src, exc); continue
    elog = d.get("elog")
    if not elog or not os.path.exists(elog):
        print("  MISSING elog:", src); continue
    raw = readlog(elog)
    filled = "14.86" if FILL in open(elog, "rb").read() else "0.0/other"
    s, e = d.get("elog_start"), d.get("elog_end")
    seg = raw[s:e] if (s is not None and e is not None and e > s) else raw
    dl, gl = dec.findall(seg), gen.findall(seg)
    print(f"  {src.split('/')[-1]:52} sha={str(d.get('engine_sha256'))[:8]} fill={filled}")
    for g in gl[-2:]:
        print(f"     gen: {g[1]} tok, {g[3]} tok/s, drafts {g[4]} of {g[5]}")
    for x in dl[-2:]:
        print(f"     dec: {x[0]} win, T {x[1]}, {x[2]} tok/win, {x[3]} ms/win")
