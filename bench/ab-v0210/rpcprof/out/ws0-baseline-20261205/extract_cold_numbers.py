#!/usr/bin/env python3
# extract_cold_numbers.py - the WS0 baseline table extractor: for every v2 leg record, the
# COLD pass (0 reused) judge line inside the leg's own elog byte ranges + the cached pair
# lines for the tg shapes; per-shape A-vs-B deltas = the identical-arm variance.
import json, re, pathlib
W = pathlib.Path("/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/ws0-baseline-20261205")
leg_re = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)")
legs = []
for p in sorted(W.glob("CHAMP-*.json")):
    try: d = json.loads(p.read_text())
    except Exception: continue
    if "arm" in d and "requests" in d and "leg" in d: legs.append(d)
print(f"v2 leg records: {len(legs)}")
rows = {}
for d in sorted(legs, key=lambda x: (x["leg"], x["arm"])):
    elog = pathlib.Path(d["elog"]).read_bytes().replace(b"\x00", b"")
    key = (d["leg"], d["arm"])
    for r in d["requests"]:
        seg = elog[r["elog_start"]:r["elog_end"]].decode("utf-8", "replace")
        for ln in seg.splitlines():
            m = leg_re.search(ln)
            if not m: continue
            reused, read = int(m.group(2)), int(m.group(3))
            rows.setdefault(key, []).append({
                "req": r["index"], "reused": reused, "read": read,
                "ntok": int(m.group(1)), "pp": float(m.group(5)),
                "ngen": int(m.group(6)), "tg": float(m.group(8)),
            })

def fmt(x): return f"{x:.1f}"
print("\n=== THE COLD PASSES (0 reused) + cached pairs, per leg ===")
table = {}
for (leg, arm) in sorted(rows):
    passes = rows[(leg, arm)]
    cold = [p for p in passes if p["reused"] == 0]
    cached = [p for p in passes if p["reused"] > 0]
    print(f"\n{leg} {arm}:")
    for p in cold:
        print(f"  COLD  req{p['req']}: {p['ntok']} tok, PP {fmt(p['pp'])} t/s, {p['ngen']} gen, TG {fmt(p['tg'])} t/s")
    for p in cached:
        print(f"  cached req{p['req']}: {p['reused']} reused + {p['read']} read, PP {fmt(p['pp'])} t/s, {p['ngen']} gen, TG {fmt(p['tg'])} t/s")
    if cold:
        table.setdefault(leg, {})[arm] = (cold[0]["pp"], cold[0]["tg"], cold[0]["ngen"])

print("\n=== THE BASELINE TABLE (cold pass; A vs B = the identical-arm VARIANCE) ===")
print(f"{'shape':8s} {'A PP':>8s} {'B PP':>8s} {'dPP%':>7s} {'A TG':>7s} {'B TG':>7s} {'dTG%':>7s} {'A gen':>6s} {'B gen':>6s}")
for leg in sorted(table):
    if "CHAMP-A" in table[leg] and "CHAMP-B" in table[leg]:
        a, b = table[leg]["CHAMP-A"], table[leg]["CHAMP-B"]
        dpp = (b[0]/a[0]-1)*100 if a[0] else 0
        dtg = (b[1]/a[1]-1)*100 if a[1] else 0
        print(f"{leg:8s} {a[0]:8.1f} {b[0]:8.1f} {dpp:+6.2f}% {a[1]:7.1f} {b[1]:7.1f} {dtg:+6.2f}% {a[2]:6d} {b[2]:6d}")

# determinism: cross-arm reply shas per shape
print("\n=== CROSS-ARM REPLY SHAS (identical arms, temp 0) ===")
shas = {}
for d in legs:
    for r in d["requests"]:
        shas.setdefault((d["leg"], r["index"]), {})[d["arm"]] = r["response_sha256"][:16]
for k in sorted(shas):
    v = shas[k]
    if len(v) == 2:
        m = "MATCH " if len(set(v.values())) == 1 else "MISMATCH"
        print(f"  {k[0]:8s} req{k[1]}: {m} A={v['CHAMP-A']} B={v['CHAMP-B']}")