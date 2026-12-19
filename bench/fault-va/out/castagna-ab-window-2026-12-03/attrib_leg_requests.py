#!/usr/bin/env python3
"""READ-ONLY recon: attribute each engine-log 'prompt N tokens ...' serve line to the leg
request whose recorded [elog_start, elog_end] byte window contains it. (explorer lane tool,
materialized by the parent after the child's write never landed on disk)"""
import json, glob, re

W = "/mnt/srcds/Strata/bench/fault-va/out/castagna-ab-window-2026-12-03"
KEYS = ["A0-r1","A0-r2","A1-r1","A1-r2","A2-r1","A2-r2","A3-r1","A3-r2",
        "A4-r1","A4-r2","A5-r1","A5-r2","A6-r1","A6-r2"]
pat = re.compile(rb"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms "
                 rb"\(([0-9.]+) tok/s\), (\d+) generated in (\d+) ms \(([0-9.]+) tok/s\), "
                 rb"drafts accepted (\d+) of (\d+)")
hitpat = re.compile(rb"decode expert cache hit rate: ([0-9.]+)% \((\d+) hits / (\d+) lookups\); "
                    rb"(\d+) more read by the GPU over PCIe or from another GPU \(([0-9.]+)% of all (\d+) routed\)")

def fmt(m, off):
    return (f"prompt={m.group(1).decode()} reused={m.group(2).decode()} read={m.group(3).decode()} "
            f"gen={m.group(6).decode()} drafts={m.group(9).decode()}/{m.group(10).decode()} @off{off}")

for key in KEYS:
    recs = sorted(glob.glob(f"{W}/records/{key}/*.json"))
    if not recs:
        print(f"--- {key}: NO RECORD"); continue
    rec = json.load(open(recs[0]))
    blob = open(rec["elog"], "rb").read()
    whole = [(m.start(), m) for m in pat.finditer(blob)]
    print(f"--- {key}  log={rec['elog'].split('/')[-1]} logsize={len(blob)} leg_window=[{rec['elog_start']},{rec['elog_end']}]")
    for r in rec["requests"]:
        s, e = r["elog_start"], r["elog_end"]
        inside = [fmt(m, off) for off, m in whole if s <= off < e]
        print(f"  req{r['index']} wall={r['wall_s']}s sha={r['response_sha256'][:12]} win=[{s},{e}] -> " +
              (" ;; ".join(inside) if inside else "(no serve prompt line in this window)"))
    for off, m in whole:
        if not any(q["elog_start"] <= off < q["elog_end"] for q in rec["requests"]):
            print(f"  UNATTRIBUTED {fmt(m, off)}")
    hits = [(off, m) for off, m in ((m.start(), m) for m in hitpat.finditer(blob))
            if any(q["elog_start"] <= off < q["elog_end"] for q in rec["requests"])]
    for r in rec["requests"]:
        h = [m for off, m in hits if r["elog_start"] <= off < r["elog_end"]]
        for m in h:
            print(f"    req{r['index']} hit-rate {m.group(1).decode()}% hits={m.group(2).decode()}/{m.group(3).decode()} pcie_rows={m.group(4).decode()} ({m.group(5).decode()}% of {m.group(6).decode()} routed)")
