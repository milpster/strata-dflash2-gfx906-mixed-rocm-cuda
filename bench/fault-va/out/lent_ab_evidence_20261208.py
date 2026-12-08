#!/usr/bin/env python3
"""Read-only evidence extraction for the 2026-12-08 lent A/B re-fire.
Prints, per arm, the serve lines that fall inside the leg's recorded elog byte range
(the engine log is append-only, so earlier runs' lines are excluded)."""
import json, sys
BASE = "bench/fault-va/out/speed-window-20261208"
for arm in ("lent2", "lent1"):
    rec = json.load(open(f"{BASE}/records/speed-{arm}-speed-{arm}-pp80k.json"))
    raw = open(f"{BASE}/logs/speed-{arm}.engine.log", "rb").read()[rec["elog_start"]:rec["elog_end"]]
    txt = raw.decode("utf-8", "replace").replace("\x00", "")
    print(f"===== {arm} leg byte-range {rec['elog_start']}..{rec['elog_end']} =====")
    for line in txt.splitlines():
        s = line.strip()
        if ("tokens = " in s and "drafts accepted" in s) or s.startswith("strata decode timing"):
            print(s[:400])
    print()
