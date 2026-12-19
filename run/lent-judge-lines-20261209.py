#!/usr/bin/env python3
"""Print the judge lines for the lent A/B pp80k legs. A record whose <record>.INVALID
sibling exists was invalidated by the leg gate and is refused here."""
import json
import sys

BASE = "/mnt/srcds/Strata/bench/fault-va/out/speed-window-20261208"
sys.path.insert(0, "/mnt/srcds/Strata/bench/fault-va")
from leg_records import select_valid  # noqa: E402

for arm in ("lent1", "lent2"):
    name = "speed-%s-speed-%s-pp80k.json" % (arm, arm)
    p, cands = select_valid(BASE, name)
    if p is None:
        sys.exit("no VALID record for %s (invalidated or missing: %s)" % (arm, cands or "none"))
    d = json.load(open(p))
    elog, s, e = d["elog"], d["elog_start"], d["elog_end"]
    data = open(elog, "rb").read()[s:e]
    data = data.replace(bytes([0]), b"").decode("utf-8", "replace")
    lines = [l for l in data.split(chr(10)) if "tokens = " in l and "prompt" in l]
    print("== %s pp80k (wall %.1f s; record %s) ==" % (arm, d["wall_s"], p))
    for l in lines:
        print("   ", l[:150])
