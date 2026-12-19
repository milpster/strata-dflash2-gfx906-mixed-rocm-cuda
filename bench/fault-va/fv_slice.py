#!/usr/bin/env python3
"""fv_slice.py - print the interesting engine-log lines of one boot's leg records (read-only)."""
import json, os, sys
KEY = sys.argv[1]
W = "/mnt/srcds/Strata/bench/fault-va/out/fault-val"
rdir = os.path.join(W, "records", KEY)
KEYS = ("disk park", "parked", "disk restore skipped", "restored ", "K/V grown",
        "expert cache gave", "foresight", "conversation cache: disk tier", "#879",
        "non-finite", "Memory access fault", "GPU reset")
for name in sorted(os.listdir(rdir)):
    if not name.endswith(".json"):
        continue
    rec = json.load(open(os.path.join(rdir, name)))
    path = rec["elog"] if os.path.isabs(rec["elog"]) else os.path.join("/mnt/srcds/Strata", rec["elog"])
    with open(path, "rb") as f:
        f.seek(rec["elog_start"])
        text = f.read(max(0, rec["elog_end"] - rec["elog_start"])).decode("utf-8", "replace").replace("\x00", "\n")
    print("=====", name, "leg=", rec["leg"], "wall=", round(rec["wall_s"], 1))
    for line in text.splitlines():
        if any(k in line for k in KEYS):
            print("  ", line.strip()[:240])
