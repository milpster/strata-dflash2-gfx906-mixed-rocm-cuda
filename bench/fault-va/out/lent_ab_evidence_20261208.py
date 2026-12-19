#!/usr/bin/env python3
"""Read-only evidence extraction for the 2026-12-08 lent A/B re-fire.
Prints, per arm, the serve lines that fall inside the leg's recorded elog byte range
(the engine log is append-only, so earlier runs' lines are excluded).

RECORD SELECTION: a record whose <record>.INVALID sibling exists was invalidated by the
leg gate (foreign traffic / short / empty / truncated) and must NOT be consumed. This
reader filters invalidated records and prefers a VALID one explicitly - newest run id
(records/<RUN_ID>/), then the legacy flat records/<name> - never by filesystem mtime.
"""
import json
import os
import sys

BASE = "bench/fault-va/out/speed-window-20261208"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from leg_records import select_valid  # noqa: E402


def find_record(arm):
    name = f"speed-{arm}-speed-{arm}-pp80k.json"
    path, cands = select_valid(BASE, name)
    if path is None:
        sys.exit(f"no VALID record for arm {arm} under {BASE}/records "
                 f"(invalidated or missing: {cands or 'none'}) - refusing to consume it")
    print(f"  (record: {path})")
    return path


for arm in ("lent2", "lent1"):
    rec = json.load(open(find_record(arm)))
    raw = open(f"{BASE}/logs/speed-{arm}.engine.log", "rb").read()[rec["elog_start"]:rec["elog_end"]]
    txt = raw.decode("utf-8", "replace").replace("\x00", "")
    print(f"===== {arm} leg byte-range {rec['elog_start']}..{rec['elog_end']} =====")
    for line in txt.splitlines():
        s = line.strip()
        if ("tokens = " in s and "drafts accepted" in s) or s.startswith("strata decode timing"):
            print(s[:400])
    print()
