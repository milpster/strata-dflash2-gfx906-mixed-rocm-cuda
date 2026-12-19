#!/usr/bin/env python3
"""Per-record summary for the speed-compare-20261209 window. Records live in
records/<RUN_ID>/ (per-run) or the legacy flat records/; a record whose .INVALID sibling
exists was invalidated by the leg gate and is skipped (never consumed)."""
import glob
import json
import os

BASE = "/mnt/srcds/Strata/bench/fault-va/out/speed-compare-20261209"
RECDIR = os.path.join(BASE, "records")

files = sorted(glob.glob(os.path.join(RECDIR, "*", "cmp-*.json"))) +         sorted(glob.glob(os.path.join(RECDIR, "cmp-*.json")))
for f in files:
    if os.path.exists(f + ".INVALID"):
        print("SKIP INVALID %s" % os.path.basename(f))
        continue
    d = json.load(open(f))
    m = d.get("mem", {})
    print("%-38s wall %8.1f s | sha %s | ctx %s | max_rss %s MiB | max_swap %s MiB" % (
        os.path.relpath(f, RECDIR), d.get("wall_s", 0), str(d.get("sha256"))[:12], d.get("ctx"),
        m.get("max_rss_mib"), m.get("max_swap_used_mib")))
