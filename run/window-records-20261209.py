import json, glob, os
files = sorted(glob.glob("/mnt/srcds/Strata/bench/fault-va/out/speed-compare-20261209/records/cmp-*.json"))
for f in files:
    d = json.load(open(f))
    m = d.get("mem", {})
    print("%-38s wall %8.1f s | sha %s | ctx %s | max_rss %s MiB | max_swap %s MiB" % (
        os.path.basename(f), d.get("wall_s", 0), str(d.get("sha256"))[:12], d.get("ctx"),
        m.get("max_rss_mib"), m.get("max_swap_used_mib")))
