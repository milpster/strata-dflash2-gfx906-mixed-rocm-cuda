#!/usr/bin/env python3
import json, copy, sys
src = "/mnt/srcds/Strata/prod-config-20261209-convfix-k1.json"
base = json.load(open(src))
for i in (1,2,3):
    c = copy.deepcopy(base)
    c["log"] = "/mnt/srcds/Strata/run/spot/i%d-engine.log" % i
    a = c["args"]
    k = a.index("--conversation-cache-dir")
    a[k+1] = "/mnt/srcds/Strata/run/spot/cache-%d" % i
    with open("/mnt/srcds/Strata/run/spot/config-%d.json" % i, "w") as f:
        json.dump(c, f, indent=1)
    # round-trip diff
    d = []
    for key in sorted(set(base) | set(c)):
        if key == "args":
            continue
        if base.get(key) != c.get(key):
            d.append("  %s: %r -> %r" % (key, base.get(key), c.get(key)))
    for idx, (x, y) in enumerate(zip(base["args"], c["args"])):
        if x != y:
            d.append("  args[%d]: %r -> %r" % (idx, x, y))
    print("config-%d: %d differing fields, args len %d vs %d" % (i, len(d), len(base["args"]), len(c["args"])))
    for line in d:
        print(line)
