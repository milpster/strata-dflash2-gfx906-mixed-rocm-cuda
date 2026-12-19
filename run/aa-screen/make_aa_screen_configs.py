#!/usr/bin/env python3
"""Build the three A/A-screen boot configs from the production config.

Only two fields differ per boot: "log" and the --conversation-cache-dir argument.
Prints a round-trip diff proving exactly those differ.
"""
import copy
import json
import os

ROOT = "/mnt/srcds/Strata"
BASE = os.path.join(ROOT, "prod-config-20261209-convfix-k1.json")
OUT = os.path.join(ROOT, "run/aa-screen")
base = json.load(open(BASE))

for i in (1, 2, 3):
    cfg = copy.deepcopy(base)
    cfg["log"] = "%s/i%d-engine.log" % (OUT, i)
    k = cfg["args"].index("--conversation-cache-dir")
    cfg["args"][k + 1] = "%s/cache-%d" % (OUT, i)
    path = "%s/config-%d.json" % (OUT, i)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    diff = []
    for key in sorted(set(base) | set(cfg)):
        if key == "args":
            continue
        if base.get(key) != cfg.get(key):
            diff.append("  %s: %r -> %r" % (key, base.get(key), cfg.get(key)))
    for idx, (x, y) in enumerate(zip(base["args"], cfg["args"])):
        if x != y:
            diff.append("  args[%d]: %r -> %r" % (idx, x, y))
    print("config-%d: args len %d vs %d, %d differing field(s)" % (i, len(base["args"]), len(cfg["args"]), len(diff)))
    for line in diff:
        print(line)
