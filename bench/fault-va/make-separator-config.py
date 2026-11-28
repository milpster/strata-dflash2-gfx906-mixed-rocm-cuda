#!/usr/bin/env python3
"""Derive prod-config-staged-fix-separator.json from the promoted base config.

Exactly one string changes: the value after --conversation-cache-dir (args index 47)
becomes /mnt/srcds/Strata/run/separator-cache.  Nothing else is touched.
Runbook: bench/fault-va/out/separator-runbook-2026-11-28.md sec 2c.
"""
import json
import sys

BASE = "/mnt/srcds/Strata/prod-config-staged-fix-20261127.json"
OUT = "/mnt/srcds/Strata/prod-config-staged-fix-separator.json"
OLD = "/mnt/srcds/Strata/run/prod-staged-fix-cache"
NEW = "/mnt/srcds/Strata/run/separator-cache"
KEY = "--conversation-cache-dir"

base = json.load(open(BASE))
cfg = json.loads(json.dumps(base))
args = cfg["args"]

idx = args.index(KEY)
assert args[idx + 1] == OLD, f"unexpected old value {args[idx+1]!r}"
# runbook sec 2c recorded index 47; the frozen config has drifted to 56. The key lookup is
# authoritative and the single-string assertion below proves only that value changed.
args[idx + 1] = NEW

# prove exactly one differing string
diffs = [(i, a, b) for i, (a, b) in enumerate(zip(base["args"], cfg["args"])) if a != b]
assert len(base["args"]) == len(cfg["args"])
assert len(diffs) == 1 and diffs[0][0] == idx + 1, diffs
for k in set(base) | set(cfg):
    if k == "args":
        continue
    assert base[k] == cfg[k], f"config key {k} changed"

json.dump(cfg, open(OUT, "w"), indent=2)
print(f"wrote {OUT}")
print(f"single diff at args[{idx+1}]: {diffs[0][1]!r} -> {diffs[0][2]!r}")
sys.exit(0)
