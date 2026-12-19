#!/usr/bin/env python3
"""Build the five ABBA A/B-screen boot configs from the production config.

Copied from run/aa-screen/make_aa_screen_configs.py (the A/A script is left
frozen).  Per boot exactly three things may differ from
prod-config-20261209-convfix-k1.json:
  1. "log"                      -> run/ab-screen/i-<tag>-engine.log
  2. args[57]                   -> run/ab-screen/cache-<tag>
  3. env.STRATA_HELPER_PROMPT_BUFFER -> "0" (w/off) or "1" (on)
Anything else fails the proof.  Prints the full top-level diff and the full args
position diff against prod, and the resolved three fields.
"""
import copy
import json
import os

ROOT = "/mnt/srcds/Strata"
BASE = os.path.join(ROOT, "prod-config-20261209-convfix-k1.json")
OUT = os.path.join(ROOT, "run/ab-screen")
RECORDS = os.path.join(ROOT, "bench/fault-va/out/ab-screen/records")

# ABBA with the warmup first; warmup runs the off (mapped) path.
PLAN = [
    ("w", "0"),
    ("off1", "0"),
    ("on1", "1"),
    ("on2", "1"),
    ("off2", "0"),
]
ENV_KEY = "STRATA_HELPER_PROMPT_BUFFER"

base = json.load(open(BASE))
k = base["args"].index("--conversation-cache-dir")
assert k + 1 == 57, "conversation-cache-dir is not args[57] (got %d)" % (k + 1)
assert base["args"][k] == "--conversation-cache-dir"
print("prod args[57] is the value of args[56]=%r -> %r"
      % (base["args"][k], base["args"][k + 1]))
print("prod env has %s: %r" % (ENV_KEY, ENV_KEY in base["env"]))
print()

os.makedirs(RECORDS, exist_ok=True)

for tag, want in PLAN:
    cfg = copy.deepcopy(base)
    cfg["log"] = "%s/i-%s-engine.log" % (OUT, tag)
    cfg["args"][k + 1] = "%s/cache-%s" % (OUT, tag)
    cfg["env"][ENV_KEY] = want
    path = "%s/config-%s.json" % (OUT, tag)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)

    cache = "%s/cache-%s" % (OUT, tag)
    os.makedirs(cache, exist_ok=True)
    if os.listdir(cache):
        raise SystemExit("FAIL: cache dir not empty: %s -> %r" % (cache, os.listdir(cache)))

    # ---- proof: full top-level diff (args handled separately) ----
    top = []
    for key in sorted(set(base) | set(cfg)):
        if key == "args":
            continue
        if base.get(key) != cfg.get(key):
            top.append(key)
    # ---- proof: full args position diff ----
    if len(base["args"]) != len(cfg["args"]):
        raise SystemExit("FAIL %s: args length %d != %d"
                         % (tag, len(base["args"]), len(cfg["args"])))
    args = [(i, x, y) for i, (x, y) in enumerate(zip(base["args"], cfg["args"])) if x != y]
    # ---- proof: env sub-diff ----
    env = [(kk, base["env"].get(kk, "<absent>"), cfg["env"].get(kk, "<absent>"))
           for kk in sorted(set(base["env"]) | set(cfg["env"]))
           if base["env"].get(kk) != cfg["env"].get(kk)]

    print("config-%s.json: args len %d, differing top-level keys (excluding args): %r"
          % (tag, len(cfg["args"]), top))
    for key in top:
        if key == "env":
            continue  # printed as the env sub-diff below, which is the full delta
        print("  TOP %s: %r -> %r" % (key, base.get(key), cfg.get(key)))
    for kk, x, y in env:
        print("  TOP env.%s: %r -> %r" % (kk, x, y))
    for i, x, y in args:
        print("  args[%d]: %r -> %r" % (i, x, y))

    # ---- assertions: exactly the three allowed differences ----
    if top != ["env", "log"]:
        raise SystemExit("FAIL %s: top-level keys differ other than env/log: %r" % (tag, top))
    if [i for i, _, _ in args] != [57]:
        raise SystemExit("FAIL %s: args diff is not exactly [57]: %r"
                         % (tag, [i for i, _, _ in args]))
    if env != [(ENV_KEY, "<absent>", want)]:
        raise SystemExit("FAIL %s: env diff is not exactly %s: %r" % (tag, ENV_KEY, env))
    if cfg["args"][k + 1] != "%s/cache-%s" % (OUT, tag):
        raise SystemExit("FAIL %s: cache arg drift" % tag)
    if cfg["env"][ENV_KEY] != want:
        raise SystemExit("FAIL %s: env value drift" % tag)

    print("  RESOLVED log=%r args[57]=%r env.%s=%r"
          % (cfg["log"], cfg["args"][57], ENV_KEY, cfg["env"][ENV_KEY]))
    print("  PROOF OK: only log, args[57], env.%s differ from prod" % ENV_KEY)
    print()

print("all five configs written to %s" % OUT)
print("empty caches: " + ", ".join("%s/cache-%s" % (OUT, t) for t, _ in PLAN))
print("records dir: %s" % RECORDS)
