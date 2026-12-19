#!/usr/bin/env python3
"""generate_test_run_arms_20261201.py — the config arms for the next prod-down testing run.

From the champion config (prod-config-champion-20261201-ports.json), one file per approved leg:
baseline (the control), #1 prompt-cache-every 4096, #1b park-gain 0, #2a/#2b read-window 16/32,
#3 cache-ram 2048, #4 split-overlap. Each arm changes exactly ONE variable (the discipline).
Trial-note fields mark provenance; nothing here boots anything.
"""
import copy, json, os, sys

SRC = "/mnt/srcds/Strata/prod-config-champion-20261201-ports.json"
OUT = "/mnt/srcds/Strata/run/test-run-arms-20261201"

def load():
    with open(SRC) as f:
        return json.load(f)

def set_arg(cfg, flag, value):
    args = cfg["args"]
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args.extend([flag, value])

def set_env(cfg, key, value):
    cfg.setdefault("env", {})[key] = value

def note(cfg, leg, change):
    cfg["trial_note"] = f"test-run arm {leg} (2026-12-01): {change}; derived from prod-config-champion-20261201-ports.json; single-variable change, never auto-promoted"

def write(cfg, name):
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    print(f"  wrote {path}")

os.makedirs(OUT, exist_ok=True)

arms = []
base = load(); note(base, "baseline", "the champion config unchanged (the control arm)"); arms.append((base, "arm-baseline.json"))
a1 = load(); set_arg(a1, "--prompt-cache-every", "4096"); note(a1, "#1", "--prompt-cache-every 16384(default)->4096"); arms.append((a1, "arm-1-prompt-cache-every-4096.json"))
a1b = load(); set_arg(a1b, "--conversation-cache-park-gain", "0"); note(a1b, "#1b", "--conversation-cache-park-gain 4096->0"); arms.append((a1b, "arm-1b-park-gain-0.json"))
a2a = load(); set_env(a2a, "STRATA_POOL_READ_WINDOW", "16"); note(a2a, "#2a", "STRATA_POOL_READ_WINDOW 8->16 (env)"); arms.append((a2a, "arm-2a-read-window-16.json"))
a2b = load(); set_env(a2b, "STRATA_POOL_READ_WINDOW", "32"); note(a2b, "#2b", "STRATA_POOL_READ_WINDOW 8->32 (env)"); arms.append((a2b, "arm-2b-read-window-32.json"))
a3 = load(); set_arg(a3, "--conversation-cache-ram-mib", "2048"); note(a3, "#3", "--conversation-cache-ram-mib 512->2048"); arms.append((a3, "arm-3-cache-ram-2048.json"))
a4 = load(); set_env(a4, "STRATA_SPLIT_OVERLAP", "1"); note(a4, "#4", "STRATA_SPLIT_OVERLAP ->1 (env)"); arms.append((a4, "arm-4-split-overlap-1.json"))

for cfg, name in arms:
    write(cfg, name)
print(f"  {len(arms)} arms written; baseline env read_window = {base.get('env', {}).get('STRATA_POOL_READ_WINDOW', 'ABSENT (launcher sets it)')}")
