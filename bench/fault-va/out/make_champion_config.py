#!/usr/bin/env python3
"""make_champion_config.py — derive the champion promotion config from the live prod config.

Derived-from: prod-config-staged-fix-20261127.json (the tuple the running prod boots:
run/staged-fix-pin + that config, per run/staged-fix-pin/PROMOTION-PLAN.md and the
separator window's restore at 2026-11-28 04:56).

Only three things change, and this script asserts they are the only three:
  exe  -> the champion pin's engine (run/champion-pin-20261128/rpcw-hip/strata)
  log  -> logs/engine-prod-champion.log
  env  -> the measured additions below (STRATA_STAGE_TRIM, the two fault-fix gates,
          and STRATA_GEN_ANCHOR as the anchor's off state)
Everything else (args, cache dir, cwd, sockets, sampling, budgets) is copied byte-for-byte.

Usage:
  python bench/fault-va/out/make_champion_config.py --anchor off   # anchor OFF (default)
  python bench/fault-va/out/make_champion_config.py --anchor on    # only if B5/B6 parity PASSED
"""
import argparse, copy, json, pathlib, sys

ROOT = pathlib.Path("/mnt/srcds/Strata")
BASE = ROOT / "prod-config-staged-fix-20261127.json"
OUT = ROOT / "prod-config-champion-20261128.json"
PIN_EXE = "/mnt/srcds/Strata/run/champion-pin-20261128/rpcw-hip/strata"
LOG = "/mnt/srcds/Strata/logs/engine-prod-champion.log"

ADDITIONS = {
    "STRATA_GEN_ANCHOR": None,             # filled from --anchor
    "STRATA_REFILL_STAGE_ALL": "1",        # fault-fix gate 1
    "STRATA_SESSION_RESTORE_PINNED": "1",  # fault-fix gate 2
    "STRATA_STAGE_TRIM": "1",              # the measured fastest lever
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", choices=("on", "off"), default="off")
    a = ap.parse_args()

    base = json.loads(BASE.read_text())
    out = copy.deepcopy(base)

    out["exe"] = PIN_EXE
    out["log"] = LOG
    for k, v in ADDITIONS.items():
        if k == "STRATA_GEN_ANCHOR":
            v = "1" if a.anchor == "on" else "0"
        out.setdefault("env", {})[k] = v
    out["derived_from"] = BASE.name
    out["derived_note"] = (
        "ARMED 2026-11-28 for the champion promotion (operator order: promote the latest and fastest "
        "champion). Engine = the batch-4 fault fix built from approved HEAD ef5c885e (isolated "
        "build, machine-facts flags), pinned at run/champion-pin-20261128. Env additions, each "
        "measured and cited in bench/fault-va/out/champion-promotion-runbook-2026-11-28.md: "
        "STRATA_STAGE_TRIM=1 (separator-report-2026-11-28.md: T-C +4.6 tok/s at 58k, +5.75 at the "
        "144k continuation; completion parity unverified), STRATA_REFILL_STAGE_ALL=1 + "
        "STRATA_SESSION_RESTORE_PINNED=1 (gate 1 alone 30.8 tok/s = OFF's 30.8; the pair revalidated "
        "16/16 restores clean, 0 #879, 0 faults), STRATA_GEN_ANCHOR=%s (ON only on a PASSING B5/B6 "
        "mount-hash parity). Everything else is byte-identical to %s." % (out["env"]["STRATA_GEN_ANCHOR"], BASE.name)
    )
    out["trial_note"] = (
        "CHAMPION PROMOTION, ARMED 2026-11-28 (not booted by the preparing lane). Delta vs the live "
        "prod config: exe, log, and four env additions (STRATA_STAGE_TRIM, STRATA_REFILL_STAGE_ALL, "
        "STRATA_SESSION_RESTORE_PINNED, STRATA_GEN_ANCHOR). Rollback: boot run/staged-fix-pin + "
        "prod-config-staged-fix-20261127.json again; both are untouched. "
        "See bench/fault-va/out/champion-promotion-runbook-2026-11-28.md"
    )

    # assert the diff is exactly what was declared
    assert set(out["args"]) == set(base["args"]), "args changed"
    for i, v in enumerate(base["args"]):
        assert out["args"][i] == v, "args[%d] changed" % i
    for k in base:
        if k in ("exe", "log", "env", "derived_from", "derived_note", "trial_note"):
            continue
        assert out[k] == base[k], "unexpected change: %s" % k
    env_new = {k: v for k, v in out["env"].items() if base["env"].get(k) != v}
    assert set(env_new) == set(ADDITIONS), "env diff is %s" % sorted(env_new)
    assert set(out["env"]) - set(base["env"]) == set(ADDITIONS), "env keys drifted"

    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", OUT)
    print("env additions:", json.dumps(env_new, sort_keys=True))
    print("args identical:", len(out["args"]), "of", len(base["args"]))
    print("exe:", out["exe"])
    print("log:", out["log"])

if __name__ == "__main__":
    sys.exit(main())
