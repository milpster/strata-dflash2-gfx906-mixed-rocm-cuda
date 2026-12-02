#!/usr/bin/env python3
"""ab9 stage-3 arm validator: the arm-s*.json grid must be single-lever env diffs of the LIVE config,
and every lever must be written the way ITS OWN GATE reads it.

Why this file exists next to validate-arms.py: the stage-3 levers are environment variables, and env
gates are NOT all alike.  A value-aware gate (atoi(v) != 0) means what it says, so "0" is a real off.
A presence-only gate (getenv(...) != nullptr) has no off value at all - writing "0" SETS the key and
boots the lever ON.  The Q8_K wire is presence-only at BOTH of its gates (src/core/expert_helper_socket.cpp:679,
src/core/remote_experts.cpp:568) and serve/server.py exports the config env verbatim (env[str(k)] = str(v)),
so an arm that wants Q8_K off must OMIT the key.  That contamination is what this validator refuses:
PRESENCE_ONLY keys are blessed for absence and rejected for a present "0" (review 2026-12-02, FIX 1).

Checks per arm:
  (a) env-only diff vs the live config, and exactly the declared lever keys;
  (b) PRESENCE_ONLY: a Q8_K-off arm omits the key (never "0"); a Q8_K-on arm writes exactly "1";
      value-aware: PIPE in {"0","1"}, DEEP_TOK a positive integer;
  (c) the launcher-carried identity equals the live file (exe, port, sockets, slots, gpu, split, cwd) -
      an arm moves env, never the binary or a socket (the ud socket-name precedent);
  (d) every absolute path the arm references exists on disk;
  (e) the grid: s5 and s6 differ from s4 by DEEP_TOK alone, at 8192 and 16384.
PASS/FAIL per arm, exit non-zero if any fails.  Read-only: prod config and launcher are never written,
no process is touched, nothing is booted.

Usage: validate-arms3.py [--verbose]
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROD = ROOT / "prod-config-swift15-f16kv-dflash-w4-q4_0-mixed.json"

# The keys whose engine gate is getenv(name) != nullptr: off = absent, and a present "0" is ON.
PRESENCE_ONLY = {"STRATA_EXPERT_HELPER_Q8K"}
# The keys whose gate parses the value: off is "0" and that is honest.
VALUE_AWARE = {"STRATA_PREFILL_HELPER", "STRATA_PREFILL_HELPER_PIPE", "STRATA_PREFILL_HELPER_DEEP_TOK"}
IDENTITY = ("exe", "port", "expert_helper_socket", "expert_helper_socket2", "expert_helper_slots",
            "gpu", "layer_split", "cwd")
# Q8_K per arm: True = the lever must be ON, False = the key must be ABSENT.
Q8K_ON = {"s0": False, "s1": False, "s2": True, "s3": False, "s4": True, "s5": True, "s6": True}
# The declared env delta per arm (what may differ from the live config's env, and nothing else).
DECL = {
    "s0": {"STRATA_PREFILL_HELPER"},
    "s1": {"STRATA_PREFILL_HELPER", "STRATA_PREFILL_HELPER_PIPE"},
    "s2": {"STRATA_PREFILL_HELPER", "STRATA_PREFILL_HELPER_PIPE", "STRATA_EXPERT_HELPER_Q8K"},
    "s3": {"STRATA_PREFILL_HELPER", "STRATA_PREFILL_HELPER_PIPE"},
    "s4": {"STRATA_PREFILL_HELPER", "STRATA_PREFILL_HELPER_PIPE", "STRATA_EXPERT_HELPER_Q8K",
           "STRATA_PREFILL_HELPER_DEEP_TOK"},
    "s5": {"STRATA_PREFILL_HELPER", "STRATA_PREFILL_HELPER_PIPE", "STRATA_EXPERT_HELPER_Q8K",
           "STRATA_PREFILL_HELPER_DEEP_TOK"},
    "s6": {"STRATA_PREFILL_HELPER", "STRATA_PREFILL_HELPER_PIPE", "STRATA_EXPERT_HELPER_Q8K",
           "STRATA_PREFILL_HELPER_DEEP_TOK"},
}
ARMS = ("s0", "s1", "s2", "s3", "s4", "s5", "s6")
GRID = (("s5", "8192"), ("s6", "16384"))


def check(arm: str, live: dict, verbose: bool) -> list:
    cfg = json.loads((HERE / f"arm-{arm}.json").read_text())
    env = cfg["env"]
    bad = []

    # (a) env-only diff, exactly the declared keys
    non_env = {k for k in set(cfg) | set(live) if not k.startswith("_ab9") and k != "env" and cfg.get(k) != live.get(k)}
    if non_env:
        bad.append(f"(a) non-env drift {sorted(non_env)}")
    delta = {k for k in set(env) | set(live["env"]) if env.get(k) != live["env"].get(k)}
    if not delta <= DECL[arm]:
        bad.append(f"(a) env delta {sorted(delta)} outside the declared lever {sorted(DECL[arm])}")

    # (b) each key written the way its own gate reads it
    key = "STRATA_EXPERT_HELPER_Q8K"
    if Q8K_ON[arm]:
        if env.get(key) != "1":
            bad.append(f"(b) {key} must be '1' for an ON arm, got {env.get(key)!r}")
    elif key in env:
        bad.append(f"(b) {key}={env[key]!r} PRESENT on an OFF arm - the gate is presence-only "
                   f"(expert_helper_socket.cpp:679, remote_experts.cpp:568), so this boots the wire ON; "
                   f"the key has to be ABSENT")
    if env.get("STRATA_PREFILL_HELPER_PIPE", "0") not in ("0", "1"):
        bad.append("(b) STRATA_PREFILL_HELPER_PIPE must be '0' or '1' (atoi gate)")
    deep = env.get("STRATA_PREFILL_HELPER_DEEP_TOK")
    if deep is not None and (not deep.isdigit() or int(deep) <= 0):
        bad.append(f"(b) STRATA_PREFILL_HELPER_DEEP_TOK={deep!r} is not a positive integer (atoll gate)")
    unknown = {k for k in delta if k not in PRESENCE_ONLY and k not in VALUE_AWARE}
    if unknown:
        bad.append(f"(b) undeclared lever keys {sorted(unknown)} - add them to the gate table, with their gate read")

    # (c) the launcher-carried identity is the live one
    for k in IDENTITY:
        if cfg.get(k) != live.get(k):
            bad.append(f"(c) {k} {cfg.get(k)!r} != live {live.get(k)!r}")

    # (d) referenced paths exist
    paths = [cfg.get("exe"), cfg.get("tokenizer"), cfg.get("cwd"), cfg.get("log")]
    paths += [p for p in cfg.get("lib_dirs", []) if isinstance(p, str)]
    args = cfg["args"]
    paths += [args[i + 1] for i, x in enumerate(args)
              if isinstance(x, str) and x.startswith("--") and i + 1 < len(args) and str(args[i + 1]).startswith("/")]
    missing = sorted({p for p in paths if isinstance(p, str) and not pathlib.Path(p).exists()})
    if missing:
        bad.append(f"(d) missing paths {missing}")

    if verbose:
        q = env[key] if key in env else "ABSENT"
        print(f"    env delta={sorted(delta)} Q8K={q} PIPE={env.get('STRATA_PREFILL_HELPER_PIPE','-')} "
              f"DEEP_TOK={deep or '-'}")
    return bad


def main() -> int:
    verbose = "--verbose" in sys.argv
    live = json.loads(PROD.read_text())
    fails = 0
    for arm in ARMS:
        bad = check(arm, live, verbose)
        print(f"arm-{arm}  {'PASS' if not bad else 'FAIL'}")
        for b in bad:
            print(f"    {b}")
        fails += bool(bad)

    # (e) the grid: the sweep rows are DEEP_TOK-alone diffs of the pin default, at the swept values
    s4 = json.loads((HERE / "arm-s4.json").read_text())["env"]
    for name, want in GRID:
        env = json.loads((HERE / f"arm-{name}.json").read_text())["env"]
        diff = {k for k in set(s4) | set(env) if s4.get(k) != env.get(k)}
        ok = diff == {"STRATA_PREFILL_HELPER_DEEP_TOK"} and env.get("STRATA_PREFILL_HELPER_DEEP_TOK") == want
        print(f"grid {name} vs s4 = DEEP_TOK {want} alone  {'PASS' if ok else 'FAIL'}  diff={sorted(diff)}")
        fails += (not ok)

    print(f"validate-arms3: {'PASS' if fails == 0 else f'FAIL ({fails})'} "
          f"(live exe {live['exe']}; presence-only keys checked: {sorted(PRESENCE_ONLY)})")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
