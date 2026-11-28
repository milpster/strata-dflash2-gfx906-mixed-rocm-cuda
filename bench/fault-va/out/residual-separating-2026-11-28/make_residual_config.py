#!/usr/bin/env python3
"""make_residual_config.py - derive the window's two configs from the promoted pin config.

Same pattern as bench/fault-va/make-separator-config.py: copy the frozen config, change the
minimum, and prove the change with assertions so neither file can drift unnoticed.

Outputs (both under this directory's configs/):
  pin-r1.json     the unchanged pin. Exactly ONE string differs from
                  prod-config-staged-fix-20261127.json: the --conversation-cache-dir value
                  becomes run/residual-sep-cache, a window-owned cache that sep_trial_boot.sh
                  empties before every boot (the warm-cache lesson, separator runbook sec 2c).
  wenv-unset.json pin-r1.json with env.HSA_USERPTR_FOR_PAGED_MEM REMOVED and nothing else.

Why wenv-unset.json: every W-window boot ran the engine under
'env -u HSA_USERPTR_FOR_PAGED_MEM' (bench/ab-v0210/rpcprof/port_ab_boot.sh:57-60) and no
W-window config carried the key (port_ab_contract.py:300-317), so the W-era engine env had it
UNSET. The promoted fork config carries HSA_USERPTR_FOR_PAGED_MEM=0 (verified: jq .env). The
server overlays the config's env onto its own environment for the engine child
(v0215/serve/server.py child_env(), cfg env loop), so the config key - not the launcher's
'env -u' - is what the engine sees. That is why the separating pair varies the CONFIG key and
keeps the launcher's stripping on both arms, exactly as the W window ran it.

Read-only with respect to the frozen config: it is opened for reading only.
"""
import hashlib
import json
import pathlib

ROOT = pathlib.Path("/mnt/srcds/Strata")
HERE = pathlib.Path(__file__).resolve().parent
BASE = ROOT / "prod-config-staged-fix-20261127.json"
BASE_SHA256 = "dc646ae275e0083247d81da95aabbe29a3651416bbea4e069e7924ce3cd18abb"
CACHE_KEY = "--conversation-cache-dir"
NEW_CACHE = str(ROOT / "run" / "residual-sep-cache")
USERPTR = "HSA_USERPTR_FOR_PAGED_MEM"
# The engine takes its helper sockets from these CONFIG keys (serve/server.py:4007-4017), not
# from the launcher's --socket (that one is the helper's own bind). The base config therefore
# carries the PROD socket paths; on the trial lane the pair listens on trial-spill40*, so both
# keys must be retargeted or the engine dials prod (2026-11-28: observed as "helper connect
# failed ... prod-iq3xxs-ud-mixed.sock", generation 1..13).
SOCK_KEY = "expert_helper_socket"
SOCK2_KEY = "expert_helper_socket2"
NEW_SOCK = str(ROOT / "run" / "trial-spill40.sock")
NEW_SOCK2 = str(ROOT / "run" / "trial-spill40-2.sock")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def main():
    raw = BASE.read_bytes()
    got = sha(raw)
    assert got == BASE_SHA256, f"frozen base drifted: {got} != {BASE_SHA256}"
    base = json.loads(raw)

    pin = json.loads(json.dumps(base))
    idx = pin["args"].index(CACHE_KEY)
    old = pin["args"][idx + 1]
    pin["args"][idx + 1] = NEW_CACHE
    assert len(pin["args"]) == len(base["args"])
    diffs = [(i, a, b) for i, (a, b) in enumerate(zip(base["args"], pin["args"])) if a != b]
    assert diffs == [(idx + 1, old, NEW_CACHE)], diffs
    # The two helper-socket keys are the lane addressing: prod paths -> the trial lane's.
    sock_changes = {}
    for key, new in ((SOCK_KEY, NEW_SOCK), (SOCK2_KEY, NEW_SOCK2)):
        sock_changes[key] = (base[key], pin[key])
        pin[key] = new
    for key in set(base) | set(pin):
        if key in ("args", SOCK_KEY, SOCK2_KEY):
            continue
        assert base[key] == pin[key], f"pin-r1 changed config key {key}"

    wenv = json.loads(json.dumps(pin))
    assert wenv["env"].get(USERPTR) == "0", f"expected the pin to carry {USERPTR}=0"
    del wenv["env"][USERPTR]
    assert pin["env"].keys() - wenv["env"].keys() == {USERPTR}
    assert wenv["env"].keys() == pin["env"].keys() - {USERPTR}
    assert wenv["args"] == pin["args"]

    out = HERE / "configs"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, cfg in (("pin-r1.json", pin), ("wenv-unset.json", wenv)):
        blob = (json.dumps(cfg, indent=2) + "\n").encode()
        (out / name).write_bytes(blob)
        rows.append((name, sha(blob), len(blob)))
    (out / "diff.txt").write_text(
        "base            " + BASE_SHA256 + "  " + str(BASE) + "\n"
        + "pin-r1.json     " + rows[0][1] + "  one args string: "
        + f"args[{idx + 1}] {old!r} -> {NEW_CACHE!r}\n"
        + "wenv-unset.json " + rows[1][1] + "  = pin-r1.json minus env."
        + USERPTR + f" (was {pin['env'][USERPTR]!r})\n"
        + "lane sockets    " + SOCK_KEY + " " + sock_changes[SOCK_KEY][0] + " -> " + NEW_SOCK + "\n"
        + "                " + SOCK2_KEY + " " + sock_changes[SOCK2_KEY][0] + " -> " + NEW_SOCK2 + "\n")
    print(json.dumps({"configs": [{"name": n, "sha256": s, "bytes": b} for n, s, b in rows],
                      "base_sha256": BASE_SHA256,
                      "pin_diff": {"args_index": idx + 1, "old": old, "new": NEW_CACHE},
                      "wenv_diff": {"removed_env_key": USERPTR, "removed_value": "0"}},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
