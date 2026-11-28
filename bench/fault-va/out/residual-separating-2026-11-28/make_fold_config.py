#!/usr/bin/env python3
"""make_fold_config.py - derive the W-fold (B2) config from the combined window's W6fold config.

W-fold boots the fold-repair binary (/mnt/srcds/Strata-wt-helper-ipc/build-906/strata, HEAD
78a225ffac) with the combined runbook's B2 design (item 1: MMQ=1 helperoff + STRATA_PF_DM_GROUP=1),
on the TRIAL lane so the window keeps one addressing scheme. Three things change from W6fold:
  exe      -> run/fold-pin-20261128/rpcw-hip/strata   (the fold build, pinned by sha at boot)
  sockets  -> run/trial-spill40.sock / -2             (the lane the trial launcher binds)
  cache    -> run/residual-sep-cache                  (window-owned, cleared per boot)
  log      -> window logs/engine-fold-20261128.log
Everything else (argv, env incl. STRATA_PF_DM_GROUP=1, STRATA_PREFILL_HELPER=0, CPU_SHARE=0,
MMQ=1, TIMING=1) is W6fold's, asserted.
"""
import hashlib, json, pathlib

ROOT = pathlib.Path("/mnt/srcds/Strata")
HERE = pathlib.Path(__file__).resolve().parent
BASE = ROOT / "bench/fault-va/out/combined-2026-11-28/W6fold/W6fold-config.json"
NEW_EXE = str(ROOT / "run/fold-pin-20261128/rpcw-hip/strata")
NEW_SOCK = str(ROOT / "run/trial-spill40.sock")
NEW_SOCK2 = str(ROOT / "run/trial-spill40-2.sock")
NEW_CACHE = str(ROOT / "run/residual-sep-cache")
NEW_LOG = str(HERE / "logs/engine-fold-20261128.log")
CACHE_KEY = "--conversation-cache-dir"
EXPECT_ENV = {"STRATA_PF_DM_GROUP": "1", "STRATA_PREFILL_HELPER": "0",
              "STRATA_PREFILL_CPU_SHARE": "0", "STRATA_PREFILL_MMQ": "1",
              "STRATA_PREFILL_TIMING": "1"}


def main():
    base = json.loads(BASE.read_text())
    base_sha = hashlib.sha256(BASE.read_bytes()).hexdigest()
    cfg = json.loads(json.dumps(base))
    for k, v in EXPECT_ENV.items():
        assert cfg["env"].get(k) == v, f"W6fold drifted: env.{k}={cfg['env'].get(k)!r} != {v!r}"
    idx = cfg["args"].index(CACHE_KEY)
    old_cache = cfg["args"][idx + 1]
    cfg["args"][idx + 1] = NEW_CACHE
    cfg["exe"] = NEW_EXE
    cfg["log"] = NEW_LOG
    cfg["expert_helper_socket"] = NEW_SOCK
    cfg["expert_helper_socket2"] = NEW_SOCK2
    out = HERE / "configs/fold-r1.json"
    blob = (json.dumps(cfg, indent=2) + "\n").encode()
    out.write_bytes(blob)
    print(json.dumps({
        "base": str(BASE), "base_sha256": base_sha,
        "out": str(out), "sha256": hashlib.sha256(blob).hexdigest(),
        "changed": {"exe": cfg["exe"], "cache": [old_cache, NEW_CACHE],
                    "sockets": [NEW_SOCK, NEW_SOCK2], "log": NEW_LOG},
        "env_asserted": EXPECT_ENV}, indent=1))


if __name__ == "__main__":
    main()
