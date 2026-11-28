#!/usr/bin/env python3
"""make_b5_config.py - derive the W-b5 config from the SERVING champion config.

The batch-5 instrument leg must read the decode loop's host-wall decomposition on the tuple the
operator actually serves, so the base is prod-config-champion-20261128.json (sha asserted), with
only the lane addressing and the binary changed:
  exe -> run/b5-pin-20261128/rpcw-hip/strata ; log -> window logs/engine-b5-20261128.log
  expert_helper_socket(s) -> the trial lane's ; --conversation-cache-dir -> run/residual-sep-cache
  env: + STRATA_DECODE_WALL=1   (the instrument under test; nothing else added or removed)
Served knobs (TRIM/REFILL_STAGE_ALL/SESSION_RESTORE_PINNED=1, GEN_ANCHOR=0, MMQ=0, HELPER=1) are
asserted present so the arm cannot silently drift off the served tuple.
"""
import hashlib, json, pathlib

ROOT = pathlib.Path("/mnt/srcds/Strata")
HERE = pathlib.Path(__file__).resolve().parent
BASE = ROOT / "prod-config-champion-20261128.json"
BASE_SHA = "6f9f20c9aba7a2bedb0b550f785523ab7a25d0a47318a272b7ebaa1141a86e8f"
CACHE_KEY = "--conversation-cache-dir"
ASSERT_ENV = {"STRATA_STAGE_TRIM": "1", "STRATA_REFILL_STAGE_ALL": "1",
              "STRATA_SESSION_RESTORE_PINNED": "1", "STRATA_GEN_ANCHOR": "0",
              "STRATA_PREFILL_MMQ": "0", "STRATA_PREFILL_HELPER": "1"}


def main():
    raw = BASE.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    assert got == BASE_SHA, f"champion config drifted: {got} != {BASE_SHA}"
    cfg = json.loads(raw)
    for k, v in ASSERT_ENV.items():
        assert cfg["env"].get(k) == v, f"served tuple drifted: env.{k}={cfg['env'].get(k)!r} != {v!r}"
    idx = cfg["args"].index(CACHE_KEY)
    old_cache = cfg["args"][idx + 1]
    cfg["args"][idx + 1] = str(ROOT / "run/residual-sep-cache")
    cfg["exe"] = str(ROOT / "run/b5-pin-20261128/rpcw-hip/strata")
    cfg["log"] = str(HERE / "logs/engine-b5-20261128.log")
    cfg["expert_helper_socket"] = str(ROOT / "run/trial-spill40.sock")
    cfg["expert_helper_socket2"] = str(ROOT / "run/trial-spill40-2.sock")
    assert cfg["env"].get("STRATA_DECODE_WALL") is None
    cfg["env"]["STRATA_DECODE_WALL"] = "1"
    out = HERE / "configs/b5-r1.json"
    blob = (json.dumps(cfg, indent=2) + "\n").encode()
    out.write_bytes(blob)
    print(json.dumps({"base_sha256": got, "out": str(out),
                      "sha256": hashlib.sha256(blob).hexdigest(),
                      "exe": cfg["exe"], "log": cfg["log"],
                      "cache": [old_cache, cfg["args"][idx + 1]],
                      "env_added": {"STRATA_DECODE_WALL": "1"},
                      "env_asserted": ASSERT_ENV}, indent=1))


if __name__ == "__main__":
    main()
