import json, pathlib
base = pathlib.Path("/mnt/srcds/Strata")
src = json.load(open(base / "prod-config-20261209-convfix-k1.json"))
# env block is append-ordered, not fully sorted; new keys are appended (same style as
# the STRATA_COLD_FILL..STRATA_DECODE_TIMING tail) so existing keys keep their positions.
for arm in ("A", "B"):
    d = json.loads(json.dumps(src))
    d["exe"] = "/mnt/srcds/Strata/run/candidate-pin-pp-elide/rpcw-hip/strata"
    d["log"] = f"/mnt/srcds/Strata/run/pp-elide-window/arm-{arm}-engine.log"
    d["env"]["STRATA_DF_ELIDE"] = "0" if arm == "A" else "1"
    d["env"]["STRATA_DF_PARITY"] = f"/mnt/srcds/Strata/run/pp-elide-window/parity-{arm}"
    d["env"]["STRATA_DF_PARITY_CYCLE"] = "0"
    i = d["args"].index("--conversation-cache-dir")
    assert d["args"][i + 1] == "/mnt/srcds/Strata/run/prod-staged-fix-cache", d["args"][i + 1]
    d["args"][i + 1] = f"/mnt/srcds/Strata/run/pp-elide-window/cache-{arm}"
    (base / f"run/pp-elide-window/config-{arm}.json").write_text(json.dumps(d, indent=1, ensure_ascii=True))
print("written run/pp-elide-window/config-A.json config-B.json")
