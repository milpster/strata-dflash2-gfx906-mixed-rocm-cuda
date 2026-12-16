import json, sys
from pathlib import Path

ARM = Path(sys.argv[1]).resolve()
REF = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/step2_sequence_20261215_2/helper_mt_min_cpu0_retry")

cfg = json.loads((REF / "window-config.json").read_text())
old_records = str(REF / "records")
new_records = str(ARM / "records")

cfg["log"] = str(ARM / "logs" / "engine.log")
cfg.pop("pack", None)

env = cfg["env"]
for key in ("STRATA_DUMP_FIRST_LOGITS", "STRATA_DF_TARGET_LOGITS", "STRATA_SPEC_TRACE"):
    value = env[key]
    assert value.startswith(old_records), (key, value)
    env[key] = new_records + value[len(old_records):]

assert env["STRATA_DF_TARGET_PROBE"] == "154734"
assert env["STRATA_PREFILL_CLAIM_TRACE"] == "1"
assert "STRATA_PREFILL_HELPER" in env and env["STRATA_PREFILL_HELPER"] == "1"
assert cfg["layer_split"] == 30
assert cfg["port"] == 8009
assert cfg["model_name"] == "swift-1.5-ud-iq3xxs-managed"
assert "--prefill" in cfg["args"] and cfg["args"][cfg["args"].index("--prefill") + 1] == "16384"
assert "--warm-repeat-determinism" in cfg["args"]
assert "--prompt-cache" in cfg["args"] and cfg["args"][cfg["args"].index("--prompt-cache") + 1] == "0"
assert cfg["args"][cfg["args"].index("--pack") + 1] == "/mnt/srcds/ai/iq3xxs-ud"

(ARM / "window-config.json").write_text(json.dumps(cfg, indent=1))
print("wrote", ARM / "window-config.json", "args", len(cfg["args"]), "env", len(env))
