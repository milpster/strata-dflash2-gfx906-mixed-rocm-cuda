import json, sys
from pathlib import Path

ARM = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/reference_arm_config_on_fresh_boot_20261216")
REF = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/step2_sequence_20261215_2/helper_mt_min_cpu0_retry")

cfg = json.loads((REF / "window-config.json").read_text())
old_records = str(REF / "records")
new_records = str(ARM / "records")

cfg["log"] = str(ARM / "logs" / "engine.log")
had_pack = cfg.pop("pack", None)

env = cfg["env"]
changed = []
for key in ("STRATA_DUMP_FIRST_LOGITS", "STRATA_DF_TARGET_LOGITS", "STRATA_SPEC_TRACE"):
    value = env[key]
    assert value.startswith(old_records), (key, value)
    env[key] = new_records + value[len(old_records):]
    changed.append(key)

assert env["STRATA_DF_TARGET_PROBE"] == "154734"
assert env["STRATA_PREFILL_CLAIM_TRACE"] == "1"
assert env["STRATA_PREFILL_HELPER"] == "1"
assert env["STRATA_PREFILL_CPU_SHARE"] == "0"
assert env["STRATA_IQ_MT_MIN"] == "1"
assert cfg["layer_split"] == 30
assert cfg["port"] == 8009
assert cfg["exe"] == "/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/candidate-pin-warm-repeat-0e8782e2/rpcw-hip/strata"
assert cfg["engine"]["sha256"] == "638131f96072725aee12a5442fd214d22cce4b90211f4e5703e3e48d8522016d"
assert len(cfg["args"]) == 66
assert cfg["args"][cfg["args"].index("--warm-repeat-determinism")] == "--warm-repeat-determinism"
assert cfg["args"][cfg["args"].index("--loop-passes") + 1] == "2"
assert cfg["args"][cfg["args"].index("--prompt-cache") + 1] == "0"
assert cfg["args"][cfg["args"].index("--prefill") + 1] == "16384"
assert cfg["args"][cfg["args"].index("--pack") + 1] == "/mnt/srcds/ai/iq3xxs-ud"
assert "--dflash" in cfg["args"]
ref_args = json.loads((REF / "window-config.json").read_text())["args"]
assert cfg["args"] == ref_args, "argv differs from the reference arm"
assert "STRATA_EXPERT_HELPER_Q8K" not in env

(ARM / "window-config.json").write_text(json.dumps(cfg, indent=1))
print(json.dumps({
    "arm_config": str(ARM / "window-config.json"),
    "args_identical_to_reference": True,
    "args_count": len(cfg["args"]),
    "env_keys": len(env),
    "env_paths_repointed": changed,
    "log_repointed": cfg["log"],
    "inert_top_level_pack_removed": had_pack,
    "env_unset": cfg["env_unset"],
    "cwd": cfg["cwd"],
}, indent=1))
