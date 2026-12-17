from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_warm_temp0_ladder.boundary_candidate.py"
FASTEST_LOG = HERE / "logs/engine_fastest_looped_d995df88_20261216.log"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("ladder_under_test", RUNNER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def speed_cfg(mod, tmp_path_factory):
    adir = tmp_path_factory.mktemp("speed_attempt")
    return mod.build_variant_config(mod.FASTEST_ARM, "on", adir)


def test_warm_flag_follows_the_pin(mod):
    cap = mod.warm_flag_capability()
    assert cap["engine_sha256"] == mod.ENGINE_SHA
    assert cap["supported"] is False
    assert cap["occurrences_in_engine"] == 0


def test_speed_argv_sends_no_flag_the_pinned_parser_rejects(mod, speed_cfg):
    problems, evidence = mod.speed_config_problems(speed_cfg, mod.FASTEST_RUN)
    assert evidence["parser_surface_check"] == "checked"
    assert evidence["unknown_flags"] == []
    assert problems == []


def test_warm_flag_absent_from_speed_argv(mod, speed_cfg):
    assert mod.WARM_FLAG not in speed_cfg["args"]


def test_speed_arm_reads_the_fastest_basis_not_the_reproducibility_arm(mod, speed_cfg):
    env = speed_cfg["env"]
    assert env.get("STRATA_POOL_SCAN_RESIST") == "1"
    assert env.get("STRATA_PREFILL_CPU_SHARE") == "auto"
    assert env.get("STRATA_PREFILL_HELPER") == "1"
    for key in ("STRATA_PREFILL_ATOMICS", "STRATA_IQ_MT_MIN"):
        assert key not in env
        assert key in speed_cfg["env_unset"]


def test_speed_arm_declared_env_gate_accepts_its_own_tuple_and_refuses_leaks(mod):
    good = {"STRATA_POOL_SCAN_RESIST": "1", "STRATA_PREFILL_CPU_SHARE": "auto",
            "STRATA_PREFILL_HELPER": "1"}
    assert mod.fastest_arm_env_gates(good) == []
    for leak in ({"STRATA_PREFILL_ATOMICS": "not_allowed"}, {"STRATA_IQ_MT_MIN": "1"}):
        assert mod.fastest_arm_env_gates({**good, **leak}) != []
    assert mod.fastest_arm_env_gates({**good, "STRATA_POOL_SCAN_RESIST": "0"}) != []
    assert mod.fastest_arm_env_gates({k: v for k, v in good.items()
                                      if k != "STRATA_PREFILL_CPU_SHARE"}) != []


def test_speed_workload_flags_are_the_fixed_regime(mod, speed_cfg):
    args = speed_cfg["args"]

    def val(flag):
        return [args[i + 1] for i, t in enumerate(args[:-1]) if t == flag]

    assert val("--loop-passes") == ["2"]
    assert val("--prompt-cache") == ["0"]
    assert val("--conversation-cache-mib") == ["0"]
    assert val("--pcie-frac") == ["0"]
    assert val("--spec") == ["5"]
    assert val("--suffix-draft") == ["0"]
    assert "--dflash" in args
    assert "--conversation-cache-dir" not in args
    assert "--layer-split" not in args


def test_speed_sampling_block_is_the_thinking_defaults(mod, speed_cfg):
    assert speed_cfg["sampling"] == mod.RECORDED_EXPECTED_CONFIG_SAMPLING_DEFAULTS


def test_invalid_speed_config_fails_offline(mod, speed_cfg):
    broken = json.loads(json.dumps(speed_cfg))
    broken["env"]["STRATA_IQ_MT_MIN"] = "1"
    broken["args"] = [a for a in broken["args"] if a != "--loop-passes"]
    problems, _ = mod.speed_config_problems(broken, mod.FASTEST_RUN)
    assert any("STRATA_IQ_MT_MIN" in p for p in problems)
    assert any("--loop-passes" in p for p in problems)


def test_legs_are_five_and_temperature_one_defaults(mod):
    assert len(mod.LEG_NAMES) == 5
    for name in mod.LEG_NAMES:
        assert mod.leg_purpose_for(name) == mod.LEG_PURPOSE_SPEED
        assert mod.LEG_PURPOSE_REQUIRED_TEMPERATURE[mod.LEG_PURPOSE_SPEED] == 1.0


def test_startup_gates_parse_the_recorded_fastest_boot(mod):
    text = FASTEST_LOG.read_bytes().replace(b"\x00", b"").decode(errors="replace")
    depths = mod.LOOP_DEPTH_RE.findall(text)
    assert depths and depths[-1] == ("2", "1")
    mirrors = mod.HELPER_MIRRORED_RE.findall(text)
    assert mirrors, "the helper mirrored line must parse"
    rows, mirrored, slots = mirrors[-1]
    assert int(rows) > 0 and int(mirrored) > 0 and int(slots) > 0


def test_stage_audits_parse_and_chain_from_a_real_first_leg(mod):
    text = FASTEST_LOG.read_bytes().replace(b"\x00", b"").decode(errors="replace")
    problems, evidence = mod.first_leg_stage_audits(text)
    assert problems == []
    stages = [tuple(a["stage"]) for a in evidence["stage_audits"]]
    assert len(stages) >= 2
    assert stages[0][1] == stages[1][0]
    for audit in evidence["stage_audits"]:
        assert audit["visits"] == 2
        assert audit["passes"] == [0, 1]


def test_stage_audit_gate_fails_closed(mod):
    problems, _ = mod.first_leg_stage_audits("nothing here")
    assert problems
    problems, _ = mod.first_leg_stage_audits(
        "verify: loop plan audit ok: stage [0,30) visits 1 passes {0} steps 44")
    assert problems


def test_stage_audit_miss_is_not_retried(mod):
    assert mod.classify_leg_failure("warmup: loop plan audit: stage [0,30) visits 1") \
        == "deterministic_config_or_gate"
    assert mod.BUCKETS["deterministic_config_or_gate"] == "lost_replay"
