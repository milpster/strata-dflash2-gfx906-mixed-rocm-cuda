#!/usr/bin/env python3
"""Check the stage bracket arm set against the pin and isolation contract.

Rejections (all must fail closed):
  1. a bracket arm that names STRATA_PREFILL_ATOMICS anywhere;
  2. an A leg whose engine is not the Stage 0 sha;
  3. a leg missing any of HIP_PROMPT_F16=1, PREFILL_MMQ=0, PF_GEMM unset,
     WMMA_GEMM unset;
  4. a leg that does not state STRATA_LOOP_ALLOC_CD unset;
  5. a bracket whose A side names a different engine than the shared A.

Also checked: each B leg names exactly its own stage's switches at the enable
values, no foreign stage switch, the chunk field agrees with --prefill, and the
Stage 2 chunk switch equals the chunk field.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = ROOT / "PINS.json"
CUSTOM_LD = "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib"
CUSTOM_DIRS = ["/home/srcds/rocm-gfx906-xnack/lib", "/opt/rocm-6.1.0/lib"]

ATOMICS = "STRATA_PREFILL_ATOMICS"
# The hardware health precondition is a gate/determinism property: the Stage 0
# gate arm must carry it, and no bracket arm may (GPU sysfs/rocm reads are
# forbidden on a timed speed leg).
HEALTH = "health_precondition"
CONSTANTS = {"STRATA_HIP_PROMPT_F16": "1", "STRATA_PREFILL_MMQ": "0"}
UNSET_REQUIRED = ["STRATA_LOOP_ALLOC_CD", "STRATA_PF_GEMM", "STRATA_WMMA_GEMM"]

INTRODUCED = {
    1: {"STRATA_PF_PER_EXPERT_GU", "STRATA_LOOP_SKIP_UNUSED_BUFS",
        "STRATA_LOOP_ALLOC_CD"},
    2: {"STRATA_LOOP_CHUNK_TOK", "STRATA_LOOP_F16_CHUNK_TOK"},
    3: {"STRATA_POOL_SCAN_RESIST"},
}
ENABLE = {
    1: {"STRATA_PF_PER_EXPERT_GU": "1", "STRATA_LOOP_SKIP_UNUSED_BUFS": "1"},
    2: {"STRATA_LOOP_CHUNK_TOK": "{chunk}", "STRATA_LOOP_F16_CHUNK_TOK": "1024"},
    3: {"STRATA_POOL_SCAN_RESIST": "1"},
}
ALL_STAGE = set().union(*INTRODUCED.values())

# Operator parity ruling: exact for Stage 1 and 3; report and keep the speed for Stage 2.
STAGE_PARITY = {
    1: {"mode": "exact", "abort_on_mismatch": True, "record": "equal-or-abort",
        "speed_claim": "exact"},
    2: {"mode": "report-divergence", "abort_on_mismatch": False,
        "record": "equal-or-first-differing-token-index",
        "speed_claim": "speed-with-divergence"},
    3: {"mode": "exact", "abort_on_mismatch": True, "record": "equal-or-abort",
        "speed_claim": "exact"},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def arg_value(cfg, flag):
    args = [str(a) for a in cfg.get("args") or []]
    if flag not in args:
        return None
    i = args.index(flag)
    return args[i + 1] if i + 1 < len(args) else None


def enable_for(stage, chunk):
    return {k: v.format(chunk=chunk) for k, v in ENABLE[stage].items()}


def check(pins, gate, a, brackets, probe, chunk):
    problems = []

    def add(cond, msg):
        if not cond:
            problems.append(msg)

    for stage in (0, 1, 2, 3):
        key = "stage%d_engine" % stage
        entry = pins.get(key)
        add(isinstance(entry, dict), "PINS has no %s stanza" % key)
        if not isinstance(entry, dict):
            continue
        path = Path(entry.get("path", ""))
        add(path.is_file(), "PINS %s path is missing: %s" % (key, path))
        if path.is_file():
            add(sha256_file(path) == entry.get("sha256"),
                "PINS %s sha256 does not match %s" % (key, path))
            add(path.stat().st_size == entry.get("size"),
                "PINS %s size does not match %s" % (key, path))

    # ---- shared A ---------------------------------------------------------
    stage0 = pins.get("stage0_engine") or {}
    a_engine = a.get("engine") or {}
    add(a_engine.get("sha256") == stage0.get("sha256"),
        "A engine %s != Stage 0 sha %s" % (a_engine.get("sha256"),
                                           stage0.get("sha256")))
    add(a.get("exe") == a_engine.get("path"),
        "A exe %r != its engine path %r" % (a.get("exe"), a_engine.get("path")))
    add(a.get("bracket", {}).get("role") == "A", "A leg role is not A")
    add(list(a.get("lib_dirs") or []) == CUSTOM_DIRS,
        "A lib_dirs %r != custom rocBLAS pair" % (a.get("lib_dirs"),))
    add((a.get("env") or {}).get("LD_LIBRARY_PATH") in (None, CUSTOM_LD),
        "A env LD_LIBRARY_PATH %r" % ((a.get("env") or {}).get("LD_LIBRARY_PATH"),))
    add(isinstance(a.get("chunk_tokens"), int),
        "A has no integer chunk_tokens field")
    add(arg_value(a, "--prefill") == str(a.get("chunk_tokens")),
        "A --prefill %r != chunk_tokens %r" % (arg_value(a, "--prefill"),
                                                a.get("chunk_tokens")))

    targets = [("stage_bracket_a", a)] + [
        ("stage%d_bracket" % k, v) for k, v in brackets.items()]
    for name, cfg in targets:
        raw = json.dumps(cfg)
        add(ATOMICS not in raw, "%s names %s" % (name, ATOMICS))
        add(HEALTH not in raw,
            "%s names %s (health reads are gate/determinism only)"
            % (name, HEALTH))
        env = cfg.get("env") or {}
        unset = list(cfg.get("env_unset") or [])
        add("STRATA_HIP_PROMPT_F16" in env and env.get("STRATA_HIP_PROMPT_F16") == "1",
            "%s missing/incorrect HIP_PROMPT_F16" % name)
        add("STRATA_PREFILL_MMQ" in env and env.get("STRATA_PREFILL_MMQ") == "0",
            "%s missing/incorrect PREFILL_MMQ" % name)
        for key in ("STRATA_PF_GEMM", "STRATA_WMMA_GEMM"):
            add(key not in env, "%s sets %s (must be unset)" % (name, key))
            add(key in unset, "%s does not state %s unset" % (name, key))
        add("STRATA_LOOP_ALLOC_CD" in unset,
            "%s does not state STRATA_LOOP_ALLOC_CD unset" % name)
        add("STRATA_LOOP_ALLOC_CD" not in env,
            "%s sets STRATA_LOOP_ALLOC_CD (must be unset)" % name)

    add(gate.get(HEALTH) is True,
        "Stage 0 gate arm does not require %s" % HEALTH)

    # ---- each bracket B leg ----------------------------------------------
    stage0_sha = stage0.get("sha256")
    for key, cfg in brackets.items():
        name = "stage%d_bracket" % key
        stage = (cfg.get("bracket") or {}).get("stage")
        add(stage in (1, 2, 3), "%s has no bracket.stage" % name)
        if stage not in (1, 2, 3):
            continue
        pin = pins.get("stage%d_engine" % stage) or {}
        engine = cfg.get("engine") or {}
        add(engine.get("sha256") == pin.get("sha256"),
            "%s engine pin %s != PINS stage%d_engine %s" % (
                name, engine.get("sha256"), stage, pin.get("sha256")))
        add(cfg.get("exe") == engine.get("path"),
            "%s exe %r != its engine path %r" % (name, cfg.get("exe"),
                                                 engine.get("path")))
        add((cfg.get("bracket") or {}).get("a_leg") == "stage_bracket_a.json",
            "%s A side does not reference the shared stage_bracket_a.json" % name)
        add((cfg.get("bracket") or {}).get("a_leg_engine_sha256") == stage0_sha,
            "%s A side declares %r, not the shared Stage 0 sha %r" % (
                name, (cfg.get("bracket") or {}).get("a_leg_engine_sha256"),
                stage0_sha))

        env = cfg.get("env") or {}
        present = {k for k in env if k in ALL_STAGE}
        foreign = sorted(present - INTRODUCED[stage])
        add(not foreign, "%s names foreign stage switches %s" % (name, foreign))
        want = enable_for(stage, chunk)
        missing = sorted(set(want) - present)
        add(not missing, "%s membership missing %s" % (name, missing))
        for key, value in want.items():
            add(env.get(key) == value,
                "%s %s=%r != enable value %r" % (name, key, env.get(key), value))
        add(cfg.get("chunk_tokens") == chunk,
            "%s chunk_tokens %r != bracket set chunk %r" % (
                name, cfg.get("chunk_tokens"), chunk))
        add(arg_value(cfg, "--prefill") == str(chunk),
            "%s --prefill %r != chunk_tokens %r" % (
                name, arg_value(cfg, "--prefill"), chunk))
        if stage == 2:
            add(env.get("STRATA_LOOP_CHUNK_TOK") == str(chunk),
                "%s chunk switch %r != chunk_tokens %r" % (
                    name, env.get("STRATA_LOOP_CHUNK_TOK"), chunk))
        add(list(cfg.get("lib_dirs") or []) == CUSTOM_DIRS,
            "%s lib_dirs %r != custom rocBLAS pair" % (name, cfg.get("lib_dirs")))

        par = cfg.get("parity") or {}
        want_par = STAGE_PARITY[stage]
        if stage in (1, 3):
            add(par.get("mode") == "exact" and par.get("abort_on_mismatch") is True,
                "%s does not demand exact parity that aborts" % name)
            add(par.get("record") == want_par["record"],
                "%s parity record %r != %r" % (name, par.get("record"),
                                               want_par["record"]))
        else:
            add(par.get("mode") == "report-divergence",
                "%s does not use report-divergence parity" % name)
            add(par.get("abort_on_mismatch") is False,
                "%s must not abort on Stage 2 divergence" % name)
            add("first-differing" in str(par.get("record", "")),
                "%s does not record the first differing token index" % name)
            add(par.get("speed_claim") == "speed-with-divergence",
                "%s does not mark the speed number as speed-with-divergence" % name)

    # ---- probe: the only file allowed to name the atomics lever ----------
    if probe is not None:
        meta = probe.get("probe") or {}
        legs = meta.get("legs") or []
        add(meta.get("pending_operator_signoff") is True,
            "probe is not marked pending operator sign-off")
        add(meta.get("repeat_legs") == 2, "probe repeat_legs is not 2")
        add(len(legs) == 2, "probe must have exactly two legs (has %d)" % len(legs))
        setting = [l for l in legs if ATOMICS in (l.get("env") or {})]
        omitting = [l for l in legs if ATOMICS not in (l.get("env") or {})]
        add(len(setting) == 1,
            "probe must name %s on exactly one leg (setting=%d)"
            % (ATOMICS, len(setting)))
        add(len(omitting) == 1,
            "probe must omit %s on exactly one leg (omitting=%d)"
            % (ATOMICS, len(omitting)))
        if len(setting) == 1:
            add(setting[0]["env"].get(ATOMICS) == "not_allowed",
                "probe setting leg %s=%r != not_allowed"
                % (ATOMICS, setting[0]["env"].get(ATOMICS)))
        if len(omitting) == 1:
            leg = omitting[0]
            explicit = (leg.get("unset") is True
                        or ATOMICS in (leg.get("env_unset") or [])
                        or (str(leg.get("id", "")).endswith("_unset")
                            and not (leg.get("env") or {})
                            and "no atomics key" in str(leg.get("apply", ""))))
            add(explicit,
                "probe omitting leg does not state %s unset explicitly" % ATOMICS)

        # The carrying leg must be the gate arm plus exactly that one variable.
        gate_env = dict(gate.get("env") or {})
        gate_env.pop(ATOMICS, None)
        add(probe.get("args") == gate.get("args"),
            "probe args differ from the Stage 0 gate arm")
        add((probe.get("env") or {}) == gate_env,
            "probe env differs from the Stage 0 gate arm beyond %s" % ATOMICS)
        if len(setting) == 1:
            merged = dict(probe.get("env") or {})
            merged.update(setting[0].get("env") or {})
            add(merged == (gate.get("env") or {}),
                "probe carrying leg differs from the Stage 0 gate env beyond %s"
                % ATOMICS)

        # Exactly one engine binary, and both legs use it.
        eng = probe.get("engine") or {}
        add(probe.get("exe") == eng.get("path"), "probe exe != its engine path")
        add(eng.get("sha256") ==
            (pins.get("loop_two_pass_engine") or {}).get("sha256"),
            "probe engine is not the loop-two-pass 188c2852 pin")
        for leg in legs:
            leg_engine = leg.get("engine")
            leg_exe = leg.get("exe")
            same = ((leg_engine is None or
                     (leg_engine.get("sha256") == eng.get("sha256")
                      and leg_engine.get("path") == eng.get("path")))
                    and (leg_exe is None or leg_exe == eng.get("path")))
            add(same, "probe leg %r names a different engine binary"
                % (leg.get("id"),))
    return problems


def load_set(chunk):
    suffix = "" if chunk == 16384 else "_%d" % chunk
    a = read_json(ROOT / "arms" / ("stage_bracket_a%s.json" % suffix))
    brackets = {n: read_json(ROOT / "arms" / ("stage%d_bracket%s.json" % (n, suffix)))
                for n in (1, 2, 3)}
    probe_path = ROOT / "arms" / ("atomics_unset_repeat_probe%s.json" % suffix)
    probe = read_json(probe_path) if probe_path.is_file() else None
    gate = read_json(ROOT / "arms" / "stage0_repro_gate.json")
    return read_json(PINS), gate, a, brackets, probe


def selftest(pins, gate, a, brackets, probe, chunk):
    cases = []

    def case(name, marker, mutate):
        cases.append((name, marker, mutate))

    def b1(c):
        c["brackets"][1]["env"][ATOMICS] = "not_allowed"

    def b2(c):
        c["brackets"][1]["derived_note"] = "mentions " + ATOMICS

    def b3(c):
        c["a"]["engine"]["sha256"] = pins["stage1_engine"]["sha256"]

    def b4(c):
        c["a"]["exe"] = pins["stage1_engine"]["path"]

    def b5(c):
        c["brackets"][2]["bracket"]["a_leg_engine_sha256"] = pins["stage1_engine"]["sha256"]

    def b6(c):
        c["brackets"][1]["env"].pop("STRATA_HIP_PROMPT_F16")

    def b7(c):
        c["brackets"][1]["env"].pop("STRATA_PREFILL_MMQ")

    def b8(c):
        c["brackets"][2]["env"]["STRATA_PF_GEMM"] = "1"

    def b9(c):
        c["brackets"][3]["env"]["STRATA_WMMA_GEMM"] = "1"

    def b10(c):
        c["a"]["env_unset"].remove("STRATA_LOOP_ALLOC_CD")

    def b11(c):
        c["brackets"][1]["env"]["STRATA_LOOP_ALLOC_CD"] = "1"

    def b12(c):
        c["brackets"][1]["env"]["STRATA_LOOP_CHUNK_TOK"] = "16384"

    def b13(c):
        c["brackets"][2]["env"].pop("STRATA_LOOP_F16_CHUNK_TOK")

    def b14(c):
        c["brackets"][2]["env"]["STRATA_LOOP_CHUNK_TOK"] = "256"

    def b15(c):
        c["brackets"][3]["chunk_tokens"] = 8192

    def b16(c):
        c["brackets"][1]["env"]["STRATA_POOL_SCAN_RESIST"] = "1"

    def b17(c):
        c["brackets"][3]["engine"]["sha256"] = pins["stage2_engine"]["sha256"]

    case("atomics-in-env", ATOMICS, b1)
    case("atomics-in-note", ATOMICS, b2)
    case("A-engine-not-stage0", "A engine", b3)
    case("A-exe-not-stage0", "A exe", b4)
    case("A-side-sha-mismatch", "A side", b5)
    case("missing-HIP_PROMPT_F16", "HIP_PROMPT_F16", b6)
    case("missing-PREFILL_MMQ", "PREFILL_MMQ", b7)
    case("PF_GEMM-set", "PF_GEMM", b8)
    case("WMMA_GEMM-set", "WMMA_GEMM", b9)
    case("ALLOC_CD-not-stated", "ALLOC_CD", b10)
    case("ALLOC_CD-set", "ALLOC_CD", b11)
    case("foreign-chunk-in-stage1", "foreign", b12)
    case("stage2-missing-f16", "membership", b13)
    case("stage2-kill-value", "enable value", b14)
    case("chunk-field-mismatch", "chunk_tokens", b15)
    case("second-stage-enabled", "foreign", b16)
    case("bracket-engine-pin", "engine pin", b17)

    def b18(c):
        c["brackets"][1]["parity"]["mode"] = "report-divergence"

    def b19(c):
        c["brackets"][3]["parity"]["abort_on_mismatch"] = False

    def b20(c):
        c["brackets"][2]["parity"]["record"] = "equal"

    def b21(c):
        c["brackets"][2]["parity"]["speed_claim"] = "exact"

    case("stage1-parity-not-exact", "exact parity", b18)
    case("stage3-parity-no-abort", "exact parity", b19)
    case("stage2-parity-no-index", "first differing", b20)
    case("stage2-parity-speed-unmarked", "speed-with-divergence", b21)

    def p1(c):      # the lever on both legs
        c["probe"]["probe"]["legs"][1]["env"][ATOMICS] = "not_allowed"

    def p2(c):      # the lever on neither leg
        c["probe"]["probe"]["legs"][0]["env"].pop(ATOMICS, None)

    def p3(c):      # the omitting leg no longer states the unset
        leg = c["probe"]["probe"]["legs"][1]
        leg.pop("apply", None)
        leg["id"] = "leg_two"

    def p4(c):      # one other env key differs from the gate arm
        c["probe"]["env"]["STRATA_PROBE_EXTRA"] = "1"

    def p5(c):      # one args entry differs from the gate arm
        c["probe"]["args"][0] = "--not-the-gate-arg"

    def p6(c):      # a second engine binary on one leg
        c["probe"]["probe"]["legs"][1]["engine"] = {
            "sha256": pins["stage0_engine"]["sha256"],
            "path": pins["stage0_engine"]["path"]}

    def p7(c):      # the carrying leg adds another env key
        c["probe"]["probe"]["legs"][0]["env"]["STRATA_PROBE_EXTRA"] = "1"

    case("probe-atomics-both-legs", "exactly one", p1)
    case("probe-atomics-neither-leg", "exactly one", p2)
    case("probe-unset-not-explicit", "explicitly", p3)
    case("probe-other-env-key", "beyond", p4)
    case("probe-args-differ", "args differ", p5)
    case("probe-two-engines", "different engine", p6)
    case("probe-carrying-leg-extra-env", "beyond", p7)

    def b22(c):
        c["brackets"][1][HEALTH] = True

    def b23(c):
        c["a"][HEALTH] = True

    def b24(c):
        c["gate"].pop(HEALTH, None)

    case("health-in-bracket", HEALTH, b22)
    case("health-in-bracket-a", HEALTH, b23)
    case("gate-missing-health", HEALTH, b24)

    failed = 0
    for name, marker, mutate in cases:
        state = {"a": copy.deepcopy(a),
                 "brackets": copy.deepcopy(brackets),
                 "probe": copy.deepcopy(probe),
                 "gate": copy.deepcopy(gate)}
        mutate(state)
        out = check(pins, state["gate"], state["a"], state["brackets"],
                    state["probe"], chunk)
        hit = any(marker in p for p in out)
        print("%s reject:%s (%s)" % ("PASS" if hit else "FAIL", name, marker))
        if not hit:
            failed += 1
            for p in out:
                print("    got: " + p)
    print("selftest: %d/%d rejected" % (len(cases) - failed, len(cases)))
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-tokens", type=int, default=16384)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    pins, gate, a, brackets, probe = load_set(args.chunk_tokens)
    if args.selftest:
        return selftest(pins, gate, a, brackets, probe, args.chunk_tokens)
    problems = check(pins, gate, a, brackets, probe, args.chunk_tokens)
    if problems:
        for p in problems:
            print("FAIL " + p)
        return 2
    for n in (1, 2, 3):
        cfg = brackets[n]
        print("PASS stage%d_bracket: A=%s B=%s switches=%s chunk=%d" % (
            n, (cfg["bracket"]["a_leg_engine_sha256"] or "")[:8],
            (cfg["engine"]["sha256"] or "")[:8], ",".join(cfg["bracket"]["switches"]),
            cfg["chunk_tokens"]))
    print("PASS stage_bracket_a: engine=%s chunk=%d" % (
        a["engine"]["sha256"][:8], a["chunk_tokens"]))
    print("PASS bracket set is one-stage-per-arm and atomics-free")
    return 0


if __name__ == "__main__":
    sys.exit(main())
