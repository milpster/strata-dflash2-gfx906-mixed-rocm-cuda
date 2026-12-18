"""Import-only selector evidence on the pinned five-leg mechanics."""

import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
WINDOW = HERE.parent
BASELINE = WINDOW / "fixed_five_leg_window_e4863709/fixed_baseline_operation.py"
BASELINE_SHA = "851654fc79531d060ec30fed544210e3b7ec7b4cedf38a89bcb8e2c890c27a1e"
DRAFT_EVIDENCE = WINDOW / "part3c_selector_evidence_draft_20261217/selector_evidence.py"
DRAFT_EVIDENCE_SHA = "b3cdaca630f025159e266e08c9011903dd9e1e7b2f097495d2605801a88f6e46"
ARCHIVED_CONFIG = "configs/fastest_looped_speed.json"
ARCHIVED_CONFIG_SHA = "3e7ad85e160885ac3ceef2380247a6ad3c7d6361d30074e27c0e6d2177b4c8d6"
LOOP_SOURCE_SHA = "5f44cb9c7b6449c929483e35eab368a56b5d98c855594224f6c50f6c9d81f159"
ARM = "fastest_looped_speed"
LEGS = ("warmup", "warm_repeat_1", "warm_repeat_2", "warm_repeat_3", "warm_repeat_4")
SELECTOR = "STRATA_SELECT_SIMT"
SELECTOR_ABSENT = ("STRATA_SELECT_OLD", "STRATA_SELECT_WMMA", "STRATA_SELECT_ALT_MIN_TOKENS")
ATOMICS = "STRATA_PREFILL_ATOMICS"
COMMON_ABSENT = ("STRATA_LOOP_ALLOC_CD", "STRATA_PF_GEMM", "STRATA_WMMA_GEMM", "STRATA_IQ_MT_MIN")
LIFECYCLE = ("standalone_stop", "independent_quiet", "checked_restore")
RUNTIME = ("stop_stack", "boot", "wait_health", "post_chat_body", "engine_pid",
           "proc_sha_and_ticks", "read_environ", "proc_mem", "host_mem", "vram_snapshot",
           "newest_server_log", "start_leg_sampler", "stop_leg_sampler", "reset_rss_peak", "sleep")


class Refusal(RuntimeError):
    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


def require(condition, code, detail=""):
    if not condition:
        raise Refusal(code, detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pinned_bytes(path, sha):
    try:
        require(path.resolve(strict=True) == path, "pin_mismatch", str(path))
        data = path.read_bytes()
    except OSError as error:
        raise Refusal("pin_unreadable", str(path)) from error
    require(digest(data) == sha, "pin_mismatch", str(path))
    return data


def load_pinned(path, sha, name, *, patch_source=None):
    data = pinned_bytes(path, sha)
    if patch_source is not None:
        data = patch_source(data.decode())
    module = ModuleType(name)
    module.__file__ = str(path)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        exec(compile(data, str(path), "exec"), vars(module))
    finally:
        sys.dont_write_bytecode = previous
    return module


def runner_hooks(source):
    """Add two evidence calls and remove the only direct /proc write in run_legs."""
    lo = source.find("def run_legs(")
    hi = source.find("\ndef leg_evidence(", max(lo, 0))
    require(0 <= lo < hi, "runner_hook_mismatch", "run_legs")
    legs = source[lo:hi]
    edits = (
        ("            sampler_state = start_leg_sampler(pid, before_proc)\n",
         "            selector_before(adir, name, before_proc, body_sha, log_before)\n"
         "            sampler_state = start_leg_sampler(pid, before_proc)\n"),
        ("            try:\n                with open(f\"/proc/{pid}/clear_refs\", \"w\") as f:\n"
         "                    f.write(\"5\")\n            except OSError:\n                pass\n",
         "            try:\n                reset_rss_peak(pid)\n            except OSError:\n                pass\n"),
        ("            if name != LEG_NAMES[-1]:\n",
         "            selector_after(adir, rec)\n            if name != LEG_NAMES[-1]:\n"),
    )
    for old, new in edits:
        require(legs.count(old) == 1, "runner_hook_mismatch", old.strip())
        legs = legs.replace(old, new, 1)
    return source[:lo] + legs + source[hi:]


def parse_environ(raw):
    require(isinstance(raw, bytes) and len(raw) > 1 and raw.endswith(b"\0"),
            "child_environment_format")
    env = {}
    for entry in raw[:-1].split(b"\0"):
        key, sep, value = entry.partition(b"=")
        require(key and sep and key not in env, "child_environment_entry", repr(key))
        env[key] = value
    return env


def atomics_environment(env, profile):
    key = ATOMICS.encode()
    if profile == "absent":
        require(key not in env, "atomics_expected_absent", ATOMICS)
        return {"profile": profile, "present": {}, "absent": [ATOMICS]}
    require(profile == "not_allowed", "invalid_atomics_profile", repr(profile))
    require(env.get(key) == b"not_allowed", "atomics_expected_literal_not_allowed", ATOMICS)
    return {"profile": profile, "present": {ATOMICS: "not_allowed"}, "absent": []}


def atomics_log_gates(raw, profile, *, final=False):
    require(profile in ("absent", "not_allowed"), "invalid_atomics_profile", repr(profile))
    lines = raw.replace(b"\0", b"").splitlines()
    gates = {
        "atomics_failure_status_absent": not any(
            b"prefill gemm: cublasSetAtomicsMode: cuBLAS status " in line for line in lines),
        "atomics_pin_failed_absent": not any(b"pin FAILED" in line for line in lines),
    }
    for site, tag in (("prefill", b"strata prefill gemm"), ("loop", b"strata loop_adapter")):
        took = [line for line in lines if tag in line and b"(the pin took)" in line]
        gates[f"unexpected_{site}_pin_off_absent"] = not any(
            tag + b": STRATA_PREFILL_ATOMICS='" in line and b"the pin is OFF" in line
            for line in lines)
        if profile == "absent":
            gates[f"unexpected_{site}_pin_took_absent"] = not took
        elif final:
            gates[f"{site}_pin_took_present"] = any(tag + b": STRATA_PREFILL_ATOMICS=not_allowed:" in line
                                                     for line in took)
    return gates


def configure(generated, archived, mode, log):
    require(generated == {**archived, "log": str(log)}, "generated_config_drift")
    return {**generated, "env": {**generated["env"], SELECTOR: mode},
            "env_unset": [*generated["env_unset"], *SELECTOR_ABSENT]}


def save(path, record):
    path.write_text(json.dumps(record, indent=1) + "\n")


class Evidence:
    def __init__(self, runner, draft, archived, mode, callbacks):
        self.runner = runner
        self.draft = draft
        self.archived = archived
        self.mode = mode
        self.callbacks = callbacks
        self.boot = None
        self.config = None
        self.captures = {}
        self.graded = {}
        self.bound_end = None
        # Keep the hash-pinned route and raw-span grader; replace only its old
        # combined atomics/selector capture validation on this private module.
        draft.validate_capture = self.validate_selector_capture

    def validate_selector_capture(self, record, child, mode):
        require(record["identity"] == self.draft.identity(child), "selector_capture_identity")
        require(record["present"] == {**self.draft.COMMON, SELECTOR: mode}
                and record["absent"] == list(SELECTOR_ABSENT + COMMON_ABSENT),
                "selector_capture_mismatch")

    def variant_config(self, original, variant, drafting, adir):
        cfg = original(variant, drafting, adir)
        if variant != ARM:
            return cfg
        self.config = configure(cfg, self.archived, self.mode, adir / "logs/engine.log")
        (adir / "window-config.json").write_text(json.dumps(self.config, indent=1))
        return self.config

    def capture(self, before):
        try:
            child = self.draft.identity(self.boot["engine"])
            pid = child["pid"]
            first = self.draft.identity(self.callbacks["proc_sha_and_ticks"](pid))
            raw = self.callbacks["read_environ"](pid)
            last = self.draft.identity(self.callbacks["proc_sha_and_ticks"](pid))
            require(child == first == last == self.draft.identity(before), "child_capture_identity")
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise Refusal("child_capture_unavailable", str(error)) from error
        env = parse_environ(raw)
        expected = {**self.draft.COMMON, SELECTOR: self.mode}
        for k, v in expected.items():
            require(env.get(k.encode()) == v.encode(), "selector_env_value", k)
        for k in SELECTOR_ABSENT + COMMON_ABSENT:
            require(k.encode() not in env, "selector_env_expected_absent", k)
        return {"identity": child, "present": expected, "absent": list(SELECTOR_ABSENT + COMMON_ABSENT)}, atomics_environment(env, "absent")

    def check_atomics_log(self, raw):
        gates = atomics_log_gates(raw, "absent")
        failed = [k for k, ok in gates.items() if not ok]
        require(not failed, "atomics_log_contradiction", ", ".join(failed))
        return gates

    def accept_boot(self, adir, identity, accepted_pin_gates):
        require(isinstance(identity, dict), "boot_evidence_invalid", "boot identity is not a record")
        try:
            self.draft.identity(identity.get("engine"))
        except ValueError as error:
            raise Refusal("boot_evidence_invalid", str(error)) from error
        require(identity.get("problems") == [], "boot_evidence_invalid", "accepted boot problems not empty or missing")
        require(identity.get("helper_disk_sha256") == self.draft.HELPER_SHA,
                "boot_evidence_invalid", "pinned helper hash missing or mismatched")
        require(identity.get("child_env_capture_ok") is True,
                "boot_atomics_capture_missing", "child_env_capture_ok is not True")
        env = identity.get("env")
        require(isinstance(env, dict) and ATOMICS in env,
                "boot_atomics_key_missing", ATOMICS)
        require(env[ATOMICS] is None, "boot_atomics_expected_absent", ATOMICS)

        scan = identity.get("pin_scan")
        path = adir / "logs/engine.log"
        try:
            observed = self.runner.pin_scan(path, variant=ARM)
            with path.open("rb") as log:
                raw = log.read()
        except OSError as error:
            raise Refusal("boot_pin_scan_invalid", str(error)) from error
        require(isinstance(scan, dict) and scan.keys() == observed.keys()
                and all(type(scan[key]) is type(value) for key, value in observed.items()),
                "boot_pin_scan_invalid", "accepted boot pin-scan record missing or malformed")
        for record in (scan, observed):
            gates = accepted_pin_gates(record, record, variant=ARM, identity=identity)
            failed = [key for key, ok in gates.items() if not ok]
            require(not failed, "boot_pin_evidence_contradiction", ", ".join(failed))
        try:
            self.check_atomics_log(raw)
        except Refusal as error:
            raise Refusal("boot_pin_evidence_contradiction", str(error)) from error
        require(scan == observed, 'boot_pin_evidence_contradiction', 'returned pin scan disagrees with boot log scan')
        self.boot = identity

    def check_unbound_log(self, raw, start, end):
        require(0 <= start <= end <= len(raw), "unbound_log_offsets")
        if start == end:
            return
        try:
            lines = self.draft.raw_lines(raw, start, end)
        except ValueError as error:
            raise Refusal("unbound_log_offsets", str(error)) from error
        require(not any(self.draft.MARKER in line or self.draft.QSA.fullmatch(line)
                        or line.startswith(b"strata serve: prompt ")
                        or any(term in line for term in self.draft.CONFLICTS)
                        for _, _, line in lines), "unbound_request_evidence")

    def before(self, adir, name, proc, body_sha, log_before):
        path = adir / f"records/leg_{name}.selector-evidence.json"
        try:
            require(len(self.captures) < len(LEGS) and name == LEGS[len(self.captures)],
                    "unexpected_request_leg", name)
            require(body_sha == self.draft.BODY, "request_body_digest", name)
            require(self.boot.get("problems") == [] and self.boot.get("helper_disk_sha256") == self.draft.HELPER_SHA,
                    "boot_evidence_invalid")
            require(json.loads((adir / "window-config.json").read_text()) == self.config,
                    "request_config_drift", name)
            selector, atomics = self.capture(proc)
            raw = (adir / "logs/engine.log").read_bytes()
            if self.bound_end is not None:
                self.check_unbound_log(raw, self.bound_end, log_before)
            gates = self.check_atomics_log(raw)
            record = {"status": "pre_request_captured", "selector_env": selector,
                      "atomics_env": atomics, "atomics_log_gates": gates}
            self.captures[name] = record
            save(path, record)
        except (Refusal, OSError, ValueError) as error:
            result = error if isinstance(error, Refusal) else Refusal("pre_request_evidence_io", str(error))
            save(path, {"status": "refused_before_request", "reason": str(result)})
            raise result

    def after(self, adir, leg):
        name = leg["leg"]
        path = adir / f"records/leg_{name}.selector-evidence.json"
        record = self.captures[name]
        try:
            raw = (adir / "logs/engine.log").read_bytes()
            record = {**record, "atomics_log_gates": self.check_atomics_log(raw)}
            try:
                evidence = self.draft.grade(raw, leg, self.boot, self.mode, record["selector_env"])
            except (ValueError, KeyError, TypeError) as error:
                raise Refusal("selector_route_evidence", str(error)) from error
            eos = self.runner.early_natural_eos_proof(leg, adir)
            self.bound_end = leg["log_offsets"][1]
            record = {**record, "status": "graded", "evidence": evidence, "natural_eos": eos}
            save(path, record)
            self.graded[name] = record
        except (Refusal, OSError) as error:
            result = error if isinstance(error, Refusal) else Refusal("post_request_evidence_io", str(error))
            save(path, {**record, "status": "failed_closed", "reason": str(result)})
            raise result

    def judge(self, original, records, adir):
        require(tuple(leg["leg"] for leg in records) == LEGS and tuple(self.graded) == LEGS,
                "incomplete_five_leg_evidence")
        raw = (adir / "logs/engine.log").read_bytes()
        self.check_unbound_log(raw, self.bound_end, len(raw))
        self.check_atomics_log(raw)
        for leg in records:
            name = leg["leg"]
            stored = self.graded[name]
            try:
                saved = json.loads((adir / f"records/leg_{name}.selector-evidence.json").read_text())
            except (OSError, ValueError) as error:
                raise Refusal("saved_evidence_unreadable", name) from error
            require(saved == stored, "saved_evidence_drift", name)
            start, end = leg["log_offsets"]
            require(stored["evidence"]["raw_span_sha256"] == digest(raw[start:end]), "request_log_drift", name)
        return original(records, adir)


def execute_selector_window(*, mode, out, **callbacks):
    """Bind one arm in a dedicated worker. No live callback is defined here."""
    missing = [name for name in LIFECYCLE + RUNTIME if not callable(callbacks.get(name))]
    require(not missing, "callbacks_missing", ", ".join(missing))
    require(not (extra := sorted(callbacks.keys() - set(LIFECYCLE + RUNTIME))),
            "callbacks_unknown", ", ".join(extra))
    require(type(mode) is str and mode in ("0", "1", "2"), "invalid_selector_mode", repr(mode))
    try:
        out = Path(out)
    except TypeError as error:
        raise Refusal("output_outside_port", repr(out)) from error
    require(out.parent == HERE and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", out.name),
            "output_outside_port", str(out))
    require(not os.path.lexists(out), "output_not_fresh", str(out))
    baseline = load_pinned(BASELINE, BASELINE_SHA, "accepted_baseline_operation")
    for path, sha in baseline.PREFLIGHT_PINS:
        pinned_bytes(path, sha)
    guard = load_pinned(baseline.GUARD, baseline.GUARD_SHA, "accepted_recovery_guard")
    runner = load_pinned(baseline.RUNNER, baseline.RUNNER_SHA, "accepted_selector_runner", patch_source=runner_hooks)
    draft = load_pinned(DRAFT_EVIDENCE, DRAFT_EVIDENCE_SHA, "accepted_draft_route_evidence")
    archived = json.loads(pinned_bytes(baseline.OUT / ARCHIVED_CONFIG, ARCHIVED_CONFIG_SHA))
    try:
        draft.verify_source(baseline.ROOT)
        loop = draft.subprocess.check_output(
            ["git", "show", f"{draft.COMMIT}:src/kernels/cuda/loop_adapter.cu"], cwd=baseline.ROOT)
    except (OSError, ValueError, draft.subprocess.CalledProcessError) as error:
        raise Refusal("selector_source_pin", str(error)) from error
    require(digest(loop) == LOOP_SOURCE_SHA, "selector_source_pin", "loop_adapter.cu")
    problems = runner.staged_binary_pin_problems()
    require(not problems, "staged_binary_pin", problems[0]["message"] if problems else "")
    args = SimpleNamespace(variants=ARM, lost_reruns=0, drafting="on")
    require(runner.LEG_NAMES == LEGS and runner.FASTEST_ARM == ARM and runner.retry_disabled_for(ARM, 0),
            "five_leg_regime_mismatch")
    env = dict(os.environ)
    cwd = Path.cwd()
    try:
        os.environ.clear()
        os.environ.update(baseline.RUNTIME)
        if baseline.TRACE in env:
            os.environ[baseline.TRACE] = env[baseline.TRACE]
        os.chdir(baseline.WINDOW)
        try:
            out.mkdir(mode=0o700)
        except FileExistsError as error:
            raise Refusal("output_not_fresh", str(out)) from error
        (out / "logs").mkdir()
        (out / "records").mkdir()
        runner.OUT = out
        evidence = Evidence(runner, draft, archived, mode, callbacks)
        original_config, original_judge, original_pins = runner.variant_config, runner.judge, runner.pin_evidence_gates

        def boot(adir, variant):
            identity = callbacks["boot"](adir, variant)
            try:
                evidence.accept_boot(adir, identity, original_pins)
            except Refusal as error:
                raise runner.BootFailed(str(error)) from error
            return identity

        def pin_gates(*args, **kwargs):
            return {**original_pins(*args, **kwargs), "all_five_atomics_absences_captured":
                    all(evidence.captures.get(name, {}).get("atomics_env") ==
                        {"profile": "absent", "present": {}, "absent": [ATOMICS]} for name in LEGS)}

        for name in RUNTIME:
            if name not in ("boot", "read_environ", "sleep"):
                setattr(runner, name, callbacks[name])
        runner.boot = boot
        runner.time = SimpleNamespace(sleep=callbacks["sleep"], strftime=runner.time.strftime)
        runner.variant_config = lambda *a: evidence.variant_config(original_config, *a)
        runner.judge = lambda *a: evidence.judge(original_judge, *a)
        runner.pin_evidence_gates = pin_gates
        runner.selector_before = evidence.before
        runner.selector_after = evidence.after
        runner.prepare(args)

        def invoke(recover):
            runner.restore_after_drain = recover
            runner.run_ladder(args)

        guard.run_with_stop_recovery(standalone_stop=callbacks["standalone_stop"],
                                     independent_quiet=callbacks["independent_quiet"],
                                     invoke_runner=invoke, checked_restore=callbacks["checked_restore"])
    finally:
        try:
            os.chdir(cwd)
        finally:
            os.environ.clear()
            os.environ.update(env)
    return {"out": str(out), "restore_verified": True, "swift_completion_verified": False,
            "measurement": json.loads((out / "ladder_verdict.json").read_text())}
