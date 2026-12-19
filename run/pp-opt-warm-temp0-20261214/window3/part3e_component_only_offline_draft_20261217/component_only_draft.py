"""Offline companion draft. No CLI, subprocess launcher, or host worker binding."""

import hashlib
import json
import os
from pathlib import Path
import re
import stat

ROOT = Path("/mnt/srcds/Strata")
WINDOW = ROOT / "run/pp-opt-warm-temp0-20261214/window3"
OUT = WINDOW / "part3e_qsa_component_three_arms_20261217"
REC = WINDOW / "part3e_qsa_component_three_arms_20261217.records"
GUARD = WINDOW / "five_leg_stop_recovery_boundary.py"
RECOVERY = WINDOW / "part3e_registry_draft_20261217/draft_runner.py"
BASE_BINDING = WINDOW / "fixed_five_leg_window_e4863709/fixed_baseline_operation.py"
PROBE = Path("/mnt/srcds/Strata-wt-stack-s123-r2/build-probe-qsa-swizzle/gfx906_qsa_query_swizzle_probe")
STOP = ROOT / "stop-all.sh"
LAUNCHER = ROOT / "launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh"
PROD_ENGINE = ROOT / "run/candidate-pin-20261210-elide-devbuf/rpcw-hip/strata"
PINS = {
    GUARD: "f9eb7453948004ca1c2479d4b9ba0521039e02fb72ba4b6238fe09ab05ab4ad2",
    RECOVERY: "d73bf6a528250cfcdc07fd34dc48d8b55e731d2c1b05288f5899f3628128e6d1",
    BASE_BINDING: "851654fc79531d060ec30fed544210e3b7ec7b4cedf38a89bcb8e2c890c27a1e",
    ROOT / "run/pp-opt-isolated-20261212/phase0_window.py":
        "c7793fea38f93b36d5409865626b7ff5b7f9b8abf84819c97badedb373d1dc9f",
    PROBE: "9faeb4fda6b80ab0456a3be66c5cd527551617c34f1f4d78f4f781b14ee3da48",
    STOP: "3d960d3ebf80d3c60d33716a173887a113ee1b5500f815a33bad28139c53f8eb",
    LAUNCHER: "74a1b0e3445be9f9abba99a93ff3557936397d08becee95dd52f2e58eebcafed",
    PROD_ENGINE: "54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126",
}
RUNTIME = {
    "PATH": "/usr/bin:/bin", "HOME": "/home/srcds", "TERM": "dumb", "LC_ALL": "C.UTF-8",
    "LD_LIBRARY_PATH": "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib",
    "HSA_OVERRIDE_GFX_VERSION": "9.0.6",
}
SWIZZLE = "STRATA_GFX906_ATTN_QUERY_SWIZZLE"
REDUCE = "STRATA_GFX906_ATTN_REDUCE12"
ARMS = (("a_all_off", 0, 0), ("b_swizzle", 1, 0), ("c_swizzle_reduce12", 1, 1))
GEOMETRY = ("32", "65536", "20")
BYTES = 786432
ERRORS = (Exception, SystemExit, KeyboardInterrupt)


class Refused(RuntimeError):
    pass


def check_pins():
    for path, digest in PINS.items():
        if path.resolve(strict=True) != path or not path.is_file():
            raise Refused(f"not the literal pinned file: {path}")
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise Refused(f"pin mismatch: {path}")
    for path in (PROBE, STOP, LAUNCHER, PROD_ENGINE):
        if not os.access(path, os.X_OK):
            raise Refused(f"pinned file is not executable: {path}")


def _fresh(path):
    if path.parent.resolve(strict=True) != path.parent or not path.parent.is_dir():
        raise Refused(f"nonliteral output parent: {path.parent}")
    try:
        path.lstat()
    except FileNotFoundError:
        return
    raise Refused(f"output path already exists: {path}")


def _arm_env(active, selected):
    env = {**RUNTIME, SWIZZLE + "_TRACE": "1", REDUCE + "_TRACE": "1"}
    if active:
        env[SWIZZLE] = "1"
    if selected:
        env[REDUCE] = "1"
    return env


def _fnv(data):
    val = 14695981039346656037
    for byte in data:
        val = ((val ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return f"{val:016x}"


def _expect(pattern, text, check):
    match = re.fullmatch(pattern, text)
    if match is None:
        raise Refused(f"missing or contradictory {check} evidence")
    return match


def _grade(result, active, selected, output):
    if type(result.returncode) is not int or result.returncode != 0:
        raise Refused(f"probe exit {result.returncode!r}")
    lines = result.stdout.decode("utf-8").splitlines()
    if len(lines) != 4:
        raise Refused("probe stdout did not contain four evidence lines")
    geom = _expect(r"device=.+ arch=(gfx906(?::\S+)?) nq=32 ctx=65536 cap=([1-9]\d*) "
                   r"page_size=4 batch=32 reps=20 warmups=3", lines[0], "geometry")
    cap = geom[2]
    _expect(r"QUERY_SWIZZLE=" + ("1" if active else "<unset>") +
            r" LANECELL=<unset> seed=7161736150524f42 masked_pages=\d+ masked_selected=\d+",
            lines[1], "probe environment")
    hashes = _expect(r"INPUT_FNV1A64=([0-9a-f]{16}) OUTPUT_FNV1A64=([0-9a-f]{16}) "
                     r"output_floats=196608 output_bytes=786432", lines[2], "input and output digest")
    number = r"\d+\.\d{6}"
    _expect(r"PASS finite_written_guards_and_repeat median_ms=" + number + r" min_ms=" + number +
            r" max_ms=" + number + r" us_per_query=" + number + r" output=" + re.escape(str(output)),
            lines[3], "synchronization, guards and complete output")
    traces = [f"strata attn-query-swizzle: active={active} nq=32 cap={cap} kv_mode=1 lane_cell=0"]
    if selected:
        traces.append(f"strata attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=32 cap={cap}")
    if result.stderr.decode("utf-8").splitlines() != traces:
        raise Refused("missing or contradictory kernel selection trace")
    if (not stat.S_ISREG(output.lstat().st_mode) or output.stat().st_size != BYTES):
        raise Refused("raw output is not a literal, complete file")
    raw = output.read_bytes()
    if len(raw) != BYTES or _fnv(raw) != hashes[2]:
        raise Refused("raw output does not match the probe digest")
    return (lines[0], geom[1], lines[1].split(" seed=", 1)[1], hashes[1]), raw


def _error(error):
    return f"{type(error).__name__}: {error}"


def exercise(*, guard, recovery, stop_binding, probe, swift_completion):
    """Offline callback seam. No host binding is provided by this draft.

    A future released owner must privately load the exact pinned modules after
    checking pins. The focused tests supply local copies with all I/O mocked.
    probe must run one fresh process synchronously and return byte streams plus
    exit code. swift_completion must return True only after recording one fresh
    real Swift completion. This draft provides neither callback implementation.
    """
    if dict(os.environ) != RUNTIME:
        raise Refused("environment must be exactly the isolated runtime map")
    check_pins()
    if (getattr(guard, "__file__", None) != str(GUARD)
            or getattr(recovery, "__file__", None) != str(RECOVERY)
            or getattr(stop_binding, "__file__", None) != str(BASE_BINDING)
            or recovery.PROD_ENGINE != PROD_ENGINE or recovery.PROD_ENGINE_SHA != PINS[PROD_ENGINE]):
        raise Refused("wrong recovery or guard binding")
    stop = stop_binding._stop
    _fresh(OUT)
    _fresh(REC)
    OUT.mkdir(mode=0o700)
    REC.mkdir(mode=0o700)
    (REC / "logs").mkdir()
    (REC / "records").mkdir()
    status = {"stop": {}, "quiet": {}, "workload": "not_run", "arms": [],
              "recovery": "not_entered", "swift_completion": "not_verified"}
    original_out, original_stop = recovery.OUT, recovery.stop_stack
    restore = recovery.restore_after_drain
    verify = recovery.restore_verification_failures

    def standalone_stop():
        evidence = status["stop"]
        try:
            code = stop(evidence=evidence)
            evidence["exit_code"] = code
            return code if type(code) is int else 1
        except ERRORS as error:
            evidence["error"] = _error(error)
            raise

    def quiet():
        evidence = status["quiet"]
        try:
            evidence["verified"] = recovery.restore_drain_ok(evidence) is True
            return evidence["verified"]
        except ERRORS as error:
            evidence.update(verified=False, error=_error(error))
            raise

    def checked_restore():
        status["recovery"] = "failed"
        try:
            current = restore(clear_attention=True)
            failures = verify(current)
            if failures:
                status["restore_failed_checks"] = failures
                raise recovery.RestoreUnverified(", ".join(failures))
        except ERRORS as error:
            status["recovery_error"] = _error(error)
            raise
        status["recovery"] = "verified"

    def components(recover):
        baseline = None
        status["workload"] = "failed"
        try:
            for name, active, selected in ARMS:
                item = {"name": name, "status": "failed"}
                status["arms"].append(item)
                arm = OUT / name
                arm.mkdir()
                output = arm / "output.bin"
                argv = (str(PROBE), *GEOMETRY, str(output))
                env = _arm_env(active, selected)
                (arm / "invocation.json").write_text(json.dumps({"argv": argv, "env": env}, indent=2))
                result = probe(argv, env=env)
                (arm / "probe.stdout.txt").write_bytes(result.stdout)
                (arm / "probe.stderr.txt").write_bytes(result.stderr)
                item["exit_code"] = result.returncode
                inputs, raw = _grade(result, active, selected, output)
                item.update(input_fnv1a64=inputs[-1], output_sha256=hashlib.sha256(raw).hexdigest())
                if baseline is None:
                    baseline = (inputs, raw)
                elif baseline != (inputs, raw):
                    raise Refused("input or raw output differs from all-off")
                item["status"] = "pass"
            status["workload"] = "pass"
        except ERRORS as error:
            status["workload_error"] = _error(error)
            raise
        finally:
            recover()

    recovery.OUT, recovery.stop_stack = REC, stop
    try:
        guard.run_with_stop_recovery(standalone_stop=standalone_stop, independent_quiet=quiet,
                                     invoke_runner=components, checked_restore=checked_restore)
    except ERRORS as error:
        status["handoff_error"] = _error(error)
    finally:
        recovery.OUT, recovery.stop_stack = original_out, original_stop
    try:
        if status["recovery"] == "verified":
            status["swift_completion"] = "failed"
            try:
                if swift_completion() is not True:
                    raise Refused("no verified post-restore Swift completion")
                status["swift_completion"] = "verified"
            except ERRORS as error:
                status["swift_completion_error"] = _error(error)
    finally:
        status["window"] = ("pass" if (status["workload"], status["recovery"], status["swift_completion"])
                            == ("pass", "verified", "verified") and "handoff_error" not in status else "failed")
        with (REC / "component_status.json").open("x") as destination:
            json.dump(status, destination, indent=2)
    return status