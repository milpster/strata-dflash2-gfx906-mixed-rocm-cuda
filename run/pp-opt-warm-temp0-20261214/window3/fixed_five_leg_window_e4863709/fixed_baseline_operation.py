"""Import-only baseline operation. A trusted, dedicated host worker must bind it."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType

ROOT = Path("/mnt/srcds/Strata")
WINDOW = ROOT / "run/pp-opt-warm-temp0-20261214/window3"
RUNNER = WINDOW / "fastest_atom_pin_evidence_draft_20261217/run_warm_temp0_ladder.boundary_candidate.py"
RUNNER_SHA = "e486370919d5d510c7cbc1d619852bdb6c57a78d6c64dd0b577df3feeaa5e15c"
GUARD = WINDOW / "five_leg_stop_recovery_boundary.py"
GUARD_SHA = "f9eb7453948004ca1c2479d4b9ba0521039e02fb72ba4b6238fe09ab05ab4ad2"
OUT = WINDOW / "speed_five_warm_legs_d995df88_e4863709_fresh_20261217"
STOP = ROOT / "stop-all.sh"
BASIS = ROOT / "run/pp-opt-isolated-20261212"
PROD_SHA = "54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126"
SOCKET_NAMES = ("prod-iq3xxs-ud-mixed.sock", "prod-iq3xxs-ud-mixed2.sock")
RUNTIME = {
    "PATH": "/usr/bin:/bin",
    "HOME": "/home/srcds",
    "TERM": "dumb",
    "LC_ALL": "C.UTF-8",
    "LD_LIBRARY_PATH": "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib",
    "HSA_OVERRIDE_GFX_VERSION": "9.0.6",
}
TRACE = "STRATA_DISK_BEST_TRACE"
PREFLIGHT_PINS = (
    (STOP, "3d960d3ebf80d3c60d33716a173887a113ee1b5500f815a33bad28139c53f8eb"),
    (ROOT / "launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh",
     "74a1b0e3445be9f9abba99a93ff3557936397d08becee95dd52f2e58eebcafed"),
    (BASIS / "runs/part3b_b/window-config.json",
     "93fbacbc4007d737a4920b3e1a06e6eaf1b211b7542db62c12f9d72ed4f2fff9"),
    (BASIS / "phase0_window.py",
     "c7793fea38f93b36d5409865626b7ff5b7f9b8abf84819c97badedb373d1dc9f"),
)


class OperationRefused(RuntimeError):
    pass


def _pinned_bytes(path, expected):
    if path.resolve(strict=True) != path:
        raise OperationRefused(f"not the pinned path: {path}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise OperationRefused(f"pin mismatch: {path}")
    return data


def _load_pinned(path, expected, name):
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(_pinned_bytes(path, expected), str(path), "exec"), vars(module))
    return module


def _argv():
    return [str(RUNNER), "--out", str(OUT), "--drafting", "on", "--lost-reruns", "0",
            "--variants", "fastest_looped_speed", "run"]


def _stop(*, evidence=None):
    result = subprocess.run([str(STOP)], cwd=ROOT, capture_output=True, text=True)
    if evidence is not None:
        evidence["stop_all"] = {"stdout_tail": result.stdout[-2000:],
                                "stderr_tail": result.stderr[-2000:]}
    if result.returncode != 0:
        return result.returncode
    if not re.search(r"^stop-all: before=0 after=0 — ALL STOPPED$", result.stdout, re.M):
        return 1
    return 0


def _verify_restore(path):
    try:
        record = json.loads(path.read_text())
        probes = record["health_probes"]
        engine = record["engine"]
        sockets = record["helper_sockets"]
        verified = (
            record.get("status") not in {"refused_undrained", "restore_refused", "restore_error"}
            and record["drain"] is True
            and type(record["stop_exit_code"]) is int and record["stop_exit_code"] == 0
            and record["engine_sha_ok"] is True and engine["sha256"] == PROD_SHA
            and isinstance(probes, list) and len(probes) == 5
            and all(p["i"] == i and p["ok"] is True for i, p in enumerate(probes))
            and all(sockets[s]["exists"] is True and sockets[s]["accepts"] is True
                    for s in SOCKET_NAMES)
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise OperationRefused("checked restore evidence missing or invalid") from error
    if not verified:
        raise OperationRefused("checked restore evidence did not verify production")


def _bind_window(runner, guard):
    original_restore = runner.restore_after_drain
    original_drain = runner.drain_ok
    record = OUT / "records/restore.json"

    def drain():
        return original_drain() and not any(os.path.lexists(ROOT / "run" / name)
                                            for name in SOCKET_NAMES)

    def checked_restore():
        if os.path.lexists(record):
            raise OperationRefused("restore record already exists; refusing another restore")
        original_restore()
        if record.is_file():
            (record.parent / "checked_restore_evidence.json").write_bytes(record.read_bytes())
        _verify_restore(record)

    def invoke(recover):
        runner.restore_after_drain = recover
        runner.main()

    runner.OUT = OUT
    runner.stop_stack = _stop
    runner.drain_ok = drain
    guard.run_with_stop_recovery(standalone_stop=_stop,
                                 independent_quiet=lambda: runner.restore_drain_ok({}),
                                 invoke_runner=invoke, checked_restore=checked_restore)


def execute_fixed_window():
    """No arguments. Call only from an authorized, isolated one-shot Python worker."""
    if os.path.lexists(OUT):
        raise OperationRefused(f"output already exists: {OUT}")
    env = dict(os.environ)
    cwd = Path.cwd()
    argv = sys.argv
    try:
        os.environ.clear()
        os.environ.update(RUNTIME)
        if TRACE in env:
            os.environ[TRACE] = env[TRACE]
        os.chdir(WINDOW)
        sys.argv = _argv()
        for path, digest in PREFLIGHT_PINS:
            _pinned_bytes(path, digest)
        guard = _load_pinned(GUARD, GUARD_SHA, "five_leg_recovery_guard")
        runner = _load_pinned(RUNNER, RUNNER_SHA, "approved_five_leg_runner")
        problems = runner.staged_binary_pin_problems()
        if problems:
            raise OperationRefused(problems[0]["message"])
        OUT.mkdir(mode=0o700)
        (OUT / "logs").mkdir()
        (OUT / "records").mkdir()
        _bind_window(runner, guard)
    finally:
        sys.argv = argv
        try:
            os.chdir(cwd)
        finally:
            os.environ.clear()
            os.environ.update(env)
    return {"out": str(OUT), "restore_verified": True, "swift_completion_verified": False}
