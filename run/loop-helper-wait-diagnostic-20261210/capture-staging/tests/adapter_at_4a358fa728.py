#!/usr/bin/env python3
"""Scope one arm config to the reviewed runner's window boot only.

The reviewed runner has one module-level CONFIG for both the window boot and the
champion restore.  Swapping CONFIG globally would restore the champion with the
arm config, so this adapter sets it only inside prepare_window(); the stop and
restore path keeps the production CONFIG.

It also owns the S/A1 token-ID gate:

  --solo-trace-mirror   the traced S parity boot: selects the project-owned mirror
                        through STRATA_PROD_WORK and sets STRATA_BATCH_TRACE=1.
                        Allowed only with --legs S --no-step5 --no-parity-gate.
  --solo-parity A B C   the three S comparison JSONs (30-30, 32-32, 30-32) that a
                        timed --legs A1 run must present.  preflight rejects
                        before STEP 1 unless each is identical, terminal-id
                        identical, and carries pins matching this A1 leg.

And the helper-wait diagnostic replay (never timed, never a parity source):

  --helper-wait-diagnostic STAGE
                        one replay of the A1 request on the v3 probe engine with
                        the shipped helper under the staged nsys shim, with
                        STRATA_HELPER_WAIT_TRACE scoped to that window boot.  It
                        takes no --legs, no --solo-parity and no
                        --solo-trace-mirror, and forces one repeat.
  --helper-wait-capture [DIR]
                        optional NVIDIA capture around the decode window, through
                        the staged D_capture_sequence.sh; DIR defaults to
                        <STAGE>/capture.  Without it the probe-only replay is the
                        same path with the capture off.

Every non-window boot strips STRATA_PROD_WORK, STRATA_BATCH_TRACE,
STRATA_DISK_BEST_TRACE, PYTHONDONTWRITEBYTECODE, PYTHONPYCACHEPREFIX and
STRATA_HELPER_WAIT_TRACE; preflight refuses if the invoking environment carries
any of them, so an operator-selected production WORK or a diagnostic variable can
never be silently replaced or ride into a restore.

Usage:
  run_arm.py <arm-config.json> --execute --out <dir> --window-bin <pins> \
      --window-sha <sha> --legs <legs> [--no-step5] [--no-parity-gate] \
      [--solo-trace-mirror [--mirror-root DIR]] \
      [--solo-parity COMP30 COMP32 COMPCROSS]
  run_arm.py <split-30.json> --execute --out <dir> --window-bin <stage>/bin \
      --window-sha 5eea5359... --helper-wait-diagnostic <stage> \
      [--helper-wait-capture]

This is a config-scope adapter, not a new harness.
"""
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import read_solo_trace
import solo_trace_selector as solo

RUNNER = Path("/mnt/srcds/Strata-wt-convwindow/bench/conv-cache-window/run_phase0_window.py")
PACKET = Path("/mnt/srcds/Strata/run/loop-split-ab-20261210")
PINS_FILE = PACKET / "PINS.json"
EVIDENCE = PACKET / "evidence"

DIAG_TRACE = "STRATA_HELPER_WAIT_TRACE"
# The five variables the solo selector already scopes, plus the diagnostic trace.
DIAG_VARS = solo.SCOPED_VARS + (DIAG_TRACE,)
# A diagnostic window boot carries the helper-wait trace and the runner's
# disk-best trace; the other scoped variables must still be absent.
DIAG_BAD_EXTRA = ("STRATA_PROD_WORK", "STRATA_BATCH_TRACE",
                  "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")

PROBE_ENGINE_SHA = "5eea5359d97b27b825a4d0cfd7b92a8c220b7c4229ebe368be22c3098eafa6d5"
DIAG_HELPER_SHA = "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b"
DIAG_ADAPTER_SHA = "021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602"
DIAG_REQUEST_SHA = "1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581"
DIAG_PROMPT_TOKENS = 154734
DIAG_COMPLETION_TOKENS = 617

RESTORE_ENGINE_SHA = "54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126"
RESTORE_CONFIG = Path("/mnt/srcds/Strata/prod-config-20261210-elide-devbuf.json")
RESTORE_CONFIG_SHA = "692deb815c5dd86ffdf4bc32ed959d116539eeee9c6f868056a8783eada4f7d3"
RESTORE_STATE = Path("/mnt/srcds/Strata/run/prod-swift15-f16kv-mixed-supervisor.json")

NSYS = Path("/usr/local/cuda/bin/nsys")
NSYS_VERSION = "NVIDIA Nsight Systems version 2025.5.2.266"
NSYS_SESSION = "strata-helper-hw"

# The staged controller's own waits are bounded (1800 s boot, 900 s decode).  The
# adapter never waits after the leg has ended: after the leg it gives the
# controller a short stated grace to stop and export, then terminates it.
CAPTURE_GRACE_S = 120

# 20 GiB floor + the park of the newest production sessions (summed at
# preflight from the production config's conversation cache) + 6.6 GiB for the
# window cache and the record's capture copy on an A1 leg + a capture reserve.
# The capture size has never been measured; 8 GiB is a conservative constant.
DISK_FLOOR_GIB = 20.0
COPY_TERM_GIB = 6.6
CAPTURE_RESERVE_GIB = 8.0
PARK_FILES = 4

ARM_CONFIG = None


def free_gib() -> float:
    st = os.statvfs(rb.ROOT)
    return st.f_bavail * st.f_frsize / (1 << 30)


def conversation_cache_dir(config: Path) -> Path | None:
    try:
        cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    args = [str(a) for a in cfg.get("args") or []]
    value = next((args[i + 1] for i, a in enumerate(args)
                  if a == "--conversation-cache-dir" and i + 1 < len(args)), None)
    return Path(value) if value else None


def park_term(cache: Path | None, count: int = PARK_FILES) -> tuple[float, int]:
    """The newest .sess files the window park copies, summed at preflight."""
    if cache is None:
        return 0.0, 0
    files = sorted(cache.glob("*.sess"), key=lambda p: p.stat().st_mtime, reverse=True)[:count]
    return sum(p.stat().st_size for p in files) / (1 << 30), len(files)


def disk_budget() -> dict:
    cache = conversation_cache_dir(RESTORE_CONFIG)
    if cache is None:
        raise read_solo_trace.GateError(
            f"{RESTORE_CONFIG} names no --conversation-cache-dir; the park term cannot be read")
    if not cache.is_dir():
        raise read_solo_trace.GateError(f"the production conversation cache is missing: {cache}")
    park, count = park_term(cache)
    need = DISK_FLOOR_GIB + park + COPY_TERM_GIB + CAPTURE_RESERVE_GIB
    return {"free_gib": round(free_gib(), 2), "floor_gib": DISK_FLOOR_GIB,
            "park_gib": round(park, 2), "park_files": count, "park_dir": str(cache),
            "copy_gib": COPY_TERM_GIB, "capture_gib": CAPTURE_RESERVE_GIB,
            "need_gib": round(need, 2)}


def require_disk_budget() -> dict:
    b = disk_budget()
    if b["free_gib"] < b["need_gib"]:
        raise read_solo_trace.GateError(
            f"free space {b['free_gib']:.1f} GiB is below the diagnostic budget: "
            f"{b['floor_gib']:.0f} GiB floor + park {b['park_gib']:.2f} GiB "
            f"({b['park_files']} newest .sess in {b['park_dir']}) + "
            f"{b['copy_gib']:.1f} GiB copy term + {b['capture_gib']:.1f} GiB capture "
            f"reserve (conservative and unmeasured, nsys-rep plus sqlite) = "
            f"{b['need_gib']:.2f} GiB")
    return b


def _arg_value(argv, name):
    if name in argv:
        i = argv.index(name)
        return argv[i + 1] if i + 1 < len(argv) else None
    prefix = name + "="
    return next((a.split("=", 1)[1] for a in argv if a.startswith(prefix)), None)


def _has_flag(argv, name):
    return name in argv or any(a.startswith(name + "=") for a in argv)


def _take_selector_args(argv):
    """Pop the adapter's own flags before the reviewed runner parses argv.

    The diagnostic mode is the only path that reaches an A1 replay without the
    three passed comparisons.  It is a separate opt-in mode: every clean leg
    (S or A1) still goes through the existing gate below, so a clean A1 can never
    reach the stop without --solo-parity.
    """
    mirror = None
    parity = None
    diag = None
    capture = None
    if "--solo-trace-mirror" in argv:
        argv.remove("--solo-trace-mirror")
        mirror = solo.DEFAULT_MIRROR
    if "--mirror-root" in argv:
        i = argv.index("--mirror-root")
        if i + 1 >= len(argv):
            sys.exit("--mirror-root needs a directory")
        mirror = Path(argv[i + 1]).resolve()
        del argv[i:i + 2]
    if "--solo-parity" in argv:
        i = argv.index("--solo-parity")
        paths = argv[i + 1:i + 4]
        if len(paths) != 3 or any(p.startswith("-") for p in paths):
            sys.exit("--solo-parity needs three comparison JSON paths")
        parity = [Path(p).resolve() for p in paths]
        del argv[i:i + 4]
    if "--helper-wait-capture" in argv:
        i = argv.index("--helper-wait-capture")
        value = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("-") else None
        capture = Path(value).resolve() if value else True
        if value:
            del argv[i:i + 2]
        else:
            del argv[i]
    if "--helper-wait-diagnostic" in argv:
        i = argv.index("--helper-wait-diagnostic")
        if i + 1 >= len(argv) or argv[i + 1].startswith("-"):
            sys.exit("--helper-wait-diagnostic needs the staging directory")
        diag = Path(argv[i + 1]).resolve()
        del argv[i:i + 2]

    legs = _arg_value(argv, "--legs") or ""
    names = {x.strip() for x in legs.split(",") if x.strip()}
    if diag is not None:
        if mirror is not None:
            sys.exit("--helper-wait-diagnostic never uses --solo-trace-mirror")
        if parity is not None:
            sys.exit("--helper-wait-diagnostic is not a parity run: no --solo-parity")
        if names:
            sys.exit("--helper-wait-diagnostic replays the A1 request once; it takes no "
                     "--legs (a clean S or A1 leg is a different run)")
        repeat = _arg_value(argv, "--repeat")
        if repeat not in (None, "1"):
            sys.exit("--helper-wait-diagnostic replays the request once; --repeat must be 1")
        if capture is True:
            capture = diag / "capture"
        argv += ["--legs", "A1"]
        for flag in ("--no-step5", "--no-parity-gate"):
            if flag not in argv:
                argv.append(flag)
        if repeat is None:
            argv += ["--repeat", "1"]
        if not _has_flag(argv, "--window-bin"):
            argv += ["--window-bin", str(diag / "bin")]
        if not _has_flag(argv, "--window-sha"):
            argv += ["--window-sha", PROBE_ENGINE_SHA]
    else:
        if capture is not None:
            sys.exit("--helper-wait-capture requires --helper-wait-diagnostic")
        if "A1" in names:
            if mirror is not None:
                sys.exit("--solo-trace-mirror is for the traced S boots; A1 runs without it")
            if parity is None:
                sys.exit("--legs A1 requires --solo-parity with the three comparison JSONs")
        if parity is not None and "A1" not in names:
            sys.exit("--solo-parity is only for --legs A1")
        if mirror is not None:
            if names != {"S"}:
                sys.exit("--solo-trace-mirror is only for a parity boot: --legs S is required")
            for flag in ("--no-step5", "--no-parity-gate"):
                if flag not in argv:
                    sys.exit(f"--solo-trace-mirror requires {flag}")
    return mirror, parity, diag, capture


spec = importlib.util.spec_from_file_location("loop_window_runner", RUNNER)
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


def nsys_version_line(path: Path) -> str:
    try:
        proc = subprocess.run([str(path), "--version"], capture_output=True, text=True,
                              timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        raise read_solo_trace.GateError(f"cannot run {path} --version: {e}") from None
    lines = (proc.stdout or "").splitlines()
    if proc.returncode != 0 or not lines:
        raise read_solo_trace.GateError(f"{path} --version failed: {proc.stderr[-200:]}")
    return lines[0].strip()


def _children(pid: int, proc_root: Path = Path("/proc")) -> list[int]:
    f = proc_root / str(pid) / "task" / str(pid) / "children"
    try:
        text = f.read_text(encoding="utf-8")
    except OSError:
        return []
    return [int(x) for x in text.split() if x.isdigit()]


def nsys_session_roots(proc_root: Path = Path("/proc"), session: str = NSYS_SESSION) -> list[int]:
    """The nsys launch processes of one recording session.

    The identity is the session the shim creates at boot, never a process name.
    """
    roots = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if f"--session-new={session}" in raw.replace(b"\0", b" ").decode(errors="replace"):
            roots.append(int(entry.name))
    return sorted(roots)


def tree_from_roots(roots, proc_root: Path = Path("/proc")) -> list[int]:
    """The recorded roots plus every descendant, re-read from children files."""
    seen: set[int] = set()
    stack = list(roots)
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        if not (proc_root / str(pid)).is_dir():
            continue
        seen.add(pid)
        stack.extend(_children(pid, proc_root))
    return sorted(seen)


def signal_pids(pids, kill=os.kill, alive=None, sleep=time.sleep, term=signal.SIGTERM):
    """TERM the set, give it a bounded wait, then KILL the survivors."""
    if alive is None:
        def alive(pid):
            return Path(f"/proc/{pid}").exists()
    for pid in pids:
        try:
            kill(pid, term)
        except ProcessLookupError:
            pass
    deadline = time.time() + 15
    while time.time() < deadline and any(alive(p) for p in pids):
        sleep(0.2)
    survivors = [p for p in pids if alive(p)]
    for pid in survivors:
        try:
            kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return survivors


def restore_pin_errors(engine_sha, helper_sha, config_sha, env) -> list[str]:
    """The post-restore assertions, as a pure check for the offline tests."""
    errors = []
    if engine_sha != RESTORE_ENGINE_SHA:
        errors.append(f"restore engine sha {engine_sha} != {RESTORE_ENGINE_SHA}")
    if helper_sha != DIAG_HELPER_SHA:
        errors.append(f"restore helper sha {helper_sha} != {DIAG_HELPER_SHA}")
    if config_sha != RESTORE_CONFIG_SHA:
        errors.append(f"restore config sha {config_sha} != {RESTORE_CONFIG_SHA}")
    leaked = [k for k in DIAG_VARS if k in env]
    if leaked:
        errors.append(f"restore engine environ carries {', '.join(leaked)}")
    return errors


class ArmRunbook(rb.Runbook):
    mirror = None
    parity = None
    diag = None
    capture = None
    diag_report = None
    diag_offset = None
    diag_pins: dict = {}
    diag_disk: dict = {}
    diag_roots: list = []
    capture_proc = None

    def preflight(self):
        leaked = [k for k in DIAG_VARS if k in os.environ]
        if leaked:
            raise rb.StepError(
                2, f"the invoking environment carries {', '.join(leaked)}; unset them "
                   "before a run (the restore strips them, so the restored server would differ)")
        if self.parity:
            try:
                self._check_solo_parity()
            except read_solo_trace.GateError as e:
                raise rb.StepError(2, str(e)) from None
        if self.diag is not None:
            try:
                self._check_diagnostic()
            except read_solo_trace.GateError as e:
                raise rb.StepError(2, str(e)) from None
        if self.mirror is not None:
            try:
                summary = solo.verify_mirror(self.mirror)
            except solo.MirrorError as e:
                raise rb.StepError(2, f"solo-trace mirror: {e}") from None
            self.say(f"[solo-trace] mirror {summary['mirror']}")
            self.say(f"[solo-trace] {summary['server_sha256']} (served baseline "
                     f"{summary['original_server_sha256']}, +1 btrace line, "
                     f"{summary['files']} files, {summary['bytes']} bytes)")
        return super().preflight()

    def _a1_pins(self) -> dict:
        """The helper and adapter this A1 run will actually boot.

        prepare_window() symlinks <window-bin>/rpcw-cuda/strata-expert-helper to
        the champion helper when it is absent, and the adapter is the arm config's
        --loop-adapter.  Hash what will be used; a missing file fails closed.
        """
        helper = self.window_bin / "rpcw-cuda/strata-expert-helper"
        if not helper.is_file():
            helper = rb.CHAMPION_HELPER
        arm = json.loads(ARM_CONFIG.read_text(encoding="utf-8"))
        args = [str(a) for a in arm.get("args") or []]
        adapter = next((args[i + 1] for i, a in enumerate(args)
                        if a == "--loop-adapter" and i + 1 < len(args)), None)
        if adapter is None:
            raise read_solo_trace.GateError(
                f"{ARM_CONFIG} has no --loop-adapter; the A1 adapter cannot be pinned")
        for label, path in (("helper", helper), ("adapter", adapter)):
            if not Path(path).is_file():
                raise read_solo_trace.GateError(f"the A1 {label} is not an existing file: {path}")
        return {"helper_sha256": read_solo_trace._sha256(Path(helper)),
                "adapter_sha256": read_solo_trace._sha256(Path(adapter))}

    def _check_solo_parity(self):
        arm = json.loads(ARM_CONFIG.read_text(encoding="utf-8"))
        arm_split = arm.get("layer_split")
        own = self._a1_pins()
        comps = [(p, read_solo_trace._read_json(p)) for p in self.parity]
        for path, c in comps:
            if c.get("identical") is not True or c.get("terminal_identical") is not True:
                raise read_solo_trace.GateError(
                    f"{path}: ids are not identical "
                    f"(identical={c.get('identical')!r}, "
                    f"terminal_identical={c.get('terminal_identical')!r})")
            pins = c.get("pins") or {}
            if pins.get("complete") is not True:
                raise read_solo_trace.GateError(
                    f"{path}: the comparison does not carry complete engine/helper/adapter "
                    "pin provenance")
        if arm_split not in (30, 32):
            raise read_solo_trace.GateError(
                f"{ARM_CONFIG}: layer_split {arm_split!r} is not a parity split (30 or 32)")
        splits = sorted(tuple(sorted(c["pins"]["splits"])) for _, c in comps)
        if splits != [(30, 30), (30, 32), (32, 32)]:
            raise read_solo_trace.GateError(
                f"--solo-parity must name the three comparisons (30-30, 32-32, 30-32); "
                f"got {splits}")
        for path, c in comps:
            pins = c["pins"]
            if pins["engine_sha256"] != self.window_sha:
                raise read_solo_trace.GateError(
                    f"{path}: engine {pins['engine_sha256']} != this A1 leg's engine "
                    f"{self.window_sha}")
            for key in ("helper_sha256", "adapter_sha256"):
                if pins[key] != own[key]:
                    raise read_solo_trace.GateError(
                        f"{path}: {key} {pins[key]} != this A1 leg's {key} {own[key]}")
        for key in ("helper_sha256", "adapter_sha256"):
            values = {c["pins"][key] for _, c in comps}
            if len(values) != 1:
                raise read_solo_trace.GateError(
                    f"the three comparisons disagree on {key}: {sorted(map(str, values))}")

    # ------------------------------------------------------ helper-wait diagnostic
    def _check_diagnostic(self):
        stage = self.diag
        bin_dir = (stage / "bin").resolve()
        if self.window_bin.resolve() != bin_dir:
            raise read_solo_trace.GateError(
                f"--window-bin {self.window_bin} is not the staged bin {bin_dir}")
        if self.window_sha != PROBE_ENGINE_SHA:
            raise read_solo_trace.GateError(
                f"--window-sha {self.window_sha} != probe engine {PROBE_ENGINE_SHA}")
        engine = bin_dir / "rpcw-hip/strata"
        if not engine.is_file():
            raise read_solo_trace.GateError(f"the probe engine is missing: {engine}")
        if not engine.resolve().is_relative_to(bin_dir):
            raise read_solo_trace.GateError(
                f"the probe engine resolves outside {bin_dir}: {engine.resolve()} "
                "(the runner requires the running exe under --window-bin)")
        engine_sha = read_solo_trace._sha256(engine)
        if engine_sha != PROBE_ENGINE_SHA:
            raise read_solo_trace.GateError(
                f"probe engine sha256 {engine_sha} != {PROBE_ENGINE_SHA}")
        real = stage / "real/rpcw-cuda/strata-expert-helper"
        if not real.is_file():
            raise read_solo_trace.GateError(f"the helper copy is missing: {real}")
        helper_sha = read_solo_trace._sha256(real)
        if helper_sha != DIAG_HELPER_SHA:
            raise read_solo_trace.GateError(
                f"helper copy sha256 {helper_sha} != shipped helper {DIAG_HELPER_SHA}")
        shim = bin_dir / "rpcw-cuda/strata-expert-helper"
        if not shim.is_file() or not os.access(shim, os.X_OK):
            raise read_solo_trace.GateError(f"the nsys shim is missing or not executable: {shim}")
        shim_sha = read_solo_trace._sha256(shim)
        pins = read_solo_trace._read_json(PINS_FILE) if PINS_FILE.is_file() else {}
        pinned_shim = (pins.get("helper_wait_shim") or {}).get("sha256") \
            if isinstance(pins.get("helper_wait_shim"), dict) else None
        if pinned_shim:
            if shim_sha != pinned_shim:
                raise read_solo_trace.GateError(
                    f"nsys shim sha256 {shim_sha} != pinned {pinned_shim}")
        elif shim_sha == DIAG_HELPER_SHA:
            raise read_solo_trace.GateError(
                "the helper path holds the bare helper copy, not the nsys shim")
        arm = read_solo_trace._read_json(ARM_CONFIG)
        split = arm.get("layer_split")
        if split != 30:
            raise read_solo_trace.GateError(f"{ARM_CONFIG}: layer_split {split!r} != 30")
        args = [str(a) for a in arm.get("args") or []]
        adapter = next((args[i + 1] for i, a in enumerate(args)
                        if a == "--loop-adapter" and i + 1 < len(args)), None)
        if adapter is None:
            raise read_solo_trace.GateError(f"{ARM_CONFIG} has no --loop-adapter")
        if not Path(adapter).is_file():
            raise read_solo_trace.GateError(f"the adapter is missing: {adapter}")
        adapter_sha = read_solo_trace._sha256(Path(adapter))
        if adapter_sha != DIAG_ADAPTER_SHA:
            raise read_solo_trace.GateError(
                f"adapter sha256 {adapter_sha} != fixed-T=2 adapter {DIAG_ADAPTER_SHA}")
        arm_sha = read_solo_trace._sha256(ARM_CONFIG)
        pinned_config = (pins.get("configs") or {}).get("split-30")
        if pinned_config and arm_sha != pinned_config:
            raise read_solo_trace.GateError(
                f"arm config sha256 {arm_sha} != pinned split-30 {pinned_config}")
        line = nsys_version_line(NSYS)
        if line != NSYS_VERSION:
            raise read_solo_trace.GateError(f"nsys version {line!r} != {NSYS_VERSION!r}")
        for name in ("D_capture_sequence.sh", "E_summarize_capture.py"):
            if not (stage / name).is_file():
                raise read_solo_trace.GateError(f"the staged script is missing: {stage / name}")
        if not os.access(stage / "D_capture_sequence.sh", os.X_OK):
            raise read_solo_trace.GateError(f"the capture controller is not executable: {stage}")
        if not (stage / "nsys").is_dir():
            raise read_solo_trace.GateError(f"the staging nsys dir is missing: {stage}/nsys")
        self._check_diagnostic_processes(stage)
        self.diag_disk = require_disk_budget()
        self.say(f"[diag] disk: free {self.diag_disk['free_gib']:.1f} GiB vs need "
                 f"{self.diag_disk['need_gib']:.1f} GiB (20 GiB floor + park "
                 f"{self.diag_disk['park_gib']:.2f} GiB from "
                 f"{self.diag_disk['park_files']} .sess + copy {COPY_TERM_GIB:.1f} GiB + "
                 f"capture {CAPTURE_RESERVE_GIB:.1f} GiB)")
        if not EVIDENCE.is_dir():
            raise read_solo_trace.GateError(f"the packet evidence dir is missing: {EVIDENCE}")
        if self.execute:
            self.diag_report = EVIDENCE / time.strftime("helper-wait-diagnostic-%Y%m%d-%H%M%S")
            if self.diag_report.exists():
                raise read_solo_trace.GateError(f"report dir already exists: {self.diag_report}")
            (self.diag_report / "capture").mkdir(parents=True)
        self.diag_pins = {
            "probe_engine": {"path": str(engine), "sha256": engine_sha},
            "helper": {"path": str(real), "sha256": helper_sha},
            "shim": {"path": str(shim), "sha256": shim_sha},
            "adapter": {"path": adapter, "sha256": adapter_sha},
            "config": {"path": str(ARM_CONFIG), "sha256": arm_sha},
            "restore": {"engine_sha256": RESTORE_ENGINE_SHA,
                        "helper_sha256": DIAG_HELPER_SHA,
                        "config": str(RESTORE_CONFIG), "config_sha256": RESTORE_CONFIG_SHA},
        }
        self.say(f"[diag] helper-wait diagnostic: probe engine {engine_sha[:12]} "
                 f"helper {helper_sha[:12]} adapter {adapter_sha[:12]} split {split}")
        self.say(f"[diag] nsys {NSYS_VERSION} session {NSYS_SESSION}; "
                 f"capture {'on -> ' + str(self.capture) if self.capture else 'off (probe only)'}")
        if not self.execute:
            self.say("[diag] plan: stop, boot the probe engine with the helper under the nsys "
                     "shim, start the capture controller BEFORE the request, replay the A1 "
                     "request once (never timed), stop the decode window, summarize, restore "
                     "and verify")
            self.say(f"[diag] capture step: {stage}/D_capture_sequence.sh --engine-log "
                     f"<engine log> --engine-offset <printed by boot> --out "
                     f"{self.diag_report or '<evidence>/helper-wait-diagnostic-<ts>'}/capture")
            self.say(f"[diag] summary step: {stage}/E_summarize_capture.py --engine-log "
                     f"<engine log> --engine-offset <same> --layer-split 30 --nsys-sqlite "
                     f"<capture>/helper-hw.sqlite")
            self.say(f"[diag] teardown step: sweep the recorded session tree "
                     f"({NSYS_SESSION} launch process and its real helper child)")
            self.say("[diag] no timed-leg step: the A1 request is replayed once and never "
                     "measured; it is not parity evidence")

    def _check_diagnostic_processes(self, stage: Path):
        helpers = rb.pids_matching(("strata-expert-helper",))
        engines = rb.pids_matching(("rpcw-hip/strata",))
        supervisors = rb.pids_matching(("pair_supervisor.py",))
        stage_s = str(stage)
        strays = [pid for pid in helpers + engines
                  if stage_s in " ".join(rb.proc_cmdline(pid))]
        if strays:
            raise read_solo_trace.GateError(
                f"staged helper or engine already running (pids {strays}); stop it first")
        if len(helpers) > 1 or len(engines) > 1 or len(supervisors) > 1:
            raise read_solo_trace.GateError(
                f"leftover processes: helpers={helpers} engines={engines} "
                f"supervisors={supervisors}; stop the extras first")
        sessions = subprocess.run([str(NSYS), "sessions", "list", "-f", "plain"],
                                  capture_output=True, text=True, timeout=60)
        if NSYS_SESSION in (sessions.stdout or ""):
            raise read_solo_trace.GateError(
                f"nsys session {NSYS_SESSION} already exists; shut it down first")

    def _write_manifest(self, extra: dict | None = None) -> Path | None:
        if self.diag_report is None:
            return None
        data = {
            "schema": 1,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "mode": "helper-wait-diagnostic",
            "stage": str(self.diag),
            "capture": bool(self.capture),
            "pins": self.diag_pins,
            "request": {"prompt_tokens": DIAG_PROMPT_TOKENS,
                        "completion_tokens": DIAG_COMPLETION_TOKENS,
                        "payload_sha256": DIAG_REQUEST_SHA},
            "nsys": {"version": NSYS_VERSION, "session": NSYS_SESSION,
                     "tree_roots": list(self.diag_roots)},
            "disk": dict(self.diag_disk,
                         capture_reserve_source="conservative, unmeasured"),
        }
        if extra:
            data.update(extra)
        path = self.diag_report / "manifest.json"
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        self.say(f"[diag] manifest -> {path}")
        return path

    def _record_tree(self):
        self.diag_roots = nsys_session_roots()
        if self.diag_roots:
            self.say(f"[diag] recorded nsys session roots {self.diag_roots}")

    def _start_capture(self):
        out = self.diag_report / "capture"
        argv = [str(self.diag / "D_capture_sequence.sh"),
                "--engine-log", str(self.engine_log()),
                "--engine-offset", str(self.diag_offset or 0),
                "--out", str(out)]
        self.say(f"[diag] capture: {' '.join(argv)}")
        log = open(self.diag_report / "capture-controller.log", "a")
        self.capture_proc = subprocess.Popen(argv, stdout=log, stderr=log,
                                             start_new_session=True)
        self.say(f"[diag] capture controller pid {self.capture_proc.pid}; the request "
                 "is issued only after the controller is watching")

    def _finish_capture(self) -> bool:
        """Bounded: the leg has ended, so the controller gets one short grace."""
        proc = self.capture_proc
        if proc is None:
            return True
        try:
            rc = proc.wait(timeout=CAPTURE_GRACE_S)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                rc = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = None
            self.say(f"[diag] capture controller still running {CAPTURE_GRACE_S}s after the "
                     "leg ended; stopped (the stop marker was never seen)")
        out = self.diag_report / "capture"
        rep = out / "helper-hw.nsys-rep"
        sql = out / "helper-hw.sqlite"
        if rc != 0 or not rep.is_file() or not sql.is_file():
            marker = self.diag_report / "capture-failed.txt"
            marker.write_text(f"controller rc={rc} nsys-rep={rep.is_file()} "
                              f"sqlite={sql.is_file()}\n", encoding="utf-8")
            self.say(f"[diag] capture incomplete (rc={rc}); see {marker}")
            return False
        argv = [sys.executable, str(self.diag / "E_summarize_capture.py"),
                "--engine-log", str(self.engine_log()),
                "--engine-offset", str(self.diag_offset or 0),
                "--layer-split", "30", "--nsys-sqlite", str(sql)]
        summary = self.diag_report / "summary.txt"
        done = subprocess.run(argv, capture_output=True, text=True)
        summary.write_text((done.stdout or "") + (done.stderr or ""), encoding="utf-8")
        text = summary.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"^records: (\d+)", text, re.MULTILINE)
        records = int(match.group(1)) if match else 0
        self.say(f"[diag] summary -> {summary} (records {records})")
        if done.returncode not in (0, 4) or records <= 0:
            self.say(f"[diag] summary exit {done.returncode}, records {records}: not usable")
            return False
        return True

    def _check_diagnostic_leg(self):
        leg_path = self.out / "records/A1/leg.json"
        if not leg_path.is_file():
            raise rb.StepError(4, f"the diagnostic replay wrote no {leg_path}")
        leg = read_solo_trace._read_json(leg_path)
        problems = []
        if leg.get("http_status") != 200:
            problems.append(f"http_status={leg.get('http_status')!r}")
        if leg.get("prompt_tokens") != DIAG_PROMPT_TOKENS:
            problems.append(f"prompt_tokens={leg.get('prompt_tokens')!r}")
        if leg.get("completion_tokens") != DIAG_COMPLETION_TOKENS:
            problems.append(f"completion_tokens={leg.get('completion_tokens')!r}")
        if leg.get("payload_sha256") != DIAG_REQUEST_SHA:
            problems.append(f"payload_sha256={leg.get('payload_sha256')!r}")
        if problems:
            raise rb.StepError(4, "the diagnostic replay is not the A1 request: "
                                  + ", ".join(problems))
        self.say("[diag] replay matches the A1 request (154734 prompt / 617 completion)")

    # ---------------------------------------------------------------- boot/verify
    def _assert_boot_env(self, diagnostic: bool):
        engine = self.window_engine() if diagnostic else rb.ENGINE
        pids = rb.resolve_serve_engines((engine,))
        if len(pids) != 1:
            raise rb.StepError(3 if diagnostic else 5,
                               f"expected one engine for {engine}, found {pids}")
        env = rb.proc_env(pids[0])
        if diagnostic:
            if env.get(DIAG_TRACE) not in ("1", "true", "TRUE"):
                raise rb.StepError(3, f"diagnostic engine has no {DIAG_TRACE}=1: "
                                      f"value={env.get(DIAG_TRACE)!r}")
            bad = [k for k in DIAG_BAD_EXTRA if k in env]
        else:
            bad = [k for k in DIAG_VARS if k in env]
        if bad:
            raise rb.StepError(5, f"engine environ carries {', '.join(bad)}")
        self.say(f"[diag] engine {pids[0]} environ: {DIAG_TRACE} "
                 f"{'=1' if diagnostic else 'absent'}; no override variables")

    def _assert_restore_pins(self):
        state = read_solo_trace._read_json(RESTORE_STATE) if RESTORE_STATE.is_file() else {}
        engine_pid = state.get("engine_pid")
        helper_pid = state.get("helper_pid")
        if not engine_pid or not Path(f"/proc/{engine_pid}").exists():
            raise rb.StepError(5, f"restore engine pid {engine_pid} is not alive")
        engine_exe = Path(os.readlink(f"/proc/{engine_pid}/exe")).resolve()
        helper_exe = Path(os.readlink(f"/proc/{helper_pid}/exe")).resolve() \
            if helper_pid and Path(f"/proc/{helper_pid}/exe").exists() else None
        errors = restore_pin_errors(read_solo_trace._sha256(engine_exe),
                                    read_solo_trace._sha256(helper_exe) if helper_exe else "missing",
                                    read_solo_trace._sha256(rb.CONFIG),
                                    rb.proc_env(engine_pid))
        if engine_exe != rb.ENGINE.resolve():
            errors.append(f"restore engine exe {engine_exe} != {rb.ENGINE.resolve()}")
        if errors:
            raise rb.StepError(5, "post-restore assertion failed: " + "; ".join(errors))
        self.say("[diag] restore verified: engine/helper/config pins, engine environ clean")
        self._write_manifest({"restore": {"engine_pid": engine_pid, "helper_pid": helper_pid,
                                          "verified": True}})

    def prepare_window(self):
        production = rb.CONFIG
        rb.CONFIG = ARM_CONFIG
        try:
            super().prepare_window()
        finally:
            rb.CONFIG = production

    def boot(self, traced, window=False):
        saved = os.environ.pop(DIAG_TRACE, None)
        try:
            if self.diag is not None and window:
                os.environ[DIAG_TRACE] = "1"
            try:
                start = solo.scoped_boot(self, super().boot, traced, window, self.mirror)
            except solo.MirrorError as e:
                raise rb.StepError(3 if traced else 5, f"solo-trace mirror: {e}") from None
            if self.execute:
                if self.diag is not None and window:
                    self._assert_boot_env(diagnostic=True)
                elif not window:
                    self._assert_boot_env(diagnostic=False)
            if self.diag is not None and window:
                self.diag_offset = start
                if self.execute:
                    self._record_tree()
            return start
        finally:
            if saved is None:
                os.environ.pop(DIAG_TRACE, None)
            else:
                os.environ[DIAG_TRACE] = saved

    def run_legs(self) -> int:
        # The controller is watching the engine log before the harness sends the
        # request, so the decode-start marker cannot be missed.
        if self.diag is not None and self.execute:
            self._write_manifest({"started": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            if self.capture:
                self._start_capture()
        captured = True
        try:
            rc = super().run_legs()
        finally:
            if self.diag is not None and self.execute and self.capture:
                captured = self._finish_capture()
        if rc == 0 and self.diag is not None and self.execute:
            self._check_diagnostic_leg()
            if not captured:
                raise rb.StepError(4, "the helper-wait capture did not complete")
        return rc

    def stop_pair(self, engines=None):
        # Sweep before the restore boot: the recorded session tree only, never a
        # process name, so a same-named production helper started by the restore
        # is out of scope.  Runs in the rollback path's finally as well.
        try:
            super().stop_pair(engines=engines)
        finally:
            if self.diag is not None and self.execute:
                pids = tree_from_roots(self.diag_roots)
                if pids:
                    self.say(f"[diag] teardown: recorded session tree {pids}")
                    survivors = signal_pids(pids)
                    if survivors:
                        self.say(f"[diag] teardown survivors after KILL: {survivors}")
                else:
                    self.say("[diag] teardown: no recorded session process")

    def verify_normal_boot(self, log_start):
        super().verify_normal_boot(log_start)
        if self.diag is not None and self.execute:
            self._assert_restore_pins()


def main() -> int:
    global ARM_CONFIG
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit("usage: run_arm.py <arm-config.json> ...")
    ARM_CONFIG = Path(sys.argv.pop(1)).resolve()
    ArmRunbook.mirror, ArmRunbook.parity, ArmRunbook.diag, ArmRunbook.capture = \
        _take_selector_args(sys.argv)
    rb.Runbook = ArmRunbook
    return rb.main()


if __name__ == "__main__":
    sys.exit(main())
