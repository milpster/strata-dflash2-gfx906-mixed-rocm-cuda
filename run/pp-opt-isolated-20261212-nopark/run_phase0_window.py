#!/usr/bin/env python3
"""Window runbook for the Phase 0 prompt-cache trace window (operator-scheduled).

Boots the LIVE CHAMPION binary with STRATA_DISK_BEST_TRACE=1, runs the Phase 0 legs,
then restores the normal boot (same binary, trace unset).  No engine build.  The
pin-fill script is deliberately not used.

Target (measured):
  engine   /mnt/srcds/Strata/run/candidate-pin-20261210-elide-devbuf/rpcw-hip/strata
           sha256 54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126
  launcher /mnt/srcds/Strata/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
           (the same launcher the live supervisor runs; pair_supervisor passes
           os.environ to it, and serve/server.py child_env starts from os.environ,
           so one export arms the engine; the launcher's env -u list does not strip
           STRATA_DISK_BEST_TRACE - m3 trace protocol 2026-12-07)
  config   /mnt/srcds/Strata/prod-config-20261210-elide-devbuf.json
  log      /mnt/srcds/Strata/logs/engine-prod-champion-20261129.log
  cache    /mnt/srcds/Strata/run/prod-staged-fix-cache

Steps, each printed as its command and its observed result:
  1 stop pair_supervisor (state-file pid), stop the server and serve/server.py,
    remove the config's stale sockets, confirm :8009 free
  1b run the pack/flag sanity probe (non-gating; the real parity check is STEP 5):
    it records its result and cannot block longer than PROBE_TIMEOUT_S (900 s)
    because a pre-boot one-shot cannot carry --serve, the layer split, the helper
    sockets or the full prod environment
  2 boot the champion with STRATA_DISK_BEST_TRACE=1, verify /health ready, verify
    the engine pid's /proc exe sha and that its environ holds the trace switch
  3 run the Phase 0 legs (phase0_window.py; exit 7 = trace gate failed)
  4 restore the normal boot (same binary+config, trace unset): stop BOTH the
    window engine and any surviving champion engine, assert no --serve engine,
    :8009 free and /health silent, then boot and verify ready and that the new
    engine pid's environ does not hold the trace switch
  5 cross-build parity comparison: run the same four requests (A0,R2-1,R2-2,R2b)
    on the champion arm through the armed config (live prod cache, untraced),
    then compare both arms request by request.  The same-build control is two
    runs of one build, never champion-vs-window.  --champion-source recorded
    refuses a recorded run whose exe is not the champion pin.  A comparison
    failure exits 10 and leaves the restored prod boot up.

--execute is required to touch anything; the default is a dry run that performs
read-only preflight only and prints the exact command sequence.
Exit codes: 0 ok; 2 preflight; 3 traced boot; 4 legs; 5 restore; 6 trace gate;
10 cross-build comparison failed (prod left up unless the supervisor is non-serving);
11 hardware health precondition FAIL; 12 hardware health precondition SUSPECT
(the legs are not evidence; the champion boot is still restored).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path("/mnt/srcds/Strata")
WORKTREE = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "run/candidate-pin-20261210-elide-devbuf/rpcw-hip/strata"
BIN_DIR = ENGINE.parents[1]
LAUNCHER = ROOT / "launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh"
CONFIG = ROOT / "prod-config-20261210-elide-devbuf.json"
STATE = ROOT / "run/prod-swift15-f16kv-mixed-supervisor.json"
LOG = ROOT / "logs/engine-prod-champion-20261129.log"
HARNESS = Path(__file__).with_name("phase0_window.py")
ENGINE_SHA = "54af717a24a0353758252c25ff43c5555fff05c26062f84daae73875f8cd8126"
# --- custom rocBLAS runtime contract (operator-verified prod parity) ----------
# The measured baseline loads this 4.1.0 build through this exact search path; a
# leg that maps any other librocblas is not comparable and is refused.
CUSTOM_ROCBLAS_LIB_DIRS = ("/home/srcds/rocm-gfx906-xnack/lib", "/opt/rocm-6.1.0/lib")
CUSTOM_ROCBLAS_LD_LIBRARY_PATH = ":".join(CUSTOM_ROCBLAS_LIB_DIRS)
CUSTOM_ROCBLAS_SO = "/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1"
BAD_ROCBLAS_SO = ("/opt/rocm-6.4.4/lib/librocblas.so.4",
                  "/opt/rocm-6.1.0/lib/librocblas.so.4.1.60100")
# Distinct rung: the window engine did not load the prod custom rocBLAS.
EXIT_ROCBLAS_GATE = 8
# Window boot vs restore: the window may run a different binary; the restore is
# ALWAYS the champion pin and ENGINE_SHA (verify_normal_boot relies on it).
CHAMPION_BIN = BIN_DIR
CHAMPION_SHA = ENGINE_SHA
CHAMPION_HELPER = BIN_DIR / "rpcw-cuda/strata-expert-helper"
PARITY_SCRIPT = ROOT / "bench/fault-va/parity_two_binaries_temp0.sh"
PARITY_TOKENS = ROOT / "bench/fault-va/out/parity-tokens-ids.txt"
PARITY_MODEL_FLAGS = (
    "--native", "--native-dense-gguf", "--ple-gguf", "--spec", "--prefill",
    "--expert-profile", "--expert-cache",
)

# Cross-build parity comparison.  The same four requests are run twice: once on
# the window arm (isolated cache, trace on) and once on the champion arm (live
# prod cache, untraced).  Each R2 leg is replayed so the same build runs the same
# prompt twice; that pair is the same-build control, never champion-vs-window.
COMPARE_LEGS = ("A0", "R2-1", "R2-2", "R2b")
COMPARE_REPEAT = 2
# Harness exit codes and the rung each one comes from, so a diagnostic replay
# refuses with the failing rung named instead of a bare "legs exited N".
HARNESS_RUNG = {
    4: "engine stopped answering or an HTTP leg failed",
    5: "temperature-0 parity failed",
    7: "trace gate failed: no [disk-best] line",
    8: "trace attribution failed (skipped legs, unmatched trace, or W2 gate)",
    9: "capacity stop",
    11: "hardware health precondition FAIL: the legs are not evidence",
    12: "hardware health precondition SUSPECT: the legs are not evidence",
}
# The health rungs keep their own codes through this runner, never the generic
# legs-exit 4, so a caller can tell a sick card from a failed leg.
HARNESS_HEALTH_EXITS = (11, 12)
# A harness that still applies the plan drop minimum returns 3 for a one-leg
# diagnostic; the current harness relaxes it under --diagnostic-replay and returns
# 0.  Accepting 3 is defensive only and cannot mask a real failure rung.
DIAGNOSTIC_EXPECTED_RC = 3
SPEED_A0_S = 171.4
SPEED_REUSE_S = 12.7
REUSE_TOKENS = 75954
SPEED_R2B_S = 200.0
PROBE_TIMEOUT_S = 900.0
TOKEN_FLOOR = 32
LENGTH_DELTA_FRAC = 0.15
DIVERGENCE_SLACK = 8
COMPARISON_SCHEMA = "conv-cache-window-comparison/1"
DEVIATION_WINDOW_CACHE = (
    "window cache deliberate-isolation: the window arm writes a derived "
    "--conversation-cache-dir under the record dir; the champion arm uses the live "
    "prod cache")
DEVIATION_WINDOW_TRACE = (
    "window trace deliberate-diagnostic: STRATA_DISK_BEST_TRACE=1 on the window arm "
    "only; the champion arm runs untraced")
DEVIATION_EXE = (
    "exe build-under-test: the window arm runs the build under test and the champion "
    "arm runs the champion pin; the exe is the only intended binary deviation")
COMPARISON_CLASSES = (
    "http_non200", "prompt_id_sha_missing", "prompt_id_sha_mismatch", "empty_answer",
    "token_floor_32", "a0_not_fresh", "stall_a0", "reuse_trace_missing",
    "reuse_value_mismatch", "stall_reuse", "missing_same_build_control",
    "length_delta_over_32_or_15pct", "divergence_earlier_than_control",
    "delta_over_control_plus_8", "stall_r2b", "missing_trace", "champion_arm_failed",
)
SERVER = ROOT / "run/port0218-server/serve/server.py"
# Opt-in isolated server.py the window boot runs (--server-py).  None means the
# production server above; main() sets it and resolve_servers/stop_pair match it
# so the window pair is stopped even though its path differs from production.
WINDOW_SERVER: Path | None = None
STOP_PROD = ROOT / "stop-prod.sh"
HEALTH = "http://127.0.0.1:8009/health"
TRACE = "STRATA_DISK_BEST_TRACE"
TRACE_VALUE = "1"
# Engine switches whose value the leg record must prove.  Some of them print
# nothing at all, so the captured environment is the only evidence that a
# flags-on leg actually ran the flags-on path.
ENGINE_FLAGS_VARS = ("STRATA_PROMPT_STAGE_MEMO", "STRATA_PROMPT_STAGE_MEMO_MIB",
                     "STRATA_CPU_BATCH_WORKER", "STRATA_DRAFT_COMMIT_OVERLAP")
ENGINE_FLAGS_EMPTY_REFUSAL = ("refusing leg: engine environment capture returned "
                              "empty, so the engine-flag record would be unproven")

# Both AMD cards must be proven idle, not merely port-free, before any engine
# start.  The driver's idle overhead is tens of MiB per card (measured ~10.5 MiB),
# while a producer or helper that survived the stop holds hundreds of MiB and
# normally multiple GiB (production holds 17.13 of 17.16 GB).  512 MiB cleanly
# separates an idle card from a survivor.  There is deliberately no CLI override:
# a window must never accept a busy card.
GPU_FREE_VRAM_LIMIT_MIB = 512
# Processes that belong to the strata stack.  Only their open device handles are
# blockers; the desktop session's handles are reported and ignored.
GPU_STACK_MARKERS = ("strata", "serve/server.py", "pair_supervisor")
GPU_SMI = ("rocm-smi", "--showmeminfo", "vram", "--csv")


class StepError(RuntimeError):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def q(path: Path | str) -> str:
    return shlex.quote(str(path))


def proc_cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[:-1]
    except OSError:
        return []
    return [x.decode("utf-8", "replace") for x in raw]


def proc_env(pid: int) -> dict[str, str]:
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return {}
    out = {}
    for item in raw:
        if b"=" in item:
            k, v = item.split(b"=", 1)
            out[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
    return out


def parse_rocblas_maps(text: str) -> list[str]:
    """Every librocblas mapping path in /proc/<pid>/maps, in file order."""
    paths = []
    for line in text.splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6 and "librocblas.so" in parts[5]:
            paths.append(parts[5].removesuffix(" (deleted)"))
    return paths


def rocblas_gate_problem(paths: list[str]) -> str | None:
    """The boot-gate verdict for the librocblas mappings a live engine holds."""
    bad = [p for p in paths if p in BAD_ROCBLAS_SO]
    if CUSTOM_ROCBLAS_SO not in paths:
        return (f"engine maps no {CUSTOM_ROCBLAS_SO}; mapped {paths or 'none'}"
                + (f"; forbidden {bad}" if bad else ""))
    if bad:
        return f"engine also maps a forbidden rocBLAS {bad}"
    return None


def force_custom_rocblas(cfg: dict) -> None:
    """Pin the window engine's LD_LIBRARY_PATH to the prod custom rocBLAS pair.

    child_env() copies os.environ and then appends cfg["lib_dirs"] to any
    inherited LD_LIBRARY_PATH, so the literal string needs the value set and
    lib_dirs cleared.  The arm config's lib_dirs is the same pair.
    """
    cfg.setdefault("env", {})["LD_LIBRARY_PATH"] = CUSTOM_ROCBLAS_LD_LIBRARY_PATH
    cfg["lib_dirs"] = []


def engine_flags_from_env(env: dict[str, str], code: int) -> dict[str, str | None]:
    """The four engine switches from a live proc_env() read.

    proc_env() must be read while the engine pid is alive.  An empty result is a
    failed capture, not four absent flags, so it refuses instead of producing a
    record that looks like a clean flags-off leg.
    """
    if not env:
        raise StepError(code, ENGINE_FLAGS_EMPTY_REFUSAL)
    return {k: env.get(k) for k in ENGINE_FLAGS_VARS}


def engine_pid(expected: Path | None = None) -> int | None:
    """The --serve engine whose resolved exe is the expected engine (default: pin)."""
    want = (expected or ENGINE).resolve()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        cmd = proc_cmdline(pid)
        if not cmd or "--serve" not in cmd:
            continue
        try:
            exe = Path(os.readlink(f"/proc/{pid}/exe")).resolve()
        except OSError:
            continue
        if exe == want or cmd[0] == str(expected or ENGINE):
            return pid
    return None


def pids_matching(needles: tuple[str, ...]) -> list[int]:
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        cmd = " ".join(proc_cmdline(pid))
        if any(n in cmd for n in needles):
            found.append(pid)
    return found


def resolve_supervisor() -> tuple[int | None, str]:
    """Supervisor pid from its state file, verified by cmdline; scan as fallback."""
    state_pid = None
    try:
        state_pid = json.loads(STATE.read_text(encoding="utf-8")).get("supervisor_pid")
    except (OSError, ValueError):
        pass
    if state_pid and Path(f"/proc/{state_pid}").exists():
        cmd = " ".join(proc_cmdline(int(state_pid)))
        if "pair_supervisor.py" in cmd:
            return int(state_pid), "state file"
        return None, f"state pid {state_pid} is not pair_supervisor.py (recycled); refusing it"
    for pid in pids_matching(("pair_supervisor.py",)):
        if "pair_supervisor.py" in " ".join(proc_cmdline(pid)):
            return pid, "cmdline"
    return None, "absent"


def supervisor_state(state_path: Path) -> str | None:
    """The supervisor's state value, or None when its state file is unreadable."""
    try:
        return json.loads(state_path.read_text(encoding="utf-8")).get("state")
    except (OSError, ValueError):
        return None


def should_rearm_restore(state_path: Path, execute: bool) -> bool:
    """True when STEP 5 may have left a non-serving supervisor behind."""
    if not execute:
        return False
    return supervisor_state(state_path) in ("recovering", "backoff", "failed")


def server_needles() -> tuple[str, ...]:
    """Server paths a running server may have: production plus the isolated copy."""
    return tuple(str(p) for p in (SERVER, WINDOW_SERVER) if p is not None)


def resolve_servers() -> list[int]:
    """serve/server.py pids from the state file plus a cmdline scan, all verified."""
    need = server_needles()
    found: list[int] = []
    try:
        state_pid = json.loads(STATE.read_text(encoding="utf-8")).get("server_pid")
    except (OSError, ValueError):
        state_pid = None
    if state_pid and Path(f"/proc/{state_pid}").exists():
        cmd = " ".join(proc_cmdline(int(state_pid)))
        if any(n in cmd for n in need):
            found.append(int(state_pid))
    for pid in pids_matching(need):
        if any(n in " ".join(proc_cmdline(pid)) for n in need) and pid not in found:
            found.append(pid)
    return found


def resolve_serve_engines(engines: tuple[Path, ...]) -> list[int]:
    """--serve engine pids whose resolved exe or argv0 is any of the given paths."""
    wants = {e.resolve() for e in engines}
    argv0 = {str(e) for e in engines} | {str(e.resolve()) for e in engines}
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        cmd = proc_cmdline(pid)
        if not cmd or "--serve" not in cmd:
            continue
        try:
            exe = Path(os.readlink(f"/proc/{pid}/exe")).resolve()
        except OSError:
            continue
        if exe in wants or cmd[0] in argv0:
            found.append(pid)
    return found


def resolve_engines(expected: Path | None = None) -> list[int]:
    """Engine pids whose resolved exe is the expected engine and --serve is present."""
    return resolve_serve_engines((expected or ENGINE,))


def proc_cmdline_at(entry: Path) -> str:
    """The cmdline of a /proc entry directory, joined for display."""
    try:
        raw = (entry / "cmdline").read_bytes().split(b"\0")
    except OSError:
        return ""
    return " ".join(x.decode("utf-8", "replace") for x in raw if x)


def proc_ppid(entry: Path) -> int | None:
    """The PPid from a /proc entry's status file, or None when unreadable."""
    try:
        text = (entry / "status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("PPid:"):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def gpu_holders(proc_root: Path = Path("/proc")) -> list[tuple[int, str]]:
    """Pids holding an open /dev/kfd or /dev/nvidia* handle, with their cmdlines.

    The handle, not the process name, is the evidence: a process cannot allocate
    GPU memory without one, whatever it is called.
    """
    holders: list[tuple[int, str]] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fds = list((entry / "fd").iterdir())
        except OSError:
            continue
        held = False
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target.startswith(("/dev/kfd", "/dev/nvidia")):
                held = True
                break
        if held:
            holders.append((int(entry.name), proc_cmdline_at(entry)))
    holders.sort(key=lambda item: item[0])
    return holders


def parse_vram_used_mib(text: str) -> dict[str, float]:
    """Used VRAM in MiB per card from rocm-smi --showmeminfo vram --csv.

    The CSV columns are card,total bytes,used bytes; cards 2+ do not carry the
    model and are not part of the two-card boot.
    """
    used: dict[str, float] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or parts[0] not in ("card0", "card1"):
            continue
        try:
            used[parts[0]] = int(float(parts[2])) / (1024 * 1024)
        except ValueError:
            continue
    return used


def stop_survivors(server_pids: set[int], proc_root: Path = Path("/proc")) -> dict[str, list[str]]:
    """Processes that outlived the stop: serve-server children and strata-vision.

    strata-vision starts its own session as a child of serve/server.py, so it
    survives the server kill and keeps VRAM; the PPid catches any other child.
    """
    survivors: dict[str, list[str]] = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        cmd = proc_cmdline_at(entry)
        if "strata-vision" in cmd:
            survivors.setdefault("strata-vision", []).append(f"{pid} {cmd[:200]}".strip())
        elif proc_ppid(entry) in server_pids:
            survivors.setdefault("serve-server-child", []).append(f"{pid} {cmd[:200]}".strip())
    return survivors


def http_status(url: str, timeout: float = 5) -> int:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return 0


def expand_legs(spec: str) -> list[str]:
    """Expand NAME<n>..<m> and NAME<n>..NAME<m> into explicit leg names.

    A token without '..' is kept as-is.  The start must end in a number; the end
    may be a bare number or a name ending in a number with the same prefix.
    """
    out: list[str] = []
    for token in (t.strip() for t in spec.split(",") if t.strip()):
        if ".." not in token:
            out.append(token)
            continue
        left, right = token.split("..", 1)
        m = re.match(r"^(.*?)(\d+)$", left)
        if not m:
            raise ValueError(f"range start {left!r} has no numeric suffix")
        prefix, start = m.group(1), int(m.group(2))
        if right.isdigit():
            end = int(right)
        else:
            rm = re.match(r"^(.*?)(\d+)$", right)
            if not rm or rm.group(1) != prefix:
                raise ValueError(f"range ends disagree: {left!r}..{right!r}")
            end = int(rm.group(2))
        if end < start:
            raise ValueError(f"empty range {token!r}")
        out.extend(f"{prefix}{n}" for n in range(start, end + 1))
    return out


def cache_dir_arg(cfg: dict) -> str:
    """Read --conversation-cache-dir from either the separate or the = form."""
    args = cfg.get("args") or []
    for i, a in enumerate(args):
        if a == "--conversation-cache-dir" and i + 1 < len(args):
            return args[i + 1]
        if a.startswith("--conversation-cache-dir="):
            return a.split("=", 1)[1]
    return ""


def with_window_cache(cfg: dict, cache: str) -> dict:
    """Return a copy of the serve config with --conversation-cache-dir set to cache.

    Every other argument is preserved.  Both flag forms are handled; a config with
    no cache flag gets one appended.
    """
    cfg = dict(cfg)
    args = list(cfg.get("args") or [])
    replaced = False
    for i, a in enumerate(args):
        if a == "--conversation-cache-dir" and i + 1 < len(args):
            args[i + 1] = cache
            replaced = True
        elif a.startswith("--conversation-cache-dir="):
            args[i] = "--conversation-cache-dir=" + cache
            replaced = True
    if not replaced:
        args += ["--conversation-cache-dir", cache]
    cfg["args"] = args
    return cfg



# --- six-run campaign disk arithmetic -----------------------------------
# ONE source for the measured disk model.  The merged run_arm.py's
# six_run_disk_budget may import these names from this module instead of carrying
# a second copy.  The campaign is six clean windows with no single entry point:
# an explicit named pre-step checks the full peak before the first run, and every
# run then checks its own incremental budget at preflight.
#
# Byte counts are the measured archive projections, 2026-12-10:
#   S  : run/loop-window-20261210/alias-1/{records,window-cache}
#   A1 : run/loop-window-20261210/window-gate-4/{records,window-cache}
# GiB is always derived from these bytes below; no rounded GiB literal is a
# budget input.  The six planned capture sets (run records) sum to ~15.0 GiB,
# ~2.5 GiB each, matching Oracle's measurement.
RUN_DISK_BYTES = {
    "S": {"records": 2_309_894_820, "window_cache": 2_394_026_824},
    "A1": {"records": 3_437_987_102, "window_cache": 3_606_275_628},
}
# Planned composition: four S runs and two A1 runs.  CAMPAIGN_RUNS is the
# campaign size; the worst case is all six runs taking the larger A1 shape.
PLANNED_RUNS = (("S", 4), ("A1", 2))
CAMPAIGN_RUNS = 6
DISK_FLOOR_GIB = 20.0
PARK_FILES = 4
# 6.6 is the A1 per-run total measured plus margin (its byte projection is
# 6.56 GiB); 8.0 is an explicitly unmeasured reserve.  Neither is a park
# rotation margin: the park is a step-0 snapshot that does not rotate during a
# run.  Any copy-time uncertainty is measured separately and labelled drift.
COPY_TERM_GIB = 6.6
CAPTURE_RESERVE_GIB = 8.0
GIB = 1 << 30


def run_shape_gib(shape: str, kind: str) -> float:
    """GiB for one leg shape's run records or window cache, derived from bytes."""
    return RUN_DISK_BYTES[shape][kind] / GIB


def run_total_gib(shape: str) -> float:
    """GiB for one leg shape: run records plus window cache."""
    return sum(run_shape_gib(shape, kind) for kind in ("records", "window_cache"))


def capture_sets_gib(composition=PLANNED_RUNS) -> float:
    """Run records for a composition; six planned sum to ~15.0 GiB (~2.5 each)."""
    return sum(count * run_shape_gib(shape, "records")
               for shape, count in composition)


def finished_window_caches_gib(composition=PLANNED_RUNS) -> float:
    """All six planned window caches, from the per-leg shapes (never two)."""
    return sum(count * run_shape_gib(shape, "window_cache")
               for shape, count in composition)


def campaign_disk_figures(park_gib: float,
                          composition=PLANNED_RUNS) -> dict:
    """The four settled campaign figures for one measured park term.

    planned    = floor + park + every planned run's records + window cache
    worst      = the same when all six runs take the larger A1 shape
    removal    = planned plus one retry (A1 records + cache) and its second park,
                 assuming the between-runs park-copy removal has run
    no_removal = worst with a park copy kept for all six runs
    """
    planned = (DISK_FLOOR_GIB + park_gib + capture_sets_gib(composition)
               + finished_window_caches_gib(composition))
    worst = (DISK_FLOOR_GIB + park_gib
             + CAMPAIGN_RUNS * run_total_gib("A1"))
    retry = run_total_gib("A1") + park_gib
    removal = planned + retry
    no_removal = worst + (CAMPAIGN_RUNS - 1) * park_gib
    return {"planned_gib": round(planned, 2),
            "worst_case_gib": round(worst, 2),
            "retry_gib": round(retry, 2),
            "removal_gib": round(removal, 2),
            "no_removal_gib": round(no_removal, 2)}


class MeasurementError(Exception):
    """A disk-budget input could not be measured; the gates fail closed."""


def park_term(cache: Path | None, count: int = PARK_FILES) -> tuple[float, int, float]:
    """The newest .sess files the window park copies, plus copy-drift size.

    The third value is the largest counted .sess: it is measure-to-copy drift,
    not a rotation margin (the park is a step-0 snapshot and does not rotate
    during a run).  An unreadable .sess is a named measurement error, never a
    traceback.
    """
    if cache is None or not cache.is_dir():
        return 0.0, 0, 0.0
    try:
        files = sorted(cache.glob("*.sess"), key=lambda p: p.stat().st_mtime,
                       reverse=True)[:count]
        sizes = [p.stat().st_size for p in files]
    except OSError as e:
        raise MeasurementError(
            f"cannot measure the production cache {cache}: {e}") from None
    return (sum(sizes) / (1 << 30), len(files),
            max(sizes) / (1 << 30) if sizes else 0.0)


def dir_gib(path: Path) -> float:
    total = 0
    for entry in path.rglob("*"):
        try:
            if entry.is_file():
                total += entry.stat().st_size
        except OSError:
            continue
    return total / (1 << 30)


def present_window_caches_gib(out_root: Path,
                              current_out: Path | None = None) -> tuple[float, int]:
    """Window caches already on disk under the run parent, still counted.

    The run's own cache is excluded: on a re-run it exists already but is not a
    finished run's copy, and counting it would double-charge the same directory.
    """
    if not out_root.is_dir():
        return 0.0, 0
    dirs = [d for d in out_root.glob("*/window-cache")
            if d.is_dir() and (current_out is None
                               or d.parent.resolve() != current_out.resolve())]
    return sum(dir_gib(d) for d in dirs), len(dirs)


def _measurement_error(cache: Path | None, free: float | None) -> str:
    """Fail-closed measurement: an unreadable free space or park cache refuses."""
    if free is None:
        return f"cannot measure free space under {ROOT}"
    if cache is None or not cache.is_dir():
        return f"the production conversation cache is missing: {cache}"
    return ""


def is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def source_config_problem(cfg: dict, eng: Path, source: Path) -> str:
    """The config that will boot must name the engine --window-bin selects.

    A diagnostic never boots an arm config; it builds its own probe config with
    exe = the probe binary and records the arm config's exe as provenance.  A
    mismatch therefore always refuses here; there is no mode bypass and no empty
    return for a different exe.
    """
    exe = cfg.get("exe")
    if not exe:
        return ""
    try:
        got = Path(exe).resolve()
    except OSError:
        got = Path(exe)
    if got == eng.resolve():
        return ""
    return (f"{source} names exe {exe} but --window-bin selects {eng}; "
            "refusing before boot rather than silently overwriting the config")


def diagnostic_probe_config(cfg: dict, eng: Path) -> dict:
    """A diagnostic's own boot config: the arm config with exe = --window-bin.

    A diagnostic never boots the arm config, so its probe config is what
    source_config_problem() must see; the arm config's exe is provenance only.
    """
    return dict(cfg, exe=str(eng))


def diagnostic_log_problem(log: str, out: Path) -> str:
    """A diagnostic boot's derived log must stay inside its own run directory."""
    if not log:
        return ""
    if not is_within(Path(log), out):
        return (f"the derived diagnostic log {log} is not inside the run out dir {out}; "
                "refusing before boot so a diagnostic cannot append to an arm log")
    return ""


def parse_vram_mib(text: str) -> dict[str, dict[str, float]]:
    """Total, used and free VRAM in MiB per card from rocm-smi --showmeminfo vram --csv.

    The CSV columns are card,total bytes,used bytes; cards 2+ do not carry the
    model and are not part of the two-card boot.
    """
    cards: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or parts[0] not in ("card0", "card1"):
            continue
        try:
            total = int(float(parts[1])) / (1024 * 1024)
            used = int(float(parts[2])) / (1024 * 1024)
        except ValueError:
            continue
        cards[parts[0]] = {"total_mib": round(total, 2), "used_mib": round(used, 2),
                           "free_mib": round(total - used, 2)}
    return cards


def parse_prefill_chunk(text: str) -> dict | None:
    """The last 'prompt chunk <requested> -> <used> tokens' line, if any."""
    matches = re.findall(r"prompt chunk\s+(\d+)\s+->\s+(\d+)\s+tokens", text)
    if not matches:
        return None
    requested, used = matches[-1]
    return {"requested": int(requested), "used": int(used)}


def prefill_chunk_count(prompt_tokens: set[int], chunk: int | None) -> dict:
    """Chunk count from a single recorded prompt length, or why it is absent."""
    if chunk is None:
        return {"value": None, "reason": "no prefill chunk size in the boot log"}
    if not prompt_tokens:
        return {"value": None, "reason": "no prompt length recorded in records/run.json"}
    if len(prompt_tokens) != 1:
        return {"value": None,
                "reason": f"{len(prompt_tokens)} distinct prompt lengths; "
                          "a single chunk count is not defined"}
    prompt = next(iter(prompt_tokens))
    return {"value": (prompt + chunk - 1) // chunk, "prompt_tokens": prompt,
            "chunk_tokens": chunk, "reason": ""}


def arm_boot_geometry(records: Path) -> dict:
    """One arm's recorded boot geometry, or {} when it was not recorded.

    Reuses the structure record_boot_geometry() writes: run.json's
    boot_geometry, then the derived window config, then the boot log's clamp
    line.  Absence is recorded as absence and never refuses a comparison.
    """
    records = Path(records)
    for path in (records / "run.json", records.parent / "window-config.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        geometry = data.get("boot_geometry")
        if isinstance(geometry, dict) and geometry:
            return geometry
    log = records / "boot" / "current-boot.log"
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    parsed = parse_prefill_chunk(text)
    if parsed is None:
        return {}
    return {"prefill": {"requested_tokens": parsed["requested"],
                        "used_tokens": parsed["used"],
                        "source": str(log)}}


def wait_copy_chunk_confounders(window_geo: dict, champion_geo: dict) -> dict:
    """Record a prefill-chunk-size difference on the wait/copy comparison.

    This is a confounder only: it never fails a gate, changes the result or
    aborts the run.  A missing measurement is recorded as a note, not a refusal.
    """
    window_chunk = (window_geo.get("prefill") or {}).get("used_tokens")
    champion_chunk = (champion_geo.get("prefill") or {}).get("used_tokens")
    confounders = []
    notes = []
    if window_chunk is None or champion_chunk is None:
        missing = [role for role, value in (("window", window_chunk),
                                            ("champion", champion_chunk))
                   if value is None]
        notes.append("prefill chunk size not recorded for " + ", ".join(missing))
    elif window_chunk != champion_chunk:
        confounders.append({
            "name": "prefill_chunk_size",
            "window_tokens": window_chunk,
            "champion_tokens": champion_chunk,
            "note": ("the arms prefill in different chunk sizes, so their wait/copy "
                     "timings are not directly comparable on chunking"),
            "refusal": False,
        })
    return {"what": "R2 wait/copy timings across the two arms",
            "window_chunk_tokens": window_chunk,
            "champion_chunk_tokens": champion_chunk,
            "chunk_size_difference": bool(confounders),
            "confounders": confounders,
            "notes": notes,
            "refusal": False}


def campaign_disk_budget(cache: Path | None, free: float | None) -> dict:
    error = _measurement_error(cache, free)
    if error:
        return {"error": error, "free_gib": None if free is None else round(free, 2)}
    try:
        park, count, drift = park_term(cache)
    except MeasurementError as e:
        return {"error": str(e), "free_gib": round(free, 2)}
    figures = campaign_disk_figures(park)
    return {"free_gib": round(free, 2), "floor_gib": DISK_FLOOR_GIB,
            "park_gib": round(park, 2), "park_files": count,
            "park_dir": str(cache),
            # The park does not rotate during a run; this is measured
            # measure-to-copy drift, never a rotation margin and never charged
            # to the campaign peak.
            "copy_drift_gib": round(drift, 2),
            "runs": CAMPAIGN_RUNS, "planned_runs": dict(PLANNED_RUNS),
            "capture_sets_gib": round(capture_sets_gib(), 2),
            "window_caches_gib": round(finished_window_caches_gib(), 2),
            "run_totals_gib": {shape: round(run_total_gib(shape), 2)
                               for shape in RUN_DISK_BYTES},
            "planned_gib": figures["planned_gib"],
            "worst_case_gib": figures["worst_case_gib"],
            "retry_gib": figures["retry_gib"],
            "removal_gib": figures["removal_gib"],
            "no_removal_gib": figures["no_removal_gib"],
            "need_gib": figures["removal_gib"]}


def campaign_disk_refusal(budget: dict) -> str:
    if budget.get("error"):
        return (f"{budget['error']}; the six-run campaign peak cannot be measured, "
                "refusing rather than proceeding on a stale number")
    if budget["free_gib"] >= budget["need_gib"]:
        return ""
    return (f"free space {budget['free_gib']:.1f} GiB is below the six-run campaign "
            f"peak {budget['need_gib']:.2f} GiB: {budget['floor_gib']:.0f} GiB floor + "
            f"park {budget['park_gib']:.2f} GiB ({budget['park_files']} newest .sess in "
            f"{budget['park_dir']}) + {budget['planned_gib']:.2f} GiB planned run "
            f"records and window caches + one retry allowance "
            f"{budget['retry_gib']:.2f} GiB (a failed run's records, cache and park "
            f"copy are never deleted). The no-removal path is "
            f"{budget['no_removal_gib']:.2f} GiB; this gate deletes nothing, so free "
            f"space elsewhere (or move the campaign) before the first run.")


def incremental_disk_budget(cache: Path | None, out_root: Path | None,
                            free: float | None,
                            current_out: Path | None = None) -> dict:
    error = _measurement_error(cache, free)
    if error:
        return {"error": error, "free_gib": None if free is None else round(free, 2)}
    try:
        park, count, drift = park_term(cache)
    except MeasurementError as e:
        return {"error": str(e), "free_gib": round(free, 2)}
    window, dirs = (present_window_caches_gib(out_root, current_out)
                    if out_root else (0.0, 0))
    need = (DISK_FLOOR_GIB + park + drift + COPY_TERM_GIB + CAPTURE_RESERVE_GIB
            + window)
    return {"free_gib": round(free, 2), "floor_gib": DISK_FLOOR_GIB,
            "park_gib": round(park, 2), "park_files": count,
            "park_dir": str(cache),
            # Measure-to-copy drift from the largest counted .sess, not a
            # rotation margin: the park is a step-0 snapshot.
            "copy_drift_gib": round(drift, 2),
            "copy_gib": COPY_TERM_GIB, "capture_gib": CAPTURE_RESERVE_GIB,
            "window_caches_gib": round(window, 2), "window_cache_dirs": dirs,
            "need_gib": round(need, 2)}


def incremental_disk_refusal(budget: dict) -> str:
    if budget.get("error"):
        return (f"{budget['error']}; this run's disk budget cannot be measured, "
                "refusing rather than proceeding on a stale number")
    if budget["free_gib"] >= budget["need_gib"]:
        return ""
    shortfall = budget["need_gib"] - budget["free_gib"]
    return (f"this run is short {shortfall:.2f} GiB: free {budget['free_gib']:.1f} GiB "
            f"below the run's need {budget['need_gib']:.2f} GiB "
            f"({budget['floor_gib']:.0f} floor + park {budget['park_gib']:.2f} "
            f"({budget['park_files']} newest .sess in {budget['park_dir']}) + copy "
            f"drift {budget['copy_drift_gib']:.2f} + copy {budget['copy_gib']:.1f} "
            f"+ capture reserve {budget['capture_gib']:.1f} + "
            f"{budget['window_caches_gib']:.2f} window caches actually present "
            f"({budget['window_cache_dirs']} dirs)). This gate deletes nothing, so "
            f"a finished run's window cache/park copy is still counted; free space "
            f"elsewhere (or move this run) before it starts.")


def config_pack_arg(cfg: dict) -> str:
    """Read --pack from the config args (both forms); empty when absent."""
    args = cfg.get("args") or []
    for i, a in enumerate(args):
        if a == "--pack" and i + 1 < len(args):
            return args[i + 1]
        if a.startswith("--pack="):
            return a.split("=", 1)[1]
    return ""


def parity_model_args(cfg: dict) -> list[str]:
    """The model-selection args the parity script forwards, in config order."""
    args = cfg.get("args") or []
    out: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        flag = next((f for f in PARITY_MODEL_FLAGS
                     if a == f or a.startswith(f + "=")), "")
        if not flag:
            i += 1
            continue
        if a == flag:
            if i + 1 >= len(args):
                raise StepError(2, f"{flag} has no value in {CONFIG}")
            out += [flag, args[i + 1]]
            i += 2
        else:
            out += [flag, a.split("=", 1)[1]]
            i += 1
    return out


def divergence_chars(a: str, b: str) -> tuple[int, bool]:
    """First differing character index in two full answer texts.

    Returns (index, identical).  Identical texts report their full length and
    identical=True.  Divergence is recorded in characters because the split engine
    refuses logprobs and token ids are unavailable.  When one text is a prefix of
    the other, the index is the shorter length.
    """
    if a == b:
        return len(a), True
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, False
    return min(len(a), len(b)), False


def prompt_reuse_reported(lines: list[str], value: int | None = None) -> bool:
    """True if a prompt line reports '= <value> reused' (value None: any positive)."""
    for line in lines or []:
        m = re.search(r"strata serve: prompt \d+ tokens = (\d+) reused", line)
        if not m:
            continue
        if value is None:
            if int(m.group(1)) > 0:
                return True
        elif int(m.group(1)) == value:
            return True
    return False


class Runbook:
    def __init__(self, execute: bool, out: Path, legs: str = "", repeat: int = 3,
                 window_bin: Path = BIN_DIR, window_sha: str = ENGINE_SHA,
                 parity_gate: bool = True, parity_script: Path = PARITY_SCRIPT,
                 window_args: list[str] | None = None, no_gpu_smi: bool = False,
                 token_log: Path | None = None, server_py: Path | None = None):
        self.execute = execute
        self.out = out
        # Opt-in raw "T <id>" sidecar.  When set, the window boot runs the
        # isolated server.py with STRATA_LOG_TOKENS=<path> and the harness reads
        # each leg's byte range.  Absent by default.
        self.token_log = token_log
        # Opt-in isolated server.py the window boot runs (via STRATA_PROD_WORK).
        # Never the production file; the restore boot unsets the override.
        self.server_py = server_py
        # Per-arm engine env overrides merged into the derived window config's
        # "env" (e.g. STRATA_PREFILL_ATOMICS, STRATA_LOOP_CHUNK_TOK).  Empty by
        # default; the runner's --arm-env/--arm-env-file (via run_arm.py) fills it.
        self.env_overrides: dict[str, str] = {}
        # Opt-in isolation switch: when set, no rocm-smi / amd-smi / GPU sysfs read
        # runs.  Every PID, /proc, :8009, socket, /health and SHA256 gate stays
        # enforced; only the VRAM subprocess reads are skipped.
        self.no_gpu_smi = no_gpu_smi
        self.window_cache = out / "window-cache"
        self.legs = legs
        self.repeat = repeat
        self.window_bin = window_bin
        self.window_sha = window_sha
        self.parity_gate_enabled = parity_gate
        self.parity_script = parity_script
        self.window_args = list(window_args or [])
        self.champion_source = "live"
        self.champion_run = None
        self.champion_sha = ENGINE_SHA
        self.champion_arm_rc = 0
        self.comparison_text = ""
        self.parity_probe: dict = {}
        # Opt-in diagnostic replay: the harness plan minimums do not decide the
        # exit, and harness exit 3 is the expected one-leg drop-gate outcome.
        self.diagnostic_replay = False
        # Engine-side geometry recorded per boot: free VRAM before allocation, the
        # prefill chunk size the engine actually used, and the derived chunk count.
        self.boot_geometry: dict = {}
        # The four engine switches read from the window boot pid while it is alive.
        self.engine_flags_env: dict[str, str | None] | None = None
        # The window boot's engine pid, captured by verify_engine() and forwarded
        # to the harness so the leg memory sampler tracks the right process.
        self.engine_pid: int | None = None
        self.started_at = time.time()
        self.lines: list[str] = []

    def say(self, text: str = "") -> None:
        print(text, flush=True)
        self.lines.append(text)

    def cmd(self, label: str, argv: list[str] | str, timeout: float | None = None) -> tuple[int, str]:
        text = argv if isinstance(argv, str) else " ".join(shlex.quote(a) for a in argv)
        self.say(f"[{label}] $ {text}")
        if not self.execute:
            self.say("[dry-run] not executed")
            return 0, ""
        try:
            p = subprocess.run(argv, shell=isinstance(argv, str), capture_output=True,
                               text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            self.say(f"[{label}] TIMEOUT after {timeout}s")
            return 124, ""
        out = (p.stdout or "").strip()
        err = (p.stderr or "").strip()
        if out:
            # The tool prints its stop notice before the long report, so keep the
            # head and the tail; re-append any "!!" stop line that fell into the
            # discarded middle.
            shown = (out if len(out) <= 8000
                     else out[:4000] + "\n...\n" + out[-4000:])
            shown_lines = set(shown.splitlines())
            missed = [ln for ln in out.splitlines()
                      if ln.startswith("!!") and ln not in shown_lines]
            if missed:
                shown += "\n" + "\n".join(missed)
            self.say(f"[{label}] rc={p.returncode} stdout: {shown}")
        if err:
            self.say(f"[{label}] rc={p.returncode} stderr: {err[-1200:]}")
        if not out and not err:
            self.say(f"[{label}] rc={p.returncode}")
        return p.returncode, out + ("\n" + err if err else "")

    # ---------------------------------------------------------------- window
    def window_engine(self) -> Path:
        """The engine under --window-bin: rpcw-hip/strata, else a flat strata."""
        for rel in ("rpcw-hip/strata", "strata"):
            cand = self.window_bin / rel
            if cand.is_file():
                return cand
        raise StepError(2, f"no window engine under {self.window_bin} "
                           "(expected rpcw-hip/strata or strata)")

    def window_config(self) -> Path:
        return self.out / "window-config.json"

    def prepare_window(self) -> None:
        """Make --window-bin launcher-shaped and derive config exe=window engine.

        The launcher resolves the engine from the config exe and the helper from
        STRATA_PROD_BIN/rpcw-cuda.  The champion pin already has that layout; a
        flat staged dir gets rpcw-hip/strata -> ../strata and a helper symlink.
        Never writes into the champion pin.
        """
        eng = self.window_engine()
        hip = self.window_bin / "rpcw-hip/strata"
        helper = self.window_bin / "rpcw-cuda/strata-expert-helper"
        actions = []
        if not hip.exists() and eng.parent == self.window_bin:
            actions.append(("symlink", hip, "../strata"))
        if not helper.exists():
            actions.append(("symlink", helper, str(CHAMPION_HELPER)))
        actions.append(("config", self.window_config(), str(eng)))
        for kind, path, target in actions:
            self.say(f"[window] {kind} {path} -> {target}")
            if not self.execute:
                self.say("[dry-run] not executed")
                continue
            if kind == "symlink":
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.symlink_to(target)
            else:
                cache = str(self.window_cache)
                try:
                    cfg = with_window_cache(
                        json.loads(CONFIG.read_text(encoding="utf-8")), cache)
                except (OSError, ValueError) as e:
                    raise StepError(2, f"cannot read config {CONFIG}: {e}")
                if self.diagnostic_replay:
                    # A diagnostic boots its own probe config, never the arm
                    # config.  Record the arm config's exe as provenance and
                    # check the probe config (exe = --window-bin) below.
                    source_exe = cfg.get("exe")
                    cfg = diagnostic_probe_config(cfg, eng)
                    self.boot_geometry["source_config_exe"] = source_exe or ""
                    self.say(f"[window] diagnostic probe exe {eng}; source config "
                             f"named {source_exe or '<none>'} (recorded)")
                problem = source_config_problem(cfg, eng, CONFIG)
                if problem:
                    raise StepError(2, problem)
                source_log = str(cfg.get("log") or "")
                cfg["exe"] = target
                if self.diagnostic_replay and not is_within(Path(source_log), self.out):
                    # A diagnostic boot gets its own log, never an arm's log.
                    derived_log = self.out / "evidence" / "engine.log"
                    derived_log.parent.mkdir(parents=True, exist_ok=True)
                    cfg["log"] = str(derived_log)
                    self.say(f"[window] diagnostic log {derived_log} "
                             f"(not the source config's {source_log or '<none>'})")
                if self.diagnostic_replay:
                    problem = diagnostic_log_problem(str(cfg.get("log") or ""), self.out)
                    if problem:
                        raise StepError(2, problem)
                if self.window_args:
                    cfg["args"] = list(cfg.get("args") or []) + list(self.window_args)
                    self.say(f"[window] extra args {' '.join(self.window_args)}")
                if self.env_overrides:
                    # Per-arm engine env, merged last so it wins over the arm
                    # config's own env.  This is window-boot only: the restore
                    # path keeps the production CONFIG and its env untouched.
                    cfg.setdefault("env", {}).update(self.env_overrides)
                    self.say("[window] env overrides "
                             + " ".join(f"{k}={v}" for k, v in self.env_overrides.items()))
                if not getattr(self, "allow_blas_override", False):
                    force_custom_rocblas(cfg)
                    self.say(f"[window] LD_LIBRARY_PATH {CUSTOM_ROCBLAS_LD_LIBRARY_PATH} "
                             "(custom rocBLAS 4.1.0; lib_dirs cleared)")
                else:
                    self.say("[window] --allow-blas-override: config env/lib_dirs left "
                             "as given (diagnostic only)")
                if self.token_log is not None:
                    # The isolated server opens this sidecar at boot (boot() passes
                    # STRATA_LOG_TOKENS on the window boot only).  Create it first;
                    # the derived config's engine env does not carry the hook.
                    self.token_log.parent.mkdir(parents=True, exist_ok=True)
                    self.token_log.touch(exist_ok=True)
                    self.say(f"[window] token log {self.token_log} (server env at boot)")
                self.window_cache.mkdir(parents=True, exist_ok=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
                self.say(f"[window] cache dir {cache}")
        if self.execute:
            derived = json.loads(self.window_config().read_text(encoding="utf-8"))
            if derived.get("exe") != str(eng):
                raise StepError(2, f"derived window config exe {derived.get('exe')} != {eng}")
            if self.window_args and (list(derived.get("args") or [])
                                     [-len(self.window_args):] != list(self.window_args)):
                raise StepError(2, "derived window config does not end with the "
                                   "--window-arg values")
            if not getattr(self, "allow_blas_override", False):
                derived_ld = (derived.get("env") or {}).get("LD_LIBRARY_PATH")
                if derived_ld != CUSTOM_ROCBLAS_LD_LIBRARY_PATH:
                    raise StepError(2, "derived window config LD_LIBRARY_PATH "
                                       f"{derived_ld!r} != "
                                       f"{CUSTOM_ROCBLAS_LD_LIBRARY_PATH}")
                if derived.get("lib_dirs"):
                    raise StepError(2, "derived window config keeps lib_dirs "
                                       f"{derived['lib_dirs']}; the exact env string "
                                       "requires it empty")
                for key in derived.get("env_unset") or []:
                    if key in (derived.get("env") or {}):
                        raise StepError(2, "derived window config both sets and "
                                           f"unsets {key}; env_unset must be disjoint")

    # ---------------------------------------------------------------- preflight
    def campaign_disk_precheck(self) -> dict:
        """Named campaign pre-step: refuse the six-run campaign before the first run.

        Computes the full campaign peak at preflight from the measured park term,
        the planned run shapes and one retry allowance.  The no-removal path is
        reported separately; neither gate deletes anything and a refusal points at
        free space elsewhere, never at deleting finished copies.
        """
        budget = campaign_disk_budget(self.cache_dir(), self._free_gib())
        if budget.get("error"):
            self.say(f"[campaign] {budget['error']}")
        else:
            self.say(f"[campaign] six-run peak {budget['need_gib']:.2f} GiB, free "
                     f"{budget['free_gib']:.1f} GiB: {budget['floor_gib']:.0f} floor + "
                     f"park {budget['park_gib']:.2f} + "
                     f"{budget['capture_sets_gib']:.2f} capture sets + "
                     f"{budget['window_caches_gib']:.2f} window caches + retry "
                     f"{budget['retry_gib']:.2f}; planned "
                     f"{budget['planned_gib']:.2f}, worst case "
                     f"{budget['worst_case_gib']:.2f}, no-removal "
                     f"{budget['no_removal_gib']:.2f}; copy drift "
                     f"{budget['copy_drift_gib']:.2f} not charged")
        problem = campaign_disk_refusal(budget)
        if problem:
            raise StepError(2, "[campaign] " + problem)
        self.say("[campaign] the campaign fits; each run's preflight then checks the "
                 "incremental budget")
        return budget

    def _free_gib(self) -> float | None:
        try:
            st = os.statvfs(ROOT)
        except OSError:
            return None
        return st.f_bavail * st.f_frsize / (1 << 30)

    def preflight(self) -> dict:
        info: dict = {}
        actual = sha256_file(ENGINE)
        info["engine_sha"] = actual
        self.say(f"engine  {ENGINE}")
        self.say(f"        sha256 {actual}")
        if actual != ENGINE_SHA:
            raise StepError(2, f"engine sha mismatch: {actual} != {ENGINE_SHA}")
        win = self.window_engine()
        win_sha = sha256_file(win)
        info["window_engine"] = str(win)
        info["window_sha"] = win_sha
        self.say(f"window  {win}")
        self.say(f"        sha256 {win_sha}")
        if win_sha != self.window_sha:
            raise StepError(2, f"window engine sha mismatch: {win_sha} != {self.window_sha}")
        try:
            cfg_sha = sha256_file(CONFIG)
            cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise StepError(2, f"cannot read config {CONFIG}: {e}")
        self.say(f"config  {CONFIG} sha256 {cfg_sha}")
        try:
            state = json.loads(STATE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        info["state"] = state
        self.say(f"supervisor pid={state.get('supervisor_pid')} "
                 f"server pid={state.get('server_pid')} engine pid={state.get('engine_pid')}")
        pack = config_pack_arg(cfg)
        info["pack"] = pack
        if not pack:
            raise StepError(2, f"--pack not found in the config args: {CONFIG}")
        if not Path(pack).is_dir():
            raise StepError(2, f"--pack {pack} is not an existing directory")
        try:
            parity_model_args(cfg)
        except StepError as e:
            raise StepError(2, f"parity probe model args: {e}")
        self.say(f"pack    {pack}")
        info["sockets"] = [cfg.get("expert_helper_socket"), cfg.get("expert_helper_socket2")]
        free = self._free_gib()
        info["free_gib"] = free
        if free is None:
            self.say(f"free    cannot measure under {ROOT}")
        else:
            self.say(f"free    {free:.1f} GiB under {ROOT} "
                     f"(capture floor 15 GiB; keep >=20 GiB before the window)")
        budget = incremental_disk_budget(self.cache_dir(), self.out.parent, free,
                                         self.out)
        info["disk_budget"] = budget
        if budget.get("error"):
            self.say(f"[disk] {budget['error']}")
        else:
            self.say(f"[disk] one-run budget {budget['need_gib']:.2f} GiB, free "
                     f"{budget['free_gib']:.1f} GiB: {budget['floor_gib']:.0f} floor + "
                     f"park {budget['park_gib']:.2f} + copy drift "
                     f"{budget['copy_drift_gib']:.2f} + copy "
                     f"{budget['copy_gib']:.1f} + capture reserve "
                     f"{budget['capture_gib']:.1f}")
        if self.execute:
            problem = incremental_disk_refusal(budget)
            if problem:
                raise StepError(2, problem)
        port_cmd = ["ss", "-H", "-ltn", "sport = :8009"]
        if self.execute:
            _, out = self.cmd("port", port_cmd)
        else:
            self.say(f"[port] $ ss -H -ltn {shlex.quote('sport = :8009')}")
            out = subprocess.run(port_cmd, capture_output=True, text=True).stdout
            self.say(f"[port] observed: {out.strip() or '(empty)'}")
        info["port_busy"] = bool(out.strip())
        self.say(f"[port] {'BUSY' if info['port_busy'] else 'free'}")
        info["legs"] = ""
        if self.legs:
            try:
                expanded = expand_legs(self.legs)
            except ValueError as e:
                raise StepError(2, f"--legs {self.legs!r}: {e}")
            info["legs"] = ",".join(expanded)
            w2 = [n for n in expanded
                  if n in ("A0", "C1", "R2b") or re.match(r"^R2-\d+$", n)]
            if w2 and "A0" not in expanded:
                raise StepError(2, f"--legs {self.legs!r}: W2 legs selected without "
                                   "A0; A0 parks the generation R2/C1/R2b bind to")
            self.say(f"[legs] {self.legs} -> {info['legs']}")
            argv = [sys.executable, str(HARNESS), "--dry-run",
                    "--legs", info["legs"]]
            proc = subprocess.run(argv, capture_output=True, text=True)
            if proc.returncode != 0:
                tail = (proc.stdout + proc.stderr).strip().splitlines()[-8:]
                raise StepError(2, "leg filter dry run failed: " + " | ".join(tail))
            self.say("[legs] filter validated by phase0_window.py --dry-run")
        info["window_cache"] = str(self.window_cache)
        if not self.execute:
            self.say(f"[window-cache] [dry-run] would require an empty dir at "
                     f"{self.window_cache}")
        else:
            self.window_cache.mkdir(parents=True, exist_ok=True)
            sess = sorted(self.window_cache.glob("*.sess"))
            if sess:
                raise StepError(2, f"window cache {self.window_cache} already contains "
                                   f"{len(sess)} .sess file(s); W2 must start empty")
            self.say(f"[window-cache] {self.window_cache} exists and has no *.sess")
        return info

    # ---------------------------------------------------------------- park
    def cache_dir(self) -> Path | None:
        value = cache_dir_arg(json.loads(CONFIG.read_text(encoding="utf-8")))
        return Path(value) if value else None

    def engine_log(self) -> Path:
        return Path(json.loads(CONFIG.read_text(encoding="utf-8")).get("log") or "")

    def window_log(self) -> Path:
        """The log the derived window config actually writes.

        The adapter swaps the module CONFIG to the arm config only inside
        prepare_window(), so engine_log() is not necessarily the file the window
        boot writes.  Read the derived config, falling back to the source log in
        a dry run where no derived config exists yet.
        """
        try:
            cfg = json.loads(self.window_config().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self.engine_log()
        return Path(cfg.get("log") or self.engine_log())

    def snapshot_cache(self) -> None:
        """Byte-copy the newest parked .sess files BEFORE anything is stopped.

        Never a hard link: the engine refuses and deletes any cache file with
        nlink != 1, so a link of a parked generation corrupts the tier and destroys
        the generation at the next scan.  shutil.copyfile leaves nlink=1 on both
        sides; source and destination sha256 are both recorded.
        """
        cdir = self.cache_dir()
        dest = self.out / "pre-window-park"
        self.say(f"[park] cache dir {cdir or '(none in config)'}; byte copies -> {dest}")
        if cdir is None or not cdir.is_dir():
            self.say("[park] no usable --conversation-cache-dir; nothing to snapshot")
            return
        sess = sorted(cdir.glob("*.sess"), key=lambda f: f.stat().st_mtime, reverse=True)[:4]
        if not sess:
            self.say(f"[park] no .sess file in {cdir}")
            return
        if not self.execute:
            for f in sess:
                self.say(f"[dry-run] $ cp --reflink=auto {f} {dest / f.name}   # before any stop")
            return
        dest.mkdir(parents=True, exist_ok=True)
        rows = []
        for f in sess:
            d = dest / f.name
            if d.exists():
                d.unlink()
            r = subprocess.run(["cp", "--reflink=auto", str(f), str(d)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise StepError(2, f"cp --reflink=auto failed for {f}: {r.stderr.strip()[:200]}")
            st = f.stat()
            if st.st_nlink != 1 or d.stat().st_nlink != 1:
                raise StepError(2, f"copy nlink != 1 for {f}: source {st.st_nlink} "
                                   f"dest {d.stat().st_nlink}")
            rows.append({"source": str(f), "copy": str(d), "inode": st.st_ino,
                         "bytes": st.st_size, "source_nlink": st.st_nlink,
                         "dest_nlink": d.stat().st_nlink,
                         "sha256": sha256_file(f), "dest_sha256": sha256_file(d)})
            self.say(f"[park] copy {d.name} inode={st.st_ino} bytes={st.st_size} "
                     f"nlink={st.st_nlink}/{d.stat().st_nlink} "
                     f"sha256={rows[-1]['sha256'][:16]}")
        (self.out / "pre-window-park.json").write_text(json.dumps(rows, indent=1),
                                                       encoding="utf-8")

    # ---------------------------------------------------------------- stop
    def signal_verified(self, pid: int, expected: str, label: str, sig: str = "TERM") -> bool:
        """Signal one pid only after its live cmdline matches the expected program."""
        if not Path(f"/proc/{pid}").exists():
            self.say(f"[{label}] pid {pid} already gone; not signalling")
            return False
        cmd = " ".join(proc_cmdline(pid))
        if expected not in cmd:
            raise StepError(3, f"refusing to signal pid {pid}: cmdline does not match "
                               f"{expected!r}: {cmd[:300]}")
        self.say(f"[{label}] verified pid {pid} cmdline contains {expected}")
        self.cmd(label, ["kill", f"-{sig}", str(pid)])
        return True

    def wait_gone(self, pid: int, seconds: float) -> bool:
        deadline = time.time() + seconds
        while time.time() < deadline and Path(f"/proc/{pid}").exists():
            time.sleep(1)
        gone = not Path(f"/proc/{pid}").exists()
        self.say(f"[stop] pid {pid} gone={gone} after <= {seconds:.0f}s")
        return gone

    def assert_gpus_free(self, code: int, proc_root: Path = Path("/proc"),
                         rocm=None) -> None:
        """Prove both AMD cards are idle before any engine start.

        A survivor (for example strata-vision) keeps /dev/kfd open and holds VRAM
        after the port is free, so the port and /health checks cannot see it.  The
        check fails closed on a failed or partial rocm-smi read, or a card at/over
        GPU_FREE_VRAM_LIMIT_MIB.  Only handles held by the strata stack itself are
        blockers; the desktop session (gnome-shell, nvtop, steamwebhelper) keeps
        its own device handles open all day at about 10 MiB and is reported, not
        treated as a survivor.  The VRAM limit still catches anything that really
        occupies a card, whatever its name.
        """
        holders = gpu_holders(proc_root)
        problems: list[str] = []
        stack_holders = [(pid, cmd) for pid, cmd in holders
                         if any(marker in cmd for marker in GPU_STACK_MARKERS)]
        other_holders = [(pid, cmd) for pid, cmd in holders
                         if (pid, cmd) not in stack_holders]
        if stack_holders:
            problems.append("strata handles still open: " + "; ".join(
                f"pid {pid} ({cmd[:200] or 'cmdline unreadable'})"
                for pid, cmd in stack_holders))
        if self.no_gpu_smi:
            # Isolation switch: the rocm-smi subprocess read is skipped entirely.
            # The /proc handle scan above still proves no strata process holds a
            # device; only the MiB-based VRAM cross-check is unavailable.
            if problems:
                raise StepError(code, "a strata process still holds a GPU device "
                               "handle before an engine start: " + "; ".join(problems)
                               + " [--no-gpu-smi: no rocm-smi VRAM read]")
            self.say(f"[gpu-free] --no-gpu-smi: no rocm-smi read; strata holders "
                     f"{len(stack_holders)} (blockers=0), "
                     + "".join(f"ignored non-strata holder pid {pid}"
                               for pid, _ in other_holders))
            return
        run_rocm = rocm or (lambda: self.cmd("gpu-vram", GPU_SMI))
        rc, text = run_rocm()
        used = parse_vram_used_mib(text)
        if rc != 0:
            problems.append(f"rocm-smi --showmeminfo vram --csv exited {rc}")
        for card in ("card0", "card1"):
            if card not in used:
                problems.append(f"no VRAM reading for {card}")
            elif used[card] >= GPU_FREE_VRAM_LIMIT_MIB:
                problems.append(f"{card} holds {int(used[card])} MiB used "
                                f"(limit {GPU_FREE_VRAM_LIMIT_MIB} MiB)")
        cards = ", ".join(f"{card} {int(used[card])} MiB used"
                          for card in ("card0", "card1") if card in used)
        if problems:
            raise StepError(code, "both cards are not free before an engine start: "
                           + "; ".join(problems) + f" [{cards or 'no card read'}]")
        others = ("".join(f"; ignored non-strata holder pid {pid}"
                           for pid, _ in other_holders))
        self.say(f"[gpu-free] strata holders {len(stack_holders)}, card0 "
                 f"{int(used['card0'])} MiB used, card1 {int(used['card1'])} MiB used"
                 + others)

    def stop_pair(self, engines: tuple[Path, ...] | None = None) -> None:
        """Stop the supervisor, servers and every --serve engine in the target set.

        The target is explicit because a STEP 1 failure can leave the champion
        engine alive with no window engine ever booted; the restore must stop
        both rather than only the window engine.
        """
        targets = engines or (ENGINE,)
        sup, sup_src = resolve_supervisor()
        servers = resolve_servers()
        engine_pids = resolve_serve_engines(targets)
        self.say(f"[stop] resolved supervisor={sup or 'none'} ({sup_src}), "
                 f"servers={servers or 'none'}, engines={engine_pids or 'none'} "
                 f"(targets: {', '.join(str(e) for e in targets)})")
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        if not self.execute:
            self.say("[dry-run] (pids were resolved now from state files/cmdlines; every "
                     "kill is re-verified immediately before signalling)")
            if sup:
                self.say(f"[dry-run] $ kill -TERM {sup}   # verified pair_supervisor.py")
            self.say("[dry-run] supervisor first, wait for it to exit; the lock file is "
                     "never removed while a supervisor holds it")
            for pid in servers:
                self.say(f"[dry-run] $ kill -TERM {pid}   # verified serve/server.py")
            for pid in engine_pids:
                self.say(f"[dry-run] $ kill -TERM {pid}   # verified --serve engine")
            self.say("[dry-run] $ kill -TERM <helper pids>   # verified strata-expert-helper")
            for key in ("expert_helper_socket", "expert_helper_socket2"):
                if cfg.get(key):
                    self.say(f"[dry-run] $ rm -f {cfg[key]}")
            self.say("[dry-run] $ ss -H -ltn 'sport = :8009'  (must be empty)")
            if self.no_gpu_smi:
                self.say("[dry-run] --no-gpu-smi: rocm-smi VRAM read skipped "
                         "(the /proc device-handle scan still runs)")
            else:
                self.say("[dry-run] $ rocm-smi --showmeminfo vram --csv  "
                         "(card0 and card1 must be under 512 MiB used)")
            self.say("[dry-run] stop sequence not executed")
            return
        # order: supervisor first, verified, and wait for it to exit
        if sup is None:
            self.say(f"[stop] supervisor already gone ({sup_src}); not signalling an unknown pid")
        else:
            self.signal_verified(sup, "pair_supervisor.py", "stop-supervisor", "TERM")
            if not self.wait_gone(sup, 90):
                self.signal_verified(sup, "pair_supervisor.py", "kill-supervisor", "KILL")
                if not self.wait_gone(sup, 15):
                    raise StepError(3, f"supervisor pid {sup} did not exit after KILL")
        # then the server and the engine, re-resolved after the supervisor exited
        for pid in resolve_servers():
            cmd = " ".join(proc_cmdline(pid))
            needle = next((n for n in server_needles() if n in cmd), str(SERVER))
            self.signal_verified(pid, needle, f"stop-server-{pid}", "TERM")
        for pid in resolve_serve_engines(targets):
            cmd = proc_cmdline(pid)
            needle = cmd[0] if cmd else str(targets[0])
            self.signal_verified(pid, needle, f"stop-engine-{pid}", "TERM")
        # helpers are children of the engine/server; the supervisor is gone, so
        # nothing can respawn.  Each pid is verified by cmdline before its signal.
        for pid in pids_matching(("strata-expert-helper",)):
            self.signal_verified(pid, "strata-expert-helper", f"stop-helper-{pid}", "TERM")
        deadline = time.time() + 30
        while time.time() < deadline:
            if not resolve_supervisor()[0] and not resolve_servers() and not resolve_serve_engines(targets):
                break
            time.sleep(2)
        remaining = {"supervisor": resolve_supervisor(),
                     "servers": resolve_servers(), "engines": resolve_serve_engines(targets)}
        survivors = stop_survivors(set(servers))
        if (remaining["supervisor"][0] or remaining["servers"] or remaining["engines"]
                or survivors):
            raise StepError(3, "processes remain or the supervisor respawned after stop "
                               f"(reported, not looped): {remaining}; survivors: {survivors}")
        self.say("[stop] no supervisor, serve/server.py or pinned engine remains")
        for key in ("expert_helper_socket", "expert_helper_socket2"):
            if cfg.get(key):
                self.cmd("rm-socket", ["rm", "-f", cfg[key]])
        _, out = self.cmd("port-check", ["ss", "-H", "-ltn", "sport = :8009"])
        if out.strip():
            raise StepError(3, f":8009 is still listening: {out.strip()}")
        if http_status(HEALTH, 3) != 0:
            raise StepError(3, "port 8009 still answers after stop")
        self.assert_gpus_free(3)
        self.say("[stop] :8009 is free, nothing answers, both cards free")

    def restore_engines(self) -> tuple[Path, ...]:
        """Every engine exe the restore must stop: the champion pin and the window engine.

        A STEP 1 stop failure can leave the champion engine alive before any
        window engine exists, so the restore cannot target only the window engine.
        """
        exes = [ENGINE]
        try:
            win = self.window_engine()
        except StepError:
            win = None
        if win is not None and win.resolve() not in {e.resolve() for e in exes}:
            exes.append(win)
        return tuple(exes)

    def assert_restore_preconditions(self, engines: tuple[Path, ...]) -> None:
        """Prove nothing still serves before the normal restore boot.

        Booting a second champion engine over a surviving one leaves an orphan
        holding VRAM, and verify_normal_boot cannot see it.  Run this after every
        restore stop and before every boot(traced=False).
        """
        if not self.execute:
            self.say("[restore-precheck] [dry-run] would assert no --serve engine, "
                     ":8009 free, /health silent and both cards free before the normal boot")
            return
        remaining = {str(exe): resolve_serve_engines((exe,)) for exe in engines}
        live = {name: pids for name, pids in remaining.items() if pids}
        if live:
            raise StepError(5, f"engines still serve before the restore boot: {live}")
        _, out = self.cmd("restore-port-check", ["ss", "-H", "-ltn", "sport = :8009"])
        if out.strip():
            raise StepError(5, f":8009 still listens before the restore boot: {out.strip()}")
        status = http_status(HEALTH, 3)
        if status != 0:
            raise StepError(5, f"/health still answers {status} before the restore boot")
        self.assert_gpus_free(5)
        self.say("[restore-precheck] no --serve engine, :8009 free, /health silent, "
                 "both cards free")

    # ---------------------------------------------------------------- geometry
    def capture_boot_vram(self) -> dict:
        """Record free VRAM per card before the window engine allocates.

        Uses the rocm-smi invocation the runbook already runs for the free-GPU
        assertion; the reading is informational and never refuses a boot.
        """
        tool = " ".join(GPU_SMI)
        at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if self.no_gpu_smi:
            # Isolation switch: no rocm-smi read.  The reading is informational
            # only, so it is recorded absent rather than refusing the boot.
            self.boot_geometry["vram"] = {"tool": tool, "at": at, "cards": {},
                                          "note": "--no-gpu-smi: read skipped"}
            self.say(f"[boot-geometry] --no-gpu-smi: free VRAM not read at {at}")
            return self.boot_geometry
        if not self.execute:
            self.boot_geometry["vram"] = {"tool": tool, "at": at, "cards": {},
                                          "note": "dry run"}
            self.say(f"[boot-geometry] [dry-run] would record free VRAM from {tool} at {at}")
            return self.boot_geometry
        rc, out = self.cmd("boot-vram", list(GPU_SMI))
        cards = parse_vram_mib(out) if rc == 0 else {}
        self.boot_geometry["vram"] = {"tool": tool, "at": at, "exit": rc,
                                      "raw": out.strip(), "cards": cards}
        if cards:
            self.say("[boot-geometry] free VRAM at " + at + ": "
                     + ", ".join(f"{card} {v['free_mib']:.0f} MiB"
                                 for card, v in cards.items()))
        else:
            self.say(f"[boot-geometry] no VRAM reading from {tool} (exit {rc}); "
                     "recorded absent")
        return self.boot_geometry

    def record_prefill_geometry(self, log_start: int) -> dict:
        """Parse the prefill chunk size the engine actually used from the boot log."""
        log = self.window_log()
        text = ""
        try:
            size = log.stat().st_size
            if size > log_start:
                text = log.open("rb").read()[log_start:size].decode("utf-8", "replace")
        except OSError as e:
            self.say(f"[boot-geometry] cannot read the boot log {log}: {e}")
        parsed = parse_prefill_chunk(text)
        if parsed is None:
            self.boot_geometry["prefill"] = {
                "requested_tokens": None, "used_tokens": None,
                "source": f"{log} at offset {log_start}",
                "reason": "no 'prompt chunk N -> M tokens' line in the boot log"}
            self.say("[boot-geometry] no prefill chunk line in the boot log; "
                     "recorded absent")
        else:
            self.boot_geometry["prefill"] = {
                "requested_tokens": parsed["requested"],
                "used_tokens": parsed["used"],
                "source": f"{log} at offset {log_start}"}
            self.say(f"[boot-geometry] prefill chunk {parsed['requested']} -> "
                     f"{parsed['used']} tokens (from the boot log)")
        return self.boot_geometry

    def record_boot_geometry(self) -> None:
        """Extend the per-run record and the window config with boot geometry.

        Both files already exist; this writes the same structure into them rather
        than creating a parallel record.  records/run.json is the harness's
        per-run record; window-config.json keeps it for readers that only see the
        derived config.
        """
        if not self.boot_geometry:
            return
        chunk = (self.boot_geometry.get("prefill") or {}).get("used_tokens")
        run_path = self.out / "records" / "run.json"
        run = None
        try:
            run = json.loads(run_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        prompt_tokens: set[int] = set()
        if isinstance(run, dict):
            prompt_tokens = {r["prompt_tokens"] for r in (run.get("records") or [])
                             if isinstance(r.get("prompt_tokens"), int)}
        self.boot_geometry["chunk_count"] = prefill_chunk_count(prompt_tokens, chunk)
        if isinstance(run, dict):
            try:
                run["boot_geometry"] = self.boot_geometry
                run_path.write_text(json.dumps(run, indent=1), encoding="utf-8")
                self.say(f"[boot-geometry] recorded in {run_path}")
            except OSError as e:
                self.say(f"[boot-geometry] cannot write {run_path}: {e}; "
                         "not recorded there")
        path = self.window_config()
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
            cfg["boot_geometry"] = self.boot_geometry
            path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        except (OSError, ValueError) as e:
            self.say(f"[boot-geometry] cannot write {path}: {e}; not recorded there")
            return
        self.say(f"[boot-geometry] recorded in {path}")

    # ---------------------------------------------------------------- boot
    def boot(self, traced: bool, window: bool = False) -> int:
        bin_dir = self.window_bin if window else BIN_DIR
        config = self.window_config() if window else CONFIG
        env = {"STRATA_PROD_BIN": str(bin_dir), "STRATA_PROD_CONFIG": str(config)}
        if window and self.server_py is not None:
            # Run the isolated server.py from the round root.  STRATA_PROD_WORK
            # makes the launcher run $WORK/serve/server.py instead of the
            # production WORK tree; STRATA_LOG_TOKENS turns on its token hook.
            env["STRATA_PROD_WORK"] = str(self.server_py.parent.parent)
            if self.token_log is not None:
                env["STRATA_LOG_TOKENS"] = str(self.token_log)
        unset = [] if traced else [TRACE]
        if not window:
            # A restore boot is production again: never inherit an isolated work
            # root or the token sidecar from this process.
            unset += ["STRATA_PROD_WORK", "STRATA_LOG_TOKENS"]
        prefix = ("env " + " ".join(f"-u {u}" for u in unset)) if unset else ""
        assignments = " ".join(f"{k}={q(v)}" for k, v in env.items())
        if traced:
            assignments = f"{TRACE}={TRACE_VALUE} " + assignments
        label = "boot-window" if window else ("boot-traced" if traced else "boot-normal")
        log = self.out / (("boot-window.log" if window else "boot-traced.log")
                          if traced else "boot-normal.log")
        command = (f"cd {q(ROOT)} && {prefix + ' ' if prefix else ''}{assignments} "
                   f"setsid nohup {q(LAUNCHER)} > {q(log)} 2>&1 & echo $!")
        self.say(f"[{label}] $ {command}")
        # The window boot writes the derived config's log, not necessarily the
        # module CONFIG's log the adapter restores after prepare_window().
        log_path = self.window_log() if window else self.engine_log()
        log_start = log_path.stat().st_size if log_path.exists() else 0
        self.say(f"[{label}] engine log {log_path} offset {log_start}")
        if not self.execute:
            self.say("[dry-run] not executed")
            return log_start
        self.out.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(command, shell=True, capture_output=True, text=True)
        if p.returncode != 0:
            raise StepError(3 if traced else 5, f"launcher start failed: {p.stderr[-400:]}")
        self.say(f"[{label}] launcher pid {p.stdout.strip()}")
        deadline = time.time() + 900
        last = 0
        while time.time() < deadline:
            status = http_status(HEALTH)
            if status == 200:
                self.say(f"[{label}] /health 200")
                return log_start
            if log.exists():
                tail = log.read_text(encoding="utf-8", errors="replace")[-4000:]
                if "REFUSING" in tail or "Missing executable" in tail:
                    raise StepError(3 if traced else 5, f"launcher refused: {tail[-600:]}")
            if time.time() - last > 30:
                self.say(f"[boot] waiting for /health (status {status}, "
                         f"{int(deadline - time.time())}s left)")
                last = time.time()
            time.sleep(5)
        raise StepError(3 if traced else 5, "server never became ready in 900s")

    def verify_engine(self, traced: bool, window: bool = False) -> dict:
        expected_engine = self.window_engine() if window else ENGINE
        expected_sha = self.window_sha if window else ENGINE_SHA
        where = f"under {self.window_bin}" if window else f"pinned {ENGINE.resolve()}"
        if not self.execute:
            self.say(f"[dry-run] would verify engine exe {where} sha256 "
                     f"{expected_sha[:12]} and environ {TRACE} "
                     f"{'=1' if traced else 'absent'}")
            if window:
                self.say(f"[dry-run] would require /proc/<engine>/maps to map "
                         f"{CUSTOM_ROCBLAS_SO} (exit {EXIT_ROCBLAS_GATE} otherwise)")
            return {}
        pid = engine_pid(expected_engine)
        if pid is None:
            raise StepError(3 if traced else 5, "engine pid not found")
        self.engine_pid = pid
        exe = Path(os.readlink(f"/proc/{pid}/exe")).resolve()
        sha = sha256_file(exe)
        env = proc_env(pid)
        self.say(f"[engine] pid={pid} exe={exe} sha256={sha}")
        if window:
            # The pid is alive here; the record writer runs later, after the
            # harness and the restore, so the values must be captured now.
            self.engine_flags_env = engine_flags_from_env(env, 3 if traced else 5)
            self.say("[engine] flags " + " ".join(
                f"{k}={self.engine_flags_env[k]!r}" for k in ENGINE_FLAGS_VARS))
            try:
                exe.relative_to(self.window_bin.resolve())
            except ValueError:
                raise StepError(3 if traced else 5,
                                f"running engine exe {exe} is not under {self.window_bin}")
        if exe != expected_engine.resolve():
            raise StepError(3 if traced else 5,
                            f"running engine exe {exe} != expected {expected_engine.resolve()}")
        if sha != expected_sha:
            raise StepError(3 if traced else 5, f"running engine sha {sha} != {expected_sha}")
        if window:
            self.engine_rocblas = self.assert_custom_rocblas(pid)
        if traced:
            if env.get(TRACE) not in ("1", "true", "TRUE"):
                raise StepError(3, f"engine environ has no {TRACE}=1: "
                                   f"value={env.get(TRACE)!r}")
            self.say(f"[engine] environ {TRACE}=1 verified")
        else:
            if TRACE in env:
                raise StepError(5, f"normal boot still carries {TRACE}={env[TRACE]}")
            self.say(f"[engine] environ {TRACE} absent (normal boot)")
        return {"pid": pid, "exe": str(exe), "sha256": sha}

    def assert_custom_rocblas(self, pid: int) -> dict:
        """Require the live engine to map the prod custom rocBLAS 4.1.0 build."""
        maps = Path(f"/proc/{pid}/maps").read_text(encoding="utf-8", errors="replace")
        paths = parse_rocblas_maps(maps)
        problem = rocblas_gate_problem(paths)
        if problem:
            env = proc_env(pid)
            raise StepError(
                EXIT_ROCBLAS_GATE,
                f"rocBLAS boot gate: {problem}; engine LD_LIBRARY_PATH="
                f"{env.get('LD_LIBRARY_PATH')!r}")
        ident = {"path": CUSTOM_ROCBLAS_SO,
                 "sha256": sha256_file(Path(CUSTOM_ROCBLAS_SO))}
        self.say(f"[engine] rocblas {ident['path']} sha256={ident['sha256']}")
        return ident

    def verify_window_boot_log(self, log_start: int) -> dict:
        """Surviving provenance: the boot log's own "engine started: <path>".

        verify_engine() is transient (it only holds while the process lives).
        After the boot, parse the last "engine started: <path> --serve" line at or
        after the recorded offset and require the path under --window-bin and its
        sha256 equal to --window-sha.
        """
        if not self.execute:
            self.say("[boot-log] [dry-run] would parse the last 'engine started: <path>' "
                     f"at offset {log_start}, require it under {self.window_bin} with "
                     f"sha256 {self.window_sha[:12]}")
            return {}
        log = self.window_log()
        try:
            size = log.stat().st_size
        except OSError as e:
            raise StepError(3, f"cannot read the window boot log {log}: {e}")
        if size <= log_start:
            raise StepError(3, f"the window boot log {log} did not grow at offset {log_start}")
        text = log.open("rb").read()[log_start:size].decode("utf-8", "replace")
        matches = re.findall(r"engine started:\s+(\S+)\s+--serve", text)
        if not matches:
            raise StepError(3, f"no 'engine started: <path> --serve' line after the "
                               f"window boot offset {log_start} in {log}")
        exe = Path(matches[-1])
        self.say(f"[boot-log] engine started: {exe}")
        if not is_within(exe, self.window_bin):
            raise StepError(3, f"the boot log names engine {exe} outside --window-bin "
                               f"{self.window_bin}")
        sha = sha256_file(exe)
        if sha != self.window_sha:
            raise StepError(3, f"the boot log engine {exe} sha256 {sha} != "
                               f"--window-sha {self.window_sha}")
        self.say(f"[boot-log] {exe} is under --window-bin and hashes to --window-sha")
        return {"exe": str(exe), "sha256": sha}

    def verify_normal_boot(self, log_start: int) -> None:
        """Normal restore is complete: supervisor re-enabled, pin sha, no [disk-best]."""
        if not self.execute:
            self.say("[dry-run] would assert: supervisor re-enabled and state file rewritten; "
                     "state-file server pid owns :8009 (engine serves through it); "
                     "engine pin sha 54af717a...; NO [disk-best] line in the new boot")
            return
        state = json.loads(STATE.read_text(encoding="utf-8"))
        sup = state.get("supervisor_pid")
        if not sup or not Path(f"/proc/{sup}").exists():
            raise StepError(5, f"supervisor not re-enabled: state supervisor_pid={sup}")
        cmd = " ".join(proc_cmdline(int(sup)))
        if "pair_supervisor.py" not in cmd:
            raise StepError(5, f"state supervisor pid {sup} is not pair_supervisor.py: {cmd[:300]}")
        if STATE.stat().st_mtime < self.started_at - 2:
            raise StepError(5, f"supervisor state file was not rewritten by the restore "
                               f"(mtime {STATE.stat().st_mtime} < window start {self.started_at})")
        self.say(f"[restore] supervisor re-enabled pid={sup}; state file rewritten")
        info = self.verify_engine(traced=False)
        status = http_status(HEALTH, 5)
        if status != 200:
            raise StepError(5, f"normal-boot /health re-check returned {status}, not 200")
        self.say("[restore] /health 200 after the normal boot re-check")
        server_pid = state.get("server_pid")
        if not server_pid or not Path(f"/proc/{server_pid}").exists():
            raise StepError(5, f"state server pid {server_pid} is not alive")
        server_cmd = " ".join(proc_cmdline(int(server_pid)))
        if str(SERVER) not in server_cmd:
            raise StepError(5, f"state server pid {server_pid} is not serve/server.py: "
                               f"{server_cmd[:300]}")
        rc, out = self.cmd("port-owner", ["ss", "-H", "-ltnp", "sport = :8009"])
        if f"pid={server_pid}" not in out:
            raise StepError(5, f"state server pid {server_pid} does not own :8009: {out.strip()}")
        self.say(f"[restore] server pid {server_pid} owns :8009; engine pid {info['pid']} "
                 f"is the pinned binary")
        log = self.engine_log()
        size = log.stat().st_size
        if size <= log_start:
            raise StepError(5, f"engine log did not grow during the normal boot "
                               f"({log_start} -> {size})")
        text = log.open("rb").read()[log_start:size].decode("utf-8", "replace")
        boots = [i for i in range(len(text)) if text.startswith("engine started:", i)]
        if not boots:
            raise StepError(5, "no 'engine started:' line after the normal boot offset")
        tail = text[boots[-1]:]
        hits = [ln for ln in tail.splitlines() if "[disk-best]" in ln]
        if hits:
            raise StepError(5, f"normal boot emitted {len(hits)} [disk-best] line(s): {hits[:2]}")
        self.say(f"[restore] no [disk-best] line after the new 'engine started:' "
                 f"({len(tail)} bytes inspected)")

    # ---------------------------------------------------------------- parity probe
    def probe_record(self, status: str, detail: str = "",
                     rc: int | None = None, identical: bool | None = None) -> None:
        """Record a STEP 1b probe outcome on the run record and in the runbook log."""
        self.parity_probe.update(status=status, detail=detail, exit=rc,
                                 identical=identical)
        self.say(f"[parity-probe] status={status}"
                 + (f" exit={rc}" if rc is not None else "")
                 + (f" identical={identical}" if identical is not None else "")
                 + (f" detail={detail}" if detail else ""))
        if self.execute:
            try:
                out = self.out / "parity-gate"
                out.mkdir(parents=True, exist_ok=True)
                (out / "probe.json").write_text(
                    json.dumps(self.parity_probe, indent=1), encoding="utf-8")
            except OSError as e:
                self.say(f"[parity-probe] probe.json write failed: {e}")

    def parity_gate(self) -> None:
        """STEP 1b pack/flag sanity probe. Non-gating: record a mismatch and continue.

        A pre-boot one-shot cannot carry --serve, the layer split, the helper
        sockets or the full prod environment, so this probe only reports.  The
        real parity evidence is STEP 5 plus the W2 legs.
        """
        out = self.out / "parity-gate"
        self.parity_probe = {"status": "not-run", "exit": None, "identical": None,
                             "pack": "", "gpu": "0,1", "detail": ""}
        try:
            cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            self.probe_record("unavailable", f"cannot read config: {e}")
            return
        pack = config_pack_arg(cfg)
        if not pack:
            # Usage error: preflight refuses this before prod is stopped.
            raise StepError(2, f"parity probe needs --pack in the config args: {CONFIG}")
        self.parity_probe["pack"] = pack
        argv = [str(self.parity_script), "--a", str(self.window_engine()),
                "--b", str(ENGINE), "--pack", pack, *parity_model_args(cfg),
                "--tokens-file", str(PARITY_TOKENS), "--max-new", "64",
                "--gpu", "0,1", "--out", str(out)]
        if not self.parity_gate_enabled:
            self.say("[parity-probe] SKIPPED by --no-parity-gate")
            self.probe_record("skipped", "--no-parity-gate")
            return
        self.say(f"[parity-probe] $ {' '.join(shlex.quote(a) for a in argv)}")
        if not self.execute:
            self.say("[dry-run] parity probe not executed; it reports only and never "
                     "blocks (the real parity check is STEP 5)")
            self.probe_record("dry-run", "not executed")
            return
        if not self.parity_script.is_file():
            self.probe_record("unavailable", f"probe script missing: {self.parity_script}")
            return
        if not PARITY_TOKENS.is_file():
            self.probe_record("unavailable", f"probe tokens missing: {PARITY_TOKENS}")
            return
        try:
            probe = subprocess.Popen(argv, start_new_session=True)
            try:
                rc = probe.wait(timeout=PROBE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                # run() would kill only the bash wrapper; the one-shot engine it
                # started keeps GPU 0,1 and the restore precheck cannot see it.
                try:
                    os.killpg(probe.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                probe.wait()
                self.probe_record("unavailable",
                                  f"cannot run probe: timed out after {PROBE_TIMEOUT_S}s")
                return
            except KeyboardInterrupt:
                try:
                    os.killpg(probe.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                probe.wait()
                raise
        except OSError as e:
            self.probe_record("unavailable", f"cannot run probe: {e}")
            return
        self.say(f"[parity-probe] exit {rc}")

        def output_line(path: Path) -> str | None:
            if not path.is_file():
                return None
            for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip().startswith("output"):
                    return ln.strip()
            return None

        a = output_line(out / "a-out.txt") or output_line(out / "a.txt")
        b = output_line(out / "b-out.txt") or output_line(out / "b.txt")
        identical = a is not None and a == b
        ptx = out / "parity.txt"
        if ptx.is_file():
            self.say("[parity-probe] parity.txt:")
            for ln in ptx.read_text(encoding="utf-8", errors="replace").splitlines():
                self.say("  " + ln)
        if rc == 0 and identical:
            self.say("[parity-probe] exit 0 and output lines identical")
            self.probe_record("ok", "", rc=rc, identical=identical)
            return
        detail = (f"probe exited {rc}" if rc != 0
                  else "output lines differ or are absent")
        self.say(f"[parity-probe] NON-GATING mismatch: {detail}; the run continues "
                 f"(the real parity check is STEP 5)")
        self.probe_record("mismatch", detail, rc=rc, identical=identical)

    # ---------------------------------------------------------------- legs
    def run_legs(self) -> int:
        out = self.out / "records"
        argv = [sys.executable, str(HARNESS), "--config", str(self.window_config()),
                "--repeat", str(self.repeat), "--out", str(out)]
        flags = self.engine_flags_env
        if flags is None:
            if self.execute:
                raise StepError(4, "refusing leg: no engine environment was captured "
                                   "from the live window boot, so engine flags "
                                   "cannot be recorded")
            flags = {k: None for k in ENGINE_FLAGS_VARS}
        argv += ["--engine-flags-json", json.dumps(flags)]
        rocblas = getattr(self, "engine_rocblas", None)
        if rocblas is None:
            if self.execute:
                raise StepError(4, "refusing leg: the window boot captured no rocBLAS "
                                   "identity, so a result line cannot name its BLAS")
            rocblas = {}
        argv += ["--engine-rocblas-json", json.dumps(rocblas)]
        self.say(f"[legs] harness reads {self.window_config()} (window cache)")
        if self.legs:
            argv += ["--legs", ",".join(expand_legs(self.legs))]
        if self.diagnostic_replay:
            argv += ["--diagnostic-replay"]
        if getattr(self, "health_precondition", False):
            argv += ["--health-precondition"]
        if getattr(self, "isolated_bracket_a1", False):
            argv += ["--isolated-bracket-a1"]
        if self.token_log is not None:
            argv += ["--token-log", str(self.token_log)]
        if self.engine_pid is not None:
            argv += ["--engine-pid", str(self.engine_pid)]
        rc, _ = self.cmd("legs", argv, timeout=None)
        if not self.execute:
            self.say("[dry-run] harness exit code is known only after execution")
            return 0
        self.say(f"[legs] harness exit {rc} (7 = trace gate failed; records {out})")
        return rc

    # ---------------------------------------------------------------- champion arm
    def run_champion_arm(self) -> int:
        """Run the same four requests on the champion arm (live prod config).

        The champion arm uses the default window bin/sha: it talks to the restored
        champion server on :8009 through CONFIG, never the build under test.
        """
        out = self.out / "champion-arm" / "records"
        argv = [sys.executable, str(HARNESS), "--config", str(CONFIG),
                "--repeat", str(COMPARE_REPEAT), "--out", str(out),
                "--legs", ",".join(COMPARE_LEGS), "--no-require-trace",
                "--timeout", "220"]
        self.say(f"[champion-arm] harness reads {CONFIG} (live champion cache)")
        rc, _ = self.cmd("champion-arm", argv, timeout=None)
        self.champion_arm_rc = rc
        if not self.execute:
            self.say("[dry-run] champion arm harness exit code is known only after execution")
            return 0
        self.say(f"[champion-arm] harness exit {rc} (records {out})")
        return rc

    def check_recorded_champion(self, recorded: Path) -> tuple[bool, str, str]:
        """A recorded run is a champion control only if its exe is the champion pin."""
        if (recorded / "diagnostic.json").is_file():
            return False, (f"{recorded} is a helper-wait diagnostic replay "
                           "(diagnostic.json), not a champion control"), ""
        cfg_path = recorded / "window-config.json"
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return False, f"cannot read {cfg_path}: {e}", ""
        exe = cfg.get("exe") or ""
        if not exe:
            return False, f"{cfg_path} has no exe", ""
        try:
            sha = sha256_file(Path(exe))
        except OSError as e:
            return False, f"cannot hash recorded exe {exe}: {e}", ""
        if sha != ENGINE_SHA:
            return False, (f"recorded arm is not the champion build: exe {exe} "
                           f"sha256 {sha} != champion {ENGINE_SHA}"), sha
        run_path = recorded / "records" / "run.json"
        try:
            run = json.loads(run_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return False, f"cannot read {run_path}: {e}", sha
        config = run.get("config")
        if not isinstance(config, dict):
            return False, f"{run_path} config is not an object", sha
        pinned = config.get("sha256") or ""
        if not pinned:
            return False, f"{run_path} has no config.sha256", sha
        try:
            cfg_sha = sha256_file(cfg_path)
        except OSError as e:
            return False, f"cannot hash {cfg_path}: {e}", sha
        if cfg_sha != pinned:
            return False, (f"window-config.json sha256 {cfg_sha} != "
                           f"records/run.json config.sha256 {pinned}"), sha
        return True, "", sha

    def load_arm(self, path: Path) -> dict:
        """Read one arm's run.json plus every per-leg leg.json under <path>."""
        run_path = Path(path) / "run.json"
        try:
            run = json.loads(run_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            run = None
        records: dict[str, dict] = {}
        if run:
            for entry in run.get("records") or []:
                leg = entry.get("leg")
                if leg:
                    records[leg] = dict(entry)
        for leg in COMPARE_LEGS:
            leg_path = Path(path) / leg / "leg.json"
            try:
                full = json.loads(leg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rec = dict(records.get(leg, {}))
            rec.update(full)
            records[leg] = rec
        return {"path": str(path), "run": run, "records": records}

    def arm_meta(self, arm: dict | None, role: str) -> dict:
        run = (arm or {}).get("run") or {}
        args = run.get("args") or {}
        config = run.get("config") or {}
        if role == "window":
            engine_sha = getattr(self, "window_sha", ENGINE_SHA)
            trace = "STRATA_DISK_BEST_TRACE=1"
        else:
            engine_sha = getattr(self, "champion_sha", ENGINE_SHA)
            trace = "unset"
        meta = {
            "records": (arm or {}).get("path") or "",
            "executed": True,
            "engine_sha": engine_sha,
            "config_sha": config.get("sha256") or "",
            "cache_dir": args.get("cache_dir") or "",
            "trace_switch": trace,
            "boot_geometry": (arm_boot_geometry(Path(arm["path"]))
                              if arm and arm.get("path") else {}),
        }
        if role == "champion":
            meta["source"] = self.champion_source
        return meta

    def compare_arms(self, window_dir: Path, champion_dir: Path) -> dict:
        """Compare the window and champion arms request by request.

        A helper-wait diagnostic replay is never timed and is refused here, so it
        can never be counted as one arm or as parity evidence.

        The same-build control is two runs of ONE build (window R2-1 vs R2-2, and
        separately champion R2-1 vs R2-2), never champion-vs-window.  Divergence is
        the first differing character of the full answer text; the split engine
        refuses logprobs and token ids are unavailable, so the unit is characters.
        """
        for arm in (Path(window_dir), Path(champion_dir)):
            if (arm / "diagnostic.json").is_file():
                raise StepError(10, f"{arm} is a helper-wait diagnostic replay "
                                    "(diagnostic.json); a never-timed replay is not "
                                    "parity evidence")
        window = self.load_arm(Path(window_dir))
        champion = self.load_arm(Path(champion_dir))
        # A chunk-size difference is a wait/copy confounder, never a gate.
        window_geometry = arm_boot_geometry(Path(window["path"]))
        champion_geometry = arm_boot_geometry(Path(champion["path"]))
        wait_copy = wait_copy_chunk_confounders(window_geometry, champion_geometry)
        requests: dict[str, dict] = {}
        failed: list[str] = []
        gates = {cls: {"ok": True, "details": []} for cls in COMPARISON_CLASSES}

        def fail(cls: str, detail: str, leg: str | None = None) -> None:
            gates[cls]["ok"] = False
            gates[cls]["details"].append(detail)
            if cls not in failed:
                failed.append(cls)
            if leg and leg in requests and cls not in requests[leg]["classes"]:
                requests[leg]["classes"].append(cls)

        def extract(arm: dict, leg: str) -> dict | None:
            rec = arm["records"].get(leg)
            if rec is None:
                return None
            return {
                "payload_sha256": rec.get("payload_sha256"),
                "prompt_tokens": rec.get("prompt_tokens"),
                "cached_tokens": rec.get("cached_tokens"),
                "fresh_tokens": rec.get("fresh_tokens"),
                "completion_tokens": rec.get("completion_tokens"),
                "seconds": rec.get("seconds"),
                "http_status": rec.get("http_status"),
                "answer_sha256": rec.get("answer_sha256"),
                "answer_text_sha256": rec.get("answer_text_sha256"),
                "answer_chars": rec.get("answer_chars"),
                "answer_text": rec.get("answer_text") or "",
                "engine_lines": rec.get("engine_lines") or [],
                "trace_lines": rec.get("trace_lines") or [],
                "classification": rec.get("classification"),
                "invalid": rec.get("invalid"),
                "skipped": bool(rec.get("skipped")),
            }

        for leg in COMPARE_LEGS:
            requests[leg] = {
                "window": extract(window, leg) or {},
                "champion": extract(champion, leg) or {},
                "classes": [],
                "result": "pass",
                "control": "same-build" if leg in ("R2-1", "R2-2") else "not-applicable",
            }

        if getattr(self, "champion_arm_rc", 0) != 0:
            fail("champion_arm_failed",
                 f"champion arm harness exited {self.champion_arm_rc}")
        if champion.get("run") is None:
            fail("champion_arm_failed", f"no run.json under {champion_dir}")

        # Per-request hard gates on both arms.
        for leg in COMPARE_LEGS:
            for role in ("window", "champion"):
                rec = requests[leg][role]
                if not rec:
                    fail("empty_answer", f"{leg} {role} has no record", leg)
                    continue
                if rec.get("http_status") != 200:
                    fail("http_non200", f"{leg} {role} HTTP {rec.get('http_status')}", leg)
                if not rec.get("payload_sha256"):
                    fail("prompt_id_sha_missing", f"{leg} {role} payload sha missing", leg)
                text = rec.get("answer_text") or ""
                if rec.get("answer_chars") == 0 or not text:
                    fail("empty_answer", f"{leg} {role} answer empty", leg)
                tokens = rec.get("completion_tokens")
                if tokens is None or tokens < TOKEN_FLOOR:
                    fail("token_floor_32",
                         f"{leg} {role} completion_tokens {tokens} < {TOKEN_FLOOR}", leg)
            w = requests[leg]["window"]
            c = requests[leg]["champion"]
            if (w.get("payload_sha256") and c.get("payload_sha256")
                    and w["payload_sha256"] != c["payload_sha256"]):
                fail("prompt_id_sha_mismatch",
                     f"{leg}: window and champion payload sha differ", leg)

        # R2 replays A0's exact prompt, so the payload sha must equal A0's per arm.
        for role in ("window", "champion"):
            a0 = requests["A0"][role]
            if not a0.get("payload_sha256"):
                continue
            for leg in ("R2-1", "R2-2"):
                rec = requests[leg][role]
                if rec.get("payload_sha256") and rec["payload_sha256"] != a0["payload_sha256"]:
                    fail("prompt_id_sha_mismatch",
                         f"{leg} {role} payload sha differs from A0", leg)

        # A0 is cold on the window arm; it must be a fresh read at speed.
        wa0 = requests["A0"]["window"]
        if wa0:
            if wa0.get("cached_tokens") not in (0, None) \
                    or wa0.get("fresh_tokens") != wa0.get("prompt_tokens"):
                fail("a0_not_fresh", "window A0 is not a fresh read")
            if wa0.get("seconds") is not None and wa0["seconds"] > SPEED_A0_S:
                fail("stall_a0", f"window A0 {wa0['seconds']}s > {SPEED_A0_S}s")

        # Reuse: the window R2 legs must reuse exactly A0's parked prompt at speed
        # with a trace line; the champion R2 legs only need a prompt reuse line.
        for leg in ("R2-1", "R2-2"):
            w = requests[leg]["window"]
            if w:
                if not prompt_reuse_reported(w.get("engine_lines"), REUSE_TOKENS):
                    fail("reuse_trace_missing",
                         f"window {leg} prompt line does not report = {REUSE_TOKENS} reused", leg)
                if w.get("cached_tokens") != REUSE_TOKENS:
                    fail("reuse_value_mismatch",
                         f"window {leg} cached_tokens {w.get('cached_tokens')} != {REUSE_TOKENS}", leg)
                if w.get("seconds") is not None and w["seconds"] > SPEED_REUSE_S:
                    fail("stall_reuse", f"window {leg} {w['seconds']}s > {SPEED_REUSE_S}s", leg)
                if not w.get("trace_lines"):
                    fail("missing_trace", f"window {leg} has no [disk-best] trace line", leg)
            c = requests[leg]["champion"]
            if c and not prompt_reuse_reported(c.get("engine_lines")):
                fail("reuse_trace_missing", f"champion {leg} prompt-line reuse absent", leg)

        # R2b is the refusal leg; bound below the slow refusal cap.
        wr2b = requests["R2b"]["window"]
        if wr2b and wr2b.get("seconds") is not None and wr2b["seconds"] > SPEED_R2B_S:
            fail("stall_r2b", f"window R2b {wr2b['seconds']}s > {SPEED_R2B_S}s", "R2b")

        # Same-build control: two runs of ONE build.  Missing on either arm is a
        # failure; shas differing on the same payload never is.
        def pair_control(arm: dict, leg_a: str, leg_b: str) -> dict | None:
            a = arm["records"].get(leg_a)
            b = arm["records"].get(leg_b)
            ta = (a or {}).get("answer_text") or ""
            tb = (b or {}).get("answer_text") or ""
            if not ta or not tb:
                return None
            div, identical = divergence_chars(ta, tb)
            return {"divergence_chars": div, "identical": identical,
                    "length_delta_tokens": abs((a.get("completion_tokens") or 0)
                                               - (b.get("completion_tokens") or 0))}

        window_control = pair_control(window, "R2-1", "R2-2")
        champion_control = pair_control(champion, "R2-1", "R2-2")
        if not champion_control:
            fail("missing_same_build_control", "champion R2-1/R2-2 answers missing")
        window_r2_answers = [r for r in (requests["R2-1"]["window"],
                                         requests["R2-2"]["window"])
                             if r.get("answer_text")]
        if len(window_r2_answers) < 2:
            fail("missing_same_build_control",
                 "fewer than two non-null window R2 answers")
        controls = [c["divergence_chars"] for c in (window_control, champion_control) if c]
        control_div = min(controls) if controls else None
        len_deltas = [c["length_delta_tokens"] for c in (window_control, champion_control) if c]
        same_build_control = {
            "legs": ["R2-1", "R2-2"],
            "runs": COMPARE_REPEAT,
            "control_divergence_chars": control_div,
            "control_length_delta_tokens": max(len_deltas) if len_deltas else None,
            "present": bool(window_control and champion_control),
            "divergence_unit": "chars",
            "window": window_control,
            "champion": champion_control,
        }

        # Cross-build: window vs champion for the same replay.  Length deltas are
        # tokens; divergence is characters.
        cross_per_leg: dict[str, dict] = {}
        for leg in ("R2-1", "R2-2"):
            w = requests[leg]["window"]
            c = requests[leg]["champion"]
            if not (w.get("answer_text") and c.get("answer_text")):
                continue
            div, identical = divergence_chars(w["answer_text"], c["answer_text"])
            tokens = min(w.get("completion_tokens") or 0, c.get("completion_tokens") or 0)
            length_delta = abs((w.get("completion_tokens") or 0)
                               - (c.get("completion_tokens") or 0))
            cross_per_leg[leg] = {"divergence_chars": div, "identical": identical,
                                  "length_delta_tokens": length_delta, "tokens": tokens}
            if length_delta > max(TOKEN_FLOOR, LENGTH_DELTA_FRAC * tokens):
                fail("length_delta_over_32_or_15pct",
                     f"{leg} length delta {length_delta} tokens > max({TOKEN_FLOOR}, "
                     f"{LENGTH_DELTA_FRAC}*{tokens})", leg)
            if control_div is not None and not identical:
                if div < control_div:
                    fail("divergence_earlier_than_control",
                         f"{leg} diverges at char {div} < same-build control {control_div}",
                         leg)
                if abs(div - control_div) > DIVERGENCE_SLACK:
                    fail("delta_over_control_plus_8",
                         f"{leg} |{div} - {control_div}| > {DIVERGENCE_SLACK}", leg)
        cross_build = {"legs": sorted(cross_per_leg), "divergence_unit": "chars",
                       "per_leg": cross_per_leg}

        for leg in COMPARE_LEGS:
            requests[leg]["result"] = "fail" if requests[leg]["classes"] else "pass"

        result = {
            "schema": COMPARISON_SCHEMA,
            "window_arm": self.arm_meta(window, "window"),
            "champion_arm": self.arm_meta(champion, "champion"),
            "deviations": [DEVIATION_WINDOW_CACHE, DEVIATION_WINDOW_TRACE, DEVIATION_EXE],
            "requests": requests,
            "same_build_control": same_build_control,
            "cross_build": cross_build,
            "wait_copy": wait_copy,
            "gates": gates,
            "result": "pass" if not failed else "fail",
            "failed_classes": failed,
            "detail": "",
        }
        if failed:
            details = []
            for cls in failed:
                details.extend(gates[cls]["details"][:1])
            result["detail"] = "; ".join(details)
        return result

    def comparison_not_run(self, reason: str) -> dict:
        return {
            "schema": COMPARISON_SCHEMA,
            "window_arm": {"records": "", "executed": False},
            "champion_arm": {"records": "", "executed": False,
                             "source": self.champion_source},
            "deviations": [],
            "requests": {},
            "same_build_control": {"legs": ["R2-1", "R2-2"], "runs": COMPARE_REPEAT,
                                   "control_divergence_chars": None,
                                   "control_length_delta_tokens": None,
                                   "present": False, "divergence_unit": "chars"},
            "cross_build": {"legs": [], "divergence_unit": "chars", "per_leg": {}},
            "wait_copy": wait_copy_chunk_confounders({}, {}),
            "gates": {},
            "result": "not-run",
            "reason": reason,
            "failed_classes": [],
            "detail": reason,
        }

    def write_comparison(self, result: dict) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        try:
            (self.out / "comparison.json").write_text(
                json.dumps(result, indent=1), encoding="utf-8")
        except OSError as e:
            self.say(f"[runbook] comparison.json write failed: {e}")
        wa = result.get("window_arm") or {}
        ca = result.get("champion_arm") or {}
        lines = [
            "CROSS-BUILD PARITY COMPARISON",
            f"window   engine sha {wa.get('engine_sha', '')}",
            f"         cache {wa.get('cache_dir', '')}  trace {wa.get('trace_switch', '')}",
            f"champion engine sha {ca.get('engine_sha', '')}  source {ca.get('source', '')}",
            f"         cache {ca.get('cache_dir', '')}  trace {ca.get('trace_switch', '')}",
            "deviations:",
        ]
        lines += ["  - " + d for d in result.get("deviations") or []]
        lines.append("requests:")
        lines.append(f"  {'leg':6} {'result':8} {'control':15} classes")
        for leg in COMPARE_LEGS:
            req = (result.get("requests") or {}).get(leg)
            if not req:
                lines.append(f"  {leg:6} {'not-run':8} {'-':15} -")
                continue
            classes = ",".join(req.get("classes") or []) or "-"
            lines.append(f"  {leg:6} {str(req.get('result')):8} "
                         f"{str(req.get('control')):15} {classes}")
        lines.append("same-build control: "
                     + json.dumps(result.get("same_build_control") or {}))
        lines.append("cross-build: " + json.dumps(result.get("cross_build") or {}))
        wait_copy = result.get("wait_copy") or {}
        confounders = wait_copy.get("confounders") or []
        lines.append("wait/copy confounders: "
                     + (json.dumps(confounders) if confounders else "none"))
        lines.append("failed classes: "
                     + (", ".join(result.get("failed_classes") or []) or "none"))
        lines.append("result: " + str(result.get("result")))
        text = "\n".join(lines) + "\n"
        try:
            (self.out / "comparison.txt").write_text(text, encoding="utf-8")
        except OSError as e:
            self.say(f"[runbook] comparison.txt write failed: {e}")
        self.comparison_text = text
        for line in lines:
            print(line, flush=True)
        status = result.get("result")
        if status == "pass":
            print("PARITY COMPARISON PASS", flush=True)
        elif status == "not-run":
            print("PARITY COMPARISON NOT RUN: "
                  + str(result.get("reason") or "no reason"), flush=True)
        else:
            detail = result.get("detail") or result.get("reason") or ""
            print("PARITY COMPARISON FAILED (exit 10): "
                  + (", ".join(result.get("failed_classes") or []) or "unknown")
                  + (" " + detail if detail else ""), flush=True)

    def write_report(self) -> Path | None:
        """Write the runbook report: the log first, then the comparison text."""
        if self.execute and self.boot_geometry:
            # Recorded last so the harness has already hashed the window config and
            # written records/run.json; the write never fails the run.
            self.record_boot_geometry()
        report = self.out / "runbook-report.txt"
        body = "\n".join(self.lines) + "\n"
        if self.comparison_text:
            body += "\n" + self.comparison_text
        try:
            report.write_text(body, encoding="utf-8")
        except OSError as e:
            self.say(f"[runbook] report write failed: {e}")
            return None
        return report

    def dry_run_comparison(self) -> None:
        """Print the STEP 5 dry-run plan; never launches or writes anything."""
        if self.champion_source == "recorded":
            where = ((self.champion_run / "records") if self.champion_run
                     else "(no --champion-run)")
            self.say("[dry-run] would reuse the recorded champion arm "
                     f"{where} and compare the four requests, then write "
                     "comparison.json/comparison.txt and runbook-report.txt")
            return
        self.run_champion_arm()
        self.say("[dry-run] would compare the four requests and write "
                 "comparison.json/comparison.txt and runbook-report.txt")

def main() -> int:
    global WINDOW_SERVER
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(WORKTREE / "bench/conv-cache-window/out" /
                                         time.strftime("window-%Y%m%d-%H%M%S")))
    ap.add_argument("--execute", action="store_true",
                    help="actually stop, boot, run and restore (default: dry run)")
    ap.add_argument("--dry-run", action="store_true",
                    help="force a dry run (the default); cannot combine with --execute")
    ap.add_argument("--legs", default="",
                    help="comma-separated harness leg names (default: every built leg)")
    ap.add_argument("--repeat", type=int, default=3,
                    help="drop-answer repeats passed to the harness")
    ap.add_argument("--window-bin", default=str(BIN_DIR),
                    help="pin directory for the window binary (default: the champion pin)")
    ap.add_argument("--window-sha", default=ENGINE_SHA,
                    help="sha256 the window engine must have (default: the champion sha)")
    ap.add_argument("--window-arg", action="append", default=[],
                    help="extra engine argument appended to the derived window "
                         "config; repeat once per token, use the = form "
                         "(--window-arg=--adapt-swaps --window-arg=0)")
    ap.add_argument("--no-step5", action="store_true",
                    help="skip STEP 5 (cross-build comparison and champion arm); "
                         "prints 'STEP 5 omitted by --no-step5' and records "
                         "comparison_not_run('omitted: T=2 window')")
    ap.add_argument("--skip-park", action="store_true",
                    help="skip STEP 0 (the parked-state snapshot_cache byte-copy)")
    ap.add_argument("--parity-gate", action=argparse.BooleanOptionalAction, default=True,
                    help="run the non-gating STEP 1b pack/flag sanity probe "
                         "(cannot block longer than PROBE_TIMEOUT_S, 900 s)")
    ap.add_argument("--parity-script", default=str(PARITY_SCRIPT),
                    help="operator sanity-probe runner for STEP 1b "
                         "(cannot block longer than PROBE_TIMEOUT_S, 900 s)")
    ap.add_argument("--champion-source", choices=("live", "recorded"), default="live",
                    help="champion arm source: boot the live champion (default) or "
                         "reuse a recorded run")
    ap.add_argument("--champion-run", default="",
                    help="recorded runbook output dir for --champion-source recorded")
    ap.add_argument("--campaign-precheck", action="store_true",
                    help="named campaign pre-step: compute the six-run disk peak at "
                         "preflight and refuse the campaign before the first run; "
                         "stops nothing and needs no --execute")
    ap.add_argument("--no-gpu-smi", action="store_true", default=argparse.SUPPRESS,
                    help="isolation switch: no rocm-smi, amd-smi or nvidia-smi "
                         "calls during the run; the per-leg memory sampler reads "
                         "amdgpu sysfs like ab9_driver.py.  PID, /proc, :8009, "
                         "socket, /health and SHA256 gates stay enforced; only the "
                         "VRAM subprocess reads are skipped and recorded absent")
    ap.add_argument("--health-precondition", action="store_true",
                    default=argparse.SUPPRESS,
                    help="determinism/gate only: pass --health-precondition to the "
                         "harness so every leg record carries the hardware health "
                         "block and a PASS/SUSPECT/FAIL verdict written before any "
                         "token comparison.  Default off for a timed speed leg")
    ap.add_argument("--token-log", default="",
                    help="opt-in path for the raw 'T <id>' sidecar; the window boot "
                         "passes STRATA_LOG_TOKENS=<path> to the isolated server and "
                         "each leg records its exact token ids.  Absent by default")
    ap.add_argument("--server-py", default="",
                    help="server.py the window boot runs (an isolated copy with the "
                         "STRATA_LOG_TOKENS hook).  Defaults to this round's "
                         "serve/server.py when --token-log is given; the live "
                         "server.py is never modified")
    ap.add_argument("--allow-blas-override", action="store_true",
                    default=argparse.SUPPRESS,
                    help="diagnostic-only: do not force the custom rocBLAS "
                         "LD_LIBRARY_PATH pair on the window boot; a timed leg "
                         "refuses it and a timed result always loads the prod BLAS")
    # Opt-in and absent by default.  It relaxes only the one-leg plan minimums and
    # accepts harness exit 3; the A1 marker gate and every other rung still apply.
    ap.add_argument("--diagnostic-replay", action="store_true", default=argparse.SUPPRESS,
                    help="replay one leg (A1) as a diagnostic: harness exit 3 is the "
                         "expected drop-gate outcome and the plan minimums do not "
                         "decide the exit")
    # Opt-in and absent by default.  run_arm.py --isolated-bracket-a1 forwards it:
    # one timed A1 leg of an A -> B -> A stage bracket.  The harness then waives
    # only the solo-parity marker gate and the one-leg plan drop minimum.
    ap.add_argument("--isolated-bracket-a1", action="store_true",
                    default=argparse.SUPPRESS,
                    help="one timed A1 leg of an A -> B -> A stage bracket: --legs A1 "
                         "and --token-log are required, --health-precondition is "
                         "refused, and the harness does not apply the solo-parity "
                         "marker gate or the plan drop minimum")
    args = ap.parse_args()
    isolated = getattr(args, "isolated_bracket_a1", False)
    if isolated and getattr(args, "health_precondition", False):
        ap.error("--isolated-bracket-a1 is a timed bracket leg: it cannot combine "
                 "with --health-precondition")
    if isolated and getattr(args, "diagnostic_replay", False):
        # run_arm.py --screening-a1 reaches this runner as --diagnostic-replay.
        ap.error("--isolated-bracket-a1 is a timed bracket leg: it cannot combine "
                 "with --diagnostic-replay (the --screening-a1 path)")
    if args.dry_run and args.execute:
        ap.error("--dry-run and --execute are mutually exclusive")
    token_log = Path(args.token_log).resolve() if args.token_log else None
    server_py = Path(args.server_py).resolve() if args.server_py else None
    if token_log is not None and server_py is None:
        # --token-log uses the isolated copy that carries the hook; the live
        # serve/server.py is never modified.
        server_py = Path(__file__).resolve().parent / "serve" / "server.py"
    if server_py is not None:
        if server_py.parent.name != "serve" or server_py.name != "server.py":
            ap.error("--server-py must be .../serve/server.py so the launcher's "
                     "STRATA_PROD_WORK runs it")
        if not server_py.is_file():
            ap.error(f"--server-py not found: {server_py}")
    WINDOW_SERVER = server_py
    run = Runbook(args.execute, Path(args.out).resolve(), args.legs, args.repeat,
                  Path(args.window_bin), args.window_sha, args.parity_gate,
                  Path(args.parity_script), list(args.window_arg),
                  no_gpu_smi=getattr(args, "no_gpu_smi", False),
                  token_log=token_log, server_py=server_py)
    run.diagnostic_replay = getattr(args, "diagnostic_replay", False)
    run.health_precondition = getattr(args, "health_precondition", False)
    run.isolated_bracket_a1 = isolated
    run.allow_blas_override = getattr(args, "allow_blas_override", False)
    run.champion_source = args.champion_source
    run.champion_run = Path(args.champion_run).resolve() if args.champion_run else None
    run.say("PHASE 0 WINDOW RUNBOOK" + ("" if args.execute else " (DRY RUN, read-only preflight)"))
    if args.campaign_precheck:
        # Named campaign pre-step: nothing is stopped and no run is started.
        try:
            run.campaign_disk_precheck()
        except StepError as e:
            run.say(f"RUNBOOK REFUSED (exit {e.code}): {e}")
            return e.code
        run.say("CAMPAIGN PRECHECK OK: the six-run campaign fits; no run was started")
        return 0
    restore_needed = False
    code = 0
    try:
        info = run.preflight()
        # preflight() already refuses on the actual per-run budget when this is an
        # execute run; the old flat 20 GiB check is gone.
        run.say("")
        if not args.skip_park:
            run.say("STEP 0 byte-copy the current parked state BEFORE anything is stopped")
            run.snapshot_cache()
        run.say("")
        run.say("STEP 1 stop pair_supervisor, server and serve/server.py; confirm :8009 free")
        # Record the restore obligation BEFORE the first destructive step.  If the
        # stop fails halfway (processes remain, or the supervisor respawned), the
        # supervisor is already gone and only the finally block can bring prod back.
        restore_needed = True
        run.stop_pair()
        run.say("")
        run.say("STEP 1b pack/flag sanity probe (non-gating; the real parity check is STEP 5)")
        run.parity_gate()
        run.say("")
        run.say("STEP 2 boot the window binary with STRATA_DISK_BEST_TRACE=1")
        run.prepare_window()
        # Free VRAM must be read before the engine allocates; the chunk size and
        # count are parsed from the boot log after it is ready.
        run.capture_boot_vram()
        window_log_start = run.boot(traced=True, window=True)
        run.verify_engine(traced=True, window=True)
        # verify_engine() only holds while the process lives; the boot log's own
        # "engine started:" path is the provenance that survives the run.
        run.verify_window_boot_log(window_log_start)
        run.record_prefill_geometry(window_log_start)
        run.say("")
        run.say("STEP 3 run the Phase 0 legs")
        rc = run.run_legs()
        if rc in HARNESS_HEALTH_EXITS:
            # Passed through with its own code.  The finally block still restores
            # the champion boot and writes the report; the leg records stay on disk.
            raise StepError(rc, f"legs exited {rc}: {HARNESS_RUNG[rc]} "
                               f"({run.out / 'records'})")
        if getattr(run, "diagnostic_replay", False):
            # With this harness a diagnostic returns 0: --diagnostic-replay skips
            # the one-leg plan drop minimum, so rc 3 cannot fire here.  Keep the
            # rc-3 acceptance only for a harness pinned before that relaxation;
            # every other nonzero code is a real failure and is refused with its
            # rung named.
            if rc == DIAGNOSTIC_EXPECTED_RC:
                run.say(f"[legs] harness exit {rc}: expected one-leg diagnostic "
                        "drop-gate outcome (no drop legs); continuing to the restore")
            elif rc != 0:
                rung = HARNESS_RUNG.get(rc, "unexpected harness exit")
                raise StepError(6 if rc == 7 else 4,
                                f"diagnostic replay refused: harness exit {rc} "
                                f"({rung})")
        else:
            if rc == 7:
                raise StepError(6, "trace gate failed: no [disk-best] line")
            if rc != 0:
                raise StepError(4, f"legs exited {rc}")
        run.say("")
        run.say("STEP 4 restore the champion boot (champion pin and sha, trace unset)")
        restore_exes = run.restore_engines()
        run.stop_pair(engines=restore_exes)
        run.assert_restore_preconditions(restore_exes)
        normal_log_start = run.boot(traced=False, window=False)
        run.verify_normal_boot(normal_log_start)
        restore_needed = False
        run.say("")
        window_dir = run.out / "records"
        comparison = None
        if args.no_step5:
            # STEP 5 boots the champion on the live prod cache and must never run
            # in a candidate window; the omission is recorded, not compared.
            run.say("STEP 5 omitted by --no-step5")
            comparison = run.comparison_not_run("omitted: T=2 window")
            if args.execute:
                run.write_comparison(comparison)
        else:
            run.say("STEP 5 cross-build parity comparison (window arm vs champion arm)")
            if args.execute:
                try:
                    if run.champion_source == "recorded":
                        if not run.champion_run:
                            comparison = run.comparison_not_run(
                                "recorded source needs --champion-run")
                        else:
                            ok, reason, sha = run.check_recorded_champion(run.champion_run)
                            if not ok:
                                comparison = run.comparison_not_run(reason)
                            else:
                                run.champion_sha = sha
                                comparison = run.compare_arms(
                                    window_dir, run.champion_run / "records")
                    else:
                        run.run_champion_arm()
                        comparison = run.compare_arms(
                            window_dir, run.out / "champion-arm" / "records")
                except StepError as e:
                    # A champion-arm StepError is recorded locally: STEP 5 must never
                    # reach the outer except.
                    comparison = run.comparison_not_run(f"champion arm failed: {e}")
                    comparison["result"] = "fail"
                    comparison["failed_classes"] = ["champion_arm_failed"]
                    comparison["detail"] = str(e)
                except Exception as e:  # STEP 5 must never escape to the outer except
                    comparison = run.comparison_not_run(f"comparison failed: {e}")
                    comparison["result"] = "fail"
                    comparison["failed_classes"] = ["comparison_failed"]
                    comparison["detail"] = str(e)
                run.write_comparison(comparison)
                if comparison.get("result") != "pass":
                    code = 10
                if should_rearm_restore(STATE, args.execute):
                    run.say(f"[comparison] prod supervisor state "
                            f"{supervisor_state(STATE)} after STEP 5; "
                            "re-arming the restore")
                    restore_needed = True
            else:
                run.dry_run_comparison()
        state_after = ("prod supervisor recovering; restore re-armed"
                       if restore_needed else "prod left up")
        run.say("")
        if code == 0:
            if args.execute:
                run.say(f"WINDOW COMPLETE (exit 0; {state_after}): legs recorded, "
                        "normal boot restored, "
                        + ("comparison omitted by --no-step5."
                           if args.no_step5 else "cross-build comparison passed."))
            else:
                run.say("DRY RUN COMPLETE: command sequence printed, nothing executed.")
        else:
            reason = "cross-build comparison failed"
            if comparison is not None:
                reason = (", ".join(comparison.get("failed_classes") or [])
                          or comparison.get("reason") or reason)
            run.say(f"WINDOW INCOMPLETE (exit {code}; {state_after}): {reason}")
    except StepError as e:
        code = e.code
        run.say(f"RUNBOOK FAILED (exit {code}): {e}")
    finally:
        if restore_needed and args.execute:
            run.say("")
            run.say("RESTORE (finally): normal boot, trace unset")
            try:
                restore_exes = run.restore_engines()
                run.stop_pair(engines=restore_exes)
                run.assert_restore_preconditions(restore_exes)
                normal_log_start = run.boot(traced=False, window=False)
                run.verify_normal_boot(normal_log_start)
                restore_needed = False
                run.say("RESTORE OK: normal boot ready, supervisor re-enabled, trace unset")
            except StepError as e:
                run.say(f"RESTORE FAILED (exit {e.code}): prod is NOT back on the "
                        f"champion boot (supervisor may still be down, trace unset "
                        f"not confirmed): {e}")
                code = code or 5
        if args.execute:
            run.out.mkdir(parents=True, exist_ok=True)
            report = run.write_report()
            if report is not None:
                print(f"[runbook] report -> {report}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
