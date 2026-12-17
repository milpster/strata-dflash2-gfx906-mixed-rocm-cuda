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
10 cross-build comparison failed (prod left up unless the supervisor is non-serving).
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
STOP_PROD = ROOT / "stop-prod.sh"
HEALTH = "http://127.0.0.1:8009/health"
TRACE = "STRATA_DISK_BEST_TRACE"
TRACE_VALUE = "1"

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


def resolve_servers() -> list[int]:
    """serve/server.py pids from the state file plus a cmdline scan, all verified."""
    found: list[int] = []
    try:
        state_pid = json.loads(STATE.read_text(encoding="utf-8")).get("server_pid")
    except (OSError, ValueError):
        state_pid = None
    if state_pid and Path(f"/proc/{state_pid}").exists():
        cmd = " ".join(proc_cmdline(int(state_pid)))
        if str(SERVER) in cmd:
            found.append(int(state_pid))
    for pid in pids_matching((str(SERVER),)):
        if str(SERVER) in " ".join(proc_cmdline(pid)) and pid not in found:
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
                 window_args: list[str] | None = None):
        self.execute = execute
        self.out = out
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
                cfg["exe"] = target
                if self.window_args:
                    cfg["args"] = list(cfg.get("args") or []) + list(self.window_args)
                    self.say(f"[window] extra args {' '.join(self.window_args)}")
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

    # ---------------------------------------------------------------- preflight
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
        free = os.statvfs(ROOT).f_bavail * os.statvfs(ROOT).f_frsize
        info["free_gib"] = free / (1 << 30)
        self.say(f"free    {info['free_gib']:.1f} GiB under {ROOT} "
                 f"(capture floor 15 GiB; keep >=20 GiB before the window)")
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
        run_rocm = rocm or (lambda: self.cmd("gpu-vram", GPU_SMI))
        holders = gpu_holders(proc_root)
        rc, text = run_rocm()
        used = parse_vram_used_mib(text)
        problems: list[str] = []
        stack_holders = [(pid, cmd) for pid, cmd in holders
                         if any(marker in cmd for marker in GPU_STACK_MARKERS)]
        other_holders = [(pid, cmd) for pid, cmd in holders
                         if (pid, cmd) not in stack_holders]
        if stack_holders:
            problems.append("strata handles still open: " + "; ".join(
                f"pid {pid} ({cmd[:200] or 'cmdline unreadable'})"
                for pid, cmd in stack_holders))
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
            self.signal_verified(pid, str(SERVER), f"stop-server-{pid}", "TERM")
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

    # ---------------------------------------------------------------- boot
    def boot(self, traced: bool, window: bool = False) -> int:
        bin_dir = self.window_bin if window else BIN_DIR
        config = self.window_config() if window else CONFIG
        env = {"STRATA_PROD_BIN": str(bin_dir), "STRATA_PROD_CONFIG": str(config)}
        prefix = "env -u " + TRACE if not traced else ""
        assignments = " ".join(f"{k}={q(v)}" for k, v in env.items())
        if traced:
            assignments = f"{TRACE}={TRACE_VALUE} " + assignments
        label = "boot-window" if window else ("boot-traced" if traced else "boot-normal")
        log = self.out / (("boot-window.log" if window else "boot-traced.log")
                          if traced else "boot-normal.log")
        command = (f"cd {q(ROOT)} && {prefix + ' ' if prefix else ''}{assignments} "
                   f"setsid nohup {q(LAUNCHER)} > {q(log)} 2>&1 & echo $!")
        self.say(f"[{label}] $ {command}")
        log_path = self.engine_log()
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
            return {}
        pid = engine_pid(expected_engine)
        if pid is None:
            raise StepError(3 if traced else 5, "engine pid not found")
        exe = Path(os.readlink(f"/proc/{pid}/exe")).resolve()
        sha = sha256_file(exe)
        env = proc_env(pid)
        self.say(f"[engine] pid={pid} exe={exe} sha256={sha}")
        if window:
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
        self.say(f"[legs] harness reads {self.window_config()} (window cache)")
        if self.legs:
            argv += ["--legs", ",".join(expand_legs(self.legs))]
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
    args = ap.parse_args()
    if args.dry_run and args.execute:
        ap.error("--dry-run and --execute are mutually exclusive")
    run = Runbook(args.execute, Path(args.out).resolve(), args.legs, args.repeat,
                  Path(args.window_bin), args.window_sha, args.parity_gate,
                  Path(args.parity_script), list(args.window_arg))
    run.champion_source = args.champion_source
    run.champion_run = Path(args.champion_run).resolve() if args.champion_run else None
    run.say("PHASE 0 WINDOW RUNBOOK" + ("" if args.execute else " (DRY RUN, read-only preflight)"))
    restore_needed = False
    code = 0
    try:
        info = run.preflight()
        if args.execute and info["free_gib"] < 20:
            raise StepError(2, f"only {info['free_gib']:.1f} GiB free; refill before the window")
        run.say("")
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
        run.boot(traced=True, window=True)
        run.verify_engine(traced=True, window=True)
        run.say("")
        run.say("STEP 3 run the Phase 0 legs")
        rc = run.run_legs()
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
