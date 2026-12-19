#!/usr/bin/env python3
"""Recover an owned mixed-GPU pair after engine, helper, or channel failure.

No GPU calls or reconnect protocol. Recovery reloads both peers and interrupts
the failed request. Production launchers supervise by default; --single-run is
an explicit diagnostic escape hatch, not a production recovery mode.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time


PRODUCTION_STATE = Path('/mnt/srcds/Strata/run/prod-swift15-f16kv-mixed-supervisor.json')
PRODUCTION_LOCK = PRODUCTION_STATE.with_name('mixed-supervisor.lock')
PRODUCTION_SOCKETS = tuple(PRODUCTION_STATE.with_name(name) for name in
                           ('prod-iq3xxs-ud-mixed.sock', 'prod-iq3xxs-ud-mixed2.sock'))
PROVISIONED = {'generation': 0, 'state': 'provisioned', 'schema': 'production-generation-v1'}
HISTORY_DIGEST_ENV = 'STRATA_EXPECTED_PRODUCTION_HISTORY_SHA256'


HELPER_FAILURES = (
    "the expert helper is absent",
    "helper connect failed",
    "the helper is not started",
    "the claimed rows fall back to the CPU",
    "the rows did not come back whole",
    "expert-helper: reading the prompt row reply failed",
    "expert-helper: fill refused",
)
FILLED = re.compile(r"expert-helper: filled [1-9][0-9]* slots\b|"
                    r"expert-helper: fill stopped: [^\n]*\([1-9][0-9]* slots, [0-9.]+ [GM]iB uploaded")
PROXY = re.compile(r"expert-helper proxy: [1-9][0-9]* experts\b")
REQUEST_DONE = re.compile(r"strata serve: prompt [0-9,]+ tokens")
READ_TICK = re.compile(r"reading the prompt: ([0-9,]+ of [0-9,]+) tokens")
# serve/server.py:6900 prints the request's own end. A small request (a short prompt
# read, then a capped or tiny generation) writes no "strata serve: prompt" summary in
# the engine's stderr log at all (measured on the 2026-12-08 prod log: 1 of 3301
# summaries had a 4-token generation), so this is the only boundary it writes.
DONE = re.compile(r"^\[strata\] done: ")
# serve/server.py:6384 prints "<phase>: N of budget|max M tokens" while generating.
# :6422/:6430 print "thinking limited to N of max_tokens M so the answer has room", and
# :6437 "thinking capped at N of max_tokens M to leave room for the answer (budget K)";
# both are the request's own preamble. Either one proves the read that armed the
# tracker is over. Anchored to the emitters' full wording: a fragment cannot disarm.
GENERATION_TICK = re.compile(
    r"^\[strata\] (?:[^\n]+: [0-9,]+ of (?:budget|max) "
    r"|thinking limited to [0-9,]+ of max_tokens [0-9,]+ so the answer has room"
    r"|thinking capped at [0-9,]+ of max_tokens [0-9,]+ to leave room for the answer"
    r" \(budget [0-9,]+\))")
# The helper log is append-only across generations, so these markers are only
# evidence when they are written after the current generation starts.
HELPER_END_MARKERS = (
    "channel:", "request failed:", "the engine said bye; exiting",
    "the engine idled past the timeout; exiting", "fill refused:",
    "--persist: engine session",
)
STAGE_SCRIPT = Path(__file__).resolve().parent / "staging_affinity.py"
STAGE_ATTEMPTS = 30  # Fast window: the engine renames itself strata-host only after early serve startup.
STAGE_LATE_INTERVAL = 60  # Staging threads spawn lazily at first staging work; retry slowly afterwards.


def helper_ended(lines: list[str]) -> str | None:
    """The first helper end-of-channel marker in the lines read for this generation."""
    return next((mark for line in lines for mark in HELPER_END_MARKERS if mark in line), None)


def helper_degraded(line: str) -> bool:
    return (any(mark in line for mark in HELPER_FAILURES)
            or ("expert-helper:" in line and "closing the channel" in line))


def write_json(path: Path, data: dict) -> tuple[tuple[int, int], str]:
    temporary = path.with_suffix(path.suffix + ".new")
    raw = (json.dumps(data, indent=2) + "\n").encode('utf-8')
    temporary.write_bytes(raw)
    identity = inode(temporary.lstat())
    temporary.replace(path)
    return identity, hashlib.sha256(raw).hexdigest()


def write_peer_record(raw_path, peers):
    path = Path(raw_path or '')
    parent = path.parent
    if (not path.is_absolute() or str(path) != raw_path or path.name != 'peers.json'
            or re.fullmatch(r'mixed-pair-[a-z0-9_]{8}', parent.name) is None
            or parent.resolve() != parent):
        raise RuntimeError('PAIR_RECORD_DESTINATION_INVALID')
    try:
        directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(directory)
            if (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700
                    or inode(info) != inode(parent.lstat())):
                raise RuntimeError('PAIR_RECORD_DESTINATION_INVALID')
            try:
                target = os.stat(path.name, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(target.st_mode) or target.st_nlink != 1 or target.st_uid != info.st_uid:
                    raise RuntimeError('PAIR_RECORD_DESTINATION_INVALID')
            temporary = path.name + '.new'
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                    json.dump(peers, stream, indent=2)
                    stream.write('\n')
                os.replace(temporary, path.name, src_dir_fd=directory, dst_dir_fd=directory)
            finally:
                try:
                    os.unlink(temporary, dir_fd=directory)
                except FileNotFoundError:
                    pass
        finally:
            os.close(directory)
    except OSError as exc:
        raise RuntimeError('PAIR_RECORD_DESTINATION_INVALID') from exc


def append_event(state: Path, generation: int, state_name: str, reason: str) -> None:
    """Kill reasons are otherwise lost: stdout is /dev/null for the systemd user
    service and the state json is overwritten by the next generation."""
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} gen {generation} {state_name}: {reason}\n"
    with state.with_name(state.stem + "-events.log").open("a", encoding="utf-8") as events:
        events.write(line)


def process_token(pid: int) -> tuple[str, str] | None:
    """State and start time; a zombie is not live and PID reuse is not ownership."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0], fields[19]
    except (OSError, IndexError):
        return None


def alive(pid: int, start: str) -> bool:
    token = process_token(pid)
    return token is not None and token[0] != "Z" and token[1] == start


def socket_token(path: Path) -> tuple[int, int] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        raise RuntimeError(f"Refusing non-owned socket path: {path}")
    return info.st_dev, info.st_ino


def release_sockets(owned: dict[Path, tuple[int, int]]) -> None:
    for path, token in owned.items():
        try:
            current = socket_token(path)
        except RuntimeError:
            continue
        if current == token:
            path.unlink()


def capture_sockets(paths: list[Path], owned: dict[Path, tuple[int, int]]) -> None:
    for path in paths:
        token = socket_token(path)
        if token is not None:
            owned.setdefault(path, token)


def enable_subreaper() -> None:
    """Keep orphaned descendants owned by this private supervisor process."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def descendants(root: int, known: dict[int, str], *, adopt_orphans: bool = False) -> dict[int, str]:
    """Remember owned descendants, including engines in separate process groups."""
    table = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            table[int(entry.name)] = (int(fields[1]), fields[19])
        except (OSError, IndexError, ValueError):
            continue
    result = dict(known)
    owner = os.getpid() if adopt_orphans else None
    if owner is not None and owner in table:
        # After an ancestor exits, Linux reparents its descendants to our
        # subreaper. This dedicated process starts only one launcher at a time.
        result[owner] = table[owner][1]
    while True:
        added = {pid: start for pid, (parent, start) in table.items()
                 if parent in result and pid not in result and parent in table
                 and table[parent][1] == result[parent]}
        if not added:
            if owner is not None:
                result.pop(owner, None)  # Ownership discovery must never signal us.
            return result
        result.update(added)


def engine_process(server: int, executable: Path, known: dict[int, str]) -> tuple[int, str] | None:
    for pid, start in known.items():
        path = Path(f"/proc/{pid}")
        try:
            fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
            if (int(fields[1]) == server and fields[0] != "Z" and fields[19] == start
                    and (path / "exe").resolve(strict=True) == executable):
                return pid, start
        except OSError:
            continue
    return None


def apply_stage_affinity(engine: tuple[int, str], cpus: str, snapshot: Path) -> tuple[bool, int | None, str | None]:
    """One bounded application of the staging-thread move; the tool snapshots first."""
    result = subprocess.run(
        [sys.executable, str(STAGE_SCRIPT), "apply", "--pid", str(engine[0]),
         "--cpus", cpus, "--snapshot", str(snapshot)],
        capture_output=True, text=True, timeout=30)
    moved = re.search(r"Moved (\d+) staging threads", result.stdout)
    error = None
    if result.returncode != 0:
        lines = (result.stderr or result.stdout).strip().splitlines()
        error = lines[-1] if lines else f"exit status {result.returncode}"
    return (result.returncode == 0, int(moved.group(1)) if moved else None, error)


class LogTail:
    """Only complete lines written since this generation started are evidence."""

    HEAD_BYTES = 256  # A rewrite in place can leave the file longer than the old offset.

    def __init__(self, path: Path, since: float | None = None):
        self.path = path
        try:
            info = path.stat()
        except FileNotFoundError:
            info = None
        self.identity = (info.st_dev, info.st_ino) if info else None
        # A launcher that names its log per generation creates the file after the
        # generation boundary, so that file is this generation's own and is read
        # from its start. A file that predates the boundary (an earlier
        # generation, or the append-only log of a fixed port_ab path) is read
        # from its size: its content belongs to earlier generations.
        self.position = (0 if info is None or (
            since is not None and min(info.st_ctime, info.st_mtime) >= since)
            else info.st_size)
        self.head = self.read_head()
        self.pending = ""

    def read_head(self) -> bytes:
        try:
            with self.path.open("rb") as log:
                return log.read(self.HEAD_BYTES)
        except FileNotFoundError:
            return b""

    def read_lines(self) -> list[str]:
        try:
            log = self.path.open("rb")
        except FileNotFoundError:
            return []
        with log:
            info = os.fstat(log.fileno())
            identity = info.st_dev, info.st_ino
            head = log.read(self.HEAD_BYTES)
            # A launcher that re-creates a fixed path in place can leave the file
            # longer than the previous offset: the rewritten head, not the size,
            # proves the earlier lines are gone.
            if (identity != self.identity or info.st_size < self.position
                    or not head.startswith(self.head)):
                self.position = 0
                self.pending = ""
                self.head = head
            self.identity = identity
            log.seek(self.position)
            text = self.pending + log.read().decode("utf-8", errors="replace")
            self.position = log.tell()
        complete, _, self.pending = text.rpartition("\n")
        return complete.splitlines()


def reap_orphans(known: dict[int, str], launcher: int) -> None:
    for pid, start in known.items():
        if pid != launcher and process_token(pid) == ("Z", start):
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass  # Still reaped by its live parent, not by the subreaper.


def stop_group(child: subprocess.Popen, timeout: float, known: dict[int, str]) -> None:
    """Bounded cleanup of this launcher's tree, with PID-reuse checks throughout."""
    known = descendants(child.pid, known, adopt_orphans=True)
    for pid, start in known.items():
        # Give the server its graceful engine-shutdown deadline before escalation.
        try:
            if alive(pid, start) and os.getpgid(pid) == child.pid:
                os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        child.poll()
        known = descendants(child.pid, known, adopt_orphans=True)
        reap_orphans(known, child.pid)
        if not any(alive(pid, start) for pid, start in known.items()):
            break
        time.sleep(0.1)
    # A peer can fork while TERM is being delivered. Refresh ownership through
    # escalation too, including newly adopted children in separate sessions.
    deadline = time.monotonic() + 5
    while True:
        known = descendants(child.pid, known, adopt_orphans=True)
        for pid, start in known.items():
            if alive(pid, start):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        child.poll()
        reap_orphans(known, child.pid)
        known = descendants(child.pid, known, adopt_orphans=True)
        if child.poll() is not None and not any(alive(pid, start) for pid, start in known.items()):
            reap_orphans(known, child.pid)
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("Owned processes did not exit; refusing another generation")
        time.sleep(0.1)
    child.wait(timeout=5)


def production_coordinates(args):
    paths = (args.state, args.lock, *args.socket)
    reserved = (PRODUCTION_STATE, PRODUCTION_LOCK, *PRODUCTION_SOCKETS)
    production = any(path.name in {p.name for p in reserved} or path.resolve() in reserved for path in paths)
    if production and (paths != reserved or any(path.parent.resolve() != path.parent for path in paths)):
        raise RuntimeError('PRODUCTION_COORDINATES_INVALID')
    return production


def inode(info):
    return info.st_dev, info.st_ino


def open_production_history(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            return os.fdopen(fd, 'rb')
        except BaseException:
            os.close(fd)
            raise
    except FileNotFoundError as exc:
        raise RuntimeError('PRODUCTION_GENERATION_HISTORY_MISSING') from exc
    except OSError as exc:
        raise RuntimeError('PRODUCTION_GENERATION_HISTORY_UNREADABLE') from exc


def read_production_history(path, stream):
    try:
        start = os.fstat(stream.fileno())
        if not stat.S_ISREG(start.st_mode):
            raise OSError('not a regular state file')
        if start.st_nlink != 1 or path.parent.resolve() != path.parent:
            raise RuntimeError('PRODUCTION_GENERATION_HISTORY_MISMATCH')
        stream.seek(0)
        raw = stream.read()
        for current in (os.fstat(stream.fileno()), path.lstat()):
            if (start.st_dev, start.st_ino, start.st_mtime_ns, start.st_ctime_ns, start.st_size) != (
                    current.st_dev, current.st_ino, current.st_mtime_ns, current.st_ctime_ns, current.st_size):
                raise RuntimeError('PRODUCTION_GENERATION_HISTORY_MISMATCH')
    except FileNotFoundError as exc:
        raise RuntimeError('PRODUCTION_GENERATION_HISTORY_MISSING') from exc
    except OSError as exc:
        raise RuntimeError('PRODUCTION_GENERATION_HISTORY_UNREADABLE') from exc
    try:
        previous = json.loads(raw)
        if (type(previous) is not dict or type(previous.get('generation')) is not int
                or not (previous == PROVISIONED or (
                    previous['generation'] > 0 and previous.get('state') in
                    ('starting', 'monitoring', 'attached', 'stopping', 'recovering', 'stopped', 'failed', 'backoff')
                    and all(type(previous.get(key)) is int and previous[key] > 0
                            for key in ('supervisor_pid', 'launcher_pid'))))):
            raise ValueError('invalid generation history')
    except (ValueError, RecursionError) as exc:
        raise RuntimeError('PRODUCTION_GENERATION_HISTORY_INVALID') from exc
    return previous, (inode(start), hashlib.sha256(raw).hexdigest())


def verify_lock_path(path, lock, identity):
    try:
        held = os.fstat(lock.fileno())
        current = path.lstat()
        if (path.parent.resolve() != path.parent or not stat.S_ISREG(current.st_mode)
                or held.st_nlink != 1 or current.st_nlink != 1
                or inode(held) != identity or inode(current) != identity):
            raise RuntimeError('PRODUCTION_LOCK_IDENTITY_CHANGED')
    except OSError as exc:
        raise RuntimeError('PRODUCTION_LOCK_IDENTITY_CHANGED') from exc


def verify_spawn_inputs(args, lock, lock_identity, history_file, history_identity):
    verify_lock_path(args.lock, lock, lock_identity)
    _, current = read_production_history(args.state, history_file)
    if current != history_identity:
        raise RuntimeError('PRODUCTION_GENERATION_HISTORY_MISMATCH')
    verify_lock_path(args.lock, lock, lock_identity)


GATED_EXEC = '''import os, sys
fd = int(sys.argv[1])
permit = os.read(fd, 1)
os.close(fd)
if permit != b'1':
    sys.exit(125)
os.execvpe(sys.argv[2], sys.argv[2:], os.environ)
'''


def spawn_production(args, lock, lock_identity, history_file, history_identity, argv, environment):
    verify_spawn_inputs(args, lock, lock_identity, history_file, history_identity)
    read_fd, write_fd = os.pipe()
    child = None
    released = False
    try:
        child = subprocess.Popen([sys.executable, '-I', '-S', '-c', GATED_EXEC, str(read_fd), *argv],
                                 env=environment, pass_fds=(read_fd,), start_new_session=True)
        verify_spawn_inputs(args, lock, lock_identity, history_file, history_identity)
        if os.write(write_fd, b'1') != 1:
            raise RuntimeError('PRODUCTION_SPAWN_GATE_RELEASE_FAILED')
        released = True
        return child
    finally:
        os.close(write_fd)
        os.close(read_fd)
        if child is not None and not released:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)


def provision_production_history():
    if os.path.lexists(PRODUCTION_STATE):
        raise RuntimeError('PRODUCTION_HISTORY_PROVISIONING_NOT_FRESH')
    if any(path.resolve() != path for path in (PRODUCTION_STATE, PRODUCTION_LOCK, *PRODUCTION_SOCKETS)):
        raise RuntimeError('PRODUCTION_COORDINATES_INVALID')
    try:
        fd = os.open(PRODUCTION_LOCK, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError as exc:
        raise RuntimeError('PRODUCTION_HISTORY_PROVISIONING_NOT_FRESH') from exc
    with os.fdopen(fd, 'wb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(os.path.lexists(path) for path in (PRODUCTION_STATE, *PRODUCTION_SOCKETS,
                                                  PRODUCTION_STATE.with_name(PRODUCTION_STATE.stem + '-events.log'),
                                                  PRODUCTION_STATE.with_suffix('.json.new'))):
            raise RuntimeError('PRODUCTION_HISTORY_PROVISIONING_NOT_FRESH')
        fd = os.open(PRODUCTION_STATE, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'w') as state:
            json.dump(PROVISIONED, state)
            state.flush()
            os.fsync(state.fileno())
        fd = os.open(PRODUCTION_STATE.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return 0


def supervise(args: argparse.Namespace) -> int:
    production = production_coordinates(args)
    expected_history = os.environ.get(HISTORY_DIGEST_ENV)
    if expected_history is not None and not production:
        raise RuntimeError('PRODUCTION_COORDINATES_INVALID')
    executable = None
    engine_log = None
    if args.config is not None:
        config = json.loads(args.config.read_text())
        cwd = Path(config.get("cwd", args.config.resolve().parent))
        executable = (cwd / config["exe"]).resolve()
        engine_log = cwd / config["log"]
    args.state.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda _signum, _frame: stop.set())
    if production:
        try:
            lock_file = os.fdopen(os.open(args.lock, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK), 'r+')
        except OSError as exc:
            raise RuntimeError('PRODUCTION_LOCK_UNAVAILABLE') from exc
    else:
        lock_file = args.lock.open('a')
    with lock_file as lock, ExitStack() as history_handles:
        if production and (not stat.S_ISREG(os.fstat(lock.fileno()).st_mode)
                           or os.fstat(lock.fileno()).st_nlink != 1):
            raise RuntimeError('PRODUCTION_COORDINATES_INVALID')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another pair supervisor owns {args.lock}") from None
        generation = 0
        if production:
            lock_identity = inode(os.fstat(lock.fileno()))
            verify_lock_path(args.lock, lock, lock_identity)
            history_file = history_handles.enter_context(open_production_history(args.state))
            history, history_identity = read_production_history(args.state, history_file)
            if not expected_history:
                raise RuntimeError('PRODUCTION_GENERATION_HISTORY_DIGEST_REQUIRED')
            if re.fullmatch('[0-9a-f]{64}', expected_history) is None:
                raise RuntimeError('PRODUCTION_GENERATION_HISTORY_DIGEST_INVALID')
            if history['state'] not in ('stopped', 'provisioned') or expected_history != history_identity[1]:
                raise RuntimeError('PRODUCTION_GENERATION_HISTORY_MISMATCH')
            generation = history['generation']
        enable_subreaper()
        with tempfile.TemporaryDirectory(prefix="mixed-pair-", dir=args.state.parent) as work:
            record = Path(work) / "peers.json"
            failures = 0
            last_helper_log: Path | None = None
            publish: dict = {}
            while not stop.is_set():
                generation += 1
                record.unlink(missing_ok=True)
                for path in args.socket:
                    if path.exists() or path.is_symlink():
                        raise RuntimeError(f"Refusing existing socket path: {path}")
                environment = dict(os.environ, STRATA_PAIR_RECORD=str(record))
                environment.pop(HISTORY_DIGEST_ENV, None)
                tail = LogTail(engine_log) if engine_log is not None else None
                # The helper log either grows append-only across generations or gets a
                # new name per generation. Take the boundary before the launcher runs, so
                # an appended line and a freshly created file are both scoped to this
                # generation.
                boundary = time.time()
                helper_tail = LogTail(last_helper_log) if last_helper_log is not None else None
                started = time.monotonic()
                argv = ['nice', '-n', str(args.nice), 'bash', str(args.launcher), '--pair-child']
                if production:
                    child = spawn_production(args, lock, lock_identity, history_file, history_identity, argv, environment)
                    history_handles.close()
                else:
                    child = subprocess.Popen(argv, env=environment, start_new_session=True)
                peers = None
                engine = None
                server_tail = None
                reading: tuple[str, float] | None = None
                token = process_token(child.pid)
                known = {child.pid: token[1]} if token is not None else {}
                owned: dict[Path, tuple[int, int]] = {}
                healthy = False
                engine_attached = False
                # The helper log is read as a per-generation tail, so a fill line is
                # visible once. Latch what it proved: the engine's attach can still be
                # pending in the poll that reads it.
                helper_filled = False
                helper_second_channel = False
                stage_attempts = 0
                stage_result: dict | None = None
                stage_next = 0.0
                reason = "launcher exited"
                publish = dict(supervisor_pid=os.getpid(), launcher_pid=child.pid,
                               generation=generation, state="starting", timestamp=time.time())
                try:
                    write_json(args.state, publish)
                    while not stop.wait(args.interval):
                        known = descendants(child.pid, known, adopt_orphans=True)
                        capture_sockets(args.socket, owned)
                        if record.exists():
                            current = json.loads(record.read_text())
                            if current != peers:
                                # Publication can race the earlier /proc snapshot.
                                # Refresh after reading the record before checking ancestry.
                                known = descendants(child.pid, known, adopt_orphans=True)
                                for name in ("helper", "server"):
                                    pid = current[f"{name}_pid"]
                                    start = current[f"{name}_start"]
                                    try:
                                        if pid and alive(pid, start) and (
                                                known.get(pid) != start or os.getpgid(pid) != child.pid):
                                            raise RuntimeError(f"{name} PID {pid} is outside the owned group")
                                    except ProcessLookupError:
                                        pass
                                peers = current
                                publish.update(peers, state="monitoring" if peers["server_pid"] else "starting")
                                if engine_log is not None:
                                    publish["engine_stderr_log"] = str(engine_log)
                                write_json(args.state, publish)
                        if peers is not None:
                            dead = [name for name in ("helper", "server") if peers[f"{name}_pid"]
                                    and not alive(peers[f"{name}_pid"], peers[f"{name}_start"])]
                            if dead:
                                reason = ", ".join(dead) + " exited"
                                break
                            if engine is not None and not alive(*engine):
                                reason = "engine exited"
                                break
                            if executable is not None and engine is None and peers["server_pid"]:
                                engine = engine_process(peers["server_pid"], executable, known)
                                if engine is not None:
                                    publish.update(engine_pid=engine[0], engine_start=engine[1])
                                    write_json(args.state, publish)
                            if peers.get("helper_pid") == 0:
                                log_path = Path(peers["engine_log"])
                                attached = ("ready: http://" in log_path.read_text(errors="replace")
                                            if log_path.exists() else False)
                            else:
                                if tail is not None:
                                    lines = tail.read_lines()
                                    failed = next((line for line in lines if helper_degraded(line)), None)
                                    if failed is not None:
                                        reason = "engine helper degraded: " + failed.strip()
                                        break
                                    engine_attached |= any(PROXY.search(line) for line in lines)
                                    if args.stall_timeout and any(REQUEST_DONE.search(line)
                                                                 for line in lines):
                                        reading = None  # The request ended; idle is not a stall.
                                helper_path = Path(peers["helper_log"])
                                if helper_tail is None or helper_tail.path != helper_path:
                                    # A launcher that names its log per generation (date and
                                    # PID in the name) publishes a new path each time: the
                                    # old tail would read a dead file and never see a marker.
                                    # A path this supervisor has not tailed is either that
                                    # fresh file (read it from the start) or an older log
                                    # (read it from its size); a path it already tails is
                                    # append-only across generations, so its history stays
                                    # earlier generations' evidence.
                                    helper_tail = (LogTail(helper_path) if helper_path == last_helper_log
                                                   else LogTail(helper_path, since=boundary))
                                last_helper_log = helper_path
                                # Markers, the fill report and the second-channel line are
                                # evidence only from the lines this generation wrote; a
                                # previous generation's fill must not declare this one
                                # attached.
                                helper_lines = helper_tail.read_lines()
                                if helper_ended(helper_lines) is not None:
                                    reason = "helper channel ended"
                                    break
                                helper_filled |= any(FILLED.search(line) for line in helper_lines)
                                helper_second_channel |= any(
                                    "second-channel engine connected" in line for line in helper_lines)
                                attached = helper_filled
                                if len(args.socket) > 1:
                                    attached &= helper_second_channel
                                attached &= tail is None or engine_attached
                            attached &= bool(peers["server_pid"])
                            attached &= executable is None or engine is not None
                            if attached and not healthy:
                                healthy = True
                                publish.update(state="attached", attached_at=time.time())
                                write_json(args.state, publish)
                            # The engine re-pins its strata-stage threads to CPU 0 at
                            # every start, and the hostapp shares that core. Re-apply the
                            # approved move for this engine incarnation after attach.
                            # The threads spawn lazily at first staging work, so a fast
                            # window is followed by low-cadence retries for this engine's
                            # lifetime. An affinity miss never restarts the pair by itself.
                            if (args.stage_cpus and healthy and engine is not None
                                    and stage_result is None
                                    and (stage_attempts < STAGE_ATTEMPTS
                                         or time.monotonic() >= stage_next)):
                                stage_attempts += 1
                                late = stage_attempts > STAGE_ATTEMPTS
                                suffix = ".late" if late else ("" if stage_attempts == 1
                                                               else f".retry{stage_attempts}")
                                snapshot = args.state.with_name(
                                    f"{args.state.stem}-affinity-{engine[0]}-{engine[1]}{suffix}.json")
                                if late:
                                    # One stable name for every late retry; a leftover was
                                    # already restored by the tool. It creates exclusively.
                                    snapshot.unlink(missing_ok=True)
                                try:
                                    applied, moved, error = apply_stage_affinity(
                                        engine, args.stage_cpus, snapshot)
                                except subprocess.TimeoutExpired:
                                    applied, moved, error = (False, None,
                                                             "staging-affinity tool timed out")
                                if applied:
                                    stage_result = {"state": "applied", "moved": moved,
                                                    "snapshot": str(snapshot)}
                                elif stage_attempts >= STAGE_ATTEMPTS:
                                    stage_next = time.monotonic() + STAGE_LATE_INTERVAL
                                    publish["stage_affinity"] = {"state": "pending",
                                                                 "attempts": stage_attempts,
                                                                 "error": error,
                                                                 "cpus": args.stage_cpus}
                                    write_json(args.state, publish)
                                if stage_result is not None:
                                    publish["stage_affinity"] = dict(stage_result,
                                                                    cpus=args.stage_cpus)
                                    write_json(args.state, publish)
                            # A mid-request wedge keeps every process alive and
                            # every channel open; the only heartbeat is the
                            # server's read ticker, which prints every 10 s while
                            # a prompt is being read. A counter that stops
                            # changing for --stall-timeout means the read is
                            # wedged (or the ticker itself is), so rebuild the
                            # pair instead of waiting for a client to cancel.
                            if (args.stall_timeout and healthy and tail is not None
                                    and peers.get("server_pid")):
                                if server_tail is None:
                                    server_tail = LogTail(Path(peers["engine_log"]))
                                for line in server_tail.read_lines():
                                    # A finished request leaves no read to watch: its done
                                    # line (and the engine's own summary, when it prints one)
                                    # is positive evidence, never a stopped ticker.
                                    if DONE.search(line) or REQUEST_DONE.search(line):
                                        reading = None
                                        continue
                                    # Read ticks stop during generation, long before the request ends.
                                    if GENERATION_TICK.search(line):
                                        reading = None
                                        continue
                                    tick = READ_TICK.search(line)
                                    if tick and (reading is None or tick.group(1) != reading[0]):
                                        reading = (tick.group(1), time.monotonic())
                                if reading is not None and time.monotonic() - reading[1] > args.stall_timeout:
                                    reason = (f"prompt read stalled at {reading[0]} tokens for "
                                              f"{args.stall_timeout:g}s without progress")
                                    break
                        if child.poll() is not None:
                            break
                        if not healthy and time.monotonic() - started > args.startup_timeout:
                            reason = "helper did not attach and fill before the startup deadline"
                            break
                    publish.update(state="stopping" if stop.is_set() else "recovering",
                                   reason=reason, timestamp=time.time())
                    write_json(args.state, publish)
                    append_event(args.state, generation,
                                 "stopping" if stop.is_set() else "recovering", reason)
                finally:
                    stop_group(child, args.stop_timeout, known)
                    # Include sockets bound during startup/teardown, even if
                    # stop arrived before the first monitoring interval.
                    capture_sockets(args.socket, owned)
                    release_sockets(owned)
                if stop.is_set():
                    write_json(args.state, dict(publish, state="stopped", timestamp=time.time()))
                    return 0
                if peers is None:
                    # Configuration/ownership refusal must not steal a foreign port or socket.
                    write_json(args.state, dict(publish, state="failed", reason=reason))
                    append_event(args.state, generation, "failed", reason)
                    return 1
                failures = 1 if healthy and time.monotonic() - started >= 300 else failures + 1
                delay = min(args.backoff * 2 ** min(failures - 1, 5), args.max_backoff)
                print(f"mixed-pair: generation {generation}: {reason}; restart/refill in {delay:g}s", flush=True)
                history_identity = write_json(args.state, dict(publish, state="backoff", reason=reason,
                                                               delay_s=delay, timestamp=time.time()))
                if production:
                    history_file = history_handles.enter_context(open_production_history(args.state))
                stop.wait(delay)
            if publish:
                write_json(args.state, dict(publish, state="stopped", reason="stop requested", timestamp=time.time()))
                append_event(args.state, generation, "stopped", "stop requested")
            return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("provision-production-history")
    record = commands.add_parser("record")
    record.add_argument("helper_pid", type=int)
    record.add_argument("server_pid", type=int)
    record.add_argument("engine_log")
    record.add_argument("helper_log")
    run = commands.add_parser("run")
    run.add_argument("--launcher", type=Path, required=True)
    run.add_argument("--config", type=Path)
    run.add_argument("--state", type=Path, required=True)
    run.add_argument("--lock", type=Path, required=True)
    run.add_argument("--socket", type=Path, action="append", default=[])
    run.add_argument("--interval", type=float, default=1)
    run.add_argument("--stop-timeout", type=float, default=15)
    run.add_argument("--startup-timeout", type=float, default=360)
    run.add_argument("--backoff", type=float, default=2)
    run.add_argument("--max-backoff", type=float, default=30)
    run.add_argument("--nice", type=int, default=0, choices=range(20), metavar="0..19",
                     help="nice increment inherited by the launcher, helper, server and engine")
    run.add_argument("--stage-cpus", metavar="CPUS",
                     help="after attach, move CPU-0 strata-stage threads to these logical CPUs (opt-in)")
    run.add_argument("--stall-timeout", type=float, default=0, metavar="SECONDS",
                     help="restart the pair when an in-flight prompt read stops making progress "
                          "for this long; 0 (default) keeps the old wait-forever behavior")
    args = parser.parse_args()
    if args.command == "provision-production-history":
        return provision_production_history()
    if args.command == "record":
        peers = {key: getattr(args, key) for key in ("helper_pid", "server_pid", "engine_log", "helper_log")}
        if not (peers["helper_pid"] or peers["server_pid"]):
            parser.error("record needs at least one peer")
        for name in ("helper", "server"):
            if peers[f"{name}_pid"] < 0:
                parser.error("peer PIDs must be non-negative")
            if peers[f"{name}_pid"] == 0:
                peers[f"{name}_start"] = 0
                continue
            token = process_token(peers[f"{name}_pid"])
            # A peer can die before publication. Publish the failed startup so
            # the supervisor retries; an empty token can never own a live PID.
            peers[f"{name}_start"] = token[1] if token is not None else ""
        write_peer_record(os.environ.get("STRATA_PAIR_RECORD"), peers)
        return 0
    if not all(math.isfinite(value) and value > 0 for value in
               (args.interval, args.stop_timeout, args.startup_timeout, args.backoff, args.max_backoff)):
        parser.error("timeouts and backoff must be positive")
    if args.stage_cpus:
        if args.config is None:
            parser.error("--stage-cpus requires --config for engine discovery")
        try:
            target = sorted({int(value) for value in args.stage_cpus.split(",")})
        except ValueError:
            parser.error("--stage-cpus must be a comma-separated list of logical CPUs")
        if not target or 0 in target or not set(target) <= os.sched_getaffinity(0):
            parser.error("--stage-cpus must be allowed on this host and must exclude CPU 0")
        args.stage_cpus = ",".join(map(str, target))
    if args.stall_timeout and not (math.isfinite(args.stall_timeout) and args.stall_timeout > 0):
        parser.error("--stall-timeout must be positive seconds (0 disables it)")
    if args.stall_timeout and args.config is None:
        parser.error("--stall-timeout requires --config (progress lives in the config's logs)")
    return supervise(args)


if __name__ == "__main__":
    raise SystemExit(main())
