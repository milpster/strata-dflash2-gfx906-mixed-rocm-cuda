"""Linux live transport. Never reads the supervisor JSON or opens its lock/sockets."""

from dataclasses import dataclass
import os
from pathlib import Path
import signal
import subprocess

from route_adapter import ENGINE, ENGINE_SHA, LAUNCHER, PORT, Refusal, require, file_sha

PROC = Path('/proc')
SUPERVISOR = 'pair_supervisor.py'
KNOWN_CHILDREN = ('strata', 'strata-expert-helper', 'strata-expert-helper-patient')
PRODUCTION_RUN = LAUNCHER.parent / 'run'
PRODUCTION_RESOURCES = (
    'prod-swift15-f16kv-mixed-supervisor.json',
    'mixed-supervisor.lock',
    'prod-iq3xxs-ud-mixed.sock',
    'prod-iq3xxs-ud-mixed2.sock',
)


@dataclass(frozen=True)
class Process:
    pid: int
    parent: int
    ticks: int
    name: str
    argv: tuple


def processes(proc=PROC):
    found = {}
    for entry in proc.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            pid = int(entry.name)
            stat = (entry / 'stat').read_text(errors='replace')
            head, tail = stat.rsplit(')', 1)
            fields = tail.split()
            if fields[0] == 'Z':
                continue
            cmds = (entry / 'cmdline').read_bytes().split(b'\x00')
            found[pid] = Process(pid, int(fields[1]), int(fields[19]), head.split('(', 1)[1],
                                 tuple(os.fsdecode(x) for x in cmds if x))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return found


def serving_process(proc):
    argv = tuple(Path(x).name for x in proc.argv[:4])
    return (proc.name in KNOWN_CHILDREN or bool(set(argv[:1]) & set(KNOWN_CHILDREN))
            or SUPERVISOR in argv[:3]
            or any(x.startswith('launch-prod-') and x.endswith('.sh') for x in argv[:3])
            or any(x.endswith('/serve/server.py') or x == 'serve/server.py' for x in proc.argv[:3]))


def listeners(proc=PROC):
    found = {}
    for name in ('tcp', 'tcp6'):
        try:
            lines = (proc / 'net' / name).read_text().splitlines()
        except FileNotFoundError:
            if name == 'tcp6':
                continue
            raise
        for line in lines[1:]:
            fields = line.split()
            address, port = fields[1].split(':')
            if fields[3] == '0A' and int(port, 16) == PORT:
                found[fields[9]] = (name, address)
    return found


def assert_production_down():
    try:
        require(not listeners(), 'production_live', 'port 8009 has a listener')
        active = [p.pid for p in processes().values() if serving_process(p)]
        require(not active, 'production_live', f'serving processes: {active}')
        require(not listeners(), 'production_live', 'port 8009 has a listener')
    except (OSError, IndexError, ValueError) as exc:
        raise Refusal('production_quiet_unverified') from exc


def assert_arm_admission():
    assert_production_down()
    for name in PRODUCTION_RESOURCES:
        path = PRODUCTION_RUN / name
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise Refusal('production_quiet_unverified', str(path)) from exc
        raise Refusal('production_state_owned', str(path))


def descendants(table, root):
    if root not in table:
        return []
    seen = {root}
    while more := {p.pid for p in table.values() if p.parent in seen} - seen:
        seen.update(more)
    return [table[pid] for pid in sorted(seen - {root})]


def exe(pid):
    return os.readlink(PROC / str(pid) / 'exe')


def proc_identity(pid):
    entry = PROC / str(pid)
    def ticks():
        return int((entry / 'stat').read_bytes().rsplit(b')', 1)[1].split()[19])
    start, path = ticks(), exe(pid)
    sha = file_sha(entry / 'exe', 'arm_engine_identity')
    require(ticks() == start and exe(pid) == path and path == str(ENGINE) and sha == ENGINE_SHA,
            'arm_engine_identity')
    return dict(pid=pid, exe=path, sha256=sha, stat_start_ticks=start)


class OwnedLaunch:
    """One foreground supervisor; teardown sends TERM only through its own pidfd."""

    def __init__(self):
        self.child = None
        self.pidfd = None
        self.engine = None
        self.server = None
        self.helper = None
        self.launcher = None
        self.launch_attempted = False
        self.spawned = False
        self.term_sent = False

    def start(self, route, env, boot_log):
        require(not self.launch_attempted, 'arm_mode_already_selected')
        self.launch_attempted = True
        require(hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'), 'arm_pidfd_unavailable')
        try:
            os.close(os.pidfd_open(os.getpid()))
        except OSError as exc:
            raise Refusal('arm_pidfd_unavailable') from exc
        with boot_log.open('xb') as log:
            assert_arm_admission()
            self.child = subprocess.Popen([str(route.launcher)], env=env, cwd=route.launcher.parent,
                                          stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                          start_new_session=True)
            self.spawned = True
            try:
                self.pidfd = os.pidfd_open(self.child.pid)
            except OSError as exc:
                raise Refusal('arm_pidfd_unavailable') from exc

    def peers(self):
        require(self.child is not None and self.child.poll() is None, 'arm_supervisor_exited')
        table = processes()
        return descendants(table, self.child.pid)

    def observe(self, helper_path):
        peers = self.peers()
        launchers = [p for p in peers if '--pair-child' in p.argv
                     and any(Path(arg).name.startswith('launch-prod-') for arg in p.argv[:3])]
        require(len(launchers) <= 1 and (self.launcher is None or launchers == [self.launcher]),
                'arm_generation_changed')
        if launchers:
            self.launcher = launchers[0]
        servers = [p for p in peers if any(x.endswith('/serve/server.py') for x in p.argv[:3])]
        engines, helpers = [], []
        for p in peers:
            try:
                path = exe(p.pid)
            except (FileNotFoundError, ProcessLookupError):
                continue
            if path == str(ENGINE):
                engines.append(p)
            if path == str(helper_path):
                helpers.append(p)
        owned = (self.engine, self.server, self.helper)
        groups = (engines, servers, helpers)
        require(all(len(group) <= 1 for group in groups), 'arm_generation_changed')
        for old, group in zip(owned, groups):
            require(old is None or group == [old], 'arm_generation_changed')
        if self.launcher is not None and all(groups):
            self.engine, self.server, self.helper = (group[0] for group in groups)
            return True
        return False

    def owns_listener(self):
        ports = listeners()
        if not ports:
            return False
        require(self.server is not None and len(ports) == 1
                and next(iter(ports.values())) == ('tcp', '0100007F'), 'arm_listener_unowned')
        target = f'socket:[{next(iter(ports))}]'
        for fd in (PROC / str(self.server.pid) / 'fd').iterdir():
            try:
                if os.readlink(fd) == target:
                    return True
            except FileNotFoundError:
                pass
        raise Refusal('arm_listener_unowned')

    def close(self):
        if self.child is None:
            return 0
        if self.child.poll() is None:
            require(self.pidfd is not None, 'arm_teardown_unverified', 'no owned supervisor pidfd')
            if not self.term_sent:
                self.term_sent = True
                try:
                    signal.pidfd_send_signal(self.pidfd, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                self.child.wait(timeout=60)
            except subprocess.TimeoutExpired as exc:
                raise Refusal('arm_teardown_unverified', 'supervisor did not exit after TERM') from exc
        if self.pidfd is not None:
            os.close(self.pidfd)
            self.pidfd = None
        assert_production_down()
        self.child = None
        return 0
