"""State-file-only termination for the window. This script is never used in PLAN."""
import argparse
import json
import os
import select
import signal
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PROC = Path('/proc')
SUPERVISOR = ROOT / 'tools/mixed_gpu/pair_supervisor.py'


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def ticks(pid):
    try:
        fields = (PROC / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if fields[0] in ('Z', 'X') else fields[19]


def cmdline(pid):
    raw = (PROC / str(pid) / 'cmdline').read_bytes()
    return [os.fsdecode(x) for x in raw.rstrip(b'\0').split(b'\0')] if raw else []


def option(argv, flag):
    need(argv.count(flag) == 1 and argv.index(flag) + 1 < len(argv), f'missing/duplicate {flag}')
    return argv[argv.index(flag) + 1]


def owner(state, expected_pid=None, expected_ticks=None):
    need(state.is_file() and not state.is_symlink(), f'missing or unsafe supervisor state: {state}')
    data = json.loads(state.read_text())
    pid = data['supervisor_pid']
    need(type(pid) is int and pid > 1, f'invalid supervisor PID in {state}')
    need(expected_pid is None or pid == expected_pid, f'state does not belong to expected PID: {state}')
    start = ticks(pid)
    if start is None:
        return data, None
    if expected_ticks is not None and start != expected_ticks:
        raise RuntimeError(f'supervisor PID {pid} was reused')
    argv = cmdline(pid)
    try:
        script = Path(argv[1])
        if not script.is_absolute():
            script = (PROC / str(pid) / 'cwd').resolve(strict=True) / script
        valid = script.resolve() == SUPERVISOR and argv[2] == 'run'
    except (IndexError, FileNotFoundError, ProcessLookupError):
        valid = False
    if not valid:
        need(expected_pid is None, f'expected PID {pid} is not a pair supervisor')
        return data, None  # Stale state cannot authorize signaling a recycled unrelated PID.
    need(Path(option(argv, '--state')).resolve() == state, f'supervisor {pid} owns a different state file')
    need(ticks(pid) == start, f'supervisor {pid} changed while reading state')
    return data, (pid, start, argv)


def terminate(state, pid, start, timeout=100):
    data, live = owner(state, pid, start)
    if live is None:
        return data
    with_pid = os.pidfd_open(pid)
    try:
        _, live = owner(state, pid, start)
        need(live is not None, f'supervisor {pid} disappeared during verification')
        signal.pidfd_send_signal(with_pid, signal.SIGTERM)
        poll = select.poll()
        poll.register(with_pid, select.POLLIN)
        deadline = time.monotonic() + timeout
        need(poll.poll(max(0, int((deadline - time.monotonic()) * 1000))),
             f'supervisor {pid} did not exit; no escalation')
    finally:
        os.close(with_pid)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', type=Path)
    parser.add_argument('pid', type=int)
    parser.add_argument('start')
    args = parser.parse_args()
    state = args.state.absolute()
    need(state == ROOT / 'run/trial-spill40-supervisor.json', 'trial supervisor state only')
    terminate(state, args.pid, args.start)
    print(f'supervisor exited: {state} PID {args.pid}', flush=True)


if __name__ == '__main__':
    main()
