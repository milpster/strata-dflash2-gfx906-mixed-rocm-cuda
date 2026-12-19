#!/usr/bin/env python3
"""Verify a Linux engine child against an independently reviewed arm sidecar."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys


class Refusal(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Refusal(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def json_object(raw):
    value = json.loads(raw, object_pairs_hook=unique_object)
    require(isinstance(value, dict), "expected a JSON object")
    return value


def tokens(value, field):
    require(isinstance(value, list) and all(isinstance(v, str) and "\0" not in v for v in value),
            f"invalid {field} vector")
    return value


def absolute_path(value, field):
    require(isinstance(value, str) and "\0" not in value and Path(value).is_absolute(),
            f"invalid absolute {field} path")
    return value


def digest(value, field):
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), f"invalid {field}")
    return value


def stat_key(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def start_ticks(raw, pid):
    comm_end = raw.rfind(b")")
    fields = raw[comm_end + 1:].split()
    require(raw.startswith(f"{pid} (".encode()) and comm_end >= 0 and len(fields) >= 20
            and fields[0] not in (b"Z", b"X", b"x") and fields[19].isdigit(),
            "invalid or dead process stat")
    return fields[19]


def verify_environment(raw, expected):
    require(raw.endswith(b"\0"), "invalid process environment")
    observed = {}
    for entry in raw[:-1].split(b"\0"):
        key, sep, value = entry.partition(b"=")
        require(key and sep, "invalid process environment entry")
        observed.setdefault(key, []).append(value)
    for key, value in expected.items():
        want = [] if value is None else [os.fsencode(value)]
        require(observed.get(os.fsencode(key), []) == want, f"engine environment mismatch: {key}")


def verify(pid, config_path, sidecar_path, *, proc_root=Path("/proc")):
    require(type(pid) is int and pid > 0, "PID must be a positive integer")
    record = json_object(sidecar_path.read_bytes())
    require(record.get("status") == "BOOTABLE", "sidecar does not mark this arm BOOTABLE")
    require(record.get("config_file") == config_path.name, "config filename mismatch")
    absolute_path(record.get("launcher"), "launcher")
    expected_json = digest(record.get("json_sha256"), "JSON SHA-256")
    expected_exe = digest(record.get("exe_sha256"), "engine SHA-256")
    size = record.get("exe_size_bytes")
    require(type(size) is int and size > 0, "invalid engine size")
    exe = absolute_path(record.get("exe"), "engine")
    saved_args = tokens(record.get("args"), "saved args")
    effective_args = tokens(record.get("effective_args"), "effective args")
    expected_env = record.get("engine_env_expected")
    require(isinstance(expected_env, dict) and expected_env and all(
        re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) and (v is None or isinstance(v, str) and "\0" not in v)
        for k, v in expected_env.items()), "invalid engine environment contract")

    raw = config_path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected_json, "JSON SHA-256 mismatch")
    config = json_object(raw)
    require(config.get("exe") == exe, "config executable path mismatch")
    require(config.get("args") == saved_args, "saved JSON args mismatch")

    proc = proc_root / str(pid)
    pid_fd = os.open(proc, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        def read_proc(name):
            with os.fdopen(os.open(name, os.O_RDONLY, dir_fd=pid_fd), "rb") as stream:
                return stream.read()

        started = start_ticks(read_proc("stat"), pid)
        want_cmdline = b"\0".join(map(os.fsencode, [exe, "--serve", *effective_args])) + b"\0"
        require(read_proc("cmdline") == want_cmdline, "engine cmdline mismatch")
        verify_environment(read_proc("environ"), expected_env)
        with os.fdopen(os.open("exe", os.O_RDONLY | os.O_NONBLOCK, dir_fd=pid_fd), "rb") as binary:
            st = os.fstat(binary.fileno())
            require(stat.S_ISREG(st.st_mode) and st.st_size == size, "engine file type or size mismatch")
            require(stat_key(st) == stat_key(os.stat(exe)), "running executable differs from configured path")
            h = hashlib.sha256()
            for chunk in iter(lambda: binary.read(1024 * 1024), b""):
                h.update(chunk)
            require(h.hexdigest() == expected_exe, "engine SHA-256 mismatch")
            require(stat_key(os.fstat(binary.fileno())) == stat_key(st)
                    and stat_key(os.stat("exe", dir_fd=pid_fd)) == stat_key(st)
                    and stat_key(os.stat(exe)) == stat_key(st), "engine executable changed during verification")
        require(start_ticks(read_proc("stat"), pid) == started and read_proc("cmdline") == want_cmdline,
                "engine process changed during verification")
    finally:
        os.close(pid_fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("config", type=Path)
    parser.add_argument("sidecar", type=Path)
    ns = parser.parse_args(argv)
    try:
        verify(ns.pid, ns.config, ns.sidecar)
    except (OSError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    print(f"MATCH: engine PID {ns.pid}; config, argv and executable verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
