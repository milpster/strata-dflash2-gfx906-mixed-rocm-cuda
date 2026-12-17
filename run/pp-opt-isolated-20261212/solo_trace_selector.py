#!/usr/bin/env python3
"""Build, verify and scope the solo-token trace mirror for the S parity boots.

The launcher serves $WORK/serve/server.py with WORK=${STRATA_PROD_WORK:-<tree>/run/port0218-server}.
This module owns a project-owned copy of that work directory (serve/, tools/, strata_control/)
that differs from the served baseline by exactly one logging line in StrataEngine.generate's
solo T reader.  The copy is selected only through the existing STRATA_PROD_WORK override and
only for the window (candidate) boot; restore and clean legs strip that override and the trace
flag, even when they sit in the invoking shell.

Offline only: nothing here starts a server, binds a port, touches a GPU, or writes into the
production tree.  build/verify are pure file operations under the development worktree.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import difflib
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ORIGINAL = Path("/mnt/srcds/Strata/run/port0218-server")
ORIGINAL_SERVER = ORIGINAL / "serve/server.py"
# The file the launcher actually serves (pinned 0.2.18 copy); the newer
# /mnt/srcds/Strata/serve/server.py is a different file and must not be used.
ORIGINAL_SERVER_SHA256 = "2d6f2f6bcbb38272a95926b93c2693193a1ff62bfd22dd88a818731a53b5a7f1"
TREES = ("serve", "tools", "strata_control")
SERVER_REL = "serve/server.py"
BTRACE_LINE = '                    btrace("solo<", line.strip())'
ANCHOR_LINE = '                if line.startswith("T "):'
NEXT_LINE = "                    allow = silence"
MIRROR_MARKER = "MIRROR.json"
WORKTREE = Path(__file__).resolve().parents[3]
DEFAULT_MIRROR = WORKTREE / "bench/conv-cache-window/out/solo-trace-mirror"
# The selector owns these variables for the child launcher.  The runner already
# adds/removes STRATA_DISK_BEST_TRACE itself; stripping it here as well keeps a
# shell export from leaking into a boot that was not asked to trace.
SCOPED_VARS = (
    "STRATA_PROD_WORK",
    "STRATA_BATCH_TRACE",
    "STRATA_DISK_BEST_TRACE",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONPYCACHEPREFIX",
)


class MirrorError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tree_files(root: Path, tree: str) -> dict[str, str]:
    """Every regular file under root/tree, keyed by relative path.

    __pycache__/*.pyc are derived bytecode: copied trees may grow them at runtime,
    and they are never the code under test.  Symlinks are refused (the pinned tree
    has none; a link would make the hash say something the server does not read).
    """
    base = root / tree
    if not base.is_dir():
        raise MirrorError(f"{base} is not a directory")
    out: dict[str, str] = {}
    for path in sorted(base.rglob("*")):
        if path.is_dir() or path.is_symlink():
            if path.is_symlink():
                raise MirrorError(f"symlink in the served tree: {path}")
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        out[str(path.relative_to(base))] = sha256_file(path)
    return out


def _insert_trace(text: str) -> str:
    lines = text.splitlines(keepends=True)
    hits = [i for i in range(len(lines) - 1)
            if lines[i].rstrip("\n") == ANCHOR_LINE
            and lines[i + 1].rstrip("\n") == NEXT_LINE]
    if len(hits) != 1:
        raise MirrorError(f"expected one solo T anchor, found {len(hits)}")
    i = hits[0]
    lines.insert(i + 1, BTRACE_LINE + "\n")
    return "".join(lines)


def _check_server_diff(original: Path, mirror: Path) -> None:
    a = original.read_text(encoding="utf-8").splitlines(keepends=True)
    b = mirror.read_text(encoding="utf-8").splitlines(keepends=True)
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
           if op[0] != "equal"]
    if len(ops) != 1 or ops[0][0] != "insert" or ops[0][1] != ops[0][2] or ops[0][4] - ops[0][3] != 1:
        raise MirrorError(f"serve/server.py is not original + one inserted line: {ops}")
    i = ops[0][1]
    if b[i].rstrip("\n") != BTRACE_LINE:
        raise MirrorError(f"inserted line is not the reviewed btrace: {b[i]!r}")
    if i == 0 or a[i - 1].rstrip("\n") != ANCHOR_LINE or a[i].rstrip("\n") != NEXT_LINE:
        raise MirrorError("btrace is not inside the solo T branch (anchor moved)")
    try:
        ast.parse("".join(b))
    except SyntaxError as e:
        raise MirrorError(f"mirrored server does not parse: {e}") from None


def _guard_dest(dest: Path) -> Path:
    d = dest.resolve()
    orig = ORIGINAL.resolve()
    if d == orig or d.is_relative_to(orig):
        raise MirrorError(f"refusing to build over the served tree: {d}")
    if not d.is_relative_to(WORKTREE):
        raise MirrorError(f"refusing a mirror outside the development worktree: {d}")
    if d == WORKTREE or d == ORIGINAL.resolve():
        raise MirrorError(f"refusing {d}")
    return d


def verify_mirror(dest: Path = DEFAULT_MIRROR, original: Path = ORIGINAL) -> dict:
    """Fail closed unless dest is the served tree plus exactly one btrace line."""
    d = Path(dest).resolve()
    orig = Path(original).resolve()
    if not d.is_dir():
        raise MirrorError(f"mirror missing: {d}")
    if sha256_file(orig / SERVER_REL) != ORIGINAL_SERVER_SHA256:
        raise MirrorError(f"served baseline changed: {orig / SERVER_REL} is not {ORIGINAL_SERVER_SHA256}")
    if not (d / MIRROR_MARKER).is_file():
        raise MirrorError(f"mirror has no {MIRROR_MARKER}: {d}")
    runtime = {p.name for p in d.iterdir()
               if p.name == "tmp" or p.name.startswith("strata-vision-")}
    extra = {p.name for p in d.iterdir()} - set(TREES) - {MIRROR_MARKER} - runtime
    if extra:
        raise MirrorError(f"unexpected entries in the mirror top level: {sorted(extra)}")
    files = 0
    total = 0
    for tree in TREES:
        want = _tree_files(orig, tree)
        got = _tree_files(d, tree)
        if set(want) != set(got):
            missing = sorted(set(want) - set(got))
            added = sorted(set(got) - set(want))
            raise MirrorError(f"{tree} entries differ: missing={missing[:5]} added={added[:5]}")
        for rel, sha in want.items():
            files += 1
            total += (d / tree / rel).stat().st_size
            if tree == "serve" and rel == "server.py":
                continue
            if got[rel] != sha:
                raise MirrorError(f"{tree}/{rel} does not match the served baseline")
    _check_server_diff(orig / SERVER_REL, d / SERVER_REL)
    return {
        "mirror": str(d),
        "original": str(orig),
        "original_server_sha256": ORIGINAL_SERVER_SHA256,
        "server_sha256": sha256_file(d / SERVER_REL),
        "files": files,
        "bytes": total,
        "btrace_line": BTRACE_LINE,
    }


def build_mirror(dest: Path = DEFAULT_MIRROR, original: Path = ORIGINAL) -> dict:
    d = _guard_dest(Path(dest))
    orig = Path(original).resolve()
    if sha256_file(orig / SERVER_REL) != ORIGINAL_SERVER_SHA256:
        raise MirrorError(f"served baseline changed: {orig / SERVER_REL} is not {ORIGINAL_SERVER_SHA256}")
    if d.exists():
        if not (d / MIRROR_MARKER).is_file():
            raise MirrorError(f"{d} exists and is not a previous mirror; refusing to delete it")
        shutil.rmtree(d)
    d.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    source: dict[str, dict[str, str]] = {}
    for tree in TREES:
        shutil.copytree(orig / tree, d / tree, ignore=ignore)
        source[tree] = _tree_files(orig, tree)
    server = d / SERVER_REL
    server.write_text(_insert_trace(server.read_text(encoding="utf-8")), encoding="utf-8")
    manifest = {
        "schema": 1,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "original": str(orig),
        "original_server_sha256": ORIGINAL_SERVER_SHA256,
        "server_sha256": sha256_file(server),
        "btrace_line": BTRACE_LINE,
        "trees": list(TREES),
        "source": source,
    }
    (d / MIRROR_MARKER).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return verify_mirror(d, orig)


def check_window_config(config: Path, mirror: Path) -> None:
    """The window config must not fall back to a path under the mirror through ROOT."""
    try:
        cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise MirrorError(f"cannot read window config {config}: {e}") from None
    args = [str(a) for a in cfg.get("args") or []]
    if "--tokenizer" in args:
        raise MirrorError("window config args carry --tokenizer; the engine does not "
                          "accept that flag, so the top-level tokenizer key is the "
                          "correct place")
    # --tokenizer is a server-only setting, not an engine flag.  The server turns
    # the config's top-level tokenizer into the engine tokenizer, so the window
    # config must still name an absolute path, but never as an engine argument.
    tokenizer = cfg.get("tokenizer")
    if not tokenizer:
        raise MirrorError("window config has no top-level tokenizer; a ROOT default "
                          "would leak into the mirror")
    if not Path(str(tokenizer)).is_absolute():
        raise MirrorError("window config tokenizer is relative; it would resolve "
                          f"under the mirror: {tokenizer}")
    for key in ("--pack", "--native"):
        if key not in args or args.index(key) + 1 >= len(args):
            raise MirrorError(f"window config has no {key}; a ROOT default would leak into the mirror")
    for key in ("--pack", "--native", "--expert-profile", "--dflash"):
        if key not in args:
            continue
        value = args[args.index(key) + 1]
        if not Path(value).is_absolute():
            raise MirrorError(f"window config {key} is relative; it would resolve under the mirror: {value}")
    for key in ("exe", "cwd", "log"):
        value = cfg.get(key)
        if value and not Path(str(value)).is_absolute():
            raise MirrorError(f"window config {key} is relative and would resolve under the mirror: {value}")
    cache = next((args[i + 1] for i, a in enumerate(args)
                  if a == "--conversation-cache-dir" and i + 1 < len(args)), None)
    if cache is None:
        cache = next((a.split("=", 1)[1] for a in args
                      if a.startswith("--conversation-cache-dir=")), None)
    if not cache:
        raise MirrorError("window config has no --conversation-cache-dir; the .sess capture cannot be bound")
    if not Path(cache).is_absolute():
        raise MirrorError(f"window conversation cache is relative: {cache}")
    if Path(cache).resolve().is_relative_to(Path(mirror).resolve()):
        raise MirrorError(f"window conversation cache must not live under the mirror: {cache}")


@contextlib.contextmanager
def boot_env(mirror: Path | None, window: bool):
    """Scope the child launcher's environment for one boot.

    window=True + mirror: verify the mirror, then select it and the btrace flag.
    window=False (or no mirror): strip the override and the trace so the champion
    restore always uses the original WORK even when the invoking shell exports them.
    The process environment is restored on success and on exception.
    """
    saved = {k: os.environ.get(k) for k in SCOPED_VARS}
    try:
        for key in SCOPED_VARS:
            os.environ.pop(key, None)
        summary = None
        if window and mirror is not None:
            summary = verify_mirror(mirror)
            os.environ["STRATA_PROD_WORK"] = str(Path(mirror).resolve())
            os.environ["STRATA_BATCH_TRACE"] = "1"
        yield summary
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def scoped_boot(run, super_boot, traced: bool, window: bool, mirror: Path | None):
    """Run one Runbook.boot with the solo-trace selection scoped to it."""
    with boot_env(mirror if window else None, window) as summary:
        if window and mirror is not None:
            check_window_config(run.window_config(), mirror)
        if getattr(run, "execute", False):
            record = {
                "window": window,
                "traced": traced,
                "selected": "mirror" if window and mirror is not None else "served-original",
                "mirror": str(Path(mirror).resolve()) if window and mirror is not None else None,
                "server_sha256": summary["server_sha256"] if summary else None,
                "original_server_sha256": summary["original_server_sha256"] if summary else None,
                "stripped": [k for k in SCOPED_VARS],
                "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            run.out.mkdir(parents=True, exist_ok=True)
            name = "solo-trace-window.json" if window else "solo-trace-clean.json"
            (run.out / name).write_text(json.dumps(record, indent=1), encoding="utf-8")
        return super_boot(traced=traced, window=window)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "verify"):
        one = sub.add_parser(name)
        one.add_argument("--dest", default=str(DEFAULT_MIRROR))
        one.add_argument("--original", default=str(ORIGINAL))
    sub.add_parser("path")
    args = ap.parse_args(argv)
    if args.cmd == "path":
        print(DEFAULT_MIRROR)
        return 0
    if args.cmd == "build":
        print(json.dumps(build_mirror(Path(args.dest), Path(args.original)), indent=1))
        return 0
    if args.cmd == "verify":
        print(json.dumps(verify_mirror(Path(args.dest), Path(args.original)), indent=1))
        return 0
    ap.error("unknown command")
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MirrorError as e:
        print(f"SOLO-TRACE MIRROR FAILED: {e}", file=sys.stderr, flush=True)
        sys.exit(2)
