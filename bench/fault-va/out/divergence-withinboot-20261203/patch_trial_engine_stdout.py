#!/usr/bin/env python3
"""patch_trial_engine_stdout.py - build a TRIAL copy of the pinned serve tree whose reader tees
the ENGINE'S STDOUT into a file.

WHY A PATCH AND NOT A SHELL REDIRECT (verified 2026-12-03)
  serve/server.py starts the engine with
      popen(..., stdin=PIPE, stdout=subprocess.PIPE, stderr=self.log)
  (v0215/serve/server.py:1302-1304). The engine's STDERR already lands in the boot config's
  .log; its STDOUT is a PIPE owned by the server and _pump() drains it, routes the protocol
  lines (T/PP/DONE/ERR/STAT/BT/BDONE/BSTAT/PSTAT/READY/INFO/RESUME/REUSED/SAVED/RESTORED/
  DCACHE) and DROPS the rest (v0215/serve/server.py:1490-1537). No redirect in
  sep-trial-launcher.sh or diag_boot.sh can reach that pipe: the fd belongs to the server
  process. That is why every captured elog so far held stderr only (G5's symptom).

WHAT THIS DOES
  Copies <work>/serve to <dest>/serve, symlinks <work>/strata_control and <work>/tools (the
  server resolves ROOT = parents[1] and imports both), and inserts a module-level tee that
  appends every stdout line it reads to $STRATA_ENGINE_STDOUT_LOG. Both readers are covered:
  _ready_pump (the lines up to READY) and _pump (everything after).

  PROD IS NOT TOUCHED. The pinned tree <work> is read only. The trial tree is rebuilt from it
  on every call, so it can never drift. With STRATA_ENGINE_STDOUT_LOG unset the tee is a
  no-op, which is why the same file is safe to run in any lane.

WHAT THE TEE BUYS, HONESTLY
  The serve-path diagnostics the oracle hoped to recover (STRATA_ROUTE_STATS /
  STRATA_VERIFY_PROFILE summary: "window cost (ms/round)", "accepted per round", "adaptive
  tier") are printed at generate.cpp:26053-26089, which is OUTSIDE the serve block
  (generate.cpp:12037-24544, which ends in return 0). They are one-shot-path output and do
  NOT exist on --serve at any redirect. What the tee does deliver is the serve path's own
  stdout protocol and state lines: RESUME, REUSED, SAVED, RESTORED, DCACHE, INFO - the
  cache and session facts a leg's forensics needs, which no captured elog has ever held.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

TEE_HELPER = '''

_TEE_LOCK = threading.Lock()
_TEE = None      # False once looked up and off; a file object when STRATA_ENGINE_STDOUT_LOG is set


def engine_stdout_tee(line: str) -> None:
    """STRATA_ENGINE_STDOUT_LOG: also append the engine's STDOUT line to this file.

    The engine's stderr goes to the boot log (Popen(stderr=log)); its stdout is this server's
    protocol pipe and was read and dropped here, so no captured stream ever held the state
    lines it carries (RESUME/REUSED/SAVED/RESTORED/DCACHE/INFO). Set by the TRIAL launcher
    only; unset in every prod start, where this is a no-op.
    """
    global _TEE
    if _TEE is None:
        with _TEE_LOCK:
            if _TEE is None:
                path = os.environ.get("STRATA_ENGINE_STDOUT_LOG")
                try:
                    _TEE = open(path, "a", encoding="utf-8", errors="replace") if path else False
                except OSError:
                    _TEE = False
    if _TEE is False:
        return
    try:
        _TEE.write(line if line.endswith("\\n") else line + "\\n")
        _TEE.flush()
    except OSError:
        pass
'''

ANCHOR_BTRACE = '''def btrace(*a):
    if _BTRACE:
        print("[batch-trace]", threading.get_ident() % 10000, *a, file=sys.stderr, flush=True)
'''

ANCHOR_PUMP = '''        for line in proc.stdout:
            # checked before batch routing: a fatal line is never a slot's own
'''

ANCHOR_READY = '''            for line in proc.stdout:
                out.put(line)
'''

PATCH_PUMP = '''        for line in proc.stdout:
            engine_stdout_tee(line)
            # checked before batch routing: a fatal line is never a slot's own
'''

PATCH_READY = '''            for line in proc.stdout:
                engine_stdout_tee(line)
                out.put(line)
'''

MARK = "# [trial-stdout-tee] added by patch_trial_engine_stdout.py - prod tree untouched"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def once(text: str, anchor: str, name: str) -> int:
    n = text.count(anchor)
    if n != 1:
        print(f"REFUSING: anchor {name} occurs {n} times, expected exactly 1 "
              f"(the pinned serve tree changed; re-derive the patch)", file=sys.stderr)
        raise SystemExit(2)
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="the pinned tree (read only), e.g. /mnt/srcds/Strata/v0215")
    ap.add_argument("--dest", required=True, help="the trial tree to build")
    a = ap.parse_args()

    work, dest = Path(a.work).resolve(), Path(a.dest).resolve()
    src_server = work / "serve" / "server.py"
    if not src_server.is_file():
        print(f"REFUSING: {src_server} is not a file", file=sys.stderr)
        return 2
    if work == dest:
        print("REFUSING: --dest is the pinned tree; prod must never be modified", file=sys.stderr)
        return 2
    for need in ("strata_control", "tools"):
        if not (work / need).is_dir():
            print(f"REFUSING: {work / need} is missing (server.py imports it from ROOT)", file=sys.stderr)
            return 2

    src_sha = sha(src_server)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copytree(work / "serve", dest / "serve",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("strata_control", "tools"):
        os.symlink(work / name, dest / name)

    text = (dest / "serve" / "server.py").read_text(encoding="utf-8")
    once(text, ANCHOR_BTRACE, "btrace")
    once(text, ANCHOR_PUMP, "_pump reader")
    once(text, ANCHOR_READY, "_ready_pump reader")
    text = text.replace(ANCHOR_BTRACE, ANCHOR_BTRACE + TEE_HELPER, 1)
    text = text.replace(ANCHOR_PUMP, PATCH_PUMP, 1)
    text = text.replace(ANCHOR_READY, PATCH_READY, 1)
    (dest / "serve" / "server.py").write_text(MARK + "\n" + text, encoding="utf-8")

    out_sha = sha(dest / "serve" / "server.py")
    # syntax check in memory: py_compile refuses /dev/null as cfile, and a .pyc here would be a
    # second artifact to keep in step with the copy.
    compile((dest / "serve" / "server.py").read_text(encoding="utf-8"),
            str(dest / "serve" / "server.py"), "exec")

    print(f"trial serve tree: {dest}")
    print(f"  source (prod, unmodified): {src_server} sha256={src_sha}")
    print(f"  patched copy:              {dest}/serve/server.py sha256={out_sha}")
    print(f"  strata_control, tools:     symlinked to {work}")
    print("  tee lines present:")
    for probe in ("def engine_stdout_tee(", "engine_stdout_tee(line)"):
        print(f"    {probe!r}: {(dest / 'serve' / 'server.py').read_text(encoding='utf-8').count(probe)} occurrence(s)")
    print(f"  prod sha unchanged: {sha(src_server) == src_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
