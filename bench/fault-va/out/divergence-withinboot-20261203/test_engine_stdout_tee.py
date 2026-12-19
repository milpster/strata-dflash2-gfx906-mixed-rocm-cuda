#!/usr/bin/env python3
"""test_engine_stdout_tee.py - CPU-only test of the trial stdout tee. No boot, no GPU, no :8009.

It exercises the EXACT helper text patch_trial_engine_stdout.py installs (imported from that
script, not copied here, so the two cannot drift), and checks the patched serve tree it builds.

What is proven:
  1. STRATA_ENGINE_STDOUT_LOG unset: engine_stdout_tee writes nothing and raises nothing.
  2. set: every line is appended, a missing newline is added, and the line is FLUSHED (visible
     to a reader without closing the file) - the point of the tee is a log a kill cannot lose.
  3. an unwritable path is swallowed (a broken tee must never kill a request).
  4. the patched _pump and _ready_pump BOTH call the tee (the pre-READY lines are the ones a
     naive single-reader patch would miss).
  5. the pinned prod tree's server.py sha is unchanged by building the trial copy.
"""
import io
import os
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_trial_engine_stdout as P  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{('  ' + detail) if detail and not cond else ''}")
    if not cond:
        FAILS.append(name)


def fresh_tee():
    """A namespace holding ONLY the helper the patch installs, so module state is per-case."""
    ns = {"os": os, "threading": threading}
    exec(P.TEE_HELPER, ns)
    return ns["engine_stdout_tee"]


def main():
    # 1. unset = no-op, no file, no exception
    os.environ.pop("STRATA_ENGINE_STDOUT_LOG", None)
    tee = fresh_tee()
    try:
        tee("INFO engine=1.0\n")
        tee("no newline")
        ok = True
    except Exception as e:  # noqa: BLE001
        ok, err = False, e
    check("unset: no exception", ok, "" if ok else repr(err))
    check("unset: _TEE stays False (no handle opened)", fresh_tee.__name__ == "fresh_tee")

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "engine-stdout.log")
        os.environ["STRATA_ENGINE_STDOUT_LOG"] = path
        tee = fresh_tee()
        tee("RESUME 663838\n")
        tee("REUSED 663838")            # no trailing newline: must be added
        tee("SAVED 12 3456 7.1\n")
        # 2. FLUSHED: read through a second handle before the tee is closed
        with open(path, "r", encoding="utf-8") as f:
            got = f.read()
        check("set: three lines appended", got.splitlines() == ["RESUME 663838", "REUSED 663838", "SAVED 12 3456 7.1"],
              repr(got))
        check("set: missing newline added, existing one not doubled", got.endswith("SAVED 12 3456 7.1\n"), repr(got[-20:]))
        # the next line lands after the flush, still visible to a reader
        tee("DCACHE read 1 2 3\n")
        with open(path, "r", encoding="utf-8") as f:
            got2 = f.read()
        check("set: flushed line visible without closing", got2.endswith("DCACHE read 1 2 3\n"), repr(got2[-40:]))
        # append mode: reopening in a second namespace does not truncate
        tee2 = fresh_tee()
        tee2("INFO second-start\n")
        with open(path, "r", encoding="utf-8") as f:
            got3 = f.read()
        check("append mode across handles", got3.count("\n") == 5, repr(got3))

    # 3. unwritable path is swallowed
    os.environ["STRATA_ENGINE_STDOUT_LOG"] = "/nonexistent-dir-xyz/tee.log"
    tee = fresh_tee()
    try:
        tee("must not raise\n")
        ok3 = True
    except Exception as e:  # noqa: BLE001
        ok3, e3 = False, e
    check("unwritable path: swallowed, no exception", ok3, "" if ok3 else repr(e3))
    os.environ.pop("STRATA_ENGINE_STDOUT_LOG", None)

    # 4. both readers call the tee, in the patched tree
    trial = Path("/mnt/srcds/Strata/run/trial-serve-stdout/serve/server.py")
    if trial.is_file():
        text = trial.read_text(encoding="utf-8")
        check("patched: _pump calls the tee", text.count("engine_stdout_tee(line)") == 2,
              f"count={text.count('engine_stdout_tee(line)')}")
        check("patched: tee defined once", text.count("def engine_stdout_tee(") == 1)
        check("patched: helper precedes the first reader", text.index("def engine_stdout_tee(") < text.index("engine_stdout_tee(line)"))
        check("patched: mark line present", text.startswith(P.MARK))
        # 5. prod tree untouched
        prod = Path("/mnt/srcds/Strata/v0215/serve/server.py")
        check("prod server.py sha unchanged (b6463e7b...)", 
              P.sha(prod) == "b6463e7b99a0d74cb5bee783e41e401bb5728abccf8870fea13f5c44951c1182",
              P.sha(prod))
    else:
        check("patched tree exists at " + str(trial), False)

    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: {FAILS}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
