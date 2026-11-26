#!/usr/bin/env python3
"""test_missing_boot_record.py - a missing boots/<key>.json is diagnosed as itself.

Bounded fix, 2026-11-26: --check W8 reported W8-A-pp-r0 (a WARMUP slot whose boot record had
been quarantined) as a RESTART, because run/<key>.supervisor.json still held a high generation
from earlier boots and the restart gate fired with no boot record to compare it against. A
missing record is its own diagnosis, and its severity follows the slot's role:

  warmup slot, record missing  -> WARNING naming the missing record (in no claim sample),
                                  and the restart gate does not apply to that key;
  claim slot,  record missing  -> HARD PROBLEM naming the missing record;
  record present               -> every existing gate unchanged (restart, GPU fault, tuple...).

Fixtures only: no boot is run, no GPU is touched, no evidence of a real window is written.
The synthetic out/ lives under bench/fault-va/out/missing-boot-record/ (see --keep).
"""
import contextlib
import io
import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
RPC = HERE.parent / "ab-v0210" / "rpcprof"
sys.path.insert(0, str(RPC))
import port_ab_legs as LEGS  # noqa: E402

OUT = HERE / "out" / "missing-boot-record"
SHAPE = "pp239k"
WARMUP = ("W1-A-pp-r0", "W1-B-pp-r0")
CLAIM = ("W1-A-pp-r1", "W1-B-pp-r1")


def build(case, *, drop=(), generation=None, events=None, log_extra=""):
    """A W1-shaped out/ with records for the warmups and the claims; drop=() boot records."""
    root = OUT / case
    if root.exists():
        shutil.rmtree(root)
    for bkey in WARMUP + CLAIM:
        arm = bkey.split("-")[1]
        gen = generation.get(bkey) if isinstance(generation, dict) else generation
        LEGS._fixture(root, bkey, arm, SHAPE,
                      generation=gen,
                      supervisor_events=events if gen else None,
                      log_extra=log_extra if bkey == CLAIM[0] else "")
    for bkey in drop:
        (root / "boots" / (bkey + ".json")).unlink()
    return root


def run(case, **kw):
    root = build(case, **kw)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = LEGS.check(root, "W1")
    return rc, buf.getvalue(), root


def show(name, rc, text, *, want_rc, want=(), forbid=()):
    hit = {w: (w in text) for w in want}
    bad = {f: (f in text) for f in forbid}
    ok = rc == want_rc and all(hit.values()) and not any(bad.values())
    print(("PASS " if ok else "FAIL ") + name + ": rc " + str(rc) + " (want " + str(want_rc) + ")")
    for w, found in hit.items():
        print("       " + ("found" if found else "MISSING") + ": " + w)
    for f, found in bad.items():
        if found:
            print("       WRONGLY PRESENT: " + f)
    for line in text.splitlines():
        if not line.startswith(("WARN:", "FAIL:", "VERDICT:")):
            continue
        # the fixture's own noise (no ended_epoch, page_cache not collected) is not what a
        # case is about; the diagnosis lines are printed whole
        if line.startswith("WARN:") and "MISSING BOOT RECORD" not in line:
            continue
        print("       | " + line)
    return ok


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []

    # Case 1 - baseline: every record present, generation 1: no problems, exit 0.
    rc, text, _ = run("case1-baseline-present")
    results.append(show("case1 record present, gen 1 -> no problems",
                        rc, text, want_rc=0, forbid=("FAIL:", "MISSING BOOT RECORD")))

    # Case 2 - record present, generation 3 with supervisor events: still a RESTART.
    rc, text, _ = run("case2-restart-present", generation=3,
                      events="gen 3 recovering: helper did not attach\n")
    results.append(show("case2 record present, gen 3 -> RESTART",
                        rc, text, want_rc=1, want=("RESTART", "supervisor event(s)"),
                        forbid=("MISSING BOOT RECORD",)))

    # Case 3 - record MISSING on a WARMUP slot, run/ at generation 2: warning, no restart.
    rc, text, _ = run("case3-warmup-missing", drop=WARMUP,
                      generation={bkey: 2 for bkey in WARMUP},
                      events="gen 2 recovering: helper did not attach\n")
    results.append(show("case3 warmup record missing, gen 2 -> WARNING, exit 0",
                        rc, text, want_rc=0, want=("WARN: W1-A-pp-r0: MISSING BOOT RECORD",
                                                   "the tuple was checked from the log"),
                        forbid=("FAIL:", "RESTART")))

    # Case 4 - record MISSING on a CLAIM slot: hard problem naming the missing record, exit 1.
    rc, text, _ = run("case4-claim-missing", drop=(CLAIM[0],))
    results.append(show("case4 claim record missing -> HARD problem, exit 1",
                        rc, text, want_rc=1,
                        want=("FAIL: W1-A-pp-r1: MISSING BOOT RECORD",),
                        forbid=("RESTART",)))

    # Case 5 - record present, GPU fault in the boot's own log segment: still a GPU fault.
    rc, text, _ = run("case5-gpu-fault-present",
                      log_extra="Memory access fault by GPU node-1 (Agent handle: 0x1)\n")
    results.append(show("case5 record present + Memory access fault -> GPU FAULT",
                        rc, text, want_rc=1,
                        want=("GPU FAULT", "GPU memory-access fault line(s)"),
                        forbid=("MISSING BOOT RECORD", "RESTART")))

    print("")
    print(str(sum(results)) + "/" + str(len(results)) + " cases passed (fixtures in "
          + str(OUT) + ")")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
