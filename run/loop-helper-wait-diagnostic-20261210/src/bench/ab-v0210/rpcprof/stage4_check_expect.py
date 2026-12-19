#!/usr/bin/env python3
"""stage4_check_expect.py - read a stage-4 boot's own words and check them against the arm's
expectations.  Read-only: it opens the log files it is given, greps them, and touches nothing else -
no boot, no port, no process, no config.

Why it exists: the diag harness's per-boot environ capture is broken (diag_boot.sh:144-145, the
addendum's correction #2), so the arm CONFIG is the only artifact-backed proof of what a leg asked
for.  The other half of that proof is what the engine PRINTED - the armed notice, the serve line, the
placement note, the refusal.  This turns bench/ab-v0210/rpcprof/stage4-arm-expectations.json into a
verdict on a console/engine log, so "it booted" is never accepted in place of "it booted the arm".

The F3 doc's rule, encoded: the serial fallback line must NOT appear on a windows arm (that is the
silent degradation class), and the refusal is a RESULT on p0, never a silent pass.

Usage:
  stage4_check_expect.py ARM --console <logs/stage4-<arm>-engine.log> [--helper <helper.log>]
                              [--engine-sha <sha256 from the identity record>]
  stage4_check_expect.py --list
ARM is one of a0b a1 a2 a0 p0 a3.  Exit 0 when every checkable expectation holds, 1 otherwise
(a pattern whose scope's log was not supplied is SKIPped and named, never counted as a pass).
"""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
EXPECT = HERE / "stage4-arm-expectations.json"


def find(needle, blob):
    """1-based line numbers of a plain-substring match (the strings are engine literals)."""
    return [i for i, line in enumerate(blob.splitlines(), 1) if needle in line]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", nargs="?")
    ap.add_argument("--console", help="the arm's engine elog (engine stderr lands there, server.py:1332/1363-1364 - NOT the boot console)")
    ap.add_argument("--helper", help="the helper log (the supervisor's helper_log path)")
    ap.add_argument("--engine-sha", help="the engine sha256 the boot asserted (identity record or /proc)")
    ap.add_argument("--list", action="store_true", help="list the arms and their patterns")
    a = ap.parse_args()

    doc = json.loads(EXPECT.read_text())
    pats, arms = doc["patterns"], doc["arms"]
    if a.list or not a.arm:
        for name, spec in arms.items():
            print(f"{name:4s} {spec['key']:11s} exit={spec['expect_exit']} "
                  f"present={spec['present']} absent={spec['absent']}")
            print(f"     {spec['role']}")
        return 0
    if a.arm not in arms:
        print(f"unknown arm {a.arm!r}; known: {sorted(arms)}", file=sys.stderr)
        return 2
    spec = arms[a.arm]

    blobs = {}
    if a.console:
        blobs["engine"] = pathlib.Path(a.console).read_text(errors="replace")
    if a.helper:
        blobs["helper"] = pathlib.Path(a.helper).read_text(errors="replace")

    print(f"stage4_check_expect: arm {a.arm} ({spec['key']}) - {spec['role']}")
    fails = skips = 0
    for kind, names in (("present", spec["present"]), ("absent", spec["absent"])):
        for name in names:
            scope, text = pats[name]["scope"], pats[name]["text"]
            blob = blobs.get(scope)
            if blob is None:
                print(f"    SKIP    {kind:7s} {name:16s} [{scope} log not supplied]")
                skips += 1
                continue
            hits = find(text, blob)
            if kind == "present":
                ok = bool(hits)
                where = f"line {hits[0]}" if hits else "NOT FOUND"
            else:
                ok = not hits
                where = "absent (correct)" if not hits else f"PRESENT at line {hits[0]}"
            print(f"    {'PASS' if ok else 'FAIL'}    {kind:7s} {name:16s} {where}")
            fails += (not ok)

    if a.engine_sha:
        want = doc["_pin"]["engine_sha16"]
        got = a.engine_sha.strip().lower()
        ok = got.startswith(want)
        print(f"    {'PASS' if ok else 'FAIL'}    pin     engine sha16      {got[:16]} vs {want} "
              f"({'MATCHES' if ok else 'DIFFERS FROM'} run/stage4-pin)")
        fails += (not ok)
    else:
        print("    SKIP    pin     engine sha16      [--engine-sha not supplied; diag_boot.sh already "
              "asserts the full sha against WANT_SHA]")
        skips += 1

    if spec["expect_exit"] is not None:
        print(f"    expect  engine exit {spec['expect_exit']} - record it from the boot console/records")
    if spec.get("procedure"):
        print(f"    note    {spec['procedure']}")

    print(f"stage4_check_expect: {'PASS' if fails == 0 else f'FAIL ({fails})'}"
          + (f", {skips} skipped" if skips else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
