#!/usr/bin/env python3
"""leg_records.py - pick VALID leg records and refuse invalidated ones.

WHY: a record is invalidated by its `<record>.INVALID` sibling, which
bench/fault-va/speed_window_leg_gate.py writes when a leg is foreign-traffic / short /
empty / truncated. Nothing used to read that sibling, and the evidence reader picked the
NEWEST mtime across records/*/ - so a re-fire that got invalidated could still be consumed
as valid. Readers must therefore filter invalidated records and prefer a valid one
EXPLICITLY (by run id, not by mtime), and refuse when only invalidated candidates exist.

Layouts: the fixed runners write records/<RUN_ID>/<name>; the legacy runs wrote the flat
records/<name>. Both are considered, run-scoped first.

CLI:  leg_records.py --base BASE --name NAME   # prints a valid record path, or exits 2
"""
import argparse
import glob
import os
import sys


def is_invalidated(path: str) -> bool:
    """True when the gate marked this record invalid (sibling .INVALID exists)."""
    return os.path.exists(path + ".INVALID")


def candidates(base: str, name: str):
    """All record paths for NAME: run-scoped (records/<RUN_ID>/<name>) then flat."""
    run = sorted(glob.glob(os.path.join(base, "records", "*", name)))
    flat = os.path.join(base, "records", name)
    out = list(run)
    if os.path.exists(flat):
        out.append(flat)
    return out


def select_valid(base: str, name: str):
    """Return (path, candidates). path is the newest VALID run-scoped record, else a valid
    flat record, else None (an invalidated / missing record must not be consumed)."""
    cands = candidates(base, name)
    run_valid = [c for c in cands if os.path.dirname(c) != os.path.join(base, "records")
                 and not is_invalidated(c)]
    if run_valid:
        # run ids are timestamp-prefixed, so sorted()[-1] is the newest run by name, not
        # by filesystem mtime - deterministic and independent of copy time.
        return run_valid[-1], cands
    flat = os.path.join(base, "records", name)
    if os.path.exists(flat) and not is_invalidated(flat):
        return flat, cands
    return None, cands


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    path, cands = select_valid(a.base, a.name)
    if path is None:
        print(f"no VALID record for {a.name} under {a.base}/records "
              f"(candidates: {cands or 'none'})", file=sys.stderr)
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
