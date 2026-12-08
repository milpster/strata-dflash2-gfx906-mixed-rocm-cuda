#!/usr/bin/env python3
"""speed_window_leg_gate.py - the per-leg FOREIGN-TRAFFIC gate for speed_window_20261208.sh.

WHY: a speed-window leg is only evidence if the engine served exactly the requests the
driver sent. If somebody else hit :8009 during the leg, the leg's numbers are contaminated
but the record still gets banked - silently. This gate counts the engine's own
request-completion lines over the leg's byte range and fails the leg when more completions
appear than the driver fired.

WHERE THE MARKER LIVES (measured 2026-12-08, this boot route): the marker
`^[strata] done: ` is printed by the SERVER (serve/server.py:6900) to the server's stdout.
Under the pair-child boot route (bench/ab-v0210/rpcprof/port_ab_boot.sh:74-75) the server
stdout is redirected to the BOOT log ($P_BLOG), NOT the engine log ($P_ELOG). The engine
log carries the C++ engine's own lines and contains ZERO `[strata] done: ` lines. The
pair supervisor parses the same marker from the boot log (tools/mixed_gpu/pair_supervisor.py:45).
So the byte range is the BOOT log's, captured by the runner immediately before/after the
driver call. (Offsets are raw bytes; NULs are stripped AFTER slicing, so they never shift
the offsets - engine/boot logs contain NUL padding.)

USAGE
  speed_window_leg_gate.py --record R.json --blog B.log --bs N --be N

  expected = len(record["requests"])   (the number of requests the driver fired)
  done     = count of `^[strata] done: ` lines in B.log[bs:be]

  done > expected  -> FOREIGN-TRAFFIC: write <record>.INVALID and exit 2
  done == expected -> CLEAN, exit 0
  done <  expected -> SHORT-COUNT warning (the leg did not log every completion), exit 0

The record itself is never modified - its measured numbers are left exactly as written.
"""
import argparse
import json
import os
import re
import sys

DONE_LINE = re.compile(rb"(?m)^\[strata\] done: ")


def count_done(blog: str, bs: int, be: int) -> int:
    with open(blog, "rb") as f:
        f.seek(bs)
        raw = f.read(max(be - bs, 0))
    # strip NULs only now: the offsets above were taken on the raw stream
    raw = raw.replace(b"\x00", b"")
    return len(DONE_LINE.findall(raw))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True, help="the leg record JSON the driver wrote")
    ap.add_argument("--blog", required=True, help="the boot log (server stdout) for this boot")
    ap.add_argument("--bs", type=int, required=True, help="boot-log byte offset before the call")
    ap.add_argument("--be", type=int, required=True, help="boot-log byte offset after the call")
    a = ap.parse_args()

    if not os.path.exists(a.record):
        print(f"LEG GATE: {os.path.basename(a.record)} MISSING - the driver wrote no record "
              f"(a failed leg cannot be banked)", flush=True)
        return 4
    with open(a.record) as f:
        rec = json.load(f)
    expected = len(rec.get("requests") or [])
    name = f"{rec.get('arm', '?')}/{rec.get('leg', '?')}"
    try:
        done = count_done(a.blog, a.bs, a.be)
    except OSError as e:
        print(f"LEG GATE {name}: cannot read boot log {a.blog}: {e}", flush=True)
        return 5

    rng = f"{a.bs}..{a.be}"
    if done > expected:
        verdict = {
            "record": os.path.abspath(a.record),
            "arm": rec.get("arm"),
            "leg": rec.get("leg"),
            "reason": "foreign-traffic",
            "requests": expected,
            "done_lines": done,
            "blog": os.path.abspath(a.blog),
            "blog_range": [a.bs, a.be],
            "verdict": "FOREIGN-TRAFFIC",
        }
        invalid = a.record + ".INVALID"
        with open(invalid, "w") as f:
            json.dump(verdict, f, indent=1)
        print(f"LEG GATE {name}: requests={expected} done={done} range={rng} -> "
              f"FOREIGN-TRAFFIC: {done - expected} completion(s) the driver did NOT send "
              f"inside the leg. Leg INVALID ({os.path.basename(invalid)}); not banked.",
              flush=True)
        return 2
    if done < expected:
        print(f"LEG GATE {name}: requests={expected} done={done} range={rng} -> "
              f"SHORT-COUNT (warning): fewer completions logged than requests fired; the leg "
              f"did not log every completion - check the engine/server log.", flush=True)
        return 0
    print(f"LEG GATE {name}: requests={expected} done={done} range={rng} -> CLEAN", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())