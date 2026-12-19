#!/usr/bin/env python3
"""speed_window_leg_gate.py - the per-leg FOREIGN-TRAFFIC + completeness gate for the
speed-window / speed-compare / fillcheck leg runners.

WHY: a speed-window leg is only evidence if the engine served exactly the requests the
driver sent. If somebody else hit :8009 during the leg, the leg's numbers are
contaminated but the record still gets banked - silently. If the leg's own completion
lines are missing or the log slice is empty/truncated, the same is true in the other
direction. This gate counts the engine's own request-completion lines over the leg's
byte range and FAILS CLOSED: only "done == expected over a non-empty slice" passes.

WHERE THE MARKER LIVES (measured 2026-12-08, this boot route): the marker
`^[strata] done: ` is printed by the SERVER to its stdout. Under the pair-child boot
route (bench/ab-v0210/rpcprof/port_ab_boot.sh:74-75) the server stdout is redirected to
the BOOT log ($P_BLOG), NOT the engine log ($P_ELOG); the engine log carries the C++
engine's own lines and contains ZERO `[strata] done: ` lines. The served tree is
$WORK/serve -> v0215/serve, whose print site is v0215/serve/server.py:6876 (the REPO
tree's serve/server.py:6900 is the same literal but is not the tree that is served).
The pair supervisor parses the same marker from the boot log
(tools/mixed_gpu/pair_supervisor.py:45). So the byte range is the BOOT log's, captured
by the runner immediately before/after the driver call. (Offsets are raw bytes; NULs are
stripped AFTER slicing, so they never shift the offsets - engine/boot logs contain NUL
padding.)

USAGE
  # deterministic mode (what the runners use): poll the boot log until the expected
  # completion lines have flushed, bounded by --wait-seconds; a timeout INVALIDs the leg.
  speed_window_leg_gate.py --record R.json --blog B.log --bs N [--wait-seconds 30]
  # fixed slice (proof / replay): evaluate exactly B.log[bs:be].
  speed_window_leg_gate.py --record R.json --blog B.log --bs N --be M

  expected = len(record["requests"])   (the number of requests the driver fired)
  done     = count of `^[strata] done: ` lines in the (grown) B.log[bs:be]

  IMPOSSIBLE (record missing)          -> exit 4   (no record to grade)
  record exists but cannot be parsed   -> exit 6 -> INVALID (malformed record, not missing)
  BLOG unreadable                      -> exit 5 -> INVALID
  empty or truncated byte slice        -> exit 6 -> INVALID
  done <  expected  (missing completes)-> exit 3 -> INVALID (missing completions)
  done >  expected  (outside traffic)  -> exit 2 -> INVALID (FOREIGN-TRAFFIC)
  done == expected, non-empty slice    -> exit 0 -> CLEAN

Every INVALID outcome writes the <record>.INVALID sibling so the invalidation can be
consumed (readers refuse a record whose sibling exists). The record itself is never
modified - its measured numbers are left exactly as written.

THE EXIT CODES ARE ONLY MEANINGFUL FOR A RECORD. The legacy window runners
(fire_pristine_leg_window_20261208.sh, fire_gpu_stage_profile_window_20261208.sh,
fire_boxspeed_costshift_window_20261208.sh) additionally exit non-zero on process or
service failures that carry no record; their process exit status is by design not
record-based. That is deliberate and out of scope for this gate - do not "unify" the
two exit vocabularies.

WHY AN UNPARSEABLE RECORD IS CODE 6 AND NOT CODE 4. Code 4 is documented as IMPOSSIBLE:
the record is missing, so there is nothing to grade and nothing to mark. A record that
EXISTS but cannot be parsed is a different condition: an input the gate was asked to
grade and refused. It is a malformed record, the same family as a JSON value that is not
an object (also code 6), so it writes its .INVALID sibling and returns 6. Three inputs
used to escape the parse site (a truncated record exited 4 with no marker, invalid UTF-8
and decoder nesting overflow each exited 1 with a traceback and no marker): the parse
except is now (OSError, ValueError, RecursionError) - ValueError covers both
json.JSONDecodeError and UnicodeDecodeError, and RecursionError is neither - so no
unparseable record can crash the gate. If the record's directory is not writable the
marker cannot exist: write_invalid then prints one line naming the record and returns,
and the gate still exits with the code it chose (6 malformed, 2 foreign, ...), so the leg
is refused on the exit code alone.
"""
import argparse
import json
import os
import re
import sys
import time

DONE_LINE = re.compile(rb"(?m)^\[strata\] done: ")


def read_slice(blog: str, bs: int, be: int) -> bytes:
    with open(blog, "rb") as f:
        f.seek(bs)
        raw = f.read(max(be - bs, 0))
    # strip NULs only now: the offsets above were taken on the raw stream
    return raw.replace(b"\x00", b"")


def count_done(blog: str, bs: int, be: int) -> int:
    return len(DONE_LINE.findall(read_slice(blog, bs, be)))


def write_invalid(record: str, rec: dict, reason: str, verdict: str,
                  expected: int, done: int, blog: str, bs: int, be: int) -> str:
    # The marker is one-way ON PURPOSE: this gate writes a .INVALID sibling and never
    # removes one. A later run that grades the same record CLEAN therefore leaves any
    # existing marker in place, so an invalidated record can never be resurrected as
    # evidence by re-running the gate. The safe direction is to keep the refusal; clear
    # a marker only by hand after re-measuring the leg. Do NOT "fix" this by deleting
    # the sibling on a CLEAN result.
    invalid = record + ".INVALID"
    payload = {
        "record": os.path.abspath(record),
        # R5: a non-object record (scalar/list/null) still gets a marker; there is no
        # arm/leg to name, but the .INVALID sibling is what the readers refuse on.
        "arm": rec.get("arm") if isinstance(rec, dict) else None,
        "leg": rec.get("leg") if isinstance(rec, dict) else None,
        "reason": reason,
        "requests": expected,
        "done_lines": done,
        "blog": os.path.abspath(blog),
        "blog_range": [bs, be],
        "verdict": verdict,
    }
    # The marker is the refusal signal, but the write itself can fail: a read-only
    # record directory raises EACCES on open(). That must never reach the console as a
    # traceback with no message and no marker (it did, on every INVALID path). Print ONE
    # unmissable line naming the record that could not be marked - the channel the
    # driver captures - and return. The caller's exit code is unchanged, so the leg is
    # still refused on the rc alone when no marker can exist.
    try:
        with open(invalid, "w") as f:
            json.dump(payload, f, indent=1)
    except OSError as e:
        print(f"LEG GATE: CANNOT WRITE MARKER - marker NOT written for "
              f"{os.path.abspath(record)}: {e} (no traceback; the leg is still refused "
              f"by the gate's non-zero exit code)", flush=True)
        return invalid
    return invalid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True, help="the leg record JSON the driver wrote")
    ap.add_argument("--blog", required=True, help="the boot log (server stdout) for this boot")
    ap.add_argument("--bs", type=int, required=True, help="boot-log byte offset before the call")
    ap.add_argument("--be", type=int, default=None,
                    help="boot-log byte offset after the call; omit to poll until the "
                         "expected completions have flushed (bounded by --wait-seconds)")
    ap.add_argument("--wait-seconds", type=float, default=30.0,
                    help="bounded poll for the completions when --be is omitted (default 30)")
    a = ap.parse_args()

    if not os.path.exists(a.record):
        print(f"LEG GATE: {os.path.basename(a.record)} MISSING - the driver wrote no record "
              f"(a failed leg cannot be banked)", flush=True)
        return 4
    try:
        with open(a.record) as f:
            rec = json.load(f)
    except (OSError, ValueError, RecursionError) as e:
        # The record EXISTS but cannot be parsed: truncated JSON, invalid UTF-8, or
        # nesting deep enough to overflow the decoder's recursion limit. That is not
        # IMPOSSIBLE (code 4 = no record to grade), because there is a record and it
        # was asked to be graded. It is a malformed record, like the non-object case
        # below, so it takes code 6 and writes the .INVALID sibling. ValueError covers
        # json.JSONDecodeError and UnicodeDecodeError; RecursionError is neither, hence
        # its own arm. Nothing here may escape as a traceback with the record unmarked.
        inv = write_invalid(a.record, None, "unparseable-record", "INVALID", 0, 0,
                            a.blog, a.bs, a.be if a.be is not None else a.bs)
        print(f"LEG GATE {os.path.basename(a.record)}: record exists but cannot be parsed "
              f"({type(e).__name__}: {e}) -> Leg INVALID "
              f"({os.path.basename(inv)}); not banked.", flush=True)
        return 6
    # R5: the record must be a JSON object. A scalar, list or null has no schema to
    # grade; reject it explicitly as malformed (code 6) with a .INVALID sibling and a
    # one-line message naming the actual JSON type - never an AttributeError/rc 1 that
    # leaves the record unmarked.
    if not isinstance(rec, dict):
        inv = write_invalid(a.record, rec, "malformed-record", "INVALID", 0, 0,
                            a.blog, a.bs, a.be if a.be is not None else a.bs)
        print(f"LEG GATE {os.path.basename(a.record)}: record JSON is "
              f"{type(rec).__name__}, not an object -> Leg INVALID "
              f"({os.path.basename(inv)}); not banked.", flush=True)
        return 6

    name = f"{rec.get('arm', '?')}/{rec.get('leg', '?')}"

    def schema_invalid(reason: str, detail: str) -> int:
        inv = write_invalid(a.record, rec, reason, "INVALID", 0, 0,
                            a.blog, a.bs, a.be if a.be is not None else a.bs)
        print(f"LEG GATE {name}: {detail} Leg INVALID ({os.path.basename(inv)}); "
              f"not banked.", flush=True)
        return 6

    # R4: the record schema is validated, not coerced. 'requests' must be a non-empty
    # list of request objects (ab9_driver always writes dicts). A string, dict, int or
    # any other type is INVALID - do NOT widen accepted input (a string/dict of the
    # matching length used to read as CLEAN, an int traced back with rc 1).
    reqs = rec.get("requests")
    if reqs is None:
        return schema_invalid("no-requests", "record carries no 'requests' field.")
    if not isinstance(reqs, list):
        return schema_invalid("malformed-requests",
                              f"record 'requests' is {type(reqs).__name__}, not a list.")
    if not reqs:
        return schema_invalid("no-requests", "record carries 0 requests - nothing to grade.")
    if not all(isinstance(r, dict) for r in reqs):
        return schema_invalid("malformed-requests",
                              "record 'requests' is not a list of request objects.")
    expected = len(reqs)

    def unreadable(e: OSError) -> int:
        # R1: every read/stat failure of the boot log is caught here and becomes the
        # defined unreadable code (5) WITH a .INVALID sibling - never a traceback that
        # leaves the record unmarked for a later reader.
        inv = write_invalid(a.record, rec, "unreadable-blog", "INVALID", expected, 0,
                            a.blog, a.bs, a.bs)
        print(f"LEG GATE {name}: cannot read boot log {a.blog}: {e} -> Leg INVALID "
              f"({os.path.basename(inv)}); not banked.", flush=True)
        return 5

    # A leg slice is only evidence when the boot log can be read and the slice is not
    # shorter than the bytes the boot actually appended. Unreadable -> INVALID, not pass.
    try:
        size = os.path.getsize(a.blog)
    except OSError as e:
        return unreadable(e)

    if a.be is None:
        # Deterministic flush: poll the appended region until the expected number of
        # completion lines has landed, or the bounded timeout expires. No fixed sleep.
        deadline = time.monotonic() + max(a.wait_seconds, 0.0)
        be = size
        while True:
            try:
                cur = os.path.getsize(a.blog)
                if cur >= a.bs:
                    be = cur
                done = count_done(a.blog, a.bs, be)
            except OSError as e:
                return unreadable(e)
            if done >= expected:
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    else:
        be = a.be

    # Truncated: the slice asks for bytes the log does not (yet) hold. This is exactly
    # the "wrong --blog path" / short-file case that used to read as an empty pass.
    # In poll mode the slice is whatever grew, so refresh the size the slice is checked
    # against (a growing log must not read as truncated against a stale size).
    if a.be is None:
        try:
            size = os.path.getsize(a.blog)
        except OSError as e:
            return unreadable(e)
    if be > size:
        inv = write_invalid(a.record, rec, "truncated-slice", "INVALID", expected, 0,
                            a.blog, a.bs, be)
        print(f"LEG GATE {name}: slice {a.bs}..{be} runs past the boot log end ({size}) -> "
              f"TRUNCATED. Leg INVALID ({os.path.basename(inv)}); not banked.", flush=True)
        return 6
    if be <= a.bs:
        inv = write_invalid(a.record, rec, "empty-slice", "INVALID", expected, 0,
                            a.blog, a.bs, be)
        print(f"LEG GATE {name}: slice {a.bs}..{be} is EMPTY (no bytes appended) -> "
              f"Leg INVALID ({os.path.basename(inv)}); not banked.", flush=True)
        return 6

    try:
        done = count_done(a.blog, a.bs, be)
    except OSError as e:
        return unreadable(e)
    rng = f"{a.bs}..{be}"
    if done > expected:
        inv = write_invalid(a.record, rec, "foreign-traffic", "FOREIGN-TRAFFIC", expected,
                            done, a.blog, a.bs, be)
        print(f"LEG GATE {name}: requests={expected} done={done} range={rng} -> "
              f"FOREIGN-TRAFFIC: {done - expected} completion(s) the driver did NOT send "
              f"inside the leg. Leg INVALID ({os.path.basename(inv)}); not banked.",
              flush=True)
        return 2
    if done < expected:
        inv = write_invalid(a.record, rec, "missing-completions", "INVALID", expected,
                            done, a.blog, a.bs, be)
        print(f"LEG GATE {name}: requests={expected} done={done} range={rng} -> "
              f"MISSING-COMPLETIONS: {expected - done} completion(s) never landed in the "
              f"leg slice (wrong --blog, truncated run, or a lost flush). Leg INVALID "
              f"({os.path.basename(inv)}); not banked.", flush=True)
        return 3

    # Deliberate: a CLEAN grade does NOT remove an existing <record>.INVALID sibling
    # (see write_invalid). The stale marker keeps the record refused by every reader;
    # it is the safe direction and is never a resurrection path. Removing it is a
    # manual operator action after a fresh measurement.
    print(f"LEG GATE {name}: requests={expected} done={done} range={rng} -> CLEAN", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
