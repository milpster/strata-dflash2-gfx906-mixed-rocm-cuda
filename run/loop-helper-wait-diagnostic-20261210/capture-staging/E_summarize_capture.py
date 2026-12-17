#!/usr/bin/env python3
"""E. Two-mode summary for the helper-wait capture.

mode 1  --engine-log PATH   parse "strata helper-wait:" records (decode tier), the cap line,
        the decode timing line and the final per-request helper counter line.
mode 2  --nsys-sqlite PATH  parse an nsys SQLite export: CUDA kernel and runtime API spans,
        grouped by name.  It also reads <capture>/clock-pair.txt (or --clock-pair) and the
        export's TARGET_INFO_SESSION_START_TIME.utcEpochNs and prints the clock offset and the
        decode-start -> first-span latency; a missing file or anchor prints one line and changes
        nothing else.

Both may be given. This tool never subtracts timestamps between the two sources: the engine
at_ms is the engine process's steady_clock and nsys uses its own clock. Correlate by order only.

Failure behaviour: a missing, empty, corrupt or unsupported export exits 3 (unreadable) or 4
(no recognised data) with one stderr line; the nsys block is printed only after every query
succeeded, so a failed capture never leaves a capture-looking summary. An export with CUPTI
tables but zero captured kernel spans also exits 4: a silent helper is loud instead of reading
as a clean capture, and one line reports the engine-side helper request count next to the zero.
All export queries share one 300 s deadline, well under the adapter's 600 s call timeout.

Exit: 0 ok; 2 usage; 3 unreadable/missing/unsupported input or query timeout; 4 no recognised
data or zero captured spans.
"""
import argparse
import os
import re
import sqlite3
import sys
import time

REC = re.compile(
    r"^strata helper-wait: dev CUDA(-?\d+) layer (-?\d+) htok (\d+) rows (\d+) "
    r"take ([0-9.]+) ms finish ([0-9.]+) ms frames (\d+) parked (\d+) valid (\d+) "
    r"rc (-?\d+) at (-?\d+) ms thr (\d+)$")
CAP = re.compile(
    r"^strata helper-wait: dev CUDA(-?\d+) records capped at (\d+) on thr (\d+) at (-?\d+) ms$")
DECODE = re.compile(r"strata decode timing: (\d+) windows,")
HELPER = re.compile(
    r"helper=reqs=(\d+) rows=(\d+) bytes=(\d+) timeouts=(\d+) fallbacks=(\d+)")

NSYS_BUDGET_S = 300.0  # hard stop for every export query, under the adapter's 600 s


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    k = max(1, int(-(-p * len(ordered) // 100)))  # nearest rank
    return ordered[min(k, len(ordered)) - 1]


def fmt_set(values):
    if not values:
        return "n=0"
    return ("n=%d min=%.3f p50=%.3f p90=%.3f max=%.3f"
            % (len(values), min(values), percentile(values, 50),
               percentile(values, 90), max(values)))


def summarize_engine(path, offset, layer_split):
    try:
        with open(path, "rb") as fh:
            fh.seek(offset)
            text = fh.read().decode("utf-8", errors="replace")
    except OSError as e:
        print("engine-log: cannot read %s: %s" % (path, e), file=sys.stderr)
        return 3, None
    records = []
    caps = []
    decode_windows = None
    helper = None
    for line in text.splitlines():
        m = REC.match(line)
        if m:
            records.append(dict(dev=int(m.group(1)), layer=int(m.group(2)),
                                htok=int(m.group(3)), rows=int(m.group(4)),
                                take=float(m.group(5)), finish=float(m.group(6)),
                                frames=int(m.group(7)), parked=int(m.group(8)),
                                valid=int(m.group(9)), rc=int(m.group(10)),
                                at=int(m.group(11)), thr=int(m.group(12))))
            continue
        m = CAP.match(line)
        if m:
            caps.append(dict(dev=int(m.group(1)), cap=int(m.group(2)),
                             thr=int(m.group(3)), at=int(m.group(4))))
            continue
        m = DECODE.search(line)
        if m:
            decode_windows = int(m.group(1))
            continue
        m = HELPER.search(line)
        if m:
            helper = dict(reqs=int(m.group(1)), rows=int(m.group(2)),
                          bytes=int(m.group(3)), timeouts=int(m.group(4)),
                          fallbacks=int(m.group(5)))

    print("== engine log ==")
    print("file: %s (offset %d)" % (path, offset))
    if not records and not caps:
        print("records: 0 (no helper-wait line in the scanned span)")
        print("note: decode tier only; a prefill-only span prints nothing.")
        return 4, (helper["reqs"] if helper else None)
    valid = [r for r in records if r["valid"] == 1]
    stage = {0: 0, 1: 0, -1: 0}
    for r in records:
        stage[0 if 0 <= r["layer"] < layer_split else (1 if r["layer"] >= layer_split else -1)] += 1
    threads = {}
    for r in records:
        threads[r["thr"]] = threads.get(r["thr"], 0) + 1
    rcs = {}
    for r in records:
        if r["rc"] != 0:
            rcs[r["rc"]] = rcs.get(r["rc"], 0) + 1
    print("records: %d (valid=1: %d, valid=0: %d, rc!=0: %d)"
          % (len(records), len(valid), len(records) - len(valid), sum(rcs.values())))
    print("stage (layer_split=%d): stage0=%d stage1=%d unknown=%d"
          % (layer_split, stage[0], stage[1], stage[-1]))
    print("threads: " + " ".join("%d=%d" % kv for kv in sorted(threads.items())))
    print("take ms (valid): " + fmt_set([r["take"] for r in valid]))
    print("finish ms (valid): " + fmt_set([r["finish"] for r in valid]))
    print("frames: total=%d zero=%d parked=%d valid0=%d"
          % (sum(r["frames"] for r in records),
             sum(1 for r in records if r["frames"] == 0),
             sum(r["parked"] for r in records),
             sum(1 for r in records if r["valid"] == 0)))
    print("rc: " + (" ".join("rc%d=%d" % kv for kv in sorted(rcs.items())) if rcs else "none"))
    print("cap lines: %d%s" % (len(caps), "".join(
        " (dev CUDA%d cap %d thr %d at %d ms)" % (c["dev"], c["cap"], c["thr"], c["at"])
        for c in caps)))
    print("decode windows: " + (str(decode_windows) if decode_windows is not None else "n/a"))
    print("helper: " + ("reqs=%d rows=%d bytes=%d timeouts=%d fallbacks=%d"
                        % (helper["reqs"], helper["rows"], helper["bytes"],
                           helper["timeouts"], helper["fallbacks"])
                        if helper else "n/a"))
    return 0, (helper["reqs"] if helper else None)


def table_columns(con, table):
    return [row[1] for row in con.execute("PRAGMA table_info(%s)" % quote(table))]


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def summarize_nsys(path, top, clock_pair, engine_reqs):
    if not os.path.isfile(path):
        print("nsys-sqlite: no export at %s (missing or not a regular file)" % path,
              file=sys.stderr)
        return 3
    deadline = time.monotonic() + NSYS_BUDGET_S

    def guard():
        return 1 if time.monotonic() > deadline else 0

    base_ns = None
    kernel_count = 0
    try:
        con = sqlite3.connect("file:%s?mode=ro" % path, uri=True, timeout=5.0)
        try:
            con.set_progress_handler(guard, 10000)
            tables = [row[0] for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")]
            names = {}
            if "StringIds" in tables:
                try:
                    for row in con.execute('SELECT id, value FROM "StringIds"'):
                        names[row[0]] = row[1]
                except sqlite3.Error:
                    pass
            schema = "unknown"
            if "META_DATA_EXPORT" in tables:
                try:
                    row = con.execute(
                        "SELECT value FROM META_DATA_EXPORT WHERE name LIKE "
                        "'EXPORT_SCHEMA_VERSION%' LIMIT 1").fetchone()
                    if row:
                        schema = row[0]
                except sqlite3.Error:
                    pass
            if "TARGET_INFO_SESSION_START_TIME" in tables:
                try:
                    row = con.execute(
                        "SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME LIMIT 1").fetchone()
                    if row:
                        base_ns = int(row[0])
                except sqlite3.Error:
                    base_ns = None

            def pick(kind):
                for table in tables:
                    cols = table_columns(con, table)
                    if kind in table.upper() and "start" in cols and "end" in cols:
                        return table, cols
                return None, None

            kernel, kernel_cols = pick("KERNEL")
            runtime, runtime_cols = pick("RUNTIME")
            api, api_cols = pick("CUDA_API")
            api_table, api_cols = (runtime, runtime_cols) if runtime else (api, api_cols)
            if not kernel and not api_table:
                print("nsys-sqlite: no CUPTI kernel or runtime table in %s" % path,
                      file=sys.stderr)
                return 4

            def aggregate(table, cols):
                key = "nameId" if "nameId" in cols else None
                if key:
                    sql = ('SELECT %s, COUNT(*), SUM(end-start), MIN(start), MAX(end) '
                           'FROM %s GROUP BY %s' % (quote(key), quote(table), quote(key)))
                else:
                    sql = ('SELECT NULL, COUNT(*), SUM(end-start), MIN(start), MAX(end) '
                           'FROM %s' % quote(table))
                return list(con.execute(sql))

            rows_by_label = []
            total_min, total_max = None, None
            for label, table, cols in (("kernel", kernel, kernel_cols),
                                       ("api", api_table, api_cols)):
                if not table:
                    continue
                rows = aggregate(table, cols)
                count = sum(r[1] for r in rows)
                total_ns = sum((r[2] or 0) for r in rows)
                lo = min((r[3] for r in rows if r[3] is not None), default=None)
                hi = max((r[4] for r in rows if r[4] is not None), default=None)
                total_min = lo if total_min is None else (lo if lo is not None and lo < total_min else total_min)
                total_max = hi if total_max is None else (hi if hi is not None and hi > total_max else total_max)
                rows_by_label.append((label, table, rows, count, total_ns))
            kernel_count = next((c for label, _, _, c, _ in rows_by_label
                                 if label == "kernel"), 0)
        finally:
            con.close()
    except sqlite3.Error as e:
        print("nsys-sqlite: cannot read %s: %s" % (path, e), file=sys.stderr)
        return 3

    # Print only after every query succeeded: a failure above leaves no nsys header behind.
    if kernel_count == 0:
        print("nsys-sqlite: no captured GPU spans in %s" % path, file=sys.stderr)
        print("capture: engine helper reqs=%s captured kernel spans=0"
              % ("n/a" if engine_reqs is None else engine_reqs))
        return 4
    print("== nsys sqlite ==")
    print("file: %s" % path)
    print("schema: %s" % schema)
    for label, table, rows, count, total_ns in rows_by_label:
        print("%s spans: %d total %.3f ms" % (label, count, total_ns / 1e6))
        print("  %-28s %7s %10s %10s" % ("name", "count", "total_ms", "mean_ms"))
        for name_id, n, ns, _, _ in sorted(rows, key=lambda r: -(r[2] or 0))[:top]:
            label_name = names.get(name_id, "id%s" % name_id) if name_id is not None else table
            print("  %-28s %7d %10.3f %10.3f"
                  % (label_name[:28], n, (ns or 0) / 1e6, (ns or 0) / 1e6 / n if n else 0.0))
    if total_min is not None and total_max is not None:
        print("span: start=%d ns end=%d duration=%.3f ms (nsys clock, not engine at_ms)"
              % (total_min, total_max, (total_max - total_min) / 1e6))
    print_clock_pair(clock_pair, base_ns, total_min)
    print("limitations: CUPTI adds overhead; device/API time is not wall clock; no cross-process clock alignment.")
    return 0


def print_clock_pair(path, base_ns, first_span_ns):
    """One or two lines; never changes the summary's exit code."""
    if path is None:
        return
    if not os.path.isfile(path):
        print("clock-pair: missing %s; no offset or latency" % path)
        return
    vals = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                vals[key.strip()] = value.strip()
        wall_before_ns = round(float(vals["wall_before_s"]) * 1e9)
    except (OSError, ValueError, KeyError):
        print("clock-pair: cannot read %s; no offset or latency" % path)
        return
    if base_ns is None:
        print("clock-pair: no TARGET_INFO_SESSION_START_TIME.utcEpochNs in the export; no offset or latency")
        return
    print("clock offset (capture base - wall at nsys start): %.3f ms"
          % ((base_ns - wall_before_ns) / 1e6))
    try:
        wall_after_ns = round(float(vals["wall_after_s"]) * 1e9)
        mono_before = float(vals["mono_before_s"])
        mono_before_end = float(vals.get("mono_before_end_s", vals["mono_before_s"]))
        print("nsys start window: %.3f ms (wall_before -> wall_after); "
              "mono residual %.3f ms"
              % ((wall_after_ns - wall_before_ns) / 1e6,
                 (mono_before_end - mono_before) * 1e3))
    except (KeyError, ValueError):
        pass
    if first_span_ns is not None:
        print("decode-start marker -> first captured span: %.3f ms"
              % ((base_ns + first_span_ns - wall_before_ns) / 1e6))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine-log")
    ap.add_argument("--engine-offset", type=int, default=0)
    ap.add_argument("--layer-split", type=int, default=30)
    ap.add_argument("--nsys-sqlite")
    ap.add_argument("--clock-pair")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    if not args.engine_log and not args.nsys_sqlite:
        ap.error("give --engine-log and/or --nsys-sqlite")
    rc = 0
    engine_reqs = None
    if args.engine_log:
        engine_rc, engine_reqs = summarize_engine(args.engine_log, args.engine_offset,
                                                  args.layer_split)
        rc = max(rc, engine_rc)
    if args.nsys_sqlite:
        pair = args.clock_pair or os.path.join(
            os.path.dirname(args.nsys_sqlite), "clock-pair.txt")
        rc = max(rc, summarize_nsys(args.nsys_sqlite, args.top, pair, engine_reqs))
    if args.engine_log and args.nsys_sqlite:
        print("correlation: order and decode markers only; engine at_ms and nsys timestamps are different clocks.")
    return rc


if __name__ == "__main__":
    sys.exit(main())