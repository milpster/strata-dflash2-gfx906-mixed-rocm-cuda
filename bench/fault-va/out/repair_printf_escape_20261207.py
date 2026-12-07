#!/usr/bin/env python3
# repair_printf_escape_20261207.py - unescape the printf-appended journal/report
# entries (2026-12-07 20:2x / 20:3x / 20:4x + the report's evening block) whose
# \n and \" sequences were written as literal two-char sequences by the
# printf '%s' append pattern. Idempotent; reports every line it changes.
J = "/mnt/srcds/Strata/bench/fault-va/out/live-racedraw-20261204/JOURNAL-live-racedraw-20261204.md"
R = "/mnt/srcds/Strata/bench/fault-va/out/operator-report-20261207-autonomous-window.md"
HEADERS = (
    "2026-12-07 20:2x - MIXED_P2_REFERENCE.md CORRECTION NOTE LANDED",
    "2026-12-07 20:3x - THE TWO RUNBOOK SYNC LANDED",
    "2026-12-07 20:4x - THE 6.4 EVENING RE-MEASURE",
)
def unescape(s):
    return s.replace("\\n", "\n").replace('\\"', '"')
changed = []
for path in (J, R):
    out, n = [], 0
    for line in open(path):
        s = line.rstrip("\n")
        if "\\n" in s and (s.startswith(HEADERS) or s.startswith("\\n## 2026-12-07 (evening, cont.)")):
            out.append(unescape(s) + "\n")
            n += 1
        else:
            out.append(line)
    with open(path, "w") as f:
        f.write("".join(out))
    changed.append((path, n))
for p, n in changed:
    print("repaired", n, "line(s) in", p)
