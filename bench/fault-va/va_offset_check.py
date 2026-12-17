#!/usr/bin/env python3
"""Fault-VA offset inside its 2 MiB window, and the burst span's relation to fault #5.

Read-only arithmetic over the addresses recorded in the fault table.  Used by the
2026-11-30 review to test the "top quarter of a 2 MiB page" claim.
"""
import sys

VAS = [
    (1, 0x7FCDD7DC0000),
    (2, 0x7F1E755B6000),
    (3, 0x7FBA4D7F3000),
    (4, 0x7FCDEE9C1000),
    (5, 0x7FB54F795000),
    (6, 0x7F26FFFF8000),
    (7, 0x7FA9909ED000),
]
MIB2 = 2 * 1024 * 1024


def main() -> int:
    top = 0
    for n, v in VAS:
        off = v % MIB2
        hit = off >= MIB2 * 3 // 4
        top += hit
        print("#%d %s off=%8d (%5.3f MiB) in_top_quarter=%s" % (n, hex(v), off, off / 1048576.0, hit))
    print("top-quarter %d/%d" % (top, len(VAS)))
    lo, hi = 0x7FB54F78B000, 0x7FB54F7AF000
    f5 = 0x7FB54F795000
    print("burst %s..%s span=%d KiB, contains fault#5=%s" % (hex(lo), hex(hi), (hi - lo) // 1024, lo <= f5 <= hi))
    print("burst offsets in its 2 MiB window: %.3f..%.3f MiB" % ((lo % MIB2) / 1048576.0, (hi % MIB2) / 1048576.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
