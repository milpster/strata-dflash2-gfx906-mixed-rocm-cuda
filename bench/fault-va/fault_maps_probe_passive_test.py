#!/usr/bin/env python3
"""GPU-free unit test for the passive sampler's discovery, parsing and classification.

No engine is touched: /proc parsing is fed synthetic maps text and the three classification
outcomes are built from synthetic rings.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "fault_maps_probe_passive.py")
spec = importlib.util.spec_from_file_location("passive", SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

fails = []


def check(name, cond, extra=""):
    if cond:
        print("PASS  %s" % name)
    else:
        print("FAIL  %s %s" % (name, extra))
        fails.append(name)


MAPS = """\
7f0000000000-7f0000100000 rw-p 00000000 00:00 0
7f0000100000-7f0000200000 r-xp 00000000 08:01 1234 /opt/x/libfoo.so
7f0000200000-7f0000300000 rw-s 00000000 00:00 0 /dev/kfd
7f0000300000-7f0000400000 rw-s 00000000 08:01 99 /mnt/srcds/ai/experts.bin
7f0000400000-7f0100400000 rw-p 00000000 00:00 0
"""

rows = m.parse_maps(MAPS)
check("parse count", len(rows) == 5, str(len(rows)))
check("parse anon path empty", rows[0]["path"] == "")
check("parse file path", rows[1]["path"] == "/opt/x/libfoo.so")
check("parse bounds", rows[2]["start"] == 0x7f0000200000 and rows[2]["end"] == 0x7f0000300000)

# vma_of: inclusive start, exclusive end
check("vma_of inside", m.vma_of(rows, 0x7f0000050000) is not None)
check("vma_of at start", m.vma_of(rows, 0x7f0000100000)["path"].endswith("libfoo.so"))
check("vma_of at end is next vma", m.vma_of(rows, 0x7f0000200000)["path"] == "/dev/kfd")
check("vma_of below all", m.vma_of(rows, 0x1000) is None)

# labels
k, sz, p = m.vma_label(rows[3])
check("label expert pack", "FILE TIER" in k, k)
k2, sz2, _ = m.vma_label(rows[4])
check("label large anon >= 4GiB", "LARGE" in k2 and sz2 >= 4096, "%s %.0f" % (k2, sz2))
k3, _, _ = m.vma_label(rows[2])
check("label dev", "DEVICE" in k3, k3)

# ---- classification: the three outcomes -------------------------------------
addr_stable = 0x7f0000050000          # first anon VMA, present in every snapshot
addr_appears = 0x7f0000350000         # expert-pack VMA: present in early snapshots only
addr_none = 0x7ff000000000            # never mapped

early = m.parse_maps(MAPS)
late = m.parse_maps(MAPS.replace(
    "7f0000300000-7f0000400000 rw-s 00000000 08:01 99 /mnt/srcds/ai/experts.bin\n", ""))

ring_stable = [(0, 1, early), (1, 1, early), (2, 1, late)]
ring_appears = [(0, 1, early), (1, 1, early), (2, 1, late)]
ring_none = [(0, 1, early), (1, 1, late)]

r = m.classify_stability([(0, 1, early), (1, 1, early)], addr_stable)
check("STABLE: every snapshot", r["outcome"] == "STABLE", r)
r = m.classify_stability(ring_appears, addr_appears)
check("APPEARS: dropped in last snapshot", r["outcome"] == "APPEARS", r)
r = m.classify_stability(ring_none, addr_none)
check("NONE: never mapped", r["outcome"] == "NONE", r)
# present in some but with a changed range -> APPEARS
moved = m.parse_maps(MAPS.replace("7f0000300000-7f0000400000", "7f0000300000-7f0000500000"))
r = m.classify_stability([(0, 1, early), (1, 1, moved)], addr_appears)
check("APPEARS: range changed", r["outcome"] == "APPEARS", r)
# a single-snapshot ring is trivially stable, and must not crash
r = m.classify_stability([(0, 1, early)], addr_stable)
check("single snapshot stable", r["outcome"] == "STABLE", r)
r = m.classify_stability([], addr_stable)
check("empty ring safe", r["outcome"] == "NONE", r)

# ---- anon summary ordering ---------------------------------------------------
a = m.anon_summary(rows, 2)
check("anon largest first", a[0]["size_mib"] > a[1]["size_mib"], str(a))

# ---- fault line regex --------------------------------------------------------
line = ("Memory access fault by GPU node-1 (Agent handle: 0x5) on address 0x7fcdd7dc0000. "
        "Reason: Page not present or supervisor privilege.")
mt = m.FAULT_RE.search(line)
check("fault regex node", mt and mt.group(1) == "1", mt)
check("fault regex addr", mt and int(mt.group(2), 16) == 0x7fcdd7dc0000, mt)

# ---- pid discovery never matches this script --------------------------------
check("self not an engine", not m._is_engine([SCRIPT.encode(), b"--serve"]))
check("engine recognised",
      m._is_engine([b"/x/run/champion-pin/rpcw-hip/strata", b"--serve", b"--gpu", b"0,1"]))
check("no --serve -> not engine", not m._is_engine([b"/x/rpcw-hip/strata", b"--boot"]))
check("other binary -> not engine", not m._is_engine([b"/x/rpcw-hip/other", b"--serve"]))

print()
if fails:
    print("FAILURES: %d -> %s" % (len(fails), ", ".join(fails)))
    sys.exit(1)
print("all checks passed")
