#!/usr/bin/env python3
import itertools
import sys

def first_gdn(path):
    with open(path, "rb") as f:
        raw = f.read()
    txt = raw.replace(b"\x00", b"").decode("utf-8", "replace")
    for i, line in enumerate(txt.splitlines(), 1):
        if "GDN_HASH" in line:
            vals = line.split("GDN_HASH", 1)[1].split()
            return i, vals
    return None, None

legs = {
    "step2_warmup": sys.argv[1],
    "step2_repeat_1": sys.argv[2],
    "step2_repeat_2": sys.argv[3],
    "boundary_warmup": sys.argv[4],
    "boundary_repeat_1": sys.argv[5],
    "boundary_repeat_2": sys.argv[6],
}
first = {}
for name, p in legs.items():
    ln, v = first_gdn(p)
    first[name] = (ln, v)
    print(f"{name}: first GDN_HASH at line {ln}, {len(v)} values, entry0={v[0]} entry1={v[1]} entry2={v[2]}")

print()
for a, b in itertools.combinations(legs, 2):
    la, va = first[a]
    lb, vb = first[b]
    if len(va) != len(vb):
        print(f"{a} vs {b}: DIFFERENT LENGTH {len(va)} vs {len(vb)}")
        continue
    diff = [i for i in range(len(va)) if va[i] != vb[i]]
    agree = [i for i in range(len(va)) if va[i] == vb[i]]
    lead = []
    for i in range(len(va)):
        if va[i] != vb[i]:
            break
        lead.append(i)
    n = min(len(va), len(vb))
    print(f"{a} vs {b}: n={n} differ={len(diff)} agree={len(agree)} leading_agree_entries={lead} first_diff_index={(diff[0] if diff else None)}")
