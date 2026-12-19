#!/usr/bin/env python3
import itertools
import sys

def gdn_lines(path):
    with open(path, "rb") as f:
        raw = f.read()
    txt = raw.replace(b"\x00", b"").decode("utf-8", "replace")
    out = []
    for i, line in enumerate(txt.splitlines(), 1):
        if "GDN_HASH" in line:
            out.append((i, line.split("GDN_HASH", 1)[1].split()))
    return out

legs = {
    "warmup": sys.argv[1],
    "repeat_1": sys.argv[2],
    "repeat_2": sys.argv[3],
}
data = {k: gdn_lines(v) for k, v in legs.items()}
for k, v in data.items():
    print(f"{k}: {len(v)} lines, lengths={[len(x[1]) for x in v]}")

print()
for a, b in itertools.combinations(legs, 2):
    A = data[a]
    B = data[b]
    n = min(len(A), len(B))
    identical = 0
    for i in range(n):
        if A[i][1] == B[i][1]:
            identical += 1
    print(f"{a} vs {b}: positions_compared={n} identical_whole_lines={identical} differing={n-identical}  identical_at={[i for i in range(n) if A[i][1]==B[i][1]]}")

print()
A = data["warmup"]
print("per-position, warmup vs repeat_1 vs repeat_2, whole-line identical in all three:")
allthree = [i for i in range(min(len(data[k]) for k in data)) if data["warmup"][i][1] == data["repeat_1"][i][1] == data["repeat_2"][i][1]]
print(f"  {len(allthree)} of {min(len(data[k]) for k in data)} positions identical in all three: {allthree}")
