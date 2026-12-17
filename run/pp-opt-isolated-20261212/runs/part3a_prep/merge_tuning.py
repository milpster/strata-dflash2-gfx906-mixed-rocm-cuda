#!/usr/bin/env python3
"""Merge gfx906-dense-v1.txt and gfx906-moe-v1.txt into gfx906-combined-v1.txt.

Header: exactly one line 'STRATA_ROCBLAS_TUNING_V1 gfx906 4.1.0.cefa4a9b-dirty'.
Deduplicate by (N, K, ldy, T); on overlap prefer the MoE run's row.
Prints duplicate count (must be printed even when zero), total rows,
non-default row count, every non-default row, and sha256 of all tuning files.
"""
import hashlib
import re
import sys

RUNS = "/mnt/srcds/Strata/run/pp-opt-isolated-20261212/runs/part3a_prep"
TUNING = "/mnt/srcds/Strata/tuning"
HEADER = "STRATA_ROCBLAS_TUNING_V1 gfx906 4.1.0.cefa4a9b-dirty"

ROW = re.compile(r"^\S+(\s+\S+)*$")  # any table row line (non-header, non-empty)


def load(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("STRATA_ROCBLAS_TUNING_V1") or line.startswith("#"):
                continue
            rows.append(line)
    return rows


def key_of(row):
    # Row format in the tuning files: 'f16o N K ldy T solution   # comment'
    parts = row.split()
    nums = [p for p in parts if re.fullmatch(r"\d+", p)]
    if len(nums) < 4:
        return None
    n, k, ldy, t = (int(x) for x in nums[:4])
    return (n, k, ldy, t)


dense = load(f"{TUNING}/gfx906-dense-v1.txt")
moe = load(f"{TUNING}/gfx906-moe-v1.txt")

merged = {}
duplicates = 0
for row in dense:
    k = key_of(row)
    if k is None:
        print(f"WARNING: unparseable dense row skipped: {row[:80]}", file=sys.stderr)
        continue
    merged[k] = ("dense", row)
for row in moe:
    k = key_of(row)
    if k is None:
        print(f"WARNING: unparseable moe row skipped: {row[:80]}", file=sys.stderr)
        continue
    if k in merged:
        duplicates += 1
    merged[k] = ("moe", row)

with open(f"{TUNING}/gfx906-combined-v1.txt", "w") as fh:
    fh.write(HEADER + "\n")
    for _, (_, row) in sorted(merged.items()):
        fh.write(row + "\n")

non_default = [(k, src, row) for k, (src, row) in merged.items() if "default" not in row]
print(f"duplicates: {duplicates}")
print(f"total rows: {len(merged)} (dense {len(dense)}, moe {len(moe)})")
print(f"non-default rows: {len(non_default)}")
for k, src, row in sorted(non_default):
    print(f"  [{src}] {row}")

for name in ("gfx906-dense-v1.txt", "gfx906-moe-v1.txt", "gfx906-combined-v1.txt"):
    data = open(f"{TUNING}/{name}", "rb").read()
    print(f"sha256 {name}: {hashlib.sha256(data).hexdigest()}  ({len(data)} bytes)")
