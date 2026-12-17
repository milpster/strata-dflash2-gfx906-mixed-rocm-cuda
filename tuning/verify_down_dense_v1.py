import hashlib
from collections import Counter

src = "/mnt/srcds/Strata/tuning/gfx906-combined-v1.txt"
dst = "/mnt/srcds/Strata/tuning/gfx906-down-dense-v1.txt"

with open(dst) as f:
    lines = [l for l in f.read().splitlines()]

header = lines[0]
rows = [l for l in lines[1:] if l.strip()]
assert header == "STRATA_ROCBLAS_TUNING_V1 gfx906 4.1.0.cefa4a9b-dirty", header

keys = Counter()
bad_shape = []
for l in rows:
    parts = l.split("#")[0].split()
    if len(parts) != 6 or parts[0] != "f16o":
        bad_shape.append(l)
        continue
    keys[(parts[1], parts[2], parts[3], parts[4])] += 1  # (N, K, ldy, T)

dupes = {k: c for k, c in keys.items() if c > 1}
non_default = sum(1 for l in rows if l.split("#")[0].split()[5] != "default")
leftover = [l for l in rows if l.startswith("f16o 1280 2560 1280 ")]

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

print(f"header_ok: {header}")
print(f"total_data_rows_down_dense: {len(rows)}")
print(f"non_default_rows: {non_default}")
print(f"default_rows: {len(rows) - non_default}")
print(f"malformed_rows: {len(bad_shape)}")
for l in bad_shape:
    print(f"  BAD: {l}")
print(f"duplicate_(N,K,ldy,T)_keys: {len(dupes)}")
for k, c in dupes.items():
    print(f"  DUP {k} x{c}")
print(f"leftover_1280_rows: {len(leftover)}")
print(f"sha256_combined: {sha(src)}")
print(f"sha256_down_dense: {sha(dst)}")
