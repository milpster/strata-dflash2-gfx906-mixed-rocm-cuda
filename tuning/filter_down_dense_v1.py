import hashlib, re, sys

src = "/mnt/srcds/Strata/tuning/gfx906-combined-v1.txt"
dst = "/mnt/srcds/Strata/tuning/gfx906-down-dense-v1.txt"

with open(src) as f:
    lines = f.read().splitlines()

header = lines[0]
assert header.startswith("STRATA_ROCBLAS_TUNING_V1 gfx906 "), f"unexpected header: {header}"

data_rows = [l for l in lines[1:] if l.strip()]
dropped, kept = [], []
for l in data_rows:
    # Stage-1 f16_to_f16 ldc=ldy shape: N=ldy=1280, K=2560
    m = re.match(r"f16o\s+1280\s+2560\s+1280\s+(\S+)\s+(\S+)", l)
    if m:
        dropped.append(l)
    else:
        kept.append(l)

with open(dst, "w") as f:
    f.write(header + "\n")
    f.write("\n".join(kept) + "\n")

keys = {}
for l in kept:
    parts = l.split("#")[0].split()
    key = (parts[1], parts[2], parts[3], parts[4])  # (N, K, ldy, T)
    keys.setdefault(key, []).append(l)
dupes = {k: v for k, v in keys.items() if len(v) > 1}

non_default = sum(1 for l in kept if l.split("#")[0].split()[5] != "default")

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

print(f"header_kept: {header}")
print(f"total_data_rows_combined: {len(data_rows)}")
print(f"dropped_rows: {len(dropped)}")
for l in dropped:
    print(f"  DROPPED: {l}")
print(f"kept_rows: {len(kept)}")
print(f"non_default_rows: {non_default}")
print(f"default_rows: {len(kept) - non_default}")
print(f"duplicate_(N,K,ldy,T)_keys: {len(dupes)}")
for k, v in dupes.items():
    print(f"  DUP {k}: {v}")
print(f"sha256_combined: {sha(src)}")
print(f"sha256_down_dense: {sha(dst)}")
print(f"down_dense_line_count: {len(open(dst).read().splitlines())}")
