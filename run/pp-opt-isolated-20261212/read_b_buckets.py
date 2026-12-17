import re, json

log = open("runs/part3b_b/records/A1/engine.log.txt", errors="replace").read()

def grab_total(pattern):
    vals = [float(x) for x in re.findall(pattern, log)]
    return len(vals), (sum(vals) if vals else 0.0)

buckets = {}
buckets["loop adapter"] = grab_total(r"loop adapter ([0-9.]+) ms")
buckets["gemm gu+dn"] = grab_total(r"gemm gu\+dn ([0-9.]+) ms")
buckets["wait copy"] = grab_total(r"wait copy ([0-9.]+) ms")
buckets["qsa select"] = grab_total(r"qsa select ([0-9.]+) ms")
buckets["qsa attn"] = grab_total(r"qsa attn ([0-9.]+) ms")
buckets["dequant"] = grab_total(r"dequant ([0-9.]+) ms")

print("== B-run bucket totals (part3b_b GPU0+GPU1 window lines) ==")
for k, (n, tot) in buckets.items():
    print(f"{k}: {tot:.1f} ms over {n} lines")

print()
print("== GPU1 pool hits/misses/scan ==")
hits = [int(x) for x in re.findall(r"hit ([0-9]+)", log)]
miss = [int(x) for x in re.findall(r"miss ([0-9]+)", log)]
scans = [int(x) for x in re.findall(r"scan (?:ins|events) ([0-9]+)", log)]
print(f"pool hit total: {sum(hits)} ({len(hits)} lines)")
print(f"pool miss total: {sum(miss)} ({len(miss)} lines)")
print(f"scan ins/ev total: {sum(scans)} ({len(scans)} lines)")

# Split loop adapter by device if lines carry GPU0/GPU1 markers
g0 = [float(x) for x in re.findall(r"CUDA0[^\n]*loop adapter ([0-9.]+) ms", log)]
g1 = [float(x) for x in re.findall(r"CUDA1[^\n]*loop adapter ([0-9.]+) ms", log)]
print()
print(f"CUDA0 loop adapter total: {sum(g0):.1f} ms over {len(g0)} lines")
print(f"CUDA1 loop adapter total: {sum(g1):.1f} ms over {len(g1)} lines")
