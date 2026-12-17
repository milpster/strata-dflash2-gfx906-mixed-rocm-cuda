import re

log = open("runs/part3b_b/records/A1/engine.log.txt", errors="replace").read()
lines = log.splitlines()

# GPU0/GPU1 combined prefill bucket sums from the per-chunk token timing lines
timing = [l for l in lines if re.match(r"strata prefill timing: \d+ tokens,", l)]
fields = ["gdn", "qsa proj", "qsa select", "qsa attn", "wait copy", "dequant",
          "gemm gate/up", "gemm down", "gather", "ple", "hc read", "embed+steps",
          "loop adapter"]
sums = {f: 0.0 for f in fields}
for l in timing:
    for f in fields:
        m = re.search(re.escape(f) + r" (\d+) \(", l)
        if m:
            sums[f] += float(m.group(1))
n = len(timing)
print(f"token-timing lines: {n}")
for f in fields:
    print(f"  {f}: {sums[f]:.0f} ms total")

# GPU1 (gpu=1 chunk summary lines): gpu ms + pool hit/miss/scan
chunk_lines = [l for l in lines if "prefill timing: chunk " in l and "gpu=1" in l]
tot = {"wait-copy": 0.0, "gemm-gu": 0.0, "gemm-dn": 0.0, "dequant": 0.0, "grouping": 0.0}
hit = miss = scan_ins = scan_ev = 0
for l in chunk_lines:
    for k, pat in (("wait-copy", r"wait-copy (\d+)"), ("gemm-gu", r"gemm-gu (\d+)"),
                   ("gemm-dn", r"gemm-dn (\d+)"), ("dequant", r"dequant (\d+)"),
                   ("grouping", r"grouping (\d+)")):
        m = re.search(pat, l)
        if m:
            tot[k] += float(m.group(1))
    m = re.search(r"pool hit (\d+) miss (\d+) \| scan_ins (\d+) scan_ev (\d+)", l)
    if m:
        hit += int(m.group(1)); miss += int(m.group(2))
        scan_ins += int(m.group(3)); scan_ev += int(m.group(4))
print()
print(f"GPU1 chunk lines: {len(chunk_lines)}")
for k, v in tot.items():
    print(f"  GPU1 {k}: {v:.0f} ms total")
print(f"  GPU1 pool hit: {hit}  miss: {miss}  scan_ins: {scan_ins}  scan_ev: {scan_ev}")
rate = hit / (hit + miss) * 100 if (hit + miss) else 0
print(f"  GPU1 pool hit rate: {rate:.1f}%")

# wall ms total for prefill (stage2 metric cross-check)
wall = [float(x) for x in re.findall(r"wall (\d+) ms", "".join(timing))]
print()
print(f"prefill wall ms sum over {len(wall)} timing lines: {sum(wall):.0f} ms ({sum(wall)/1000:.1f} s)")
