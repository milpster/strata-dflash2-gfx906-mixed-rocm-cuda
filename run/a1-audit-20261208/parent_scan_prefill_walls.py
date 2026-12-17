import json, glob
rows = []
pats = [
  "bench/fault-va/out/*/records/cmp-*-pp80k*.json",
  "bench/fault-va/out/*/*/records/cmp-*-pp80k*.json",
  "bench/fault-va/out/*/*/*/records/cmp-*-pp80k*.json",
]
files = []
for p in pats: files.extend(glob.glob(p))
for f in files:
    try: d = json.load(open(f))
    except Exception: continue
    if not isinstance(d, dict): continue
    if d.get("kind") not in (None, "prefill"): continue
    w = d.get("wall") or d.get("wall_s")
    if not isinstance(w, (int, float)) or w <= 50: continue
    rows.append((float(w), f))
rows.sort()
print("  scanned", len(rows), "prefill records with wall > 50 s")
print("  five fastest:")
for w, f in rows[:5]:
    print("   %7.1f s  %s" % (w, f.split("/out/")[-1]))
print("  five slowest:")
for w, f in rows[-5:]:
    print("   %7.1f s  %s" % (w, f.split("/out/")[-1]))
hits = [r for r in rows if abs(r[0] - 417.823) < 0.05]
print("  records at 417.823 s:", len(hits))
if hits:
    rank = rows.index(hits[0]) + 1
    print("   its rank among", len(rows), "recorded prefills:", rank)
gb = 11 * 1024 * 1048576 / 1e9
print("  unit check: 11 GiB = 11264 MiB = %.2f GB (decimal), not 11.3 GB" % gb)
