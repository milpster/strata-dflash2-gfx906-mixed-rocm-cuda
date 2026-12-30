import re, collections
g = collections.defaultdict(lambda: [0,0])
for line in open("run/nc_f16_hhs_kernels.txt"):
    f = line.split()
    if len(f) < 5: continue
    d2, mx, fm, pk, name = int(f[0]), int(f[1]), int(f[2]), int(f[3]), f[4]
    if "_HHS_" not in name: continue
    mt = re.search(r"(MT\d+x\d+x\d+)", name)
    sfx = "SE" if "_SE_" in name else ("SN" if "_SN_" in name else "?")
    k = (mt.group(1) if mt else "?", sfx)
    g[k][0] += 1
    if d2 > 0: g[k][1] += 1
print("tile suffix  kernels  with_dot2")
for k in sorted(g):
    print("%-14s %-3s %3d %3d" % (k[0], k[1], g[k][0], g[k][1]))
tot = sum(v[0] for v in g.values()); withd = sum(v[1] for v in g.values())
print("TOTAL", tot, "with dot2", withd)
