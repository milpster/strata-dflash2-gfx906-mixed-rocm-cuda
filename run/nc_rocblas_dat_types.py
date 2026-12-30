import msgpack, sys, collections, re
path = sys.argv[1] if len(sys.argv) > 1 else "/home/srcds/rocm-gfx906-xnack/lib/rocblas/library/TensileLibrary_gfx906.dat"
unp = msgpack.Unpacker(None, raw=False, strict_map_key=False, max_buffer_size=0)
unp.feed(open(path, "rb").read())
sols = unp.unpack()["solutions"]
def parse(n):
    m = re.match(r"^Cijk_([A-Za-z]+)_([A-Za-z]+)_([A-Za-z0-9]+)_", n)
    mt = re.search(r"_(MT\d+x\d+x\d+)", n)
    return (m.group(3), m.group(1) + "_" + m.group(2), mt.group(1) if mt else "?")
agg = collections.Counter()
for s in sols:
    f, o, mt = parse(s["name"])
    pt = s["problemType"]
    agg[(f, o, pt["aType"], pt["bType"], pt["cType"], pt["dType"], bool(pt["highPrecisionAccumulate"]))] += 1
print("family order a/b/c/d hpa count")
for k in sorted(agg, key=lambda x: (x[0], x[1], -agg[x])):
    if k[1] != "Alik_Bljk" or k[0] not in ("HHS", "HSS", "HB", "SB", "I8II", "BSS", "BBS"):
        continue
    print(k[0], k[1], "/".join(k[2:6]), "hpa=" + str(k[6]), agg[k])
print()
for f in ("HHS", "HSS", "HB"):
    tiles = collections.Counter()
    for s in sols:
        ff, o, mt = parse(s["name"])
        if ff == f and o == "Alik_Bljk":
            tiles[mt] += 1
    print(f, "Alik_Bljk tiles:", ", ".join(t + "x" + str(c) for t, c in sorted(tiles.items())))
