import msgpack, sys, re, math
path = sys.argv[1] if len(sys.argv) > 1 else "/home/srcds/rocm-gfx906-xnack/lib/rocblas/library/TensileLibrary_gfx906.dat"
unp = msgpack.Unpacker(None, raw=False, strict_map_key=False, max_buffer_size=0)
unp.feed(open(path, "rb").read())
d = unp.unpack()
sols = d["solutions"]
names = {s["index"]: s["name"] for s in sols}
tables = []
def walk(node, ops, types, hpa, depth=0):
    if not isinstance(node, dict) or depth > 12:
        return
    t = node.get("type")
    if t == "Hardware":
        for row in node.get("rows", []):
            walk(row.get("library"), ops, types, hpa, depth + 1)
        return
    if t == "ProblemMap":
        for op, sub in node["map"].items():
            walk(sub, op, types, hpa, depth + 1)
        return
    if t == "Problem":
        for row in node.get("rows", []):
            tt, hh = types, hpa
            pred = row.get("predicate") or {}
            if pred.get("type") == "And":
                for pv in pred.get("value", []):
                    if pv.get("type") == "TypesEqual":
                        tt = tuple(pv["value"])
                    elif pv.get("type") == "HighPrecisionAccumulate":
                        hh = pv["value"]
            walk(row.get("library"), ops, tt, hh, depth + 1)
        return
    if t == "Matching":
        tables.append((ops, types, hpa, node.get("table", []), node.get("properties")))
walk(d["library"], "?", "?", "?")
def fmt(n):
    m = re.search(r"MT\d+x\d+x\d+", n)
    fam = re.search(r"_([A-Z0-9]{3,4})_", n)
    return (fam.group(1) if fam else "?") + " " + (m.group(0) if m else "?")
for target in (("Half","Half","Float","Float"), ("Half","Half","Half","Half")):
    for ops, types, hpa, tab, props in tables:
        if "Alik_Bljk" not in ops or tuple(types) != target:
            continue
        print("==", ops, "/".join(types), "hpa=" + str(hpa), "rows=" + str(len(tab)))
        print("   props:", [pr.get("type") for pr in (props or [])])
        keys = [r["key"] for r in tab]
        print("   key arity:", sorted({len(k) for k in keys}), "max key:", max(keys))
        for q in ((8192, 18528, 3072), (8192, 3072, 12288), (8192, 3072, 1536)):
            best = min(tab, key=lambda r: sum((a - b) ** 2 for a, b in zip(r["key"], q)) ** 0.5)
            print("   query", q, "-> key", best["key"], "idx", best["index"], fmt(names.get(best["index"], "?")))
