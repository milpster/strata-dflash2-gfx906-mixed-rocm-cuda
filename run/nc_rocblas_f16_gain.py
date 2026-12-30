import msgpack, sys, re, collections
path = sys.argv[1] if len(sys.argv) > 1 else "/home/srcds/rocm-gfx906-xnack/lib/rocblas/library/TensileLibrary_gfx906.dat"
unp = msgpack.Unpacker(None, raw=False, strict_map_key=False, max_buffer_size=0)
unp.feed(open(path, "rb").read())
d = unp.unpack()
by = {s["index"]: s["name"] for s in d["solutions"]}
tables = []
def walk(node, ops, types, hpa, depth=0):
    if not isinstance(node, dict) or depth > 12: return
    t = node.get("type")
    if t == "Hardware":
        for r in node.get("rows", []): walk(r.get("library"), ops, types, hpa, depth+1)
        return
    if t == "ProblemMap":
        for op, sub in node["map"].items(): walk(sub, op, types, hpa, depth+1)
        return
    if t == "Problem":
        for r in node.get("rows", []):
            tt, hh = types, hpa
            pr = r.get("predicate") or {}
            if pr.get("type") == "And":
                for pv in pr.get("value", []):
                    if pv.get("type") == "TypesEqual": tt = tuple(pv["value"])
                    elif pv.get("type") == "HighPrecisionAccumulate": hh = pv["value"]
            walk(r.get("library"), ops, tt, hh, depth+1)
        return
    if t == "Matching": tables.append((ops, types, hpa, node.get("table", [])))
walk(d["library"], "?", "?", "?")
isa = {}
for line in open("run/nc_f16_hhs_kernels.txt"):
    f = line.split()
    if len(f) >= 5:
        isa[f[4].replace("_preloaded", "")] = (int(f[0]), int(f[1]), int(f[2]))
def cands(n):
    out = [n]
    if "_BH_" in n and "_BH_GB_" not in n:
        out.append(n.replace("_BH_", "_BH_GB_", 1))
    if "_BH_GB_" in n:
        out.append(n.replace("_BH_GB_", "_BH_", 1))
    return out
def rate(n):
    for c in cands(n):
        if c in isa:
            d2, mx, fm = isa[c]
            tot = d2 + mx + fm
            if tot: return (2.0*d2 + mx + fm) / tot, c
    return None, None
shapes = [("GDP_fused_in",18528,3072,32),("GDP_attn_output",3072,1536,32),("DSA_attn_q",4096,3072,8),
 ("DSA_attn_k",256,3072,8),("DSA_attn_v",256,3072,8),("DSA_idx_attn_k",128,3072,8),
 ("DSA_idx_attn_q_b",512,3072,8),("DSA_attn_output",3072,4096,8),("MoE_shared_w1",4096,3072,28),
 ("MoE_shared_w2",3072,4096,28),("MoE_latent_down",768,3072,28),("MoE_latent_up",3072,768,28),
 ("Dense_w1",12288,3072,4),("Dense_w2",3072,12288,4)]
M = 8192
def pick(types, hpa, m, n, k):
    for ops, tt, hh, tab in tables:
        if "Alik_Bljk" not in ops or tuple(tt) != types or hh != hpa: continue
        q = (m, n, k)
        b = min(tab, key=lambda r: sum((x-y)**2 for x, y in zip(r["key"], q))**0.5)
        return by.get(b["index"])
    return None
tot = 0.0; wsum = 0.0; miss = 0
print("shape            flop_T   kernel                         mac/insn")
for nm, N, K, calls in shapes:
    fl = 2*M*N*K*calls/1e12
    n1 = pick(("Half","Half","Half","Half"), True, N, M, K)
    r, hit = rate(n1 or "")
    fam = re.search(r"_(HHS|HSS|HB)_", n1 or "")
    mt = re.search(r"MT\d+x\d+x\d+", n1 or "")
    lab = (fam.group(1) if fam else "?") + " " + (mt.group(0) if mt else "?")
    tot += fl
    if r is None: miss += 1; r = 1.0
    wsum += fl * r
    print("%-16s %8.3f   %-28s %s" % (nm, fl, lab, ("%.2f" % r) if hit else "unresolved"))
print("total %.3f TFLOP  unresolved %d/14  weighted MAC/insn %.3f" % (tot, miss, wsum/tot))
