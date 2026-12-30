import msgpack, sys, re
path = sys.argv[1] if len(sys.argv) > 1 else "/home/srcds/rocm-gfx906-xnack/lib/rocblas/library/TensileLibrary_gfx906.dat"
unp = msgpack.Unpacker(None, raw=False, strict_map_key=False, max_buffer_size=0)
unp.feed(open(path, "rb").read())
d = unp.unpack()
by = {s["index"]: s["name"] for s in d["solutions"]}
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
        tables.append((ops, types, hpa, node.get("table", [])))
walk(d["library"], "?", "?", "?")
shapes = [("GDP_fused_in",18528,3072,32),("GDP_attn_output",3072,1536,32),("DSA_attn_q",4096,3072,8),
 ("DSA_attn_k",256,3072,8),("DSA_attn_v",256,3072,8),("DSA_idx_attn_k",128,3072,8),
 ("DSA_idx_attn_q_b",512,3072,8),("DSA_attn_output",3072,4096,8),("MoE_shared_w1",4096,3072,28),
 ("MoE_shared_w2",3072,4096,28),("MoE_latent_down",768,3072,28),("MoE_latent_up",3072,768,28),
 ("Dense_w1",12288,3072,4),("Dense_w2",3072,12288,4)]
M = 8192
def tag(n):
    if not n: return "none"
    fam = re.search(r"_([A-Z]{2,3})_(?:BH|SN|SE|NT)_", n)
    mt = re.search(r"MT\d+x\d+x\d+", n)
    return (fam.group(1) if fam else "?") + " " + (mt.group(0) if mt else "?")
def pick(types, hpa, m, n, k):
    for ops, tt, hh, tab in tables:
        if "Alik_Bljk" not in ops or tuple(tt) != types or hh != hpa:
            continue
        q = (m, n, k)
        best = min(tab, key=lambda r: sum((a-b)**2 for a, b in zip(r["key"], q))**0.5)
        return tag(by.get(best["index"], "?")), best["key"], len(tab)
    return "none", None, 0
print("M=8192 (key order m=N, n=M, k=K: the table key is caller M,N, launch swaps for rocBLAS)")
print("shape            N x K       flop_T   f16out(f16/f16,hpa)        f32out(f16/f32,hpa)")
for nm, N, K, calls in shapes:
    fl = 2*M*N*K*calls/1e12
    a = pick(("Half","Half","Half","Half"), True, N, M, K)
    b = pick(("Half","Half","Float","Float"), True, N, M, K)
    print("%-16s %5dx%-5d %8.3f  %-24s %-24s" % (nm, N, K, fl, a[0], b[0]))
print()
for lbl, types, hpa in (("f16out f32-accum (HHS)", ("Half","Half","Half","Half"), True),
                        ("f16out f16-accum (HB)", ("Half","Half","Half","Half"), False),
                        ("f32out f32-accum (HSS)", ("Half","Half","Float","Float"), True)):
    r = pick(types, hpa, M, 18528, 3072)
    print(lbl, "->", r[0], "key", r[1], "table rows", r[2])
