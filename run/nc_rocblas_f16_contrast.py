import msgpack, sys, re
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(open("run/nc_rocblas_f16_gain.py").read().split("shapes = [")[0])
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
def isa_of(n):
    for c in cands(n or ""):
        if c in isa: return isa[c]
    return None
tot = 0.0; f16w = 0.0; f32w = 0.0
rows = []
for nm, N, K, calls in shapes:
    fl = 2*M*N*K*calls/1e12
    a = pick(("Half","Half","Half","Half"), True, N, M, K)
    b = pick(("Half","Half","Float","Float"), True, N, M, K)
    def r(n):
        v = isa_of(n)
        if not v: return None
        d2, mx, fm = v; t = d2+mx+fm
        return (2.0*d2+mx+fm)/t if t else None
    ra, rb = r(a), r(b)
    la = re.search(r"MT\d+x\d+x\d+", a or ""); lb = re.search(r"MT\d+x\d+x\d+", b or "")
    tot += fl; f16w += fl*(ra or 1.0); f32w += fl*(rb or 1.0)
    rows.append((nm, fl, la.group(0) if la else "?", ra, lb.group(0) if lb else "?", rb))
print("shape            flop_T  f16out tile   rate   f32out tile   rate")
for nm, fl, ta, ra, tb, rb in rows:
    print("%-16s %7.3f  %-12s %-6s %-12s %s" % (nm, fl, ta, ("%.2f" % ra) if ra else "n/a", tb, ("%.2f" % rb) if rb else "n/a"))
print()
print("flop-weighted f16/f16-out MAC/insn = %.3f" % (f16w/tot))
print("flop-weighted f16/f32-out MAC/insn = %.3f" % (f32w/tot))
