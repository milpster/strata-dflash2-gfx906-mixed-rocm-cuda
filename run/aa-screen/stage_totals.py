import re, collections
KV = re.compile(r"(\w+)=(-?\d+)")
rows = []
for ln in open("/mnt/srcds/Strata/run/aa-screen/i2-engine.log", errors="replace"):
    if "rpcprofile: span" in ln:
        rows.append({k: int(v) for k, v in KV.findall(ln)})
print("spans", len(rows))
fields = ["layer_us","attn_us","router_us","claim_us","expert_us","helper_us","wait_us","apply_us","gate_us","ids_us","barrier_us","group_us","sel_us","rest_us","post_us"]
tot = {f: sum(r.get(f,0) for r in rows)/1e6 for f in fields}
layer_sum = tot["layer_us"]
print("layer_us sum s", round(layer_sum,2))
for f in sorted(fields, key=lambda x: -tot[x]):
    print("%-12s %9.3f s  %5.1f%% of layer sum" % (f, tot[f], 100*tot[f]/layer_sum if layer_sum else 0))
print("--- pipes ---", collections.Counter(r.get("pipe") for r in rows))
print("--- claims ---", collections.Counter(r.get("claim") for r in rows))
print("--- attn kinds ---", collections.Counter(r.get("attn") for r in rows))
top = sorted(rows, key=lambda r: -r.get("layer_us",0))[:8]
print("top layers:", [(r.get("layer"), r.get("pipe"), round(r.get("layer_us",0)/1e6,3)) for r in top])