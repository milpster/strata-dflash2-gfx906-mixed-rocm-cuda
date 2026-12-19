import json,sys

def flat(d, p=""):
    out={}
    for k,v in d.items():
        kk=f"{p}.{k}" if p else k
        if isinstance(v,dict): out.update(flat(v,kk))
        else: out[kk]=v
    return out

def load(p): return json.load(open(p))

pairs=[("prev","/mnt/srcds/Strata/bench/fault-va/out/pristine-20261208/bootcfg/cmp-prev.json","/mnt/srcds/Strata/bench/fault-va/out/pristine-20261208/bootcfg/cmp-champ.json"),
       ("vs_dec5","/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/ws0-baseline-20261205/bootcfg/pp80k-A-boot.json","/mnt/srcds/Strata/bench/fault-va/out/pristine-20261208/bootcfg/cmp-prev.json")]
for name,a,b in pairs:
    A,B=load(a),load(b)
    fa,fb=flat(A),flat(B)
    print("="*20,name,a.split('/')[-1],"vs",b.split('/')[-1])
    keys=sorted(set(fa)|set(fb))
    for k in keys:
        if fa.get(k)!=fb.get(k):
            print(f"  {k}:\n    A={fa.get(k)!r}\n    B={fb.get(k)!r}")
