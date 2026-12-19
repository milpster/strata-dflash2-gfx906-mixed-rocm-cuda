#!/usr/bin/env python3
import json,re,os,glob,datetime
JUDGE=re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of (\d+))? read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)")
FILL=re.compile(r"filled (\d+) pairs = ([\d.]+) GiB")
def readz(p,a=0,b=None):
    with open(p,"rb") as f:
        f.seek(a); d=f.read() if b is None else f.read(b-a)
    return d.replace(b"\0",b"").decode("utf-8","replace")
def passes(blob):
    o=[]
    for i,m in enumerate(JUDGE.finditer(blob)):
        g=m.groups(); re_=int(g[1]); ph=("cold" if re_==0 else "NOT-COLD") if i==0 else "warm"
        o.append(dict(gen_tok=int(g[6]),gen_ms=int(g[7]),gen_tps=float(g[8]),phase=ph,reused=re_,read_tps=float(g[5])))
    return o
files=set(glob.glob("/mnt/srcds/Strata/bench/**/records/*.json",recursive=True))
files|=set(glob.glob("/mnt/srcds/Strata/bench/**/records/*/*.json",recursive=True))
files|=set(glob.glob("/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/**/records/*.json",recursive=True))
files|=set(glob.glob("/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/**/records/*/*.json",recursive=True))
rows=[]
for p in sorted(files):
    if os.path.exists(p+".INVALID"): continue
    try: rec=json.load(open(p))
    except: continue
    if not isinstance(rec,dict) or "leg" not in rec or "elog" not in rec: continue
    try: blob=readz(rec["elog"],rec["elog_start"],rec["elog_end"])
    except: continue
    ps=passes(blob)
    if not ps: continue
    ts=rec.get("ts") or os.path.getmtime(p)
    mem=rec.get("mem") or {}
    cf=None
    try:
        head=readz(rec["elog"],0,min(rec.get("elog_start",0),400000))
        m=FILL.search(head); cf=float(m.group(2)) if m else None
    except: pass
    for x in ps:
        rows.append(dict(ts=ts,day=datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d"),
            tsstr=datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M"),
            arm=rec.get("arm"),leg=rec.get("leg"),kind=rec.get("kind"),
            sha=(rec.get("engine_sha256") or "?")[:12],corpus=(rec.get("prompt_sha256") or "?")[:8],
            phase=x["phase"],gen_tok=x["gen_tok"],gen_tps=x["gen_tps"],
            prompt_tok=rec.get("prompt_bytes"),swap=mem.get("max_swap_used_mib"),
            rss=mem.get("max_rss_mib"),cf=cf,src=p))
json.dump(rows,open("/mnt/srcds/Strata/run/speed_changepoint_q2_rows_20261207.json","w"))
print("pass rows:",len(rows),"legs:",len({r['src'] for r in rows}))
from collections import Counter
print("corpora:",Counter(r["corpus"] for r in rows).most_common())
print()
print("== all passes on pp80k corpus e0f53e97 ==")
print("time             sha        arm                 phase    gen_tok gen_tps cf_GiB swap  rss   src")
for r in sorted([r for r in rows if r["corpus"]=="e0f53e97"],key=lambda r:r["ts"]):
    print(f"{r['tsstr']} {r['sha']} {str(r['arm'])[:18]:18} {r['phase']:8} {r['gen_tok']:>6} {r['gen_tps']:6.1f} {str(r['cf']):>6} {str(r['swap']):>5} {str(r['rss']):>6}  {r['src'].split('/out/')[-1]}")
