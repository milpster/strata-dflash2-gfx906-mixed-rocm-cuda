#!/usr/bin/env python3
import json,re,os,glob,datetime
JUDGE=re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of (\d+))? read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)")
FILL=re.compile(r"filled (\d+) pairs = ([\d.]+) GiB")
def zread(p,a=0,b=None):
    with open(p,"rb") as f:
        f.seek(a); d=f.read() if b is None else f.read(b-a)
    return d.replace(b"\0",b"").decode("utf-8","replace")
def passes(blob):
    o=[]
    for i,m in enumerate(JUDGE.finditer(blob)):
        g=m.groups(); re_=int(g[1]); ph=("cold" if re_==0 else "NOT-COLD") if i==0 else "warm"
        o.append(dict(gen_tok=int(g[6]),gen_ms=int(g[7]),gen_tps=float(g[8]),phase=ph,reused=re_,drafts=None))
    return o
files=set(glob.glob("/mnt/srcds/Strata/bench/**/*.json",recursive=True))
byname={}
for p in files:
    try: rec=json.load(open(p))
    except: continue
    if not isinstance(rec,dict): continue
    if not(rec.get("leg") and rec.get("elog") and rec.get("prompt_sha256")): continue
    key=(rec.get("ts"),rec.get("leg"),rec.get("prompt_sha256"),rec.get("sha256"))
    if key in byname: continue
    byname[key]=(p,rec)
rows=[]
for (p,rec) in byname.values():
    try: blob=zread(rec["elog"],rec["elog_start"],rec["elog_end"])
    except: continue
    ps=passes(blob)
    if not ps: continue
    ts=rec.get("ts") or os.path.getmtime(p); mem=rec.get("mem") or {}
    cf=None
    try:
        head=zread(rec["elog"],0,min(rec.get("elog_start",0),400000)); m=FILL.search(head); cf=float(m.group(2)) if m else None
    except: pass
    # drafts from judge lines for fingerprint
    drafts=[ (mm.group(1)) for mm in re.finditer(r"drafts accepted (\d+) of (\d+)",blob)]
    for j,x in enumerate(ps):
        rows.append(dict(ts=ts,day=datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d"),
          tsstr=datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M"),
          arm=rec.get("arm"),leg=rec.get("leg"),sha=(rec.get("engine_sha256") or "?")[:12],
          corpus=rec["prompt_sha256"][:8],phase=x["phase"],gen_tok=x["gen_tok"],gen_tps=x["gen_tps"],
          swap=mem.get("max_swap_used_mib"),rss=mem.get("max_rss_mib"),cf=cf,
          drafts=drafts[j] if j<len(drafts) else None, src=p))
json.dump(rows,open("/mnt/srcds/Strata/run/speed_changepoint_q2_allrows_20261207.json","w"))
print("total pass rows:",len(rows),"| unique legs:",len({r['src'] for r in rows}))
print()
print("== corpus e0f53e97 (the pp80k used by champion/speed windows): ALL rows sorted by time ==")
print("time             sha        arm             phase  gen_tok tps    cf_GiB swap  rss    drafts")
for r in sorted([r for r in rows if r["corpus"]=="e0f53e97"],key=lambda r:r["ts"]):
    print(f"{r['tsstr']} {r['sha']} {str(r['arm'])[:15]:15} {r['phase']:7} {r['gen_tok']:>6} {r['gen_tps']:5.1f} {str(r['cf']):>6} {str(r['swap']):>5} {str(r['rss']):>6} {str(r['drafts'])}")
print()
# max cold tps per day across all corpora, plus e0f53e97 cold
from collections import defaultdict
dd=defaultdict(list)
for r in rows:
    if r["gen_tok"]>=200 and r["phase"]=="cold": dd[r["day"]].append(r)
print("== per-day cold TG passes (>=200 gen), all corpora: min..max tps and best row ==")
print("day         n   cold_tps(min-max)   best(corpus,sha,cf,swap)")
for d in sorted(dd):
    a=dd[d]; best=max(a,key=lambda x:x["gen_tps"])
    print(f"{d} {len(a):<3} {min(x['gen_tps'] for x in a):5.1f}-{max(x['gen_tps'] for x in a):5.1f}  {best['gen_tps']:.1f} {best['corpus']} {best['sha']} cf={best['cf']} swap={best['swap']}")
