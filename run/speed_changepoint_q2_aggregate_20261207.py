#!/usr/bin/env python3
import json,datetime,glob,os
rows=json.load(open("/mnt/srcds/Strata/run/speed_changepoint_q2_rows_20261207.json"))
# sha -> exe map from leg jsons
sha2exe={}
_files=glob.glob("/mnt/srcds/Strata/bench/**/records/*.json",recursive=True)+glob.glob("/mnt/srcds/Strata/bench/**/records/*/*.json",recursive=True)
for p in _files:
    if os.path.exists(p+".INVALID"): continue
    try: r=json.load(open(p))
    except: continue
    if isinstance(r,dict) and r.get("engine_sha256") and r.get("engine_exe"):
        sha2exe.setdefault(r["engine_sha256"][:12],set()).add(r["engine_exe"])
print("== engine sha -> exe ==")
for s,exes in sorted(sha2exe.items()):
    print(s, " | ".join(sorted(exes))[:160])
print()
# TG-like passes only (gen_tok>=200) grouped by day/corpus/phase
from collections import defaultdict
g=defaultdict(list)
for r in rows:
    if r["gen_tok"]>=200:
        g[(r["day"],r["corpus"],r["phase"])].append(r)
print("== TG-like (>=200 gen) day x corpus x phase; shas, tps min-max, cf, swap ==")
print("day         corpus    phase  n   tps(min-max)          shas                 cf_GiB       swap_mib")
for k in sorted(g):
    a=g[k]; tps=[x["gen_tps"] for x in a]
    shas=sorted({x["sha"] for x in a}); cfs=sorted({str(x["cf"]) for x in a}); sws=[x["swap"] for x in a if x["swap"] is not None]
    print(f"{k[0]} {k[1]} {k[2]:8} {len(a):<3} {min(tps):5.1f}-{max(tps):5.1f}  {','.join(shas):20} cf={','.join(cfs):12} swap={min(sws) if sws else '-'}..{max(sws) if sws else '-'}")
print()
# any TG pass >=34 anywhere, and >=33
print("== every TG-like pass with gen_tps>=33 (cold or warm) ==")
for r in sorted([r for r in rows if r["gen_tok"]>=200 and r["gen_tps"]>=33],key=lambda r:r["ts"]):
    print(f"{r['tsstr']} sha={r['sha']} arm={r['arm']} {r['phase']} {r['gen_tok']}gen {r['gen_tps']:.1f}tps cf={r['cf']} swap={r['swap']} corpus={r['corpus']}")
