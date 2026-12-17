#!/usr/bin/env python3
"""Read-only: cross-window leg inventory with boot/kernel attribution (boot table from journalctl --list-boots)."""
import json, glob, os, datetime, subprocess

BOOTS=[(-2,'2026-12-04 20:23:47','2026-12-07 16:31:31','7.3.7'),
       (-1,'2026-12-07 16:32:10','2026-12-07 17:16:38','7.3.8'),
       (0 ,'2026-12-07 17:17:43','2026-12-09 00:00:00','7.3.8')]
def boot_of(dt):
    for b,s,e,k in BOOTS:
        if datetime.datetime.strptime(s,'%Y-%m-%d %H:%M:%S')<=dt<=datetime.datetime.strptime(e,'%Y-%m-%d %H:%M:%S'):
            return b,k
    return None,'?'

WINDOWS=[
 ('ws0-baseline-20261205','/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/ws0-baseline-20261205/records'),
 ('p8ab','/mnt/srcds/Strata/bench/fault-va/out/gpu-window-20261207/p8ab/records'),
 ('gpu-window-20261207','/mnt/srcds/Strata/bench/fault-va/out/gpu-window-20261207/records'),
 ('speed-window-20261208','/mnt/srcds/Strata/bench/fault-va/out/speed-window-20261208/records'),
 ('speed-compare-20261209','/mnt/srcds/Strata/bench/fault-va/out/speed-compare-20261209/records'),
 ('repeatability-20261208','/mnt/srcds/Strata/bench/fault-va/out/repeatability-20261208/records'),
]
rows=[]
for w,d in WINDOWS:
    files=set(glob.glob(os.path.join(d,'**','*.json'), recursive=True))|set(glob.glob(os.path.join(d,'..','*.json')))
    for jf in sorted(files):
        try: r=json.load(open(jf))
        except Exception: continue
        if not r.get('requests'): continue
        ts=r.get('ts'); 
        if not ts: continue
        dt=datetime.datetime.fromtimestamp(ts)
        b,k=boot_of(dt)
        rows.append((dt,w,os.path.basename(jf)[:40],r['sha256'][:8],r.get('kind'),r.get('ctx'),b,k))
rows.sort()
print(f"{'when':20s} {'boot':4s} {'kern':6s} {'window':26s} {'leg':40s} {'sha':8s} kind ctx")
for dt,w,n,s,kind,ctx,b,k in rows:
    print(f"{dt:%Y-%m-%d %H:%M:%S} {str(b):4s} {k:6s} {w:26s} {n:40s} {s:8s} {str(kind):7s} {ctx}")
