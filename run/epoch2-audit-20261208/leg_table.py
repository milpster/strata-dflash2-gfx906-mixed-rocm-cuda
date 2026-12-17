#!/usr/bin/env python3
"""Read-only: per-80k-leg table: engine sha, helper rows at boot, acceptance, sha, lane."""
import json, glob, os, re, datetime
PROMPT=re.compile(r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, (\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)')
ROWS=re.compile(r'(\d+) rows on .*?(\d+\.\d+) GiB')
FILL=re.compile(r'streamed set (\d+) pairs \((\d+) VRAM-, (\d+) helper-resident excluded\)')
WINDOWS=[
 ('/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/ws0-baseline-20261205'),
 ('/mnt/srcds/Strata/bench/fault-va/out/gpu-window-20261207'),
 ('/mnt/srcds/Strata/bench/fault-va/out/gpu-window-20261207/p8ab'),
 ('/mnt/srcds/Strata/bench/fault-va/out/speed-window-20261208'),
 ('/mnt/srcds/Strata/bench/fault-va/out/speed-compare-20261209'),
 ('/mnt/srcds/Strata/bench/fault-va/out/repeatability-20261208'),
]
def lines_of(p):
    raw=open(p,'rb').read().replace(b'\0',b'')
    return raw.decode('utf-8','replace').split('\n'), [0]+[i+1 for i,c in enumerate(raw) if c==10]
rows=[]
for w in WINDOWS:
    files=set(glob.glob(os.path.join(w,'**','*.json'),recursive=True))|set(glob.glob(os.path.join(w,'*.json')))
    for jf in sorted(files):
        try: d=json.load(open(jf))
        except Exception: continue
        if not isinstance(d,dict) or not d.get('requests') or not d.get('ts'): continue
        if not str(d.get('leg','')).endswith('-pp80k') and 'pp80k' not in str(d.get('leg','')): continue
        ep=d.get('elog'); 
        if not ep or not os.path.exists(ep): continue
        L,O=lines_of(ep)
        s=d['elog_start']; ln=sum(1 for x in O if x<=s)
        near=''
        hr=fg=''
        for i in range(ln,max(0,ln-1400),-1):
            if not hr:
                m=ROWS.search(L[i-1])
                if m and 'expert-helper' in L[i-1]: hr=f"{m.group(1)}r/{m.group(2)}G"
            if not fg:
                m=FILL.search(L[i-1])
                if m: fg=f"set{m.group(1)}/{m.group(3)}hx"
            if hr and fg: break
        acc=''
        for i in range(ln, min(ln+400,len(L))):
            m=PROMPT.search(L[i-1])
            if m and m.group(1)=='80066':
                acc=f"{m.group(8)}/{m.group(9)}={int(m.group(8))/int(m.group(9)):.4f}"; break
        dt=datetime.datetime.fromtimestamp(d['ts'])
        rows.append((dt,os.path.basename(jf)[:34],os.path.basename(str(d.get('engine_exe')))[:28],str(d.get('engine_sha256'))[:8],hr,fg,acc,d['sha256'][:8]))
rows.sort()
print(f"{'when':16s} {'leg':34s} {'exe':28s} {'eng':8s} {'helper':10s} {'fill':12s} {'acc':16s} sha")
for r in rows: print(f"{r[0]:%m-%d %H:%M} {r[1]:34s} {r[2]:28s} {r[3]:8s} {r[4]:10s} {r[5]:12s} {r[6]:16s} {r[7]}")
