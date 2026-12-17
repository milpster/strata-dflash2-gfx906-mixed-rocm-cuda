#!/usr/bin/env python3
"""Read-only: for each leg record, locate its byte range in the elog, report boot segment,
acceptance line, and mount/restore lines within range."""
import json, glob, os, re, sys

PROMPT = re.compile(r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, (\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)')
TAIL = re.compile(r'TAIL_SKIP=\d+ is ON')

def load(path):
    raw=open(path,'rb').read().replace(b'\0',b'')
    lines=raw.decode('utf-8','replace').split('\n')
    offs=[]; pos=0
    for l in raw.split(b'\n'):
        offs.append(pos); pos += len(l)+1
    return lines, offs

def line_of(offs, byte):
    lo,hi=0,len(offs)-1
    while lo<hi:
        mid=(lo+hi+1)//2
        if offs[mid]<=byte: lo=mid
        else: hi=mid-1
    return lo+1

def main(recglob):
    for recdir in recglob:
        print('=====', recdir)
        for jf in sorted(glob.glob(os.path.join(recdir,'*.json'))):
            d=json.load(open(jf))
            if not d.get('requests'): continue
            elog=d.get('elog')
            if not elog or not os.path.exists(elog):
                print(f"{os.path.basename(jf):40s} MISSING ELOG {elog}"); continue
            lines, offs = load(elog)
            s,e = d['elog_start'], d['elog_end']
            l0,l1 = line_of(offs,s), line_of(offs,e)
            boot_at = max([i for i,l in enumerate(lines,1) if i<=l0 and TAIL.search(l)] or [0])
            acc=[(i,PROMPT.search(lines[i-1])) for i in range(l0,min(l1+1,len(lines))) if PROMPT.search(lines[i-1])]
            mounts=[i for i in range(l0,min(l1+1,len(lines))) if 'draft ring' in lines[i-1]]
            print(f"{os.path.basename(jf):40s} sha={d['sha256'][:8]} lines {l0}-{l1} boot@{boot_at} wall={d.get('wall_s')}")
            for i,m in acc:
                n,reused,read,rm,gen,gm,tps,a,t=m.groups()
                print(f"    acc@{i} prompt={n} gen={gen} tps={tps} accepted {a}/{t}={int(a)/max(1,int(t)):.4f}")
            for i in mounts: print(f"    mount@{i} {lines[i-1][30:150]}")
main(sys.argv[1:])
