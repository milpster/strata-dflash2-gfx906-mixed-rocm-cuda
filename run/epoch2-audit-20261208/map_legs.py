#!/usr/bin/env python3
"""Read-only: map each records leg to its boot segment in the window elog and print sha + acceptance."""
import json, glob, os, re, sys

def boots(path):
    b=[]
    with open(path,'rb') as f: raw=f.read().replace(b'\0',b'')
    lines=raw.decode('utf-8','replace').split('\n')
    for i,l in enumerate(lines,1):
        if 'ROUTE_TAIL_SKIP' in l or ('strata serve' in l and 'TAIL_SKIP' in l):
            b.append(i)
    return lines, b

for recdir in sys.argv[1:]:
    print('=====', recdir)
    for jf in sorted(glob.glob(os.path.join(recdir,'*.json'))):
        d=json.load(open(jf))
        if not d.get('requests'): continue
        name=os.path.basename(jf)
        sha=d['sha256'][:12]
        reqs=d['requests']
        print(f"{name:42s} legs={len(reqs)} sha={sha} wall={d.get('wall_s')} elog={os.path.basename(str(d.get('elog')))} [{d.get('elog_start')}-{d.get('elog_end')}]")
