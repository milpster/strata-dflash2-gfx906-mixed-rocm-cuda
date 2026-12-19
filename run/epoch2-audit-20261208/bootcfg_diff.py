#!/usr/bin/env python3
"""Read-only: diff two bootcfg json files field by field (args list, env dict, scalars)."""
import json,sys
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
def flat(d,pre=''):
    o={}
    for k,v in d.items():
        if isinstance(v,dict):
            o.update(flat(v,pre+k+'.'))
        elif isinstance(v,list) and pre=='args.':
            o[pre+k]=v
        else:
            o[pre+k]=v
    return o
fa,fb=flat(a),flat(b)
keys=sorted(set(fa)|set(fb))
print(f"A={sys.argv[1]}\nB={sys.argv[2]}")
for k in keys:
    if fa.get(k)!=fb.get(k):
        va,vb=fa.get(k),fb.get(k)
        if k=='args' and isinstance(va,list) and isinstance(vb,list):
            print('  args differ:')
            import difflib
            for ln in difflib.unified_diff([str(x) for x in va],[str(x) for x in vb],'A','B',lineterm='',n=0):
                print('   ',ln)
        else:
            print(f"  {k}:\n    A={str(va)[:300]}\n    B={str(vb)[:300]}")
