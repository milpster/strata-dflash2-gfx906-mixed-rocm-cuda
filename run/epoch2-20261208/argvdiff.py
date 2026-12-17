#!/usr/bin/env python3
import re,sys
def load_norm(p):
    s=open(p,encoding='utf-8',errors='replace').read().replace('\x00','').strip()
    s=re.sub(r'^\[strata\]\s*\S+ \S+ engine started:\s*','',s)
    toks=s.split()
    # drop the leading timestamp token if present already handled
    return toks
a=load_norm(sys.argv[1]); b=load_norm(sys.argv[2])
import difflib
sm=difflib.SequenceMatcher(a=a,b=b)
print("=== argv token diff Dec5(pp80k-A) vs tonight(p10 boot4) ===")
for tag,i1,i2,j1,j2 in sm.get_opcodes():
    if tag=='equal': continue
    print(f"  {tag}: DEC5={a[i1:i2]}  ->  P10={b[j1:j2]}")
print("len dec5",len(a),"len p10",len(b))
