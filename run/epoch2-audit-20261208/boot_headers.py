#!/usr/bin/env python3
"""Read-only: dump boot header context around each route banner in an engine elog."""
import re, sys
path=sys.argv[1]
raw=open(path,'rb').read().replace(b'\0',b'')
lines=raw.decode('utf-8','replace').split('\n')
marks=[i for i,l in enumerate(lines,1) if 'TAIL_SKIP' in l and 'is ON' in l]
print(f"{path}: {len(lines)} lines, banners at {marks}")
for m in marks:
    print('='*20, 'boot banner at line', m)
    lo=max(1,m-28)
    for i in range(lo, min(m+3, len(lines)+1)):
        l=lines[i-1]
        if re.search(r'(fill|argv|command line|cache-dir|mount|model|engine|helper|env|STRATA_|config|gpu|drafter|draft)', l, re.I):
            print(f"{i:6d} {l[:230]}")
