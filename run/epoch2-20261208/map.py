#!/usr/bin/env python3
import re,sys
p=sys.argv[1]
data=open(p,'rb').read().replace(b'\x00',b'')
starts=[m.start() for m in re.finditer(rb'engine started', data)]
def boot_of(off):
    b=0
    for i,s in enumerate(starts):
        if off>=s: b=i+1
    return b
for m in re.finditer(rb'strata serve: prompt \d+ tokens[^\n]*', data):
    line=m.group().decode('utf-8','replace')
    if '80066' in line or '80340' in line:
        print(f"off={m.start()} boot={boot_of(m.start())} {line[:190]}")
print("---- boots at:", starts)
