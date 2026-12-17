#!/usr/bin/env python3
import re,sys,glob,os
def scan(p):
    data=open(p,'rb').read().replace(b'\x00',b'')
    starts=[m.start() for m in re.finditer(rb'engine started',data)]
    if not starts: starts=[0]
    def boot_of(o):
        b=0
        for i,s in enumerate(starts):
            if o>=s:b=i+1
        return b
    rows=[]
    for m in re.finditer(rb'(the draft ring for the rewind to 80061 restored from its pair|no longer retains a rewind to 80061|mounting target-only with a cold drafter)', data):
        rows.append((boot_of(m.start()), m.group().decode()[:60]))
    # 80066 acceptance per boot
    acc=[]
    for m in re.finditer(rb'prompt 80066 tokens[^\n]*drafts accepted (\d+) of (\d+)', data):
        acc.append((boot_of(m.start()), int(m.group(1)), int(m.group(2))))
    print(f"== {os.path.basename(p)} ({os.path.dirname(p)})")
    for b,t in rows: print(f"   boot{b}: {t}")
    for b,a,c in acc: print(f"   boot{b}: 80066 accept {a}/{c} = {a/c:.3f}")
for p in sys.argv[1:]:
    scan(p)
