#!/usr/bin/env python3
# extract full key lines within byte windows for a specific boot
import re,sys
p=sys.argv[1]; a=int(sys.argv[2]); b=int(sys.argv[3])
data=open(p,'rb').read().replace(b'\x00',b'')
seg=data[a:b].decode('utf-8','replace')
pats=[r'engine started',r'expert cache auto',r'expert cache \d+ slots',r'pre-filled',r'layer split, CUDA1:',r'expert-helper: \d+ rows',r'two channels',r'proxy: \d+ experts',r'prompt path borrows',r'STRATA_COLD_FILL=3: streamed',r'VRAM free with everything',r'verify: window up to',r'foresight swap: 2 slots',r'ROUTE_TAIL_SKIP',r'drafts accepted',r'decode timing:',r'draft ring',r'spec',r'tier',r'draft head']
for pat in pats:
    for m in re.finditer(pat, seg):
        ls=seg.rfind('\n',0,m.start())+1; le=seg.find('\n',m.start())
        if le<0: le=len(seg)
        print(f"[{pat}] {seg[ls:le][:230]}")
