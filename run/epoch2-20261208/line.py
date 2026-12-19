#!/usr/bin/env python3
import re,sys
def line(p, pat):
    b=open(p,'rb').read().replace(b'\x00',b'').decode('utf-8','replace')
    for m in re.finditer(pat,b):
        ls=b.rfind('\n',0,m.start())+1; le=b.find('\n',m.start())
        print(b[ls:(le if le>0 else len(b))][:400])
# args: file, pat
line(sys.argv[1], sys.argv[2])
