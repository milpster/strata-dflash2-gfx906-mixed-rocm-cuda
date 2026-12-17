#!/usr/bin/env python3
# map elog byte offsets of 'engine started' and 'drafts accepted' to lines
import re,sys
p=sys.argv[1]
b=open(p,'rb').read().replace(b'\x00',b'')
offs=[m.start() for m in re.finditer(rb'engine started', b)]
print("engine-started offsets:", offs)
for m in re.finditer(rb'drafts accepted[^\n]*', b):
    print(m.start(), m.group().decode('utf-8','replace')[:160])
