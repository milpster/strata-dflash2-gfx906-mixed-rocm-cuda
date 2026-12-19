#!/usr/bin/env python3
import re,sys
p=sys.argv[1]; a=int(sys.argv[2]); b=int(sys.argv[3])
d=open(p,'rb').read().replace(b'\x00',b'').decode('utf-8','replace')[a:b]
for m in re.finditer(r'strata decode timing:[^\n]*', d):
    print(m.group()[:520])
print('--- prompt line ---')
for m in re.finditer(r'strata serve: prompt 80066[^\n]*', d):
    print(m.group()[:260])
