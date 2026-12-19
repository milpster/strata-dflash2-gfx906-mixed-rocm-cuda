import json, re, sys

elog = sys.argv[1]
raw = open(elog, 'rb').read()
txt = raw.replace(b'\x00', b'')
# byte offsets of boot and residency lines
marks = []
for m in re.finditer(rb'engine started:', txt):
    marks.append(('boot', m.start()))
for m in re.finditer(rb'helper-resident', txt):
    marks.append(('res', m.start()))
marks.sort(key=lambda x: x[1])
for kind, off in marks:
    line = txt[off:off+220].split(b'\n')[0].decode('utf-8','replace')
    print(kind, off, line[:150])
print('--- records ---')
for f in sys.argv[2:]:
    d = json.load(open(f))
    print(f.split('/')[-1], 'range', d.get('elog_start'), d.get('elog_end'), 'sha', (d.get('sha256') or '')[:12])
