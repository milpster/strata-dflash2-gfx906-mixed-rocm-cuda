import glob, json, os, sys

def boot_marks(raw):
    marks = []
    for tok, kind in ((b'engine started:', 'boot'), (b'helper-resident', 'res'), (b'pre-filled', 'prefill')):
        i = raw.find(tok)
        while i != -1:
            marks.append((i, kind))
            i = raw.find(tok, i + 1)
    marks.sort()
    return marks

def resident_at(raw, off):
    # nearest 'helper-resident' at or before off
    n = -1
    j = raw.rfind(b'helper-resident', 0, off)
    if j != -1:
        seg = raw[max(0, j - 60):j]
        digits = b''
        for ch in reversed(seg):
            if 48 <= ch <= 57:
                digits = bytes([ch]) + digits
            elif digits:
                break
        n = int(digits) if digits else -1
    return n

def legs(recroot):
    out = []
    for f in sorted(glob.glob(os.path.join(recroot, '*.json'))):
        d = json.load(open(f))
        if 'sha256' not in d:
            continue
        out.append((f, d))
    return out

for recroot in sys.argv[1:]:
    print('##', recroot)
    cache = {}
    rows = []
    for f, d in legs(recroot):
        elog = d.get('elog') or ''
        a = d.get('elog_start')
        if a is None and d.get('requests'):
            a = d['requests'][0].get('elog_start')
        rows.append((f, d, elog, a))
    for f, d, elog, a in rows:
        if not os.path.exists(elog):
            continue
        if elog not in cache:
            raw = open(elog, 'rb').read().replace(b'\x00', b'')
            cache[elog] = raw
        raw = cache[elog]
        res = resident_at(raw, a) if a is not None else -1
        seg2 = ''
        if a is not None:
            txt = raw[a:a + 200000].decode('utf-8', 'replace')
            for line in txt.splitlines():
                if 'strata serve: prompt' in line and 'reused' in line:
                    seg2 = line.split('tokens = ')[1][:90]
        print('%-30s sha=%-16s res=%-5s %s' % (os.path.basename(f)[:30], (d.get('sha256') or '')[:16], res, seg2))
