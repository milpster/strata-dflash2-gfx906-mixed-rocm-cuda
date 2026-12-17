import json, os, glob, sys

def resolve(elog):
    if os.path.exists(elog):
        return elog
    marker = '/out/'
    if marker in elog:
        tail = elog.split(marker, 1)[1]
        comp, rest = tail.split('/', 1)
        base = elog.split(marker, 1)[0] + marker
        cands = sorted(glob.glob(base + comp + '*'))
        for c in cands:
            p = os.path.join(c, rest)
            if os.path.exists(p):
                return p
    return elog

def leg(recpath):
    d = json.load(open(recpath))
    elog = resolve(d.get('elog'))
    a = d.get('elog_start'); b = d.get('elog_end')
    if a is None and d.get('requests'):
        a = d['requests'][0].get('elog_start'); b = d['requests'][0].get('elog_end')
    raw = open(elog, 'rb').read().replace(b'\x00', b'')
    sl = raw[a:b] if a is not None else raw
    txt = sl.decode('utf-8', 'replace')
    print('##', recpath)
    print('   sha', (d.get('sha256') or '')[:16], '| eng', (d.get('engine_sha256') or '')[:16],
          '| wall', d.get('wall_s'), '| slice', a, b)
    for line in txt.splitlines():
        if ('strata serve: prompt' in line or 'strata decode timing' in line
                or 'STRATA_GEN_ANCHOR: anchor' in line):
            print('   |', line[:280])

for p in sys.argv[1:]:
    leg(p)
