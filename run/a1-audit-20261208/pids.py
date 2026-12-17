import json, glob, os
for f in sorted(glob.glob('bench/fault-va/out/repeatability-20261208/records/cmp-*-pp80k.json')):
    d = json.load(open(f))
    m = d.get('mem') or {}
    print(os.path.basename(f)[:30], '| pid', m.get('engine_pid'), '| elog', (d.get('elog') or '').split('/')[-1], '| sha', (d.get('sha256') or '')[:12])
