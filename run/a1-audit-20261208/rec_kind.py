import glob, json, os
root = 'bench/fault-va/out/repeatability-20261208/records'
for f in sorted(glob.glob(os.path.join(root, '*.json'))):
    d = json.load(open(f))
    print('%-30s arm=%-9s kind=%-8s leg=%-6s sha=%-12s eng=%-8s pid=%s content_from=%s' % (
        os.path.basename(f)[:30], str(d.get('arm'))[:9], str(d.get('kind'))[:8], str(d.get('leg'))[:6],
        (d.get('sha256') or '')[:12], (d.get('engine_sha256') or '')[:8],
        (d.get('mem') or {}).get('engine_pid'), str(d.get('content_from'))[:40]))
