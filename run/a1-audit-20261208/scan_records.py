import json, os, sys

def walk(root):
    out = []
    for dirpath, dirs, files in os.walk(root):
        for f in sorted(files):
            if not f.endswith('.json'):
                continue
            p = os.path.join(dirpath, f)
            try:
                d = json.load(open(p))
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            if 'sha256' not in d and 'engine_sha256' not in d:
                continue
            reqs = d.get('requests') or []
            walls = d.get('walls') or []
            out.append(dict(path=p, sha=(d.get('sha256') or '')[:16],
                            eng=(d.get('engine_sha256') or '')[:16],
                            wall=d.get('wall_s'), nreq=len(reqs),
                            elog=d.get('elog'), stamp=reqs[0].get('elog_start') if reqs else None,
                            stampend=reqs[0].get('elog_end') if reqs else None))
    return out

for root in sys.argv[1:]:
    rows = walk(root)
    print('##', root, len(rows), 'records')
    for r in rows:
        print(' ', os.path.relpath(r['path'], root), '| sha', r['sha'], '| eng', r['eng'],
              '| wall', r['wall'], '| reqs', r['nreq'], '| elog', r['stamp'], r['stampend'])
