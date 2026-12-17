import json, glob, os, sys

pat_sha = sys.argv[1] if len(sys.argv) > 1 else ''
pat_eng = sys.argv[2] if len(sys.argv) > 2 else ''
hits = []
for f in sorted(glob.glob(sys.argv[3] + '/*.json')):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if not isinstance(d, dict):
        continue
    s = d.get('sha256') or ''
    e = d.get('engine_sha256') or ''
    if (pat_sha and s.startswith(pat_sha)) or (pat_eng and e.startswith(pat_eng)):
        hits.append((os.path.basename(f), s[:16], e[:16], d.get('wall_s')))
print(len(hits), 'hits')
for h in hits:
    print(h)
