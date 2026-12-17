import json, os, sys, collections

def rows(root):
    for dp, ds, fs in os.walk(root):
        for f in sorted(fs):
            if not f.endswith('.json'): continue
            p = os.path.join(dp, f)
            try: d = json.load(open(p))
            except Exception: continue
            if not isinstance(d, dict) or ('sha256' not in d and 'engine_sha256' not in d): continue
            yield os.path.relpath(p, root), d

root = sys.argv[1]
recs = list(rows(root))
print('## %s : %d records' % (root, len(recs)))
print('%-34s %-14s %-14s %-8s %-6s %-6s %-6s' % ('file','prompt_sha','out_sha','pbytes','maxtok','ctx','eng'))
for name, d in recs:
    print('%-34s %-14s %-14s %-8s %-6s %-6s %-6s' % (name[-34:], (d.get('prompt_sha256') or '')[:12],
          (d.get('sha256') or '')[:12], d.get('prompt_bytes'), d.get('max_tokens'), d.get('ctx'), (d.get('engine_sha256') or '')[:8]))
cold = [d for n, d in recs if 'warm' not in n]
shas = collections.Counter((d.get('sha256') or '')[:16] for d in cold)
print('cold legs:', len(cold), '| distinct sha:', len(shas), '| mode:', shas.most_common(3))
psh = collections.Counter((d.get('prompt_sha256') or '')[:16] for d in cold)
print('cold prompt_sha distinct:', len(psh), '| modes:', psh.most_common(3))
allsha = collections.Counter((d.get('sha256') or '')[:16] for n, d in recs)
print('all records distinct sha:', len(allsha), '| top mode:', allsha.most_common(2))
