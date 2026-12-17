import glob, json, os, re, sys

def res_of(path):
    raw = open(path, 'rb').read().replace(b'\x00', b'')
    vals = [int(m.group(1)) for m in re.finditer(rb'\((\d+) helper-resident excluded\)', raw)]
    boots = len(re.findall(rb'engine started:', raw))
    return vals, boots

roots = sys.argv[1:]
for root in roots:
    for f in sorted(glob.glob(os.path.join(root, '**', '*.engine.log'), recursive=True)):
        vals, boots = res_of(f)
        print('%-58s boots=%d resident=%s' % (os.path.relpath(f, '.'), boots, vals[:8]))
print('=== bootcfg env ===')
for root in roots:
    for f in sorted(glob.glob(os.path.join(root, 'bootcfg', '*.json')))[:6]:
        e = (json.load(open(f)).get('env') or {})
        print('%-58s' % os.path.relpath(f, '.'), {k: e.get(k) for k in ['STRATA_COLD_FILL','STRATA_GEN_ANCHOR','STRATA_RPC_PROFILE','STRATA_DBG_PROMPT_HELPER']})
