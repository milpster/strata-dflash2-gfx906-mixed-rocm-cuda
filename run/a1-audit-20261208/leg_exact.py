import glob, json, os, sys

def serve_lines(txt):
    out = []
    for line in txt.splitlines():
        if 'strata serve: prompt' in line:
            out.append(line)
    return out

def summarize(line):
    # 'strata serve: prompt N tokens = R reused + K read in T ms (X tok/s), G generated ...'
    try:
        head, rest = line.split('tokens = ', 1)
        total = head.split('prompt ')[-1].strip()
        reused, rest2 = rest.split(' reused + ', 1)
        read, rest3 = rest2.split(' read in ', 1)
        gen = rest3.split(', ', 1)[1] if ', ' in rest3 else ''
        gen = gen.split(' generated')[0]
        acc = rest3.split('drafts accepted ', 1)[1].split(',')[0] if 'drafts accepted' in rest3 else ''
        ck = rest3.split(', ', 3)
        ck = [p for p in ck if 'checkpoints' in p]
        ck = ck[0].strip() if ck else ''
        return 'tot=%s reused=%s read=%s gen=%s acc=%s %s' % (total, reused, read, gen, acc, ck[:40])
    except Exception as ex:
        return 'PARSE_ERR ' + line[:120]

for recroot in sys.argv[1:]:
    print('##', recroot)
    for f in sorted(glob.glob(os.path.join(recroot, '*.json'))):
        d = json.load(open(f))
        if 'sha256' not in d:
            continue
        elog = d.get('elog') or ''
        a = d.get('elog_start'); b = d.get('elog_end')
        if a is None and d.get('requests'):
            a = d['requests'][0].get('elog_start'); b = d['requests'][0].get('elog_end')
        if not (elog and os.path.exists(elog) and a is not None):
            print('%-30s SKIP' % os.path.basename(f)[:30]); continue
        raw = open(elog, 'rb').read().replace(b'\x00', b'')
        txt = raw[a:min(b, len(raw))].decode('utf-8', 'replace')
        lines = serve_lines(txt)
        print('%-30s sha=%-16s n=%d psha=%-12s %s' % (os.path.basename(f)[:30], (d.get('sha256') or '')[:16],
              len(lines), (d.get('prompt_sha256') or '')[:12],
              summarize(lines[0]) if lines else 'NO_SERVE_LINE'))
