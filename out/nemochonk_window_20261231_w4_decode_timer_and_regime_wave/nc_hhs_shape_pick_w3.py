#!/usr/bin/env python3
import json, os, re, sys

EV = os.path.dirname(os.path.abspath(__file__))
DAT = os.environ.get('NC_TENSILE', '/home/srcds/rocm-gfx906-xnack/lib/rocblas/library/TensileLibrary_gfx906.dat')

SHAPES = [
    ('GDP_fused_in', 18528, 3072, 32),
    ('MoE_shared_w1', 4096, 3072, 28),
    ('MoE_shared_w2', 3072, 4096, 28),
    ('MoE_latent_down', 768, 3072, 28),
    ('MoE_latent_up', 3072, 768, 28),
    ('Dense_w1', 12288, 3072, 4),
    ('Dense_w2', 3072, 12288, 4),
    ('DSA_attn_output', 3072, 4096, 8),
]

def load_tables(path):
    import msgpack
    unp = msgpack.Unpacker(None, raw=False, strict_map_key=False, max_buffer_size=0)
    unp.feed(open(path, 'rb').read())
    d = unp.unpack()
    by = {s['index']: s['name'] for s in d['solutions']}
    tables = []

    def walk(node, ops, types, hpa, depth=0):
        if not isinstance(node, dict) or depth > 12:
            return
        t = node.get('type')
        if t == 'Hardware':
            for r in node.get('rows', []):
                walk(r.get('library'), ops, types, hpa, depth + 1)
            return
        if t == 'ProblemMap':
            for op, sub in node['map'].items():
                walk(sub, op, types, hpa, depth + 1)
            return
        if t == 'Problem':
            for r in node.get('rows', []):
                tt, hh = types, hpa
                pr = r.get('predicate') or {}
                if pr.get('type') == 'And':
                    for pv in pr.get('value', []):
                        if pv.get('type') == 'TypesEqual':
                            tt = tuple(pv['value'])
                        elif pv.get('type') == 'HighPrecisionAccumulate':
                            hh = pv['value']
                walk(r.get('library'), ops, tt, hh, depth + 1)
            return
        if t == 'Matching':
            tables.append((ops, types, hpa, node.get('table', [])))

    walk(d['library'], '?', '?', '?')
    return by, tables

def tag_of(name):
    if not name:
        return 'none'
    mt = re.search(r'MT\d+x\d+x\d+', name)
    fam = re.search(r'_(HHS|HSS|HB|SB)_', name)
    return (fam.group(1) if fam else '?') + ' ' + (mt.group(0) if mt else '?')

def pick(tables, by, types, hpa, m, n, k):
    for ops, tt, hh, tab in tables:
        if 'Alik_Bljk' not in ops or tuple(tt) != types or hh != hpa:
            continue
        q = (n, m, k)
        best = min(tab, key=lambda r: sum((a - b) ** 2 for a, b in zip(r['key'], q)) ** 0.5)
        return tag_of(by.get(best['index'])), tuple(best['key']), len(tab)
    return 'none', None, 0

def main():
    by, tables = load_tables(DAT)
    out = []
    for M in (8192, 5317):
        print('== M=%d  query key order (N, M, K): the Tensile key is rocBLAS (m=N_ours, n=M_ours, k=K)' % M)
        print('%-16s %-12s %-8s %-28s %-28s' % ('shape', 'N x K', 'flop_T', 'f16out f32-acc (HHS)', 'f32out f32-acc (HSS)'))
        for nm, N, K, calls in SHAPES:
            fl = 2 * M * N * K * calls / 1e12
            a = pick(tables, by, ('Half', 'Half', 'Half', 'Half'), True, M, N, K)
            b = pick(tables, by, ('Half', 'Half', 'Float', 'Float'), True, M, N, K)
            print('%-16s %5dx%-6d %8.3f %-28s %-28s' % (nm, N, K, fl, a[0], b[0]))
            out.append({'m': M, 'shape': nm, 'N': N, 'K': K, 'calls': calls, 'flop_t': round(fl, 3),
                        'hhs': a[0], 'hhs_key': a[1], 'hss': b[0], 'hss_key': b[1]})
            if a[0] != 'none' and 'MT' in a[0]:
                print('%18s dot2_hint=%s (see run/nc_f16_tile_dot2.txt: only MT tiles listed there carry f16 dot2)' %
                      ('', a[0].split()[1]))
    with open(os.path.join(EV, 'hhs_pick_w3.json'), 'w') as f:
        json.dump({'dat': DAT, 'shapes': SHAPES, 'picks': out}, f, indent=1)
    print('M=5317 is the 120k tail shape (120000/ - the draft asks for it so the pick covers the deep prompt)')
    print('written', os.path.join(EV, 'hhs_pick_w3.json'))

main()