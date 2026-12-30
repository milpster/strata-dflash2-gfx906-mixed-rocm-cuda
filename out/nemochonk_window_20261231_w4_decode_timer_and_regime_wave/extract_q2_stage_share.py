#!/usr/bin/env python3
import os, re, sys

EV = os.environ.get('NC_EV', '/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave')
FIELD = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)=(-?[0-9.]+)')
PLACE = re.compile(r'card=(\d+) layer=(\d+)')

def kv(text):
    return dict(FIELD.findall(text))

def load(tag):
    path = os.path.join(EV, tag + '_engine_slice.log')
    pending, calls = [], []
    for line in open(path, errors='replace'):
        line = line.rstrip('\n')
        if line.startswith('[nc-trunk]') or line.startswith('[nc-moe]'):
            pending.append(line)
        elif line.startswith('[nc-stream]'):
            d = kv(line)
            calls.append({'tokens': d.get('chunk_tokens'), 'req': d.get('req_tokens'),
                          'wall': float(d.get('chunk_wall_ms', 0.0)), 'rows': pending})
            pending = []
    return calls

def report(tag):
    calls = load(tag)
    print('leg=%s calls=%d' % (tag, len(calls)))
    for ci, c in enumerate(calls, 1):
        trunk, stage, layers = {}, {}, {}
        for row in c['rows']:
            d = kv(row)
            card = d.get('card', '?')
            if row.startswith('[nc-trunk]'):
                trunk.setdefault(card, []).append(float(d.get('trunk_ms', -1)))
            else:
                ms = float(d.get('stage_ms', -1))
                stage.setdefault(card, []).append(ms)
                layers.setdefault(card, []).append((int(d.get('layer', -1)), ms))
        print('  call %d chunk_tokens=%s req_tokens=%s chunk_wall_ms=%.3f' % (ci, c['tokens'], c['req'], c['wall']))
        for card in sorted(set(list(trunk) + list(stage)), key=lambda x: int(x) if x.isdigit() else 999):
            t = sum(trunk.get(card, []))
            s = sum(stage.get(card, []))
            n = len(stage.get(card, []))
            print('    card %s trunk_rows=%d trunk_ms=%.3f stage_rows=%d stage_ms=%.3f stage_share=%.2f%% trunk_share=%.2f%% sum_share=%.2f%%' % (
                card, len(trunk.get(card, [])), t, n, s,
                100.0 * s / c['wall'] if c['wall'] else -1,
                100.0 * t / c['wall'] if c['wall'] else -1,
                100.0 * (s + t) / c['wall'] if c['wall'] else -1))
            if layers.get(card):
                ids = [l for l, _ in layers[card]]
                top = sorted(layers[card], key=lambda x: -x[1])[:5]
                print('      layers=%s' % ','.join(str(i) for i in ids))
                print('      top5=%s' % ';'.join('%d:%.3f' % (l, m) for l, m in top))

for tag in sys.argv[1:]:
    report(tag)
    print()
