#!/usr/bin/env python3
import os, re, sys

EV = os.environ.get('NC_EV', '/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave')
FIELD = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)=(-?[0-9.]+)')

def kv(t):
    return dict(FIELD.findall(t))

def calls_of(tag):
    pending, calls = [], []
    for line in open(os.path.join(EV, tag + '_engine_slice.log'), errors='replace'):
        line = line.rstrip('\n')
        if line.startswith('[nc-trunk]') or line.startswith('[nc-moe]'):
            pending.append(line)
        elif line.startswith('[nc-stream]'):
            d = kv(line)
            calls.append({'tokens': d.get('chunk_tokens'), 'wall': float(d.get('chunk_wall_ms', 0.0)), 'rows': pending})
            pending = []
    return calls

def per_layer(tag):
    calls = calls_of(tag)
    pre = calls[0]
    wall = pre['wall']
    agg = {}
    for row in pre['rows']:
        if not row.startswith('[nc-moe]'):
            continue
        d = kv(row)
        card = int(d['card'])
        layer = int(d['layer'])
        agg.setdefault(card, {}).setdefault(layer, 0.0)
        agg[card][layer] += float(d['stage_ms'])
    print('leg=%s prefill_call chunk_tokens=%s chunk_wall_ms=%.3f' % (tag, pre['tokens'], wall))
    for card in sorted(agg):
        tot = sum(agg[card].values())
        print('  card %d per_layer_stage_ms (summed over chunks, %d layers, total %.3f, share %.2f%% of wall)' % (
            card, len(agg[card]), tot, 100.0 * tot / wall))
        for layer in sorted(agg[card]):
            ms = agg[card][layer]
            print('    block %2d stage_ms=%9.3f  per_chunk_avg=%8.3f  share_of_wall=%.2f%%  share_of_card_stage=%.2f%%' % (
                layer, ms, ms / max(1.0, round(len(pre['rows']) / len(agg[card]))), 100.0 * ms / wall, 100.0 * ms / tot))

for tag in sys.argv[1:]:
    per_layer(tag)
    print()
