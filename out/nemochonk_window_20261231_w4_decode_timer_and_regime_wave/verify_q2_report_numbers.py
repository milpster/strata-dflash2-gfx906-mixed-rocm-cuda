#!/usr/bin/env python3
import os, re, sys

EV = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(EV, 'W4_Q2_WINDOW_REPORT_2.txt')
FIELD = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)=(-?[0-9.]+)')
LEGS = ['lw4_t_8k_L2', 'lw4_t_16k_L2', 'lw4_t_8k_L3']
fails = []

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
            calls.append({'tokens': int(float(d['chunk_tokens'])), 'wall': float(d['chunk_wall_ms']), 'rows': pending})
            pending = []
    return calls

def want(text, needle, what):
    if needle not in text:
        fails.append('MISSING %s: %s' % (what, needle))

def main():
    rep = open(REPORT).read()
    census = {'lw4_t_8k_L2': 84, 'lw4_t_16k_L2': 112, 'lw4_t_8k_L3': 84}
    checked = 0
    for tag in LEGS:
        calls = calls_of(tag)
        if len(calls) != 2:
            fails.append('%s expected 2 calls with stage rows, got %d' % (tag, len(calls)))
            continue
        total = sum(1 for r in calls[0]['rows'] + calls[1]['rows'] if r.startswith('[nc-moe]'))
        if total != census[tag]:
            fails.append('%s moe rows %d != expected %d' % (tag, total, census[tag]))
        pre = calls[0]
        chunks = (pre['tokens'] - 37) // 8192 + 1
        for card in (0, 1):
            stage = trunk = 0.0
            layers = set()
            rows = 0
            for r in pre['rows']:
                d = kv(r)
                if int(d['card']) != card:
                    continue
                if r.startswith('[nc-moe]'):
                    stage += float(d['stage_ms'])
                    layers.add(int(d['layer']))
                    rows += 1
                else:
                    trunk += float(d['trunk_ms'])
            if len(layers) != 14:
                fails.append('%s card %d distinct layers %d != 14' % (tag, card, len(layers)))
            if rows != 14 * chunks:
                fails.append('%s card %d prefill rows %d != %d' % (tag, card, rows, 14 * chunks))
            sshare = 100.0 * stage / pre['wall']
            tshare = 100.0 * trunk / pre['wall']
            label = '%s card %d' % (tag, card)
            want(rep, '%.2f %%' % sshare, label + ' stage share')
            want(rep, '%.2f %%' % tshare, label + ' trunk share')
            checked += 2
            print('%-18s chunk_tokens=%d wall=%.3f rows=%d stage=%.3f (%.4f%%) trunk=%.3f (%.4f%%) layers=%d'
                  % (label, pre['tokens'], pre['wall'], rows, stage, sshare, trunk, tshare, len(layers)))
        tail = calls[1]
        for card in (0, 1):
            stage = trunk = 0.0
            n = 0
            for r in tail['rows']:
                d = kv(r)
                if int(d['card']) != card:
                    continue
                if r.startswith('[nc-moe]'):
                    stage += float(d['stage_ms'])
                    n += 1
                else:
                    trunk += float(d['trunk_ms'])
            if n != 14:
                fails.append('%s TAIL card %d rows %d != 14' % (tag, card, n))
            want(rep, '%.2f %%' % (100.0 * stage / tail['wall']), '%s TAIL card %d stage share' % (tag, card))
            want(rep, '%.2f %%' % (100.0 * trunk / tail['wall']), '%s TAIL card %d trunk share' % (tag, card))
            checked += 2
            print('%-18s TAIL wall=%.3f rows=%d stage=%.3f (%.4f%%) trunk=%.3f (%.4f%%)'
                  % ('%s card %d' % (tag, card), tail['wall'], n, stage, 100.0 * stage / tail['wall'], trunk, 100.0 * trunk / tail['wall']))
    if fails:
        for f in fails:
            print('FAIL ' + f)
        print('report_number_check=FAIL count=%d' % len(fails))
        return 1
    print('report_number_check=PASS %d reported figures recomputed from the engine slices and found verbatim' % checked)
    return 0

sys.exit(main())
