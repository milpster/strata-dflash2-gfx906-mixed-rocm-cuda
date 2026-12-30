#!/usr/bin/env python3
import os, re, sys

FIELD = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)=(-?[0-9.]+)')

def kv(text):
    return dict(FIELD.findall(text))

PREFIX = ('verbatim=', 'trunk=', 'moe=', 'stage_verbatim=')

def raw(line):
    for p in PREFIX:
        if line.startswith(p):
            return line[len(p):]
    return line

def main():
    path, level = sys.argv[1], sys.argv[2]
    pending, calls = [], []
    for line in open(path, errors='replace'):
        line = raw(line.rstrip('\n'))
        if line.startswith('[nc-trunk]') or line.startswith('[nc-moe]'):
            pending.append(line)
            continue
        if line.startswith('[nc-stream]'):
            cur = {'tokens': kv(line).get('chunk_tokens', '?'),
                   'wall': float(kv(line).get('chunk_wall_ms', 0.0)),
                   'trunk': {}, 'moe': {}, 'trunk_rows': {}, 'moe_rows': {}, 'bad': []}
            calls.append(cur)
            for row in pending:
                if row.startswith('[nc-trunk]'):
                    d = kv(row)
                    card = d.get('card', '?')
                    cur['trunk_rows'][card] = cur['trunk_rows'].get(card, 0) + 1
                    if 'kind=DRAIN_FAIL' in row:
                        cur['bad'].append('trunk card=%s kind=DRAIN_FAIL drain_ms=%s' % (card, d.get('drain_ms')))
                        continue
                    if 'trunk_ms' not in d:
                        cur['bad'].append('trunk card=%s carries no trunk_ms' % card)
                        continue
                    if float(d['trunk_ms']) < 0:
                        cur['bad'].append('trunk card=%s trunk_ms=%s' % (card, d['trunk_ms']))
                        continue
                    cur['trunk'][card] = cur['trunk'].get(card, 0.0) + float(d['trunk_ms'])
                elif row.startswith('[nc-moe]'):
                    d = kv(row)
                    card = d.get('card', '?')
                    cur['moe_rows'][card] = cur['moe_rows'].get(card, 0) + 1
                    if 'stage_ms' not in d:
                        cur['bad'].append('moe card=%s layer=%s carries no stage_ms' % (card, d.get('layer')))
                        continue
                    if float(d['stage_ms']) < 0:
                        cur['bad'].append('moe card=%s layer=%s stage_ms=%s' % (card, d.get('layer'), d['stage_ms']))
                        continue
                    cur['moe'][card] = cur['moe'].get(card, 0.0) + float(d['stage_ms'])
            pending = []
    out, rc = [], 0
    out.append('arithmetic_level=%s input=%s order=engine_log calls_with_stage_rows=%d' % (level, os.path.basename(path), len(calls)))
    if not calls:
        out.append('gate=REJECT no [nc-stream] row follows any stage rows: the timer printed nothing this gate can scope')
        print('\n'.join(out))
        return 1
    if pending:
        out.append('gate=REJECT %d stage row(s) at the end of the leg have no [nc-stream] row after them' % len(pending))
        rc = 1
    for i, c in enumerate(calls, 1):
        if c['bad']:
            out.append('gate=REJECT call %d chunk_tokens=%s carries an unreadable stage row, which must not pass vacuously: %s'
                       % (i, c['tokens'], c['bad'][:3]))
            rc = 1
            continue
        cards = sorted(set(c['trunk_rows']) | set(c['moe_rows']))
        if not cards:
            out.append('call %d chunk_tokens=%s has no per-card stage rows' % (i, c['tokens']))
            continue
        for card in cards:
            if not c['trunk_rows'].get(card):
                out.append('gate=REJECT call %d card %s has [nc-moe] rows and no [nc-trunk] row: the drain is missing'
                           % (i, card))
                rc = 1
                continue
            if not c['moe_rows'].get(card):
                out.append('gate=REJECT call %d card %s has [nc-trunk] rows and no [nc-moe] row: the stage rows are missing'
                           % (i, card))
                rc = 1
                continue
            if card not in c['trunk'] or card not in c['moe']:
                out.append('gate=REJECT call %d card %s has %d trunk row(s) and %d moe row(s) but not every one of them carried its own ms value'
                           % (i, card, c['trunk_rows'][card], c['moe_rows'][card]))
                rc = 1
                continue
            trunk_sum = c['trunk'][card]
            stage_sum = c['moe'][card]
            total = trunk_sum + stage_sum
            verdict = 'under' if total <= c['wall'] else 'OVER'
            out.append('call %d card %s chunk_tokens=%s trunk_rows=%d trunk_ms=%.3f moe_rows=%d stage_ms=%.3f sum_ms=%.3f chunk_wall_ms=%.3f %s'
                       % (i, card, c['tokens'], c['trunk_rows'][card], trunk_sum, c['moe_rows'][card], stage_sum,
                          total, c['wall'], verdict))
            if verdict == 'OVER':
                out.append('gate=REJECT call %d card %s: trunk_sum + stage_sum = %.3f exceeds that call own chunk_wall_ms %.3f'
                           % (i, card, total, c['wall']))
                rc = 1
    out.append('arithmetic_note=input is the order-preserving engine slice log, where [nc-trunk] and [nc-moe] rows precede the [nc-stream] row of the chunk that produced them (print_stage_stats runs before print_stream_stats); each call is that bucket; trunk_sum is the SUM of trunk_ms over every [nc-trunk] row in the bucket, one row per chunk (8k prefill 2 chunks, 16k prefill 3), and every such row must carry trunk_ms; cards are never summed together')
    if rc == 0:
        out.append('arithmetic_gate=PASS')
    print('\n'.join(out))
    return rc

sys.exit(main())
