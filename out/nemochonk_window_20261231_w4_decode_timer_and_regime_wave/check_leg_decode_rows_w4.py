#!/usr/bin/env python3
import json, re, sys

FIELD = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)=(-?[0-9.]+)')

def kv(text):
    return dict(FIELD.findall(text))

def main():
    path, sumpath, lookupt = sys.argv[1], sys.argv[2], sys.argv[3]
    rows, dec = [], []
    for line in open(path, errors='replace'):
        m = re.match(r'^verbatim=(\[nc-stream\].*)$', line.rstrip('\n'))
        if m:
            d = kv(m.group(1))
            rows.append({'tokens': int(d.get('chunk_tokens', 0)),
                         'req': int(d.get('req_tokens', 0)),
                         'wall': float(d.get('chunk_wall_ms', 0.0))})
            continue
        m = re.match(r'^decode_verbatim=(\[nc-decode\].*)$', line.rstrip('\n'))
        if m:
            dec.append(m.group(1))
    try:
        summ = json.load(open(sumpath))
    except Exception:
        summ = {}
    ptok = int(summ.get('prompt_tokens') or 0)
    compl = int(summ.get('completion_tokens') or 0)
    v = int(lookupt) + 1
    out, rc = [], 0
    out.append('decode_ptok=%d stream_rows=%d decode_lines=%d expect_v=%d' % (ptok, len(rows), len(dec), v))
    if ptok <= 0:
        out.append('gate=REJECT summary prompt_tokens missing: the position rule has no anchor')
        print('\n'.join(out))
        return 1
    if not rows:
        out.append('gate=REJECT no [nc-stream] rows in the leg')
        print('\n'.join(out))
        return 1
    pre = [i for i, r in enumerate(rows) if r['tokens'] > 6 and r['req'] == ptok - 2]
    tail = [i for i, r in enumerate(rows) if r['tokens'] == 2 and r['req'] == ptok]
    if len(pre) != 1 or pre[0] != 0:
        out.append('gate=REJECT the PREFILL must be the first row with chunk_tokens > 6 and req_tokens == ptok-2 == %d; found %d such rows at %s' % (ptok - 2, len(pre), pre))
        rc = 1
    if len(tail) != 1:
        out.append('gate=REJECT the TAIL must be the one row with chunk_tokens == 2 and req_tokens == ptok == %d; found %d at %s' % (ptok, len(tail), tail))
        rc = 1
    dec_rows = [i for i in range(len(rows)) if i not in pre and i not in tail]
    out.append('decode_classification prefill_rows=%d tail_rows=%d decode_rows=%d' % (len(pre), len(tail), len(dec_rows)))
    if not dec_rows:
        out.append('gate=REJECT no DECODE row: every row is the PREFILL or the TAIL')
        rc = 1
    if not dec:
        out.append('gate=REJECT no [nc-decode] line at all on a boot that armed the decode flag')
        print('\n'.join(out))
        return 1
    seen = [kv(l) for l in dec]
    need = ['g', 'union_per_pass', 'misses_per_pass_token', 'cold_wait_ms']
    missing = [f for f in need if not all(f in d for d in seen)]
    if missing:
        out.append('gate=REJECT [nc-decode] line(s) missing field(s) %s' % ','.join(missing))
        rc = 1
    else:
        out.append('decode_fields=present %s' % ','.join(need))
    if len(rows) != len(dec) + 1:
        out.append('gate=REJECT pairing count: %d [nc-stream] rows != %d [nc-decode] lines + 1' % (len(rows), len(dec)))
        rc = 1
    else:
        out.append('pairing_count=PASS stream=%d decode=%d (+1 for the PREFILL row)' % (len(rows), len(dec)))
    if len(tail) == 1 and len(rows) == len(dec) + 1:
        after = [i for i in range(len(rows)) if i not in pre]
        tail_line = after.index(tail[0])
        out.append('tail_decode_line=index %d of %d, flagged and excluded from every decode figure' % (tail_line, len(dec)))
        bad = [(si, rows[si]['tokens'], int(kv(line).get('call_tokens', -1)))
               for si, line in zip(after, dec) if int(kv(line).get('call_tokens', -1)) != rows[si]['tokens']]
        if bad:
            out.append('gate=REJECT pairing by order (stream row index, chunk_tokens, call_tokens): %s' % bad[:5])
            rc = 1
        else:
            out.append('pairing_by_order=PASS every call_tokens equals its paired chunk_tokens, TAIL line identified by position')
        calls = [int(kv(l).get('call_tokens', 0)) for i, l in enumerate(dec) if i != tail_line]
        passes = len(calls)
        total = sum(calls)
        out.append('decode_passes=%d emitted_sum=%d completion_tokens=%d max_emitted=%d V=%d' % (passes, total, compl, max(calls) if calls else 0, v))
        if calls and max(calls) > v:
            out.append('gate=REJECT a pass emitted %d tokens, above V=%d from --lookup-max-t %s' % (max(calls), v, lookupt))
            rc = 1
        if compl <= 0:
            out.append('gate=REJECT completion_tokens=%d from the summary: the pass count cannot be sanity-checked, so the leg is not citable' % compl)
            rc = 1
        elif passes == 0:
            out.append('gate=REJECT no DECODE pass at all after the position rule, so the leg carries no decode figure')
            rc = 1
        else:
            if total < compl:
                out.append('gate=REJECT the decode passes emitted %d tokens in total, fewer than completion_tokens %d' % (total, compl))
                rc = 1
            lo, hi = compl // v, compl
            if passes < lo or passes > hi:
                out.append('gate=REJECT %d passes sits outside the sane range [%d, %d] for %d completion tokens at V=%d' % (passes, lo, hi, compl, v))
                rc = 1
            else:
                out.append('pass_count=SANITY_PASS %d passes inside [%d, %d]' % (passes, lo, hi))
            k = float(compl) / passes
            out.append('offline k=%.4f (completion_tokens / decode_passes) V=%d k_over_V=%.4f' % (k, v, k / v))
    if rc == 0:
        out.append('decode_rows_gate=PASS')
    print('\n'.join(out))
    return rc

sys.exit(main())
