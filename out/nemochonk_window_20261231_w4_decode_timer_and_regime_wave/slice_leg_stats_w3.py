#!/usr/bin/env python3
import os, re, sys

EV = os.path.dirname(os.path.abspath(__file__))
LOGL = os.environ.get('NC_LOGL', '/mnt/srcds/land-nemochonk/merge/run/nemochonk-probe-8010.log')
TAIL_REASON = 'the prompt has 2 tokens,'

def result_kv(tag):
    d = {}
    p = os.path.join(EV, tag + '_result.txt')
    try:
        blob = open(p, errors='replace').read()
    except Exception:
        return d
    for m in re.finditer(r'([A-Za-z_][A-Za-z0-9_.]*)=(-?[0-9]+)', blob):
        d[m.group(1)] = m.group(2)
    for m in re.finditer(r'(http|ttfb_s|wall_s)=(\S+)', blob):
        d[m.group(1)] = m.group(2)
    return d

def summary_ptok(tag):
    import json
    try:
        return int(json.load(open(os.path.join(EV, tag + '_summary.json'))).get('prompt_tokens') or 0)
    except Exception:
        return 0

def parse_stream(line):
    return dict(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=(-?[0-9.]+)', line))

def kind_text(line):
    m = re.search(r'\bkind=([A-Za-z0-9_]+)', line)
    return m.group(1) if m else 'None'

def classify(rows, ptok):
    out = []
    first = True
    for d in rows:
        tokens = int(d.get('chunk_tokens', 0))
        req = int(d.get('req_tokens', 0))
        if first and tokens > 6 and req == ptok - 2:
            out.append(('PREFILL', d))
        elif tokens == 2 and req == ptok:
            out.append(('TAIL', d))
        else:
            out.append(('DECODE', d))
        first = False
    return out

def main():
    tag = sys.argv[1]
    res = result_kv(tag)
    start = int(res.get('log_off0', 0) or 0)
    end = int(res.get('log_off1', 0) or 0)
    ptok = summary_ptok(tag)
    out_stats = os.path.join(EV, tag + '_stream_stats.txt')
    out_slice = os.path.join(EV, tag + '_engine_slice.log')
    lines = []
    try:
        blob = open(LOGL, 'rb').read()
        if end <= 0 or end > len(blob):
            end = len(blob)
        if start > end:
            start = 0
        lines = blob[start:end].decode('utf-8', 'replace').splitlines()
    except Exception as e:
        print('log slice failed: %s' % e)
    open(out_slice, 'w').write('\n'.join(lines) + ('\n' if lines else ''))

    stream = [l for l in lines if l.startswith('[nc-stream]')]
    decode = [l for l in lines if l.startswith('[nc-decode]')]
    dsa = [l for l in lines if l.startswith('[nc-dsa]')]
    wy = [l for l in lines if l.startswith('[nc-wy]')]
    probe = [l for l in lines if l.startswith('[nc-probe]')]
    stage = [l for l in lines if l.startswith('[nc-prof]') or l.startswith('[nc-stage]') or l.startswith('[nc-span]')]
    trunk = [l for l in lines if l.startswith('[nc-trunk]')]
    moe = [l for l in lines if l.startswith('[nc-moe]')]
    sc = [l for l in lines if 'super-chunk:' in l]
    http = [l for l in lines if l.startswith('[nc-http]')]
    scratch = [l for l in lines if 'scratch undersized' in l]
    rows = classify([parse_stream(l) for l in stream], ptok)

    with open(out_stats, 'w') as f:
        f.write('leg=%s log_off0=%d log_off1=%d stream_lines=%d decode_lines=%d dsa_lines=%d wy_lines=%d probe_lines=%d stage_lines=%d trunk_lines=%d moe_lines=%d superchunk_lines=%d\n' %
                (tag, start, end, len(stream), len(decode), len(dsa), len(wy), len(probe), len(stage), len(trunk), len(moe), len(sc)))
        f.write('log_off0_source=result_kv_regex (the naive partition split loses this key: it shares the client_start line)\n')
        f.write('row_classification=POSITION ptok=%d prefill_rule=first row, chunk_tokens > 6, req_tokens == ptok-2; tail_rule=chunk_tokens == 2, req_tokens == ptok; every other row is DECODE\n' % ptok)
        for (kind, d), l in zip(rows, stream):
            f.write('kind=%s chunk_tokens=%s req_tokens=%s chunk_wall_ms=%s batches=%s streamed_experts=%s '
                    'cold_experts=%s read_bytes=%s rchar_delta=%s active_read_ms=%s wall_ms=%s '
                    'volume_MiB_per_token=%s wall_equiv_MiBps=%s active_MiBps=%s read_share_pct=%s '
                    'router_sync_ms=%s cold_read_ms=%s h2d_copy_ms=%s gpu_sync_ms=%s cpu_join_ms=%s '
                    'promo_ms=%s promo_read_ms=%s\n' %
                    (kind, d.get('chunk_tokens'), d.get('req_tokens'), d.get('chunk_wall_ms'), d.get('batches'),
                     d.get('streamed_experts'), d.get('cold_experts'), d.get('read_bytes'), d.get('rchar_delta'),
                     d.get('active_read_ms'), d.get('wall_ms'), d.get('volume_MiB_per_token'),
                     d.get('wall_equiv_MiBps'), d.get('active_MiBps'), d.get('read_share_pct'),
                     d.get('router_sync_ms'), d.get('cold_read_ms'), d.get('h2d_copy_ms'), d.get('gpu_sync_ms'),
                     d.get('cpu_join_ms'), d.get('promo_ms'), d.get('promo_read_ms')))
            f.write('verbatim=%s\n' % l)
        for kind, d in rows:
            if kind != 'DECODE':
                f.write('kind_flagged=%s chunk_tokens=%s req_tokens=%s not_a_decode_step\n' %
                        (kind, d.get('chunk_tokens'), d.get('req_tokens')))
        paired = stream[1:]
        for i, l in enumerate(decode):
            d = parse_stream(l)
            pair = parse_stream(paired[i]) if i < len(paired) else {}
            kind = 'TAIL' if pair.get('chunk_tokens') == '2' and pair.get('req_tokens') == str(ptok) else 'DECODE'
            f.write('decode_pair=index_%d paired_chunk_tokens=%s paired_req_tokens=%s kind=%s call_tokens=%s g=%s union_per_pass=%s misses_per_pass_token=%s cold_wait_ms=%s\n' %
                    (i, pair.get('chunk_tokens', ''), pair.get('req_tokens', ''), kind,
                     d.get('call_tokens'), d.get('g'), d.get('union_per_pass'),
                     d.get('misses_per_pass_token'), d.get('cold_wait_ms')))
            f.write('decode_verbatim=%s\n' % l)
        for l in dsa:
            d = parse_stream(l)
            f.write('dsa kind=%s card=%s layer=%s rows=%s mi=%s mk=%s sparse=%s idx_ms=%s mqa_ms=%s\n' %
                    (kind_text(l), d.get('card'), d.get('layer'), d.get('rows'), d.get('mi'), d.get('mk'),
                     d.get('sparse'), d.get('idx_ms'), d.get('mqa_ms')))
            f.write('dsa_verbatim=%s\n' % l)
        for l in wy:
            d = parse_stream(l)
            f.write('wy kind=%s card=%s layer=%s rows=%s wy_ms=%s\n' %
                    (kind_text(l), d.get('card'), d.get('layer'), d.get('rows'), d.get('wy_ms')))
            f.write('wy_verbatim=%s\n' % l)
        for l in probe:
            f.write('probe_verbatim=%s\n' % l)
        for l in stage:
            f.write('stage_verbatim=%s\n' % l)
        for l in trunk:
            f.write('trunk=%s\n' % l)
        for l in moe:
            f.write('moe=%s\n' % l)
        for l in http:
            f.write('http=%s\n' % l)
        for l in scratch:
            f.write('scratch_undersized=%s\n' % l)
        for l in sc:
            if 'falling back' in l:
                kind = 'EXPECTED_TAIL' if TAIL_REASON in l else 'REAL_FALLTHROUGH'
            elif l.startswith('[nc] super-chunk: S='):
                kind = 'LOAD'
            else:
                kind = 'OTHER'
            f.write('superchunk_kind=%s verbatim=%s\n' % (kind, l))
        if not lines:
            f.write('note=EMPTY_SLICE: no engine log rows between log_off0 and log_off1\n')

    pre = [d for k, d in rows if k == 'PREFILL']
    tail = [d for k, d in rows if k == 'TAIL']
    dec_rows = [d for k, d in rows if k == 'DECODE']
    print('leg=%s log_off0=%d log_off1=%d stream=%d decode=%d dsa=%d wy=%d probe=%d stage=%d trunk=%d moe=%d superchunk=%d scratch_undersized=%d' %
          (tag, start, end, len(stream), len(decode), len(dsa), len(wy), len(probe), len(stage), len(trunk), len(moe), len(sc), len(scratch)))
    print('position_rule ptok=%d prefill_rows=%d tail_rows=%d decode_rows=%d' % (ptok, len(pre), len(tail), len(dec_rows)))
    if len(pre) != 1:
        print('warn=expected exactly 1 PREFILL row (first row, chunk_tokens > 6, req_tokens == ptok-2), found %d' % len(pre))
    if len(tail) != 1:
        print('warn=expected exactly 1 TAIL row (chunk_tokens == 2, req_tokens == ptok), found %d' % len(tail))
    if decode and len(stream) != len(decode) + 1:
        print('warn=pairing: %d [nc-stream] rows != %d [nc-decode] lines + 1' % (len(stream), len(decode)))
    real = [l for l in sc if 'falling back' in l and TAIL_REASON not in l]
    for l in real:
        print('REAL_FALLTHROUGH %s' % l)
    print('expected_tail_lines=%d real_fallthrough_lines=%d' %
          (len([l for l in sc if TAIL_REASON in l]), len(real)))

main()
