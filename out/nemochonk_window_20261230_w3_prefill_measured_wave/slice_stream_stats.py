#!/usr/bin/env python3
import os, re, sys

EV = os.path.dirname(os.path.abspath(__file__))
LOGL = os.environ.get('NC_LOGL', '/mnt/srcds/land-nemochonk/merge/run/nemochonk-probe-8010.log')
TAIL_REASON = 'the prompt has 2 tokens,'

def result_kv(tag):
    d = {}
    p = os.path.join(EV, tag + '_result.txt')
    try:
        for line in open(p, errors='replace'):
            if '=' in line:
                k, _, v = line.strip().partition('=')
                d[k] = v
    except Exception:
        pass
    return d

def parse_stream(line):
    d = {}
    for k, v in re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=(-?[0-9.]+)', line):
        d[k] = v
    return d

def kind_text(line):
    m = re.search(r'\bkind=([A-Za-z0-9_]+)', line)
    return m.group(1) if m else 'None'

def main():
    tag = sys.argv[1]
    res = result_kv(tag)
    start = int(res.get('log_off0', 0) or 0)
    end = int(res.get('log_off1', 0) or 0)
    out_stats = os.path.join(EV, tag + '_stream_stats.txt')
    out_slice = os.path.join(EV, tag + '_engine_slice.log')
    lines = []
    try:
        with open(LOGL, 'rb') as f:
            blob = f.read()
        if end <= 0 or end > len(blob):
            end = len(blob)
        seg = blob[start:end].decode('utf-8', 'replace')
        lines = seg.splitlines()
    except Exception as e:
        print('log slice failed: %s' % e)
    with open(out_slice, 'w') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))
    stream = [l for l in lines if l.startswith('[nc-stream]')]
    dsa = [l for l in lines if l.startswith('[nc-dsa]')]
    wy = [l for l in lines if l.startswith('[nc-wy]')]
    probe = [l for l in lines if l.startswith('[nc-probe]')]
    stage = [l for l in lines if l.startswith('[nc-prof]') or l.startswith('[nc-stage]') or l.startswith('[nc-span]')]
    sc = [l for l in lines if 'super-chunk:' in l]
    with open(out_stats, 'w') as f:
        f.write('leg=%s log_off0=%s log_off1=%s stream_lines=%d dsa_lines=%d wy_lines=%d probe_lines=%d stage_lines=%d superchunk_lines=%d\n' %
                (tag, start, end, len(stream), len(dsa), len(wy), len(probe), len(stage), len(sc)))
        for l in stream:
            d = parse_stream(l)
            kind = 'TAIL' if d.get('chunk_tokens') == '2' else 'PREFILL'
            f.write('kind=%s chunk_tokens=%s req_tokens=%s chunk_wall_ms=%s batches=%s streamed_experts=%s cold_experts=%s '
                    'read_bytes=%s rchar_delta=%s active_read_ms=%s wall_ms=%s volume_MiB_per_token=%s '
                    'wall_equiv_MiBps=%s active_MiBps=%s read_share_pct=%s router_sync_ms=%s cold_read_ms=%s '
                    'h2d_copy_ms=%s gpu_sync_ms=%s cpu_join_ms=%s promo_ms=%s promo_read_ms=%s\n' %
                    (kind, d.get('chunk_tokens'), d.get('req_tokens'), d.get('chunk_wall_ms'), d.get('batches'),
                     d.get('streamed_experts'), d.get('cold_experts'), d.get('read_bytes'), d.get('rchar_delta'),
                     d.get('active_read_ms'), d.get('wall_ms'), d.get('volume_MiB_per_token'),
                     d.get('wall_equiv_MiBps'), d.get('active_MiBps'), d.get('read_share_pct'),
                     d.get('router_sync_ms'), d.get('cold_read_ms'), d.get('h2d_copy_ms'), d.get('gpu_sync_ms'),
                     d.get('cpu_join_ms'), d.get('promo_ms'), d.get('promo_read_ms')))
            f.write('verbatim=%s\n' % l)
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
        for l in sc:
            if 'falling back' in l:
                kind = 'EXPECTED_TAIL' if TAIL_REASON in l else 'REAL_FALLTHROUGH'
            elif l.startswith('[nc] super-chunk: S='):
                kind = 'LOAD'
            else:
                kind = 'OTHER'
            f.write('superchunk_kind=%s verbatim=%s\n' % (kind, l))
        print('leg=%s stream_lines=%d dsa_lines=%d wy_lines=%d probe_lines=%d stage_lines=%d superchunk_lines=%d' %
              (tag, len(stream), len(dsa), len(wy), len(probe), len(stage), len(sc)))
        tails = [l for l in sc if TAIL_REASON in l]
        real = [l for l in sc if 'falling back' in l and TAIL_REASON not in l]
        print('expected_tail_lines=%d real_fallthrough_lines=%d' % (len(tails), len(real)))
        for l in real:
            print('REAL_FALLTHROUGH %s' % l)
        loads = [l for l in sc if l.startswith('[nc] super-chunk: S=')]
        for l in loads:
            print('LOAD %s' % l)

main()
