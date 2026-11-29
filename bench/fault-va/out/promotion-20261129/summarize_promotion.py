#!/usr/bin/env python3
"""summarize_promotion.py - derive the promotion record's numbers from the driver records and the
engine log. No typed numbers: every value is read from a record or parsed from a log line.

Usage: summarize_promotion.py [--write]
"""
import hashlib
import json
import pathlib
import re
import sys

W = pathlib.Path('/mnt/srcds/Strata')
D = W / 'bench/fault-va/out/promotion-20261129'
ELOG = W / 'logs/engine-prod-champion-20261129.log'

# bracket classes instead of escaped parens: nothing here can unbalance
PROMPT = re.compile(r'serve: prompt (\d+) tokens = (\d+) reused [+] (\d+) read in ([\d.]+) ms '
                    r'[(]([\d.]+) tok/s[)], (\d+) generated in ([\d.]+) ms [(]([\d.]+) tok/s[)]')
PARK = re.compile(r'disk park streamed (\d+) tokens idle to (\S+?) in ([\d.]+) ms')
RESTORE = re.compile(r'conversation cache: restored (\d+) tokens from disk [(]checkpoint[)] in ([\d.]+) ms')


def rows(key):
    rec = json.loads((D / 'records' / key / (key + '-dec144k.json')).read_text())
    log = ELOG.read_bytes().replace(b'\x00', b'').decode('utf-8', 'replace')
    out = []
    for q in rec['requests']:
        seg = log[q['elog_start']:q['elog_end']]
        prompts = []
        for m in PROMPT.findall(seg):
            prompts.append({'prompt': int(m[0]), 'reused': int(m[1]), 'read': int(m[2]),
                            'read_ms': float(m[3]), 'read_tps': float(m[4]),
                            'gen': int(m[5]), 'gen_ms': float(m[6]), 'gen_tps': float(m[7])})
        parks = [{'tokens': int(t), 'ms': float(ms)} for t, _path, ms in PARK.findall(seg)]
        restores = [{'tokens': int(t), 'ms': float(ms)} for t, ms in RESTORE.findall(seg)]
        out.append({'index': q['index'], 'wall_s': q['wall_s'], 'prompt_lines': prompts,
                    'parks': parks, 'restores': restores,
                    'response_sha256': q['response_sha256']})
    mem = rec['mem']
    cold = out[0]
    p = cold['prompt_lines'][0] if cold['prompt_lines'] else {}
    park = sum(x['ms'] for x in cold['parks']) / 1000.0
    terms = p['read_ms'] / 1000.0 + p['gen_ms'] / 1000.0 + park
    return {
        'key': key,
        'cold': {'wall_s': cold['wall_s'], 'read_tokens': p.get('read'),
                 'reused': p.get('reused'), 'read_ms': p.get('read_ms'),
                 'read_tps': p.get('read_tps'), 'gen_tokens': p.get('gen'),
                 'gen_ms': p.get('gen_ms'), 'gen_tps': p.get('gen_tps'),
                 'park_s': round(park, 3), 'prompt_lines': len(cold['prompt_lines']),
                 'restore_s': round(sum(x['ms'] for x in cold['restores']) / 1000.0, 3),
                 'terms_s': round(terms, 3), 'residual_s': round(cold['wall_s'] - terms, 3)},
        'warm': {'wall_s': out[1]['wall_s'] if len(out) > 1 else None,
                 'prompt_lines': len(out[1]['prompt_lines']) if len(out) > 1 else None},
        'mem': {k: mem[k] for k in ('cached_start_mib', 'cached_end_mib', 'max_rss_mib',
                                    'min_avail_mib', 'max_swap_used_mib', 'max_vram_mib')},
        'engine_sha256': rec['engine_sha256'], 'engine_exe': rec['engine_exe'],
    }


def main():
    write = '--write' in sys.argv   # captured before the extractor mutates sys.argv
    log = ELOG.read_bytes().replace(b'\x00', b'').decode('utf-8', 'replace')
    fill = [l for l in log.splitlines() if 'STRATA_COLD_FILL=3' in l]
    pool = [l for l in log.splitlines() if 'RAM pool store' in l]
    m = re.search(r'read_window=(\d+)', pool[0]) if pool else None
    import importlib.util
    spec = importlib.util.spec_from_file_location('ex', W / 'bench/fault-va/out/coldfill-round2-2026-11-29/extract.py')
    ex = importlib.util.module_from_spec(spec)
    sys.argv = ['extract.py']
    try:
        spec.loader.exec_module(ex)
    except SystemExit:
        pass
    def disk_terms(key, log_path):
        rec = json.loads((D / 'records' / key / (key + '-dec144k.json')).read_text())
        data = pathlib.Path(log_path).read_bytes().replace(b'\x00', b'').decode('utf-8', 'replace')
        cold = rec['requests'][0]
        _c, splits = ex.chunks_of(data[cold['elog_start']:cold['elog_end']])
        return {g: round(sum(r[3] for r in rows) / 2**30, 2) for g, rows in splits.items()}
    doc_disk = {k: disk_terms(k, ELOG) for k in ('sanity1', 'wrapup1')}
    doc = {
        'disk_terms_gib': doc_disk,
        'generated': 'summarize_promotion.py',
        'engine_log_sha256': hashlib.sha256(ELOG.read_bytes()).hexdigest(),
        'cold_fill_line': fill[0] if fill else None,
        'cold_fill_line_count': len(fill),
        'pool_store_line': pool[0] if pool else None,
        'read_window': int(m.group(1)) if m else None,
        'sanity1_thinking_off': rows('sanity1'),
        'wrapup1_default_body': rows('wrapup1'),
        'costly_signatures': {s: log.count(s) for s in (
            'Memory access fault', 'no room to copy expert', 'could not produce a blob',
            'refilling a lent slot failed', 'pool at the refusal', 'exit code -6')},
    }
    blob = json.dumps(doc, indent=1) + '\n'
    if write:
        (D / 'summary.json').write_text(blob)
        print('written', D / 'summary.json')
    print(blob)


main()
