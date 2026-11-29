#!/usr/bin/env python3
"""disk_and_cache.py - the judge terms the promotion record owes: disk per strand for the promoted
sanity row and the four reference legs, plus the boot-cache deltas.

Reuses the round-2 extractor (chunks_of) and the round-3 leg reader, so nothing is typed here.
"""
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path('/mnt/srcds/Strata')
R2 = ROOT / 'bench/fault-va/out/coldfill-round2-2026-11-29'
R3 = ROOT / 'bench/fault-va/out/coldfill-round3-2026-11-29'
PR = ROOT / 'bench/fault-va/out/promotion-20261129'

spec = importlib.util.spec_from_file_location('ex', R2 / 'extract.py')
ex = importlib.util.module_from_spec(spec)
sys.argv = ['extract.py']
try:
    spec.loader.exec_module(ex)
except SystemExit:
    pass

PROMPT = __import__('re').compile(r'serve: prompt (\d+) tokens = (\d+) reused [+] (\d+) read in ([\d.]+) ms '
                                 r'[(]([\d.]+) tok/s[)], (\d+) generated in ([\d.]+) ms [(]([\d.]+) tok/s[)]')


def disk_of(rec_path, log_path):
    rec = json.loads(pathlib.Path(rec_path).read_text())
    data = pathlib.Path(log_path).read_bytes().replace(b'\x00', b'').decode('utf-8', 'replace')
    cold = rec['requests'][0]
    seg = data[cold['elog_start']:cold['elog_end']]
    _chunks, splits = ex.chunks_of(seg)
    disk = {g: sum(r[3] for r in rows) / 2**30 for g, rows in splits.items()}
    m = PROMPT.findall(seg)
    return {'wall': cold['wall_s'], 'read_ms': float(m[0][3]) if m else None,
            'read_tps': float(m[0][4]) if m else None,
            'disk0': round(disk.get(0, 0), 2), 'disk1': round(disk.get(1, 0), 2),
            'cache_first': rec['mem']['cached_start_mib']}


legs = {}
for key, w in (('R2c', R3), ('R3c', R3), ('R2', R2), ('R3', R2)):
    legs[key] = disk_of(w / 'records' / key / f'{key}-dec144k.json', w / 'logs' / f'{key}.engine.log')
legs['D'] = disk_of(R3 / 'records/D/D-dec144k.json', R3 / 'logs/D.engine.log')
legs['sanity1'] = disk_of(PR / 'records/sanity1/sanity1-dec144k.json',
                          ROOT / 'logs/engine-prod-champion-20261129.log')


def pct(a, b):
    return f'{(a - b) / b * 100:+.2f} %'


s = legs['sanity1']
print(json.dumps(legs, indent=1))
print()
print('sanity1 vs R3c: disk0', pct(s['disk0'], legs['R3c']['disk0']),
      'disk1', pct(s['disk1'], legs['R3c']['disk1']))
print('sanity1 vs R2c: disk0', pct(s['disk0'], legs['R2c']['disk0']),
      'disk1', pct(s['disk1'], legs['R2c']['disk1']))
print('R3c vs R2c (the window-8 signature): disk0', pct(legs['R3c']['disk0'], legs['R2c']['disk0']),
      'disk1', pct(legs['R3c']['disk1'], legs['R2c']['disk1']))
print('boot cache: sanity1', s['cache_first'], 'MiB; delta vs R3c',
      s['cache_first'] - legs['R3c']['cache_first'], 'vs D', s['cache_first'] - legs['D']['cache_first'])
print('warm walls:', {k: None for k in ()})
for k in ('R2c', 'R3c', 'R2', 'R3'):
    w = R3 if k.startswith('R2c') or k == 'R3c' else R2
    rec = json.loads((w / 'records' / k / f'{k}-dec144k.json').read_text())
    print(' warm', k, rec['requests'][1]['wall_s'])
rec = json.loads((PR / 'records/sanity1/sanity1-dec144k.json').read_text())
print(' warm sanity1', rec['requests'][1]['wall_s'])
