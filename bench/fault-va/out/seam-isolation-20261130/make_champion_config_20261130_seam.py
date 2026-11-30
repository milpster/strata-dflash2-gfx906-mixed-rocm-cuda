#!/usr/bin/env python3
"""make_champion_config_20261130_seam.py - the promotion config: the 2026-11-29 champion config with
the exe repointed at the 2026-11-30-seam pin. Nothing else may move.

Usage: make_champion_config_20261130_seam.py [--write]
"""
import hashlib, json, pathlib, sys
ROOT = pathlib.Path('/mnt/srcds/Strata')
SRC = ROOT / 'prod-config-champion-20261129.json'
DST = ROOT / 'prod-config-champion-20261130-seam.json'
NEW_EXE = str(ROOT / 'run/champion-pin-20261130-seam/rpcw-hip/strata')

c = json.loads(SRC.read_text())
new = json.loads(json.dumps(c))
new['exe'] = NEW_EXE
blob = (json.dumps(new, indent=2) + '\n').encode()

delta = sorted(k for k in set(c) | set(new) if c.get(k) != new.get(k))
assert delta == ['exe'], f'delta drifted: {delta}'
for k in ('env', 'port', 'host', 'pack', 'cwd', 'layer_split', 'lib_dirs', 'gpu', 'args'):
    assert new.get(k) == c.get(k), f'{k} drifted'
print(json.dumps({'target': str(DST), 'src_sha256': hashlib.sha256(SRC.read_bytes()).hexdigest(),
                  'new_sha256': hashlib.sha256(blob).hexdigest(), 'delta_keys': delta,
                  'old_exe': c['exe'], 'new_exe': new['exe'],
                  'env_triple': {k: new['env'].get(k) for k in
                                 ('STRATA_COLD_FILL', 'STRATA_POOL_READ_WINDOW', 'STRATA_RAM_BUDGET_MIB')}},
                 indent=1))
if '--write' in sys.argv:
    DST.write_bytes(blob); print('written', DST)
