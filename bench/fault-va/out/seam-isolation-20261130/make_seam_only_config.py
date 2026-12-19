#!/usr/bin/env python3
"""make_seam_only_config.py - the isolation leg's engine config.

Derived from prod-config-champion-20261129.json (the champion tuple). Documented deltas ONLY:
  exe                      -> the seam-only pin (run/seam-only-20261130/rpcw-hip/strata)
  log                      -> a dedicated engine log for this leg
  --conversation-cache-dir -> the leg's own cache dir (diag_boot clears it before every boot)
  expert_helper_socket/2   -> the trial sockets the sep-trial-launcher starts the helper on
                              (the champion config names the prod sockets; the trial harness
                              spawns its helper on run/trial-spill40*.sock)
Everything else (args, env incl. COLD_FILL=3 READ_WINDOW=8 RAM_BUDGET_MIB=36864, gpu, lib_dirs,
layer_split, sampling, ...) is asserted equal to the champion's.

Usage: make_seam_only_config.py [--check|--write]
"""
import hashlib, json, pathlib, sys
ROOT = pathlib.Path('/mnt/srcds/Strata')
SRC = ROOT / 'prod-config-champion-20261129.json'
DST = ROOT / 'bench/fault-va/out/seam-isolation-20261130/configs/seam-only.json'
PIN = ROOT / 'run/seam-only-20261130'
CACHE = ROOT / 'bench/fault-va/out/seam-isolation-20261130/cache'
SOCK = ROOT / 'run/trial-spill40.sock'
SOCK2 = ROOT / 'run/trial-spill40-2.sock'

c = json.loads(SRC.read_text())
new = json.loads(json.dumps(c))
new['exe'] = str(PIN / 'rpcw-hip/strata')
new['log'] = str(ROOT / 'logs/engine-seam-only-20261130.log')
i = new['args'].index('--conversation-cache-dir')
new['args'][i + 1] = str(CACHE)
new['expert_helper_socket'] = str(SOCK)
new['expert_helper_socket2'] = str(SOCK2)

KEYS = ('port', 'host', 'env', 'sampling', 'reasoning_effort', 'reasoning_budget_tokens',
        'layer_split', 'lib_dirs', 'pack', 'gpu', 'cwd', 'fit_max_tokens', 'vision',
        'managed_budget_mib', 'backend', 'model_name', 'expert_helper_slots',
        'expert_helper_timeout', 'tokenizer', 'env_to_user')
for k in KEYS:
    assert new.get(k) == c.get(k), f'{k} drifted'
ca = c['args'][:]
ja = new['args'][:]
assert [a for a in ja if a != str(CACHE)] == [a for a in ca if a != c['args'][c['args'].index('--conversation-cache-dir') + 1]], 'args drifted'
delta = sorted(k for k in set(c) | set(new) if c.get(k) != new.get(k))
blob = (json.dumps(new, indent=2) + '\n').encode()
print(json.dumps({'target': str(DST), 'sha256': hashlib.sha256(blob).hexdigest(),
                  'delta_keys': delta, 'exe': new['exe'], 'log': new['log'],
                  'cache': str(CACHE), 'sockets': [str(SOCK), str(SOCK2)]}, indent=1))
if '--write' in sys.argv:
    DST.write_bytes(blob); print('written', DST)
