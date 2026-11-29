#!/usr/bin/env python3
"""make_prod_config.py - the promoted prod config for 2026-11-29 (R3 tuple), from the champion config.

Promotion (operator decision 2026-11-29): binary 6bb8a506 (R3 arm), STRATA_COLD_FILL=3 (hard pin at the
engine's own cap, ~14.88 GiB, the reserve formula) + STRATA_POOL_READ_WINDOW=8.

Only three keys may change against prod-config-champion-20261128.json:
  exe  -> the new pin dir's engine
  log  -> a new dated engine log (the old log is preserved untouched)
  env  += STRATA_COLD_FILL=3, STRATA_POOL_READ_WINDOW=8
Everything else is asserted identical, and the old config file is never written.

Usage: make_prod_config.py [--write]
"""
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path('/mnt/srcds/Strata')
OLD = ROOT / 'prod-config-champion-20261128.json'
NEW = ROOT / 'prod-config-champion-20261129.json'
PIN = ROOT / 'run/champion-pin-20261129'
KNOBS = {'STRATA_COLD_FILL': '3', 'STRATA_POOL_READ_WINDOW': '8',
         # measurement-only parity with the arm that was verified: these two emit log lines (chunk and
         # decode timing) and change no behaviour, but the round-3 legs ran WITH them, so the promoted
         # tuple should carry the same env, and the sanity row needs the instruments.
         'STRATA_PREFILL_TIMING': '1', 'STRATA_DECODE_TIMING': '1'}
EXPECT_EXE = str(PIN / 'rpcw-hip/strata')
EXPECT_LOG = str(ROOT / 'logs/engine-prod-champion-20261129.log')


def main():
    old = json.loads(OLD.read_text())
    new = json.loads(json.dumps(old))
    new['exe'] = EXPECT_EXE
    new['log'] = EXPECT_LOG
    if not isinstance(new.get('env'), dict):
        raise SystemExit('champion config has no env object')
    for k, v in KNOBS.items():
        new['env'][k] = v
    # assertions: no other drift, and the knobs are the only env additions
    allowed_top = {'exe', 'log', 'env'}   # env is compared term by term below
    for k in set(old) | set(new):
        if k not in allowed_top and old.get(k) != new.get(k):
            raise SystemExit(f'refusing: top-level key {k} drifted')
    added = set(new['env']) - set(old['env'])
    if added != set(KNOBS):
        raise SystemExit(f'refusing: env additions {sorted(added)} != {sorted(KNOBS)}')
    for k in old['env']:
        if k not in KNOBS and old['env'][k] != new['env'][k]:
            raise SystemExit(f'refusing: env {k} drifted')
    if new.get('port') != 8009:
        raise SystemExit(f'refusing: port {new.get("port")!r} is not 8009')
    blob = (json.dumps(new, indent=2) + '\n').encode()
    print(json.dumps({'target': str(NEW), 'sha256': hashlib.sha256(blob).hexdigest(),
                      'exe': new['exe'], 'log': new['log'],
                      'knobs': KNOBS, 'env_keys': len(new['env'])}, indent=1))
    if '--write' in sys.argv:
        NEW.write_bytes(blob)
        print('written', NEW)
    else:
        print('dry run (pass --write)')


if __name__ == '__main__':
    main()
