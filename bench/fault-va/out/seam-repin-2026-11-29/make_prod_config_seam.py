#!/usr/bin/env python3
"""make_prod_config_seam.py - the seam promotion's prod config (2026-11-29 re-pin), from the champion config.

Promotion (operator decision 2026-11-29): the answer_room seam binary 4eac3718, pinned at
run/champion-pin-20261129-seam. The tuple is unchanged: STRATA_COLD_FILL=3, STRATA_POOL_READ_WINDOW=8,
STRATA_RAM_BUDGET_MIB=36864 and every other env term byte-identical to the serving champion config.

Only ONE key may change against prod-config-champion-20261129.json:
  exe -> the new pin dir's engine
Every other key, the whole env included, is asserted identical; the champion config is never written.

Usage: make_prod_config_seam.py [--write]
"""
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path('/mnt/srcds/Strata')
OLD = ROOT / 'prod-config-champion-20261129.json'
NEW = ROOT / 'prod-config-champion-20261129-seam.json'
PIN = ROOT / 'run/champion-pin-20261129-seam'
EXPECT_EXE = str(PIN / 'rpcw-hip/strata')


def main():
    old = json.loads(OLD.read_text())
    new = json.loads(json.dumps(old))
    new['exe'] = EXPECT_EXE
    # assertions: exe is the ONLY delta; provenance lives in bench/fault-va/out/seam-repin-2026-11-29/
    allowed_top = {'exe'}
    for k in set(old) | set(new):
        if k not in allowed_top and old.get(k) != new.get(k):
            raise SystemExit(f'refusing: top-level key {k} drifted')
    if old.get('env') != new.get('env'):
        raise SystemExit('refusing: env drifted')
    for k in ('STRATA_COLD_FILL', 'STRATA_POOL_READ_WINDOW', 'STRATA_RAM_BUDGET_MIB'):
        print(f'  env {k}={new["env"].get(k)}')
    if new.get('port') != 8009:
        raise SystemExit(f'refusing: port {new.get("port")!r} is not 8009')
    blob = (json.dumps(new, indent=2) + '\n').encode()
    print(json.dumps({'target': str(NEW), 'sha256': hashlib.sha256(blob).hexdigest(),
                      'exe': new['exe'], 'log': new['log'], 'env_keys': len(new['env'])}, indent=1))
    if '--write' in sys.argv:
        NEW.write_bytes(blob)
        print('written', NEW)
    else:
        print('dry run (pass --write)')


if __name__ == '__main__':
    main()
