#!/usr/bin/env python3
"""make_configs.py - derive the cold-fill window's five boot configs from the readknob control.

Base: bench/fault-va/out/readknob-2026-11-29/configs/K0.json (the champion tuple's env, which the
night's four legs ran on). Only exe, log, conversation-cache-dir and the two knobs change; every
other key is asserted identical, so a difference in a leg is the knob and nothing else.

Knobs (per the operator's matrix):
  C0  STRATA_COLD_FILL unset, STRATA_POOL_READ_WINDOW unset (default 1)
  F1  STRATA_COLD_FILL=1 (fill, unpinned), window 1
  F2  STRATA_COLD_FILL=2 (fill + pin), window 1
  W1  fill unset, STRATA_POOL_READ_WINDOW=8   (guard leg: same bytes read as C0)
  W2  STRATA_COLD_FILL=2, STRATA_POOL_READ_WINDOW=8
"""
import hashlib
import json
import pathlib

ROOT = pathlib.Path('/mnt/srcds/Strata')
HERE = pathlib.Path(__file__).resolve().parent
BASE = ROOT / 'bench/fault-va/out/readknob-2026-11-29/configs/K0.json'
EXE = str(ROOT / 'run/coldfill-20261129/rpcw-hip/strata')
CACHE = str(HERE / 'cache')

LEGS = {
    # key: {knobs}
    'C0': {},
    'F1': {'STRATA_COLD_FILL': '1'},
    'F2': {'STRATA_COLD_FILL': '2'},
    'W1': {'STRATA_POOL_READ_WINDOW': '8'},
    'W2': {'STRATA_COLD_FILL': '2', 'STRATA_POOL_READ_WINDOW': '8'},
}


def main():
    base = json.loads(BASE.read_text())
    if base.get('port') != 8009:
        raise ValueError(f"base config port {base.get('port')!r} is not 8009 (operator rule: :8009 only)")
    manifest = {}
    for key, knobs in LEGS.items():
        cfg = json.loads(json.dumps(base))
        cfg['exe'] = EXE
        cfg['log'] = str(HERE / f'logs/{key}.engine.log')
        args = cfg['args']
        i = args.index('--conversation-cache-dir')
        args[i + 1] = CACHE
        for k, v in knobs.items():
            cfg['env'][k] = v
        # guards: the two knobs are the ONLY env difference from the base
        extra = set(cfg['env']) - set(base['env'])
        if extra != set(knobs):
            raise ValueError(f'{key}: unexpected env additions {sorted(extra)}')
        for k in base['env']:
            if k not in knobs and cfg['env'][k] != base['env'][k]:
                raise ValueError(f'{key}: {k} drifted')
        if cfg['port'] != 8009:
            raise ValueError(f'{key}: port drifted')
        out = HERE / 'configs' / f'{key}.json'
        blob = (json.dumps(cfg, indent=2) + '\n').encode()
        out.write_bytes(blob)
        manifest[key] = {
            'config': str(out.relative_to(ROOT)),
            'sha256': hashlib.sha256(blob).hexdigest(),
            'knobs': knobs,
            'exe': EXE,
        }
    (HERE / 'configs/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()
