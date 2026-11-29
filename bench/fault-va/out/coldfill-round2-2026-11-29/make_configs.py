#!/usr/bin/env python3
"""make_configs.py - the round-2 cold-fill configs (R0..R3) from the readknob control.

Base: bench/fault-va/out/readknob-2026-11-29/configs/K0.json (the champion tuple's env). Only exe,
log, conversation-cache-dir and the leg's own knobs change; every other key is asserted identical.

Legs (review 2026-11-29 section 6):
  R0  no knobs                       - same-day control, fill off, window 1
  R1  STRATA_COLD_FILL=2             - fill + evictable pins (the fix), cap 16.8 GiB
  R2  STRATA_COLD_FILL=3             - fill + hard pins (the old F2 arm), same cap
  R3  STRATA_COLD_FILL=2 + WINDOW=8  - winner + the de-serialization (conditional on R1/R2)

The cap is printed by the engine at boot as
  cap X of Y GiB usable (lent A + ring B + blob C GiB reserved, slack ..., requested ..., floor ...)
STRATA_COLD_FILL_MAX_MIB=17203 (16.8 GiB) is set on R1/R2/R3 as a belt: the engine's own sizing rule is
the cap, this is the number the review measured it against, and a leg whose printed cap exceeds it is
refused by the admissibility check, not measured.
"""
import hashlib
import json
import pathlib

ROOT = pathlib.Path('/mnt/srcds/Strata')
HERE = pathlib.Path(__file__).resolve().parent
BASE = ROOT / 'bench/fault-va/out/readknob-2026-11-29/configs/K0.json'
# The parent pins the new engine here before the window (sha recorded in logs/pin.txt).
EXE = str(ROOT / 'run/round2-20261129/rpcw-hip/strata')
# O0 is the same-day old-vs-new AB: the champion binary that produced the readknob band.
EXE_OLD = str(ROOT / 'run/champion-pin-20261128/rpcw-hip/strata')
LEG_EXE = {'O0': EXE_OLD}
CACHE = str(HERE / 'cache')

CAP_MIB = '17203'   # 16.8 GiB, the review's sizing rule on this tuple

LEGS = {
    'O0': {},   # OLD champion binary (87d26778), no knobs - the isolated old-vs-new rep
    'R0': {},
    'R1': {'STRATA_COLD_FILL': '2', 'STRATA_COLD_FILL_MAX_MIB': CAP_MIB},
    'R2': {'STRATA_COLD_FILL': '3', 'STRATA_COLD_FILL_MAX_MIB': CAP_MIB},
    # R3 = the WINNER + window 8. Set after R1/R2 ran: R2 (hard pins at the engine's cap) survived
    # and cut disk bytes 36 %, R1 (evictable) survived at -2.2 %. Recorded here, not edited at run time.
    'R3': {'STRATA_COLD_FILL': '3', 'STRATA_COLD_FILL_MAX_MIB': CAP_MIB,
           'STRATA_POOL_READ_WINDOW': '8'},
}


def main():
    base = json.loads(BASE.read_text())
    if base.get('port') != 8009:
        raise ValueError(f"base config port {base.get('port')!r} is not 8009 (operator rule: :8009 only)")
    manifest = {}
    for key, knobs in LEGS.items():
        cfg = json.loads(json.dumps(base))
        cfg['exe'] = LEG_EXE.get(key, EXE)
        cfg['log'] = str(HERE / f'logs/{key}.engine.log')
        args = cfg['args']
        args[args.index('--conversation-cache-dir') + 1] = CACHE
        for k, v in knobs.items():
            cfg['env'][k] = v
        extra = set(cfg['env']) - set(base['env'])
        if extra != set(knobs):
            raise ValueError(f'{key}: unexpected env additions {sorted(extra)}')
        for k in base['env']:
            if k not in knobs and cfg['env'][k] != base['env'][k]:
                raise ValueError(f'{key}: {k} drifted')
        if cfg['port'] != 8009:
            raise ValueError(f'{key}: port drifted')
        out = HERE / 'configs' / f'{key}.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        blob = (json.dumps(cfg, indent=2) + '\n').encode()
        out.write_bytes(blob)
        manifest[key] = {
            'config': str(out.relative_to(ROOT)),
            'sha256': hashlib.sha256(blob).hexdigest(),
            'knobs': knobs,
            'exe': cfg['exe'],
        }
    (HERE / 'configs/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()
