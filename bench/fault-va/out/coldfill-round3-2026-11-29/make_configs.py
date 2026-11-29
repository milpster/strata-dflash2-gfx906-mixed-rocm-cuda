#!/usr/bin/env python3
"""make_configs.py - round-3 cold-fill configs (D, R2b, R3b, R2c, R3c) from the readknob control.

Same base as round 2 (bench/fault-va/out/readknob-2026-11-29/configs/K0.json), same pinned engine
(6bb8a506), same helper. Only exe, log, conversation-cache-dir and the leg's own knobs change; every
other key is asserted identical, the same way round 2 asserted it.

Legs (round-3 order, item B):
  D   COLD_FILL=3, MAX_MIB=18432  - the dump leg: the oracle's sizing, tested.
  R2b COLD_FILL=2                 - as tabled (the evictable arm; see plan.md on the knob conflict)
  R3b COLD_FILL=2, WINDOW=8       - as tabled
  R2c COLD_FILL=3                 - the same n=2 rep with R2's own knob (hard pins), which is the
                                    arm R2 actually ran and the arm that won
  R3c COLD_FILL=3, WINDOW=8       - the same, for R3

MAX_MIB is left UNSET on R2b/R3b/R2c/R3c ("the engine's own cap", as the round-3 table says): the
round-2 belt 17203 MiB (16.8 GiB) never bound, because the engine's own formula printed 14.88 GiB.
"""
import hashlib
import json
import pathlib

ROOT = pathlib.Path('/mnt/srcds/Strata')
HERE = pathlib.Path(__file__).resolve().parent
BASE = ROOT / 'bench/fault-va/out/readknob-2026-11-29/configs/K0.json'
EXE = str(ROOT / 'run/round2-20261129/rpcw-hip/strata')     # sha 6bb8a506, pinned in logs/pin.txt
CACHE = str(HERE / 'cache')

LEGS = {
    'D':   {'STRATA_COLD_FILL': '3', 'STRATA_COLD_FILL_MAX_MIB': '18432'},
    'R2b': {'STRATA_COLD_FILL': '2'},
    'R3b': {'STRATA_COLD_FILL': '2', 'STRATA_POOL_READ_WINDOW': '8'},
    'R2c': {'STRATA_COLD_FILL': '3'},
    'R3c': {'STRATA_COLD_FILL': '3', 'STRATA_POOL_READ_WINDOW': '8'},
}

# The request body, pinned by digest and reused by every leg (run_leg3.sh passes both). It is the
# round-2 parity body minus the two fields that turned the thinking ON: the top-level
# "enable_thinking" is NOT read by the OpenAI frontend (serve/frontend.py reads chat_template_kwargs),
# and "reasoning_effort": "low" is a level that *enables* thinking. The vLLM/llama.cpp switch is the
# one that works and is what the host turns into kwargs = {"enable_thinking": False}.
TEMPLATE = {
    "temperature": 0,
    "enable_thinking": False,
    "reasoning_effort": "none",
    "chat_template_kwargs": {"enable_thinking": False},
    "stream": False,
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
        manifest[key] = {'config': str(out.relative_to(ROOT)),
                         'sha256': hashlib.sha256(blob).hexdigest(),
                         'knobs': knobs, 'exe': cfg['exe']}
    (HERE / 'configs').mkdir(exist_ok=True)
    tpath = HERE / 'configs/request-template.json'
    tblob = (json.dumps(TEMPLATE, indent=1) + '\n').encode()
    tpath.write_bytes(tblob)
    manifest['request_template'] = {'path': str(tpath.relative_to(ROOT)),
                                    'sha256': hashlib.sha256(tblob).hexdigest()}
    (HERE / 'configs/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()
