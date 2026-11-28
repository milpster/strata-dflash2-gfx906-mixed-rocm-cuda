#!/usr/bin/env python3
"""make_diag_configs.py - derive the diagnostic window's two configs, with assertions."""
import hashlib, json, pathlib

ROOT = pathlib.Path('/mnt/srcds/Strata')
HERE = pathlib.Path(__file__).resolve().parent
B5 = ROOT / 'bench/fault-va/out/residual-separating-2026-11-28/configs/b5-r1.json'
FOLD = ROOT / 'bench/fault-va/out/residual-separating-2026-11-28/configs/fold-r1.json'


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def write(cfg, name):
    # PORT RULE (long-standing operator rule; benchmarks and tests included): the engine serves
    # on :8009. Enforced BEFORE any output is created. Explicit if/raise, not an assert: `python -O`
    # strips asserts and a safety check must not disappear with it.
    port = cfg.get('port')
    if port != 8009:
        raise ValueError(
            f"{name}: the engine serves on port 8009 only (long-standing operator rule, "
            f"benchmarks included); got port={port!r}")
    out = HERE / 'configs' / name
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(cfg, indent=2) + '\n').encode()
    out.write_bytes(blob)
    return out, sha(blob)


def main():
    # 1) verify-r1: the b5 config (served tuple + DECODE_WALL=1) plus STRATA_VERIFY_PROFILE=1
    b5 = json.loads(B5.read_text())
    assert b5['env'].get('STRATA_DECODE_WALL') == '1', 'b5 config lost DECODE_WALL'
    assert 'STRATA_VERIFY_PROFILE' not in b5['env'], 'b5 config already carries VERIFY_PROFILE'
    v = json.loads(json.dumps(b5))
    v['env']['STRATA_VERIFY_PROFILE'] = '1'
    # the binary's --serve note: "STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1" - the profile's
    # per-request print is gated on the PAIR (proved by the first VERIFY-R1 leg: no timing line
    # with the single key). Deviation D1 of this window.
    v['env']['STRATA_DECODE_TIMING'] = '1'
    # own log: the b5 config still points at the PRIOR window's engine log; appending there
    # would corrupt that arm's evidence and mix the two windows' grep counts.
    v['log'] = str(HERE / 'logs/engine-verify-20261128.log')
    assert v['env'].keys() - b5['env'].keys() == {'STRATA_VERIFY_PROFILE', 'STRATA_DECODE_TIMING'}
    for k in b5:
        if k not in ('env', 'log'):
            assert v[k] == b5[k], f'verify-r1 changed {k}'
    out_v, sha_v = write(v, 'verify-r1.json')

    # 2) fold-off / fold-on: the B2 config with the fold key removed / kept; distinct logs
    f = json.loads(FOLD.read_text())
    assert f['env'].get('STRATA_PF_DM_GROUP') == '1', 'fold config lost the fold key'
    off = json.loads(json.dumps(f))
    del off['env']['STRATA_PF_DM_GROUP']
    assert f['env'].keys() - off['env'].keys() == {'STRATA_PF_DM_GROUP'}
    off['log'] = str(HERE / 'logs/engine-foldoff-20261128.log')
    on = json.loads(json.dumps(f))
    on['log'] = str(HERE / 'logs/engine-foldon-20261128.log')
    for a, b, name in ((f, off, 'fold-off-r1.json'), (f, on, 'fold-on-r1.json')):
        for k in a:
            if k not in ('env', 'log'):
                assert a[k] == b[k], f'{name} changed {k}'
    out_off, sha_off = write(off, 'fold-off-r1.json')
    out_on, sha_on = write(on, 'fold-on-r1.json')

    assert off['env'].keys() == on['env'].keys() - {'STRATA_PF_DM_GROUP'}
    print(json.dumps({
        'verify-r1.json': {'out': str(out_v), 'sha256': sha_v,
                           'base': str(B5), 'base_sha256': sha(B5.read_bytes()),
                           'env_added': {'STRATA_VERIFY_PROFILE': '1', 'STRATA_DECODE_TIMING': '1'}},
        'fold-off-r1.json': {'out': str(out_off), 'sha256': sha_off,
                             'base': str(FOLD), 'base_sha256': sha(FOLD.read_bytes()),
                             'env_removed': {'STRATA_PF_DM_GROUP': '1'}},
        'fold-on-r1.json': {'out': str(out_on), 'sha256': sha_on,
                            'env_kept': {'STRATA_PF_DM_GROUP': '1'}}}, indent=1))


if __name__ == '__main__':
    main()
