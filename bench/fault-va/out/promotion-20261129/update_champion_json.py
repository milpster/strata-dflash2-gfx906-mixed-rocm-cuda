#!/usr/bin/env python3
"""update_champion_json.py - repoint CHAMPION.json at the 2026-11-29 promotion.

Asserts before writing: the file on disk is still the 2026-11-28 pointer, the new pin's sha256sums
match the values written, and the config exists. Keeps every unrelated key untouched.

Usage: update_champion_json.py [--write]
"""
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path('/mnt/srcds/Strata')
CJ = ROOT / 'CHAMPION.json'
PIN = ROOT / 'run/champion-pin-20261129'
ENGINE = PIN / 'rpcw-hip/strata'
HELPER = PIN / 'rpcw-cuda/strata-expert-helper'
CONFIG = ROOT / 'prod-config-champion-20261129.json'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


doc = json.loads(CJ.read_text())
assert doc['updated'] == '2026-11-28', f'refusing: updated is {doc["updated"]!r}, not the 2026-11-28 pointer'
assert ENGINE.exists() and HELPER.exists() and CONFIG.exists(), 'refusing: pin or config missing'

engine_sha, helper_sha = sha(ENGINE), sha(HELPER)
assert engine_sha.startswith('6bb8a506'), f'refusing: engine is {engine_sha}'
assert helper_sha.startswith('9d16742d'), f'refusing: helper is {helper_sha}'

doc.update({
    'updated': '2026-11-29',
    'prod_config': 'prod-config-champion-20261129.json',
    'engine_path': 'run/champion-pin-20261129/rpcw-hip/strata',
    'engine_real_path': 'Strata-wt-helper-ipc/build-906/strata (gfx906; ldd per machine facts)',
    'engine_sha256': engine_sha,
    'helper_path': 'run/champion-pin-20261129/rpcw-cuda/strata-expert-helper',
    'helper_sha256': helper_sha,
    'engine_commit': '0d0fa01a3f (worktree helper-ipc-diet: sized cold-fill cap, evictable pins, pool dump at every refill refusal)',
    'engine_note': ('the cold fill is a hard pin at the reserve cap with 0 refusals, and the pool reads '
                    'with an 8-deep window; verified as the round-3 R3 arm (three boots agreeing to '
                    '0.20 % disk0 / 0.31 % disk1, R3c vs R2c read -7.96 %). Round-3 report: '
                    'bench/fault-va/out/coldfill-round3-2026-11-29.md'),
    'state': ('prod serving the 2026-11-29 tuple since 15:28 (champion-promotion-2026-11-29.md: identity '
              'from the boot lines, cold-fill line byte-identical to the verified R3c leg, sanity cold '
              '566.7 tok/s / 281.73 s in band, 0 faults, probe one-off divergence traced to the probe '
              'instrument). Previous tuple 87d26778 preserved at run/champion-pin-20261128 with its config.'),
    'helper_expected_fill': ('3934 slots, 7.32 GiB, freed 41 MiB of 7842 (FILL_MIB 7500, unchanged '
                             'from the 2026-11-28 22:12 override)'),
})
doc['promotion_env_additions_20261129'] = [
    'STRATA_COLD_FILL=3',
    'STRATA_POOL_READ_WINDOW=8',
    'STRATA_PREFILL_TIMING=1',
    'STRATA_DECODE_TIMING=1',
]
doc['cold_fill_expected'] = ('cap 14.86 of 31.98 GiB usable (lent 14.89 + ring 1.90 + blob 0.00 reserved, '
                             'slack 325 MiB, requested 0, floor 325); filled 7879 pairs = 14.86 GiB, '
                             '0 refused, 1 skipped, HARD pins')
doc['sanity_row_20261129'] = ('dec144k cold 143865 read in 253851 ms (566.7 tok/s), wall 281.729 s '
                              '(residual 0.099 s), warm 24.64 s; min_avail 9267 / max_swap 4414 MiB '
                              '(worse than the legs: swap residue and strata-vision resident)')

blob = json.dumps(doc, indent=2) + '\n'
print('engine', engine_sha[:16], 'helper', helper_sha[:16], 'config', sha(CONFIG)[:8])
if '--write' in sys.argv:
    CJ.write_text(blob)
    print('written', CJ)
else:
    print('dry run')
