#!/usr/bin/env python3
"""fix_champion_state.py - apply the promotion review's wording corrections to CHAMPION.json's state
and cold-fill fields (identity word, disk terms, the probe, the memory attribution).

Usage: fix_champion_state.py [--write]
"""
import json
import pathlib
import sys

CJ = pathlib.Path('/mnt/srcds/Strata/CHAMPION.json')
doc = json.loads(CJ.read_text())
assert doc['updated'] == '2026-11-29', doc['updated']
assert 'byte-identical' in doc['state'], 'already corrected?'

doc['state'] = (
    'prod serving the 2026-11-29 tuple since 15:28 (champion-promotion-2026-11-29.md: identity from the '
    'boot lines - cold-fill line matching the verified R3c leg in every constitutive term, differing '
    'only in the fill wall, 10.5 vs 11.2 s; sanity row disk CUDA0 205.30 / CUDA1 198.46 GiB = +1.38 % / '
    '+0.14 % vs R3c and -0.38 % / +5.95 % vs R2c, the window-8 duplicate-read signature, with cold read '
    '566.7 tok/s and wall 281.73 s between the arms; 0 faults; probe: one genuine greedy divergence in 8 '
    'runs on the first request after the leg, open). Previous tuple 87d26778 preserved at '
    'run/champion-pin-20261128 with its config; rollback needs the env triple, not just the pin.'
)
doc['helper_expected_fill'] = doc['helper_expected_fill'].replace('freed 41 MiB', 'free 41 MiB')
doc['sanity_row_20261129'] = (
    'dec144k cold disk CUDA0 205.30 / CUDA1 198.46 GiB; read 143865 in 253851 ms (566.7 tok/s); wall '
    '281.729 s (residual 0.099 s, no event); warm 24.64 s at the top of the clean 21.1-24.7 s band, '
    'gen-bound; min_avail 9267 / max_swap 4414 MiB (co-tenants and carried-in swap, not the tuple: peak '
    'RSS 37.1 GiB unchanged; 4 GiB leaner than the venue, no stated floor; VRAM binds)'
)

if '--write' in sys.argv:
    CJ.write_text(json.dumps(doc, indent=2) + '\n')
    print('written', CJ)
else:
    print(json.dumps({k: doc[k] for k in ('state', 'sanity_row_20261129')}, indent=1))
