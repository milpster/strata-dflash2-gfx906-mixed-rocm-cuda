#!/usr/bin/env python3
import os, shutil

WD = '/mnt/srcds/land-nemochonk/merge'
SRC = os.path.join(WD, 'out/nemochonk_window_20261230_w3_prefill_measured_wave')
DST = os.path.join(WD, 'out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave')
W3EV = '/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261230_w3_prefill_measured_wave'
W4EV = '/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave'
W3BIN = 'out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk'
W4BIN = 'out/window_binaries_20261231_wave4_build6/standalone_gfx906_build/strata-nemochonk'

IDENTICAL = [
    'run_boot_checked.sh', 'run_gpu_sampler.py',
    'analyze_leg_w3.py', 'analyze_gpu_w3.py', 'preboot_kv_w3.py',
    'build_prompt_span.py', 'compare_greedy.py',
    'slice_stream_stats.py', 'nc_hhs_shape_pick_w3.py',
]

REPOINTED = [
    ('check_boot.sh', [(W3EV, W4EV)]),
    ('run_leg.sh', [(W3EV, W4EV)]),
    ('run_leg_arm.sh', [(W3EV, W4EV)]),
    ('run_stop.sh', [(W3EV, W4EV)]),
    ('run_gate_monitor.sh', [(W3EV, W4EV)]),
    ('run_scope_snapshot.sh', [(W3EV, W4EV)]),
    ('run_state_snapshot.sh', [(W3EV, W4EV)]),
    ('preboot_extra_w3.sh', [(W3EV, W4EV)]),
    ('iso_l2_segfault.sh', [(W3EV, W4EV)]),
    ('window_state_w3.sh', [('out/nemochonk_window_20261230_w3_prefill_measured_wave',
                             'out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave')]),
    ('run_engine_free_slot.sh', [(W3EV, W4EV)]),
    ('run_quality_slot.sh', [(W3EV, W4EV), (W3BIN, W4BIN), ('out/qgate_w3', 'out/qgate_w4')]),
]

RENAMED = [
    ('build_requests_w3.py', 'build_requests_w4.py'),
    ('build_measured_wave_requests_w3.py', 'build_measured_wave_requests_w4.py'),
    ('build_legs_table_w3.py', 'build_legs_table_w4.py'),
    ('run_lock_w3.sh', 'run_lock_w4.sh'),
    ('w3_env.sh', 'w4_env.sh'),
    ('check_leg.sh', 'check_leg.sh'),
    ('run_boot.sh', 'run_boot.sh'),
    ('slice_leg_stats_w3.py', 'slice_leg_stats_w3.py'),
    ('validate_w3_scripts.sh', 'validate_w3_scripts.sh'),
]

def edit(path, pairs):
    raw = open(path, 'r', errors='replace').read()
    counts = []
    for old, new in pairs:
        c = raw.count(old)
        raw = raw.replace(old, new)
        counts.append((old, c))
    open(path, 'w').write(raw)
    return counts

def main():
    os.makedirs(DST, exist_ok=True)
    lines = ['prep copy report of the W3 harness into ' + DST,
             'W3 source: ' + SRC,
             'W3 evidence records (engine logs, boot consoles, leg slices, gpu csv, requests, results, summaries,',
             'legs_table.csv, FINAL_REPORT, RESULT_*, FAILURE_* and the W3 lock copies) are NOT copied: the W3',
             'directory stays the frozen W3 record. No standalone build binary is copied either.',
             'sha_proof/ and W4_BUILD_NOTES.txt were already present and are kept untouched.',
             '', 'copied byte-identical, no edit (plan 6.1):']
    for name in IDENTICAL:
        shutil.copy2(os.path.join(SRC, name), os.path.join(DST, name))
        lines.append('  ' + name)
    lines.append('')
    lines.append('copied under the W3 name with ONE line changed: the evidence-path default (NC_EV) now names the W4')
    lines.append('directory, so a W4 run cannot write into the frozen W3 record. Every other line is the W3 text.')
    lines.append('This is the only deliberate departure from plan 6.1 calling these files unchanged.')
    for name, pairs in REPOINTED:
        shutil.copy2(os.path.join(SRC, name), os.path.join(DST, name))
        counts = edit(os.path.join(DST, name), pairs)
        detail = '; '.join('%s x%d' % (a, b) for a, b in counts)
        lines.append('  %s : %s' % (name, detail))
    lines.append('')
    lines.append('copied under a W4 name, then edited per plan 6.2:')
    ev_pairs = [(W3EV, W4EV), ('out/nemochonk_window_20261230_w3_prefill_measured_wave',
                               'out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave')]
    for src, dst in RENAMED:
        shutil.copy2(os.path.join(SRC, src), os.path.join(DST, dst))
        counts = edit(os.path.join(DST, dst), ev_pairs)
        detail = '; '.join('%s x%d' % (a, b) for a, b in counts if b) or 'evidence path already W4-relative'
        lines.append('  %s -> %s : %s' % (src, dst, detail))
    open(os.path.join(DST, 'prep_copy_report_w4.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

main()
