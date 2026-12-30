#!/usr/bin/env python3
import os, shutil

WD = '/mnt/srcds/land-nemochonk/merge'
SRC = os.path.join(WD, 'out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2')
DST = os.path.join(WD, 'out/nemochonk_window_20261230_w3_prefill_measured_wave')

COPIES = [
    ('analyze_leg.py', 'analyze_leg_w3.py'),
    ('analyze_gpu.py', 'analyze_gpu_w3.py'),
    ('PREBOOT_TEMPLATE.txt', 'PREBOOT_TEMPLATE_W3.txt'),
    ('RUN_ORDER.txt', 'RUN_ORDER_W3.txt'),
    ('check_boot.sh', 'check_boot.sh'),
    ('run_boot.sh', 'run_boot.sh'),
    ('run_boot_checked.sh', 'run_boot_checked.sh'),
    ('run_build_gates.sh', 'run_build_gates.sh'),
    ('run_gate_monitor.sh', 'run_gate_monitor.sh'),
    ('run_gpu_sampler.py', 'run_gpu_sampler.py'),
    ('run_leg.sh', 'run_leg.sh'),
    ('run_scope_snapshot.sh', 'run_scope_snapshot.sh'),
    ('run_state_snapshot.sh', 'run_state_snapshot.sh'),
    ('run_stop.sh', 'run_stop.sh'),
    ('slice_stream_stats.py', 'slice_stream_stats.py'),
    ('compare_greedy.py', 'compare_greedy.py'),
    ('build_prompt_span.py', 'build_prompt_span.py'),
    ('build_legs_table_w2.py', 'build_legs_table_w3.py'),
]

REWRITES = [
    ('/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2',
     '/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261230_w3_prefill_measured_wave'),
    ('out/window_binaries_20261229_superchunk/standalone_gfx906_build/strata-nemochonk',
     'out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk'),
    ('out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2',
     'out/nemochonk_window_20261230_w3_prefill_measured_wave'),
    ('strata-nemochonk-20261229-w2', 'strata-nemochonk-20261230-w3'),
    ('build_legs_table_w2.py', 'build_legs_table_w3.py'),
    ('analyze_leg.py', 'analyze_leg_w3.py'),
    ('analyze_gpu.py', 'analyze_gpu_w3.py'),
    ('BASE_CARD2=${BASE_CARD2:-104}', 'BASE_CARD2=${BASE_CARD2:-105}'),
    ('card2_kernel_lines_before=<104 at boot baseline', 'card2_kernel_lines_before=<105 at boot baseline'),
]

def rewrite_text(path):
    raw = open(path, 'r', errors='replace').read()
    counts = {}
    for old, new in REWRITES:
        if old == new:
            continue
        n = raw.count(old)
        if n:
            raw = raw.replace(old, new)
            counts[old[:60]] = n
    open(path, 'w').write(raw)
    return counts

def main():
    os.makedirs(DST, exist_ok=True)
    report = []
    for src, dst in COPIES:
        shutil.copyfile(os.path.join(SRC, src), os.path.join(DST, dst))
        report.append((src, dst, rewrite_text(os.path.join(DST, dst))))
    lines = ['prep copy report of the W3 harness into %s' % DST]
    for src, dst, counts in report:
        detail = '; '.join('%s x%d' % (k, v) for k, v in sorted(counts.items())) or 'no textual change'
        lines.append('%s -> %s : %s' % (src, dst, detail))
    open(os.path.join(DST, 'prep_copy_report.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

main()