#!/usr/bin/env python3
import csv, json, os, re, sys

EV = os.path.dirname(os.path.abspath(__file__))
LOGL = '/mnt/srcds/land-nemochonk/merge/run/nemochonk-probe-8010.log'

COLS = ['leg', 'boot', 'config', 'ctx', 'chunk', 'S', 'promote', 'scope', 'table', 'ptok', 'cached',
        'pp_tps', 'tg_tps', 'hit_pct', 'wall_s', 'read_gib', 'rchar_gib', 'mb_tok_read', 'mb_tok_rchar',
        'read_mib_s',
        'a1_prefill_chunk_tokens', 'a1_tail_chunk_tokens', 'a1_read_share_pct', 'a1_active_MiBps',
        'a1_cold_read_ms', 'a1_promo_read_ms', 'a1_h2d_copy_ms', 'a1_gpu_sync_ms', 'a1_cpu_join_ms',
        'a1_streamed_experts', 'a1_volume_MiB_per_token', 'a1_wall_equiv_MiBps',
        'avail_min_mib', 'headroom_card2_mib', 'headroom_card3_mib', 'card2_lines', 'resets',
        'vram_experts', 'vram_experts_total', 'engine_vmswap_kb', 'scope_swap_bytes', 'scope_peak_bytes',
        'fallthrough', 'cached_tokens_assert', 'content_sha256', 'notes',
        'slots_moe_gpu0', 'slots_moe_gpu1', 'host_only_resident', 'partials_slots_per_layer', 'leg_kind']

LEGS = [
    ('lw3_ref_8k_a', 'b0_ref'), ('lw3_ref_16k_a', 'b0_ref'), ('lw3_ref_8k_b', 'b0_ref'),
    ('lw3_t_8k_L2', 'b1_timer'), ('lw3_t_16k_L2', 'b1_timer'),
    ('lw3_t_8k_L3', 'b1b_timer_l3'),
    ('lw3_r_off_8k_warm', 'b2_ring_off'), ('lw3_r_off_16k_a', 'b2_ring_off'),
    ('lw3_r_off_16k_b', 'b2_ring_off'), ('lw3_r_off_8k', 'b2_ring_off'),
    ('lw3_r_on_8k_warm', 'b2_ring_on'), ('lw3_r_on_16k_a', 'b2_ring_on'),
    ('lw3_r_on_16k_b', 'b2_ring_on'), ('lw3_r_on_8k', 'b2_ring_on'),
    ('lw3_r_norepack_16k', 'b2_ring_norepack'),
    ('lw3_probe_120k', 'b2_probe_120k'),
    ('w3_throw_da', 'b6_f16_da'), ('lw3_f16_da_16k_1', 'b6_f16_da'), ('lw3_f16_da_16k_2', 'b6_f16_da'),
    ('w3_throw_db2', 'b6_f16_db2'), ('lw3_f16_db2_16k_1', 'b6_f16_db2'), ('lw3_f16_db2_16k_2', 'b6_f16_db2'),
    ('f3_on_8k_warm', 'f3_partials_on'), ('f3_on_16k_a', 'f3_partials_on'), ('f3_on_16k_b', 'f3_partials_on'),
    ('f3_res_8k_warm', 'f3_partials_reserve'), ('f3_res_16k_a', 'f3_partials_reserve'),
    ('f3_res_16k_b', 'f3_partials_reserve'),
    ('lw3_det_8k_warm', 'det_optout'), ('lw3_det_16k', 'det_optout'), ('lw3_det_8k', 'det_optout'),
    ('lw3_dec_8k_1024', 'dec_stepA'), ('lw3_dec_80k_512', 'dec_stepA'),
]

def kv(path):
    d = {}
    try:
        for line in open(path, errors='replace'):
            for m in re.finditer(r'([A-Za-z0-9_.]+)=(\S*)', line):
                d[m.group(1)] = m.group(2)
    except Exception:
        pass
    return d

def num(v):
    try:
        return float(v)
    except Exception:
        return None

def preboot_scalars(boot):
    p = os.path.join(EV, boot + '_preboot.txt')
    return kv(p)

def scope_of(boot):
    p = os.path.join(EV, boot + '_scope.txt')
    return kv(p) if os.path.exists(p) else {}

def monitor_vals(boot):
    out = {}
    p = os.path.join(EV, boot + '_monitor.txt')
    try:
        for line in open(p, errors='replace'):
            m = re.search(r'avail_mib=(\d+)', line)
            if m:
                out['avail_min'] = min(out.get('avail_min', 10 ** 9), int(m.group(1)))
            m = re.search(r'headroom: card2=(\d+) card3=(\d+)', line)
            if m:
                out['hr2'] = min(out.get('hr2', 10 ** 9), int(m.group(1)))
                out['hr3'] = min(out.get('hr3', 10 ** 9), int(m.group(2)))
            m = re.search(r'card2_lines=(\d+)', line)
            if m:
                out['card2_lines'] = int(m.group(1))
            m = re.search(r'resets=(\d+)', line)
            if m:
                out['resets'] = int(m.group(1))
            m = re.search(r'eng_vmswap_kb=(-?\d+)', line)
            if m:
                out['vmswap_max'] = max(out.get('vmswap_max', 0), int(m.group(1)))
            m = re.search(r'scope_peak_bytes=(-?\d+)', line)
            if m:
                out['scope_peak'] = max(out.get('scope_peak', 0), int(m.group(1)))
            m = re.search(r'scope_swap_bytes=(-?\d+)', line)
            if m:
                out['scope_swap_max'] = max(out.get('scope_swap_max', 0), int(m.group(1)))
    except Exception:
        pass
    return out

def a1_of(leg):
    d = {}
    p = os.path.join(EV, leg + '_stream_stats.txt')
    try:
        for line in open(p, errors='replace'):
            if not line.startswith('kind='):
                continue
            kvp = dict(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=([^ ]*)', line))
            if kvp.get('kind') == 'PREFILL':
                d = kvp
            elif kvp.get('kind') == 'TAIL' and 'a1_tail_chunk_tokens' not in d:
                d['a1_tail_chunk_tokens'] = kvp.get('chunk_tokens')
    except Exception:
        pass
    return d

def fallthrough_of(leg):
    p = os.path.join(EV, leg + '_stream_stats.txt')
    kinds = []
    try:
        for line in open(p, errors='replace'):
            if line.startswith('superchunk_kind='):
                kinds.append(line.split('=', 1)[1].split(' verbatim=')[0].strip())
    except Exception:
        pass
    return '|'.join(kinds)

def residency_of(boot):
    out = {'slots_moe_gpu0': '', 'slots_moe_gpu1': '', 'host_only_resident': '', 'partials_slots_per_layer': ''}
    p = os.path.join(EV, boot + '_engine.log')
    try:
        for line in open(p, errors='replace').read().replace('\0', '').splitlines():
            m = re.search(r'GPU (\d) \(.*?\): .*?\((\d+)/(\d+) slots/MoE', line)
            if m:
                out['slots_moe_gpu' + m.group(1)] = m.group(2) + '/' + m.group(3)
                continue
            m = re.search(r'host-only (\d+)/(\d+)', line)
            if m:
                out['host_only_resident'] = m.group(1) + '/' + m.group(2)
                continue
            m = re.search(r'costs (\d+) of (\d+) expert slots per MoE layer', line)
            if m:
                out['partials_slots_per_layer'] = m.group(1) + '/' + m.group(2)
    except Exception:
        pass
    return out


def content_sha_of(leg):
    p = os.path.join(EV, leg + '_content_sha.txt')
    d = kv(p) if os.path.exists(p) else {}
    return d.get('content_sha256', '')

def row_for(leg, boot):
    pre = preboot_scalars(boot)
    mon = monitor_vals(boot)
    sc = scope_of(boot)
    a1 = a1_of(leg)
    res = kv(os.path.join(EV, leg + '_result.txt'))
    sm = {}
    p = os.path.join(EV, leg + '_summary.json')
    if os.path.exists(p):
        try:
            sm = json.load(open(p))
        except Exception:
            sm = {}
    pt = sm.get('prompt_tokens') or ''
    rb = int(res.get('read_bytes_delta_b', 0) or 0)
    rc = int(res.get('rchar_delta_b', 0) or 0)
    wall = num(res.get('wall_precise_s', '')) or 0.0
    r = {c: '' for c in COLS}
    r['leg'] = leg
    r['boot'] = boot
    r['ctx'] = pre.get('nc_ctx', '262144')
    r['S'] = pre.get('nc_superchunk', '')
    r['promote'] = pre.get('nc_promote', '3')
    r['scope'] = pre.get('nc_memory', '22/22/0')
    r['table'] = 'yes' if pre.get('strata_nc_rocblas_tuning') not in (None, '', 'unset') else 'no'
    r['ptok'] = pt
    r['cached'] = sm.get('cached_tokens', '')
    r['pp_tps'] = sm.get('prompt_per_second', '')
    r['tg_tps'] = sm.get('predicted_per_second', '')
    r['hit_pct'] = sm.get('vram_hit_pct', '')
    r['wall_s'] = round(wall, 1) if wall else ''
    r['read_gib'] = round(rb / 1073741824.0, 1) if rb else ''
    r['rchar_gib'] = round(rc / 1073741824.0, 1) if rc else ''
    if pt and isinstance(pt, int) and pt > 0:
        r['mb_tok_read'] = round(rb / 1048576.0 / pt, 2)
        r['mb_tok_rchar'] = round(rc / 1048576.0 / pt, 2)
    r['read_mib_s'] = round(rb / 1048576.0 / wall, 1) if wall else ''
    if a1:
        r['a1_prefill_chunk_tokens'] = a1.get('chunk_tokens', '')
        r['a1_tail_chunk_tokens'] = a1.get('a1_tail_chunk_tokens', '')
        r['a1_read_share_pct'] = a1.get('read_share_pct', '')
        r['a1_active_MiBps'] = a1.get('active_MiBps', '')
        r['a1_cold_read_ms'] = a1.get('cold_read_ms', '')
        r['a1_promo_read_ms'] = a1.get('promo_read_ms', '')
        r['a1_h2d_copy_ms'] = a1.get('h2d_copy_ms', '')
        r['a1_gpu_sync_ms'] = a1.get('gpu_sync_ms', '')
        r['a1_cpu_join_ms'] = a1.get('cpu_join_ms', '')
        r['a1_streamed_experts'] = a1.get('streamed_experts', '')
        r['a1_volume_MiB_per_token'] = a1.get('volume_MiB_per_token', '')
        r['a1_wall_equiv_MiBps'] = a1.get('wall_equiv_MiBps', '')
    r['avail_min_mib'] = mon.get('avail_min', '')
    r['headroom_card2_mib'] = mon.get('hr2', '')
    r['headroom_card3_mib'] = mon.get('hr3', '')
    r['card2_lines'] = mon.get('card2_lines', '')
    r['resets'] = mon.get('resets', '')
    vx = kv(os.path.join(EV, boot + '_vram_experts.txt'))
    r['vram_experts'] = vx.get('vram_experts', '')
    r['vram_experts_total'] = vx.get('total_experts', '')
    r['engine_vmswap_kb'] = mon.get('vmswap_max', '')
    if sc:
        r['scope_swap_bytes'] = sc.get('memory.swap.current', '')
        r['scope_peak_bytes'] = sc.get('memory.peak', '')
    r['fallthrough'] = fallthrough_of(leg)
    r['content_sha256'] = content_sha_of(leg)
    r.update(residency_of(boot))
    r['leg_kind'] = KIND.get(leg, 'measured')
    return r

CHUNK = {'b0_ref': '8192', 'b1_timer': '8192', 'b1b_timer_l3': '8192', 'b2_ring_off': '8192',
         'b2_ring_on': '8192', 'b2_ring_norepack': '8192', 'b2_probe_120k': '8192',
         'b6_f16_da': '8192', 'b6_f16_db2': '8192', 'f3_partials_on': '8192',
         'f3_partials_reserve': '8192', 'det_optout': '8192', 'dec_stepA': '1024'}
SVAL = {'b0_ref': '0', 'b1_timer': '0', 'b1b_timer_l3': '0', 'b2_ring_off': '0', 'b2_ring_on': '0',
        'b2_ring_norepack': '0', 'b2_probe_120k': '0', 'b6_f16_da': '0', 'b6_f16_db2': '0',
        'f3_partials_on': '0', 'f3_partials_reserve': '0', 'det_optout': '0', 'dec_stepA': '0'}
CFG = {'b0_ref': 'W3 reference, class 20, no arm env, F1+F4+tiles ON by default',
       'b1_timer': 'class 20, stream stats 2, attribution only',
       'b1b_timer_l3': 'class 20, stream stats 3, MOE_PROBE=0',
       'b2_ring_off': 'class 22, ring 6 readers 7 direct 1 repack 1, READ_PIPELINE=0',
       'b2_ring_on': 'class 22, same ring, READ_PIPELINE=1',
       'b2_ring_norepack': 'class 22, optional third boot, READ_REPACK=0, READ_PIPELINE=1',
       'b2_probe_120k': 'class 22, confirmation probe only if the on arm reaches 120 tok/s at 16k',
       'b6_f16_da': 'class 20, F16_PROMPT_GEMM=1, rocBLAS table unset',
       'b6_f16_db2': 'class 20, F16_PROMPT_GEMM=2, the numeric control',
       'f3_partials_on': 'class 20, MOE_PARTIALS=1, loads at chunk 8192 reserve 1.0, 5.38 slots per MoE layer',
       'f3_partials_reserve': 'class 20, MOE_PARTIALS=reserve, the control arm, same table same residency',
       'det_optout': 'class 20, DSA_ORDERED_TOPK=0 ATOMICS_PIN=0 CPU_STATIC_TILES=0',
       'dec_stepA': 'class 20k, chunk 1024, reserve 1.0, --lookup 3 --lookup-max-t 5'}
KIND = {'lw3_ref_8k_a': 'warm-up', 'lw3_r_off_8k_warm': 'warm-up', 'lw3_r_on_8k_warm': 'warm-up',
        'f3_on_8k_warm': 'warm-up', 'f3_res_8k_warm': 'warm-up', 'lw3_det_8k_warm': 'warm-up',
        'w3_throw_da': 'throwaway', 'w3_throw_db2': 'throwaway', 'lw3_probe_120k': 'confirmation',
        'lw3_t_8k_L2': 'not measured', 'lw3_t_16k_L2': 'not measured', 'lw3_t_8k_L3': 'not measured',
        'lw3_r_norepack_16k': 'not run'};
NOT_MEASURED_NOTE = {
    'lw3_t_8k_L2': 'STRATA_NC_STREAM_STATS=2 segfaults in NcEngine::load before any leg: see FAILURE_timer_level2_load_segfault.txt',
    'lw3_t_16k_L2': 'same load-time segfault, no leg ran',
    'lw3_t_8k_L3': 'same code path (level read once per process), no boot was attempted',
    'lw3_r_norepack_16k': 'dropped against the clock; the repack share of the ring gain is NOT MEASURED'}

def main():
    rows = []
    for leg, boot in LEGS:
        r = row_for(leg, boot)
        r['config'] = CFG.get(boot, '')
        r['chunk'] = CHUNK.get(boot, '')
        if not r.get('S') or r.get('S') == 'unset':
            r['S'] = SVAL.get(boot, '')
        if leg in NOT_MEASURED_NOTE:
            r['notes'] = NOT_MEASURED_NOTE[leg]
        elif not os.path.exists(os.path.join(EV, boot + '_preboot.txt')):
            r['notes'] = 'pending: no preboot file yet'
        rows.append(r)
    out = os.environ.get('NC_LEGS_TABLE_OUT') or os.path.join(EV, 'legs_table.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(out) as f:
        sys.stdout.write(f.read())
    print('rows=%d cols=%d -> %s' % (len(rows), len(COLS), out))

main()
