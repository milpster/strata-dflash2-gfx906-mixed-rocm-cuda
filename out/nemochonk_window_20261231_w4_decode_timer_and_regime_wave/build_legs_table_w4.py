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
        'slots_moe_gpu0', 'slots_moe_gpu1', 'host_only_resident', 'partials_slots_per_layer', 'leg_kind',
        'nc_decode_rows', 'g', 'union_per_pass', 'misses_pass_token', 'cold_wait_ms',
        'decode_volume_mib_token', 'promos_per_token', 'nc_moe_stage_share_pct']
W3_COLS = 51

LEGS = [
    ('lw4_ref_8k_a', 'b0w4_ref'), ('lw4_ref_16k_a', 'b0w4_ref'),
    ('lw4_ref_8k_b', 'b0w4_ref'), ('lw4_ref_8k_c', 'b0w4_ref'),
    ('lw4_t_8k_warm', 'b1_timer_l2'), ('lw4_t_8k_L2', 'b1_timer_l2'), ('lw4_t_16k_L2', 'b1_timer_l2'),
    ('lw4_t_8k_L3_warm', 'b1b_timer_l3'), ('lw4_t_8k_L3', 'b1b_timer_l3'),
    ('lw4_probe_120k', 'p120k_w4'),
    ('lw4_dec_warm', 'dec0_v6'), ('lw4_dec_8k_1024', 'dec0_v6'), ('lw4_dec_80k_512', 'dec0_v6'),
    ('lw4_dec2_warm', 'dec2_v2'), ('lw4_dec2_8k_1024', 'dec2_v2'),
    ('lw4_dec4_warm', 'dec4_v4'), ('lw4_dec4_8k_1024', 'dec4_v4'),
    ('lw4_wm_ctl_warm', 'wm_ctl'), ('lw4_wm_ctl_8k', 'wm_ctl'),
    ('lw4_wm_ft_warm', 'wm_ft'), ('lw4_wm_ft_8k', 'wm_ft'),
    ('lw4_wm_ctl2_warm', 'wm_ctl2'), ('lw4_wm_ctl2_8k', 'wm_ctl2'),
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

CHUNK = {'b0w4_ref': '8192', 'b1_timer_l2': '8192', 'b1b_timer_l3': '8192', 'p120k_w4': '8192',
         'dec0_v6': '1024', 'dec2_v2': '1024', 'dec4_v4': '1024',
         'wm_ctl': '8192', 'wm_ft': '8192', 'wm_ctl2': '8192', 'reg_w4': '8192'}
SVAL = {b: '0' for b in CHUNK}
CTX = {'reg_w4': '393216'}
CFG = {'b0w4_ref': 'build 6 reference, class 20, level 1, no arm env',
       'b1_timer_l2': 'class 20, stream stats 2, T1 phase timer, attribution only',
       'b1b_timer_l3': 'class 20, stream stats 3, DSA_PROBE unset, attribution only',
       'p120k_w4': 'class 22, ring 6 readers 7 direct 1 repack 1, level 1, 120k depth confirmation',
       'dec0_v6': 'class 20k, chunk 1024, level 1, decode flag on, ring off, --lookup 3 --lookup-max-t 5 (V=6)',
       'dec2_v2': 'class 20k, chunk 1024, level 1, decode flag on, ring off, --lookup 3 --lookup-max-t 1 (V=2)',
       'dec4_v4': 'class 20k, chunk 1024, level 1, decode flag on, ring off, --lookup 3 --lookup-max-t 3 (V=4)',
       'wm_ctl': 'class 20, level 2, MXFP4_FIXED_TRIP unset, control and released path',
       'wm_ft': 'class 20, level 2, MXFP4_FIXED_TRIP=1, the treatment',
       'wm_ctl2': 'class 20, level 2, MXFP4_FIXED_TRIP unset, second control',
       'reg_w4': 'class R, ctx 393216, level 1, operator regime, three cycles'}
KIND = {'lw4_ref_8k_a': 'measured first request', 'lw4_ref_16k_a': 'measured',
        'lw4_ref_8k_b': 'measured', 'lw4_ref_8k_c': 'measured',
        'lw4_t_8k_warm': 'warm-up', 'lw4_t_8k_L2': 'measured attribution only',
        'lw4_t_16k_L2': 'measured attribution only',
        'lw4_t_8k_L3_warm': 'warm-up', 'lw4_t_8k_L3': 'measured attribution only',
        'lw4_probe_120k': 'confirmation',
        'lw4_dec_warm': 'warm-up', 'lw4_dec_8k_1024': 'measured', 'lw4_dec_80k_512': 'measured',
        'lw4_dec2_warm': 'warm-up', 'lw4_dec2_8k_1024': 'measured',
        'lw4_dec4_warm': 'warm-up', 'lw4_dec4_8k_1024': 'measured',
        'lw4_wm_ctl_warm': 'warm-up', 'lw4_wm_ctl_8k': 'measured',
        'lw4_wm_ft_warm': 'warm-up', 'lw4_wm_ft_8k': 'measured',
        'lw4_wm_ctl2_warm': 'warm-up', 'lw4_wm_ctl2_8k': 'measured'}
NOT_MEASURED_NOTE = {}

def decode_of(leg):
    d = {'rows': '', 'g': '', 'union_per_pass': '', 'misses_pass_token': '', 'cold_wait_ms': '',
         'volume_mib_token': '', 'promos_per_token': ''}
    p = os.path.join(EV, leg + '_stream_stats.txt')
    kind = None
    calls, emit, mib, promos, misses, miss_tokens, union_experts, union_passes = 0, 0, 0.0, 0, 0, 0, 0, 0
    cold_wait, cold_sum, cold_n, cold_max = None, 0.0, 0, None
    have = False
    try:
        for line in open(p, errors='replace'):
            if line.startswith('decode_pair='):
                m = re.search(r' kind=([A-Za-z]+) ', line)
                kind = m.group(1) if m else None
                continue
            if not line.startswith('decode_verbatim='):
                continue
            if kind != 'DECODE':
                continue
            kvp = dict(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=(-?[0-9.]+)', line))
            have = True
            calls += 1
            emit += int(float(kvp.get('call_tokens', 0)))
            mib += float(kvp.get('volume_MiB', 0))
            promos += int(float(kvp.get('promotions', 0)))
            misses += int(float(kvp.get('misses', 0)))
            miss_tokens += int(float(kvp.get('miss_tokens', 0)))
            union_experts += int(float(kvp.get('union_experts', 0)))
            union_passes += int(float(kvp.get('union_passes', 0)))
            if cold_wait is None:
                cold_wait = kvp.get('cold_wait_ms', '')
            try:
                cw = float(kvp.get('cold_wait_ms', 0.0))
                cold_sum += cw
                cold_n += 1
                if cold_max is None or cw > cold_max:
                    cold_max = cw
            except Exception:
                pass
    except Exception:
        return d
    if not have:
        return d
    d['rows'] = str(calls)
    if cold_n:
        d['cold_wait_ms'] = 'first=%s mean=%.3f max=%s' % (cold_wait or 'n/a', cold_sum / cold_n, ('%.3f' % cold_max) if cold_max is not None else 'n/a')
    else:
        d['cold_wait_ms'] = cold_wait or ''
    if union_passes:
        upp = float(union_experts) / union_passes
        d['union_per_pass'] = '%.4f' % upp
        if miss_tokens and misses:
            mpt = float(misses) / miss_tokens
            d['misses_pass_token'] = '%.4f' % mpt
            d['g'] = '%.4f' % (upp / mpt)
    if emit:
        d['volume_mib_token'] = '%.4f' % (mib / emit)
        d['promos_per_token'] = '%.4f' % (float(promos) / emit)
    return d

LEVEL = {'b1_timer_l2': 2, 'wm_ctl': 2, 'wm_ft': 2, 'wm_ctl2': 2, 'b1b_timer_l3': 3}

def stage_share_of(leg, boot):
    level = LEVEL.get(boot, 1)
    if level < 2:
        return ''
    p = os.path.join(EV, leg + '_engine_slice.log')
    if not os.path.exists(p):
        return ''
    buckets, pending = [], []
    try:
        for line in open(p, errors='replace'):
            line = line.rstrip('\n')
            if line.startswith('[nc-trunk]') or line.startswith('[nc-moe]'):
                pending.append(line)
                continue
            if not line.startswith('[nc-stream]'):
                continue
            kvp = dict(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=(-?[0-9.]+)', line))
            if int(float(kvp.get('chunk_tokens', 0))) == 2:
                pending = []
                continue
            buckets.append((float(kvp.get('chunk_wall_ms', 0.0)), pending))
            pending = []
    except Exception:
        return ''
    per_card = {}
    for wall, rows in buckets:
        cards = set()
        stage = {}
        for row in rows:
            if not row.startswith('[nc-moe]'):
                continue
            d = dict(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=(-?[0-9.]+)', row))
            if 'card' not in d or 'stage_ms' not in d:
                continue
            card = d['card']
            ms = float(d['stage_ms'])
            if ms < 0:
                continue
            cards.add(card)
            stage[card] = stage.get(card, 0.0) + ms
        for card in cards:
            acc = per_card.setdefault(card, [0.0, 0.0])
            acc[0] += stage[card]
            acc[1] += wall
    out = []
    for card in sorted(per_card, key=lambda c: float(c)):
        st, wall = per_card[card]
        if wall <= 0:
            continue
        out.append('c%s_stage_pct=%.3f' % (card, 100.0 * st / wall))
    if not out:
        return ''
    return ' '.join(out) + ' denom=prefill_chunk_walls_only'

def regime_rows():
    import json as _json
    rows = []
    p = os.path.join(EV, 'regime', 'records.json')
    try:
        rec = _json.load(open(p))
    except Exception:
        return rows
    for cyc in rec.get('cycles', []):
        r = {c: '' for c in COLS}
        r['leg'] = 'reg_w4_c%d' % cyc.get('cycle', 0)
        r['boot'] = 'reg_w4'
        r['config'] = CFG['reg_w4']
        r['ctx'] = '393216'
        r['chunk'] = '8192'
        t = (cyc.get('response') or {}).get('timings') or {}
        r['ptok'] = t.get('prompt_n', '')
        r['cached'] = t.get('cache_n', '')
        r['pp_tps'] = t.get('prompt_per_second', '')
        r['tg_tps'] = t.get('predicted_per_second', '')
        r['wall_s'] = cyc.get('wall_s', '')
        mem = cyc.get('memory') or {}
        r['avail_min_mib'] = mem.get('min_avail_mib', '')
        r['engine_vmswap_kb'] = ''
        r['scope_swap_bytes'] = ''
        r['notes'] = 'swap_peak_mib=%s max_rss_mib=%s vram_peak_mib=%s' % (
            mem.get('max_swap_used_mib', ''), mem.get('max_rss_mib', ''), mem.get('max_vram_mib', ''))
        r['leg_kind'] = 'measured regime cycle'
        rows.append(r)
    return rows

def main():
    rows = []
    for leg, boot in LEGS:
        r = row_for(leg, boot)
        r['config'] = CFG.get(boot, '')
        r['chunk'] = CHUNK.get(boot, '')
        if not r.get('S') or r.get('S') == 'unset':
            r['S'] = SVAL.get(boot, '')
        if boot in CTX:
            r['ctx'] = CTX[boot]
        if leg in NOT_MEASURED_NOTE:
            r['notes'] = NOT_MEASURED_NOTE[leg]
        elif not os.path.exists(os.path.join(EV, boot + '_preboot.txt')):
            r['notes'] = 'pending: no preboot file yet'
        dec = decode_of(leg)
        r['nc_decode_rows'] = dec['rows']
        r['g'] = dec['g']
        r['union_per_pass'] = dec['union_per_pass']
        r['misses_pass_token'] = dec['misses_pass_token']
        r['cold_wait_ms'] = dec['cold_wait_ms']
        r['decode_volume_mib_token'] = dec['volume_mib_token']
        r['promos_per_token'] = dec['promos_per_token']
        r['nc_moe_stage_share_pct'] = stage_share_of(leg, boot)
        rows.append(r)
    rows.extend(regime_rows())
    out = os.environ.get('NC_LEGS_TABLE_OUT') or os.path.join(EV, 'legs_table.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(out) as f:
        sys.stdout.write(f.read())
    print('rows=%d cols=%d (first %d are W3 columns, unchanged) -> %s' % (len(rows), len(COLS), W3_COLS, out))

main()
