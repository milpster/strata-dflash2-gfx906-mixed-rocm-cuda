#!/usr/bin/env python3
import json, os, sys

D = sys.argv[1]
os.makedirs(D, exist_ok=True)
PT = 8231

def stream(ct, req, wall):
    return ('[nc-stream] chunk_tokens=%d req_tokens=%d chunk_wall_ms=%.3f batches=1 streamed_experts=1 '
            'cold_experts=0 read_bytes=0 rchar_delta=0 active_read_ms=0 wall_ms=%.3f volume_MiB_per_token=0 '
            'wall_equiv_MiBps=0 active_MiBps=0 read_share_pct=0 router_sync_ms=0 cold_read_ms=0 h2d_copy_ms=0 '
            'gpu_sync_ms=0 cpu_join_ms=0 promo_ms=0 promo_read_ms=0' % (ct, req, wall, wall))

def trunk(card, ms):
    return '[nc-trunk] kind=TRUNK card=%d drain_ms=0.700 trunk_ms=%.3f blocks=4 top5=1:1.000' % (card, ms)

def moe(card, layer, ms):
    return ('[nc-moe] kind=MOE card=%d layer=%d stage_ms=%.3f kernel_ms=-1.000 host_gap_ms=-1.000 '
            'groups=1 rows=256 max_g=1 cold=0 peer=0 cpu_groups=0' % (card, layer, ms))

def call(ct, req, wall, chunks, trunk_ms, stage_ms):
    rows = []
    for _ in range(chunks):
        for card in (0, 1):
            rows.append(trunk(card, trunk_ms))
        for card in (0, 1):
            for layer in range(3):
                rows.append(moe(card, layer, stage_ms / 3.0))
    rows.append(stream(ct, req, wall))
    return rows

def leg(tag, plan):
    lines = []
    for step in plan:
        lines.extend(call(*step))
    open(os.path.join(D, tag + '_engine_source.log'), 'w').write('\n'.join(lines) + '\n')
    end = os.path.getsize(os.path.join(D, tag + '_engine_source.log'))
    open(os.path.join(D, tag + '_result.txt'), 'w').write('log_off0=0\nlog_off1=%d\n' % end)
    json.dump({'prompt_tokens': PT, 'completion_tokens': 0, 'cached_tokens': 0},
              open(os.path.join(D, tag + '_summary.json'), 'w'))

leg('lw4_arith_l2_8k', [
    (8229, PT - 2, 900.0, 2, 20.0, 15.0),
    (2, PT, 4.0, 1, 0.4, 0.3),
])
leg('lw4_arith_l2_16k', [
    (16419, 16419, 1400.0, 3, 21.0, 16.0),
    (2, 16421, 4.0, 1, 0.4, 0.3),
])
leg('lw4_arith_l2_over', [
    (8229, PT - 2, 100.0, 2, 40.0, 30.0),
    (2, PT, 4.0, 1, 0.4, 0.3),
])
def mutate(src, tag, fn):
    rows = open(os.path.join(D, src + '_engine_source.log')).read().splitlines()
    rows = fn(rows)
    open(os.path.join(D, tag + '_engine_source.log'), 'w').write('\n'.join(rows) + '\n')
    end = os.path.getsize(os.path.join(D, tag + '_engine_source.log'))
    open(os.path.join(D, tag + '_result.txt'), 'w').write('log_off0=0\nlog_off1=%d\n' % end)
    json.dump({'prompt_tokens': PT, 'completion_tokens': 0, 'cached_tokens': 0},
              open(os.path.join(D, tag + '_summary.json'), 'w'))

def drop_trunk_ms(rows):
    for i, r in enumerate(rows):
        if r.startswith('[nc-trunk]') and 'card=0' in r:
            rows[i] = ' '.join(x for x in r.split(' ') if not x.startswith('trunk_ms='))
            break
    return rows

def drain_fail(rows):
    for i, r in enumerate(rows):
        if r.startswith('[nc-trunk]') and 'card=1' in r:
            rows[i] = '[nc-trunk] kind=DRAIN_FAIL card=1 drain_ms=1.000 err=unspecified launch failure'
            break
    return rows

mutate('lw4_arith_l2_8k', 'lw4_arith_l2_trunk_missing_ms', drop_trunk_ms)
mutate('lw4_arith_l2_8k', 'lw4_arith_l2_drainfail', drain_fail)
print('level-2 source logs written to ' + D)
