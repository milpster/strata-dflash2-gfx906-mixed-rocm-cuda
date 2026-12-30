#!/usr/bin/env python3
import json, os, sys

D = sys.argv[1]
os.makedirs(D, exist_ok=True)

def stream(tokens, req, wall, card_rows=None):
    return ('verbatim=[nc-stream] chunk_tokens=%d req_tokens=%d chunk_wall_ms=%.3f batches=1 streamed_experts=1 '
            'cold_experts=0 read_bytes=0 rchar_delta=0 active_read_ms=0 wall_ms=%.3f volume_MiB_per_token=0 '
            'wall_equiv_MiBps=0 active_MiBps=0 read_share_pct=0 router_sync_ms=0 cold_read_ms=0 h2d_copy_ms=0 '
            'gpu_sync_ms=0 cpu_join_ms=0 promo_ms=0 promo_read_ms=0 read_pipe_on=0 ring_depth=0 ring_readers=0 '
            'ring_direct=0 ring_repack=0 read_wait_ms=0 reader_read_ms=0 reader_repack_ms=0 read_inflight_max=0 '
            'short_reads=0 pread_fallbacks=0' % (tokens, req, wall, wall))

def row(kind, ct, wall):
    return 'kind=%s chunk_tokens=%d req_tokens=%d chunk_wall_ms=%.3f\n' % (kind, ct, ct, wall)

def dec(ct, g=4.0):
    return ('decode_verbatim=[nc-decode] call_tokens=%d call_wall_ms=1.000 misses=100 misses_per_token=1.000 '
            'promotions=0 cold_experts=0 volume_MiB=2.0000 volume_MiB_per_token=1.0000 rchar_delta=0 '
            'union_experts=10 union_passes=10 miss_tokens=100 union_per_pass=1.000 misses_per_pass_token=1.000 '
            'g=%.4f router_sync_ms=0 cold_read_ms=0 h2d_copy_ms=0 gpu_sync_ms=0 cpu_join_ms=0 promo_ms=0 '
            'promo_read_ms=0 cold_wait_ms=0.500 read_wait_ms=0.000 batches=1\n' % (ct, g))

def write(name, stream_rows, dec_rows, summary):
    p = os.path.join(D, name)
    with open(p, 'w') as f:
        f.write('leg=%s stream_lines=%d decode_lines=%d\n' % (name, len(stream_rows), len(dec_rows)))
        for s in stream_rows:
            f.write(s + '\n')
        for d in dec_rows:
            f.write(d)
    json.dump(summary, open(os.path.join(D, name.replace('_stream_stats.txt', '_summary.json')), 'w'))
    return p

ptok2 = 8231
s = [stream(8229, 8229, 1000.0)]
d = [dec(2)]
s.append(stream(2, ptok2, 10.0))
for i in range(512):
    s.append(stream(2, 20 + 2 * i, 10.0))
    d.append(dec(2))
write('dec2_v2_stream_stats.txt', s, d, {'prompt_tokens': ptok2, 'completion_tokens': 1024, 'cached_tokens': 0})

s2 = [stream(8229, 8229, 1000.0), stream(2, ptok2, 10.0)]
d2 = [dec(2)]
for i in range(300):
    s2.append(stream(2, 20 + 2 * i, 10.0))
    d2.append(dec(2))
s2.append(stream(1, 700, 10.0))
write('dec2_short_stream_stats.txt', s2, d2, {'prompt_tokens': ptok2, 'completion_tokens': 1024, 'cached_tokens': 0})

s3 = [stream(8229, 8229, 1000.0), stream(2, ptok2, 10.0)]
d3 = [dec(2)]
for i in range(300):
    s3.append(stream(2, 20 + 2 * i, 10.0))
    d3.append(dec(2))
d3 = d3[:-1]
write('dec2_unpaired_stream_stats.txt', s3, d3, {'prompt_tokens': ptok2, 'completion_tokens': 1024, 'cached_tokens': 0})

d4 = []
s4 = [stream(8229, 8229, 1000.0), stream(2, ptok2, 10.0)]
d4.append(dec(2))
for i in range(300):
    s4.append(stream(2, 20 + 2 * i, 10.0))
    d4.append(dec(2))
d4[5] = d4[5].replace(' call_tokens=2', ' call_tokens=5')
write('dec2_widecall_stream_stats.txt', s4, d4, {'prompt_tokens': ptok2, 'completion_tokens': 1024, 'cached_tokens': 0})

def trunk(card, trunk_ms, kind='TRUNK', drain=1.0):
    return 'trunk=[nc-trunk] kind=%s card=%d drain_ms=%.3f trunk_ms=%.3f blocks=1 top5=0:1.000\n' % (kind, card, drain, trunk_ms)

def moe(card, layer, stage_ms):
    return ('moe=[nc-moe] kind=MOE card=%d layer=%d stage_ms=%.3f kernel_ms=-1.000 host_gap_ms=-1.000 '
            'groups=1 rows=1 max_g=1 cold=0 peer=0 cpu_groups=0\n' % (card, layer, stage_ms))

def arith(name, prefill_rows, tail_rows):
    p = os.path.join(D, name)
    with open(p, 'w') as f:
        f.write('leg=%s\n' % name)
        for r in prefill_rows + tail_rows:
            f.write(r + '\n')
    return p

prefill = stream(8229, 8229, 1000.0)
tail = stream(2, ptok2, 100.0)
arith('arith_ok_stream_stats.txt',
      [trunk(0, 300.0), trunk(1, 300.0), moe(0, 1, 200.0), moe(1, 1, 200.0), prefill],
      [trunk(0, 30.0), trunk(1, 30.0), moe(0, 1, 20.0), moe(1, 1, 20.0), tail])
arith('arith_over_stream_stats.txt',
      [trunk(0, 300.0), trunk(1, 300.0), moe(0, 1, 200.0), moe(1, 1, 200.0), prefill],
      [trunk(0, 30.0), trunk(1, 30.0), moe(0, 1, 90.0), moe(1, 1, 20.0), tail])
arith('arith_negative_stream_stats.txt',
      [trunk(0, 300.0), trunk(1, 300.0), moe(0, 1, -1.0), moe(1, 1, 200.0), prefill],
      [trunk(0, 30.0), trunk(1, 30.0), moe(0, 1, 20.0), moe(1, 1, 20.0), tail])
arith('arith_drainfail_stream_stats.txt',
      [trunk(0, 300.0), trunk(1, 300.0, kind='DRAIN_FAIL'), moe(0, 1, 200.0), moe(1, 1, 200.0), prefill],
      [trunk(0, 30.0), trunk(1, 30.0), moe(0, 1, 20.0), moe(1, 1, 20.0), tail])
arith('arith_missing_card_stream_stats.txt',
      [trunk(0, 300.0), moe(0, 1, 200.0), moe(1, 1, 200.0), prefill],
      [trunk(0, 30.0), moe(0, 1, 20.0), moe(1, 1, 20.0), tail])
arith('arith_both_cards_sum_stream_stats.txt',
      [trunk(0, 300.0), trunk(1, 300.0), moe(0, 1, 400.0), moe(1, 1, 400.0), prefill],
      [trunk(0, 30.0), trunk(1, 30.0), moe(0, 1, 20.0), moe(1, 1, 20.0), tail])

prefill2 = stream(8229, 8229, 1000.0)
def trunk_noms(card, trunk_ms):
    return 'trunk=[nc-trunk] kind=TRUNK card=%d drain_ms=1.000 blocks=1 top5=0:1.000\n' % card

arith('arith_two_chunks_ok_stream_stats.txt',
      [trunk(0, 300.0), trunk(0, 300.0), trunk(1, 300.0), trunk(1, 300.0),
       moe(0, 1, 100.0), moe(1, 1, 100.0), prefill2],
      [trunk(0, 30.0), trunk(0, 30.0), trunk(1, 30.0), trunk(1, 30.0),
       moe(0, 1, 10.0), moe(1, 1, 10.0), tail])
arith('arith_two_chunks_over_stream_stats.txt',
      [trunk(0, 300.0), trunk(0, 300.0), trunk(1, 300.0), trunk(1, 300.0),
       moe(0, 1, 450.0), moe(1, 1, 450.0), prefill2],
      [trunk(0, 30.0), trunk(1, 30.0), moe(0, 1, 10.0), moe(1, 1, 10.0), tail])
arith('arith_trunk_missing_ms_stream_stats.txt',
      [trunk(0, 300.0), 'trunk=[nc-trunk] kind=TRUNK card=0 drain_ms=1.000 blocks=1 top5=-\n',
       trunk(1, 300.0), moe(0, 1, 200.0), moe(1, 1, 200.0), prefill2],
      [trunk(0, 30.0), trunk(1, 30.0), moe(0, 1, 20.0), moe(1, 1, 20.0), tail])
arith('arith_moe_missing_ms_stream_stats.txt',
      [trunk(0, 300.0), trunk(1, 300.0),
       'moe=[nc-moe] kind=MOE card=0 layer=1 kernel_ms=-1.000 host_gap_ms=-1.000 groups=1 rows=1 max_g=1 cold=0 peer=0 cpu_groups=0\n',
       moe(1, 1, 200.0), prefill2],
      [trunk(0, 30.0), trunk(1, 30.0), moe(0, 1, 20.0), moe(1, 1, 20.0), tail])

d5 = [dec(2), dec(2), dec(2)]
s5 = [stream(8229, 8229, 1000.0), stream(2, ptok2, 10.0)]
for i in range(300):
    s5.append(stream(2, 20 + 2 * i, 10.0))
d5 = [dec(2) for _ in range(301)]
d5[0] = d5[0].replace('cold_wait_ms=0.500', 'cold_wait_ms=9.000')
d5[10] = d5[10].replace('cold_wait_ms=0.500', 'cold_wait_ms=1.250')
write('dec2_coldwait_stream_stats.txt', s5, d5, {'prompt_tokens': ptok2, 'completion_tokens': 600, 'cached_tokens': 0})

d6 = [dec(2) for _ in range(301)]
s6 = [stream(8229, 8229, 1000.0), stream(2, ptok2, 10.0)]
for i in range(300):
    s6.append(stream(2, 20 + 2 * i, 10.0))
write('dec2_nocompl_stream_stats.txt', s6, d6, {'prompt_tokens': ptok2, 'completion_tokens': 0, 'cached_tokens': 0})

print('fixtures written to ' + D)
