#!/usr/bin/env python3
import json, os, sys

D = sys.argv[1]
os.makedirs(D, exist_ok=True)
PT = 8231
TAG = 'lw4_dec2_8k_1024'

def stream(ct, req, wall):
    return ('[nc-stream] chunk_tokens=%d req_tokens=%d chunk_wall_ms=%.3f batches=1 streamed_experts=1 '
            'cold_experts=0 read_bytes=0 rchar_delta=0 active_read_ms=0 wall_ms=%.3f volume_MiB_per_token=0 '
            'wall_equiv_MiBps=0 active_MiBps=0 read_share_pct=0 router_sync_ms=0 cold_read_ms=0 h2d_copy_ms=0 '
            'gpu_sync_ms=0 cpu_join_ms=0 promo_ms=0 promo_read_ms=0' % (ct, req, wall, wall))

def dec(ct, cold):
    return ('[nc-decode] call_tokens=%d call_wall_ms=20.000 misses=100 misses_per_token=50.000 promotions=1 '
            'cold_experts=0 volume_MiB=2.0000 volume_MiB_per_token=1.0000 rchar_delta=0 union_experts=20 '
            'union_passes=10 miss_tokens=200 union_per_pass=2.000 misses_per_pass_token=0.500 g=4.000 '
            'router_sync_ms=0 cold_read_ms=0 h2d_copy_ms=0 gpu_sync_ms=0 cpu_join_ms=0 promo_ms=0 '
            'promo_read_ms=0 cold_wait_ms=%.3f read_wait_ms=0.000 batches=1' % (ct, cold))

lines = [stream(8229, 8229, 1000.0), stream(2, PT, 10.0), dec(2, 9.000)]
cold = [9.000] + [0.500] * 100 + [1.250] + [0.500] * 199
total_tokens = 2
for i, c in enumerate(cold):
    ct = 2 if i < 299 else 4
    total_tokens += ct
    lines.append(stream(ct, 20 + 2 * i, 10.0))
    lines.append(dec(ct, c))
open(os.path.join(D, 'synthetic_cold.log'), 'w').write('\n'.join(lines) + '\n')
end = os.path.getsize(os.path.join(D, 'synthetic_cold.log'))
open(os.path.join(D, TAG + '_result.txt'), 'w').write('log_off0=0\nlog_off1=%d\n' % end)
json.dump({'prompt_tokens': PT, 'completion_tokens': total_tokens, 'cached_tokens': 0},
          open(os.path.join(D, TAG + '_summary.json'), 'w'))
print('cold-wait fixture written, completion_tokens=%d' % total_tokens)
