#!/usr/bin/env python3
import json, os, sys

D = sys.argv[1]
os.makedirs(D, exist_ok=True)
ptok = 8231
lines = []
lines.append('[nc-stream] chunk_tokens=8229 req_tokens=8229 chunk_wall_ms=1000.000 batches=1 streamed_experts=1 '
             'cold_experts=0 read_bytes=0 rchar_delta=0 active_read_ms=0 wall_ms=1000.000 volume_MiB_per_token=0 '
             'wall_equiv_MiBps=0 active_MiBps=0 read_share_pct=0 router_sync_ms=0 cold_read_ms=0 h2d_copy_ms=0 '
             'gpu_sync_ms=0 cpu_join_ms=0 promo_ms=0 promo_read_ms=0 read_pipe_on=0 ring_depth=0 ring_readers=0 '
             'ring_direct=0 ring_repack=0 read_wait_ms=0 reader_read_ms=0 reader_repack_ms=0 read_inflight_max=0 '
             'short_reads=0 pread_fallbacks=0')
def dec(ct, promos=1, misses=100, miss_tokens=200, union_experts=20, union_passes=10, vol=2.0):
    return ('[nc-decode] call_tokens=%d call_wall_ms=20.000 misses=%d misses_per_token=%.3f promotions=%d '
            'cold_experts=0 volume_MiB=%.4f volume_MiB_per_token=%.4f rchar_delta=0 union_experts=%d '
            'union_passes=%d miss_tokens=%d union_per_pass=%.4f misses_per_pass_token=%.4f g=%.4f '
            'router_sync_ms=0 cold_read_ms=0 h2d_copy_ms=0 gpu_sync_ms=0 cpu_join_ms=0 promo_ms=0 '
            'promo_read_ms=0 cold_wait_ms=0.500 read_wait_ms=0.000 batches=1'
            % (ct, misses, misses / ct, promos, vol, vol / ct, union_experts, union_passes, miss_tokens,
               union_experts / union_passes, misses / miss_tokens, (union_experts / union_passes) / (misses / miss_tokens)))
def stream(ct, req, wall):
    return ('[nc-stream] chunk_tokens=%d req_tokens=%d chunk_wall_ms=%.3f batches=1 streamed_experts=1 '
            'cold_experts=0 read_bytes=0 rchar_delta=0 active_read_ms=0 wall_ms=%.3f volume_MiB_per_token=0 '
            'wall_equiv_MiBps=0 active_MiBps=0 read_share_pct=0 router_sync_ms=0 cold_read_ms=0 h2d_copy_ms=0 '
            'gpu_sync_ms=0 cpu_join_ms=0 promo_ms=0 promo_read_ms=0 read_pipe_on=0 ring_depth=0 ring_readers=0 '
            'ring_direct=0 ring_repack=0 read_wait_ms=0 reader_read_ms=0 reader_repack_ms=0 read_inflight_max=0 '
            'short_reads=0 pread_fallbacks=0' % (ct, req, wall, wall))
lines.append(stream(2, ptok, 10.0))
lines.append(dec(2))
for i in range(256):
    lines.append(stream(2, 20 + 2 * i, 10.0))
    lines.append(dec(2))
open(os.path.join(D, 'synthetic_decode.log'), 'w').write('\n'.join(lines) + '\n')
open(os.path.join(D, 'lw4_dec2_8k_1024_result.txt'), 'w').write('log_off0=0\nlog_off1=%d\n' % os.path.getsize(os.path.join(D, 'synthetic_decode.log')))
json.dump({'prompt_tokens': ptok, 'completion_tokens': 512, 'cached_tokens': 0},
          open(os.path.join(D, 'lw4_dec2_8k_1024_summary.json'), 'w'))
print('synthetic decode log rows=%d' % len(lines))
