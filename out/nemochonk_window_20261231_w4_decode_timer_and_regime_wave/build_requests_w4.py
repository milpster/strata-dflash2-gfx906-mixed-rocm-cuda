#!/usr/bin/env python3
import json, os

EV = os.path.dirname(os.path.abspath(__file__))
W2 = '/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2'
W3EV = '/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261230_w3_prefill_measured_wave'
DEEP80 = os.path.join(W3EV, 'leg_lw3_dec_80k_512.json')
SRC80 = '/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261228_80k_infill_1024_decode/prompt_80k.json'
NONCE = 'Window W4 decode timer and regime wave 20261231, leg %s, prebuilt at window preparation, ignore this sentence entirely.'

TAGS8 = ['lw4_ref_8k_a', 'lw4_ref_8k_b', 'lw4_ref_8k_c',
         'lw4_t_8k_warm', 'lw4_t_8k_L2', 'lw4_t_8k_L3_warm', 'lw4_t_8k_L3',
         'lw4_dec_warm', 'lw4_dec2_warm', 'lw4_dec4_warm',
         'lw4_wm_ctl_warm', 'lw4_wm_ctl_8k', 'lw4_wm_ft_warm', 'lw4_wm_ft_8k',
         'lw4_wm_ctl2_warm', 'lw4_wm_ctl2_8k']
TAGS16 = ['lw4_ref_16k_a', 'lw4_t_16k_L2']

def load(path):
    return json.load(open(path))

def greedy(d, max_tokens):
    d = json.loads(json.dumps(d))
    d['max_tokens'] = max_tokens
    d['temperature'] = 0
    d['seed'] = 1
    d['stream'] = True
    d['reasoning_effort'] = 'none'
    d['chat_template_kwargs'] = {'enable_thinking': False, 'reasoning_effort': 'none'}
    return d

def stamped(d, tag):
    d = json.loads(json.dumps(d))
    n = NONCE % tag
    if len(n) < 50:
        n = n + ' ' + 'x' * (50 - len(n))
    d['messages'][0]['content'] = n + ' ' + d['messages'][0]['content']
    return d

def save(name, d):
    p = os.path.join(EV, name)
    json.dump(d, open(p, 'w'))
    return p

def main():
    p8 = load(os.path.join(W2, 'prompt_8192.json'))
    p16 = load(os.path.join(W2, 'prompt_16384.json'))
    p120 = load(os.path.join(W2, 'prompt_120000.json'))
    made = []
    for t in TAGS8:
        if t in ('lw4_dec_8k_1024', 'lw4_dec2_8k_1024', 'lw4_dec4_8k_1024'):
            continue
        made.append(save('leg_%s.json' % t, stamped(p8, t)))
    for t in TAGS16:
        made.append(save('leg_%s.json' % t, stamped(p16, t)))
    made.append(save('leg_lw4_probe_120k.json', stamped(p120, 'lw4_probe_120k')))
    made.append(save('leg_lw4_dec_8k_1024.json', stamped(greedy(p8, 1024), 'lw4_dec_8k_1024')))
    made.append(save('leg_lw4_dec2_8k_1024.json', stamped(greedy(p8, 1024), 'lw4_dec2_8k_1024')))
    made.append(save('leg_lw4_dec4_8k_1024.json', stamped(greedy(p8, 1024), 'lw4_dec4_8k_1024')))
    for src, name, tag in ((SRC80, 'leg_lw4_dec_80k_512.json', 'lw4_dec_80k_512'),
                           (DEEP80, 'leg_lw4_dec2_80k_512.json', 'lw4_dec2_80k_512'),
                           (DEEP80, 'leg_lw4_dec4_80k_512.json', 'lw4_dec4_80k_512')):
        base = load(src)
        made.append(save(name, stamped(greedy(base, 512), tag)))
    for p in made:
        d = json.load(open(p))
        print('%-34s chars=%-7d max_tokens=%s' % (os.path.basename(p), len(d['messages'][0]['content']), d['max_tokens']))

main()