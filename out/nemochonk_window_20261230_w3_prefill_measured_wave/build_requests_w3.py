#!/usr/bin/env python3
import json, os

EV = os.path.dirname(os.path.abspath(__file__))
SRC = '/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2'
NONCE = 'Window W3 prefill measured wave 20261230, leg %s, prebuilt at window preparation, ignore this sentence entirely.'

def load(name):
    return json.load(open(os.path.join(SRC, name)))

def save(name, d):
    p = os.path.join(EV, name)
    json.dump(d, open(p, 'w'))
    return p

def stamped(d, tag):
    d = json.loads(json.dumps(d))
    nonce = NONCE % tag
    if len(nonce) < 50:
        nonce = nonce + ' ' + 'x' * (50 - len(nonce))
    d['messages'][0]['content'] = nonce + ' ' + d['messages'][0]['content']
    return d

def greedy(d, max_tokens):
    d = json.loads(json.dumps(d))
    d['max_tokens'] = max_tokens
    d['temperature'] = 0
    d['seed'] = 1
    d['stream'] = True
    d['reasoning_effort'] = 'none'
    d['chat_template_kwargs'] = {'enable_thinking': False, 'reasoning_effort': 'none'}
    return d

def main():
    p8, p16, p120 = load('prompt_8192.json'), load('prompt_16384.json'), load('prompt_120000.json')
    made = []
    legs8 = ['lw3_ref_8k_a', 'lw3_ref_8k_b', 'lw3_t_8k_L2', 'lw3_t_8k_L3', 'lw3_r_8k_off', 'lw3_r_8k_on',
             'lw3_w_8k_g16', 'lw3_d_8k_512', 'lw3_f16_8k_off', 'lw3_f16_8k_on', 'lw3_l1_recheck_8k']
    legs16 = ['lw3_ref_16k_a', 'lw3_t_16k_L2', 'lw3_r_16k_off1', 'lw3_r_16k_on1', 'lw3_r_16k_off2',
              'lw3_r_16k_on2', 'lw3_r_norepack_16k', 'lw3_w_16k_g16', 'lw3_d_16k_512',
              'lw3_f16_16k_off1', 'lw3_f16_16k_on1', 'lw3_f16_16k_on2', 'lw3_f16_16k_off2']
    for tag in legs8:
        base = greedy(p8, 512) if tag.endswith('_512') else p8
        made.append(save('leg_%s.json' % tag, stamped(base, tag)))
    for tag in legs16:
        base = greedy(p16, 512) if tag.endswith('_512') else p16
        made.append(save('leg_%s.json' % tag, stamped(base, tag)))
    made.append(save('leg_lw3_probe_120k.json', stamped(p120, 'lw3_probe_120k')))
    made.append(save('req_throwaway_w3.json', stamped(p8, 'throwaway_w3')))
    made.append(save('req_throwaway_w3_b.json', stamped(p8, 'throwaway_w3_b')))
    for p in made:
        d = json.load(open(p))
        print(os.path.basename(p), 'chars', len(d['messages'][0]['content']), 'max_tokens', d['max_tokens'])

main()