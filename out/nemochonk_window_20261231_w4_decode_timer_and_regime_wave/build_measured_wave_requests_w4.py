#!/usr/bin/env python3
import json, os, sys

EV = os.path.dirname(os.path.abspath(__file__))
W2 = '/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2'
W3EV = '/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261230_w3_prefill_measured_wave'
GGUF = '/archive/Downloads/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf'
CHUNKS = '/mnt/srcds/land-nemochonk/merge/out/window_binaries_20261227/nemochonk_regime_chunks.json'
NONCE = 'Window W4 decode timer and regime wave 20261231, leg %s, prebuilt at window preparation, ignore this sentence entirely.'
DEEP_TARGET = 80000

TAGS8 = ['lw4_ref_8k_a', 'lw4_ref_8k_b', 'lw4_ref_8k_c',
         'lw4_t_8k_warm', 'lw4_t_8k_L2', 'lw4_t_8k_L3_warm', 'lw4_t_8k_L3',
         'lw4_wm_ctl_warm', 'lw4_wm_ctl_8k', 'lw4_wm_ft_warm', 'lw4_wm_ft_8k',
         'lw4_wm_ctl2_warm', 'lw4_wm_ctl2_8k']
TAGS16 = ['lw4_ref_16k_a', 'lw4_t_16k_L2']

def load(name):
    return json.load(open(os.path.join(W2, name)))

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

def save(name, d, made, kept):
    p = os.path.join(EV, name)
    if os.path.exists(p):
        kept.append(name)
        return
    json.dump(d, open(p, 'w'))
    made.append(name)

def deep_prompt(target):
    sys.path.insert(0, '/mnt/srcds/land-nemochonk/merge/tools')
    import nemochonk_benchmark_regime as R
    text = json.load(open(CHUNKS))['chunks'][0]['text']
    count = R.load_tokenizer_counter(GGUF, None)
    end = R.exact_span_end(text, 0, target, count)
    if end is None:
        raise SystemExit('exact_span_end returned None for %d tokens' % target)
    sub = text[:end]
    n = count.prompt_tokens([{'role': 'user', 'content': sub}], 'none')
    print('deep prompt: chars=%d counted_prompt_tokens=%d tokenizer=%s' % (len(sub), n, count.source))
    return sub

def main():
    made, kept = [], []
    p8 = load('prompt_8192.json')
    p16 = load('prompt_16384.json')
    p120 = load('prompt_120000.json')
    for t in TAGS8:
        save('leg_%s.json' % t, stamped(p8, t), made, kept)
    for t in TAGS16:
        save('leg_%s.json' % t, stamped(p16, t), made, kept)
    save('leg_lw4_probe_120k.json', stamped(p120, 'lw4_probe_120k'), made, kept)
    for arm, tag in (('dec', 'lw4_dec'), ('dec2', 'lw4_dec2'), ('dec4', 'lw4_dec4')):
        save('leg_%s_8k_1024.json' % tag, stamped(greedy(p8, 1024), '%s_8k_1024' % tag), made, kept)
        save('leg_%s_warm.json' % tag, stamped(p8, '%s_warm' % tag), made, kept)
    p80 = os.path.join(EV, 'leg_lw4_dec_80k_512.json')
    if os.path.exists(p80):
        kept.append('leg_lw4_dec_80k_512.json (80k prompt already built)')
    else:
        deep = {'messages': [{'role': 'user', 'content': deep_prompt(DEEP_TARGET)}]}
        save('leg_lw4_dec_80k_512.json', stamped(greedy(deep, 512), 'lw4_dec_80k_512'), made, kept)
    src80 = os.path.join(W3EV, 'leg_lw3_dec_80k_512.json')
    base80 = json.load(open(src80))
    for tag in ('lw4_dec2_80k_512', 'lw4_dec4_80k_512'):
        name = 'leg_%s.json' % tag
        if os.path.exists(os.path.join(EV, name)):
            kept.append(name)
            continue
        body = {'messages': [{'role': 'user', 'content': base80['messages'][0]['content']}]}
        save(name, stamped(greedy(body, 512), tag), made, kept)
    print('made=%d kept=%d' % (len(made), len(kept)))
    for n in made:
        d = json.load(open(os.path.join(EV, n)))
        print('  new   %-34s chars=%-7d max_tokens=%s' % (n, len(d['messages'][0]['content']), d['max_tokens']))
    for n in kept:
        print('  keep  %s' % n)

main()