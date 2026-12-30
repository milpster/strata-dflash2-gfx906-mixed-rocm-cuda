#!/usr/bin/env python3
import hashlib, json, os, sys

EV = os.path.dirname(os.path.abspath(__file__))

def content_of(tag):
    parts = []
    usage = None
    tim = None
    for line in open(os.path.join(EV, tag + '_stream.txt'), errors='replace'):
        line = line.strip()
        if not line.startswith('data: '):
            continue
        body = line[6:]
        if body == '[DONE]':
            continue
        try:
            d = json.loads(body)
        except Exception:
            continue
        for ch in d.get('choices') or []:
            delta = ch.get('delta') or {}
            for k in ('content', 'reasoning_content'):
                if delta.get(k):
                    parts.append(delta[k])
        if d.get('usage'):
            usage = d['usage']
        if d.get('timings'):
            tim = d['timings']
    return ''.join(parts), usage or {}, tim or {}

def main():
    tags = sys.argv[1:]
    report = []
    for tag in tags:
        text, usage, tim = content_of(tag)
        sha = hashlib.sha256(text.encode()).hexdigest()
        cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        rec = {'tag': tag, 'content_sha256': sha, 'chars': len(text), 'prompt_tokens': usage.get('prompt_tokens'),
               'completion_tokens': usage.get('completion_tokens'), 'cached_tokens': cached,
               'pp_tps': tim.get('prompt_per_second'), 'tg_tps': tim.get('predicted_per_second')}
        with open(os.path.join(EV, tag + '_content_sha.txt'), 'w') as f:
            f.write('tag=%s\ncontent_sha256=%s\nchars=%d\nprompt_tokens=%s\ncompletion_tokens=%s\ncached_tokens=%s\n' %
                    (tag, sha, len(text), usage.get('prompt_tokens'), usage.get('completion_tokens'), cached))
        report.append(rec)
        print('%s sha=%s chars=%d prompt_tokens=%s completion_tokens=%s cached_tokens=%s' %
              (tag, sha[:16], len(text), usage.get('prompt_tokens'), usage.get('completion_tokens'), cached))
        if cached not in (0, '0'):
            print('GATE_FAIL cached_tokens=%s on %s (5.3 asserts 0)' % (cached, tag))
    if len(tags) == 2:
        a, b = tags
        ta, _, _ = content_of(a)
        tb, _, _ = content_of(b)
        same = ta == tb
        print('compare=%s %s_vs_%s' % ('IDENTICAL' if same else 'DIFFERENT', a, b))
        if not same:
            n = min(len(ta), len(tb))
            idx = next((i for i in range(n) if ta[i] != tb[i]), n)
            print('first_difference_char=%d' % idx)
            print('a_context=%r' % ta[max(0, idx - 40):idx + 40])
            print('b_context=%r' % tb[max(0, idx - 40):idx + 40])

main()
