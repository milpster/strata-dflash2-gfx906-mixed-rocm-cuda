#!/usr/bin/env python3
import json, re, sys

def parse_stream(path):
    usage = None
    tim = None
    text = []
    for line in open(path, errors='replace'):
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
        ch = d.get('choices') or [{}]
        delta = ch[0].get('delta') or {}
        for k in ('content', 'reasoning_content'):
            if delta.get(k):
                text.append(delta[k])
        if d.get('usage'):
            usage = d['usage']
        if d.get('timings'):
            tim = d['timings']
    return usage, tim, ''.join(text)

def engine_line(logpath, want_pp):
    best = None
    for line in open(logpath, errors='replace'):
        if '[nc-http]' not in line:
            continue
        m = re.search(r'pp=(\d+) \(([0-9.]+) tok/s\) tg=(\d+) \(([0-9.]+) tok/s\) hit=([0-9.]+)% mtp=([0-9.]+)%', line)
        if m and want_pp and int(m.group(1)) == want_pp:
            best = (int(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4)), float(m.group(5)), line.strip())
    return best

def main():
    tag, ev, logpath = sys.argv[1], sys.argv[2], sys.argv[3]
    usage, tim, text = parse_stream('%s/%s_stream.txt' % (ev, tag))
    res = {}
    for line in open('%s/%s_result.txt' % (ev, tag), errors='replace'):
        if '=' in line:
            k, _, v = line.strip().partition('=')
            res[k] = v
    out = {'tag': tag}
    if usage:
        out['prompt_tokens'] = usage.get('prompt_tokens')
        out['cached_tokens'] = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        out['completion_tokens'] = usage.get('completion_tokens')
    if tim:
        out['prompt_ms'] = tim.get('prompt_ms')
        out['prompt_per_second'] = tim.get('prompt_per_second')
        out['predicted_per_second'] = tim.get('predicted_per_second')
        out['vram_hit_pct'] = tim.get('vram_hit_pct')
        out['predicted_n'] = tim.get('predicted_n')
    el = engine_line(logpath, usage.get('prompt_tokens') if usage else None)
    if el:
        out['engine_line'] = el[5]
        out['engine_pp'] = el[0]
        out['engine_pp_tps'] = el[1]
        out['engine_tg'] = el[2]
        out['engine_tg_tps'] = el[3]
        out['engine_hit_pct'] = el[4]
        out['engine_mtp_pct'] = el[5] if False else None
    for k in ('http', 'ttfb_s', 'wall_s', 'wall_precise_s', 'rchar_delta_b', 'read_bytes_delta_b',
              'memavail_before_mib', 'memavail_after_mib', 'curl_exit'):
        if k in res:
            out[k] = res[k]
    try:
        pt = out.get('prompt_tokens') or 0
        rb = int(res.get('read_bytes_delta_b', 0))
        rc = int(res.get('rchar_delta_b', 0))
        if pt:
            out['mb_per_token_read_bytes'] = round(rb / 1048576.0 / pt, 3)
            out['mb_per_token_rchar'] = round(rc / 1048576.0 / pt, 3)
        secs = float(res.get('wall_precise_s', 0) or 0)
        if secs > 0:
            out['read_rate_mib_s'] = round(rb / 1048576.0 / secs, 1)
            out['rchar_rate_mib_s'] = round(rc / 1048576.0 / secs, 1)
        pm = out.get('prompt_ms')
        if pm:
            out['prefill_wall_s'] = round(float(pm) / 1000.0, 2)
    except Exception:
        pass
    out['reply_head'] = text[:120].replace('\n', ' ')
    print(json.dumps(out, indent=1))
    with open('%s/%s_summary.json' % (ev, tag), 'w') as f:
        json.dump(out, f, indent=1)

main()
