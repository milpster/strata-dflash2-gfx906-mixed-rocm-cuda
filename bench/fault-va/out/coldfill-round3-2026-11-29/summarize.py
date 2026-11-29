#!/usr/bin/env python3
"""summarize.py - round-3 legs against the round-2 references, one table, from the records + elogs.

Prints, per leg: cold wall, prompt tokens, read ms and tok/s, gen ms and tok/s, acceptance, disk bytes
per strand, boot-cache first sample, and the cold wall decomposed into prefill + gen + park + event (so a
round-3 leg, which has no event, is compared to a round-2 leg that does on the same terms).

Usage: summarize.py            (reads both windows; missing legs are skipped)
"""
import importlib.util, json, pathlib, re, sys

ROOT = pathlib.Path('/mnt/srcds/Strata')
R2 = ROOT / 'bench/fault-va/out/coldfill-round2-2026-11-29'
R3 = ROOT / 'bench/fault-va/out/coldfill-round3-2026-11-29'

spec = importlib.util.spec_from_file_location('ex', R2 / 'extract.py')
ex = importlib.util.module_from_spec(spec)
sys.argv = ['extract.py']
try:
    spec.loader.exec_module(ex)
except SystemExit:
    pass

PROMPT = re.compile(r'serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms \(([\d.]+) tok/s\), '
                    r'(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)')
PARK = re.compile(r'disk park streamed \d+ tokens idle to \S+ in ([\d.]+) ms')
CAP = re.compile(r'cap ([\d.]+) of ([\d.]+) GiB usable')


def leg(window, key):
    rec_p = window / f'records/{key}/{key}-dec144k.json'
    log_p = window / f'logs/{key}.engine.log'
    if not (rec_p.exists() and log_p.exists()):
        return None
    rec = json.loads(rec_p.read_text())
    data = log_p.read_bytes().replace(b'\0', b'').decode('utf-8', 'replace')
    cold = rec['requests'][0]
    seg = data[cold['elog_start']:cold['elog_end']]
    prompts = PROMPT.findall(seg)
    if not prompts:
        return {'key': key, 'wall': cold['wall_s'], 'no_prompt_line': True}
    p = prompts[0]
    park = sum(float(x) for x in PARK.findall(seg)[:1]) / 1000.0
    event = 0.0
    ev_read = ev_gen = 0.0
    if len(prompts) > 1:
        q = prompts[1]
        ev_read = float(q[3]) / 1000.0
        ev_gen = float(q[6]) / 1000.0
        event = ev_read + ev_gen
    chunks, splits = ex.chunks_of(seg)
    disk = {}
    for gpu, rows in splits.items():
        disk[gpu] = sum(r[3] for r in rows) / 2**30
    cap = CAP.search(data)
    out = {'key': key, 'wall': cold['wall_s'], 'warm': rec['requests'][1]['wall_s'],
           'prompt_tokens': int(p[0]), 'read_ms': float(p[3]), 'read_tps': float(p[4]),
           'gen_ms': float(p[6]), 'gen_tps': float(p[7]), 'gen_tokens': int(p[5]),
           'acc': f'{p[8]}/{p[9]}', 'acc_pct': round(int(p[8]) / int(p[9]) * 100, 1),
           'park': park, 'event': event, 'event_read': ev_read, 'event_gen': ev_gen,
           'residual': round(cold['wall_s'] - (float(p[3]) / 1000 + float(p[6]) / 1000 + park + event), 3),
           'wall_no_event': round(cold['wall_s'] - event, 3),
           'disk0': disk.get(0), 'disk1': disk.get(1),
           'cache': rec['mem'].get('cached_start_mib'), 'cap': cap.groups() if cap else None,
           'rss': rec['mem']['max_rss_mib'], 'min_avail': rec['mem']['min_avail_mib'],
           'swap': rec['mem']['max_swap_used_mib']}
    return out


def pct(a, b):
    return None if not a or b is None else round((b - a) / a * 100, 2)


def main():
    rows = []
    for k in ['O0', 'R0', 'R1', 'R2', 'R3']:
        x = leg(R2, k)
        if x:
            rows.append(x)
    for k in ['D', 'R2b', 'R3b', 'R2c', 'R3c']:
        x = leg(R3, k)
        if x:
            rows.append(x)
    hdr = (f'{"leg":4s} {"wall":>7s} {"warm":>6s} {"prompt":>7s} {"read_ms":>9s} {"read_tps":>8s} '
           f'{"gen_ms":>7s} {"gen_tps":>7s} {"acc%":>5s} {"park":>5s} {"event":>6s} {"resid":>6s} '
           f'{"noev_wall":>9s} {"disk0":>7s} {"disk1":>7s} {"cache":>6s} {"cap":>12s}')
    print(hdr)
    for r in rows:
        if r.get('no_prompt_line'):
            print(f'{r["key"]:4s} {r["wall"]:7.2f}  (no prompt line)')
            continue
        cap = f'{r["cap"][0]}/{r["cap"][1]}' if r['cap'] else '-'
        print(f'{r["key"]:4s} {r["wall"]:7.2f} {r["warm"]:6.2f} {r["prompt_tokens"]:7d} {r["read_ms"]:9.0f} '
              f'{r["read_tps"]:8.1f} {r["gen_ms"]:7.0f} {r["gen_tps"]:7.1f} {r["acc_pct"]:5.1f} {r["park"]:5.2f} '
              f'{r["event"]:6.2f} {r["residual"]:6.2f} {r["wall_no_event"]:9.2f} '
              f'{(r["disk0"] or 0):7.2f} {(r["disk1"] or 0):7.2f} {r["cache"]:6d} {cap:>12s}')
    print()
    ref = {r['key']: r for r in rows}
    for rep, base in (('R2c', 'R2'), ('R3c', 'R3'), ('R2b', 'R1'), ('R2b', 'R2'), ('R3b', 'R3')):
        a, b = ref.get(base), ref.get(rep)
        if not a or not b or b.get('no_prompt_line'):
            continue
        print(f'{rep} vs {base}: prefill(:=read time) {pct(a["read_ms"], b["read_ms"])}% / '
              f'rate {pct(a["read_tps"], b["read_tps"])}% | prefill-wall incl. the event re-read '
              f'{pct(a["read_ms"] + 1000 * a["event_read"], b["read_ms"] + 1000 * b["event_read"])}% | '
              f'wall no-event {pct(a["wall_no_event"], b["wall_no_event"])}% | '
              f'disk0 {pct(a["disk0"], b["disk0"])}% disk1 {pct(a["disk1"], b["disk1"])}% | '
              f'gen {pct(a["gen_tps"], b["gen_tps"])}% (accept {a["acc_pct"]} -> {b["acc_pct"]})')


if __name__ == '__main__':
    main()
