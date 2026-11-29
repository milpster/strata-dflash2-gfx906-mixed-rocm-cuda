#!/usr/bin/env python3
"""decompose.py [WINDOW] [KEYS...] - the cold/warm wall decomposed into its printed terms.

Why (round-3 item A): every round-2 cold wall was prefill + gen + a ~3.3 s disk park + ONE internal
second generation whose prompt is 144,423 tokens. This script prints the terms per request from the
engine log's own lines, so a wall can be judged with and without that event.

Terms, all from the log slice of that request:
  prefill  "serve: prompt N tokens = R reused + X read in MS ms"
  gen      the same line's ", G generated in MS ms"
  park     "conversation cache: disk park streamed ... in MS ms" - ALL of them in the slice.  The
           engine parks one conversation per park line, and a slice can hold two: the request's own
           conversation and the wrap-up continuation's (review 2026-11-29: summing parks[:1] left the
           second in the residual, which is why R2 read 3.44 s there and 0.12 s everywhere else)
  event    a SECOND "serve: prompt 144,423 tokens ..." in the same slice: prefill+gen of it
  residual wall - (prefill + gen + park + event)

Usage: decompose.py [dir] [KEY...]    default dir = coldfill-round2-2026-11-29
"""
import json, pathlib, re, sys

ROOT = pathlib.Path('/mnt/srcds/Strata')
args = [a for a in sys.argv[1:]]
HERE = pathlib.Path(args.pop(0)) if args and '/' in args[0] else ROOT / 'bench/fault-va/out/coldfill-round2-2026-11-29'
KEYS = args or ['O0', 'R0', 'R1', 'R2', 'R3']

P = re.compile(r'serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms[^,]*'
               r', (\d+) generated in ([\d.]+) ms')
PARK = re.compile(r'conversation cache: disk park streamed \d+ tokens idle to \S+ in ([\d.]+) ms')


def seg(key):
    log = HERE / 'logs' / f'{key}.engine.log'
    rec = HERE / 'records' / key / f'{key}-dec144k.json'
    if not (log.exists() and rec.exists()):
        return None
    d = log.read_bytes().replace(b'\0', b'').decode('utf-8', 'replace')
    r = json.loads(rec.read_text())
    return d, r


def rows(key):
    got = seg(key)
    if got is None:
        return []
    d, r = got
    out = []
    for q in r['requests']:
        s = d[q['elog_start']:q['elog_end']]
        prompts = P.findall(s)
        parks = [float(x) for x in PARK.findall(s)]
        if not prompts:
            out.append({'req': q['index'], 'wall': q['wall_s'], 'missing': True})
            continue
        first = prompts[0]
        pre = float(first[3]) / 1000.0
        gen = float(first[5]) / 1000.0
        ev = 0.0
        ev_prompt_tok = 0
        ev_pre = ev_gen = 0.0
        if len(prompts) > 1:
            second = prompts[1]
            ev_prompt_tok = int(second[0])
            ev_pre = float(second[3]) / 1000.0
            ev_gen = float(second[5]) / 1000.0
            ev = ev_pre + ev_gen
        park = sum(parks) / 1000.0
        # the event conversation is parked last, so with two parks the second one is the event's own
        event_park = parks[-1] / 1000.0 if (len(parks) > 1 and len(prompts) > 1) else 0.0
        terms = pre + gen + park + ev
        out.append({'req': q['index'], 'wall': q['wall_s'], 'prefill': pre, 'gen': gen,
                    'park': park, 'event': ev, 'event_prompt': ev_prompt_tok,
                    'event_prefill': ev_pre, 'event_gen': ev_gen, 'event_park': event_park,
                    'event_total': ev + event_park,
                    'residual': round(q['wall_s'] - terms, 3),
                    'wall_no_event': round(q['wall_s'] - ev - event_park, 3),
                    'prompt_tokens': int(first[0]), 'gen_tokens': int(first[4])})
    return out


def main():
    print(f'window {HERE}')
    hdr = ('key req   wall   prefill     gen    park   event  ev_prompt  residual  wall-event  prompt_tok gen_tok')
    print(hdr)
    for k in KEYS:
        for row in rows(k):
            if row.get('missing'):
                print(f'{k:4s} {row["req"]}  no prompt line in the slice (old binary form)')
                continue
            print(f'{k:4s} {row["req"]}  {row["wall"]:7.2f} {row["prefill"]:8.2f} {row["gen"]:7.2f} '
                  f'{row["park"]:6.2f} {row["event"]:6.2f} {row["event_prompt"]:9d} {row["residual"]:8.2f} '
                  f'{row["wall_no_event"]:10.2f} {row["prompt_tokens"]:10d} {row["gen_tokens"]:7d}')
    print()
    print('cold leg, event-free (prefill+gen+park):')
    for k in KEYS:
        rs = rows(k)
        if rs and not rs[0].get('missing'):
            cold = rs[0]
            base = cold['prefill'] + cold['gen'] + cold['park']
            print(f'  {k:4s} wall {cold["wall"]:7.2f}  event {cold["event_total"]:6.2f} '
                  f'({cold["event_prefill"]:.2f} prefill + {cold["event_gen"]:.2f} gen + {cold["event_park"]:.2f} park) '
                  f'event-free {cold["wall_no_event"]:7.2f}  terms-only {base:7.2f}')


if __name__ == '__main__':
    main()
