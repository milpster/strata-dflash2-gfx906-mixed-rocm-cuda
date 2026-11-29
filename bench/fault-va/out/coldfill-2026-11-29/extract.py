#!/usr/bin/env python3
"""extract.py KEY - one cold-fill leg's judge rows, both per-chunk strands (gpu=%d labeled),
the per-chunk hit/miss split, and the correctness evidence (refusals, faults, text sha).

The per-chunk line in this build prints gpu=%d from m.device (prefill.cpp:7174, :7186), so the
strands are READ, not inferred from print order. Reads only the record's own elog offsets for the
judge rows; the chunk machinery lines are taken from the whole log with a per-chunk index.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path('/mnt/srcds/Strata')
REC = ROOT / 'bench/fault-va/out/coldfill-2026-11-29/records'
LOGS = ROOT / 'bench/fault-va/out/coldfill-2026-11-29/logs'

PROMPT = re.compile(r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms \(([\d.]+) tok/s\)')
GEN = re.compile(r'(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\)')
DRAFT = re.compile(r'drafts accepted (\d+) of (\d+)')
WIN = re.compile(r'decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window')
CHUNK = re.compile(r'strata prefill timing: chunk (\d+) tokens (\d+) wall (\d+) ms gpu=(\d+)')
SPLIT = re.compile(r'chunk (\d+) gpu=(\d+) MMQ .*? experts (\d+) blobs (\d+) \(([\d.]+) MiB\) \| pool hit (\d+) miss (\d+) this chunk')


def main():
    key = sys.argv[1]
    elog = LOGS / f'{key}.engine.log'
    data = elog.read_bytes().replace(b'\0', b'').decode('utf-8', 'replace')
    recpath = REC / key / f'{key}-dec144k.json'
    rec = json.loads(recpath.read_text()) if recpath.exists() else None
    if rec is None:
        # A leg whose request failed has no record: the prefill evidence is still in the log, and on a
        # cold-fill arm the split IS the attribution instrument.  No judge rows, no warm row.
        print(f'== {key}: NO RECORD (the request failed); prefill evidence only')
        chunks, splits = {}, {}
        for ln in data.splitlines():
            m = CHUNK.search(ln)
            if m:
                chunks.setdefault(int(m.group(4)), []).append(
                    (int(m.group(1)), int(m.group(2)), int(m.group(3))))
            m = SPLIT.search(ln)
            if m:
                splits.setdefault(int(m.group(2)), []).append(
                    (int(m.group(1)), int(m.group(3)), int(m.group(6)), int(m.group(7))))
        for gpu in sorted(chunks):
            rows = chunks[gpu]
            tps = [round(r[1] / (r[2] / 1000.0), 1) if r[2] else 0.0 for r in rows]
            hit = sum(r[2] for r in splits.get(gpu, []))
            miss = sum(r[3] for r in splits.get(gpu, []))
            print(f'{key} CUDA{gpu}: n={len(rows)} tok/s={tps} strand_ms={sum(r[2] for r in rows)}')
            print(f'{key} CUDA{gpu} split: per-chunk hit={[r[2] for r in splits.get(gpu, [])]} '
                  f'miss={[r[3] for r in splits.get(gpu, [])]}')
            print(f'{key} CUDA{gpu} split: hit_bytes={hit} miss_bytes={miss} '
                  f'(GiB {hit/2**30:.2f}/{miss/2**30:.2f})')
        fill = [ln for ln in data.splitlines() if 'STRATA_COLD_FILL=' in ln]
        print(f'{key} fill: {fill[-1] if fill else "<none>"}')
        no_room = [ln for ln in data.splitlines() if 'no room to copy expert' in ln]
        print(f'{key} refusals hard={len(no_room)} faults={data.count("Memory access fault")}')
        print(f'{key} exit_error: {[ln for ln in data.splitlines() if "channel closed" in ln][:1]}')
        return
    print(f'== {key}: engine {rec["engine_sha256"][:16]} exe {rec["engine_exe"]}')
    print(f'== {key}: prompt {rec["prompt_sha256"][:16]} max_tokens {rec["max_tokens"]}')
    for req in rec['requests']:
        seg = data[req['elog_start']:req['elog_end']]
        p, g, d, w = PROMPT.search(seg), GEN.search(seg), DRAFT.search(seg), WIN.search(seg)
        kind = 'COLD' if req['index'] == 0 else 'WARM'
        print(f'{key} {kind}: wall {req["wall_s"]} s | prompt {p.group(1) if p else "?"} tok = '
              f'{p.group(2) if p else "?"} reused + {p.group(3) if p else "?"} read '
              f'({p.group(5) if p else "-"} tok/s) | gen {g.group(3) if g else "-"} tok/s '
              f'({g.group(1) if g else "?"} tok) | drafts {d.group(1)+"/"+d.group(2) if d else "-"} | '
              f'win {w.group(1)+" @ "+w.group(4)+" ms/window" if w else "-"} | '
              f'sha {req["response_sha256"][:16]}')
    # chunk lines: the cold request's slice only (16,384-token chunks; 9 chunks, 2 strands)
    cold = rec['requests'][0]
    cseg = data[cold['elog_start']:cold['elog_end']]
    chunks = {}
    splits = {}
    for ln in cseg.splitlines():
        m = CHUNK.search(ln)
        if m:
            chunks.setdefault(int(m.group(4)), []).append(
                (int(m.group(1)), int(m.group(2)), int(m.group(3))))
        m = SPLIT.search(ln)
        if m:
            splits.setdefault(int(m.group(2)), []).append(
                (int(m.group(1)), int(m.group(3)), int(m.group(6)), int(m.group(7))))
    for gpu in sorted(chunks):
        rows = chunks[gpu]
        tot = sum(r[2] for r in rows)
        tps = [round(r[1] / (r[2] / 1000.0), 1) if r[2] else 0.0 for r in rows]
        print(f'{key} CUDA{gpu}: n={len(rows)} tok/s={tps} strand_ms={tot}')
    for gpu in sorted(splits):
        rows = splits[gpu]
        hit = sum(r[2] for r in rows)
        miss = sum(r[3] for r in rows)
        experts = [r[1] for r in rows]
        hits = [r[2] for r in rows]
        misses = [r[3] for r in rows]
        print(f'{key} CUDA{gpu} split: chunks={len(rows)} experts={experts}')
        print(f'{key} CUDA{gpu} split: hit_bytes={hit} miss_bytes={miss} '
              f'(GiB {hit/2**30:.2f}/{miss/2**30:.2f})')
        print(f'{key} CUDA{gpu} split: per-chunk hit={hits} miss={misses}')
    refusals = [ln for ln in data.splitlines() if 'managed pool:' in ln and ' ref' in ln]
    no_room = [ln for ln in data.splitlines() if 'no room to copy expert' in ln]
    faults = data.count('Memory access fault')
    fill = [ln for ln in data.splitlines() if 'STRATA_COLD_FILL=' in ln]
    print(f'{key} fill: {fill[-1] if fill else "<none: fill off>"}')
    print(f'{key} refusals: rate-limited={len(refusals)} hard={len(no_room)} faults={faults}')
    mem = rec['mem']
    print(f'{key} mem: rss {mem["max_rss_mib"]} MiB | min_avail {mem["min_avail_mib"]} MiB | '
          f'max_swap {mem["max_swap_used_mib"]} MiB | vram {json.dumps(mem["max_vram_mib"])} | '
          f'cached {mem["cached_start_mib"]}->{mem["cached_end_mib"]} MiB')
    text = LOGS / f'{key}-dec144k-text.json'
    if text.exists():
        t = json.loads(text.read_text())
        for r in t['requests']:
            body = r['text']
            print(f'{key} text[{r["index"]}]: {r["chars"]} chars from {r["content_from"]} '
                  f'sha {r["response_sha256"][:16]} | head {body[:90]!r}')
    probe = LOGS / f'{key}-probe.json'
    if probe.exists():
        p = json.loads(probe.read_text())
        print(f'{key} probe: identical={p["identical"]} chars={[r["chars"] for r in p["runs"]]} '
              f'sha={[r["sha256"][:12] for r in p["runs"]]}')
    print(f'{key} faults_total: {faults}')


if __name__ == '__main__':
    main()
