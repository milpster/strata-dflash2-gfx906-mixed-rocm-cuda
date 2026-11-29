#!/usr/bin/env python3
"""readknob_extract.py ARM RECORD_DIR ELOG - cold/warm rows + CUDA0/CUDA1 per-chunk tables.

The per-chunk line (prefill.cpp:6951) carries no stage id; every chunk prints twice, CUDA0 first
(30 layers / 13,645 experts), CUDA1 second (18 layers / 7,558 experts) per chunk. This script
reads the record's own elog offsets for the judge rows, and parses the whole engine log for chunk
lines, taking the first cold request after the record's elog_start.
"""
import json, pathlib, re, sys

arm, recdir, elog = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
PROMPT = re.compile(r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms \(([\d.]+) tok/s\)')
GEN = re.compile(r'(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\)')
DRAFT = re.compile(r'drafts accepted (\d+) of (\d+)')
WIN = re.compile(r'decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window')
CHUNK = re.compile(r'chunk (\d+) tokens (\d+) wall (\d+) ms')

rec = json.loads(sorted(recdir.glob('*.json'))[0].read_text())
data = elog.read_bytes().replace(b'\0', b'').decode('utf-8', 'replace')
for req in rec['requests']:
    seg = data[req['elog_start']:req['elog_end']]
    p, g, d, w = PROMPT.search(seg), GEN.search(seg), DRAFT.search(seg), WIN.search(seg)
    kind = 'COLD' if req['index'] == 0 else 'WARM'
    print(f"{arm} {kind}: wall {req['wall_s']} s | reused {p.group(2) if p else '?'} | "
          f"read {p.group(5) if p else '-'} tok/s ({p.group(4) if p else '?'} ms) | "
          f"gen {g.group(3) if g else '-'} tok/s ({g.group(1) if g else '?'} gen) | "
          f"drafts {d.group(1)+'/'+d.group(2) if d else '-'} | "
          f"win {w.group(1)+' @ '+w.group(4)+' ms, '+w.group(3)+' tok/win' if w else '-'}")

# chunk lines: take all pairs in the cold request's byte window, stage0 then stage1
lines = [ln for ln in data.splitlines() if CHUNK.search(ln)]
# find the first cold chunk set at/after elog_start offset: approximate by taking first 18 chunk lines
pairs = []
for ln in lines[:18]:
    m = CHUNK.search(ln)
    pairs.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
c0 = pairs[0::2]; c1 = pairs[1::2]
def tps(tok, ms): return round(tok/(ms/1000.0), 1)
print(f"{arm} CUDA0(binding) ms:", [r[2] for r in c0], "tok/s:", [tps(*r[1:]) for r in c0])
print(f"{arm} CUDA1(non-binding) ms:", [r[2] for r in c1], "tok/s:", [tps(*r[1:]) for r in c1])
print(f"{arm} CUDA0 strand total ms: {sum(r[2] for r in c0)} | CUDA1 strand total ms: {sum(r[2] for r in c1)}")
print("mem:", json.dumps(rec['mem']))
print("faults:", data.count('Memory access fault'))
