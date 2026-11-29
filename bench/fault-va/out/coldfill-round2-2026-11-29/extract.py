#!/usr/bin/env python3
"""extract.py KEY [REF] - one round-2 leg judged on DISK BYTES, per chunk, per strand.

Review 2026-11-29 (decision rule 2): judge disk reads (the miss column), never hit+miss.  That column
is what the first window buried, so it is the primary output here and every comparison is on it.

Also reported, because each is a guard the first window lacked:
  * boot-start page cache (Cached from /proc/meminfo at boot) vs REF, the standing 2 GiB rule;
  * the boot fill line's cap and its lent/ring/blob reservation;
  * the pool dump at any refusal (strata generate: pool at the refusal ...);
  * per-chunk expert counts (the routing fingerprint: the same work must be asked of every leg);
  * the probe's within-boot determinism.

Usage: extract.py R1 R0   (REF defaults to R0)
"""
import json
import os
import pathlib
import re
import sys

ROOT = pathlib.Path('/mnt/srcds/Strata')
# STRATA_WINDOW_DIR lets the same script read another window's artifacts, for a smoke test before the
# legs exist (e.g. the 2026-11-29 window, whose fill line predates the cap terms).
HERE = pathlib.Path(os.environ.get('STRATA_WINDOW_DIR', ROOT / 'bench/fault-va/out/coldfill-round2-2026-11-29'))
REC = HERE / 'records'
LOGS = HERE / 'logs'

PROMPT = re.compile(r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms \(([\d.]+) tok/s\)')
GEN = re.compile(r'(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\)')
DRAFT = re.compile(r'drafts accepted (\d+) of (\d+)')
WIN = re.compile(r'decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window')
CHUNK = re.compile(r'strata prefill timing: chunk (\d+) tokens (\d+) wall (\d+) ms gpu=(\d+)')
SPLIT = re.compile(r'chunk (\d+) gpu=(\d+) MMQ .*? experts (\d+) blobs (\d+) \(([\d.]+) MiB\) \| pool hit (\d+) miss (\d+) this chunk')
# The round-2 binary prints the cap's terms; the 2026-11-29 window's line did not, so keep both forms.
FILL = re.compile(r'STRATA_COLD_FILL=(\d+): streamed set (\d+) pairs.*?cap ([\d.]+) of ([\d.]+) GiB usable \(lent ([\d.]+) \+ ring ([\d.]+) \+ blob ([\d.]+) GiB reserved.*?\); filled (\d+) pairs = ([\d.]+) GiB in ([\d.]+) s')
FILL_OLD = re.compile(r'STRATA_COLD_FILL=(\d+): streamed set (\d+) pairs.*?cap ([\d.]+) of ([\d.]+) GiB usable \(slack.*?\); filled (\d+) pairs = ([\d.]+) GiB in ([\d.]+) s')
POOLDUMP = re.compile(r'pool at the refusal \(([^)]*)\): (.+?) \| .*err=(.*)$')


def load(key):
    p = LOGS / f'{key}.engine.log'
    if not p.exists():
        return None
    return p.read_bytes().replace(b'\0', b'').decode('utf-8', 'replace')


def boot_cache(key):
    """Boot-start page cache in MiB, as the STANDING 2 GiB rule measures it: the driver's own first
    sample (record.mem.cached_start_mib), the same instrument the readknob window used.  run_leg.sh also
    captures /proc/meminfo Cached before the boot; that number is printed beside it because the two
    differ (the driver samples after the model load), and only the driver's is the comparable one."""
    recp = REC / key / f'{key}-dec144k.json'
    if recp.exists():
        mem = json.loads(recp.read_text()).get('mem', {})
        if 'cached_start_mib' in mem:
            return int(mem['cached_start_mib'])
    return None


def meminfo_cached(key):
    p = HERE / 'logs' / f'{key}-boot-cache.txt'
    if p.exists():
        m = re.search(r'Cached:\s*(\d+)\s*kB', p.read_text())
        if m:
            return int(m.group(1)) // 1024
    return None


def chunks_of(data, start=None, end=None):
    seg = data if start is None else data[start:end]
    chunks, splits = {}, {}
    for ln in seg.splitlines():
        m = CHUNK.search(ln)
        if m:
            chunks.setdefault(int(m.group(4)), []).append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
        m = SPLIT.search(ln)
        if m:
            splits.setdefault(int(m.group(2)), []).append(
                (int(m.group(1)), int(m.group(3)), int(m.group(6)), int(m.group(7))))
    return chunks, splits


def report(key, ref=None):
    data = load(key)
    if data is None:
        print(f'== {key}: NO ENGINE LOG')
        return None
    recpath = REC / key / f'{key}-dec144k.json'
    rec = json.loads(recpath.read_text()) if recpath.exists() else None
    out = {'key': key, 'record': bool(rec), 'cuda': {}}
    print(f'== {key}: record {"yes" if rec else "NO (the request did not complete)"}')
    if rec:
        for req in rec['requests']:
            seg = data[req['elog_start']:req['elog_end']]
            p, g, dd, w = PROMPT.search(seg), GEN.search(seg), DRAFT.search(seg), WIN.search(seg)
            kind = 'COLD' if req['index'] == 0 else 'WARM'
            print(f'{key} {kind}: wall {req["wall_s"]} s | prompt {p.group(1) if p else "?"} tok '
                  f'({p.group(5) if p else "-"} tok/s) | gen {g.group(3) if g else "-"} tok/s '
                  f'({g.group(1) if g else "?"} tok) | drafts {dd.group(1)+"/"+dd.group(2) if dd else "-"} '
                  f'| win {w.group(1)+" @ "+w.group(4)+" ms" if w else "-"}')
            if req['index'] == 0:
                out['cold'] = {'wall_s': req['wall_s'], 'gen_tps': float(g.group(3)) if g else None,
                               'read_tps': float(p.group(5)) if p else None}
        cold = rec['requests'][0]
        cseg = data[cold['elog_start']:cold['elog_end']]
        chunks, splits = chunks_of(cseg)
        mem = rec['mem']
        print(f'{key} mem: rss {mem["max_rss_mib"]} | min_avail {mem["min_avail_mib"]} '
              f'| max_swap {mem["max_swap_used_mib"]} MiB | vram {json.dumps(mem["max_vram_mib"])}')
    else:
        chunks, splits = chunks_of(data)
    for gpu in sorted(chunks):
        rows = chunks[gpu]
        tps = [round(r[1] / (r[2] / 1000.0), 1) if r[2] else 0.0 for r in rows]
        print(f'{key} CUDA{gpu}: n={len(rows)} tok/s={tps} strand_ms={sum(r[2] for r in rows)}')
    for gpu in sorted(splits):
        rows = splits[gpu]
        miss = [r[3] for r in rows]
        hit = [r[2] for r in rows]
        experts = [r[1] for r in rows]
        tot = sum(miss)
        out['cuda'][gpu] = {'miss_bytes': tot, 'hit_bytes': sum(hit), 'miss_per_chunk': miss,
                            'experts': experts, 'n': len(rows)}
        print(f'{key} CUDA{gpu}: experts={experts}')
        print(f'{key} CUDA{gpu}: miss/chunk GiB={[round(m / 2**30, 2) for m in miss]}')
        print(f'{key} CUDA{gpu}: DISK total {tot} B = {tot/2**30:.2f} GiB | '
              f'hit {sum(hit)/2**30:.2f} GiB | acquired {(tot+sum(hit))/2**30:.2f} GiB')
    fills = FILL.findall(data)
    olds = FILL_OLD.findall(data)
    if not fills and olds:
        o = olds[-1]
        print(f'{key} fill (pre-term format): cap {o[2]} of {o[3]} GiB usable -> {o[4]} pairs / {o[5]} GiB in {o[6]} s')
        out['fill'] = {'cap_gib': float(o[2]), 'usable_gib': float(o[3]), 'pairs': int(o[4]),
                       'gib': float(o[5]), 'seconds': float(o[6])}
        fills = None
    if fills:
        f = fills[-1]
        out['fill'] = {'cap_gib': float(f[2]), 'usable_gib': float(f[3]), 'lent_gib': float(f[4]),
                       'ring_gib': float(f[5]), 'blob_gib': float(f[6]), 'pairs': int(f[7]),
                       'gib': float(f[8]), 'seconds': float(f[9])}
        print(f'{key} fill: cap {f[2]} of {f[3]} GiB usable (lent {f[4]} + ring {f[5]} + blob {f[6]}) '
              f'-> {f[7]} pairs / {f[8]} GiB in {f[9]} s')
    elif not olds:
        print(f'{key} fill: <off or absent>')
    dumps = [ln for ln in data.splitlines() if 'pool at the refusal' in ln]
    for ln in dumps:
        print(f'{key} POOL DUMP: {ln.split("strata generate: ")[-1]}')
    out['pool_dumps'] = dumps
    bc = boot_cache(key)
    out['boot_cache_mib'] = bc
    mc = meminfo_cached(key)
    if mc is not None:
        print(f'{key} boot cache: {bc} MiB at the driver\'s first sample (the rule\'s instrument); '
              f'/proc/meminfo Cached before the boot {mc} MiB (recorded, not comparable across legs)')
    if bc is not None and ref is not None:
        rdata = load(ref)
        rbc = boot_cache(ref)
        if rbc is not None:
            delta = abs(bc - rbc)
            out['cache_delta_mib'] = delta
            print(f'{key} boot cache: {bc} MiB vs {ref} {rbc} MiB -> delta {delta} MiB '
                  f'({"ADMISSIBLE" if delta <= 2048 else "NOT ADMISSIBLE: > 2 GiB"})')
    no_room = [ln for ln in data.splitlines() if 'no room to copy expert' in ln]
    faults = data.count('Memory access fault')
    print(f'{key} refusals hard={len(no_room)} faults={faults}')
    out['refusals'] = len(no_room)
    out['faults'] = faults
    probe = LOGS / f'{key}-probe.json'
    if probe.exists():
        p = json.loads(probe.read_text())
        print(f'{key} probe: identical={p["identical"]} chars={[r["chars"] for r in p["runs"]]}')
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    key = sys.argv[1]
    ref = sys.argv[2] if len(sys.argv) > 2 else None
    cur = report(key, ref)
    if ref and cur and cur.get('cuda'):
        rdata = load(ref)
        recpath = REC / ref / f'{ref}-dec144k.json'
        if rdata and recpath.exists():
            rrec = json.loads(recpath.read_text())
            c = rrec['requests'][0]
            _, rsplits = chunks_of(rdata, c['elog_start'], c['elog_end'])
            print(f'--- {key} vs {ref}: disk bytes (the judged metric)')
            for gpu in sorted(rsplits):
                rmiss = sum(r[3] for r in rsplits[gpu])
                mine = cur['cuda'].get(gpu, {}).get('miss_bytes')
                if not mine:
                    continue
                pct = 100.0 * (mine - rmiss) / rmiss
                print(f'{key} vs {ref} CUDA{gpu}: {mine/2**30:.2f} vs {rmiss/2**30:.2f} GiB '
                      f'= {pct:+.1f} % {"PASS (<=-25 %)" if pct <= -25 else "below the -25 % bar"}')
                rexp = [r[1] for r in rsplits[gpu]]
                if cur['cuda'][gpu]['experts'] != rexp:
                    print(f'{key} ROUTING MISMATCH CUDA{gpu}: {cur["cuda"][gpu]["experts"]} vs {rexp}')
                else:
                    print(f'{key} routing CUDA{gpu}: identical expert counts per chunk')


if __name__ == '__main__':
    main()
