#!/usr/bin/env python3
"""Print one boot's evidence from an engine log (segments between 'engine started:' lines).

usage: .venv/bin/python bench/fault-va/fv_bootscan.py <elog> [--last N] [--key SUBSTR]

Prints, per boot segment: the argv tail markers (cache dir / slots), the disk park lines, the
restored-from-disk lines, 'disk restore skipped', the judge lines (strata serve: prompt), the
#879 non-finite events with their positions, and the fault lines. Read-only.
"""
import sys, re

def main():
    path = sys.argv[1]
    want = None
    if "--key" in sys.argv:
        want = sys.argv[sys.argv.index("--key") + 1]
    with open(path, "rb") as f:
        text = f.read().decode("utf-8", "replace").replace("\x00", "\n")
    lines = text.splitlines()
    starts = [i for i, l in enumerate(lines) if "engine started:" in l]
    segs = []
    for n, s in enumerate(starts):
        e = starts[n + 1] if n + 1 < len(starts) else len(lines)
        segs.append((s, e))
    for n, (s, e) in enumerate(segs):
        head = lines[s]
        ts = head.split("]")[0].strip("[strata] ") if head.startswith("[strata]") else "?"
        seg = lines[s:e]
        if want and want not in ts and want not in head:
            continue
        print(f"=== boot {n+1} start_line={s+1} at={ts} lines={e-s}")
        for l in seg:
            if "--conversation-cache-dir" in l and "engine started" in l:
                m = re.search(r"--conversation-cache-dir (\S+) --conversation-cache-disk-mib (\d+)", l)
                sl = re.search(r"--conversation-cache-slots (\d+)", l)
                print(f"  argv: cache={m.group(1) if m else '?'} disk_mib={m.group(2) if m else '?'} slots={sl.group(1) if sl else 'ABSENT'}")
        for l in seg:
            if "disk park streamed" in l:
                m = re.search(r"streamed (\d+) tokens idle to (\S+) in ([0-9.]+) ms; (generations=\d+ bytes=\d+ evicted=\d+)", l)
                print(f"  park: {m.group(1)} tok {m.group(2).split('/')[-1]} {m.group(3)}ms {m.group(4)}" if m else f"  park: {l[:160]}")
            elif "parked to disk only" in l:
                print(f"  park-only: {l[l.find('parked to disk only'):][:120]}")
            elif "disk park skipped" in l:
                print(f"  park-skipped: {l[l.find('disk park skipped'):][:140]}")
            elif "tokens from disk" in l and "restored" in l:
                print(f"  RESTORE: {l[l.find('restored'):][:170]}")
            elif "disk restore skipped" in l:
                print(f"  RESTORE-SKIPPED: {l[l.find('disk restore skipped'):][:170]}")
            elif "strata serve: prompt" in l:
                m = re.search(r"prompt (\d+) tokens = (\d+) reused \+ (\d+).*?, (\d+) generated in (\d+) ms \(([0-9.]+) tok/s\)", l)
                print(f"  judge: prompt={m.group(1)} reused={m.group(2)} gen={m.group(4)} tg={m.group(6)}" if m else f"  judge: {l[:170]}")
            elif "non-finite logits (#879) in" in l:
                m = re.search(r"in a (\w+ ?\w*) window at position (\d+)", l)
                print(f"  #879: {m.group(1) if m else '?'} pos={m.group(2) if m else '?'}")
            elif re.search(r"Memory access fault by GPU node-|GPU reset begin|no-retry page fault", l):
                print(f"  FAULT: {l[:200]}")

if __name__ == "__main__":
    main()
