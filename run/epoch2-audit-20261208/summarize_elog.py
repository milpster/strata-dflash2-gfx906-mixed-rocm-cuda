#!/usr/bin/env python3
"""Read-only: summarize an engine elog: boot banners, mount/restore lines, per-request acceptance."""
import re, sys, json

BANNER = re.compile(r'^(.*strata serve.*?(route|tail|banner|starting|serving).*)', re.I)
PROMPT = re.compile(r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, (\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)')
MOUNT  = re.compile(r'(restored from its pair|mounting target-only|cold drafter|draft ring|restored .*pair|warm|checkpoint restored)', re.I)

def main(path):
    with open(path,'rb') as f: raw=f.read()
    lines = raw.replace(b'\0',b'').decode('utf-8','replace').split('\n')
    for i,l in enumerate(lines,1):
        m = PROMPT.search(l)
        if m:
            n,reused,read,readms,gen,genms,tps,acc,tot = m.groups()
            print(f"{i:6d} LEG prompt={n} reused={reused} gen={gen} tps={tps} acc={acc}/{tot}={int(acc)/max(1,int(tot)):.4f}")
            continue
        if MOUNT.search(l) and ('drafter' in l or 'pair' in l or 'draft ring' in l):
            print(f"{i:6d}     MOUNT {l[30:200]}")
            continue
        if re.search(r'(TAIL_SKIP|TAIL SKIP|route.*skip)', l, re.I):
            print(f"{i:6d}     TAIL  {l[30:180]}")
    print(f"--- total lines {len(lines)}")
main(sys.argv[1])
