#!/usr/bin/env python3
# epoch2 elog marker extractor: prints boot/helper/drafter/fill/verify markers, NUL-stripped
import re, sys, collections

def load(p):
    b = open(p,'rb').read().replace(b'\x00', b'')
    return b.decode('utf-8','replace').splitlines()

def norm(line):
    s = line
    s = re.sub(r'^\s*\[?\d{2}:\d{2}:\d{2}(\.\d+)?\]?\s*', '', s)
    s = re.sub(r'\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(\.\d+)?\b', '<TS>', s)
    s = re.sub(r'\b(pid|PID)[ =:]?\d+\b', 'pid=#', s)
    s = re.sub(r'\b\d+\.\d{2,}\s*(s|ms|GiB|MiB|GB|MB|B/s|tok/s)\b', lambda m: '# '+m.group(1), s)
    s = re.sub(r'\b\d{4,}\b', '#', s)
    return s.strip()

def markers(lines, pat):
    out=[]
    for i,l in enumerate(lines):
        if re.search(pat, l):
            out.append((i+1, l.rstrip()))
    return out

if __name__ == '__main__':
    p = sys.argv[1]
    pat = sys.argv[2] if len(sys.argv)>2 else r'streamed|filled|drafter|draft|helper|slots|fill|verify|accept|suffix|window|tokens =|free|reserve|spec|tier|cold'
    ls = load(p)
    print(f"# {p}  lines={len(ls)}")
    for ln, l in markers(ls, pat)[:400]:
        print(f"{ln}: {l[:240]}")
