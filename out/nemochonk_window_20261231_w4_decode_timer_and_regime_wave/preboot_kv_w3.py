#!/usr/bin/env python3
import re, sys

SPLIT = re.compile(r'\s+(?=[A-Za-z_][A-Za-z0-9_]*=)')


def parse(path):
    d = {}
    try:
        lines = open(path, errors='replace').read().splitlines()
    except Exception:
        return d
    for line in lines:
        for tok in SPLIT.split(line):
            if '=' not in tok:
                continue
            k, _, v = tok.partition('=')
            d[k] = v
    return d


def main():
    if len(sys.argv) < 3:
        sys.stderr.write('usage: preboot_kv_w3.py FILE KEY [KEY...]\n')
        return 2
    d = parse(sys.argv[1])
    if len(sys.argv) == 3:
        sys.stdout.write(d.get(sys.argv[2], ''))
        return 0
    for k in sys.argv[2:]:
        sys.stdout.write('%s=%s\n' % (k, d.get(k, '')))
    return 0


sys.exit(main())