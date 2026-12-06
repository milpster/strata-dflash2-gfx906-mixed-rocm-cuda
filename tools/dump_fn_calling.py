#!/usr/bin/env python3
"""dump_fn_calling.py - disassemble every function that calls or references a symbol.

Why this exists: this tree builds without -g, so addr2line answers "file:?" and gdb shows
"No symbol table info available". When a fault lands in an optimized lambda or an inlined
site, machine code is the only evidence left. Find every function that calls a symbol (or
loads one of the given addresses, e.g. a format string), dump it, then diff two builds to
see exactly what a commit changed at that site.

Usage:
  dump_fn_calling.py BIN --call SYM_SUBSTR [--call SYM_SUBSTR ...] [--ref 0xADDR ...] [-o OUT]
  dump_fn_calling.py BIN --list SYM_SUBSTR
Exit: 0 found | 1 none | 2 bad args.
"""
import argparse, re, subprocess, sys

LBL = re.compile(r'^([0-9a-f]{4,16}) <(.*)>:$')
HEX = re.compile(r'\b[0-9a-f]{4,16}\b')


def symbols(binary):
    out = subprocess.run(['nm', '-n', binary], capture_output=True, text=True).stdout
    syms = []
    for line in out.splitlines():
        f = line.split(None, 2)
        if len(f) == 3 and len(f[0]) >= 8:
            try:
                syms.append((int(f[0], 16), f[2]))
            except ValueError:
                pass
    syms.sort()
    return syms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('binary')
    ap.add_argument('--call', action='append', default=[], help='callee symbol substring')
    ap.add_argument('--ref', action='append', default=[], help='extra address, 0x-hex')
    ap.add_argument('--list', metavar='SUB', help='list symbols matching SUB and exit')
    ap.add_argument('-o', '--out', default='-')
    a = ap.parse_args()

    syms = symbols(a.binary)
    if a.list:
        for addr, n in syms:
            if a.list in n:
                print('%016x %s' % (addr, n))
        return 0

    refs = set()
    for sub in a.call:
        hits = [(addr, n) for addr, n in syms if sub in n]
        if not hits:
            sys.stderr.write('no symbol matching %s\n' % sub)
        for addr, n in hits:
            refs.add(addr)
            sys.stderr.write('  target %016x %s\n' % (addr, n))
    for r in a.ref:
        refs.add(int(r, 16))
    if not refs:
        sys.stderr.write('nothing to look for\n')
        return 2

    want = {format(r, 'x') for r in refs}
    obj = subprocess.Popen(['objdump', '-d', '--no-show-raw-insn', a.binary],
                           stdout=subprocess.PIPE, text=True, errors='replace')
    emit, name, body, hit = [], None, [], False
    for line in obj.stdout:
        m = LBL.match(line.rstrip())
        if m:
            if hit:
                emit.append((name, body))
            name, body, hit = m.group(2), [line], False
            continue
        if name is None:
            continue
        body.append(line)
        tab = line.find('\t')
        if tab < 0:
            continue
        for tok in HEX.findall(line[tab:]):
            if tok in want:
                hit = True
                break
    if hit:
        emit.append((name, body))
    obj.stdout.close()

    fh = sys.stdout if a.out == '-' else open(a.out, 'w')
    for name, body in emit:
        fh.write('\n=== %s\n' % name)
        fh.writelines(body)
    fh.write('\n# matches: %d\n' % len(emit))
    if fh is not sys.stdout:
        fh.close()
    sys.stderr.write('callers/referers found: %d\n' % len(emit))
    return 0 if emit else 1


if __name__ == '__main__':
    sys.exit(main())
