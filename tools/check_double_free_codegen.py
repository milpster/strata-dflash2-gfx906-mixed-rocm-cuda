#!/usr/bin/env python3
"""check_double_free_codegen.py - catch one buffer being sized-deleted twice in one function.

Why this exists: the round-3 pin aborted 13/13 at engine startup with
'free(): double free detected in tcache 2'; gdb put the aborting operator delete[] in main's
prompt-arming lambda. This tree builds without -g, so machine code is the evidence, and the
signature is: within one function (warm body PLUS its '.cold' sibling, which the compiler puts
the epilogue in), 'operator delete[](void*, size_t)' runs twice with the SAME (begin,end)
operands, the second one behind a 'cmpq $0x0,<begin>' null-test on a slot the first delete
already freed and never nulled. A correct build deletes a grown buffer once on reallocation and
once in the epilogue, with different operands and no such guard.

Usage: check_double_free_codegen.py BINARY [--callee SUB] [-v]
Exit: 0 clean | 1 doubled delete | 2 bad args or function not found.
"""
import argparse, re, subprocess, sys

LBL = re.compile(r'^([0-9a-f]{4,16}) <(.*)>:$')
SRC = re.compile(r'^\s*\S+\s+(.+?),')
SLOT = re.compile(r'(0x[0-9a-f]+)\((?:%rsp|%rbp)\)')


def targets(binary, sub):
    out = subprocess.run(['nm', binary], capture_output=True, text=True).stdout
    return {int(l.split()[0], 16) for l in out.splitlines()
            if len(l.split()) == 3 and sub in l.split()[2]}


def functions(binary):
    obj = subprocess.Popen(['objdump', '-d', '--no-show-raw-insn', binary],
                           stdout=subprocess.PIPE, text=True, errors='replace')
    funcs, name = {}, None
    for line in obj.stdout:
        m = LBL.match(line.rstrip())
        if m:
            name = m.group(2)
            funcs[name] = []
            continue
        if name is not None:
            funcs[name].append(line.rstrip())
    obj.stdout.close()
    return funcs


def operand(ins):
    """The source operand of a two-operand AT&T instruction, normalised."""
    m = SRC.match(ins)
    if not m:
        return None
    return m.group(1).strip()


def deletes(lines):
    """[(addr, begin_operand, end_operand, guarded)] for every sized operator delete[]."""
    out, window = [], []
    for line in lines:
        parts = line.split('\t', 1)
        if len(parts) < 2:
            continue
        ins = parts[1].strip()
        if '_ZdlPvm' in ins and (ins.startswith('call') or ins.startswith('jmp')):
            begin = end = None
            guarded = False
            for prev in reversed(window):
                if prev.startswith(('sub ', 'add ', 'lea ', 'cmpq ', 'test ', 'movq')):
                    if re.match(r"^cmpq\s+\$0x0,", prev):
                        s = SLOT.findall(prev)
                        if s and begin and s[0] in begin:
                            guarded = True
                    continue
                o = operand(prev)
                if o is None:
                    continue
                if prev.rstrip().endswith('%rdi') and begin is None:
                    begin = o
                elif prev.rstrip().endswith('%rsi') and end is None:
                    end = o
                if begin and end and guarded:
                    break
            out.append((line.strip().split(':')[0], begin or '?', end or '?', guarded))
            window = []
            continue
        if ins:
            window.append(ins)
            if len(window) > 16:
                window.pop(0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('binary')
    ap.add_argument('--callee', default='Prefill16set_stage_helper')
    ap.add_argument('-v', '--verbose', action='store_true')
    a = ap.parse_args()

    want = targets(a.binary, a.callee)
    if not want:
        sys.stderr.write('callee %r not found in %s\n' % (a.callee, a.binary))
        return 2
    funcs = functions(a.binary)
    hexes = {format(t, 'x') for t in want}
    roots = [n for n, b in funcs.items()
             if a.callee not in n and any(h in '\n'.join(b) for h in hexes)]
    if not roots:
        sys.stderr.write('no function calls %s\n' % a.callee)
        return 2

    rc = 0
    for root in roots:
        names = [root] + [n for n in funcs if n.startswith(root) and n != root]
        lines = []
        for n in names:
            lines += funcs[n]
        fs = deletes(lines)
        if not fs:
            continue
        print('%s  (+%d split part(s)): %d sized deletes' % (root, len(names) - 1, len(fs)))
        by = {}
        for addr, b, e, g in fs:
            by.setdefault((b, e), []).append((addr, g))
        for pair, sites in sorted(by.items()):
            print('   begin=%-14s end=%-14s  %s' % (
                pair[0], pair[1], ', '.join('0x%s%s' % (s, ' GUARDED' if g else '') for s, g in sites)))
        bad = {p: s for p, s in by.items() if len(s) > 1 and any(g for _, g in s)}
        for p, s in bad.items():
            print('   VERDICT: DOUBLED DELETE of begin=%s end=%s (%d frees, one guarded)'
                  % (p[0], p[1], len(s)))
            rc = 1
        if not bad:
            print('   VERDICT: clean')
    return rc


if __name__ == '__main__':
    sys.exit(main())
