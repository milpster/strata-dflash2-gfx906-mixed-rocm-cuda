#!/usr/bin/env python3
import sys

def depths(path, want):
    src = open(path, encoding="utf-8", errors="replace").read()
    depth = 0
    i = 0
    n = len(src)
    line = 1
    res = {}
    targets = set(want)
    instr = None
    inblock = False
    inlin = False
    while i < n:
        c = src[i]
        if c == "\n":
            line += 1
            inlin = False
            i += 1
            continue
        if inblock:
            if c == "*" and i + 1 < n and src[i+1] == "/":
                inblock = False
                i += 2
                continue
            i += 1
            continue
        if inlin:
            i += 1
            continue
        if instr:
            if c == "\\":
                i += 2
                continue
            if c == instr:
                instr = None
            i += 1
            continue
        if c == "/" and i + 1 < n and src[i+1] == "/":
            inlin = True
            i += 2
            continue
        if c == "/" and i + 1 < n and src[i+1] == "*":
            inblock = True
            i += 2
            continue
        if c == '"' or c == "'":
            instr = c
            i += 1
            continue
        if c == "{":
            depth += 1
            i += 1
            continue
        if c == "}":
            depth -= 1
            if line in targets:
                res[line] = depth
            i += 1
            continue
        if line in targets and line not in res:
            res[line] = depth
        i += 1
    return res

if __name__ == "__main__":
    p = sys.argv[1]
    want = [int(x) for x in sys.argv[2:]]
    d = depths(p, want)
    for k in want:
        print(k, d.get(k, "EOF"))
