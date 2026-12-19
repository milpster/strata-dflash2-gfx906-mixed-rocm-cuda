#!/usr/bin/env python3
import json,sys
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
print("A sha_expected:", sys.argv[3] if len(sys.argv)>3 else "")
print("args diff:")
A=a.get("args",[]); B=b.get("args",[])
sa=set(zip(A[::2],A[1::2])) if len(A)%2==0 else set()
# simpler: compare as sequences of tokens
import difflib
for l in difflib.unified_diff(A,B,lineterm='',n=0):
    if l.startswith(('+','-')) and not l.startswith(('+++','---')): print("  ARG",l)
print("env diff:")
ea=a.get("env",{}); eb=b.get("env",{})
for k in sorted(set(ea)|set(eb)):
    if ea.get(k)!=eb.get(k): print(f"  ENV {k}: {ea.get(k)!r} -> {eb.get(k)!r}")
print("top-level diff (scalars):")
for k in sorted(set(a)|set(b)):
    if k in ("args","env"): continue
    if a.get(k)!=b.get(k): print(f"  TOP {k}: {a.get(k)!r} -> {b.get(k)!r}")
