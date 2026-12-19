#!/usr/bin/env python3
"""Read-only verification of the remedy commits 3e4d511532 / 0191ae56eb / f44ede214f.
Checks: comment-only launcher edits, unchanged line counts, journal+report append-only
prefixes across the three commits, trailing 0x0a, no NUL/CR in added bytes, committed md5s,
and that EXPECTED_ENGINE_SHA256 is identical in parent/commit/HEAD blobs."""
import hashlib, subprocess, difflib

REPO = "/mnt/srcds/Strata"
A = "launch-prod-anchorfix-k1-parkgain60k-ram2048-armed-20261209.sh"
B = "launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh"
J = "bench/fault-va/out/live-racedraw-20261204/JOURNAL-live-racedraw-20261204.md"
R = "bench/fault-va/out/operator-report-20261207-autonomous-window.md"
NL = b"\n"; NUL = b"\x00"; CR = b"\r"

def blob(rev, rel):
    return subprocess.run(["git","-C",REPO,"show",f"{rev}:{rel}"],capture_output=True,check=True).stdout

def lines(b):
    return b.decode().splitlines()

print("== 3e4d511532 comment-only ==")
for rel in (A,B):
    old, new = lines(blob("3e4d511532^",rel)), lines(blob("3e4d511532",rel))
    changed = [l for l in difflib.ndiff(old,new) if l[:2] in ("- ","+ ")]
    noncomment = [l for l in changed if not l[2:].lstrip().startswith("#")]
    print(rel + ": lines %d->%d, changed %d, non-comment %d" % (len(old),len(new),len(changed),len(noncomment)))
    print("  md5 committed %s  parent %s" % (hashlib.md5(blob("3e4d511532",rel)).hexdigest(), hashlib.md5(blob("3e4d511532^",rel)).hexdigest()))

print("== EXPECTED_ENGINE_SHA256 across blobs ==")
for rev in ("3e4d511532^","3e4d511532","HEAD"):
    for l in lines(blob(rev,A)):
        if l.startswith("EXPECTED_ENGINE_SHA256="):
            print("  %s: %s" % (rev,l))

print("== append-only journal ==")
base = blob("63d6d6db6c",J); j1 = blob("0191ae56eb",J); j2 = blob("f44ede214f",J)
for name,a,b in (("63d6d6db6c->0191ae56eb",base,j1),("0191ae56eb->f44ede214f",j1,j2)):
    add = b[len(a):]
    print("  %s: prefix_ok=%s delta=%dB lines=%d nul=%d cr=%d end0a=%s" % (
        name, b.startswith(a), len(add), add.count(NL), add.count(NUL), add.count(CR), b.endswith(NL)))
print("  sizes %d %d %d; sha256_0191=%s" % (len(base),len(j1),len(j2),hashlib.sha256(j1).hexdigest()[:16]))

print("== append-only report ==")
r0 = blob("0191ae56eb^",R); r1 = blob("0191ae56eb",R)
add = r1[len(r0):]
print("  prefix_ok=%s delta=%dB nul=%d cr=%d end0a=%s" % (r1.startswith(r0), len(add), add.count(NUL), add.count(CR), r1.endswith(NL)))
