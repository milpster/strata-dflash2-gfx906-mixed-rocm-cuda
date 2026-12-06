#!/usr/bin/env python3
# stale_headers.py - name objects that predate a header they include (ODR skew detector).
#
# build-906 carries NO depfiles (no *.d, no compiler_depend.*), so Ninja cannot invalidate a
# translation unit when only a header changes: a .cpp untouched by a commit keeps its old
# object while link-mates carry the new one. One binary then holds two layouts of the same
# class - an ODR violation that aborts at a fixed startup point as
# "free(): double free detected in tcache 2", with no double free present in any source line.
#
# It rebuilds the dependency edge by hand: for each header, the sources that textually include
# it, then the objects built from those sources, and flags object_mtime < header_mtime.
#
# Usage: python3 tools/stale_headers.py BUILD_DIR SRC_DIR HEADER [HEADER ...]
import os, sys, glob

if len(sys.argv) < 4:
    print(__doc__)
    sys.exit(2)
build, src = sys.argv[1], sys.argv[2]
headers = sys.argv[3:]

def mt(p):
    try:
        return os.stat(p).st_mtime
    except OSError:
        return None

sources = []
for dp, _dirs, files in os.walk(src):
    for f in files:
        if f.endswith((".cpp", ".cu", ".c", ".hip", ".cc")):
            sources.append(os.path.join(dp, f))
src_text = {}
for s in sources:
    try:
        src_text[s] = open(s, errors="replace").read()
    except OSError:
        src_text[s] = ""

stale = []
for h in headers:
    hm = mt(h)
    if hm is None:
        print("missing header", h); continue
    base = os.path.basename(h)
    users = [s for s in sources if base in src_text.get(s, "")]
    objs = []
    for s in users:
        stem = os.path.basename(s) + ".o"
        objs += glob.glob(os.path.join(build, "**", stem), recursive=True)
    bad = [o for o in objs if (mt(o) or 0) < hm]
    print("%-46s incl=%-3d objs=%-3d stale=%d" % (base, len(users), len(objs), len(bad)))
    for o in bad:
        stale.append((hm - (mt(o) or 0), o, h))

print("")
if not stale:
    print("CLEAN: no object predates a header it includes")
    sys.exit(0)
print("STALE (object compiled before a header it includes):")
for age, o, h in sorted(stale, reverse=True)[:40]:
    print("  %6.0fs  %-64s  <- %s" % (age, o.replace(build + "/", ""), h))
sys.exit(1)
