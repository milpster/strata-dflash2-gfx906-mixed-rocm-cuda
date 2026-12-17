#!/usr/bin/env python3
"""Check 1: journal append-only integrity for record-correction commit 39dd7708cb.
Read-only. Compares working-tree file against pre-commit blob 39dd7708cb~1."""
import hashlib, re, subprocess
from collections import Counter

REPO = "/mnt/srcds/Strata"
REL = "bench/fault-va/out/live-racedraw-20261204/JOURNAL-live-racedraw-20261204.md"
OLD = "39dd7708cb~1"
NL = b"\n"

def blob(rev, rel):
    return subprocess.run(["git", "-C", REPO, "show", f"{rev}:{rel}"],
                          capture_output=True, check=True).stdout

old = blob(OLD, REL)
new = open(REPO + "/" + REL, "rb").read()

print(f"old bytes {len(old)}  new bytes {len(new)}  delta {len(new)-len(old)}")
print(f"old sha256 {hashlib.sha256(old).hexdigest()}")
print(f"new sha256 {hashlib.sha256(new).hexdigest()}")
print(f"old is exact byte prefix of new: {new.startswith(old)}")
old_nl = old.endswith(NL)
new_nl = new.endswith(NL)
print(f"old ends 0x0a: {old_nl}   new ends 0x0a: {new_nl}")

added = new[len(old):] if new.startswith(old) else b""
print(f"---- added region ({len(added)} bytes) ----")
print(repr(added))
lines = added.split(NL)
print(f"added region splits into {len(lines)} segments (last empty iff trailing newline)")
print("first added segment equals old last line:", lines[0] == old.rsplit(NL, 1)[-1])

hdr = re.compile(rb"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}) - ")
heads = [l for l in lines[1:] if hdr.match(l)]
print("new entry headers in added region:", [h.decode()[:40] for h in heads])
print("non-header added segments:", [l.decode()[:60] for l in lines[1:] if l and not hdr.match(l)])

for i, l in enumerate(lines[1:], 1):
    if l:
        print(f"  seg{i}: len={len(l)} head={l[:28].decode(errors='replace')!r} tail={l[-12:].decode(errors='replace')!r}")

text = new.decode()
allh = re.findall(r"^(\d{4}-\d{2}-\d{2} [0-9:]+x?|\d{4}-\d{2}-\d{2} \d{2}:\d{2}) - ", text, re.M)
print("total headers in file:", len(allh))
c = Counter(h[11:] for h in allh)
print("header time-field shapes:", c.most_common(12))
print("headers with literal 'x':", [h for h in allh if "x" in h])
print("headers not HH:MM exactly:", [h for h in allh if not re.fullmatch(r"\d{2}:\d{2}", h[11:])])
