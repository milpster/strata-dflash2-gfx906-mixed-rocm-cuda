#!/usr/bin/env python3
"""Check 3: launcher edit f240f40250 is comment-only and behaviourally inert.
Diffs the pre-commit blob against HEAD with comment and blank lines stripped."""
import subprocess, hashlib, re, difflib

REPO = "/mnt/srcds/Strata"
REL = "launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh"

def blob(rev):
    return subprocess.run(["git", "-C", REPO, "show", f"{rev}:{REL}"],
                          capture_output=True, check=True).stdout

old = blob("f240f40250~1")
new = open(REPO + "/" + REL, "rb").read()

def strip(b):
    out = []
    for ln in b.decode().splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        out.append(ln)
    return out

so, sn = strip(old), strip(new)
print(f"raw bytes old {len(old)} new {len(new)}  equal={old == new}")
print(f"raw lines old {len(old.splitlines())} new {len(new.splitlines())}")
print(f"code lines old {len(so)} new {len(sn)}  identical={so == sn}")
print(f"md5 old {hashlib.md5(old).hexdigest()}  new {hashlib.md5(new).hexdigest()}")
if so != sn:
    for l in difflib.unified_diff(so, sn, "old-code", "new-code", lineterm="", n=1):
        print(l)

# shebang/executable structure: command tokens of code lines
def toks(lines):
    return [l.split()[0] if l.split() else "" for l in lines]
print("first tokens identical sequence:", toks(so) == toks(sn))

# comment-line diff detail
co = [l for l in old.decode().splitlines() if l.lstrip().startswith("#")]
cn = [l for l in new.decode().splitlines() if l.lstrip().startswith("#")]
print(f"comment lines old {len(co)} new {len(cn)}")
for l in difflib.unified_diff(co, cn, "old-comments", "new-comments", lineterm="", n=0):
    print(l)
