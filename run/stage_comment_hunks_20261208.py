#!/usr/bin/env python3
"""Stage only comment-only hunks of a tracked file, leaving other lanes' uncommitted hunks alone.

Usage: stage_comment_hunks_20261208.py <path>
Prints the filtered patch and applies it to the index with git apply --cached.
Refuses if a kept hunk contains any non-comment changed line.
"""
import re, subprocess, sys

path = sys.argv[1]
diff = subprocess.run(["git", "diff", "--", path], capture_output=True, text=True, check=True).stdout
if not diff.strip():
    sys.exit("no unstaged diff for " + path)

lines = diff.splitlines(keepends=True)
header, hunks, cur = [], [], None
for ln in lines:
    if ln.startswith("@@"):
        if cur is not None:
            hunks.append(cur)
        cur = [ln]
    elif cur is None:
        header.append(ln)
    else:
        cur.append(ln)
if cur is not None:
    hunks.append(cur)

kept = []
for h in hunks:
    changed = [l for l in h[1:] if l[:1] in "+-" and not l.startswith("+++") and not l.startswith("---")]
    if not changed:
        continue
    if all(re.match(r"^[+-][ \t]*#", l) for l in changed):
        kept.append(h)
        print("KEEP hunk %s (%d changed comment lines)" % (h[0].split("@@")[1].strip()[:24], len(changed)), file=sys.stderr)
    else:
        print("SKIP hunk %s (has non-comment changed lines)" % h[0].split("@@")[1].strip()[:24], file=sys.stderr)

if not kept:
    sys.exit("no comment-only hunk found")

patch = "".join(header) + "".join("".join(h) for h in kept)
subprocess.run(["git", "apply", "--cached", "-"], input=patch, text=True, check=True)
print("staged %d comment-only hunk(s) from %s" % (len(kept), path), file=sys.stderr)
