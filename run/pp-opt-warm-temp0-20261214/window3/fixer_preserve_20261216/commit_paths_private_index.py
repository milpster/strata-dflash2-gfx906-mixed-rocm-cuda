import os
import subprocess
import sys

REPO = "/mnt/srcds/Strata"
BRANCH = "fix/enforce_sampling_regime_and_record_full_body_hash"
PARENT = "83af892229cfdf77a39956eee028d86799807d13"
IDX = os.path.join(REPO, ".git", "fixer_private_index_oracle_ruling")
PATHS = sys.argv[1:]

env = dict(os.environ, GIT_INDEX_FILE=IDX)


def run(args, data=None):
    return subprocess.run(["git"] + args, cwd=REPO, env=env, input=data,
                          capture_output=True, text=True)


def must(args, data=None):
    r = run(args, data)
    if r.returncode != 0:
        print("FAILED", args, r.stderr.strip()[:400])
        sys.exit(1)
    return r.stdout.strip()


if os.path.exists(IDX):
    os.unlink(IDX)
must(["read-tree", PARENT])
for rel in PATHS:
    full = os.path.join(REPO, rel)
    blob = must(["hash-object", "-w", full])
    must(["update-index", "--add", "--cacheinfo", "100644,%s,%s" % (blob, rel)])
    print("staged", rel, blob)
tree = must(["write-tree"])
print("tree", tree)
commit = must(["commit-tree", tree, "-p", PARENT], sys.stdin.read())
print("commit", commit)
must(["update-ref", "refs/heads/" + BRANCH, commit, PARENT])
print("ref %s -> %s" % (BRANCH, commit))
