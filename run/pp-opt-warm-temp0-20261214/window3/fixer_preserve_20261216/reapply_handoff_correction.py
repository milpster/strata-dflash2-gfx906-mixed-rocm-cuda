import os
import subprocess
import sys

REPO = "/mnt/srcds/Strata"
BRANCH = "fix/enforce_sampling_regime_and_record_full_body_hash"
PARENT = "d9350a94ad"
PATH = "run/pp-opt-warm-temp0-20261214/window3/step2_runner_handoff.txt"
BLOB = "b31d0404d0360c710eb8c1b23a7dc5c4383b25b2"
IDX = os.path.join(REPO, ".git", "fixer_private_index_reapply_handoff")

env = dict(os.environ, GIT_INDEX_FILE=IDX)


def run(args):
    return subprocess.run(["git"] + args, cwd=REPO, env=env,
                          capture_output=True, text=True)


def must(args):
    r = run(args)
    if r.returncode != 0:
        print("FAILED", args, r.stderr.strip()[:400])
        sys.exit(1)
    return r.stdout.strip()


if os.path.exists(IDX):
    os.unlink(IDX)
must(["read-tree", PARENT])
must(["update-index", "--add", "--cacheinfo", "100644,%s,%s" % (BLOB, PATH)])
tree = must(["write-tree"])
print("tree", tree)
msg = sys.stdin.read()
commit = must(["commit-tree", tree, "-p", PARENT, "-m", msg])
print("commit", commit)
must(["update-ref", "refs/heads/" + BRANCH, commit, PARENT])
print("ref %s -> %s" % (BRANCH, commit))
