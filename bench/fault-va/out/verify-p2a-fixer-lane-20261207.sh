#!/usr/bin/env bash
# verify-p2a-fixer-lane-20261207.sh - the parent's verification checklist for the
# P2a harness-env fixer lane (F1 ENVIRONMENT_MODIFICATION + F4 fixture). Run
# AFTER the fixer reports. Exit nonzero on any failed gate.
# Lessons applied from the anchor lane's rev 1: match the RECORDED sha prefix
# (16-char), gate on TRACKED modifications (untracked artifacts are prior-lane
# residue), and introspect via ctest (the generated CTestTestfile is the
# build's own output).
set -u
W=/mnt/srcds/Strata-wt-helper-ipc
cd "$W" || { echo "FAIL: worktree missing"; exit 1; }
fail=0
say(){ echo "[$(date +%H:%M:%S)] $*"; }

say "gate 1: branch + tracked cleanliness"
B=$(git rev-parse --abbrev-ref HEAD); say "branch: $B"
[ "$B" = "helper-ipc-diet" ] || { say "FAIL: wrong branch"; fail=1; }
TM=$(git diff HEAD --name-only; git diff --cached --name-only)
[ -z "$TM" ] && say "PASS: zero tracked modifications" || { say "FAIL: tracked modified:"; echo "$TM"; fail=1; }
git status --porcelain | grep -v '^??' | head -5

say "gate 2: the engine binary still PINNED (f2d6d2369b8fb983)"
sha256sum build-906/strata | cut -c1-16 | grep -q '^f2d6d2369b8fb983' \
  && say "PASS: engine binary unchanged" || { say "FAIL: engine binary changed"; fail=1; }

say "gate 3: the new commits"
git log --oneline 0e9eef7152..HEAD

say "gate 4: F1 - the kernel-launching tests carry ENVIRONMENT_MODIFICATION (as ctest sees it)"
ctest --test-dir build-906 -N -V 2>/dev/null | grep -B1 'ENVIRONMENT_MODIFICATION' | head -40
EMC=$(ctest --test-dir build-906 -N -V 2>/dev/null | grep -c 'ENVIRONMENT_MODIFICATION')
say "ENVIRONMENT_MODIFICATION lines: $EMC (0 = FAIL)"
[ "$EMC" -gt 0 ] || { say "FAIL: no ENVIRONMENT_MODIFICATION anywhere"; fail=1; }

say "gate 5: no ENVIRONMENT property was REPLACED (the 15 pre-existing ones still present)"
ctest --test-dir build-906 -N -V 2>/dev/null | grep -c 'STRATA_KQ_SPLIT\|STRATA_MMVQ_WAVE'
say "(expect the pre-existing knob mentions to persist)"

say "gate 6: the property's lib dir derives from the build (no hardcoded machine paths)"
grep -n 'ENVIRONMENT_MODIFICATION\|path_list_prepend' CMakeLists.txt | head -10
grep -n '/opt/rocm-6.1.0\|/home/srcds/rocm' CMakeLists.txt | head -3
say "(empty on the second grep = PASS: no hardcoded machine paths in the repo)"

say "gate 7: the F4 fixture is registered and runs CPU-side"
ctest --test-dir build-906 -N 2>/dev/null | grep -i 'ldd\|fixture\|env.provenance\|resolution' | head -5

say "gate 8: NO HSA_OVERRIDE added to any test property"
ctest --test-dir build-906 -N -V 2>/dev/null | grep 'ENVIRONMENT' | grep -c 'HSA_OVERRIDE' 
say "(0 = PASS: the fix must not rest on the non-cause)"

say "RESULT: fail=$fail"
exit $fail
