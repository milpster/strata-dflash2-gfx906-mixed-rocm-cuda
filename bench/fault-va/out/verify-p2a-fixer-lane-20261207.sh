#!/usr/bin/env bash
# verify-p2a-fixer-lane-20261207.sh - the parent's verification checklist for the
# P2a harness-env fixer lane (F1 ENVIRONMENT_MODIFICATION + F4 fixture). Run
# AFTER the fixer reports. Exit nonzero on any failed gate.
# Lessons applied from the anchor lane's rev 1: match the RECORDED sha prefix
# (16-char), gate on TRACKED modifications (untracked artifacts are prior-lane
# residue).
# Rev 2 (11:9x): the test-property introspection is ctest -N --show-only=json-v1
# (the -V view prints command lines only; ENVIRONMENT_MODIFICATION/ENVIRONMENT
# never appear there - rev 1's gates 4/5/8 would have false-failed or verified
# nothing).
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

say "gate 2: the engine binary still PINNED (7acf5f248ea92819; moved 2026-12-07 by the F1/F2 reword lane, was f2d6d2369b8fb983)"
sha256sum build-906/strata | cut -c1-16 | grep -q '^7acf5f248ea92819' \
  && say "PASS: engine binary unchanged" || { say "FAIL: engine binary changed"; fail=1; }

say "gate 3: the new commits"
git log --oneline 0e9eef7152..HEAD

say "gate 4: F1 - tests carry ENVIRONMENT_MODIFICATION (json-v1 introspection)"
ctest --test-dir build-906 -N --show-only=json-v1 > /tmp/p2a_ctest.json 2>/dev/null
EMC=$(python3 - <<'PY'
import json
try:
    d = json.load(open('/tmp/p2a_ctest.json'))
except Exception:
    print(0)
else:
    print(sum(1 for t in d.get('tests', []) for p in t.get('properties', [])
               if p.get('name') == 'ENVIRONMENT_MODIFICATION'))
PY
)
say "tests with ENVIRONMENT_MODIFICATION: $EMC (0 = FAIL)"
[ "$EMC" -gt 0 ] || { say "FAIL: no ENVIRONMENT_MODIFICATION anywhere"; fail=1; }

say "gate 5: no ENVIRONMENT property was REPLACED (the pre-existing set intact)"
ENVC=$(python3 - <<'PY'
import json
try:
    d = json.load(open('/tmp/p2a_ctest.json'))
except Exception:
    print(0)
else:
    print(sum(1 for t in d.get('tests', []) for p in t.get('properties', [])
               if p.get('name') == 'ENVIRONMENT'))
PY
)
say "tests with ENVIRONMENT: $ENVC (expect >= 15, the pre-existing set)"
[ "$ENVC" -ge 15 ] || { say "FAIL: the pre-existing ENVIRONMENT set shrank (a second property REPLACES)"; fail=1; }

say "gate 6: the property's lib dir derives from the build (no hardcoded machine paths)"
grep -n 'ENVIRONMENT_MODIFICATION\|path_list_prepend' CMakeLists.txt | head -10
grep -n '/opt/rocm-6.1.0\|/home/srcds/rocm' CMakeLists.txt | head -3
say "(empty on the second grep = PASS: no hardcoded machine paths in the repo)"

say "gate 7: the F4 fixture is registered and runs CPU-side"
ctest --test-dir build-906 -N 2>/dev/null | grep -i 'ldd\|fixture\|env.provenance\|resolution' | head -5

say "gate 8: NO HSA_OVERRIDE in any test property (the non-cause stays out)"
HSA=$(python3 - <<'PY'
import json
try:
    d = json.load(open('/tmp/p2a_ctest.json'))
    n = 0
    for t in d.get('tests', []):
        for p in t.get('properties', []):
            if 'HSA_OVERRIDE' in str(p.get('value')):
                n += 1
    print(n)
except Exception:
    print(999)
PY
)
say "HSA_OVERRIDE-bearing test properties: $HSA (0 = PASS)"
[ "$HSA" = "0" ] || { say "FAIL: the fix rests on the non-cause"; fail=1; }

say "RESULT: fail=$fail"
exit $fail
