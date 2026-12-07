#!/usr/bin/env bash
# verify-conv-copy-guard-lane-20261207.sh - the parent's verification checklist
# for the conv-copy CPU-guard fixer lane (the C4 test-only shim ruling).
# Run AFTER the fixer reports, IN THE WORKTREE. Exit nonzero on any failed gate.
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

say "gate 2: THE PIN GATE - the diff touches ONLY CMakeLists.txt + tests/core/ (zero engine delta by construction)"
# compare the fixer's commit range against the lane's recorded base
BASE=$(git log --oneline --grep='CPU-only CUDA shim' --format=%H | head -1)
[ -n "$BASE" ] || { say "WARN: shim commit not found by grep; checking last commit"; BASE=HEAD; }
FILES=$(git diff --name-only "$BASE^" "$BASE" 2>/dev/null)
say "files in the shim commit: $FILES"
BAD=$(echo "$FILES" | grep -v '^CMakeLists.txt$' | grep -v '^tests/core/' | grep -v '^$')
[ -z "$BAD" ] && say "PASS: only CMakeLists.txt + tests/core/" || { say "FAIL: out-of-scope files: $BAD"; fail=1; }

say "gate 3: the shim symbols cover the header + conversation_file's direct set"
SHIM=tests/core/cuda_runtime.h
for sym in cudaStream_t cudaEvent_t cudaMemcpyAsync cudaStreamCreateWithFlags cudaEventCreateWithFlags cudaSetDevice cudaHostRegister; do
  grep -q "$sym" "$SHIM" && say "  ok: $sym" || { say "FAIL: $sym missing from the shim"; fail=1; }
done

say "gate 4: the 5 CPU targets carry tests/core BEFORE include (never global)"
grep -n 'tests/core' CMakeLists.txt | head -8
G=$(grep -B2 -A2 'include_directories.*tests/core' CMakeLists.txt | grep -c 'include_directories\s*$\|target_include_directories.*PRIVATE')
say "context lines around the additions (manual review): $(grep -c 'tests/core' CMakeLists.txt) mentions"

say "gate 5: build-cpu-tests green from a CLEAN configure (the exact thing stale since 11-20)"
rm -rf build-cpu-tests
PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S . -B build-cpu-tests -G Ninja -DSTRATA_BUILD_CONVERSATION_TESTS=ON > /tmp/cc_cfg.log 2>&1
CFG=$?
ninja -C build-cpu-tests > /tmp/cc_build.log 2>&1
BLD=$?
[ $CFG -eq 0 ] && [ $BLD -eq 0 ] && say "PASS: clean configure + build green" || { say "FAIL: cfg=$CFG build=$BLD (logs: /tmp/cc_cfg.log /tmp/cc_build.log)"; fail=1; }

say "gate 6: the rot's signature is GONE (zero /usr/local/cuda in build-cpu-tests)"
grep -c '/usr/local/cuda' build-cpu-tests/build.ninja > /tmp/cc_hits.txt 2>/dev/null || true
HITS=$(cat /tmp/cc_hits.txt 2>/dev/null || echo 0)
say "/usr/local/cuda hits: $HITS (build-conv-tests has 113 - the workaround this lane retires)"
[ "$HITS" = "0" ] || { say "FAIL: still toolkit-dependent"; fail=1; }

say "gate 7: the MEASURED ctest counts (never cited)"
ctest --test-dir build-cpu-tests --output-on-failure > /tmp/cc_ctest.log 2>&1
CCT=$?
say "build-cpu-tests: $(grep -o '% tests passed' /tmp/cc_ctest.log | head -1) exit=$CCT"
ctest --test-dir build-conv-tests --output-on-failure > /tmp/cv_ctest.log 2>&1
VCT=$?
say "build-conv-tests: $(grep -o '% tests passed' /tmp/cv_ctest.log | head -1) exit=$VCT"
[ $CCT -eq 0 ] || { say "FAIL: build-cpu-tests ctest"; fail=1; }

say "gate 8: THE SHIM-SHADOWING GATE - tests/core never on a GPU target's include path"
grep -n 'tests/core' build-906/build.ninja 2>/dev/null | head -3
say "(empty = PASS: build-906 never sees the shim; never re-run cmake there)"

say "gate 9: NEVER touched build-906 (the hard constraint)"
say "build-906/strata sha: $(sha256sum build-906/strata 2>/dev/null | cut -c1-16) (expected f2d6d2369b8fb983)"
sha256sum build-906/strata 2>/dev/null | cut -c1-16 | grep -q '^f2d6d2369b8fb983' \
  && say "PASS: engine binary untouched" || { say "FAIL: engine binary moved"; fail=1; }

say "RESULT: fail=$fail"
exit $fail
