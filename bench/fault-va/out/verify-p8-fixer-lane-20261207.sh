#!/usr/bin/env bash
# verify-p8-fixer-lane-20261207.sh - the parent's verification checklist for
# the P8 fixer lane (the gate-only wave64 arm + the F3 abort fix + the tests).
# Run AFTER the fixer reports, IN THE WORKTREE. The fixer is COMPILE-ONLY (no
# boots, no GPU, nothing on :8009); every GPU leg is the parent's window.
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

say "gate 2: the THREE specced commits exist"
C1=$(git log --oneline --grep='arm on 64-lane waves' | head -1)
C2=$(git log --oneline --grep='forced-abort contract' | head -1)
C3=$(git log --oneline --grep='fused_gr_bench: persist mode' | head -1)
[ -n "$C1" ] && say "  commit 1: $C1" || { say "FAIL: commit 1 missing"; fail=1; }
[ -n "$C2" ] && say "  commit 2: $C2" || { say "FAIL: commit 2 missing"; fail=1; }
[ -n "$C3" ] && say "  commit 3: $C3" || { say "FAIL: commit 3 missing"; fail=1; }
say "  touched files across the three commits:"
git diff --name-only $(git log --oneline --grep='arm on 64-lane waves' --format=%H | head -1)^..HEAD | sed 's/^/    /'
BAD=$(git diff --name-only $(git log --oneline --grep='arm on 64-lane waves' --format=%H | head -1)^..HEAD \
  | grep -v '^src/kernels/cuda/fused_gr.cu$' | grep -v '^include/strata/kernels/fused_gr.hpp$' \
  | grep -v '^src/kernels/hc_persist_parity.cpp$' | grep -v '^src/kernels/fused_gr_bench.cpp$' \
  | grep -v '^CMakeLists.txt$' | grep -v '^bench/' | grep -v '^$')
[ -z "$BAD" ] && say "PASS: only the specced files" || { say "FAIL: out-of-scope: $BAD"; fail=1; }

say "gate 3: THE GATE LINE ONLY - !=32 && !=64; NO body rewrite"
grep -n 'warpSize != 32 && prop.warpSize != 64\|warpSize != 32) {' src/kernels/cuda/fused_gr.cu | head -3
grep -n 'static_assert(UPC \* HC \* 2 == THREADS)' src/kernels/cuda/fused_gr.cu
say "  (the static_assert must be UNCHANGED - 256 threads)"

say "gate 4: the F3 fix - the read DETECTS the abort, returns FALSE, clears bar[48]"
grep -n 'fused_gr_read_persist' src/kernels/cuda/fused_gr.cu include/strata/kernels/fused_gr.hpp | head -4
RDEF=$(grep -n 'bool fused_gr_read_persist(const FusedGrArgs\* a' src/kernels/cuda/fused_gr.cu | cut -d: -f1)
RDEF=${RDEF:-0}
say "  fused_gr_read_persist definition at line: $RDEF (the read region runs to EOF - line bases are WORKTREE coordinates, 3790 lines at the lane base, NOT the main checkout's 4020)""
awk -v d="$RDEF" 'NR > d && /return true/ {print NR": "$0}' src/kernels/cuda/fused_gr.cu | head -3
say "  (any 'return true' AFTER the definition line FAILS - manual review; the definition-anchored window replaces the stale hardcoded 3990-4030 main-checkout base)"
grep -n 'force_abort' src/kernels/cuda/fused_gr.cu include/strata/kernels/fused_gr.hpp | head -3
grep -n 'STRATA_SHFL_W(32)\|, 32)' src/kernels/cuda/fused_gr.cu | grep -i 'shfl_xor' | head -2
say "  (shfl_xor_persist gains an explicit width-32 - hardening)"

say "gate 5: the --abort test registered + the wave-size line in both binaries"
grep -n 'abort' CMakeLists.txt | grep -i 'hc_persist' | head -2
grep -n 'force_abort\|--abort' src/kernels/hc_persist_parity.cpp | head -4
grep -n 'warpSize' src/kernels/hc_persist_parity.cpp src/kernels/fused_gr_bench.cpp | head -4
say "  (the wave-size line = warpSize, armed/not, max_t - verify present)"

say "gate 6: NO STEP_FUSED introduced; the gate rides STRATA_HC_PERSIST"
grep -rn 'STRATA_HC_STEP_FUSED' src include tests CMakeLists.txt | head -2
say "  (empty = PASS - it stays plan text only)"
grep -n 'STRATA_HC_PERSIST' src/kernels/cuda/fused_gr.cu | head -2

say "gate 7: the compile-only validation (the fixer's own obligation, re-run here)"
PATH=/opt/rocm-6.1.0/bin:$PATH cmake --build build-906 -j --target hc_persist_parity fused_gr_bench > /tmp/p8_build.log 2>&1
[ $? -eq 0 ] && say "PASS: both targets build" || { say "FAIL: build (see /tmp/p8_build.log)"; fail=1; }

say "gate 8: the canonical ldd shape (bare-shell ldd is INVALID - .bashrc:160)"
env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib \
  ldd build-906/hc_persist_parity 2>/dev/null | grep -E 'hipblas|amdhip64|rocblas' | sed 's/^/    /'
say "  (expect libhipblas.so.2 + libamdhip64.so.6 -> /opt/rocm-6.1.0/lib; librocblas.so.4 -> the xnack tree)"

say "gate 9: the engine sha story - this lane MOVES it by design; record, no pin"
say "  engine binary now: $(sha256sum build-906/strata | cut -c1-16) (was f2d6d2369b8fb983 at the lane base)"
say "  grep 'disk-best' (M3's precondition, must stay >= 1): $(grep -c 'disk-best' build-906/strata)"
grep -c 'disk-best' build-906/strata | grep -q '^[1-9]' || { say "FAIL: disk-best trace lost"; fail=1; }
say "  NOTE: any sha change here updates the FOUR doc references per the F1/F2 ruling's same-push rule (runbook :9, brief :118, conv-copy brief, verify-p2a script)."

say "gate 10: the GPU-leg reminders (the PARENT's window, NOT this script's scope)"
say "  order, no skipping: parity PASS (non-zero count) -> --abort PASS -> bench -> A/B -> the 6 h soak"
say "  the abort contract MUST pass before the soak (F3 made an abort during it silent garbage)"

say "RESULT: fail=$fail"
exit $fail
