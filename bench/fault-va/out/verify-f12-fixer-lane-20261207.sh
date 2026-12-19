#!/usr/bin/env bash
# verify-f12-fixer-lane-20261207.sh - the parent's verification checklist for the
# F1/F2 fixer lane (the verdict-table extraction + the two rewords). Run AFTER
# the fixer reports, IN THE WORKTREE. Exit nonzero on any failed gate.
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

say "gate 2: exactly TWO new [Engine] commits, the specced files only"
git log --oneline -3
C1=$(git log --oneline --grep='prompt-tier refusal decision' | head -1)
C2=$(git log --oneline --grep='F2 and buffer-map refusals' | head -1)
[ -n "$C1" ] && say "  commit 1 found: $C1" || { say "FAIL: commit 1 missing"; fail=1; }
[ -n "$C2" ] && say "  commit 2 found: $C2" || { say "FAIL: commit 2 missing"; fail=1; }

say "gate 3: the verdict function exists in the header (5 arms)"
for arm in kArm kNoticeDecodeOnly kFatalUnusable kFatalNoPool kFatalBufferMap; do
  grep -q "$arm" include/strata/core/helper_prompt_gate.hpp && say "  ok: $arm" || { say "FAIL: $arm missing"; fail=1; }
done
grep -n 'prompt_arm' include/strata/core/helper_prompt_gate.hpp | head -2

say "gate 4: set_prompt_helper CALLS the verdict fn + the two rewords landed + the two do-not-touch strings INTACT"
grep -n 'prompt_arm' src/prefill/prefill.cpp | head -2
# script repair 2026-12-07: the reword is assembled from adjacent C string literals - a
# contiguous grep can never see it; compare the compiler-concatenated bytes instead
python3 - <<'PYV' && say "  PASS: the F2 reword landed (literal-concat byte-exact)" || { say "  FAIL: F2 reword not found"; fail=1; }
import re
src = open("src/prefill/prefill.cpp").read()
m = re.search(r"case strata::core::helper_prompt_gate::kFatalNoPool.*?return false;", src, re.S)
got = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(0))) if m else None
want = "prefill helper: the helper advertised prompt rows but --no-pool leaves no CPU expert pool to claim through; the helper is integral, so this run cannot continue.  Drop --no-pool to use the helper's prompt tier"
raise SystemExit(0 if got == want else 1)
PYV
grep -q "the tier's pinned buffer could not be mapped" src/prefill/prefill.cpp \
  && say "  PASS: the buffer-map site present" || { say "FAIL: buffer-map site gone"; fail=1; }
grep -q 'the helper never advertised prompt rows (decode-only)' src/prefill/prefill.cpp \
  && say "  PASS: the :2811 notice INTACT (do-not-touch)" || { say "FAIL: the notice moved"; fail=1; }
grep -q 'its channel is not usable' src/prefill/prefill.cpp \
  && say "  PASS: the F1 fatal INTACT (do-not-touch)" || { say "FAIL: the F1 fatal moved"; fail=1; }

say "gate 5: the test table's 5 rows in the existing target (no new CMake)"
grep -c 'kFatal\|kArm\|kNoticeDecodeOnly' tests/core/helper_prompt_gate_test.cpp
grep -n 'add_test.*helper_prompt_gate' CMakeLists.txt | head -2
git diff --name-only HEAD~2..HEAD | grep -v 'helper_prompt_gate\|prefill.cpp' | head -3
say "(empty above = only the specced files touched)"

say "gate 6: ctest green (the CPU seam)"
ctest --test-dir build-906 -R 'helper_prompt_gate_test|expert_helper_socket_test|expert_helper_ownership_test' --output-on-failure > /tmp/f12_ctest.log 2>&1
CST=$?
tail -5 /tmp/f12_ctest.log
[ $CST -eq 0 ] || { say "FAIL: ctest (exit $CST, full log /tmp/f12_ctest.log)"; fail=1; }

say "gate 7: the rebuild + the new sha recorded + the four references updated"
NEWSHA=$(sha256sum build-906/strata | cut -c1-16)
say "engine binary now: $NEWSHA (was f2d6d2369b8fb983)"
[ "$NEWSHA" != "f2d6d2369b8fb983" ] && say "  PASS: the rebuild happened (a source file changed)" || say "  WARN: unchanged - verify a rebuild was actually run"
say "  the four references must now name $NEWSHA:"
grep -rn "$NEWSHA" /mnt/srcds/Strata/bench/fault-va/out/p2a-gpu-confirm-window-runbook-20261207.md /mnt/srcds/Strata/bench/fault-va/out/p2a-harness-env-fix-brief-20261207.md /mnt/srcds/Strata/bench/fault-va/out/conv-copy-cpu-guard-fix-brief-20261207.md /mnt/srcds/Strata/bench/fault-va/out/verify-p2a-fixer-lane-20261207.sh | wc -l
say "  (stale f2d6d2369b references remaining: $(grep -rc 'f2d6d2369b' /mnt/srcds/Strata/bench/fault-va/out/p2a-gpu-confirm-window-runbook-20261207.md /mnt/srcds/Strata/bench/fault-va/out/verify-p2a-fixer-lane-20261207.sh 2>/dev/null | paste -sd+ | bc 2>/dev/null || echo '?'))"

say "gate 8: M3's precondition survives (grep disk-best >= 1)"
grep -c 'disk-best' build-906/strata

say "RESULT: fail=$fail"
exit $fail
