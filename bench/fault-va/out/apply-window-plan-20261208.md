# The apply-window plan - 60k publish gate + the anchor-mount fix (armed 2026-12-08)

Precondition gates, ALL required before the window opens:
1. The fixer's report received and PARENT-VERIFIED on disk: the commits on helper-ipc-diet, the ninja build exit 0, the ldd set (hipblas.so.2 + amdhip64.so.6 -> /opt/rocm-6.1.0/lib, rocblas.so.4 -> /home/srcds/rocm-gfx906-xnack/lib), the binary sha256 recorded here: <FIXER_SHA256_PLACEHOLDER>.
2. The fix's own oracle review: APPROVED.
3. The attribution verdict landed and journaled: the value case it states is <ATTRIBUTION_VERDICT_PLACEHOLDER> (the verification below targets that case specifically).
4. NO subagent rides prod (both lanes complete; the parent is the only prod operator at window time).
5. THE OPERATOR'S GO for the prod-down window. Nothing in this plan self-executes.

The window, one restart carrying both changes:
Step 1 - stop: ./stop-prod.sh (supervisor first via its state file, then orphans, then sockets; it verifies 20 s of quiet; safe to repeat).
Step 2 - author the apply launcher: clone the pattern of launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh, changing ONLY the engine binary path (to the fixer's built engine in the helper-ipc-diet worktree build-906, sha-verified against <FIXER_SHA256_PLACEHOLDER>) and the config (to prod-config-20261208-park-gain-60000-armed.json - park-gain 4096->60000, the only change vs the live config; the RAM tier stays 512 per the operator's declined raise). Nothing else moves: same pins, same env, same supervisor pattern, same socket paths. Kill logic stays in on-disk scripts only.
Step 3 - boot and identity-check: the boot line shows the fixed binary path; /proc/<pid>/exe sha256 == the fixer's recorded sha; the boot line shows --conversation-cache-park-gain 60000; the "gen-end anchors from 16384 tokens up" line present; ldd under LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib matches the expected sonames.
Step 4 - verified serving: a real completion round-trips before anything is called up (health-ok alone is not proof).
Step 5 - verification (all greps on NUL-stripped logs, tr -d '\0', cut lines recorded):
  a. Write cadence: consecutive "disk park streamed" lines for one conversation are spaced by >=60000 tokens of advance; short-advance boundaries show "idle save skipped (park-gain: advanced X of 60000)". PASS = no per-boundary whole-snapshot writes on a single active conversation.
  b. Anchor mounts: "checkpoint mount at T of N tokens" lines where T equals a published anchor/pair position (the anchor=T pair=T values in the park lines) for CONTINUING conversations - not the 16384 lattice floor. PASS = continuing conversations resume at the newest published anchor.
  c. The attribution verdict's case: <ATTRIBUTION_VERDICT_PLACEHOLDER> - probe exactly the scenario it names (continuation after restart / after displacement), same driver protocol as the settled measurements.
  d. No regression: anchor-less conversations (fresh sessions) keep the exact current selection path - their first mounts land where they do today.
Step 6 - report to the operator: the verified numbers (write walls before/after, mount positions vs floors, restore walls) with cut lines. PROMOTION IS THE OPERATOR'S: the armed launcher + armed config stay armed until the operator says promote; the original launcher remains the restore path (stop-prod.sh + launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh) at any point.