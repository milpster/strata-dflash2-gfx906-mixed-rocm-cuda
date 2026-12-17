2026-12-05 helper-ipc-diet round 3: the last soft decline removed, the no-pool hole refused

Status: code + build only. No boot, no GPU work, nothing touched :8009 or its processes.
Branch helper-ipc-diet, commit e0d961f16b. Binary sha256
e4c71500e1a103223eb808db42ff397bde292a55b4ecec4a030cf30afcca7176 (build-906/strata),
replacing 1d7f1821e88888efe9bab8b2013c241a39c2983b85f53f5c8c5987479e1cd77a.

Finding 1 (blocking): the last soft decline
-------------------------------------------
Claim: prefill.cpp:2805-2812 returned true on !prompt_usable() and printed "prefill stays
local". Reachable, and the forbidden fallback.

Verified mechanism:
  prompt_capable()  remote_experts.hpp:199  reads ONLY the hello's static advertised flag
  prompt_usable()   remote_experts.hpp:115-121  reads healthy_ AND the latch
  note_request_start() remote_experts.cpp:511  re-arms disabled_ ONLY
  healthy_          remote_experts.cpp:443  set true in open_socket; remote_experts.cpp:626,
                    656, 683, 709, 722 all set it FALSE; nothing sets it true again
  head-alias path   generate.cpp:19801-19810  sp.reset() drops the handle, tier re-armed
                    per request

So after one prompt-channel failure, request N+1 reached the soft branch, returned true,
left m.hp null, made hp_expected false (prefill.cpp:3720), and disarmed the walk's hard
gate at prefill.cpp:5560. Every helper-held pair then goes to the CPU for the life of the
process while the arena's copy is already dropped.

Diff applied (prefill.cpp:2805-2825):
  -2810  if (!helper->prompt_capable())                SOFT, kept   (decode-only helper)
  -2821  if (!helper->prompt_usable())                 FATAL, new   err + return false
New err text: "prefill helper: the helper advertised prompt rows but its channel is not
usable; the helper is integral, so this run cannot continue".

Callers, all verified to propagate rather than clear err:
  generate.cpp:12936  -> arm_prompt_helpers false -> :12952 prints, returns 1
  generate.cpp:19807  -> head-alias re-arm -> prints ERR, returns 1
  generate.cpp:24690  -> CLI path -> prints, returns 1

Finding 2 (blocking check): --no-pool x --expert-helper-socket
--------------------------------------------------------------
VERDICT: no refuse existed. Added one.

Evidence for the absence:
  - the helper scope check generate.cpp:5290-5357 enumerates every excluded mode (serve,
    native pack, expert profile, expert cache, batch, pipeline-windows, peer-device,
    cache-device1..3, remote-expert-opt, slot/reserve/timeout bounds, split-device,
    socket2 collision). None mentions the pool.
  - grep of all no_pool uses in generate.cpp: 9957, 10488, 10566, 10578, 10582, 10583,
    11055, 12134, 12135, 24584, 24585, 24684 - pool-function gating only, never a helper
    check.

Why it matters: hp_expected is prompt_capable(), but the freeze gate (prefill.cpp:3740)
and the claim gate hp_l (prefill.cpp:5566) both require cpu_pool_ != nullptr. The run is
"helper expected", never claims, and with --expert-helper-ram-relief the helper-held pairs
have no host copy - they get streamed from the pack files while the helper idles.

Diff applied (prefill.cpp:2830-2843): a named fatal refuse, cpu_pool_ == nullptr -> err +
return false, in the same family as the round-1 refusals.

Placement decision: in set_prompt_helper, NOT the option block. Only there is
prompt_capable() known, so a DECODE-ONLY helper beside --no-pool keeps working (its
experts are in the arena and it never claims). An option-block refuse would over-refuse
that working tuple.

Ordering verified - pool set before the helper is armed, at all three call sites:
  generate.cpp:24684 set_cpu_pool       -> :24690 set_prompt_helper
  generate.cpp:12803 set_cpu_pool       -> :12952 arm_prompt_helpers
  generate.cpp:19807 head-alias re-arm  -> Prefill::reset() (prefill.cpp:1504-1508) rebuilds
                                           impl_ only; cpu_pool_ is a Prefill member
                                           (include/strata/prefill/prefill.hpp:360), so it survives the reset.
Prod cannot regress: the champion config carries no --no-pool.

Finding 3: the stray tracked file
---------------------------------
run/diet-round2-claim-freeze-commit-msg.txt was tracked by 1d366c023c. Deleted with
git rm in e0d961f16b; git ls-tree confirms it is absent from the tree.

Build and verification
----------------------
  ninja strata, build-906: exit 0, 0 errors. CMake re-ran (the glob check, as predicted),
  so the sha moved: e4c71500e1a103223eb808db42ff397bde292a55b4ecec4a030cf30afcca7176.
  A later comment-only correction to the F2 note rebuilt to the SAME sha - the recorded
  binary is the one the final source builds.
  ldd under LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib:
    libhipblas.so.2 -> /opt/rocm-6.1.0/lib
    libamdhip64.so.6 -> /opt/rocm-6.1.0/lib
    librocblas.so.4  -> /home/srcds/rocm-gfx906-xnack/lib
  Guards: 8/8 round-1 strings present; 2/2 new finding-1 strings; 2/2 new finding-2 strings.

WS0 re-assertion list for the window (built, NOT executed)
----------------------------------------------------------
  expert_helper_arena_cap_test, expert_helper_candidates_test,
  expert_helper_fallback_test, expert_helper_ownership_test,
  expert_helper_reserve_test, expert_helper_socket_test.
  All six rebuild as a no-op and none links strata_prefill, so they give these two new
  branches no coverage at all - stated plainly rather than claimed as a pass.

What I could not do
-------------------
  - No measurement, by instruction: every determinism number taken before these
    corrections is void, and the window is the parent's.
  - The finding-2 refuse is reasoned from the source, not exercised on hardware.
  - No unit test covers set_prompt_helper's fatal branches (no test target links
    strata_prefill); adding one is a follow-up, not done here.

FOLLOW-UPS (round-3 re-review, deferred rulings - recorded here so the record is complete)
----------------------------------------------------------------------------------------
1. F2 error-text wording. The re-review suggests the no-pool refusal should also name the
   multi-GPU CLI case beside --no-pool. DEFERRED until after the validation window, and
   deliberately not done now: the message is a source string in set_prompt_helper, so
   editing it rebuilds libstrata_prefill and the engine, which invalidates the measured pin
   e4c71500e1a103223eb808db42ff397bde292a55b4ecec4a030cf30afcca7176. The window must
   measure the binary this report pins; a cosmetic wording change waits for the next
   rebuild cycle. No behaviour change is involved.

2. A seam-based unit test for the two new fatal branches. set_prompt_helper lives in
   strata_prefill, and (verified with ninja -t query across every test target) no test
   target links that library without a GPU, so there is no harness to assert on the two
   returns today. The re-review ruled a unit test is NOT required before the window; the
   follow-up is to introduce a seam that lets the branches be exercised without the engine,
   then pin the three outcomes: decode-only soft decline, not-usable fatal, no-pool fatal.

Both are post-window work. Neither touches src/, include/ or any test in this pass.
