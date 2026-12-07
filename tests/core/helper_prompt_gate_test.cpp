// tests/core/helper_prompt_gate_test.cpp - CPU checks for the gate that decides whether the engine's
// prompt path MUST arm the out-of-process helper's PROMPT tier (include/strata/core/helper_prompt_gate.hpp,
// the pattern of cold_fill_reserve_test.cpp and expert_helper_reserve_test.cpp).  Pure host logic: no
// device, no GPU, no boot, no files, no links.
//
// WHAT THIS PINS.  The PREDICATE only - the two inputs the engine reads (STRATA_PREFILL_HELPER, and
// whether a socket was given) and the decision made from them.  It pins the acceptance criterion that
// the helper-OFF control arm depends on (flag set + no socket stays INERT), and it pins that the
// decode-only-with-socket shape now ENTERS the gate, which is what makes the new fatal reachable at all.
//
// WHAT THIS DOES NOT PIN, ON PURPOSE.  That a real decode-only helper therefore EXITS 1 with the new
// fatal text, that an unreachable socket still exits 1, and that the happy path still arms - those are
// BOOT BEHAVIOUR of the engine and can only be asserted by booting it.  They are the parent's GPU
// window, not this test's claim.  Nothing below pretends otherwise.
#include "strata/core/helper_prompt_gate.hpp"

#include <cstdio>

using namespace strata::core::helper_prompt_gate;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

int main() {
    // 1. THE INERTNESS ACCEPTANCE CRITERION (brief seam c).  The helper-off control arm is built as the
    //    ON arm minus both socket keys while KEEPING STRATA_PREFILL_HELPER=1 (tools/mixed_gpu/
    //    helper_ab.py:181-190, reused by window_pair.py:147-155), and performance_window.py:392 requires
    //    exactly that shape.  If this flips, the OFF arm enters the block and the default flip becomes
    //    unmeasurable - so this is the load-bearing case, stated first.
    check(!gate_opens("1", /*socket_given=*/false), "flag set + NO socket stays INERT (the OFF control arm)");
    check(stays_inert("1", /*socket_given=*/false), "stays_inert names that same shape");

    // 2. THE LIVE LAW.  Flag + socket opens the gate; that is the single condition on which the fatal
    //    capability check inside it then runs (generate.cpp arm_prompt_helpers).
    check(gate_opens("1", /*socket_given=*/true), "flag set + socket GIVEN opens the gate (the helper is required)");
    check(!stays_inert("1", /*socket_given=*/true), "flag + socket is NOT the inert shape");

    // 3. A socket alone asks for nothing.  The gate is not keyed on the socket only.
    check(!gate_opens("0", /*socket_given=*/true), "flag 0 + socket stays shut");
    check(!gate_opens(nullptr, /*socket_given=*/true), "unset flag + socket stays shut (the shipped default path)");
    check(!gate_opens(nullptr, /*socket_given=*/false), "nothing set stays shut");

    // 4. The flag is exactly == 1, not merely non-zero.  atoi semantics are the engine's own wording
    //    (`std::atoi(hp_env) == 1`); pinned so a future `!= 0` rewrite cannot quietly widen it.
    check(flag_requested("1"), "STRATA_PREFILL_HELPER=1 is a request");
    check(!flag_requested("2"), "STRATA_PREFILL_HELPER=2 is NOT a request (== 1, not != 0)");
    check(!flag_requested("0"), "STRATA_PREFILL_HELPER=0 is not a request");
    check(!flag_requested(""), "an empty value is not a request");
    check(!flag_requested(nullptr), "an unset value is not a request");

    // 5. THE DIVERGENCE THIS CHANGE EXISTS FOR.  The predicate takes NO capability input, by design: the
    //    old gate ANDed in prompt_capable(), so a flag beside a live DECODE-ONLY helper skipped the block
    //    and printed NOTHING.  The legacy form is spelled out here, locally, so the test pins the
    //    difference instead of trusting the prose.  The two agree everywhere EXCEPT the decode-only
    //    shape beside a socket - the one that must now enter and go fatal.
    const auto legacy_capability_keyed = [](const char* env, bool socket_given, bool prompt_capable) {
        return flag_requested(env) && socket_given && prompt_capable;
    };
    const auto socket_keyed = [](const char* env, bool socket_given) { return gate_opens(env, socket_given); };

    // Prompt-capable helper, socket, flag: both forms open it.  No behaviour change on the happy path.
    check(legacy_capability_keyed("1", true, true) && socket_keyed("1", true),
          "flag + socket + prompt-capable: opens on BOTH the old and the new form (no happy-path change)");
    // Decode-only helper, socket, flag: the ONLY divergence.  Old form skipped it in silence; new form
    // enters, so the caller's fatal can fire.  This is the change, pinned.
    check(!legacy_capability_keyed("1", true, false), "old form SKIPPED a decode-only helper beside a socket (the defect)");
    check(socket_keyed("1", true), "new form ENTERS for a decode-only helper beside a socket (so it can go fatal)");
    // Flag without socket: both forms stay inert, so the OFF arm is unaffected either way.
    check(!legacy_capability_keyed("1", false, false) && !socket_keyed("1", false),
          "flag + no socket: inert on BOTH forms (the OFF arm never saw this block before or now)");

    if (failures == 0) {
        std::printf("helper_prompt_gate_test: all checks passed\n");
        return 0;
    }
    std::printf("helper_prompt_gate_test: %d check(s) FAILED\n", failures);
    return 1;
}