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

    // 6. THE REFUSAL VERDICT TABLE (F1/F2 + the buffer-map fatal).  prompt_arm is the exact function
    //    Prefill::set_prompt_helper now switches on (src/prefill/prefill.cpp:2823), so these rows pin the
    //    code the engine runs, not a copy of it.  Order matters: capable -> usable -> pool -> buffer.
    //
    //    The kErrTimeout path into kFatalUnusable is TWO HOPS and is NOT executed here, on purpose:
    //    poll deadline -> kErrTimeout (the five socket handlers) -> channel close -> healthy_ false ->
    //    prompt_usable() false -> this row.  Hop one is already green in
    //    tests/core/expert_helper_socket_test.cpp:1779 ("a stalled prompt tier costs the named
    //    timeout"); the latch -> prompt_usable() false -> re-arm hop is
    //    tests/core/expert_helper_ownership_test.cpp:451-483.  What this row adds is the verdict that
    //    state produces, which no existing test reaches.  Documented, not re-driven.
    check(prompt_arm(/*capable=*/false, /*usable=*/false, /*has_pool=*/true, kBufferOk) == kNoticeDecodeOnly,
          "ROW 1 decode-only: not capable => NOTICE, run continues (nothing to fall back from)");
    check(!arm_is_fatal(kNoticeDecodeOnly), "the decode-only notice is not a refusal");
    // A decode-only helper never gets as far as usability/pool/buffer: capability is the first arm.
    check(prompt_arm(false, true, false, /*buffer_rc=*/6) == kNoticeDecodeOnly,
          "ROW 1b decode-only wins over every later arm (order is the law)");

    check(prompt_arm(/*capable=*/true, /*usable=*/false, /*has_pool=*/true, kBufferOk) == kFatalUnusable,
          "ROW 2 F1 unusable: advertised the tier, channel not usable => FATAL (never a silent CPU fallback)");
    check(arm_is_fatal(kFatalUnusable), "the unusable arm is a refusal");
    // The kErrTimeout-produced state (documented above): same row, the producer is the socket test.
    check(prompt_arm(true, /*usable=*/false, true, kBufferOk) == kFatalUnusable,
          "ROW 2b kErrTimeout-latched state (prompt_usable() false) lands on the same fatal arm");

    check(prompt_arm(/*capable=*/true, /*usable=*/true, /*has_pool=*/false, kBufferOk) == kFatalNoPool,
          "ROW 3 F2 no-pool: advertised and usable but no CPU pool to claim through => FATAL");
    check(arm_is_fatal(kFatalNoPool), "the no-pool arm is a refusal");
    // Usability is decided BEFORE the pool: an unusable helper with no pool reports the channel, not the pool.
    check(prompt_arm(true, false, false, kBufferOk) == kFatalUnusable,
          "ROW 3b unusable + no pool reports the CHANNEL (usable precedes pool)");

    check(prompt_arm(/*capable=*/true, /*usable=*/true, /*has_pool=*/true, /*buffer_rc=*/6) == kFatalBufferMap,
          "ROW 4 buffer-map: the tier's pinned buffer could not be mapped => FATAL");
    check(arm_is_fatal(kFatalBufferMap), "the buffer-map arm is a refusal");
    check(prompt_arm(true, true, true, /*buffer_rc=*/1) == kFatalBufferMap,
          "ROW 4b any non-kOk buffer status is the same fatal (kErrConnect is not special)");
    // The pool is decided BEFORE the buffer: a no-pool run never reports a buffer failure.
    check(prompt_arm(true, true, false, /*buffer_rc=*/6) == kFatalNoPool,
          "ROW 4c no pool + a bad buffer reports the POOL (pool precedes buffer)");

    check(prompt_arm(/*capable=*/true, /*usable=*/true, /*has_pool=*/true, kBufferOk) == kArm,
          "ROW 5 the happy path: claim the helper (kArm), no message");
    check(!arm_is_fatal(kArm), "kArm is not a refusal");

    // 7. kBufferOk is the transport's kOk.  This header deliberately does not include
    //    expert_helper_protocol.hpp, so the constant is spelled here; if the protocol ever renumbers kOk
    //    the engine's `rc != kOk` check and this table would silently disagree.  The literal is pinned
    //    against the protocol's own declaration by hand (expert_helper_protocol.hpp:419 "kOk = 0").
    check(kBufferOk == 0, "kBufferOk is the transport's kOk == 0 (expert_helper_protocol.hpp:419)");

    if (failures == 0) {
        std::printf("helper_prompt_gate_test: all checks passed\n");
        return 0;
    }
    std::printf("helper_prompt_gate_test: %d check(s) FAILED\n", failures);
    return 1;
}