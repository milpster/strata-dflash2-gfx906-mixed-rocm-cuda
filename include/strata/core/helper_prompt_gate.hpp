// include/strata/core/helper_prompt_gate.hpp - whether the engine's prompt path is REQUIRED to arm
// the out-of-process helper's PROMPT tier, as pure host logic (no device, no files, no links), so the
// engine and its test compile ONE copy of the decision (the pattern of cold_fill_reserve.hpp and
// expert_helper_reserve.hpp).
//
// THE LAW (helper mandatory at boot, operator-endorsed 2026-12-06; bench/fault-va/out/
// helper-mandatory-boot-brief-20261206.md).  The no-fallback law that already covers a mid-run helper
// failure (F1/F2, src/core/remote_experts.cpp) extends to BOOT-TIME helper absence: a run that was
// GIVEN a helper does not quietly serve its rows somewhere else.  The gate is keyed on the SOCKET, never
// on the flag alone:
//
//   --expert-helper-socket GIVEN  +  STRATA_PREFILL_HELPER=1  =>  the prompt tier MUST arm, and a
//       decode-only (never-advertised) or unusable helper is EXIT 1.
//   STRATA_PREFILL_HELPER=1  with  NO socket  =>  INERT, by design.  This is an ACCEPTANCE CRITERION,
//       not a gap: the helper-OFF control arm that gates any future default flip is built as the ON arm
//       minus both socket keys while KEEPING STRATA_PREFILL_HELPER=1 (tools/mixed_gpu/helper_ab.py:
//       181-190, reused verbatim by window_pair.py:147-155), and performance_window.py:392 REQUIRES
//       exactly flag==1 + no socket for helper_off_startup_report; the terminal tests assert that shape.
//       A flag-keyed fatal would exit 1 on the OFF arm and destroy the measurement that gates the flip
//       (CONTRIBUTING.md:63, the no-flip boundary).
//
// WHY prompt_capable() IS NOT IN THIS PREDICATE.  It used to be, and that is what made the gate
// capability-keyed: with the flag set and a live DECODE-ONLY helper the block was silently skipped and
// NOTHING printed - the executable notice lives inside Prefill::set_prompt_helper
// (src/prefill/prefill.cpp:2810-2813), which is UNREACHABLE from the gate because the gate never
// entered.  Dropping prompt_capable() ALONE would leave the gate flag-keyed: flag=1 + no socket would
// enter, the notice would print "prefill helper: ... decode-only ... stays local" and the run would
// continue - the inertness criterion and the byte-identical OFF-arm contract both broken.  So capability
// is required INSIDE the opened gate, with a fatal, BEFORE set_prompt_helper is called (seam b of the
// brief); this predicate decides only whether the gate OPENS.
#pragma once

#include <cstdlib>

namespace strata::core::helper_prompt_gate {

/// The flag alone: STRATA_PREFILL_HELPER exactly == 1.  Unset, "0" or any other value does not ask for
/// the prompt tier (the shipped default path, and the shape the OFF arm ships).  atoi semantics are the
/// engine's own and are pinned here so the test pins what the engine does, not a copy of it.
inline bool flag_requested(const char* const env_value) {
    return env_value != nullptr && std::atoi(env_value) == 1;
}

/// The gate's opening condition: the flag asked for the prompt tier AND a socket was GIVEN.
/// `socket_given` is the engine's `helper_tier_p != nullptr` - the handle is assigned ONLY on a
/// successful open_socket (src/program/generate.cpp:10177), so it means the socket was given AND
/// reached; a socket that could not be reached is already fatal there (R2, :10162-10175), and
/// `helper_tier.is_proxy()` (:10414) is the equivalent form.
inline bool gate_opens(const char* const env_value, const bool socket_given) {
    return flag_requested(env_value) && socket_given;
}

/// The inert shape the helper-OFF control arm depends on: the flag set, no socket.  Its own function so
/// the test pins the acceptance criterion by name, not by the absence of a match.
inline bool stays_inert(const char* const env_value, const bool socket_given) {
    return flag_requested(env_value) && !socket_given;
}

}  // namespace strata::core::helper_prompt_gate