// engine/src/nemochonk/nc_dflash2_probe_seam.hpp
//
// The one --dflash2-draft-probe seam. Header-only and CUDA-free so every caller - one-shot, --serve,
// the HTTP server and any future --bench - runs the same classification and prints the same line.
// It calls only the public engine surface (dflash2_prompt_absorb_state, cur_pos, max_chunk,
// dflash2_draft_probe_step) and the reporting contract in nc_dflash2_probe_report.hpp. The engine is a
// template parameter and the two settings arrive as plain scalars, so this header holds no engine
// config, request or socket type: a host test can include it without CUDA. It allocates nothing and
// mutates nothing when the flag is absent, so the default path stays byte-identical.
#pragma once

#include "nc_dflash2_session.hpp"

#include "strata/nemochonk/nc_dflash2_draft_step.hpp"
#include "strata/nemochonk/nc_dflash2_probe_report.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::nemochonk {

// ---------------------------------------------------------------------------------------------
// Ring facts, derived from an invariant rather than measured.
//
// The session's ring phase and end are private to the engine, and no read-only accessor exists yet.
// Rather than add one in this lane (nc_engine.hpp and nc_engine.cu are under review) or invent the
// values, this helper states what a Ready absorb state PROVES about the ring.
//
// Proof chain, every link re-read in the tree:
//   a. prompt_absorb_state returns Ready only after ring_ready_at((uint32_t)cur_pos)
//      (nc_dflash2_session.hpp:263-285). It also rejects cur_pos outside [0, UINT32_MAX] first, so
//      the cast it performs is the same cast used here.
//   b. ring_ready_at admits phase Empty or Committed, and requires ring.end == pos and
//      ring.from <= ring.end (nc_dflash2_session.hpp:278-285 - verified verbatim).
//   c. phase Empty is only ever the reset baseline: reset_state() sets cur_pos_ = 0 (:5349) and then
//      calls reset_ring() (:5353) at nc_engine.cu:5348-5353, which assigns Dflash2RingState{} whose
//      phase defaults to Empty (nc_dflash2_ring_state.hpp), so Empty coexists only with cur_pos == 0.
//   d. cur_pos >= 16 therefore excludes Empty, leaving Committed, and (b) gives ring.end == cur_pos.
//
// So under absorb == Ready && cur_pos >= 16 the phase IS Committed and the end IS cur_pos. Outside
// that guard this returns the Empty/0 sentinel and the caller must never let the decision reach the
// ring branches: the table refuses on the absorb token (:325) or cur_pos_below_block (:326) first, and
// the stop and failed-prefill skips that precede them are :312-318 and the parked branch :319-324, so the
// whole region is nc_dflash2_probe_report.hpp:312-326 and the ring checks stay defensive-only.
//
// When the S3 review lands, the engine may gain a read-only accessor (for example
// bool dflash2_ring_facts(Dflash2RingPhase& phase, uint32_t& end) const noexcept). This helper is
// then its only caller to change, with no behaviour difference.
struct NcDflash2ProbeRingFactsDerived {
    NcDflash2ProbeRingPhase phase = NcDflash2ProbeRingPhase::Empty;
    uint32_t end = 0;
};

// Takes the two facts the caller has already read instead of the engine, so a host test can pin the
// table without a device.
inline NcDflash2ProbeRingFactsDerived nc_dflash2_probe_ring_facts_from_ready(
    NcDflash2ProbeAbsorb absorb, int64_t cur_pos) noexcept {
    NcDflash2ProbeRingFactsDerived facts;  // Empty / 0: the sentinel, never a claim about the ring
    if (absorb != NcDflash2ProbeAbsorb::Ready) return facts;
    if (cur_pos < (int64_t)nc_dflash2_probe_report_min_cur_pos) return facts;
    if (cur_pos > (int64_t)UINT32_MAX) return facts;
    facts.phase = NcDflash2ProbeRingPhase::Committed;
    facts.end = (uint32_t)cur_pos;
    return facts;
}

// ---------------------------------------------------------------------------------------------
// Failure classification for a step that returned false.
//
// The step reports only bool + text, so what happened is read back from the session's own absorb
// state, which is the same lens the prefill seam uses. Parked is checked first because a park sets
// its flag before anything else and outranks every other reason (nc_dflash2_session.hpp:263-285
// checks parked before forward_failed and before ring_ready_at).
//
// The exhaustive check of every return in dflash2_draft_step, whose body spans
// nc_dflash2_draft_step.hpp:819-1249. Grouped by what they leave behind:
//   56 returns at :827-1047 (55 return fail plus the ring-ready check's return false at :903) and one
//     more at :1051 (mapped_mode_ok), so 57 in all, covering missing views, an incomplete device seam,
//     unsupported modes, stream and handle identity, max_chunk, requested count, anchor, staging, view
//     identity and the declared seq/probs pair. Every one fails BEFORE the ring is touched, so the
//     session stays Ready                                                         -> Refused
//   :1093 stage_embed, and :1103 ring_begin_draft, the last two pre-start failures, likewise
//     leave the ring untouched                                                    -> Refused
//   the park branch at :1131-1138 returns false at :1138 when the drain was not proven; abort_step
//     calls dflash2_ring_poison at :1129, BEFORE dev.park at :1136, and parked wins the precedence
//     above                                                                       -> Parked
//   :1141 abort_step with a proven drain poisons and does not park, so ring_ready_at now fails on
//     phase Poisoned and prompt_absorb_state reports RingNotContinuable     -> Abandoned
//   :1189, :1199, :1210, :1221, :1229 every other abort_step call, same two outcomes by drain
//                                                                       -> Parked or Abandoned
//   :1248 return true, the only success return, fills the result           -> Drafted
// A ForwardFailed or any other non-Ready, non-Parked state is mapped to Abandoned as well: the block
// was already in flight, so failing closed is the only honest reading.
inline NcDflash2ProbeStatus nc_dflash2_probe_classify_failure(NcDflash2ProbeAbsorb after) noexcept {
    if (after == NcDflash2ProbeAbsorb::Parked) return NcDflash2ProbeStatus::Parked;
    if (after == NcDflash2ProbeAbsorb::Ready) return NcDflash2ProbeStatus::Refused;
    return NcDflash2ProbeStatus::Abandoned;
}

// What one request's probe did, so a caller can tell "no probe in this request" from "a probe ran
// and reported none".
struct NcDflash2ProbeSeamResult {
    NcDflash2ProbeReport report;
    bool ran = false;
};

// Where the line goes, from the reporting contract: --serve stdout, everything else stderr.
inline void nc_dflash2_probe_emit(const NcDflash2ProbeReport& report,
                                 NcDflash2ProbeStreamMode mode) noexcept {
    const std::string line = nc_dflash2_probe_line(report);
    if (line.empty()) return;
    if (nc_dflash2_probe_destination(mode) == NcDflash2ProbeDestination::Stdout) {
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
    } else {
        std::fprintf(stderr, "%s\n", line.c_str());
        std::fflush(stderr);
    }
}

// Runs the probe once for one request. pending_known says the caller holds this request's real
// pending token; when it is false the probe is skipped with status none and no line, because
// drafting from a token nobody computed would report on a different request.
//
// exit_code receives 0 normally and the decision's own code otherwise: 1 only for a parked session
// or a self-contradicting result, which fail closed.
template <typename EngineT>
inline NcDflash2ProbeSeamResult nc_dflash2_probe_seam(EngineT& eng, bool probe_enabled, int requested,
                                                     int pending_token, bool pending_known,
                                                     bool prefill_ok, bool stopped_prefill,
                                                     NcDflash2ProbeStreamMode mode,
                                                     int& exit_code) {
    NcDflash2ProbeSeamResult out;
    exit_code = 0;
    if (!probe_enabled) return out;  // absent flag: nothing is read, built or printed

    std::string absorb_why;
    const Dflash2PromptAbsorbState absorb_before = eng.dflash2_prompt_absorb_state(absorb_why);
    const int64_t cur_pos = (int64_t)eng.cur_pos();

    NcDflash2ProbeInputs in;
    in.probe_enabled = true;
    in.absorb = static_cast<NcDflash2ProbeAbsorb>(static_cast<int>(absorb_before));
    in.cur_pos = cur_pos;
    in.max_chunk = eng.max_chunk();
    // Derived above, and only inside the guard that proves it. A non-Ready session or a position
    // below the block gets the Empty/0 sentinel, which the table never reads because it refuses on
    // the absorb token or cur_pos_below_block first.
    const NcDflash2ProbeRingFactsDerived ring =
        nc_dflash2_probe_ring_facts_from_ready(in.absorb, cur_pos);
    in.ring_phase = ring.phase;
    in.ring_end = ring.end;
    in.requested = requested;
    in.prefill_succeeded = prefill_ok;
    in.stopped_prefill = stopped_prefill;

    NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
    // Only a decision that admits the block reaches the device. Everything else - off, skipped,
    // refused, parked - has already been classified by the table, and calling the step anyway would
    // risk its own early returns being misread as an abandoned block: the no-session and no-weights
    // guard at nc_engine.cu:3827-3831, and the parked, weights-loaded and taps-enabled preconditions
    // it hands the wiring gate at nc_engine.cu:4007-4010.
    const bool admitted = d.status == NcDflash2ProbeStatus::None && !d.line_suppressed &&
                          prefill_ok && !stopped_prefill;
    if (!admitted) {
        out.report = nc_dflash2_probe_report(d, nullptr, nullptr);
        out.ran = d.status != NcDflash2ProbeStatus::None;
        exit_code = d.exit_code;
        nc_dflash2_probe_emit(out.report, mode);
        return out;
    }
    if (!pending_known) {
        // Skip: no real pending token for this request. Status none, no line, no device work - the
        // same treatment a stopped prefill gets, and the JSON member still says enabled/none.
        out.report = nc_dflash2_probe_report(d, nullptr, nullptr);
        out.ran = false;
        exit_code = 0;
        return out;
    }

    Dflash2DraftStepResult step;
    std::string step_err;
    const bool ok = eng.dflash2_draft_probe_step(pending_token, step, step_err);

    if (ok) {
        in.step.outcome = NcDflash2ProbeStatus::Drafted;
        in.step.requested_slots = step.requested_slots;
        in.step.produced_slots = step.produced_slots;
        in.step.verify_slots = step.verify_slots;
        in.step.verified = step.verified;
        in.step.accepted_drafts = step.accepted_drafts;
        in.step.committed_rows = step.committed_rows;
        in.step.why.clear();
    } else {
        std::string after_why;
        const Dflash2PromptAbsorbState absorb_after = eng.dflash2_prompt_absorb_state(after_why);
        in.step.outcome = nc_dflash2_probe_classify_failure(
            static_cast<NcDflash2ProbeAbsorb>(static_cast<int>(absorb_after)));
        in.step.why = step_err.empty() ? after_why : step_err;
    }

    d = nc_dflash2_probe_decide(in);
    out.ran = true;
    // The step's ids and probs are its own members, so the report owns a copy and no pointer
    // survives into a later request. A failed step has no slots to report, so it passes null and
    // the builder fails closed.
    out.report = ok ? nc_dflash2_probe_report(d, step.ids, step.probs)
                    : nc_dflash2_probe_report(d, nullptr, nullptr);
    exit_code = d.exit_code;
    nc_dflash2_probe_emit(out.report, mode);
    return out;
}

// Why a nonzero exit_code means the request must not continue. A parked session cannot draft again
// until it is reset, and a self-contradicting result means the block's own numbers disagree; in both
// cases decoding anyway would report a turned-down probe as an ordinary completion. Every caller
// fails closed on this and none may ignore the code, which is why the text lives here once.
inline std::string nc_dflash2_probe_fail_closed_message(const NcDflash2ProbeSeamResult& r) {
    std::string out = "dflash2 draft probe failed closed: status=";
    out += nc_dflash2_probe_status_name(r.report.status);
    if (!r.report.why.empty()) {
        out += " why=";
        out += nc_dflash2_probe_why_token(r.report.why);
    }
    return out;
}

// The body member for this probe state, comma included, empty when the probe is off. A null report
// is the "enabled, nothing has run yet" answer that health and props give; passing it never
// overwrites a per-request result, because the process keeps no such state.
inline std::string nc_dflash2_probe_body_member(bool enabled, const NcDflash2ProbeSeamResult* r) {
    return nc_dflash2_probe_json_member(enabled, r == nullptr ? nullptr : &r->report);
}

}  // namespace strata::nemochonk
