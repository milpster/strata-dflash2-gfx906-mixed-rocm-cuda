// engine/include/strata/nemochonk/nc_dflash2_probe_report.hpp
//
// Host-only (CUDA-free) reporting contract for the opt-in --dflash2-draft-probe run: the state -> (status, exit,
// message) table, the DPROBE line, the additive JSON object, the next-request ring transition and the verify bracket
// guard. Stdlib only; no CUDA, cuBLAS, filesystem or tensor-backend include, so it builds and runs on a CPU-only box.
//
// WIRED. nc_dflash2_probe_seam.hpp includes this header and every caller goes through that one seam: the one-shot
// and --serve paths in nc_main.cpp, and the HTTP request path in nc_http_server.hpp. The seam prints the DPROBE line
// and appends the additive JSON object; this header only decides what they say. It allocates, launches, synchronizes
// and mutates nothing, and nothing here touches a device.
//
// Where the two outputs go. The DPROBE line follows the stream: stdout for --serve, whose line protocol it is, and
// stderr for one-shot (stdout is the answer text), --bench (refused at argument level) and HTTP (which carries the
// JSON object in the body instead). The JSON object is additive and non-stream only: it reaches a chat completion
// body, /health, /v1/health and /props, and never the shared tail that feeds the SSE chunk.
//
// When --dflash2-draft-probe is absent, the seam returns before reading any of this and emits an empty member, so the
// default path stays byte-identical to the build without the probe.
//
// What the probe is. --dflash2-draft-probe N (nc_tensorfold_cli.hpp) drafts from the TensorFold draft weights and
// reports what the draft block produced. It verifies nothing: the target is not run on the drafted rows, so there is
// no accepted count and no committed span. The report therefore never carries an accepted figure, and "drafted" means
// verified=false, accepted_drafts=-1, committed_rows=-1 - never accepted=0, which only a verify can produce.
//
// Three counts, kept apart (see nc_tensorfold_cli.hpp for the same split at the argument level):
//   n_requested     the flag's N, 1..15;
//   n_eff           the drafts this run fills, min(N, resolved max_chunk - 1, nc_max_verify_drafts_live);
//   produced_slots  the fixed 15 draft slots of the 16-row block, whatever N is. It is a capacity, not a count of
//                   slots this run filled.
//
// Statuses. drafted: the block completed and its ids/probs were validated. refused: the probe declined before it
// started (a precondition, or a prepare refusal inside the step) or a caller bug was caught; nothing changed, or the
// step changed nothing because it never started. abandoned: the block started and was given up; the ring is poisoned.
// parked: a drain could not be proven, so the session and the process are terminal. none: no probe has run yet.
//
// Exit codes. Unchanged 0, 1 and 2. drafted, refused and a clean-drain abandoned all exit 0 and carry their status,
// so a probe that declined never turns a served request into a failure. A parked session fails closed with 1. The
// count's own argument error stays 2 (nc_tensorfold_draft_probe_count_ok refuses it before any load), and the caller
// borrows 2 here for the same fault so a garbage count can never be printed as if it were a request. A count that
// leaves no verify slot keeps the load's own chunk refusal at exit 1 (nc_tensorfold_draft_probe_chunk_ok).
//
// Caller faults print no DPROBE line. A line is a description of a probe run, and three faults are not runs:
//   - a requested count outside 1..15,
//   - a chunk too small to leave a verify slot (n_eff 0),
//   - a step result that contradicts the draft-only contract, or a drafted report built without its slots.
// Each sets NcDflash2ProbeDecision::line_suppressed, and nc_dflash2_probe_line returns an empty string that a seam
// prints as nothing. Two reasons, both about not printing a number a reader would trust: the first two have no valid
// value for a pinned count field (n_eff=0 is outside 1..5, and stating anything else would be false), and the third
// has no ids or probs to describe. The JSON object still carries the status and the why, so a client is told either
// way. A refusal that is a real probe outcome (an unready absorb state, a short position, a ring that cannot continue)
// is a run that declined, keeps its line, and exits 0.
//
// Destinations. The DPROBE line goes to stdout ONLY for the --serve line protocol. One-shot stdout is the generated
// answer text, --bench stdout is the pp/tg table and HTTP answers are JSON bodies, so those three log the line to
// stderr and never to stdout.
//
// The probe never calls save_prefix_checkpoint and never calls reset_ring at the seam. A reset there would leave the
// ring Empty with end 0 while cur_pos is above 0, which no later request could continue; reuse_prefix plus
// reset_state is what the caller does instead, and reset_state drains both streams.
#pragma once

#include "strata/nemochonk/nc_verify_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::nemochonk {

// The requested count ceiling and the fixed capacity, both from the shared verify plan rather than new literals.
inline constexpr int nc_dflash2_probe_requested_max = nc_max_verify_drafts_tensorfold;  // 15
inline constexpr int nc_dflash2_probe_produced_slots = nc_max_verify_drafts_tensorfold;  // 15
inline constexpr int nc_dflash2_probe_live_verify_drafts = nc_max_verify_drafts_live;    // 5
// The ring must hold one whole block before a probe can draft from its committed end. Named for this header
// because nc_dflash2_draft_probe_wiring.hpp declares its own rule of the same value under the shorter name.
inline constexpr int nc_dflash2_probe_report_min_cur_pos = nc_max_verify_rows;  // 16

static_assert(nc_dflash2_probe_requested_max == 15,
              "the probe requests at most the fifteen draft slots of one TensorFold block");
static_assert(nc_dflash2_probe_produced_slots == 15, "the block always produces fifteen draft slots");
static_assert(nc_dflash2_probe_live_verify_drafts == 5,
              "the report states the live verify cap in force; raising it is a separate measured change");
static_assert(nc_dflash2_probe_report_min_cur_pos == 16,
              "a probe needs a full 16-row block of committed ring rows behind its anchor");

// The report's status, and the outcome a step reports back. One enum, because the caller prints one word: a step
// outcome IS the status, except None, which means "no probe has run yet" and never a step result.
enum class NcDflash2ProbeStatus : uint8_t {
    None = 0,
    Drafted,
    Refused,
    Abandoned,
    Parked,
};

inline const char* nc_dflash2_probe_status_name(NcDflash2ProbeStatus s) noexcept {
    switch (s) {
        case NcDflash2ProbeStatus::None: return "none";
        case NcDflash2ProbeStatus::Drafted: return "drafted";
        case NcDflash2ProbeStatus::Refused: return "refused";
        case NcDflash2ProbeStatus::Abandoned: return "abandoned";
        case NcDflash2ProbeStatus::Parked: return "parked";
    }
    return "unknown";
}

// Mirror of Dflash2PromptAbsorbState (engine/src/nemochonk/nc_dflash2_session.hpp), same enumerators in the same
// order, so a seam passes (NcDflash2ProbeAbsorb)(int)state and this header stays free of the session's includes.
// test_dflash2_probe_report.cpp includes both headers and pins every pair, so a reorder or a new state fails the test
// instead of silently reporting the wrong reason.
enum class NcDflash2ProbeAbsorb : uint8_t {
    NoSession = 0,
    Ready,
    NotInstalled,
    Parked,
    ForwardFailed,
    WeightsNotLoaded,
    TapsDisabled,
    RingNotContinuable,
};

// Why the probe may not draft, as a whitespace-free token for the line's why field. Ready is the only admitting
// value and answers with an empty token. NoSession is refused too: the probe drafts into the session's ring, so a
// load without a session has nothing to probe.
inline const char* nc_dflash2_probe_absorb_token(NcDflash2ProbeAbsorb a) noexcept {
    switch (a) {
        case NcDflash2ProbeAbsorb::NoSession: return "absorb_no_session";
        case NcDflash2ProbeAbsorb::Ready: return "";
        case NcDflash2ProbeAbsorb::NotInstalled: return "absorb_not_installed";
        case NcDflash2ProbeAbsorb::Parked: return "absorb_parked";
        case NcDflash2ProbeAbsorb::ForwardFailed: return "absorb_forward_failed";
        case NcDflash2ProbeAbsorb::WeightsNotLoaded: return "absorb_weights_not_loaded";
        case NcDflash2ProbeAbsorb::TapsDisabled: return "absorb_taps_disabled";
        case NcDflash2ProbeAbsorb::RingNotContinuable: return "absorb_ring_not_continuable";
    }
    return "absorb_unknown";
}

// Mirror of Dflash2RingPhase (nc_dflash2_ring_state.hpp), same enumerators in the same order, pinned by the test.
enum class NcDflash2ProbeRingPhase : uint8_t {
    Empty = 0,
    Committed,
    DraftDirty,
    PendingAbsorb,
    Poisoned,
};

// Where a DPROBE line may go. Stdout is reserved for the --serve line protocol.
enum class NcDflash2ProbeStreamMode : uint8_t {
    OneShot = 0,
    Bench,
    Serve,
    Http,
};

enum class NcDflash2ProbeDestination : uint8_t {
    None = 0,
    Stdout,
    Stderr,
};

// One-shot stdout is the answer text and --bench stdout is the pp/tg table, so only --serve writes the line to
// stdout. HTTP logs it to stderr and carries the JSON object in the body instead.
inline NcDflash2ProbeDestination nc_dflash2_probe_destination(NcDflash2ProbeStreamMode mode) noexcept {
    switch (mode) {
        case NcDflash2ProbeStreamMode::OneShot: return NcDflash2ProbeDestination::Stderr;
        case NcDflash2ProbeStreamMode::Bench: return NcDflash2ProbeDestination::Stderr;
        case NcDflash2ProbeStreamMode::Serve: return NcDflash2ProbeDestination::Stdout;
        case NcDflash2ProbeStreamMode::Http: return NcDflash2ProbeDestination::Stderr;
    }
    return NcDflash2ProbeDestination::None;
}

// What one draft step reported. Mirrors the fields of Dflash2DraftStepResult that a report needs, filled by the seam
// from the step's own result; nothing here is recomputed from a pointer or a device read.
struct NcDflash2ProbeStepResult {
    NcDflash2ProbeStatus outcome = NcDflash2ProbeStatus::None;
    int requested_slots = 0;
    int produced_slots = 0;
    int verify_slots = 0;
    bool verified = false;
    int accepted_drafts = -1;
    int committed_rows = -1;
    std::string why;
};

// Everything the decision reads. All of it is a host fact the seam already holds: the parsed flags, the session's
// absorb state, the resolved chunk, the target position, the ring the prefill left and the step's own result.
struct NcDflash2ProbeInputs {
    bool probe_enabled = false;
    NcDflash2ProbeAbsorb absorb = NcDflash2ProbeAbsorb::NoSession;
    int64_t cur_pos = 0;
    int max_chunk = 0;
    NcDflash2ProbeRingPhase ring_phase = NcDflash2ProbeRingPhase::Empty;
    uint32_t ring_end = 0;
    int requested = 0;
    bool prefill_succeeded = false;
    bool stopped_prefill = false;
    NcDflash2ProbeStepResult step;
};

struct NcDflash2ProbeDecision {
    NcDflash2ProbeStatus status = NcDflash2ProbeStatus::None;
    int exit_code = 0;
    int requested = 0;
    int n_eff = 0;
    std::string why;
    // This fault must not print a DPROBE line. It is set for the three faults that are caller bugs rather than probe
    // outcomes a line can describe: a requested count outside 1..15, a chunk too small to leave a verify slot, and a
    // step result that contradicts its own contract. The JSON object still carries the status, so a client is told.
    bool line_suppressed = false;
};

// The drafts a run fills: min(requested, max_chunk - 1, live cap), never negative. This is the shared
// nc_max_verify_drafts rule, so the probe cannot fill more drafts than the target could check, and an unresolved
// chunk (0, the parsed value before auto resolution) yields zero.
inline int nc_dflash2_probe_effective_drafts(int requested, int max_chunk) {
    return nc_max_verify_drafts(requested, max_chunk, nc_dflash2_probe_live_verify_drafts);
}

// A drafted step must report the not-verified triple. accepted_drafts == 0 means a verify compared and matched
// nothing, and committed_rows == 1 means it committed the base row; a draft-only probe can produce neither, so
// either value here is a caller bug that would print a verified figure the run never had.
//
// expected_requested and expected_n_eff are the decision's own numbers, and the step's slots must agree with them.
// The report prints the decision's n_eff as verify_slots, so a step stating a different slot count is not surfaced
// anywhere unless it is caught here: its ids would be reported beside a verify_slots figure it never produced. Both
// are checked because the step's requested count is the flag N and its verify_slots is nc_max_verify_drafts(N,
// max_chunk) - the same rule the decision applies - so a disagreement means one of the two was built wrong.
inline bool nc_dflash2_probe_step_result_ok(const NcDflash2ProbeStepResult& r, int expected_requested,
                                           int expected_n_eff, std::string& why) {
    why.clear();
    if (r.outcome != NcDflash2ProbeStatus::Drafted) {
        why = "not_drafted";
        return false;
    }
    if (r.requested_slots != expected_requested) {
        why = "result_requested_slots_mismatch";
        return false;
    }
    if (r.verify_slots != expected_n_eff) {
        why = "result_verify_slots_mismatch";
        return false;
    }
    if (r.verified) {
        why = "result_claims_verified";
        return false;
    }
    if (r.accepted_drafts != -1) {
        why = "result_states_accepted_drafts";
        return false;
    }
    if (r.committed_rows != -1) {
        why = "result_states_committed_rows";
        return false;
    }
    // Covers verify_slots too: it was required to equal expected_n_eff, which the decision already bounded to 1..5,
    // so a slot count outside the 16-row block is impossible past the two checks above and needs no third one.
    if (r.produced_slots != nc_dflash2_probe_produced_slots) {
        why = "result_produced_slots_not_block";
        return false;
    }
    return true;
}

// The precondition and outcome table. Checked in this order, so the first thing a reader gets is the first thing that
// was wrong:
//   1. not enabled                 none,     0, no line at all
//   2. requested outside 1..15     refused,  2, requested_out_of_range  (defensive; the flag loop refuses this first)
//   3. stopped prefill             none,     0, no line (the probe is skipped, not attempted)
//   4. prefill failed              none,     0, no line (skipped: there is no prompt to draft from)
//   5. absorb Parked               parked,   1, absorb_parked
//   6. absorb not Ready            refused,  0, the absorb token
//   7. cur_pos < 16                refused,  0, cur_pos_below_block
//   8. ring not Committed          refused,  0, the ring token
//   9. ring end != cur_pos         refused,  0, ring_end_mismatch
//  10. n_eff < 1                   refused,  1, no_verify_slots
//  11. step None                   none,     0, no line (the step has not run yet)
//  12. step Refused                refused,  0, the step's own why
//  13. step Drafted, fields wrong  refused,  1, result_inconsistent (fail closed, NO line)
//                                  fields: the not-verified triple, requested_slots == N, verify_slots == n_eff,
//                                  produced_slots == 15
//  14. step Drafted                drafted,  0, empty why
//  15. step Abandoned              abandoned,0, the step's own why
//  16. step Parked                 parked,   1, the step's own why
inline NcDflash2ProbeDecision nc_dflash2_probe_decide(const NcDflash2ProbeInputs& in) {
    NcDflash2ProbeDecision d;
    d.requested = in.requested;
    d.n_eff = nc_dflash2_probe_effective_drafts(in.requested, in.max_chunk);
    const auto refuse = [&d](const char* why) {
        d.status = NcDflash2ProbeStatus::Refused;
        d.exit_code = 0;
        d.why = why;
        return d;
    };
    if (!in.probe_enabled) {
        d.status = NcDflash2ProbeStatus::None;
        d.exit_code = 0;
        d.n_eff = 0;
        return d;
    }
    if (in.requested < 1 || in.requested > nc_dflash2_probe_requested_max) {
        d.status = NcDflash2ProbeStatus::Refused;
        d.exit_code = 2;
        d.why = "requested_out_of_range";
        d.line_suppressed = true;
        return d;
    }
    // A stop and a failed prefill are skips, not refusals: the seam is only reached after a finished, non-stopped
    // prefill, so these two are the defensive net for a caller that reaches the decision out of order. Nothing ran, so
    // no line is printed - a status word here would claim a probe was attempted and declined.
    if (in.stopped_prefill || !in.prefill_succeeded) {
        d.status = NcDflash2ProbeStatus::None;
        d.exit_code = 0;
        d.n_eff = 0;
        d.why.clear();
        return d;
    }
    if (in.absorb == NcDflash2ProbeAbsorb::Parked) {
        d.status = NcDflash2ProbeStatus::Parked;
        d.exit_code = 1;
        d.why = nc_dflash2_probe_absorb_token(in.absorb);
        return d;
    }
    if (in.absorb != NcDflash2ProbeAbsorb::Ready) return refuse(nc_dflash2_probe_absorb_token(in.absorb));
    if (in.cur_pos < (int64_t)nc_dflash2_probe_report_min_cur_pos) return refuse("cur_pos_below_block");
    switch (in.ring_phase) {
        case NcDflash2ProbeRingPhase::Committed: break;
        case NcDflash2ProbeRingPhase::Empty: return refuse("ring_empty");
        case NcDflash2ProbeRingPhase::DraftDirty: return refuse("ring_draft_dirty");
        case NcDflash2ProbeRingPhase::PendingAbsorb: return refuse("ring_pending_absorb");
        case NcDflash2ProbeRingPhase::Poisoned: return refuse("ring_poisoned");
    }
    if (in.cur_pos > (int64_t)UINT32_MAX || in.ring_end != (uint32_t)in.cur_pos) return refuse("ring_end_mismatch");
    // A count that leaves no verify slot is the load's own chunk refusal, so it keeps that refusal's exit 1 rather
    // than reporting a probe that ran. The load (nc_tensorfold_draft_probe_chunk_ok) refuses N > max_chunk - 1 first,
    // so this is the defensive second net for a seam that calls the decision without that check.
    if (d.n_eff < 1) {
        d.status = NcDflash2ProbeStatus::Refused;
        d.exit_code = 1;
        d.why = "no_verify_slots";
        d.line_suppressed = true;
        return d;
    }

    switch (in.step.outcome) {
        case NcDflash2ProbeStatus::None:
            d.status = NcDflash2ProbeStatus::None;
            d.exit_code = 0;
            return d;
        case NcDflash2ProbeStatus::Refused:
            return refuse(in.step.why.empty() ? "step_refused" : in.step.why.c_str());
        case NcDflash2ProbeStatus::Drafted: {
            std::string bad;
            if (!nc_dflash2_probe_step_result_ok(in.step, in.requested, d.n_eff, bad)) {
                // The step contradicts the draft-only contract (claimed verified, stated an accepted or committed
                // figure, or a slot count that disagrees with the block). No line: its fields would describe a run
                // this result does not describe. The JSON still reports the refusal.
                d.status = NcDflash2ProbeStatus::Refused;
                d.exit_code = 1;
                d.why = "result_inconsistent";
                d.line_suppressed = true;
                return d;
            }
            d.status = NcDflash2ProbeStatus::Drafted;
            d.exit_code = 0;
            d.why.clear();
            return d;
        }
        case NcDflash2ProbeStatus::Abandoned:
            d.status = NcDflash2ProbeStatus::Abandoned;
            d.exit_code = 0;
            d.why = in.step.why;
            return d;
        case NcDflash2ProbeStatus::Parked:
            d.status = NcDflash2ProbeStatus::Parked;
            d.exit_code = 1;
            d.why = in.step.why;
            return d;
    }
    return refuse("step_unknown");
}

// One run's report, as the line and the JSON object print it. produced_slots is the block's capacity, always 15;
// verify_slots is n_eff for a drafted run and 0 otherwise; ids and probs are only meaningful for a drafted run.
//
// slots_valid says the builder copied real ids and probs from the step. It is true only for a drafted report that was
// given both slot arrays; a report claiming drafted without them would print ids=0,0,... probs=0,0,... as if the
// selector had produced token 0 fifteen times. Such a report is refused by the builder (below) and, if one is
// assembled by hand anyway, it prints no line and no JSON arrays.
struct NcDflash2ProbeReport {
    int n_requested = 0;
    int n_eff = 0;
    int produced_slots = 0;
    int verify_slots = 0;
    NcDflash2ProbeStatus status = NcDflash2ProbeStatus::None;
    bool slots_valid = false;
    bool line_suppressed = false;
    uint32_t ids[nc_dflash2_probe_produced_slots] = {};
    float probs[nc_dflash2_probe_produced_slots] = {};
    std::string why;
};

// Builds the report from a decision and the step's fifteen ids and probs (null for a run that drafted nothing). The
// slot arrays are copied only for a drafted run, so a refusal or an abandonment can never carry stale slots.
//
// A drafted decision with a null slot pointer is a caller bug, not a probe outcome: there is no id or probability to
// report, and the zero-filled arrays would read as fifteen real token-0 drafts. It fails closed here into the same
// refusal shape as the other caller bugs - status refused, why result_inconsistent, no line - so neither the line nor
// the JSON object can present fabricated slots.
inline NcDflash2ProbeReport nc_dflash2_probe_report(const NcDflash2ProbeDecision& d, const uint32_t* ids,
                                                    const float* probs) {
    NcDflash2ProbeReport r;
    r.n_requested = d.requested;
    r.n_eff = d.n_eff;
    r.produced_slots = nc_dflash2_probe_produced_slots;
    r.status = d.status;
    r.verify_slots = d.status == NcDflash2ProbeStatus::Drafted ? d.n_eff : 0;
    r.why = d.why;
    r.line_suppressed = d.line_suppressed;
    if (d.status == NcDflash2ProbeStatus::Drafted) {
        if (ids == nullptr || probs == nullptr) {
            r.status = NcDflash2ProbeStatus::Refused;
            r.verify_slots = 0;
            r.why = "result_inconsistent";
            r.line_suppressed = true;
            r.slots_valid = false;
            return r;
        }
        for (int i = 0; i < nc_dflash2_probe_produced_slots; ++i) {
            r.ids[i] = ids[i];
            r.probs[i] = probs[i];
        }
        r.slots_valid = true;
    }
    return r;
}

namespace nc_dflash2_probe_detail {

// Two formatted floats into one string, so a probs field is built with the same %.9g precision the line pins.
inline void append_g9(std::string& out, float v) {
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%.9g", (double)v);
    if (n <= 0) {
        out += "0";
        return;
    }
    const size_t max_len = sizeof(buf) - 1;
    out.append(buf, (size_t)n < max_len ? (size_t)n : max_len);
}

}  // namespace nc_dflash2_probe_detail

// The line's why field: a whitespace-free, printable-ASCII token. Bytes outside 0x21..0x7E (spaces, tabs, newlines,
// every other control byte and every non-ASCII byte) become '_', so the line always splits into exactly nine
// whitespace-separated fields. An empty value prints as '-'.
inline std::string nc_dflash2_probe_why_token(const std::string& why) {
    if (why.empty()) return "-";
    std::string out;
    out.reserve(why.size());
    for (const char raw : why) {
        const unsigned char c = (unsigned char)raw;
        out.push_back((c < 0x21u || c > 0x7Eu) ? '_' : (char)c);
    }
    return out;
}

// True when the report can be printed as a DPROBE line without leaving the pinned grammar: a status that is not none,
// n_requested in 1..15, n_eff in 1..5, produced_slots exactly 15, verify_slots exactly n_eff for a drafted run and 0
// otherwise, and real slots behind a drafted status.
//
// A report that fails this prints no line rather than a line whose fields do not mean what the grammar says. Three
// classes reach here and all three are deliberately silent on the line:
//   - the caller-bug faults (requested outside 1..15, no verify slot left, a self-contradicting step result, a drafted
//     report built without its slots). They carry line_suppressed and their own exit code and message, and the JSON
//     object still reports them.
//   - a hand-built report whose count fields are outside the pin (n_eff 0, requested 16, produced_slots 16,
//     verify_slots not n_eff). n_eff=0 is outside 1..5 and stating any other number for it would be false.
//   - a drafted report whose slots were never copied, which would otherwise print fifteen token-0 ids as if they were
//     real drafts.
// In every case the fields a reader would trust are absent, which is the only safe thing to print.
inline bool nc_dflash2_probe_report_grammar_ok(const NcDflash2ProbeReport& r) {
    if (r.line_suppressed) return false;
    if (r.status == NcDflash2ProbeStatus::None) return false;
    if (r.produced_slots != nc_dflash2_probe_produced_slots) return false;
    if (r.n_requested < 1 || r.n_requested > nc_dflash2_probe_requested_max) return false;
    if (r.n_eff < 1 || r.n_eff > nc_dflash2_probe_live_verify_drafts) return false;
    if (r.status == NcDflash2ProbeStatus::Drafted && !r.slots_valid) return false;
    const int want_verify = r.status == NcDflash2ProbeStatus::Drafted ? r.n_eff : 0;
    return r.verify_slots == want_verify;
}

// The DPROBE line: exactly nine whitespace-separated fields, single spaces, no trailing space.
//   DPROBE n_requested=<1..15> n_eff=<1..5> produced_slots=15 verify_slots=<0|n_eff> status=<word>
//          ids=<15 csv|-> probs=<15 csv|-> why=<token|->
// ids and probs are fifteen comma-separated values only for a drafted run and '-' otherwise. A report outside the
// grammar yields an empty string, so a seam that prints it prints nothing.
inline std::string nc_dflash2_probe_line(const NcDflash2ProbeReport& r) {
    if (!nc_dflash2_probe_report_grammar_ok(r)) return std::string();
    std::string out;
    out.reserve(256);
    out += "DPROBE n_requested=";
    out += std::to_string(r.n_requested);
    out += " n_eff=";
    out += std::to_string(r.n_eff);
    out += " produced_slots=";
    out += std::to_string(r.produced_slots);
    out += " verify_slots=";
    out += std::to_string(r.verify_slots);
    out += " status=";
    out += nc_dflash2_probe_status_name(r.status);
    const bool slots = r.status == NcDflash2ProbeStatus::Drafted;
    out += " ids=";
    if (slots) {
        for (int i = 0; i < nc_dflash2_probe_produced_slots; ++i) {
            if (i != 0) out.push_back(',');
            out += std::to_string(r.ids[i]);
        }
    } else {
        out.push_back('-');
    }
    out += " probs=";
    if (slots) {
        for (int i = 0; i < nc_dflash2_probe_produced_slots; ++i) {
            if (i != 0) out.push_back(',');
            nc_dflash2_probe_detail::append_g9(out, r.probs[i]);
        }
    } else {
        out.push_back('-');
    }
    out += " why=";
    out += nc_dflash2_probe_why_token(r.why);
    return out;
}

namespace nc_dflash2_probe_detail {

// The JSON escapes a token needs: quote, backslash and every byte below 0x20 as \u00XX. Bytes at or above 0x80 are
// passed through unchanged, so a UTF-8 why stays readable; the line's own sanitizer is what makes a token printable.
inline std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (const char raw : in) {
        const unsigned char c = (unsigned char)raw;
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

}  // namespace nc_dflash2_probe_detail

// The additive JSON object, one value, never a fragment of a longer one. A load without the probe gets an empty
// string, so appending it leaves every /health, /v1/health, /props and non-stream body byte-identical. A load with the
// probe that has not run one yet reports enabled with status none, so a client can tell "off" from "on, nothing yet".
// A drafted object carries ids and probs as arrays of numbers (probs at the line's %.9g precision); a refused,
// abandoned or parked object carries empty arrays and its why.
//
// The object is NOT suppressed when the line is. A caller-bug fault sets line_suppressed, which keeps a DPROBE line
// off the stream, but a client still has to learn what happened, and a JSON member is the right place for it: the
// status and the why travel, and the arrays stay empty because there is nothing to report. That asymmetry is the
// design, not an oversight.
//
// It belongs in the non-stream body only. The streamed chunk that feeds SSE is built by a different tail, and the
// object must never be appended there: a streamed body has no place for a member that arrives after the client has
// already read choices, and a shared tail would change the off path too.
inline std::string nc_dflash2_probe_json_object(bool enabled, const NcDflash2ProbeReport* r) {
    if (!enabled) return std::string();
    if (r == nullptr || r->status == NcDflash2ProbeStatus::None) {
        return std::string("{\"enabled\":true,\"status\":\"none\"}");
    }
    std::string out;
    out.reserve(320);
    out += "{\"enabled\":true,\"status\":\"";
    out += nc_dflash2_probe_status_name(r->status);
    out += "\",\"n_requested\":";
    out += std::to_string(r->n_requested);
    out += ",\"n_eff\":";
    out += std::to_string(r->n_eff);
    out += ",\"produced_slots\":";
    out += std::to_string(r->produced_slots);
    out += ",\"verify_slots\":";
    out += std::to_string(r->verify_slots);
    // A drafted object carries the ids and probs its step produced. A drafted report that was built without them, or
    // one whose fault suppressed the line, carries empty arrays: never fifteen fabricated token-0 values.
    const bool slots = r->status == NcDflash2ProbeStatus::Drafted && r->slots_valid;
    out += ",\"ids\":[";
    if (slots) {
        for (int i = 0; i < nc_dflash2_probe_produced_slots; ++i) {
            if (i != 0) out.push_back(',');
            out += std::to_string(r->ids[i]);
        }
    }
    out += "],\"probs\":[";
    if (slots) {
        for (int i = 0; i < nc_dflash2_probe_produced_slots; ++i) {
            if (i != 0) out.push_back(',');
            nc_dflash2_probe_detail::append_g9(out, r->probs[i]);
        }
    }
    out += "],\"why\":\"";
    out += nc_dflash2_probe_detail::json_escape(r->why);
    out += "\"}";
    return out;
}

// The object as a body member, comma included, or an empty string when the probe is off. Appending this to a
// non-stream body is the whole wiring: an empty result appends nothing and the off path stays byte-identical.
inline std::string nc_dflash2_probe_json_member(bool enabled, const NcDflash2ProbeReport* r) {
    const std::string object = nc_dflash2_probe_json_object(enabled, r);
    if (object.empty()) return object;
    return std::string(",\"dflash2_probe\":") + object;
}

// What the next request must do after this probe, as one table so the seam cannot invent a different one.
//
//   drafted    the ring is left DraftDirty with a residue past the committed end, so the next request asks the server
//              to reuse the prefix and resets the state, which drains both streams and prefills from 0.
//   refused    nothing changed: no reuse, no reset, no full prefill.
//   abandoned  the draft block was given up and the ring is Poisoned, so the next request resets the state and
//              prefills from 0. The abandoned request itself still exits 0.
//   parked     terminal: the session is parked for the life of the process, so nothing is reset, nothing is reused
//              and no later request runs.
//   none       nothing ran, so nothing changed.
//
// reset_ring_at_seam and save_prefix_checkpoint are always false and exist so a test can hold them: a reset at the
// seam would leave the ring Empty with end 0 while cur_pos is above 0, and the probe never checkpoints.
struct NcDflash2ProbeNextRequest {
    NcDflash2ProbeRingPhase ring_after = NcDflash2ProbeRingPhase::Empty;
    bool reuse_prefix = false;
    bool reset_state = false;
    bool full_prefill = false;
    bool terminal = false;
    bool reset_ring_at_seam = false;
    bool save_prefix_checkpoint = false;
};

inline NcDflash2ProbeNextRequest nc_dflash2_probe_next_request(NcDflash2ProbeStatus status,
                                                              NcDflash2ProbeRingPhase ring_now) {
    NcDflash2ProbeNextRequest n;
    n.ring_after = ring_now;
    switch (status) {
        case NcDflash2ProbeStatus::None:
        case NcDflash2ProbeStatus::Refused:
            break;
        case NcDflash2ProbeStatus::Drafted:
            n.ring_after = NcDflash2ProbeRingPhase::DraftDirty;
            n.reuse_prefix = true;
            n.reset_state = true;
            n.full_prefill = true;
            break;
        case NcDflash2ProbeStatus::Abandoned:
            n.ring_after = NcDflash2ProbeRingPhase::Poisoned;
            n.reset_state = true;
            n.full_prefill = true;
            break;
        case NcDflash2ProbeStatus::Parked:
            n.ring_after = NcDflash2ProbeRingPhase::Poisoned;
            n.terminal = true;
            break;
    }
    return n;
}

// The verify bracket for a future B-mode run: sets record_gdp_hist and defer_final_sync for its scope and restores
// both on every way out - a normal return, an early false return, and a throw. The engine's own bracket
// (NcEngine::step_mtp_impl) is two assignments with no guard, so a forward that fails or throws between them leaves
// the history-recording and the deferred-sync flags set for every later forward; this type is what a B-mode seam
// would use instead. Pin A never touches either flag, so nothing calls it yet.
//
// It stores references and is neither copyable nor movable, so it cannot outlive its scope or be copied into one.
class NcDflash2VerifyBracketGuard {
public:
    NcDflash2VerifyBracketGuard(bool& record_gdp_hist, bool& defer_final_sync, bool record_value,
                                bool defer_value) noexcept
        : record_(record_gdp_hist),
          defer_(defer_final_sync),
          record_before_(record_gdp_hist),
          defer_before_(defer_final_sync),
          armed_(true) {
        record_ = record_value;
        defer_ = defer_value;
    }

    ~NcDflash2VerifyBracketGuard() { restore(); }

    NcDflash2VerifyBracketGuard(const NcDflash2VerifyBracketGuard&) = delete;
    NcDflash2VerifyBracketGuard& operator=(const NcDflash2VerifyBracketGuard&) = delete;
    NcDflash2VerifyBracketGuard(NcDflash2VerifyBracketGuard&&) = delete;
    NcDflash2VerifyBracketGuard& operator=(NcDflash2VerifyBracketGuard&&) = delete;

    // Restores both saved values. Idempotent: a second call restores nothing.
    void restore() noexcept {
        if (!armed_) return;
        armed_ = false;
        record_ = record_before_;
        defer_ = defer_before_;
    }

    // Disarms without restoring, for a caller that has already restored the values itself.
    void dismiss() noexcept { armed_ = false; }

    bool armed() const noexcept { return armed_; }

private:
    bool& record_;
    bool& defer_;
    bool record_before_;
    bool defer_before_;
    bool armed_;
};

// --bench has no probe seam: the bench path runs pp/tg sweeps and prints its own table to stdout, so a probe flag
// there would do nothing and say nothing. Refused at argument level with exit 2, which is the caller's to apply.
inline bool nc_dflash2_probe_bench_flags_ok(bool probe_present, bool bench_requested, std::string& err) {
    if (probe_present && bench_requested) {
        err = "--dflash2-draft-probe has no seam in the --bench path: the bench prints its own pp/tg table to stdout "
              "and would neither draft nor report, so the run would measure nothing. Drop one of them";
        return false;
    }
    return true;
}

}  // namespace strata::nemochonk
