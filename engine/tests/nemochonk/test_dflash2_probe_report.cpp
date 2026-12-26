// engine/tests/nemochonk/test_dflash2_probe_report.cpp
//
// Host-only (CUDA-free) checks for engine/include/strata/nemochonk/nc_dflash2_probe_report.hpp: the state ->
// (status, exit, message) table, the nine-field DPROBE line, the additive JSON object, the next-request ring
// transition and the verify bracket guard. Nothing here runs a GPU, a draft block or a server: every value is passed
// in, and the mirrors of the session's absorb state and the ring's phases are pinned against the real enums.
#include "strata/nemochonk/nc_dflash2_probe_report.hpp"

#include "../../src/nemochonk/nc_dflash2_session.hpp"
#include "strata/nemochonk/nc_dflash2_ring_state.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace strata::nemochonk;

namespace {

int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

#define CHECK_STR(got, want) do { \
    const std::string g_ = (got); \
    const std::string w_ = (want); \
    if (g_ != w_) { \
        std::fprintf(stderr, "FAIL %s:%d: got [[%s]] want [[%s]]\n", __FILE__, __LINE__, g_.c_str(), w_.c_str()); \
        ++g_failures; \
    } \
} while (0)

std::vector<std::string> split_spaces(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (const char c : s) {
        if (c == ' ') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (const char c : s) {
        if (c == ',') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

// A line the grammar admits: eight name=value fields after DPROBE, single spaces, no leading or trailing space.
void check_line_grammar(const std::string& line, const char* what) {
    if (line.empty()) {
        std::fprintf(stderr, "FAIL grammar (%s): the line is empty\n", what);
        ++g_failures;
        return;
    }
    if (line.front() == ' ' || line.back() == ' ') {
        std::fprintf(stderr, "FAIL grammar (%s): leading or trailing space in [[%s]]\n", what, line.c_str());
        ++g_failures;
    }
    if (line.find("  ") != std::string::npos) {
        std::fprintf(stderr, "FAIL grammar (%s): double space in [[%s]]\n", what, line.c_str());
        ++g_failures;
    }
    const std::vector<std::string> f = split_spaces(line);
    if (f.size() != 9) {
        std::fprintf(stderr, "FAIL grammar (%s): %zu fields, want 9 in [[%s]]\n", what, f.size(), line.c_str());
        ++g_failures;
        return;
    }
    if (f[0] != "DPROBE") { std::fprintf(stderr, "FAIL grammar (%s): field 0 [[%s]]\n", what, f[0].c_str()); ++g_failures; }
    const char* const prefixes[8] = {"n_requested=", "n_eff=", "produced_slots=", "verify_slots=",
                                     "status=",      "ids=",  "probs=",          "why="};
    for (int i = 1; i < 9; ++i) {
        if (!starts_with(f[(size_t)i], prefixes[i - 1])) {
            std::fprintf(stderr, "FAIL grammar (%s): field %d [[%s]] lacks [[%s]]\n", what, i,
                         f[(size_t)i].c_str(), prefixes[i - 1]);
            ++g_failures;
        }
    }
}

std::string value_of(const std::string& line, const char* prefix) {
    const std::vector<std::string> f = split_spaces(line);
    const std::string p(prefix);
    for (const std::string& fld : f) {
        if (starts_with(fld, p)) return fld.substr(p.size());
    }
    return std::string("<missing>");
}

NcDflash2ProbeInputs ready_inputs() {
    NcDflash2ProbeInputs in;
    in.probe_enabled = true;
    in.absorb = NcDflash2ProbeAbsorb::Ready;
    in.cur_pos = 4096;
    in.max_chunk = 256;
    in.ring_phase = NcDflash2ProbeRingPhase::Committed;
    in.ring_end = 4096;
    in.requested = 5;
    in.prefill_succeeded = true;
    in.stopped_prefill = false;
    in.step.outcome = NcDflash2ProbeStatus::Drafted;
    in.step.requested_slots = 5;
    in.step.produced_slots = 15;
    in.step.verify_slots = 5;
    in.step.verified = false;
    in.step.accepted_drafts = -1;
    in.step.committed_rows = -1;
    return in;
}

NcDflash2ProbeReport drafted_report(int n_requested, int n_eff) {
    NcDflash2ProbeDecision d;
    d.status = NcDflash2ProbeStatus::Drafted;
    d.requested = n_requested;
    d.n_eff = n_eff;
    uint32_t ids[nc_dflash2_probe_produced_slots];
    float probs[nc_dflash2_probe_produced_slots];
    for (int i = 0; i < nc_dflash2_probe_produced_slots; ++i) {
        ids[i] = 1000u + (uint32_t)i;
        probs[i] = 0.5f;
    }
    return nc_dflash2_probe_report(d, ids, probs);
}

// 1. constants and the mirrors of the session's absorb state and the ring's phases.
void test_constants_and_mirrors() {
    CHECK(nc_dflash2_probe_requested_max == 15);
    CHECK(nc_dflash2_probe_produced_slots == 15);
    CHECK(nc_dflash2_probe_live_verify_drafts == 5);
    CHECK(nc_dflash2_probe_report_min_cur_pos == 16);
    CHECK(nc_dflash2_probe_produced_slots == nc_max_verify_drafts_tensorfold);

    const struct { NcDflash2ProbeAbsorb mirror; Dflash2PromptAbsorbState real; const char* name; } absorb[] = {
        {NcDflash2ProbeAbsorb::NoSession, Dflash2PromptAbsorbState::NoSession, "absorb_no_session"},
        {NcDflash2ProbeAbsorb::Ready, Dflash2PromptAbsorbState::Ready, ""},
        {NcDflash2ProbeAbsorb::NotInstalled, Dflash2PromptAbsorbState::NotInstalled, "absorb_not_installed"},
        {NcDflash2ProbeAbsorb::Parked, Dflash2PromptAbsorbState::Parked, "absorb_parked"},
        {NcDflash2ProbeAbsorb::ForwardFailed, Dflash2PromptAbsorbState::ForwardFailed, "absorb_forward_failed"},
        {NcDflash2ProbeAbsorb::WeightsNotLoaded, Dflash2PromptAbsorbState::WeightsNotLoaded,
         "absorb_weights_not_loaded"},
        {NcDflash2ProbeAbsorb::TapsDisabled, Dflash2PromptAbsorbState::TapsDisabled, "absorb_taps_disabled"},
        {NcDflash2ProbeAbsorb::RingNotContinuable, Dflash2PromptAbsorbState::RingNotContinuable,
         "absorb_ring_not_continuable"},
    };
    for (const auto& a : absorb) {
        if ((int)a.mirror != (int)a.real) {
            std::fprintf(stderr, "FAIL mirror absorb %d != real %d\n", (int)a.mirror, (int)a.real);
            ++g_failures;
        }
        CHECK_STR(nc_dflash2_probe_absorb_token(a.mirror), a.name);
    }

    const struct { NcDflash2ProbeRingPhase mirror; Dflash2RingPhase real; } ring[] = {
        {NcDflash2ProbeRingPhase::Empty, Dflash2RingPhase::Empty},
        {NcDflash2ProbeRingPhase::Committed, Dflash2RingPhase::Committed},
        {NcDflash2ProbeRingPhase::DraftDirty, Dflash2RingPhase::DraftDirty},
        {NcDflash2ProbeRingPhase::PendingAbsorb, Dflash2RingPhase::PendingAbsorb},
        {NcDflash2ProbeRingPhase::Poisoned, Dflash2RingPhase::Poisoned},
    };
    for (const auto& r : ring) {
        if ((int)r.mirror != (int)r.real) {
            std::fprintf(stderr, "FAIL mirror ring %d != real %d\n", (int)r.mirror, (int)r.real);
            ++g_failures;
        }
    }
    // The real session type must still be exactly the mirror's shape, and Ready must still be the only state the
    // session calls benign apart from the NoSession the probe refuses.
    CHECK(dflash2_prompt_absorb_state_benign(Dflash2PromptAbsorbState::Ready));
    CHECK(dflash2_prompt_absorb_state_benign(Dflash2PromptAbsorbState::NoSession));
    CHECK_STR(nc_dflash2_probe_absorb_token(NcDflash2ProbeAbsorb::Ready), "");

    std::puts("[PASS 1/16] constants are the shared plan's; every absorb and ring mirror equals the real enum.");
}

// 2. An absent flag changes nothing: no line, no JSON, no exit change.
void test_probe_off_is_byte_identical() {
    NcDflash2ProbeInputs in = ready_inputs();
    in.probe_enabled = false;
    in.absorb = NcDflash2ProbeAbsorb::Parked;          // garbage on purpose: nothing is read
    in.cur_pos = -7;
    in.max_chunk = 0;
    in.ring_phase = NcDflash2ProbeRingPhase::Poisoned;
    in.ring_end = 1;
    in.requested = 999;
    in.prefill_succeeded = false;
    const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
    CHECK(d.status == NcDflash2ProbeStatus::None);
    CHECK(d.exit_code == 0);
    CHECK(d.n_eff == 0);
    CHECK(d.why.empty());
    const NcDflash2ProbeReport r = nc_dflash2_probe_report(d, nullptr, nullptr);
    CHECK_STR(nc_dflash2_probe_line(r), "");
    CHECK(nc_dflash2_probe_json_object(false, &r).empty());
    CHECK(nc_dflash2_probe_json_member(false, &r).empty());
    // Appending the member to a body when the probe is off is the identity.
    const std::string body = "{\"status\":\"ok\",\"arch\":\"nemochonk\"}";
    CHECK_STR(body + nc_dflash2_probe_json_member(false, &r), body);
    std::puts("[PASS 2/16] an absent probe yields no line, no JSON and no exit change; the off body is unchanged.");
}

// 3. Prefill and absorb preconditions, in table order.
void test_prefill_and_absorb_preconditions() {
    // A stopped prefill skips the probe: nothing ran, so nothing is reported and the request is not a failure.
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.stopped_prefill = true;
        in.absorb = NcDflash2ProbeAbsorb::Parked;   // the stop is answered first
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::None);
        CHECK(d.exit_code == 0);
        CHECK(d.n_eff == 0);
        CHECK(d.why.empty());
        const NcDflash2ProbeReport r = nc_dflash2_probe_report(d, nullptr, nullptr);
        CHECK_STR(nc_dflash2_probe_line(r), "");
        CHECK_STR(nc_dflash2_probe_json_object(true, &r), "{\"enabled\":true,\"status\":\"none\"}");
    }
    // A prefill that failed is the same skip for the same reason, and the prefill's own error is already reported.
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.prefill_succeeded = false;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::None);
        CHECK(d.exit_code == 0);
        CHECK(d.n_eff == 0);
        const NcDflash2ProbeReport r = nc_dflash2_probe_report(d, nullptr, nullptr);
        CHECK_STR(nc_dflash2_probe_line(r), "");
    }
    // Parked is the one absorb state that is terminal: exit 1, and the process must not serve on.
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.absorb = NcDflash2ProbeAbsorb::Parked;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Parked);
        CHECK(d.exit_code == 1);
        CHECK_STR(d.why, "absorb_parked");
    }
    // Every other non-Ready state is a refusal, NoSession included: the probe drafts into the session's ring.
    const struct { NcDflash2ProbeAbsorb absorb; const char* why; } refused[] = {
        {NcDflash2ProbeAbsorb::NoSession, "absorb_no_session"},
        {NcDflash2ProbeAbsorb::NotInstalled, "absorb_not_installed"},
        {NcDflash2ProbeAbsorb::ForwardFailed, "absorb_forward_failed"},
        {NcDflash2ProbeAbsorb::WeightsNotLoaded, "absorb_weights_not_loaded"},
        {NcDflash2ProbeAbsorb::TapsDisabled, "absorb_taps_disabled"},
        {NcDflash2ProbeAbsorb::RingNotContinuable, "absorb_ring_not_continuable"},
    };
    for (const auto& c : refused) {
        NcDflash2ProbeInputs in = ready_inputs();
        in.absorb = c.absorb;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Refused);
        CHECK(d.exit_code == 0);
        CHECK_STR(d.why, c.why);
        const NcDflash2ProbeReport r = nc_dflash2_probe_report(d, nullptr, nullptr);
        check_line_grammar(nc_dflash2_probe_line(r), "refused absorb");
        CHECK_STR(value_of(nc_dflash2_probe_line(r), "why="), c.why);
        CHECK_STR(value_of(nc_dflash2_probe_line(r), "ids="), "-");
        CHECK_STR(value_of(nc_dflash2_probe_line(r), "probs="), "-");
        CHECK_STR(value_of(nc_dflash2_probe_line(r), "verify_slots="), "0");
    }
    // Ready plus a finished prefill is the only admitting combination.
    {
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(ready_inputs());
        CHECK(d.status == NcDflash2ProbeStatus::Drafted);
        CHECK(d.exit_code == 0);
        CHECK(d.why.empty());
        CHECK(d.n_eff == 5);
    }
    std::puts("[PASS 3/16] a stopped or failed prefill skips the probe silently; every non-Ready absorb state refuses.");
}

// 4. Position and ring preconditions: cur_pos >= 16 and a committed ring whose end is exactly cur_pos.
void test_position_and_ring_preconditions() {
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.cur_pos = 15;
        in.ring_end = 15;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Refused);
        CHECK_STR(d.why, "cur_pos_below_block");
    }
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.cur_pos = 16;
        in.ring_end = 16;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Drafted);   // the 16-row boundary is admitted
    }
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.cur_pos = -1;
        in.ring_end = 0;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Refused);
        CHECK_STR(d.why, "cur_pos_below_block");
    }
    const struct { NcDflash2ProbeRingPhase phase; const char* why; } phases[] = {
        {NcDflash2ProbeRingPhase::Empty, "ring_empty"},
        {NcDflash2ProbeRingPhase::DraftDirty, "ring_draft_dirty"},
        {NcDflash2ProbeRingPhase::PendingAbsorb, "ring_pending_absorb"},
        {NcDflash2ProbeRingPhase::Poisoned, "ring_poisoned"},
    };
    for (const auto& p : phases) {
        NcDflash2ProbeInputs in = ready_inputs();
        in.ring_phase = p.phase;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Refused);
        CHECK(d.exit_code == 0);
        CHECK_STR(d.why, p.why);
    }
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.ring_end = 4095;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Refused);
        CHECK_STR(d.why, "ring_end_mismatch");
    }
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.cur_pos = (int64_t)UINT32_MAX + 1;
        in.ring_end = 0;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Refused);
        CHECK_STR(d.why, "ring_end_mismatch");   // a position no ring can name is not a probe anchor
    }
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.cur_pos = (int64_t)UINT32_MAX;
        in.ring_end = UINT32_MAX;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Drafted);
    }
    std::puts("[PASS 4/16] cur_pos 16 is the first admitted anchor and only a committed ring ending there continues.");
}

// 5. n_eff = min(N, max_chunk - 1, 5) and its own refusal.
void test_effective_drafts() {
    CHECK(nc_dflash2_probe_effective_drafts(5, 256) == 5);
    CHECK(nc_dflash2_probe_effective_drafts(15, 256) == 5);
    CHECK(nc_dflash2_probe_effective_drafts(1, 256) == 1);
    CHECK(nc_dflash2_probe_effective_drafts(5, 6) == 5);
    CHECK(nc_dflash2_probe_effective_drafts(15, 6) == 5);
    CHECK(nc_dflash2_probe_effective_drafts(5, 2) == 1);
    CHECK(nc_dflash2_probe_effective_drafts(5, 1) == 0);
    CHECK(nc_dflash2_probe_effective_drafts(5, 0) == 0);
    CHECK(nc_dflash2_probe_effective_drafts(5, -3) == 0);
    CHECK(nc_dflash2_probe_effective_drafts(0, 256) == 0);
    CHECK(nc_dflash2_probe_effective_drafts(-5, 256) == 0);
    {
        // One chunk row cannot hold a draft plus the base row. The load's own chunk refusal is exit 1, so the
        // decision's mirror of it keeps that code, and n_eff=0 is outside the line's pin, so no line is printed.
        NcDflash2ProbeInputs in = ready_inputs();
        in.requested = 1;
        in.max_chunk = 1;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Refused);
        CHECK(d.exit_code == 1);
        CHECK_STR(d.why, "no_verify_slots");
        CHECK(d.n_eff == 0);
        const NcDflash2ProbeReport r = nc_dflash2_probe_report(d, nullptr, nullptr);
        CHECK_STR(nc_dflash2_probe_line(r), "");
        CHECK(nc_dflash2_probe_json_object(true, &r).find("\"status\":\"refused\"") != std::string::npos);
    }
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.requested = 15;
        in.max_chunk = 16;
        in.step.requested_slots = 15;   // the step was asked for 15 and reports the same N
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Drafted);
        CHECK(d.n_eff == 5);   // the live cap still bounds the filled drafts below the chunk allowance of 15
        // The step's own verify_slots is the same clamp, so 15 requested over a 16-row chunk still agrees at 5.
        CHECK(in.step.verify_slots == d.n_eff);
    }
    // The count's own argument error keeps exit 2 and is answered before every precondition.
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.requested = 0;
        in.absorb = NcDflash2ProbeAbsorb::Parked;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Refused);
        CHECK(d.exit_code == 2);
        CHECK_STR(d.why, "requested_out_of_range");
    }
    for (const int bad : {-1, 0, 16, 99}) {
        NcDflash2ProbeInputs in = ready_inputs();
        in.requested = bad;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.exit_code == 2);
        CHECK(d.status == NcDflash2ProbeStatus::Refused);
        // An out-of-range count is outside the pin in both count fields, so no line is printed for it either.
        const NcDflash2ProbeReport r = nc_dflash2_probe_report(d, nullptr, nullptr);
        CHECK_STR(nc_dflash2_probe_line(r), "");
    }
    std::puts("[PASS 5/16] n_eff is the shared min(N, chunk - 1, 5) and a zero allowance is refused, not clamped.");
}

// 6. The step outcomes and their exit codes.
void test_step_outcomes() {
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.step.outcome = NcDflash2ProbeStatus::None;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::None);
        CHECK(d.exit_code == 0);
        const NcDflash2ProbeReport r = nc_dflash2_probe_report(d, nullptr, nullptr);
        CHECK_STR(nc_dflash2_probe_line(r), "");
        CHECK_STR(nc_dflash2_probe_json_object(true, &r), "{\"enabled\":true,\"status\":\"none\"}");
    }
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.step.outcome = NcDflash2ProbeStatus::Refused;
        in.step.why = "step_prepare_refused";
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Refused);
        CHECK(d.exit_code == 0);
        CHECK_STR(d.why, "step_prepare_refused");
    }
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.step.outcome = NcDflash2ProbeStatus::Refused;
        in.step.why.clear();
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK_STR(d.why, "step_refused");
    }
    {
        NcDflash2ProbeInputs in = ready_inputs();
        in.step.outcome = NcDflash2ProbeStatus::Drafted;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Drafted);
        CHECK(d.exit_code == 0);
    }
    {
        // A clean-drain abandonment still exits 0 and names itself.
        NcDflash2ProbeInputs in = ready_inputs();
        in.step.outcome = NcDflash2ProbeStatus::Abandoned;
        in.step.why = "post_start_drain_ok";
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Abandoned);
        CHECK(d.exit_code == 0);
        CHECK_STR(d.why, "post_start_drain_ok");
        const NcDflash2ProbeReport r = nc_dflash2_probe_report(d, nullptr, nullptr);
        CHECK_STR(value_of(nc_dflash2_probe_line(r), "status="), "abandoned");
        CHECK_STR(value_of(nc_dflash2_probe_line(r), "verify_slots="), "0");
        CHECK_STR(value_of(nc_dflash2_probe_line(r), "ids="), "-");
        CHECK_STR(value_of(nc_dflash2_probe_line(r), "probs="), "-");
    }
    {
        // An uncertain drain parks the session and fails closed.
        NcDflash2ProbeInputs in = ready_inputs();
        in.step.outcome = NcDflash2ProbeStatus::Parked;
        in.step.why = "drain_uncertain";
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Parked);
        CHECK(d.exit_code == 1);
        CHECK_STR(d.why, "drain_uncertain");
        const NcDflash2ProbeReport r = nc_dflash2_probe_report(d, nullptr, nullptr);
        CHECK_STR(value_of(nc_dflash2_probe_line(r), "status="), "parked");
    }
    std::puts("[PASS 6/16] drafted and a clean-drain abandoned exit 0 with their status; parked fails closed with 1.");
}

// 7. A drafted step must report the not-verified triple, or no line is printed at all.
void test_drafted_result_consistency() {
    {
        NcDflash2ProbeStepResult r;
        r.outcome = NcDflash2ProbeStatus::Drafted;
        r.requested_slots = 5;
        r.produced_slots = 15;
        r.verify_slots = 5;
        r.verified = false;
        r.accepted_drafts = -1;
        r.committed_rows = -1;
        std::string why;
        CHECK(nc_dflash2_probe_step_result_ok(r, 5, 5, why));
        CHECK(why.empty());
    }
    // The step's slot counts must agree with the decision's own numbers, or the report would print ids beside a
    // verify_slots figure the step never produced.
    {
        NcDflash2ProbeStepResult r;
        r.outcome = NcDflash2ProbeStatus::Drafted;
        r.requested_slots = 5;
        r.produced_slots = 15;
        r.verify_slots = 5;
        std::string why;
        CHECK(!nc_dflash2_probe_step_result_ok(r, 7, 5, why));
        CHECK_STR(why, "result_requested_slots_mismatch");
        CHECK(!nc_dflash2_probe_step_result_ok(r, 5, 3, why));
        CHECK_STR(why, "result_verify_slots_mismatch");
        // A clamp is not a mismatch: 15 requested over a 6-row chunk is n_eff 5, which agrees.
        r.requested_slots = 15;
        r.verify_slots = 5;
        CHECK(nc_dflash2_probe_step_result_ok(r, 15, 5, why));
    }
    // ready_inputs() asks for 5 slots over a 256-row chunk, so the decision's own numbers are requested 5, n_eff 5.
    struct Case {
        int requested;
        int accepted;
        int committed;
        bool verified;
        int produced;
        int verify;
        const char* why;
    };
    // Each row states the field that is wrong and the reason the check must return for it: accepted 0 and committed 1
    // are a verify's answers, verified true is never a probe's, the block is always 15 slots, and the slot counts must
    // agree with the decision (verify_slots 16 and requested_slots 7 both disagree with requested 5 / n_eff 5).
    const Case bad[] = {
        {5, 0, -1, false, 15, 5, "result_states_accepted_drafts"},
        {5, -1, 1, false, 15, 5, "result_states_committed_rows"},
        {5, -1, -1, true, 15, 5, "result_claims_verified"},
        {5, -1, -1, false, 5, 5, "result_produced_slots_not_block"},
        {5, -1, -1, false, 15, 16, "result_verify_slots_mismatch"},
        {7, -1, -1, false, 15, 5, "result_requested_slots_mismatch"},
    };
    for (const auto& c : bad) {
        NcDflash2ProbeStepResult r;
        r.outcome = NcDflash2ProbeStatus::Drafted;
        r.requested_slots = c.requested;
        r.accepted_drafts = c.accepted;
        r.committed_rows = c.committed;
        r.verified = c.verified;
        r.produced_slots = c.produced;
        r.verify_slots = c.verify;
        std::string why;
        CHECK(!nc_dflash2_probe_step_result_ok(r, 5, 5, why));
        CHECK_STR(why, c.why);
        // The decision refuses it rather than printing a figure the run never had, and prints NO line: a result that
        // contradicts the contract is a caller bug, so there is no run for a DPROBE line to describe.
        NcDflash2ProbeInputs in = ready_inputs();
        in.step.requested_slots = c.requested;
        in.step.accepted_drafts = c.accepted;
        in.step.committed_rows = c.committed;
        in.step.verified = c.verified;
        in.step.produced_slots = c.produced;
        in.step.verify_slots = c.verify;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        CHECK(d.status == NcDflash2ProbeStatus::Refused);
        CHECK(d.exit_code == 1);
        CHECK_STR(d.why, "result_inconsistent");
        CHECK(d.line_suppressed);
        const NcDflash2ProbeReport r_out = nc_dflash2_probe_report(d, nullptr, nullptr);
        CHECK_STR(nc_dflash2_probe_line(r_out), "");
        CHECK(!nc_dflash2_probe_report_grammar_ok(r_out));
        // The client is still told, through the JSON object.
        const std::string j = nc_dflash2_probe_json_object(true, &r_out);
        CHECK(j.find("\"status\":\"refused\"") != std::string::npos);
        CHECK(j.find("\"why\":\"result_inconsistent\"") != std::string::npos);
        CHECK(j.find("\"ids\":[]") != std::string::npos);
        CHECK(j.find("\"probs\":[]") != std::string::npos);
    }
    // The reason tokens themselves are grammar-safe.
    const char* const tokens[] = {"not_drafted",           "result_claims_verified",
                                  "result_states_accepted_drafts", "result_states_committed_rows",
                                  "result_produced_slots_not_block", "result_verify_slots_mismatch",
                                  "result_requested_slots_mismatch"};
    for (const char* t : tokens) CHECK_STR(nc_dflash2_probe_why_token(t), t);
    std::puts("[PASS 7/16] a drafted result must match the contract; any mismatch is refused and prints no line.");
}

// 8. The line is exactly nine fields, single-spaced, with no trailing space.
void test_line_grammar() {
    const NcDflash2ProbeReport r = drafted_report(5, 5);
    const std::string line = nc_dflash2_probe_line(r);
    check_line_grammar(line, "drafted");
    CHECK_STR(value_of(line, "n_requested="), "5");
    CHECK_STR(value_of(line, "n_eff="), "5");
    CHECK_STR(value_of(line, "produced_slots="), "15");
    CHECK_STR(value_of(line, "verify_slots="), "5");
    CHECK_STR(value_of(line, "status="), "drafted");
    CHECK(line.find('\n') == std::string::npos);
    CHECK(line.find('\t') == std::string::npos);
    CHECK(line.compare(0, 7, "DPROBE ") == 0);

    // Every refused/abandoned/parked report is printable too.
    for (const NcDflash2ProbeStatus s : {NcDflash2ProbeStatus::Refused, NcDflash2ProbeStatus::Abandoned,
                                         NcDflash2ProbeStatus::Parked}) {
        NcDflash2ProbeDecision d;
        d.status = s;
        d.requested = 15;
        d.n_eff = 5;
        d.why = "some_reason";
        const NcDflash2ProbeReport rr = nc_dflash2_probe_report(d, nullptr, nullptr);
        check_line_grammar(nc_dflash2_probe_line(rr), "non-drafted");
        CHECK_STR(value_of(nc_dflash2_probe_line(rr), "verify_slots="), "0");
    }
    // A report outside the grammar prints nothing.
    {
        NcDflash2ProbeReport bad = drafted_report(5, 5);
        bad.n_eff = 0;   // drafted with no verify slot
        CHECK(!nc_dflash2_probe_report_grammar_ok(bad));
        CHECK_STR(nc_dflash2_probe_line(bad), "");
        bad = drafted_report(5, 5);
        bad.produced_slots = 16;
        CHECK_STR(nc_dflash2_probe_line(bad), "");
        bad = drafted_report(5, 5);
        bad.n_requested = 16;
        CHECK_STR(nc_dflash2_probe_line(bad), "");
        bad = drafted_report(5, 5);
        bad.n_eff = 6;
        CHECK_STR(nc_dflash2_probe_line(bad), "");
        bad = drafted_report(5, 5);
        bad.status = NcDflash2ProbeStatus::None;
        CHECK_STR(nc_dflash2_probe_line(bad), "");
        bad = drafted_report(5, 5);
        bad.verify_slots = 3;
        CHECK_STR(nc_dflash2_probe_line(bad), "");
        bad = drafted_report(5, 0);
        CHECK_STR(nc_dflash2_probe_line(bad), "");   // n_eff=0 is outside the pin
    }
    // A drafted report built without its slots must not print fifteen token-0 ids as if they were real drafts. The
    // builder fails closed into the caller-bug shape, and a hand-assembled report that claims drafted without slots
    // prints nothing either.
    {
        NcDflash2ProbeDecision dd;
        dd.status = NcDflash2ProbeStatus::Drafted;
        dd.requested = 5;
        dd.n_eff = 5;
        // ids null, probs real
        uint32_t slots[15];
        float pslots[15];
        for (int i = 0; i < 15; ++i) { slots[i] = 100u + (uint32_t)i; pslots[i] = 0.25f; }
        const NcDflash2ProbeReport r_ids_null = nc_dflash2_probe_report(dd, nullptr, pslots);
        CHECK(r_ids_null.status == NcDflash2ProbeStatus::Refused);
        CHECK_STR(r_ids_null.why, "result_inconsistent");
        CHECK(!r_ids_null.slots_valid);
        CHECK(r_ids_null.line_suppressed);
        CHECK_STR(nc_dflash2_probe_line(r_ids_null), "");
        // probs null, ids real
        const NcDflash2ProbeReport r_probs_null = nc_dflash2_probe_report(dd, slots, nullptr);
        CHECK(r_probs_null.status == NcDflash2ProbeStatus::Refused);
        CHECK(!r_probs_null.slots_valid);
        CHECK_STR(nc_dflash2_probe_line(r_probs_null), "");
        // both null
        const NcDflash2ProbeReport r_both_null = nc_dflash2_probe_report(dd, nullptr, nullptr);
        CHECK(r_both_null.status == NcDflash2ProbeStatus::Refused);
        CHECK(r_both_null.verify_slots == 0);
        CHECK_STR(nc_dflash2_probe_line(r_both_null), "");
        // Neither JSON array may carry the zero-filled buffers as if they were tokens.
        for (const NcDflash2ProbeReport* bad_r : {&r_ids_null, &r_probs_null, &r_both_null}) {
            const std::string j = nc_dflash2_probe_json_object(true, bad_r);
            CHECK(j.find("\"ids\":[]") != std::string::npos);
            CHECK(j.find("\"probs\":[]") != std::string::npos);
            CHECK(j.find("\"status\":\"refused\"") != std::string::npos);
            CHECK(j.find("\"why\":\"result_inconsistent\"") != std::string::npos);
        }
        // The real pair still builds a drafted report with its slots.
        const NcDflash2ProbeReport good = nc_dflash2_probe_report(dd, slots, pslots);
        CHECK(good.status == NcDflash2ProbeStatus::Drafted);
        CHECK(good.slots_valid);
        CHECK(!good.line_suppressed);
        CHECK(good.ids[0] == 100u);
        CHECK_STR(value_of(nc_dflash2_probe_line(good), "ids="),
                  "100,101,102,103,104,105,106,107,108,109,110,111,112,113,114");
        // A hand-assembled drafted report with slots_valid false prints no line even when its counts are in range.
        NcDflash2ProbeReport hand = good;
        hand.slots_valid = false;
        CHECK(!nc_dflash2_probe_report_grammar_ok(hand));
        CHECK_STR(nc_dflash2_probe_line(hand), "");
    }
    // Every exit code the decision table can produce is one of the three the CLI already uses, and each of the
    // three is actually reachable: 0 for a probe outcome, 1 for a fail-closed fault and for the chunk refusal,
    // 2 for the count's own argument error.
    {
        std::vector<int> seen;
        const auto note = [&seen](const NcDflash2ProbeDecision& d) { seen.push_back(d.exit_code); };
        note(nc_dflash2_probe_decide(ready_inputs()));
        NcDflash2ProbeInputs parked = ready_inputs();
        parked.absorb = NcDflash2ProbeAbsorb::Parked;
        note(nc_dflash2_probe_decide(parked));
        NcDflash2ProbeInputs bad_count = ready_inputs();
        bad_count.requested = 0;
        note(nc_dflash2_probe_decide(bad_count));
        for (const int rc : seen) {
            CHECK(rc == 0 || rc == 1 || rc == 2);
        }
        bool has0 = false, has1 = false, has2 = false;
        for (const int rc : seen) {
            if (rc == 0) has0 = true;
            if (rc == 1) has1 = true;
            if (rc == 2) has2 = true;
        }
        CHECK(has0);
        CHECK(has1);
        CHECK(has2);
    }
    std::puts("[PASS 8/16] the DPROBE line has exactly nine single-spaced fields and no trailing space.");
}

// 9. ids and probs are fifteen values only for a drafted run and '-' otherwise.
void test_ids_and_probs_fields() {
    const NcDflash2ProbeReport r = drafted_report(5, 5);
    const std::string line = nc_dflash2_probe_line(r);
    const std::vector<std::string> ids = split_commas(value_of(line, "ids="));
    const std::vector<std::string> probs = split_commas(value_of(line, "probs="));
    CHECK(ids.size() == 15);
    CHECK(probs.size() == 15);
    for (int i = 0; i < 15; ++i) {
        CHECK_STR(ids[(size_t)i], std::to_string(1000 + i));
        CHECK_STR(probs[(size_t)i], "0.5");
    }
    // The block size is always fifteen, whatever N is: a 1-slot request still shows fifteen slots.
    const std::string small = nc_dflash2_probe_line(drafted_report(1, 1));
    CHECK(split_commas(value_of(small, "ids=")).size() == 15);
    CHECK(split_commas(value_of(small, "probs=")).size() == 15);
    CHECK(!value_of(small, "ids=").empty());
    CHECK(value_of(small, "ids=").find('-') == std::string::npos);
    // A non-drafted report never carries the arrays, even when the caller passes real slots in.
    uint32_t ids_in[15];
    float probs_in[15];
    for (int i = 0; i < 15; ++i) {
        ids_in[i] = 7u;
        probs_in[i] = 0.25f;
    }
    NcDflash2ProbeDecision d;
    d.status = NcDflash2ProbeStatus::Refused;
    d.requested = 5;
    d.n_eff = 5;
    d.why = "cur_pos_below_block";
    const NcDflash2ProbeReport refused = nc_dflash2_probe_report(d, ids_in, probs_in);
    CHECK_STR(value_of(nc_dflash2_probe_line(refused), "ids="), "-");
    CHECK_STR(value_of(nc_dflash2_probe_line(refused), "probs="), "-");
    for (int i = 0; i < 15; ++i) CHECK(refused.ids[i] == 0u);
    std::puts("[PASS 9/16] ids and probs carry fifteen values for a drafted run and '-' for every other status.");
}

// 10. probs print at %.9g.
void test_probs_precision() {
    NcDflash2ProbeDecision d;
    d.status = NcDflash2ProbeStatus::Drafted;
    d.requested = 5;
    d.n_eff = 5;
    uint32_t ids[15];
    float probs[15];
    for (int i = 0; i < 15; ++i) {
        ids[i] = (uint32_t)i;
        probs[i] = 0.0f;
    }
    probs[0] = 0.5f;
    probs[1] = 1.0f;
    probs[2] = 0.0f;
    probs[3] = 1.0f / 3.0f;
    probs[4] = 1e-10f;
    probs[5] = 123456789.0f;
    probs[6] = 0.000123456789f;
    const NcDflash2ProbeReport r = nc_dflash2_probe_report(d, ids, probs);
    const std::vector<std::string> p = split_commas(value_of(nc_dflash2_probe_line(r), "probs="));
    CHECK(p.size() == 15);
    CHECK_STR(p[0], "0.5");
    CHECK_STR(p[1], "1");
    CHECK_STR(p[2], "0");
    CHECK_STR(p[3], "0.333333343");
    // The float value, not the decimal literal: 1e-10f is 1.00000001335e-10 and 123456789.0f is 123456792.
    CHECK_STR(p[4], "1.00000001e-10");
    CHECK_STR(p[5], "123456792");
    CHECK_STR(p[6], "0.00012345679");
    // %.9g never emits a space, so no probs value can split the line.
    for (const std::string& v : p) CHECK(v.find(' ') == std::string::npos);
    // A negative value keeps its sign and stays one field.
    probs[7] = -0.125f;
    const NcDflash2ProbeReport rn = nc_dflash2_probe_report(d, ids, probs);
    const std::vector<std::string> pn = split_commas(value_of(nc_dflash2_probe_line(rn), "probs="));
    CHECK_STR(pn[7], "-0.125");
    std::puts("[PASS 10/16] probs print with %.9g and never introduce whitespace.");
}

// 11. why is a whitespace-free printable token.
void test_why_sanitisation() {
    CHECK_STR(nc_dflash2_probe_why_token(""), "-");
    CHECK_STR(nc_dflash2_probe_why_token("ring_end_mismatch"), "ring_end_mismatch");
    CHECK_STR(nc_dflash2_probe_why_token("a b"), "a_b");
    CHECK_STR(nc_dflash2_probe_why_token(std::string("a\tb\nc\rd")), "a_b_c_d");
    // Five bytes: 'a', 0x01, 0x1f, space, 'b'. Every non-printable byte becomes its own '_'.
    CHECK_STR(nc_dflash2_probe_why_token(std::string("a\x01\x1f b")), "a___b");
    // 0x7f and every byte at or above 0x80 are outside 0x21..0x7e.
    CHECK_STR(nc_dflash2_probe_why_token(std::string("x\x7f\x80\xffy")), "x___y");
    // A multi-word engine message becomes one field.
    const std::string msg = "the ring is poisoned, so no draft block may start";
    const std::string tok = nc_dflash2_probe_why_token(msg);
    CHECK(tok.find(' ') == std::string::npos);
    CHECK(tok.size() == msg.size());
    NcDflash2ProbeDecision d;
    d.status = NcDflash2ProbeStatus::Parked;
    d.requested = 5;
    d.n_eff = 5;
    d.why = msg;
    const NcDflash2ProbeReport r = nc_dflash2_probe_report(d, nullptr, nullptr);
    const std::string line = nc_dflash2_probe_line(r);
    check_line_grammar(line, "sanitised why");
    CHECK_STR(value_of(line, "why="), tok);
    std::puts("[PASS 11/16] any engine message sanitises to one whitespace-free token; an empty why prints '-'.");
}

// 12. The destination: stdout only for the serve line protocol.
void test_destinations() {
    CHECK(nc_dflash2_probe_destination(NcDflash2ProbeStreamMode::Serve) == NcDflash2ProbeDestination::Stdout);
    CHECK(nc_dflash2_probe_destination(NcDflash2ProbeStreamMode::OneShot) == NcDflash2ProbeDestination::Stderr);
    CHECK(nc_dflash2_probe_destination(NcDflash2ProbeStreamMode::Bench) == NcDflash2ProbeDestination::Stderr);
    CHECK(nc_dflash2_probe_destination(NcDflash2ProbeStreamMode::Http) == NcDflash2ProbeDestination::Stderr);
    // Exactly one mode writes to stdout: one-shot stdout is the answer text and bench stdout is the table.
    int stdout_modes = 0;
    for (const NcDflash2ProbeStreamMode m : {NcDflash2ProbeStreamMode::OneShot, NcDflash2ProbeStreamMode::Bench,
                                             NcDflash2ProbeStreamMode::Serve, NcDflash2ProbeStreamMode::Http}) {
        const NcDflash2ProbeDestination dst = nc_dflash2_probe_destination(m);
        CHECK(dst != NcDflash2ProbeDestination::None);
        if (dst == NcDflash2ProbeDestination::Stdout) ++stdout_modes;
    }
    CHECK(stdout_modes == 1);
    std::puts("[PASS 12/16] only --serve writes DPROBE to stdout; one-shot, bench and HTTP log it to stderr.");
}

// 13. The additive JSON object.
void test_json_object() {
    // Off: nothing at all, so the body is unchanged.
    CHECK(nc_dflash2_probe_json_object(false, nullptr).empty());
    const NcDflash2ProbeReport r = drafted_report(5, 5);
    CHECK(nc_dflash2_probe_json_object(false, &r).empty());
    CHECK(nc_dflash2_probe_json_member(false, &r).empty());
    const std::string body = "{\"status\":\"ok\"}";
    CHECK_STR(body + nc_dflash2_probe_json_member(false, &r), body);

    // On, nothing run yet: explicit enabled with status none.
    const std::string none_object = nc_dflash2_probe_json_object(true, nullptr);
    CHECK_STR(none_object, "{\"enabled\":true,\"status\":\"none\"}");
    CHECK_STR(nc_dflash2_probe_json_member(true, nullptr), ",\"dflash2_probe\":{\"enabled\":true,\"status\":\"none\"}");
    {
        NcDflash2ProbeReport nr;
        nr.status = NcDflash2ProbeStatus::None;
        CHECK_STR(nc_dflash2_probe_json_object(true, &nr), none_object);
        CHECK(nc_dflash2_probe_json_object(true, &nr) == none_object);
    }

    // On, drafted: one object with the same semantic fields as the line, arrays of numbers.
    const std::string drafted = nc_dflash2_probe_json_object(true, &r);
    CHECK(starts_with(drafted, "{\"enabled\":true,\"status\":\"drafted\",\"n_requested\":5,\"n_eff\":5,"));
    CHECK(drafted.find("\"produced_slots\":15") != std::string::npos);
    CHECK(drafted.find("\"verify_slots\":5") != std::string::npos);
    CHECK(drafted.find("\"ids\":[1000,1001,1002,") != std::string::npos);
    CHECK(drafted.find("\"probs\":[0.5,0.5,") != std::string::npos);
    CHECK(drafted.find("\"why\":\"\"}") != std::string::npos);
    CHECK(drafted.front() == '{');
    CHECK(drafted.back() == '}');
    // The member form is exactly a comma plus the key plus the object.
    CHECK_STR(nc_dflash2_probe_json_member(true, &r), ",\"dflash2_probe\":" + drafted);

    // On, refused: empty arrays and the sanitised-independent why (JSON escapes, it does not replace).
    NcDflash2ProbeDecision d;
    d.status = NcDflash2ProbeStatus::Refused;
    d.requested = 5;
    d.n_eff = 5;
    d.why = "ring_empty";
    const NcDflash2ProbeReport refused = nc_dflash2_probe_report(d, nullptr, nullptr);
    const std::string jr = nc_dflash2_probe_json_object(true, &refused);
    CHECK(jr.find("\"status\":\"refused\"") != std::string::npos);
    CHECK(jr.find("\"verify_slots\":0") != std::string::npos);
    CHECK(jr.find("\"ids\":[]") != std::string::npos);
    CHECK(jr.find("\"probs\":[]") != std::string::npos);
    CHECK(jr.find("\"why\":\"ring_empty\"") != std::string::npos);

    // Escaping: quote, backslash, newline, tab, carriage return, backspace, form feed and a bare control byte.
    {
        NcDflash2ProbeDecision e;
        e.status = NcDflash2ProbeStatus::Refused;
        e.requested = 1;
        e.n_eff = 1;
        e.why = std::string("q\"b\\n\nline\ttab\r") + std::string(1, '\b') + std::string(1, '\f') +
                std::string(1, '\x01') + "end";
        const NcDflash2ProbeReport er = nc_dflash2_probe_report(e, nullptr, nullptr);
        const std::string je = nc_dflash2_probe_json_object(true, &er);
        CHECK(je.find("q\\\"b\\\\n\\nline\\ttab\\r\\b\\f\\u0001end") != std::string::npos);
        CHECK(je.find('\n') == std::string::npos);
        CHECK(je.find('\t') == std::string::npos);
    }
    // Valid UTF-8 passes through unchanged rather than becoming replacements.
    {
        NcDflash2ProbeDecision u;
        u.status = NcDflash2ProbeStatus::Refused;
        u.requested = 1;
        u.n_eff = 1;
        u.why = "gr\xc3\xbc\xc3\x9f";
        const NcDflash2ProbeReport ur = nc_dflash2_probe_report(u, nullptr, nullptr);
        const std::string ju = nc_dflash2_probe_json_object(true, &ur);
        CHECK(ju.find("gr\xc3\xbc\xc3\x9f") != std::string::npos);
    }
    // The line and the object agree on every scalar field. A drafted report needs its real slots: a drafted report
    // built without them is refused by the builder and prints no line, which is the next block's subject.
    uint32_t agree_ids[nc_dflash2_probe_produced_slots];
    float agree_probs[nc_dflash2_probe_produced_slots];
    for (int i = 0; i < nc_dflash2_probe_produced_slots; ++i) {
        agree_ids[i] = (uint32_t)i;
        agree_probs[i] = 0.5f;
    }
    for (const NcDflash2ProbeStatus s : {NcDflash2ProbeStatus::Drafted, NcDflash2ProbeStatus::Refused,
                                         NcDflash2ProbeStatus::Abandoned, NcDflash2ProbeStatus::Parked}) {
        NcDflash2ProbeDecision dd;
        dd.status = s;
        dd.requested = 3;
        dd.n_eff = 3;
        dd.why = "same";
        const bool drafted = s == NcDflash2ProbeStatus::Drafted;
        const NcDflash2ProbeReport rr = nc_dflash2_probe_report(dd, drafted ? agree_ids : nullptr,
                                                                drafted ? agree_probs : nullptr);
        const std::string l = nc_dflash2_probe_line(rr);
        const std::string j = nc_dflash2_probe_json_object(true, &rr);
        const std::string status = nc_dflash2_probe_status_name(s);
        CHECK_STR(value_of(l, "status="), status);
        CHECK(j.find("\"status\":\"" + status + "\"") != std::string::npos);
        CHECK_STR(value_of(l, "n_requested="), "3");
        CHECK(j.find("\"n_requested\":3") != std::string::npos);
        CHECK_STR(value_of(l, "n_eff="), "3");
        CHECK(j.find("\"n_eff\":3") != std::string::npos);
    }
    std::puts("[PASS 13/16] the JSON object is additive: absent when off, status none before a run, escaped and arrayed.");
}

// 14. The next-request transition table.
void test_next_request_table() {
    {
        const NcDflash2ProbeNextRequest n =
            nc_dflash2_probe_next_request(NcDflash2ProbeStatus::Drafted, NcDflash2ProbeRingPhase::Committed);
        CHECK(n.ring_after == NcDflash2ProbeRingPhase::DraftDirty);
        CHECK(n.reuse_prefix);
        CHECK(n.reset_state);
        CHECK(n.full_prefill);
        CHECK(!n.terminal);
    }
    {
        const NcDflash2ProbeNextRequest n =
            nc_dflash2_probe_next_request(NcDflash2ProbeStatus::Refused, NcDflash2ProbeRingPhase::Committed);
        CHECK(n.ring_after == NcDflash2ProbeRingPhase::Committed);
        CHECK(!n.reuse_prefix);
        CHECK(!n.reset_state);
        CHECK(!n.full_prefill);
        CHECK(!n.terminal);
    }
    {
        const NcDflash2ProbeNextRequest n =
            nc_dflash2_probe_next_request(NcDflash2ProbeStatus::Abandoned, NcDflash2ProbeRingPhase::Poisoned);
        CHECK(n.ring_after == NcDflash2ProbeRingPhase::Poisoned);
        CHECK(!n.reuse_prefix);
        CHECK(n.reset_state);
        CHECK(n.full_prefill);
        CHECK(!n.terminal);
    }
    {
        const NcDflash2ProbeNextRequest n =
            nc_dflash2_probe_next_request(NcDflash2ProbeStatus::Parked, NcDflash2ProbeRingPhase::Poisoned);
        CHECK(n.ring_after == NcDflash2ProbeRingPhase::Poisoned);
        CHECK(n.terminal);
        CHECK(!n.reset_state);
        CHECK(!n.reuse_prefix);
        CHECK(!n.full_prefill);
    }
    {
        const NcDflash2ProbeNextRequest n =
            nc_dflash2_probe_next_request(NcDflash2ProbeStatus::None, NcDflash2ProbeRingPhase::Committed);
        CHECK(n.ring_after == NcDflash2ProbeRingPhase::Committed);
        CHECK(!n.reset_state);
        CHECK(!n.reuse_prefix);
        CHECK(!n.terminal);
    }
    // The two things the seam must never do, for every status and every inbound ring phase.
    for (const NcDflash2ProbeStatus s : {NcDflash2ProbeStatus::None, NcDflash2ProbeStatus::Drafted,
                                         NcDflash2ProbeStatus::Refused, NcDflash2ProbeStatus::Abandoned,
                                         NcDflash2ProbeStatus::Parked}) {
        for (const NcDflash2ProbeRingPhase p : {NcDflash2ProbeRingPhase::Empty, NcDflash2ProbeRingPhase::Committed,
                                                NcDflash2ProbeRingPhase::DraftDirty,
                                                NcDflash2ProbeRingPhase::PendingAbsorb,
                                                NcDflash2ProbeRingPhase::Poisoned}) {
            const NcDflash2ProbeNextRequest n = nc_dflash2_probe_next_request(s, p);
            CHECK(!n.reset_ring_at_seam);        // would leave end 0 while cur_pos > 0
            CHECK(!n.save_prefix_checkpoint);    // the probe never checkpoints
            if (s == NcDflash2ProbeStatus::Refused || s == NcDflash2ProbeStatus::None) {
                CHECK(n.ring_after == p);
                CHECK(!n.reset_state && !n.reuse_prefix && !n.full_prefill);
            }
        }
    }
    // Ring states the table needs exist in the real header, so the mirror stays honest.
    CHECK((int)NcDflash2ProbeRingPhase::DraftDirty == (int)Dflash2RingPhase::DraftDirty);
    CHECK((int)NcDflash2ProbeRingPhase::Poisoned == (int)Dflash2RingPhase::Poisoned);
    std::puts("[PASS 14/16] drafted reuses and resets, refused changes nothing, abandoned resets, parked is terminal.");
}

// 15. The verify bracket guard restores on a normal return, on false and on a throw.
void test_guard_restores() {
    {
        bool hist = false;
        bool defer = false;
        {
            NcDflash2VerifyBracketGuard g(hist, defer, true, true);
            CHECK(hist);
            CHECK(defer);
            CHECK(g.armed());
        }
        CHECK(!hist);
        CHECK(!defer);
    }
    {
        bool hist = false;
        bool defer = false;
        const bool ok = [&]() -> bool {
            NcDflash2VerifyBracketGuard g(hist, defer, true, true);
            return false;   // an early false return must still restore
        }();
        CHECK(!ok);
        CHECK(!hist);
        CHECK(!defer);
    }
    {
        bool hist = false;
        bool defer = false;
        bool threw = false;
        try {
            NcDflash2VerifyBracketGuard g(hist, defer, true, true);
            throw std::runtime_error("forward threw");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(!hist);
        CHECK(!defer);
    }
    // A value that was already true comes back true, not false.
    {
        bool hist = true;
        bool defer = true;
        {
            NcDflash2VerifyBracketGuard g(hist, defer, false, false);
            CHECK(!hist);
            CHECK(!defer);
        }
        CHECK(hist);
        CHECK(defer);
    }
    // Mixed: each field keeps its own saved value.
    {
        bool hist = true;
        bool defer = false;
        {
            NcDflash2VerifyBracketGuard g(hist, defer, false, true);
            CHECK(!hist);
            CHECK(defer);
        }
        CHECK(hist);
        CHECK(!defer);
    }
    // restore() is idempotent and a dismissed guard restores nothing.
    {
        bool hist = false;
        bool defer = false;
        {
            NcDflash2VerifyBracketGuard g(hist, defer, true, true);
            g.restore();
            CHECK(!hist);
            g.restore();
            CHECK(!hist);
            hist = true;   // a later change is not undone by the destructor
        }
        CHECK(hist);
    }
    {
        bool hist = false;
        bool defer = false;
        {
            NcDflash2VerifyBracketGuard g(hist, defer, true, true);
            g.dismiss();
            CHECK(!g.armed());
        }
        CHECK(hist);
        CHECK(defer);
    }
    // The guard owns no copy of its targets.
    static_assert(!std::is_copy_constructible<NcDflash2VerifyBracketGuard>::value, "the guard is not copyable");
    static_assert(!std::is_copy_assignable<NcDflash2VerifyBracketGuard>::value, "the guard is not copyable");
    static_assert(!std::is_move_constructible<NcDflash2VerifyBracketGuard>::value, "the guard is not movable");
    static_assert(!std::is_move_assignable<NcDflash2VerifyBracketGuard>::value, "the guard is not movable");
    std::puts("[PASS 15/16] the bracket guard restores on a normal return, on false and on a throw, and is idempotent.");
}

// 16. The --bench refusal helper.
void test_bench_refusal() {
    std::string err;
    CHECK(!nc_dflash2_probe_bench_flags_ok(true, true, err));
    CHECK(!err.empty());
    CHECK(err.find("--bench") != std::string::npos);
    CHECK(err.find("--dflash2-draft-probe") != std::string::npos);
    std::string e2;
    CHECK(nc_dflash2_probe_bench_flags_ok(true, false, e2));
    CHECK(e2.empty());
    CHECK(nc_dflash2_probe_bench_flags_ok(false, true, e2));
    CHECK(nc_dflash2_probe_bench_flags_ok(false, false, e2));
    CHECK(e2.empty());
    // The refusal is an argument-level error, so the caller exits 2 and nothing runs.
    std::puts("[PASS 16/16] a probe with --bench is refused at argument level; every other combination passes.");
}

}  // namespace

int main() {
    test_constants_and_mirrors();
    test_probe_off_is_byte_identical();
    test_prefill_and_absorb_preconditions();
    test_position_and_ring_preconditions();
    test_effective_drafts();
    test_step_outcomes();
    test_drafted_result_consistency();
    test_line_grammar();
    test_ids_and_probs_fields();
    test_probs_precision();
    test_why_sanitisation();
    test_destinations();
    test_json_object();
    test_next_request_table();
    test_guard_restores();
    test_bench_refusal();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::puts("test_dflash2_probe_report: OK");
    return 0;
}
