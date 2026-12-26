// engine/tests/nemochonk/test_dflash2_probe_seam.cpp
//
// Host-only pins for the --dflash2-draft-probe seam's two derived rules: the ring facts taken from a
// Ready absorb state, and the failure classification. No device, no CUDA: it includes the real
// session header, which is CUDA-free by construction, and the real ring state machine.
#include "nemochonk/nc_dflash2_probe_seam.hpp"

#include "nemochonk/nc_dflash2_session.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace strata::nemochonk;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
        }                                                                        \
    } while (0)

// The real session, used only for its ring and absorb state. It is default constructed: installed is
// false, so every state below is reached by setting the fields the state machine reads.
namespace {

// The session deletes copy and move on purpose (its address must stay fixed), so it is constructed in
// place and installed by this call rather than returned by value.
void install(Dflash2DraftSession& s) { s.installed = true; }

// The state prompt_absorb_state() would report, with weights loaded and taps enabled.
Dflash2PromptAbsorbState state_at(const Dflash2DraftSession& s, int64_t cur_pos) {
    return s.prompt_absorb_state(true, true, cur_pos);
}

}  // namespace

// 1. The invariant: Ready at cur_pos >= 16 implies Committed and end == cur_pos.
void test_ready_implies_committed() {
    const int cases[] = {16, 17, 64, 4096, 1048576};
    for (const int pos : cases) {
        Dflash2DraftSession s;
        install(s);
        s.ring.phase = Dflash2RingPhase::Committed;
        s.ring.from = 0;
        s.ring.end = (uint32_t)pos;
        CHECK(state_at(s, pos) == Dflash2PromptAbsorbState::Ready);

        const NcDflash2ProbeRingFactsDerived facts = nc_dflash2_probe_ring_facts_from_ready(
            NcDflash2ProbeAbsorb::Ready, pos);
        CHECK(facts.phase == NcDflash2ProbeRingPhase::Committed);
        CHECK(facts.end == (uint32_t)pos);
        // The derived end is what ring_ready_at() required, not a value invented here.
        CHECK(facts.end == s.ring.end);
    }
}

// 2. Empty is only the reset baseline, so it never yields Committed facts.
void test_empty_is_reset_only() {
    Dflash2DraftSession s;
    install(s);
    s.ring = Dflash2RingState{};  // what reset_ring() assigns
    CHECK(s.ring.phase == Dflash2RingPhase::Empty);
    CHECK(s.ring.end == 0u);
    // At cur_pos 0 the ring is "ready", but it is below the block, so no facts are claimed.
    CHECK(state_at(s, 0) == Dflash2PromptAbsorbState::Ready);
    const NcDflash2ProbeRingFactsDerived facts =
        nc_dflash2_probe_ring_facts_from_ready(NcDflash2ProbeAbsorb::Ready, 0);
    CHECK(facts.phase == NcDflash2ProbeRingPhase::Empty);
    CHECK(facts.end == 0u);
}

// 3. A phase that is not Committed never reports Ready, and never yields Committed facts.
void test_non_committed_phases_never_ready() {
    const struct {
        Dflash2RingPhase phase;
        const char* name;
    } rows[] = {
        {Dflash2RingPhase::PendingAbsorb, "PendingAbsorb"},
        {Dflash2RingPhase::Poisoned, "Poisoned"},
        {Dflash2RingPhase::DraftDirty, "DraftDirty"},
    };
    for (const auto& row : rows) {
        Dflash2DraftSession s;
        install(s);
        s.ring.phase = row.phase;
        s.ring.from = 0;
        s.ring.end = 64;
        CHECK(state_at(s, 64) == Dflash2PromptAbsorbState::RingNotContinuable);
        // The state is not Ready, so the helper is asked with the non-Ready value a caller passes.
        const NcDflash2ProbeRingFactsDerived facts = nc_dflash2_probe_ring_facts_from_ready(
            NcDflash2ProbeAbsorb::RingNotContinuable, 64);
        CHECK(facts.phase == NcDflash2ProbeRingPhase::Empty);
        CHECK(facts.end == 0u);
    }
    // A DraftDirty ring with residue is refused the same way, which is the residue rule.
    Dflash2DraftSession residue;
    install(residue);
    residue.ring.phase = Dflash2RingPhase::DraftDirty;
    residue.ring.draft_residue = true;
    residue.ring.draft_complete = true;
    residue.ring.from = 0;
    residue.ring.end = 64;
    CHECK(state_at(residue, 64) == Dflash2PromptAbsorbState::RingNotContinuable);
}

// 4. Fresh taps, a launched absorb or a started draft also refuse, so Ready really is the clean case.
void test_transient_flags_refuse() {
    Dflash2DraftSession a;
    install(a);
    a.ring.phase = Dflash2RingPhase::Committed;
    a.ring.end = 64;
    a.ring.taps_fresh = true;
    CHECK(state_at(a, 64) != Dflash2PromptAbsorbState::Ready);

    Dflash2DraftSession b;

    install(b);
    b.ring.phase = Dflash2RingPhase::Committed;
    b.ring.end = 64;
    b.ring.absorb_launched = true;
    CHECK(state_at(b, 64) != Dflash2PromptAbsorbState::Ready);

    Dflash2DraftSession c;

    install(c);
    c.ring.phase = Dflash2RingPhase::Committed;
    c.ring.end = 64;
    c.ring.draft_started = true;
    CHECK(state_at(c, 64) != Dflash2PromptAbsorbState::Ready);
}

// 5. A ring whose end is not cur_pos refuses, which is the guard that makes the derived end honest.
void test_end_must_equal_cur_pos() {
    Dflash2DraftSession s;
    install(s);
    s.ring.phase = Dflash2RingPhase::Committed;
    s.ring.from = 0;
    s.ring.end = 64;
    CHECK(state_at(s, 64) == Dflash2PromptAbsorbState::Ready);
    CHECK(state_at(s, 65) == Dflash2PromptAbsorbState::RingNotContinuable);
    CHECK(state_at(s, 63) == Dflash2PromptAbsorbState::RingNotContinuable);
}

// 6. A prepended floor is fine as long as from <= end; a broken floor is not.
void test_floor_rule() {
    Dflash2DraftSession s;
    install(s);
    s.ring.phase = Dflash2RingPhase::Committed;
    s.ring.from = 48;
    s.ring.end = 64;
    CHECK(state_at(s, 64) == Dflash2PromptAbsorbState::Ready);

    Dflash2DraftSession broken;

    install(broken);
    broken.ring.phase = Dflash2RingPhase::Committed;
    broken.ring.from = 65;
    broken.ring.end = 64;
    CHECK(state_at(broken, 64) == Dflash2PromptAbsorbState::RingNotContinuable);
}

// 7. A parked session outranks everything, which is why Parked is classified first.
void test_parked_precedence() {
    Dflash2DraftSession s;
    install(s);
    s.parked = true;
    s.ring.phase = Dflash2RingPhase::Poisoned;  // the state an abort leaves behind
    CHECK(state_at(s, 64) == Dflash2PromptAbsorbState::Parked);

    // forward_failed is checked after parked, so a parked and failed session still reads Parked.
    Dflash2DraftSession both;
    install(both);
    both.parked = true;
    both.forward_failed = true;
    CHECK(state_at(both, 64) == Dflash2PromptAbsorbState::Parked);
}

// 8. The failure classification table, exactly as the step's returns map onto it.
void test_classification_table() {
    CHECK(nc_dflash2_probe_classify_failure(NcDflash2ProbeAbsorb::Parked) == NcDflash2ProbeStatus::Parked);
    CHECK(nc_dflash2_probe_classify_failure(NcDflash2ProbeAbsorb::Ready) == NcDflash2ProbeStatus::Refused);
    CHECK(nc_dflash2_probe_classify_failure(NcDflash2ProbeAbsorb::RingNotContinuable) ==
          NcDflash2ProbeStatus::Abandoned);
    // Fail closed on anything else that is not Ready or Parked.
    CHECK(nc_dflash2_probe_classify_failure(NcDflash2ProbeAbsorb::ForwardFailed) ==
          NcDflash2ProbeStatus::Abandoned);
    CHECK(nc_dflash2_probe_classify_failure(NcDflash2ProbeAbsorb::NotInstalled) ==
          NcDflash2ProbeStatus::Abandoned);
    CHECK(nc_dflash2_probe_classify_failure(NcDflash2ProbeAbsorb::WeightsNotLoaded) ==
          NcDflash2ProbeStatus::Abandoned);
    CHECK(nc_dflash2_probe_classify_failure(NcDflash2ProbeAbsorb::TapsDisabled) ==
          NcDflash2ProbeStatus::Abandoned);
    // NoSession is not a probe outcome at all: a step cannot have run without one, and treating it as
    // abandoned is the fail-closed reading rather than a claim that something was drafted.
    CHECK(nc_dflash2_probe_classify_failure(NcDflash2ProbeAbsorb::NoSession) ==
          NcDflash2ProbeStatus::Abandoned);
}

// 9. Poisoning is what turns an abort into Abandoned, and it sets the phase before the park callback
//    runs. This is the source-pinned half of the classification: poison first, then park.
void test_poison_precedes_park() {
    Dflash2RingState ring;
    ring.phase = Dflash2RingPhase::DraftDirty;
    dflash2_ring_poison(ring, Dflash2RingPoisonCause::StreamFailure);
    CHECK(ring.phase == Dflash2RingPhase::Poisoned);
    CHECK(ring.poison == Dflash2RingPoisonCause::StreamFailure);
}

// 10. The decision table never reaches the ring branches when the facts are the sentinel, so a
//     non-Ready or pre-16 input reports its own refusal and never a ring reason.
void test_sentinel_never_reaches_ring_checks() {
    const struct {
        NcDflash2ProbeAbsorb absorb;
        int64_t cur_pos;
    } rows[] = {
        {NcDflash2ProbeAbsorb::NoSession, 64},
        {NcDflash2ProbeAbsorb::NotInstalled, 64},
        {NcDflash2ProbeAbsorb::ForwardFailed, 64},
        {NcDflash2ProbeAbsorb::WeightsNotLoaded, 64},
        {NcDflash2ProbeAbsorb::TapsDisabled, 64},
        {NcDflash2ProbeAbsorb::RingNotContinuable, 64},
        {NcDflash2ProbeAbsorb::Ready, 15},
        {NcDflash2ProbeAbsorb::Ready, 0},
    };
    for (const auto& row : rows) {
        const NcDflash2ProbeRingFactsDerived facts =
            nc_dflash2_probe_ring_facts_from_ready(row.absorb, row.cur_pos);
        CHECK(facts.phase == NcDflash2ProbeRingPhase::Empty);
        CHECK(facts.end == 0u);

        NcDflash2ProbeInputs in;
        in.probe_enabled = true;
        in.absorb = row.absorb;
        in.cur_pos = row.cur_pos;
        in.max_chunk = 8;
        in.ring_phase = facts.phase;
        in.ring_end = facts.end;
        in.requested = 5;
        in.prefill_succeeded = true;
        const NcDflash2ProbeDecision d = nc_dflash2_probe_decide(in);
        // Never a ring reason: those are defensive-only past the guard.
        CHECK(d.why != "ring_empty");
        CHECK(d.why != "ring_not_committed");
        CHECK(d.why != "ring_end_mismatch");
        // And of course no drafted claim.
        CHECK(d.status != NcDflash2ProbeStatus::Drafted);
    }
}

// 11. With real facts the ring branches are genuinely reachable, so they are not vacuous.
void test_ring_branches_reachable_with_real_facts() {
    NcDflash2ProbeInputs in;
    in.probe_enabled = true;
    in.absorb = NcDflash2ProbeAbsorb::Ready;
    in.cur_pos = 64;
    in.max_chunk = 8;
    in.requested = 5;
    in.prefill_succeeded = true;

    // A non-committed phase is refused by the ring branch.
    in.ring_phase = NcDflash2ProbeRingPhase::Empty;
    in.ring_end = 0;
    const NcDflash2ProbeDecision empty = nc_dflash2_probe_decide(in);
    CHECK(empty.status == NcDflash2ProbeStatus::Refused);
    CHECK(empty.why != "");

    // An end that disagrees with cur_pos is refused by its own branch.
    in.ring_phase = NcDflash2ProbeRingPhase::Committed;
    in.ring_end = 63;
    const NcDflash2ProbeDecision mismatch = nc_dflash2_probe_decide(in);
    CHECK(mismatch.status == NcDflash2ProbeStatus::Refused);
    CHECK(mismatch.why != empty.why);

    // The derived facts pass those two branches and reach the step check, which is still pending.
    const NcDflash2ProbeRingFactsDerived facts =
        nc_dflash2_probe_ring_facts_from_ready(NcDflash2ProbeAbsorb::Ready, 64);
    in.ring_phase = facts.phase;
    in.ring_end = facts.end;
    const NcDflash2ProbeDecision admitted = nc_dflash2_probe_decide(in);
    CHECK(admitted.why != empty.why);
    CHECK(admitted.why != mismatch.why);
    CHECK(admitted.status == NcDflash2ProbeStatus::None);  // step has not run yet
}

// 12. The serve path's pending-token rule: a zero-forward request is skipped, not drafted.
// 12. Where each stream's line goes. The pending-token gate that used to share this name is pinned
// in test 15, where a fake engine can prove the step is never called without one.
void test_line_destination_rules() {
    CHECK(nc_dflash2_probe_destination(NcDflash2ProbeStreamMode::Serve) == NcDflash2ProbeDestination::Stdout);
    CHECK(nc_dflash2_probe_destination(NcDflash2ProbeStreamMode::OneShot) == NcDflash2ProbeDestination::Stderr);
    CHECK(nc_dflash2_probe_destination(NcDflash2ProbeStreamMode::Bench) == NcDflash2ProbeDestination::Stderr);
    CHECK(nc_dflash2_probe_destination(NcDflash2ProbeStreamMode::Http) == NcDflash2ProbeDestination::Stderr);
}

// 12b. A nonzero exit code carries a message a caller can put in an HTTP body. Both fail-closed
//      outcomes are covered, and a clean result has no message to send because no caller sends one.
void test_fail_closed_message() {
    NcDflash2ProbeSeamResult parked;
    parked.report.status = NcDflash2ProbeStatus::Parked;
    parked.report.why = "absorb_parked";
    const std::string p = nc_dflash2_probe_fail_closed_message(parked);
    CHECK(p.find("failed closed") != std::string::npos);
    CHECK(p.find("status=parked") != std::string::npos);
    CHECK(p.find("why=absorb_parked") != std::string::npos);

    NcDflash2ProbeSeamResult inconsistent;
    inconsistent.report.status = NcDflash2ProbeStatus::Refused;
    inconsistent.report.why = "result_inconsistent";
    const std::string i = nc_dflash2_probe_fail_closed_message(inconsistent);
    CHECK(i.find("status=refused") != std::string::npos);
    CHECK(i.find("why=result_inconsistent") != std::string::npos);

    // A reason with spaces stays a single sanitized token, so the message cannot split a JSON string
    // or a log line.
    NcDflash2ProbeSeamResult spaced;
    spaced.report.status = NcDflash2ProbeStatus::Abandoned;
    spaced.report.why = "draft step: the upload failed";
    const std::string s = nc_dflash2_probe_fail_closed_message(spaced);
    CHECK(s.find(' ') != std::string::npos);  // "failed closed" itself
    CHECK(s.find("draft_step:_the_upload_failed") != std::string::npos);

    // No reason means no why field, rather than a dangling one.
    NcDflash2ProbeSeamResult bare;
    bare.report.status = NcDflash2ProbeStatus::Parked;
    CHECK(nc_dflash2_probe_fail_closed_message(bare).find("why=") == std::string::npos);
}

// 13. --bench is refused, with a message that names both flags.
void test_bench_refused() {
    std::string err;
    CHECK(!nc_dflash2_probe_bench_flags_ok(true, true, err));
    CHECK(err.find("--bench") != std::string::npos);
    CHECK(err.find("--dflash2-draft-probe") != std::string::npos);

    err.clear();
    CHECK(nc_dflash2_probe_bench_flags_ok(true, false, err));
    CHECK(err.empty());
    CHECK(nc_dflash2_probe_bench_flags_ok(false, true, err));
}

// 14. The absorb enum this seam casts between is the session's own, by value.
void test_absorb_mirror_values() {
    CHECK((int)NcDflash2ProbeAbsorb::NoSession == (int)Dflash2PromptAbsorbState::NoSession);
    CHECK((int)NcDflash2ProbeAbsorb::Ready == (int)Dflash2PromptAbsorbState::Ready);
    CHECK((int)NcDflash2ProbeAbsorb::NotInstalled == (int)Dflash2PromptAbsorbState::NotInstalled);
    CHECK((int)NcDflash2ProbeAbsorb::Parked == (int)Dflash2PromptAbsorbState::Parked);
    CHECK((int)NcDflash2ProbeAbsorb::ForwardFailed == (int)Dflash2PromptAbsorbState::ForwardFailed);
    CHECK((int)NcDflash2ProbeAbsorb::WeightsNotLoaded == (int)Dflash2PromptAbsorbState::WeightsNotLoaded);
    CHECK((int)NcDflash2ProbeAbsorb::TapsDisabled == (int)Dflash2PromptAbsorbState::TapsDisabled);
    CHECK((int)NcDflash2ProbeAbsorb::RingNotContinuable == (int)Dflash2PromptAbsorbState::RingNotContinuable);
}

// 15. The seam end to end, against a fake engine. This is the only way to pin the ordering the Oracle
//     required - decide first, and call the step only when the decision admits it - without a device.
namespace {

struct FakeEngine {
    Dflash2PromptAbsorbState before = Dflash2PromptAbsorbState::Ready;
    Dflash2PromptAbsorbState after = Dflash2PromptAbsorbState::Ready;
    int pos = 64;
    int chunk = 8;
    bool step_ok = true;
    bool result_bad_fields = false;
    int step_calls = 0;
    std::string step_err;
    Dflash2DraftStepResult result;

    // Mirrors the real engine: why stays empty for the benign states and names the cause otherwise.
    Dflash2PromptAbsorbState dflash2_prompt_absorb_state(std::string& why) const {
        why.clear();
        const Dflash2PromptAbsorbState s = step_calls == 0 ? before : after;
        if (s != Dflash2PromptAbsorbState::NoSession && s != Dflash2PromptAbsorbState::Ready) {
            why = std::string("draft prompt absorb is unavailable: ") + dflash2_prompt_absorb_state_name(s);
        }
        return s;
    }
    int cur_pos() const { return pos; }
    int max_chunk() const { return chunk; }
    bool dflash2_draft_probe_step(int, Dflash2DraftStepResult& out, std::string& err) {
        ++step_calls;
        err = step_err;
        if (step_ok) {
            result.outcome = Dflash2DraftStepOutcome::Drafted;
            // result_bad_fields states a slot count the decision did not ask for, which is exactly
            // the self-contradiction the report must catch and suppress.
            result.requested_slots = result_bad_fields ? 4 : 5;
            result.produced_slots = 15;
            result.verify_slots = 5;
            result.verified = false;
            result.accepted_drafts = -1;
            result.committed_rows = -1;
            for (int i = 0; i < 15; ++i) {
                result.ids[i] = (uint32_t)(900 + i);
                result.probs[i] = (float)(i + 1) / 16.0f;
            }
            out = result;
        }
        return step_ok;
    }
};

}  // namespace

void test_seam_end_to_end() {
    // A probe that is off never reads the engine and never calls the step.
    {
        FakeEngine eng;
        int code = -1;
        const NcDflash2ProbeSeamResult r =
            nc_dflash2_probe_seam(eng, false, 5, 7, true, true, false, NcDflash2ProbeStreamMode::Http, code);
        CHECK(eng.step_calls == 0);
        CHECK(code == 0);
        CHECK(!r.ran);
        CHECK(r.report.status == NcDflash2ProbeStatus::None);
    }
    // A stopped prefill is a skip: no device work, no line, status none.
    {
        FakeEngine eng;
        int code = -1;
        const NcDflash2ProbeSeamResult r =
            nc_dflash2_probe_seam(eng, true, 5, 7, false, false, true, NcDflash2ProbeStreamMode::Http, code);
        CHECK(eng.step_calls == 0);
        CHECK(code == 0);
        CHECK(!r.ran);
        CHECK(r.report.status == NcDflash2ProbeStatus::None);
        CHECK(nc_dflash2_probe_line(r.report).empty());
    }
    // No pending token is a skip as well, even though the table admitted the block.
    {
        FakeEngine eng;
        int code = -1;
        const NcDflash2ProbeSeamResult r =
            nc_dflash2_probe_seam(eng, true, 5, 7, false, true, false, NcDflash2ProbeStreamMode::Http, code);
        CHECK(eng.step_calls == 0);
        CHECK(code == 0);
        CHECK(!r.ran);
        CHECK(r.report.status == NcDflash2ProbeStatus::None);
    }
    // Parked is refused by the table before the step, so a parked session never runs the block.
    {
        FakeEngine eng;
        eng.before = Dflash2PromptAbsorbState::Parked;
        int code = -1;
        const NcDflash2ProbeSeamResult r =
            nc_dflash2_probe_seam(eng, true, 5, 7, true, true, false, NcDflash2ProbeStreamMode::Http, code);
        CHECK(eng.step_calls == 0);
        CHECK(code == 1);
        CHECK(r.report.status == NcDflash2ProbeStatus::Parked);
    }
    // A successful step drafts, and its slots reach the report.
    {
        FakeEngine eng;
        int code = -1;
        const NcDflash2ProbeSeamResult r =
            nc_dflash2_probe_seam(eng, true, 5, 7, true, true, false, NcDflash2ProbeStreamMode::Http, code);
        CHECK(eng.step_calls == 1);
        CHECK(code == 0);
        CHECK(r.ran);
        CHECK(r.report.status == NcDflash2ProbeStatus::Drafted);
        CHECK(r.report.verify_slots == 5);
        CHECK(r.report.ids[0] == 900u);
        const std::string line = nc_dflash2_probe_line(r.report);
        CHECK(line.rfind("DPROBE n_requested=5 n_eff=5 produced_slots=15 verify_slots=5 status=drafted ", 0) == 0);
        CHECK(line.find(" ids=900,901,") != std::string::npos);
    }
    // A step that fails while the session is still Ready was refused before any block started.
    {
        FakeEngine eng;
        eng.step_ok = false;
        eng.after = Dflash2PromptAbsorbState::Ready;
        int code = -1;
        const NcDflash2ProbeSeamResult r =
            nc_dflash2_probe_seam(eng, true, 5, 7, true, true, false, NcDflash2ProbeStreamMode::Http, code);
        CHECK(eng.step_calls == 1);
        CHECK(code == 0);
        CHECK(r.report.status == NcDflash2ProbeStatus::Refused);
    }
    // A step that fails and leaves the ring uncontinuable started a block and poisoned it.
    {
        FakeEngine eng;
        eng.step_ok = false;
        eng.after = Dflash2PromptAbsorbState::RingNotContinuable;
        int code = -1;
        const NcDflash2ProbeSeamResult r =
            nc_dflash2_probe_seam(eng, true, 5, 7, true, true, false, NcDflash2ProbeStreamMode::Http, code);
        CHECK(r.report.status == NcDflash2ProbeStatus::Abandoned);
        CHECK(r.report.verify_slots == 0);
        // An abandoned block is a clean end, not a fail-closed one, so HTTP still answers normally.
        CHECK(code == 0);
    }
    // A self-contradicting result is the other exit-1 case the HTTP guard must catch.
    {
        FakeEngine eng;
        eng.result_bad_fields = true;
        int code = -1;
        const NcDflash2ProbeSeamResult r =
            nc_dflash2_probe_seam(eng, true, 5, 7, true, true, false, NcDflash2ProbeStreamMode::Http, code);
        CHECK(code == 1);
        CHECK(r.report.why == "result_inconsistent");
        CHECK(nc_dflash2_probe_line(r.report).empty());
        CHECK(nc_dflash2_probe_fail_closed_message(r).find("result_inconsistent") != std::string::npos);
    }
    // And a refused probe is exit 0, so it must not be turned into an error response.
    {
        FakeEngine eng;
        eng.step_ok = false;
        eng.after = Dflash2PromptAbsorbState::Ready;
        int code = -1;
        nc_dflash2_probe_seam(eng, true, 5, 7, true, true, false, NcDflash2ProbeStreamMode::Http, code);
        CHECK(code == 0);
    }
    // A step that fails and parks fails closed with exit 1.
    {
        FakeEngine eng;
        eng.step_ok = false;
        eng.after = Dflash2PromptAbsorbState::Parked;
        int code = -1;
        const NcDflash2ProbeSeamResult r =
            nc_dflash2_probe_seam(eng, true, 5, 7, true, true, false, NcDflash2ProbeStreamMode::Http, code);
        CHECK(r.report.status == NcDflash2ProbeStatus::Parked);
        CHECK(code == 1);
    }
    // A count outside 1..15 is a caller bug: exit 2 and no device work.
    {
        FakeEngine eng;
        int code = -1;
        const NcDflash2ProbeSeamResult r =
            nc_dflash2_probe_seam(eng, true, 0, 7, true, true, false, NcDflash2ProbeStreamMode::Http, code);
        CHECK(eng.step_calls == 0);
        CHECK(code == 2);
        CHECK(nc_dflash2_probe_line(r.report).empty());
    }
}

int main() {
    test_ready_implies_committed();
    test_empty_is_reset_only();
    test_non_committed_phases_never_ready();
    test_transient_flags_refuse();
    test_end_must_equal_cur_pos();
    test_floor_rule();
    test_parked_precedence();
    test_classification_table();
    test_poison_precedes_park();
    test_sentinel_never_reaches_ring_checks();
    test_ring_branches_reachable_with_real_facts();
    test_line_destination_rules();
    test_fail_closed_message();
    test_bench_refused();
    test_absorb_mirror_values();
    test_seam_end_to_end();

    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
