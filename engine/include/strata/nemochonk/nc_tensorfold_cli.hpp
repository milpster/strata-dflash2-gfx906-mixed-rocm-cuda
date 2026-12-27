// engine/include/strata/nemochonk/nc_tensorfold_cli.hpp
//
// Host-only (CUDA-free) decisions for two NemoChonk CLI entries - --tensorfold-weights and the opt-in
// --dflash2-draft-probe - in one place so an offline test can compile and run them instead of reading the source.
// The first entry's section comes first; the probe's own section follows it and says which figures it reports.
//
// --tensorfold-weights DIR loads the TensorFold DFlash2 draft checkpoint (config.json + safetensors) and the target
// layer block_readout taps. Nothing in this build drafts from it: no draft token is made. What it does change is that
// tap capture turns on (NcEngineOpts::dflash2_dir non-empty implies capture_dflash2_taps), and capture:
//   - copies the taps of every direct forward, and
//   - refuses step_mtp_* (nc_dflash2_taps.hpp), which is the whole drafting path of --mtp / --mtp-dir / --lookup.
// So the three decisions for that flag: the directory must be a TensorFold checkpoint, MTP/lookup must be refused
// before any model or device work rather than failing mid-generation, and --dump-taps must be refused because its
// artifacts come from one forward and would be partial whenever the prefill is sliced.
//
// The opt-in --dflash2-draft-probe N entry is decided here too: it reuses those two refusal helpers unchanged, adds
// its own count bound (1..15), the resolved-chunk bound (a hard refusal, width only) and the effective count the run
// fills (a clamp at the live verify cap). See "The count is 1..15" below for the three figures it reports.
#pragma once

#include "strata/nemochonk/nc_verify_plan.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace strata::nemochonk {

// DIR must be an existing directory holding config.json; an empty value is refused too.
inline bool nc_tensorfold_dir_ok(const std::string& dir, std::string& err) {
    std::error_code ec;
    if (dir.empty()) {
        err = "--tensorfold-weights needs a directory; an empty value was given";
        return false;
    }
    if (!std::filesystem::is_directory(dir, ec)) {
        err = "--tensorfold-weights: not a directory: " + dir;
        return false;
    }
    if (!std::filesystem::is_regular_file(dir + "/config.json", ec)) {
        err = "--tensorfold-weights: no config.json, so not a TensorFold DFlash2 checkpoint: " + dir;
        return false;
    }
    return true;
}

// Tap capture refuses step_mtp_*, so a request that drafts (MTP head or suffix lookup) would abort mid-generation.
// Called after the whole argument list is parsed, because --mtp / --mtp-dir / --lookup may come before or after
// --tensorfold-weights. --mtp 0 leaves load_mtp false and so stays allowed.
inline bool nc_tensorfold_no_drafting_ok(bool load_mtp, int lookup_min_match, std::string& err) {
    if (load_mtp) {
        err = "--tensorfold-weights loads target taps through the direct forward path, which refuses step_mtp_*: "
              "it cannot be combined with --mtp 1, --mtp-dir or --mtp-gguf. Drop one of them";
        return false;
    }
    if (lookup_min_match > 0) {
        err = "--tensorfold-weights loads target taps through the direct forward path, which refuses step_mtp_*: "
              "it cannot be combined with --lookup N (N > 0). Drop one of them";
        return false;
    }
    return true;
}

// --dump-taps records one forward only, the first after load (NcEngine::forward_input_impl dumps while
// !taps_dumped and sets the flag after the forward's last internal chunk). The artifacts are taken at different
// points of that forward: embed.bin and block_NN_streams.bin at its first internal chunk (done == 0), final_norm.bin
// at its last (is_last_chunk), so a forward longer than --chunk mixes chunks and the content depends on the chunking.
// With capture on every forward is one slice of at most --chunk tokens, so the dump would hold the first slice of the
// request and be partial. Refused instead of written.
inline bool nc_tensorfold_no_dump_taps_ok(const std::string& dump_taps_dir, std::string& err) {
    if (!dump_taps_dir.empty()) {
        err = "--tensorfold-weights splits every prefill longer than --chunk into slices of at most --chunk, and "
              "--dump-taps writes one forward only, the first (embed and block streams from its first internal chunk, "
              "the final norm from its last): for a prefill longer than --chunk the dump would hold only its first "
              "slice and be partial. It cannot be combined with --dump-taps DIR. Drop one of them";
        return false;
    }
    return true;
}

// --dflash2-draft-probe N is an opt-in, draft-only probe: --tensorfold-weights DIR loads the weights, N names how
// many draft slots the probe fills, and nothing is verified. Every decision about it lives here rather than inside
// the nc_main.cpp argument loop, so each one compiles and runs offline (tests/terminal/test_nemochonk_tensorfold_flag.py).
// nc_main.cpp parses the flag and calls the two helpers below; load() calls them again and adds the chunk check.
//
// Absent and explicit zero are different questions. No flag means no probe. N=0 stated on the command line is a
// value error, never a quiet "off": a user who writes 0 asked for a count, and silent disable is how a typo turns
// into a run that measured nothing.
//
// The probe reads the TensorFold draft weights it would draft from, so it needs --tensorfold-weights DIR, and it
// runs on the same tap-capture path, so it inherits that flag's two conflicts exactly as --tensorfold-weights
// states them: MTP / suffix lookup and --dump-taps. Both are answered by the helpers above, unmodified, so the
// refusal a user reads is byte-identical to the one --tensorfold-weights already gives.
//
// The count is 1..15, and it is DRAFT ONLY. It is NOT a claim that N drafts are verified, and it is not a promise
// that N drafts are filled either. Three different numbers are involved and none may stand in for another:
//   - the REQUESTED N (1..15, what the flag says),
//   - the EFFECTIVE N_eff the run fills, nc_tensorfold_draft_probe_effective_drafts: min of N, the resolved
//     chunk - 1 and the live verify cap nc_max_verify_drafts_live (5), and
//   - the PRODUCED slots, nc_tensorfold_draft_probe_produced_slots: the 15 draft slots of the 16-row TensorFold
//     block, whatever N is.
// Report all three apart. Target verification is a separate future step, so this flag cannot widen what the target
// checks today, and the live verify cap stays where it is.
//
// The two bounds act differently on purpose. The one-chunk bound (N <= resolved max_chunk - 1, N + 1 rows in one
// chunk) is a HARD REFUSAL, never a clamp: a probe that quietly drafted fewer than asked would hide a --chunk that
// is too small for the request. It is judged after resolution because --chunk 0 is auto-resolved from VRAM headroom
// inside the load, and before that the parsed value is 0, so judging the count against the parsed 0 would refuse
// every auto run. The live 5-draft cap is a capability of the 6-row target path, not a mistake in the request, so
// it clamps N to N_eff instead of refusing.

// --dflash2-multi-gpu is the one opt-in that changes the tap placement: with capture on it allows two compute
// GPUs instead of one. The flag switches nothing on by itself, so combining it with a run that captures nothing is a
// request error rather than a silent no-op: a user who wrote it expects a change, and there is none without capture.
// --peer-device stays refused by the tap gate itself, because a peer expert card is not a second compute card and the
// ring is not copied from it.
inline bool nc_dflash2_multi_gpu_flags_ok(bool multi_gpu, const std::string& dflash2_dir,
                                          bool capture_dflash2_taps, std::string& err) {
    if (!multi_gpu) return true;
    if (dflash2_dir.empty() && !capture_dflash2_taps) {
        err = "--dflash2-multi-gpu spreads the DFlash2 tap capture across two GPUs, so it needs a capture to "
              "spread: pass --tensorfold-weights DIR (which turns capture on). Without capture the flag would "
              "change nothing";
        return false;
    }
    return true;
}

// The fifteen draft slots of the 16-row block, from the shared planning header rather than a new literal.
inline constexpr int nc_tensorfold_draft_probe_max = nc_max_verify_drafts_tensorfold;

static_assert(nc_tensorfold_draft_probe_max == 15,
              "the probe's ceiling is the fifteen draft slots of the 16-row TensorFold block");
static_assert(nc_tensorfold_draft_probe_max == nc_max_verify_rows - 1,
              "the probe walks drafts + 1 rows of one TensorFold block: the count fills draft slots, it does not "
              "verify them, and the live verify cap stays separate");

// The count alone: 1..15. A stated 0 is refused with the sentence that says how to switch the probe off, so the
// absent/explicit-zero difference is answered by the message and not left to the caller.
inline bool nc_tensorfold_draft_probe_count_ok(int n, std::string& err) {
    if (n < 1) {
        err = "--dflash2-draft-probe needs a count in 1.." + std::to_string(nc_tensorfold_draft_probe_max) +
              "; N=" + std::to_string(n) +
              " states a count and does not switch the probe off - omit the flag to disable it";
        return false;
    }
    if (n > nc_tensorfold_draft_probe_max) {
        err = "--dflash2-draft-probe N=" + std::to_string(n) + " exceeds the " +
              std::to_string(nc_tensorfold_draft_probe_max) +
              " draft slots of one TensorFold draft block (1.." +
              std::to_string(nc_tensorfold_draft_probe_max) + ")";
        return false;
    }
    return true;
}

// The argument-level decision, after the whole list is parsed because --tensorfold-weights, --mtp, --mtp-dir,
// --lookup and --dump-taps may appear on either side of the probe. present is "the flag was given at all"; n is
// its parsed value and is only read when present, so an absent flag cannot be confused with N=0.
// Order: weights, count, then the two inherited conflicts - so the first thing a user reads is the missing flag.
inline bool nc_tensorfold_draft_probe_flags_ok(bool present, int n, const std::string& dflash2_dir,
                                               bool load_mtp, int lookup_min_match,
                                               const std::string& dump_taps_dir, std::string& err) {
    if (!present) return true;   // default off: an absent flag changes nothing, whatever else was passed
    if (dflash2_dir.empty()) {
        err = "--dflash2-draft-probe drafts from the TensorFold draft weights, so it needs "
              "--tensorfold-weights DIR; without it there is nothing to probe";
        return false;
    }
    if (!nc_tensorfold_draft_probe_count_ok(n, err)) return false;
    if (!nc_tensorfold_no_drafting_ok(load_mtp, lookup_min_match, err)) return false;
    return nc_tensorfold_no_dump_taps_ok(dump_taps_dir, err);
}

// The chunk bound (chunk WIDTH only), and only after auto resolution: resolved_max_chunk is the value the load
// settled on (an explicit --chunk N, or the 256..4096 the VRAM headroom picked), never the parsed 0. Zero or
// negative therefore means "not resolved yet" and is refused instead of being read as a bound. The comparison is
// nc_max_verify_drafts(), which saturates max_chunk < 1 to zero drafts, so no signed subtraction is written here
// and no count can wrap it. The live 5-draft cap is passed as the TensorFold ceiling (15), not as the live cap, so
// this check answers one question only: do N + 1 rows fit one chunk. Whether the run then drafts all N or clamps to
// N_eff is nc_tensorfold_draft_probe_effective_drafts, below.
inline bool nc_tensorfold_draft_probe_chunk_ok(bool present, int n, int resolved_max_chunk, std::string& err) {
    if (!present) return true;
    if (!nc_tensorfold_draft_probe_count_ok(n, err)) return false;   // bounds n to 1..15 before any arithmetic
    if (resolved_max_chunk < 1) {
        err = "--dflash2-draft-probe: the verify chunk is not resolved yet (max_chunk=" +
              std::to_string(resolved_max_chunk) +
              "); this check runs only after --chunk 0 has been resolved from VRAM headroom";
        return false;
    }
    if (nc_max_verify_drafts(n, resolved_max_chunk, nc_tensorfold_draft_probe_max) < n) {
        err = "--dflash2-draft-probe N=" + std::to_string(n) + " fills N + 1 = " +
              std::to_string(n + 1) + " rows of one probe chunk (N draft slots plus the base row), which does not "
              "fit the resolved max_chunk=" +
              std::to_string(resolved_max_chunk) + " (N <= max_chunk - 1); that is chunk width, not verified drafts";
        return false;
    }
    return true;
}

// Draft slots one probe block always fills, whatever N is: the fifteen draft slots of the 16-row TensorFold block.
// Reported beside the requested N so a caller can never present the block size as a count of drafts it asked for.
inline constexpr int nc_tensorfold_draft_probe_produced_slots = nc_tensorfold_draft_probe_max;

// The count a run actually fills: N_eff = min(requested N, resolved max_chunk - 1, nc_max_verify_drafts_live). This is
// the same nc_max_verify_drafts() the target verify path uses, with its default live cap, so the probe cannot fill
// more drafts than the target could check. An absent probe is zero drafts: nothing is drafted and nothing refuses.
//
// It returns a CLAMP, never a refusal. The chunk width is refused by nc_tensorfold_draft_probe_chunk_ok before this
// is consulted, so a probe that reaches here with N > max_chunk - 1 is a caller bug, not a user request; the function
// still returns the smaller number instead of reading it as verified. A chunk that is not resolved (< 1) also yields
// zero, and the load's own guard has refused that case already.
inline int nc_tensorfold_draft_probe_effective_drafts(bool present, int n, int resolved_max_chunk) {
    if (!present) return 0;
    return nc_max_verify_drafts(n, resolved_max_chunk, nc_max_verify_drafts_live);
}

}  // namespace strata::nemochonk
