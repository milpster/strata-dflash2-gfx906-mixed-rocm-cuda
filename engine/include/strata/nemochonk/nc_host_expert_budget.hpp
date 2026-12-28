// engine/include/strata/nemochonk/nc_host_expert_budget.hpp
//
// Host-only (CUDA-free) decision for the opt-in --host-experts-gb F entry of the NemoChonk GGUF engine:
// a cap on the summed host expert arena over every MoE layer, on every GPU, the MTP MoE layer included.
// The planner, the value rule, the report line and the zero-fit refusal live here so an offline test can
// compile and run them; nc_engine.cu only feeds them facts and stores the layout they return.
//
// The cap is spent in two phases, host-only experts first: an expert with no VRAM slot and no peer slot has
// nowhere else to run, so it always wins the arena over a VRAM resident that already has a copy in VRAM and
// only wants the host slice as a cheap promotion source. Both phases walk the loader's own exp_order (hot
// counts descending, ties by ascending expert index) and skip an expert that does not fit rather than stop
// at the first hole, because expert sizes vary within one model.
//
// With no cap (the flag unset, UINT64_MAX passed) every needed expert is selected and the offsets are the
// ascending-index, 64-byte-aligned layout the loader has always produced, so the default path is unchanged.
// Residency is carried by a SIZE_MAX sentinel in each offset field, never by offset 0: that leaves expert 0
// at offset 0 and makes a read of a non-resident expert impossible instead of silently returning expert 0.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <limits>
#include <string>
#include <vector>

namespace strata::nemochonk {

// Bytes one expert occupies in the host arena: the four packed/scale segments, no trailing padding.
struct NcHostExpertSizes {
    uint64_t total = 0, w1_packed = 0, w1_scale = 0, w2_packed = 0;
};

// Three kinds, and they are the loader's own placement rule, not a second opinion:
//   HostOnly - no VRAM slot and no peer slot: runs on the CPU pool, or streams from the GGUF under a cap
//   VramCopy - has a VRAM slot and today also keeps a host copy as the LRU promotion source
//   Exempt   - peer expert, or a VRAM slot with skip_host_for_vram: never in the arena, always SIZE_MAX
struct NcHostExpertClass {
    enum Kind : uint8_t { HostOnly = 0, VramCopy = 1, Exempt = 2 };
};

inline constexpr uint64_t nc_host_expert_not_resident = std::numeric_limits<uint64_t>::max();

// What the loader sizes its arena from, plus the per-phase counts so no caller recomputes them.
// streamed_host_only = needed_host_only - resident_host_only, and its bytes are
// total_host_only_bytes - resident_host_only_bytes; both derive from this struct.
struct NcHostArenaLayout {
    std::vector<uint64_t> w1_off, s1_off, w2_off, s2_off;   // SIZE_MAX = not resident
    std::vector<uint8_t> resident;
    uint64_t arena_bytes = 0;
    int needed_host_only = 0, resident_host_only = 0, needed_vram_copy = 0, resident_vram_copy = 0;
    uint64_t total_host_only_bytes = 0, resident_host_only_bytes = 0,
             total_vram_copy_bytes = 0, resident_vram_copy_bytes = 0;

    int streamed_host_only() const { return needed_host_only - resident_host_only; }
    uint64_t streamed_host_only_bytes() const {
        return total_host_only_bytes - resident_host_only_bytes;
    }
};

inline uint64_t nc_host_budget_align_up(uint64_t v, uint64_t align) {
    if (align == 0) return v;
    const uint64_t r = v % align;
    return r == 0 ? v : v + (align - r);
}

// The placement itself. budget_bytes = UINT64_MAX means no cap: every needed expert is selected and the
// offsets are exactly today's layout. align is the arena's inter-expert alignment (64 in the loaders).
// Deterministic: the same arguments always produce the same layout, with or without a hot profile.
inline NcHostArenaLayout nc_plan_host_arena(const std::vector<NcHostExpertSizes>& size,
                                            const std::vector<uint8_t>& klass,
                                            const std::vector<int>& hot_order,
                                            uint64_t budget_bytes,
                                            uint64_t align = 64) {
    const size_t E = size.size();
    NcHostArenaLayout out;
    out.w1_off.assign(E, nc_host_expert_not_resident);
    out.s1_off.assign(E, nc_host_expert_not_resident);
    out.w2_off.assign(E, nc_host_expert_not_resident);
    out.s2_off.assign(E, nc_host_expert_not_resident);
    out.resident.assign(E, 0);

    auto kind_of = [&](size_t e) -> uint8_t {
        return e < klass.size() ? klass[e] : (uint8_t)NcHostExpertClass::Exempt;
    };
    for (size_t e = 0; e < E; ++e) {
        const uint8_t k = kind_of(e);
        if (k == (uint8_t)NcHostExpertClass::HostOnly) {
            out.needed_host_only += 1;
            out.total_host_only_bytes += size[e].total;
        } else if (k == (uint8_t)NcHostExpertClass::VramCopy) {
            out.needed_vram_copy += 1;
            out.total_vram_copy_bytes += size[e].total;
        }
    }
    // Nothing needs a host slice: no refusal, an empty arena. Cases 8 in the tests.
    if (out.needed_host_only == 0 && out.needed_vram_copy == 0) return out;

    // A caller that hands over no order gets the loader's own: every expert, ascending index.
    std::vector<int> order;
    if (hot_order.size() == E) {
        order = hot_order;
    } else {
        order.resize(E);
        for (size_t e = 0; e < E; ++e) order[e] = (int)e;
    }

    std::vector<uint8_t> selected(E, 0);
    uint64_t cursor = 0;
    auto spend = [&](NcHostExpertClass::Kind want) {
        for (int e : order) {
            if (e < 0 || (size_t)e >= E) continue;
            if (selected[(size_t)e] || kind_of((size_t)e) != (uint8_t)want) continue;
            const uint64_t start = nc_host_budget_align_up(cursor, align);
            if (start + size[(size_t)e].total > budget_bytes) continue;   // skip-if-not-fit
            selected[(size_t)e] = 1;
            cursor = start + size[(size_t)e].total;
        }
    };
    spend(NcHostExpertClass::HostOnly);
    spend(NcHostExpertClass::VramCopy);

    // Offsets in ascending expert index over the selected set, never in hot order, so a full budget
    // reproduces the loader's historical layout byte for byte (expert 0 keeps offset 0).
    uint64_t off = 0;
    for (size_t e = 0; e < E; ++e) {
        if (!selected[e]) continue;
        off = nc_host_budget_align_up(off, align);
        out.w1_off[e] = off;
        out.s1_off[e] = off + size[e].w1_packed;
        out.w2_off[e] = out.s1_off[e] + size[e].w1_scale;
        out.s2_off[e] = out.w2_off[e] + size[e].w2_packed;
        off = nc_host_budget_align_up(off + size[e].total, align);
        out.resident[e] = 1;
        if (kind_of(e) == (uint8_t)NcHostExpertClass::HostOnly) {
            out.resident_host_only += 1;
            out.resident_host_only_bytes += size[e].total;
        } else {
            out.resident_vram_copy += 1;
            out.resident_vram_copy_bytes += size[e].total;
        }
    }
    out.arena_bytes = off;
    return out;
}

// The value rule: exactly -1 (off), or a finite value greater than 0. Zero, anything below -1, NaN, inf
// and a non-number are all refused, so a typo can never quietly mean "no limit".
inline bool nc_host_experts_gb_value_ok(double v, std::string& err) {
    if (!std::isfinite(v)) {
        err = "--host-experts-gb needs a finite number of GiB (-1 = no cap)";
        return false;
    }
    if (v == -1.0) return true;
    if (v > 0.0) return true;
    char buf[96];
    std::snprintf(buf, sizeof(buf),
                  "--host-experts-gb needs a positive number of GiB, or -1 for no cap, got %g", v);
    err = buf;
    return false;
}

// Parse and value rule in one call: the accepted spellings are numbers only, so "auto" or "off" cannot
// pass for a limit. err carries the sentence the CLI prints (without its "ERROR: " prefix).
inline bool nc_parse_host_experts_gb(const std::string& s, double& out, std::string& err) {
    if (s.empty()) {
        err = "--host-experts-gb needs a number of GiB (-1 = no cap), got ''";
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) {
        err = "--host-experts-gb needs a number of GiB (-1 = no cap), got '" + s + "'";
        return false;
    }
    if (!nc_host_experts_gb_value_ok(v, err)) return false;
    out = v;
    return true;
}

// One line, printed once after the load lines, only when the flag was given. Every figure comes from the
// layout the loaders returned, summed: the cap given, both phases' residents and totals, the arena this
// process really mapped, and what will be read on demand.
inline std::string nc_host_budget_report_line(uint64_t cap_b,
                                              uint64_t arena_b,
                                              int host_only_resident, int host_only_total,
                                              uint64_t host_only_resident_b,
                                              int vram_copy_resident, int vram_copy_total,
                                              uint64_t vram_copy_resident_b,
                                              int streamed, uint64_t streamed_b) {
    auto gib = [](uint64_t b) { return (double)b / (1024.0 * 1024.0 * 1024.0); };
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "[nc] Host expert budget: %.2f GiB | host-only %d/%d resident (%.2f GiB) | "
                  "vram copies %d/%d (%.2f GiB, promotion source) | arena %.2f GiB total | "
                  "streamed %d experts (%.2f GiB)",
                  gib(cap_b), host_only_resident, host_only_total, gib(host_only_resident_b),
                  vram_copy_resident, vram_copy_total, gib(vram_copy_resident_b), gib(arena_b),
                  streamed, gib(streamed_b));
    return buf;
}

// The load refusal condition: only a cap too small to hold even one needed expert of the model is refused.
// The cap is global and the loaders spend it in load order, so a later GPU or layer that finds nothing left
// plans zero resident experts and streams them instead (design case C) -- it must never be refused, which is
// why this rule compares the cap itself with the model-wide smallest needed expert and never with the
// remainder. A model with no routed expert (min_eb == 0) has nothing to refuse.
inline bool nc_host_budget_below_one_expert(uint64_t cap_b, uint64_t min_eb_model) {
    return min_eb_model != 0 && cap_b < min_eb_model;
}

// The load refusal for that case: it names the cap and the smallest expert that cannot fit.
inline std::string nc_host_budget_zero_fit_error(uint64_t cap_b, uint64_t min_eb) {
    const double gib = 1024.0 * 1024.0 * 1024.0;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "--host-experts-gb: the host expert arena budget is too small for this model "
                  "(cap %.2f GiB, smallest needed expert %.2f GiB); raise it or leave it unset",
                  (double)cap_b / gib, (double)min_eb / gib);
    return buf;
}

}  // namespace strata::nemochonk
