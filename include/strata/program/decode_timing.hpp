// include/strata/program/decode_timing.hpp - STRATA_DECODE_TIMING: the decode loop's host-wall decomposition.
//
// The same class of instrument as STRATA_PREFILL_TIMING: host wall clock between markers, so a bucket includes any
// synchronous GPU wait inside it (not kernel time).  Default off: no clock is read and no line is written.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::program {

inline bool decode_timing_on(const char* env) { return env != nullptr && env[0] != '\0' && std::atoi(env) != 0; }

struct DecTimer {
    using Clock = std::chrono::steady_clock;
    enum Phase { kAttention, kMoe, kRouting, kDraft, kVerify, kKv, kHost, kSync, kCount };
    static const char* name(int p) {
        static const char* const n[kCount] = {"attention", "moe_gemm", "routing", "draft", "verify", "kv", "host", "sync"};
        return p >= 0 && p < kCount ? n[p] : "?";
    }
    bool on = false;
    Clock::time_point t0{};
    double ms[kCount] = {};
    int64_t tokens = 0;
    void start() { if (on) t0 = Clock::now(); }
    void add(int p, double v) { if (on && p >= 0 && p < kCount) ms[p] += v; }
    void mark(int p) {
        if (!on) return;
        const auto t = Clock::now();
        ms[p] += std::chrono::duration<double, std::milli>(t - t0).count();
        t0 = t;
    }
    /// One line: the buckets in nominal order, each with its share of the summed buckets (= the wall the caller spent
    /// between the first and last mark; the caller passes the request's decode wall).
    void print(std::FILE* f, double wall_ms) const {
        if (!on) return;
        std::fprintf(f, "strata decode timing: %lld tokens, wall %.0f ms:", (long long) tokens, wall_ms);
        for (int p = 0; p < kCount; ++p) {
            if (ms[p] <= 0.0) continue;
            std::fprintf(f, " %s %.0f ms (%.1f%%)", name(p), ms[p], wall_ms > 0.0 ? 100.0 * ms[p] / wall_ms : 0.0);
        }
        std::fprintf(f, "\n");
    }
};

}  // namespace strata::program
