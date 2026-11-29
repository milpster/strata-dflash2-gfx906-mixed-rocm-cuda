// include/strata/program/decode_timing.hpp - STRATA_DECODE_WALL: the decode loop's host-wall decomposition.
//
// A separate switch from STRATA_DECODE_TIMING (the older per-request profiler at generate.cpp's decode loop, which
// this never reads or touches): this one is opt-in on STRATA_DECODE_WALL and prints "strata decode wall:".
//
// The same class of instrument as STRATA_PREFILL_TIMING: host wall clock between markers, so a bucket includes any
// synchronous GPU wait inside it (not kernel time).  Default off: no clock is read and no line is written.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::program {

inline bool decode_wall_on(const char* env) { return env != nullptr && env[0] != '\0' && std::atoi(env) != 0; }

struct DecTimer {
    using Clock = std::chrono::steady_clock;
    enum Phase { kAttention, kMoe, kRouting, kDraft, kVerify, kKv, kHost, kSync, kCount };
    static const char* name(int p) {
        static const char* const n[kCount] = {"attention", "moe_gemm", "routing", "draft", "verify", "kv", "host", "sync"};
        return p >= 0 && p < kCount ? n[p] : "?";
    }
    bool on = false;
    bool started = false;   ///< set by start(); a mark before the first start() charges nothing (a path that never ran)
    Clock::time_point t0{};
    double ms[kCount] = {};
    int64_t tokens = 0;
    /// Open the round's clock.  Call at the top of a round of the serial loop; the pipelined path never calls it.
    void start() {
        if (!on) return;
        t0 = Clock::now();
        started = true;
    }
    void add(int p, double v) {
        if (on && p >= 0 && p < kCount) ms[p] += v;
    }
    /// Close the interval open since the last mark (or start()) into phase p.
    void mark(int p) {
        if (!on || !started) return;
        const auto t = Clock::now();
        ms[p] += std::chrono::duration<double, std::milli>(t - t0).count();
        t0 = t;
    }
    double total() const {
        double s = 0.0;
        for (int p = 0; p < kCount; ++p) s += ms[p];
        return s;
    }
    /// One line: each non-zero bucket with its share of the SUMMED buckets (so the shares sum to 100), then the
    /// residual "other" (the request wall the markers did not cover - round boundaries, a path that was not started).
    /// Nothing is printed for a timer that never started: the pipelined path has no serial rounds to decompose.
    void print(std::FILE* f, double wall_ms) const {
        if (!on || !started) return;
        const double sum = total();
        std::fprintf(f, "strata decode wall: %lld tokens, wall %.0f ms:", (long long) tokens, wall_ms);
        for (int p = 0; p < kCount; ++p) {
            if (ms[p] <= 0.0) continue;
            std::fprintf(f, " %s %.0f ms (%.1f%%)", name(p), ms[p], sum > 0.0 ? 100.0 * ms[p] / sum : 0.0);
        }
        const double other = wall_ms - sum;
        if (other > 0.5)
            std::fprintf(f, " other %.0f ms (%.1f%% of wall)", other, wall_ms > 0.0 ? 100.0 * other / wall_ms : 0.0);
        std::fprintf(f, "\n");
    }
};

}  // namespace strata::program
