// tests/program/decode_timing_test.cpp - STRATA_DECODE_WALL's accumulator, phase placement and print (CPU only).
#include "strata/program/decode_timing.hpp"

#include <cstdio>
#include <cstring>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}
bool only_bucket_set(const strata::program::DecTimer& t, int which) {
    for (int p = 0; p < strata::program::DecTimer::kCount; ++p)
        if (p != which && t.ms[p] != 0.0) return false;
    return true;
}
}  // namespace

int main() {
    using namespace strata::program;

    // the env gate: unset, empty, "0" and garbage are OFF; a truthy integer is ON
    check(!decode_wall_on(nullptr), "unset: off");
    check(!decode_wall_on(""), "empty: off");
    check(!decode_wall_on("0"), "\"0\": off");
    check(!decode_wall_on("garbage"), "garbage: off");
    check(decode_wall_on("1"), "\"1\": on");
    check(decode_wall_on("2"), "\"2\": on");

    // gate off: no accumulation, no start, and no output (the default path)
    DecTimer off;
    off.add(DecTimer::kVerify, 5.0);
    off.start();
    off.mark(DecTimer::kVerify);
    check(off.ms[DecTimer::kVerify] == 0.0, "gate off: add/start/mark are no-ops");
    std::FILE* f = std::tmpfile();
    off.print(f, 10.0);
    std::fflush(f);
    std::rewind(f);
    char buf[512] = {};
    const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
    check(n == 0, "gate off: print writes nothing");
    std::fclose(f);

    // no start(): nothing may accumulate, and nothing prints (the pipelined path's analogue)
    DecTimer unstarted;
    unstarted.on = true;
    unstarted.tokens = 300;
    unstarted.mark(DecTimer::kVerify);
    unstarted.mark(DecTimer::kSync);
    check(unstarted.total() == 0.0, "no start(): every mark charges nothing");
    check(only_bucket_set(unstarted, -1), "no start(): no bucket is set");
    check(!unstarted.started, "no start(): started stays false");
    f = std::tmpfile();
    unstarted.print(f, 30000.0);
    std::fflush(f);
    std::rewind(f);
    const size_t nu = std::fread(buf, 1, sizeof buf - 1, f);
    check(nu == 0, "no start(): print writes nothing (no epoch-to-now line)");
    std::fclose(f);

    // mark(): the interval lands in the bucket it is closed into, and only there
    DecTimer mk;
    mk.on = true;
    mk.start();
    for (volatile int i = 0; i < 1000000; ++i) {}
    mk.mark(DecTimer::kVerify);
    check(mk.ms[DecTimer::kVerify] > 0.0, "mark(kVerify): a positive interval after a busy loop");
    check(mk.ms[DecTimer::kVerify] < 5000.0, "mark(kVerify): bounded (a busy loop, not an epoch)");
    check(only_bucket_set(mk, DecTimer::kVerify), "mark(kVerify): every other bucket is exactly 0");
    const double v1 = mk.ms[DecTimer::kVerify];
    for (volatile int i = 0; i < 1000000; ++i) {}
    mk.mark(DecTimer::kDraft);
    check(mk.ms[DecTimer::kDraft] > 0.0, "mark(kDraft): the second interval lands in draft");
    check(mk.ms[DecTimer::kVerify] == v1, "mark(kDraft): verify is unchanged by the second segment");
    check(mk.total() == mk.ms[DecTimer::kVerify] + mk.ms[DecTimer::kDraft], "total() is the bucket sum");

    // start() opens a new round without charging the dropped interval: no cross-boundary accumulation
    DecTimer rb;
    rb.on = true;
    rb.start();
    for (volatile int i = 0; i < 1000000; ++i) {}
    rb.start();
    check(rb.total() == 0.0, "start() to start(): the first interval is dropped, not charged");

    // percentages divide by the SUMMED buckets (6+2+1+1 = 10), not the request wall (40), and "other"
    // is the residual wall the markers did not cover
    DecTimer on;
    on.on = true;
    on.started = true;
    on.tokens = 7;
    on.add(DecTimer::kVerify, 6.0);
    on.add(DecTimer::kDraft, 2.0);
    on.add(DecTimer::kKv, 1.0);
    on.add(DecTimer::kHost, 1.0);
    f = std::tmpfile();
    on.print(f, 40.0);
    std::fflush(f);
    std::rewind(f);
    const size_t n2 = std::fread(buf, 1, sizeof buf - 1, f);
    std::fclose(f);
    check(n2 > 0, "gate on: a line is written");
    check(std::strstr(buf, "strata decode wall: 7 tokens, wall 40 ms:") == buf, "the line's prefix, tokens and wall");
    check(std::strstr(buf, "verify 6 ms (60.0%)") != nullptr, "verify: share of the bucket sum, not the wall");
    check(std::strstr(buf, "draft 2 ms (20.0%)") != nullptr, "draft: share of the bucket sum");
    check(std::strstr(buf, "kv 1 ms (10.0%)") != nullptr, "kv: share of the bucket sum");
    check(std::strstr(buf, "host 1 ms (10.0%)") != nullptr, "host: share of the bucket sum");
    check(std::strstr(buf, "other 30 ms (75.0% of wall)") != nullptr, "the residual is printed");
    check(std::strstr(buf, "attention") == nullptr, "a zero bucket is not printed");
    check(std::strstr(buf, "moe_gemm") == nullptr, "a zero bucket is not printed (moe_gemm)");

    if (failures == 0) std::printf("decode_timing_test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
