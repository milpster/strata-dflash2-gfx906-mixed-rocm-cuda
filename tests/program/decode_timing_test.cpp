// tests/program/decode_timing_test.cpp - STRATA_DECODE_TIMING's accumulator and print (CPU only).
#include "strata/program/decode_timing.hpp"

#include <cstdio>
#include <cstring>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}
}  // namespace

int main() {
    using namespace strata::program;

    // the env gate: unset, empty, "0" and garbage are OFF; a truthy integer is ON
    check(!decode_timing_on(nullptr), "unset: off");
    check(!decode_timing_on(""), "empty: off");
    check(!decode_timing_on("0"), "\"0\": off");
    check(!decode_timing_on("garbage"), "garbage: off");
    check(decode_timing_on("1"), "\"1\": on");
    check(decode_timing_on("2"), "\"2\": on");

    // gate off: no accumulation and no output (the default path)
    DecTimer off;
    off.add(DecTimer::kVerify, 5.0);
    check(off.ms[DecTimer::kVerify] == 0.0, "gate off: add is a no-op");
    std::FILE* f = std::tmpfile();
    off.print(f, 10.0);
    std::fflush(f);
    std::rewind(f);
    char buf[256] = {};
    const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
    check(n == 0, "gate off: print writes nothing");
    std::fclose(f);

    // gate on: the buckets accumulate and print with percentages of the passed wall
    DecTimer on;
    on.on = true;
    on.tokens = 7;
    on.add(DecTimer::kDraft, 2.0);
    on.add(DecTimer::kVerify, 6.0);
    on.add(DecTimer::kKv, 1.0);
    on.add(DecTimer::kHost, 1.0);
    f = std::tmpfile();
    on.print(f, 10.0);
    std::fflush(f);
    std::rewind(f);
    const size_t n2 = std::fread(buf, 1, sizeof buf - 1, f);
    std::fclose(f);
    check(n2 > 0, "gate on: a line is written");
    check(std::strstr(buf, "7 tokens") != nullptr, "the line names the token count");
    check(std::strstr(buf, "wall 10 ms") != nullptr, "the line names the wall");
    check(std::strstr(buf, "verify 6 ms (60.0%)") != nullptr, "verify prints with its share");
    check(std::strstr(buf, "draft 2 ms (20.0%)") != nullptr, "draft prints with its share");
    check(std::strstr(buf, "kv 1 ms (10.0%)") != nullptr, "kv prints with its share");
    check(std::strstr(buf, "attention") == nullptr, "a zero bucket is not printed");

    // mark(): the elapsed time lands in the bucket it is closed into
    DecTimer mk;
    mk.on = true;
    mk.start();
    for (volatile int i = 0; i < 1000000; ++i) {}
    mk.mark(DecTimer::kVerify);
    check(mk.ms[DecTimer::kVerify] >= 0.0, "mark accumulates a non-negative interval (no clock assertion)");

    if (failures == 0) std::printf("decode_timing_test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
