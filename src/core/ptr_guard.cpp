// src/core/ptr_guard.cpp - opt-in host-pointer-into-pool guard (see the header).
//
// Everything here is inert with STRATA_PTR_GUARD unset: ptr_guard_enabled() is
// one cached bool, both check entry points return before touching any other
// state, and the per-where tables are never initialized.

#include "strata/core/ptr_guard.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::core {
namespace {

// Unset, empty or "0" = OFF.  Deliberately allocation-free: this runs on the
// first call, which may be a hot path.
bool env_flag(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr) return false;
    while (*v == ' ' || *v == '\t') ++v;
    if (*v == '\0') return false;
    if (v[0] == '0' && (v[1] == '\0' || v[1] == ' ' || v[1] == '\t')) return false;
    return true;
}

std::atomic<const char*> g_pool_base{nullptr};
std::atomic<uint64_t> g_pool_bytes{0};

// True when p is inside the registered range; fills the pool base and offset.
bool in_pool(const void* p, uintptr_t& base, uintptr_t& offset) noexcept {
    if (p == nullptr) return false;
    const char* b = g_pool_base.load(std::memory_order_acquire);
    if (b == nullptr) return false;
    const uint64_t n = g_pool_bytes.load(std::memory_order_relaxed);
    if (n == 0) return false;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if (a < lo || a - lo >= n) return false;
    base = lo;
    offset = a - lo;
    return true;
}

void print_hit(const char* where, const void* p, uintptr_t base, uintptr_t offset, const char* detail) {
    std::fprintf(stderr,
                 "strata ptr-guard: HOST POINTER IN DEVICE PATH: where=%s ptr=%p offset=%llu pool_base=%p "
                 "pool_bytes=%llu detail=%s\n",
                 where != nullptr ? where : "(null)", p,
                 (unsigned long long) offset, (const void*) base,
                 (unsigned long long) g_pool_bytes.load(std::memory_order_relaxed),
                 detail != nullptr ? detail : "-");
    std::fflush(stderr);
}

bool abort_on() noexcept {
    static const bool on = env_flag("STRATA_PTR_GUARD_ABORT");   // read once
    return on;
}

// Capped bookkeeping for the known-host seams: copies of the where string, so
// the table and the printing allocate nothing and a transient string is safe.
struct ExpectedEntry {
    char where[64];
    unsigned printed = 0;
    unsigned total = 0;
};
constexpr size_t kMaxExpectedWhere = 64;
ExpectedEntry g_expected[kMaxExpectedWhere];
size_t g_expected_n = 0;
std::mutex g_expected_mu;

}  // namespace

bool ptr_guard_enabled() noexcept {
    static const bool on = env_flag("STRATA_PTR_GUARD");
    return on;
}

void ptr_guard_set_pool_range(const void* base, uint64_t bytes) noexcept {
    // Size first, then the base, released: a reader that sees the base sees the
    // size that belongs to it (the range is set once, before serving threads).
    g_pool_bytes.store(base != nullptr ? bytes : 0, std::memory_order_relaxed);
    g_pool_base.store(static_cast<const char*>(base), std::memory_order_release);
}

void ptr_guard_check(const void* p, const char* where, const char* detail) {
    if (!ptr_guard_enabled()) return;
    uintptr_t base = 0, offset = 0;
    if (!in_pool(p, base, offset)) return;
    print_hit(where, p, base, offset, detail);   // LOSSLESS: every unexpected hit
    if (abort_on()) {
        std::fprintf(stderr, "strata ptr-guard: aborting (STRATA_PTR_GUARD_ABORT=1)\n");
        std::fflush(stderr);
        std::abort();
    }
}

void ptr_guard_check_expected(const void* p, const char* where, const char* detail) {
    if (!ptr_guard_enabled()) return;
    uintptr_t base = 0, offset = 0;
    if (!in_pool(p, base, offset)) return;

    const char* w = where != nullptr ? where : "(null)";
    std::lock_guard<std::mutex> lk(g_expected_mu);
    ExpectedEntry* e = nullptr;
    for (size_t i = 0; i < g_expected_n; ++i)
        if (std::strncmp(g_expected[i].where, w, sizeof g_expected[i].where - 1) == 0) { e = &g_expected[i]; break; }
    if (e == nullptr) {
        if (g_expected_n >= kMaxExpectedWhere) return;   // table exhausted: stay silent
        e = &g_expected[g_expected_n++];
        std::strncpy(e->where, w, sizeof e->where - 1);
        e->where[sizeof e->where - 1] = '\0';
    }
    ++e->total;
    if (e->printed < kExpectedPerWhere) {
        ++e->printed;
        print_hit(w, p, base, offset, detail);
    } else if (e->total == kExpectedPerWhere + 1) {
        std::fprintf(stderr,
                     "strata ptr-guard: expected seam where=%s capped at %u lines (a known host handoff); "
                     "further hits are counted, not printed\n",
                     w, kExpectedPerWhere);
        std::fflush(stderr);
    }
}

}  // namespace strata::core
