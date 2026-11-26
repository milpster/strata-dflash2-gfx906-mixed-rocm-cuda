// src/core/ptr_guard.cpp - opt-in host-pointer-into-pool guard (see the header).
//
// Everything here is inert with STRATA_PTR_GUARD unset: ptr_guard_enabled() is
// one cached bool, ptr_guard_check() returns before touching any other state,
// and the seen-string table is never initialized.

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

// "Print once per where string": a fixed table of copies, so neither the table
// nor the printing allocates and a transient call-site string cannot dangle.
constexpr size_t kMaxWhere = 64;
constexpr size_t kWhereLen = 64;
char g_seen_where[kMaxWhere][kWhereLen];
size_t g_seen_count = 0;
std::mutex g_seen_mu;

bool first_time_for(const char* where) {
    if (where == nullptr) where = "(null)";
    std::lock_guard<std::mutex> lk(g_seen_mu);
    for (size_t i = 0; i < g_seen_count; ++i)
        if (std::strncmp(g_seen_where[i], where, kWhereLen - 1) == 0) return false;
    if (g_seen_count < kMaxWhere) {
        std::strncpy(g_seen_where[g_seen_count], where, kWhereLen - 1);
        g_seen_where[g_seen_count][kWhereLen - 1] = '\0';
        ++g_seen_count;
    }
    return true;
}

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
    if (!ptr_guard_enabled() || p == nullptr) return;
    const char* base = g_pool_base.load(std::memory_order_acquire);
    if (base == nullptr) return;
    const uint64_t bytes = g_pool_bytes.load(std::memory_order_relaxed);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
    if (addr < lo || addr - lo >= bytes) return;

    if (!first_time_for(where)) return;
    std::fprintf(stderr,
                 "strata ptr-guard: HOST POINTER IN DEVICE PATH: where=%s ptr=%p offset=%llu pool_base=%p "
                 "pool_bytes=%llu detail=%s\n",
                 where != nullptr ? where : "(null)", p,
                 (unsigned long long) (addr - lo), (const void*) base,
                 (unsigned long long) bytes, detail != nullptr ? detail : "-");
    std::fflush(stderr);

    static const bool abort_on = env_flag("STRATA_PTR_GUARD_ABORT");
    if (abort_on) {
        std::fprintf(stderr, "strata ptr-guard: aborting (STRATA_PTR_GUARD_ABORT=1)\n");
        std::fflush(stderr);
        std::abort();
    }
}

}  // namespace strata::core
