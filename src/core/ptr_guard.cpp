// src/core/ptr_guard.cpp - opt-in host-pointer-into-pool guard (see the header).
//
// Three entry points, one rule: no DISTINCT hit is ever invisible.  The two
// high-frequency expected seams (pool_store:acquire, pool_adapter:blob_stable)
// fold a REPEATED (where, offset) into a counter - one line per distinct blob,
// then an atexit summary - because a second acquire of the same blob at the same
// offset says nothing new and costs an fprintf+fflush on a hot path.  Every
// unexpected seam (device aliases, fill boundaries) stays lossless.
//
// Everything here is inert with STRATA_PTR_GUARD unset: ptr_guard_enabled() is
// one cached bool and every entry point returns before touching other state.

#include "strata/core/ptr_guard.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>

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

bool abort_on() noexcept {
    static const bool g_on = env_flag("STRATA_PTR_GUARD_ABORT");   // read once
    return g_on;
}

void print_hit(const void* p, const char* where, const char* detail, uintptr_t base, uintptr_t offset) {
    std::fprintf(stderr,
                 "strata ptr-guard: HOST POINTER IN DEVICE PATH: where=%s ptr=%p offset=%llu pool_base=%p "
                 "pool_bytes=%llu detail=%s\n",
                 where != nullptr ? where : "(null)", p,
                 (unsigned long long) offset, (const void*) base,
                 (unsigned long long) g_pool_bytes.load(std::memory_order_relaxed),
                 detail != nullptr ? detail : "-");
    std::fflush(stderr);
}

// allow_abort = false for the known-host seams: they are expected, and an abort
// there would kill a boot that would otherwise reach the fault.
void check_and_print(const void* p, const char* where, const char* detail, bool allow_abort) {
    if (!ptr_guard_enabled()) return;
    uintptr_t base = 0, offset = 0;
    if (!in_pool(p, base, offset)) return;
    print_hit(p, where, detail, base, offset);   // every hit, no dedupe
    if (allow_abort && abort_on()) {
        std::fprintf(stderr, "strata ptr-guard: aborting (STRATA_PTR_GUARD_ABORT=1)\n");
        std::fflush(stderr);
        std::abort();
    }
}

// ---- dedup table for the two high-frequency expected seams ------------------
//
// Key: a copy of the where string + the offset into the pool.  Value: hits.
// Built lazily on the first in-range hit, so an unset guard allocates nothing.
struct DedupKey {
    char where[48];
    uintptr_t offset;
    bool operator==(const DedupKey& o) const noexcept {
        return offset == o.offset && std::strncmp(where, o.where, sizeof where) == 0;
    }
};
struct DedupKeyHash {
    size_t operator()(const DedupKey& k) const noexcept {
        size_t h = std::hash<uintptr_t>{}(k.offset);
        for (const char* c = k.where; *c != '\0'; ++c) h = h * 131 + (unsigned char) *c;
        return h;
    }
};
struct DedupVal { uint64_t hits = 0; uintptr_t base = 0; };

std::unordered_map<DedupKey, DedupVal, DedupKeyHash>* g_dedup = nullptr;   // lazy
std::mutex g_dedup_mu;
bool g_dedup_at_exit_registered = false;
bool g_dedup_ceiling_reported = false;
uint64_t g_dedup_ceiling_skips = 0;

void dedup_summary_at_exit() {
    // Called from atexit (single thread, after main).  One line per REUSED
    // offset; distinct offsets were already printed at their first hit.
    if (g_dedup == nullptr) return;
    std::lock_guard<std::mutex> lk(g_dedup_mu);
    uint64_t repeated = 0;
    for (const auto& kv : *g_dedup) {
        if (kv.second.hits > 1) ++repeated;
        if (kv.second.hits > 1)
            std::fprintf(stderr,
                         "strata ptr-guard: repeated: where=%s offset=0x%llx ptr=%p hits=%llu\n",
                         kv.first.where, (unsigned long long) kv.first.offset,
                         (const void*) (kv.second.base + kv.first.offset),
                         (unsigned long long) kv.second.hits);
    }
    std::fprintf(stderr,
                 "strata ptr-guard: dedup summary: distinct where+offset=%zu reused=%llu "
                 "suppressed_hits=%llu ceiling_reached=%d ceiling_skips=%llu\n",
                 g_dedup->size(), (unsigned long long) repeated,
                 (unsigned long long) [&] { uint64_t s = 0; for (const auto& kv : *g_dedup) s += kv.second.hits - 1; return s; }(),
                 g_dedup_ceiling_reported ? 1 : 0, (unsigned long long) g_dedup_ceiling_skips);
    std::fflush(stderr);
}

// ---- capped table for the conversation-cache copy seams ---------------------
//
// At most kConversationPerWhere lines per where string; further hits are counted
// and summarised once as a LOWER BOUND.  An atexit summary prints the exact
// totals, so a run that dies on the fault still keeps the first four lines (and
// their pointers) for every seam it reached.
struct CappedEntry {
    char where[64];
    unsigned printed = 0;
    uint64_t total = 0;
};
constexpr size_t kMaxCappedWhere = 64;
CappedEntry g_capped[kMaxCappedWhere];
size_t g_capped_n = 0;
std::mutex g_capped_mu;
bool g_capped_at_exit = false;

void capped_summary_at_exit() {
    std::lock_guard<std::mutex> lk(g_capped_mu);
    for (size_t i = 0; i < g_capped_n; ++i) {
        const CappedEntry& e = g_capped[i];
        if (e.total <= kConversationPerWhere) continue;
        std::fprintf(stderr,
                     "strata ptr-guard: conversation summary: where=%s printed=%u total=%llu "
                     "(the first %u lines are a LOWER BOUND)\n",
                     e.where, e.printed, (unsigned long long) e.total, kConversationPerWhere);
    }
    std::fflush(stderr);
}

}  // namespace

bool ptr_guard_enabled() noexcept {
    static const bool g_on = env_flag("STRATA_PTR_GUARD");
    return g_on;
}

void ptr_guard_set_pool_range(const void* base, uint64_t bytes) noexcept {
    // Size first, then the base, released: a reader that sees the base sees the
    // size that belongs to it (the range is set once, before serving threads).
    g_pool_bytes.store(base != nullptr ? bytes : 0, std::memory_order_relaxed);
    g_pool_base.store(static_cast<const char*>(base), std::memory_order_release);
}

void ptr_guard_check(const void* p, const char* where, const char* detail) {
    check_and_print(p, where, detail, /*allow_abort=*/true);
}

void ptr_guard_check_expected(const void* p, const char* where, const char* detail) {
    check_and_print(p, where, detail, /*allow_abort=*/false);
}

void ptr_guard_check_fill(const void* p, const char* where, int64_t layer, int64_t expert,
                          int32_t slot, const char* how, uint64_t bytes) {
    if (!ptr_guard_enabled()) return;
    uintptr_t base = 0, offset = 0;
    if (!in_pool(p, base, offset)) return;
    // The copy range matters: a guarded blob START is not the fault address, the
    // fault can be anywhere inside the bytes the copy is about to read.
    char detail[160];
    std::snprintf(detail, sizeof detail, "layer=%lld expert=%lld slot=%d fill=%s bytes=%llu",
                  (long long) layer, (long long) expert, (int) slot,
                  how != nullptr ? how : "-", (unsigned long long) bytes);
    print_hit(p, where, detail, base, offset);
    if (abort_on()) {
        std::fprintf(stderr, "strata ptr-guard: aborting (STRATA_PTR_GUARD_ABORT=1)\n");
        std::fflush(stderr);
        std::abort();
    }
}

void ptr_guard_check_copy(const void* p, const char* where, const char* role, const char* buf, uint64_t bytes) {
    if (!ptr_guard_enabled()) return;
    uintptr_t base = 0, offset = 0;
    if (!in_pool(p, base, offset)) return;

    const char* w = where != nullptr ? where : "(null)";
    CappedEntry* e = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_capped_mu);
        if (!g_capped_at_exit) {
            std::atexit(capped_summary_at_exit);
            g_capped_at_exit = true;
        }
        for (size_t i = 0; i < g_capped_n; ++i)
            if (std::strncmp(g_capped[i].where, w, sizeof g_capped[i].where - 1) == 0) { e = &g_capped[i]; break; }
        if (e == nullptr) {
            if (g_capped_n >= kMaxCappedWhere) return;   // table exhausted: bounded, already noticed per seam
            e = &g_capped[g_capped_n++];
            std::strncpy(e->where, w, sizeof e->where - 1);
            e->where[sizeof e->where - 1] = '\0';
        }
        ++e->total;
        if (e->printed >= kConversationPerWhere) {
            if (e->total == kConversationPerWhere + 1) {
                std::fprintf(stderr,
                             "strata ptr-guard: conversation seam where=%s capped at %u lines; further hits are "
                             "counted, not printed (the printed set is a LOWER BOUND)\n",
                             w, kConversationPerWhere);
                std::fflush(stderr);
            }
            return;
        }
        ++e->printed;
    }
    char detail[160];
    std::snprintf(detail, sizeof detail, "role=%s buf=%s bytes=%llu",
                  role != nullptr ? role : "-", buf != nullptr ? buf : "-",
                  (unsigned long long) bytes);
    print_hit(p, w, detail, base, offset);
}

void ptr_guard_check_dedup(const void* p, const char* where, int64_t layer, int64_t expert) {
    if (!ptr_guard_enabled()) return;
    uintptr_t base = 0, offset = 0;
    if (!in_pool(p, base, offset)) return;

    const char* w = where != nullptr ? where : "(null)";
    DedupKey key{};
    std::strncpy(key.where, w, sizeof key.where - 1);
    key.offset = offset;

    {
        std::lock_guard<std::mutex> lk(g_dedup_mu);
        if (g_dedup == nullptr) {
            g_dedup = new std::unordered_map<DedupKey, DedupVal, DedupKeyHash>();
            g_dedup->reserve(4096);
            if (!g_dedup_at_exit_registered) {
                std::atexit(dedup_summary_at_exit);
                g_dedup_at_exit_registered = true;
            }
        }
        auto it = g_dedup->find(key);
        if (it != g_dedup->end()) {          // repeat: one counter, no formatting, no flush
            ++it->second.hits;
            return;
        }
        if (g_dedup->size() >= kDedupDistinctCeiling) {
            // Never silent: say once that new offsets are no longer printed.
            ++g_dedup_ceiling_skips;
            if (!g_dedup_ceiling_reported) {
                g_dedup_ceiling_reported = true;
                std::fprintf(stderr,
                             "strata ptr-guard: dedup ceiling of %zu distinct offsets reached: NEW offsets are "
                             "no longer printed, this seam's output is a LOWER BOUND\n",
                             kDedupDistinctCeiling);
                std::fflush(stderr);
            }
            return;
        }
        DedupVal v;
        v.hits = 1;
        v.base = base;
        g_dedup->emplace(key, v);
    }
    // First time this (where, offset) is seen: build the detail and print it.
    char detail[64];
    std::snprintf(detail, sizeof detail, "layer=%lld expert=%lld",
                  (long long) layer, (long long) expert);
    print_hit(p, w, detail, base, offset);
}

}  // namespace strata::core
