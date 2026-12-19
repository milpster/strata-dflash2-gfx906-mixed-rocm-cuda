// src/core/ptr_guard.cpp - opt-in host-pointer-into-pool guard (see the header).
//
// No expected seam is gated on pool membership: every line says in_pool=0|1, and
// a pointer outside the VMA prints pool_base=0x0 offset=0.  The conversation and
// adapter seams deduplicate on the pointer identity (a repeat says nothing new);
// every DISTINCT operand prints.  The unexpected seams and the fill boundaries
// stay lossless and pool-gated.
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

// True when p is inside the registered range; fills the pool base and offset,
// or (base=0, offset=0) when outside.  Never a gate: callers choose whether to
// print, and the line always states in_pool.
bool in_pool(const void* p, uintptr_t& base, uintptr_t& offset) noexcept {
    base = 0;
    offset = 0;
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

size_t tuple_ceiling() noexcept {
    static const size_t c = [] {
        const char* v = std::getenv("STRATA_PTR_GUARD_CEILING");
        if (v == nullptr) return kDedupDistinctCeiling;
        const long long n = std::atoll(v);
        return n > 0 ? (size_t) n : kDedupDistinctCeiling;
    }();
    return c;
}

void print_hit(const void* p, const char* where, const char* detail, bool inside,
               uintptr_t base, uintptr_t offset) {
    std::fprintf(stderr,
                 "strata ptr-guard: HOST POINTER IN DEVICE PATH: where=%s in_pool=%d ptr=%p offset=%llu "
                 "pool_base=0x%llx pool_bytes=%llu detail=%s\n",
                 where != nullptr ? where : "(null)", inside ? 1 : 0, p,
                 (unsigned long long) (inside ? offset : 0),
                 (unsigned long long) (inside ? base : 0),
                 (unsigned long long) g_pool_bytes.load(std::memory_order_relaxed),
                 detail != nullptr ? detail : "-");
    std::fflush(stderr);
}

// ---- adapter dedup: (where, pointer) ---------------------------------------
struct DedupKey {
    char where[48];
    uintptr_t ptr;
    bool operator==(const DedupKey& o) const noexcept {
        return ptr == o.ptr && std::strncmp(where, o.where, sizeof where) == 0;
    }
};
struct DedupKeyHash {
    size_t operator()(const DedupKey& k) const noexcept {
        size_t h = std::hash<uintptr_t>{}(k.ptr);
        for (const char* c = k.where; *c != '\0'; ++c) h = h * 131 + (unsigned char) *c;
        return h;
    }
};
struct DedupVal { uint64_t hits = 0; bool inside = false; uintptr_t base = 0; };
std::unordered_map<DedupKey, DedupVal, DedupKeyHash>* g_dedup = nullptr;   // lazy
std::mutex g_dedup_mu;
bool g_dedup_at_exit = false;
bool g_dedup_ceiling_noted = false;
uint64_t g_dedup_ceiling_skips = 0;

void dedup_summary_at_exit() {
    if (g_dedup == nullptr) return;
    std::lock_guard<std::mutex> lk(g_dedup_mu);
    uint64_t repeated = 0, suppressed = 0;
    for (const auto& kv : *g_dedup) {
        if (kv.second.hits <= 1) continue;
        ++repeated;
        suppressed += kv.second.hits - 1;
        std::fprintf(stderr,
                     "strata ptr-guard: repeated: where=%s ptr=0x%llx hits=%llu\n",
                     kv.first.where, (unsigned long long) kv.first.ptr,
                     (unsigned long long) kv.second.hits);
    }
    std::fprintf(stderr,
                 "strata ptr-guard: dedup summary: distinct=%zu reused=%llu suppressed_hits=%llu "
                 "ceiling_reached=%d ceiling_skips=%llu\n",
                 g_dedup->size(), (unsigned long long) repeated, (unsigned long long) suppressed,
                 g_dedup_ceiling_noted ? 1 : 0, (unsigned long long) g_dedup_ceiling_skips);
    std::fflush(stderr);
}

// ---- conversation dedup: (where, role, buf, pointer) -----------------------
struct ConvKey {
    char where[48];
    char role[8];
    char buf[32];
    uintptr_t ptr;
    bool operator==(const ConvKey& o) const noexcept {
        return ptr == o.ptr && std::strncmp(where, o.where, sizeof where) == 0 &&
               std::strncmp(role, o.role, sizeof role) == 0 && std::strncmp(buf, o.buf, sizeof buf) == 0;
    }
};
struct ConvKeyHash {
    size_t operator()(const ConvKey& k) const noexcept {
        size_t h = std::hash<uintptr_t>{}(k.ptr);
        for (const char* c = k.where; *c != '\0'; ++c) h = h * 131 + (unsigned char) *c;
        for (const char* c = k.role; *c != '\0'; ++c) h = h * 131 + (unsigned char) *c;
        for (const char* c = k.buf; *c != '\0'; ++c) h = h * 131 + (unsigned char) *c;
        return h;
    }
};
struct ConvVal { uint64_t hits = 0; bool inside = false; uintptr_t base = 0; };
std::unordered_map<ConvKey, ConvVal, ConvKeyHash>* g_conv = nullptr;   // lazy
std::mutex g_conv_mu;
bool g_conv_at_exit = false;
bool g_conv_ceiling_noted = false;
uint64_t g_conv_ceiling_skips = 0;

void conv_summary_at_exit() {
    if (g_conv == nullptr) return;
    std::lock_guard<std::mutex> lk(g_conv_mu);
    uint64_t repeated = 0, suppressed = 0;
    for (const auto& kv : *g_conv) {
        if (kv.second.hits <= 1) continue;
        ++repeated;
        suppressed += kv.second.hits - 1;
        std::fprintf(stderr,
                     "strata ptr-guard: conversation repeated: where=%s role=%s buf=%s ptr=0x%llx hits=%llu\n",
                     kv.first.where, kv.first.role, kv.first.buf,
                     (unsigned long long) kv.first.ptr, (unsigned long long) kv.second.hits);
    }
    std::fprintf(stderr,
                 "strata ptr-guard: conversation summary: distinct_tuples=%zu reused=%llu "
                 "suppressed_hits=%llu ceiling_reached=%d ceiling_skips=%llu\n",
                 g_conv->size(), (unsigned long long) repeated, (unsigned long long) suppressed,
                 g_conv_ceiling_noted ? 1 : 0, (unsigned long long) g_conv_ceiling_skips);
    std::fflush(stderr);
}

void copy_field(char* dst, size_t cap, const char* src) noexcept {
    if (cap == 0) return;
    std::strncpy(dst, src != nullptr ? src : "-", cap - 1);
    dst[cap - 1] = '\0';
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

bool ptr_guard_in_pool(const void* p) noexcept {
    uintptr_t base = 0, offset = 0;
    return in_pool(p, base, offset);   // never gated: the range is published at store open
}

uint64_t ptr_guard_pool_offset(const void* p) noexcept {
    uintptr_t base = 0, offset = 0;
    return in_pool(p, base, offset) ? (uint64_t) offset : 0;
}

void ptr_guard_check(const void* p, const char* where, const char* detail) {
    if (!ptr_guard_enabled()) return;
    uintptr_t base = 0, offset = 0;
    if (!in_pool(p, base, offset)) return;               // unexpected seams: pool hits only
    print_hit(p, where, detail, true, base, offset);
    if (abort_on()) {
        std::fprintf(stderr, "strata ptr-guard: aborting (STRATA_PTR_GUARD_ABORT=1)\n");
        std::fflush(stderr);
        std::abort();
    }
}

void ptr_guard_check_expected(const void* p, const char* where, const char* detail) {
    if (!ptr_guard_enabled()) return;
    uintptr_t base = 0, offset = 0;
    const bool inside = in_pool(p, base, offset);
    print_hit(p, where, detail, inside, base, offset);   // NOT gated: in_pool is a token
}

void ptr_guard_check_fill(const void* p, const char* where, int64_t layer, int64_t expert,
                          int32_t slot, const char* how, uint64_t bytes) {
    if (!ptr_guard_enabled()) return;
    uintptr_t base = 0, offset = 0;
    if (!in_pool(p, base, offset)) return;
    char detail[160];
    std::snprintf(detail, sizeof detail, "layer=%lld expert=%lld slot=%d fill=%s bytes=%llu",
                  (long long) layer, (long long) expert, (int) slot,
                  how != nullptr ? how : "-", (unsigned long long) bytes);
    print_hit(p, where, detail, true, base, offset);
    if (abort_on()) {
        std::fprintf(stderr, "strata ptr-guard: aborting (STRATA_PTR_GUARD_ABORT=1)\n");
        std::fflush(stderr);
        std::abort();
    }
}

void ptr_guard_check_copy(const void* p, const char* where, const char* role, const char* buf, uint64_t bytes) {
    if (!ptr_guard_enabled()) return;
    uintptr_t base = 0, offset = 0;
    const bool inside = in_pool(p, base, offset);

    ConvKey key{};
    copy_field(key.where, sizeof key.where, where);
    copy_field(key.role, sizeof key.role, role);
    copy_field(key.buf, sizeof key.buf, buf);
    key.ptr = reinterpret_cast<uintptr_t>(p);

    {
        std::lock_guard<std::mutex> lk(g_conv_mu);
        if (g_conv == nullptr) {
            g_conv = new std::unordered_map<ConvKey, ConvVal, ConvKeyHash>();
            g_conv->reserve(4096);
            if (!g_conv_at_exit) { std::atexit(conv_summary_at_exit); g_conv_at_exit = true; }
        }
        auto it = g_conv->find(key);
        if (it != g_conv->end()) { ++it->second.hits; return; }   // repeat: count only, no output
        if (g_conv->size() >= tuple_ceiling()) {
            ++g_conv_ceiling_skips;
            if (!g_conv_ceiling_noted) {
                g_conv_ceiling_noted = true;
                std::fprintf(stderr,
                             "strata ptr-guard: conversation tuple ceiling of %zu reached: NEW (where,role,buf,ptr) "
                             "tuples are no longer printed; this seam's output is a LOWER BOUND\n",
                             tuple_ceiling());
                std::fflush(stderr);
            }
            return;
        }
        ConvVal v;
        v.hits = 1;
        v.inside = inside;
        v.base = base;
        g_conv->emplace(key, v);
    }
    char detail[160];
    std::snprintf(detail, sizeof detail, "role=%s buf=%s bytes=%llu",
                  role != nullptr ? role : "-", buf != nullptr ? buf : "-",
                  (unsigned long long) bytes);
    print_hit(p, where, detail, inside, base, offset);
}

void ptr_guard_check_dedup(const void* p, const char* where, int64_t layer, int64_t expert) {
    if (!ptr_guard_enabled()) return;
    uintptr_t base = 0, offset = 0;
    const bool inside = in_pool(p, base, offset);

    DedupKey key{};
    copy_field(key.where, sizeof key.where, where);
    key.ptr = reinterpret_cast<uintptr_t>(p);

    {
        std::lock_guard<std::mutex> lk(g_dedup_mu);
        if (g_dedup == nullptr) {
            g_dedup = new std::unordered_map<DedupKey, DedupVal, DedupKeyHash>();
            g_dedup->reserve(4096);
            if (!g_dedup_at_exit) { std::atexit(dedup_summary_at_exit); g_dedup_at_exit = true; }
        }
        auto it = g_dedup->find(key);
        if (it != g_dedup->end()) { ++it->second.hits; return; }
        if (g_dedup->size() >= tuple_ceiling()) {
            ++g_dedup_ceiling_skips;
            if (!g_dedup_ceiling_noted) {
                g_dedup_ceiling_noted = true;
                std::fprintf(stderr,
                             "strata ptr-guard: dedup ceiling of %zu reached: NEW pointers are no longer printed; "
                             "this seam's output is a LOWER BOUND\n",
                             tuple_ceiling());
                std::fflush(stderr);
            }
            return;
        }
        DedupVal v;
        v.hits = 1;
        v.inside = inside;
        v.base = base;
        g_dedup->emplace(key, v);
    }
    char detail[96];
    std::snprintf(detail, sizeof detail, "layer=%lld expert=%lld",
                  (long long) layer, (long long) expert);
    print_hit(p, where, detail, inside, base, offset);
}

}  // namespace strata::core
