// src/core/pool_expert_cache.cpp - CPU expert-cache foundation over ram_pool.
//
// Single std::list<Entry> LRU, linear lookup.  Cache owns one PoolLease per
// entry; borrowers own copies and may outlive the cache.  Release never
// allocates.  Reader is invoked under the mutex and is non-reentrant.
//
// Allocation/pressure contract: retry+evict happens ONLY on
// std::errc::no_buffer_space (no fitting range).  Metadata errors
// (not_enough_memory) and invalid requests never purge the cache.  A pending
// list node is prepared before any pool allocation, pressure eviction, or read,
// so nothing throws after shared state starts mutating.

#include "strata/core/pool_expert_cache.hpp"

#include <cstdint>
#include <stdexcept>
#include <system_error>
#include <utility>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace strata::core {

namespace {

// System page size for alignment.  On Linux this is the real page size; on
// non-Linux it is arithmetic-only and pool creation is unsupported there.
uint64_t cache_page_size() noexcept {
#if defined(__linux__)
    const long page = ::sysconf(_SC_PAGESIZE);
    return page > 0 ? static_cast<uint64_t>(page) : 0;
#else
    return 4096ull;
#endif
}

// (layer, expert) -> one key, the same packing the pool adapter uses for its borrower table.
uint64_t key_of(int64_t layer, int64_t expert) noexcept {
    return (static_cast<uint64_t>(layer) << 32) | static_cast<uint64_t>(expert & 0xFFFFFFFFll);
}

#if defined(STRATA_RAM_POOL_TEST)
// Test-only seam: invoked once before the pending Entry node is emplaced, so a
// hook can throw std::bad_alloc to force deterministic pending-node failure
// without any global new interception.  Not called on release/clear.
void (*g_pre_emplace_fault)() = nullptr;
#endif

}  // namespace

// Forward-declared below: rounds bytes up to page alignment.
bool detail_round_up(uint64_t v, uint64_t align, uint64_t& out);

PoolExpertCache::~PoolExpertCache() {
    clear();
}

std::error_code PoolExpertCache::acquire(int64_t layer, int64_t expert,
                                         uint64_t bytes,
                                         const ExpertReader& reader,
                                         PoolLease& out) {
    return acquire_impl(layer, expert, bytes, reader, out, false, true);
}

std::error_code PoolExpertCache::acquire_pinned(int64_t layer, int64_t expert,
                                                uint64_t bytes,
                                                const ExpertReader& reader,
                                                PoolLease& out, bool evictable) {
    return acquire_impl(layer, expert, bytes, reader, out, true, evictable);
}

std::error_code PoolExpertCache::acquire_impl(int64_t layer, int64_t expert,
                                              uint64_t bytes,
                                              const ExpertReader& reader,
                                              PoolLease& out, bool pin, bool evictable) {
    if (pool_ == nullptr || !reader || layer < 0 || expert < 0 ||
        bytes == 0) {
        return std::make_error_code(std::errc::invalid_argument);
    }

    const uint64_t page = cache_page_size();
    uint64_t reserved = 0;
    if (!detail_round_up(bytes, page, reserved) || reserved > pool_->capacity())
        return std::make_error_code(std::errc::invalid_argument);

    std::unique_lock<std::mutex> g(mu_);

    const uint64_t key = key_of(layer, expert);
    // ---- hit path: validate bytes, promote, return lease copy (no read) ----
    // (an indexed but unpublished node belongs to a miss still reading its bytes: not a hit yet)
    if (auto found = index_.find(key); found != index_.end() && found->second->published) {
        auto it = found->second;
        if (it->requested_bytes != bytes) {
            return std::make_error_code(std::errc::invalid_argument);
        }
        if (pin) {
            it->pinned = true;
            it->evictable = evictable;
        }
        lru_.splice(lru_.begin(), lru_, it);
        ++hits_;
        hit_bytes_ += bytes;
        PoolLease copy = it->lease;
        g.unlock();
        out = std::move(copy);
        return {};
    }
    // ---- miss path ----
    // Prepare the pending Entry node in a temporary list BEFORE pool allocation
    // / pressure / read, so no allocation throws after shared state mutates.
    std::list<Entry> pending_list;
    Entry pending;
    pending.layer = layer;
    pending.expert = expert;
    pending.requested_bytes = bytes;
    pending.pinned = pin;
    pending.evictable = evictable;

    // All cache metadata is ready before pool admission, eviction or I/O.
    try {
#if defined(STRATA_RAM_POOL_TEST)
        if (g_pre_emplace_fault) g_pre_emplace_fault();
#endif
        pending_list.push_front(std::move(pending));
        // Reserve the index node HERE: a map insert may allocate, and the store calls this from a noexcept
        // path whose prompt caller aborts, so an allocation after the first shared mutation would be a process
        // death instead of an error return.  A std::list iterator survives splice, so the mapping stays valid
        // once the node is published (published=true), and until then a lookup skips it.
        index_[key] = pending_list.begin();
    } catch (const std::bad_alloc&) {
        return std::make_error_code(std::errc::not_enough_memory);
    } catch (const std::length_error&) {
        return std::make_error_code(std::errc::not_enough_memory);
    }

    const auto pending_it = pending_list.begin();
    // Undo our mapping on any failure below; only if it still points at OUR node (a racing duplicate on the
    // parallel path may own the key by then).
    const auto drop_index = [&] {
        const auto f = index_.find(key);
        if (f != index_.end() && f->second == pending_it) index_.erase(f);
    };

    ++misses_;
    PoolLease& candidate = pending_list.front().lease;
    std::error_code ec = pool_->pool_alloc(bytes, page, candidate);
    while (ec == std::errc::no_buffer_space) {
        // Evict the LRU tail.  The cold fill's EVICTABLE pins are victims like anything else (the entry's
        // lease is the only reference to its range, so dropping it really frees the bytes, and the pair is
        // re-read on its next use); only a HARD pin is skipped - and a hard pin's range is also held by the
        // fill's own lease, so skipping it changes nothing but keeps a copy the pool can never take back.
        // When nothing is evictable the pool refuses, which is the honest answer.
        auto victim = lru_.end();
        for (auto it = lru_.end(); it != lru_.begin();) {
            --it;
            if (!it->pinned || it->evictable) { victim = it; break; }
        }
        if (victim == lru_.end()) break;   // nothing evictable: keep the no_buffer_space
        evicted_bytes_ += victim->lease.size();
        index_.erase(key_of(victim->layer, victim->expert));
        lru_.erase(victim);  // Drop only the cache's reference.
        ++evictions_;
        ec = pool_->pool_alloc(bytes, page, candidate);
    }
    if (ec) { drop_index(); return ec; }

    // Read payload under lock.  Reader bad_alloc/length caught here.  Failed
    // read publishes no entry, preserves populated out, releases candidate.
    uint8_t* dest = static_cast<uint8_t*>(pending_list.begin()->lease.data());
    std::error_code read_ec{};
    try {
        read_ec = reader(layer, expert, dest, bytes);
    } catch (const std::bad_alloc&) {
        read_ec = std::make_error_code(std::errc::not_enough_memory);
    } catch (const std::length_error&) {
        read_ec = std::make_error_code(std::errc::not_enough_memory);
    } catch (...) {
        read_ec = std::make_error_code(std::errc::io_error);
    }
    if (read_ec) {
        pending_list.begin()->lease = PoolLease{};  // release candidate
        drop_index();
        return read_ec;
    }
    miss_bytes_ += bytes;   // read succeeded: these bytes came from disk, not the cache

    // Commit: splice the pending node into the LRU front and point its (already allocated) index node at it.
    // Assigning through an existing key allocates nothing; the try is only for the case where the mapping
    // vanished while we read (release() of that key), and it rolls the entry back on failure.
    lru_.splice(lru_.begin(), pending_list, pending_it);
    lru_.begin()->published = true;
    if (const auto f = index_.find(key); f != index_.end()) {
        f->second = lru_.begin();
    } else {
        try {
            index_[key] = lru_.begin();
        } catch (const std::bad_alloc&) {
            lru_.begin()->lease = PoolLease{};
            lru_.erase(lru_.begin());
            return std::make_error_code(std::errc::not_enough_memory);
        } catch (const std::length_error&) {
            lru_.begin()->lease = PoolLease{};
            lru_.erase(lru_.begin());
            return std::make_error_code(std::errc::not_enough_memory);
        }
    }
    PoolLease copy = lru_.begin()->lease;
    g.unlock();
    out = std::move(copy);
    return {};
}

std::error_code PoolExpertCache::acquire_parallel(int64_t layer, int64_t expert,
                                                    uint64_t bytes,
                                                    const ExpertReader& reader,
                                                    PoolLease& out) {
    if (pool_ == nullptr || !reader || layer < 0 || expert < 0 || bytes == 0)
        return std::make_error_code(std::errc::invalid_argument);
    const uint64_t page = cache_page_size();
    uint64_t reserved = 0;
    if (!detail_round_up(bytes, page, reserved) || reserved > pool_->capacity())
        return std::make_error_code(std::errc::invalid_argument);

    const uint64_t key = key_of(layer, expert);
    std::unique_lock<std::mutex> g(mu_);
    if (auto found = index_.find(key); found != index_.end() && found->second->published) {
        auto it = found->second;
        if (it->requested_bytes != bytes) return std::make_error_code(std::errc::invalid_argument);
        lru_.splice(lru_.begin(), lru_, it);
        ++hits_;
        hit_bytes_ += bytes;
        PoolLease copy = it->lease;
        g.unlock();
        out = std::move(copy);
        return {};
    }
    // Miss: allocate the destination and the index node under the lock, then read with the lock dropped.
    std::list<Entry> pending_list;
    Entry pending;
    pending.layer = layer;
    pending.expert = expert;
    pending.requested_bytes = bytes;
    try {
        pending_list.push_front(std::move(pending));
        index_[key] = pending_list.begin();   // allocated here, before any shared mutation
    } catch (const std::bad_alloc&) {
        return std::make_error_code(std::errc::not_enough_memory);
    } catch (const std::length_error&) {
        return std::make_error_code(std::errc::not_enough_memory);
    }
    const auto pending_it = pending_list.begin();
    const auto drop_index = [&] {
        const auto f = index_.find(key);
        if (f != index_.end() && f->second == pending_it) index_.erase(f);
    };
    ++misses_;
    PoolLease& candidate = pending_list.front().lease;
    std::error_code ec = pool_->pool_alloc(bytes, page, candidate);
    while (ec == std::errc::no_buffer_space) {
        auto victim = lru_.end();
        for (auto it = lru_.end(); it != lru_.begin();) {
            --it;
            if (!it->pinned || it->evictable) { victim = it; break; }   // evictable pins are victims too
        }
        if (victim == lru_.end()) break;
        evicted_bytes_ += victim->lease.size();
        index_.erase(key_of(victim->layer, victim->expert));
        lru_.erase(victim);
        ++evictions_;
        ec = pool_->pool_alloc(bytes, page, candidate);
    }
    if (ec) { drop_index(); return ec; }

    uint8_t* dest = static_cast<uint8_t*>(pending_list.begin()->lease.data());
    g.unlock();
    std::error_code read_ec{};
    try {
        read_ec = reader(layer, expert, dest, bytes);
    } catch (const std::bad_alloc&) {
        read_ec = std::make_error_code(std::errc::not_enough_memory);
    } catch (const std::length_error&) {
        read_ec = std::make_error_code(std::errc::not_enough_memory);
    } catch (...) {
        read_ec = std::make_error_code(std::errc::io_error);
    }
    g.lock();
    if (read_ec) {
        pending_list.begin()->lease = PoolLease{};
        drop_index();
        return read_ec;
    }
    miss_bytes_ += bytes;
    lru_.splice(lru_.begin(), pending_list, pending_it);
    lru_.begin()->published = true;
    // Another thread may have published this key while we were reading: answer that entry and drop the
    // duplicate buffer (the read is wasted, which a racing pair can always cost, and no error).
    if (const auto f = index_.find(key); f != index_.end() && f->second != pending_it && f->second->published) {
        lru_.begin()->lease = PoolLease{};
        lru_.erase(lru_.begin());
        auto it = f->second;
        lru_.splice(lru_.begin(), lru_, it);
        PoolLease copy = it->lease;
        g.unlock();
        out = std::move(copy);
        return {};
    }
    if (const auto f = index_.find(key); f != index_.end()) {
        f->second = lru_.begin();   // ours, or a racing unpublished node: point at the published entry
    } else {
        try {
            index_[key] = lru_.begin();
        } catch (const std::bad_alloc&) {
            lru_.begin()->lease = PoolLease{};
            lru_.erase(lru_.begin());
            return std::make_error_code(std::errc::not_enough_memory);
        } catch (const std::length_error&) {
            lru_.begin()->lease = PoolLease{};
            lru_.erase(lru_.begin());
            return std::make_error_code(std::errc::not_enough_memory);
        }
    }
    PoolLease copy = lru_.begin()->lease;
    g.unlock();
    out = std::move(copy);
    return {};
}

// Round-up helper mirroring detail::round_up (not exposed in the header).
bool detail_round_up(uint64_t v, uint64_t align, uint64_t& out) {
    if (align == 0 || (align & (align - 1)) != 0) return false;
    if (v > UINT64_MAX - (align - 1)) return false;
    out = (v + align - 1) & ~(align - 1);
    return true;
}

#if defined(STRATA_RAM_POOL_TEST)
void cache_set_pre_emplace_fault(void (*hook)()) {
    g_pre_emplace_fault = hook;
}
#endif

void PoolExpertCache::release(int64_t layer, int64_t expert) noexcept {
    std::lock_guard<std::mutex> g(mu_);
    if (auto found = index_.find(key_of(layer, expert)); found != index_.end()) {
        auto it = found->second;
        it->lease = PoolLease{};  // drop cache ref only
        lru_.erase(it);
        index_.erase(found);
    }
}

void PoolExpertCache::clear() noexcept {
    std::lock_guard<std::mutex> g(mu_);
    while (!lru_.empty()) {
        lru_.begin()->lease = PoolLease{};  // drop cache ref only
        lru_.erase(lru_.begin());
    }
    index_.clear();
}

PoolExpertCache::Stats PoolExpertCache::stats() const noexcept {
    std::lock_guard<std::mutex> g(mu_);
    Stats s;
    s.entries = static_cast<uint64_t>(lru_.size());
    uint64_t bytes = 0, pinned = 0;
    for (const auto& e : lru_) {
        bytes += e.lease.size();
        if (e.pinned) pinned += e.lease.size();
    }
    s.cached_bytes = bytes;
    s.pinned_bytes = pinned;
    s.hits = hits_;
    s.misses = misses_;
    s.evictions = evictions_;
    s.hit_bytes = hit_bytes_;
    s.miss_bytes = miss_bytes_;
    s.evicted_bytes = evicted_bytes_;
    return s;
}

}  // namespace strata::core
