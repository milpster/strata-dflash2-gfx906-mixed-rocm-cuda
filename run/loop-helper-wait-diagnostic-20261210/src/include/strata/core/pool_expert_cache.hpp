// include/strata/core/pool_expert_cache.hpp - CPU expert-cache foundation.
//
// A thin LRU cache over the managed pre-locked RAM pool
// (include/strata/core/ram_pool.hpp).  It holds a non-owning Pool&; the Pool
// must outlive the cache.  Cache operations and the payload read are serialized
// under one mutex; the Reader callback is invoked while the lock is held and is
// documented non-reentrant (it must not call back into the cache).
//
// Default path untouched: not wired into the engine yet.  No GPU headers, no
// HIP/CUDA registration, no env knob read here.

#pragma once

#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <system_error>
#include <unordered_map>

#include "strata/core/ram_pool.hpp"

namespace strata::core {

/// Synchronous payload reader.  Given a (layer, expert) key, fills `dest` with
/// exactly `bytes` bytes starting at that expert's source offset; returns an
/// error_code on failure (short read, bad key, IO error).  Invoked under the
/// cache mutex and must not re-enter the cache.
/// One cache represents one immutable source; callers treat leased payloads as
/// read-only and the reader must not retain its destination past the callback.
using ExpertReader =
    std::function<std::error_code(int64_t layer, int64_t expert,
                                  uint8_t* dest, uint64_t bytes)>;

class PoolExpertCache {
public:
    PoolExpertCache() = delete;
    explicit PoolExpertCache(Pool& pool) noexcept : pool_(&pool) {}
    PoolExpertCache(const PoolExpertCache&) = delete;
    PoolExpertCache& operator=(const PoolExpertCache&) = delete;
    PoolExpertCache(PoolExpertCache&&) = delete;
    PoolExpertCache& operator=(PoolExpertCache&&) = delete;
    ~PoolExpertCache();

    /// Acquire the cached payload for (layer, expert) into `out`.
    ///   Hit: validates requested `bytes` match the cached entry, promotes the
    ///     entry to front (no read), returns a lease copy.  No read/copy/alloc
    ///     on hits beyond the lease copy.
    ///   Miss: prepares a pending list node BEFORE any pool allocation or
    ///     pressure eviction, then pool_alloc(bytes, page alignment, candidate).
    ///     Retry/eviction happens ONLY on std::errc::no_buffer_space: cold cache
    ///     refs are dropped one at a time and the alloc retried; live borrowers
    ///     keep allocations so the pool may still refuse. Invalid requests and
    ///     pending-node failure do not evict. A pool metadata error does not
    ///     trigger eviction; prior capacity-driven evictions are not rolled back.
    ///   Reader is invoked under the lock; on failure nothing is published,
    ///     populated `out` is preserved, and the candidate is released (no throw).
    ///     Pressure/read failure may have dropped old cache references.
    ///   On commit the pending node is spliced into the LRU front, the mutex is
    ///     unlocked, then `out` is replaced.
    std::error_code acquire(int64_t layer, int64_t expert, uint64_t bytes,
                            const ExpertReader& reader, PoolLease& out);

    /// The same acquire, and the entry is marked PINNED: the boot fill (PoolExpertStore::preload) is the
    /// only caller.  Two pin strengths, because the pool is shared with the prompt's loans and the decode:
    ///
    ///   evictable (default, STRATA_COLD_FILL=2): the entry answers hits and is kept by LRU like any other
    ///     resident, and pressure eviction MAY drop it; its range is then free and the pair is simply
    ///     re-read on its next use.  The fill spent its pool bytes on the streamed set and the request path
    ///     can always reclaim them, so a full pool cannot refuse a decode.
    ///
    ///   hard (STRATA_COLD_FILL=3): pressure eviction skips the entry.  Evicting a hard pin frees nothing
    ///     anyway when the fill also holds the lease (PoolExpertStore::pinned_), which is why the hard arm
    ///     fills nothing that a full pool can take back: a pool with every entry hard-pinned refuses.
    std::error_code acquire_pinned(int64_t layer, int64_t expert, uint64_t bytes,
                                   const ExpertReader& reader, PoolLease& out,
                                   bool evictable = true);

    /// The same acquire for a caller that gives each miss its OWN read buffer: allocation, eviction
    /// and publication stay under the cache mutex, but `reader` runs OUTSIDE it, so misses from
    /// different threads overlap instead of queueing behind one global lock (gate55's per-pair cost
    /// grew 1.77 -> 4.21 ms while the bytes per chunk stayed equal - the queue depth-1 serialisation
    /// is the suspect).  The reader must be safe to call concurrently and must not re-enter the cache
    /// (the store hands each call its own pool scratch).  A miss that another thread published while
    /// this one was reading drops its duplicate buffer and answers the published entry, so a race
    /// wastes one read and never corrupts the cache.  Byte counters behave as in acquire().
    std::error_code acquire_parallel(int64_t layer, int64_t expert, uint64_t bytes,
                                     const ExpertReader& reader, PoolLease& out);

    /// Drop the cache's own reference to (layer, expert) if present.  Must not
    /// allocate.  Borrowers holding copies are unaffected.
    void release(int64_t layer, int64_t expert) noexcept;

    /// Drop every cache-owned reference.  Borrowers may outlive the cache.  Never
    /// allocates.
    void clear() noexcept;

    struct Stats {
        uint64_t entries = 0;          // cache-owned entries
        uint64_t cached_bytes = 0;     // bytes reserved by cache-owned leases
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t evictions = 0;
        // The fill's whole claim is "N % of demand bytes became a memcpy": pair counts cannot price it, and the
        // streamed-bytes counters cannot split a cache hit from a disk read (identical on c1 and c9 in gate55).
        uint64_t pinned_bytes = 0;     // resident bytes in entries the cold fill marked pinned
        uint64_t hit_bytes = 0;        // payload bytes answered from the cache (no read)
        uint64_t miss_bytes = 0;       // payload bytes read into the cache (misses whose read succeeded)
        uint64_t evicted_bytes = 0;    // cache-owned bytes dropped by pressure eviction
    };
    Stats stats() const noexcept;

private:
    struct Entry {
        int64_t layer = 0;
        int64_t expert = 0;
        uint64_t requested_bytes = 0;
        bool pinned = false;      // acquire_pinned only: filled by the cold fill, counted apart
        bool evictable = true;    // false: a hard pin - pressure eviction skips it (STRATA_COLD_FILL=3)
        bool published = false;   // false while its read is still in flight (index_ may point at it)
        PoolLease lease;
    };

    std::error_code acquire_impl(int64_t layer, int64_t expert, uint64_t bytes,
                                 const ExpertReader& reader, PoolLease& out, bool pin,
                                 bool evictable);

    Pool* pool_ = nullptr;  // non-owning; must outlive the cache
    mutable std::mutex mu_;
    std::list<Entry> lru_;  // front = most recent
    // (layer << 32) | expert -> its LRU node.  The per-acquire hit test used to be a linear scan of the
    // whole list under the store's single mutex, and the resident set reaches ~16k pairs by chunk 2:
    // that scan is the growth term a fill cannot remove, so the test is a lookup now.
    std::unordered_map<uint64_t, std::list<Entry>::iterator> index_;
    mutable uint64_t hits_ = 0;
    mutable uint64_t misses_ = 0;
    mutable uint64_t evictions_ = 0;
    mutable uint64_t hit_bytes_ = 0;
    mutable uint64_t miss_bytes_ = 0;
    mutable uint64_t evicted_bytes_ = 0;

};

#if defined(STRATA_RAM_POOL_TEST)
// Test-only seam: invoked once before the pending Entry node is emplaced.
void cache_set_pre_emplace_fault(void (*hook)());
#endif

}  // namespace strata::core
