// include/strata/core/pool_expert_store.hpp - dynamic-layout-backed primary
// expert store over the managed RAM pool.
//
// Consumes the *actual* ExpertLayout the engine uses (native per-layer or
// canonical Q2_0), snapshots only per-layer offset+byte geometry in small
// out-of-pool metadata, and serves (layer, expert) expert payloads from an
// experts.bin backing file through PoolExpertCache + BoundedDirectReader, all
// payload+scratch out of ONE Pool.  No GPU headers, no GGUF shard/role claim,
// no fixed geometry, no second arena/mmap, no payload malloc/spill.
//
// Contract highlights:
//   * open() is transactional: reader+validated snapshot+one page of same-pool
//     scratch are prepared first; the old store/cache survive on any failure.
//   * acquire() validates open/layer/expert before any cache admission or
//     eviction; exact bytes derive from the snapshot, never from the caller.
//   * release()/clear() drop only cache refs; scratch stays charged.  close()
//     clears cache, closes reader, releases scratch; existing borrowers stay
//     valid (lease state outlives the Pool wrapper).
//
// Default path untouched: not wired into the engine yet.  Opt-in test only.

#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <system_error>
#include <vector>

#include "strata/core/pool_expert_cache.hpp"
#include "strata/platform/bounded_direct_reader.hpp"

namespace strata::kernels::cpu {
struct ExpertLayout;  // forward-declared; real header included by the cpp
}

namespace strata::core {

/// Per-layer snapshot geometry: where the layer's experts start in the file,
/// and each expert's byte size.  Outside pool metadata only; never part of
/// Pool stats.
struct LayerGeom {
    int64_t layer = 0;
    uint64_t offset = 0;   // layer start offset in experts.bin (checked)
    uint64_t bytes = 0;    // per-expert bytes (nonzero, checked)
};

/// Primary expert store backed by dynamic layout geometry over experts.bin.
class PoolExpertStore {
public:
    PoolExpertStore() = delete;
    explicit PoolExpertStore(Pool& pool) noexcept : pool_(&pool), cache_(pool) {}
    PoolExpertStore(const PoolExpertStore&) = delete;
    PoolExpertStore& operator=(const PoolExpertStore&) = delete;
    PoolExpertStore(PoolExpertStore&&) = delete;
    PoolExpertStore& operator=(PoolExpertStore&&) = delete;
    ~PoolExpertStore();

    /// Open `experts_bin` read-only and snapshot validated geometry from
    /// `layout`.  Transactional: a failed open leaves this store and its cache
    /// exactly as before, and `layout` may be destroyed/mutated after success.
    /// The caller keeps `experts_bin` immutable externally.
    std::error_code open(const char* experts_bin,
                         const strata::kernels::cpu::ExpertLayout& layout) noexcept;

    /// Acquire the cached payload for (layer, expert) into `out`.  Exact bytes
    /// derive from the snapshot.  Validates open/layer/expert before any cache
    /// admission or eviction; preserves populated `out` on every failure.
    std::error_code acquire(int64_t layer, int64_t expert, PoolLease& out) noexcept;

    /// The same acquire with the entry marked pinned (see PoolExpertCache::acquire_pinned).  `evictable`
    /// false makes it a HARD pin (eviction skips it, and the lease is kept in pinned_ so eviction could not
    /// free it anyway); the cold fill is the only caller.
    std::error_code acquire_pinned(int64_t layer, int64_t expert, PoolLease& out,
                                   bool evictable = true) noexcept;

    /// Boot-time cold fill (STRATA_COLD_FILL): acquire each of `n` (layer, expert) pairs in the order
    /// given and mark the entry pinned, so the pool serves the streamed set for the whole run instead of
    /// being swept by the chunk that follows.  Two strengths, and the difference is who can take the bytes
    /// back when the pool runs short:
    ///
    ///   evictable_pins = true  (STRATA_COLD_FILL=2, the fix): the lease stays with the cache entry only,
    ///       the entry is a normal LRU resident, and pressure eviction drops it for real - the pair is
    ///       re-read on its next use.  A full pool can therefore never refuse a decode.
    ///   evictable_pins = false (STRATA_COLD_FILL=3, the old F2 arm): every lease is ALSO kept here in
    ///       pinned_, so the fill's bytes stay allocated for the whole run and eviction cannot free them.
    ///       A pool filled to capacity this way refuses - this arm exists to measure that cost.
    ///
    /// Stops (gracefully) at the first refusal or when adding the next blob would pass `max_bytes`
    /// (0: capacity only); a pair that fails for any other reason is skipped and counted, never fatal -
    /// the request path is untouched.  Boot only, single-threaded by contract (no request in flight).
    struct PreloadStats {
        size_t pinned = 0;             // pairs filled (and held when the pins are hard)
        uint64_t pinned_bytes = 0;     // their pool bytes (lease size, page-rounded)
        size_t refused = 0;            // the pool said no room: the fill's honest end
        size_t skipped = 0;            // per-pair failure (bad key, read error) or the max_bytes cap
    };
    std::error_code preload(const int32_t* layers, const int32_t* experts, size_t n,
                            uint64_t max_bytes, bool evictable_pins, PreloadStats& out) noexcept;

    /// Drop this store's cache reference to (layer, expert) if present. Never
    /// allocates.  Borrowers holding copies are unaffected.
    void release(int64_t layer, int64_t expert) noexcept;

    /// Drop every cache-owned reference.  Never allocates.  Scratch stays
    /// charged; borrowers may outlive the store.
    void clear() noexcept;

    /// Clear cache, close the reader, release scratch.  Existing borrowers
    /// remain valid (their leases keep the mapping alive).
    void close() noexcept;

    bool valid() const noexcept { return open_; }
    /// (base, size) of the pool mapping this store allocates from.  Reuses the
    /// Pool's own base()/capacity() - no duplicated mapping state - and is safe
    /// from any thread (both are immutable after Pool::create()).  False when
    /// this store has no pool.
    bool host_range(const void** base, uint64_t* bytes) const noexcept;
    int64_t n_layers() const noexcept { return n_layers_; }
    int64_t n_expert() const noexcept { return n_expert_; }
    uint64_t total() const noexcept { return total_; }
    /// Per-expert bytes for `layer` (from the snapshot); 0 when invalid.
    uint64_t blob_bytes(int64_t layer) const noexcept {
        if (layer < 0 || layer >= n_layers_) return 0;
        return layers_[(size_t)layer].bytes;
    }
    /// Bytes reserved for scratch (page-aligned, same pool).  Zero until open.
    /// Since the read-granularity fix this is a WHOLE blob plus one alignment
    /// page, not one page: one pread per expert instead of one per 4 KiB.
    uint64_t scratch_bytes() const noexcept {
        uint64_t n = scratch_.valid() ? scratch_.size() : 0;
        for (const PoolLease& s : scratch_ring_) n += s.valid() ? s.size() : 0;   // the read window is pool too
        return n;
    }

    /// Cache-only stats (metadata/payload geometry not in Pool stats).
    PoolExpertCache::Stats cache_stats() const noexcept { return cache_.stats(); }

    /// Pool bytes reserved right now: the scratch, the cache's own payloads, and every
    /// borrower's lease.  Diagnostics only (a report of what a refusal looked like), never
    /// a decision.
    uint64_t pool_reserved_live_bytes() const noexcept {
        return pool_ != nullptr ? pool_->stats().reserved_live_bytes : 0;
    }

    /// Store stats.  The scratch is REAL pool bytes, so `usable_bytes` (pool
    /// minus scratch) is the space payload may occupy: capacity assertions use
    /// it, never the whole pool.  `preads_per_blob` is the read granularity the
    /// store actually gets: 1 when a whole blob (plus its alignment slack) fits
    /// in one window.
    struct Stats {
        uint64_t pool_capacity_bytes = 0;  // pool bytes this store can allocate from
        uint64_t scratch_bytes = 0;        // pool bytes held by the read scratch
        uint64_t usable_bytes = 0;         // pool_capacity_bytes - scratch_bytes
        uint64_t blob_bytes_max = 0;       // largest per-expert blob in the file
        uint64_t io_window_bytes = 0;      // bytes per pread window (clamped scratch)
        uint64_t preads_per_blob = 0;      // read calls a max-size blob costs
        uint64_t resident_pairs = 0;       // cache-owned (layer, expert) payloads
        uint64_t resident_bytes = 0;       // pool bytes those payloads reserve
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t evictions = 0;
        uint64_t hit_bytes = 0;        // payload bytes answered from the cache (no read)
        uint64_t miss_bytes = 0;       // payload bytes read from disk into the cache
        uint64_t evicted_bytes = 0;    // cache-owned bytes dropped by pressure eviction
        uint64_t pinned_bytes = 0;     // resident bytes in entries the cold fill marked pinned
        uint64_t ring_bytes = 0;       // pool bytes in the read window's ring buffers (part of scratch_bytes)
        uint64_t free_bytes = 0;       // pool capacity - reserved live bytes (what a new allocation could see)
        uint64_t largest_free_range = 0;  // the biggest single free range (fragmentation: free_bytes may exceed it)
        uint64_t read_window = 0;      // miss reads that can be in flight (STRATA_POOL_READ_WINDOW)
    };
    Stats stats() const noexcept;

private:
    struct Prepared {
        std::vector<LayerGeom> layers;
        int64_t n_layers = 0;
        int64_t n_expert = 0;
        uint64_t total = 0;
        uint64_t scratch_bytes = 0;
    };

    /// Validate layout + file size, fill `prepared`.  Does not touch the pool.
    std::error_code prepare_geometry(const strata::kernels::cpu::ExpertLayout& layout,
                                     uint64_t file_size,
                                     Prepared& prepared) const noexcept;

    Pool* pool_ = nullptr;            // non-owning; must outlive the store
    mutable std::mutex mu_;
    bool open_ = false;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    uint64_t total_ = 0;
    uint64_t blob_max_ = 0;   // largest per-expert blob in the snapshot
    uint64_t io_window_ = 0;  // bytes per pread window (scratch clamped to ssize_t)
    std::error_code acquire_impl(int64_t layer, int64_t expert, PoolLease& out, bool pin,
                                 bool evictable = true) noexcept;
    /// One miss's read buffer: scratch_ when the window is 1 (the serialized path), else a ring buffer
    /// taken for the duration of one read (waiting only when all N are busy, i.e. N reads in flight).
    struct ReadBuf {
        uint8_t* data = nullptr;
        size_t bytes = 0;
        int slot = -1;   // ring index, -1 for scratch_
    };
    ReadBuf take_read_buf() noexcept;
    void give_read_buf(ReadBuf rb) noexcept;
    std::vector<LayerGeom> layers_;   // out-of-pool metadata snapshot
    strata::platform::BoundedDirectReader reader_;      // readonly fd over experts.bin
    PoolExpertCache cache_;           // payload cache over the same pool
    PoolLease scratch_;               // one whole blob + alignment, same pool
    std::vector<PoolLease> pinned_;   // HARD pins only (preload with evictable_pins=false): dropped only at clear()/close()
    // STRATA_POOL_READ_WINDOW (opt-in, default 1 = today): the reads a miss may have in flight.  With 1
    // every read shares scratch_ under the store mutex (queue depth 1, the gate55 path bit for bit); with
    // N the store keeps N scratch buffers from the same pool and a miss reads into its own, outside the
    // mutex (acquire_parallel).  Sized at open(), from the same pool, capped by STRATA_POOL_READ_WINDOW_MAX.
    int64_t read_window_ = 1;
    std::vector<PoolLease> scratch_ring_;
    // A miss taking a ring buffer must not block on another miss using it: that would be the same queue.
    mutable std::mutex ring_mu_;
    mutable std::condition_variable ring_cv_;
    std::vector<char> ring_free_;
};

}  // namespace strata::core
