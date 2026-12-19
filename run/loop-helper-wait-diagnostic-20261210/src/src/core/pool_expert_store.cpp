// src/core/pool_expert_store.cpp - dynamic-layout-backed primary expert store.
//
// Consumes the actual ExpertLayout, snapshots per-layer offset+byte geometry
// out of pool, serves (layer, expert) payloads from experts.bin via
// PoolExpertCache + BoundedDirectReader, all payload+scratch out of ONE Pool.

#include "strata/core/pool_expert_store.hpp"

#include "strata/core/ptr_guard.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <system_error>
#include <utility>

namespace strata::core {

namespace {

using std::errc;

// Upper bound on the read scratch, in pool bytes.  The pack on this box has
// ~1.95-2.71 MB blobs, so one blob plus its alignment slack fits well inside
// this; the cap only stops a pathological pack from reserving unbounded RAM.
constexpr uint64_t kScratchCapBytes = 8ull << 20;

// Scratch needed so that ONE pread delivers a whole blob even when the blob
// starts mid-page: the window must cover up to (alignment - 1) bytes before
// the blob plus the blob itself.  round_up(blob + alignment, alignment) is that
// (and equals blob + one page for the page-multiple pack here).  Clamped to
// [alignment, kScratchCapBytes]; a cap-sized window still reads many fewer
// times than one page per call.
uint64_t scratch_bytes_for(uint64_t max_blob, uint64_t alignment) noexcept {
    if (alignment == 0) return 0;
    uint64_t cap = (kScratchCapBytes / alignment) * alignment;
    if (cap < alignment) cap = alignment;
    if (max_blob > cap - alignment) return cap;   // one read would exceed the cap
    const uint64_t sum = max_blob + alignment;
    uint64_t want = ((sum + alignment - 1) / alignment) * alignment;
    if (want > cap || want < sum) want = cap;     // cap, or rounding overflow
    return want < alignment ? alignment : want;
}

// The reader clamps its window to ssize_t; mirror that for the reported number.
uint64_t io_window_for(uint64_t scratch_bytes, uint64_t alignment) noexcept {
    if (alignment == 0) return 0;
    const uint64_t max_io =
        static_cast<uint64_t>(std::numeric_limits<ssize_t>::max()) / alignment * alignment;
    return std::min(scratch_bytes, max_io);
}

// Checked multiply: *out = a * b, false on overflow.
bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0 || b == 0) { out = 0; return true; }
    if (a > UINT64_MAX / b) return false;
    out = a * b;
    return true;
}

// Checked add: *out = a + b, false on overflow.
bool checked_add(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > UINT64_MAX - b) return false;
    out = a + b;
    return true;
}

}  // namespace

// ---- lifecycle -------------------------------------------------------------

PoolExpertStore::~PoolExpertStore() {
    close();
}

std::error_code PoolExpertStore::open(const char* experts_bin,
                                      const strata::kernels::cpu::ExpertLayout& layout) noexcept {
    if (experts_bin == nullptr)
        return std::make_error_code(errc::invalid_argument);

    // The whole open (preparation + commit) is serialized against acquire()/
    // close(): the commit mutates reader_/scratch_/layers_, which a concurrent
    // acquire() reads under the same mutex.
    std::lock_guard<std::mutex> lk(mu_);

    // ---- transactional preparation: nothing mutates shared state yet ----
    strata::platform::BoundedDirectReader new_reader;
    std::error_code ec = new_reader.open(experts_bin);
    if (ec) return ec;  // old reader + cache preserved

    const uint64_t file_size = new_reader.size();
    if (file_size == 0)
        return std::make_error_code(errc::invalid_argument);

    Prepared prep;
    ec = prepare_geometry(layout, file_size, prep);
    if (ec) return ec;

    // ---- admit same-pool scratch sized for a WHOLE blob ----
    // One 4 KiB window per pread cost ~488 synchronous reads for a 1.95 MiB
    // expert (measured 9-29 ms/blob on this box, 68-212 MB/s).  Size the scratch
    // so a whole blob (plus its alignment slack) lands in one read: the largest
    // per-expert blob over the layers actually present, clamped to the cap.
    // The reader keeps every strict check (alignment, disjoint spans, overflow)
    // and still coalesces to cap-sized windows when a blob exceeds the cap.
    uint64_t max_blob = 0;
    for (const LayerGeom& g : prep.layers) max_blob = std::max(max_blob, g.bytes);
    const uint64_t align = new_reader.alignment();
    prep.scratch_bytes = scratch_bytes_for(max_blob, align);
    if (prep.scratch_bytes == 0) return std::make_error_code(errc::invalid_argument);
    // May transiently need the scratch on top of the cache; never evicts entries.
    PoolLease scratch;
    ec = pool_->pool_alloc(prep.scratch_bytes, align, scratch);
    if (ec) return ec;

    // STRATA_POOL_READ_WINDOW (default 1 = today): the number of miss reads that may be in flight.  With
    // 1 every read shares `scratch` and the store mutex (queue depth 1).  With N each miss takes its own
    // buffer from this ring (same pool, same size) and reads outside the mutex.  Allocated here, before
    // the commit below, so a refusal leaves the old store untouched.
    int64_t read_window = 1;
    {
        const char* rw = std::getenv("STRATA_POOL_READ_WINDOW");
        if (rw != nullptr && rw[0] != '\0') read_window = std::clamp<int64_t>(std::atoll(rw), 1, 32);
    }
    std::vector<PoolLease> ring;
    if (read_window > 1) {
        ring.reserve((size_t) read_window);
        for (int64_t i = 0; i < read_window; ++i) {
            PoolLease s;
            ec = pool_->pool_alloc(prep.scratch_bytes, align, s);
            if (ec) return ec;
            ring.push_back(std::move(s));
        }
    }

    // ---- commit: clear old cache, then swap/move prepared state (no alloc) ----
    cache_.clear();
    pinned_.clear();
    scratch_ring_ = std::move(ring);
    ring_free_.assign(scratch_ring_.size(), 1);
    read_window_ = scratch_ring_.empty() ? 1 : (int64_t) scratch_ring_.size();
    reader_ = std::move(new_reader);
    scratch_ = std::move(scratch);
    layers_ = std::move(prep.layers);
    n_layers_ = prep.n_layers;
    n_expert_ = prep.n_expert;
    total_ = prep.total;
    blob_max_ = max_blob;
    io_window_ = io_window_for(prep.scratch_bytes, align);
    open_ = true;
    // Publish the pool's host range to the opt-in pointer guard (default OFF,
    // inert when unset).  Reuses the Pool's own base/capacity.
    {
        const void* pool_base = nullptr;
        uint64_t pool_bytes = 0;
        if (host_range(&pool_base, &pool_bytes)) ptr_guard_set_pool_range(pool_base, pool_bytes);
    }
    return {};
}

std::error_code PoolExpertStore::prepare_geometry(const strata::kernels::cpu::ExpertLayout& layout,
                                                  uint64_t file_size,
                                                  Prepared& prepared) const noexcept {
    using std::errc;

    // ---- validate dimensions ----
    if (layout.n_layers <= 0 || layout.n_expert <= 0)
        return std::make_error_code(errc::invalid_argument);
    const int64_t n_layers = layout.n_layers;
    const int64_t n_expert = layout.n_expert;

    // native vectors must cover every layer.
    if (layout.native) {
        if ((int64_t)layout.offset.size() < n_layers ||
            (int64_t)layout.bytes.size() < n_layers)
            return std::make_error_code(errc::invalid_argument);
    }

    prepared.layers.clear();
    prepared.layers.reserve((size_t)n_layers);

    uint64_t prev_end = 0;
    bool first = true;

    for (int64_t l = 0; l < n_layers; ++l) {
        // per-expert bytes: native exact, canonical constant.
        uint64_t bytes = 0;
        if (layout.native) {
            bytes = layout.bytes[(size_t)l];
        } else {
            bytes = (uint64_t)strata::kernels::cpu::BLOB;  // canonical: one blob size for every layer
        }
        if (bytes == 0) return std::make_error_code(errc::invalid_argument);

        // layer start offset: native exact, canonical derived with checked math.
        uint64_t offset = 0;
        if (layout.native) {
            offset = layout.offset[(size_t)l];
        } else {
            uint64_t per_layer = 0;
            if (!checked_mul((uint64_t)n_expert, (uint64_t)strata::kernels::cpu::BLOB, per_layer))
                return std::make_error_code(errc::result_out_of_range);
            if (!checked_mul((uint64_t)l, per_layer, offset))
                return std::make_error_code(errc::result_out_of_range);
        }

        // extent: offset + n_expert * bytes, checked.
        uint64_t layer_bytes = 0;
        if (!checked_mul((uint64_t)n_expert, bytes, layer_bytes))
            return std::make_error_code(errc::result_out_of_range);
        uint64_t end = 0;
        if (!checked_add(offset, layer_bytes, end))
            return std::make_error_code(errc::result_out_of_range);

        // ordered non-overlapping layer ranges (gaps allowed), within total.
        if (!first && offset < prev_end) return std::make_error_code(errc::invalid_argument);  // overlap
        prev_end = end;
        first = false;

        LayerGeom g;
        g.layer = l;
        g.offset = offset;
        g.bytes = bytes;
        prepared.layers.push_back(std::move(g));
    }

    // total extent must equal layout.total and the file size.
    if (prev_end > layout.total) return std::make_error_code(errc::invalid_argument);
    // The file either holds exactly the layout's expert bytes, or those bytes plus the ONE spare blob the engine's own
    // STRATA_ARENA_MMAP writer appends (expert_file_bytes_ok, expert_layout.hpp) - the pack on this box is that form:
    // 48 layers x 512 blobs = 50292326400 B of data, then one 2662400 B max blob of padding.  Both sizes are the same
    // expert geometry (the offsets and blob sizes above are unchanged); any other size is still refused.
    if (!strata::kernels::cpu::expert_file_bytes_ok(layout, file_size))
        return std::make_error_code(errc::invalid_argument);

    prepared.n_layers = n_layers;
    prepared.n_expert = n_expert;
    prepared.total = layout.total;
    prepared.scratch_bytes = 0;
    return {};
}

// ---- acquire ---------------------------------------------------------------

std::error_code PoolExpertStore::acquire(int64_t layer, int64_t expert,
                                         PoolLease& out) noexcept {
    return acquire_impl(layer, expert, out, false);
}

std::error_code PoolExpertStore::acquire_pinned(int64_t layer, int64_t expert,
                                                PoolLease& out, bool evictable) noexcept {
    return acquire_impl(layer, expert, out, true, evictable);
}

std::error_code PoolExpertStore::preload(const int32_t* layers, const int32_t* experts, size_t n,
                                         uint64_t max_bytes, bool evictable_pins,
                                         PreloadStats& out) noexcept {
    out = PreloadStats{};
    if (n == 0) return {};
    if (layers == nullptr || experts == nullptr) return std::make_error_code(errc::invalid_argument);
    if (!valid()) return std::make_error_code(errc::not_connected);
    for (size_t i = 0; i < n; ++i) {
        const int64_t l = layers[i];
        const uint64_t blob = blob_bytes(l);
        if (blob == 0) { ++out.skipped; continue; }
        if (max_bytes != 0 && out.pinned_bytes + blob > max_bytes) { ++out.skipped; break; }
        PoolLease lease;
        const std::error_code ec = acquire_impl(l, experts[i], lease, true, evictable_pins);
        if (ec == std::errc::no_buffer_space) { ++out.refused; break; }
        if (ec || !lease.valid()) { ++out.skipped; continue; }
        out.pinned_bytes += lease.size();
        if (!evictable_pins) pinned_.push_back(std::move(lease));   // hard pin only: the cache lease is the
                                                                   // evictable pin's one reference
        ++out.pinned;
    }
    return {};
}

PoolExpertStore::ReadBuf PoolExpertStore::take_read_buf() noexcept {
    ReadBuf rb;
    if (read_window_ <= 1 || scratch_ring_.empty()) {   // the serialized path: the one shared scratch
        rb.data = static_cast<uint8_t*>(scratch_.data());
        rb.bytes = (size_t) scratch_.size();
        rb.slot = -1;
        return rb;
    }
    std::unique_lock<std::mutex> lk(ring_mu_);
    for (;;) {
        for (size_t i = 0; i < ring_free_.size(); ++i) {
            if (ring_free_[i]) {
                ring_free_[i] = 0;
                rb.data = static_cast<uint8_t*>(scratch_ring_[i].data());
                rb.bytes = (size_t) scratch_ring_[i].size();
                rb.slot = (int) i;
                return rb;
            }
        }
        ring_cv_.wait(lk);   // all N buffers are reading: wait for one to land
    }
}

void PoolExpertStore::give_read_buf(ReadBuf rb) noexcept {
    if (rb.slot < 0) return;   // the shared scratch belongs to the serialized path; nothing to give back
    {
        std::lock_guard<std::mutex> lk(ring_mu_);
        ring_free_[(size_t) rb.slot] = 1;
    }
    ring_cv_.notify_one();
}

std::error_code PoolExpertStore::acquire_impl(int64_t layer, int64_t expert,
                                              PoolLease& out, bool pin, bool evictable) noexcept {
    uint64_t src_off = 0, bytes = 0;
    // ONE lock scope.  The default path keeps it for the whole acquire, exactly as before, so the read and
    // the scratch it uses stay atomic against close()/open(); only the opt-in parallel path drops it, and
    // that path takes its own buffer per read (reader_ is an fd that only close() mutates, and close() does
    // not run while a request is in flight).
    std::unique_lock<std::mutex> lk(mu_);
    if (!open_) return std::make_error_code(errc::not_connected);
    if (layer < 0 || layer >= n_layers_) return std::make_error_code(errc::invalid_argument);
    if (expert < 0 || expert >= n_expert_) return std::make_error_code(errc::invalid_argument);
    {
        const LayerGeom& g = layers_[(size_t)layer];
        bytes = g.bytes;
        uint64_t expert_off = 0;
        if (!checked_mul((uint64_t)expert, bytes, expert_off))
            return std::make_error_code(errc::result_out_of_range);
        if (!checked_add(g.offset, expert_off, src_off))
            return std::make_error_code(errc::result_out_of_range);
    }
    const bool parallel = read_window_ > 1 && !pin;   // the fill stays on the serialized path (boot, one thread)
    if (parallel) lk.unlock();

    if (parallel) {
        // The miss's read runs outside both the store's and the cache's mutex, with its own pool scratch,
        // so N misses overlap instead of queueing at depth 1.  reader_ (an fd) is immutable until close(),
        // which cannot run while a request is in flight.
        auto reader = [this, src_off, bytes](int64_t, int64_t, uint8_t* dst, uint64_t n) -> std::error_code {
            if (n != bytes) return std::make_error_code(errc::invalid_argument);
            const ReadBuf rb = take_read_buf();
            const std::error_code ec = reader_.read_exact(src_off, bytes, dst, rb.data, rb.bytes);
            give_read_buf(rb);
            return ec;
        };
        const std::error_code ec = cache_.acquire_parallel(layer, expert, bytes, reader, out);
        if (!ec && out.valid()) ptr_guard_check_dedup(out.data(), "pool_store:acquire", layer, expert);
        return ec;
    }

    // (lk is still held here: the default path is the pre-existing one, one lock, read included)
    auto reader = [this, src_off, bytes](int64_t, int64_t, uint8_t* dst, uint64_t n) -> std::error_code {
        if (n != bytes) return std::make_error_code(errc::invalid_argument);
        return reader_.read_exact(src_off, bytes, dst,
                                  static_cast<uint8_t*>(scratch_.data()),
                                  scratch_.size());
    };
    const std::error_code ec = pin ? cache_.acquire_pinned(layer, expert, bytes, reader, out, evictable)
                                   : cache_.acquire(layer, expert, bytes, reader, out);
    if (!ec && out.valid()) {
        // Ptr guard: the lease is a host pointer.  High-frequency expected seam:
        // dedup by (where, offset), so a repeated acquire of the same blob costs
        // one hash lookup and no output.  Inert when the guard is off.
        ptr_guard_check_dedup(out.data(), "pool_store:acquire", layer, expert);
    }
    return ec;
}

// ---- host range ------------------------------------------------------------

bool PoolExpertStore::host_range(const void** base, uint64_t* bytes) const noexcept {
    if (base != nullptr) *base = nullptr;
    if (bytes != nullptr) *bytes = 0;
    if (pool_ == nullptr) return false;
    void* b = pool_->base();
    const uint64_t n = pool_->capacity();
    if (b == nullptr || n == 0) return false;
    if (base != nullptr) *base = b;
    if (bytes != nullptr) *bytes = n;
    return true;
}

// ---- stats -----------------------------------------------------------------

PoolExpertStore::Stats PoolExpertStore::stats() const noexcept {
    Stats s;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (pool_ != nullptr) s.pool_capacity_bytes = pool_->capacity();
        s.scratch_bytes = scratch_bytes();
        s.usable_bytes = (s.pool_capacity_bytes > s.scratch_bytes)
                             ? s.pool_capacity_bytes - s.scratch_bytes : 0;
        s.blob_bytes_max = blob_max_;
        s.io_window_bytes = io_window_;
        s.pinned_bytes = cache_.stats().pinned_bytes;
        for (const auto& r : scratch_ring_) s.ring_bytes += r.size();
        if (pool_ != nullptr) {
            const strata::core::PoolStats ps = pool_->stats();
            s.free_bytes = ps.free_bytes;
            s.largest_free_range = pool_->largest_free_bytes();
        }
        s.read_window = (uint64_t) read_window_;
        if (io_window_ > 0) {
            // Worst case per window: the blob may start one byte before the end
            // of the alignment unit, so a window delivers io_window - align + 1
            // useful bytes; 1 when a whole blob (plus slack) fits.
            const uint64_t align = reader_.alignment();
            const uint64_t useful = (align > 0 && io_window_ + 1 > align) ? io_window_ - align + 1 : 0;
            s.preads_per_blob = useful ? (blob_max_ + useful - 1) / useful : 0;
        }
    }
    const PoolExpertCache::Stats c = cache_.stats();
    s.resident_pairs = c.entries;
    s.resident_bytes = c.cached_bytes;
    s.hits = c.hits;
    s.misses = c.misses;
    s.evictions = c.evictions;
    s.hit_bytes = c.hit_bytes;
    s.miss_bytes = c.miss_bytes;
    s.evicted_bytes = c.evicted_bytes;
    return s;
}

// ---- release / clear / close ----------------------------------------------

void PoolExpertStore::release(int64_t layer, int64_t expert) noexcept {
    cache_.release(layer, expert);
}

void PoolExpertStore::clear() noexcept {
    cache_.clear();
    pinned_.clear();   // the fill's leases: their ranges go back to the pool
}

void PoolExpertStore::close() noexcept {
    // Serialized against acquire()/open(): acquire() reads reader_/scratch_
    // under this mutex, so the state teardown must hold it too.
    std::lock_guard<std::mutex> lk(mu_);
    open_ = false;
    cache_.clear();
    pinned_.clear();   // the fill's leases: their ranges go back to the pool
    reader_.close();
    scratch_ = PoolLease{};  // release scratch; borrowers keep their leases
    scratch_ring_.clear();   // the read window's buffers are pool ranges too
    ring_free_.clear();
    read_window_ = 1;
    n_layers_ = 0;
    n_expert_ = 0;
    total_ = 0;
    blob_max_ = 0;
    io_window_ = 0;
    layers_.clear();
}

}  // namespace strata::core
