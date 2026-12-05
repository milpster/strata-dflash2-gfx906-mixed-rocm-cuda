// include/strata/core/expert_cache.hpp - R4: the VRAM-resident expert tier.
//
// **WHY THIS EXISTS, IN ONE PARAGRAPH.** The CPU expert pool is the engine's largest single cost: measured,
// **663.6 MB of expert bytes per token at ~40 GB/s = 16.2 ms**, on a token of ~53 ms, and `test_expert_pool`
// says the pipeline hides **1.055 ms of 19.035** - the CPU work is 96% exposed because the residual chain is
// strictly serial. The only way past it is to stop reading those bytes: put some of the 48 x 512 experts in
// VRAM and let the GPU compute them, so the CPU reads only the misses.
//
// **THE DESIGN IS SIZED AGAINST MEASUREMENTS, NOT AGAINST THE PLAN'S ASSUMPTIONS.**
//
//   * `h_expert` at 4,105 slots, **ten-fold leave-one-out: 0.6447 [0.6110, 0.6750]** (`tools/routing_kfold.py`).
//     The 0.6573 the README published is in-sample and 0.4720 measured a single-prompt CORPUS, not the metric.
//   * VRAM, measured on a live run rather than at startup: **6414 MiB free** with the engine at steady state,
//     against **5413 MiB** for 4,105 slots. It fits, with ~1 GB spare. `strata-device`'s planner agrees and says
//     FITS, but the planner runs before the dense arena exists, so the live figure is the one that counts.
//   * `h_layer` held-out is **0.0456** - only 4.6% of (layer, token) pairs have all ten experts resident - so
//     this cannot be a per-layer grouped kernel and the three-way split is not an optimisation.
//
// **WHAT THIS FILE IS.** The SLOT STORAGE and the RESIDENCY TABLE: it allocates the VRAM, fills it from the host
// arena, and answers `(layer, expert) -> slot or -1`. It computes nothing itself: the GPU computes the experts it
// holds in the verify window's grouped kernels and the prompt path (the hit/miss split), and the CPU pool the rest.
// (Written when nothing consumed the slots yet and `--expert-cache` defaulted to 0; setup's configs use `auto`.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "strata/core/vmm.hpp"

namespace strata::core {

/// Where one expert's VRAM lives, or -1.  `int32_t` and not a bool because the slot index is what the kernel
/// needs, and a table that has to be re-derived from a bitmask is a table that will be re-derived differently
/// in the two places that use it.
inline constexpr int32_t kNotResident = -1;

/// **THE STATIC RESIDENCY PLAN, READ BACK FROM THE FILE `tools/make_profile.py` WROTE.**
///
/// `profile.bin` is `STRP`, then `version, n_layers, n_expert, slots, n_ranked`, then `n_ranked` `(layer,
/// expert)` pairs ranked by descending routing frequency, then a `n_layers x n_expert` frequency table.
///
/// **WHY A PROFILE AND NOT THE COMPULSORY-MISS POLICY THIS ENGINE ALREADY HAD.**  Compulsory-miss fills with
/// the first `S` DISTINCT experts the run happens to route, which on this workload is whatever the prompt
/// touched first - it measured `h = 0.4864`.  A profile ranked by frequency over a whole trace is what the
/// plan's `0.6447` refers to, and the CPU's half of the drain is linear in `h`, so the gap is worth about
/// 4 ms of drain.  The point of reading it from a file is that a profile built on ONE prompt can be scored on
/// ANOTHER, which is the only way to know whether it transfers.
///
/// The frequency table is not returned: it is the profile's own working, and the engine measures `h` by
/// running rather than by re-deriving what the file claims.
bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err);

/// #477 (--expert-profile-save): what the adaptive tier learned, as a profile ranking EVERY (layer, expert) pair -
/// the experts resident in VRAM now first (where the swaps left the cache), then the rest; within each, by `heat`
/// (the routing the adaptive tier counted since the start, descending), then by `prior` (the profile the engine
/// started from: an expert this run never routed keeps its old place), then by index.  A start from it begins
/// where this one ended; one with more slots adds the hottest of the rest, one with fewer keeps the hottest.
/// `resident` and `heat`: n_layers x n_expert entries (`heat` may be empty: no counts, the prior decides).
std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior);

/// #477: writes `ranked` in tools/make_profile.py's format, byte for byte: `STRP`, `1, n_layers, n_expert,
/// n_ranked, n_ranked` (uint32), the pairs (uint16 layer, uint16 expert), then the n_layers x n_expert int32 table
/// of each pair's rank (-1: not ranked).  Atomically: a `<path>.tmp` beside it, renamed over `path` once complete,
/// so a reader (the next start) never sees half a file.  False with `err` when it could not be written.
bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err);

/// Free device memory for the expert cache.  On a unified memory system - one memory for the CPU and the GPU, such as
/// the DGX Spark (GB10); CUDA reports it as cudaDevAttrIntegrated - cudaMemGetInfo counts only MemFree, not the page cache - which, with the experts read from the GGUF in place, is mostly those
/// files' clean pages and gives way to a device allocation.  There the figure is MemAvailable less 6 GiB for the OS
/// and the engine's host side (STRATA_UMA_HEADROOM_GIB).  Elsewhere it is cudaMemGetInfo's.  On Windows with an NVIDIA
/// card STRATA_VRAM_FREE=device (opt-in) takes the smaller of that and NVML's figure for the whole card: under WDDM
/// cudaMemGetInfo does not count what other processes hold.  It can only make the figure smaller.
size_t device_free_bytes();

/// One piece of an expert blob that lives contiguously in a source's own memory: `n` bytes at `p`, to land `at` bytes into the blob.
struct BlobPart { const uint8_t* p; uint64_t n; uint64_t at; };

/// STRATA_REFILL_STAGE_ALL (the memory-fault fix's gate, default OFF): unset, empty, "0" and garbage leave
/// the copies outside the refill paths exactly as they were (a bare cudaMemcpyAsync from the pool); any truthy
/// integer routes them through the pinned queued staging ring.  Pure so a CPU test can walk the knob matrix.
inline bool refill_stage_all_on(const char* env) {
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
}

class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    /// Allocates `n_slots * blob_bytes` of DEVICE memory and a `n_layers * n_expert` residency table, and
    /// **CHECKS THE ALLOCATION AGAINST WHAT THE CARD ACTUALLY HAS** rather than assuming the planner was right.
    /// A cache that silently allocates less than it was asked for would report a hit rate for slots it does
    /// not have, which is the shape of error this project keeps paying for.
    bool open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err);
    /// Plan v0.3 P6: slots of the given sizes, back to back (a native pack's blobs differ per layer, and a
    /// profile-filled tier never moves an expert to another layer's slot, so each slot keeps its first size).
    bool open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert, std::string& err);
    /// Byte offset of each slot in the arena (null for uniform slots).
    const uint64_t* slot_offsets() const { return off_.empty() ? nullptr : off_.data(); }
    void close();

    bool valid() const { return base_ != nullptr; }
    /// The slots usable now: all of them, unless `shrink` gave the tail's VRAM back (#533) - then the ones wholly
    /// inside the VRAM still backed, always a prefix.  The prompt path's loan (the last slots) and every report
    /// follow this; `full_slots()` is what `open` allocated.
    int64_t slots() const { return live_slots_; }
    int64_t full_slots() const { return slots_; }
    /// Slots actually claimed.  Not the same as `slots()` - the cache does not evict, so a run that routes
    /// fewer distinct experts than there are slots leaves the rest empty.
    int64_t resident() const { return per_layer_ ? admitted_ : next_free_; }
    /// The bytes of `slots()` (all of the arena unless shrunk); `full_bytes()`: of every slot.
    int64_t bytes() const { return slot_end(live_slots_); }
    int64_t full_bytes() const { return slot_end(slots_); }
    double gib() const { return (double) bytes() / 1073741824.0; }

    /// **#533: HOT VRAM RESIZE, OPT-IN (--vram-elastic).**  With a segment size set before `open`/`open_sized`, the
    /// arena is one reserved address range backed by physical segments of that size (CUDA virtual memory
    /// management) instead of one cudaMalloc, so `shrink` can give the tail's VRAM back to the driver - for another
    /// program - and `grow` can take it again, while every slot keeps its address (the captured graphs, the verify
    /// plan's pointers and the prompt path's loan all hold addresses into it).  0 (the default): one cudaMalloc, as
    /// always.  CUDA only: a HIP build refuses it at open.  The slots past `slots()` after a shrink must hold no
    /// resident expert and no loan: the CALLER evicts them first (they become CPU misses).
    void set_segment_bytes(int64_t seg_bytes) { seg_req_ = seg_bytes > 0 ? seg_bytes : 0; }
    /// STRATA_MMQ_DIRECT: `open_sized` leaves at least `g` bytes of room after each slot's blob (the prompt MMQ
    /// reads a little past a down matrix when it reads an expert in its slot).  Set before opening, like
    /// `set_segment_bytes`; `close` keeps it.  0 (the default): no guard.  The uniform `open` ignores it, and so does
    /// the SYCL engine's open_sized (its slots then have no guard, and `slot_tail` finds no room).
    void set_slot_guard(int64_t g) { guard_req_ = g > 0 ? g : 0; }
    /// The guard the open slots were laid out with: what `open_sized` applied (0 for uniform slots, when closed, and
    /// on SYCL, whose open_sized applies none).
    int64_t slot_guard() const { return guard_; }
    /// A sized slot's arena bytes: the blob plus the guard, 256-byte aligned.
    static int64_t slot_stride(int64_t blob, int64_t guard = 0) { return (blob + guard + 255) / 256 * 256; }
    bool segmented() const { return !segs_.empty(); }
    int64_t segment_bytes() const { return seg_; }
    /// Bytes of the arena backed by VRAM now (a whole number of segments; the arena when not segmented).
    int64_t mapped_bytes() const;
    /// Unmaps every segment past the first `keep_bytes` (rounded UP to a segment boundary): `slots()` becomes the
    /// slots wholly inside what stays.  Waits for the device first.  False with `err` when not segmented or a driver
    /// call failed.
    bool shrink(int64_t keep_bytes, std::string& err);
    /// Maps segments again up to `want_bytes` (rounded DOWN to a segment, at most the arena; the last, shorter
    /// segment only when `want_bytes` covers the arena).  Stops at the first segment the driver cannot back (false,
    /// `err`: what was mapped by then stays).  The new slots are empty until the caller fills them.
    bool grow(int64_t want_bytes, std::string& err);
    /// The number of leading slots that fit wholly inside the first `bytes` bytes.
    int64_t slots_within(int64_t bytes) const;
    /// The bytes the first `n` slots span.
    int64_t bytes_of(int64_t n) const { return slot_end(n < 0 ? 0 : n > slots_ ? slots_ : n); }

    /// `(layer, expert)` -> slot index, or `kNotResident`.  Bounds-checked: a bad layer or expert returns
    /// `kNotResident` rather than reading whatever is adjacent in the table.
    int32_t slot_of(int64_t layer, int64_t expert) const;
    /// Claims the next free slot for `(layer, expert)`.  Returns the slot, or `kNotResident` when the cache is
    /// full - **it never evicts**, because eviction policy is a measured question (`R4.1`'s LFU-decay vs LRU
    /// sweep) and a placeholder policy would set the hit rate that everything downstream is then sized against.
    int32_t admit(int64_t layer, int64_t expert);

    /// Publish a same-layer replacement after its slot copy has completed.
    void replace(int64_t layer, int32_t old_expert, int32_t new_expert) {
        auto& old = residency_[(size_t) layer * n_expert_ + old_expert];
        residency_[(size_t) layer * n_expert_ + new_expert] = old;
        old = kNotResident;
    }

    /// **R4.2g: GIVE EACH LAYER ITS OWN SLOTS.  ROUND 328 MEASURED WHY THE GLOBAL FORM CANNOT WORK.**
    ///
    /// `admit`'s original policy hands out slots in ARRIVAL ORDER from one counter shared by every layer
    /// (`if (next_free_ >= slots_) return kNotResident;`).  A position looks at 10 experts in each of 48
    /// layers, so the first `n_slots` distinct (layer, expert) pairs are **about 26 layers of POSITION 0** -
    /// the cache fills entirely inside the first position it ever sees and never changes again, so hits are
    /// confined to those few layers for the rest of the run.
    ///
    /// Measured, `--expert-cache 256`: **1781 of 60000 = 2.97%**.  `Memory/cache_allocation.py` scores the
    /// same run's routing and says **8 slots per layer is worth 21.4%** and 64 is worth **70.4%**.  The cache
    /// was never short of capacity - it was handing all of it to two layers.
    ///
    /// With this on, layer `l` may only use slots `[l*q, (l+1)*q)` where `q = slots()/n_layers`, the last
    /// layer taking the remainder.  **EVICTION IS STILL ABSENT** - the property the comment above calls
    /// deliberate is preserved exactly; only WHICH slot a layer may take changes.  Default off, so every
    /// caller that predates this flag is bit-for-bit unaffected.
    void set_per_layer_admission(bool on) { per_layer_ = on; }
    bool per_layer_admission() const { return per_layer_; }
    /// The slot range layer `l` may admit into under per-layer admission.  Exposed so a test can check it.
    void layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const;

    /// The device address of one slot, and its byte capacity inside the arena.
    uint8_t* device_slot(int32_t slot);
    const uint8_t* device_slot(int32_t slot) const;
    size_t slot_capacity(int32_t slot) const;

    /// Zeros up to 512 boundary bytes at the start of `first_lent_slot` after a prefill loan ends, so vectorized
    /// row-padded quantized kernels reading the tail of `first_lent_slot - 1` never overread leftover NaN scratch.
    bool scrub_loan_boundary(int32_t first_lent_slot, std::string& err, void* stream = nullptr);

    /// Copies `(layer, expert)`'s blob from `host_blob` into `slot` on `stream`.  Asynchronous: the caller
    /// orders it.  Returns false if the indices are out of range rather than reading past the arena.
    /// `bytes` (plan v0.3 P6): the blob's own size when it is smaller than the slot (a native pack); 0 = the slot.
    bool fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes = 0);

    /// **THE SAME COPY, BUT BLOCKING, AND THE PROFILE FILL NEEDS IT.**  `fill_slot` is asynchronous because on
    /// the token path the fill and the kernel that reads it are ordered by one stream and waiting would be a
    /// synchronisation per layer.  At STARTUP there is no such ordering to lean on: the source is pageable host
    /// memory, `verify_slot` reads the slot back on the LEGACY stream, and a legacy-stream copy is not ordered
    /// against a `cudaStreamNonBlocking` one.  The first version used the async form and `verify_slot` refused
    /// the whole run with "slot 0 differs from the arena at byte 0" - which is the check doing its job.
    bool fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// perf-review D-4: `fill_slot_blocking`'s copy on the same (legacy) stream, but queued: many slots are refilled
    /// with one `sync_queued` at the end instead of a wait per slot. Same ordering against earlier work, same bytes.
    /// D5: `stream` (nullptr = the legacy stream, the historical behaviour) lets the hit-admit fill run on the
    /// caller's own stream, as `fill_slot` does.  The staging ring records each slot's event on that stream, so
    /// its reuse rule holds either way; a caller that passes a stream must drain it itself (`sync_queued` drains
    /// only the legacy stream).
    bool fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0,
                          void* stream = nullptr);
    /// helper-ipc-diet round 8: `fill_slot_queued` that refuses to be fatal.  A queued copy whose source
    /// pointer the runtime rejects (the round-7 rerank-arm fatal: 'invalid argument' on a lent-slot refill
    /// after the re-rank's unregister/re-register churn - an enqueue-time refusal, the context stays
    /// healthy) is retried ONCE through `fill_slot_blocking`, whose HIP path copies through the boot-time
    /// pinned staging buffer and never consults the churned alias state.  The fallback is named on stderr
    /// so a live panel can count it; STRATA_REFILL_FALLBACK=0 restores the hard failure (debug only).
    /// On the happy path this is exactly fill_slot_queued.
    bool fill_slot_queued_staged(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// `fill_slot_queued` for a blob that is not in one piece: each `parts[i].n` bytes at `parts[i].p` go to byte `parts[i].at`
    /// of the slot (the pieces tile the blob).  Same queue, same `sync_queued`.
    bool fill_slot_queued_parts(int32_t slot, const BlobPart* parts, int n, std::string& err);
    bool sync_queued(std::string& err);

    /// The H2D seam for the copies OUTSIDE the refill paths (the memory-fault fix's STRATA_REFILL_STAGE_ALL):
    /// gate off, an ordinary async copy from `host_src`; gate on, the bytes are staged through the pinned queued
    /// ring and the DMA is queued from pinned memory, its completion event recorded on `stream` so the ring's
    /// slot is never reused under a live copy.  The pool arena can also be a registered-movable KFD range, and a
    /// copy from it outliving a page reclaim is the XDMA fault class this closes.  A source inside the managed
    /// pool is staged ALWAYS, whatever the gate says.
    bool dma_from_host(uint8_t* dev_dst, const uint8_t* host_src, size_t n, void* stream, std::string& err);

    /// Reads `slot` back to the host and compares it to `host_blob`, byte for byte.  **THE ONLY THING THAT SAYS
    /// THE CACHE HOLDS THE EXPERT IT CLAIMS TO.**  A slot table that is right about indices and wrong about
    /// bytes produces a plausible token, which is exactly the failure this project has paid for most often.
    bool verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);

    /// Slots filled so far, for the startup report.
    int64_t fills() const { return fills_; }

    /// STRATA_EXPERT_NIBBLE=1 (strata/core/expert_nibble.hpp): called once the startup fill has written every slot
    /// (some of them as 4-bit codes, not GGUF blocks) and checked them.  From then on no slot may be written through
    /// this class: the fill_slot calls stop the engine (they would write GGUF bytes, possibly into a 4-bit slot, and a
    /// wrong expert gives a plausible token, never an error), and `admit` claims nothing.  Never called with the switch
    /// off: an unsealed cache is the one above.
    void seal() { sealed_ = true; }
    bool sealed() const { return sealed_; }

    /// The elastic K/V (--kv-grow): the arena in a VMM range (vmm.hpp) instead of one cudaMalloc, so the K/V can take
    /// single chunks of it and give them back. Applies to the next `open`; ignored where VMM is not available.
    static void set_vmm(bool enabled);
    /// The arena's range (null: one cudaMalloc).
    VmmRange* vmm_range() { return vmm_.get(); }
    /// Byte offset of slot `s` in the arena (s == slots(): the end).
    uint64_t slot_offset(int64_t s) const { return off_.empty() ? (uint64_t) s * (uint64_t) blob_ : off_[(size_t) s]; }
    /// The arena bytes of slot `s` (its blob, any slack and the guard).
    uint64_t slot_room(int32_t s) const { return slot_offset(s + 1) - slot_offset(s); }
    /// STRATA_MMQ_DIRECT: the address `blob` bytes into slot `s` when the slot has room for `need` more bytes there
    /// (null otherwise, or for a bad slot).  Uniform slots too: their stride is the largest blob.
    uint8_t* slot_tail(int32_t s, uint64_t blob, uint64_t need) const {
        if (s < 0 || s >= slots_ || base_ == nullptr) return nullptr;
        return slot_room(s) >= blob + need ? base_ + slot_offset(s) + blob : nullptr;
    }

    /// Ring slot states (queued_ring_state_): 0 free, 1 RESERVED by a take that has not recorded yet, 2 IN FLIGHT
    /// (recorded; the slot's event must complete before it can be staged into again).
    static constexpr uint8_t kRingFree = 0, kRingReserved = 1, kRingInFlight = 2;
    /// Device-free ring-slot policy: the first slot from `next` that is neither poisoned nor RESERVED by another
    /// take, or -1 when none is.  A slot in flight (state 2) is pickable: its caller waits on the event.  The
    /// reservation is what stops two takes from sharing one staging buffer (a free-looking slot with only an older,
    /// completed event is exactly the case a reservation must exclude).  Public and inline so
    /// tests/core/expert_cache_ring_pick_test.cpp can walk the rule without a GPU.
    static int queued_ring_pick(std::size_t next, std::size_t depth, const std::vector<uint8_t>& poison,
                                const std::vector<uint8_t>& state) noexcept {
        if (depth == 0) return -1;
        std::size_t i = next % depth;
        for (std::size_t tried = 0; tried < depth; ++tried, i = (i + 1) % depth) {
            if (i < poison.size() && poison[i] != 0) continue;
            if (i < state.size() && state[i] == kRingReserved) continue;
            return static_cast<int>(i);
        }
        return -1;
    }
    /// The two-state form (free / in flight) kept for the ring's older callers: a slot with state 1 is treated as
    /// reserved when `state` is passed; without it, nothing is reserved.
    static int queued_ring_pick(std::size_t next, std::size_t depth, const std::vector<uint8_t>& poison) noexcept {
        return queued_ring_pick(next, depth, poison, std::vector<uint8_t>{});
    }

private:
    // gfx906 defines STRATA_HIP_GFX906 and NOT STRATA_USE_HIP (see engine/cmake/hip_backend.cmake): the widened
    // guard is the champion's, and it is what makes the staging buffers exist on this rig at all.
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    bool ensure_blocking_staging(std::size_t bytes, std::string& err);
    uint8_t* blocking_staging_ = nullptr;
    std::size_t blocking_staging_bytes_ = 0;
    /// The queued path's staging ring: every queued fill copies the source blob
    /// into one of these pinned host slots before the async H2D copy, so the GPU
    /// never reads the source mapping (the pool) directly.  One blob per slot;
    /// allocated once, lazily, on the first queued fill.  A slot is reused only
    /// after the event recorded for its previous copy has completed.
    bool ensure_queued_ring(std::size_t bytes, std::string& err);
    /// Returns the ring slot index to stage into (waits for the oldest slot when
    /// all are busy).  -1 on allocation failure (err set).
    int queued_ring_take(std::string& err);
    /// Records the completion event for ring slot index on stream (nullptr =
    /// the legacy stream).  FALSE when the record failed: the slot is then
    /// POISONED for the life of the cache (the GPU may still be reading it) and
    /// the caller must report the failure - a later take never reuses it.
    bool queued_ring_record(int index, void* stream = nullptr);
    /// Marks a ring slot permanently unusable.
    void queued_ring_poison(int index);
    void queued_ring_release();
    // the lock-free bodies, called with queued_ring_mu_ already held (record/ensure/release wrappers)
    void queued_ring_poison_unlocked(int index);
    void queued_ring_release_unlocked();
    std::vector<uint8_t*> queued_ring_;
    std::vector<void*> queued_ring_ev_;   ///< cudaEvent_t per slot, void* to keep cuda out of this header
    std::vector<uint8_t> queued_ring_state_;    ///< 0 free, 1 reserved by a take, 2 in flight (event recorded)
    std::vector<uint8_t> queued_ring_poison_;   ///< 1 = the GPU may still read it; never reused
    std::size_t queued_ring_bytes_ = 0;   ///< per-slot bytes
    std::size_t queued_ring_next_ = 0;
    /// STRATA_REFILL_STAGE_ALL adds the token thread (fill_slot via expert_hit_run) beside the generate-thread
    /// callers.  queued_ring_take RESERVES its slot under this lock (used_[i] = 1 before it returns), then waits on
    /// the slot's previous event with the lock RELEASED, then re-validates and re-picks if the ring changed (a
    /// failed record can poison the slot meanwhile).  record is record-only (the take owns the reservation), and
    /// poison/release/ensure run under the same lock.  The staging memcpy and the DMA happen between take and
    /// record, outside the lock, on a slot no other take can select.
    std::mutex queued_ring_mu_;
#endif
    int64_t slot_end(int64_t n) const { return off_.empty() ? n * blob_ : (int64_t) off_[(size_t) n]; }
    bool open_segmented(uint64_t want, std::string& err);
    void release_segmented();
    uint8_t* base_ = nullptr;
    int64_t live_slots_ = 0;            ///< #533: slots() - all of them unless shrunk
    int64_t seg_req_ = 0;               ///< #533: the segment size asked for (0: one cudaMalloc)
    int64_t guard_req_ = 0;             ///< STRATA_MMQ_DIRECT: bytes kept after each sized slot's blob (set_slot_guard)
    int64_t guard_ = 0;                 ///< ...the guard open_sized applied to the open slots (0: none)
    int64_t seg_ = 0;                   ///< #533: the segment size used (a multiple of the driver's granularity)
    uint64_t reserved_ = 0;             ///< #533: the reserved address range's size
    std::vector<unsigned long long> segs_;   ///< #533: each segment's physical handle (0: unmapped)
    std::vector<int64_t> seg_size_;     ///< #533: each segment's size (the last one may be shorter)
    int64_t mapped_segs_ = 0;           ///< #533: segments [0, mapped_segs_) are backed
    std::unique_ptr<VmmRange> vmm_;    ///< the arena's range when it is in VMM (set_vmm)
    std::vector<int32_t> residency_;   ///< [n_layers * n_expert] -> slot or kNotResident
    int64_t slots_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t blob_ = 0;
    int64_t next_free_ = 0;
    int64_t fills_ = 0;
    /// R4.2g.  `per_layer_` off (the default) leaves `next_free_` as the only admission counter, so the
    /// pre-existing path is untouched.
    bool per_layer_ = false;
    std::vector<int32_t> layer_next_;   ///< [n_layers] -> that layer's next free slot
    std::vector<uint64_t> off_;         ///< plan v0.3 P6: slot offsets (slots + 1 entries) when sized
    int64_t admitted_ = 0;
    bool sealed_ = false;               ///< STRATA_EXPERT_NIBBLE: `seal` was called (no slot is written after it)
};

}  // namespace strata::core
