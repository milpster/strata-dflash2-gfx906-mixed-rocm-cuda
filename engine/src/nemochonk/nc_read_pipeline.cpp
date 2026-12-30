// engine/src/nemochonk/nc_read_pipeline.cpp - producer/consumer cold-read ring (design 3.1-3.6).
// No kernel AIO: a reader blocked in pread already holds one request in the driver queue, so W threads are W deep.
#include "nc_read_pipeline.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

namespace {

double nc_ring_mono_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

bool nc_ring_alloc(uint8_t*& p, size_t bytes) {
    void* q = nullptr;
    if (posix_memalign(&q, NC_RING_ALIGN, bytes) != 0) return false;
    p = static_cast<uint8_t*>(q);
    return true;
}

}  // namespace

NcReadPipeline::NcReadPipeline() = default;

NcReadPipeline::~NcReadPipeline() {
    stop();
    free_ring();
}

uint8_t* NcReadPipeline::slot_payload(int host_slot) {
    if (ring_ == nullptr || host_slot < 0 || host_slot >= slots_) return nullptr;
    return ring_ + (size_t)host_slot * slot_bytes_;
}

bool NcReadPipeline::init(const NcReadOpts& opts, size_t max_eb_total, int cslots,
                          const std::vector<int>& devices, NcGgufDir* gguf, std::string& err) {
    if (opts.slots <= 0) {
        err = "read pipeline: the ring depth must be positive";
        return false;
    }
    if (max_eb_total == 0 || cslots <= 0) {
        err = "read pipeline: the model has no routed expert to stage";
        return false;
    }
    if (devices.empty() || devices.size() > (size_t)NC_RING_MAX_SERV) {
        err = "read pipeline: needs 1.." + std::to_string(NC_RING_MAX_SERV) + " cold-stage cards";
        return false;
    }
    opts_ = opts;
    opts_.slots = std::min(opts.slots, NC_RING_MAX_SLOTS);
    opts_.readers = std::min(std::max(opts.readers, 1), 8);
    slots_ = opts_.slots;
    readers_ = opts_.readers;
    max_eb_total_ = max_eb_total;
    slot_bytes_ = (size_t)cslots * max_eb_total;
    ring_bytes_ = slot_bytes_ * (size_t)slots_;
    convert_bytes_ = opts_.repack ? 0 : slot_bytes_;
    gguf_ = gguf;
    devices_ = devices;

    if (cudaMallocHost(reinterpret_cast<void**>(&ring_), ring_bytes_) != cudaSuccess) {
        (void)cudaGetLastError();
        ring_ = nullptr;
        err = "read pipeline: cannot allocate " + std::to_string(ring_bytes_ >> 20) +
              " MiB of pinned host memory for the ring";
        return false;
    }
    if (convert_bytes_ > 0 &&
        cudaMallocHost(reinterpret_cast<void**>(&convert_scratch_), convert_bytes_) != cudaSuccess) {
        (void)cudaGetLastError();
        convert_scratch_ = nullptr;
        err = "read pipeline: cannot allocate the " + std::to_string(convert_bytes_ >> 20) +
              " MiB pinned convert buffer";
        free_ring();
        return false;
    }
    for (size_t s = 0; s < devices_.size(); ++s) {
        if (cudaSetDevice(devices_[s]) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "read pipeline: cannot select GPU " + std::to_string(devices_[s]);
            free_ring();
            return false;
        }
        for (int i = 0; i < slots_; ++i) {
            // Never pre-recorded: a credit event means something only once slot_done[] names its batch.
            const cudaError_t e = cudaEventCreateWithFlags(&ev_slot_done_[s][(size_t)i], cudaEventDisableTiming);
            if (e != cudaSuccess) {
                (void)cudaGetLastError();
                err = std::string("read pipeline: cannot create the slot credit events: ") + cudaGetErrorString(e);
                free_ring();
                return false;
            }
        }
    }
    for (int i = 0; i < NC_RING_MAX_SLOTS; ++i) {
        slot_done_[i] = -1;
        host_slot_dev_[i] = -1;
        slot_batch_[i] = -1;
        slot_ready_[i] = false;
    }
    fail_batch_ = -1;
    err_text_.clear();
    stop_.store(false, std::memory_order_release);
    abandon_.store(false, std::memory_order_release);
    stager_parked_ = false;
    next_batch_ = 0;
    queue_.clear();
    jobq_.clear();
    scratch_raw_.assign((size_t)readers_ * 2, nullptr);
    scratch_cap_.assign((size_t)readers_ * 2, 0);
    scratch_bytes_ = 0;
    stager_ = std::thread([this]() { stager_main(); });
    readers_t_.clear();
    readers_t_.reserve((size_t)readers_);
    for (int t = 0; t < readers_; ++t) readers_t_.emplace_back([this, t]() { reader_main(t); });
    return true;
}

void NcReadPipeline::stop() {
    stop_.store(true, std::memory_order_release);
    queue_cv_.notify_all();
    job_cv_.notify_all();
    slot_cv_.notify_all();
    drain_cv_.notify_all();
    if (stager_.joinable()) stager_.join();
    for (auto& t : readers_t_) if (t.joinable()) t.join();
    readers_t_.clear();
}

void NcReadPipeline::free_ring() {
    if (convert_scratch_ != nullptr) {
        (void)cudaFreeHost(convert_scratch_);
        convert_scratch_ = nullptr;
    }
    if (ring_ != nullptr) {
        (void)cudaFreeHost(ring_);
        ring_ = nullptr;
    }
    for (size_t s = 0; s < (size_t)NC_RING_MAX_SERV; ++s) {
        for (int i = 0; i < NC_RING_MAX_SLOTS; ++i) {
            if (ev_slot_done_[s][(size_t)i] != nullptr) {
                (void)cudaEventDestroy(ev_slot_done_[s][(size_t)i]);
                ev_slot_done_[s][(size_t)i] = nullptr;
            }
        }
    }
    for (size_t i = 0; i < scratch_raw_.size(); ++i) {
        if (scratch_raw_[i] != nullptr) std::free(scratch_raw_[i]);
        scratch_raw_[i] = nullptr;
    }
    scratch_cap_.assign(scratch_cap_.size(), 0);
    scratch_bytes_ = 0;
    slot_bytes_ = 0;
    ring_bytes_ = 0;
    convert_bytes_ = 0;
}

bool NcReadPipeline::ensure_scratch(int t, size_t need, bool second) {
    const size_t idx = (size_t)t * 2 + (second ? 1u : 0u);
    if (scratch_raw_[idx] != nullptr && scratch_cap_[idx] >= need) return true;
    const size_t cap = nc_ring_align_up(std::max(need, NC_RING_ALIGN), NC_RING_ALIGN);
    uint8_t* p = nullptr;
    if (!nc_ring_alloc(p, cap)) return false;
    if (scratch_raw_[idx] != nullptr) std::free(scratch_raw_[idx]);
    scratch_raw_[idx] = p;
    scratch_cap_[idx] = cap;
    size_t total = 0;
    for (size_t i = 0; i < scratch_cap_.size(); ++i) total += scratch_cap_[i];
    scratch_bytes_ = total;
    return true;
}

// One raw range through a page-aligned window in the reader's own scratch; got is the wanted bytes in it.
bool NcReadPipeline::read_range(int t, bool second, int shard, uint64_t off, size_t len,
                                uint8_t*& got, std::string& err) {
    got = nullptr;
    if (gguf_ == nullptr) {
        err = "read pipeline: no GGUF source";
        return false;
    }
    const uint64_t a0 = nc_ring_align_down(off, (uint64_t)NC_RING_ALIGN);
    uint64_t a1 = nc_ring_align_up(off + (uint64_t)len, (uint64_t)NC_RING_ALIGN);
    const uint64_t fsz = gguf_->shard_size(shard);
    // The aligned window may run past the last tensor of a shard; the wanted range is always inside the tensor.
    if (fsz > 0 && a1 > fsz) a1 = fsz;
    if (a1 < off + (uint64_t)len) a1 = off + (uint64_t)len;
    const size_t n = (size_t)(a1 - a0);
    const size_t skip = (size_t)(off - a0);
    if (!ensure_scratch(t, n, second)) {
        err = "read pipeline: out of memory for the " + std::to_string(n >> 10) + " KiB reader window";
        return false;
    }
    uint8_t* raw = scratch_raw_[(size_t)t * 2 + (second ? 1u : 0u)];
#if defined(__linux__)
    const int od = opts_.odirect ? gguf_->odirect_fd(shard) : -1;
    int fd = od >= 0 ? od : gguf_->buffered_fd(shard);
    if (fd < 0) {
        err = "read pipeline: no file descriptor for GGUF shard " + std::to_string(shard);
        return false;
    }
    if (opts_.odirect && od < 0) pread_fallbacks_.fetch_add(1, std::memory_order_relaxed);
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, raw + done, n - done, (off_t)(a0 + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            // A filesystem that refuses this descriptor's O_DIRECT reads: one buffered attempt on the fd the
            // loader already uses, then the batch fails with the synchronous read's own wording.
            if (fd == od) {
                const int bfd = gguf_->buffered_fd(shard);
                if (bfd >= 0) {
                    pread_fallbacks_.fetch_add(1, std::memory_order_relaxed);
                    fd = bfd;
                    done = 0;
                    continue;
                }
            }
            short_reads_.fetch_add(1, std::memory_order_relaxed);
            err = "pread failed on GGUF shard " + std::to_string(shard);
            return false;
        }
        done += (size_t)r;
    }
#else
    (void)shard;
    (void)a0;
    (void)n;
    err = "read pipeline: aligned pread windows need a POSIX host";
    return false;
#endif
    got = raw + skip;
    return true;
}

bool NcReadPipeline::materialise(int t, const NcColdBatch& b, int si, uint8_t* slot_base,
                                 NcReadBatchStats& st, std::string& err) {
    const NcColdJob& j = b.jobs[si];
    const NcReadGeom& gm = b.geom;
    uint8_t* const dst = slot_base + (size_t)si * gm.total();
    // Resident: a memcpy out of the arena, which is fixed at load. No file and no conversion.
    if (j.resident_src != nullptr) {
        std::memcpy(dst, j.resident_src, gm.total());
        return true;
    }
    uint8_t* w1 = nullptr;
    double t0 = nc_ring_mono_ms();
    if (!read_range(t, false, j.shard_up, j.off_up, gm.raw_w1, w1, err)) return false;
    st.read_ms += nc_ring_mono_ms() - t0;
    t0 = nc_ring_mono_ms();
    if (gm.kquant || !opts_.repack) {
        std::memcpy(dst, w1, gm.raw_w1);
    } else {
        nc_dq::convert_mxfp4_blk_to_ocp(w1, dst, dst + gm.w1_packed, gm.rows_w1, gm.k_w1);
    }
    st.repack_ms += nc_ring_mono_ms() - t0;
    uint8_t* w2 = nullptr;
    t0 = nc_ring_mono_ms();
    if (!read_range(t, true, j.shard_down, j.off_down, gm.raw_w2, w2, err)) return false;
    st.read_ms += nc_ring_mono_ms() - t0;
    t0 = nc_ring_mono_ms();
    if (gm.kquant || !opts_.repack) {
        std::memcpy(dst + gm.w2_raw_off(), w2, gm.raw_w2);
    } else {
        uint8_t* const p2 = dst + gm.w2_ocp_off();
        nc_dq::convert_mxfp4_blk_to_ocp(w2, p2, p2 + gm.w2_packed, gm.rows_w2, gm.k_w2);
    }
    st.repack_ms += nc_ring_mono_ms() - t0;
    return true;
}

void NcReadPipeline::run_expert(int t, const ExpertJob& job) {
    NcReadBatchStats st;
    std::string err;
    const bool ok = materialise(t, job.q->b, job.si,
                                ring_ + (size_t)job.q->slot * slot_bytes_, st, err);
    // Two counts with two meanings: cold_experts is every staged expert (resident or streamed), the file-read
    // counters are the streamed ones only, exactly as the synchronous path counted them.
    const bool streamed = job.q->b.jobs[job.si].resident_src == nullptr;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        Queued& q = *job.q;
        q.stats.read_ms += st.read_ms;
        q.stats.repack_ms += st.repack_ms;
        q.stats.experts += 1;
        if (streamed) {
            q.stats.streamed += 1;
            q.stats.bytes += q.b.geom.total();
        }
        if (!ok) {
            q.failed = true;
            if (q.err.empty()) q.err = err;
        }
        q.remaining -= 1;
        q.stats.inflight_max = inflight_max_;
        if (q.remaining == 0) {
            if (q.failed) {
                if (fail_batch_ < 0 || q.batch < fail_batch_) {
                    fail_batch_ = q.batch;
                    err_text_ = q.err;
                }
            } else {
                slot_stats_[q.slot] = q.stats;
                slot_batch_[q.slot] = q.batch;
                slot_ready_[q.slot] = true;
            }
        }
    }
    experts_inflight_.fetch_sub(1, std::memory_order_acq_rel);
    slot_cv_.notify_all();
    drain_cv_.notify_all();
}

void NcReadPipeline::reader_main(int t) {
    for (;;) {
        ExpertJob job;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            job_cv_.wait(lk, [this]() {
                return stop_.load(std::memory_order_acquire) || !jobq_.empty();
            });
            if (stop_.load(std::memory_order_acquire)) return;
            if (jobq_.empty()) continue;
            job = jobq_.front();
            jobq_.pop_front();
        }
        run_expert(t, job);
    }
}

void NcReadPipeline::stager_main() {
    for (;;) {
        std::shared_ptr<Queued> q;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            stager_parked_ = true;
            drain_cv_.notify_all();
            queue_cv_.wait(lk, [this]() {
                return stop_.load(std::memory_order_acquire) || abandon_.load(std::memory_order_acquire) ||
                       !queue_.empty();
            });
            stager_parked_ = false;
            if (stop_.load(std::memory_order_acquire)) return;
            if (abandon_.load(std::memory_order_acquire)) {
                // Park until the epoch is rebased, so dropping the queue does not spin.
                queue_.clear();
                stager_parked_ = true;
                drain_cv_.notify_all();
                queue_cv_.wait(lk, [this]() {
                    return stop_.load(std::memory_order_acquire) ||
                           !abandon_.load(std::memory_order_acquire);
                });
                stager_parked_ = false;
                if (stop_.load(std::memory_order_acquire)) return;
                continue;
            }
            if (queue_.empty()) continue;
            q = queue_.front();
            queue_.pop_front();
        }
        // Credit: a slot may be rewritten only once the copy the consumer enqueued from it has completed.
        // The first use of a slot (batch < R) claims nothing and issues no device wait at all.
        if (q->batch >= slots_) {
            const int want = q->batch - slots_;
            int dev = -1;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                slot_cv_.wait(lk, [this, q, want]() {
                    return slot_done_[q->slot] == want || stop_.load(std::memory_order_acquire) ||
                           abandon_.load(std::memory_order_acquire);
                });
                if (stop_.load(std::memory_order_acquire)) return;
                if (abandon_.load(std::memory_order_acquire)) {
                    drain_cv_.notify_all();
                    continue;
                }
                dev = host_slot_dev_[q->slot];
                slot_ready_[q->slot] = false;
                slot_batch_[q->slot] = -1;
            }
            // The device wait never holds the lock: the consumer publishes from this same mutex.
            if (dev >= 0 && dev < (int)devices_.size() && ev_slot_done_[dev][(size_t)q->slot] != nullptr) {
                (void)cudaSetDevice(devices_[(size_t)dev]);
                (void)cudaEventSynchronize(ev_slot_done_[dev][(size_t)q->slot]);
                (void)cudaGetLastError();
            }
        } else {
            std::lock_guard<std::mutex> lk(mtx_);
            slot_ready_[q->slot] = false;
            slot_batch_[q->slot] = -1;
        }
        q->remaining = q->b.n;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            // Counted here, not in the reader: a job is in flight from the moment it is queued, so an epoch reset
            // that observes an empty job list cannot return while a reader is still writing the slot.
            experts_inflight_.fetch_add(q->b.n, std::memory_order_acq_rel);
            for (int si = 0; si < q->b.n; ++si) jobq_.push_back(ExpertJob{q, si});
            if ((int)jobq_.size() > inflight_max_) inflight_max_ = (int)jobq_.size();
        }
        job_cv_.notify_all();
        // One batch at a time: the next slot claim is ordered behind this batch's completion.
        {
            std::unique_lock<std::mutex> lk(mtx_);
            drain_cv_.wait(lk, [this, q]() {
                return q->remaining == 0 || stop_.load(std::memory_order_acquire) ||
                       abandon_.load(std::memory_order_acquire);
            });
        }
    }
}

NcColdSubmit NcReadPipeline::submit_cold(const NcColdBatch* batches, int n_batches, int sc_rows) {
    NcColdSubmit r;
    if (ring_ == nullptr || batches == nullptr || n_batches <= 0 || sc_rows > 0 ||
        stop_.load(std::memory_order_acquire)) {
        return r;
    }
    r.base = next_batch_;
    r.count = n_batches;
    r.on = true;
    std::shared_ptr<Queued> last;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (int i = 0; i < n_batches; ++i) {
            auto q = std::make_shared<Queued>();
            q->b = batches[i];
            q->batch = next_batch_ + i;
            q->slot = q->batch % slots_;
            queue_.push_back(q);
        }
    }
    next_batch_ += n_batches;
    queue_cv_.notify_all();
    return r;
}

bool NcReadPipeline::wait_ready(int batch, NcReadBatchStats& out, std::string& err) {
    if (ring_ == nullptr) {
        err = "read pipeline: not initialized";
        return false;
    }
    const int slot = batch % slots_;
    std::unique_lock<std::mutex> lk(mtx_);
    slot_cv_.wait(lk, [this, slot, batch]() {
        return stop_.load(std::memory_order_acquire) ||
               (fail_batch_ >= 0 && fail_batch_ <= batch) ||
               (slot_ready_[slot] && slot_batch_[slot] == batch);
    });
    if (slot_ready_[slot] && slot_batch_[slot] == batch) {
        out = slot_stats_[slot];
        return true;
    }
    if (fail_batch_ >= 0 && fail_batch_ <= batch) {
        err = err_text_.empty() ? std::string("read pipeline: a batch could not be read") : err_text_;
        return false;
    }
    err = "read pipeline: stopped before batch " + std::to_string(batch);
    return false;
}

void NcReadPipeline::slot_copied(int host_slot, int batch, cudaStream_t copy_stream, int serv) {
    if (ring_ == nullptr) return;
    if (host_slot < 0 || host_slot >= slots_) return;
    if (serv < 0 || serv >= NC_RING_MAX_SERV || serv >= (int)devices_.size()) return;
    if (ev_slot_done_[serv][(size_t)host_slot] == nullptr) return;
    // Record first, publish second: a stager that observes the counter is then guaranteed to sync the record
    // of THIS batch, never an older record of the same slot.
    (void)cudaEventRecord(ev_slot_done_[serv][(size_t)host_slot], copy_stream);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        slot_done_[host_slot] = batch;
        host_slot_dev_[host_slot] = serv;
    }
    slot_cv_.notify_all();
}

void NcReadPipeline::reset_epoch() {
    if (ring_ == nullptr) return;
    {
        std::unique_lock<std::mutex> lk(mtx_);
        abandon_.store(true, std::memory_order_release);
        // The queue is dropped, the job list is not: clearing it would leave a batch the stager waits on forever.
        queue_.clear();
        queue_cv_.notify_all();
        job_cv_.notify_all();
        slot_cv_.notify_all();
        drain_cv_.wait(lk, [this]() {
            return stager_parked_ && jobq_.empty() && experts_inflight_.load(std::memory_order_acquire) == 0;
        });

        abandon_.store(false, std::memory_order_release);
        queue_cv_.notify_all();
        for (int s = 0; s < slots_; ++s) {
            slot_ready_[s] = false;
            slot_batch_[s] = -1;
            slot_stats_[s] = NcReadBatchStats{};
        }
    }
    // Nothing can be written into a slot until the next submit, so outstanding copies can drain now.
    int dev_last = -1;
    for (int s = 0; s < slots_; ++s) {
        int dev = -1, b = -1;
        {
            std::lock_guard<std::mutex> guard(mtx_);
            dev = host_slot_dev_[s];
            b = slot_done_[s];
            slot_done_[s] = -1;
        }
        if (b < 0 || dev < 0 || dev >= (int)devices_.size()) continue;
        if (ev_slot_done_[dev][(size_t)s] == nullptr) continue;
        if (dev != dev_last) {
            (void)cudaSetDevice(devices_[(size_t)dev]);
            dev_last = dev;
        }
        (void)cudaEventSynchronize(ev_slot_done_[dev][(size_t)s]);
        (void)cudaGetLastError();
    }
    std::lock_guard<std::mutex> guard(mtx_);
    fail_batch_ = -1;
    err_text_.clear();
    next_batch_ = 0;
}

}  // namespace strata::nemochonk
