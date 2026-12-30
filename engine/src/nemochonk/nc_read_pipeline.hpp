// engine/src/nemochonk/nc_read_pipeline.hpp - producer/consumer cold-read ring for streamed host experts.
// A stager thread claims a ring slot per cold batch and hands that batch's experts to reader threads, which
// materialise each one into the slot; the engine thread copies out of a ready slot exactly where it copied out
// of its own stage buffer before. Default off (ring 0): no thread, no allocation, no event, no fd.
// Design: journal/nemochonk_read_pipeline_implementation_plan_20261229.md
#pragma once

#include "nc_gguf.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::nemochonk {

static constexpr int    NC_RING_MAX_SLOTS   = 16;   // ring depth ceiling
static constexpr int    NC_RING_MAX_EXPERTS = 32;   // one batch, matches the cold stage's slot cap
static constexpr int    NC_RING_MAX_SERV    = 8;    // cards that may own a cold stage
static constexpr size_t NC_RING_ALIGN       = 4096;

inline uint64_t nc_ring_align_down(uint64_t v, uint64_t a) { return v - (v % a); }
inline uint64_t nc_ring_align_up(uint64_t v, uint64_t a) { return ((v + a - 1) / a) * a; }

struct NcReadOpts {
    int  slots   = 0;      // --nc-read-ring N: host batches in the ring. 0 = off (default)
    int  readers = 4;      // --nc-read-threads N: reader threads, clamped 1..8
    bool odirect = true;   // --nc-read-direct 0|1: O_DIRECT with a buffered fallback
    bool repack  = true;   // --nc-read-repack 0|1: readers convert (0 = the no-convert control leg)
};

// One layer's per-expert geometry, so a reader converts without an engine type.
struct NcReadGeom {
    size_t raw_w1 = 0, raw_w2 = 0;
    size_t w1_packed = 0, w1_scale = 0, w2_packed = 0, w2_scale = 0;
    int    rows_w1 = 0, k_w1 = 0, rows_w2 = 0, k_w2 = 0;
    bool   kquant = false;
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
    size_t w2_raw_off() const { return w1_packed; }            // K-quant: raw w2 goes here
    size_t w2_ocp_off() const { return w1_packed + w1_scale; } // MXFP4: packed w2 starts here
};

// One expert of a batch: copy it out of the host arena, or read its two raw ranges at these file offsets.
struct NcColdJob {
    int            expert = 0;
    const uint8_t* resident_src = nullptr;
    int            shard_up = -1;
    int            shard_down = -1;
    uint64_t       off_up = 0;
    uint64_t       off_down = 0;
};

// One slot's job. POD: copied into the queue, never referenced by the consumer.
struct NcColdBatch {
    int        layer = -1;      // block index, for the log line only
    int        n = 0;
    NcReadGeom geom;
    NcColdJob  jobs[NC_RING_MAX_EXPERTS];
};

// What one finished batch cost, folded into the request counters by the consumer.
struct NcReadBatchStats {
    uint64_t experts = 0;    // every expert the batch staged, resident or streamed (the cold_experts meaning)
    uint64_t streamed = 0;   // file reads only (the host_file_streams meaning)
    uint64_t bytes = 0;
    uint64_t short_reads = 0;
    uint64_t fallbacks = 0;
    double   read_ms = 0.0;
    double   repack_ms = 0.0;
    int      inflight_max = 0;
};

// What submit_cold decided for one layer; the caller copies it into its dispatch plan.
struct NcColdSubmit {
    int  base = 0;      // absolute index of this layer's first batch
    int  count = 0;     // batches this layer contributes
    bool on = false;    // false = the layer reads inline, exactly as before
};

class NcReadPipeline {
public:
    NcReadPipeline();
    ~NcReadPipeline();
    NcReadPipeline(const NcReadPipeline&) = delete;
    NcReadPipeline& operator=(const NcReadPipeline&) = delete;

    // devices: one dev_id per card that owns a cold stage, in visit order.
    bool init(const NcReadOpts& opts, size_t max_eb_total, int cslots,
              const std::vector<int>& devices, NcGgufDir* gguf, std::string& err);
    void stop();       // stop flag, notify, join. Frees no memory: the caller still drains its copy streams.
    void free_ring();  // ring, events, scratch. Only AFTER every queued H2D copy out of the ring has drained.

    // Producer, engine thread, once per layer, after the dispatch plan is complete.
    NcColdSubmit submit_cold(const NcColdBatch* batches, int n_batches, int sc_rows);

    // Consumer, engine thread, per batch. False = a read failed or the pipeline refused; err is set.
    bool wait_ready(int batch, NcReadBatchStats& out, std::string& err);

    uint8_t* slot_payload(int host_slot);
    uint8_t* convert_scratch() const { return convert_scratch_; }

    // Consumer, AFTER the batch's host-to-device copies are enqueued on copy_stream and never before.
    void slot_copied(int host_slot, int batch, cudaStream_t copy_stream, int serv);

    // Rebase the ring: drop queued work, drain what is in flight, prove the outstanding copies done, reset the
    // counters. Called at the start of every request and on the poison path, so one path serves both.
    void reset_epoch();

    bool   armed() const { return ring_ != nullptr; }
    int    depth() const { return slots_; }
    int    readers() const { return readers_; }
    bool   odirect() const { return opts_.odirect; }
    bool   repack() const { return opts_.repack; }
    size_t slot_bytes() const { return slot_bytes_; }
    size_t ring_bytes() const { return ring_bytes_; }
    size_t convert_bytes() const { return convert_bytes_; }
    size_t reader_scratch_bytes() const { return scratch_bytes_; }
    uint64_t short_reads() const { return short_reads_.load(std::memory_order_relaxed); }
    uint64_t pread_fallbacks() const { return pread_fallbacks_.load(std::memory_order_relaxed); }

private:
    struct Queued {
        NcColdBatch b;
        int         batch = 0;
        int         slot = 0;
        int         remaining = 0;
        bool        failed = false;
        std::string err;
        NcReadBatchStats stats;
    };
    struct ExpertJob {
        std::shared_ptr<Queued> q;
        int si = 0;
    };

    void stager_main();
    void reader_main(int t);
    void run_expert(int t, const ExpertJob& job);
    bool materialise(int t, const NcColdBatch& b, int si, uint8_t* slot_base,
                     NcReadBatchStats& st, std::string& err);
    bool read_range(int t, bool second, int shard, uint64_t off, size_t len, uint8_t*& got, std::string& err);
    bool ensure_scratch(int t, size_t need, bool second);

    NcReadOpts opts_;
    int        slots_ = 0;
    int        readers_ = 0;
    size_t     max_eb_total_ = 0;
    size_t     slot_bytes_ = 0;
    size_t     ring_bytes_ = 0;
    size_t     convert_bytes_ = 0;
    size_t     scratch_bytes_ = 0;
    std::atomic<uint64_t> short_reads_{0};
    std::atomic<uint64_t> pread_fallbacks_{0};
    NcGgufDir* gguf_ = nullptr;
    std::vector<int> devices_;

    uint8_t* ring_ = nullptr;
    uint8_t* convert_scratch_ = nullptr;
    cudaEvent_t ev_slot_done_[NC_RING_MAX_SERV][NC_RING_MAX_SLOTS] = {};

    std::mutex              mtx_;             // queue, jobs, slot credit and ready publication
    std::condition_variable queue_cv_;
    std::condition_variable job_cv_;
    std::condition_variable slot_cv_;
    std::condition_variable drain_cv_;

    int  slot_done_[NC_RING_MAX_SLOTS] = {};  // batch whose copy was ENQUEUED from the slot, -1 = never
    int  host_slot_dev_[NC_RING_MAX_SLOTS] = {};
    int  slot_batch_[NC_RING_MAX_SLOTS] = {};
    bool slot_ready_[NC_RING_MAX_SLOTS] = {};
    NcReadBatchStats slot_stats_[NC_RING_MAX_SLOTS];
    int          fail_batch_ = -1;
    std::string  err_text_;

    std::deque<std::shared_ptr<Queued>> queue_;
    std::deque<ExpertJob>               jobq_;
    bool stager_parked_ = false;   // true only while the stager sleeps with nothing of its own in flight
    int  inflight_max_ = 0;
    int  next_batch_ = 0;

    std::atomic<bool> stop_{false};
    std::atomic<bool> abandon_{false};
    std::atomic<int>  experts_inflight_{0};   // experts a reader is working on right now
    std::vector<uint8_t*>     scratch_raw_;   // 2 windows per reader: raw_w1 and raw_w2
    std::vector<size_t>       scratch_cap_;
    std::thread               stager_;
    std::vector<std::thread>  readers_t_;
};

}  // namespace strata::nemochonk
