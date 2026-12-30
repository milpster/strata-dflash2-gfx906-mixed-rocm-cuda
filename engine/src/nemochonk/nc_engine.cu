// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#include "nc_dflash2_absorb_device.cuh"
#include "nc_dflash2_checkpoint.hpp"
#include "nc_dflash2_compose_device.cuh"
#include "nc_dflash2_head_device.cuh"
#include "nc_dflash2_hproj_device.cuh"
#include "nc_dflash2_selector_device.cuh"
#include "nc_dflash2_session.hpp"
#include "strata/nemochonk/nc_dflash2_draft_probe_wiring.hpp"
#include "strata/nemochonk/nc_dflash2_embed_stage.hpp"
#include "strata/nemochonk/nc_dflash2_prompt_absorb.hpp"
#include "strata/nemochonk/nc_dflash2_taps.hpp"
#include "strata/nemochonk/nc_grouped_tokens.hpp"
#include "strata/nemochonk/nc_host_expert_budget.hpp"
#include "strata/nemochonk/nc_tensorfold_cli.hpp"
#define NC_MMPROJ_STB_IMPL
#include "nc_mmproj.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace strata::nemochonk {

// Tensor-core (nvcuda::wmma) kernels exist only for NVIDIA sm_80+. HIP reports gfx906 as "sm_90" (major 9), so a plain
// sm_version >= 80 check would select kernels that are compiled out (empty bodies) on HIP: always false there.
static inline bool nc_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 80;
#endif
}

static inline double nc_mono_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

// STRATA_NC_STREAM_STATS is a level, not a switch: 0 off, 1 the [nc-stream] line, 2 adds the [nc-trunk] and
// [nc-moe] stage timers, 3 adds the sampled trunk split. A numeric value clamps to 3, the literal ">=3" is also 3,
// and anything else is 0 with one warning, so a value nobody meant can only turn instrumentation off.
static int nc_stream_stats_level() {
    static const int lvl = []() {
        const char* raw = std::getenv("STRATA_NC_STREAM_STATS");
        std::string v;
        if (raw != nullptr) {
            v = raw;
            const size_t b = v.find_first_not_of(" \t\r\n");
            const size_t e = v.find_last_not_of(" \t\r\n");
            v = (b == std::string::npos) ? std::string() : v.substr(b, e - b + 1);
        }
        int level = 0;
        if (!v.empty()) {
            if (v == ">=3") {
                level = 3;
            } else {
                char* end = nullptr;
                const long n = std::strtol(v.c_str(), &end, 10);
                if (end != nullptr && end != v.c_str() && *end == '\0')
                    level = (int)std::min<long>(3L, std::max<long>(0L, n));
                else
                    std::fprintf(stderr, "[nc] STRATA_NC_STREAM_STATS='%s' is not a level (0..3 or \">=3\"): "
                                         "instrumentation stays off\n", v.c_str());
            }
        }
        // The per-launch MoE ring is read at the level-2 chunk-end drain. Without that drain every read would
        // return cudaErrorNotReady, so a probe named below level 2 is reported once and left off.
        const char* probe = std::getenv("STRATA_NC_MOE_PROBE");
        if (probe != nullptr && probe[0] != '\0' && level < 2)
            std::fprintf(stderr, "[nc] STRATA_NC_MOE_PROBE=%s needs STRATA_NC_STREAM_STATS=2 or more: probe off\n",
                         probe);
        return level;
    }();
    return lvl;
}

// STRATA_NC_STREAM_STATS_DECODE: keeps the request window open for a single-token call and prints the per-call
// [nc-decode] line beside the unchanged [nc-stream] one. Unset, empty or '0' is the shipped behaviour, where a
// decode call ends the request window and stays silent; level 0 still prints nothing whatever this says.
static bool nc_stream_stats_decode() {
    static const bool on = []() {
        const char* e = std::getenv("STRATA_NC_STREAM_STATS_DECODE");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

// STRATA_NC_DSA_PROBE: the global block whose tile calls are timed one pair each (gate 0 item 4), or -1 when the
// variable is unset or names no block. Read once, like STRATA_NC_STREAM_STATS above.
static int nc_dsa_probe_block() {
    static const int blk = []() {
        const char* e = std::getenv("STRATA_NC_DSA_PROBE");
        if (e == nullptr || e[0] == '\0') return -1;
        char* end = nullptr;
        const long n = std::strtol(e, &end, 10);
        if (end == nullptr || end == e || *end != '\0' || n < 0 || n > 1000) return -1;
        return (int)n;
    }();
    return blk;
}

// STRATA_NC_MOE_PARTIALS: 0 = off (the atomicAdd accumulation, unchanged), 1 = the deterministic partial table plus its
// ascending-k gather, reserve = allocate the table and keep the atomics, which is the memory-matched control leg for
// this same binary (about 75 expert slots a card ride on the table, so the comparison must hold that constant).
// Refused with --superchunk at load: a layer-major visit rebases its task rows per batch, so one token's K partials can
// straddle two launches and the gather would need a per-batch row list the first landing does not carry.
enum class NcMoePartials : int { off = 0, on = 1, reserve = 2 };

static NcMoePartials nc_moe_partials_mode() {
    static const NcMoePartials mode = []() {
        const char* e = std::getenv("STRATA_NC_MOE_PARTIALS");
        if (e == nullptr || e[0] == '\0' || e[0] == '0') return NcMoePartials::off;
        if (std::strcmp(e, "reserve") == 0) return NcMoePartials::reserve;
        return NcMoePartials::on;
    }();
    return mode;
}

// STRATA_NC_COLD_STAGE_DEPTH: how many cold staging buffers the ping-pong is deepened to, 2 (unchanged) to
// COLD_STAGE_BUFS_MAX. Unset, empty or out of range keeps the shipped depth of 2, so the default path allocates,
// charges and indexes exactly what it does today.
static constexpr int NC_COLD_STAGE_DEPTH_MAX = 8;

static int nc_cold_stage_depth() {
    static const int depth = []() {
        const char* e = std::getenv("STRATA_NC_COLD_STAGE_DEPTH");
        if (e == nullptr || e[0] == '\0') return 2;
        char* end = nullptr;
        const long n = std::strtol(e, &end, 10);
        if (end == nullptr || end == e || *end != '\0' || n < 2 || n > NC_COLD_STAGE_DEPTH_MAX) {
            std::fprintf(stderr, "[nc] STRATA_NC_COLD_STAGE_DEPTH='%s' is not a depth (2..%d): keeping 2\n", e,
                         NC_COLD_STAGE_DEPTH_MAX);
            return 2;
        }
        return (int)n;
    }();
    return depth;
}

// --superchunk: bytes of the S-wide carrier, one card, computed from the allocations the load really makes.
// It differs from the design note's 63,456 B/token by including d_groups (sizeof(GpuExpertGroup) * K = 400 B at
// K = 10), which the note's table omits although the same section sizes it for S*K.
static uint64_t nc_superchunk_row_bytes(const NcConfig& cfg) {
    const uint64_t H = (uint64_t)cfg.dim;
    const uint64_t R = (uint64_t)cfg.num_residuals;
    const uint64_t L = (uint64_t)cfg.expert_latent_dim;
    const uint64_t K = (uint64_t)cfg.num_experts_per_tok;
    return R * H * sizeof(float) + 3u * H * sizeof(uint16_t) + L * sizeof(uint16_t) +
           2u * L * sizeof(float) + K * sizeof(int32_t) * 2u + K * sizeof(float) * 2u +
           K * sizeof(void*) * 4u + K * sizeof(GpuExpertGroup);
}

// Every card holds its own copy of the carrier at the same width: the block split still needs each card's own
// stream rows for its own layers, and the card-to-card hand-off copies rows, not pointers.
static uint64_t nc_superchunk_bytes(int superchunk_tokens, const NcConfig& cfg, int n_gpus) {
    if (superchunk_tokens <= 0) return 0;
    return (uint64_t)superchunk_tokens * nc_superchunk_row_bytes(cfg) * (uint64_t)n_gpus;
}

static uint64_t nc_read_rchar() {
    FILE* f = std::fopen("/proc/self/io", "r");
    if (!f) return 0;
    char line[256];
    uint64_t v = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "rchar:", 6) == 0) {
            v = (uint64_t)std::strtoull(line + 6, nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return v;
}

// One MoE layer's stage pair as recorded, read out at the chunk-end drain: the layer, the card it ran on, the
// plan's own counters (no timer) and the event slot whose pair carries its stage_ms.
struct NcMoeStageRecord {
    int dev = -1;
    int slot = -1;
    int layer = -1;
    int groups = 0;
    int rows = 0;
    int max_g = 0;
    int cold = 0;
    int peer = 0;
    int cpu_groups = 0;
};

struct NcStreamStats {
    bool enabled = nc_stream_stats_level() >= 1;
    bool perf = nc_stream_stats_level() >= 2;
    bool active = false;
    uint64_t rchar_start = 0;
    uint64_t streams_start = 0;
    uint64_t bytes_start = 0;
    double t_start_ms = 0.0;
    uint64_t tokens = 0;
    uint64_t batches = 0;
    uint64_t cold_experts = 0;
    double router_sync_ms = 0.0;
    double cold_read_ms = 0.0;
    double h2d_copy_ms = 0.0;
    double gpu_sync_ms = 0.0;
    double cpu_join_ms = 0.0;
    double promo_ms = 0.0;
    double promo_read_ms = 0.0;
    // --nc-read-ring: the reader's own share of the cold read, and what the engine thread waited for it.
    bool     read_pipe_on = false;
    int      read_pipe_depth = 0;
    int      read_pipe_readers = 0;
    bool     read_pipe_direct = false;
    bool     read_pipe_repack = false;
    double   read_wait_ms = 0.0;
    double   reader_read_ms = 0.0;
    double   reader_repack_ms = 0.0;
    int      read_inflight_max = 0;
    uint64_t short_reads = 0;
    uint64_t pread_fallbacks = 0;
    // Level 2 stage timers: the block spans are read out of the per-card event pairs at the chunk-end drain, so
    // only the sums and the top-5 scratch live here. A block span is the trunk region plus the mixer/norm/wide
    // work queued in the same region, never a GEMM-only time.
    double trunk_ms = 0.0;
    int64_t trunk_blocks = 0;
    std::vector<float> block_span_ms;
    std::vector<int> block_id;
    std::vector<NcMoeStageRecord> moe_stages;
    // Per-call marks: the request window above spans a whole request, so a decode line rebased to it would print
    // cumulative volumes and phase sums once per token. These are recorded at each call's own begin()/mark and
    // only the [nc-decode] line reads them; the [nc-stream] line keeps reading the request accumulators.
    double   call_mark_ms = 0.0;
    uint64_t call_mark_bytes = 0;
    uint64_t call_mark_rchar = 0;
    // The seven phase accumulators as they stood at the call mark, so the decode line prints this call's phases.
    double   call_base_router_sync_ms = 0.0;
    double   call_base_cold_read_ms = 0.0;
    double   call_base_h2d_copy_ms = 0.0;
    double   call_base_gpu_sync_ms = 0.0;
    double   call_base_cpu_join_ms = 0.0;
    double   call_base_promo_ms = 0.0;
    double   call_base_promo_read_ms = 0.0;
    double   call_base_read_wait_ms = 0.0;
    uint64_t call_base_batches = 0;
    // The NcStats counters as they stood at the call mark: both are cumulative over the request, so this call's
    // share is the difference.
    uint64_t base_cpu_expert_misses = 0;
    uint64_t base_lru_promotions = 0;
    uint64_t base_cold_experts = 0;
    // Deltas this call: cpu_expert_misses and lru_promotions against the marks above, cold_experts against the
    // request accumulator. Read by the [nc-decode] line only.
    uint64_t misses_call = 0;
    uint64_t promo_call = 0;
    uint64_t cold_experts_call = 0;
    // D2's denominator: the union of missed experts summed over the layer passes of this call, and how many passes
    // contributed. At T == 1 one pass is one token, so g = union_experts / passes.
    uint64_t union_experts = 0;
    uint64_t union_passes = 0;
    uint64_t miss_tokens = 0;
    // Host gap from the router wait of a layer to the cold read of its first missing expert: neither the read nor
    // the H2D copy (both booked separately) is part of it.
    double   cold_wait_ms = 0.0;

    void begin(const NcStats& s) {
        enabled = nc_stream_stats_level() >= 1;
        perf = nc_stream_stats_level() >= 2;
        active = enabled;
        rchar_start = enabled ? nc_read_rchar() : 0;
        streams_start = s.host_file_streams;
        bytes_start = s.host_file_stream_bytes;
        t_start_ms = enabled ? nc_mono_ms() : 0.0;
        tokens = batches = cold_experts = 0;
        router_sync_ms = cold_read_ms = h2d_copy_ms = gpu_sync_ms = cpu_join_ms = promo_ms = promo_read_ms = 0.0;
        read_wait_ms = reader_read_ms = reader_repack_ms = 0.0;
        read_inflight_max = 0;
        short_reads = pread_fallbacks = 0;
        trunk_ms = 0.0;
        trunk_blocks = 0;
        block_span_ms.clear();
        block_id.clear();
        moe_stages.clear();
        cold_wait_ms = 0.0;
        union_experts = union_passes = miss_tokens = 0;
        misses_call = promo_call = cold_experts_call = 0;
        // The default path stays free of the mark: with the instrument off there is no window to rebase and no
        // second clock read, so begin() costs exactly what it cost before this line existed.
        if (enabled) mark_call(s, rchar_start);
    }

    // Opens one call's window against the request accumulators: every per-call figure is this call's share of the
    // same counters, so nothing has to be reset mid-request and the [nc-stream] totals stay untouched.
    void mark_call(const NcStats& s, uint64_t rchar_now) {
        call_mark_ms = nc_mono_ms();
        call_mark_bytes = s.host_file_stream_bytes;
        call_mark_rchar = rchar_now;
        call_base_router_sync_ms = router_sync_ms;
        call_base_cold_read_ms = cold_read_ms;
        call_base_h2d_copy_ms = h2d_copy_ms;
        call_base_gpu_sync_ms = gpu_sync_ms;
        call_base_cpu_join_ms = cpu_join_ms;
        call_base_promo_ms = promo_ms;
        call_base_promo_read_ms = promo_read_ms;
        call_base_read_wait_ms = read_wait_ms;
        call_base_batches = batches;
        base_cpu_expert_misses = s.cpu_expert_misses;
        base_lru_promotions = s.lru_promotions;
        base_cold_experts = cold_experts;
        cold_experts_call = 0;
        union_experts = union_passes = miss_tokens = 0;
        cold_wait_ms = 0.0;
    }

    // One layer pass counts its whole union of missed experts here. Both count sites call this so the T == 1 packet
    // branch and the T > 1 bucket build can never drift apart. Cold experts of the pass must not be added twice:
    // the packet branch passes its two lists, the grouped branch only the buckets, because its cold list is still
    // empty at that point.
    void count_pass(uint64_t experts, int tokens) {
        union_experts += experts;
        union_passes += 1;
        miss_tokens += (uint64_t)tokens;
    }
};


#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)


// DFlash2 draft allocation seam. Each call reports only what the CUDA runtime established:
// a failed free is Unknown, because nothing here can prove which side of cudaFree the
// allocation ended on, and retrying it could free it twice.
namespace {

void* nc_dflash2_alloc_device(void* ctx, uint64_t bytes, int64_t* runtime_code) {
    (void)ctx;
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, (size_t)bytes);
    if (runtime_code) *runtime_code = (int64_t)e;
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return p;
}

void* nc_dflash2_alloc_host_mapped(void* ctx, uint64_t bytes, int64_t* runtime_code) {
    (void)ctx;
    void* p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, (size_t)bytes, cudaHostAllocMapped);
    if (runtime_code) *runtime_code = (int64_t)e;
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return p;
}

bool nc_dflash2_mapped_device_ptr(void* ctx, void* host_ptr, void** device_ptr) {
    (void)ctx;
    void* alias = nullptr;
    const cudaError_t e = cudaHostGetDevicePointer(&alias, host_ptr, 0);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (alias == nullptr) return false;
    if (device_ptr) *device_ptr = alias;
    return true;
}

Dflash2FreeOutcome nc_dflash2_free_device(void* ctx, void* ptr, uint64_t bytes,
                                          int64_t* runtime_code) {
    (void)ctx;
    (void)bytes;
    const cudaError_t e = cudaFree(ptr);
    if (runtime_code) *runtime_code = (int64_t)e;
    if (e == cudaSuccess) return Dflash2FreeOutcome::Freed;
    (void)cudaGetLastError();
    return Dflash2FreeOutcome::Unknown;
}

Dflash2FreeOutcome nc_dflash2_free_host(void* ctx, void* ptr, uint64_t bytes,
                                        int64_t* runtime_code) {
    (void)ctx;
    (void)bytes;
    const cudaError_t e = cudaFreeHost(ptr);
    if (runtime_code) *runtime_code = (int64_t)e;
    if (e == cudaSuccess) return Dflash2FreeOutcome::Freed;
    (void)cudaGetLastError();
    return Dflash2FreeOutcome::Unknown;
}

bool nc_dflash2_sync_stream(void* ctx, void* stream) {
    (void)ctx;
    const cudaError_t e = cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

int nc_dflash2_current_device(void* ctx, int64_t* runtime_code) {
    (void)ctx;
    int device = -1;
    const cudaError_t e = cudaGetDevice(&device);
    if (runtime_code) *runtime_code = (int64_t)e;
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return device;
}

// The engine-side device seam of the prompt-absorb driver (nc_dflash2_prompt_absorb.hpp). The
// driver owns the ordering and every host-side check; these two callbacks are only the CUDA and
// cuBLAS calls it asks for, on the session's own compute stream.
//
// The taps stay the target's: the driver borrows them through the owner for the duration of the
// slice and the launch reads exactly the rows the slice captured, from row 0 of the ring, which is
// where the target's capture writes.
struct Dflash2PromptAbsorbCtx {
    const Dflash2DraftWeights* weights = nullptr;
    const Dflash2BufferPlan* plan = nullptr;
    const Dflash2SessionWorkspace* ws = nullptr;
    const void* taps = nullptr;
    uint64_t taps_bytes = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
};

bool nc_dflash2_prompt_absorb_sync(void* ctx, std::string& err) {
    const auto* c = static_cast<const Dflash2PromptAbsorbCtx*>(ctx);
    if (c == nullptr || c->stream == nullptr) {
        err = "prompt absorb: no stream to synchronize";
        return false;
    }
    const cudaError_t e = cudaStreamSynchronize(c->stream);
    if (e != cudaSuccess) {
        err = std::string("prompt absorb: stream synchronization failed: ") + cudaGetErrorString(e);
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

bool nc_dflash2_prompt_absorb_launch(void* ctx, const Dflash2AbsorbOptions& opts,
                                    std::string& err) {
    const auto* c = static_cast<const Dflash2PromptAbsorbCtx*>(ctx);
    if (c == nullptr || c->weights == nullptr || c->ws == nullptr) {
        err = "prompt absorb: the launch context is incomplete";
        return false;
    }
    if (c->plan == nullptr || c->taps == nullptr) {
        err = "prompt absorb: the launch context has no plan or no taps";
        return false;
    }
    const Dflash2SessionWorkspace& ws = *c->ws;
    Dflash2AbsorbContext ac;
    ac.cfg = &c->weights->config;
    ac.plan = c->plan;
    ac.weights = c->weights;
    ac.taps = reinterpret_cast<const __nv_bfloat16*>(c->taps);
    ac.taps_bytes = c->taps_bytes;
    ac.fcx = reinterpret_cast<__nv_bfloat16*>(ws.fcx);
    ac.fcx_bytes = ws.fcx_bytes;
    ac.hctx = reinterpret_cast<__nv_bfloat16*>(ws.hctx);
    ac.hctx_bytes = ws.hctx_bytes;
    ac.kv_abs = reinterpret_cast<__nv_bfloat16*>(ws.kv_abs);
    ac.kv_abs_bytes = ws.kv_abs_bytes;
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        ac.k_ring[i] = reinterpret_cast<__nv_bfloat16*>(ws.k_ring[i]);
        ac.k_ring_bytes[i] = ws.k_ring_bytes[i];
        ac.v_ring[i] = reinterpret_cast<__nv_bfloat16*>(ws.v_ring[i]);
        ac.v_ring_bytes[i] = ws.v_ring_bytes[i];
    }
    ac.cublas = c->cublas;
    ac.stream = c->stream;
    std::string launch_err;
    if (!dflash2_absorb_chunk(ac, opts, &launch_err)) {
        err = launch_err.empty() ? std::string("prompt absorb: the absorb launch failed") : launch_err;
        return false;
    }
    return true;
}

Dflash2AllocOps nc_dflash2_session_alloc_ops() {
    Dflash2AllocOps ops;
    ops.alloc_device = &nc_dflash2_alloc_device;
    ops.alloc_host_mapped = &nc_dflash2_alloc_host_mapped;
    ops.mapped_device_ptr = &nc_dflash2_mapped_device_ptr;
    ops.free_device = &nc_dflash2_free_device;
    ops.free_host = &nc_dflash2_free_host;
    ops.sync_stream = &nc_dflash2_sync_stream;
    ops.current_device = &nc_dflash2_current_device;
    ops.ctx = nullptr;
    return ops;
}

} // namespace

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

// A slice nobody placed carries SIZE_MAX, never 0: offset 0 is expert 0's real slice, so a zero default
// would make an unplaced (peer, skip_host_for_vram, or past the host budget) expert read as a valid one.
struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = SIZE_MAX, s1_off = SIZE_MAX, w2_off = SIZE_MAX, s2_off = SIZE_MAX;
    size_t nbytes = 0;
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    std::unique_ptr<uint8_t[]> host_arena;
    size_t host_arena_bytes = 0;
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0; permanently pinned, no host RAM copy)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    uint64_t lru_clock = 0;
    uint64_t heat_rows = 0;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    cudaEvent_t promo_ev = nullptr;

    // The one place the null rule lives. A getter never reads the file: it is called from the shape of the
    // routing plan, so it may not block or allocate. Non-resident experts return nullptr and are served by
    // read_expert_blob, the only file reader at request time.
    bool host_resident(int e) const {
        return host_arena && slices[(size_t)e].w1_off != SIZE_MAX;
    }
    const uint8_t* host_w1_p(int e) const {
        const auto& s = slices[(size_t)e];
        if (!host_arena || s.w1_off == SIZE_MAX) return nullptr;
        return host_arena.get() + s.w1_off;
    }
    const uint8_t* host_w1_s(int e) const {
        const auto& s = slices[(size_t)e];
        if (!host_arena || s.s1_off == SIZE_MAX || s.fmt != ExpertFmt::MXFP4) return nullptr;
        return host_arena.get() + s.s1_off;
    }
    const uint8_t* host_w2_p(int e) const {
        const auto& s = slices[(size_t)e];
        if (!host_arena || s.w2_off == SIZE_MAX) return nullptr;
        return host_arena.get() + s.w2_off;
    }
    const uint8_t* host_w2_s(int e) const {
        const auto& s = slices[(size_t)e];
        if (!host_arena || s.s2_off == SIZE_MAX || s.fmt != ExpertFmt::MXFP4) return nullptr;
        return host_arena.get() + s.s2_off;
    }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const { return d_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcVmmRange idx_vmm;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_TASKS = 64;
    GpuExpertGroup groups[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int SINGLE_D2H_MAX_T = 6;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    void*          d_gdp_wy = nullptr;       // Exact FP32 WY chunked GDP prefill scratch (aliased to d_fp8_deq when large enough)
    size_t         gdp_wy_bytes = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=4 DP4A)
    size_t         act_q8_bytes = 0;
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    // Ping-pong PCIe staging buffers for GPU prefill of cold host-RAM experts (sm_80+, auto-gated by H2D BW).
    // COLD_STAGE_BUFS is the shipped depth and stays the name; COLD_STAGE_BUFS_MAX is the compile-time capacity the
    // ten arrays below are sized for, and cold_stage_depth is the depth the load resolves (default 2, so the ring
    // is indexed, charged and allocated exactly as before unless STRATA_NC_COLD_STAGE_DEPTH raises it).
    static constexpr int COLD_STAGE_BUFS = 2;
    static constexpr int COLD_STAGE_BUFS_MAX = NC_COLD_STAGE_DEPTH_MAX;
    int             cold_stage_depth = COLD_STAGE_BUFS;
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    int             cold_stage_min_t = 512;
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS_MAX] = {};
    // --nc-read-ring: one batch's payload for the inline read, allocated only when the ring owns the cold payload.
    // It is what keeps the request-time off arm and a single-token call off the ring's slot 0.
    uint8_t*        h_cold_inline = nullptr;
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS_MAX] = {};
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS_MAX] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS_MAX] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS_MAX] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS_MAX] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS_MAX] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS_MAX] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS_MAX] = {};
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS_MAX] = {};

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_dflash2_taps = nullptr;  // [Tmax][tap_count][H] bf16, allocated only with capture_dflash2_taps
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    // STRATA_NC_MOE_PARTIALS: this card's table, Tmax * K rows of L floats. Null when the switch is off, on
    // "reserve", or on a card whose blocks are all dense (that card never dispatches an expert layer).
    // The task-row map is Tmax * K int32 and is filled per layer, -1 for every pair no GPU task row serves.
    float*         d_moe_partials = nullptr;

    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    // --superchunk only (null otherwise): the one batch of rebased groups a layer-major expert launch runs at a
    // time, staged into d_moe_inter's chunk*K row budget instead of resizing it to S*K (design 3.3).
    static constexpr int SC_GROUP_BATCH = 256;
    GpuExpertGroup* d_sc_groups = nullptr;
    GpuExpertGroup* h_sc_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    // STRATA_NC_MOE_PARTIALS: this card's task-row map, and the host mirror the emission writes. One per card
    // because each card runs its own MoE layers and refills the map for every layer it dispatches.
    int32_t* d_task_of_pair = nullptr;
    std::vector<int32_t> h_task_of_pair;
    // STRATA_NC_MOE_PARTIALS: this card actually holds the table (it owns a MoE layer) and accumulates into it.
    // False on a card whose blocks are all dense, and false for every card when the switch is off or on "reserve".
    bool moe_partials_on = false;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & H2D task/group packet rings!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    int             task_pkt_cur = 0;
    GpuGroupPacket* d_group_pkt = nullptr;
    GpuGroupPacket* h_group_pkt = nullptr;
    int             group_pkt_cur = 0;
    cudaEvent_t     ev_router = nullptr;

    // --cuda-graph: one executable graph per (block, T, GDP-history, q8) decode / verify segment; keys whose capture
    // failed run eagerly from then on.
    std::unordered_map<uint64_t, cudaGraphExec_t> seg_graphs;
    std::unordered_set<uint64_t> seg_graph_bad;
    // MTP verify rollback descriptors of this GPU's GDP blocks (built on the first rollback)
    NcRollbackDesc* d_rb_desc = nullptr;
    int    n_rb_desc = 0;
    size_t rb_max_bytes = 0;
    // Signature of the buffer pointers d_rb_desc was built from. Each descriptor pairs a restore destination
    // (q_conv .. ssm) with a history source (q_conv_hist .. ssm_hist), so a changed pointer on either side means the
    // block names storage that is gone: it is rebuilt, not reused. The descriptors were built lazily and never
    // checked before, which made an opt-in probe history appearing in a later load the one way to reach freed storage.
    uint64_t rb_desc_sig = 0;
    cudaEvent_t     ev_h2d_groups = nullptr;
    bool            h2d_groups_pending = false;
    // --superchunk: the one pinned group batch h_sc_groups is rewritten into before each expert launch. The
    // event is recorded on the d_sc_groups copy, not on the kernels, so the host can rewrite the staging as
    // soon as the copy has read it; chunk-major guards its own h_groups the same way with ev_h2d_groups.
    cudaEvent_t     ev_sc_groups = nullptr;
    bool            sc_groups_pending = false;
    // Level-2 stage timers (STRATA_NC_STREAM_STATS >= 2). Timing must be enabled, so these cannot reuse the
    // cudaEventDisableTiming events above. 32 span pairs cover the 20 blocks a card holds, 32 stage pairs cover any
    // split of the 28 MoE layers. Both sets are created once at load and read at the chunk-end drain.
    static constexpr int TRUNK_PAIRS = 32;
    static constexpr int MOE_PAIRS   = 32;
    cudaEvent_t     ev_trunk[TRUNK_PAIRS * 2] = {};
    cudaEvent_t     ev_moe[MOE_PAIRS * 2] = {};
    int             trunk_pair_n = 0;
    int             trunk_block[TRUNK_PAIRS] = {};
    bool            trunk_span_open = false;
    int             moe_pair_n = 0;
    int             moe_slot_next = 0;
    // Level-2 DSA and WY stage pairs (STRATA_NC_STREAM_STATS >= 2), sized from this card's own placement so that no
    // --split can outgrow them: two pairs per DSA block (the indexer tile loop, then the MQA call) and one per GDP
    // block (its WY prefill). A pair is reopened once per chunk and read at that chunk's own drain, so the count never
    // scales with the tile loop or with the number of chunks a request runs. Timing must be enabled here, so these
    // cannot reuse the cudaEventDisableTiming events above.
    static constexpr int DSAWY_SLOTS_MAX = 64;
    enum : uint8_t { DSAWY_IDX = 0, DSAWY_MQA = 1, DSAWY_WY = 2 };
    struct DsaWyPair {
        int     layer = -1;
        uint8_t role = DSAWY_IDX;
        bool    opened = false;   // the start record landed
        bool    closed = false;   // both records landed, so the pair may be read
        int     rows = 0;
        int     mi = 0;
        int     mk = 0;
        int     sparse = 0;
    };
    cudaEvent_t ev_dsawy[DSAWY_SLOTS_MAX * 2] = {};
    DsaWyPair   dsawy[DSAWY_SLOTS_MAX];
    int         dsawy_n = 0;
    // STRATA_NC_DSA_PROBE: the opt-in per-call ring of gate 0 item 4, for ONE named global block. Two pairs per tile
    // call separate the score launch from the selection launch, so the size follows the call count: T/IDX_TILE calls
    // per layer per chunk is 256 pairs (512 events) at 8k and 512 pairs (1024 events) at 16k. It is its own
    // allocation, created only when the variable names a block and the level is 2 or more, and it feeds nothing but
    // the [nc-probe] diagnostic lines.
    cudaEvent_t* ev_probe = nullptr;
    int          probe_pairs = 0;
    int          probe_calls = 0;    // calls recorded so far in this chunk
    bool            stage_ev_inited = false;

    // One block span: the pair opens at the top of the block's own body (after the cross-card bridge copy, which
    // is not this block's trunk cost) and closes at the block's last trunk point, before any MoE hand-over, so a
    // dense block records its span too. A pair whose opening record fails is not closed, so the counts cannot drift.
    void trunk_span_begin(int block) {
        if (!stage_ev_inited || trunk_pair_n >= TRUNK_PAIRS) return;
        trunk_block[trunk_pair_n] = block;
        trunk_span_open = (cudaEventRecord(ev_trunk[trunk_pair_n * 2], stream) == cudaSuccess);
    }
    void trunk_span_end() {
        if (!stage_ev_inited || !trunk_span_open) return;
        if (cudaEventRecord(ev_trunk[trunk_pair_n * 2 + 1], stream) == cudaSuccess) ++trunk_pair_n;
        trunk_span_open = false;
    }
    // One MoE layer's stage pair. The slot is assigned at open and the count advances at close, so a pair that was
    // never closed is never read.
    int moe_stage_begin() {
        if (!stage_ev_inited || moe_slot_next >= MOE_PAIRS) return -1;
        const int slot = moe_slot_next;
        if (cudaEventRecord(ev_moe[slot * 2], stream) != cudaSuccess) return -1;
        ++moe_slot_next;
        return slot;
    }
    void moe_stage_end(int slot) {
        if (!stage_ev_inited || slot < 0 || slot >= MOE_PAIRS) return;
        if (cudaEventRecord(ev_moe[slot * 2 + 1], stream) == cudaSuccess) moe_pair_n = std::max(moe_pair_n, slot + 1);
    }
    // The level-2 pair of one block. The slot is this block's fixed position in the placement, so a pair is reopened
    // and overwritten once per chunk and read at the end of its own chunk. A pair whose opening record fails is left
    // unclosed and therefore never read; the drain clears every slot after reading it.
    int dsawy_find(int layer, uint8_t role) const {
        if (layer < 0) return -1;
        for (int s = 0; s < dsawy_n; ++s)
            if (dsawy[s].layer == layer && dsawy[s].role == role) return s;
        return -1;
    }
    void dsawy_begin(int slot, int rows, int mi, int mk, int sparse) {
        if (!stage_ev_inited || slot < 0 || slot >= dsawy_n) return;
        dsawy[slot].rows = rows;
        dsawy[slot].mi = mi;
        dsawy[slot].mk = mk;
        dsawy[slot].sparse = sparse;
        dsawy[slot].closed = false;
        dsawy[slot].opened = (cudaEventRecord(ev_dsawy[slot * 2], stream) == cudaSuccess);
    }
    void dsawy_end(int slot) {
        if (!stage_ev_inited || slot < 0 || slot >= dsawy_n || !dsawy[slot].opened) return;
        dsawy[slot].closed = (cudaEventRecord(ev_dsawy[slot * 2 + 1], stream) == cudaSuccess);
    }
    // A pair that turned out not to be its stage (a WY prefill that fell back to the recurrence) is dropped before
    // anything reads it, so the fallback time is reported as neither WY nor anything else.
    void dsawy_cancel(int slot) {
        if (slot < 0 || slot >= dsawy_n) return;
        dsawy[slot].opened = false;
        dsawy[slot].closed = false;
    }
    // The probe ring: exactly one pair per tile call, reused by the next call once one ring-length of calls has been
    // recorded and read back, so a chunk wider than the ring still reports a floor rather than an overflow.
    void probe_begin(int call) {
        if (ev_probe == nullptr || call < 0 || call >= probe_pairs) return;
        (void)cudaEventRecord(ev_probe[call * 2], stream);
    }
    void probe_end(int call) {
        if (ev_probe == nullptr || call < 0 || call >= probe_pairs) return;
        (void)cudaEventRecord(ev_probe[call * 2 + 1], stream);
    }
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    std::vector<DsaCache*> elastic_dsas;
    int kv_mapped_tokens = 0;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (int i = 0; i < cold_stage_depth; ++i) {
            if (ev_cold_copy[i])    { cudaEventDestroy(ev_cold_copy[i]); ev_cold_copy[i] = nullptr; }
            if (ev_cold_compute[i]) { cudaEventDestroy(ev_cold_compute[i]); ev_cold_compute[i] = nullptr; }
            if (h_cold_stage[i])    { cudaFreeHost(h_cold_stage[i]); h_cold_stage[i] = nullptr; }
            if (i == 0 && h_cold_inline) { (void)cudaFreeHost(h_cold_inline); h_cold_inline = nullptr; }
            if (h_cold_groups[i])   { cudaFreeHost(h_cold_groups[i]); h_cold_groups[i] = nullptr; }
            if (h_cold_tok[i])      { cudaFreeHost(h_cold_tok[i]); h_cold_tok[i] = nullptr; }
            if (h_cold_wt[i])       { cudaFreeHost(h_cold_wt[i]); h_cold_wt[i] = nullptr; }
            d_cold_stage[i] = nullptr; d_cold_groups[i] = nullptr;
            d_cold_tok[i] = nullptr; d_cold_wt[i] = nullptr;
        }
        cold_stage_slots = 0;
        cold_stage_depth = COLD_STAGE_BUFS;
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        d_dflash2_taps = nullptr;
        d_act_q8 = nullptr;
        act_q8_bytes = 0;
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        elastic_dsas.clear();
        kv_mapped_tokens = 0;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        h_task_of_pair.clear();
        free_host(h_sc_groups);
        d_sc_groups = nullptr;
        free_host(h_task_pkt);
        free_host(h_group_pkt);
        free_host(h_router_d2h);
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
            cpu_ring_busy[i] = false;
        }
        for (auto& kv : seg_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        seg_graphs.clear();
        seg_graph_bad.clear();
        if (d_rb_desc) { cudaFree(d_rb_desc); d_rb_desc = nullptr; }
        n_rb_desc = 0;
        rb_max_bytes = 0;
        rb_desc_sig = 0;
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        h2d_groups_pending = false;
        if (ev_sc_groups) { cudaEventDestroy(ev_sc_groups); ev_sc_groups = nullptr; }
        sc_groups_pending = false;
        for (int i = 0; i < TRUNK_PAIRS * 2; ++i) {
            if (ev_trunk[i]) { const cudaError_t e = cudaEventDestroy(ev_trunk[i]); (void)e; ev_trunk[i] = nullptr; }
        }
        for (int i = 0; i < MOE_PAIRS * 2; ++i) {
            if (ev_moe[i]) { const cudaError_t e = cudaEventDestroy(ev_moe[i]); (void)e; ev_moe[i] = nullptr; }
        }
        if (ev_probe) {
            for (int i = 0; i < probe_pairs * 2; ++i)
                if (ev_probe[i]) cudaEventDestroy(ev_probe[i]);
            std::free(ev_probe);
            ev_probe = nullptr;
        }
        probe_pairs = probe_calls = 0;
        for (int i = 0; i < dsawy_n * 2; ++i) {
            if (ev_dsawy[i]) { const cudaError_t e = cudaEventDestroy(ev_dsawy[i]); (void)e; ev_dsawy[i] = nullptr; }
        }
        for (int i = 0; i < dsawy_n; ++i) dsawy[i] = DsaWyPair{};
        dsawy_n = 0;
        trunk_pair_n = moe_pair_n = 0;
        trunk_span_open = false;
        moe_slot_next = 0;
        stage_ev_inited = false;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuGroupPacket* d_group_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;
    GpuGroupPacket* h_group_pkt = nullptr;
    int group_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt); free_host(h_group_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

struct NcEngine::Impl {
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcMmprojEncoder mmproj;
    bool is_gguf = false;
    bool has_mtp_gguf = false;
    // Set when a forward failed after it had begun writing device state and no caller can undo that: a failed
    // expert read leaves the chunk's KV/GDP rows of unknown content. Every later forward refuses with the
    // position, and reset_state() is the one recovery. The flag never trips without --host-experts-gb.
    bool forward_poisoned = false;
    int  forward_poison_pos = 0;
    std::string mtp_gguf_bpref;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;
    MtpWeights mtp;

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    std::vector<float> tok_emb_f32_tmp;
    uint16_t* h_emb_stage = nullptr;       // pinned
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool tap_capture = false;       // NcEngineOpts::capture_dflash2_taps, one GPU (two with dflash2_multi_gpu)
    // Host staging for a tap row coming from a card that is not the ring's card, allocated lazily and
    // only on a path that actually needs it (capture on two cards without peer access between them).
    __nv_bfloat16* h_dflash2_tap_stage = nullptr;
    size_t h_dflash2_tap_stage_bytes = 0;
    // Stream on the head card carrying the cross-device ring writes. Exists only when
    // taps_multi_gpu && n_gpus > 1 (capture on, opt-in given, two cards), and is null otherwise.
    // Its own stream, so the per-chunk join does not serialise copy_stream's MoE LRU promotions.
    cudaStream_t dflash2_tap_ring_stream = nullptr;

    // True when the two devices can talk peer-to-peer in this load (either direction).
    bool p2p_ok_between(int a, int b) const {
        if (a == b) return true;
        for (size_t i = 1; i < gpus.size(); ++i) {
            const int lo = gpus[i - 1].dev_id, hi = gpus[i].dev_id;
            if (((a == lo && b == hi) || (a == hi && b == lo)) && p2p_pair[i]) return true;
        }
        return false;
    }

    // Write one captured tap slot of `rows` rows into the one ring, which lives on the head GPU.
    // src holds the captured read on src_device (its stream is src_stream) with rows packed at
    // src_pitch bytes. Same card: the strided device copy the single-GPU path already used. Another
    // card: peer D2D when that pair has peer access, otherwise pinned host staging. Every route
    // writes the same [row][tap_count][hidden] bytes, so no reader changes with the placement.
    // Restores src_device as the current device, because the caller keeps using its context.
    bool copy_tap_slot_to_ring(int tap_slot, const void* src, int rows, size_t src_pitch,
                               int src_device, cudaStream_t src_stream, std::string& err) {
        const size_t hidden = (size_t)nc_dflash2_tap_hidden_size;
        const size_t width = hidden * 2;
        const size_t ring_pitch = nc_dflash2_tap_row_bytes();
        const int ring_device = gpus.back().dev_id;
        cudaStream_t ring_stream = dflash2_tap_ring_stream;
        uint16_t* ring =
            reinterpret_cast<uint16_t*>(gpus.back().d_dflash2_taps) + (size_t)tap_slot * hidden;
        if (src_device == ring_device) {
            // Same card, so the copy goes on the caller's own stream: it stays ordered behind the
            // block that produced src, exactly as it was before the ring became one shared slot. On
            // one card there is no tap ring stream, and no hand-off below uses it.
            cudaError_t e = cudaMemcpy2DAsync(ring, ring_pitch, src, src_pitch, width, (size_t)rows,
                                              cudaMemcpyDeviceToDevice, src_stream);
            return e == cudaSuccess || tap_copy_error("copy failed", e, err);
        }
        if (ring_stream == nullptr) {
            err = "tap capture: the cross-device ring stream was never created";
            return false;
        }
        // Cross-device, and waited on the host, both ways round: the rows must be complete before the
        // other card reads them, and this card must not rewrite its capture buffer before that copy
        // has read it. One slot is 30 KB, so the cost is two stalls per copied block - the price of a
        // path whose ordering is visible in the code and needs no cross-device event to be exercised.
        cudaError_t e = cudaStreamSynchronize(src_stream);
        if (e != cudaSuccess) return tap_copy_error("source stream sync failed", e, err);
        if (p2p_ok_between(src_device, ring_device)) {
            e = cudaSetDevice(ring_device);
            if (e != cudaSuccess) return tap_copy_error("ring device switch failed", e, err);
            // Row by row: HIP has no peer form of the pitched copy, and a ring slot's rows are
            // ring_pitch apart while the source rows are packed.
            for (int r = 0; r < rows; ++r) {
                e = cudaMemcpyPeerAsync(ring + (size_t)r * (ring_pitch / 2), ring_device,
                                        static_cast<const uint8_t*>(src) + (size_t)r * src_pitch,
                                        src_device, width, ring_stream);
                if (e != cudaSuccess) {
                    (void)cudaSetDevice(src_device);
                    return tap_copy_error("peer copy failed", e, err);
                }
            }
            e = cudaStreamSynchronize(ring_stream);
            (void)cudaSetDevice(src_device);
            if (e != cudaSuccess) return tap_copy_error("peer copy wait failed", e, err);
            return true;
        }
        // No peer access: stage the slot through pinned host memory, the same route the wide-stream
        // bridge takes. The host has to wait for both cards here - the source rows to read them and
        // the ring stream to reuse the one shared staging buffer - so this path is the slow one and
        // exists only so a pair without peer access still works.
        const size_t need = (size_t)rows * width;
        if (h_dflash2_tap_stage_bytes < need) {
            // The buffer being replaced may still be read by an H2D write queued for an earlier slot,
            // and those run on the ring stream, so it is drained BEFORE the free: growing the buffer
            // must not be able to free memory that is still in flight.
            e = cudaSetDevice(ring_device);
            if (e != cudaSuccess) return tap_copy_error("ring device switch failed", e, err);
            e = cudaStreamSynchronize(ring_stream);
            if (e != cudaSuccess) {
                (void)cudaSetDevice(src_device);
                return tap_copy_error("ring stream sync failed", e, err);
            }
            if (h_dflash2_tap_stage) (void)cudaFreeHost(h_dflash2_tap_stage);
            h_dflash2_tap_stage = nullptr;
            h_dflash2_tap_stage_bytes = 0;
            e = cudaMallocHost(&h_dflash2_tap_stage, need);
            if (e != cudaSuccess) {
                (void)cudaSetDevice(src_device);
                return tap_copy_error("staging allocation failed", e, err);
            }
            h_dflash2_tap_stage_bytes = need;
        }
        // This route reads through the host, so the source rows are already complete (waited on above).
        // The one shared staging buffer may still be read by a write queued for an earlier slot, and
        // that write runs on the ring stream, so the ring stream is waited on before the host refills it.
        e = cudaSetDevice(ring_device);
        if (e != cudaSuccess) return tap_copy_error("ring device switch failed", e, err);
        e = cudaStreamSynchronize(ring_stream);
        if (e != cudaSuccess) {
            (void)cudaSetDevice(src_device);
            return tap_copy_error("ring stream sync failed", e, err);
        }
        e = cudaSetDevice(src_device);
        if (e != cudaSuccess) return tap_copy_error("source device switch failed", e, err);
        for (int r = 0; r < rows; ++r) {
            e = cudaMemcpy(h_dflash2_tap_stage + (size_t)r * hidden,
                           static_cast<const uint8_t*>(src) + (size_t)r * src_pitch, width,
                           cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) return tap_copy_error("staged read failed", e, err);
        }
        e = cudaSetDevice(ring_device);
        if (e != cudaSuccess) return tap_copy_error("ring device switch failed", e, err);
        for (int r = 0; r < rows; ++r) {
            e = cudaMemcpyAsync(ring + (size_t)r * (ring_pitch / 2),
                                h_dflash2_tap_stage + (size_t)r * hidden, width,
                                cudaMemcpyHostToDevice, ring_stream);
            if (e != cudaSuccess) {
                (void)cudaSetDevice(src_device);
                return tap_copy_error("staged write failed", e, err);
            }
        }
        (void)cudaSetDevice(src_device);
        return true;
    }

    // NC_CUDA_CHECK writes a file:line message into a local named err, which this member has no such
    // local for, so the copy helper keeps its own message shape.
    bool tap_copy_error(const char* what, cudaError_t e, std::string& err) {
        err = std::string("tap capture: ") + what + ": " + cudaGetErrorString(e);
        (void)cudaGetLastError();
        return false;
    }

    // Frees the ring stream and the host staging the cross-device capture path uses. The stream goes
    // first: the staged route queues async host-to-device writes that read the staging buffer, so freeing
    // it while those are in flight is the one order this must not take. No-op on a one-card or no-capture
    // load, where neither exists.
    void release_tap_staging() {
        if (dflash2_tap_ring_stream) {
            if (!gpus.empty()) (void)cudaSetDevice(gpus.back().dev_id);
            (void)cudaStreamSynchronize(dflash2_tap_ring_stream);
            (void)cudaStreamDestroy(dflash2_tap_ring_stream);
            dflash2_tap_ring_stream = nullptr;
        }
        if (h_dflash2_tap_stage) { (void)cudaFreeHost(h_dflash2_tap_stage); h_dflash2_tap_stage = nullptr; }
        h_dflash2_tap_stage_bytes = 0;
        (void)cudaGetLastError();
    }
    std::unique_ptr<Dflash2DraftWeights> dflash2;  // optional native draft weights (non-empty dflash2_dir)
    // Optional draft buffer session: one plan, one owner, one acquisition, ring Empty. Held
    // behind unique_ptr because the alloc adapter's hooks carry its own address, so the
    // object must never move. A parked session stays here until a release is verified.
    std::unique_ptr<Dflash2DraftSession> dflash2_session;
    // Arm the GDP history write path. Only step_mtp_impl sets it today, and only around its trunk verify pass: the
    // record gate in run_gdp_mixer is record_gdp_hist && T <= 6 && ssm_hist != nullptr, so every forward outside that
    // bracket keeps the state-only path. The opt-in probe (opts_.dflash2_draft_probe) allocates the four 6-row
    // histories without arming drafting, and must follow the same rule when its verify bracket is wired: set it true
    // immediately before the probe's single verify forward and false immediately after, on every exit path. Nothing
    // sets it from the probe yet; the draft-step callback contract decides where that bracket starts and ends.
    bool record_gdp_hist = false;
    bool seg_graphs_on = false;     // --cuda-graph / STRATA_NC_CUDA_GRAPH
    bool capturing = false;         // a segment is being captured on the current GPU's stream
    bool defer_final_sync = false;  // MTP verify: forward_tokens leaves the last stream sync to the caller

    // Run `body` (work enqueued on g.stream only, no host waits) as a CUDA graph keyed by `key`: captured on first
    // use, replayed after. A capture that fails (an op that cannot be captured) marks the key and runs eagerly.
    // False only when a graph launch fails: the segment did not run and the caller must stop.
    template <class F>
    bool run_segment(GpuCtx& g, uint64_t key, F&& body, std::string& err) {
        auto it = g.seg_graphs.find(key);
        if (it == g.seg_graphs.end()) {
            if (g.seg_graph_bad.count(key)) { body(); return true; }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cudaError_t e = cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal);
            if (e == cudaSuccess) {
                capturing = true;
                body();
                capturing = false;
                e = cudaStreamEndCapture(g.stream, &graph);
            }
            if (e == cudaSuccess && graph != nullptr) e = cudaGraphInstantiateWithFlags(&exec, graph, 0);   // CUDA 11.8+
            if (graph) cudaGraphDestroy(graph);
            if (e != cudaSuccess || exec == nullptr) {
                cudaGetLastError();
                if (exec) cudaGraphExecDestroy(exec);
                g.seg_graph_bad.insert(key);
                std::fprintf(stderr, "[nc] --cuda-graph: segment %llx not capturable (%s), runs without a graph\n",
                             (unsigned long long)key, cudaGetErrorString(e));
                body();
                return true;
            }
            it = g.seg_graphs.emplace(key, exec).first;
        }
        const cudaError_t le = cudaGraphLaunch(it->second, g.stream);
        if (le != cudaSuccess) {
            err = std::string("--cuda-graph: segment launch failed: ") + cudaGetErrorString(le);
            return false;
        }
        return true;
    }
    std::vector<float> h_spec_logits;      // one verify row of logits for MTP speculative sampling
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int kquant_expert_count = 0;
    int sk_expert_count = 0;
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        uint32_t nl = 0, ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&ne), 4);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0 || (int)nl != n_layers || (int)ne != n_exp) return false;
        out.resize((size_t)n_layers * n_exp);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(uint64_t)));
        return (bool)f;
    }

    static void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data) {
        if (path.empty() || data.size() != (size_t)n_layers * n_exp) return;
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            uint32_t nl = (uint32_t)n_layers, ne = (uint32_t)n_exp;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            f.write(reinterpret_cast<const char*>(&ne), 4);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    struct GdpLayerSnap {
        std::vector<uint8_t> q_conv;
        std::vector<uint8_t> k_conv;
        std::vector<uint8_t> v_conv;
        std::vector<uint8_t> ssm;
    };
    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::vector<GdpLayerSnap> gdp;
        std::vector<uint16_t> saved_last_h;
    };
    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            const size_t off_b = g.elastic_moe_off[i];
            const int max_sl = g.elastic_moe_max_slots[i];
            const size_t eb_tot = mp->eb.total();
            int new_sl = 0;
            if (mapped_b > off_b && eb_tot > 0) {
                new_sl = (int)std::min<uint64_t>((uint64_t)max_sl, (mapped_b - off_b) / eb_tot);
            }
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    static uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) return 0;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  NcStats* stats, std::string& err) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const int64_t ck = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t ci = kv_chunks_for_bytes(tokens, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16), gran);
        auto take_fn = [&]() -> uint64_t {
            uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
            if (h != 0) return h;
            return stats ? borrow_expert_chunk(g, *stats) : 0;
        };
        if (!dc.k_vmm.map_range(0, ck, take_fn) ||
            !dc.v_vmm.map_range(0, cv, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
    }

    bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts, std::string& err) {
        dc.kv_type = opts.kv_type;
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        if (!opts.elastic) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg.dsa_head_dim, err))) return false;
            return true;
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * cfg.dsa_head_dim * 2)) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<__nv_bfloat16*>(dc.idx_vmm.base());
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, nullptr, err)) return false;
        g.elastic_dsas.push_back(&dc);
        g.kv_mapped_tokens = std::max(g.kv_mapped_tokens, init_tok);
        return true;
    }

    static void drain_elastic_gpu(GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->promo_in_flight) {
                for (int pi = 0; pi < mp->promo_count; ++pi) {
                    const int c = mp->promo_cands[pi];
                    const int sl = mp->promo_slots[pi];
                    if (sl >= 0 && sl < mp->vram_slots && c >= 0 && c < (int)mp->expert_to_slot.size()) {
                        mp->expert_to_slot[(size_t)c] = sl;
                        mp->slot_to_expert[(size_t)sl] = c;
                        mp->slot_last_use[(size_t)sl] = ++mp->lru_clock;
                    }
                }
                mp->promo_in_flight = false;
                mp->promo_count = 0;
            }
        }
    }

    bool ensure_kv_mapped(int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
        if (!opts.elastic) return true;
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || target <= g.kv_mapped_tokens) continue;
            drain_elastic_gpu(g);
            for (DsaCache* dc : g.elastic_dsas) {
                if (!map_dsa_to_tokens(g, *dc, cfg, target, &stats, err)) return false;
            }
            g.kv_mapped_tokens = target;
        }
        return true;
    }

    void shrink_kv_to_init(const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic) return;
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        bool any_shrunk = false;
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || g.kv_mapped_tokens <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(g);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
                        uint64_t h = r.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, kv_row_b);
                shrink_one(dc->v_vmm, kv_row_b);
                shrink_one(dc->idx_vmm, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
            }
            g.kv_mapped_tokens = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            if ((int)prefix_kv.kv_tokens.size() > init_tok) prefix_kv.kv_tokens.resize((size_t)init_tok);
            if ((int)prefix_kv.mtp_kv_tokens.size() > init_tok) prefix_kv.mtp_kv_tokens.resize((size_t)init_tok);
            checkpoints.erase(
                std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > init_tok || c.mtp_pos > init_tok;
                }),
                checkpoints.end());
        }
    }

    static constexpr size_t kMaxCheckpoints = 4;
    std::vector<PrefixCheckpoint> checkpoints;
    NcPrefixKvTracker prefix_kv;
    std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
    size_t suffix_synced_len = 0;
    double mtp_accept_ema = 0.70;
    int mtp_eff_depth = 3;
    int mtp_cooldown = 0;

    void sync_suffix_and_append(const std::vector<int>& committed, int pending_token) {
        if (!suffix_drafter) return;
        if (committed.size() < suffix_synced_len) {
            suffix_drafter->reset();
            suffix_synced_len = 0;
        }
        for (size_t i = suffix_synced_len; i < committed.size(); ++i) {
            if (committed[i] >= 0) suffix_drafter->append((int32_t)committed[i]);
        }
        suffix_synced_len = committed.size();
        if (pending_token >= 0) {
            suffix_drafter->append((int32_t)pending_token);
            suffix_synced_len += 1;
        }
    }

    bool stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16) {
        Dflash2EmbeddingSource src;
        src.raw = tok_emb_raw.get();
        src.row_bytes = tok_emb_row_bytes;
        src.vocab_size = V;
        src.hidden_size = H;
        src.qtype = tok_emb_qtype;
        for (int t = 0; t < T; ++t) {
            if (!dflash2_gather_embedding_row(src, ids[t], dst_bf16 + (size_t)t * H,
                                              tok_emb_f32_tmp))
                return false;
        }
        return true;
    }

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    PeerCtx peer;
    bool peer_direct_signal = false;
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;
    // The routed k of each gpu_buckets entry, so a task row can name the pair (row, k) it serves. Only filled when the
    // partial table is on; the buckets themselves are untouched.
    std::vector<std::vector<int32_t>> gpu_bucket_ks;
    // The same for cpu_buckets: a staged expert's rows also need the routed k of their pair.
    std::vector<std::vector<int32_t>> cpu_bucket_ks;
    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    ~Impl() = default;

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            if (find_qscale_tensor(weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }
        if (hot_counts) {
            std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(mxfp4_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy! --host-experts-gb is GGUF only (load()
        // refuses it for a safetensors checkpoint), so this loader keeps its sizing and ordering untouched; the
        // excluded slices carry the same SIZE_MAX sentinel as the GGUF loader's, which host_resident() reads.
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = SIZE_MAX;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }


    // ---- Native GGUF loaders (weights kept quantized in VRAM) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (qt == NcQuantType::BF16) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {bpref + ".attn_q.weight", q_dim},
            {bpref + ".attn_k.weight", kv_dim},
            {bpref + ".attn_v.weight", kv_dim},
            {bpref + ".indexer.attn_k.weight", idx_k_dim},
            {bpref + ".indexer.proj.weight", idx_w_dim},
        };
        if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
        }
        if ((wide_shortcut || cfg.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut);
    }

    // --host-experts-gb / --host-total-gb: one counter for every host expert arena of the load, and (when a
    // total cap is set) one ledger for every host allocation of the process. The loader is the only writer of
    // the arena counter (it calls absorb once per MoE layer it places); the caller that sums host_arena_bytes
    // for the existing report never touches it, so no byte is counted twice and no caller recomputes a total.
    // The total ledger is charged at each host allocation site before the allocation, and the arena cap is
    // derived from what the non-arena charges leave, so the planned total can never exceed the total cap.
    struct NcHostBudget {
        bool     set = false;              // either flag given and > 0
        bool     experts_set = false;      // --host-experts-gb given and > 0
        bool     total_set = false;        // --host-total-gb given and > 0
        bool     binding_total = false;    // the derived arena cap (not the explicit one) is the smaller
        uint64_t cap_b = 0, used_b = 0;    // effective arena cap (min of both) and arena bytes absorbed
        uint64_t total_cap_b = 0, total_used_b = 0;   // total host cap and planned host bytes (non-arena + arena)
        uint64_t non_arena_b = 0;          // planned non-arena host bytes at the planning point
        uint64_t host_only_experts = 0, host_only_resident = 0;
        uint64_t vram_copy_experts = 0, vram_copy_resident = 0;
        uint64_t host_only_resident_bytes = 0, vram_copy_resident_bytes = 0;
        uint64_t streamed_experts = 0, streamed_b = 0;
        int      layers_applied = 0;
        uint64_t remaining() const {
            uint64_t r = UINT64_MAX;
            if (experts_set) r = cap_b > used_b ? cap_b - used_b : 0;
            if (total_set) {
                const uint64_t tr = total_cap_b > total_used_b ? total_cap_b - total_used_b : 0;
                r = r < tr ? r : tr;
            }
            return r;
        }
        // Charge one host allocation against the total ledger; refuses before the allocation when it would
        // push the planned total past the cap. Without a total cap the charge only keeps the figure for the
        // report, so the unset path allocates and behaves exactly as before.
        bool charge(uint64_t bytes, const char* what, std::string& err) {
            if (total_set && (total_used_b > total_cap_b || bytes > total_cap_b - total_used_b)) {
                err = nc_host_total_exceeded_error(total_cap_b, total_used_b, bytes, what);
                return false;
            }
            total_used_b += bytes;
            return true;
        }
        void absorb(const NcHostArenaLayout& lay) {
            used_b += lay.arena_bytes;
            total_used_b += lay.arena_bytes;
            host_only_experts        += (uint64_t)lay.needed_host_only;
            host_only_resident       += (uint64_t)lay.resident_host_only;
            host_only_resident_bytes += lay.resident_host_only_bytes;
            vram_copy_experts        += (uint64_t)lay.needed_vram_copy;
            vram_copy_resident       += (uint64_t)lay.resident_vram_copy;
            vram_copy_resident_bytes += lay.resident_vram_copy_bytes;
            streamed_experts         += (uint64_t)lay.streamed_host_only();
            streamed_b               += lay.streamed_host_only_bytes();
            layers_applied           += 1;
        }
    };
    NcHostBudget host_budget;
    // --nc-read-ring: one pipeline for the whole load (one ring, one stager, W readers). It hangs off Impl and the
    // dispatch plan carries only the per-layer decision as plain data, so the plan stays copyable.
    std::unique_ptr<NcReadPipeline> read_pipeline;
    int  read_pipeline_slots = 0;
    bool read_pipeline_wanted = false;
    // STRATA_NC_MXFP4_FIXED_TRIP: resolved once per forward, beside read_pipeline_wanted and for the same reason
    // (plan 5.2.1). A function-static here would freeze the arm at the first call and make a same-boot on/off
    // pair silently measure 1.00x; per forward is the unit a measurement leg switches on.
    bool mxfp4_fixed_trip = false;
    std::string read_pipeline_reason;   // last fall-through reason, printed once
    std::vector<NcColdBatch> cold_batches;   // engine-thread scratch, reused per layer
    std::vector<int> read_pipeline_serv;     // per card: its index in the pipeline's device table, -1 = not served
    uint64_t read_short_base = 0;            // pipeline counters are load-lifetime; the request reports the delta
    uint64_t read_fallback_base = 0;
    // Request-time counters live on NcEngine; Impl keeps the address so read_expert_blob needs no extra
    // parameter and the loader (which passes count_stats=false) needs no access to them at all.
    NcStats* req_stats = nullptr;
    NcStreamStats stream_stats;
    // --superchunk: S as resolved at load (0 = off) and sub = the resolved chunk. The one reason string holds the
    // last fall-through cause so a repeated request cannot flood the log with the same line.
    int sc_tokens = 0;
    std::string sc_reason;
    // Rows one expert launch may carry: d_moe_inter stays chunk*K * I bytes, so a layer-major visit has to run
    // its S*K rows in batches of at most this many (design 3.3). Set at load beside sc_tokens.
    int sc_row_cap = 0;
    // Entries the pinned cold-staging token/weight/group tables hold (chunk*K), the second bound a streamed batch
    // obeys. Set beside the cold stage allocation.
    int sc_cold_rows = 0;

    void print_stream_stats(int chunk_tokens, double chunk_wall_ms, const NcStats& st) {
        NcStreamStats& s = stream_stats;
        const uint64_t read_bytes = st.host_file_stream_bytes >= s.bytes_start ? st.host_file_stream_bytes - s.bytes_start : 0;
        const uint64_t streams = st.host_file_streams >= s.streams_start ? st.host_file_streams - s.streams_start : 0;
        const uint64_t rchar_now = nc_read_rchar();
        const uint64_t rchar_delta = rchar_now >= s.rchar_start ? rchar_now - s.rchar_start : 0;
        const double wall_ms = nc_mono_ms() - s.t_start_ms;
        const double active_read_ms = s.cold_read_ms + s.promo_read_ms;
        const double mib = (double)read_bytes / 1048576.0;
        const double vol = s.tokens > 0 ? mib / (double)s.tokens : 0.0;
        const double wall_equiv = wall_ms > 1e-9 ? mib * 1000.0 / wall_ms : 0.0;
        const double active_mibps = active_read_ms > 1e-9 ? mib * 1000.0 / active_read_ms : 0.0;
        const double share = wall_ms > 1e-9 ? active_read_ms * 100.0 / wall_ms : 0.0;
        std::fprintf(stderr,
                     "[nc-stream] chunk_tokens=%d req_tokens=%llu chunk_wall_ms=%.3f batches=%llu streamed_experts=%llu "
                     "cold_experts=%llu read_bytes=%llu rchar_delta=%llu active_read_ms=%.3f wall_ms=%.3f "
                     "volume_MiB_per_token=%.4f wall_equiv_MiBps=%.2f active_MiBps=%.2f read_share_pct=%.2f "
                     "router_sync_ms=%.3f cold_read_ms=%.3f h2d_copy_ms=%.3f gpu_sync_ms=%.3f cpu_join_ms=%.3f "
                     "promo_ms=%.3f promo_read_ms=%.3f read_pipe_on=%d ring_depth=%d ring_readers=%d "
                     "ring_direct=%d ring_repack=%d read_wait_ms=%.3f reader_read_ms=%.3f "
                     "reader_repack_ms=%.3f read_inflight_max=%d short_reads=%llu pread_fallbacks=%llu\n",
                     chunk_tokens, (unsigned long long)s.tokens, chunk_wall_ms, (unsigned long long)s.batches,
                     (unsigned long long)streams, (unsigned long long)s.cold_experts,
                     (unsigned long long)read_bytes, (unsigned long long)rchar_delta,
                     active_read_ms, wall_ms, vol, wall_equiv, active_mibps, share,
                     s.router_sync_ms, s.cold_read_ms, s.h2d_copy_ms, s.gpu_sync_ms, s.cpu_join_ms,
                     s.promo_ms, s.promo_read_ms,
                     s.read_pipe_on ? 1 : 0, s.read_pipe_depth, s.read_pipe_readers,
                     s.read_pipe_direct ? 1 : 0, s.read_pipe_repack ? 1 : 0,
                     s.read_wait_ms, s.reader_read_ms, s.reader_repack_ms, s.read_inflight_max,
                     (unsigned long long)s.short_reads, (unsigned long long)s.pread_fallbacks);
        // STRATA_NC_STREAM_STATS_DECODE: one line per call, every volume and every phase a delta against the call
        // mark, so a decode step reports its own numbers instead of the request's running totals. It prints for a
        // single-token call and for a verify pass (T > 1), because g only exists where a pass carries several
        // tokens; a prefill chunk adds no line beyond the [nc-stream] one.
        if ((chunk_tokens == 1 || chunk_tokens <= nc_verify_legacy_rows) && nc_stream_stats_decode()) {
            const uint64_t call_bytes = st.host_file_stream_bytes >= s.call_mark_bytes
                                        ? st.host_file_stream_bytes - s.call_mark_bytes : 0;
            const uint64_t rchar_now = nc_read_rchar();
            const uint64_t call_rchar = rchar_now >= s.call_mark_rchar ? rchar_now - s.call_mark_rchar : 0;
            s.misses_call = st.cpu_expert_misses >= s.base_cpu_expert_misses
                            ? st.cpu_expert_misses - s.base_cpu_expert_misses : 0;
            s.promo_call = st.lru_promotions >= s.base_lru_promotions
                           ? st.lru_promotions - s.base_lru_promotions : 0;
            s.cold_experts_call = s.cold_experts >= s.base_cold_experts
                                  ? s.cold_experts - s.base_cold_experts : 0;
            const uint64_t misses = s.misses_call;
            const uint64_t promos = s.promo_call;
            const double call_wall = nc_mono_ms() - s.call_mark_ms;
            const double call_mib = (double)call_bytes / 1048576.0;
            // misses counts every token of every pass, so a pass's own miss count is misses / miss_tokens: that
            // is the design's "missed experts of one token", and g = (union per pass) / (one token's misses).
            const double miss_per_token_pass = s.miss_tokens > 0 ? (double)misses / (double)s.miss_tokens : 0.0;
            const double union_per_pass = s.union_passes > 0
                                          ? (double)s.union_experts / (double)s.union_passes : 0.0;
            const double g = s.union_passes > 0 && s.miss_tokens > 0 && misses > 0
                             ? union_per_pass / miss_per_token_pass : 0.0;
            const double miss_per_token = chunk_tokens > 0 ? (double)misses / (double)chunk_tokens : 0.0;
            std::fprintf(stderr,
                         "[nc-decode] call_tokens=%d call_wall_ms=%.3f misses=%llu misses_per_token=%.3f "
                         "promotions=%llu cold_experts=%llu volume_MiB=%.4f volume_MiB_per_token=%.4f "
                         "rchar_delta=%llu union_experts=%llu union_passes=%llu miss_tokens=%llu "
                         "union_per_pass=%.3f misses_per_pass_token=%.3f g=%.4f router_sync_ms=%.3f cold_read_ms=%.3f h2d_copy_ms=%.3f "
                         "gpu_sync_ms=%.3f cpu_join_ms=%.3f promo_ms=%.3f promo_read_ms=%.3f "
                         "cold_wait_ms=%.3f read_wait_ms=%.3f batches=%llu\n",
                         chunk_tokens, call_wall, (unsigned long long)misses, miss_per_token,
                         (unsigned long long)promos, (unsigned long long)s.cold_experts_call,
                         call_mib, chunk_tokens > 0 ? call_mib / (double)chunk_tokens : 0.0,
                         (unsigned long long)call_rchar, (unsigned long long)s.union_experts,
                         (unsigned long long)s.union_passes, (unsigned long long)s.miss_tokens,
                         union_per_pass, miss_per_token_pass, g,
                         s.router_sync_ms - s.call_base_router_sync_ms,
                         s.cold_read_ms - s.call_base_cold_read_ms,
                         s.h2d_copy_ms - s.call_base_h2d_copy_ms,
                         s.gpu_sync_ms - s.call_base_gpu_sync_ms,
                         s.cpu_join_ms - s.call_base_cpu_join_ms,
                         s.promo_ms - s.call_base_promo_ms,
                         s.promo_read_ms - s.call_base_promo_read_ms,
                         s.cold_wait_ms, s.read_wait_ms - s.call_base_read_wait_ms,
                         (unsigned long long)(s.batches - s.call_base_batches));
        }
        std::fflush(stderr);
    }

    // Level 2 read-out: one drain per card, then the [nc-trunk] and [nc-moe] lines. The drain is the only
    // synchronisation level 2 adds, and its measured cost is printed so it is never hidden. Event reads are
    // device-context operations and the current device here is the last card only, so each card is set first.
    void print_stage_stats() {
        if (!stream_stats.perf) return;
        NcStreamStats& s = stream_stats;
        // STRATA_NC_DSA_PROBE: one number per tile call of the named block, for the layer whose idx_ms was large
        // enough to act on without saying which of its two launches dominates. It is a diagnostic, so it prints its
        // own prefix and never touches idx_ms.
        for (auto& g : gpus) {
            if (g.ev_probe == nullptr || !g.stage_ev_inited || cudaSetDevice(g.dev_id) != cudaSuccess) continue;
            const double t_probe = nc_mono_ms();
            if (cudaStreamSynchronize(g.stream) == cudaSuccess) {
                const int n = g.probe_calls;
                double sum_ms = 0.0, max_ms = 0.0;
                int read = 0;
                for (int c = 0; c < n; ++c) {
                    float ms = -1.0f;
                    if (cudaEventElapsedTime(&ms, g.ev_probe[c * 2], g.ev_probe[c * 2 + 1]) != cudaSuccess) continue;
                    sum_ms += (double)ms;
                    if ((double)ms > max_ms) max_ms = (double)ms;
                    ++read;
                }
                std::fprintf(stderr, "[nc-probe] kind=TILECALL card=%d block=%d calls=%d mean_ms=%.4f max_ms=%.4f "
                                     "read_ms=%.3f\n",
                             g.dev_id, nc_dsa_probe_block(), read, read > 0 ? sum_ms / (double)read : 0.0, max_ms,
                             nc_mono_ms() - t_probe);
            }
            g.probe_calls = 0;
        }
        for (auto& g : gpus) {
            if (!g.stage_ev_inited) continue;
            if (cudaSetDevice(g.dev_id) != cudaSuccess) continue;
            const double t_drain = nc_mono_ms();
            const cudaError_t se = cudaStreamSynchronize(g.stream);
            const double drain_ms = nc_mono_ms() - t_drain;
            if (se != cudaSuccess) {
                std::fprintf(stderr, "[nc-trunk] kind=DRAIN_FAIL card=%d drain_ms=%.3f err=%s\n",
                             g.dev_id, drain_ms, cudaGetErrorString(se));
                std::fflush(stderr);
                continue;
            }
            // The DSA and WY pairs ride in this same per-card drain, so level 2 still adds one synchronisation per
            // card per chunk and drain_ms is printed once. The pairs are keyed by block, so reading them at each
            // chunk's end is what keeps a multi-chunk request from reporting only its last chunk.
            // One [nc-dsa] line per DSA block and one [nc-wy] per GDP block that actually ran WY, so the count of
            // these lines against [nc-trunk]'s blocks= is what makes a block with no pair visible.
            auto pair_ms = [&](int slot, float& out) {
                if (slot < 0 || slot >= g.dsawy_n || !g.dsawy[slot].closed) return false;
                return cudaEventElapsedTime(&out, g.ev_dsawy[slot * 2], g.ev_dsawy[slot * 2 + 1]) == cudaSuccess;
            };
            for (int p = 0; p < g.dsawy_n; ++p) {
                const GpuCtx::DsaWyPair& pr = g.dsawy[p];
                float wy_ms = 0.0f;
                if (pr.role == GpuCtx::DSAWY_WY) {
                    if (pair_ms(p, wy_ms) && pr.rows > 0)   // rows==0 is a block that fell back, not a WY cost
                        std::fprintf(stderr, "[nc-wy] kind=WY card=%d layer=%d rows=%d wy_ms=%.3f\n",
                                     g.dev_id, pr.layer, pr.rows, (double)wy_ms);
                    continue;
                }
                // One line per DSA block: pair A is the layer's whole indexer tile loop, pair B its MQA call. A dense
                // layer has no pair A, so idx_ms reads "n/a" instead of 0.000 and the two modes are never averaged.
                if (pr.role != GpuCtx::DSAWY_MQA) continue;
                const int idx_slot = g.dsawy_find(pr.layer, GpuCtx::DSAWY_IDX);
                float idx_ms = 0.0f, mqa_ms = 0.0f;
                char idx_text[32];
                if (pair_ms(idx_slot, idx_ms)) std::snprintf(idx_text, sizeof(idx_text), "%.3f", (double)idx_ms);
                else std::snprintf(idx_text, sizeof(idx_text), "n/a");
                (void)pair_ms(p, mqa_ms);
                std::fprintf(stderr, "[nc-dsa] kind=DSA card=%d layer=%d rows=%d mi=%d mk=%d sparse=%d "
                                     "idx_ms=%s mqa_ms=%.3f\n",
                             g.dev_id, pr.layer, pr.rows, pr.mi, pr.mk, pr.sparse, idx_text, (double)mqa_ms);
            }
            // Zero the pair state for the next chunk: the same slots serve it, so an unread pair must not survive.
            // A block whose pair never opened is what keeps its [nc-dsa]/[nc-wy] line absent, never a silent zero.
            for (int p = 0; p < g.dsawy_n; ++p) { g.dsawy[p].opened = false; g.dsawy[p].closed = false; }
            std::vector<float> spans;
            std::vector<int> ids;
            spans.reserve((size_t)g.trunk_pair_n);
            ids.reserve((size_t)g.trunk_pair_n);
            double card_trunk_ms = 0.0;
            for (int i = 0; i < g.trunk_pair_n; ++i) {
                float ms = -1.0f;
                if (cudaEventElapsedTime(&ms, g.ev_trunk[i * 2], g.ev_trunk[i * 2 + 1]) != cudaSuccess) continue;
                card_trunk_ms += (double)ms;
                spans.push_back(ms);
                ids.push_back(g.trunk_block[i]);
                s.block_span_ms.push_back(ms);
                s.block_id.push_back(g.trunk_block[i]);
            }
            s.trunk_ms += card_trunk_ms;
            s.trunk_blocks += (int64_t)spans.size();
            // The five slowest blocks of this chunk, so one slow block is visible without a profiler.
            std::string top5;
            {
                std::vector<size_t> order(spans.size());
                std::iota(order.begin(), order.end(), 0u);
                const size_t keep = std::min<size_t>(5u, order.size());
                std::partial_sort(order.begin(), order.begin() + (long)keep, order.end(),
                                  [&spans](size_t a, size_t b) { return spans[a] > spans[b]; });
                char tok[64];
                for (size_t k = 0; k < keep; ++k) {
                    std::snprintf(tok, sizeof(tok), "%s%d:%.3f", k ? ";" : "", ids[order[k]], (double)spans[order[k]]);
                    top5 += tok;
                }
            }
            std::fprintf(stderr,
                         "[nc-trunk] kind=TRUNK card=%d drain_ms=%.3f trunk_ms=%.3f blocks=%lld top5=%s\n",
                         g.dev_id, drain_ms, card_trunk_ms, (long long)spans.size(), top5.empty() ? "-" : top5.c_str());
        }
        for (const auto& r : s.moe_stages) {
            float stage_ms = -1.0f;
            const GpuCtx* cg = nullptr;
            for (const auto& g : gpus) if (g.dev_id == r.dev) { cg = &g; break; }
            if (cg != nullptr && r.slot >= 0 && r.slot < cg->moe_pair_n &&
                cudaEventElapsedTime(&stage_ms, cg->ev_moe[r.slot * 2], cg->ev_moe[r.slot * 2 + 1]) != cudaSuccess)
                stage_ms = -1.0f;
            // kernel_ms and host_gap_ms come from the level-3 per-launch ring, which this change does not add, so
            // they print -1: a stage_ms must never be read as a kernel time (4.4).
            std::fprintf(stderr,
                         "[nc-moe] kind=MOE card=%d layer=%d stage_ms=%.3f kernel_ms=%.3f host_gap_ms=%.3f "
                         "groups=%d rows=%d max_g=%d cold=%d peer=%d cpu_groups=%d\n",
                         r.dev, r.layer, (double)stage_ms, -1.0, -1.0,
                         r.groups, r.rows, r.max_g, r.cold, r.peer, r.cpu_groups);
        }
        for (auto& g : gpus) {
            g.trunk_pair_n = 0;
            g.moe_pair_n = 0;
            // The MoE slot cursor is the pool's own position, not a count: every drain above reads this chunk's pairs
            // first, so the next chunk hands out slot 0 again instead of spending a boot-wide budget of MOE_PAIRS.
            g.moe_slot_next = 0;
        }
        s.moe_stages.clear();
        std::fflush(stderr);
    }

    // The two file reads of one expert, no conversion: the raw ranges land at the offsets the packed layout
    // reserves for them, so a K-quant expert is done and an MXFP4 one has one convert left to do.
    bool gguf_read_expert_raw(const MoeLayerWeights& m, int e, uint8_t* raw_w1, uint8_t* raw_w2,
                              std::string& err) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, raw_w1, m.eb.raw_w1, err)) return false;
        return src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, raw_w2, m.eb.raw_w2, err);
    }

    // The one conversion site of the read path: raw ranges in hand, packed OCP (or raw K-quant) out. Both the
    // synchronous read and the pipeline's readers end here, so a u5 comparison has one place to look at.
    void expert_blob_from_raw(const MoeLayerWeights& m, const NcConfig& cfg,
                              const uint8_t* raw_w1, const uint8_t* raw_w2, uint8_t* dst) const {
        if (m.is_kquant) {
            std::memcpy(dst, raw_w1, m.eb.raw_w1);
            std::memcpy(dst + m.eb.w1_packed, raw_w2, m.eb.raw_w2);
            return;
        }
        nc_dq::convert_mxfp4_blk_to_ocp(raw_w1, dst, dst + m.eb.w1_packed,
                                        cfg.expert_hidden_dim, cfg.expert_latent_dim);
        nc_dq::convert_mxfp4_blk_to_ocp(raw_w2, dst + m.eb.w1_packed + m.eb.w1_scale,
                                        dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                        cfg.expert_latent_dim, cfg.expert_hidden_dim);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err) const {
        if (m.is_kquant) {
            return gguf_read_expert_raw(m, e, dst, dst + m.eb.w1_packed, err);
        }
        std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
        if (!gguf_read_expert_raw(m, e, r1.data(), r2.data(), err)) return false;
        expert_blob_from_raw(m, cfg, r1.data(), r2.data(), dst);
        return true;
    }

    // The one bytes-of-one-expert helper: a resident slice is a memcpy out of the arena, a non-resident one
    // is read from the GGUF into the caller's buffer. gguf_read_one_expert already writes the packed OCP
    // layout for MXFP4 and the raw K-quant layout, so a streamed expert and a resident one are bit identical.
    // count_stats is false at load time (the report does not use these counters for load figures) and true at
    // request time, which makes them count exactly the streamed reads.
    bool read_expert_blob(const MoeLayerWeights& m, int e, const NcConfig& cfg, uint8_t* dst,
                          std::string& err, bool count_stats = true) const {
        if (m.host_resident(e)) {
            std::memcpy(dst, m.host_w1_p(e), m.eb.total());
            return true;
        }
        // A streamed expert reaches the GPU staging kernel, so it is restricted to the two formats that path
        // accepts (:the resident cold gate tests the same pair). Refused, never a silent CPU fallback.
        const ExpertFmt f = m.slices[(size_t)e].fmt;
        if (f != ExpertFmt::MXFP4 && f != ExpertFmt::KQUANT) {
            err = "expert " + std::to_string(e) + ": format cannot be streamed with --host-experts-gb";
            return false;
        }
        try {
            if (!gguf_read_one_expert(m, e, cfg, dst, err)) return false;
        } catch (const std::bad_alloc&) {
            err = "out of memory reading expert " + std::to_string(e) + " from the GGUF (" +
                  std::to_string(m.eb.total() >> 20) + " MiB blob)";
            return false;
        }
        if (count_stats && req_stats != nullptr) {
            req_stats->host_file_streams += 1;
            req_stats->host_file_stream_bytes += m.eb.total();
        }
        return true;
    }

    // --nc-read-ring job description of one expert: a resident one names the arena, a streamed one names the two
    // file ranges. Both land at the same in-slot offset, so the consumer's table building is unchanged and does
    // not know which case an expert was (plan 3.4).
    void read_job_for_expert(const MoeLayerWeights& m, const NcConfig& cfg, int e, NcReadGeom& geom,
                             NcColdJob& job, std::string& err, bool& ok) const {
        ok = false;
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        geom.raw_w1  = m.eb.raw_w1;
        geom.raw_w2  = m.eb.raw_w2;
        geom.w1_packed = m.eb.w1_packed;
        geom.w1_scale  = m.eb.w1_scale;
        geom.w2_packed = m.eb.w2_packed;
        geom.w2_scale  = m.eb.w2_scale;
        geom.kquant = m.is_kquant;
        geom.rows_w1 = cfg.expert_hidden_dim;
        geom.k_w1    = cfg.expert_latent_dim;
        geom.rows_w2 = cfg.expert_latent_dim;
        geom.k_w2    = cfg.expert_hidden_dim;
        job = NcColdJob{};
        job.expert = e;
        if (m.host_resident(e)) {
            job.resident_src = m.host_w1_p(e);
            ok = true;
            return;
        }
        const ExpertFmt f = m.slices[(size_t)e].fmt;
        if (f != ExpertFmt::MXFP4 && f != ExpertFmt::KQUANT) {
            err = "expert " + std::to_string(e) + ": format cannot be streamed with --host-experts-gb";
            return;
        }
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (tu == nullptr || td == nullptr) {
            err = "missing GGUF routed expert tensors for expert " + std::to_string(e);
            return;
        }
        job.shard_up   = tu->shard_idx;
        job.shard_down = td->shard_idx;
        job.off_up     = tu->file_offset + (uint64_t)e * m.eb.raw_w1;
        job.off_down   = td->file_offset + (uint64_t)e * m.eb.raw_w2;
        ok = true;
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            std::stable_sort(exp_order.begin(), exp_order.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        // Host arena placement: the class split is this loader's own rule (in_peer / in_vram / skip_host_for_vram),
        // and exp_order is the order the VRAM slots were just handed out in, so the arena follows the same heat.
        std::vector<NcHostExpertSizes> hs((size_t)E);
        std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);
        for (int e = 0; e < E; ++e) {
            hs[(size_t)e] = {m.eb.total(), m.eb.w1_packed, m.eb.w1_scale, m.eb.w2_packed};
            klass[(size_t)e] = (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram))
                               ? NcHostExpertClass::Exempt
                               : (in_vram[(size_t)e] ? NcHostExpertClass::VramCopy
                                                     : NcHostExpertClass::HostOnly);
        }
        const uint64_t host_left = host_budget.remaining();   // UINT64_MAX when no cap
        const NcHostArenaLayout lay = nc_plan_host_arena(hs, klass, exp_order, host_left, 64);

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // The planner owns the offsets now: ascending expert index over its selected set, SIZE_MAX for every
        // expert it did not select and for every exempt one, so no unplaced slice can alias expert 0.
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            sl.w1_off = (size_t)lay.w1_off[(size_t)e];
            sl.s1_off = (size_t)lay.s1_off[(size_t)e];
            sl.w2_off = (size_t)lay.w2_off[(size_t)e];
            sl.s2_off = (size_t)lay.s2_off[(size_t)e];
        }
        m.host_arena_bytes = (size_t)lay.arena_bytes;
        if (lay.arena_bytes > 0) {
            try {
                m.host_arena.reset(new uint8_t[(size_t)lay.arena_bytes]);
            } catch (const std::bad_alloc&) {
                err = "host expert arena allocation of " + std::to_string(lay.arena_bytes >> 20) +
                      " MiB failed; lower --host-experts-gb";
                return false;
            }
        }
        host_budget.absorb(lay);   // the loader is the only writer of the counter

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (lay.arena_bytes > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (!lay.resident[(size_t)e]) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        // VRAM upload: a resident slice is today's direct copy, a VRAM slot whose host slice is past the budget
        // (only possible with --promote > 0 and a cap) is read through read_expert_blob into the one stage, so the
        // format guard, the bad_alloc catch and the single reader are the same here as everywhere else.
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> load_stage;   // allocated on first use, so the default path adds no bytes
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    const uint8_t* src = m.host_w1_p(e);   // nullptr when past the budget
                    if (src == nullptr) {
                        if (load_stage.empty()) load_stage.resize((size_t)m.eb.total());
                        std::string lerr;
                        if (!read_expert_blob(m, e, cfg, load_stage.data(), lerr, /*count_stats=*/false)) {
                            err = lerr;
                            return false;
                        }
                        src = load_stage.data();
                    }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), src, m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                load_stage.assign((size_t)BATCH * m.eb.total(), 0);
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, load_stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), load_stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr, int layer = -1) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream);

        const int32_t* sparse_ptr = nullptr;
        // Level 2: pair A spans the whole indexer tile loop, so its start sits on the line that opens the branch and
        // its end on the line that closes it; it is recorded only when the branch runs. The indexer's own query
        // preparation above and the wo projection below are nc_linear trunk work and stay outside both pairs.
        // T > 1 matches the drain's own condition: a decode step records nothing, so level 2 adds no event record
        // and no work to the decode path.
        const bool time_dsa = T > 1 && g.stage_ev_inited && nc_stream_stats_level() >= 2;
        const int idx_slot = time_dsa ? g.dsawy_find(layer, GpuCtx::DSAWY_IDX) : -1;
        if (pos_start + T > cfg.dsa_topk) {
            if (d.fused_in_mode == 0) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T <= 6 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
            g.dsawy_begin(idx_slot, T, pos_start + T, cfg.dsa_topk, 1);
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            // STRATA_NC_DSA_PROBE: one pair around the whole call (score launch plus selection launch). Splitting
            // those two needs a pair inside nc_dsa_indexer_topk, which this landing does not add; the plan's own
            // cheap alternative is one leg with STRATA_NC_DSA_TILE=1 against one without, on the layer pair.
            const int probe_block_n = nc_dsa_probe_block();
            for (int t0 = 0; t0 < T; t0 += GpuCtx::IDX_TILE) {
                const int tc = std::min(GpuCtx::IDX_TILE, T - t0);
                // Recording only: a full ring stops recording, never the loop, because every call still has to run.
                const bool rec = T > 1 && g.ev_probe != nullptr && layer == probe_block_n &&
                                 g.probe_calls < g.probe_pairs;
                if (rec) g.probe_begin(g.probe_calls);
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    p_iw + (size_t)t0 * idx_w_dim,
                                    c.idx_k_cache,
                                    g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                    pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch, nc_tc_ok(g.sm_version));
                if (rec) {
                    g.probe_end(g.probe_calls);
                    ++g.probe_calls;
                }
            }
            g.dsawy_end(idx_slot);
            sparse_ptr = g.d_idx_topk;
        }

        const int mqa_max_kv = sparse_ptr ? cfg.dsa_topk : (pos_start + T);
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512);
        uint8_t* wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        // Pair B is on new lines on either side of the MQA call, so a dense layer gets a pair too; the three host
        // lines it spans queue nothing, so it is that kernel's stream time in either mode.
        const int mqa_slot = time_dsa ? g.dsawy_find(layer, GpuCtx::DSAWY_MQA) : -1;
        g.dsawy_begin(mqa_slot, T, pos_start + T, mqa_max_kv, sparse_ptr ? 1 : 0);
        nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type,
                         nc_tc_ok(g.sm_version));
        g.dsawy_end(mqa_slot);
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr, int layer = -1) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        // After warp-vectorized k_gdp_recurrence_warp128x8, register-resident recurrence beats chunked WY
        // on Turing/Ampere/Ada up through 1024-token chunks (+5.0% pp512, +1.0% pp4096 on RTX 3090).
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : (g.sm_version >= 90 ? 512 : 2048);
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                             cfg.gdp_num_householder == 3);
        // Level 2: the WY pair is printed only when the prefill actually ran, which is not the same as use_wy - a
        // true use_wy whose prefill fails still falls through to the recurrence, and that time is not WY cost.
        const bool time_wy = T > 1 && g.stage_ev_inited && nc_stream_stats_level() >= 2 && use_wy;
        const int wy_slot = time_wy ? g.dsawy_find(layer, GpuCtx::DSAWY_WY) : -1;
        g.dsawy_begin(wy_slot, T, 0, 0, 0);
        const bool wy_ran = use_wy && nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                                                        g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                                                        p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                                                        T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                                                        cfg.is_gguf, cfg.gdp_hh_outer);
        // A failed prefill is not WY cost: its pair is dropped unread, and the recurrence is not counted anywhere.
        if (wy_ran) g.dsawy_end(wy_slot); else g.dsawy_cancel(wy_slot);
        if (!wy_ran) {
            nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b,
                              w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                              cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                              rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
        }

        uint8_t* onorm_q8 = (T <= 6 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Index of this card's entry in the read pipeline's device table, or -1 when the pipeline does not serve it.
    // A credit event is bound to a device, so the table is per card while the counter is one host array (plan 3.5b).
    int plane_serv_index(const GpuCtx& g) const {
        if (!read_pipeline) return -1;
        for (size_t i = 0; i < gpus.size(); ++i) {
            if (&gpus[i] == &g) return (i < read_pipeline_serv.size()) ? read_pipeline_serv[i] : -1;
        }
        return -1;
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_grp_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool use_group_pkt = false;
        bool use_peer_group_pkt = false;
        bool cpu_async_started = false;
        std::vector<CpuExpertGroup> cpu_groups;
        // --superchunk: the CPU pool keeps its chunk-sized buffers, so its groups are collected per sub-chunk
        // window instead of one list for the whole T. Entry w holds the groups whose token ids are window-local
        // to rows [w*sub, w*sub + sub) of the super-chunk.
        std::vector<std::vector<CpuExpertGroup>> cpu_windows;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> cold_pcie;
        // STRATA_NC_MOE_PARTIALS: the routed k of each cold_pcie row, entry-aligned with cold_pcie. Staged pairs
        // also own a partial row, and only the k says which pair of the token it serves.
        std::vector<std::vector<int32_t>> cold_ks;
        const std::vector<int32_t> no_ks;   // the empty stand-in read when the table is off
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
        // When this layer's router wait finished (STRATA_NC_STREAM_STATS only, else 0): the start of the host gap
        // that ends at the layer's first cold read, so cold_wait_ms holds neither the read nor the H2D copy.
        double router_done_ms = 0.0;
        // --nc-read-ring: the layer's slice of the read pipeline. cold_pre_on false means this layer reads
        // inline, exactly as before, and the consumer then has one branch and no new state.
        int  cold_pre_base = 0;    // absolute index of this layer's first batch
        int  cold_pre_count = 0;
        bool cold_pre_on = false;
        // STRATA_NC_MOE_PARTIALS rows this layer's launches may claim: the resident groups' rows start at 0, the
        // staged experts' at resident_gpu_rows. Warmer launches of the same layer draw from outside both (design E14).
        int  partial_resident_rows = 0;   // resident groups' task rows: [0, partial_resident_rows)
        int  partial_staged_rows = 0;     // staged batches take rows from partial_resident_rows upwards
    };

    static size_t single_d2h_ids_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(int32_t)) + 63u) & ~63u;
    }
    static size_t single_d2h_wts_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(float)) + 63u) & ~63u;
    }

    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    void commit_moe_promotions(MoeLayerWeights& m) {
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            for (int pi = 0; pi < m.promo_count; ++pi) {
                int c = m.promo_cands[pi];
                int sl = m.promo_slots[pi];
                m.expert_to_slot[(size_t)c] = sl;
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
            }
            m.promo_in_flight = false;
            m.promo_count = 0;
        }
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    //
    // superchunk_row settles the sub-chunk's row inside the S-wide buffers (its token offset), and
    // superchunk_defer drops the D2H copy, the event record and the accumulator memset so one layer-major visit
    // issues them once for the whole super-chunk instead of once per sub-chunk. Both default to today's behaviour.
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr,
                          int superchunk_row = 0, bool superchunk_defer = false) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!capturing) commit_moe_promotions(m);

        // A super-chunk routing row is written to the S-wide top-k arrays and copied once by the commit, so the
        // decode-sized single-D2H packet never applies to it, not even at a tiny --chunk.
        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K &&
                                 g.d_router_d2h != nullptr && superchunk_row == 0 && !superchunk_defer);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32;
        // A super-chunk row offset moves the routing row, the f32 latent image and the bf16 latent down_proj
        // destination together, so the kernels' S-local token ids (sub-chunk row c0 + t) land on the right rows.
        const size_t row_off = (size_t)superchunk_row;
        d_tids += row_off * (size_t)K;
        d_twts += row_off * (size_t)K;
        d_latf += row_off * (size_t)L;
        __nv_bfloat16* d_latent_in_row = g.d_latent_in + row_off * (size_t)L;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, d_latent_in_row, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        // The deferred path quantizes nothing here: a layer-major visit's grouped launches quantize the whole
        // S-wide latent once, in launch_superchunk_experts, which is also the only image they read.
        uint8_t* lat_q8_out = (T <= 6 && m.is_kquant && !superchunk_defer) ? g.d_moe_lat_q8 : nullptr;
        nc_bf16_to_f32(d_latent_in_row, d_latf, (int64_t)T * L, g.stream, lat_q8_out, L);

        if (superchunk_defer) return;   // one copy, one event and one memset for the whole super-chunk
        if (single_d2h) {
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float),
                            cudaMemcpyDeviceToHost, g.stream);
        } else {
            cudaMemcpyAsync(g.h_topk_ids + row_off * (size_t)K, d_tids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts + row_off * (size_t)K, d_twts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_latent_in + row_off * (size_t)L, d_latf, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        }
        // Inside a --cuda-graph capture the event must be an external node, or the host wait below would not see it.
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
    }

    // The deferred half of a super-chunk's router phase: one S*K device-to-host copy, one event, one S*L memset,
    // issued after the last sub-chunk instead of once per sub-chunk (design 3.2).
    void commit_moe_router_superchunk(GpuCtx& g, const NcConfig& cfg, int S) {
        const int K = cfg.num_experts_per_tok;
        const int L = cfg.expert_latent_dim;
        cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)S * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
        cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)S * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)S * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)S * L * sizeof(float), g.stream);
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* sh_q8 = (T <= 6 && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + single H2D packet
    //
    // sc_rows > 0 is the layer-major visit: the routing rows of this sub-chunk sit at row_off inside the S-wide
    // arrays, and the CPU pool keeps its chunk-sized buffers, so its groups are emitted once per sub-chunk window
    // with window-local token ids instead of one list for the whole T (design 6.2).
    bool sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan, std::string& err,
                               int sc_rows = 0, int row_off = 0, int sc_sub = 0) {
        const int L = cfg.expert_latent_dim;
        // A layer-major call must name the sub-chunk width it was emitted at; 0 would divide by zero below.
        if (sc_rows > 0) sc_sub = std::max(1, sc_sub);
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        const bool st = stream_stats.enabled;
        double t_router = st ? nc_mono_ms() : 0.0;
        cudaEventSynchronize(g.ev_router);
        if (st) {
            stream_stats.router_sync_ms += nc_mono_ms() - t_router;
            plan.router_done_ms = nc_mono_ms();
        }

        plan.cpu_groups.clear();
        if (sc_rows > 0) {
            const int n_win = (T + sc_sub - 1) / sc_sub;
            plan.cpu_windows.resize((size_t)n_win);
            for (auto& w : plan.cpu_windows) w.clear();
        } else {
            plan.cpu_windows.clear();
        }
        plan.cold_pcie.clear();
        if (g.moe_partials_on) plan.cold_ks.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_grp_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.peer_wait_seq = 0;
        plan.partial_resident_rows = 0;
        plan.partial_staged_rows = 0;
        // STRATA_NC_MOE_PARTIALS: every routed pair starts unserved and only the emission below turns one into a task
        // row. A partially rewritten map would sum a stale row of another layer or token into this one's latent.
        if (g.moe_partials_on) std::fill(g.h_task_of_pair.begin(), g.h_task_of_pair.end(), (int32_t)-1);
        // A layer-major visit always takes the grouped kernels, so that every routed row lands in the same kind
        // of group table the executor batches, even when the last super-chunk of a request is a single row.
        plan.use_grouped_gpu = (T > 1 || sc_rows > 0);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        plan.use_group_pkt = false;
        plan.use_peer_group_pkt = false;

        // A layer-major dispatch always reads the S-wide top-k staging, which its commit filled in one copy; the
        // decode-sized single-D2H packet is never used with it, not even at a tiny --chunk.
        const bool single_d2h = (sc_rows <= 0 && T <= GpuCtx::SINGLE_D2H_MAX_T &&
                                 K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b + wts_b) : g.h_latent_in;
        // A layer-major visit reads its routing rows at the sub-chunk's row offset (indexed below, by row) and its
        // latent rows at the same offset here. The single-D2H packet path (T <= 6) never reaches here with one.
        if (sc_rows > 0 && !single_d2h) h_latf += (size_t)row_off * (size_t)L;


        if (T <= GpuCtx::SINGLE_D2H_MAX_T && promote_thresh > 0 && !m.expert_hits.empty()) {
            if ((m.heat_rows / 128u) != ((m.heat_rows + (uint64_t)T) / 128u)) {
                for (auto& h : m.expert_hits) h >>= 1;
            }
            m.heat_rows += (uint64_t)T;
        }

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            const int pkt_slot = g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    if (g.moe_partials_on) {
                        // The task row gcnt serves routed pair (token row, k) of this launch. A decode launch names one
                        // token, so the row is 0 unless a super-chunk visit rebases it; the map records it by row.
                        const int prow = (sc_rows > 0) ? row_off : 0;
                        if (k >= 0 && k < K && prow >= 0 && prow < T)
                            g.h_task_of_pair[(size_t)prow * (size_t)K + (size_t)k] = gcnt;
                    }
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    if (m.host_resident(e)) {
                        CpuExpertGroup cg;
                        cg.fmt       = m.slices[(size_t)e].fmt;
                        cg.w1_qtype  = m.w1_qtype;
                        cg.w2_qtype  = m.w2_qtype;
                        cg.w1_packed = m.host_w1_p(e);
                        cg.w1_scale  = m.host_w1_s(e);
                        cg.w2_packed = m.host_w2_p(e);
                        cg.w2_scale  = m.host_w2_s(e);
                        cg.count     = 1;
                        cg.token_idx[0] = 0;
                        cg.weight[0]    = wt;
                        plan.cpu_groups.push_back(cg);
                    } else {
                        // Past the host budget (or a peer/exempt slice nobody filled): the expert has nowhere
                        // resident to run from, so it is staged from the GGUF through plan.cold_pcie.
                        plan.cold_pcie.push_back({e, {{0, wt}}});
                        if (g.moe_partials_on) plan.cold_ks.push_back({k});
                    }
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            // This pass's union of missed experts: every miss landed in one of these two lists (host-resident at
            // the group above, past-budget at the staged one), and the grouped branch's cpu_buckets are not built
            // on this path, so nothing is counted twice.
            if (st) stream_stats.count_pass((uint64_t)(plan.cpu_groups.size() + plan.cold_pcie.size()), T);
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            // This launch's resident task rows are [0, gcnt); the staged cold experts of this layer continue after
            // them, so the two sets never share a partial row.
            plan.partial_resident_rows = g.moe_partials_on ? gcnt : 0;
            if (gcnt > 0) {
                if (hp) {
                    cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
            // Outside the gcnt > 0 guard on purpose: a launch whose pairs all landed on the CPU pool, the peer or
            // the staged path still has to publish its map, or the gather sums the previous layer's rows.
            if (g.moe_partials_on)
                cudaMemcpyAsync(g.d_task_of_pair, g.h_task_of_pair.data(),
                                (size_t)T * (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
        } else {
            // The packet path is a decode shortcut (T <= 6). A layer-major visit is one sub-chunk wide and always
            // exceeds it, and its tables live in the S-wide staging, so it never takes the packet.
            const bool can_grp_pkt = (sc_rows <= 0 && T <= GpuCtx::SINGLE_D2H_MAX_T &&
                                      T * K <= GpuGroupPacket::MAX_TASKS && g.h_group_pkt != nullptr);
            if (!can_grp_pkt) {
                if (g.h2d_groups_pending) {
                    double t = st ? nc_mono_ms() : 0.0;
                    cudaEventSynchronize(g.ev_h2d_groups);
                    if (st) stream_stats.gpu_sync_ms += nc_mono_ms() - t;
                    g.h2d_groups_pending = false;
                }
                if (peer.active() && peer.h2d_groups_pending) {
                    cudaSetDevice(peer.dev_id);
                    double t = st ? nc_mono_ms() : 0.0;
                    cudaEventSynchronize(peer.ev_h2d_groups);
                    if (st) stream_stats.gpu_sync_ms += nc_mono_ms() - t;
                    peer.h2d_groups_pending = false;
                    cudaSetDevice(g.dev_id);
                }
            }
            for (int e = 0; e < E; ++e) {
                gpu_buckets[(size_t)e].clear();
                if (g.moe_partials_on) gpu_bucket_ks[(size_t)e].clear();
                if (peer.active()) peer_buckets[(size_t)e].clear();
                cpu_buckets[(size_t)e].clear();
                if (g.moe_partials_on) cpu_bucket_ks[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                // A layer-major visit names its rows in the super-chunk's own numbering: the routing row is the
                // sub-chunk offset, and the expert kernels then index the latent and the accumulator at c0 + t,
                // which is where the bucket's token id already points (design 3.2).
                const int row = t + row_off;
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[row * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = h_twts[row * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        gpu_buckets[(size_t)e].push_back({row, wt});
                        if (g.moe_partials_on) gpu_bucket_ks[(size_t)e].push_back(k);
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        peer_buckets[(size_t)e].push_back({row, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        cpu_buckets[(size_t)e].push_back({row, wt});
                        if (g.moe_partials_on) cpu_bucket_ks[(size_t)e].push_back(k);
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            // This pass's union of missed experts: every miss of the pass is in a bucket by now, and the cold list
            // is still empty (it is filled by the emission loop below), so the buckets are the whole union and
            // adding cold_pcie here would double count.
            if (st) {
                uint64_t pass_union = 0;
                for (int e = 0; e < E; ++e) {
                    if (!cpu_buckets[(size_t)e].empty()) ++pass_union;
                }
                stream_stats.count_pass(pass_union, T);
            }
            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e = 0; e < E; ++e) {
                    if (!cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            size_t max_gpu_g  = (T >= 32 && nc_tc_ok(g.sm_version) && mxfp4_tc_shape) ? 64 : base_gpu_g;
            size_t max_peer_g = (T >= 32 && peer.active() && nc_tc_ok(peer.sm_version) && mxfp4_tc_shape) ? 64 : base_gpu_g;
            // STRATA_NC_MOE_PARTIALS takes the non-TC grouped kernels, which hold 8 token ids; a wider group would
            // silently drop its tail, so the cap follows the kernel family actually launched.
            if (g.moe_partials_on) max_gpu_g = std::min<size_t>(max_gpu_g, (size_t)nc_mxfp4_grouped_tokens_non_tc);
            // A layer-major visit runs its groups through d_moe_inter, which is chunk*K rows wide, so no single
            // group may be wider than that: capping the emission here keeps every batch inside the executor's
            // row cap instead of failing on an expert whose group did not fit (design 3.3).
            if (sc_rows > 0) {
                const size_t gcap = (size_t)std::max(1, std::min(sc_row_cap, T * K));
                max_gpu_g = std::min(max_gpu_g, gcap);
            }

            GpuGroupPacket* hgp = nullptr;
            GpuGroupPacket* php = nullptr;
            if (can_grp_pkt) {
                const int gslot = g.group_pkt_cur;
                g.group_pkt_cur = (gslot + 1) % GpuCtx::GROUP_PKT_RING;
                plan.grp_pkt_slot = gslot;
                plan.use_group_pkt = true;
                hgp = g.h_group_pkt + gslot;
                if (peer.active() && peer.h_group_pkt != nullptr) {
                    const int pslot_g = peer.group_pkt_cur;
                    peer.group_pkt_cur = (pslot_g + 1) % PeerCtx::GROUP_PKT_RING;
                    plan.peer_grp_pkt_slot = pslot_g;
                    plan.use_peer_group_pkt = true;
                    php = peer.h_group_pkt + pslot_g;
                }
            }
            GpuExpertGroup* g_grps_dst = hgp ? hgp->groups  : g.h_groups;
            int32_t*        g_toks_dst = hgp ? hgp->tok_idx : g.h_task_tok;
            float*          g_wts_dst  = hgp ? hgp->weights : g.h_task_wt;
            GpuExpertGroup* p_grps_dst = php ? php->groups  : peer.h_groups;
            int32_t*        p_toks_dst = php ? php->tok_idx : peer.h_task_tok;
            float*          p_wts_dst  = php ? php->weights : peer.h_task_wt;

            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            const bool use_pcie_cold =
                (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 && nc_tc_ok(g.sm_version) &&
                !m.pinned_mxfp4_no_host && !m.slices.empty() &&
                (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT);
            for (int e = 0; e < E; ++e) {
                const auto& gb = gpu_buckets[(size_t)e];
                const auto& gk = gpu_bucket_ks[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        g_grps_dst[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g_toks_dst[tok_off + j] = gb[i + j].first;
                            g_wts_dst[tok_off + j]  = gb[i + j].second;
                            // This task row serves routed pair (row, k) of the token: the partial table is indexed
                            // by the batch-local task row, and the gather reads this map to find it.
                            if (g.moe_partials_on) {
                                const int row = gb[i + j].first;
                                const int k = gk[i + j];
                                if (row >= 0 && k >= 0 && row < T && k < K)
                                    g.h_task_of_pair[(size_t)row * (size_t)K + (size_t)k] = tok_off + j;
                            }
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            p_grps_dst[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                p_toks_dst[p_tok_off + j] = pb[i + j].first;
                                p_wts_dst[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                auto& cb = cpu_buckets[(size_t)e];
                if (!cb.empty()) {
                    // An overflow expert bypasses the resident cold gate (it must run somewhere), a resident
                    // one keeps the existing use_pcie_cold decision verbatim.
                    if (!m.host_resident(e) ||
                        (use_pcie_cold && (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT))) {
                        if (g.moe_partials_on) {
                            plan.cold_ks.push_back(cpu_bucket_ks[(size_t)e]);
                            plan.cold_pcie.push_back({e, cb});
                        } else {
                            plan.cold_pcie.push_back({e, std::move(cb)});
                        }
                    } else if (sc_rows > 0) {
                        // The pool's buffers stay chunk-sized, so it runs one sub-chunk window at a time. A group's
                        // token ids are window-local, and a group never straddles a window, because the bucket is
                        // in ascending row order and the window changes only at a multiple of sc_sub (design 6.2).
                        int widx = -1, n_in = 0;
                        CpuExpertGroup cg;
                        for (size_t i = 0; i <= cb.size(); ++i) {
                            const bool more = (i < cb.size());
                            const int w = more ? (cb[i].first / sc_sub) : -1;
                            if (n_in > 0 && (!more || w != widx || n_in == 8)) {
                                cg.count = n_in;
                                plan.cpu_windows[(size_t)widx].push_back(cg);
                                n_in = 0;
                            }
                            if (!more) break;
                            if (n_in == 0) {
                                widx = w;
                                cg.fmt       = m.slices[(size_t)e].fmt;
                                cg.w1_qtype  = m.w1_qtype;
                                cg.w2_qtype  = m.w2_qtype;
                                cg.w1_packed = m.host_w1_p(e);
                                cg.w1_scale  = m.host_w1_s(e);
                                cg.w2_packed = m.host_w2_p(e);
                                cg.w2_scale  = m.host_w2_s(e);
                            }
                            cg.token_idx[n_in] = cb[i].first - widx * sc_sub;
                            cg.weight[n_in]    = cb[i].second;
                            ++n_in;
                        }
                    } else {
                        for (size_t i = 0; i < cb.size(); i += 8) {
                            int c = (int)std::min<size_t>(8, cb.size() - i);
                            CpuExpertGroup cg;
                            cg.fmt       = m.slices[(size_t)e].fmt;
                            cg.w1_qtype  = m.w1_qtype;
                            cg.w2_qtype  = m.w2_qtype;
                            cg.w1_packed = m.host_w1_p(e);
                            cg.w1_scale  = m.host_w1_s(e);
                            cg.w2_packed = m.host_w2_p(e);
                            cg.w2_scale  = m.host_w2_s(e);
                            cg.count     = c;
                            for (int j = 0; j < c; ++j) {
                                cg.token_idx[j] = cb[i + j].first;
                                cg.weight[j]    = cb[i + j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                }
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            plan.partial_resident_rows = g.moe_partials_on ? tok_off : 0;
            // A layer-major visit uploads each of its expert batches itself, with the offsets rebased to the batch
            // that fits d_moe_inter, so the whole-visit table is not copied here.
            if (grp_cnt > 0 && sc_rows <= 0) {
                if (hgp) {
                    cudaMemcpyAsync(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
            // STRATA_NC_MOE_PARTIALS: the pair map is uploaded on BOTH table forms and also when this launch serves
            // no GPU task row at all. The group packet carries groups and task ids but not the map, so the packet
            // branch above would otherwise leave the device map holding another layer's rows, which the gather
            // would then sum into this token's latent. An all--1 map is the correct publication for a launch whose
            // pairs all ran on the CPU pool, the peer or the staged path.
            if (g.moe_partials_on && sc_rows <= 0)
                cudaMemcpyAsync(g.d_task_of_pair, g.h_task_of_pair.data(),
                                (size_t)T * (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
        }

        // Hard guard, before any asynchronous work is started: the executor steps plan.cold_pcie by
        // g.cold_stage_slots, so a streamed expert with no stage would never terminate. Load guarantees the stage
        // when the flag is set (4.7), so this is defensive only; it sits here because the plan is complete and
        // nothing has been launched yet, so a failure leaves no CPU work running.
        if (!plan.cold_pcie.empty() && g.cold_stage_slots <= 0) {
            err = "expert " + std::to_string(plan.cold_pcie.front().first) +
                  " is streamed but no cold staging buffer exists";
            return false;
        }

        // --nc-read-ring: submit this layer's cold batches to the read pipeline. One call, always, so the absolute
        // batch counter cannot drift; submit_cold() is the only writer of the three plan fields and decides the
        // inert case (pipeline off, super-chunk visit, empty list) in one place (plan 3.5).
        if (read_pipeline && read_pipeline->armed() && read_pipeline_wanted) {
            bool ok_sub = true;
            std::string sub_err;
            // A layer whose experts come from another directory (the MTP head's own GGUF) names shard indices the
            // pipeline's descriptor table does not hold, so it keeps the synchronous read.
            const bool other_src = m.gguf_src != nullptr && m.gguf_src != &gguf;
            if (plan.cold_pcie.empty() || sc_rows > 0 || other_src) {
                plan.cold_pre_on = false;
                plan.cold_pre_count = 0;
                if (other_src && read_pipeline_reason != "other_src") {
                    read_pipeline_reason = "other_src";
                    std::fprintf(stderr,
                                 "[nc] read pipeline: a layer reads from another GGUF directory and keeps the "
                                 "synchronous read\n");
                }
            } else {
                const int n_total = (int)plan.cold_pcie.size();
                const int n_batches = (n_total + g.cold_stage_slots - 1) / g.cold_stage_slots;
                cold_batches.clear();
                cold_batches.reserve((size_t)n_batches);
                for (int base = 0; base < n_total; base += g.cold_stage_slots) {
                    NcColdBatch nb;
                    NcReadGeom geom{};
                    int n_in = 0;
                    for (int si = 0; base + si < n_total && si < g.cold_stage_slots &&
                                       si < NC_RING_MAX_EXPERTS; ++si) {
                        const int e = plan.cold_pcie[(size_t)(base + si)].first;
                        read_job_for_expert(m, cfg, e, geom, nb.jobs[si], sub_err, ok_sub);
                        if (!ok_sub) break;
                        ++n_in;
                    }
                    if (!ok_sub) break;
                    nb.geom = geom;
                    nb.n = n_in;
                    cold_batches.push_back(nb);
                }
                if (ok_sub) {
                    const NcColdSubmit sub = read_pipeline->submit_cold(cold_batches.data(),
                                                                      (int)cold_batches.size(), sc_rows);
                    plan.cold_pre_on = sub.on;
                    plan.cold_pre_base = sub.base;
                    plan.cold_pre_count = sub.count;
                }
            }
            if (!ok_sub) {
                err = sub_err;
                return false;
            }
            if (!plan.cold_pre_on && !plan.cold_pcie.empty() && sc_rows > 0 && g.cold_stage_slots > 0) {
                if (read_pipeline_reason != "superchunk") {
                    read_pipeline_reason = "superchunk";
                    if (std::getenv("NC_QUIET_READ_PIPE") == nullptr)
                        std::fprintf(stderr,
                                     "[nc] read pipeline: the super-chunk path keeps its own expert staging "
                                     "(no ring consumer there)\n");
                }
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                double t = st ? nc_mono_ms() : 0.0;
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                if (st) stream_stats.gpu_sync_ms += nc_mono_ms() - t;
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                double t = st ? nc_mono_ms() : 0.0;
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                if (st) stream_stats.gpu_sync_ms += nc_mono_ms() - t;
                peer.in_ring_busy[islot] = false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
            nc_f32_to_bf16_cpu(h_latf, dst_bf16, (size_t)n_lat);

            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
            peer.in_ring_busy[islot] = true;

            if (!plan.use_grouped_gpu) {
                const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                const int32_t*        pp_tk = peer.d_task_tok;
                const float*          pp_wt = peer.d_task_wt;
                if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                    peer.h_task_pkt + plan.peer_pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                    pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                    pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                    pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                    pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                    pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                    pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                } else {
                    int pcnt = plan.n_peer_tasks;
                    cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                }
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                }
            } else {
                const GpuExpertGroup* p_grps = peer.d_groups;
                const int32_t*        p_toks = peer.d_task_tok;
                const float*          p_wts  = peer.d_task_wt;
                if (plan.use_peer_group_pkt && plan.peer_grp_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_group_pkt + plan.peer_grp_pkt_slot,
                                    peer.h_group_pkt + plan.peer_grp_pkt_slot,
                                    sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, peer.stream);
                    p_grps = peer.d_group_pkt[plan.peer_grp_pkt_slot].groups;
                    p_toks = peer.d_group_pkt[plan.peer_grp_pkt_slot].tok_idx;
                    p_wts  = peer.d_group_pkt[plan.peer_grp_pkt_slot].weights;
                } else {
                    cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                    cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                    peer.h2d_groups_pending = true;
                }
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                        p_toks, p_wts, peer.d_moe_inter,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        peer.d_latent_in, p_grps, plan.n_peer_groups,
                        p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                        (T >= 32 && nc_tc_ok(peer.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4),
                        nullptr, mxfp4_fixed_trip);
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
        // A layer-major visit runs its CPU groups one window at a time in finish_moe_routed, so nothing is started
        // here: the window list is already built and there is no ring slot to claim for the whole super-chunk.
        if (sc_rows == 0 && !plan.cpu_groups.empty()) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                double t = st ? nc_mono_ms() : 0.0;
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                if (st) stream_stats.gpu_sync_ms += nc_mono_ms() - t;
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale);
                plan.cpu_async_started = true;
            }
        }
        return true;
    }

    // One expert launch of a layer-major visit. hsrc/htok/hwt are the staged host tables of the whole
    // super-chunk visit; groups [g0,g1) cover token rows [t0, ...). The batch is re-emitted with its tok_offset
    // rebased to 0 so it lands inside d_moe_inter's chunk*K rows, while the token ids stay S-local, which is what
    // d_latent_in and d_latent_accum are indexed by (design 3.2, 3.3).
    void launch_superchunk_experts(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                                   const GpuExpertGroup* hsrc, const int32_t* htok, const float* hwt,
                                   int g0, int g1, int t0, int rows, bool use_tc, bool& lat_q_done) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int ng = g1 - g0;
        const int nt = hsrc[g1 - 1].tok_offset + hsrc[g1 - 1].count - t0;
        // h_sc_groups is one pinned buffer rewritten for every launch of the visit, and the host runs far ahead of
        // the stream (about 40 launches a layer at S=8192), so the previous launch's copy has to have read it
        // before it is written again. The device staging (d_sc_groups, d_task_tok, d_task_wt) is stream-ordered by
        // itself. Chunk-major guards its own h_groups the same way, with ev_h2d_groups.
        if (g.sc_groups_pending) {
            cudaEventSynchronize(g.ev_sc_groups);
            g.sc_groups_pending = false;
        }
        for (int i = 0; i < ng; ++i) {
            g.h_sc_groups[i] = hsrc[g0 + i];
            g.h_sc_groups[i].tok_offset -= t0;
        }
        cudaMemcpyAsync(g.d_sc_groups, g.h_sc_groups, (size_t)ng * sizeof(GpuExpertGroup),
                        cudaMemcpyHostToDevice, g.stream);
        cudaMemcpyAsync(g.d_task_tok, htok + t0, (size_t)nt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
        cudaMemcpyAsync(g.d_task_wt, hwt + t0, (size_t)nt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
        // Recorded on the group copy alone (not after the kernels), so a later launch only waits for the staging to
        // be free, not for the expert math.
        cudaEventRecord(g.ev_sc_groups, g.stream);
        g.sc_groups_pending = true;
        if (m.is_kquant) {
            // A K-quant model is admitted only at S == chunk, i.e. one sub-chunk window, so the token ids the
            // staging holds are the window-local ones the latent quantize and the accumulator use. The quantize
            // covers every row of the S-wide latent, because a later batch may name any of them, and it runs on
            // the first batch of the visit only; the deferred router therefore never prepared the image itself. A
            // wider S is refused at load, where the grouped kernels' chunk-sized scratch makes it impossible.
            const __nv_bfloat16* lat = lat_q_done ? nullptr : g.d_latent_in;
            nc_kquant_experts_gpu_grouped(
                m.w1_qtype, m.w2_qtype, lat, rows,
                g.d_sc_groups, ng, nt, g.d_task_tok, g.d_task_wt, g.d_moe_inter,
                g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                L, I, cfg.clamp_scale, g.stream);
            lat_q_done = true;
            return;
        }
        nc_mxfp4_experts_gpu_grouped(g.d_latent_in, g.d_sc_groups, ng, g.d_task_tok, g.d_task_wt,
                                     g.d_moe_inter, g.d_latent_accum, L, I, cfg.clamp_scale, g.stream, use_tc,
                                     nullptr, mxfp4_fixed_trip);
    }

    // Phase 3 of a layer-major visit: every routed row of the S-token super-chunk for this layer, then the per
    // sub-chunk up_proj. d_moe_inter stays chunk*K rows, so the resident groups and the cold staged experts run
    // in batches that fit it; the CPU pool runs one sub-chunk window at a time (design 3.3, 6.2).
    bool finish_moe_routed_superchunk(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      __nv_bfloat16* routed_out, int sub, int S,
                                      NcStats& stats, MoeDispatchPlan& plan, std::string& err,
                                      int sc_row_cap, int cold_stage_rows) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int H = cfg.dim;
        const int K = cfg.num_experts_per_tok;
        const bool st = stream_stats.enabled;
        // A layer-major visit names far more routed pairs than one expert launch may carry, because d_moe_inter
        // stays chunk*K rows wide: the batches below step by this cap and rebase their group offsets (design 3.3).
        // The cap is sc_row_cap, raised to sub where a whole sub-chunk must fit even at a small chunk*K.
        const int row_cap = std::max(sub, std::min(sc_row_cap, S * K));
        const int grp_cap = (int)std::min((size_t)GpuCtx::SC_GROUP_BATCH, (size_t)row_cap);
        // The K-quant grouped kernel quantizes the latent itself; once per visit, on its first batch.
        bool lat_q_done = false;

        // Resident groups, one launch batch at a time. The table and its token ids are the host staging written by
        // sync_and_dispatch_moe; the device copy issued there is superseded per batch, which is why the batch
        // rebases instead of relying on it.
        if (plan.n_gpu_groups > 0 && !plan.use_group_pkt) {
            int g0 = 0;
            while (g0 < plan.n_gpu_groups) {
                const int t0 = g.h_groups[g0].tok_offset;
                int g1 = g0, rows = 0;
                while (g1 < plan.n_gpu_groups && (g1 - g0) < grp_cap &&
                       rows + g.h_groups[g1].count <= row_cap) {
                    rows += g.h_groups[g1].count;
                    ++g1;
                }
                if (g1 == g0) {
                    err = "super-chunk expert group of " + std::to_string(g.h_groups[g0].count) +
                          " tokens exceeds the " + std::to_string(row_cap) + "-row expert batch";
                    return false;
                }
                // The same gate sync_and_dispatch_moe used to size these groups: a group wider than 8 rows is
                // only safe on the TC kernel, which also needs both dims to be multiples of 32.
                const bool res_tc = (S >= 32 && nc_tc_ok(g.sm_version) && !m.slices.empty() &&
                                     m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                     (L & 31) == 0 && (I & 31) == 0);
                launch_superchunk_experts(g, m, cfg, g.h_groups, g.h_task_tok, g.h_task_wt, g0, g1, t0, S,
                                          res_tc, lat_q_done);
                g0 = g1;
            }
        }

        // Streamed experts (an expert with no resident copy at all) go through the same ping-pong stage as the
        // chunk-major path, with the batch's rows rebased the same way.
        if (!plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = (!m.is_kquant && (L & 31) == 0 && (I & 31) == 0);
            const NcMxfp4GroupedPlan cold_grp = m.is_kquant
                ? NcMxfp4GroupedPlan{(L > 1024) ? 4 : 8, false}
                : nc_plan_mxfp4_grouped(mxfp4_tc_shape, nc_tc_ok(g.sm_version));
            // The kernel's own token cap, and never wider than one expert launch may carry, so no emitted group
            // can overshoot the batch below at a tiny chunk.
            const size_t max_cg = std::min((size_t)cold_grp.max_tokens, (size_t)row_cap);
            const int n_total = (int)plan.cold_pcie.size();
            // The staged token/group tables stay chunk*K entries wide, so a batch is bounded by that row count as
            // well as by the stage's expert slots. One expert never names more rows than S, and the load refuses
            // S > chunk*K, so a single expert's whole token list always fits one batch.
            const int toc_cap = std::max(1, std::min(sc_row_cap, cold_stage_rows));
            // Each distinct streamed expert is staged once and every one of its <=max_cg-row groups is emitted
            // against that one staged blob, exactly as the chunk-major path does, so its rows for the whole
            // super-chunk cost one read and one copy. Only the launch batches below are limited by d_moe_inter.
            for (int cbase = 0; cbase < n_total; ) {
                const int buf = g.cold_stage_cur;
                g.cold_stage_cur = (buf + 1) % g.cold_stage_depth;
                int n_exp = 0, rows_acc = 0;
                while (cbase + n_exp < n_total && n_exp < g.cold_stage_slots) {
                    const int n_rows = (int)plan.cold_pcie[(size_t)(cbase + n_exp)].second.size();
                    if (n_rows > toc_cap) {
                        err = "super-chunk streamed expert " +
                              std::to_string(plan.cold_pcie[(size_t)(cbase + n_exp)].first) + " names " +
                              std::to_string(n_rows) + " rows, more than the " + std::to_string(toc_cap) +
                              "-row staged table";
                        return false;
                    }
                    if (n_exp > 0 && rows_acc + n_rows > toc_cap) break;
                    rows_acc += n_rows;
                    ++n_exp;
                }
                {
                    double t = st ? nc_mono_ms() : 0.0;
                    NC_CUDA_CHECK(cudaEventSynchronize(g.ev_cold_compute[buf]));
                    if (st) stream_stats.gpu_sync_ms += nc_mono_ms() - t;
                }
                if (st) stream_stats.batches++;

                int c_grps = 0, c_toks = 0;
                uint8_t* h_stage_base = g.h_cold_stage[buf];
                uint8_t* d_stage_base = g.d_cold_stage[buf];
                for (int si = 0; si < n_exp; ++si) {
                    const int e = plan.cold_pcie[(size_t)(cbase + si)].first;
                    const auto& toks = plan.cold_pcie[(size_t)(cbase + si)].second;
                    const size_t off = (size_t)si * m.eb.total();
                    {
                        std::string rerr;
                        // The host gap of this layer ends at its first cold read of the visit, from the router
                        // wait to here, exactly as the chunk-major bracket records it: the batch event wait stays
                        // gpu_sync_ms and the read stays cold_read_ms.
                        const double t_wait = st ? nc_mono_ms() : 0.0;
                        double t = st ? nc_mono_ms() : 0.0;
                        const bool ok = read_expert_blob(m, e, cfg, h_stage_base + off, rerr);
                        if (st) {
                            stream_stats.cold_read_ms += nc_mono_ms() - t;
                            stream_stats.cold_experts++;
                            if (cbase == 0 && si == 0)
                                stream_stats.cold_wait_ms += std::max(0.0, t_wait - plan.router_done_ms);
                        }
                        if (!ok) { err = rerr; return false; }
                    }
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = dw2_p;
                        grp.w2_scale   = dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        g.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_cold_tok[buf][c_toks + j] = toks[ti + j].first;
                            g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                        }
                        c_toks += c;
                    }
                }
                {
                    double t = st ? nc_mono_ms() : 0.0;
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf],
                                                  (size_t)n_exp * m.eb.total(),
                                                  cudaMemcpyHostToDevice, g.copy_stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf],
                                                  (size_t)c_grps * sizeof(GpuExpertGroup),
                                                  cudaMemcpyHostToDevice, g.copy_stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf],
                                                  (size_t)c_toks * sizeof(int32_t),
                                                  cudaMemcpyHostToDevice, g.copy_stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf],
                                                  (size_t)c_toks * sizeof(float),
                                                  cudaMemcpyHostToDevice, g.copy_stream));
                    NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream));
                    if (st) stream_stats.h2d_copy_ms += nc_mono_ms() - t;
                }
                NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0));
                int g0 = 0;
                while (g0 < c_grps) {
                    const int t0 = g.h_cold_groups[buf][g0].tok_offset;
                    int g1 = g0, rows = 0;
                    while (g1 < c_grps && (g1 - g0) < grp_cap &&
                           rows + g.h_cold_groups[buf][g1].count <= row_cap) {
                        rows += g.h_cold_groups[buf][g1].count;
                        ++g1;
                    }
                    if (g1 == g0) {
                        err = "super-chunk streamed expert group exceeds the " + std::to_string(row_cap) +
                              "-row expert batch";
                        return false;
                    }
                    launch_superchunk_experts(g, m, cfg, g.h_cold_groups[buf], g.h_cold_tok[buf],
                                              g.h_cold_wt[buf], g0, g1, t0, S, cold_grp.use_tc, lat_q_done);
                    g0 = g1;
                }
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_compute[buf], g.stream));
                cbase += n_exp;
            }
        }

        // CPU pool: one run per sub-chunk window, because the pool's buffers are chunk-sized. Each window's rows
        // are copied back and added at their own offset in the S-wide accumulator. Known gap: the pool no longer
        // overlaps the GPU experts here, since each window runs synchronously before its add.
        for (size_t wi = 0; wi < plan.cpu_windows.size(); ++wi) {
            const auto& wgrps = plan.cpu_windows[wi];
            if (wgrps.empty()) continue;
            const int c0 = (int)wi * sub;
            const int cw = std::min(sub, S - c0);
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                double t = st ? nc_mono_ms() : 0.0;
                NC_CUDA_CHECK(cudaEventSynchronize(g.cpu_ring_ev[cslot]));
                if (st) stream_stats.gpu_sync_ms += nc_mono_ms() - t;
                g.cpu_ring_busy[cslot] = false;
            }
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)cw * L * sizeof(float));
            double t = st ? nc_mono_ms() : 0.0;
            cpu_pool->run_groups(wgrps.data(), (int)wgrps.size(),
                                 g.h_latent_in + (size_t)c0 * L, h_cpu, cw, L, I, cfg.clamp_scale);
            if (st) stream_stats.cpu_join_ms += nc_mono_ms() - t;
            NC_CUDA_CHECK(cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)cw * L * sizeof(float),
                                          cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaEventRecord(g.cpu_ring_ev[cslot], g.stream));
            g.cpu_ring_busy[cslot] = true;
            nc_add_f32(g.d_latent_accum + (size_t)c0 * L, g.d_latent_cpu_in, (int64_t)cw * L, g.stream);
        }

        // Up_proj stays a per-sub-chunk call: same shape as the chunk-major path, same q8 gate, only the rows move.
        for (int c0 = 0; c0 < S; c0 += sub) {
            const int cw = std::min(sub, S - c0);
            uint8_t* lat_q8 = (cw <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum + (size_t)c0 * L, m.latent_norm, g.d_latent_normed,
                                   cw, L, cfg.norm_eps, g.stream, lat_q8);
            nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out + (size_t)c0 * H, cw,
                      g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
        }
        return launch_moe_promotions(g, m, cfg, S, plan, stats, err);
    }

    // Phase 3: run GPU routed experts, merge CPU cold experts, latent RMSNorm -> up_proj, async LRU promotion
    //
    // sc_rows > 0 is the layer-major visit: T is the sub-chunk width the up_proj still runs at, and the routed
    // rows span the whole super-chunk (d_latent_accum, d_shared_out, d_routed_out are S-wide). The expert
    // sections run in row batches that fit d_moe_inter, the CPU pool once per sub-chunk window, and the up_proj
    // once per sub-chunk with its row offset.
    bool finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan, std::string& err,
                           int sc_rows = 0) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int K_ = cfg.num_experts_per_tok;
        const bool st = stream_stats.enabled;
        if (sc_rows > 0) {
            if (!finish_moe_routed_superchunk(g, m, cfg, routed_out, T, sc_rows, stats, plan, err,
                                              sc_row_cap, sc_cold_rows))
                return false;
        } else if (plan.n_gpu_tasks > 0) {
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuExpertGroup* dg_grps = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dg_toks = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const float*          dg_wts  = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;

            if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, (T <= 6) ? nullptr : g.d_latent_in, T,
                        dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dg_toks, dg_wts, g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                }
            } else if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                    dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                    g.moe_partials_on ? g.d_moe_partials : nullptr);
            } else {
                // The WMMA tensor-core grouped kernel keeps its atomics, so the deterministic table takes the
                // non-TC kernels; on HIP nc_tc_ok is false anyway and this changes nothing.
                const bool grp_tc = (T >= 32 && nc_tc_ok(g.sm_version) && !m.slices.empty() &&
                                     m.slices[0].fmt == ExpertFmt::MXFP4 && !g.moe_partials_on);
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, dg_grps, plan.n_gpu_groups,
                    dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream, grp_tc,
                    g.moe_partials_on ? g.d_moe_partials : nullptr, mxfp4_fixed_trip);
            }
        }

        // Stream cold host-RAM experts over PCIe into ping-pong GPU staging and run on WMMA TC (overlaps with Peer GPU!)
        // A layer-major visit stages and runs the same list itself, in row batches that fit d_moe_inter, so the
        // chunk-major staging below is skipped for it (design 3.3).
        if (sc_rows <= 0 && !plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = (!m.is_kquant && (L & 31) == 0 && (I & 31) == 0);
            // The cap and use_tc are one decision: a 64-token group is only safe on the TC kernels, and the
            // non-TC grouped kernels hold 8 token ids and drop the rest.
            // STRATA_NC_MOE_PARTIALS takes the non-TC kernels, whose groups hold 8 token ids, so the cap and the
            // kernel choice are made together here exactly as they are for the resident groups.
            const NcMxfp4GroupedPlan cold_grp = m.is_kquant
                ? NcMxfp4GroupedPlan{(L > 1024) ? 4 : 8, false}
                : nc_plan_mxfp4_grouped(mxfp4_tc_shape, nc_tc_ok(g.sm_version) && !g.moe_partials_on);
            const size_t max_cg = (size_t)cold_grp.max_tokens;
            const int n_total = (int)plan.cold_pcie.size();
            // --nc-read-ring: the device buffer stays the ping-pong (batch & 1 when piped, so a batch's buffer is a
            // function of its position in the chunk), the host slot comes from the ring, and the read is out of
            // the loop. Both mappings are functions of one absolute batch index (plan 3.1).
            const bool piped = plan.cold_pre_on && read_pipeline;
            int batch = plan.cold_pre_base;
            // STRATA_NC_MOE_PARTIALS: this batch's task rows start where the resident groups' ended, so the two
            // sets never share a partial row. A cold row keeps its index for the whole layer, which is what the
            // pair map written below records.
            for (int base = 0; base < n_total; base += g.cold_stage_slots, ++batch) {
                // STRATA_NC_MOE_PARTIALS: this batch's task rows start after the resident groups' and after the rows
                // the earlier staged batches of this layer took, so no two launches share a partial row.
                const int cold_batch_base = plan.partial_resident_rows + plan.partial_staged_rows;
                const int buf = piped ? (batch & 1) : g.cold_stage_cur;
                if (!piped) g.cold_stage_cur = (buf + 1) % g.cold_stage_depth;
                const int gslot = piped ? (batch % read_pipeline->depth()) : -1;
                const int n_exp = std::min(g.cold_stage_slots, n_total - base);
                {
                    double t = st ? nc_mono_ms() : 0.0;
                    cudaEventSynchronize(g.ev_cold_compute[buf]);
                    if (st) stream_stats.gpu_sync_ms += nc_mono_ms() - t;
                }
                if (st) stream_stats.batches++;

                if (piped) {
                    double t = st ? nc_mono_ms() : 0.0;
                    NcReadBatchStats rs;
                    if (!read_pipeline->wait_ready(batch, rs, err)) return false;
                    if (st) {
                        stream_stats.read_wait_ms += nc_mono_ms() - t;
                        stream_stats.reader_read_ms += rs.read_ms;
                        stream_stats.reader_repack_ms += rs.repack_ms;
                        stream_stats.read_inflight_max = std::max(stream_stats.read_inflight_max, rs.inflight_max);
                    }
                    if (req_stats != nullptr) {
                        req_stats->host_file_streams += rs.streamed;
                        req_stats->host_file_stream_bytes += rs.bytes;
                    }
                    if (st) {
                        stream_stats.cold_experts += rs.experts;
                        stream_stats.short_reads = read_pipeline->short_reads() - read_short_base;
                        stream_stats.pread_fallbacks = read_pipeline->pread_fallbacks() - read_fallback_base;
                    }
                }

                int c_grps = 0, c_toks = 0;
                // With a ring allocated the card owns no full stage of its own, so the request-time off arm and a
                // single-token call read into g.h_cold_inline instead: never a ring slot, whose contents a queued
                // copy may still be reading. Without a ring this is the card's own stage, exactly as today.
                uint8_t* h_stage_base = piped ? read_pipeline->slot_payload(gslot)
                                    : (read_pipeline ? g.h_cold_inline : g.h_cold_stage[buf]);
                uint8_t* d_stage_base = g.d_cold_stage[buf];
                // --nc-read-repack 0: the slot holds the two raw ranges, so the engine thread converts them into
                // the pipeline's one pinned convert buffer before the copy. K-quant needs no conversion in
                // either mode (its packed layout is the raw layout).
                if (piped && !read_pipeline->repack() && !m.is_kquant) {
                    uint8_t* conv = read_pipeline->convert_scratch();
                    if (conv == nullptr) {
                        err = "read pipeline: the no-repack arm has no convert buffer";
                        return false;
                    }
                    double t = st ? nc_mono_ms() : 0.0;
                    for (int si = 0; si < n_exp; ++si) {
                        const uint8_t* raw1 = h_stage_base + (size_t)si * m.eb.total();
                        const uint8_t* raw2 = raw1 + m.eb.w1_packed;
                        expert_blob_from_raw(m, cfg, raw1, raw2, conv + (size_t)si * m.eb.total());
                    }
                    h_stage_base = conv;
                    // There is one repack counter, so this arm's consumer convert is folded into it.
                    if (st) stream_stats.reader_repack_ms += nc_mono_ms() - t;
                }
                for (int si = 0; si < n_exp; ++si) {
                    const int e = plan.cold_pcie[(size_t)(base + si)].first;
                    const auto& toks = plan.cold_pcie[(size_t)(base + si)].second;
                    // The routed k of each staged row, so the pair map names them like the resident rows. Empty and
                    // unread when the table is off.
                    const std::vector<int32_t>& ks = g.moe_partials_on ? plan.cold_ks[(size_t)(base + si)]
                                                                    : plan.no_ks;
                    const size_t off = (size_t)si * m.eb.total();
                    // Resident: a memcpy out of the arena. Past the budget: a pread of this one expert, after the
                    // top-of-batch event wait and before the copy on g.copy_stream, so no read runs into a buffer
                    // the GPU still reads. A piped batch has both cases already materialised by the readers.
                    if (!piped) {
                        std::string rerr;
                        // The host gap of this layer ends at its first cold read: from the router wait to here,
                        // with the batch event wait and the read itself booked as gpu_sync_ms and cold_read_ms.
                        const double t_wait = st ? nc_mono_ms() : 0.0;
                        double t = st ? nc_mono_ms() : 0.0;
                        const bool ok = read_expert_blob(m, e, cfg, h_stage_base + off, rerr);
                        if (st) {
                            stream_stats.cold_read_ms += nc_mono_ms() - t;
                            stream_stats.cold_experts++;
                            if (base == 0 && si == 0)
                                stream_stats.cold_wait_ms += std::max(0.0, t_wait - plan.router_done_ms);
                        }
                        if (!ok) { err = rerr; return false; }
                    }
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = dw2_p;
                        grp.w2_scale   = dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        g.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            const int row = toks[ti + j].first;
                            g.h_cold_tok[buf][c_toks + j] = row;
                            g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                            // This staged row serves pair (row, k) as well: its partial row is named through the
                            // map, so the gather sums it together with the resident rows of the same token.
                            if (g.moe_partials_on && row >= 0 && row < T) {
                                const int k = ks[ti + j];
                                if (k >= 0 && k < K_)
                                    g.h_task_of_pair[(size_t)row * (size_t)K_ + (size_t)k] = cold_batch_base + c_toks + j;
                            }
                        }
                        c_toks += c;
                    }
                }
                if (h_stage_base == nullptr) {
                    err = "read pipeline: no host staging buffer for a cold expert batch";
                    return false;
                }
                {
                    double t = st ? nc_mono_ms() : 0.0;
                    cudaMemcpyAsync(g.d_cold_stage[buf], h_stage_base, (size_t)n_exp * m.eb.total(),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);
                    // Strictly after the payload copy above: the publish is what lets the stager rewrite the slot,
                    // and it must never be able to observe a counter whose copy is not yet on the stream.
                    if (piped) {
                        const int serv = plane_serv_index(g);
                        read_pipeline->slot_copied(gslot, batch, g.copy_stream, serv);
                    }
                    if (st) stream_stats.h2d_copy_ms += nc_mono_ms() - t;
                }

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_cold_groups[buf], c_grps,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, cold_grp.use_tc && !g.moe_partials_on,
                        g.moe_partials_on ? g.d_moe_partials + (int64_t)cold_batch_base * L : nullptr,
                        mxfp4_fixed_trip);
                }
                if (g.moe_partials_on) {
                    plan.partial_staged_rows += c_toks;
                    // Every (token, k) pair names one row of the Tmax*K table, so the resident and the staged rows
                    // together can never exceed it; this guard turns a disagreement into a loud failure.
                    if (plan.partial_resident_rows + plan.partial_staged_rows > T * K_) {
                        err = "STRATA_NC_MOE_PARTIALS: this layer claims more than the " +
                              std::to_string(T * K_) + "-row partial table";
                        return false;
                    }
                    cudaMemcpyAsync(g.d_task_of_pair, g.h_task_of_pair.data(),
                                    (size_t)T * (size_t)K_ * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                }
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
            }
        }

        // STRATA_NC_MOE_PARTIALS: every GPU task row has landed (resident, packet and cold staged are all enqueued
        // above), so one ascending-k gather replaces the atomic order. It sits before the peer and CPU adds, which
        // keeps the routed order GPU ascending k, then peer, then CPU.
        if (g.moe_partials_on && sc_rows <= 0) {
            nc_moe_gather_partials(g.d_moe_partials, g.d_task_of_pair, T, cfg.num_experts_per_tok, L,
                                   g.d_latent_accum, g.stream);
        }

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (sc_rows <= 0 && plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                double t = st ? nc_mono_ms() : 0.0;
                cudaEventSynchronize(peer.done_ev);
                if (st) stream_stats.gpu_sync_ms += nc_mono_ms() - t;
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        if (sc_rows <= 0 && !plan.cpu_groups.empty()) {
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            if (plan.cpu_async_started) {
                double t = st ? nc_mono_ms() : 0.0;
                cpu_pool->wait_groups_async();
                if (st) stream_stats.cpu_join_ms += nc_mono_ms() - t;
                plan.cpu_async_started = false;
            } else {
                const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                const float* h_lat_sync = sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in;
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
            g.cpu_ring_busy[plan.cpu_slot] = true;
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }

        if (sc_rows <= 0) {
            uint8_t* lat_q8 = (T <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
            nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
        }
        return launch_moe_promotions(g, m, cfg, T, plan, stats, err);
    }

    // Async non-blocking LRU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
    bool launch_moe_promotions(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg, int T,
                               MoeDispatchPlan& plan, NcStats& stats, std::string& err) {
        const bool st = stream_stats.enabled;
        if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            double t_promo = st ? nc_mono_ms() : 0.0;
            const int max_b = (T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                   : std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int launched = 0;
            for (int ci = 0; ci < max_b; ++ci) {
                int cand = plan.promote_candidates[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                int ri = g.promo_ring_cur;
                if (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) break;
                int victim_slot = -1;
                uint64_t best_ts = UINT64_MAX;
                for (int sl = 0; sl < m.vram_slots; ++sl) {
                    if (m.slot_to_expert[(size_t)sl] < 0) {
                        bool already_claimed = false;
                        for (int pi = 0; pi < launched; ++pi) {
                            if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                        }
                        if (!already_claimed) { victim_slot = sl; break; }
                    }
                    if (m.slot_to_expert[(size_t)sl] >= 0 &&
                        m.slot_last_use[(size_t)sl] <= safe_ts_cap &&
                        m.slot_last_use[(size_t)sl] < best_ts) {
                        best_ts = m.slot_last_use[(size_t)sl];
                        victim_slot = sl;
                    }
                }
                if (victim_slot < 0) break;
                int old_e = m.slot_to_expert[(size_t)victim_slot];
                if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                m.slot_to_expert[(size_t)victim_slot] = -1;
                // Nothing is written into the arena: promotion never grows the host budget, so a candidate whose
                // slice is past it is read from the GGUF into the pinned ring, after the event query above.
                {
                    std::string perr;
                    double t = st ? nc_mono_ms() : 0.0;
                    const bool ok = read_expert_blob(m, cand, cfg, g.h_promo_ring[ri], perr);
                    if (st) stream_stats.promo_read_ms += nc_mono_ms() - t;
                    if (!ok) { err = perr; return false; }
                }
                cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                g.h_promo_ring[ri], m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                m.expert_hits[(size_t)cand] = 0;
                ++launched;
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
            }
            if (st) stream_stats.promo_ms += nc_mono_ms() - t_promo;
        }
        return true;
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    bool run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       std::string& err, bool is_speculative_draft = false) {
        if (T <= 0) return true;
        const int H = cfg.dim;
        auto& m = mtp;
        if (!stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage)) {
            err = "failed to stage MTP token embeddings";
            return false;
        }
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T);
        }

        prefix_kv.on_mtp_write(m.pos, tok_ids, T, is_speculative_draft, checkpoints);
        run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T, nullptr, -1);
        m.pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        if (!sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan, err))
            return false;
        if (!finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan, err)) return false;

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
        return true;
    }

    bool run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      std::string& err, bool is_speculative_draft = false) {
        return run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, err,
                             is_speculative_draft);
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::reset_stats() {
    stats_.reset();
    if (impl_) impl_->stream_stats.begin(stats_);
}

void NcEngine::unload() {
    if (!impl_) return;
    // The read pipeline's threads come down FIRST, before any teardown below: the readers hold ring pointers,
    // arena pointers and borrow the GGUF descriptors. stop() frees nothing, because the last H2D copies out of
    // the ring are still queued and are only drained by the copy-stream sync further down (plan 5, f6).
    if (impl_->read_pipeline) impl_->read_pipeline->stop();
    // Clear capture state before the ring is freed so the accessors are truthful immediately.
    impl_->tap_capture = false;
    // Draft session owns device allocations through its owner: release them first, on the
    // session's allocation device, while the streams it must quiesce and the target state it
    // was sized against still exist. A release that cannot be verified parks the session, and
    // then nothing below runs: freeing a stream or target buffer under a record whose free
    // outcome is unknown is exactly what this ordering exists to prevent.
    if (impl_->dflash2_session) {
        Dflash2DraftSession& session = *impl_->dflash2_session;
        if (session.installed && !impl_->gpus.empty()) {
            // The draft session is bound to the head GPU (gpu_ids.back()), and that is the only device
            // the allocation can be on, so the fallback names the head card too: gpus[0] would be the
            // wrong card on a two-card load.
            const int session_device = session.facts.allocation_device >= 0
                ? session.facts.allocation_device : impl_->gpus.back().dev_id;
            if (cudaSetDevice(session_device) != cudaSuccess) {
                std::fprintf(stderr, "[nc] DFlash2 draft session: cudaSetDevice(%d) failed during unload: %s\n",
                             session_device, cudaGetErrorString(cudaGetLastError()));
            }
        }
        std::string session_err;
        const bool released = session.release(session_err);
        if (!released || session.holds_records()) {
            const Dflash2DraftSessionRecords rec = session.records();
            std::fprintf(stderr,
                         "[nc] DFlash2 draft session not released: %s | retained slots=%zu pending=%zu "
                         "unresolved=%zu adapter_live=%zu adapter_parked=%zu owned_bytes=%llu "
                         "unresolved_bytes=%llu device=%d; state session remains permanently parked in this process, "
                         "target teardown skipped, process restart required to reclaim device allocations\n",
                         session_err.c_str(), rec.bound_slots, rec.pending_frees, rec.unresolved_frees,
                         rec.adapter_live, rec.adapter_parked, (unsigned long long)rec.owned_bytes,
                         (unsigned long long)rec.unresolved_bytes, session.facts.allocation_device);
            return;
        }
        impl_->dflash2_session.reset();
    }
    // Draft weights borrow the target head, embedding table, tap ring and compute stream,
    // so reset the draft (selecting its stored device) before any target GPU or host teardown.
    // Failed release clears logical binding and retains slab ownership; keep the loader
    // object alive so a later unload() can retry while the engine object exists.
    if (impl_->dflash2 && impl_->dflash2->reset()) impl_->dflash2.reset();
    if (!impl_->eprof_path.empty() && cfg_.num_moe_layers > 0 && cfg_.num_experts > 0) {
        std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
        Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
        bool any_new = false;
        int moe_idx = 0;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const uint64_t h = bw.moe.profile_hits[(size_t)e];
                    if (h > 0) any_new = true;
                    uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                    dst = (dst * 7u) / 8u + h;
                }
            }
            moe_idx++;
        }
        if (any_new) Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
    }
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
    // Host staging for the cross-device capture is freed while the engine still knows its cards,
    // before the per-card records are torn down below.
    impl_->release_tap_staging();
    for (auto& g : impl_->gpus) {
        if (g.copy_stream) { cudaSetDevice(g.dev_id); cudaStreamSynchronize(g.copy_stream); }
    }
    // Only now, after every copy_stream above has drained, may the ring be unmapped: a queued H2D copy still
    // reading it is a use-after-free the driver need not catch. The O_DIRECT fds stay owned by gguf (borrowed
    // here, closed by gguf.close() below), so nothing here can close one twice. Both calls are idempotent.
    if (impl_->read_pipeline) {
        impl_->read_pipeline->free_ring();
        impl_->read_pipeline.reset();
    }
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (auto& g : impl_->gpus) g.free_all();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->mmproj.unload();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->checkpoints.clear();
    impl_->prefix_kv.clear();
    cur_pos_ = 0;
    active_tokens_.clear();
}

NcHostLink nc_probe_host_link(int dev) {
    NcHostLink r;
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return r; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        r.total_mem = prop.totalGlobalMem;
        r.sm_version = prop.major * 10 + prop.minor;
    }
    constexpr size_t kBig = 64ull << 20;
    constexpr size_t kSmall = 4096;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = cudaMallocHost(&h, kBig) == cudaSuccess && cudaMalloc(&d, kBig) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    if (ok) {
        std::memset(h, 0, kBig);
        ok = cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;                                   // warm-up
        std::vector<float> ms_runs;
        for (int i = 0; ok && i < 3; ++i) {
            float ms = 0.0f;
            ok = cudaEventRecord(e0, s) == cudaSuccess &&
                 cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            if (ok) ms_runs.push_back(ms);
        }
        std::vector<double> us;
        for (int i = 0; ok && i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(h, d, kSmall, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (ok && ms_runs.size() == 3 && !us.empty()) {
            std::sort(ms_runs.begin(), ms_runs.end());
            std::sort(us.begin(), us.end());
            if (ms_runs[1] > 0.0f) {
                r.h2d_gbs = (double)kBig / 1e9 / (ms_runs[1] / 1e3);
                r.d2h_small_us = us[us.size() / 2];
                r.ok = true;
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (s) cudaStreamDestroy(s);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
    return r;
}

bool NcEngine::dflash2_taps_enabled() const {
    // The ring lives on the head GPU: gpu_ids.back(). Single GPU that is gpus[0]; with the multi-GPU
    // opt-in it is the last card, whose stream also runs the final norm that fills the last slot.
    return impl_ && impl_->tap_capture && !impl_->gpus.empty() &&
           impl_->gpus.back().d_dflash2_taps != nullptr;
}

const uint16_t* NcEngine::dflash2_taps_device() const {
    if (!dflash2_taps_enabled()) return nullptr;
    return reinterpret_cast<const uint16_t*>(impl_->gpus.back().d_dflash2_taps);
}

const Dflash2DraftWeights* NcEngine::dflash2_weights() const {
    if (!impl_ || !impl_->dflash2 || !impl_->dflash2->is_loaded()) return nullptr;
    return impl_->dflash2.get();
}

Dflash2PromptAbsorbState NcEngine::dflash2_prompt_absorb_state(std::string& why) const {
    why.clear();
    // No session is the one benign absence: this run is capture-only by configuration, exactly as it
    // was before the draft existed, and nothing about it can be inconsistent. Everything below it is
    // a session that is present but cannot absorb, which the caller must refuse.
    if (!impl_ || !impl_->dflash2_session) return Dflash2PromptAbsorbState::NoSession;
    const Dflash2DraftSession& session = *impl_->dflash2_session;
    const bool weights_loaded = impl_->dflash2 != nullptr && impl_->dflash2->is_loaded();
    const Dflash2PromptAbsorbState state =
        session.prompt_absorb_state(weights_loaded, dflash2_taps_enabled(), (int64_t)cur_pos_);
    if (dflash2_prompt_absorb_state_benign(state)) return state;

    why = std::string("draft prompt absorb is unavailable: ") +
          dflash2_prompt_absorb_state_name(state);
    if (state == Dflash2PromptAbsorbState::ForwardFailed && !session.forward_failed_reason.empty())
        why += " (" + session.forward_failed_reason + ")";
    if (state == Dflash2PromptAbsorbState::RingNotContinuable) {
        why += " (cur_pos=" + std::to_string(cur_pos_) +
               " ring_phase=" + std::to_string((int)session.ring.phase) +
               " ring_from=" + std::to_string(session.ring.from) +
               " ring_end=" + std::to_string(session.ring.end) +
               " taps_fresh=" + (session.ring.taps_fresh ? "1" : "0") +
               " absorb_launched=" + (session.ring.absorb_launched ? "1" : "0") +
               " draft_started=" + (session.ring.draft_started ? "1" : "0") +
               " draft_residue=" + (session.ring.draft_residue ? "1" : "0") + ")";
    }
    if (session.parked && !session.park_reason.empty()) why += " (parked: " + session.park_reason + ")";
    // A server operator does not see the response body a client gets, so the refusal is also put on
    // stderr, once per request. That is the whole point of the classification: a session that is
    // present but cannot absorb used to be indistinguishable from a capture-only run, and the only
    // way to notice was that nothing happened.
    std::fprintf(stderr, "[nc] %s\n", why.c_str());
    return state;
}

bool NcEngine::dflash2_absorb_prefill_slice(int start, int rows, int prompt_end,
                                           std::string& err) {
    err.clear();
    if (!impl_ || !impl_->dflash2_session || !impl_->dflash2 || !impl_->dflash2->is_loaded()) {
        err = "prompt absorb: no loaded draft session absorbs this prefill";
        return false;
    }
    Dflash2DraftSession& session = *impl_->dflash2_session;
    if (!session.active()) {
        err = "prompt absorb: the draft session is not active";
        return false;
    }
    // A forward that failed after it began writing leaves rows of unknown content behind the ring,
    // so no absorb may start on top of them. The hook's readiness check already refuses this before
    // the first forward; this is the second net, for a caller that drives slices itself.
    if (session.forward_failed) {
        err = "prompt absorb: a previous forward failed after it had written device state" +
              (session.forward_failed_reason.empty() ? std::string()
                                                     : " (" + session.forward_failed_reason + ")");
        return false;
    }
    Dflash2SessionWorkspace ws;
    if (!session.workspace(ws, err)) return false;

    const int device = session.facts.compute_device;
    if (device < 0) {
        err = "prompt absorb: the session has no compute device";
        return false;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        err = "prompt absorb: cudaSetDevice(" + std::to_string(device) + ") failed";
        (void)cudaGetLastError();
        return false;
    }
    // The taps live on the target's one ring on the head GPU (gpu_ids.back()), and the session's
    // compute device is that card, so the absorb device and the tap pointer agree. A missing ring
    // while the session is active is a state inconsistency, not a slice to skip.
    const void* taps = dflash2_taps_device();
    if (taps == nullptr) {
        err = "prompt absorb: the target tap ring is missing while capture is enabled";
        return false;
    }

    Dflash2PromptAbsorbCtx ctx;
    ctx.weights = impl_->dflash2.get();
    ctx.plan = &session.plan;
    ctx.ws = &ws;
    ctx.taps = taps;
    ctx.taps_bytes = (uint64_t)nc_dflash2_tap_row_bytes() * session.plan.max_tap_rows;
    ctx.stream = reinterpret_cast<cudaStream_t>(session.compute_stream);
    ctx.cublas = reinterpret_cast<cublasHandle_t>(session.cublas);

    Dflash2PromptAbsorbDevice dev;
    dev.ctx = &ctx;
    dev.sync = &nc_dflash2_prompt_absorb_sync;
    dev.launch = &nc_dflash2_prompt_absorb_launch;
    dev.taps = taps;
    dev.target_device = device;

    Dflash2PromptAbsorbDriver driver{session.config, session.plan, session.ring, session.owner,
                                     session.plan.span, dev};
    return driver(NcPrefillSlice{0, start, rows, prompt_end}, err);
}

// ---------------------------------------------------------------------------------------------
// Opt-in draft probe: the engine-side seam of nc_dflash2_draft_step.hpp.
//
// One block, five device stages and one copy-back per call. Nothing here runs a target forward,
// records GDP history, builds a rollback descriptor or saves a prefix checkpoint: the probe is
// draft only, and cur_pos_, active_tokens_ and the target KV/MTP state are left untouched.
//
// The order, the bounds, the failure model and the poison/park rules live in the host step
// header; the gate (probe flag, session, weights, failed forward, stopped prefill, N, chunk, ring
// start, token, mapped mode, view identities) lives in nc_dflash2_draft_probe_wiring.hpp. This
// block resolves the engine's own pointers into the views the step validates and turns each stage
// into the one CUDA or cuBLAS call it names.
namespace {

struct Dflash2DraftStepCtx {
    Dflash2DraftSession* session = nullptr;
    const Dflash2DraftWeights* weights = nullptr;
    // The published draft config the session validated, and the engine's resolved chunk width.
    const Dflash2Config* cfg = nullptr;
    // One hidden row of F32 for the embedding gather, so the gather allocates nothing per row. Empty
    // for a BF16 table, which is the only case the gather does not need it in.
    std::vector<float> embed_scratch;
    float inv_t = 1.0f;
    // The copy-back targets when the plan declares seq and probs device-local: ordinary host
    // memory the acquire stage copies into, so no mapped-visibility property is assumed. Allocated
    // once per probe call so the acquire stage never allocates.
    // Sized with parentheses: brace init would make a two-element vector, not 16 zeroed words.
    std::vector<uint32_t> seq_host_staging =
        std::vector<uint32_t>(static_cast<size_t>(nc_dflash2_probe_seq_bytes / sizeof(uint32_t)), 0u);
    std::vector<float> probs_host_staging =
        std::vector<float>(static_cast<size_t>(nc_dflash2_probe_probs_bytes / sizeof(float)), 0.0f);
};

bool nc_dflash2_probe_stage_embed(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
    auto* c = static_cast<Dflash2DraftStepCtx*>(ctx);
    if (c == nullptr || c->session == nullptr || c->weights == nullptr) {
        err = "draft probe: the stage context is incomplete";
        return false;
    }
    if (call.views == nullptr || call.views->embed_table == nullptr || call.staging == nullptr) {
        err = "draft probe: stage_embed received no embedding table or no staging image";
        return false;
    }
    if (c->cfg == nullptr) {
        err = "draft probe: the stage context carries no draft config";
        return false;
    }
    // The row policy (row 0 the pending token, rows 1..15 the mask id) is the gather's own
    // contract; this call only names the token and the capacity the step already validated.
    return dflash2_stage_draft_embedding_rows(
        *c->cfg, *call.views->embed_table, static_cast<int>(call.pending_token),
        call.staging->host_rows, static_cast<std::size_t>(nc_dflash2_draft_step_rows),
        c->embed_scratch, err);
}

bool nc_dflash2_probe_upload(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
    (void)ctx;
    if (call.staging == nullptr || call.staging->host_rows == nullptr ||
        call.staging->device_rows == nullptr) {
        err = "draft probe: upload has no staged rows";
        return false;
    }
    const cudaError_t e = cudaMemcpyAsync(const_cast<void*>(call.staging->device_rows),
                                          call.staging->host_rows,
                                          static_cast<size_t>(nc_dflash2_probe_embed_bytes),
                                          cudaMemcpyHostToDevice,
                                          reinterpret_cast<cudaStream_t>(call.stream));
    if (e != cudaSuccess) {
        // The sticky error stays readable: the drain that follows an abort is the one place a
        // stream error is established, and clearing it here would hide it.
        err = std::string("draft probe: the staged-row upload failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool nc_dflash2_probe_compose(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
    auto* c = static_cast<Dflash2DraftStepCtx*>(ctx);
    if (c == nullptr || c->session == nullptr || c->weights == nullptr || call.views == nullptr ||
        call.plan == nullptr || call.compose_state == nullptr) {
        err = "draft probe: compose received an incomplete context";
        return false;
    }
    const Dflash2DraftStepViews& v = *call.views;
    if (v.shared == nullptr || v.rings == nullptr || v.embed == nullptr ||
        v.block_weights == nullptr) {
        err = "draft probe: compose received incomplete views";
        return false;
    }
    if (c->cfg == nullptr) {
        err = "draft probe: the stage context carries no draft config";
        return false;
    }
    Dflash2ComposeContext cc;
    cc.cfg = c->cfg;
    cc.weights = c->weights;
    cc.resid = static_cast<float*>(v.shared->resid);
    cc.resid_bytes = v.shared->resid_bytes;
    cc.x = reinterpret_cast<__nv_bfloat16*>(v.shared->x);
    cc.x_bytes = v.shared->x_bytes;
    cc.xc = reinterpret_cast<__nv_bfloat16*>(v.shared->xc);
    cc.xc_bytes = v.shared->xc_bytes;
    cc.dyn = reinterpret_cast<__nv_bfloat16*>(v.shared->dyn);
    cc.dyn_bytes = v.shared->dyn_bytes;
    cc.qkv = reinterpret_cast<__nv_bfloat16*>(v.shared->qkv);
    cc.qkv_bytes = v.shared->qkv_bytes;
    cc.q = reinterpret_cast<__nv_bfloat16*>(v.shared->q);
    cc.q_bytes = v.shared->q_bytes;
    cc.pm = static_cast<float*>(v.shared->pm);
    cc.pm_bytes = v.shared->pm_bytes;
    cc.pl = static_cast<float*>(v.shared->pl);
    cc.pl_bytes = v.shared->pl_bytes;
    cc.po = static_cast<float*>(v.shared->po);
    cc.po_bytes = v.shared->po_bytes;
    cc.attn = reinterpret_cast<__nv_bfloat16*>(v.shared->attn);
    cc.attn_bytes = v.shared->attn_bytes;
    cc.y = reinterpret_cast<__nv_bfloat16*>(v.shared->y);
    cc.y_bytes = v.shared->y_bytes;
    cc.gu = reinterpret_cast<__nv_bfloat16*>(v.shared->gu);
    cc.gu_bytes = v.shared->gu_bytes;
    cc.act = reinterpret_cast<__nv_bfloat16*>(v.shared->act);
    cc.act_bytes = v.shared->act_bytes;
    for (int i = 0; i < nc_dflash2_layers; ++i) cc.rings[i] = v.rings[i];
    cc.emb_rows = reinterpret_cast<const __nv_bfloat16*>(v.embed->emb_rows);
    cc.emb_rows_bytes = v.embed->emb_rows_bytes;
    cc.cublas = reinterpret_cast<cublasHandle_t>(call.cublas);
    cc.stream = reinterpret_cast<cudaStream_t>(call.stream);
    cc.device = call.device;
    return dflash2_compose_forward(cc, call.plan->compose_options, *call.compose_state, nullptr,
                                   &err);
}

bool nc_dflash2_probe_head(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
    auto* c = static_cast<Dflash2DraftStepCtx*>(ctx);
    if (c == nullptr || c->session == nullptr || c->weights == nullptr ||
        c->weights->target_head == nullptr || call.views == nullptr || call.plan == nullptr) {
        err = "draft probe: head received no borrowed target head";
        return false;
    }
    const Dflash2DraftStepViews& v = *call.views;
    if (v.head_facts == nullptr || v.head_buffers == nullptr) {
        err = "draft probe: head received incomplete views";
        return false;
    }
    if (c->cfg == nullptr) {
        err = "draft probe: the stage context carries no draft config";
        return false;
    }
    return nc_dflash2_head_project_bf16(
        reinterpret_cast<cublasHandle_t>(call.cublas), *c->cfg, *v.head_facts,
        call.plan->head_options,
        reinterpret_cast<const __nv_bfloat16*>(v.head_buffers->activation),
        v.head_buffers->activation_bytes,
        reinterpret_cast<__nv_bfloat16*>(v.head_buffers->logits), v.head_buffers->logits_bytes,
        *c->weights->target_head, v.head_buffers->activation_scratch,
        v.head_buffers->activation_scratch_bytes, reinterpret_cast<cudaStream_t>(call.stream),
        &err);
}

bool nc_dflash2_probe_hproj(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
    auto* c = static_cast<Dflash2DraftStepCtx*>(ctx);
    if (c == nullptr || c->session == nullptr || c->weights == nullptr || call.views == nullptr) {
        err = "draft probe: hproj received an incomplete context";
        return false;
    }
    const Dflash2DraftStepViews& v = *call.views;
    if (v.hproj_buffers == nullptr) {
        err = "draft probe: hproj received no buffer view";
        return false;
    }
    if (c->cfg == nullptr) {
        err = "draft probe: the stage context carries no draft config";
        return false;
    }
    return nc_dflash2_hproj_project_bf16(
        reinterpret_cast<cublasHandle_t>(call.cublas), *c->cfg,
        reinterpret_cast<const __nv_bfloat16*>(v.hproj_buffers->input),
        v.hproj_buffers->input_bytes,
        reinterpret_cast<__nv_bfloat16*>(v.hproj_buffers->output),
        v.hproj_buffers->output_bytes, c->weights->hidden_projection_weight, c->weights->slab,
        c->weights->slab_bytes, reinterpret_cast<cudaStream_t>(call.stream), &err);
}

bool nc_dflash2_probe_publish_seq0(void* ctx, const Dflash2DraftStepCall& call,
                                  std::string& err) {
    (void)ctx;
    if (call.mapped == nullptr || call.mapped->seq_host == nullptr ||
        call.mapped->seq_device == nullptr) {
        err = "draft probe: publish_seq0 has no mapped seq pair";
        return false;
    }
    // Host write first, then the whole 16 u32 range, so seq[0] and the fifteen slots the walk
    // overwrites travel as one copy and the device sees one coherent image.
    call.mapped->seq_host[0] = call.pending_token;
    const cudaError_t e = cudaMemcpyAsync(call.mapped->seq_device, call.mapped->seq_host,
                                          static_cast<size_t>(nc_dflash2_probe_seq_bytes),
                                          cudaMemcpyHostToDevice,
                                          reinterpret_cast<cudaStream_t>(call.stream));
    if (e != cudaSuccess) {
        err = std::string("draft probe: the seq[0] publish failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool nc_dflash2_probe_selector(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
    auto* c = static_cast<Dflash2DraftStepCtx*>(ctx);
    if (c == nullptr || c->session == nullptr || c->weights == nullptr || call.views == nullptr ||
        call.mapped == nullptr) {
        err = "draft probe: selector received an incomplete context";
        return false;
    }
    const Dflash2DraftStepViews& v = *call.views;
    if (v.selector == nullptr || v.codebooks == nullptr) {
        err = "draft probe: selector received incomplete views";
        return false;
    }
    if (c->cfg == nullptr) {
        err = "draft probe: the stage context carries no draft config";
        return false;
    }
    return nc_dflash2_selector_linear_bf16(
        reinterpret_cast<const __nv_bfloat16*>(v.selector->logits), v.selector->logits_bytes,
        static_cast<float*>(v.selector->pvals), v.selector->pvals_bytes,
        static_cast<uint32_t*>(v.selector->pids), v.selector->pids_bytes,
        static_cast<float*>(v.selector->tvals), v.selector->tvals_bytes,
        static_cast<uint32_t*>(v.selector->tids), v.selector->tids_bytes,
        reinterpret_cast<const __nv_bfloat16*>(v.selector->hid), v.selector->hid_bytes,
        reinterpret_cast<const __nv_bfloat16*>(v.codebooks->predecessor),
        reinterpret_cast<const __nv_bfloat16*>(v.codebooks->successor), v.codebooks->slab,
        v.codebooks->slab_bytes, static_cast<uint32_t*>(call.mapped->seq_device),
        nc_dflash2_probe_seq_bytes, static_cast<float*>(call.mapped->probs_device),
        nc_dflash2_probe_probs_bytes, *c->cfg, c->session->plan, c->inv_t,
        reinterpret_cast<cudaStream_t>(call.stream), &err);
}

bool nc_dflash2_probe_sync(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
    (void)ctx;
    const cudaError_t e = cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(call.stream));
    if (e != cudaSuccess) {
        // No cudaGetLastError() here: the park decision rests on this error, and clearing it
        // would erase the only record of what the device reported.
        err = std::string("draft probe: the draft stream did not drain: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool nc_dflash2_probe_acquire(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
    (void)ctx;
    if (call.mapped == nullptr || call.mapped->seq_host == nullptr ||
        call.mapped->probs_host == nullptr || call.mapped->seq_device == nullptr ||
        call.mapped->probs_device == nullptr) {
        err = "draft probe: acquire has no mapped pair to copy back";
        return false;
    }
    // Blocking copies after a successful drain: the host views are ordinary memory, so this is
    // the whole of the copy-back. seq[0] is included because the step checks it afterwards.
    cudaError_t e = cudaMemcpy(call.mapped->seq_host, call.mapped->seq_device,
                              static_cast<size_t>(nc_dflash2_probe_seq_bytes),
                              cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        err = std::string("draft probe: the seq copy-back failed: ") + cudaGetErrorString(e);
        return false;
    }
    e = cudaMemcpy(call.mapped->probs_host, call.mapped->probs_device,
                   static_cast<size_t>(nc_dflash2_probe_probs_bytes),
                   cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        err = std::string("draft probe: the probs copy-back failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

void nc_dflash2_probe_park(void* ctx, const char* stage, const std::string& reason) noexcept {
    // The park flag is set first and on its own, because the reason text is the only part that can
    // allocate: a park that could not store its reason still has to refuse every later draft.
    auto* c = static_cast<Dflash2DraftStepCtx*>(ctx);
    if (c == nullptr || c->session == nullptr) return;
    Dflash2DraftSession& s = *c->session;
    const bool first = !s.parked;
    s.parked = true;
    std::fprintf(stderr, "[nc] DFlash2 draft probe parked (%s): %s\n",
                 stage != nullptr ? stage : "unknown", reason.c_str());
    if (!first) return;
    try {
        s.park_reason = reason;
    } catch (...) {
        // A reason that cannot be stored must not turn a park into a terminate; the flag and the
        // stderr line above already say what happened.
    }
}

}  // namespace

// One opt-in draft block. Everything below resolving the engine's own pointers is the host step's
// decision: this function resolves, gates through nc_dflash2_draft_probe_wiring.hpp, and then
// hands the step eight device callbacks and one copy-back. See the declaration in nc_engine.hpp.
bool NcEngine::dflash2_draft_probe_step(int pending_token, Dflash2DraftStepResult& out,
                                        std::string& err) {
    err.clear();
    if (!impl_ || !impl_->dflash2_session || !impl_->dflash2 || !impl_->dflash2->is_loaded()) {
        err = "draft probe: no loaded draft session, so there is nothing to draft from";
        return false;
    }
    Dflash2DraftSession& session = *impl_->dflash2_session;
    const Dflash2DraftWeights& weights = *impl_->dflash2;
    Dflash2DraftStepCtx ctx;
    ctx.session = &session;
    ctx.weights = &weights;
    ctx.cfg = &session.config;
    ctx.inv_t = 1.0f;

    // The slot, weight and stream pointers below belong to the session's allocation device, and
    // the step's copies and cuBLAS calls run on it. A forward on another GPU can leave the current
    // device elsewhere, so name it here before any of them is used. Host only: nothing here
    // touches the ring, the plan or the buffers, so a refusal changes no state.
    const int device = session.facts.allocation_device;
    if (device < 0) {
        err = "draft probe: the session has no allocation device";
        return false;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        err = "draft probe: cudaSetDevice(" + std::to_string(device) + ") failed";
        (void)cudaGetLastError();
        return false;
    }

    struct Slot {
        void* ptr = nullptr;
        uint64_t bytes = 0;
    };
    auto slot = [&](const char* name, Slot& s) -> bool {
        s.ptr = dflash2_owner_slot_ptr(session.owner, name, &s.bytes);
        if (s.ptr == nullptr || s.bytes == 0) {
            err = std::string("draft probe: the draft buffer session holds no ") + name + " slot";
            return false;
        }
        return true;
    };

    Slot resid, x, xc, dyn, qkv, q, pm, pl, po, attn, y, gu, act;
    Slot emb_rows, emb_rows_host, logits, hid, pval, pid, tval, tid, seq_slot, probs_slot;
    Dflash2ComposeRingActuals rings[nc_dflash2_layers];

    if (!slot("resid", resid) || !slot("x", x) || !slot("xc", xc) || !slot("dyn", dyn) ||
        !slot("qkv", qkv) || !slot("q", q) || !slot("pm", pm) || !slot("pl", pl) ||
        !slot("po", po) || !slot("attn", attn) || !slot("y", y) || !slot("gu", gu) ||
        !slot("act", act) || !slot("emb_rows", emb_rows) || !slot("emb_rows_host", emb_rows_host) ||
        !slot("logits", logits) || !slot("hid", hid) || !slot("pval", pval) ||
        !slot("pid", pid) || !slot("tval", tval) || !slot("tid", tid))
        return false;
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        const std::string k = "k_ring." + std::to_string(i);
        const std::string v = "v_ring." + std::to_string(i);
        Slot ks, vs;
        if (!slot(k.c_str(), ks) || !slot(v.c_str(), vs)) return false;
        rings[(size_t)i].k_ring = ks.ptr;
        rings[(size_t)i].k_ring_bytes = ks.bytes;
        rings[(size_t)i].v_ring = vs.ptr;
        rings[(size_t)i].v_ring_bytes = vs.bytes;
    }
    // The state buffers' plan shape, read from the plan the session validated (never from the
    // flag). find_entry is the selector validator's own lookup, so the engine and the validator
    // read one table.
    Dflash2ProbeMappedLookup mapped_lookup;
    {
        const Dflash2BufferEntry* seq_plan =
            dflash2_selector_detail::find_entry(session.plan, "seq");
        const Dflash2BufferEntry* probs_plan =
            dflash2_selector_detail::find_entry(session.plan, "probs");
        mapped_lookup.seq_plan_ownership = seq_plan ? seq_plan->ownership
                                                    : Dflash2BufferOwnership::DraftHostMapped;
        mapped_lookup.probs_plan_ownership = probs_plan ? probs_plan->ownership
                                                        : Dflash2BufferOwnership::DraftHostMapped;
    }

    // The host side of the pair: the probe's own staging for a device-local plan, the owner slot
    // otherwise. A device-local plan's owner slot holds the device pointer, so using it here would
    // re-create the host/device identity the wiring gate refuses. A missing slot is a refusal in
    // the gate, not a null to work around.
    if (mapped_lookup.both_state_entries_device_local()) {
        mapped_lookup.seq_host = ctx.seq_host_staging.data();
        mapped_lookup.seq_host_bytes = static_cast<uint64_t>(ctx.seq_host_staging.size()) *
                                      sizeof(uint32_t);
        mapped_lookup.probs_host = ctx.probs_host_staging.data();
        mapped_lookup.probs_host_bytes = static_cast<uint64_t>(ctx.probs_host_staging.size()) *
                                        sizeof(float);
        mapped_lookup.seq_host_is_probe_staging = true;
        mapped_lookup.probs_host_is_probe_staging = true;
    } else {
        seq_slot.ptr = dflash2_owner_slot_ptr(session.owner, "seq", &seq_slot.bytes);
        probs_slot.ptr = dflash2_owner_slot_ptr(session.owner, "probs", &probs_slot.bytes);
        mapped_lookup.seq_host = static_cast<uint32_t*>(seq_slot.ptr);
        mapped_lookup.seq_host_bytes = seq_slot.bytes;
        mapped_lookup.probs_host = static_cast<float*>(probs_slot.ptr);
        mapped_lookup.probs_host_bytes = probs_slot.bytes;
    }
    mapped_lookup.seq_host_found = mapped_lookup.seq_host != nullptr;
    mapped_lookup.probs_host_found = mapped_lookup.probs_host != nullptr;
    {
        const Dflash2AllocRecord* seq_rec = dflash2_alloc_adapter_find(session.adapter, "seq");
        if (seq_rec != nullptr && seq_rec->device_ptr != nullptr) {
            mapped_lookup.seq_device = seq_rec->device_ptr;
            mapped_lookup.seq_device_bytes = seq_rec->bytes;
            mapped_lookup.seq_device_found = true;
        }
        const Dflash2AllocRecord* probs_rec = dflash2_alloc_adapter_find(session.adapter, "probs");
        if (probs_rec != nullptr && probs_rec->device_ptr != nullptr) {
            mapped_lookup.probs_device = probs_rec->device_ptr;
            mapped_lookup.probs_device_bytes = probs_rec->bytes;
            mapped_lookup.probs_device_found = true;
        }
    }

    // Views, all resolved from the owner slots and the loaded draft weights.
    Dflash2EmbeddingSource embed_table;
    if (!weights.embedding_actuals(embed_table, err)) return false;
    Dflash2HeadWeightActuals head_weight;
    if (!weights.head_actuals(head_weight, err)) return false;
    Dflash2HeadBufferActuals head_buffers;
    if (!weights.head_buffer_actuals(x.ptr, x.bytes, logits.ptr, logits.bytes, head_buffers, err))
        return false;
    Dflash2HprojWeightActuals hproj_weight;
    if (!weights.hproj_actuals(hproj_weight, err)) return false;
    Dflash2HprojBufferActuals hproj_buffers;
    hproj_buffers.input = x.ptr;
    hproj_buffers.input_bytes = x.bytes;
    hproj_buffers.output = hid.ptr;
    hproj_buffers.output_bytes = hid.bytes;
    hproj_buffers.scratch = nullptr;
    hproj_buffers.scratch_elems = 0;

    Dflash2BlockWeightsActuals block_weights = dflash2_draft_block_weight_actuals(weights);
    Dflash2BlockBufferActuals shared;
    shared.resid = static_cast<float*>(resid.ptr);
    shared.resid_bytes = resid.bytes;
    shared.x = x.ptr;
    shared.x_bytes = x.bytes;
    shared.xc = xc.ptr;
    shared.xc_bytes = xc.bytes;
    shared.dyn = dyn.ptr;
    shared.dyn_bytes = dyn.bytes;
    shared.qkv = qkv.ptr;
    shared.qkv_bytes = qkv.bytes;
    shared.q = q.ptr;
    shared.q_bytes = q.bytes;
    shared.pm = static_cast<float*>(pm.ptr);
    shared.pm_bytes = pm.bytes;
    shared.pl = static_cast<float*>(pl.ptr);
    shared.pl_bytes = pl.bytes;
    shared.po = static_cast<float*>(po.ptr);
    shared.po_bytes = po.bytes;
    shared.attn = attn.ptr;
    shared.attn_bytes = attn.bytes;
    shared.y = y.ptr;
    shared.y_bytes = y.bytes;
    shared.gu = gu.ptr;
    shared.gu_bytes = gu.bytes;
    shared.act = act.ptr;
    shared.act_bytes = act.bytes;

    if (weights.layers.empty() || weights.layers[0].input_layernorm == nullptr) {
        err = "draft probe: the loaded draft weights carry no layer 0 input layernorm";
        return false;
    }
    Dflash2ComposeEmbedActuals embed;
    embed.emb_rows = emb_rows.ptr;
    embed.emb_rows_bytes = emb_rows.bytes;
    embed.weight = weights.layers[0].input_layernorm;

    Dflash2SelectorCodebookActuals codebooks;
    codebooks.slab = weights.slab;
    codebooks.slab_bytes = weights.slab_bytes;
    codebooks.predecessor = weights.predecessor_codebook;
    codebooks.successor = weights.successor_codebook;
    Dflash2SelectorBufferActuals selector;
    selector.logits = logits.ptr;
    selector.logits_bytes = logits.bytes;
    selector.pvals = pval.ptr;
    selector.pvals_bytes = pval.bytes;
    selector.pids = pid.ptr;
    selector.pids_bytes = pid.bytes;
    selector.tvals = tval.ptr;
    selector.tvals_bytes = tval.bytes;
    selector.tids = tid.ptr;
    selector.tids_bytes = tid.bytes;
    selector.hid = hid.ptr;
    selector.hid_bytes = hid.bytes;
    // The selector runs on the declared device buffers; in copy-back mode those are the real
    // device allocations, not the host views. The plan agrees: with the device-state opt-in it
    // declares seq and probs DraftDevice, and without it both are the pinned mapped entries.
    selector.seq = mapped_lookup.seq_device;
    selector.seq_bytes = nc_dflash2_probe_seq_bytes;
    selector.probs = mapped_lookup.probs_device;
    selector.probs_bytes = nc_dflash2_probe_probs_bytes;

    const bool table_bf16 = embed_table.qtype == NcQuantType::BF16;
    if (!table_bf16) {
        if (session.config.hidden_size <= 0) {
            err = "draft probe: the draft config has no hidden size to size the gather scratch";
            return false;
        }
        ctx.embed_scratch.assign(static_cast<size_t>(session.config.hidden_size), 0.0f);
    }

    Dflash2ProbeWiringRequest req;
    req.pre.probe_present = opts_.dflash2_draft_probe;
    req.pre.session_installed = session.installed;
    req.pre.session_parked = session.parked;
    req.pre.weights_loaded = weights.is_loaded();
    req.pre.forward_failed = session.forward_failed;
    // A prefill that stopped before its last slice leaves fresh taps, a launched absorb or a
    // pending absorb behind. That is the same evidence the ring start rule refuses on, named
    // here as its own cause so the refusal reads as what happened.
    req.pre.prefill_stopped = session.ring.phase == Dflash2RingPhase::PendingAbsorb ||
                              session.ring.taps_fresh || session.ring.absorb_launched ||
                              session.ring.absorb_origin != Dflash2RingAbsorbOrigin::None;
    req.pre.cur_pos = static_cast<int64_t>(cur_pos_);
    req.pre.pending_token = pending_token;
    req.pre.vocab_size = session.config.vocab_size;
    req.pre.requested_drafts = opts_.dflash2_draft_probe_count;
    req.pre.max_chunk = opts_.max_chunk;
    req.pre.ring = &session.ring;
    req.mapped = mapped_lookup;
    req.views.head_activation = head_buffers.activation;
    req.views.head_activation_bytes = head_buffers.activation_bytes;
    req.views.head_logits = head_buffers.logits;
    req.views.head_logits_bytes = head_buffers.logits_bytes;
    req.views.hproj_input = hproj_buffers.input;
    req.views.hproj_input_bytes = hproj_buffers.input_bytes;
    req.views.hproj_output = hproj_buffers.output;
    req.views.hproj_output_bytes = hproj_buffers.output_bytes;
    req.views.shared_x = x.ptr;
    req.views.shared_x_bytes = x.bytes;
    req.views.embed_rows = emb_rows.ptr;
    req.views.embed_rows_bytes = emb_rows.bytes;
    req.views.staging_host_rows = emb_rows_host.ptr;
    req.views.staging_host_rows_bytes = emb_rows_host.bytes;
    req.views.staging_device_rows = emb_rows.ptr;
    req.views.staging_device_rows_bytes = emb_rows.bytes;
    req.views.selector_logits = logits.ptr;
    req.views.selector_logits_bytes = logits.bytes;
    req.views.selector_hid = hid.ptr;
    req.views.selector_hid_bytes = hid.bytes;
    req.views.selector_seq = mapped_lookup.seq_device;
    req.views.selector_probs = mapped_lookup.probs_device;
    req.views.embed_table_bf16 = table_bf16;
    req.views.staging_scratch = table_bf16 ? nullptr : ctx.embed_scratch.data();
    req.views.staging_scratch_bytes =
        table_bf16 ? 0ULL : static_cast<uint64_t>(ctx.embed_scratch.size()) * sizeof(float);
    req.views.hidden_size = session.config.hidden_size;

    Dflash2ProbeWiringPlan wiring;
    if (!dflash2_draft_probe_wiring(req, wiring, err)) return false;

    Dflash2DraftStepViews views;
    views.embed_table = &embed_table;
    views.block_weights = &block_weights;
    views.shared = &shared;
    views.rings = rings;
    views.embed = &embed;
    views.head_facts = &weights.target_bind_facts;
    views.head_weight = &head_weight;
    views.head_buffers = &head_buffers;
    views.hproj_weight = &hproj_weight;
    views.hproj_buffers = &hproj_buffers;
    views.codebooks = &codebooks;
    views.selector = &selector;
    views.inv_t = ctx.inv_t;

    const int session_device = session.facts.allocation_device;
    Dflash2DraftStepRequest request;
    request.cfg = &session.config;
    request.plan = &session.plan;
    request.facts.max_chunk = opts_.max_chunk;
    request.facts.device = session_device;
    request.facts.stream_device = session_device;
    request.facts.handle_device = session_device;
    request.facts.stream = session.compute_stream;
    request.facts.cublas = session.cublas;
    // Stated, not measured: these are the session's own borrowed handles by construction, and a
    // null one is refused by the step before any device call.
    request.facts.stream_is_session_compute = true;
    request.facts.handle_is_session_borrow = true;
    request.facts.tree_mode = false;
    request.facts.kv_snapshots = false;
    request.facts.use_shortlist = false;
    request.facts.mtp_active = false;
    request.facts.lookup_active = false;
    request.facts.suffix_active = false;
    request.staging = wiring.staging;
    request.mapped = wiring.mapped;
    request.views = views;
    request.requested_slots = wiring.requested_drafts;
    request.anchor = wiring.anchor;
    request.cur_pos = wiring.anchor;
    request.pending_token = pending_token;

    Dflash2DraftStepDevice dev;
    dev.ctx = &ctx;
    dev.stage_embed = &nc_dflash2_probe_stage_embed;
    dev.upload = &nc_dflash2_probe_upload;
    dev.compose = &nc_dflash2_probe_compose;
    dev.head = &nc_dflash2_probe_head;
    dev.hproj = &nc_dflash2_probe_hproj;
    dev.publish_seq0 = &nc_dflash2_probe_publish_seq0;
    dev.selector = &nc_dflash2_probe_selector;
    dev.sync = &nc_dflash2_probe_sync;
    dev.acquire = &nc_dflash2_probe_acquire;
    dev.park = &nc_dflash2_probe_park;

    // A local Idle compose record: the probe builds its own read of the rings, so it starts from a
    // clean state and leaves the step's Launched one behind instead of reusing a caller's.
    Dflash2ComposeState compose;
    Dflash2DraftStepResult result;
    if (!dflash2_draft_step(session.ring, compose, request, dev, result, err)) return false;
    out = result;
    return true;
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    if (impl_->dflash2 && impl_->dflash2->has_pending_slab()) {
        err = "DFlash2 draft slab from a previous unload remains allocated; retry unload() before loading again";
        return false;
    }
    // A draft buffer session that survived unload() could not be released: its device
    // allocations are still recorded there, and loading another target over it would lose
    // the only record of them. Refuse until the release is verified.
    if (impl_->dflash2_session) {
        const Dflash2DraftSessionRecords rec = impl_->dflash2_session->records();
        err = "DFlash2 draft session from a previous load is still retained (slots=" +
              std::to_string(rec.bound_slots) + " adapter_live=" + std::to_string(rec.adapter_live) +
              " pending=" + std::to_string(rec.pending_frees) + " unresolved=" +
              std::to_string(rec.unresolved_frees + rec.adapter_parked) +
              "); retained session requires process restart because release could not be verified";
        return false;
    }
    opts_ = opts;
    // --host-experts-gb / --host-total-gb: the load's single host-arena counter, the total host ledger, and
    // the counters a request-time stream read increments. The flags themselves are validated at the has-value
    // level here; a bad value is an argument error (exit 2 in nc_main.cpp) that this check repeats so no other
    // caller can smuggle one past it. The total cap is set before any host allocation so every charge below is
    // checked against it; the fixed slack is charged first, so a cap too small for the slack alone refuses here.
    impl_->host_budget = Impl::NcHostBudget{};
    if (opts.host_experts_cap_gib > 0.0) {
        impl_->host_budget.set = true;
        impl_->host_budget.experts_set = true;
        impl_->host_budget.cap_b = (uint64_t)(opts.host_experts_cap_gib * 1073741824.0);
    }
    if (opts.host_total_cap_gib > 0.0) {
        impl_->host_budget.set = true;
        impl_->host_budget.total_set = true;
        impl_->host_budget.total_cap_b = (uint64_t)(opts.host_total_cap_gib * 1073741824.0);
        if (!impl_->host_budget.charge(nc_host_total_slack_bytes, "the fixed host slack", err)) return false;
    }
    impl_->req_stats = &stats_;
    const bool capture_taps = opts.capture_dflash2_taps || !opts.dflash2_dir.empty();
    // Opt-in --dflash2-multi-gpu: capture on two compute GPUs, ring on the head GPU. It only changes
    // anything while capture runs, so a load without capture behaves exactly as before.
    const bool taps_multi_gpu = capture_taps && opts.dflash2_multi_gpu;
    {
        const char* eg = std::getenv("STRATA_NC_CUDA_GRAPH");   // used only when --cuda-graph is not given
        impl_->seg_graphs_on = opts.cuda_graph >= 0 ? opts.cuda_graph != 0 : (eg != nullptr && std::atoi(eg) != 0);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        if (impl_->seg_graphs_on) {
            std::fprintf(stderr, "[nc] --cuda-graph requires ROCm 6.2+ (hipEventRecordExternal); disabled on this HIP build\n");
            impl_->seg_graphs_on = false;
        }
#endif
        if (impl_->seg_graphs_on) std::fprintf(stderr, "[nc] --cuda-graph: GDP decode / verify segments run as CUDA graphs\n");
    }
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    // --host-experts-gb streams overflow experts through the GGUF pread descriptor, so it needs a GGUF
    // checkpoint. Refused here, before any expert allocation; a safetensors reader would be a separate device.
    if (!impl_->is_gguf && opts.host_experts_cap_gib > 0.0) {
        err = "--host-experts-gb needs a GGUF checkpoint; this model is safetensors";
        return false;
    }
    if (!impl_->is_gguf && opts.host_total_cap_gib > 0.0) {
        err = "--host-total-gb needs a GGUF checkpoint; this model is safetensors";
        return false;
    }
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    if (opts.kv_type != NcKvType::BF16 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    impl_->max_eb_total = impl_->eb.total();
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.resize((size_t)cfg_.num_experts);
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->tap_capture = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }
    // Probe argument gate: the count/conflict decision again, here on the same facts nc_main.cpp used, so a
    // caller that fills NcEngineOpts directly (a test, a future launcher) cannot reach a load with a probe whose
    // count is out of 1..15, whose weights are missing, or that is combined with drafting or a tap dump. Refused
    // before GPU device setup and before any allocation. An absent probe answers true without reading the count.
    {
        std::string probe_err;
        if (!nc_tensorfold_draft_probe_flags_ok(opts.dflash2_draft_probe, opts.dflash2_draft_probe_count,
                                                opts.dflash2_dir, opts.load_mtp, opts.lookup_min_match,
                                                opts.dump_taps_dir, probe_err)) {
            err = probe_err;
            return false;
        }
        // The device-state opt-in only shapes a probe, and a caller that fills NcEngineOpts directly
        // never passed main's argument block. Same parity rule, refused here so it cannot reach a load.
        if (opts.dflash2_probe_device_state && !opts.dflash2_draft_probe) {
            err = "--dflash2-draft-probe-device-state needs --dflash2-draft-probe N: it only shapes the "
                  "probe's seq/probs plan, so on its own it would change nothing";
            return false;
        }
    }
    // Early draft gate: validate draft config, checkpoint header and host plan before any
    // GPU device setup or allocation, and tie them to the target geometry.
    if (!opts.dflash2_dir.empty()) {
        impl_->dflash2 = std::make_unique<Dflash2DraftWeights>();
        if (!impl_->dflash2->preflight(opts.dflash2_dir, cfg_.num_blocks(), cfg_.dim,
                                       cfg_.vocab_size, err))
            return false;
    }
    // Tap capture gate: after parsed config, host setup, cudaGetDeviceCount and validated gpu_ids;
    // before GPU device setup (cudaSetDevice/props/streams/cublas) and device allocations. The
    // multi-GPU opt-in is the only thing that widens the one-GPU rule, and it never allows a peer.
    if (!nc_dflash2_tap_load_opts_ok(capture_taps, (int)opts.gpu_ids.size(), opts.peer_device,
                                     cfg_.num_blocks(), cfg_.dim, err, taps_multi_gpu))
        return false;
    // The same combination the CLI refuses, refused again here for a caller that fills NcEngineOpts
    // directly: the opt-in has nothing to spread without capture.
    {
        std::string multi_err;
        if (!nc_dflash2_multi_gpu_flags_ok(opts.dflash2_multi_gpu, opts.dflash2_dir,
                                           opts.capture_dflash2_taps, multi_err)) {
            err = multi_err;
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    // The opt-in names a second card. With one card loaded it is a no-op by construction: the ring is
    // on gpu_ids.back(), which is that card, so every slot is the same-device route. It stays a notice
    // rather than a refusal on purpose - the same command line then works whether or not the second card
    // is present - but it is never silent, so a run that expected two cards is visible in the log.
    if (taps_multi_gpu && n_gpus == 1 && !opts.quiet)
        std::fprintf(stderr, "[nc] --dflash2-multi-gpu: only one GPU is loaded, so the capture runs on it "
                             "unchanged and no tap is copied between cards\n");
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
        // STRATA_NC_ATOMICS_PIN: this is the engine's only handle on the served path, so the pin here covers every
        // cublasGemmEx the model runs. The solution table owns a second handle of its own and pins it there. HIP only:
        // the switch and its shim live in the HIP header, so the CUDA tree keeps the backend it had.
#if defined(STRATA_USE_HIP)
        if (nc_atomics_pin_enabled()) cublasSetAtomicsMode(g.cublas, CUBLAS_ATOMICS_NOT_ALLOWED);
#endif
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    // STRATA_NC_MOE_PARTIALS shape gate: what is refused here is only what a per-card gather cannot express.
    if (nc_moe_partials_mode() != NcMoePartials::off) {
        // One table and one task-row map PER CARD, not one for the run: expert layers are split across the cards, so
        // a card only ever dispatches its own MoE layers and refills its own map. A run with two cards therefore pays
        // the table on each card that owns at least one MoE layer, and the headroom test below is per card. The only
        // shapes still refused are the ones a per-card gather cannot express: a peer expert tier (rows accumulate on
        // the main card outside its map) and the layer-major super-chunk visit (its batches rebase task rows).
        if (opts.peer_device >= 0) {
            err = "STRATA_NC_MOE_PARTIALS cannot run with --peer-device/--peer-auto: the peer expert tier "
                  "accumulates on the main card outside this table";
            return false;
        }
        // The K-quant expert kernels accumulate with their own atomicAdd and are not routed through this table. The
        // expert tensors are inspected here, before any of them is loaded, so a K-quant model is refused by name
        // instead of running with an accumulation that would never be gathered.
        if (impl_->is_gguf) {
            for (int b = 0; b < cfg_.num_blocks(); ++b) {
                if (cfg_.blocks[(size_t)b].ffn != FfnKind::MOE) continue;
                const auto* tu = impl_->gguf.find("blk." + std::to_string(b) + ".ffn_up_exps.weight");
                const auto* td = impl_->gguf.find("blk." + std::to_string(b) + ".ffn_down_exps.weight");
                if (tu == nullptr || td == nullptr) continue;
                if (nc_qtype_is_kquant(tu->qtype) || nc_qtype_is_kquant(td->qtype)) {
                    err = "STRATA_NC_MOE_PARTIALS needs MXFP4 routed experts: layer " + std::to_string(b) +
                          " holds K-quant experts, whose grouped kernels accumulate with their own atomicAdd";
                    return false;
                }
            }
        }
    }
    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        const int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        if (!impl_->host_budget.charge((uint64_t)nb, "the token embedding", err)) return false;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        if (!impl_->host_budget.charge((uint64_t)(emb_elems * 2), "the token embedding", err)) return false;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    // Pre-allocation estimates only: no VRAM is reserved here, draft runtime buffers
    // are not allocated, and later cudaMalloc calls can still fail.
    const uint64_t draft_reserve = impl_->dflash2 ? impl_->dflash2->required_slab_bytes() : 0;
    uint64_t model_bytes = 0;
    if (taps_multi_gpu) {
        // The opt-in leaves the routed experts in host RAM, so they do not compete for the two cards'
        // VRAM: the per-tensor list is collected and the expert tensors are left out of the figure
        // (nc_dflash2_weights.hpp, nc_dflash2_host_expert_tensor_name).
        std::vector<std::pair<std::string, uint64_t>> model_tensors;
        model_tensors.reserve(impl_->is_gguf ? impl_->gguf.tensors().size() : impl_->st.tensors.size());
        if (impl_->is_gguf) {
            for (const auto& kv : impl_->gguf.tensors())
                model_tensors.emplace_back(kv.first, (uint64_t)kv.second.nbytes);
        } else {
            for (const auto& kv : impl_->st.tensors)
                model_tensors.emplace_back(kv.first, (uint64_t)kv.second.nbytes);
        }
        model_bytes = nc_dflash2_estimate_model_bytes(model_tensors, true);
    } else if (impl_->is_gguf) {
        for (const auto& kv : impl_->gguf.tensors()) model_bytes += (uint64_t)kv.second.nbytes;
    } else {
        for (const auto& kv : impl_->st.tensors) model_bytes += (uint64_t)kv.second.nbytes;
    }
    // The opt-in probe allocates the four 6-row GDP history buffers that the legacy path allocates only for MTP or
    // suffix lookup, so their bytes belong in the estimate that picks the auto chunk and checks headroom. The rows
    // stay nc_verify_legacy_rows: the probe fills a prefix of the 6-row buffers, it never widens them.
    if (opts.dflash2_draft_probe) {
        const uint64_t hist_qkv_b = ((uint64_t)cfg_.gdp_q_dim() * 3u + (uint64_t)cfg_.gdp_k_dim() * 3u +
                                     (uint64_t)cfg_.gdp_v_dim() * 3u) * 2u;
        const uint64_t hist_ssm_b = (uint64_t)cfg_.gdp_n_v_heads * (uint64_t)cfg_.gdp_v_head_dim *
                                    (uint64_t)cfg_.gdp_qk_head_dim * 4u;
        model_bytes += (uint64_t)cfg_.num_gdp_layers * (uint64_t)nc_verify_legacy_rows * (hist_qkv_b + hist_ssm_b);
    }
    const uint64_t kv_row_b = (uint64_t)nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
    const uint64_t kv_est = (uint64_t)opts.max_ctx * (uint64_t)cfg_.num_dsa_layers *
                            (2ULL * kv_row_b + (uint64_t)cfg_.dsa_head_dim * 2ULL);
    const char* dflash_extra = draft_reserve > 0
        ? (capture_taps ? "draft slab and tap capture" : "draft slab")
        : "tap capture";
    int Tmax = opts.max_chunk;
    if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        const bool allow_1024 = (opts.peer_device >= 0 || n_gpus > 1 || sum_free_b >= (20ULL << 30));
        uint64_t need_b = 0;
        // --superchunk: the S-wide carrier is allocated before the pool, so the auto chunk must be chosen as if
        // that much model was larger, or the boot would plan a chunk it cannot then hold (design 4.3). The figure
        // is computed from the same allocation table the carrier uses; S is 0 here when the flag is off.
        model_bytes += nc_superchunk_bytes(opts.superchunk_tokens, cfg_, n_gpus);
        if (!dflash2_auto_max_chunk_estimate((uint64_t)sum_free_b, model_bytes, kv_est,
                                             draft_reserve, capture_taps, allow_1024, Tmax,
                                             need_b, err))
            return false;
        if ((draft_reserve > 0 || capture_taps) && (uint64_t)sum_free_b <= need_b) {
            err = std::string("insufficient free VRAM for target plus DFlash2 ") + dflash_extra +
                  ": free=" + std::to_string(sum_free_b) + " need=" + std::to_string(need_b);
            return false;
        }
    } else if (draft_reserve > 0 || capture_taps) {
        Dflash2LoadVramEstimate est;
        if (!dflash2_load_vram_estimate(model_bytes, kv_est, draft_reserve, capture_taps,
                                        (uint64_t)Tmax, est, err))
            return false;
        // free_vram[] is this process's per-card figure before any of the model was placed, so the
        // headroom is every listed card's free bytes after its own reserve: the first card only on the
        // single-GPU path (unchanged), the sum of both under the multi-GPU opt-in, where dense, KV,
        // taps and the draft slab are spread over the two cards.
        const uint64_t rb = (uint64_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        const std::vector<uint64_t> free_vram64(free_vram.begin(), free_vram.end());
        const uint64_t avail_b = nc_dflash2_estimate_avail_bytes(free_vram64, rb, taps_multi_gpu);
        if (avail_b <= est.total_bytes) {
            err = std::string("insufficient free VRAM for target plus DFlash2 ") + dflash_extra +
                  ": free=" + std::to_string(avail_b) + " need=" + std::to_string(est.total_bytes);
            return false;
        }
    }
    // --decode-chunk: raise the resolved chunk to cover the decode forward width, after the VRAM estimate above (which
    // must keep seeing the prefill Tmax it was computed from) and before the host charge and pinned allocations below
    // (which must be as wide as the rows a decode pass writes). Capped at the 6-row verify window.
    if (opts.decode_chunk > 0)
        Tmax = std::max(Tmax, std::min(opts.decode_chunk, nc_verify_legacy_rows));
    opts_.max_chunk = Tmax;

    // Also the width of every S*K routing/task array below, so it is resolved once here, above the block loop.
    const int K = cfg_.num_experts_per_tok;
    // STRATA_NC_MOE_PARTIALS: the task-row map and the per-expert k list, sized from the resolved chunk, which
    // never changes afterwards.
    if (nc_moe_partials_mode() != NcMoePartials::off) {
        impl_->gpu_bucket_ks.resize((size_t)cfg_.num_experts);
        impl_->cpu_bucket_ks.resize((size_t)cfg_.num_experts);
    }
    // --superchunk: S is fixed here, beside the resolved chunk, because the S-wide carrier below is allocated
    // before the expert pool and its bytes therefore come out of the pool's budget (design 2.1, 4.3). Everything
    // that cannot express a layer-major visit is refused by name rather than half-supported (design 7.1).
    {
        int S = opts.superchunk_tokens;
        if (S > 0) {
            if (S < Tmax || (S % Tmax) != 0) {
                err = "--superchunk " + std::to_string(S) + " is not a multiple of the resolved chunk " +
                      std::to_string(Tmax) + " (S must be >= chunk and a whole number of chunks; S == chunk is "
                      "the identity arm)";
                return false;
            }
            if (opts.elastic) {
                err = "--superchunk cannot run with --elastic: the KV <-> expert borrowing has no room for the "
                      "S-wide carrier";
                return false;
            }
            if (opts.peer_device >= 0) {
                err = "--superchunk cannot run with --peer-device/--peer-auto: the asymmetric peer expert tier "
                      "has no layer-major form";
                return false;
            }
            if (opts.load_mtp) {
                err = "--superchunk cannot run with --mtp: MTP KV population is keyed on the chunk boundary";
                return false;
            }
            if (opts.lookup_min_match > 0) {
                err = "--superchunk cannot run with --lookup: the suffix drafter's tables are charged and used "
                      "per chunk";
                return false;
            }
            if (opts.dflash2_draft_probe) {
                err = "--superchunk cannot run with --dflash2-draft-probe: the probe history is a 6-row bracket";
                return false;
            }
            if (capture_taps || !opts.dflash2_dir.empty()) {
                err = "--superchunk cannot run with --tensorfold-weights (tap capture): one forward must be one "
                      "chunk while capture is on";
                return false;
            }
            if (!opts.dump_taps_dir.empty()) {
                err = "--superchunk cannot run with --dump-taps: the parity dump covers one chunk only";
                return false;
            }
            // A K-quant MoE quantizes the latent over n_tokens into chunk*K-sized scratch (d_moe_lat_q8,
            // d_moe_glat_q8, d_moe_inter_q8) when the grouped path runs with T > 6, so one expert's token list must
            // stay within chunk*K. S == chunk never exceeds it; a wider S can, and would overrun. K-quant experts
            // exist only in a GGUF, and the loader sets is_kquant from the expert tensor pair, so the pair is read
            // here from the same tensors before any of them is loaded.
            if (S > Tmax && impl_->is_gguf) {
                for (int b = 0; b < n_blocks; ++b) {
                    if (cfg_.blocks[(size_t)b].ffn != FfnKind::MOE) continue;
                    const auto* tu = impl_->gguf.find("blk." + std::to_string(b) + ".ffn_up_exps.weight");
                    const auto* td = impl_->gguf.find("blk." + std::to_string(b) + ".ffn_down_exps.weight");
                    if (tu == nullptr || td == nullptr) continue;
                    if (nc_qtype_is_kquant(tu->qtype) || nc_qtype_is_kquant(td->qtype)) {
                        err = "--superchunk " + std::to_string(S) + " cannot run this K-quant model: the grouped "
                              "expert kernels quantize the latent into chunk*K-sized scratch, so S must equal the "
                              "chunk " + std::to_string(Tmax) + " (layer " + std::to_string(b) + ")";
                        return false;
                    }
                }
            }
            if (S > Tmax * K) {
                err = "--superchunk " + std::to_string(S) + " exceeds chunk*K = " + std::to_string(Tmax * K) +
                      ": one expert's token list must fit the staged intermediate";
                return false;
            }
            if (nc_moe_partials_mode() != NcMoePartials::off) {
                err = "--superchunk cannot run with STRATA_NC_MOE_PARTIALS: a layer-major visit rebases its task "
                      "rows per batch, so one token's routed partials can straddle two launches";
                return false;
            }
        }
        impl_->sc_tokens = S;
        impl_->sc_row_cap = S > 0 ? Tmax * K : 0;
        // The streamed-expert tables are chunk*K entries wide whether or not the cold stage is enabled; the
        // executor bounds a streamed batch by the smaller of this and the stage's row budget.
        impl_->sc_cold_rows = impl_->sc_row_cap;
    }
    // Probe chunk gate, and only now: Tmax is the chunk the load settled on (an explicit --chunk or the 256..4096
    // the VRAM headroom picked), never the parsed 0. N + 1 rows (N draft slots plus the base row) must fit one probe
    // chunk. This is a refusal, not a clamp: drafting fewer slots than asked would hide a --chunk too small for the
    // request. The live 5-draft cap is not judged here; it clamps to N_eff at run time.
    {
        std::string probe_err;
        if (!nc_tensorfold_draft_probe_chunk_ok(opts.dflash2_draft_probe, opts.dflash2_draft_probe_count,
                                                Tmax, probe_err)) {
            err = probe_err;
            return false;
        }
        if (opts.dflash2_draft_probe && !opts.quiet) {
            const int eff = nc_tensorfold_draft_probe_effective_drafts(opts.dflash2_draft_probe,
                                                                      opts.dflash2_draft_probe_count, Tmax);
            std::fprintf(stderr, "[nc] --dflash2-draft-probe: requested N=%d effective N_eff=%d of %d produced "
                                 "slots (chunk=%d, live verify cap=%d); no verified drafts are claimed\n",
                         opts.dflash2_draft_probe_count, eff, nc_tensorfold_draft_probe_produced_slots, Tmax,
                         nc_max_verify_drafts_live);
        }
    }
    // Opt-in probe history, decided only after both probe gates above passed: the argument gate (weights, count, the
    // two inherited conflicts) and the resolved-chunk gate. A probe that reaches the block loop may allocate the four
    // 6-row GDP history buffers the legacy path allocates only for MTP / suffix lookup, WITHOUT setting load_mtp,
    // lookup_min_match or mtp.loaded. An absent probe leaves this false, so every condition below is the one it was,
    // and a capture-only load still leaves the histories null.
    const bool probe_hist = opts.dflash2_draft_probe;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;

    {
        const uint64_t emb_stage_b = (uint64_t)Tmax * (uint64_t)H * sizeof(uint16_t);
        const uint64_t bridge_b = (uint64_t)Tmax * (uint64_t)R * (uint64_t)H * sizeof(float);
        if (!impl_->host_budget.charge(emb_stage_b, "the pinned embedding stage", err)) return false;
        if (!impl_->host_budget.charge(bridge_b, "the pinned streams bridge", err)) return false;
    }
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        // Row width of the per-token scratch this load allocates: the resolved chunk, or the super-chunk when one
        // is armed (design 3.5). Only the buffers a layer-major visit must hold for all S rows take it; every
        // per-call scratch (d_moe_inter, the K-quant images, d_router_logits, the mixers, the GDP/DSA scratch)
        // stays chunk-wide because those calls still run one sub-chunk at a time.
        const size_t sT = (size_t)(impl_->sc_tokens > 0 ? impl_->sc_tokens : Tmax);
        if (!(g.d_streams       = g.dev_alloc<float>(sT * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        // The capture ring exists once, on the head GPU (gpu_ids.back(), the card that runs the final
        // norm and holds the output head). Single GPU: gi == 0 is that card. Multi-GPU opt-in: the
        // non-head card's captures are copied into this one ring.
        if (capture_taps && gi == n_gpus - 1 &&
            !(g.d_dflash2_taps = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * (size_t)nc_dflash2_tap_count * (size_t)H, err)))
            return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>(sT * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>(sT * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>(sT * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads, err))) return false;
        const size_t idx_tile_rows = (size_t)std::min(Tmax, GpuCtx::IDX_TILE);
        if (!(g.d_idx_scores       = g.dev_alloc<float>(idx_tile_rows * (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)2052 + (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk         = g.dev_alloc<int32_t>((size_t)Tmax * cfg_.dsa_topk, err))) return false;
        const size_t max_split_slots = std::max<size_t>((size_t)Tmax, 64u);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.hidden_dim, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * I, err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>(sT * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>(sT * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>(sT * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>(sT * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>(sT * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        // STRATA_NC_MOE_PARTIALS: the deterministic accumulation table, one per card that owns a MoE layer, reused by
        // every layer and every launch on the stream. Only a card whose block span holds a MoE layer ever dispatches
        // one, so only that card pays; a card with dense blocks alone gets no table, its pointer stays null, and every
        // kernel there stays on its atomic path. That is what makes a two-card run affordable: one table per card.
        bool card_runs_moe = false;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (cfg_.blocks[(size_t)b].ffn == FfnKind::MOE) { card_runs_moe = true; break; }
        }
        // The MTP head is its own MoE layer set and always runs on the head card, whatever blocks that card owns.
        if (cfg_.has_mtp && opts.load_mtp && gi == n_gpus - 1) card_runs_moe = true;
        if (nc_moe_partials_mode() != NcMoePartials::off && card_runs_moe) {
            // Allocated here on purpose: the table must be charged before the expert pool is sized, because the pool
            // is greedy (slots = budget / per-layer expert bytes) and would otherwise plan slots the table then takes
            // and fail the allocation late. The consequence is that the table is a charge on the EXPERT-RESIDENCY
            // budget, not on the post-load free VRAM: the pool simply plans that many fewer slots, which is why the
            // cheap fit test here can only guard the allocation itself and the residency cost is reported at the
            // pool instead. See the STRATA_NC_MOE_PARTIALS report block next to slots_per_layer.
            const uint64_t tab_b = (uint64_t)Tmax * (uint64_t)K * (uint64_t)L * sizeof(float);
            const uint64_t map_b = (uint64_t)Tmax * (uint64_t)K * sizeof(int32_t);
            const uint64_t reserve_b = (uint64_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            size_t pre_b = 0, pre_tot_b = 0;
            NC_CUDA_CHECK(cudaMemGetInfo(&pre_b, &pre_tot_b));
            if ((uint64_t)pre_b < tab_b + map_b + reserve_b) {
                err = "STRATA_NC_MOE_PARTIALS: the " + std::to_string(tab_b >> 20) + " MiB partial table plus its " +
                      std::to_string(map_b >> 20) + " MiB task map plus the " + std::to_string(reserve_b >> 20) +
                      " MiB reserve do not fit GPU " + std::to_string(g.dev_id) + "'s free " +
                      std::to_string(pre_b >> 20) + " MiB at chunk " + std::to_string(Tmax) +
                      "; drop --chunk or leave the switch off";
                return false;
            }
            if (!(g.d_moe_partials  = g.dev_alloc<float>((size_t)Tmax * K * L, err))) return false;
            if (!(g.d_task_of_pair  = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
            g.moe_partials_on = (nc_moe_partials_mode() == NcMoePartials::on);
        }

        // S*K entries, not chunk*K: a layer-major visit routes S rows at once, about 0.43*S*K of them distinct.
        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>(sT * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>(sT * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>(sT * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>(sT * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>(sT * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>(sT * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>(sT * K, err))) return false;
        if (impl_->is_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            g.act_q8_bytes = (size_t)6 * nc_act_img_col_bytes(max_act_k);
            if (!(g.d_act_q8       = g.dev_alloc<uint8_t>(g.act_q8_bytes, err))) return false;
            if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        const size_t sd2h_cap = Impl::single_d2h_ids_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + Impl::single_d2h_wts_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + (size_t)GpuCtx::SINGLE_D2H_MAX_T * (size_t)L * sizeof(float);
        {
            // The S-wide rows are the ones a layer-major visit hands to the host at once; the CPU pool ring and
            // d_latent_cpu_in stay chunk-wide because the pool is called one sub-chunk batch at a time (design 6.2).
            const uint64_t stk = (uint64_t)sT * (uint64_t)K;
            const uint64_t stl = (uint64_t)sT * (uint64_t)L;
            const uint64_t tl = (uint64_t)Tmax * (uint64_t)L;
            const uint64_t pinned_b =
                stk * sizeof(int32_t) * 2 + stl * sizeof(float) + tl * sizeof(float) +
                stk * sizeof(void*) * 4 + stk * sizeof(float) * 2 + stk * sizeof(GpuExpertGroup) + (uint64_t)sd2h_cap +
                (uint64_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket) +
                (uint64_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket) +
                (uint64_t)GpuCtx::CPU_OUT_RING * tl * sizeof(float);
            // A layer-major visit also pins the one group batch it rebases per expert launch.
            const uint64_t sc_grp_b = (impl_->sc_tokens > 0)
                ? (uint64_t)std::min((size_t)GpuCtx::SC_GROUP_BATCH,
                                     (size_t)Tmax * (size_t)K) * sizeof(GpuExpertGroup)
                : 0u;
            if (!impl_->host_budget.charge(pinned_b + sc_grp_b, "the per-GPU pinned routing buffers", err)) return false;
        }
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)sT * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)sT * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)sT * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)sT * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)sT * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)sT * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)sT * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)sT * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)sT * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)sT * K * sizeof(GpuExpertGroup)));
        // STRATA_NC_MOE_PARTIALS: this card's task-row map, sized from the same resolved Tmax as its device copy.
        if (nc_moe_partials_mode() != NcMoePartials::off)
            g.h_task_of_pair.assign((size_t)Tmax * (size_t)K, (int32_t)-1);
        if (impl_->sc_tokens > 0) {
            // One batch of rebased groups plus its S-local task ids and weights; sized by the chunk*K rows
            // d_moe_inter can hold, because a batch never runs more groups than that (design 3.3).
            const size_t sc_grp = std::min((size_t)GpuCtx::SC_GROUP_BATCH, (size_t)Tmax * (size_t)K);
            NC_CUDA_CHECK(cudaMallocHost(&g.h_sc_groups, sc_grp * sizeof(GpuExpertGroup)));
            if (!(g.d_sc_groups = g.dev_alloc<GpuExpertGroup>(sc_grp, err))) return false;
            // The pinned batch is single-buffered, so the copy that reads it has to be watched before it is
            // rewritten: created here, used only by launch_superchunk_experts.
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_sc_groups, cudaEventDisableTiming));
        }
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(sd2h_cap, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_router_d2h, sd2h_cap));
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        if (!(g.d_group_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        // Level-2 stage timers, created only when the level asks for them: a level 0/1 load allocates no event, so
        // its default path is byte-identical (rule 12). CUDA_ERROR_NOT_SUPPORTED would arrive here as -209
        // (HIP_ERROR_NotSupported) on a card whose event timing is unavailable.
        if (impl_->stream_stats.perf) {
            for (int i = 0; i < GpuCtx::TRUNK_PAIRS * 2; ++i)
                NC_CUDA_CHECK(cudaEventCreate(&g.ev_trunk[i]));
            for (int i = 0; i < GpuCtx::MOE_PAIRS * 2; ++i)
                NC_CUDA_CHECK(cudaEventCreate(&g.ev_moe[i]));
            // The DSA and WY pairs are sized from this card's own placement, not from a fixed 32: two pairs per DSA
            // block plus one per GDP block, so an explicit --split that moves all eight DSA blocks onto one card
            // cannot outgrow the pool. cudaEventCreate with timing enabled: the events above disable it.
            // The spec read is cfg_.blocks: this pass runs before impl_->blocks is resized and filled (that happens
            // after this per-GPU loop), so impl_->blocks is empty here and indexing it reads out of address 0 -
            // a level-2 boot segfaulted on exactly that. cfg_.blocks is the same BlockSpec set (impl_->blocks[b].spec
            // is a copy of it), it is fully loaded before load() runs, and the placement spans index it already.
            {
                int need = 0;
                for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
                    const auto& spec = cfg_.blocks[(size_t)b];
                    need += (spec.mixer == MixerKind::DSA_MQA) ? 2 : ((spec.mixer == MixerKind::GDP) ? 1 : 0);
                }
                if (need > GpuCtx::DSAWY_SLOTS_MAX) {
                    if (!opts.quiet)
                        std::fprintf(stderr, "[nc] STRATA_NC_STREAM_STATS=%d needs %d DSA/WY pairs on card %d but the "
                                             "pool holds %d: DSA and WY stages stay off for this boot\n",
                                     nc_stream_stats_level(), need, g.dev_id, (int)GpuCtx::DSAWY_SLOTS_MAX);
                    need = 0;
                }
                // need == 0 is either a card with no DSA and no GDP block (the fill writes nothing) or the refusal
                // above, which cleared need because the span does not fit the pool. The second case must not fill:
                // the slots it would write are past DSAWY_SLOTS_MAX, and dsawy_n stays 0 so nothing would read them.
                if (need > 0) {
                    int slot = 0;
                    for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
                        const auto& spec = cfg_.blocks[(size_t)b];
                        if (spec.mixer == MixerKind::DSA_MQA) {
                            g.dsawy[slot].layer = b; g.dsawy[slot].role = GpuCtx::DSAWY_IDX; ++slot;
                            g.dsawy[slot].layer = b; g.dsawy[slot].role = GpuCtx::DSAWY_MQA; ++slot;
                        } else if (spec.mixer == MixerKind::GDP) {
                            g.dsawy[slot].layer = b; g.dsawy[slot].role = GpuCtx::DSAWY_WY; ++slot;
                        }
                    }
                }
                for (int i = 0; i < need * 2; ++i) NC_CUDA_CHECK(cudaEventCreate(&g.ev_dsawy[i]));
                g.dsawy_n = need;
            }
            // STRATA_NC_DSA_PROBE: the per-call ring of gate 0 item 4, sized from the calls one layer issues at this
            // chunk width, T / IDX_TILE: two pairs per call is 512 pairs (1024 events) at 8k and 1024 pairs (2048
            // events) at 16k, which is the size the split needs. Created only when the variable names this block.
            {
                const int pb = nc_dsa_probe_block();
                const bool owns = pb >= placement_.block_start[(size_t)gi] && pb < placement_.block_end[(size_t)gi] &&
                                  cfg_.blocks[(size_t)pb].mixer == MixerKind::DSA_MQA;
                if (owns) {
                    const int calls = (Tmax + GpuCtx::IDX_TILE - 1) / GpuCtx::IDX_TILE;
                    const int pairs = std::min(calls * 2, 4096);
                    g.ev_probe = (cudaEvent_t*)std::calloc((size_t)pairs * 2, sizeof(cudaEvent_t));
                    if (g.ev_probe == nullptr) {
                        std::fprintf(stderr, "[nc] STRATA_NC_DSA_PROBE=%d: the %d-pair ring did not allocate: probe "
                                             "off\n", pb, pairs);
                    } else {
                        int made = 0;
                        for (; made < pairs * 2; ++made)
                            if (cudaEventCreate(&g.ev_probe[made]) != cudaSuccess) break;
                        if (made < pairs * 2) {
                            for (int i = 0; i < made; ++i) cudaEventDestroy(g.ev_probe[i]);
                            std::free(g.ev_probe);
                            g.ev_probe = nullptr;
                            std::fprintf(stderr, "[nc] STRATA_NC_DSA_PROBE=%d: only %d of %d events were created: "
                                                 "probe off\n", pb, made, pairs * 2);
                        } else {
                            g.probe_pairs = pairs;
                        }
                    }
                }
            }
            g.trunk_pair_n = 0;
            g.moe_pair_n = 0;
            g.stage_ev_inited = true;
        }
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
        if (impl_->sc_tokens > 0) {
            // Free VRAM with the carrier already taken out: the pool split and the dense-cache keep_b below both
            // read cudaMemGetInfo again, so nothing is subtracted there a second time. This is where a carrier
            // that does not fit is refused (design 7.1), before any expert is placed.
            const size_t sc_reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb1 <= sc_reserve_b) {
                err = "--superchunk " + std::to_string(impl_->sc_tokens) + " does not fit on GPU " +
                      std::to_string(g.dev_id) + ": " + std::to_string(fb1 >> 20) +
                      " MiB free after the carrier, the reserve alone is " + std::to_string(sc_reserve_b >> 20) +
                      " MiB";
                return false;
            }
            if (!opts.quiet) {
                const double sc_mib = (double)(sT * nc_superchunk_row_bytes(cfg_)) / 1048576.0;
                std::fprintf(stderr,
                             "[nc] super-chunk: S=%d sub=%d (%d sub-chunks), carrier %.0f B/token = %.1f MiB on "
                             "GPU %d, %.1f MiB free after it\n",
                             impl_->sc_tokens, Tmax, impl_->sc_tokens / Tmax, (double)nc_superchunk_row_bytes(cfg_),
                             sc_mib, g.dev_id, (double)fb1 / 1048576.0);
            }
        }
    }
    // Cross-device ring writes need a stream on the head card that only they use (copy_stream carries the
    // non-blocking MoE LRU promotions). Created only when the capture really spans two cards, so a
    // single-GPU load creates nothing and behaves exactly as before.
    if (taps_multi_gpu && n_gpus > 1) {
        int prev_device = 0;
        NC_CUDA_CHECK(cudaGetDevice(&prev_device));
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus.back().dev_id));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&impl_->dflash2_tap_ring_stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaSetDevice(prev_device));
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0 || probe_hist) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp || opts.lookup_min_match > 0 || probe_hist) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)6 * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(64, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(64, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>(1, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>(1024, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>(1024 + 64, err))) return false;

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (!impl_->alloc_dsa_cache(gl, m.cache, cfg_, opts, err)) return false;
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // --nc-read-ring: decided ONCE here, before the per-card loop that charges and allocates the cold stage,
    // because a card must not allocate its own payload buffers when the ring will hold that payload instead.
    // A layer that reads from another GGUF directory (the MTP head's own file) keeps the synchronous read, and it
    // stages inline into slot 0 of whatever ring exists: arming the ring only when EVERY MoE layer reads this
    // directory is what keeps that inline staging and the piped batches off one buffer, with no branch mid-request.
    // The test is taken from the load state, not from loaded expert weights: no expert layer is loaded at this
    // point (both loads run further down), and the one MoE layer whose weights can come from another file is the
    // MTP head, which impl_->has_mtp_gguf names exactly.
    const bool every_moe_here = !(opts.load_mtp && impl_->has_mtp_gguf);
    const bool ring_wanted = opts.read.slots > 0 && impl_->max_eb_total > 0 && impl_->sc_tokens <= 0 &&
                             !opts.elastic && every_moe_here;

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+), Turing sm_75 FP16-TC scratch, or Pascal sm_61 FP32-SIMT scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            need = std::max(max_q, f32_io_need);
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        // Exact FP32 WY chunked GDP prefill scratch: reuse d_fp8_deq or d_idx_scores at 0 extra VRAM when large enough,
        // else allocate a compact 64-tok sub-batch workspace (~18 MiB for Nano, ~30 MiB for Flash).
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
            const size_t idx_bytes = (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * (size_t)opts.max_ctx * sizeof(float);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
                g.d_gdp_wy = g.d_idx_scores;
                g.gdp_wy_bytes = idx_bytes;
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear(); // non-fatal: fall back seamlessly to sequential k_gdp_recurrence_128x8
            }
            // Warm cuBLAS strided-batched FP32 SGEMM handle once at load so first pp512 never pays ~50ms cold init!
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one,
                                          wf, 16, 256,
                                          wf + 256, 16, 256,
                                          &zero,
                                          wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            if (!impl_->host_budget.charge((uint64_t)GpuCtx::PROMO_RING * (uint64_t)impl_->max_eb_total,
                                           "the pinned promotion ring", err)) return false;
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        const char* pcie_cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_cold_mode = pcie_cold_env ? std::atoi(pcie_cold_env) : -1; // -1=auto, 0=off, 1=force
        bool enable_cold_stage = false;
        int cold_min_t = 32;
        if (Tmax >= 32 && nc_tc_ok(g.sm_version) && impl_->max_eb_total > 0 && !impl_->blocks.empty()) {
            if (pcie_cold_mode > 0) {
                enable_cold_stage = true;
                cold_min_t = 32;
            } else if (pcie_cold_mode < 0 && opts.peer_device < 0) {
                // Quick 2ms 16 MiB pinned H2D PCIe bandwidth probe: PCIe Gen4/5 x16 (>=22 GB/s) beats CPU AVX2;
                // PCIe Gen3 / x8 (<22 GB/s) or Peer multi-GPU stays on 3-way CPU AVX2 with 0 MiB staging VRAM.
                constexpr size_t PROBE_B = 16ULL << 20;
                void *h_pr = nullptr, *d_pr = nullptr;
                if (cudaMallocHost(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
                    std::memset(h_pr, 0, PROBE_B);
                    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
                    cudaEventCreate(&pe0);
                    cudaEventCreate(&pe1);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe0, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe1, g.copy_stream);
                    cudaEventSynchronize(pe1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, pe0, pe1);
#if defined(STRATA_USE_HIP)
                    {
                        // HIP events around async copies give 0 or absurd times on some Windows drivers: time the copies on the host clock instead
                        // (warm copy first, then three timed 16 MiB copies, all synchronized).
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int r = 0; r < 3; ++r) cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        ms = (float)(s * 1e3 * (2.0 / 3.0));   // the formula below counts 2 copies
                    }
#endif
                    const double gbps = (ms > 1e-3f) ? ((2.0 * (double)PROBE_B) / ((double)ms * 1e6)) : 0.0;
                    cudaEventDestroy(pe0);
                    cudaEventDestroy(pe1);
                    const int eff_cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
                    if (gbps >= 36.0) {
                        enable_cold_stage = true;
                        cold_min_t = 32;
                    } else if (gbps >= 22.0 && Tmax >= 512 && eff_cpu_thr <= 12) {
                        enable_cold_stage = true;
                        cold_min_t = 512;
                    }
                    std::fprintf(stderr, "[nc]   GPU %d PCIe H2D probe: %.1f GB/s (CPU=%d thr) -> cold-expert GPU prefill %s\n",
                                 g.dev_id, gbps, eff_cpu_thr, enable_cold_stage ? "ON" : "OFF (CPU AVX2)");
                }
                if (d_pr) cudaFree(d_pr);
                if (h_pr) cudaFreeHost(h_pr);
            }
        }
        // --host-experts-gb: a streamed expert is staged through this buffer at any T and on HIP (where the
        // resident-cold gate above is false), and with the flag set a missing stage means an overflow expert has
        // nowhere to run. The perf gate and probe above stay exactly as they were; only this second decision is
        // added, so a run without the flag allocates nothing new.
        // max_eb_total == 0 means the model has no routed expert at all, so nothing can overflow and there is no
        // buffer to size: the stage is neither forced nor needed.
        const bool host_budget_stage = (opts.host_experts_cap_gib > 0.0) && impl_->max_eb_total > 0;
        const bool host_total_stage = (opts.host_total_cap_gib > 0.0) && impl_->max_eb_total > 0;
        if ((host_budget_stage || host_total_stage) && !enable_cold_stage) {
            if (pcie_cold_mode == 0) {
                err = host_budget_stage
                    ? "STRATA_PCIE_COLD_PREFILL=0 disables the cold staging buffer that --host-experts-gb needs to "
                      "read an expert past the host budget; unset it or raise --host-experts-gb"
                    : "STRATA_PCIE_COLD_PREFILL=0 disables the cold staging buffer that --host-total-gb needs to "
                      "read an expert past the host budget; unset it or raise --host-total-gb";
                return false;
            }
            enable_cold_stage = true;
            cold_min_t = 32;
        }
        if (enable_cold_stage) {
            // The floor is the routing width, and std::clamp(x, lo, hi) is undefined when lo > hi: a model with
            // more than 32 experts per token would hit that through the old literal 4/32 clamp.
            const int floor_sl = std::max(4, cfg_.num_experts_per_tok);
            const int cslots = std::min(std::max((int)((32ULL << 20) / impl_->max_eb_total), floor_sl), 32);
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            // --nc-read-ring: the ring replaces this card's payload buffers with one shared ring, charged once
            // by the creation block further down, so only the per-card tables and the single inline batch are
            // charged here (plan 3.3, d5). With the ring off this is today's two payload buffers, byte for byte.
            const bool ring_on = ring_wanted;
            // STRATA_NC_COLD_STAGE_DEPTH: the deeper ring is this card's own staging. Under the read ring the
            // device buffer is the ring's own two-slot mapping (batch & 1), nothing indexes above slot 1, so the
            // depth stays 2 there instead of allocating buffers no consumer would use.
            g.cold_stage_depth = ring_on ? GpuCtx::COLD_STAGE_BUFS : nc_cold_stage_depth();
            {
                const uint64_t tables_b = (uint64_t)g.cold_stage_depth *
                    ((uint64_t)max_tk * sizeof(GpuExpertGroup) +
                     (uint64_t)max_tk * sizeof(int32_t) +
                     (uint64_t)max_tk * sizeof(float));
                // One batch's payload either way: the ring's two-batch ping-pong pair, or this card's own
                // buffers plus the single inline batch that the off arm and a decode call stage through.
                const uint64_t payload_b = ring_on
                    ? (uint64_t)cslots * (uint64_t)impl_->max_eb_total
                    : (uint64_t)g.cold_stage_depth * (uint64_t)cslots * (uint64_t)impl_->max_eb_total;
                if (!impl_->host_budget.charge(tables_b + payload_b,
                                               "the pinned cold staging buffers", err)) return false;
            }
            bool ok_cold = true;
            if (ring_on) {
                ok_cold = cudaMallocHost(&g.h_cold_inline, (size_t)cslots * impl_->max_eb_total) == cudaSuccess;
                if (!ok_cold) err.clear();
            }
            for (int bi = 0; bi < g.cold_stage_depth && ok_cold; ++bi) {
                const bool h_payload = !ring_on && cudaMallocHost(&g.h_cold_stage[bi], (size_t)cslots * impl_->max_eb_total) == cudaSuccess;
                ok_cold = (ring_on || h_payload) &&
                          cudaMallocHost(&g.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) == cudaSuccess &&
                          cudaMallocHost(&g.h_cold_tok[bi], max_tk * sizeof(int32_t)) == cudaSuccess &&
                          cudaMallocHost(&g.h_cold_wt[bi], max_tk * sizeof(float)) == cudaSuccess &&
                          (g.d_cold_stage[bi]  = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err)) &&
                          (g.d_cold_groups[bi] = g.dev_alloc<GpuExpertGroup>(max_tk, err)) &&
                          (g.d_cold_tok[bi]    = g.dev_alloc<int32_t>(max_tk, err)) &&
                          (g.d_cold_wt[bi]     = g.dev_alloc<float>(max_tk, err));
                if (!ok_cold) {
                    // Silent today (the run continues with no stage); with the host budget that silence means
                    // every overflow expert has nowhere to run, so it is a load refusal naming the buffer.
                    if (!host_budget_stage && !host_total_stage) {
                        err.clear();
                        break;
                    }
                    err = std::string(host_budget_stage ? "--host-experts-gb" : "--host-total-gb") +
                          " needs the cold staging buffer on GPU " +
                          std::to_string(g.dev_id) + " and its allocation failed" +
                          (err.empty() ? std::string(" (host pinned allocation)") : ": " + err);
                    return false;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_compute[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_compute[bi], g.stream));
            }
            if (ok_cold) {
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = cold_min_t;
            }
        }
    }

    // --nc-read-ring: ONE ring, one stager and W readers for the whole load, charged once here, after the per-card
    // loop and before the derived arena cap below, so the arena shrinks by exactly the ring's size (plan 3.3).
    // Ring 0 allocates nothing, starts no thread and opens no fd: the block is skipped entirely.
    impl_->read_pipeline_serv.assign(impl_->gpus.size(), -1);
    // The layer-major super-chunk visit keeps its own synchronous staging and its own payload buffers, so the
    // ring is not created beside it: the two consumers would have to share one slot layout (plan 3.4, f12).
    if (opts.read.slots > 0 && impl_->sc_tokens > 0 && !opts.quiet) {
        std::fprintf(stderr, "[nc] read pipeline: not armed, the super-chunk visit stages its own cold experts\n");
    }
    // --elastic borrows the expert pool between VRAM and host pages on its own schedule, so the ring's slot
    // credits would not describe the buffers it hands the readers (plan f12: fall through, do not refuse).
    if (opts.read.slots > 0 && opts.elastic && !opts.quiet) {
        std::fprintf(stderr, "[nc] read pipeline: not armed, --elastic keeps the synchronous read\n");
    }
    if (opts.read.slots > 0 && !every_moe_here && !opts.quiet) {
        std::fprintf(stderr,
                     "[nc] read pipeline: not armed, an MoE layer reads another GGUF directory (MTP head)\n");
    }
    if (ring_wanted) {
        std::vector<int> serv_devs;
        int serv_cslots = 0;
        for (size_t gi = 0; gi < impl_->gpus.size(); ++gi) {
            const GpuCtx& g = impl_->gpus[gi];
            if (g.cold_stage_slots <= 0) continue;
            impl_->read_pipeline_serv[gi] = (int)serv_devs.size();
            serv_devs.push_back(g.dev_id);
            serv_cslots = g.cold_stage_slots;
        }
        if (serv_devs.empty()) {
            err = "read pipeline: no card has a cold staging buffer to read into; drop --nc-read-ring or set "
                  "STRATA_PCIE_COLD_PREFILL=1";
            return false;
        }
        const int ring = std::min(opts.read.slots, NC_RING_MAX_SLOTS);
        const uint64_t ring_b = (uint64_t)ring * (uint64_t)serv_cslots * (uint64_t)impl_->max_eb_total;
        if (!impl_->host_budget.charge(ring_b, "the cold-read ring", err)) return false;
        impl_->read_pipeline = std::make_unique<NcReadPipeline>();
        std::string rp_err;
        if (!impl_->read_pipeline->init(opts.read, impl_->max_eb_total, serv_cslots, serv_devs,
                                        &impl_->gguf, rp_err)) {
            err = "read pipeline: " + rp_err;
            impl_->read_pipeline.reset();
            return false;
        }
        impl_->read_pipeline_slots = impl_->read_pipeline->depth();
        if (!opts.quiet) {
            std::fprintf(stderr,
                         "[nc] read pipeline: ring R=%d readers=%d direct=%d repack=%d slot=%.2f MiB ring=%.2f MiB\n",
                         impl_->read_pipeline->depth(), impl_->read_pipeline->readers(),
                         impl_->read_pipeline->odirect() ? 1 : 0, impl_->read_pipeline->repack() ? 1 : 0,
                         (double)impl_->read_pipeline->slot_bytes() / 1048576.0,
                         (double)impl_->read_pipeline->ring_bytes() / 1048576.0);
        }
        if (impl_->read_pipeline->odirect() && !impl_->gguf.odirect_any() && !opts.quiet) {
            std::fprintf(stderr, "[nc] read pipeline: O_DIRECT unavailable: errno %d, using buffered pread\n",
                         impl_->gguf.odirect_errno());
        }
    }

    struct DraftLoadCleanup {
        NcEngine* engine = nullptr;
        bool committed = false;
        ~DraftLoadCleanup() {
            if (engine != nullptr && !committed) engine->unload();
        }
    };
    DraftLoadCleanup draft_load_cleanup;
    if (!opts.dflash2_dir.empty()) {
        // The draft binds to the head GPU: that is where the tap ring is allocated (single GPU and
        // multi-GPU opt-in alike), where the final norm runs, and where the output head and the
        // activation scratch live. The bind gate then sees one device for ring, stream and head.
        auto& target_g = impl_->gpus[(size_t)(n_gpus - 1)];
        auto& head_g = impl_->gpus[(size_t)(n_gpus - 1)];
        Dflash2DraftTargetView tv;
        tv.gpu_count = n_gpus;
        tv.peer_device = opts.peer_device;
        tv.multi_gpu = taps_multi_gpu;
        tv.selected_device = target_g.dev_id;
        tv.stream_device = head_g.dev_id;
        tv.target_blocks = cfg_.num_blocks();
        tv.target_hidden = cfg_.dim;
        tv.target_vocab = cfg_.vocab_size;
        tv.stream = head_g.stream;
        tv.head = &head_g.output_w;
        tv.head_device = head_g.dev_id;
        tv.head_loaded = true;
        tv.embedding.raw = impl_->tok_emb_raw.get();
        tv.embedding.row_bytes = impl_->tok_emb_row_bytes;
        tv.embedding.vocab_size = cfg_.vocab_size;
        tv.embedding.hidden_size = cfg_.dim;
        tv.embedding.qtype = impl_->tok_emb_qtype;
        tv.embedding_present = impl_->tok_emb_raw != nullptr && impl_->tok_emb_row_bytes > 0;
        tv.taps = reinterpret_cast<const uint16_t*>(target_g.d_dflash2_taps);
        tv.taps_device = target_g.dev_id;
        tv.tap_capture_enabled = capture_taps;
        tv.act_scratch = head_g.d_act_q8;
        tv.act_scratch_bytes = head_g.act_q8_bytes;
        if (!impl_->dflash2) impl_->dflash2 = std::make_unique<Dflash2DraftWeights>();
        if (!impl_->dflash2->load(opts.dflash2_dir, tv, err)) {
            unload();
            return false;
        }
        // Draft buffer session: plan for the final Tmax, one owner, one acquisition, ring
        // Empty. No draft behaviour is wired here: no tap borrow, no absorb, compose, head,
        // hproj or selector call, no host-to-device copy and no cublas call. The borrowed
        // cublas handle and streams are stored for a future draft only.
        {
            Dflash2OwnerFacts session_facts;
            session_facts.gpu_count = n_gpus;
            session_facts.peer_device = opts.peer_device;
            session_facts.compute_device = target_g.dev_id;
            session_facts.allocation_device = target_g.dev_id;
            session_facts.multi_gpu = taps_multi_gpu;
            session_facts.capture_enabled = capture_taps;
            session_facts.target_blocks = cfg_.num_blocks();
            session_facts.target_hidden = cfg_.dim;
            session_facts.observed_max_tap_rows = (uint64_t)opts_.max_chunk;
            // The probe's device-state opt-in reaches the plan only through this plan fact; the
            // session turns it into Dflash2BufferPlanOptions::seq_probs_device_local.
            session_facts.device_local_state = opts_.dflash2_probe_device_state;
            void* const session_streams[2] = {reinterpret_cast<void*>(target_g.stream),
                                              reinterpret_cast<void*>(target_g.copy_stream)};
            // Checked by hand rather than with NC_CUDA_CHECK: that macro returns straight out of
            // load(), and draft_load_cleanup is not armed yet, so the loaded target would leak.
            size_t session_free = 0;
            size_t session_total = 0;
            cudaError_t session_cuda = cudaSetDevice(target_g.dev_id);
            if (session_cuda == cudaSuccess)
                session_cuda = cudaMemGetInfo(&session_free, &session_total);
            if (session_cuda != cudaSuccess) {
                err = std::string("DFlash2 draft session: CUDA error before allocation: ") +
                      cudaGetErrorString(session_cuda);
                (void)cudaGetLastError();
                unload();
                return false;
            }
            const uint64_t session_reserve =
                (uint64_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            const uint64_t session_free_after =
                (uint64_t)session_free > session_reserve ? (uint64_t)session_free - session_reserve : 0;
            impl_->dflash2_session = std::make_unique<Dflash2DraftSession>();
            std::string session_err;
            if (!impl_->dflash2_session->init(impl_->dflash2->config, session_facts,
                                              nc_dflash2_session_alloc_ops(), session_streams, 2,
                                              session_free_after,
                                              reinterpret_cast<void*>(target_g.cublas),
                                              session_err)) {
                const Dflash2DraftSessionRecords rec = impl_->dflash2_session->records();
                if (rec.any()) {
                    // Parked: the owner or adapter holds records, so nothing may be freed or
                    // torn down. unload() below sees the session and returns early.
                    std::fprintf(stderr,
                                 "[nc] DFlash2 draft session parked after init failure "
                                 "(slots=%zu adapter_live=%zu pending=%zu unresolved=%zu): %s\n",
                                 rec.bound_slots, rec.adapter_live, rec.pending_frees,
                                 rec.unresolved_frees + rec.adapter_parked, session_err.c_str());
                } else {
                    impl_->dflash2_session.reset();
                }
                err = session_err;
                unload();
                return false;
            }
        }
        draft_load_cleanup.engine = this;
    }

    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_group_pkt       = p.dev_alloc<GpuGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        {
            const uint64_t tk = (uint64_t)Tmax * (uint64_t)K;
            const uint64_t tl = (uint64_t)Tmax * (uint64_t)L;
            const uint64_t peer_pinned_b =
                tk * sizeof(void*) * 4 + tk * sizeof(int32_t) + tk * sizeof(float) +
                tk * sizeof(GpuExpertGroup) +
                (uint64_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket) +
                (uint64_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket) +
                (uint64_t)PeerCtx::RING * tl * (sizeof(__nv_bfloat16) + sizeof(float)) +
                sizeof(uint32_t);
            if (!impl_->host_budget.charge(peer_pinned_b, "the peer context pinned buffers", err)) return false;
        }
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    // --host-total-gb: the total host ledger now holds every non-arena host allocation of the load (the fixed
    // slack, the token embedding, the pinned staging and routing buffers, the promotion ring, the cold stage,
    // the peer context buffers). The load-time expert staging (the 16-expert batch buffer or the per-thread
    // read buffers, one at a time, freed before serving) is charged here, and so are the per-request host
    // buffers that are allocated after this point: the CPU expert pool work buffers (grown on the first CPU
    // expert group, sized from the chunk), the suffix-lookup tables when --lookup is on, and the prefix
    // checkpoint snapshots. Then the arena cap is derived from what is left: min(--host-experts-gb if set,
    // total cap minus the planned non-arena bytes). With no total cap this block changes nothing: the arena cap
    // stays the explicit one and the unset path is byte-identical.
    if (impl_->host_budget.total_set) {
        if (!impl_->host_budget.charge(16ull * (uint64_t)impl_->max_eb_total,
                                       "the load-time expert staging", err)) return false;
        {
            const int cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
            const uint64_t pool_b = nc_host_cpu_pool_bytes(Tmax, K, L, I, cpu_thr);
            if (!impl_->host_budget.charge(pool_b, "the CPU expert pool work buffers", err)) return false;
            if (opts.lookup_min_match > 0) {
                const uint64_t sfx_b = strata::spec::SuffixDrafter::host_bytes(
                    (size_t)std::max(opts.max_ctx, 16384));
                if (!impl_->host_budget.charge(sfx_b, "the suffix lookup tables", err)) return false;
            }
            const uint64_t gdp_layer_b =
                (uint64_t)cfg_.gdp_q_dim() * 3 * 2 + (uint64_t)cfg_.gdp_k_dim() * 3 * 2 +
                (uint64_t)cfg_.gdp_v_dim() * 3 * 2 +
                (uint64_t)cfg_.gdp_n_v_heads * (uint64_t)cfg_.gdp_v_head_dim * (uint64_t)cfg_.gdp_qk_head_dim *
                    sizeof(float);
            const uint64_t cp_b = nc_host_prefix_checkpoint_bytes((int)Impl::kMaxCheckpoints, cfg_.num_gdp_layers,
                                                                  gdp_layer_b, cfg_.dim, opts.max_ctx);
            if (!impl_->host_budget.charge(cp_b, "the prefix checkpoint snapshots", err)) return false;
        }
        impl_->host_budget.non_arena_b = impl_->host_budget.total_used_b;
        const uint64_t derived = nc_host_total_arena_cap(impl_->host_budget.total_cap_b,
                                                         impl_->host_budget.non_arena_b,
                                                         impl_->host_budget.cap_b,
                                                         impl_->host_budget.experts_set);
        impl_->host_budget.binding_total = !impl_->host_budget.experts_set || derived <= impl_->host_budget.cap_b;
        impl_->host_budget.cap_b = derived;
    }
    // --host-experts-gb: the model-wide smallest routed expert. The refusal compares the cap itself with this
    // number, never the remainder (amendment 2026-12-28 in the design doc): the budget is global and spent in
    // load order, so a later GPU or layer whose remainder is small or zero plans zero resident experts and
    // streams them, which is the overflow this flag exists for.
    uint64_t host_min_eb_all = 0;
    if (impl_->host_budget.set) {
        for (auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            const uint64_t t = bw.moe.eb.total();
            if (t > 0 && (host_min_eb_all == 0 || t < host_min_eb_all)) host_min_eb_all = t;
        }
        if (impl_->mtp.loaded) {
            const uint64_t t = impl_->mtp.moe.eb.total();
            if (t > 0 && (host_min_eb_all == 0 || t < host_min_eb_all)) host_min_eb_all = t;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) gpu_moes.push_back({&impl_->mtp.moe, -1});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        size_t sum_eb = 0;
        if (!gpu_moes.empty()) {
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
        }
        // STRATA_NC_MOE_PARTIALS residency report. The table was charged to this card before this point, so it is
        // already out of avail_b and the pool planned fewer slots because of it; there is no MiB left to test against
        // a gate, and testing against the post-load free VRAM cannot work either, because the pool is greedy and
        // leaves about the reserve whatever the table size. What the table really costs is expert slots, so that is
        // what is reported: the slots this card would have planned without the table, against the ones it does.
        // Gated on the table being resident, not on the accumulate flag: the "reserve" arm allocates the same table
        // and pays the same residency, so it needs the same report.
        if (g.d_moe_partials != nullptr && sum_eb > 0) {
            const uint64_t tab_b = (uint64_t)Tmax * (uint64_t)K * (uint64_t)L * sizeof(float);
            const uint64_t map_b = (uint64_t)Tmax * (uint64_t)K * sizeof(int32_t);
            // avail_b already excludes the table and the map, so the counterfactual is that budget plus them back.
            const size_t without_b = avail_b + (size_t)tab_b + (size_t)map_b;
            const int slots_without = (int)std::min<size_t>(without_b / sum_eb, (size_t)cfg_.num_experts);
            if (!opts.quiet)
                std::fprintf(stderr, "[nc] STRATA_NC_MOE_PARTIALS=%s: %llu MiB partial table plus %llu MiB task map "
                                     "on card %d costs %d of %d expert slots per MoE layer (%d planned, %d without "
                                     "the table); %llu MiB of expert budget left over\n",
                             (nc_moe_partials_mode() == NcMoePartials::on) ? "1" : "reserve",
                             (unsigned long long)(tab_b >> 20), (unsigned long long)(map_b >> 20), g.dev_id,
                             slots_without - slots_per_layer, slots_without, slots_per_layer, slots_without,
                             (unsigned long long)((avail_b % (sum_eb ? sum_eb : 1)) >> 20));
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (auto& pr : gpu_moes) {
                MoeLayerWeights* mp = pr.first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(total_exp_bytes);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                total_exp_bytes += (size_t)slots_per_layer * mp->eb.total();
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        // --host-experts-gb fail-closed check (the exact place: slots_per_layer and peer_slots_per_layer are
        // final, and no host arena of this GPU exists yet, so a refusal has nothing to free). With skip_hfv
        // every expert is exempt and the needed set is empty, which is a legitimate configuration, not a
        // refusal. The test is the cap against the model-wide smallest needed expert: an exhausted remainder
        // here means this GPU plans zero resident host experts and streams them, never a refusal.
        if (impl_->host_budget.set && !gpu_moes.empty()) {
            const int peer_sl = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            const bool skip_hfv = (g.elastic_exp_vmm.chunks() == 0) &&
                                  ((slots_per_layer + peer_sl >= cfg_.num_experts) ||
                                   (opts.promote_thresh <= 0));
            if (!skip_hfv && nc_host_budget_below_one_expert(impl_->host_budget.cap_b, host_min_eb_all)) {
                err = impl_->host_budget.binding_total
                    ? nc_host_total_zero_fit_error(impl_->host_budget.total_cap_b, impl_->host_budget.non_arena_b,
                                                   impl_->host_budget.cap_b, host_min_eb_all)
                    : nc_host_budget_zero_fit_error(impl_->host_budget.cap_b, host_min_eb_all);
                return false;
            }
        }
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        for (auto& pr : gpu_moes) {
            MoeLayerWeights* mp = pr.first;
            const int mi = pr.second;
            const uint64_t* hot_ptr = (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers)
                ? (impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts) : nullptr;
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr);
            if (!ok) return false;
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }

    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
            min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
        impl_->suffix_drafter->configure_from_env();
        impl_->suffix_synced_len = 0;
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
    reset_state();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            const char* pf_tag = nc_use_fp32_prefill(g.dev_id) ? "FP32-SIMT"
                               : (g.has_bf16_tc ? "BF16-TC" : "FP16-TC");
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    // --host-experts-gb: one line, only when the flag was given, after the load lines. Every figure is summed
    // over the layers by the loaders' counter, so it is what the cap actually limited, not a plan.
    if (impl_->host_budget.set) {
        const Impl::NcHostBudget& hb = impl_->host_budget;
        placement_.host_budget_set = true;
        placement_.host_budget_gib = opts.host_experts_cap_gib;
        placement_.host_host_only_experts = (int)hb.host_only_experts;
        placement_.host_host_only_resident = (int)hb.host_only_resident;
        placement_.host_vram_copy_experts = (int)hb.vram_copy_experts;
        placement_.host_vram_copy_resident = (int)hb.vram_copy_resident;
        placement_.host_streamed_experts = (int)hb.streamed_experts;
        placement_.host_streamed_gib = (double)hb.streamed_b / (1024.0 * 1024.0 * 1024.0);
        if (!opts.quiet) {
            std::fprintf(stderr, "%s\n",
                         nc_host_budget_report_line(hb.cap_b, hb.used_b,
                                                    (int)hb.host_only_resident, (int)hb.host_only_experts,
                                                    hb.host_only_resident_bytes,
                                                    (int)hb.vram_copy_resident, (int)hb.vram_copy_experts,
                                                    hb.vram_copy_resident_bytes,
                                                    (int)hb.streamed_experts, hb.streamed_b,
                                                    hb.total_cap_b, hb.total_used_b).c_str());
        }
    }
    // Publish tap capture only after the whole load succeeded and the ring is usable.
    impl_->tap_capture = capture_taps;
    draft_load_cleanup.committed = true;
    return true;
}

void NcEngine::reset_state() {
    cur_pos_ = 0;
    active_tokens_.clear();
    impl_->forward_poisoned = false;
    impl_->forward_poison_pos = 0;
    // Ring bookkeeping for the draft session, and only for an active one: a parked session
    // keeps its state untouched because its free outcomes are unknown.
    if (impl_->dflash2_session) impl_->dflash2_session->reset_ring();
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
        }
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    impl_->shrink_kv_to_init(cfg_, opts_, stats_);
    // The empty baseline is only established once every stream that could still be writing the
    // replayed-over rows has drained. A drain that reports an error establishes nothing, so the
    // forward-failure record stays and every later request keeps refusing to absorb over it.
    bool drained = true;
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        if (g.stream && cudaStreamSynchronize(g.stream) != cudaSuccess) drained = false;
        if (g.copy_stream && cudaStreamSynchronize(g.copy_stream) != cudaSuccess) drained = false;
    }
    if (drained) {
        (void)cudaGetLastError();
        // cur_pos() is 0 and the ring is Empty, so the rows a failed forward wrote are unreachable:
        // nothing can continue from them any more. This is the only place the record may be cleared.
        if (impl_->dflash2_session) impl_->dflash2_session->clear_forward_failure();
    }
}

bool NcEngine::save_prefix_checkpoint() {
    std::string err;
    if (cur_pos_ <= 0 || (int)active_tokens_.size() != cur_pos_) return false;
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return false;
    for (int i = 0; i < cur_pos_; ++i) {
        int t = active_tokens_[(size_t)i];
        if (t < 0 || impl_->prefix_kv.kv_tokens[(size_t)i] != t) return false; // physical KV must match active tokens
    }
    if (impl_->mtp.loaded && (impl_->mtp.pos < 0 || impl_->mtp.pos > (int)impl_->prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    Impl::PrefixCheckpoint cp;
    cp.pos = cur_pos_;
    cp.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    cp.tokens = active_tokens_;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(impl_->prefix_kv.mtp_kv_tokens.begin(),
                             impl_->prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    cp.gdp.resize((size_t)cfg_.num_gdp_layers);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
        snap.q_conv.resize(q_bytes);
        snap.k_conv.resize(k_bytes);
        snap.v_conv.resize(v_bytes);
        snap.ssm.resize(s_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    cp.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), gl.d_saved_last_h,
                                  (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream));

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    for (auto& existing : impl_->checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return true;
        }
    }
    if (impl_->checkpoints.size() >= Impl::kMaxCheckpoints) {
        impl_->checkpoints.erase(impl_->checkpoints.begin());
    }
    impl_->checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    (void)err;
    // A loaded draft session holds a prompt-absorbed KV ring whose committed end is cur_pos(); the
    // rows between two different positions are never absorbed, so a reuse that lands anywhere the
    // ring cannot continue from would publish a span with a hole in it. Such a reuse is refused
    // here and the prompt is prefilled in full: reset_state() puts cur_pos() and the ring back to
    // zero together, so the absorb starts from a ring that describes what the KV cache holds. A
    // poisoned or half-pending ring fails the same test, which is what makes capture-and-absorb
    // fall back to a full prefill rather than serve context it does not have. Without an active
    // session nothing is absorbed, so nothing can be inconsistent and reuse is unrestricted.
    const bool absorb_ring = impl_ && impl_->dflash2_session && impl_->dflash2_session->active();
    // A session whose forward failed is refused outright, before the position test: its ring end may
    // still equal cur_pos(), and the rows the failure left behind are exactly what must not be
    // carried into another request. Falling through to reset_state() makes that a full prefill on a
    // clean baseline, which is the only safe continuation.
    const bool forward_failed =
        absorb_ring && impl_->dflash2_session->forward_failed;
    const auto ring_continues_at = [&](int pos) {
        if (!absorb_ring) return true;
        if (forward_failed) return false;
        if (pos < 0) return false;
        return impl_->dflash2_session->ring_ready_at((uint32_t)pos);
    };
    if (!token_ids || prompt_len <= 1) {
        reset_state();
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback)
    if (cur_pos_ > 0 && cur_pos_ <= max_match &&
        (int)active_tokens_.size() == cur_pos_ &&
        (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_ &&
        (!impl_->mtp.loaded || (impl_->mtp.pos >= 0 && impl_->mtp.pos <= (int)impl_->prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < cur_pos_; ++i) {
            if (active_tokens_[(size_t)i] < 0 ||
                active_tokens_[(size_t)i] != token_ids[i] ||
                impl_->prefix_kv.kv_tokens[(size_t)i] != token_ids[i]) {
                match = false;
                break;
            }
        }
        if (match && ring_continues_at(cur_pos_)) return cur_pos_;
    }

    // Search saved checkpoints for longest matching prefix <= max_match whose physical DSA & MTP KV is intact
    const int best_idx = impl_->prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, impl_->checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &impl_->checkpoints[(size_t)best_idx] : nullptr;
    // The ring can only continue from a checkpoint whose position it already committed, so a
    // checkpoint anywhere else is not reusable while a session is absorbing.
    if (best != nullptr && !ring_continues_at(best->pos)) best = nullptr;

    if (!best) {
        reset_state();
        return 0;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_state();
        return false;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        const auto& snap = best->gdp[(size_t)bw.spec.gdp_idx];
        if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
    }

    auto& gl = impl_->gpus.back();
    if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
    if (!cuda_chk(cudaMemcpyAsync(gl.d_saved_last_h, best->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream))) return -1;

    for (auto& g : impl_->gpus) {
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(g.stream))) return -1;
    }

    cur_pos_ = best->pos;
    if (impl_->mtp.loaded) impl_->mtp.pos = best->mtp_pos;
    active_tokens_ = best->tokens;
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    return best->pos;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    return forward_input_impl(token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens(token_ids, T, false, nullptr, out_id, err);
    }
    if (!forward_tokens(token_ids, T, true, nullptr, nullptr, err)) return false;

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(gl.d_logits, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    nc_filter_logits_f32(gl.d_logits, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    std::vector<std::pair<float, int>> cands;
    if (cnt > 0 && cnt <= MAX_CAND) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
    } else {
        std::vector<float> logits((size_t)V);
        NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), gl.d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[(size_t)i] > max_l) max_l = logits[(size_t)i];
        float cut = (min_p > 0.0f && min_p < 1.0f) ? (max_l + temp * std::log(min_p)) : -1e30f;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[(size_t)i] >= cut) cands.push_back({logits[(size_t)i], i});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    const float max_l = cands.empty() ? 0.0f : cands[0].first;
    const float inv_t = 1.0f / temp;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double p = std::exp((double)(cands[i].first - max_l) * (double)inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 || cands.empty()) { *out_id = cands.empty() ? 0 : cands[0].second; return true; }
    for (double& p : probs) p /= sum_p;

    if (min_p > 0.0f && min_p < 1.0f) {
        double thr = (double)min_p * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thr) ++keep;
        probs.resize(keep);
        cands.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= (double)top_p) break;
        }
        probs.resize(keep);
        cands.resize(keep);
    }

    double tot = 0.0;
    for (double p : probs) tot += p;
    std::mt19937_64 rgen(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, tot);
    double r = u01(rgen), acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) { *out_id = cands[i].second; return true; }
    }
    *out_id = cands.back().second;
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err) {
    return forward_input_impl(nullptr, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err) {
    // Tap capture rejects T <= 0 and T > max_chunk before any state mutation; disabled keeps T <= 0 no-op.
    if (!nc_dflash2_tap_forward_request_ok(impl_->tap_capture, T, opts_.max_chunk, err)) return false;
    if (T <= 0) return true;
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }
    // A poisoned state carries KV/GDP rows nothing finished writing. Refused before any further mutation, and
    // only reset_state() clears it.
    if (impl_->forward_poisoned) {
        err = "engine state poisoned by a failed expert read at position " +
              std::to_string(impl_->forward_poison_pos) + "; reset_state() and prefill again";
        return false;
    }

    // Everything below mutates device state, and a failure part way through leaves the KV rows of
    // the chunk it was writing of unknown content. The guard records that once, keeping this call's
    // own error text, so no later request reuses a span nothing finished writing. It stays silent
    // for a failure that never began a chunk (nothing was written) and when capture is off.
    bool mutated = false;
    struct ForwardFailure {
        Dflash2DraftSession* session;
        bool capture;
        const std::string& err;
        const bool& mutated;
        bool ok = false;
        ~ForwardFailure() {
            if (ok || !capture || session == nullptr || !mutated) return;
            session->note_forward_failure(err);
        }
    } forward_failure{impl_->dflash2_session.get(), impl_->tap_capture, err, mutated, false};

    // --superchunk request gate: the carrier and its routing set are already sized for S at load, so this only
    // decides whether THIS request can use them. Anything it cannot express falls through to the chunk-major
    // loop below, unchanged, and says why once per distinct reason instead of once per call (design 7.1).
    if (impl_->sc_tokens > 0 && T > 1) {
        std::string sc_why;
        if (token_ids == nullptr) {
            sc_why = "the request is an embedding segment, which must not span a super-chunk";
        } else if (T < impl_->sc_tokens) {
            sc_why = "the prompt has " + std::to_string(T) + " tokens, fewer than one super-chunk (" +
                     std::to_string(impl_->sc_tokens) + ")";
        } else if (!opts_.dump_taps_dir.empty()) {
            sc_why = "a tap dump covers one chunk only";
        }
        if (sc_why.empty()) {
            // A super-chunk writes KV rows exactly as a chunk does, so a failure inside it is a partial write and
            // must be recorded the same way (capture is refused with the flag today; this keeps the guard honest).
            mutated = true;
            bool sc_ok = forward_superchunk(token_ids, T, need_full_logits, out_last_logits, out_greedy_id, err);
            forward_failure.ok = sc_ok;
            return sc_ok;
        }
        if (!opts_.quiet && impl_->sc_reason != sc_why) {
            impl_->sc_reason = sc_why;
            std::fprintf(stderr, "[nc] super-chunk: falling back to the chunk-major loop: %s\n", sc_why.c_str());
        }
    }

    // --nc-read-ring: the request-time switch is sampled ONCE here and never mid-request, because the two read
    // paths number the device buffers differently (the cur toggle versus batch & 1) and a request boundary is
    // the one safe point: the head's logits copy drains g.stream before a forward returns, so both buffers are
    // idle there (plan 6, u4b).
    // A single-token call reads inline and never submits: the ring's batch counter is opened (and the previous
    // arm's outstanding copies drained) by the reset below, so a piped batch can only follow one. That also keeps
    // the two arms from ever sharing the counter, which is what an off arm's inline staging into slot 0 would do.
    // STRATA_NC_MXFP4_FIXED_TRIP is sampled at the same point and for the same reason as read_pipeline_wanted
    // above: once per forward, never per launch and never in a function-static (plan 5.2.1).
    impl_->mxfp4_fixed_trip = nc_mxfp4_fixed_trip_from_env();

    if (impl_->read_pipeline && T > 1) {
        impl_->read_pipeline_wanted = opts_.read_pipeline;
        impl_->read_pipeline->reset_epoch();
        impl_->read_short_base = impl_->read_pipeline->short_reads();
        impl_->read_fallback_base = impl_->read_pipeline->pread_fallbacks();
        impl_->stream_stats.read_pipe_on = opts_.read_pipeline && impl_->read_pipeline->armed();
        impl_->stream_stats.read_pipe_depth = impl_->read_pipeline->depth();
        impl_->stream_stats.read_pipe_readers = impl_->read_pipeline->readers();
        impl_->stream_stats.read_pipe_direct = impl_->read_pipeline->odirect();
        impl_->stream_stats.read_pipe_repack = impl_->read_pipeline->repack();
    } else if (!impl_->read_pipeline) {
        impl_->read_pipeline_wanted = false;
    }

    // STRATA_NC_STREAM_STATS: accumulators span one request (reset_stats() at its start) and one line is
    // printed per prefill chunk. A decode call (T == 1) ends the request window and stays silent, unless
    // STRATA_NC_STREAM_STATS_DECODE keeps the window open and adds the per-call [nc-decode] line.
    static const bool st_dec = nc_stream_stats_decode();
    const bool stream_stats_on = impl_->stream_stats.enabled && (T > 1 || st_dec);
    // Level 2 stage timers are a prefill instrument: a decode step records nothing and pays no drain, exactly as
    // the [nc-stream] line itself is silent there.
    const bool stage_on = impl_->stream_stats.perf && T > 1;
    double stream_stats_t0 = 0.0;
    if (stream_stats_on) {
        if (!impl_->stream_stats.active) impl_->stream_stats.begin(stats_);
        else impl_->stream_stats.mark_call(stats_, nc_read_rchar());
        stream_stats_t0 = nc_mono_ms();
    } else if (impl_->stream_stats.enabled && impl_->stream_stats.active && T == 1 && !st_dec) {
        impl_->stream_stats.active = false;
    }

    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    // --decode-chunk: inside one verify window (T <= nc_verify_legacy_rows) the loop bound is the decode width, so a
    // window wider than the prefill chunk runs as rows instead of being split into single-row forwards. The width is
    // never below the resolved chunk, so no window is ever split. Prefill (T > 6) keeps the prefill chunk.
    const int fwd = (T <= nc_verify_legacy_rows) ? nc_decode_verify_width(opts_.decode_chunk, opts_.max_chunk)
                                                 : opts_.max_chunk;
    int done = 0;
    while (done < T) {
        int chunk = std::min(T - done, fwd);
        if (!impl_->ensure_kv_mapped(cur_pos_ + chunk, cfg_, opts_, stats_, err)) return false;
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        impl_->prefix_kv.on_trunk_write(cur_pos_, token_ids ? (token_ids + done) : nullptr,
                                        chunk, impl_->checkpoints);
        // From here the chunk's KV rows exist, so any later failure in this call is a partial
        // write and must be recorded rather than left for the next request to trip over.
        mutated = true;

        if (token_ids) {
            if (!impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size,
                                               impl_->h_emb_stage)) {
                err = "failed to stage target token embeddings";
                return false;
            }
        } else {
            std::memcpy(impl_->h_emb_stage, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        }
        auto& g0 = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage,
                                      (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g0.stream));
        {
            // An earlier unchecked runtime call (HIP: e.g. a probe the platform does not support) can leave a sticky last error; report and clear it
            // here so the launch check below only sees this launch.
            const cudaError_t stale = cudaGetLastError();
            if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
        }
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;

                const bool pb = cfg_.is_gguf;
                const bool dec_q8 = (chunk <= 6 && impl_->is_gguf);
                // Level 2: the block span opens here, after the cross-card bridge copy above, and closes at the
                // block's last trunk point below, before any MoE hand-over.
                if (stage_on) g.trunk_span_begin(b);
                // Everything up to the host wait on ev_router: router, mixer, wide write and the dense / shared FFN.
                auto pre_dispatch = [&]() {
                    if (spec.ffn == FfnKind::MOE) {
                        uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                         ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                             bw.moe.shortcut_pre_norm, g.d_shortcut,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                    }

                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    if (spec.mixer == MixerKind::GDP) {
                        impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8, b);
                    } else {
                        impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, cur_pos_, chunk, attn_q8, b);
                    }

                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);

                    if (spec.ffn == FfnKind::DENSE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                        uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                        nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    } else if (spec.ffn == FfnKind::MOE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                    }
                };
                // GDP blocks do not depend on the position, so their decode / verify segment is the same work every
                // step: with --cuda-graph it is one graph launch instead of ~20 kernel launches.
                if (impl_->seg_graphs_on && spec.mixer == MixerKind::GDP && chunk <= 6 && !do_dump) {
                    const uint64_t key = (uint64_t)b | ((uint64_t)chunk << 16) |
                                         ((uint64_t)(impl_->record_gdp_hist ? 1 : 0) << 24) | ((uint64_t)(dec_q8 ? 1 : 0) << 25);
                    if (spec.ffn == FfnKind::MOE) impl_->commit_moe_promotions(bw.moe);
                    if (!impl_->run_segment(g, key, pre_dispatch, err)) return false;
                } else {
                    pre_dispatch();
                }

                // In-memory DFlash2 taps (single-chunk direct forward only): pure read of this block's
                // normalized read, enqueued after the segment so it stays outside graph capture. The
                // slot lands in the one ring on the head GPU, so a block on a non-head card is copied
                // there (peer D2D when the pair has it, host-staged otherwise).
                if (impl_->tap_capture) {
                    const int tap_slot = nc_dflash2_tap_slot_for_block(b);
                    if (tap_slot >= 0 &&
                        !impl_->copy_tap_slot_to_ring(tap_slot, g.d_normed, chunk, (size_t)H * 2,
                                                      g.dev_id, g.stream, err))
                        return false;
                }

                // The block's own last trunk point, before the MoE hand-over: a dense block records its span here
                // too, which is why this cannot move inside the MoE branch below.
                if (stage_on) g.trunk_span_end();

                if (spec.ffn == FfnKind::MOE) {
                    // Level 2: one stage pair around the whole hand-over, so it also contains the cold streamed
                    // experts, the peer join and the CPU pool work that run inside these two calls (4.2).
                    const int moe_slot = stage_on ? g.moe_stage_begin() : -1;
                    // A failed expert read aborts here, before cur_pos_ += chunk, and poisons the state: the
                    // chunk already wrote KV rows, so no later request may reuse them.
                    if (!impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                      opts_.shortcut_overlap, opts_.promote_thresh,
                                                      stats_, moe_plan, err) ||
                        !impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan, err)) {
                        impl_->forward_poisoned = true;
                        impl_->forward_poison_pos = cur_pos_;
                        // --nc-read-ring, plan f7: the ring's queued batches belong to a forward that is over.
                        // Dropping them now stops the readers from staging experts nobody will consume, and the
                        // credit events it waits on drain the H2D copies this forward already enqueued.
                        if (impl_->read_pipeline) impl_->read_pipeline->reset_epoch();
                        if (err.find(" at position ") == std::string::npos) {
                            err += " (at position " + std::to_string(cur_pos_) + ")";
                        }
                        return false;
                    }
                    if (moe_slot >= 0) {
                        g.moe_stage_end(moe_slot);
                        // Group and row shape come from the plan's own counters, never from a timer: what has to
                        // be tested is ms per row at a known group width, and the width is already in the plan.
                        // The packet path stages groups into h_group_pkt, so h_groups would be stale there.
                        int max_g = 0;
                        if (!moe_plan.use_group_pkt)
                            for (int i = 0; i < moe_plan.n_gpu_groups; ++i)
                                max_g = std::max(max_g, g.h_groups[i].count);
                        int n_cpu = (int)moe_plan.cpu_groups.size();
                        for (auto& w : moe_plan.cpu_windows) n_cpu += (int)w.size();
                        NcMoeStageRecord rec;
                        rec.dev = g.dev_id;
                        rec.slot = moe_slot;
                        rec.layer = b;
                        rec.groups = moe_plan.n_gpu_groups;
                        rec.rows = moe_plan.n_gpu_tasks;
                        rec.max_g = max_g;
                        rec.cold = (int)moe_plan.cold_pcie.size();
                        rec.peer = moe_plan.n_peer_groups;
                        rec.cpu_groups = n_cpu;
                        impl_->stream_stats.moe_stages.push_back(rec);
                    }
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                }

                if (do_dump && done == 0 && (b <= 5 || b == cfg_.num_blocks() - 1)) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
        }

        const bool had_prev = (cur_pos_ > 0);
        cur_pos_ += chunk;
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        uint8_t* head_q8 = (chunk <= 6 && is_last_chunk && (!token_ids || !impl_->mtp.loaded) &&
                            nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                             gl.d_final_norm_w, gl.d_final_h,
                             chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);
        if (impl_->tap_capture) {
            const int tap_slot = nc_dflash2_tap_slot_for_final_norm(cfg_.num_blocks() - 1);
            // With two cards the non-head slots went onto the head card's tap ring stream, which gl.stream
            // does not wait for on its own, so that stream is drained once here. Together with the head
            // slot below (on gl.stream) that leaves every slot readable when the forward's own sync of
            // gl.stream returns, exactly as on one card. One chunk per call, so one join per forward.
            if (impl_->dflash2_tap_ring_stream != nullptr)
                NC_CUDA_CHECK(cudaStreamSynchronize(impl_->dflash2_tap_ring_stream));
            // The head norm runs on the ring's own card, so this is the same-device copy and it lands on
            // this card's stream.
            if (tap_slot >= 0 && !impl_->copy_tap_slot_to_ring(
                                     tap_slot, gl.d_final_h, chunk, (size_t)H * 2, gl.dev_id,
                                     gl.stream, err))
                return false;
        }

        // If MTP is loaded, populate MTP KV cache for (token[done], prev_last_h) whenever continuing
        // an existing sequence (had_prev || done > 0), then batch-populate the remaining chunk - 1 pairs.
        if (token_ids && impl_->mtp.loaded) {
            // These run after cur_pos_ += chunk, so a failure cannot abort before the advance; the poison is what
            // stops every later request instead.
            auto mtp_failed = [&]() {
                impl_->forward_poisoned = true;
                impl_->forward_poison_pos = cur_pos_;
                if (err.find(" at position ") == std::string::npos) {
                    err += " (at position " + std::to_string(cur_pos_) + ")";
                }
                return false;
            };
            if ((done > 0 || had_prev) && impl_->mtp.pos < opts_.max_ctx) {
                if (!impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.d_saved_last_h,
                                         nullptr, opts_.shortcut_overlap, 0, stats_, err))
                    return mtp_failed();
            }
            if (chunk > 1) {
                int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
                if (mtp_batch > 0) {
                    if (!impl_->run_mtp_batch(gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                              mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_, err))
                        return mtp_failed();
                }
            }
        }

        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) {
            active_tokens_.push_back(token_ids ? token_ids[done - chunk + ci] : -1);
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (need_full_logits || out_greedy_id != nullptr) {
                nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, (chunk == 1) ? head_q8 : nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            }

            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else if (!impl_->defer_final_sync || impl_->tap_capture) {
                // With tap capture enabled, success guarantees the captured ring is synced and readable.
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }

        // Level 2: one read-out per chunk, so the 32-pair sets hold one chunk's blocks and MoE layers however wide
        // the request is. This sits INSIDE the loop because the DSA and WY pairs are keyed by block: a drain after
        // the loop would read only the last chunk's records. It costs its own drain, which [nc-trunk] prints.
        // Zeroing the pair records is part of the contract, so the next chunk starts empty.
        if (stage_on) impl_->print_stage_stats();
    }
    if (stream_stats_on) {
        impl_->stream_stats.tokens += (uint64_t)T;
        impl_->print_stream_stats(T, nc_mono_ms() - stream_stats_t0, stats_);
    }
    forward_failure.ok = true;
    return true;
}


// --superchunk: the layer-major pass. One super-chunk of up to S rows walks the trunk once: every block reads
// its attention/mixer input and writes the residual per sub-chunk, and its routed experts run once for all S
// rows instead of once per sub-chunk (design 2.3). The sub-chunk is still exactly opts_.max_chunk wide, so the
// attention, indexer, mixer and expert kernel shapes are the ones the chunk-major path already runs; only the
// row offsets and the position base are new.
bool NcEngine::forward_superchunk(const int* token_ids, int T, bool need_full_logits,
                                  std::vector<float>* out_last_logits, int* out_greedy_id, std::string& err) {
    const int S = impl_->sc_tokens;
    const int sub = opts_.max_chunk;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int n_gpus = (int)impl_->gpus.size();
    static const bool st_dec = nc_stream_stats_decode();
    const bool stream_stats_on = impl_->stream_stats.enabled && (T > 1 || st_dec);
    const bool stage_on = impl_->stream_stats.perf && T > 1;
    double stream_stats_t0 = 0.0;
    if (stream_stats_on) {
        if (!impl_->stream_stats.active) impl_->stream_stats.begin(stats_);
        else impl_->stream_stats.mark_call(stats_, nc_read_rchar());
        stream_stats_t0 = nc_mono_ms();
    }

    // From the first KV append on, a failure leaves rows nothing finished writing: it poisons at the base of
    // the open super-chunk, exactly as a failed chunk poisons at its own start (design 3.1, 7.4).
    int base_pos = cur_pos_;
    auto sc_fail = [&](const std::string& e) {
        impl_->forward_poisoned = true;
        impl_->forward_poison_pos = base_pos;
        err = e;
        if (err.find(" at position ") == std::string::npos)
            err += " (at position " + std::to_string(base_pos) + ")";
        return false;
    };

    int done = 0;
    while (done < T) {
        const int S_cur = std::min(S, T - done);
        base_pos = cur_pos_;
        if (!impl_->ensure_kv_mapped(base_pos + S_cur, cfg_, opts_, stats_, err)) return sc_fail(err);
        impl_->prefix_kv.on_trunk_write(base_pos, token_ids + done, S_cur, impl_->checkpoints);

        auto& g0 = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));

        // Embeddings stay a sub-chunk call: d_emb_in is chunk-wide and only the stream rows move. The pinned
        // stage stays chunk-wide too (design 3.5), so every piece waits for g0.stream to finish reading it before
        // the host overwrites it: an async H2D out of a host buffer is not ordered by the CPU, and the previous
        // visit may still have one in flight.
        for (int c0 = 0; c0 < S_cur; c0 += sub) {
            const int cw = std::min(sub, S_cur - c0);
            NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
            if (!impl_->stage_token_embeddings(token_ids + done + c0, cw, H, cfg_.vocab_size,
                                               impl_->h_emb_stage))
                return sc_fail("failed to stage target token embeddings");
            NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage,
                                          (size_t)cw * H * 2, cudaMemcpyHostToDevice, g0.stream));
            {
                const cudaError_t stale = cudaGetLastError();
                if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                    std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n",
                                 cudaGetErrorString(stale));
            }
            nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams + (size_t)c0 * R * H, cw, H, R, g0.stream);
            const cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                return sc_fail("No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" +
                               g0.dev_name + ", sm_" + std::to_string(g0.sm_version) + ")");
            } else if (ke != cudaSuccess) {
                return sc_fail(std::string("CUDA launch error: ") + cudaGetErrorString(ke));
            }
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                // The bridge is chunk-wide, so the rows go across in sub-chunk pieces (design 2.3).
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                for (int c0 = 0; c0 < S_cur; c0 += sub) {
                    const int cw = std::min(sub, S_cur - c0);
                    const size_t sbytes = (size_t)cw * R * H * sizeof(float);
                    if (impl_->p2p_pair[(size_t)gi]) {
                        NC_CUDA_CHECK(cudaSetDevice(gprev.dev_id));
                        NC_CUDA_CHECK(cudaStreamSynchronize(gprev.stream));
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams + (size_t)c0 * R * H, g.dev_id,
                                                          gprev.d_streams + (size_t)c0 * R * H, gprev.dev_id,
                                                          sbytes, g.stream));
                    } else {
                        // The host bridge is chunk-wide (design 3.5), so the stream that READS it has to be drained
                        // before the host overwrites it, not after: the blocking D2H below is the write, and
                        // g.stream is the reader (gprev.stream only orders the source rows). Each stream is drained
                        // with its own device current.
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                        NC_CUDA_CHECK(cudaSetDevice(gprev.dev_id));
                        NC_CUDA_CHECK(cudaStreamSynchronize(gprev.stream));
                        NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams + (size_t)c0 * R * H,
                                                 sbytes, cudaMemcpyDeviceToHost));
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams + (size_t)c0 * R * H, impl_->h_streams_bridge,
                                                      sbytes, cudaMemcpyHostToDevice, g.stream));
                    }
                }
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;
                const bool pb = cfg_.is_gguf;
                const bool moe = (spec.ffn == FfnKind::MOE);
                // Level 2: the block span opens after the cross-card bridge copies above and closes on the blank
                // line after Pass A ends, which is the block's last trunk point for a dense block too.
                if (stage_on) g.trunk_span_begin(b);

                // Pass A: attention, mixer, residual write and the shared/dense FFN, one sub-chunk at a time and
                // at exactly today's width, with pos_start = base + c0 so each sub-chunk appends its own KV
                // positions instead of overwriting row 0 (design 3.1).
                for (int c0 = 0; c0 < S_cur; c0 += sub) {
                    const int cw = std::min(sub, S_cur - c0);
                    float* srow = g.d_streams + (size_t)c0 * R * H;
                    const int pos = base_pos + c0;
                    const bool dec_q8 = (cw <= 6 && impl_->is_gguf);
                    if (moe) {
                        // Same q8 gate as the chunk-major path: the router's two linears can reuse this sub-chunk's
                        // activation image. The experts' own image is quantized once for the whole visit elsewhere.
                        uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) ||
                                                     nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                         ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(srow, bw.moe.d_shortcut_read_logit,
                                             bw.moe.shortcut_pre_norm, g.d_shortcut + (size_t)c0 * H,
                                             cw, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                        // The D2H copy, its event and the accumulator memset wait for the last sub-chunk, so a
                        // layer-major visit stalls the host once rather than once per sub-chunk (design 3.2).
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut + (size_t)c0 * H, cw, sc_q8,
                                                c0, true);
                    }

                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(srow, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         cw, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    if (spec.mixer == MixerKind::GDP) {
                        impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, cw, attn_q8);
                    } else {
                        impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, pos, cw, attn_q8);
                    }

                    nc_wide_write(srow, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, cw, H, R, g.stream, pb);

                    if (spec.ffn == FfnKind::DENSE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(srow, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             cw, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, cw, g.d_fp8_deq,
                                  g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                        uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)cw * cfg_.hidden_dim, cfg_.clamp_scale,
                                                 g.stream, dinter_q8, cfg_.hidden_dim);
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, cw, g.d_fp8_deq,
                                  g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                        nc_wide_write(srow, g.d_ffn_out, nullptr,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, cw, H, R, g.stream, pb);
                    } else if (moe) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(srow, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             cw, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in,
                                                g.d_shared_out + (size_t)c0 * H, cw, ffn_q8);
                    }
                }

                // Level 2: Pass A is over, so this is the block's last trunk point. It sits before the
                // if (!moe) continue below, which is that test and cannot carry the record.
                if (stage_on) g.trunk_span_end();

                if (!moe) continue;
                impl_->commit_moe_router_superchunk(g, cfg_, S_cur);
                // Pass B/C: one routing copy and one expert visit for all S_cur rows, then the up_proj per
                // sub-chunk at today's width. sync_and_dispatch_moe is told the batch's row offset in the
                // routing set (0: the first sub-chunk window here) and its window width (sub).
                const int moe_slot = stage_on ? g.moe_stage_begin() : -1;
                if (!impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, S_cur, false, opts_.promote_thresh,
                                                  stats_, moe_plan, err, S_cur, 0, sub) ||
                    !impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, sub,
                                              stats_, moe_plan, err, S_cur)) {
                    return sc_fail(err);
                }
                if (moe_slot >= 0) {
                    g.moe_stage_end(moe_slot);
                    // A layer-major visit rebases its expert groups per batch from the S-wide staging, so the
                    // widest group of the visit is read from that staging rather than from a timer.
                    int max_g = 0;
                    for (int i = 0; i < moe_plan.n_gpu_groups; ++i)
                        max_g = std::max(max_g, g.h_groups[i].count);
                    int n_cpu = (int)moe_plan.cpu_groups.size();
                    for (auto& w : moe_plan.cpu_windows) n_cpu += (int)w.size();
                    NcMoeStageRecord rec;
                    rec.dev = g.dev_id;
                    rec.slot = moe_slot;
                    rec.layer = b;
                    rec.groups = moe_plan.n_gpu_groups;
                    rec.rows = moe_plan.n_gpu_tasks;
                    rec.max_g = max_g;
                    rec.cold = (int)moe_plan.cold_pcie.size();
                    rec.peer = moe_plan.n_peer_groups;
                    rec.cpu_groups = n_cpu;
                    impl_->stream_stats.moe_stages.push_back(rec);
                }
                for (int c0 = 0; c0 < S_cur; c0 += sub) {
                    const int cw = std::min(sub, S_cur - c0);
                    nc_wide_write(g.d_streams + (size_t)c0 * R * H,
                                  g.d_routed_out + (size_t)c0 * H, g.d_shared_out + (size_t)c0 * H,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, cw, H, R, g.stream, pb);
                }
            }
        }

        // The final norm runs on the last sub-chunk's rows only: the head reads row S_cur-1 of the last card.
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        const int last_c0 = ((S_cur - 1) / sub) * sub;
        const int last_cw = S_cur - last_c0;
        // The head's activation image is decided BEFORE the norm, exactly as the chunk-major path does it: at one
        // row the K-quant output linear reuses the image this very norm writes, so passing nullptr here would hand
        // it whatever an earlier tensor left in d_act_q8 (design 4.4 parity).
        const bool head_last = (done + S_cur == T);
        uint8_t* head_q8 = (last_cw == 1 && head_last && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(gl.d_streams + (size_t)last_c0 * R * H, gl.d_readout_logit,
                             gl.d_final_norm_w, gl.d_final_h,
                             last_cw, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);

        cur_pos_ += S_cur;
        done += S_cur;
        for (int ci = 0; ci < S_cur; ++ci) active_tokens_.push_back(token_ids[done - S_cur + ci]);

        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(last_cw - 1) * H;
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2,
                                      cudaMemcpyDeviceToDevice, gl.stream));

        if (head_last) {
            if (need_full_logits || out_greedy_id != nullptr) {
                nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream,
                              head_q8, gl.d_act_q8, gl.fp8_deq_elems);
            }
            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else if (!impl_->defer_final_sync) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }

        // Level 2: one read-out per super-chunk visit, which is the unit the pair sets are sized for.
        if (stage_on) impl_->print_stage_stats();
    }
    if (stream_stats_on) {
        impl_->stream_stats.tokens += (uint64_t)T;
        impl_->print_stream_stats(T, nc_mono_ms() - stream_stats_t0, stats_);
        impl_->print_stage_stats();
    }
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_impl(last_token, depth, nullptr, nullptr, out_tokens, err);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_impl(last_token, depth, &sp, &rng, out_tokens, err);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err) {
    // Reject before any side effect: internal forwards and cur_pos() rollback break the tap position contract.
    if (!nc_dflash2_tap_step_mtp_ok(impl_->tap_capture, err)) return false;
    // Same slot, same reason: the MTP path is called after the trunk advanced, so the poison is what refuses it.
    if (impl_->forward_poisoned) {
        err = "engine state poisoned by a failed expert read at position " +
              std::to_string(impl_->forward_poison_pos) + "; reset_state() and prefill again";
        return false;
    }
    out_tokens.clear();
    // --decode-chunk: the width a decode verify pass actually runs at, the same value forward_tokens' loop bound uses.
    // The three caps below read it, so a wider pass is not left planning against a chunk-width cap of 0, and it is
    // never narrower than the window, so a window is never split.
    const int vchunk = nc_decode_verify_width(opts_.decode_chunk, opts_.max_chunk);
    const int geom = std::min(nc_max_verify_drafts_live, std::max(0, opts_.max_ctx - cur_pos_ - 1)); // history holds 1 + nc_max_verify_drafts_live = 6 positions
    depth = std::min(depth, geom);
    const int dec_w = (opts_.decode_verify > 0) ? nc_resolve_verify_drafts(opts_.decode_verify, vchunk) : 0;
    const int look_d = std::max(nc_max_verify_drafts(opts_.lookup_max_t, vchunk), dec_w);
    const bool have_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0 && look_d >= 1);
    depth = std::max(nc_max_verify_drafts(depth, vchunk), std::min(dec_w, geom));   // --chunk 1: 0, plain decode
    int req_depth = depth;
    if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++impl_->mtp_cooldown >= 16) {
                impl_->mtp_cooldown = 0;
                req_depth = 1;
            }
        }
    }
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        int nxt = 0;
        if (sp) {
            std::vector<float> lg;
            if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
            nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
        } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(nxt);
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = m.pos;

    std::vector<int> draft_ids;
    bool used_lookup = false;
    if (have_lookup) {
        impl_->sync_suffix_and_append(active_tokens_, last_token);
        const int max_l = std::clamp(look_d, 1, nc_max_verify_drafts_live);
        int32_t lbuf[5] = {};
        const int ln = impl_->suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        if (!impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        }
        // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
        const int need_mtp_kv = std::min(opts_.max_ctx, std::max(cur_pos_, m.pos) + req_depth + 1);
        if (!impl_->ensure_kv_mapped(need_mtp_kv, cfg_, opts_, stats_, err)) return false;
        draft_ids.reserve((size_t)req_depth);
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = gl.d_saved_last_h;

        for (int d = 0; d < req_depth; ++d) {
            if (m.pos >= opts_.max_ctx) break;
            if (!impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_, err, d > 0))
                return false;
            cur_h = gl.d_final_h;
            nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            int pred = 0;
            cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
            cudaStreamSynchronize(gl.stream);
            draft_ids.push_back(pred);
            cur_tok = pred;
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    impl_->defer_final_sync = true;   // the lm_head + argmax below go on the same stream and end in one sync
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=4 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const uint8_t* v_head_q8 = (Vlen <= 6 && impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    int accepted = 0;
    if (!sp) {
        for (int i = 0; i < Vlen; ++i) {
            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
        }
        std::vector<int> target_ids((size_t)Vlen);
        // Also the trunk's error check: forward_tokens left its final sync to this one (defer_final_sync).
        NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (accepted == (int)draft_ids.size()) {
            out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
        }
    } else {
        // Speculative sampling instead of greedy verification (nc_sampling.hpp). Logit rows are copied one at a time,
        // so a rejected draft skips the rows behind it.
        const int V = cfg_.vocab_size;
        std::vector<float>& row = impl_->h_spec_logits;
        row.resize((size_t)V);
        std::string copy_err;
        auto target_logits = [&](int i) -> const float* {
            cudaError_t ce = cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)i * V, (size_t)V * sizeof(float),
                                             cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
            return row.data();
        };
        accepted = nc_spec_verify_drafts(draft_ids, V, *sp, target_logits, *rng, out_tokens);
        if (accepted < 0) {
            err = "MTP speculative sampling: logits copy failed: " + copy_err;
            return false;
        }
    }

    if (used_lookup) {
        impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        if (opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            impl_->mtp_accept_ema = 0.80 * impl_->mtp_accept_ema + 0.20 * step_acc;
            if (impl_->mtp_accept_ema >= 0.65) {
                impl_->mtp_eff_depth = depth;
            } else if (impl_->mtp_accept_ema >= 0.45) {
                impl_->mtp_eff_depth = std::min(depth, 2);
            } else if (impl_->mtp_accept_ema >= 0.25) {
                impl_->mtp_eff_depth = 1;
            } else {
                impl_->mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (one copy kernel per GPU)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        // One rollback launch per GPU over all of its GDP blocks (was 4 cudaMemcpyAsync + cudaSetDevice per block).
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            // Each descriptor pairs a restore destination with a history source, so the block may be reused only
            // while both pointers of every pair are the ones it was built from. Hash both sides of this GPU's GDP
            // blocks first; a different signature (a probe load that allocated histories an earlier build did not
            // have, or a rebuild that moved either side) frees the old block and builds a new one instead of copying
            // through stale pointers.
            uint64_t rb_sig = 1469598103934665603ull;
            for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
                for (const void* p : {static_cast<const void*>(gs.q_conv),
                                      static_cast<const void*>(gs.q_conv_hist),
                                      static_cast<const void*>(gs.k_conv),
                                      static_cast<const void*>(gs.k_conv_hist),
                                      static_cast<const void*>(gs.v_conv),
                                      static_cast<const void*>(gs.v_conv_hist),
                                      static_cast<const void*>(gs.ssm),
                                      static_cast<const void*>(gs.ssm_hist)}) {
                    rb_sig = (rb_sig ^ (uint64_t)(uintptr_t)p) * 1099511628211ull;
                }
            }
            if (g.d_rb_desc != nullptr && g.rb_desc_sig != rb_sig) {
                cudaFree(g.d_rb_desc);
                g.d_rb_desc = nullptr;
                g.n_rb_desc = 0;
                g.rb_max_bytes = 0;
                g.rb_desc_sig = 0;
            }
            if (g.d_rb_desc == nullptr) {
                std::vector<NcRollbackDesc> descs;
                for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                    const auto& bw = impl_->blocks[(size_t)b];
                    if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                    auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (descs.empty()) continue;
                NcRollbackDesc* d_tmp = nullptr;
                cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                if (de == cudaSuccess)
                    de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                if (de != cudaSuccess) {
                    if (d_tmp) cudaFree(d_tmp);
                    err = std::string("MTP rollback descriptors: ") + cudaGetErrorString(de);
                    return false;
                }
                g.d_rb_desc = d_tmp;                    // published only once complete
                g.n_rb_desc = (int)descs.size();
                g.rb_max_bytes = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
                g.rb_desc_sig = rb_sig;
            }
            nc_rollback_copy(g.d_rb_desc, g.n_rb_desc, accepted, g.rb_max_bytes, g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        cur_pos_ = saved_pos + accepted + 1;
        active_tokens_.resize((size_t)cur_pos_);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (m.pos < opts_.max_ctx) {
                    if (!impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                             opts_.shortcut_overlap, opts_.promote_thresh, stats_, err))
                        return false;
                }
                if (accepted > 0 && m.pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                    if (!impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                              opts_.shortcut_overlap, opts_.promote_thresh, stats_, err))
                        return false;
                }
            } else {
                m.pos = saved_mtp_pos + accepted + 1;
            }
        }
        cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (m.pos < opts_.max_ctx) {
                if (!impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_, err))
                    return false;
            }
            if (accepted > 0 && m.pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                if (!impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                          opts_.shortcut_overlap, opts_.promote_thresh, stats_, err))
                    return false;
            }
        } else {
            m.pos = saved_mtp_pos + accepted;
            if (m.pos < opts_.max_ctx && accepted > 0) {
                if (!impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                         gl.d_mtp_x, false, 0, stats_, err))
                    return false;
            }
        }
    }
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err);
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err);
}

}  // namespace strata::nemochonk
