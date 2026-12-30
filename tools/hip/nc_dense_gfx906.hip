#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__)
#error "This prototype targets gfx906 only"
#endif

namespace {
using U4 = unsigned __attribute__((ext_vector_type(4)));
using U2 = unsigned __attribute__((ext_vector_type(2)));
using H2 = _Float16 __attribute__((ext_vector_type(2)));

struct alignas(16) Panel {
    unsigned a[8][132];
    unsigned w[8][68];
};
struct Fetch {
    U4 a;
    U2 w;
};

template<class V, class T>
__device__ __forceinline__ V load(const T* p) {
    V v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, sizeof(V)), sizeof(V));
    return v;
}

__device__ __forceinline__ Fetch fetch(const __half* a, const __half* w, unsigned ia, unsigned iw) {
    return {load<U4>(reinterpret_cast<const char*>(a) + 2u * ia),
            load<U2>(reinterpret_cast<const char*>(w) + 2u * iw)};
}

__device__ __forceinline__ void stage(Panel& s, Fetch v, int t) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) s.a[(t & 1) * 4 + p][t >> 1] = v.a[p];
    #pragma unroll
    for (int p = 0; p < 2; ++p) s.w[(t & 3) * 2 + p][t >> 2] = v.w[p];
}

// Materialize the component: this clang bit-casts vector lvalues from lane zero.
__device__ __forceinline__ H2 pair_value(unsigned word) {
    return __builtin_bit_cast(H2, word);
}

template<int Unroll>
__device__ __forceinline__ void accumulate(const Panel& s, int row, int col, float (&c)[8][4]) {
    #pragma unroll Unroll
    for (int p = 0; p < 8; ++p) {
        if constexpr (Unroll > 1) __builtin_amdgcn_sched_barrier(0);
        const U4 x = load<U4>(&s.a[p][row]);
        const U4 y = load<U4>(&s.a[p][row + 64]);
        const U4 w = load<U4>(&s.w[p][col]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const H2 a = pair_value((i < 4 ? x : y)[i & 3]);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                c[i][j] = __builtin_amdgcn_fdot2(a, pair_value(w[j]), c[i][j], false);
        }
    }
}
}

// C[M,N] = A[M,K] * W[N,K]^T, contiguous row-major, alpha=1, beta=0.
extern "C" __global__ __launch_bounds__(256, 4) void nc_dense_dot2_gfx906(
    const __half* __restrict__ w, const __half* __restrict__ a, float* __restrict__ out, int N, int K) {
    __shared__ Panel tile[2];
    const int t = threadIdx.x;
    const int m0 = blockIdx.y * 128;
    const int n0 = blockIdx.x * 64;
    const int row = ((t >> 3) & 7) * 4 + (t >> 7) * 32;
    const int col = (t & 7) * 4 + ((t >> 6) & 1) * 32;
    const int n = n0 + (t >> 2);
    // Duplicate the last half-tile's valid weights; discard the extra wave stores.
    const unsigned iw = (n < N ? n : n - 32) * K + (t & 3) * 4;
    const unsigned ia = (m0 + (t >> 1)) * K + (t & 1) * 8;

    float c[8][4] = {};
    stage(tile[0], fetch(a, w, ia, iw), t);
    __syncthreads();
    int current = 0;
    #pragma unroll 1
    for (int k = 16; k < K; k += 16) {
        const Fetch next = fetch(a, w, ia + k, iw + k);
        accumulate<8>(tile[current], row, col, c);
        current ^= 1;
        stage(tile[current], next, t);
        __syncthreads();
    }
    accumulate<1>(tile[current], row, col, c);

    if (n0 + col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + row + (i & 3) + (i >> 2) * 64;
            __builtin_memcpy(__builtin_assume_aligned(out + m * N + n0 + col, 16), c[i], 16);
        }
    }
}

hipError_t nc_dense_gfx906(const __half* w, const __half* a, float* c,
                           int M, int N, int K, hipStream_t stream) {
    if (!w || !a || !c || ((uintptr_t(w) | uintptr_t(a) | uintptr_t(c)) & 15) ||
        M <= 0 || M > 8192 || M % 128 || N <= 0 || N > 18528 || N % 32 ||
        K <= 0 || K > 12288 || K % 16)
        return hipErrorInvalidValue;
    nc_dense_dot2_gfx906<<<dim3((N + 63) / 64, M / 128), 256, 0, stream>>>(w, a, c, N, K);
    return hipGetLastError();
}
#ifdef NC_DENSE_STANDALONE
#define ROCBLAS_NO_DEPRECATED_WARNINGS
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {
void hip_ok(hipError_t e, const char* call, int line) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, line, call, hipGetErrorString(e));
    std::exit(2);
}
void rb_ok(rocblas_status s, const char* call, int line) {
    if (s == rocblas_status_success) return;
    std::fprintf(stderr, "%s:%d: %s: rocBLAS status %d\n", __FILE__, line, call, int(s));
    std::exit(2);
}
#define HIP(call) hip_ok((call), #call, __LINE__)
#define RB(call) rb_ok((call), #call, __LINE__)

constexpr double kTolGemmRel = 1e-4;
constexpr double kTolProdRel = 2e-3;
constexpr size_t kGuard = 64;
constexpr unsigned kSeed = 0x5A17C3u;
constexpr int kThreads = 256;
constexpr int kDequantThreads = 128;

struct Shape { int m, n, k; };

enum Arm { kF32 = 0, kHss = 1, kHhs = 2, kCustom = 3, kArmCount = 4 };
const char* arm_name(int a) {
    static const char* const names[] = {"f32", "hss", "hhs", "custom"};
    return (a >= 0 && a < kArmCount) ? names[a] : "?";
}

const Shape kSmoke[] = {{128, 96, 16}, {128, 96, 32}, {128, 96, 48}};
const Shape kProduction[] = {
    {8192, 18528, 3072}, {8192, 3072, 1536}, {8192, 4096, 3072},
    {8192, 3072, 4096}, {8192, 12288, 3072}, {8192, 3072, 12288}};
const Shape kCurve[] = {
    {4096, 18528, 3072}, {4096, 3072, 1536}, {4096, 4096, 3072},
    {4096, 3072, 4096}, {4096, 12288, 3072}, {4096, 3072, 12288},
    {2048, 18528, 3072}, {2048, 3072, 1536}, {2048, 4096, 3072},
    {2048, 3072, 4096}, {2048, 12288, 3072}, {2048, 3072, 12288}};
const Shape kGuardShapes[] = {{96, 64, 16}, {5317, 64, 16}, {128, 1000, 16}, {128, 96, 3071}};

struct Opts {
    std::string mode;
    bool arm[kArmCount] = {true, true, true, true};
    std::string shapes = "default";
    int reps = 3;
    int warmup = 2;
    std::string json;
    int device = 0;
    unsigned seed = kSeed;
    double tol_rel = 0.0;
    double tol_abs = 0.0;
    bool allow_non_gfx906 = false;
    std::string weights;
    std::string act;
    int solution_dat = -1;
    double timeout_s = 0.0;
};

std::string fmt(const char* f, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return std::string(buf);
}

std::string json_str(const std::string& s) {
    std::string out;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') { out += '\\'; out += ch; }
        else if (ch == '\n' || ch == '\r' || ch == '\t') out += ' ';
        else out += ch;
    }
    return out;
}

long proc_kib(const char* path, const char* key) {
    std::FILE* f = std::fopen(path, "r");
    if (!f) return -1;
    char line[256];
    const size_t klen = std::strlen(key);
    long value = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (std::strncmp(line, key, klen) != 0 || line[klen] != ':') continue;
        const char* p = line + klen;
        while (*p == ' ' || *p == '\t') ++p;
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end && end != p) { value = v; break; }
    }
    std::fclose(f);
    return value;
}

struct Memory {
    long hwm_kib = -1, rss_kib = -1, avail_kib = -1, swap_used_kib = -1, vram_used_kib = -1;
    long peak_hwm_kib = -1, low_avail_kib = -1, high_swap_kib = -1, high_vram_kib = -1;
    void sample() {
        hwm_kib = proc_kib("/proc/self/status", "VmHWM");
        rss_kib = proc_kib("/proc/self/status", "VmRSS");
        avail_kib = proc_kib("/proc/meminfo", "MemAvailable");
        const long sf = proc_kib("/proc/meminfo", "SwapFree");
        const long st = proc_kib("/proc/meminfo", "SwapTotal");
        swap_used_kib = (sf >= 0 && st >= 0) ? st - sf : -1;
        size_t vfree = 0, vtotal = 0;
        if (hipMemGetInfo(&vfree, &vtotal) == hipSuccess && vtotal > 0)
            vram_used_kib = long((vtotal - vfree) / 1024);
    }
    void note() {
        if (hwm_kib > peak_hwm_kib) peak_hwm_kib = hwm_kib;
        if (low_avail_kib < 0 || (avail_kib >= 0 && avail_kib < low_avail_kib)) low_avail_kib = avail_kib;
        if (swap_used_kib > high_swap_kib) high_swap_kib = swap_used_kib;
        if (vram_used_kib > high_vram_kib) high_vram_kib = vram_used_kib;
    }
};

struct Gate {
    std::string name;
    std::string detail;
    bool pass = true;
    bool measured = true;
};

struct Report {
    std::vector<std::string> shape_objects;
    std::vector<std::string> guard_objects;
    std::vector<Gate> gates;
    std::vector<std::string> notes;
    Memory mem;
    long host_peak_kib = -1;
    bool timing_implausible = false;
    void add(Gate g) { gates.push_back(std::move(g)); }
    bool ok() const {
        for (const Gate& g : gates) if (!g.pass) return false;
        return true;
    }
    std::string first_failure() const {
        for (const Gate& g : gates)
            if (!g.pass) return g.name + ": " + g.detail;
        return std::string();
    }
};

struct DevBuf {
    void* p = nullptr;
    void alloc(size_t bytes) { HIP(hipMalloc(&p, bytes ? bytes : 16)); }
    ~DevBuf() { if (p) (void)hipFree(p); }
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

uint16_t h_f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float h_bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t h_f32_to_f16(float x) {
    const __half h = __float2half_rn(x);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

float h_f16_to_f32(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

bool read_file(const std::string& path, std::vector<uint8_t>& out, size_t min_bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return out.size() >= min_bytes;
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ __forceinline__ float d_f16_to_f32(uint16_t b) { return __half2float(__ushort_as_half(b)); }

__global__ void __launch_bounds__(128, 8)
kdrv_q8_dequant_h(const uint8_t* __restrict__ src, __half* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 34;
    const float d = d_f16_to_f32(uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8));
    const int8_t q = (int8_t)p[2 + lane];
    dst[b * 32 + lane] = __float2half(d * (float)q);
}

__global__ void __launch_bounds__(128, 8)
kdrv_q8_dequant_f(const uint8_t* __restrict__ src, float* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 34;
    const float d = d_f16_to_f32(uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8));
    const int8_t q = (int8_t)p[2 + lane];
    dst[b * 32 + lane] = d * (float)q;
}

__global__ void kdrv_bf16_to_h(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(d_bf16_to_f32(in[i]));
}

__global__ void kdrv_bf16_to_f(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_bf16_to_f32(in[i]);
}

__global__ void kdrv_f_to_bf16(const float* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_f32_to_bf16(in[i]);
}

__global__ void kdrv_h_to_bf16(const __half* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_f32_to_bf16(__half2float(in[i]));
}

int64_t grid_for(int64_t n) { return (n + kThreads - 1) / kThreads; }

struct Stats {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double max_ref = 0.0;
    double max_c_abs = 0.0;
    double cpu_err = 0.0;
    size_t nonfinite = 0;
    size_t over_half = 0;
};


Stats stats_against(const std::vector<float>& ref, const float* got, size_t count) {
    Stats s;
    long double d2 = 0.0L, r2 = 0.0L;
    for (size_t i = 0; i < count; ++i) {
        const float r = ref[i], g = got[i];
        const double ga = std::abs(double(g));
        if (ga > s.max_c_abs) s.max_c_abs = ga;
        if (ga > 65504.0) ++s.over_half;
        if (!std::isfinite(r) || !std::isfinite(g)) { ++s.nonfinite; continue; }
        const double d = double(g) - double(r);
        d2 += (long double)d * d;
        r2 += (long double)r * r;
        const double ad = std::abs(d);
        if (ad > s.max_abs) s.max_abs = ad;
        const double ar = std::abs(double(r));
        if (ar > s.max_ref) s.max_ref = ar;
    }
    s.rel_l2 = double(std::sqrt(d2 / std::max(r2, 1e-300L)));
    return s;
}

Stats stats_absolute(const float* got, size_t count) {
    Stats s;
    for (size_t i = 0; i < count; ++i) {
        const float g = got[i];
        const double ga = std::abs(double(g));
        if (ga > s.max_c_abs) s.max_c_abs = ga;
        if (ga > 65504.0) ++s.over_half;
        if (!std::isfinite(g)) ++s.nonfinite;
    }
    return s;
}

double abs_limit(double max_ref) { return std::max(1e-3 * max_ref, 1e-6); }

bool tail_is_poison(const std::vector<unsigned char>& tail) {
    for (unsigned char b : tail) if (b != 0xff) return false;
    return true;
}

bool first_bytes_written(const std::vector<unsigned char>& head) {
    for (size_t i = 0; i < 16 && i < head.size(); ++i) if (head[i] != 0xff) return true;
    return false;
}

struct Runners {
    rocblas_handle handle = nullptr;
    hipStream_t stream = nullptr;
    int pinned_solution = -1;
};

rocblas_status gemm_call(const Runners& r, Arm arm, int m, int n, int k,
                         const __half* w_h, const __half* a_h, const float* w_f, const float* a_f,
                         float* c_f32, __half* c_f16, int solution) {
    const float one = 1.0f, zero = 0.0f;
    const bool operands_f32 = (arm == kF32);
    const void* wp = operands_f32 ? static_cast<const void*>(w_f) : static_cast<const void*>(w_h);
    const void* ap = operands_f32 ? static_cast<const void*>(a_f) : static_cast<const void*>(a_h);
    const rocblas_datatype in = operands_f32 ? rocblas_datatype_f32_r : rocblas_datatype_f16_r;
    const bool half_out = (arm == kHhs);
    void* cp = half_out ? static_cast<void*>(c_f16) : static_cast<void*>(c_f32);
    const rocblas_datatype out = half_out ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
    const rocblas_gemm_algo algo =
        solution >= 0 ? rocblas_gemm_algo_solution_index : rocblas_gemm_algo_standard;
    return rocblas_gemm_ex(r.handle, rocblas_operation_transpose, rocblas_operation_none,
                           n, m, k, &one, wp, in, k, ap, in, k, &zero,
                           cp, out, n, cp, out, n, rocblas_datatype_f32_r,
                           algo, solution >= 0 ? solution : 0, 0);
}

rocblas_status gemm_verify_solution(const Runners& r, Arm arm, int m, int n, int k,
                                    const __half* w_h, const __half* a_h,
                                    const float* w_f, const float* a_f,
                                    float* c_f32, __half* c_f16, int solution) {
    const float one = 1.0f, zero = 0.0f;
    const bool operands_f32 = (arm == kF32);
    const void* wp = operands_f32 ? static_cast<const void*>(w_f) : static_cast<const void*>(w_h);
    const void* ap = operands_f32 ? static_cast<const void*>(a_f) : static_cast<const void*>(a_h);
    const rocblas_datatype in = operands_f32 ? rocblas_datatype_f32_r : rocblas_datatype_f16_r;
    const bool half_out = (arm == kHhs);
    void* cp = half_out ? static_cast<void*>(c_f16) : static_cast<void*>(c_f32);
    const rocblas_datatype out = half_out ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
    return rocblas_gemm_ex(r.handle, rocblas_operation_transpose, rocblas_operation_none,
                           n, m, k, &one, wp, in, k, ap, in, k, &zero,
                           cp, out, n, cp, out, n, rocblas_datatype_f32_r,
                           rocblas_gemm_algo_solution_index, solution,
                           rocblas_gemm_flags_check_solution_index);
}

struct Compare {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double max_ref = 0.0;
    size_t nonfinite = 0;
};

Compare assess(const std::vector<float>& ref, const std::vector<float>& got, size_t count) {
    Compare c;
    if (ref.size() != count || got.size() != count) {
        c.nonfinite = count;
        return c;
    }
    long double d2 = 0.0L, r2 = 0.0L;
    for (size_t i = 0; i < count; ++i) {
        const float r = ref[i], g = got[i];
        if (!std::isfinite(r) || !std::isfinite(g)) { ++c.nonfinite; continue; }
        const double d = double(g) - double(r);
        d2 += (long double)d * d;
        r2 += (long double)r * r;
        const double ad = std::abs(d);
        if (ad > c.max_abs) c.max_abs = ad;
        const double ar = std::abs(double(r));
        if (ar > c.max_ref) c.max_ref = ar;
    }
    c.rel_l2 = double(std::sqrt(d2 / std::max(r2, 1e-300L)));
    return c;
}

struct Timing {
    float ms = 0.0f;
    bool implausible = false;
};

Timing timed(const Runners& r, const std::function<void()>& f, int warmup, int reps) {
    hipEvent_t a, b;
    HIP(hipEventCreate(&a));
    HIP(hipEventCreate(&b));
    for (int i = 0; i < warmup; ++i) f();
    HIP(hipEventRecord(a, r.stream));
    for (int i = 0; i < reps; ++i) f();
    HIP(hipEventRecord(b, r.stream));
    HIP(hipEventSynchronize(b));
    float ms = 0.0f;
    HIP(hipEventElapsedTime(&ms, a, b));
    HIP(hipEventDestroy(a));
    HIP(hipEventDestroy(b));
    Timing t;
    t.ms = ms / float(reps);
    t.implausible = !(t.ms > 0.0f) || !std::isfinite(t.ms);
    return t;
}

struct Host {
    std::vector<float> w_f;
    std::vector<__half> w_h;
    std::vector<uint16_t> a_bf16;
    std::vector<float> a_f;
    std::vector<__half> a_h;
};

Host build_host(const Shape& s, unsigned seed, bool integer_path, const std::vector<uint8_t>& act_blob) {
    Host h;
    h.w_f.resize(size_t(s.n) * s.k);
    h.w_h.resize(size_t(s.n) * s.k);
    h.a_bf16.resize(size_t(s.m) * s.k);
    h.a_f.resize(size_t(s.m) * s.k);
    h.a_h.resize(size_t(s.m) * s.k);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> small(-3, 3);
    for (size_t i = 0; i < h.w_f.size(); ++i) {
        const float v = integer_path ? float(small(rng)) : dist(rng);
        h.w_f[i] = v;
        h.w_h[i] = __float2half_rn(v);
    }
    const bool replay = act_blob.size() == h.a_bf16.size() * sizeof(uint16_t);
    for (size_t i = 0; i < h.a_bf16.size(); ++i) {
        if (replay) {
            std::memcpy(&h.a_bf16[i], act_blob.data() + i * 2, 2);
        } else {
            const float v = integer_path ? float(small(rng)) : dist(rng);
            h.a_bf16[i] = h_f32_to_bf16(v);
        }
        const float exact = h_bf16_to_f32(h.a_bf16[i]);
        h.a_f[i] = exact;
        h.a_h[i] = __float2half_rn(exact);
    }
    return h;
}

struct SamplePoint { int m, n; double dot; };

std::vector<SamplePoint> cpu_samples(const Host& h, const Shape& s) {
    std::vector<SamplePoint> out;
    const int ms[3] = {0, s.m > 128 ? 127 : s.m / 2, s.m - 1};
    const int ns[6] = {0, 31, 32, 63, 64, s.n - 1};
    for (int m : ms) {
        if (m < 0 || m >= s.m) continue;
        for (int n : ns) {
            if (n < 0 || n >= s.n) continue;
            double dot = 0.0;
            for (int k = 0; k < s.k; ++k)
                dot += double(__half2float(h.w_h[size_t(n) * s.k + k])) *
                       double(__half2float(h.a_h[size_t(m) * s.k + k]));
            out.push_back({m, n, dot});
        }
    }
    return out;
}

double cpu_error(const std::vector<SamplePoint>& pts, const std::vector<float>& got, int n) {
    double worst = 0.0;
    for (const SamplePoint& q : pts) {
        const size_t idx = size_t(q.m) * n + q.n;
        if (idx >= got.size()) continue;
        const double d = std::abs(double(got[idx]) - q.dot);
        if (d > worst) worst = d;
    }
    return worst;
}

bool dequant_blob_into_host(const std::vector<uint8_t>& blob, size_t blocks, Host& h) {
    if (blob.size() < blocks * 34) return false;
    if (h.w_f.size() != blocks * 32 || h.w_h.size() != blocks * 32) return false;
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t* p = blob.data() + b * 34;
        const float d = h_f16_to_f32(uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8));
        for (int i = 0; i < 32; ++i) {
            const float v = d * float(int8_t(p[2 + i]));
            h.w_f[b * 32 + i] = v;
            h.w_h[b * 32 + i] = __float2half_rn(v);
        }
    }
    return true;
}

std::string shape_json(const Shape& s, const Stats* arm_stats, const float* arm_ms,
                       const double* arm_tflops, const bool* arm_on, const int* arm_solution,
                       bool timing, bool determinism, bool guard_ok) {
    std::string out = fmt("{\"m\":%d,\"n\":%d,\"k\":%d,\"timing\":%s,\"determinism_ok\":%s,\"guard_ok\":%s,\"arms\":[",
                          s.m, s.n, s.k, timing ? "true" : "false",
                          determinism ? "true" : "false", guard_ok ? "true" : "false");
    bool first = true;
    for (int a = 0; a < kArmCount; ++a) {
        if (!arm_on[a]) continue;
        if (!first) out += ",";
        first = false;
        out += fmt("{\"arm\":\"%s\",\"rel_l2\":%.10g,\"max_abs\":%.10g,\"cpu_sample_abs\":%.10g,"
                   "\"max_c_abs\":%.10g,\"over_65504\":%zu,\"nonfinite\":%zu,\"ms\":%.6f,"
                   "\"tflops\":%.6f,\"solution\":%d}",
                   arm_name(a), arm_stats[a].rel_l2, arm_stats[a].max_abs, arm_stats[a].cpu_err,
                   arm_stats[a].max_c_abs, arm_stats[a].over_half, arm_stats[a].nonfinite,
                   arm_ms ? arm_ms[a] : 0.0f,
                   arm_tflops ? arm_tflops[a] : 0.0, arm_solution[a]);
    }
    out += "]}";
    return out;
}

bool run_shape(const Shape& s, const Opts& o, Runners& r, Report& rep, bool timing,
               const std::vector<uint8_t>& act_blob) {
    const int M = s.m, N = s.n, K = s.k;
    const bool integer_path = (M == 128 && N == 96);
    const size_t count = size_t(M) * N;
    const size_t guard_bytes = kGuard * sizeof(float);
    const size_t c_f32_bytes = count * sizeof(float) + guard_bytes;
    const size_t c_f16_bytes = count * sizeof(__half) + kGuard * sizeof(__half);
    const bool arm_on[kArmCount] = {o.arm[0], o.arm[1], o.arm[2], o.arm[3]};

    Host h = build_host(s, o.seed, integer_path, act_blob);
    bool real_weights = false;
    if (!o.weights.empty()) {
        std::vector<uint8_t> blob;
        const size_t blocks = size_t(N) * K / 32;
        real_weights = read_file(o.weights, blob, blocks * 34) && dequant_blob_into_host(blob, blocks, h);
    }
    rep.mem.sample();
    rep.mem.note();
    rep.host_peak_kib = rep.mem.peak_hwm_kib;
    DevBuf dw_f, dw_h, da_f, da_h, dc_f, dc_h;
    dw_f.alloc(h.w_f.size() * sizeof(float));
    dw_h.alloc(h.w_h.size() * sizeof(__half));
    da_f.alloc(h.a_f.size() * sizeof(float));
    da_h.alloc(h.a_h.size() * sizeof(__half));
    dc_f.alloc(c_f32_bytes);
    dc_h.alloc(c_f16_bytes);
    HIP(hipMemcpyAsync(dw_f.p, h.w_f.data(), h.w_f.size() * sizeof(float), hipMemcpyHostToDevice, r.stream));
    HIP(hipMemcpyAsync(dw_h.p, h.w_h.data(), h.w_h.size() * sizeof(__half), hipMemcpyHostToDevice, r.stream));
    HIP(hipMemcpyAsync(da_f.p, h.a_f.data(), h.a_f.size() * sizeof(float), hipMemcpyHostToDevice, r.stream));
    HIP(hipMemcpyAsync(da_h.p, h.a_h.data(), h.a_h.size() * sizeof(__half), hipMemcpyHostToDevice, r.stream));
    HIP(hipStreamSynchronize(r.stream));
    const std::vector<SamplePoint> samples = cpu_samples(h, s);
    h.w_f.clear();
    h.w_h.clear();
    h.a_f.clear();
    h.a_h.clear();
    rep.mem.sample();
    rep.mem.note();

    auto launch = [&](Arm arm) -> bool {
        if (arm == kCustom) {
            const hipError_t e = nc_dense_gfx906(
                static_cast<const __half*>(dw_h.p), static_cast<const __half*>(da_h.p),
                static_cast<float*>(dc_f.p), M, N, K, r.stream);
            if (e != hipSuccess) {
                std::fprintf(stderr, "custom launch M=%d N=%d K=%d: %s\n", M, N, K, hipGetErrorString(e));
                return false;
            }
            return true;
        }
        const rocblas_status st = gemm_call(r, arm, M, N, K, static_cast<const __half*>(dw_h.p),
                                            static_cast<const __half*>(da_h.p),
                                            static_cast<const float*>(dw_f.p),
                                            static_cast<const float*>(da_f.p),
                                            static_cast<float*>(dc_f.p),
                                            static_cast<__half*>(dc_h.p), r.pinned_solution);
        if (st != rocblas_status_success) {
            std::fprintf(stderr, "rocBLAS %s launch M=%d N=%d K=%d: status %d\n",
                         arm_name(arm), M, N, K, int(st));
            return false;
        }
        return true;
    };

    std::vector<float> ref(count);
    std::vector<Stats> st(kArmCount);
    std::vector<float> ms(kArmCount, 0.0f);
    std::vector<double> tf(kArmCount, 0.0);
    std::vector<int> sol(kArmCount, -1);
    std::vector<float> hss_out, custom_out;
    bool guard_ok = true;
    bool first_bytes_ok = true;
    bool launch_ok = true;
    bool det_ok = true;
    bool det_measured = false;
    const int ref_arm = arm_on[kF32] ? int(kF32) : (arm_on[kHss] ? int(kHss) : -1);

    if (o.solution_dat >= 0) {
        r.pinned_solution = -1;
        const int public_index = o.solution_dat + 1;
        bool verified = true;
        for (int a = kHss; a <= kHhs; ++a) {
            if (!arm_on[a]) continue;
            const rocblas_status v = gemm_verify_solution(r, Arm(a), M, N, K,
                static_cast<const __half*>(dw_h.p), static_cast<const __half*>(da_h.p),
                static_cast<const float*>(dw_f.p), static_cast<const float*>(da_f.p),
                static_cast<float*>(dc_f.p), static_cast<__half*>(dc_h.p), public_index);
            if (v != rocblas_status_success) {
                verified = false;
                std::fprintf(stderr, "solution .dat index %d (public %d) refused for M=%d N=%d K=%d arm=%s"
                             " (status %d, flags=0x8)\n", o.solution_dat, public_index, M, N, K,
                             arm_name(a), int(v));
            }
            HIP(hipStreamSynchronize(r.stream));
        }
        rep.add({"solution_check", fmt(".dat index %d -> public %d %s (flags=0x8, no kernel launched)",
                                      o.solution_dat, public_index, verified ? "accepted" : "refused"),
                 verified, true});
        if (verified) r.pinned_solution = public_index;
    }

    for (int a = 0; a < kArmCount; ++a) {
        if (!arm_on[a]) continue;
        void* cb = (a == kHhs) ? dc_h.p : dc_f.p;
        const size_t cb_bytes = (a == kHhs) ? c_f16_bytes : c_f32_bytes;
        HIP(hipMemsetAsync(cb, 0xff, cb_bytes, r.stream));
        if (!launch(Arm(a))) {
            launch_ok = false;
            break;
        }
        HIP(hipGetLastError());
        HIP(hipStreamSynchronize(r.stream));
        std::vector<float> out(count);
        if (a == kHhs) {
            std::vector<__half> tmp(count);
            HIP(hipMemcpy(tmp.data(), dc_h.p, count * sizeof(__half), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < count; ++i) out[i] = __half2float(tmp[i]);
        } else {
            HIP(hipMemcpy(out.data(), dc_f.p, count * sizeof(float), hipMemcpyDeviceToHost));
        }
        const double cpu = cpu_error(samples, out, N);
        const void* cbase = (a == kHhs) ? dc_h.p : dc_f.p;
        const size_t cbytes = (a == kHhs) ? count * sizeof(__half) : count * sizeof(float);
        const size_t tail_bytes = (a == kHhs) ? kGuard * sizeof(__half) : guard_bytes;
        std::vector<unsigned char> tail(tail_bytes);
        HIP(hipMemcpy(tail.data(), static_cast<const unsigned char*>(cbase) + cbytes,
                      tail_bytes, hipMemcpyDeviceToHost));
        std::vector<unsigned char> head(16);
        HIP(hipMemcpy(head.data(), cbase, head.size(), hipMemcpyDeviceToHost));
        guard_ok = guard_ok && tail_is_poison(tail);
        first_bytes_ok = first_bytes_ok && first_bytes_written(head);
        if (a == ref_arm) {
            ref = out;
            st[a] = stats_absolute(out.data(), count);
        } else if (ref_arm >= 0) {
            st[a] = stats_against(ref, out.data(), count);
        } else {
            st[a] = stats_absolute(out.data(), count);
        }
        st[a].cpu_err = cpu;
        if (a == kHss) hss_out = std::move(out);
        else if (a == kCustom) custom_out = std::move(out);
        sol[a] = (a == kF32 || a == kCustom) ? -1 : r.pinned_solution;
        rep.mem.sample();
        rep.mem.note();
    }

    if (launch_ok && arm_on[kCustom]) {
        HIP(hipMemsetAsync(dc_f.p, 0xff, c_f32_bytes, r.stream));
        launch_ok = launch_ok && launch(kCustom);
        HIP(hipStreamSynchronize(r.stream));
        std::vector<float> again(count);
        HIP(hipMemcpy(again.data(), dc_f.p, count * sizeof(float), hipMemcpyDeviceToHost));
        det_ok = custom_out.size() == count &&
                 std::memcmp(again.data(), custom_out.data(), count * sizeof(float)) == 0;
        det_measured = true;
        rep.add({fmt("T-F %dx%dx%d", M, N, K),
                 det_ok ? "custom bitwise identical across two runs" : "custom differs between two runs",
                 det_ok, true});
    } else if (!arm_on[kCustom]) {
        rep.add({fmt("T-F %dx%dx%d", M, N, K), "custom arm not selected", true, false});
    }

    if (launch_ok && timing) {
        const int order[kArmCount * 2] = {kF32, kHss, kHhs, kCustom, kCustom, kHhs, kHss, kF32};
        std::vector<int> hits(kArmCount, 0);
        for (int i = 0; i < kArmCount * 2; ++i) {
            const int a = order[i];
            if (!arm_on[a]) continue;
            const Timing t = timed(r, [&] { (void)launch(Arm(a)); }, o.warmup, o.reps);
            if (t.implausible) {
                rep.timing_implausible = true;
                continue;
            }
            ms[a] += t.ms;
            ++hits[a];
        }
        for (int a = 0; a < kArmCount; ++a)
            if (hits[a] > 0) {
                ms[a] /= float(hits[a]);
                tf[a] = 2.0 * double(M) * double(N) * double(K) / (double(ms[a]) * 1e9);
            }
        rep.mem.sample();
        rep.mem.note();
    }

    if (!launch_ok) {
        rep.add({fmt("launch %dx%dx%d", M, N, K), "a launch failed", false, true});
        return false;
    }

    if (arm_on[kHss] && arm_on[kCustom]) {
        const Compare ta = assess(hss_out, custom_out, count);
        const double rel = o.tol_rel > 0.0 ? o.tol_rel : kTolGemmRel;
        const double lim = o.tol_abs > 0.0 ? o.tol_abs : (integer_path ? 0.0 : abs_limit(ta.max_ref));
        const double cpu_all[2] = {st[kHss].cpu_err, st[kCustom].cpu_err};
        const bool pass = ta.nonfinite == 0 && ta.rel_l2 <= rel && ta.max_abs <= lim &&
                          cpu_all[1] <= lim;
        rep.add({fmt("T-A %dx%dx%d", M, N, K),
                 fmt("custom vs hss rel_l2=%.4g (<=%.4g) max_abs=%.4g (<=%.4g) nonfinite=%zu "
                     "cpu_sample hss=%.4g custom=%.4g",
                     ta.rel_l2, rel, ta.max_abs, lim, ta.nonfinite, cpu_all[0], cpu_all[1]),
                 pass, true});
    } else {
        rep.add({fmt("T-A %dx%dx%d", M, N, K), "needs hss and custom", true, false});
    }

    for (int a = kHss; a <= kCustom; ++a) {
        if (!arm_on[a]) continue;
        if (!arm_on[kF32]) {
            rep.add({fmt("T-B %s %dx%dx%d", arm_name(a), M, N, K), "needs the f32 arm", true, false});
            continue;
        }
        const bool pass = st[a].nonfinite == 0 && st[a].rel_l2 <= kTolProdRel;
        rep.add({fmt("T-B %s %dx%dx%d", arm_name(a), M, N, K),
                 fmt("vs f32 rel_l2=%.4g (<=%.4g) nonfinite=%zu", st[a].rel_l2, kTolProdRel, st[a].nonfinite),
                 pass, true});
    }

    if (arm_on[kCustom]) {
        const bool pass = (!arm_on[kF32] || st[kF32].over_half == 0) && st[kCustom].over_half == 0;
        rep.add({fmt("T-C %dx%dx%d", M, N, K),
                 fmt("over_65504 f32=%zu hss=%zu hhs=%zu custom=%zu; max|C| f32=%.6g custom=%.6g",
                     st[kF32].over_half, st[kHss].over_half, st[kHhs].over_half, st[kCustom].over_half,
                     st[kF32].max_c_abs, st[kCustom].max_c_abs),
                 pass, true});
    } else {
        rep.add({fmt("T-C %dx%dx%d", M, N, K), "needs the custom arm", true, false});
    }

    rep.add({fmt("guard %dx%dx%d", M, N, K),
             guard_ok ? "64-float guard band intact for every arm" : "guard band was written",
             guard_ok, true});
    rep.add({fmt("written %dx%dx%d", M, N, K),
             first_bytes_ok ? "first 16 bytes of C left the poison value" : "C was not written",
             first_bytes_ok, true});

    if (timing && arm_on[kHss] && arm_on[kCustom]) {
        std::string detail;
        bool pass = true;
        if (ms[kHss] > 0.0f && ms[kCustom] > 0.0f) {
            const double gain = tf[kCustom] / tf[kHss];
            pass = tf[kCustom] > tf[kHss];
            detail = fmt("custom %.4f TFLOP/s vs hss %.4f TFLOP/s (%.3fx)", tf[kCustom], tf[kHss], gain);
            if (arm_on[kF32] && ms[kF32] > 0.0f)
                detail += fmt("; vs f32 %.4fx", tf[kCustom] / tf[kF32]);
        } else {
            pass = false;
            detail = "a rate is missing";
        }
        rep.add({fmt("T-D %dx%dx%d", M, N, K), detail, pass, true});
    } else {
        rep.add({fmt("T-D %dx%dx%d", M, N, K), timing ? "needs hss and custom" : "no timing in this mode", true, false});
    }

    std::printf("M=%d N=%d K=%d", M, N, K);
    for (int a = 0; a < kArmCount; ++a) {
        if (!arm_on[a]) continue;
        std::printf(" %s[rel=%.4g abs=%.4g cpu=%.4g max=%.6g over=%zu nonfin=%zu",
                    arm_name(a), st[a].rel_l2, st[a].max_abs, st[a].cpu_err, st[a].max_c_abs,
                    st[a].over_half, st[a].nonfinite);
        if (timing && ms[a] > 0.0f) std::printf(" ms=%.4f tf=%.3f", ms[a], tf[a]);
        std::printf("]");
    }
    std::printf("\n");
    std::fflush(stdout);

    const Stats* st_ptr = st.data();
    rep.shape_objects.push_back(shape_json(s, st_ptr, timing ? ms.data() : nullptr,
                                           timing ? tf.data() : nullptr, arm_on, sol.data(),
                                           timing, det_measured && det_ok, guard_ok));
    rep.notes.push_back(fmt("%dx%dx%d weights=%s activations=%s", M, N, K,
                            real_weights ? "replayed" : "synthetic",
                            act_blob.size() == size_t(M) * K * 2 ? "replayed" : "synthetic"));
    return true;
}

struct ChainArm { const char* name; bool half_operands; bool custom; };
const ChainArm kChainArms[] = {
    {"prod", false, false},
    {"f16", true, false},
    {"custom", true, true},
};
constexpr int kChainCount = 3;

bool run_chain(const Shape& s, const Opts& o, Runners& r, Report& rep,
               const std::vector<uint8_t>& w_blob, bool real_weights,
               const std::vector<uint8_t>& act_blob) {
    const int M = s.m, N = s.n, K = s.k;
    const size_t blocks = size_t(N) * K / 32;
    const size_t count = size_t(M) * N;
    if (w_blob.size() < blocks * 34) {
        rep.add({fmt("chain %dx%dx%d", M, N, K), "weight blob smaller than N*K/32*34 bytes", false, true});
        return false;
    }
    Host h = build_host(s, o.seed, false, act_blob);
    const bool real_act = act_blob.size() == size_t(M) * K * sizeof(uint16_t);
    DevBuf dblob, dw_f, dw_h, da_f, da_h, dbf, dc_f, dc_h, dout;
    h.w_f.clear();
    h.w_h.clear();
    dblob.alloc(blocks * 34);
    dw_f.alloc(size_t(N) * K * sizeof(float));
    dw_h.alloc(size_t(N) * K * sizeof(__half));
    da_f.alloc(size_t(M) * K * sizeof(float));
    da_h.alloc(size_t(M) * K * sizeof(__half));
    dc_f.alloc(count * sizeof(float) + kGuard * sizeof(float));
    dc_h.alloc(count * sizeof(__half) + kGuard * sizeof(__half));
    dout.alloc(count * sizeof(uint16_t));
    dbf.alloc(h.a_bf16.size() * sizeof(uint16_t));
    HIP(hipMemcpyAsync(dblob.p, w_blob.data(), blocks * 34, hipMemcpyHostToDevice, r.stream));
    HIP(hipMemcpyAsync(dbf.p, h.a_bf16.data(), h.a_bf16.size() * sizeof(uint16_t),
                       hipMemcpyHostToDevice, r.stream));
    h.a_f.clear();
    h.a_h.clear();
    HIP(hipStreamSynchronize(r.stream));
    const int64_t elems = int64_t(M) * K;
    rep.mem.sample();
    rep.mem.note();

    auto chain = [&](const ChainArm& a) -> rocblas_status {
        const int64_t gq = (int64_t(blocks) + 3) / 4;
        const int64_t ga = grid_for(elems);
        const int64_t gc = grid_for(int64_t(count));
        if (a.half_operands) {
            kdrv_q8_dequant_h<<<gq, kDequantThreads, 0, r.stream>>>(
                static_cast<const uint8_t*>(dblob.p), static_cast<__half*>(dw_h.p), int64_t(blocks));
            kdrv_bf16_to_h<<<ga, kThreads, 0, r.stream>>>(
                static_cast<const uint16_t*>(dbf.p), static_cast<__half*>(da_h.p), int64_t(M) * K);
        } else {
            kdrv_q8_dequant_f<<<gq, kDequantThreads, 0, r.stream>>>(
                static_cast<const uint8_t*>(dblob.p), static_cast<float*>(dw_f.p), int64_t(blocks));
            kdrv_bf16_to_f<<<ga, kThreads, 0, r.stream>>>(
                static_cast<const uint16_t*>(dbf.p), static_cast<float*>(da_f.p), int64_t(M) * K);
        }
        if (a.custom) {
            const hipError_t e = nc_dense_gfx906(static_cast<const __half*>(dw_h.p),
                                                static_cast<const __half*>(da_h.p),
                                                static_cast<float*>(dc_f.p), M, N, K, r.stream);
            if (e != hipSuccess) return rocblas_status_internal_error;
        } else {
            const Arm arm = a.half_operands ? kHhs : kF32;
            const rocblas_status st = gemm_call(r, arm, M, N, K,
                static_cast<const __half*>(dw_h.p), static_cast<const __half*>(da_h.p),
                static_cast<const float*>(dw_f.p), static_cast<const float*>(da_f.p),
                static_cast<float*>(dc_f.p), static_cast<__half*>(dc_h.p), -1);
            if (st != rocblas_status_success) return st;
        }
        if (a.half_operands && !a.custom)
            kdrv_h_to_bf16<<<gc, kThreads, 0, r.stream>>>(static_cast<const __half*>(dc_h.p),
                                                          static_cast<uint16_t*>(dout.p), int64_t(count));
        else
            kdrv_f_to_bf16<<<gc, kThreads, 0, r.stream>>>(static_cast<const float*>(dc_f.p),
                                                          static_cast<uint16_t*>(dout.p), int64_t(count));
        return rocblas_status_success;
    };

    std::vector<float> chain_ms(kChainCount, 0.0f);
    for (int i = 0; i < kChainCount; ++i) {
        for (int w = 0; w < o.warmup; ++w)
            if (chain(kChainArms[i]) != rocblas_status_success) {
                rep.add({fmt("chain %s", kChainArms[i].name), "a launch failed", false, true});
                return false;
            }
    }
    HIP(hipGetLastError());
    HIP(hipStreamSynchronize(r.stream));
    for (int i = 0; i < kChainCount; ++i) {
        const Timing t = timed(r, [&] { (void)chain(kChainArms[i]); }, 0, o.reps);
        if (t.implausible) rep.timing_implausible = true;
        chain_ms[i] = t.ms;
    }
    std::vector<uint16_t> out_ref(count), out_arm(count);
    HIP(hipMemcpy(out_ref.data(), dout.p, count * sizeof(uint16_t), hipMemcpyDeviceToHost));
    std::vector<double> rel(kChainCount, 0.0);
    for (int i = 1; i < kChainCount; ++i) {
        if (chain(kChainArms[i]) != rocblas_status_success) continue;
        HIP(hipStreamSynchronize(r.stream));
        HIP(hipMemcpy(out_arm.data(), dout.p, count * sizeof(uint16_t), hipMemcpyDeviceToHost));
        long double d2 = 0.0L, r2 = 0.0L;
        for (size_t j = 0; j < count; ++j) {
            const double a = h_bf16_to_f32(out_ref[j]), b = h_bf16_to_f32(out_arm[j]);
            const double d = b - a;
            d2 += (long double)d * d;
            r2 += (long double)a * a;
        }
        rel[i] = double(std::sqrt(d2 / std::max(r2, 1e-300L)));
    }
    rep.mem.sample();
    rep.mem.note();

    const bool pass = chain_ms[0] > 0.0f && chain_ms[2] > 0.0f && chain_ms[2] <= chain_ms[0];
    rep.add({fmt("T-E %dx%dx%d", M, N, K),
             fmt("chain ms prod=%.4f f16=%.4f custom=%.4f; bf16 rel_l2 f16=%.3g custom=%.3g "
                 "weights=%s activations=%s",
                 chain_ms[0], chain_ms[1], chain_ms[2], rel[1], rel[2],
                 real_weights ? "replayed" : "synthetic",
                 real_act ? "replayed" : "synthetic"),
             pass, true});

    std::string obj = fmt("{\"m\":%d,\"n\":%d,\"k\":%d,\"weights\":\"%s\",\"activations\":\"%s\",\"chains\":[",
                          M, N, K, real_weights ? "replayed" : "synthetic",
                          real_act ? "replayed" : "synthetic");
    for (int i = 0; i < kChainCount; ++i) {
        if (i) obj += ",";
        obj += fmt("{\"arm\":\"%s\",\"ms\":%.6f,\"tflops\":%.6f,\"rel_l2\":%.10g}",
                   kChainArms[i].name, chain_ms[i],
                   2.0 * double(M) * double(N) * double(K) / (double(std::max(chain_ms[i], 1e-9f)) * 1e9),
                   rel[i]);
    }
    obj += "]}";
    rep.shape_objects.push_back(obj);
    std::printf("chain M=%d N=%d K=%d prod=%.4f ms f16=%.4f ms custom=%.4f ms\n",
                M, N, K, chain_ms[0], chain_ms[1], chain_ms[2]);
    std::fflush(stdout);
    return true;
}

bool run_guard(const Opts& o, Runners& r, Report& rep) {
    (void)o;
    size_t w_halves = 1, a_halves = 1, c_floats = 1;
    for (const Shape& s : kGuardShapes) {
        w_halves = std::max(w_halves, size_t(s.n) * size_t(s.k));
        a_halves = std::max(a_halves, size_t(s.m) * size_t(s.k));
        c_floats = std::max(c_floats, size_t(s.m) * size_t(s.n));
    }
    w_halves = std::max(w_halves, size_t(18560) * 16);
    a_halves = std::max(a_halves, size_t(8320) * 16);
    c_floats = std::max(c_floats, size_t(8320) * 64);
    DevBuf dw, da, dc;
    dw.alloc(w_halves * sizeof(__half));
    da.alloc(a_halves * sizeof(__half));
    dc.alloc(c_floats * sizeof(float));
    HIP(hipMemset(dw.p, 0, 16));
    HIP(hipStreamSynchronize(r.stream));
    const __half* w = static_cast<const __half*>(dw.p);
    const __half* a = static_cast<const __half*>(da.p);
    float* c = static_cast<float*>(dc.p);

    struct Case { Shape s; const char* kind; int warp; };
    std::vector<Case> cases;
    for (const Shape& s : kGuardShapes) cases.push_back({s, "shape", 0});
    cases.push_back({{128, 96, 16}, "unaligned_w", 1});
    cases.push_back({{128, 96, 16}, "unaligned_a", 2});
    cases.push_back({{128, 96, 16}, "unaligned_c", 3});
    cases.push_back({{128, 18560, 16}, "too_large_n", 0});
    cases.push_back({{128, 64, 12304}, "too_large_k", 0});
    cases.push_back({{8320, 64, 16}, "too_large_m", 0});

    bool all = true;
    for (const Case& cs : cases) {
        const size_t span = std::min(size_t(cs.s.m) * size_t(cs.s.n), c_floats);
        HIP(hipMemsetAsync(c, 0xff, span * sizeof(float), r.stream));
        HIP(hipStreamSynchronize(r.stream));
        const __half* ww = cs.warp == 1 ? reinterpret_cast<const __half*>(reinterpret_cast<const char*>(w) + 2) : w;
        const __half* aa = cs.warp == 2 ? reinterpret_cast<const __half*>(reinterpret_cast<const char*>(a) + 2) : a;
        float* cc = cs.warp == 3 ? reinterpret_cast<float*>(reinterpret_cast<char*>(c) + 2) : c;
        const hipError_t e = nc_dense_gfx906(ww, aa, cc, cs.s.m, cs.s.n, cs.s.k, r.stream);
        const hipError_t after = hipGetLastError();
        HIP(hipStreamSynchronize(r.stream));
        std::vector<float> check(span);
        HIP(hipMemcpy(check.data(), c, check.size() * sizeof(float), hipMemcpyDeviceToHost));
        bool untouched = true;
        for (float v : check) {
            unsigned char raw[4];
            std::memcpy(raw, &v, 4);
            if (raw[0] != 0xff || raw[1] != 0xff || raw[2] != 0xff || raw[3] != 0xff) { untouched = false; break; }
        }
        const bool refused = (e == hipErrorInvalidValue);
        const bool quiet = (after == hipSuccess);
        const bool pass = refused && quiet && untouched;
        all = all && pass;
        rep.add({fmt("guard %s M=%d N=%d K=%d", cs.kind, cs.s.m, cs.s.n, cs.s.k),
                 fmt("return=%s last_error=%s C %s", hipGetErrorString(e),
                     hipGetErrorString(after), untouched ? "untouched" : "modified"),
                 pass, true});
        rep.guard_objects.push_back(fmt("{\"kind\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,"
                                        "\"return\":\"%s\",\"launched\":%s,\"untouched\":%s,\"pass\":%s}",
                                        cs.kind, cs.s.m, cs.s.n, cs.s.k, hipGetErrorString(e),
                                        quiet ? "false" : "true", untouched ? "true" : "false",
                                        pass ? "true" : "false"));
    }
    std::printf("guard cases: %zu, failures: %s\n", cases.size(), all ? "none" : "see above");
    std::fflush(stdout);
    return all;
}


std::vector<uint8_t> synthetic_blob(size_t blocks, unsigned seed) {
    std::vector<uint8_t> blob(blocks * 34);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    std::uniform_int_distribution<int> q(-127, 127);
    for (size_t b = 0; b < blocks; ++b) {
        const uint16_t d = h_f32_to_f16(dist(rng));
        blob[b * 34] = uint8_t(d & 0xFF);
        blob[b * 34 + 1] = uint8_t(d >> 8);
        for (int i = 0; i < 32; ++i) blob[b * 34 + 2 + i] = uint8_t(int8_t(q(rng)));
    }
    return blob;
}

void usage(const char* p) {
    std::fprintf(stderr,
        "Usage: %s --check|--compare|--chain|--guard [options]\n"
        "  --arms LIST        f32,hss,hhs,custom (default all four)\n"
        "  --shapes default|smoke|all\n"
        "                     default: smoke + six M=8192 shapes; --check adds the M=4096/2048 curve\n"
        "                     and the guard cases; all: also times smoke and adds the curve to --compare\n"
        "  --reps N (3)  --warmup N (2)  --json PATH  --device N (0)  --seed N (0x%X)\n"
        "  --tolerance-rel R  --tolerance-abs A  --solution N  --allow-non-gfx906\n"
        "  --weights FILE (raw Q8_0 blob)  --act FILE (bf16 activation dump)\n"
        "  --timeout-s N\n"
        "Exit: 0 all gates pass, 1 a correctness gate failed, 2 usage/arch/environment, 3 timing implausible.\n"
        "Compile-only builds never reach here; running this binary needs the GPU window owner.\n",
        p, kSeed);
}

bool parse_arms(const std::string& v, Opts& o) {
    for (int a = 0; a < kArmCount; ++a) o.arm[a] = false;
    size_t start = 0;
    while (start <= v.size()) {
        const size_t comma = v.find(',', start);
        const std::string tok = v.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        bool found = false;
        for (int a = 0; a < kArmCount; ++a)
            if (tok == arm_name(a)) { o.arm[a] = true; found = true; }
        if (!found) {
            std::fprintf(stderr, "unknown arm: %s\n", tok.c_str());
            return false;
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return true;
}

bool parse(int argc, char** argv, Opts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--check" || a == "--compare" || a == "--chain" || a == "--guard") o.mode = a;
        else if (a == "--arms") { if (!parse_arms(val("--arms"), o)) return false; }
        else if (a == "--shapes") o.shapes = val("--shapes");
        else if (a == "--reps") o.reps = std::atoi(val("--reps").c_str());
        else if (a == "--warmup") o.warmup = std::atoi(val("--warmup").c_str());
        else if (a == "--json") o.json = val("--json");
        else if (a == "--device") o.device = std::atoi(val("--device").c_str());
        else if (a == "--seed") o.seed = unsigned(std::strtoul(val("--seed").c_str(), nullptr, 0));
        else if (a == "--tolerance-rel") o.tol_rel = std::atof(val("--tolerance-rel").c_str());
        else if (a == "--tolerance-abs") o.tol_abs = std::atof(val("--tolerance-abs").c_str());
        else if (a == "--allow-non-gfx906") o.allow_non_gfx906 = true;
        else if (a == "--weights") o.weights = val("--weights");
        else if (a == "--act") o.act = val("--act");
        else if (a == "--solution") o.solution_dat = std::atoi(val("--solution").c_str());
        else if (a == "--timeout-s") o.timeout_s = std::atof(val("--timeout-s").c_str());
        else if (a == "-h" || a == "--help") { usage(argv[0]); std::exit(0); }
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); return false; }
    }
    if (o.reps < 1) o.reps = 1;
    if (o.warmup < 0) o.warmup = 0;
    return !o.mode.empty();
}

void write_json(const Opts& o, const Report& rep, const char* arch, const char* rocblas_version,
                const char* gpu_name, int bus, bool ok_flag, int exit_code) {
    if (o.json.empty()) return;
    std::ofstream f(o.json);
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", o.json.c_str());
        return;
    }
    f << "{\n";
    f << "  \"tool\": \"nc_dense_gfx906\",\n";
    f << "  \"mode\": \"" << json_str(o.mode) << "\",\n";
    f << "  \"exit_code\": " << exit_code << ",\n";
    f << "  \"all_gates_pass\": " << (ok_flag ? "true" : "false") << ",\n";
    f << "  \"device\": {\"index\": " << o.device << ", \"name\": \"" << json_str(gpu_name)
      << "\", \"arch\": \"" << json_str(arch) << "\", \"pci_bus\": " << bus << "},\n";
    f << "  \"rocblas_version\": \"" << json_str(rocblas_version) << "\",\n";
    f << "  \"seed\": " << o.seed << ",\n";
    f << "  \"reps\": " << o.reps << ", \"warmup\": " << o.warmup << ",\n";
    f << "  \"shapes\": [";
    for (size_t i = 0; i < rep.shape_objects.size(); ++i) {
        if (i) f << ",";
        f << "\n    " << rep.shape_objects[i];
    }
    f << (rep.shape_objects.empty() ? "" : "\n  ") << "],\n";
    f << "  \"guard_cases\": [";
    for (size_t i = 0; i < rep.guard_objects.size(); ++i) {
        if (i) f << ",";
        f << "\n    " << rep.guard_objects[i];
    }
    f << (rep.guard_objects.empty() ? "" : "\n  ") << "],\n";
    f << "  \"gates\": [";
    for (size_t i = 0; i < rep.gates.size(); ++i) {
        const Gate& g = rep.gates[i];
        if (i) f << ",";
        f << "\n    {\"name\": \"" << json_str(g.name) << "\", \"pass\": " << (g.pass ? "true" : "false")
          << ", \"measured\": " << (g.measured ? "true" : "false")
          << ", \"detail\": \"" << json_str(g.detail) << "\"}";
    }
    f << (rep.gates.empty() ? "" : "\n  ") << "],\n";
    f << "  \"memory\": {\"peak_vm_hwm_kib\": " << rep.mem.peak_hwm_kib
      << ", \"host_peak_vm_hwm_kib\": " << rep.host_peak_kib
      << ", \"min_available_kib\": " << rep.mem.low_avail_kib
      << ", \"max_swap_used_kib\": " << rep.mem.high_swap_kib
      << ", \"max_vram_used_kib\": " << rep.mem.high_vram_kib << "},\n";
    f << "  \"data\": [";
    for (size_t i = 0; i < rep.notes.size(); ++i) {
        if (i) f << ",";
        f << "\"" << json_str(rep.notes[i]) << "\"";
    }
    f << "],\n";
    f << "  \"timing_implausible\": " << (rep.timing_implausible ? "true" : "false") << ",\n";
    f << "  \"unverified\": \"runtime correctness, rates and chain times need the GPU window; this file records one run only\"\n";
    f << "}\n";
}
}

int main(int argc, char** argv) {
    Opts o;
    if (!parse(argc, argv, o)) {
        usage(argv[0]);
        return 2;
    }
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, o.device));
    const std::string arch(prop.gcnArchName);
    const bool is_gfx906 = arch.rfind("gfx906", 0) == 0 && (arch.size() == 6 || arch[6] == ':');
    if (!is_gfx906 && !o.allow_non_gfx906) {
        std::fprintf(stderr, "expected gfx906, got %s (pass --allow-non-gfx906 on a develop box only)\n", arch.c_str());
        return 2;
    }
    HIP(hipSetDevice(o.device));
    Runners r;
    HIP(hipStreamCreateWithFlags(&r.stream, hipStreamNonBlocking));
    RB(rocblas_create_handle(&r.handle));
    RB(rocblas_set_stream(r.handle, r.stream));
    RB(rocblas_set_atomics_mode(r.handle, rocblas_atomics_not_allowed));
    char ver[128] = {0};
    RB(rocblas_get_version_string(ver, sizeof ver));
    std::printf("device=%s arch=%s bus=%02x rocblas=%s atomics=off mode=%s\n",
                prop.name, arch.c_str(), prop.pciBusID, ver, o.mode.c_str());
    std::fflush(stdout);

    Report rep;
    bool ok = true;
    const auto started = std::chrono::steady_clock::now();
    auto expired = [&] {
        if (o.timeout_s <= 0.0) return false;
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return s > o.timeout_s;
    };

    std::vector<uint8_t> act_blob;
    if (!o.act.empty() && !read_file(o.act, act_blob, 0)) {
        std::fprintf(stderr, "cannot read --act %s\n", o.act.c_str());
        RB(rocblas_destroy_handle(r.handle));
        HIP(hipStreamDestroy(r.stream));
        return 2;
    }

    if (o.mode == "--guard") {
        ok = run_guard(o, r, rep);
    } else if (o.mode == "--chain") {
        bool real_weights = false;
        for (const Shape& s : kProduction) {
            if (expired()) { std::fprintf(stderr, "--timeout-s reached\n"); break; }
            const size_t blocks = size_t(s.n) * s.k / 32;
            std::vector<uint8_t> blob;
            if (!o.weights.empty()) {
                if (!read_file(o.weights, blob, blocks * 34)) {
                    std::fprintf(stderr, "--weights %s is too small for M=%d N=%d K=%d (%zu bytes needed)\n",
                                 o.weights.c_str(), s.m, s.n, s.k, blocks * 34);
                    RB(rocblas_destroy_handle(r.handle));
                    HIP(hipStreamDestroy(r.stream));
                    return 2;
                }
                real_weights = true;
            } else {
                blob = synthetic_blob(blocks, o.seed + unsigned(s.n + s.k));
            }
            const size_t act_need = size_t(s.m) * s.k * sizeof(uint16_t);
            ok = run_chain(s, o, r, rep, blob, real_weights,
                           act_blob.size() == act_need ? act_blob : std::vector<uint8_t>()) && ok;
            if (!ok) break;
        }
    } else {
        const bool timing = (o.mode == "--compare");
        const bool smoke_only = (o.shapes == "smoke");
        const bool wide = (o.shapes == "all");
        const bool checking = (o.mode == "--check");
        auto act_for = [&](const Shape& sh) {
            const size_t need = size_t(sh.m) * sh.k * sizeof(uint16_t);
            return act_blob.size() == need ? act_blob : std::vector<uint8_t>();
        };
        for (const Shape& sh : kSmoke) {
            if (expired() || !ok) break;
            ok = run_shape(sh, o, r, rep, timing && wide, act_for(sh));
        }
        if (!smoke_only) for (const Shape& sh : kProduction) {
            if (expired() || !ok) break;
            ok = run_shape(sh, o, r, rep, timing, act_for(sh));
        }
        if (!smoke_only && (checking || wide)) for (const Shape& sh : kCurve) {
            if (expired() || !ok) break;
            ok = run_shape(sh, o, r, rep, false, act_for(sh));
        }
        if (checking) ok = run_guard(o, r, rep) && ok;
    }

    int code = 0;
    if (rep.timing_implausible) code = 3;
    else if (!ok || !rep.ok()) code = 1;
    std::printf("gates: %zu declared, %s\n", rep.gates.size(), rep.ok() ? "all pass" : "failure");
    if (!rep.ok()) std::printf("first failure: %s\n", rep.first_failure().c_str());
    std::printf("memory: peak_hwm_kib=%ld host_peak_hwm_kib=%ld min_available_kib=%ld "
                "max_swap_used_kib=%ld max_vram_used_kib=%ld\n",
                rep.mem.peak_hwm_kib, rep.host_peak_kib, rep.mem.low_avail_kib,
                rep.mem.high_swap_kib, rep.mem.high_vram_kib);
    std::printf("%s\n", code == 0 ? "PASS" : "FAIL");
    write_json(o, rep, arch.c_str(), ver, prop.name, int(prop.pciBusID), rep.ok() && code == 0, code);
    RB(rocblas_destroy_handle(r.handle));
    HIP(hipStreamDestroy(r.stream));
    return code;
}
#endif
