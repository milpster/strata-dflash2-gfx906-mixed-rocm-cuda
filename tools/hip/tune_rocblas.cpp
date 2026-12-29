// tools/hip/tune_rocblas.cpp - a rocBLAS tuning table for the prompt path's FP16-out GEMMs (gfx103x, prompt_f16()).
//
// On RDNA2 the prompt path's dense products run as rocBLAS FP16 in -> FP16 out (docs/AMD_HIP.md, "RDNA2").  rocBLAS
// picks its kernel from a table by shape, and for some shapes that pick is far from the best kernel the library has:
// on an RX 6900 XT, N=10240 K=2560 (the GDN input projection) below T=1152 tokens runs at 5 TFLOPS where the best of
// rocBLAS's own 237 solutions for the same shape runs at 32 (E270, 2026-10-05).  This tool enumerates the library's
// solutions for each shape (rocblas_gemm_ex_get_solutions), times them, checks each against the default kernel's
// output, and writes the rows where a solution beats the default by at least --min-gain (1.05 = 5%) as a table the
// engine reads through STRATA_ROCBLAS_TUNING (src/prefill/rocblas_tuning.hpp; Gemm::f16_inplace).
//
// Solution indices are valid only for one GPU architecture and one rocBLAS build (its version string, tweak hash
// included), so a table is calibrated on the card with the ROCm the engine runs with:
//
//   cmake --build build-hip --target tune_rocblas
//   ./build-hip/tune_rocblas --tuning-out tools/hip/<arch>-rocblas-<version>.txt
//
// Defaults: the engine's 14 FP16 dense shapes at T = 256 ... 8192 (--tokens); --case T,N,K,ldy adds one shape.
#define ROCBLAS_BETA_FEATURES_API
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <system_error>
#include <tuple>
#include <vector>

namespace {
#define HIP_CHECK(call) do { const hipError_t e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "HIP %s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(e)); std::exit(2); } } while (0)
#define RB_CHECK(call) do { const rocblas_status e = (call); if (e != rocblas_status_success) { \
    std::fprintf(stderr, "rocBLAS %s:%d: %s: status=%d\n", __FILE__, __LINE__, #call, (int) e); std::exit(2); } } while (0)

struct Buffer {
    void* p = nullptr;
    explicit Buffer(size_t bytes) { if (bytes) HIP_CHECK(hipMalloc(&p, bytes)); }
    ~Buffer() { if (p) (void) hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Shape { int t, n, k, ldy; };
struct NcKey { std::string dtype; int m, n, k; };   // m,n = caller M,N (C row-major [M,N]); rocBLAS gets m=N,n=M
struct Options {
    std::vector<Shape> shapes;
    std::vector<int> tokens{256, 512, 768, 1024, 1536, 2048, 4096, 8192};
    std::string tuning_out;
    double min_gain = 1.05;
    bool explicit_shapes = false;
    std::vector<NcKey> nc_shapes;
    std::vector<int> nc_tokens{256, 1024, 4096, 8192};
    std::string nc_out;
    std::string nc_check;
    bool nc_list = false;
};
struct Err { double rel_l2 = 0, max_abs = 0; bool finite = true, ok = true; size_t padding_writes = 0; };
struct Row { Shape s; bool tuned; int solution; float default_ms, best_ms; };
struct NcRow { NcKey key; bool tuned; int solution; float default_ms, best_ms; };
struct NcTableRow { NcKey key; int lda, ldb, ldc; bool tuned; int solution; };

constexpr int WARMUPS = 2, REPS = 3, TOP = 8;
constexpr uint16_t CANARY = 0x7BFF;   // the largest finite FP16 (65504): never a product of (-1, 1) inputs

uint16_t f16_bits(float x) { const __half h = __float2half_rn(x); uint16_t b; std::memcpy(&b, &h, 2); return b; }
float f16_value(uint16_t b) { __half h; std::memcpy(&h, &b, 2); return __half2float(h); }

std::vector<std::string> csv(const std::string& s) {
    std::vector<std::string> out; size_t b = 0;
    for (;;) {
        const size_t p = s.find(',', b);
        out.push_back(s.substr(b, p == std::string::npos ? p : p - b));
        if (p == std::string::npos) return out;
        b = p + 1;
    }
}
int positive(const std::string& s, const char* label) {
    char* e = nullptr; const long v = std::strtol(s.c_str(), &e, 10);
    if (s.empty() || !e || *e || v < 1 || v > std::numeric_limits<int>::max()) {
        std::fprintf(stderr, "invalid %s: %s\n", label, s.c_str()); std::exit(2);
    }
    return (int) v;
}
bool nc_parse_dtype(const std::string& s) {
    return s == "f32" || s == "bf16" || s == "bf16_f32" || s == "f16" || s == "f16_f32";
}
rocblas_datatype nc_operand_type(const std::string& d) {
    if (d == "bf16" || d == "bf16_f32") return rocblas_datatype_bf16_r;
    if (d == "f16" || d == "f16_f32") return rocblas_datatype_f16_r;
    return rocblas_datatype_f32_r;
}
rocblas_datatype nc_output_type(const std::string& d) {
    if (d == "bf16") return rocblas_datatype_bf16_r;
    if (d == "f16") return rocblas_datatype_f16_r;
    return rocblas_datatype_f32_r;
}
size_t nc_operand_bytes(const std::string& d) { return d == "f32" ? 4 : 2; }
size_t nc_output_bytes(const std::string& d) {
    return (d == "f32" || d == "bf16_f32" || d == "f16_f32") ? 4 : 2;
}
uint16_t f32_to_bf16_bits(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u, 4);
    return f;
}
void nc_fill_operand(void* host, size_t count, const std::string& dtype, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    if (dtype == "f32") {
        float* p = (float*)host;
        for (size_t i = 0; i < count; ++i) p[i] = dist(rng);
    } else if (dtype == "bf16" || dtype == "bf16_f32") {
        uint16_t* p = (uint16_t*)host;
        for (size_t i = 0; i < count; ++i) p[i] = f32_to_bf16_bits(dist(rng));
    } else {
        uint16_t* p = (uint16_t*)host;
        for (size_t i = 0; i < count; ++i) p[i] = f16_bits(dist(rng));
    }
}
float nc_read_output(const void* host, size_t i, const std::string& dtype) {
    if (dtype == "f32" || dtype == "bf16_f32" || dtype == "f16_f32") return ((const float*)host)[i];
    if (dtype == "bf16") return bf16_to_f32(((const uint16_t*)host)[i]);
    return f16_value(((const uint16_t*)host)[i]);
}
struct NcErr { double rel_l2 = 0, max_abs = 0; bool finite = true, ok = true; };
NcErr nc_compare(const std::vector<uint8_t>& ref, const std::vector<uint8_t>& got,
                 const std::string& dtype, size_t count) {
    NcErr e;
    long double d2 = 0, r2 = 0;
    float max_ref = 0;
    for (size_t i = 0; i < count; ++i) {
        const float r = nc_read_output(ref.data(), i, dtype);
        const float g = nc_read_output(got.data(), i, dtype);
        if (!std::isfinite(r) || !std::isfinite(g)) { e.finite = false; continue; }
        const double d = (double)g - r;
        d2 += (long double)d * d;
        r2 += (long double)r * r;
        e.max_abs = std::max(e.max_abs, std::abs(d));
        max_ref = std::max(max_ref, std::abs(r));
    }
    e.rel_l2 = std::sqrt((double)(d2 / std::max(r2, 1e-300L)));
    if (dtype == "f32" || dtype == "bf16_f32" || dtype == "f16_f32") {
        e.ok = e.finite && e.rel_l2 <= 1e-4 && e.max_abs <= 1e-3 * std::max(max_ref, 1e-3f);
    } else if (dtype == "bf16") {
        const float ulp = std::ldexp(1.0f, (int)std::floor(std::log2(std::max(max_ref, 1e-30f))) - 7);
        e.ok = e.finite && e.rel_l2 <= 2e-3 && e.max_abs <= 4.0 * ulp;
    } else {
        const float ulp = std::ldexp(1.0f, (int)std::floor(std::log2(std::max(max_ref, 1e-30f))) - 10);
        e.ok = e.finite && e.rel_l2 <= 2e-3 && e.max_abs <= 4.0 * ulp;
    }
    return e;
}
std::string nc_trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}
std::string nc_canonical_path(const std::string& path) {
    std::error_code ec;
    const auto canonical = std::filesystem::weakly_canonical(std::filesystem::path(path), ec);
    return ec ? std::filesystem::path(path).lexically_normal().string() : canonical.string();
}
std::string nc_loaded_library_path() {
#if defined(__linux__)
    std::ifstream maps("/proc/self/maps");
    if (!maps) return {};
    std::string line;
    while (std::getline(maps, line)) {
        const auto slash = line.find('/');
        if (slash == std::string::npos) continue;
        const std::string path = line.substr(slash);
        const auto name_at = path.find_last_of('/');
        const std::string name = name_at == std::string::npos ? path : path.substr(name_at + 1);
        if (name.rfind("librocblas.so", 0) != 0) continue;
        return nc_canonical_path(path);
    }
    return {};
#else
    return {};
#endif
}
bool nc_load_table(const std::string& path, const std::string& arch, const std::string& ver,
                   const std::string& lib, std::vector<NcTableRow>& rows, std::string& err) {
    std::ifstream input(path);
    if (!input) { err = "cannot open NemoChonk tuning file"; return false; }
    bool saw_header = false;
    std::string line;
    size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (const auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
        if (nc_trim(line).empty()) continue;
        std::istringstream row(line);
        if (!saw_header) {
            std::string magic, a, v, l;
            if (!(row >> magic >> a >> v) || magic != "STRATA_NC_ROCBLAS_TUNING_V1") {
                err = "invalid NemoChonk rocBLAS tuning header at line " + std::to_string(line_number);
                return false;
            }
            std::getline(row, l);
            l = nc_trim(l);
            if (l.empty()) { err = "NemoChonk rocBLAS tuning header names no rocBLAS library"; return false; }
            if (a != arch) { err = "NemoChonk rocBLAS tuning architecture mismatch: file=" + a + " runtime=" + arch; return false; }
            if (v != ver) { err = "NemoChonk rocBLAS version mismatch: file=" + v + " runtime=" + ver; return false; }
            if (lib.empty()) { err = "this process cannot name the rocBLAS library it loaded"; return false; }
            if (nc_canonical_path(l) != lib) { err = "NemoChonk rocBLAS library mismatch: file=" + l + " runtime=" + lib; return false; }
            saw_header = true;
            continue;
        }
        std::string dtype, solution, extra;
        NcTableRow parsed;
        if (!(row >> dtype >> parsed.key.m >> parsed.key.n >> parsed.key.k >> parsed.lda >> parsed.ldb >> parsed.ldc >> solution) ||
            (row >> extra) || !nc_parse_dtype(dtype) || parsed.key.m <= 0 || parsed.key.n <= 0 || parsed.key.k <= 0 ||
            parsed.lda <= 0 || parsed.ldb <= 0 || parsed.ldc <= 0) {
            err = "invalid NemoChonk rocBLAS tuning row at line " + std::to_string(line_number);
            return false;
        }
        parsed.key.dtype = dtype;
        if (solution != "default") {
            char* end = nullptr;
            const long value = std::strtol(solution.c_str(), &end, 10);
            if (!end || *end || value < INT_MIN || value > INT_MAX) {
                err = "invalid rocBLAS solution index at line " + std::to_string(line_number);
                return false;
            }
            parsed.tuned = true;
            parsed.solution = (int)value;
        }
        for (const NcTableRow& existing : rows) {
            if (existing.key.dtype == parsed.key.dtype && existing.key.m == parsed.key.m &&
                existing.key.n == parsed.key.n && existing.key.k == parsed.key.k &&
                existing.lda == parsed.lda && existing.ldb == parsed.ldb && existing.ldc == parsed.ldc) {
                err = "duplicate NemoChonk rocBLAS tuning key at line " + std::to_string(line_number);
                return false;
            }
        }
        rows.push_back(parsed);
    }
    if (!saw_header) { err = "NemoChonk rocBLAS tuning file has no header"; return false; }
    return true;
}
struct NcShape { int n, k; };
// NemoChonk linear (N, K) shapes, from nc_config.hpp defaults plus the GGUF tensor shapes of
// NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL (blk.0/blk.3 dumps, shape [K, N]):
//   H = dim = 3072, hidden_dim = 12288, vocab_size = 262144, num_experts = 512,
//   q_dim = n_heads*head_dim = 4096, kv_dim = n_kv_heads*head_dim = 256,
//   idx_q_dim = dsa_n_heads*dsa_head_dim = 512, idx_k_dim = 128, idx_w_dim = dsa_n_heads = 4,
//   GDP: dq = 24*128 = 3072, dk = 24*3*128 = 9216, dv = 24*3*64 = 4608, dg = 24*64 = 1536, dd = 24, db = 72
//        (nc_config.hpp:111-114 with ssm.group_count 24, state_size 128, time_step_rank 24,
//         inner_size 1536 -> v_head_dim 64; blk.0.attn_gate.weight is [3072, 1536] and
//         blk.0.ssm_conv1d.weight is [4, 16896] = dq+dk+dv, which confirm dg = 1536 and dv = 4608),
//   MoE: expert_hidden_dim = 4096, expert_latent_dim = 768.
std::vector<NcKey> nc_builtin_keys(const std::vector<int>& tokens) {
    const NcShape shapes[] = {
        {4740, 3072},   // DSA fused_in mode 5: q 4096 + k 256 + v 256 + idx_k 128 + idx_w 4
        {4484, 3072},   // DSA fused_in mode 4: q 4096 + k 256 + idx_k 128 + idx_w 4
        {4096, 3072},   // DSA attn_q (mode 0) / MoE shared_w1 (I x H)
        {256, 3072},    // DSA attn_k, attn_v (mode 0 and mode 4 wv)
        {128, 3072},    // DSA indexer.attn_k
        {4, 3072},      // DSA indexer.proj
        {512, 3072},    // DSA indexer.attn_q_b / MoE ffn_gate_inp (E x H)
        {3072, 4096},   // DSA attn_output / MoE shared_w2 (H x I)
        {18528, 3072},  // GDP fused_in mode 6: dq 3072 + dk 9216 + dv 4608 + dg 1536 + dd 24 + db 72
        {13920, 3072},  // GDP fused_in mode 5: dq + dk + dg + dd + db (attn_v uploaded on its own)
        {3072, 3072},   // GDP attn_q (mode 0); needs tuning only in mode 0
        {9216, 3072},   // GDP attn_k (mode 0)
        {4608, 3072},   // GDP attn_v (mode 0 and mode 5 wv)
        {1536, 3072},   // GDP attn_gate (mode 0)
        {24, 3072},     // GDP ssm_alpha (mode 0)
        {72, 3072},     // GDP ssm_beta (mode 0)
        {3072, 1536},   // GDP attn_output: H x dg
        {768, 3072},    // MoE routed_expert_down_proj: L x H
        {3072, 768},    // MoE routed_expert_up_proj: H x L
        {12288, 3072},  // Dense ffn_up: hidden_dim x H
        {3072, 12288},  // Dense ffn_down: H x hidden_dim
        {262144, 3072}, // Output output_w: vocab_size x H
        {3072, 6144},   // MTP linear: H x 2H (only when MTP is loaded)
    };
    // The 6 dtype sites in nc_kernels.cu: nc_bf16_linear (bf16_tc -> bf16, fp32_prefill -> f32,
    // sm75 -> f16) and nc_bf16_linear_f32 (bf16_tc -> bf16_f32, fp32_prefill -> f32, sm75 -> f16_f32).
    const char* dtypes[] = {"bf16", "f32", "f16", "bf16_f32", "f16_f32"};
    std::vector<NcKey> keys;
    for (const char* dt : dtypes) {
        for (const NcShape& s : shapes) {
            for (int t : tokens) {
                NcKey k{dt, t, s.n, s.k};
                bool dup = false;
                for (const NcKey& e : keys) {
                    if (e.dtype == k.dtype && e.m == k.m && e.n == k.n && e.k == k.k) { dup = true; break; }
                }
                if (!dup) keys.push_back(k);
            }
        }
    }
    return keys;
}
// The hook this table feeds exists only in nc_bf16_linear / nc_bf16_linear_f32 (nc_kernels.cu), which are reached
// only with BF16/FP8 weights or a cached W.bf16. On a device without a BF16 matrix unit (gfx906: bf16_tc = false,
// fp32_prefill = true, nc_arch_policy.cuh) the BF16 dense cache is skipped (nc_engine.cu:6008) and quantized dense
// weights take nc_kquant_linear / nc_kquant_linear_f32 (nc_kquant_kernels.cu), which call cublasGemmEx directly and
// never call nc_tuning::launch. So this table covers BF16/FP8 configs only until those sites are hooked.
void nc_scope_note(const char* lead) {
    std::printf("%s scope: rows reach only nc_bf16_linear/nc_bf16_linear_f32 (BF16 or FP8 dense weights, or a cached\n",
                lead);
    std::printf("%s        W.bf16). A device without a BF16 matrix unit (gfx906) runs quantized dense weights through\n", lead);
    std::printf("%s        nc_kquant_linear/_f32 (cublasGemmEx, no nc_tuning::launch), so those rows are inert there.\n", lead);
    std::printf("%s        KQ sites in nc_kquant_kernels.cu (line numbers at HEAD 7c720a12aa): 1473 f32, 1482 f16,\n", lead);
    std::printf("%s        1503 f32, 1549 bf16, 1558 f32, 1568 f16, 1603 f32, 1610 f16_f32, 1629 f32, 1674 bf16_f32,\n", lead);
    std::printf("%s        1682 f32, 1690 f16_f32; same N, M, K, lda=K, ldb=K, ldc=N geometry as these rows.\n", lead);
    std::printf("%s        Keys match exactly: only the measured M is covered, a partial tail (e.g. 120005 - 14*8192 =\n", lead);
    std::printf("%s        5317) gets no row and runs the default kernel.\n", lead);
}
void usage(const char* p) {
    std::printf("Usage: %s [--case T,N,K,ldy]... [--tokens T1,T2,...] [--min-gain 1.05] [--tuning-out PATH]\n", p);
    std::printf("Defaults: the engine's 14 FP16 dense shapes (ldy = N) at T = 256,512,768,1024,1536,2048,4096,8192.\n");
    std::printf("NemoChonk mode:\n");
    std::printf("  --nemochonk-out PATH   write STRATA_NC_ROCBLAS_TUNING_V1 table\n");
    std::printf("  --nc-shape DTYPE,M,N,K add one key (M=tokens, N=out features, K=reduction); repeatable\n");
    std::printf("  --nc-tokens T1,T2,...  token buckets for the built-in shapes (default 256,1024,4096,8192;\n");
    std::printf("                         8192 is the measured forward chunk, a partial tail is not covered)\n");
    std::printf("  --nc-check PATH        replay a table and compare tuned vs default output max abs diff\n");
    std::printf("  --nc-list              print the keys that would be tuned and exit\n");
    std::printf("  dtypes: f32, bf16, bf16_f32, f16, f16_f32 (compute FP32)\n");
    std::printf("  Note: rows reach only the BF16/FP8 dense path; see the scope note below.\n");
    nc_scope_note("  ");
}
Options options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing option value\n"); std::exit(2); }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(argv[0]); std::exit(0); }
        else if (a == "--case") {
            const auto f = csv(next());
            if (f.size() != 4) { std::fprintf(stderr, "--case expects T,N,K,ldy\n"); std::exit(2); }
            const Shape s{positive(f[0], "T"), positive(f[1], "N"), positive(f[2], "K"), positive(f[3], "ldy")};
            if (s.ldy < s.n) { std::fprintf(stderr, "ldy must be >= N\n"); std::exit(2); }
            o.shapes.push_back(s); o.explicit_shapes = true;
        } else if (a == "--tokens") {
            o.tokens.clear();
            for (const auto& x : csv(next())) o.tokens.push_back(positive(x, "token bucket"));
        } else if (a == "--min-gain") { o.min_gain = std::atof(next().c_str()); if (o.min_gain < 1.0) o.min_gain = 1.0; }
        else if (a == "--tuning-out") o.tuning_out = next();
        else if (a == "--nemochonk-out" || a == "--nemochonk") o.nc_out = next();
        else if (a == "--nc-shape") {
            const auto f = csv(next());
            if (f.size() != 4) { std::fprintf(stderr, "--nc-shape expects DTYPE,M,N,K\n"); std::exit(2); }
            if (!nc_parse_dtype(f[0])) { std::fprintf(stderr, "invalid NemoChonk dtype: %s\n", f[0].c_str()); std::exit(2); }
            o.nc_shapes.push_back({f[0], positive(f[1], "M"), positive(f[2], "N"), positive(f[3], "K")});
        } else if (a == "--nc-tokens") {
            o.nc_tokens.clear();
            for (const auto& x : csv(next())) o.nc_tokens.push_back(positive(x, "token bucket"));
        } else if (a == "--nc-check" || a == "--nc-replay") o.nc_check = next();
        else if (a == "--nc-list") o.nc_list = true;
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); usage(argv[0]); std::exit(2); }
    }
    if (!o.explicit_shapes) {
        // Qwen3.8-Flash-Next's dense FP16 products, prompt_f16() on (the hc read, GDN and QSA projections, the router
        // and the shared expert), ldy = N for every one of them.  N K as the engine calls Gemm (ROCBLAS_LAYER=2).
        const int nk[][2] = {{10240, 2560}, {12288, 2560}, {6144, 2560}, {2560, 6144}, {2560, 640}, {2560, 2560},
                             {640, 2560}, {512, 2560}, {128, 2560}, {48, 2560}, {320, 10240}, {10240, 320},
                             {4, 10240}, {1, 2560}};
        for (const auto& p : nk) for (int t : o.tokens) o.shapes.push_back({t, p[0], p[1], p[0]});
    }
    return o;
}

float time_ms(hipStream_t stream, hipEvent_t a, hipEvent_t b, const std::function<rocblas_status()>& f, int reps,
              bool& ok) {
    HIP_CHECK(hipEventRecord(a, stream));
    for (int i = 0; i < reps; ++i) if (f() != rocblas_status_success) { ok = false; return 0; }
    HIP_CHECK(hipEventRecord(b, stream));
    HIP_CHECK(hipEventSynchronize(b));
    float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    ok = true;
    return ms / reps;
}

// The candidate's FP16 output against the default kernel's, over the N x T results; the rest of each 2*ldy-half column
// (what the engine's widen_rows_f16 does not cover) must still hold the canary.
Err compare(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, const Shape& s) {
    Err e; long double d2 = 0, r2 = 0; float max_ref = 0;
    const size_t ldc = (size_t) s.ldy * 2;
    for (int col = 0; col < s.t; ++col) {
        for (int row = 0; row < s.n; ++row) {
            const float r = f16_value(ref[col * ldc + row]), g = f16_value(got[col * ldc + row]);
            if (!std::isfinite(r) || !std::isfinite(g)) { e.finite = false; continue; }
            const double d = (double) g - r;
            d2 += (long double) d * d; r2 += (long double) r * r;
            e.max_abs = std::max(e.max_abs, std::abs(d)); max_ref = std::max(max_ref, std::abs(r));
        }
        for (size_t row = s.n; row < ldc; ++row) if (got[col * ldc + row] != CANARY) ++e.padding_writes;
    }
    e.rel_l2 = std::sqrt((double) (d2 / std::max(r2, 1e-300L)));
    // the two kernels sum K products in different orders, then both round to FP16: a few last-bit differences
    const float ulp = std::ldexp(1.0f, (int) std::floor(std::log2(std::max(max_ref, 1e-30f))) - 10);
    e.ok = e.finite && e.padding_writes == 0 && e.rel_l2 <= 2e-3 && e.max_abs <= 4.0 * ulp;
    return e;
}
NcRow nc_tune_key(rocblas_handle h, hipStream_t stream, hipEvent_t ea, hipEvent_t eb,
                  const NcKey& key, double min_gain, size_t seed) {
    const int M = key.m, N = key.n, K = key.k;
    const int lda = K, ldb = K, ldc = N;
    const rocblas_datatype ab_type = nc_operand_type(key.dtype);
    const rocblas_datatype c_type = nc_output_type(key.dtype);
    const size_t ab_bytes = nc_operand_bytes(key.dtype);
    const size_t c_bytes = nc_output_bytes(key.dtype);
    const size_t nw = (size_t)lda * N, na = (size_t)ldb * M, nc = (size_t)ldc * M;
    std::vector<uint8_t> hw(nw * ab_bytes), ha(na * ab_bytes);
    std::mt19937 rng(0x5A17C3u + (uint32_t)seed * 0x10001u);
    nc_fill_operand(hw.data(), nw, key.dtype, rng);
    nc_fill_operand(ha.data(), na, key.dtype, rng);
    Buffer dw(nw * ab_bytes), da(na * ab_bytes), dc(nc * c_bytes);
    HIP_CHECK(hipMemcpy(dw.p, hw.data(), nw * ab_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(da.p, ha.data(), na * ab_bytes, hipMemcpyHostToDevice));
    const float alpha = 1.0f, beta = 0.0f;
    auto gemm = [&](rocblas_gemm_algo algo, int32_t sol) {
        return rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &alpha,
                               dw.p, ab_type, lda, da.p, ab_type, ldb, &beta, dc.p, c_type, ldc,
                               dc.p, c_type, ldc, rocblas_datatype_f32_r, algo, sol, 0);
    };
    bool ok = true;
    for (int i = 0; i < WARMUPS; ++i) RB_CHECK(gemm(rocblas_gemm_algo_standard, 0));
    const float default_ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_standard, 0); }, REPS, ok);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint8_t> ref(nc * c_bytes);
    HIP_CHECK(hipMemcpy(ref.data(), dc.p, nc * c_bytes, hipMemcpyDeviceToHost));
    std::printf("nc key dtype=%s M=%d N=%d K=%d lda=%d ldb=%d ldc=%d default_ms=%.4f\n",
                key.dtype.c_str(), M, N, K, lda, ldb, ldc, default_ms);

    rocblas_int count = 0;
    auto solutions = [&](rocblas_int* list, rocblas_int* n) {
        return rocblas_gemm_ex_get_solutions(h, rocblas_operation_transpose, rocblas_operation_none, N, M, K,
                                             &alpha, dw.p, ab_type, lda, da.p, ab_type, ldb, &beta,
                                             dc.p, c_type, ldc, dc.p, c_type, ldc, rocblas_datatype_f32_r,
                                             rocblas_gemm_algo_solution_index, 0, list, n);
    };
    NcRow row{key, false, 0, default_ms, std::numeric_limits<float>::infinity()};
    if (solutions(nullptr, &count) != rocblas_status_success || count <= 0) {
        std::printf("nc no_solutions dtype=%s M=%d N=%d K=%d\n", key.dtype.c_str(), M, N, K);
        return row;
    }
    std::vector<rocblas_int> ids(count);
    RB_CHECK(solutions(ids.data(), &count));
    std::vector<std::pair<float, rocblas_int>> quick;
    for (rocblas_int id : ids) {
        if (gemm(rocblas_gemm_algo_solution_index, id) != rocblas_status_success) continue;
        const float ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, id); }, 1, ok);
        if (ok) quick.push_back({ms, id});
    }
    std::sort(quick.begin(), quick.end());
    rocblas_int best = 0;
    float best_ms = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < quick.size() && i < (size_t)TOP; ++i) {
        const rocblas_int id = quick[i].second;
        for (int w = 0; w < WARMUPS; ++w) if (gemm(rocblas_gemm_algo_solution_index, id) != rocblas_status_success) { ok = false; break; }
        if (!ok) continue;
        const float ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, id); }, REPS, ok);
        if (!ok) continue;
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint8_t> got(nc * c_bytes);
        HIP_CHECK(hipMemcpy(got.data(), dc.p, nc * c_bytes, hipMemcpyDeviceToHost));
        const NcErr e = nc_compare(ref, got, key.dtype, nc);
        std::printf("  nc solution=%d ms=%.4f gain=%.2f rel_l2=%.3g max_abs=%.3g %s\n", (int)id, ms,
                    default_ms / ms, e.rel_l2, e.max_abs, e.ok ? "ok" : "REJECT");
        if (e.ok && ms < best_ms) { best = id; best_ms = ms; }
    }
    if (std::isfinite(best_ms) && default_ms / best_ms >= min_gain) {
        row.tuned = true;
        row.solution = (int)best;
        row.best_ms = best_ms;
        std::printf("nc best dtype=%s M=%d N=%d K=%d solution=%d ms=%.4f default_ms=%.4f gain=%.2f\n",
                    key.dtype.c_str(), M, N, K, (int)best, best_ms, default_ms, default_ms / best_ms);
    } else {
        std::printf("nc keep_default dtype=%s M=%d N=%d K=%d (%zu solutions; best %.4f ms vs default %.4f)\n",
                    key.dtype.c_str(), M, N, K, quick.size(), best_ms, default_ms);
    }
    return row;
}

int nc_check_table(rocblas_handle h, const std::string& path,
                   const std::string& arch, const std::string& ver, const std::string& lib) {
    std::vector<NcTableRow> rows;
    std::string err;
    if (!nc_load_table(path, arch, ver, lib, rows, err)) {
        std::fprintf(stderr, "nc check: %s (%s)\n", err.c_str(), path.c_str());
        return 2;
    }
    std::printf("nc check: %zu rows from %s\n", rows.size(), path.c_str());
    nc_scope_note("nc check");
    size_t failures = 0;
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        const NcTableRow& r = rows[ri];
        const int M = r.key.m, N = r.key.n, K = r.key.k;
        const int lda = r.lda, ldb = r.ldb, ldc = r.ldc;
        const rocblas_datatype ab_type = nc_operand_type(r.key.dtype);
        const rocblas_datatype c_type = nc_output_type(r.key.dtype);
        const size_t ab_bytes = nc_operand_bytes(r.key.dtype);
        const size_t c_bytes = nc_output_bytes(r.key.dtype);
        const size_t nw = (size_t)lda * N, na = (size_t)ldb * M, nc = (size_t)ldc * M;
        std::vector<uint8_t> hw(nw * ab_bytes), ha(na * ab_bytes);
        std::mt19937 rng(0x5A17C3u + (uint32_t)ri * 0x10001u);
        nc_fill_operand(hw.data(), nw, r.key.dtype, rng);
        nc_fill_operand(ha.data(), na, r.key.dtype, rng);
        Buffer dw(nw * ab_bytes), da(na * ab_bytes), dc(nc * c_bytes);
        HIP_CHECK(hipMemcpy(dw.p, hw.data(), nw * ab_bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(da.p, ha.data(), na * ab_bytes, hipMemcpyHostToDevice));
        const float alpha = 1.0f, beta = 0.0f;
        auto gemm = [&](rocblas_gemm_algo algo, int32_t sol) {
            return rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &alpha,
                                   dw.p, ab_type, lda, da.p, ab_type, ldb, &beta, dc.p, c_type, ldc,
                                   dc.p, c_type, ldc, rocblas_datatype_f32_r, algo, sol, 0);
        };
        RB_CHECK(gemm(rocblas_gemm_algo_standard, 0));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint8_t> ref(nc * c_bytes);
        HIP_CHECK(hipMemcpy(ref.data(), dc.p, nc * c_bytes, hipMemcpyDeviceToHost));
        if (!r.tuned) {
            std::printf("nc check dtype=%s M=%d N=%d K=%d lda=%d ldb=%d ldc=%d default (no tuned solution)\n",
                        r.key.dtype.c_str(), M, N, K, lda, ldb, ldc);
            continue;
        }
        RB_CHECK(gemm(rocblas_gemm_algo_solution_index, r.solution));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint8_t> got(nc * c_bytes);
        HIP_CHECK(hipMemcpy(got.data(), dc.p, nc * c_bytes, hipMemcpyDeviceToHost));
        const NcErr e = nc_compare(ref, got, r.key.dtype, nc);
        std::printf("nc check dtype=%s M=%d N=%d K=%d lda=%d ldb=%d ldc=%d solution=%d max_abs=%.6g rel_l2=%.6g %s\n",
                    r.key.dtype.c_str(), M, N, K, lda, ldb, ldc, r.solution, e.max_abs, e.rel_l2,
                    e.ok ? "ok" : "FAIL");
        if (!e.ok) ++failures;
    }
    std::printf("nc check: %zu rows, %zu failures\n", rows.size(), failures);
    return failures == 0 ? 0 : 1;
}

int nc_run_tuning(const Options& o, rocblas_handle h, hipStream_t stream, hipEvent_t ea, hipEvent_t eb,
                  const std::string& arch, const std::string& ver, const std::string& lib) {
    std::vector<NcKey> keys = o.nc_shapes;
    if (keys.empty()) keys = nc_builtin_keys(o.nc_tokens);
    std::printf("nc meta device_arch=%s rocblas_version=%s library=%s keys=%zu min_gain=%.3f\n",
                arch.c_str(), ver.c_str(), lib.c_str(), keys.size(), o.min_gain);
    nc_scope_note("nc");
    std::vector<NcRow> rows;
    rows.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        rows.push_back(nc_tune_key(h, stream, ea, eb, keys[i], o.min_gain, i));
    }
    if (!o.nc_out.empty()) {
        std::ofstream f(o.nc_out);
        if (!f) { std::fprintf(stderr, "cannot write NemoChonk tuning output: %s\n", o.nc_out.c_str()); return 2; }
        f << "# NemoChonk rocBLAS solution table; valid for this architecture, rocBLAS version and library only\n";
        f << "# rows: <dtype> <m> <n> <k> <lda> <ldb> <ldc> <solution|default>\n";
        f << "# dtype: f32, bf16, bf16_f32, f16, f16_f32 (compute FP32); m,n are the caller's M,N (C row-major [M,N]);\n";
        f << "# rocBLAS receives m=N, n=M, k=K; lda=ldb=K, ldc=N\n";
        f << "# scope: reached only from nc_bf16_linear / nc_bf16_linear_f32 (BF16 or FP8 dense weights, or a cached\n";
        f << "# W.bf16). Quantized dense weights on a device without a BF16 matrix unit (gfx906) run\n";
        f << "# nc_kquant_linear / nc_kquant_linear_f32, which do not call nc_tuning::launch: these rows are inert there.\n";
        f << "# keys match exactly; a token count that was not measured (a partial chunk tail) runs the default kernel.\n";
        f << "STRATA_NC_ROCBLAS_TUNING_V1 " << arch << " " << ver << " " << lib << "\n";
        size_t tuned = 0;
        for (const NcRow& r : rows) {
            f << r.key.dtype << " " << r.key.m << " " << r.key.n << " " << r.key.k << " "
              << r.key.k << " " << r.key.k << " " << r.key.n << " ";
            if (r.tuned) { f << r.solution << "   # " << r.default_ms << " ms -> " << r.best_ms << " ms\n"; ++tuned; }
            else f << "default   # " << r.default_ms << " ms\n";
        }
        std::printf("nc wrote %zu rows (%zu with a solution) to %s\n", rows.size(), tuned, o.nc_out.c_str());
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    const Options o = options(argc, argv);
    if (o.nc_list) {
        const auto keys = o.nc_shapes.empty() ? nc_builtin_keys(o.nc_tokens) : o.nc_shapes;
        for (const auto& k : keys) {
            std::printf("%s %d %d %d %d %d %d\n", k.dtype.c_str(), k.m, k.n, k.k, k.k, k.k, k.n);
        }
        std::printf("nc list: %zu keys\n", keys.size());
        return 0;
    }
    rocblas_handle h; RB_CHECK(rocblas_create_handle(&h));
    hipStream_t stream; HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    RB_CHECK(rocblas_set_stream(h, stream));
    char ver[128] = {0}; RB_CHECK(rocblas_get_version_string(ver, sizeof ver));
    int device = 0; hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDevice(&device)); HIP_CHECK(hipGetDeviceProperties(&prop, device));
    std::string arch(prop.gcnArchName); if (const auto c = arch.find(':'); c != std::string::npos) arch.resize(c);
    hipEvent_t ea, eb; HIP_CHECK(hipEventCreate(&ea)); HIP_CHECK(hipEventCreate(&eb));
    if (!o.nc_check.empty()) {
        const int rc = nc_check_table(h, o.nc_check, arch, ver, nc_loaded_library_path());
        HIP_CHECK(hipEventDestroy(ea)); HIP_CHECK(hipEventDestroy(eb));
        HIP_CHECK(hipStreamDestroy(stream)); RB_CHECK(rocblas_destroy_handle(h));
        return rc;
    }
    if (!o.nc_out.empty() || !o.nc_shapes.empty()) {
        const int rc = nc_run_tuning(o, h, stream, ea, eb, arch, ver, nc_loaded_library_path());
        HIP_CHECK(hipEventDestroy(ea)); HIP_CHECK(hipEventDestroy(eb));
        HIP_CHECK(hipStreamDestroy(stream)); RB_CHECK(rocblas_destroy_handle(h));
        return rc;
    }
    std::printf("meta device_arch=%s rocblas_version=%s shapes=%zu min_gain=%.3f\n", arch.c_str(), ver, o.shapes.size(), o.min_gain);

    std::vector<Row> rows;
    for (size_t ci = 0; ci < o.shapes.size(); ++ci) {
        const Shape& s = o.shapes[ci];
        const size_t na = (size_t) s.n * s.k, nb = (size_t) s.t * s.k, ldc = (size_t) s.ldy * 2, nc = ldc * s.t;
        std::vector<uint16_t> ha(na), hb(nb), canary(nc, CANARY);
        std::mt19937 rng(0x5A17C3u + (uint32_t) ci * 0x10001u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& x : ha) x = f16_bits(dist(rng));
        for (auto& x : hb) x = f16_bits(dist(rng));
        Buffer da(na * 2), db(nb * 2), dc(nc * 2);
        HIP_CHECK(hipMemcpy(da.p, ha.data(), na * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db.p, hb.data(), nb * 2, hipMemcpyHostToDevice));
        const float alpha = 1.0f, beta = 0.0f;
        // the engine's call (Gemm::f16_inplace): C[N x T] = W^T . X, FP16 out, ldc = 2 * ldy halves
        auto gemm = [&](rocblas_gemm_algo algo, int32_t sol) {
            return rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, s.n, s.t, s.k, &alpha,
                                   da.p, rocblas_datatype_f16_r, s.k, db.p, rocblas_datatype_f16_r, s.k, &beta, dc.p,
                                   rocblas_datatype_f16_r, (int) ldc, dc.p, rocblas_datatype_f16_r, (int) ldc,
                                   rocblas_datatype_f32_r, algo, sol, 0);
        };
        bool ok = true;
        HIP_CHECK(hipMemcpy(dc.p, canary.data(), nc * 2, hipMemcpyHostToDevice));
        for (int i = 0; i < WARMUPS; ++i) RB_CHECK(gemm(rocblas_gemm_algo_standard, 0));
        const float default_ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_standard, 0); }, REPS, ok);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint16_t> ref(nc);
        HIP_CHECK(hipMemcpy(ref.data(), dc.p, nc * 2, hipMemcpyDeviceToHost));
        const Err self = compare(ref, ref, s);
        std::printf("case T=%d N=%d K=%d ldy=%d default_ms=%.4f default_padding_writes=%zu\n", s.t, s.n, s.k, s.ldy,
                    default_ms, self.padding_writes);

        rocblas_int count = 0;
        auto solutions = [&](rocblas_int* list, rocblas_int* n) {
            return rocblas_gemm_ex_get_solutions(h, rocblas_operation_transpose, rocblas_operation_none, s.n, s.t, s.k,
                                                 &alpha, da.p, rocblas_datatype_f16_r, s.k, db.p, rocblas_datatype_f16_r,
                                                 s.k, &beta, dc.p, rocblas_datatype_f16_r, (int) ldc, dc.p,
                                                 rocblas_datatype_f16_r, (int) ldc, rocblas_datatype_f32_r,
                                                 rocblas_gemm_algo_solution_index, 0, list, n);
        };
        if (solutions(nullptr, &count) != rocblas_status_success || count <= 0) {
            std::printf("no_solutions T=%d N=%d K=%d ldy=%d\n", s.t, s.n, s.k, s.ldy);
            continue;
        }
        std::vector<rocblas_int> ids(count);
        RB_CHECK(solutions(ids.data(), &count));
        // pass 1: one timed call each; pass 2: the TOP fastest get the full measurement and the output check
        std::vector<std::pair<float, rocblas_int>> quick;
        for (rocblas_int id : ids) {
            if (gemm(rocblas_gemm_algo_solution_index, id) != rocblas_status_success) continue;
            const float ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, id); }, 1, ok);
            if (ok) quick.push_back({ms, id});
        }
        std::sort(quick.begin(), quick.end());
        rocblas_int best = 0; float best_ms = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < quick.size() && i < (size_t) TOP; ++i) {
            const rocblas_int id = quick[i].second;
            HIP_CHECK(hipMemcpy(dc.p, canary.data(), nc * 2, hipMemcpyHostToDevice));
            for (int w = 0; w < WARMUPS; ++w) if (gemm(rocblas_gemm_algo_solution_index, id) != rocblas_status_success) { ok = false; break; }
            if (!ok) continue;
            const float ms = time_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, id); }, REPS, ok);
            if (!ok) continue;
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<uint16_t> got(nc);
            HIP_CHECK(hipMemcpy(got.data(), dc.p, nc * 2, hipMemcpyDeviceToHost));
            Err e = compare(ref, got, s);
            // the engine applies a row to every T nearest its bucket, and a kernel can refuse a T it was not
            // measured at (a tile or grid predicate): the solution must also run at odd, smaller token counts
            bool accepts_neighbors = true;
            for (int tn : {s.t - 1, s.t - 37, s.t - 63, s.t / 2 + 1}) {
                if (tn < 1) continue;
                const rocblas_status st = rocblas_gemm_ex(
                    h, rocblas_operation_transpose, rocblas_operation_none, s.n, tn, s.k, &alpha, da.p,
                    rocblas_datatype_f16_r, s.k, db.p, rocblas_datatype_f16_r, s.k, &beta, dc.p, rocblas_datatype_f16_r,
                    (int) ldc, dc.p, rocblas_datatype_f16_r, (int) ldc, rocblas_datatype_f32_r,
                    rocblas_gemm_algo_solution_index, id, 0);
                if (st != rocblas_status_success) { accepts_neighbors = false; break; }
            }
            HIP_CHECK(hipDeviceSynchronize());
            e.ok = e.ok && accepts_neighbors;
            std::printf("  solution=%d ms=%.4f gain=%.2f relative_l2=%.3g max_abs=%.3g padding_writes=%zu %s%s\n", (int) id,
                        ms, default_ms / ms, e.rel_l2, e.max_abs, e.padding_writes, e.ok ? "ok" : "REJECT",
                        accepts_neighbors ? "" : " (refuses a smaller T)");
            if (e.ok && ms < best_ms) { best = id; best_ms = ms; }
        }
        if (std::isfinite(best_ms) && default_ms / best_ms >= o.min_gain) {
            std::printf("best T=%d N=%d K=%d ldy=%d solution=%d ms=%.4f default_ms=%.4f gain=%.2f\n", s.t, s.n, s.k, s.ldy,
                        (int) best, best_ms, default_ms, default_ms / best_ms);
            rows.push_back({s, true, (int) best, default_ms, best_ms});
        } else {
            // written too: the engine applies a row to the token counts nearest its bucket, and a `default` row keeps
            // a neighbouring bucket's solution from reaching token counts where the default kernel measured best
            std::printf("keep_default T=%d N=%d K=%d ldy=%d (%zu solutions; best %.4f ms vs default %.4f)\n", s.t, s.n, s.k,
                        s.ldy, quick.size(), best_ms, default_ms);
            rows.push_back({s, false, 0, default_ms, best_ms});
        }
    }

    if (!o.tuning_out.empty()) {
        std::ofstream f(o.tuning_out);
        if (!f) { std::fprintf(stderr, "cannot write tuning output: %s\n", o.tuning_out.c_str()); return 2; }
        f << "# rocBLAS solution indices for the prompt path's FP16-out GEMMs; valid for this architecture and rocBLAS build only\n";
        f << "# rows: type N K ldy T solution   (type f16o: FP16 in, FP16 out, FP32 compute; Gemm::f16_inplace)\n";
        f << "# solution: rocBLAS's solution index, or `default` where its own choice measured best at that bucket\n";
        f << "STRATA_ROCBLAS_TUNING_V1 " << arch << " " << ver << "\n";
        size_t tuned = 0;
        for (const auto& r : rows) {
            f << "f16o " << r.s.n << " " << r.s.k << " " << r.s.ldy << " " << r.s.t << " ";
            if (r.tuned) { f << r.solution << "   # " << r.default_ms << " ms -> " << r.best_ms << " ms\n"; ++tuned; }
            else f << "default   # " << r.default_ms << " ms\n";
        }
        std::printf("wrote %zu rows (%zu with a solution) to %s\n", rows.size(), tuned, o.tuning_out.c_str());
    }
    HIP_CHECK(hipEventDestroy(ea)); HIP_CHECK(hipEventDestroy(eb));
    HIP_CHECK(hipStreamDestroy(stream)); RB_CHECK(rocblas_destroy_handle(h));
    return 0;
}
