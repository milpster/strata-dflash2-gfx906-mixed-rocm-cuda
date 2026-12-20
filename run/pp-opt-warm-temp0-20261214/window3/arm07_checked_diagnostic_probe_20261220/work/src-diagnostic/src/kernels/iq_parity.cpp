// src/kernels/iq_parity.cpp - plan v0.3 P6: the i-quant kernels against gguf-py on generated rows.
//
//     python tools/iq_fixture.py --out <dir> && build/iq_parity <dir>
//
// The fixtures are GENERATED (deterministic; TODO 24) - tools/iq_fixture.py writes each type's raw block
// bytes and the gguf-py dequantized reference (Q2_0, this repository's type 42, is dequantized by
// tools/gguf_writer.py's codec instead - gguf-py has no such type).  Dependencies: python3 with numpy and
// the vendored gguf-py that setup downloads (the pinned llama.cpp zip; third_party/ is gitignored).
//
// What is compared, and how: the dequant parity is a MEASURED relative error (sum|got-ref| / sum|ref|) -
// bitwise equality is not claimed and not required; on the generated fixtures it measures 0.00e+00.  The
// MMVQ dot (q8_1 activations) must match the float matrix-vector product over that reference within the
// activation rounding (a few 1e-3 relative), for 1 to 8 columns, every column of a multi-column call bitwise
// equal to a one-column call on it.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// --- synthetic GPU legs (no fixtures; run wherever a device is visible) ---
//
// r2-wave64 packs two 256-value superblocks per GPU block: 32-lane half-waves, one superblock each, so an
// odd superblock count sends the second half-wave of the last block through the early `return` before its
// __syncwarp.  The legs below exercise exactly that (odd counts, canary-filled tails that must stay
// untouched) and check the NVFP4 scale / tail epilogues (half-wave-local lanes) against a bit-exact CPU
// decode of the same raw bytes - the kernel's own ue4m3_to_f32_half and kvalues_fp4, re-stated for the host.
namespace {

constexpr int kvalues_fp4_host[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

float bits_to_float(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
uint32_t float_to_bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
uint16_t half_to_bits(__half h) { uint16_t u; std::memcpy(&u, &h, 2); return u; }
__half half_from_bits(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return h; }

// iq_kernels.cu's ue4m3_to_f32_half (== ggml's ggml_cuda_ue4m3_to_fp32): every value exact in FP32, NaN -> 0.
float ue4m3_to_f32_half_host(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xF, man = x & 0x7;
    return exp == 0 ? (float) man * 0.0009765625f : bits_to_float(((exp + 119u) << 23) | (man << 20));
}

// One NVFP4 64-value block: d[4] UE4M3 scales, qs[32] (byte s*8+j: low nibble = sub-block value j, high = j+8).
struct Nvfp4Block { uint8_t d[4]; uint8_t qs[32]; };
static_assert(sizeof(Nvfp4Block) == 36);

// Deterministic raw content; every superblock hits the decode's zero (0x00) and NaN (0x7F) scale cases.
// The kernel reads superblock ibs as the 64-value blocks 4*ibs .. 4*ibs + 3.
void nvfp4_fill(Nvfp4Block* sb, int ibs, int code_off) {
    for (int b = 0; b < 4; ++b) {
        for (int s = 0; s < 4; ++s) {
            uint8_t sc = (uint8_t) ((ibs * 31 + b * 7 + s * 3) % 0x7F);
            if (b == 2 && s == 3) sc = 0x00;
            if (b == 3 && s == 1) sc = 0x7F;
            sb[b].d[s] = sc;
        }
        for (int s = 0; s < 4; ++s)
            for (int j = 0; j < 8; ++j)
                sb[b].qs[s * 8 + j] = (uint8_t) ((((j + 8 + code_off + ibs) % 16) << 4) | (j + code_off + ibs) % 16);
    }
}

// The kernel's exact decode of value i (of 64) in block b of superblock sb.
float nvfp4_value(const Nvfp4Block* sb, int b, int i) {
    const int s = i / 16, k = i % 16;
    const uint8_t byte = sb[b].qs[s * 8 + (k & 7)];
    const int code = k < 8 ? (byte & 0x0F) : (byte >> 4);
    return (float) kvalues_fp4_host[code] * ue4m3_to_f32_half_host(sb[b].d[s]);
}

struct Q2OBlock { uint16_t d; uint8_t qs[16]; };
static_assert(sizeof(Q2OBlock) == 18);

// Q2_0 64-value block: half scale, sixteen packed 2-bit codes, value = d * (code - 1); the FP32 path keeps
// the scale's sign at code 1 (the f16 side of that is hip_q2_zero's signed-zero gate).
void q2o_fill(Q2OBlock* q, int ibs) {
    q->d = half_to_bits(__float2half((ibs & 1) ? -0.5f : 0.5f));
    std::memset(q->qs, 0, 16);
    for (int i = 0; i < 64; ++i) {
        const int code = (i + ibs) % 4;
        q->qs[i / 4] |= (uint8_t) (code << ((i % 4) * 2));
    }
}

const char* g_active_case = nullptr;

void case_marker(const char* phase, const char* id) {
    std::printf("case %s %s\n", phase, id);
    std::fflush(stdout);
}

void case_begin(const char* id) {
    g_active_case = id;
    case_marker("begin", id);
}

void case_end(const char* id) {
    case_marker("end", id);
    g_active_case = nullptr;
}

void check_cuda(cudaError_t result) {
    if (result != cudaSuccess) {
        if (g_active_case != nullptr) case_end(g_active_case);
        std::fprintf(stderr, "3f synthetic GPU API failure: %s\n", cudaGetErrorString(result));
        std::exit(2);
    }
}

int synthetic_parity(cudaStream_t s) {
    constexpr int PAD = 512;                  // canary values after the region the kernel must not touch
    constexpr uint16_t canary16 = 0x5555;
    constexpr uint32_t canary32 = 0x55555555;
    int failures = 0;

    for (int NB : {1, 5, 6}) for (bool scaled : {false, true}) {
        std::vector<Nvfp4Block> raw(NB * 4);
        std::vector<uint16_t> exp(NB * 256 + PAD, canary16);
        for (int ibs = 0; ibs < NB; ++ibs) {
            nvfp4_fill(raw.data() + ibs * 4, ibs, 0);
            for (int b = 0; b < 4; ++b)
                for (int i = 0; i < 64; ++i)
                    exp[ibs * 256 + b * 64 + i] = half_to_bits(scaled ? __float2half(
                        __half2float(__float2half(nvfp4_value(raw.data() + ibs * 4, b, i))) * 0.25f)
                        : __float2half(nvfp4_value(raw.data() + ibs * 4, b, i)));
        }
        char case_id[128];
        std::snprintf(case_id, sizeof case_id, "3f flat-f16-%s count %d",
                      scaled ? "scaled" : "unscaled", NB);
        case_begin(case_id);
        void* dw = nullptr;
        float* dsc = nullptr;
        uint16_t* dy = nullptr;
        check_cuda(cudaMalloc(&dw, raw.size() * sizeof(Nvfp4Block)));
        check_cuda(cudaMalloc(&dsc, 4));
        check_cuda(cudaMalloc(&dy, exp.size() * 2));
        check_cuda(cudaMemcpy(dw, raw.data(), raw.size() * sizeof(Nvfp4Block), cudaMemcpyHostToDevice));
        const float sc = 0.25f;
        check_cuda(cudaMemcpy(dsc, &sc, 4, cudaMemcpyHostToDevice));
        auto initial = exp;
        for (size_t i = 0; i < initial.size() - PAD; ++i) initial[i] ^= 1;
        check_cuda(cudaMemcpy(dy, initial.data(), initial.size() * 2, cudaMemcpyHostToDevice));
        strata::kernels::iq_dequant_f16(40, dw, (int64_t) NB * 256, dy, s, scaled ? dsc : nullptr);
        check_cuda(cudaStreamSynchronize(s));
        std::vector<uint16_t> got(exp.size());
        check_cuda(cudaMemcpy(got.data(), dy, got.size() * 2, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (size_t i = 0; i < exp.size(); ++i)
            if (got[i] != exp[i] && ++bad <= 4)
                std::printf("nvfp4 flat f16: index %zu got 0x%04x expected 0x%04x\n", i, got[i], exp[i]);
        if (NB == 5 && scaled)
            std::printf("nvfp4-synth flat f16 scale   n_blocks %d (odd)  %s\n", NB, bad ? "FAIL" : "ok");
        std::printf("3f flat-f16-%s count %d %s\n", scaled ? "scaled" : "unscaled", NB, bad ? "FAIL" : "ok");
        failures += bad != 0;
        check_cuda(cudaFree(dw));
        check_cuda(cudaFree(dsc));
        check_cuda(cudaFree(dy));
        case_end(case_id);
    }
    for (int NB : {1, 5, 6}) {
        std::vector<Nvfp4Block> raw(NB * 4);
        std::vector<uint32_t> exp(NB * 256 + PAD, canary32);
        for (int ibs = 0; ibs < NB; ++ibs) {
            nvfp4_fill(raw.data() + ibs * 4, ibs, 7);
            for (int b = 0; b < 4; ++b)
                for (int i = 0; i < 64; ++i)
                    exp[ibs * 256 + b * 64 + i] = float_to_bits(nvfp4_value(raw.data() + ibs * 4, b, i));
        }
        char case_id[128];
        std::snprintf(case_id, sizeof case_id, "3f flat-f32 count %d", NB);
        case_begin(case_id);
        void* dw = nullptr;
        float* dy = nullptr;
        check_cuda(cudaMalloc(&dw, raw.size() * sizeof(Nvfp4Block)));
        check_cuda(cudaMalloc(&dy, exp.size() * 4));
        check_cuda(cudaMemcpy(dw, raw.data(), raw.size() * sizeof(Nvfp4Block), cudaMemcpyHostToDevice));
        auto initial = exp;
        for (size_t i = 0; i < initial.size() - PAD; ++i) initial[i] ^= 1;
        check_cuda(cudaMemcpy(dy, initial.data(), initial.size() * 4, cudaMemcpyHostToDevice));
        strata::kernels::iq_dequant_f32(40, dw, (int64_t) NB * 256, dy, s);
        check_cuda(cudaStreamSynchronize(s));
        std::vector<uint32_t> got(exp.size());
        check_cuda(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (size_t i = 0; i < exp.size(); ++i)
            if (got[i] != exp[i] && ++bad <= 4)
                std::printf("nvfp4 flat f32: index %zu got 0x%08x expected 0x%08x\n", i, got[i], exp[i]);
        if (NB == 5)
            std::printf("nvfp4-synth flat f32         n_blocks %d (odd)  %s\n", NB, bad ? "FAIL" : "ok");
        std::printf("3f flat-f32 count %d %s\n", NB, bad ? "FAIL" : "ok");
        failures += bad != 0;
        check_cuda(cudaFree(dw));
        check_cuda(cudaFree(dy));
        case_end(case_id);
    }
    for (int n_ff : {1, 3, 2}) for (bool scaled : {false, true}) {
        const int per_row = n_ff == 1 ? 1 : 5;
        const int total = n_ff * per_row;
        const int n_embd = per_row * 256;
        std::vector<Nvfp4Block> gate(total * 4), up(total * 4);
        const float tail_host[4] = {0.5f, -0.5f, 0.75f, 0.0f};   // negative up scale: a lost sign shows
        std::vector<uint16_t> exp((size_t) 2 * n_ff * n_embd + PAD, canary16);
        for (int i = 0; i < total; ++i) {
            nvfp4_fill(gate.data() + i * 4, i, 0);
            nvfp4_fill(up.data() + i * 4, i, 5);
        }
        for (int r = 0; r < n_ff; ++r)
            for (int c = 0; c < per_row; ++c)
                for (int parity = 0; parity < 2; ++parity) {
                    const Nvfp4Block* sb = (parity ? up : gate).data() + (r * per_row + c) * 4;
                    const float sc = tail_host[parity];
                    uint16_t* row = exp.data() + (size_t) (2 * r + parity) * n_embd + (size_t) c * 256;
                    for (int b = 0; b < 4; ++b)
                        for (int i = 0; i < 64; ++i)
                            row[b * 64 + i] = half_to_bits(scaled ?
                                __float2half(__half2float(__float2half(nvfp4_value(sb, b, i))) * sc)
                                : __float2half(nvfp4_value(sb, b, i)));
                }
        char case_id[128];
        std::snprintf(case_id, sizeof case_id, "3f gate-up-f16-%s rows %d per-row %d",
                      scaled ? "scaled" : "unscaled", n_ff, per_row);
        case_begin(case_id);
        void* dg = nullptr;
        void* du = nullptr;
        float* dt = nullptr;
        uint16_t* dy = nullptr;
        check_cuda(cudaMalloc(&dg, gate.size() * sizeof(Nvfp4Block)));
        check_cuda(cudaMalloc(&du, up.size() * sizeof(Nvfp4Block)));
        check_cuda(cudaMalloc(&dt, 16));
        check_cuda(cudaMalloc(&dy, exp.size() * 2));
        check_cuda(cudaMemcpy(dg, gate.data(), gate.size() * sizeof(Nvfp4Block), cudaMemcpyHostToDevice));
        check_cuda(cudaMemcpy(du, up.data(), up.size() * sizeof(Nvfp4Block), cudaMemcpyHostToDevice));
        check_cuda(cudaMemcpy(dt, tail_host, 16, cudaMemcpyHostToDevice));
        auto initial = exp;
        for (size_t i = 0; i < initial.size() - PAD; ++i) initial[i] ^= 1;
        check_cuda(cudaMemcpy(dy, initial.data(), initial.size() * 2, cudaMemcpyHostToDevice));
        strata::kernels::iq_dequant_gu_f16(40, dg, du, n_ff, n_embd, dy, s, scaled ? dt : nullptr);
        check_cuda(cudaStreamSynchronize(s));
        std::vector<uint16_t> got(exp.size());
        check_cuda(cudaMemcpy(got.data(), dy, got.size() * 2, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (size_t i = 0; i < exp.size(); ++i)
            if (got[i] != exp[i] && ++bad <= 4)
                std::printf("nvfp4 gu f16: index %zu got 0x%04x expected 0x%04x\n", i, got[i], exp[i]);
        if (n_ff == 3 && scaled)
            std::printf("nvfp4-synth gu   f16 tail    total %d (odd)   %s\n", total, bad ? "FAIL" : "ok");
        std::printf("3f gate-up-f16-%s rows %d per-row %d %s\n", scaled ? "scaled" : "unscaled", n_ff, per_row, bad ? "FAIL" : "ok");
        failures += bad != 0;
        check_cuda(cudaFree(dg));
        check_cuda(cudaFree(du));
        check_cuda(cudaFree(dt));
        check_cuda(cudaFree(dy));
        case_end(case_id);
    }
    // flat fp32, Q2_0 (this repository's type 42), odd count: the non-NVFP4 dispatch under the packed indexing
    {
        constexpr int nb = 3;
        std::vector<Q2OBlock> raw(nb * 4);
        std::vector<uint32_t> exp(nb * 256 + PAD, canary32);
        for (int ibs = 0; ibs < nb; ++ibs) {
            for (int b = 0; b < 4; ++b) q2o_fill(raw.data() + ibs * 4 + b, ibs);
            for (int b = 0; b < 4; ++b) {
                const Q2OBlock* blk = raw.data() + ibs * 4 + b;
                const float d = __half2float(half_from_bits(blk->d));
                for (int i = 0; i < 64; ++i) {
                    const int code = (blk->qs[i / 4] >> ((i % 4) * 2)) & 3;
                    exp[ibs * 256 + b * 64 + i] = float_to_bits(d * (float) (code - 1));
                }
            }
        }
        const char* case_id = "q2_0-synth flat-f32 count 3";
        case_begin(case_id);
        void* dw = nullptr;
        float* dy = nullptr;
        check_cuda(cudaMalloc(&dw, raw.size() * sizeof(Q2OBlock)));
        check_cuda(cudaMalloc(&dy, exp.size() * 4));
        check_cuda(cudaMemcpy(dw, raw.data(), raw.size() * sizeof(Q2OBlock), cudaMemcpyHostToDevice));
        auto initial = exp;
        for (size_t i = 0; i < initial.size() - PAD; ++i) initial[i] ^= 1;
        check_cuda(cudaMemcpy(dy, initial.data(), initial.size() * 4, cudaMemcpyHostToDevice));
        strata::kernels::iq_dequant_f32(42, dw, (int64_t) nb * 256, dy, s);
        check_cuda(cudaStreamSynchronize(s));
        std::vector<uint32_t> got(exp.size());
        check_cuda(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (size_t i = 0; i < exp.size(); ++i)
            if (got[i] != exp[i] && ++bad <= 4)
                std::printf("q2_0 flat f32: index %zu got 0x%08x expected 0x%08x\n", i, got[i], exp[i]);
        std::printf("q2_0-synth  flat f32         n_blocks %d (odd)  %s\n", nb, bad ? "FAIL" : "ok");
        failures += bad != 0;
        check_cuda(cudaFree(dw));
        check_cuda(cudaFree(dy));
        case_end(case_id);
    }
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "logs/iq_fixture";
    const char* names[] = {"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_M", "IQ4_NL", "IQ4_XS", "Q2_0", "Q3_K"};
    int failures = 0, missing = 0;
    cudaStream_t s;
    check_cuda(cudaStreamCreate(&s));
    for (const char* nm : names) {
        case_begin(nm);
        std::FILE* f = std::fopen((dir + "/" + nm + ".bin").c_str(), "rb");
        std::FILE* g = std::fopen((dir + "/" + nm + ".f32").c_str(), "rb");
        if (!f || !g) {
            std::printf("%-8s missing fixture: %s/%s.bin or %s/%s.f32 - generate the fixtures first with "
                        "python tools/iq_fixture.py --out %s (deterministic; see the tool's --help)\n",
                        nm, dir.c_str(), nm, dir.c_str(), nm, dir.c_str());
            if (f) std::fclose(f);
            if (g) std::fclose(g);
            ++failures;
            ++missing;
            case_end(nm);
            continue;
        }
        int hdr[3];
        std::fread(hdr, 4, 3, f);
        const int type = hdr[0], rows = hdr[1], cols = hdr[2];
        std::vector<uint8_t> raw;
        { uint8_t buf[1 << 16]; size_t n; while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) raw.insert(raw.end(), buf, buf + n); }
        std::vector<float> ref((size_t) rows * cols);
        std::fread(ref.data(), 4, ref.size(), g);
        std::fclose(f);
        std::fclose(g);
        void* dw = nullptr;
        float* dq = nullptr;
        check_cuda(cudaMalloc(&dw, raw.size()));
        check_cuda(cudaMalloc(&dq, ref.size() * 4));
        check_cuda(cudaMemcpy(dw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        double dq_err = 0.0;
        if (strata::kernels::iq_supported(type) && ((size_t) rows * cols) % 256 == 0) {
            strata::kernels::iq_dequant_f32(type, dw, (int64_t) rows * cols, dq, s);
            check_cuda(cudaStreamSynchronize(s));
            std::vector<float> got(ref.size());
            check_cuda(cudaMemcpy(got.data(), dq, got.size() * 4, cudaMemcpyDeviceToHost));
            double num = 0, den = 0;
            for (size_t i = 0; i < ref.size(); ++i) { num += std::fabs(got[i] - ref[i]); den += std::fabs(ref[i]); }
            dq_err = num / (den + 1e-30);
        }
        // the dot, ncols 1..8: each column of an ncols call bitwise equal to a one-column call on it (the
        // exact multi-column layout, the default), all of them within the activation rounding of the float product
        const int MC = 8;
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) MC * cols);
        for (auto& v : x) v = nd(rng);
        float* dx = nullptr;
        void* xq = nullptr;
        float* dy = nullptr;
        check_cuda(cudaMalloc(&dx, x.size() * 4));
        check_cuda(cudaMalloc(&xq, (size_t) MC * cols / 32 * 36));
        check_cuda(cudaMalloc(&dy, (size_t) MC * rows * 4));
        check_cuda(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        strata::kernels::quantize_q8_1_rows(dx, MC, cols, xq, s);
        std::vector<float> y((size_t) MC * rows), yn(y.size());
        int multi_bad = 0;
        try {
            for (int c = 0; c < MC; ++c)
                strata::kernels::native_mmvq(type, dw, (const uint8_t*) xq + (size_t) c * cols / 32 * 36,
                                             dy + (size_t) c * rows, cols, rows, 1, s);
            check_cuda(cudaStreamSynchronize(s));
            check_cuda(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            for (int nc = 2; nc <= MC; ++nc) {
                strata::kernels::native_mmvq(type, dw, xq, dy, cols, rows, nc, s);
                check_cuda(cudaStreamSynchronize(s));
                check_cuda(cudaMemcpy(yn.data(), dy, yn.size() * 4, cudaMemcpyDeviceToHost));
                if (strata::kernels::native_mmvq_multi_exact() &&
                    std::memcmp(yn.data(), y.data(), (size_t) nc * rows * 4) != 0) {
                    std::printf("%-8s mmvq ncols %d: not bitwise equal to the one-column calls\n", nm, nc);
                    ++multi_bad;
                }
            }
        } catch (const std::exception& e) { std::printf("%-8s mmvq: %s\n", nm, e.what()); ++failures; case_end(nm); continue; }
        double num = 0, den = 0;
        for (int c = 0; c < MC; ++c)
            for (int r = 0; r < rows; ++r) {
                double acc = 0;
                for (int k = 0; k < cols; ++k) acc += (double) ref[(size_t) r * cols + k] * x[(size_t) c * cols + k];
                num += std::fabs(y[(size_t) c * rows + r] - acc);
                den += std::fabs(acc);
            }
        const double mm_err = num / (den + 1e-30);
        const bool ok = dq_err < 1e-6 && mm_err < 2e-2 && multi_bad == 0;
        std::printf("%-8s type %2d %4d x %5d  dequant rel %.2e  mmvq rel %.2e (ncols 1..%d)  %s\n", nm, type, rows, cols,
                    dq_err, mm_err, MC, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
        check_cuda(cudaFree(dw));
        check_cuda(cudaFree(dq));
        check_cuda(cudaFree(dx));
        check_cuda(cudaFree(xq));
        check_cuda(cudaFree(dy));
        case_end(nm);
    }
    // the synthetic legs need a device, like the fixture loop above; without one they are skipped, not failed
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count));
    if (device_count > 0) {
        failures += synthetic_parity(s);
    } else {
        std::printf("iq_parity: no CUDA device - the synthetic nvfp4 / odd-block legs are skipped\n");
    }
    std::printf("iq_parity: %d failures\n", failures);
    // no fixture at all: the generator was skipped (no numpy / vendored gguf-py) - a skip (3), not a failure
    // (a failing synthetic leg still reports 1: a skip must not mask it)
    if (missing == (int) (sizeof names / sizeof names[0]) && failures == 0) {
        std::printf("iq_parity: no fixtures in %s - skipped\n", dir.c_str());
        return 3;
    }
    return failures ? 1 : 0;
}
