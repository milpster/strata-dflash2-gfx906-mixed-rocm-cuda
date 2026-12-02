// src/kernels/iq_moe_decode_parity.cpp - the Castagna Veloce P1 token-expert deltas (STRATA_DS4_MOE_*) against the release
// token kernels (gate_up_kernel / down_kernel).
//
// The same Args and the same bytes go to both: the release kernel (every gate off) writes h and part, then each landed
// delta runs in turn and its outputs are compared.  What each delta must hold is the plan's F4, per delta:
//   flat      a block's (group, tile) moves from two grid dimensions to one - every lane's integer dot and the reduction
//             tree are unchanged, so h and part must be BITWISE equal
//   act_smem  the pass's activation row moves from global to shared - the same bytes to the same lanes, so BITWISE equal
//   lpr / rg  the lanes a row spans change, hence the reduction tree and its rounding: bounded, 1e-4 relative (the
//             hc_persist_parity bound)
// Real geometry (n_embd 5120, n_ff 2304, the DeepSeek decode shape), the expert types the token kernels take, plan-routed
// (decode) and group-routed (window) sets, a pass of one entry and of several.  A build without STRATA_DS4_MOE_EXP=1 says
// so and passes as a skip: the release path is all it has.
// GPU, synthetic, no model.
#include "../dsv41/ds4_iq.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace iq = strata::ds4::gguf::iq;

namespace {
constexpr int E = 5120, FF = 2304;   // n_embd, n_ff: the DeepSeek-V4.1-Flash decode shape
constexpr int NEXP = 8;              // a layer's top-k experts in the plan
constexpr int NG = 3;                // the window form's groups

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T>
T* up(const std::vector<T>& h) {
    void* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(1, h.size() * sizeof(T))), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return (T*) p;
}
template <typename T>
std::vector<T> dn(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return v;
}
// the largest difference of b from a, relative to the row's own magnitude (the parity tests' form)
double rel_max(const std::vector<float>& a, const std::vector<float>& b, const std::vector<double>& mag) {
    double w = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite((double) b[i])) return INFINITY;
        w = std::max(w, std::fabs((double) a[i] - (double) b[i]) / (mag[i] + 1e-30));
    }
    return w;
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b, size_t* first) {
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            *first = i;
            return false;
        }
    return true;
}


// one round: the release kernels, then each delta, compared
int one_type(int type, const std::vector<uint8_t>& blob, const size_t (&off)[3], bool grouped) {
    int fails = 0;
    std::mt19937 rng(11);
    std::vector<uint8_t> blobs((size_t) NEXP * blob.size());
    for (int e = 0; e < NEXP; ++e) std::memcpy(&blobs[(size_t) e * blob.size()], blob.data(), blob.size());
    uint8_t* dblob = up(blobs);
    // the activations: int8 codes with a per-32 F32 scale, as the engine's q8 quantizer makes them
    std::vector<int8_t> xq(E), hq((size_t) NEXP * FF);
    std::vector<float> xd(E / 32), hd((size_t) NEXP * FF / 32);
    for (auto& v : xq) v = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& v : hq) v = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& v : xd) v = 0.002f + 0.0001f * (float) (rng() % 100);
    for (auto& v : hd) v = 0.002f + 0.0001f * (float) (rng() % 100);

    iq::Args a{};
    a.n_embd = E;
    a.n_ff = FF;
    a.limit = 10.0f;
    a.xq = up(xq);
    a.xd = up(xd);
    a.hq = up(hq);
    a.hd = up(hd);
    a.tg = a.td = type;
    for (int r = 0; r < 3; ++r) a.tr[r] = off[r];
    float *dh = nullptr, *dp = nullptr;
    ck(cudaMalloc(&dh, (size_t) NEXP * FF * 4), "h");
    ck(cudaMalloc(&dp, (size_t) NEXP * E * 4), "part");
    a.h = dh;
    a.part = dp;

    // the routing: a plan (decode: expert g of the plan, input row 0) or groups (a window: entry e reads row e >> 3)
    std::vector<unsigned long long> plan;
    for (int e = 0; e < NEXP; ++e) plan.push_back((unsigned long long) (dblob + (size_t) e * blob.size()));
    std::vector<unsigned long long> gp = {(unsigned long long) dblob, (unsigned long long) (dblob + blob.size())};
    std::vector<int> gs = {0, 4}, ge, ng = {2};
    for (int e = 0; e < NEXP; ++e) ge.push_back(e);
    const int groups = grouped ? 2 : NEXP;
    const int ne = grouped ? 4 : 1;
    if (grouped) {
        a.plan_ptr = nullptr;
        a.grp_ptr = up(gp);
        a.grp_start = up(gs);
        a.grp_ent = up(ge);
        a.n_groups = up(ng);
    } else {
        a.plan_ptr = up(plan);
    }

    // the reference: every gate off
    iq::set_moe_tune(iq::MoeTune{});   // (every gate off: the release kernels)
    ck(cudaMemset(dh, 0, (size_t) NEXP * FF * 4), "zero h");
    ck(cudaMemset(dp, 0, (size_t) NEXP * E * 4), "zero part");
    if (!iq::gate_up(a, groups, ne, 0) || !iq::down(a, groups, ne, 0)) {
        std::printf("%-8s refused by the release kernels\n", iq::name(type));
        return 1;
    }
    ck(cudaDeviceSynchronize(), "sync");
    const std::vector<float> h0 = dn(dh, (size_t) NEXP * FF), p0 = dn(dp, (size_t) NEXP * E);
    // the bound's denominator: the reference tensor's largest magnitude (hc_persist_parity's "within 1e-4 of the
    // default read relative to its largest magnitude"), so a near-zero output cannot turn a rounding into a failure
    double mh = 0, mp = 0;
    for (float v : h0) mh = std::max(mh, std::fabs((double) v));
    for (float v : p0) mp = std::max(mp, std::fabs((double) v));
    const std::vector<double> dh0(h0.size(), mh + 1e-30), dp0(p0.size(), mp + 1e-30);

    struct Case {
        const char* name;
        iq::MoeTune t;
        bool bitwise;
    };
    const Case cases[] = {
        {"flat", {0, 1, 0, 0, 0, 0}, true},
        {"act_smem", {1, 0, 0, 0, 0, 0}, true},
        {"flat+act_smem", {1, 1, 0, 0, 0, 0}, true},
        {"lpr=2", {0, 0, 2, 0, 0, 0}, false},
        {"lpr=4", {0, 0, 4, 0, 0, 0}, false},
        {"rg=4", {0, 0, 0, 4, 0, 0}, false},
        {"rg=2", {0, 0, 0, 2, 0, 0}, false},
    };
    for (const Case& c : cases) {
        iq::set_moe_tune(c.t);
        ck(cudaMemset(dh, 0, (size_t) NEXP * FF * 4), "zero h");
        ck(cudaMemset(dp, 0, (size_t) NEXP * E * 4), "zero part");
        if (!iq::gate_up(a, groups, ne, 0) || !iq::down(a, groups, ne, 0)) {
            std::printf("%-8s %-14s: refused\n", iq::name(type), c.name);
            ++fails;
            continue;
        }
        ck(cudaDeviceSynchronize(), "sync");
        const std::vector<float> h1 = dn(dh, (size_t) NEXP * FF), p1 = dn(dp, (size_t) NEXP * E);
        size_t at = 0;
        if (c.bitwise) {
            const bool bh = same_bits(h0, h1, &at), bp = same_bits(p0, p1, &at);
            std::printf("%-8s %-14s: h %s, part %s%s\n", iq::name(type), c.name, bh ? "bitwise" : "DIFFERS",
                        bp ? "bitwise" : "DIFFERS", (bh && bp) ? "" : " <- FAIL");
            fails += (bh && bp) ? 0 : 1;
        } else {
            const double eh = rel_max(h0, h1, dh0), ep = rel_max(p0, p1, dp0);
            const bool ok = eh <= 1e-4 && ep <= 1e-4;
            std::printf("%-8s %-14s: h %.2e, part %.2e (bound 1e-4)%s\n", iq::name(type), c.name, eh, ep, ok ? "" : " <- FAIL");
            fails += ok ? 0 : 1;
        }
    }
    iq::set_moe_tune(iq::MoeTune{});   // (leave the process on the release path)
    ck(cudaFree(dblob), "free");
    ck(cudaFree(dh), "free");
    ck(cudaFree(dp), "free");
    return fails;
}
}  // namespace

int main(int argc, char** argv) {
    (void) argc;
    (void) argv;
    if (!iq::moe_exp_built()) {
        std::printf("iq_moe_decode_parity: this build has no STRATA_DS4_MOE_EXP=1: the release kernels are all it has (skip)\n");
        return 0;
    }
    std::printf("iq_moe_decode_parity: n_embd %d, n_ff %d, %d experts a plan, %d groups a window\n", E, FF, NEXP, NG);
    std::mt19937_64 rng(5);
    int fails = 0;
    // the types the token kernels take (ds4_iq.cuh supported()): IQ3_XXS first (our serving experts), then the rest
    const int types[] = {18, 16, 17, 22, 21, 23, 19, 29, 20, 12, 10, 11};
    for (int type : types) {
        const int bv = iq::block_values(type), bb = iq::block_bytes(type);
        if (bv <= 0 || bb <= 0) continue;
        const size_t rbg = iq::row_bytes(type, E), rbd = iq::row_bytes(type, FF);
        auto al = [](size_t n) { return (n + 255) / 256 * 256; };
        const size_t off[3] = {0, al((size_t) FF * rbg), al((size_t) FF * rbg) * 2};
        std::vector<uint8_t> blob(off[2] + al((size_t) E * rbd));
        for (auto& b : blob) b = (uint8_t) rng();
        for (size_t b = 0; b < blob.size() / (size_t) bb; ++b) {
            const uint16_t d = (uint16_t) (0x2000 + (rng() % 0x1000));   // a sane F16 scale
            if (type == 29) continue;                                    // (IQ1_M has no d field)
            std::memcpy(&blob[b * (size_t) bb], &d, 2);
        }
        fails += one_type(type, blob, off, false);
        fails += one_type(type, blob, off, true);
    }
    std::printf("%s\n", fails ? "FAILED" : "ALL OK");
    return fails;
}
