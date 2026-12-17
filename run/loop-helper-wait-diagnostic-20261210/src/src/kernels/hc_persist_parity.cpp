// src/kernels/hc_persist_parity.cpp - the STRATA_HC_PERSIST=1 hyper-connection read (one persistent kernel) against the
// default multi read (fused_gr_read_multi).
//
// Real geometry (n_embd 2560, hc 4, hc_lr 320), every T = 1..8, the pending write applied and the inject rows on, as the
// verifier calls it. The persistent read sums in another order, so it is bounded, not bitwise: every output (the mixed
// row, the inject outputs, the written R) must be finite and within 1e-4 of the default read relative to its largest
// magnitude, and two runs of the persistent read must agree bit for bit. Where the card does not hold the 80 blocks at
// once (or on CUDA, where the read is not built) the read reports that it did not run and the test passes as a skip.
// `--off`: with STRATA_HC_PERSIST unset the persistent read must never run (the default path is untouched).
// `--abort`: the forced-abort contract.  The abort word (bar[48]) is pre-set on the host before the launch, so every
// block leaves at its first grid barrier without a timeout or a race.  The test asserts the abort is HONEST:
// (a) the read reports it did not run (false), (b) bar[48] is cleared afterwards, (c) the caller's fallback (the
// default read) produces the same outputs as a clean default read - the partial output is not served.  Before the
// fix the read returned true unconditionally and left bar[48] set, so this leg fails there: that is its purpose.
// Every mode prints the wave-size line (warpSize, armed or not, max_t).
// GPU, synthetic, no model.
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(_WIN32)   // MSVC has no setenv / unsetenv
#define setenv(k, v, o) _putenv_s((k), (v))
#define unsetenv(k) _putenv_s((k), "")
#endif

namespace k = strata::kernels;

namespace {
constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, TM = 8;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
template <typename T>
T* up(const std::vector<T>& h) {
    void* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return (T*) p;
}
template <typename T>
T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return (T*) p;
}
}  // namespace

int main(int argc, char** argv) {
    const bool off = argc > 1 && std::strcmp(argv[1], "--off") == 0;
    const bool abort_leg = argc > 1 && std::strcmp(argv[1], "--abort") == 0;
    if (off) unsetenv("STRATA_HC_PERSIST");
    else setenv("STRATA_HC_PERSIST", "1", 1);
    k::fused_gr_check();
    k::fused_gr_persist_init();
    {   // the wave-size line: what this card runs and whether the persistent read is armed here
        const k::FusedGrPersistStatus ps = k::fused_gr_persist_status();
        std::printf("warpSize %d | persistent read %s | max_t %d\n", ps.warp_size, ps.armed ? "armed" : "not armed", ps.max_t);
    }

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.f + 0.3f * nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf16(0.02f * nd(rng));
    for (auto& x : wu) x = bf16(0.05f * nd(rng));
    for (auto& x : wi) x = bf16(0.02f * nd(rng));
    float* dR = dev<float>(R.size());
    float* dbo = up(bo);
    float* dinj = up(inj);
    float* dwn = up(wn);
    uint16_t* dwd = up(wd);
    uint16_t* dwu = up(wu);
    uint16_t* dwi = up(wi);
    float* dxn = dev<float>((size_t) TM * D);
    float* dlo = dev<float>((size_t) TM * LR);
    float* drs = dev<float>((size_t) TM * HC);
    float* dio = dev<float>((size_t) TM * HC);
    float* dmix = dev<float>((size_t) TM * N);

    if (abort_leg) {
        // The forced-abort contract (the ruling's R2): pre-set bar[48] on the host, launch, and assert the abort is
        // HONEST - the read reports that it did not run, the word is cleared, and the caller's fallback (the default
        // read, exactly as verify.cpp takes it) produces the same output a clean default read does.  A read that
        // reported success here, or a word left set, would mean the verifier silently consumes partial output.
        const k::FusedGrPersistStatus ps = k::fused_gr_persist_status();
        if (!ps.armed) {
            std::printf("SKIP: the persistent read is not armed on this card\n");
            return 0;
        }
        int bad_abort = 0, ran_abort = 0;
        for (int T = 1; T <= TM; ++T) {
            if (T > ps.max_t) {
                std::printf("T=%d: above max_t %d on this card (not checked)\n", T, ps.max_t);
                continue;
            }
            k::FusedGrArgs a[TM];
            for (int t = 0; t < T; ++t) {
                a[t] = k::FusedGrArgs{};
                a[t].R = dR + (size_t) t * D;
                a[t].R_out = dR + (size_t) t * D;
                a[t].apply = true;
                a[t].bo_prev = dbo + (size_t) t * N;
                a[t].inj_prev = dinj + (size_t) t * HC;
                a[t].w_norm = dwn;
                a[t].w_down = dwd;
                a[t].w_up = dwu;
                a[t].w_inject = dwi;
                a[t].eps = 1e-6f;
                a[t].lo = dlo + (size_t) t * LR;
                a[t].rs = drs + (size_t) t * HC;
                a[t].inject_out = dio + (size_t) t * HC;
                a[t].mixed = dmix + (size_t) t * N;
            }
            // the reference: the default read on clean inputs, each output mixed | inject | R
            auto clean_read = [&](std::vector<float>& o) {
                ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "R");
                ck(cudaMemset(dmix, 0xff, (size_t) TM * N * 4), "mix");
                ck(cudaMemset(dio, 0xff, (size_t) TM * HC * 4), "io");
                ck(cudaDeviceSynchronize(), "sync");
                k::fused_gr_read_multi(a, T, dxn, nullptr);
                ck(cudaDeviceSynchronize(), "read");
                o.resize((size_t) T * (N + HC + D));
                ck(cudaMemcpy(o.data(), dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "d2h mix");
                ck(cudaMemcpy(o.data() + (size_t) T * N, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "d2h io");
                ck(cudaMemcpy(o.data() + (size_t) T * (N + HC), dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "d2h R");
            };
            std::vector<float> ref, got;
            clean_read(ref);
            if (!k::fused_gr_persist_force_abort()) {
                std::printf("T=%d: could not pre-set bar[48]  FAIL\n", T);
                ++bad_abort;
                continue;
            }
            const bool used = k::fused_gr_read_persist(a, T, nullptr);
            ck(cudaDeviceSynchronize(), "aborted read");
            const unsigned word = k::fused_gr_persist_abort_word();
            clean_read(got);   // the caller's fallback after the read reports false
            const bool equal = std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0;
            const bool ok = !used && word == 0u && equal;
            std::printf("T=%d: forced abort | read %s | bar[48] %s | fallback %s  %s\n", T,
                        used ? "RAN (FAIL: the abort was ignored)" : "did not run",
                        word == 0u ? "cleared" : "STILL SET",
                        equal ? "equals the default read" : "DIFFERS", ok ? "ok" : "FAIL");
            ++ran_abort;
            if (!ok) ++bad_abort;
        }
        std::printf("%s: %d token counts forced aborted\n", bad_abort ? "FAIL" : "PASS", ran_abort);
        return bad_abort ? 1 : 0;
    }

    int bad = 0, ran = 0;
    for (int T = 1; T <= TM; ++T) {
        k::FusedGrArgs a[TM];
        for (int t = 0; t < T; ++t) {
            a[t] = k::FusedGrArgs{};
            a[t].R = dR + (size_t) t * D;
            a[t].R_out = dR + (size_t) t * D;
            a[t].apply = true;
            a[t].bo_prev = dbo + (size_t) t * N;
            a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn;
            a[t].w_down = dwd;
            a[t].w_up = dwu;
            a[t].w_inject = dwi;
            a[t].eps = 1e-6f;
            a[t].lo = dlo + (size_t) t * LR;
            a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = dio + (size_t) t * HC;
            a[t].mixed = dmix + (size_t) t * N;
        }
        // 0: the default read, 1 and 2: the persistent read twice; each output is mixed | inject | R
        std::vector<float> out[3];
        bool used = true;
        for (int w = 0; w < 3; ++w) {
            ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "R");
            ck(cudaMemset(dmix, 0xff, (size_t) TM * N * 4), "mix");
            ck(cudaMemset(dio, 0xff, (size_t) TM * HC * 4), "io");
            ck(cudaDeviceSynchronize(), "sync");
            if (w == 0) k::fused_gr_read_multi(a, T, dxn, nullptr);
            else used = k::fused_gr_read_persist(a, T, nullptr) && used;
            ck(cudaDeviceSynchronize(), "read");
            out[w].resize((size_t) T * (N + HC + D));
            ck(cudaMemcpy(out[w].data(), dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "d2h mix");
            ck(cudaMemcpy(out[w].data() + (size_t) T * N, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "d2h io");
            ck(cudaMemcpy(out[w].data() + (size_t) T * (N + HC), dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "d2h R");
            if (w == 1 && !used) break;
        }
        if (off) {
            if (used) {
                std::printf("T=%d: the persistent read ran with STRATA_HC_PERSIST unset  FAIL\n", T);
                ++bad;
            }
            continue;
        }
        if (!used) {
            std::printf("T=%d: the persistent read did not run on this card (skip)\n", T);
            continue;
        }
        ++ran;
        double mref = 0.0, md = 0.0;
        bool finite = true;
        for (size_t i = 0; i < out[0].size(); ++i) {
            finite = finite && std::isfinite(out[1][i]);
            mref = std::fmax(mref, std::fabs((double) out[0][i]));
            md = std::fmax(md, std::fabs((double) out[1][i] - out[0][i]));
        }
        const double rel = md / (mref > 0 ? mref : 1.0);
        const bool same = std::memcmp(out[1].data(), out[2].data(), out[1].size() * 4) == 0;
        const bool ok = finite && rel < 1e-4 && same;
        std::printf("T=%d: max relative difference %.3g against the default read, %s, two runs %s  %s\n", T, rel,
                    finite ? "finite" : "NON-FINITE", same ? "bitwise equal" : "DIFFER", ok ? "ok" : "FAIL");
        if (!ok) ++bad;
    }
    if (off) std::printf("%s: STRATA_HC_PERSIST unset, the persistent read never ran\n", bad ? "FAIL" : "PASS");
    else if (ran == 0) std::printf("SKIP: the persistent read is not used on this card\n");
    else std::printf("%s: %d token counts checked\n", bad ? "FAIL" : "PASS", ran);
    return bad ? 1 : 0;
}
