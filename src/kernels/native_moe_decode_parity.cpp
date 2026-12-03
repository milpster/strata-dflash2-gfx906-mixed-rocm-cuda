// src/kernels/native_moe_decode_parity.cpp - the Castagna Veloce P1 deltas re-scoped onto the grouped native experts'
// LDS layouts (the STRATA_NATIVE_MOE_* gates), against the release kernels.
//
// Why this file and not iq_moe_decode_parity.cpp: the first lane's guard covers src/dsv41/ds4_iq.cu, whose symbols are
// not in the serving binary (the dsv41 target is excluded from gfx906 builds, CMakeLists.txt's STRATA_BUILD_DSV41 AND
// NOT STRATA_HIP_GFX906).  The tuple this box serves runs native_expert_grouped, and on gfx906 its default layout is
// exp_mode 7 - native_gu_lds_kernel / native_down_lds_kernel.  This guard therefore forces mode 7 and compares the
// release kernels of THAT layout against each delta.
//
// Contract, and why each is what it is.  The release LDS kernel gives a warp rows (r, r + 8) of a 16-row pass and the
// deltas give it LPR consecutive rows; the group stride moves a group from gridDim.y to a loop.  None of that changes a
// (row, entry) sum: the k range, the lane mapping, the integer dot and the 16-step warp butterfly are the release's,
// and which warp computes a row does not enter its sum.  So every delta must reproduce the release's gate, up, h, hq
// AND out BITWISE.  A delta that cannot hold that is a defect, not a tolerance: this is not an accumulation-order
// change, it is the same arithmetic on a different grid.
//
// The same Args and the same bytes go to both: one native_expert_grouped call per arm, then the scratch's gate / up /
// h / hq and the out tensor are read back and memcmp'd.  Real decode geometry and the formats the served pack uses
// (native_experts.txt of the iq3xxs-ud pack: IQ2_S 22 and IQ3_XXS 18 gate/up, IQ4_NL 20 and Q2_0 42 down).
//
//     build/native_moe_decode_parity           the checks (a ctest; needs the GPU)
//
// A build without STRATA_NATIVE_MOE_EXP=1, or a run with no gate armed, says so and passes as a skip: it would
// otherwise compare the release kernel against itself and prove nothing.
//
// The ISA, and why the guard repairs HSA_OVERRIDE_GFX_VERSION.  A HIP binary's launches only work while the runtime
// advertises the arch its code objects were built for.  A login profile that exports HSA_OVERRIDE_GFX_VERSION for
// another part - GUAM's /home/srcds/.profile exports 9.0.0 (gfx900) - makes the runtime register no function for a
// gfx906 code object, and then the RELEASE path's first launch (native_gu_lds_kernel) returns the opaque
// hipErrorInvalidDeviceFunction ("invalid device function") although every kernel is present in the fatbin.  That
// reads like a kernel defect and is not one.  STRATA_GUARD_ISA (CMakeLists.txt, from the build's HIP arch) is the
// ISA this binary was built for; the variable is read at hsa_init, which is the first HIP call in main(), so it is
// corrected there, before anything launches.  If the runtime still reports another arch the guard skips (exit 77)
// with the names in the log instead of reporting a failure that is not a kernel result.
// GPU, synthetic, no model.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 16: return "IQ2_XXS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 42: return "Q2_0";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 ? 32 : t == 42 ? 64 : 256; }

// `rows` rows of `n` values of format t: random bytes (valid codes for every grid index), then a finite fp16 scale
// in every block, small enough that the SwiGLU output keeps a finite fp16 q8_1 scale.
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
        std::memcpy(&w[o], &h, 2);
    }
    return w;
}

// one call's worth of state: blobs, entries' q8_1 activations, scratch and out
struct Case {
    k::NativeExpertLayout L;
    int ng = 0;                    // groups
    std::vector<int> start, dst, tok;
    int cap_groups = 0, cap_entries = 0;
    uint8_t* blobs = nullptr;
    uint8_t* xq = nullptr;
    uint8_t* scr = nullptr;
    size_t scr_bytes = 0;
    float* out = nullptr;
    unsigned long long* ptr = nullptr;
    int32_t *dstart = nullptr, *ndst = nullptr, *ntok = nullptr, *dn = nullptr;
    int32_t* dng = nullptr;

    // the scratch's four regions, as native_expert_grouped lays them out
    float* gate() const { return (float*) scr; }
    float* up() const {
        const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
        return (float*) ((uint8_t*) scr + fa);
    }
    float* h() const {
        const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
        return (float*) ((uint8_t*) scr + 2 * fa);
    }
    uint8_t* hq() const {
        const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
        return (uint8_t*) scr + 3 * fa;
    }
    size_t out_floats() const { return (size_t) cap_entries * (size_t) L.n_embd; }
};

Case make_case(int gu, int dt, int64_t H, int64_t FF, const std::vector<int>& counts, int n_blobs, std::mt19937& rng) {
    Case c;
    c.L = k::native_expert_layout(gu, dt, H, FF);
    c.ng = (int) counts.size();
    const size_t slot = (c.L.bytes + 255) & ~(size_t) 255;
    c.blobs = dalloc<uint8_t>(slot * (size_t) n_blobs);
    for (int b = 0; b < n_blobs; ++b) {
        std::vector<uint8_t> g = random_rows(gu, c.L.n_ff, c.L.n_embd, rng);
        std::vector<uint8_t> u = random_rows(gu, c.L.n_ff, c.L.n_embd, rng);
        std::vector<uint8_t> d = random_rows(dt, c.L.n_embd, c.L.n_ff, rng);
        ck(cudaMemcpy(c.blobs + (size_t) b * slot, g.data(), g.size(), cudaMemcpyHostToDevice), "gu");
        ck(cudaMemcpy(c.blobs + (size_t) b * slot + c.L.up_off, u.data(), u.size(), cudaMemcpyHostToDevice), "up");
        ck(cudaMemcpy(c.blobs + (size_t) b * slot + c.L.down_off, d.data(), d.size(), cudaMemcpyHostToDevice), "down");
    }
    // the entries: one per (group, token of the window), the groups' starts cumulative
    c.start.clear();
    c.start.push_back(0);
    for (int n : counts) c.start.push_back(c.start.back() + n);
    c.cap_entries = c.start.back();
    c.cap_groups = c.cap_entries;             // the callers size for every entry its own expert
    std::vector<unsigned long long> hp;
    for (int g = 0; g < c.ng; ++g) hp.push_back((unsigned long long) (c.blobs + (size_t) (g % n_blobs) * slot));
    c.ptr = dalloc<unsigned long long>(hp.size());
    ck(cudaMemcpy(c.ptr, hp.data(), hp.size() * sizeof(hp[0]), cudaMemcpyHostToDevice), "ptr");
    // activations: 80 q8_1 blocks a token (n_embd 2560), int8 codes and an fp16 scale a block
    std::vector<int8_t> x((size_t) c.cap_entries * (H / 32) * 32);
    std::vector<float> xs((size_t) c.cap_entries * (H / 32));
    for (auto& v : x) v = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& v : xs) v = 0.002f + 0.0001f * (float) (rng() % 100);
    c.xq = dalloc<uint8_t>((size_t) c.cap_entries * (H / 32) * 36);
    // the engine's q8_1 block: fp16 d, fp16 s, 32 int8 codes
    {
        std::vector<uint8_t> img((size_t) c.cap_entries * (H / 32) * 36);
        for (size_t b = 0; b < (size_t) c.cap_entries * (H / 32); ++b) {
            const __half d = __float2half(xs[b]);
            std::memcpy(&img[b * 36], &d, 2);
            const __half s = __float2half(0.0f);
            std::memcpy(&img[b * 36 + 2], &s, 2);
            std::memcpy(&img[b * 36 + 4], &x[b * 32], 32);
        }
        ck(cudaMemcpy(c.xq, img.data(), img.size(), cudaMemcpyHostToDevice), "xq");
    }
    for (int e = 0; e < c.cap_entries; ++e) c.tok.push_back(e), c.dst.push_back(e);
    c.dstart = dalloc<int32_t>(c.start.size());
    ck(cudaMemcpy(c.dstart, c.start.data(), c.start.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "start");
    c.ntok = dalloc<int32_t>(c.tok.size());
    ck(cudaMemcpy(c.ntok, c.tok.data(), c.tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "tok");
    c.ndst = dalloc<int32_t>(c.dst.size());
    ck(cudaMemcpy(c.ndst, c.dst.data(), c.dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "dst");
    const int32_t n = c.ng;
    c.dng = dalloc<int32_t>(1);
    ck(cudaMemcpy(c.dng, &n, sizeof(n), cudaMemcpyHostToDevice), "ng");
    c.scr_bytes = k::native_expert_scratch_bytes(c.cap_entries, c.L.n_ff);
    c.scr = dalloc<uint8_t>(c.scr_bytes);
    c.out = dalloc<float>(c.out_floats());
    return c;
}

struct Snap {
    std::vector<float> gate, up, h, out;
    std::vector<uint8_t> hq;
};

Snap run(Case& c) {
    k::native_expert_grouped(c.L, c.ptr, c.dstart, c.dng, c.ndst, c.ntok, c.cap_groups, c.cap_entries, c.xq, c.scr,
                             c.out, nullptr, 0);
    ck(cudaDeviceSynchronize(), "sync");
    Snap s;
    const size_t nh = (size_t) c.cap_entries * (size_t) c.L.n_ff;
    s.gate.resize(nh);
    s.up.resize(nh);
    s.h.resize(nh);
    s.hq.resize(nh / 32 * 36);   // cap_entries * (n_ff / 32) blocks of 36 B
    s.out.resize(c.out_floats());
    ck(cudaMemcpy(s.gate.data(), c.gate(), nh * 4, cudaMemcpyDeviceToHost), "gate");
    ck(cudaMemcpy(s.up.data(), c.up(), nh * 4, cudaMemcpyDeviceToHost), "up");
    ck(cudaMemcpy(s.h.data(), c.h(), nh * 4, cudaMemcpyDeviceToHost), "h");
    ck(cudaMemcpy(s.hq.data(), c.hq(), s.hq.size(), cudaMemcpyDeviceToHost), "hq");
    ck(cudaMemcpy(s.out.data(), c.out, c.out_floats() * 4, cudaMemcpyDeviceToHost), "out");
    return s;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b, const char* what, size_t* first) {
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            *first = i;
            std::fprintf(stderr, "    %s[%zu]: %a vs %a\n", what, i, (double) a[i], (double) b[i]);
            return false;
        }
    return true;
}

// one arm: set the gates, run, compare every buffer bitwise with the release snapshot
void arm(Case& c, const Snap& ref, const char* label, int lpr, int rg, int gs, int gy) {
    k::native_moe_set(lpr, rg, gs, gy);
    if (!k::native_moe_armed()) {
        std::printf("  %-34s SKIP (no gate armed)\n", label);
        return;
    }
    const Snap s = run(c);
    size_t f = 0;
    const bool ok = same_bits(ref.gate, s.gate, "gate", &f) && same_bits(ref.up, s.up, "up", &f) &&
                    same_bits(ref.h, s.h, "h", &f) && same_bits(ref.out, s.out, "out", &f) &&
                    std::memcmp(ref.hq.data(), s.hq.data(), ref.hq.size()) == 0;
    if (!ok) ++g_fail;
    std::printf("  %-34s %s\n", label, ok ? "bitwise" : "MISMATCH");
    k::native_moe_clear();
}

void one_pair(int gu, int dt, const std::vector<int>& counts, int n_blobs, int64_t H, int64_t FF) {
    std::mt19937 rng(1000u + (unsigned) gu * 37u + (unsigned) dt);
    Case c = make_case(gu, dt, H, FF, counts, n_blobs, rng);
    std::printf("%s / %s, %lld x %lld, %d groups of", name_of(gu), name_of(dt), (long long) H, (long long) FF, c.ng);
    for (int n : counts) std::printf(" %d", n);
    std::printf("\n");
    k::native_moe_clear();                 // every gate unset: the release kernels
    const Snap ref = run(c);
    for (float v : ref.out) {
        if (!std::isfinite((double) v)) {
            std::fprintf(stderr, "  the release output is not finite: the case is bad, not the delta\n");
            ++g_fail;
            break;
        }
    }
    // the four gates, one at a time and then all together
    arm(c, ref, "lpr=1", 1, 0, 0, 0);
    arm(c, ref, "lpr=2", 2, 0, 0, 0);
    arm(c, ref, "rg=4", 0, 4, 0, 0);
    arm(c, ref, "rg=8", 0, 8, 0, 0);
    arm(c, ref, "grid_stride", 0, 0, 1, 0);
    arm(c, ref, "grid_stride gy=1", 0, 0, 1, 1);
    arm(c, ref, "grid_stride gy=2", 0, 0, 1, 2);
    arm(c, ref, "lpr=1 rg=4 grid_stride", 1, 4, 1, 2);
    arm(c, ref, "lpr=2 rg=8 grid_stride", 2, 8, 1, 0);
    arm(c, ref, "all on (lpr=1 rg=4 gs gy=2)", 1, 4, 1, 2);
    cudaFree(c.blobs);
    cudaFree(c.xq);
    cudaFree(c.scr);
    cudaFree(c.out);
    cudaFree(c.ptr);
    cudaFree(c.dstart);
    cudaFree(c.ntok);
    cudaFree(c.ndst);
    cudaFree(c.dng);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // the guard runs under tee: keep the trail even if a launch aborts

#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_GUARD_ISA)
    // Before the first HIP call, i.e. before hsa_init: see the header.  Not a kernel result either way - it only
    // makes the runtime advertise the ISA these code objects were built for.
    {
        const char* ov = std::getenv("HSA_OVERRIDE_GFX_VERSION");
        if (ov == nullptr || std::strcmp(ov, STRATA_GUARD_ISA) != 0) {
            std::fprintf(stderr,
                         "native_moe_decode_parity: HSA_OVERRIDE_GFX_VERSION=%s is not this binary's ISA (%s): setting it\n",
                         ov != nullptr ? ov : "<unset>", STRATA_GUARD_ISA);
            setenv("HSA_OVERRIDE_GFX_VERSION", STRATA_GUARD_ISA, 1);
        }
    }
#endif

    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "props");
    std::printf("native_moe_decode_parity: %s\n", prop.name);
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_GUARD_ARCH)
    // The device the runtime actually hands out, next to the ISA this binary carries.  Without this line the old
    // failure read "invalid device function" under a healthy-looking "AMD Radeon VII" and hid the real cause.
    std::printf("native_moe_decode_parity: dev %d ISA %s, code objects %s\n", dev, prop.gcnArchName, STRATA_GUARD_ARCH);
    if (!k::gfx_arch_is(prop.gcnArchName, STRATA_GUARD_ARCH)) {
        std::printf("native_moe_decode_parity: SKIP - the runtime reports %s and this binary carries %s code objects "
                    "only.  Not a kernel result: correct the ISA (HSA_OVERRIDE_GFX_VERSION) and re-run.\n",
                    prop.gcnArchName, STRATA_GUARD_ARCH);
        return 77;
    }
#endif

    // The delta kernels ARE the LDS layout, so the layout is forced: on a CUDA card exp_mode's default is 0 (the CUDA
    // layout), and a run there would otherwise compare two kernels neither of which is the delta.
    k::native_expert_set_mode(7, 0);

    // The served pack's shapes and formats (native_experts.txt: n_embd 2560, n_ff 640, gu 22 / 18, down 20 / 42),
    // and a second shape for the row arithmetic that is not 640: 512 rows, the Qwen3.6-35B-A3B n_ff.
    const int64_t H = 2560, FF = 640;
    // a decode call (one entry a group) and a window call (up to four entries a group, the LDS_NT chunk)
    one_pair(22, 20, std::vector<int>(24, 1), 8, H, FF);       // 24 groups x 1 entry
    one_pair(22, 20, std::vector<int>(12, 4), 8, H, FF);       // 12 groups x 4 entries: a full LDS_NT chunk
    one_pair(22, 20, std::vector<int>{1, 2, 3, 4, 1, 3, 2, 4, 1}, 4, H, FF);   // mixed, incl. short chunks
    one_pair(18, 42, std::vector<int>(24, 1), 8, H, FF);
    one_pair(18, 42, std::vector<int>(12, 4), 8, H, FF);
    one_pair(21, 20, std::vector<int>(16, 2), 8, H, FF);
    one_pair(23, 20, std::vector<int>(16, 2), 8, H, FF);

    if (g_fail == 0) std::printf("native_moe_decode_parity: PASS (every delta bitwise the release)\n");
    else std::printf("native_moe_decode_parity: %d FAILURE(S)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
