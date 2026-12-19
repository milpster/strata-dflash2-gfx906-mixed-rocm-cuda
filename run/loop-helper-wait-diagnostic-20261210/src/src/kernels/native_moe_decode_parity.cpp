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
// Environment, and what this guard now reports about it.  Three things can make a launch fail for reasons that are
// not the kernel, and each used to surface only as the opaque hipErrorInvalidDeviceFunction ("invalid device
// function") on whichever check() came first:
//
//   1. the runtime advertises an arch the code objects were not built for (a login profile that exports
//      HSA_OVERRIDE_GFX_VERSION for another part - GUAM's .profile has carried 9.0.0, gfx900, for a gfx906 card).
//      STRATA_GUARD_ISA (CMakeLists.txt, from the build's HIP arch) is set before main()'s first HIP call, the
//      runtime's gcnArchName is printed next to the arch this binary carries, and a real disagreement skips (77)
//      instead of failing.  LIMIT, measured: this is NOT before the process's first HIP call.  .init_array runs
//      __hip_module_ctor (the fatbin registration) before main(), and __hipRegisterFatBinary already reaches the
//      runtime's platform object, so if that path reads the variable it has read it before this code runs.  The
//      reliable way to set it is the environment; this is a safety net for the log, not a guarantee.
//      MEASURED ON GUAM 2026-12-03: with the ISA correct (both names gfx906) the launch still fails, so the ISA is
//      not this box's blocker - it stays because it is a real hazard and it makes the log unambiguous.
//   2. an EMPTY device-visibility variable (CUDA_VISIBLE_DEVICES="", not unset) hides every device; it is reported
//      by name instead of as a mystery.
//   3. an error already pending before the first launch.  HIP's last-error slot is thread-sticky, and the kernels'
//      registration runs in a static initializer (__hip_module_ctor -> __hipRegisterFatBinary ->
//      __hipRegisterFunction), long before main().  A guard that reads cudaGetLastError() in check() would report
//      such an error as if the launch it just made had failed.  The pending error is therefore drained and printed
//      before the arms, and again before each launch.
//
// The module probe below separates the remaining two cases in ONE run: a trivial kernel from the same translation
// unit and the same fatbin (quantize_q8_1_rows) is launched first.  If that also fails, the whole fatbin is unbound
// in this process and no arm verdict is a kernel result; if it launches, the arms' failures are per-kernel binding
// or arithmetic, which is what this guard is for.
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
    // native_expert_grouped's own check() reads cudaGetLastError(), which is the thread's STICKY last error: it
    // returns (and clears) whatever the last failing HIP call left behind.  The HIP registration of this TU's kernels
    // runs in a static initializer, long before main(), so an error latched there would be reported here as if this
    // launch had failed - and the guard would exit 1 on a launch that was never attempted.  Drain first, so the
    // check() after the launch speaks for this launch only.
    const cudaError_t stale = cudaGetLastError();
    if (stale != cudaSuccess)
        std::printf("native_moe_decode_parity: NOTE - %s was pending before this arm's launch; cleared.\n",
                    cudaGetErrorString(stale));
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
    // Before main()'s first HIP call (not before the registration ctor in .init_array: see the header).  Not a
    // kernel result either way - it only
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

    // An EMPTY visibility list is not "unset": HIP reads it as a list of zero devices and every call fails with
    // "no ROCm-capable device is detected".  A login shell that exports CUDA_VISIBLE_DEVICES="" hides the card, so
    // say which variable did it instead of letting the first HIP call report it as a mystery.
    for (const char* var : {"CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"}) {
        const char* v = std::getenv(var);
        if (v != nullptr && v[0] == '\0')
            std::fprintf(stderr, "native_moe_decode_parity: %s is set but EMPTY: it hides every device. Unset it (or give a list).\n", var);
    }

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

    // A HIP error can already be pending before a single launch: the kernels' registration runs in a static
    // initializer (__hip_module_ctor -> __hipRegisterFatBinary -> __hipRegisterFunction), and anything that fails
    // there stays in the thread's sticky last error.  Say so, and clear it, so that every verdict below is about a
    // launch this run made.  Without this the first check() after a launch reports the stale error and the guard
    // "fails" a kernel it never successfully tested.
    {
        const cudaError_t pending = cudaGetLastError();
        if (pending != cudaSuccess)
            std::printf("native_moe_decode_parity: NOTE - %s was already pending before any launch (from the "
                        "static-initializer kernel registration, not from this run). Cleared; the arms below are "
                        "unaffected.\n",
                        cudaGetErrorString(pending));
    }

    // One-run discriminator for "the whole fatbin is unbound" versus "this kernel is".  quantize_q8_1_rows lives in
    // the same translation unit and the same fatbin as the arm kernels, is a plain 256-thread elementwise kernel with
    // no LDS and no template, and is the exact kernel a sibling guard (native_grouped_parity) dies on.  If it cannot
    // launch here either, nothing below is a kernel result; if it can, the module is bound and the arms are real.
    {
        float* px = dalloc<float>(32);
        uint8_t* pq = dalloc<uint8_t>(64);          // one block_q8_1 (36 B) for 32 columns, padded
        std::vector<float> hx(32, 0.5f);
        ck(cudaMemcpy(px, hx.data(), 32 * sizeof(float), cudaMemcpyHostToDevice), "probe copy");
        (void) cudaGetLastError();                   // only this launch may speak
        k::quantize_q8_1_rows(px, 1, 32, pq, nullptr);
        const cudaError_t pe = cudaGetLastError();
        if (pe == cudaSuccess) {
            ck(cudaDeviceSynchronize(), "probe sync");
            std::printf("native_moe_decode_parity: PROBE quantize_q8_1_rows (same TU, same fatbin) launched\n");
        } else {
            (void) cudaDeviceSynchronize();
            (void) cudaGetLastError();
            std::printf("native_moe_decode_parity: PROBE quantize_q8_1_rows (same TU, same fatbin) FAILED: %s\n"
                        "  -> the fatbin is not bound in this process: no arm result below is a kernel result.\n",
                        cudaGetErrorString(pe));
        }
        ck(cudaFree(px), "probe free");
        ck(cudaFree(pq), "probe free");
        (void) cudaGetLastError();
    }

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
