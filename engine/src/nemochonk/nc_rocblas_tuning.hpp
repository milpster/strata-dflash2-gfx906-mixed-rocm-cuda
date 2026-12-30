// engine/src/nemochonk/nc_rocblas_tuning.hpp - opt-in rocBLAS solution table for the NemoChonk prompt GEMMs (AMD builds only).
//
// Why this goes through rocBLAS and not through the cublasGemmEx call it sits in front of: a solution index cannot be named
// through the cuBLAS-shaped call. On AMD the shim maps cublasGemmEx to hipblasGemmEx (engine/include/strata/hip_compat/cublas_v2.h),
// whose last argument is hipblasGemmAlgo_t, and that enum holds one value, HIPBLAS_GEMM_DEFAULT, documented as
// "enumerator rocblas_gemm_algo_standard" (/opt/rocm-6.1.0/include/hipblas/hipblas.h:578-581). The index is reachable only
// through rocblas_gemm_ex() with rocblas_gemm_algo_solution_index: "if algo is rocblas_gemm_algo_solution_index, this controls
// which solution is used" (/opt/rocm-6.1.0/include/rocblas/internal/rocblas-functions.h:16857-16859). The main engine does
// exactly that for its FP16-out prompt product (src/prefill/gemm.cu:536-565, try_rocblas_f16o) from the table parsed by
// src/prefill/rocblas_tuning.hpp. So a table cannot be used from cublasGemmEx; the tuned call is a second call beside it, and
// the cublasGemmEx call stays as it is for every shape the table does not tune.
//
// The main engine's table does not carry over: its rows are keyed on its own f16o product and its float-output stride, and a
// rocBLAS solution index is valid for one architecture, one rocBLAS build, one datatype pair and one exact shape. This is a
// table of its own, with its own switch. One header line, then one row per measured call:
//
//   STRATA_NC_ROCBLAS_TUNING_V1 <arch> <rocblas_get_version_string()> <rocblas library this process loaded>
//   <dtype> <m> <n> <k> <lda> <ldb> <ldc> <solution|default>
//
// dtype names the call's types, compute being FP32 in every case: f32 (f32 in and out), bf16, bf16_f32 (bf16 operands, FP32
// out), f16 and f16_f32 (f16 operands, FP32 out). m and n are the rows and columns of C and k is the reduction length, as
// the call site passes them; lda/ldb/ldc are that call's leading dimensions as handed to rocBLAS (row-major W, A and C give
// lda = ldb = k and ldc = n). So a row matches one call and no other. The solution is a rocBLAS solution index, or
// the word default where rocBLAS's own pick measured best at that shape; a default row records that measurement only, since
// the key match is exact and there is no bucket to bound.
//
// The library field is the fourth header value: the rocBLAS shared object whose solution numbering the rows were measured
// against, as the paths compare after weakly_canonical (so "/opt/rocm-6.1.0/lib/librocblas.so.4" and the gfx906 xnack build
// under /home/srcds/rocm-gfx906-xnack/lib are two different tables even when both report the same version string). The
// loader reads this process's own mapping from /proc/self/maps and refuses the whole file when the two differ, or when this
// process cannot name its library at all (a table is only ever applied to the library it was made on).
//
// STRATA_NC_ROCBLAS_TUNING names the table: a file, or a directory holding <arch>-rocblas-<version>-nemochonk-v1.txt.
// Unset (the default) means off, and every call is the call it is today.
//
// Threading: one rocBLAS handle, one table and one refusal cache per device, guarded by that device's mutex. Tuned launches
// on a device are therefore serialised, which is what a shared rocBLAS handle requires; the engine runs one stream per
// device, so no call is delayed by this.
#pragma once

#include <cstddef>

namespace strata::nemochonk::nc_tuning {

enum class DType { f32 = 0, bf16 = 1, bf16_f32 = 2, f16 = 3, f16_f32 = 4 };

/// C, row-major [M, N], filled through the table's solution for this exact key (dtype, M, N, K, lda, ldb, ldc). The call
/// made here is column-major with transA transpose: op(W) is N x K and op(A) is K x M, so C^T[N, M] = W[N, K] * A[K, M],
/// FP32 compute, beta 0 - the same product the caller's cublasGemmEx computes, written the other way round. M and N are the
/// rows and columns of C and K is the reduction length, exactly as the caller passes them; rocBLAS receives them swapped,
/// (m = N, n = M, k = K). False means the switch is off, the table has no tuned row for the key, or rocBLAS refused the
/// launch; the caller then runs its usual cublasGemmEx, which is what every call runs when the switch is unset.
inline bool launch(DType dtype, const void* W, const void* A, void* C, int M, int N, int K, int lda, int ldb, int ldc,
                   void* stream);

}  // namespace strata::nemochonk::nc_tuning

#if defined(STRATA_USE_HIP)

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

// The STRATA_NC_ATOMICS_PIN switch and its shim live beside the cuBLAS shim, because the engine's own handle is pinned
// through the same call. Including it here makes that dependency explicit instead of relying on the caller's order.
#include "strata/hip_compat/cublas_v2.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <tuple>
#include <vector>

namespace strata::nemochonk::nc_tuning::detail {

struct Row {
    DType dtype = DType::f32;
    int m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldc = 0;
    bool tuned = false;
    int solution = 0;
};

inline std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

/// Both sides of the library comparison pass through this, so "./lib/librocblas.so.4" and the absolute path agree.
inline std::string canonical_path(const std::string& path) {
    std::error_code ec;
    const auto canonical = std::filesystem::weakly_canonical(std::filesystem::path(path), ec);
    return ec ? std::filesystem::path(path).lexically_normal().string() : canonical.string();
}

/// The rocBLAS shared object this process has loaded, as /proc/self/maps names it, or empty where that cannot be read
/// (no /proc, or rocBLAS linked statically). No dlfcn and no extra link dependency: one small text scan, once per device.
inline std::string loaded_library_path() {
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
        return canonical_path(path);
    }
    return {};
#else
    return {};
#endif
}

inline bool parse_dtype(const std::string& text, DType& value) {
    if (text == "f32") { value = DType::f32; return true; }
    if (text == "bf16") { value = DType::bf16; return true; }
    if (text == "bf16_f32") { value = DType::bf16_f32; return true; }
    if (text == "f16") { value = DType::f16; return true; }
    if (text == "f16_f32") { value = DType::f16_f32; return true; }
    return false;
}

/// The exact key, and only that: no nearest-shape search, so a table cannot move a shape nobody measured.
inline const Row* find_row(const std::vector<Row>& rows, DType dtype, int m, int n, int k, int lda, int ldb, int ldc) {
    for (const Row& row : rows) {
        if (row.dtype == dtype && row.m == m && row.n == n && row.k == k && row.lda == lda && row.ldb == ldb &&
            row.ldc == ldc) {
            return &row;
        }
    }
    return nullptr;
}

inline bool load_table(const std::string& path, const std::string& expected_arch, const std::string& expected_version,
                       const std::string& expected_library, std::vector<Row>& rows, std::string& err) {
    std::ifstream input(path);
    if (!input) {
        err = "cannot open rocBLAS tuning file";
        return false;
    }
    bool saw_header = false;
    std::string line;
    size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (const auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
        if (trim(line).empty()) continue;
        std::istringstream row(line);
        if (!saw_header) {
            std::string magic, arch, version, library;
            if (!(row >> magic >> arch >> version) || magic != "STRATA_NC_ROCBLAS_TUNING_V1") {
                err = "invalid NemoChonk rocBLAS tuning header at line " + std::to_string(line_number);
                return false;
            }
            std::getline(row, library);
            library = trim(library);
            if (library.empty()) {
                err = "NemoChonk rocBLAS tuning header names no rocBLAS library at line " + std::to_string(line_number);
                return false;
            }
            if (arch != expected_arch) {
                err = "NemoChonk rocBLAS tuning architecture mismatch: file=" + arch + " runtime=" + expected_arch;
                return false;
            }
            if (version != expected_version) {
                err = "NemoChonk rocBLAS version mismatch: file=" + version + " runtime=" + expected_version;
                return false;
            }
            if (expected_library.empty()) {
                err = "this process cannot name the rocBLAS library it loaded, so the table of " + library + " is refused";
                return false;
            }
            if (canonical_path(library) != expected_library) {
                err = "NemoChonk rocBLAS library mismatch: file=" + library + " runtime=" + expected_library;
                return false;
            }
            saw_header = true;
            continue;
        }
        std::string dtype, solution, extra;
        Row parsed;
        if (!(row >> dtype >> parsed.m >> parsed.n >> parsed.k >> parsed.lda >> parsed.ldb >> parsed.ldc >> solution) ||
            (row >> extra) || !parse_dtype(dtype, parsed.dtype) || parsed.m <= 0 || parsed.n <= 0 || parsed.k <= 0 ||
            parsed.lda <= 0 || parsed.ldb <= 0 || parsed.ldc <= 0) {
            err = "invalid NemoChonk rocBLAS tuning row at line " + std::to_string(line_number);
            return false;
        }
        if (solution != "default") {
            char* end = nullptr;
            const long value = std::strtol(solution.c_str(), &end, 10);
            if (!end || *end || value < INT_MIN || value > INT_MAX) {
                err = "invalid rocBLAS solution index at line " + std::to_string(line_number);
                return false;
            }
            parsed.tuned = true;
            parsed.solution = (int) value;
        }
        for (const Row& existing : rows) {
            if (existing.dtype == parsed.dtype && existing.m == parsed.m && existing.n == parsed.n &&
                existing.k == parsed.k && existing.lda == parsed.lda && existing.ldb == parsed.ldb &&
                existing.ldc == parsed.ldc) {
                err = "duplicate NemoChonk rocBLAS tuning key at line " + std::to_string(line_number);
                return false;
            }
        }
        rows.push_back(parsed);
    }
    if (!saw_header) {
        err = "NemoChonk rocBLAS tuning file has no header";
        return false;
    }
    return true;
}

using Key = std::tuple<int, int, int, int, int, int, int>;   // dtype, M, N, K, lda, ldb, ldc

struct Pick {
    bool tuned = false;
    int solution = 0;
    int refusals = 0;
    bool verified = false;   // a tuned index that passed the launch-free check
};

struct State {
    bool loaded = false;
    bool usable = false;
    bool warmed = false;
    rocblas_handle handle = nullptr;
    std::mutex mutex;   // guards every field below, and the handle's use
    std::vector<Row> rows;
    std::map<Key, Pick> cache;
    unsigned long long tuned_launches = 0;
    unsigned long long fallbacks = 0;
};

inline rocblas_datatype operand_type_of(DType dtype) {
    switch (dtype) {
    case DType::bf16:
    case DType::bf16_f32: return rocblas_datatype_bf16_r;
    case DType::f16:
    case DType::f16_f32: return rocblas_datatype_f16_r;
    default: return rocblas_datatype_f32_r;
    }
}

inline rocblas_datatype output_type_of(DType dtype) {
    switch (dtype) {
    case DType::bf16: return rocblas_datatype_bf16_r;
    case DType::f16: return rocblas_datatype_f16_r;
    default: return rocblas_datatype_f32_r;
    }
}

/// rocBLAS opens its kernel library on the first product through a handle; a solution-index call before that fails
/// (rocblas_status_internal_error) although the index is valid. One tiny default product opens it, on the caller's stream
/// and synchronised there (src/prefill/gemm.cu:513-524). Three operands of 64x64 halves plus the C region of 64x128 halves
/// (ldc 128): 4 * 64 * 64 * 2 bytes, never the 3 the two inputs alone would need.
inline void warm_up(rocblas_handle handle, hipStream_t stream) {
    uint16_t* tiny = nullptr;
    if (hipMalloc(&tiny, 4 * 64 * 64 * 2) != hipSuccess) return;
    (void) hipMemset(tiny, 0, 4 * 64 * 64 * 2);
    const float one = 1.0f, zero = 0.0f;
    (void) rocblas_set_stream(handle, stream);
    (void) rocblas_gemm_ex(handle, rocblas_operation_transpose, rocblas_operation_none, 64, 64, 64, &one, tiny,
                           rocblas_datatype_f16_r, 64, tiny + 64 * 64, rocblas_datatype_f16_r, 64, &zero,
                           tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 128, tiny + 2 * 64 * 64, rocblas_datatype_f16_r,
                           128, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (stream == nullptr) {
        (void) hipDeviceSynchronize();
    } else {
        (void) hipStreamSynchronize(stream);
    }
    (void) hipFree(tiny);
}

inline constexpr int kMaxDevices = 32;

/// A handle for the launch-free solution check, independent of the table. Created and warmed on first use and never freed: a
/// static's destructor would run after the HIP runtime has torn down. Its own handle exists because the table's is only made
/// when STRATA_NC_ROCBLAS_TUNING is set, and the check must work without a table.
inline rocblas_handle probe_handle(int device, hipStream_t stream) {
    struct Probe {
        rocblas_handle handle = nullptr;
        bool tried = false;
    };
    static Probe* probes = new Probe[kMaxDevices];
    Probe& probe = probes[device];
    if (!probe.tried) {
        probe.tried = true;
        // No atomics pin here: the only call this handle makes launches nothing (flags 0x8), so it cannot accumulate.
        if (rocblas_create_handle(&probe.handle) == rocblas_status_success) {
            warm_up(probe.handle, stream);
        } else {
            probe.handle = nullptr;
        }
    }
    return probe.handle;
}

/// One table and one rocBLAS handle per device: the engine runs several cards in a step, and a handle belongs to the device
/// it was made on. The array is deliberately heap-allocated and never freed, for the same reason as the probe's.
inline State* device_states() {
    static State* states = new State[kMaxDevices];
    return states;
}

/// Loads this device's table once (the caller holds no lock yet). Refusals are cached, so a table that does not fit this
/// pair costs one message and then the default kernels for the whole run.
inline State& state(int device, hipStream_t stream) {
    State& shared = device_states()[device];
    std::lock_guard<std::mutex> lock(shared.mutex);
    if (shared.loaded) {
        if (shared.usable && !shared.warmed) {
            warm_up(shared.handle, stream);
            shared.warmed = true;
        }
        return shared;
    }
    shared.loaded = true;
    const char* path = std::getenv("STRATA_NC_ROCBLAS_TUNING");
    if (path == nullptr || *path == '\0') return shared;
    if (rocblas_create_handle(&shared.handle) != rocblas_status_success) {
        std::fprintf(stderr, "[nc] device %d: rocBLAS handle creation failed; STRATA_NC_ROCBLAS_TUNING is not used\n",
                     device);
        shared.handle = nullptr;
        return shared;
    }
    // STRATA_NC_ATOMICS_PIN: this handle is the second one the engine owns and it calls rocblas_gemm_ex directly, so
    // the pin has to be repeated here or the table arm re-introduces rocBLAS's default atomics. Tuned rows name a
    // solution and are unaffected; an untuned row falls through to the caller's cublasGemmEx, pinned there.
    if (nc_atomics_pin_enabled()) rocblas_set_atomics_mode(shared.handle, rocblas_atomics_not_allowed);
    char version[128] = {0};
    if (rocblas_get_version_string(version, sizeof version) != rocblas_status_success) {
        std::fprintf(stderr, "[nc] device %d: rocBLAS version query failed; STRATA_NC_ROCBLAS_TUNING is not used\n",
                     device);
        return shared;
    }
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "[nc] device %d: HIP device query failed; STRATA_NC_ROCBLAS_TUNING is not used\n", device);
        return shared;
    }
    std::string arch(properties.gcnArchName);
    if (const auto suffix = arch.find(':'); suffix != std::string::npos) arch.resize(suffix);
    std::filesystem::path file(path);
    std::error_code ec;
    if (std::filesystem::is_directory(file, ec)) {
        std::string tag(version);
        while (!tag.empty() && tag.back() == '.') tag.pop_back();
        file /= arch + "-rocblas-" + tag + "-nemochonk-v1.txt";
    }
    std::string error;
    if (!load_table(file.string(), arch, version, loaded_library_path(), shared.rows, error)) {
        std::fprintf(stderr, "[nc] device %d: %s (%s); rocBLAS's default kernels run\n", device, error.c_str(),
                     file.string().c_str());
        shared.rows.clear();
        return shared;
    }
    warm_up(shared.handle, stream);
    shared.warmed = true;
    shared.usable = true;
    size_t tuned_rows = 0;
    for (const Row& row : shared.rows) tuned_rows += row.tuned ? 1 : 0;
    std::fprintf(stderr, "[nc] rocBLAS tuning enabled on device %d (%zu rows, %zu with a solution, %s, rocBLAS %s)\n",
                 device, shared.rows.size(), tuned_rows, arch.c_str(), version);
    return shared;
}

}  // namespace strata::nemochonk::nc_tuning::detail

namespace strata::nemochonk::nc_tuning {

// Defined below: the launch-free "can rocBLAS solve this exact problem with this index" question (flags 0x8).
inline bool solution_solves(DType dtype, const void* W, const void* A, void* C, int M, int N, int K, int lda, int ldb,
                            int ldc, int solution, void* stream);

inline bool launch(DType dtype, const void* W, const void* A, void* C, int M, int N, int K, int lda, int ldb, int ldc,
                   void* stream) {
    if (M <= 0 || N <= 0 || K <= 0 || lda <= 0 || ldb <= 0 || ldc <= 0) return false;
    const hipStream_t hip_stream = static_cast<hipStream_t>(stream);
    // rocBLAS may allocate on the first use of a solution, and a table load itself allocates and synchronises: none of that
    // may happen inside a graph capture, so the capture test comes before any state is touched. The caller's cublasGemmEx
    // then keeps exactly the node the capture has today.
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(hip_stream, &capture) == hipSuccess && capture != hipStreamCaptureStatusNone) return false;
    if (std::getenv("STRATA_NC_ROCBLAS_TUNING") == nullptr) return false;   // off by default: no handle, no table, no launch
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= detail::kMaxDevices) return false;
    detail::State& s = detail::state(device, hip_stream);

    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.usable || s.handle == nullptr || s.rows.empty()) return false;
    rocblas_set_stream(s.handle, hip_stream);

    const detail::Key key{(int) dtype, M, N, K, lda, ldb, ldc};
    auto it = s.cache.find(key);
    if (it == s.cache.end()) {
        detail::Pick pick;
        if (const detail::Row* row = detail::find_row(s.rows, dtype, M, N, K, lda, ldb, ldc); row != nullptr) {
            pick.tuned = row->tuned;
            pick.solution = row->solution;
        }
        if (std::getenv("STRATA_NC_ROCBLAS_VERBOSE") != nullptr) {
            if (pick.tuned) {
                std::fprintf(stderr, "[nc] rocBLAS solution %d for M=%d N=%d K=%d lda=%d ldb=%d ldc=%d\n", pick.solution,
                             M, N, K, lda, ldb, ldc);
            } else {
                std::fprintf(stderr, "[nc] rocBLAS default kernel; no tuned row for M=%d N=%d K=%d lda=%d ldb=%d ldc=%d\n",
                             M, N, K, lda, ldb, ldc);
            }
        }
        it = s.cache.emplace(key, pick).first;
    }
    if (!it->second.tuned) return false;
    // A tuned index is asked, once per shape, whether it can solve this exact problem, with no kernel launched. Renaming a
    // number the offline decode produced into a table is not enough: the public index space is not source-verified here,
    // and a neighbouring HHS index can be a different tile, which silently halves the rate instead of failing.
    if (!it->second.verified) {
        if (!solution_solves(dtype, W, A, C, M, N, K, lda, ldb, ldc, it->second.solution, stream)) {
            std::fprintf(stderr, "[nc] rocBLAS solution %d does not solve M=%d N=%d K=%d lda=%d ldb=%d ldc=%d; the "
                                 "default kernel runs for this shape\n",
                         it->second.solution, M, N, K, lda, ldb, ldc);
            it->second.tuned = false;
            return false;
        }
        it->second.verified = true;
    }

    const float one = 1.0f, zero = 0.0f;
    const rocblas_datatype ab_type = detail::operand_type_of(dtype);
    const rocblas_datatype c_type = detail::output_type_of(dtype);
    const rocblas_status status =
        rocblas_gemm_ex(s.handle, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W, ab_type, lda, A,
                        ab_type, ldb, &zero, C, c_type, ldc, C, c_type, ldc, rocblas_datatype_f32_r,
                        rocblas_gemm_algo_solution_index, it->second.solution, 0);
    if (status == rocblas_status_success) {
        ++s.tuned_launches;
        return true;
    }
    // A refusal writes nothing, so the caller's cublasGemmEx still runs. The first refusal can be rocBLAS still setting up
    // for the kernel; a solution refused three times is dropped for this shape (as in src/prefill/gemm.cu:568-580).
    ++s.fallbacks;
    if (++it->second.refusals >= 3) {
        std::fprintf(stderr, "[nc] rocBLAS solution %d refused (status %d) three times for M=%d N=%d K=%d lda=%d ldb=%d "
                             "ldc=%d; the default kernel runs for this shape\n",
                     it->second.solution, (int) status, M, N, K, lda, ldb, ldc);
        it->second.tuned = false;
    } else if (std::getenv("STRATA_NC_ROCBLAS_VERBOSE") != nullptr) {
        std::fprintf(stderr, "[nc] rocBLAS solution %d refused (status %d) for M=%d N=%d K=%d lda=%d ldb=%d ldc=%d; the "
                             "default kernel this time\n",
                     it->second.solution, (int) status, M, N, K, lda, ldb, ldc);
    }
    return false;
}

/// Whether rocBLAS can solve exactly this problem with this solution index, with no kernel launched and no table involved.
/// rocblas_gemm_flags_check_solution_index (0x8, rocblas-types.h:303) makes runContractionProblem skip the launch and return
/// success only when the named solution's canSolve() holds. The answer is cached per (dtype, shape) and index, because the
/// engine asks the same question on every chunk. This is the verification the pinned-index route needs and the reason no
/// index is written into a table from the offline .dat decode alone: the public index space is not source-verified on this
/// box, so a pin is only ever trusted after this call agrees.
inline bool solution_solves(DType dtype, const void* W, const void* A, void* C, int M, int N, int K, int lda, int ldb,
                            int ldc, int solution, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0 || lda <= 0 || ldb <= 0 || ldc <= 0 || solution <= 0) return false;
    const hipStream_t hip_stream = static_cast<hipStream_t>(stream);
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(hip_stream, &capture) == hipSuccess && capture != hipStreamCaptureStatusNone) return false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= detail::kMaxDevices) return false;
    static std::map<std::tuple<int, int, int, int, int, int, int, int, int>, bool>* answers =
        new std::map<std::tuple<int, int, int, int, int, int, int, int, int>, bool>();
    const auto key = std::make_tuple((int) dtype, M, N, K, lda, ldb, ldc, solution, device);
    if (const auto it = answers->find(key); it != answers->end()) return it->second;
    const rocblas_handle handle = detail::probe_handle(device, hip_stream);
    bool verdict = false;
    if (handle != nullptr) {
        (void) rocblas_set_stream(handle, hip_stream);
        const float one = 1.0f, zero = 0.0f;
        const rocblas_datatype ab_type = detail::operand_type_of(dtype);
        const rocblas_datatype c_type = detail::output_type_of(dtype);
        verdict = rocblas_gemm_ex(handle, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one, W, ab_type,
                                  lda, A, ab_type, ldb, &zero, C, c_type, ldc, C, c_type, ldc,
                                  rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, solution,
                                  rocblas_gemm_flags_check_solution_index) == rocblas_status_success;
    }
    answers->emplace(key, verdict);
    return verdict;
}

}  // namespace strata::nemochonk::nc_tuning

#else

namespace strata::nemochonk::nc_tuning {

inline bool launch(DType, const void*, const void*, void*, int, int, int, int, int, int, void*) { return false; }

inline bool solution_solves(DType, const void*, const void*, void*, int, int, int, int, int, int, int, void*) {
    return false;
}

}  // namespace strata::nemochonk::nc_tuning

#endif  // STRATA_USE_HIP
