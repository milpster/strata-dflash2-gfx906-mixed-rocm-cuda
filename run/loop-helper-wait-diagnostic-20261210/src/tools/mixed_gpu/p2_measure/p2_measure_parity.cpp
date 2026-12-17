// tools/mixed_gpu/p2_measure/p2_measure_parity.cpp - the byte-level correctness test for the
// Section 2 device prompt-output buffer (tools/mixed_gpu/sidecar/helper_main.cpp, the
// STRATA_HELPER_PROMPT_OUT_DEV switch at serve_prompt_core's head).
//
// THE DESIGN CORRECTION, recorded here because the tool's behaviour depends on it: the switch is
// getenv("STRATA_HELPER_PROMPT_OUT_DEV") read INSIDE the HELPER process, once per call.  A client
// cannot change another process's environment per call, and adding a protocol control message for
// it would be a new wire change the parked branch must not carry.  So this runs TWO helper
// processes - one spawned with the variable unset (the mapped path), one spawned with it set to
// "1" (the device path) - and replays the SAME request bytes to both.  The helper's computation is
// deterministic for identical inputs, so identical requests must produce identical reply bytes.
// Both arms receive STRATA_RPC_PROFILE=1, so the only difference between them is the one switch.
//
// What is sent, per arm: hello (geometry, layer 32 only, every stage-held bit clear), one fill of
// three experts of layer 32, then 18 kBeginP frames - claim row counts 0, 1, 255, 256, 257 and 270
// crossed with image formats 0 (q8_1), 1 (fp32) and 2 (Q8_K).  Row count 0 is a legal request whose
// pairs are ALL primary-resident, so the helper takes its empty-claim path (claim_of empty).
// The requests are built ONCE and replayed byte for byte, so both arms provably receive identical
// inputs.
//
// What is compared: the complete kRowsP payload the helper writes (RowsPResp + n_rows records of
// [pair index | n_embd floats]) - length AND every byte with memcmp - plus n_rows and the
// all_finite result of every row.  The on arm's stderr must carry "rpcprofile: prompt_buffer
// rows=" lines; the off arm's must carry none.  Any difference, or a failed counter check, exits
// non-zero.
//
// CPU-only at this process's side: it opens no device.  The two helper children own the device.
#include "p2_measure.hpp"

#include "strata/core/expert_helper_protocol.hpp"
#include "strata/core/finite_rows.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include "../cuda_prep/sha256.hpp"

#include "ggml.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace strata {
namespace tools {
namespace p2 {

namespace {

namespace eh = strata::core::expert_helper;

constexpr int64_t kParityH = kN;      // 2560
constexpr int64_t kParityFf = kFF;    // 640
constexpr int64_t kParityLayer = kLayerLo;   // 32: inside the helper's window
constexpr int64_t kParitySlots = 3;          // the three filled experts, one slot each
constexpr int64_t kParityCases = 18;
constexpr int64_t kConnectTimeoutMs = 60000;
constexpr int64_t kExitTimeoutMs = 30000;

struct Case {
    int32_t rows = 0;               // the claim row count the case exercises
    int32_t fmt = 0;                // image_format: 0 q8_1, 1 fp32, 2 Q8_K
    std::vector<uint8_t> payload;   // the complete kBeginP body, built ONCE
};

struct ArmRun {
    std::vector<std::vector<uint8_t>> frames;   // the complete kRowsP payload per case
    std::vector<int32_t> n_rows;
    std::vector<bool> finite;                   // every row of the reply is finite
    std::vector<std::string> sha;
};

uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// The deterministic image the request carries.  It is built once per case and replayed to both
// arms; the VALUES only need to be finite and varied, the parity claim is about the bytes.
void fill_image(std::vector<uint8_t>& img, int32_t fmt, int64_t n_sel) {
    uint32_t rng = 0x9e3779b9u;
    if (fmt == 0) {
        // q8_1 blocks: ggml_half d (set to 1.0), ggml_half s (0), 32 int8 lanes.
        img.assign((size_t) (n_sel * (kParityH / 32) * 36), 0);
        for (size_t r = 0; r < (size_t) n_sel; ++r) {
            for (int64_t b = 0; b < kParityH / 32; ++b) {
                uint8_t* blk = img.data() + (r * (size_t) (kParityH / 32) + (size_t) b) * 36;
                blk[0] = 0x00;   // 1.0h, little endian
                blk[1] = 0x3c;
                blk[2] = 0x00;
                blk[3] = 0x00;
                for (int j = 0; j < 32; ++j)
                    blk[4 + j] = (uint8_t) (lcg_next(rng) >> 24);
            }
        }
        return;
    }
    if (fmt == 1) {
        img.assign((size_t) (n_sel * kParityH) * sizeof(float), 0);
        float* f = (float*) (void*) img.data();
        for (size_t i = 0; i < (size_t) (n_sel * kParityH); ++i)
            f[i] = (float) ((int32_t) (lcg_next(rng) >> 16) % 2001 - 1000) * 0.001f;
        return;
    }
    // Q8_K blocks: float d, 256 int8 lanes, 16 int16 bsums (kept 0: the kernel does not need them
    // to be the true sums for this parity test, and 0 keeps every value finite).
    img.assign((size_t) (n_sel * (kParityH / 256) * 292), 0);
    for (size_t r = 0; r < (size_t) n_sel; ++r) {
        for (int64_t b = 0; b < kParityH / 256; ++b) {
            uint8_t* blk = img.data() + (r * (size_t) (kParityH / 256) + (size_t) b) * 292;
            const float d = 0.01f;
            std::memcpy(blk, &d, sizeof(d));
            for (int j = 0; j < 256; ++j)
                blk[4 + j] = (uint8_t) (lcg_next(rng) >> 24);
        }
    }
}

std::vector<Case> build_cases() {
    static const int32_t kRows[] = {0, 1, 255, 256, 257, 270};
    std::vector<Case> cases;
    cases.reserve((size_t) kParityCases);
    for (int32_t rows : kRows) {
        for (int32_t fmt = 0; fmt <= 2; ++fmt) {
            Case c;
            c.rows = rows;
            c.fmt = fmt;
            // A request must carry at least one pair (BeginPReq's own contract).  Row count 0 is
            // expressed by marking every pair's expert primary-resident: the helper then takes its
            // empty-claim path and answers RowsPResp with n_rows = 0.
            const int64_t n_pairs = rows == 0 ? 1 : rows;
            const int64_t n_sel = n_pairs;   // every pair gets its own token row
            const int64_t n_q8 = fmt == 1 ? n_sel * kParityH * 4
                              : fmt == 2 ? n_sel * (kParityH / 256) * 292
                                         : n_sel * (kParityH / 32) * 36;
            eh::BeginPReq req;
            req.layer = (int32_t) kParityLayer;
            req.n_sel_tok = (int32_t) n_sel;
            req.k = (int32_t) kK;
            req.n_pairs = (int32_t) n_pairs;
            req.n_q8 = (int32_t) n_q8;
            req.image_format = fmt;
            const size_t res_bytes = (size_t) ((n_sel * kNE + 7) / 8);
            std::vector<uint8_t> body(sizeof(req) + (size_t) n_pairs * 8 + res_bytes + (size_t) n_q8, 0);
            std::memcpy(body.data(), &req, sizeof(req));
            uint8_t* pairs = body.data() + sizeof(req);
            for (int64_t i = 0; i < n_pairs; ++i) {
                // Experts 0 and 1 of the filled set, both capped at kMaxRowsPerExpert (256).
                const int32_t e = i < 256 ? 0 : 1;
                const int32_t t = (int32_t) i;
                std::memcpy(pairs + i * 8, &t, sizeof(t));
                std::memcpy(pairs + i * 8 + 4, &e, sizeof(e));
            }
            uint8_t* primary = pairs + (size_t) n_pairs * 8;
            // The helper reads the primary bitmap by EXPERT (bit e of byte e>>3) - the engine packs
            // one bit per (token, expert) but every token shares the layer's residency, so the first
            // token's bits are the ones the helper consults.
            if (rows == 0) primary[0] |= 0x01u;   // expert 0 primary-resident -> no claims
            std::vector<uint8_t> img;
            fill_image(img, fmt, n_sel);
            std::memcpy(primary + res_bytes, img.data(), img.size());
            c.payload = std::move(body);
            cases.push_back(std::move(c));
        }
    }
    return cases;
}

int count_prompt_buffer_lines(const std::string& path) {
    std::ifstream f(path);
    int n = 0;
    std::string line;
    while (std::getline(f, line))
        if (line.find("rpcprofile: prompt_buffer rows=") != std::string::npos) ++n;
    return n;
}

bool spawn_helper(const std::string& helper, const std::string& sock, const std::string& pack,
                  const std::string& experts, int64_t device, int64_t reserve_mib,
                  const std::string& stderr_path, bool prompt_buffer_on, pid_t& pid,
                  std::string& err) {
    if (helper.empty()) return err = "no --helper binary", false;
    // The helper binds its own path and refuses an existing file.
    ::unlink(sock.c_str());
    std::vector<std::string> argv_s = {helper, "--pack", pack, "--socket", sock,
                                       "--slots", std::to_string(kParitySlots),
                                       "--device", std::to_string(device),
                                       "--reserve-mib", std::to_string(reserve_mib)};
    if (!experts.empty()) {
        argv_s.push_back("--experts");
        argv_s.push_back(experts);
    }
    std::vector<char*> argv;
    argv.reserve(argv_s.size() + 1);
    for (auto& s : argv_s) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);
    // The only difference between the arms: STRATA_HELPER_PROMPT_OUT_DEV.  STRATA_RPC_PROFILE is
    // set identically on BOTH.
    std::vector<std::string> env_s;
    for (char** e = environ; *e != nullptr; ++e) {
        const std::string s = *e;
        if (s.rfind("STRATA_RPC_PROFILE=", 0) == 0) continue;
        if (s.rfind("STRATA_HELPER_PROMPT_OUT_DEV=", 0) == 0) continue;
        env_s.push_back(s);
    }
    env_s.push_back("STRATA_RPC_PROFILE=1");
    if (prompt_buffer_on) env_s.push_back("STRATA_HELPER_PROMPT_OUT_DEV=1");
    std::vector<char*> envp;
    envp.reserve(env_s.size() + 1);
    for (auto& s : env_s) envp.push_back(const_cast<char*>(s.c_str()));
    envp.push_back(nullptr);
    const pid_t child = ::fork();
    if (child < 0) return err = std::string("fork: ") + std::strerror(errno), false;
    if (child == 0) {
        const int fd = ::open(stderr_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (fd >= 0) {
            ::dup2(fd, 1);
            ::dup2(fd, 2);
            if (fd > 2) ::close(fd);
        }
        ::execve(helper.c_str(), argv.data(), envp.data());
        ::_exit(127);
    }
    pid = child;
    return true;
}

bool wait_helper_exit(pid_t pid, std::string& err) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kExitTimeoutMs);
    for (;;) {
        int st = 0;
        const pid_t r = ::waitpid(pid, &st, WNOHANG);
        if (r == pid) {
            if (WIFEXITED(st) && WEXITSTATUS(st) == 0) return true;
            err = "helper exited with status " + std::to_string(WIFEXITED(st) ? WEXITSTATUS(st) : -1);
            return false;
        }
        if (std::chrono::steady_clock::now() > deadline) {
            ::kill(pid, SIGTERM);
            ::waitpid(pid, &st, 0);
            err = "helper did not exit after kBye";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

int connect_retry(const std::string& sock, pid_t pid, eh::Socket& out, std::string& err) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kConnectTimeoutMs);
    for (;;) {
        eh::Socket s;
        if (s.connect(sock, 500) == eh::kOk) {
            out.adopt(s.fd());
            s.release();
            return eh::kOk;
        }
        int st = 0;
        if (::waitpid(pid, &st, WNOHANG) == pid) {
            err = "helper exited before binding " + sock;
            return eh::kErrConnect;
        }
        if (std::chrono::steady_clock::now() > deadline) {
            err = "helper did not bind " + sock + " within " + std::to_string(kConnectTimeoutMs) + " ms";
            return eh::kErrConnect;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

int run_arm(const std::string& helper, const std::string& pack, const std::string& experts,
            const std::string& sock, const std::string& stderr_path, int64_t device,
            int64_t reserve_mib, int64_t n_layers, int64_t n_expert, const std::vector<Case>& cases,
            bool prompt_buffer_on, int64_t rows_timeout_ms, ArmRun& run, std::string& err) {
    pid_t pid = -1;
    if (!spawn_helper(helper, sock, pack, experts, device, reserve_mib, stderr_path,
                      prompt_buffer_on, pid, err))
        return eh::kErrConnect;
    eh::Socket sock_cli;
    int rc = connect_retry(sock, pid, sock_cli, err);
    if (rc == eh::kOk) {
        // hello: this process holds nothing, so every stage-held bit is clear.
        eh::HelloReq hello;
        hello.n_layers = (int32_t) n_layers;
        hello.n_expert = (int32_t) n_expert;
        hello.n_embd = (int32_t) kParityH;
        hello.n_ff = (int32_t) kParityFf;
        hello.layer_lo = (int32_t) kParityLayer;
        hello.layer_hi = (int32_t) kParityLayer;
        hello.slots = kParitySlots;
        hello.reserve_mib = reserve_mib;
        hello.claimed_bytes = (uint32_t) ((n_layers * n_expert + 7) / 8);
        std::vector<uint8_t> hello_body(sizeof(hello) + hello.claimed_bytes, 0);
        std::memcpy(hello_body.data(), &hello, sizeof(hello));
        eh::RxBuffer rx;
        eh::Header head{};
        eh::PayloadView pv;
        rc = sock_cli.write_frame(eh::kHello, 1, hello_body.data(), hello_body.size(),
                                  eh::deadline_after(10000));
        if (rc == eh::kOk) rc = sock_cli.read_frame(head, rx, pv, eh::deadline_after(10000));
        if (rc == eh::kOk && (head.type != eh::kHelloAck || pv.size() < sizeof(eh::HelloAck) ||
                              pv.size() > sizeof(eh::HelloAck))) {
            err = "hello reply is not a HelloAck";
            rc = eh::kErrProtocol;
        }
        eh::HelloAck ack{};
        if (rc == eh::kOk) {
            std::memcpy(&ack, pv.data(), sizeof(ack));
            if (ack.status != 0) { err = "hello refused: " + std::string(eh::status_name(ack.status)); rc = ack.status; }
            else if ((ack.features & eh::kFeaturePromptRows) == 0) {
                err = "the helper does not advertise the prompt tier"; rc = eh::kErrRequest;
            }
        }
        // fill: the three experts the cases claim, in a fixed order.
        std::vector<int32_t> fill_pairs = {(int32_t) kParityLayer, 0, (int32_t) kParityLayer, 1,
                                           (int32_t) kParityLayer, 2};
        eh::FillReq fill;
        fill.n_pairs = 3;
        if (rc == eh::kOk) {
            std::vector<uint8_t> fill_body(sizeof(fill) + fill_pairs.size() * sizeof(int32_t), 0);
            std::memcpy(fill_body.data(), &fill, sizeof(fill));
            std::memcpy(fill_body.data() + sizeof(fill), fill_pairs.data(), fill_pairs.size() * sizeof(int32_t));
            rc = sock_cli.write_frame(eh::kFill, 2, fill_body.data(), fill_body.size(),
                                      eh::deadline_after(10000));
        }
        eh::FillReport frep{};
        if (rc == eh::kOk) rc = sock_cli.read_frame(head, rx, pv, eh::deadline_after(rows_timeout_ms));
        if (rc == eh::kOk && (head.type != eh::kFillReport || pv.size() < sizeof(eh::FillReport))) {
            err = "fill reply is not a FillReport";
            rc = eh::kErrProtocol;
        }
        if (rc == eh::kOk) {
            std::memcpy(&frep, pv.data(), sizeof(frep));
            // The helper appends one 8-byte (layer, expert) record per filled pair after the
            // report, so a legitimate reply is Longer than the struct: require room for the
            // records it claims on top of the report itself.
            if (pv.size() < sizeof(eh::FillReport) + (size_t) frep.n_pairs * 8) {
                err = "fill reply is shorter than its own pair records";
                rc = eh::kErrProtocol;
            }
            else if (frep.n_pairs != 3) {
                err = "the helper filled " + std::to_string(frep.n_pairs) +
                      " of 3 pairs - parity needs the full fill to compare identical claims";
                rc = eh::kErrRequest;
            }
        }
        // The 18 cases: the SAME bytes built once, replayed to this arm.
        run.frames.assign(cases.size(), {});
        run.n_rows.assign(cases.size(), -1);
        run.finite.assign(cases.size(), false);
        run.sha.assign(cases.size(), "");
        for (size_t i = 0; rc == eh::kOk && i < cases.size(); ++i) {
            const uint32_t req_id = (uint32_t) (10 + i);
            rc = sock_cli.write_frame(eh::kBeginP, req_id, cases[i].payload.data(), cases[i].payload.size(),
                                      eh::deadline_after(10000));
            if (rc != eh::kOk) break;
            rc = sock_cli.read_frame(head, rx, pv, eh::deadline_after(rows_timeout_ms));
            if (rc != eh::kOk) break;
            if (head.type == eh::kError) {
                eh::ErrResp er{};
                if (pv.size() >= sizeof(er)) std::memcpy(&er, pv.data(), sizeof(er));
                err = "case rows=" + std::to_string(cases[i].rows) + " fmt=" + std::to_string(cases[i].fmt) +
                      " refused: " + std::string(er.text);
                rc = eh::kErrRequest;
                break;
            }
            if (head.type != eh::kRowsP) {
                err = "case reply is not kRowsP";
                rc = eh::kErrProtocol;
                break;
            }
            run.frames[i].assign(pv.data(), pv.data() + pv.size());
            if (run.frames[i].size() < sizeof(eh::RowsPResp)) {
                err = "kRowsP reply shorter than RowsPResp";
                rc = eh::kErrShort;
                break;
            }
            eh::RowsPResp rep{};
            std::memcpy(&rep, run.frames[i].data(), sizeof(rep));
            run.n_rows[i] = rep.n_rows;
            const size_t row_bytes = 4 + (size_t) kParityH * 4;
            if (run.frames[i].size() != sizeof(rep) + (size_t) rep.n_rows * row_bytes) {
                err = "kRowsP reply length does not match its n_rows";
                rc = eh::kErrShort;
                break;
            }
            bool finite = true;
            for (int32_t r = 0; r < rep.n_rows && finite; ++r) {
                const uint8_t* rec = run.frames[i].data() + sizeof(rep) + (size_t) r * row_bytes;
                finite = strata::core::expert_helper::all_finite((const float*) (void*) (rec + 4),
                                                                 (size_t) kParityH);
            }
            run.finite[i] = finite;
            strata::prep::Sha256 s;
            s.update(run.frames[i].data(), run.frames[i].size());
            run.sha[i] = s.hex();
        }
        if (rc == eh::kOk) {
            const uint8_t no_bytes = 0;
            rc = sock_cli.write_frame(eh::kBye, 1000, &no_bytes, 0, eh::deadline_after(5000));
            if (rc != eh::kOk) err = "kBye write failed";
        }
        sock_cli.close();
    }
    std::string wexit;
    const bool exited = wait_helper_exit(pid, wexit);
    if (rc == eh::kOk && !exited) {
        rc = eh::kErrUnhealthy;   // a clean kBye must end the helper with status 0
        err = wexit;
    }
    return rc;
}

}  // namespace

int run_prompt_reply_parity(const std::string& pack, const std::string& socket_base,
                            const std::string& helper, const std::string& experts, int64_t device,
                            int64_t reserve_mib, int64_t rows_timeout_ms) {
    std::string err;
    if (!strata::kernels::cpu::expert_layout_load(pack, kLayers, kNE, err)) {
        std::fprintf(stderr, "p2_measure_harness: REFUSAL (parity layout): %s\n", err.c_str());
        return 3;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.n_expert <= 2) {
        std::fprintf(stderr, "p2_measure_harness: REFUSAL (parity): the pack is not a native expert pack "
                             "or holds too few experts\n");
        return 3;
    }
    const auto& ft = lay.fmt[(size_t) kParityLayer];
    if (ft.n_embd != kParityH || ft.n_ff != kParityFf) {
        std::fprintf(stderr, "p2_measure_harness: REFUSAL (parity): layer %lld is not 2560x640\n",
                     (long long) kParityLayer);
        return 3;
    }
    if (ft.gu_act != (int) GGML_TYPE_Q8_K) {
        std::fprintf(stderr, "p2_measure_harness: REFUSAL (parity): layer %lld's gate/up activation is not "
                             "Q8_K, so image format 2 has no kernel (the helper refuses it)\n",
                     (long long) kParityLayer);
        return 3;
    }
    if (!strata::kernels::native_expert_supported(ft.gu_type, ft.d_type, ft.n_embd, ft.n_ff)) {
        std::fprintf(stderr, "p2_measure_harness: REFUSAL (parity): layer %lld has no grouped kernel\n",
                     (long long) kParityLayer);
        return 3;
    }

    const std::vector<Case> cases = build_cases();
    std::printf("parity: two helper processes, identical request bytes replayed; only the helper-side "
                "STRATA_HELPER_PROMPT_OUT_DEV switch differs\n");

    ArmRun off, on;
    const std::string sock_off = socket_base + ".off";
    const std::string sock_on = socket_base + ".on";
    const std::string log_off = socket_base + ".off.stderr";
    const std::string log_on = socket_base + ".on.stderr";
    int rc = run_arm(helper, pack, experts, sock_off, log_off, device, reserve_mib, lay.n_layers,
                     lay.n_expert, cases, false, rows_timeout_ms, off, err);
    if (rc != eh::kOk) {
        std::fprintf(stderr, "p2_measure_harness: REFUSAL (parity, off arm): %s\n", err.c_str());
        return 3;
    }
    rc = run_arm(helper, pack, experts, sock_on, log_on, device, reserve_mib, lay.n_layers,
                 lay.n_expert, cases, true, rows_timeout_ms, on, err);
    if (rc != eh::kOk) {
        std::fprintf(stderr, "p2_measure_harness: REFUSAL (parity, on arm): %s\n", err.c_str());
        return 3;
    }

    int64_t identical = 0;
    bool all_finite_ok = true;
    for (size_t i = 0; i < cases.size(); ++i) {
        const bool equal = off.frames[i].size() == on.frames[i].size() &&
                           std::memcmp(off.frames[i].data(), on.frames[i].data(), off.frames[i].size()) == 0;
        if (equal) ++identical;
        if (!off.finite[i] || !on.finite[i]) all_finite_ok = false;
        std::printf("rows=%d fmt=%d n_rows=%d|%d sha=%s equal=%s\n", cases[i].rows, cases[i].fmt,
                    off.n_rows[i], on.n_rows[i], on.sha[i].c_str(), equal ? "yes" : "no");
    }
    std::printf("byte-identical %lld/%lld, all_finite %s\n", (long long) identical,
                (long long) kParityCases, all_finite_ok ? "ok" : "FAIL");

    const int on_lines = count_prompt_buffer_lines(log_on);
    const int off_lines = count_prompt_buffer_lines(log_off);
    const bool counter_ok = on_lines > 0 && off_lines == 0;
    std::printf("counter prompt_buffer rows: on=%d off=%d %s (logs %s, %s)\n", on_lines, off_lines,
                counter_ok ? "ok" : "FAIL", log_off.c_str(), log_on.c_str());

    if (identical != kParityCases || !all_finite_ok || !counter_ok) return 1;
    return 0;
}

}  // namespace p2
}  // namespace tools
}  // namespace strata
