// nc_tf_probe: teacher-forced top-K logits + logsumexp for the PPL/KLD quality gate, and a tokenizer id writer.
//
//   nc_tf_probe --model DIR --out DIR --job ID:OFF:ROWS:IDS.txt [--job ...] [--topk 256] [--ctx N] [--chunk N] [--gpus N]
//               [--gpu-ids CSV] [--cpu-threads N] [--kv bf16|q8_0]
//   nc_tf_probe --model DIR --tokenize TEXTFILE OUT.ids.txt [--roundtrip]
//
// TF mode: the prompt tokens [0, OFF) go through one prefill (no logits), then row r is a single decode token
// ids[OFF + r] with the head on, so logits[r] belong to position OFF + r. OUT/<id>.tf.bin is the Ling layout read by
// engine/tests/qwen4/q4_exact.py read_tf_bin: int32 P, int32 K; int32 ids[P][K] descending; float logits[P][K];
// float lse[P] over the full vocabulary; OUT/<id>.gen.json carries {"id":...,"nan":...}. IDS.txt holds one line of
// comma separated full ids (q4_drift.py pNN.ids.txt).
//
// --gpus N / --gpu-ids CSV set NcEngineOpts::gpu_ids (the card count is that list's length), so "--gpus 2 --gpu-ids 0,1" splits
// the run over two cards exactly as strata-nemochonk does. This is a plain quant scoring run: no tensorfold weights and no
// DFlash2 multi-GPU path are armed (those belong to the draft probe lane), and no --tensorfold-weights flag exists here.
#include "nc_engine.hpp"
#include "nc_tekken.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::nemochonk;

namespace {

struct Job { std::string id; int64_t off = 0; int rows = 0; std::string path; };

// One line of comma separated decimal ids: q4_drift.py pNN.ids.txt and the --gpu-ids CSV.
bool parse_csv_ints(const std::string& line, std::vector<int>& out) {
    out.clear();
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        char* end = nullptr;
        const long v = std::strtol(tok.c_str(), &end, 10);
        if (end == tok.c_str() || *end != 0) return false;
        out.push_back((int)v);
    }
    return true;
}

// Resident memory this process holds, then each listed card's free VRAM.
std::string mem_line(const std::vector<int>& gpu_ids) {
    char b[256];
    long pages = -1;
#if defined(__linux__)
    if (FILE* f = std::fopen("/proc/self/statm", "r")) {
        if (std::fscanf(f, "%*ld %ld", &pages) != 1) pages = -1;
        std::fclose(f);
    }
#endif
    if (pages < 0) std::snprintf(b, sizeof b, "host RSS unknown");
    else std::snprintf(b, sizeof b, "host RSS %.2f GiB", pages * 4096.0 / 1073741824.0);
    std::string out = b;
    for (int id : gpu_ids) {
        size_t free_b = 0, total_b = 0;
        if (cudaSetDevice(id) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) continue;
        std::snprintf(b, sizeof b, ", GPU %d free %.2f of %.2f GiB", id, free_b / 1073741824.0, total_b / 1073741824.0);
        out += b;
    }
    return out;
}

// Logsumexp over the whole vocabulary in double, then the top K descending (ties: lower id first).
void topk_row(const float* lg, int V, int K, int32_t* ids, float* vals, float& lse, bool& nan, std::vector<int32_t>& idx) {
    double mx = -1e300;
    for (int v = 0; v < V; ++v) {
        if (!std::isfinite(lg[v])) nan = true;
        mx = std::max(mx, (double)lg[v]);
    }
    double sum = 0.0;
    for (int v = 0; v < V; ++v) sum += std::exp((double)lg[v] - mx);
    lse = (float)(mx + std::log(sum));
    idx.resize((size_t)V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                      [&](int32_t a, int32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (int k = 0; k < K; ++k) {
        ids[k] = idx[(size_t)k];
        vals[k] = lg[(size_t)idx[(size_t)k]];
    }
}

bool read_ids_file(const std::string& path, std::vector<int>& ids) {
    std::ifstream in(path);
    std::string line;
    return in && std::getline(in, line) && parse_csv_ints(line, ids);
}

bool write_ids_file(const std::string& path, const std::vector<int>& ids) {
    std::string line;
    for (size_t i = 0; i < ids.size(); ++i) line += (i ? "," : "") + std::to_string((int32_t)ids[i]);
    std::ofstream f(path, std::ios::trunc);
    return f && (f << line << "\n");
}

bool write_tf_bin(const std::string& path, int P, int K, const std::vector<int32_t>& ids,
                  const std::vector<float>& vals, const std::vector<float>& lse) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    const int32_t hdr[2] = {P, K};
    f.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
    f.write(reinterpret_cast<const char*>(ids.data()), (std::streamsize)(ids.size() * 4));
    f.write(reinterpret_cast<const char*>(vals.data()), (std::streamsize)(vals.size() * 4));
    f.write(reinterpret_cast<const char*>(lse.data()), (std::streamsize)(lse.size() * 4));
    return (bool)f;
}

void usage() {
    std::fprintf(stderr, "usage: nc_tf_probe --model DIR --out DIR --job ID:OFF:ROWS:IDS.txt [--job ...] [--topk 256] [--ctx N] [--chunk N] [--gpus N] [--gpu-ids CSV] [--cpu-threads N] [--kv bf16|q8_0]\n"
                         "       nc_tf_probe --model DIR --tokenize TEXTFILE OUT.ids.txt [--roundtrip]\n"
                         "  --job ID:OFF:ROWS:IDS.txt  repeatable; OFF >= 0, ROWS > 0; ids[0,OFF) prefilled, ids[OFF+r] forced at row r.\n"
                         "  --tokenize                 writes OUT.ids.txt, one line of comma separated int32 ids, as --job reads.\n"
                         "  --gpus N | --gpu-ids CSV   set NcEngineOpts::gpu_ids (card count = list length); plain quant scoring run, no tensorfold\n"
                         "                             weights and no DFlash2 multi-GPU path are armed.\n");
}

int run_tokenize(const std::string& model, const std::string& textfile, const std::string& out, bool roundtrip) {
    std::ifstream in(textfile);
    if (!in) { std::fprintf(stderr, "nc_tf_probe: cannot read %s\n", textfile.c_str()); return 2; }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    TekkenTokenizer tok;
    std::string err;
    if (!tok.load_auto(model, err)) { std::fprintf(stderr, "nc_tf_probe: tokenizer: %s\n", err.c_str()); return 3; }
    const std::vector<int> ids = tok.encode_plain(text);
    if (ids.empty()) { std::fprintf(stderr, "nc_tf_probe: %s encoded to no ids\n", textfile.c_str()); return 4; }
    if (!write_ids_file(out, ids)) { std::fprintf(stderr, "nc_tf_probe: cannot write %s\n", out.c_str()); return 5; }
    std::printf("nc_tf_probe: %zu ids from %zu bytes -> %s (vocab %d)\n", ids.size(), text.size(), out.c_str(), tok.vocab_size);
    if (roundtrip) {
        std::vector<int> plain;
        for (int id : ids) if (id >= tok.num_special_tokens) plain.push_back(id);
        const std::string back = tok.decode(plain);
        if (back != text) {
            std::fprintf(stderr, "nc_tf_probe: ROUNDTRIP FAILED: %zu bytes in, %zu decoded\n", text.size(), back.size());
            return 6;
        }
        std::printf("nc_tf_probe: roundtrip ok, decode(encode(%zu bytes)) == input\n", text.size());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model, outdir = ".", textfile, ids_out;
    int K = 256;
    bool roundtrip = false, tokenize = false;
    NcEngineOpts opts;
    std::vector<Job> jobs;
    std::string err;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) { usage(); return 0; }
        const std::string a = argv[i];
        auto nx = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "--model") model = nx();
        else if (a == "--out") outdir = nx();
        else if (a == "--tokenize") {
            tokenize = true;
            textfile = nx();
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) ids_out = argv[++i];
        }
        else if (a == "--roundtrip") roundtrip = true;
        else if (a == "--topk") K = std::atoi(nx().c_str());
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk") opts.max_chunk = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--gpus") { opts.gpu_ids.clear(); for (int n = std::atoi(nx().c_str()), g = 0; g < n; ++g) opts.gpu_ids.push_back(g); }
        else if (a == "--gpu-ids") { if (!parse_csv_ints(nx(), opts.gpu_ids)) { std::fprintf(stderr, "nc_tf_probe: bad --gpu-ids\n"); return 2; } }
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--kv") {
            const std::string v = nx();
            if (v == "bf16" || v == "f16" || v == "fp16") opts.kv_type = NcKvType::BF16;
            else if (v == "q8_0" || v == "q8") opts.kv_type = NcKvType::Q8_0;
            else { std::fprintf(stderr, "nc_tf_probe: --kv takes bf16 or q8_0, not %s\n", v.c_str()); return 2; }
        } else if (a == "--job") {
            const std::string s = nx();
            // rightmost three colons split the fields; a drive colon (C:\ or C:/) is not a field break
            std::vector<size_t> cut;
            for (size_t at = s.rfind(':'); at != std::string::npos && cut.size() < 3; at = at == 0 ? std::string::npos : s.rfind(':', at - 1)) {
                const bool drive = at >= 1 && std::isalpha((unsigned char)s[at - 1]) && (at == 1 || s[at - 2] == ':' || s[at - 2] == '/' || s[at - 2] == '\\') &&
                                   at + 1 < s.size() && (s[at + 1] == '\\' || s[at + 1] == '/');
                if (!drive) cut.push_back(at);
            }
            if (cut.size() != 3) { std::fprintf(stderr, "nc_tf_probe: bad --job %s (needs ID:OFF>=0:ROWS>0:IDS.txt)\n", s.c_str()); return 2; }
            std::reverse(cut.begin(), cut.end());
            const std::string id = s.substr(0, cut[0]);
            const int64_t off = std::atoll(s.substr(cut[0] + 1, cut[1] - cut[0] - 1).c_str());
            const int rows = std::atoi(s.substr(cut[1] + 1, cut[2] - cut[1] - 1).c_str());
            if (id.empty() || off < 0 || rows <= 0) { std::fprintf(stderr, "nc_tf_probe: bad --job %s (needs ID:OFF>=0:ROWS>0:IDS.txt)\n", s.c_str()); return 2; }
            jobs.push_back(Job{id, off, rows, s.substr(cut[2] + 1)});
        } else { std::fprintf(stderr, "nc_tf_probe: unknown argument %s\n", a.c_str()); usage(); return 2; }
    }
    if (model.empty()) { usage(); return 2; }
    if (tokenize) return (textfile.empty() || ids_out.empty()) ? (usage(), 2) : run_tokenize(model, textfile, ids_out, roundtrip);
    if (jobs.empty() || K <= 0) { usage(); return 2; }
    opts.model_dir = model;
    if (opts.gpu_ids.empty()) opts.gpu_ids.push_back(0);

    std::vector<std::vector<int>> job_ids(jobs.size());
    for (size_t j = 0; j < jobs.size(); ++j) {
        if (!read_ids_file(jobs[j].path, job_ids[j]) || jobs[j].off < 0 || jobs[j].rows <= 0 || (int64_t)job_ids[j].size() < jobs[j].off + jobs[j].rows) {
            std::fprintf(stderr, "nc_tf_probe: %s: cannot read %s or it has fewer than %lld + %d ids\n", jobs[j].id.c_str(), jobs[j].path.c_str(), (long long)jobs[j].off, jobs[j].rows);
            return 2;
        }
    }
    std::error_code ec;
    std::filesystem::create_directories(outdir, ec);
    std::printf("nc_tf_probe: model %s, %zu job(s), topk %d, ctx %d, kv %s\n", model.c_str(), jobs.size(), K, opts.max_ctx, nc_kv_type_name(opts.kv_type));
    NcEngine eng;
    const auto t0 = std::chrono::steady_clock::now();
    if (!eng.load(opts, err)) { std::fprintf(stderr, "nc_tf_probe: load failed: %s\n", err.c_str()); return 3; }
    const int64_t nv = eng.config().vocab_size;
    const int KC = (int)std::min<int64_t>(K, nv);
    if (nv <= 0 || KC <= 0) { std::fprintf(stderr, "nc_tf_probe: engine reports vocabulary %lld\n", (long long)nv); return 3; }
    std::printf("nc_tf_probe: load ok in %.2f s, vocabulary %lld, chunk %d, ctx %d; %s\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), (long long)nv, eng.max_chunk(), eng.max_ctx(), mem_line(opts.gpu_ids).c_str());

    std::vector<float> lg;
    std::vector<int32_t> idx((size_t)nv);
    int fail = 0;
    for (size_t j = 0; j < jobs.size(); ++j) {
        const Job& job = jobs[j];
        const std::vector<int>& ids = job_ids[j];
        const auto t1 = std::chrono::steady_clock::now();
        eng.reset_state();
        if (job.off + job.rows > eng.max_ctx()) {
            std::fprintf(stderr, "nc_tf_probe: %s: %lld tokens exceed ctx %d\n", job.id.c_str(), (long long)(job.off + job.rows), eng.max_ctx());
            ++fail; continue;
        }
        if (job.off > 0 && !eng.forward_tokens(ids.data(), (int)job.off, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "nc_tf_probe: %s: prefill of %lld failed: %s\n", job.id.c_str(), (long long)job.off, err.c_str());
            ++fail; continue;
        }
        const double t_pre = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::vector<int32_t> oid((size_t)job.rows * KC);
        std::vector<float> olg((size_t)job.rows * KC), lse((size_t)job.rows);
        bool nan = false, row_fail = false;
        for (int r = 0; r < job.rows; ++r) {
            const int tok = ids[(size_t)(job.off + r)];
            if (!eng.forward_tokens(&tok, 1, true, &lg, nullptr, err)) {
                std::fprintf(stderr, "nc_tf_probe: %s: row %d failed: %s\n", job.id.c_str(), r, err.c_str());
                row_fail = true;
                break;
            }
            if (lg.size() != (size_t)nv) { std::fprintf(stderr, "nc_tf_probe: %s: row %d gave %zu logits\n", job.id.c_str(), r, lg.size()); row_fail = true; break; }
            topk_row(lg.data(), (int)nv, KC, oid.data() + (size_t)r * KC, olg.data() + (size_t)r * KC, lse[(size_t)r], nan, idx);
        }
        if (row_fail) { ++fail; continue; }
        const double t_rows = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() - t_pre;
        std::ofstream g(outdir + "/" + job.id + ".gen.json", std::ios::trunc);
        g << "{\"id\":\"" << job.id << "\",\"nan\":" << (nan ? "true" : "false") << "}\n";
        if (!write_tf_bin(outdir + "/" + job.id + ".tf.bin", job.rows, KC, oid, olg, lse) || !g) {
            std::fprintf(stderr, "nc_tf_probe: %s: cannot write into %s\n", job.id.c_str(), outdir.c_str());
            ++fail; continue;
        }
        std::printf("%s: prefill %lld tokens in %.2f s (%.1f tok/s), %d rows in %.2f s (%.1f rows/s), top1 %d, nan=%d\n",
                    job.id.c_str(), (long long)job.off, t_pre, job.off / std::max(1e-9, t_pre), job.rows, t_rows,
                    job.rows / std::max(1e-9, t_rows), (int)oid[0], (int)nan);
    }
    std::printf("nc_tf_probe: %s; %s\n", fail == 0 ? "ok" : "FAILED", mem_line(opts.gpu_ids).c_str());
    eng.unload();
    return fail == 0 ? 0 : (fail > 9 ? 16 : 7 + fail);
}
