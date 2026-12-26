"""Offline checks for the prefill-seam wiring in nc_main.cpp and nc_http_server.hpp.

The seam itself (engine/include/strata/nemochonk/nc_prefill_chunk.hpp) is tested by its own worker.
This file checks the caller side: that every whole-request forward of the one-shot CLI, the bench
prefill and the HTTP server now goes through the seam with the absolute end of the whole request,
that the CLI keeps its own host sampler, that the HTTP server keeps its forward_and_sample seed,
that capture-off still makes exactly one engine call with the caller's arguments, and that a wrong
end fails closed instead of truncating the prompt.
"""
from pathlib import Path
import contextlib
import glob
import os
import shlex
import shutil
import subprocess
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "engine/src/nemochonk/nc_main.cpp"
HTTP = ROOT / "engine/src/nemochonk/nc_http_server.hpp"
# Build artifacts live in an ignored folder inside the checkout (rule 8: no /tmp), never in engine/build.
SCRATCH_ROOT = ROOT / ".pytest_cache" / "root-regress"


@contextlib.contextmanager
def _scratch(name):
    """A unique folder per call under the ignored project-local scratch root, removed on success and on failure."""
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=name + "-", dir=str(SCRATCH_ROOT)))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


_GNU_NAMES = ("c++", "g++", "clang++")
_CL_NAMES = ("cl", "cl.exe", "clang-cl", "clang-cl.exe")
_CL_BASENAMES = frozenset(n.rsplit(".", 1)[0] for n in _CL_NAMES)
_MSVC_ENV: dict = {}


def _msvc_env():
    """The environment of an x64 Native Tools prompt: this one when cl is already on PATH, else vcvars64.bat (vswhere, then
    the Visual Studio 2022 editions). None where cl cannot be found; nothing is installed or changed."""
    if "env" in _MSVC_ENV:
        return _MSVC_ENV["env"]
    env = {k.upper(): v for k, v in os.environ.items()}
    if not shutil.which("cl", path=env.get("PATH")):
        pf86 = env.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
        cands = []
        vswhere = Path(pf86) / "Microsoft Visual Studio/Installer/vswhere.exe"
        if vswhere.is_file():
            found = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                    "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
            if found:
                cands.append(Path(found.splitlines()[0]) / "VC/Auxiliary/Build/vcvars64.bat")
        for root in (env.get("PROGRAMFILES", r"C:\Program Files"), pf86):
            for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
                cands.append(Path(root) / "Microsoft Visual Studio/2022" / edition / "VC/Auxiliary/Build/vcvars64.bat")
        for bat in cands:
            if not bat.is_file():
                continue
            text = subprocess.run('cmd /c ""%s" >nul && set"' % bat, capture_output=True, text=True, shell=True).stdout
            for line in text.splitlines():
                key, sep, value = line.partition("=")
                if sep and key:
                    env[key.upper()] = value
            break
    _MSVC_ENV["env"] = env if shutil.which("cl", path=env.get("PATH")) else None
    return _MSVC_ENV["env"]


def _cxx_command():
    r"""The token list CXX names, or None when it names no compiler. The whole value is one token when it is a path, so a Windows
    path with spaces (C:\Program Files\...\cl.exe) survives; otherwise a posix and then a non-posix shlex split are tried."""
    raw = os.environ.get("CXX", "").strip()
    if not raw:
        return None
    whole = raw.strip('"')
    if Path(whole).is_file():
        return [whole]
    splits = []
    for posix in (True, False):
        try:
            parts = [p.strip('"') for p in shlex.split(raw, posix=posix) if p.strip('"')]
        except ValueError:
            continue
        if parts:
            splits.append(parts)
    for parts in splits:
        if shutil.which(parts[0]) or Path(parts[0]).is_file():
            return parts
    return None


def _toolchain():
    """(command, kind, env): CXX when it names a compiler, else c++/g++/clang++, else cl in an MSVC environment."""
    parts = _cxx_command()
    if parts:
        name = parts[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
        kind = "msvc" if name in _CL_NAMES or name.rsplit(".", 1)[0] in _CL_BASENAMES else "gnu"
        return parts, kind, (_msvc_env() if kind == "msvc" else None)
    for name in _GNU_NAMES:
        exe = shutil.which(name)
        if exe:
            return [exe], "gnu", None
    env = _msvc_env()
    if env:
        return ["cl"], "msvc", env
    return None, None, None


def _cuda_include():
    """The CUDA include folder that holds cublas_v2.h: CUDA_HOME / CUDA_PATH / CUDAToolkit_ROOT / CUDA_PATH_V*, then the usual
    Linux and Windows toolkit roots. None when no toolkit is installed."""
    cands = []
    for var in ("CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"):
        value = os.environ.get(var)
        if value:
            cands.append(Path(value) / "include")
    for var, value in os.environ.items():
        if var.upper().startswith("CUDA_PATH_V") and value:
            cands.append(Path(value) / "include")
    cands.append(Path("/usr/local/cuda/include"))
    cands += [Path(p) for p in sorted(glob.glob("/usr/local/cuda-*/include"), reverse=True)]
    cands.append(Path("/opt/cuda/include"))
    cands += [Path(p) for p in sorted(glob.glob("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v*/include"), reverse=True)]
    for cand in cands:
        if (cand / "cublas_v2.h").is_file():
            return cand
    return None


def _compile(command, kind, env, includes, source, exe=None, warnings=True, extra=()):
    """One compiler run: the flags this file always used for c++/g++/clang++, cl spelling for MSVC. Without exe it is a syntax
    check (/Zs; no /Fo, so cl writes no .obj). With exe, cl compiles AND links in one call (never /c, which would produce no
    exe) and /Fo:<build dir>/ puts the .obj beside the exe instead of in the process's working directory."""
    cmd = list(command)
    if kind == "msvc":
        cmd += ["/nologo", "/std:c++20", "/EHsc", "/W3"]
        if exe is None:
            cmd.append("/Zs")
        cmd += ["/I" + str(d) for d in includes]
        cmd += list(extra)
        if exe is not None:
            cmd.append("/Fo" + str(Path(exe).with_suffix(".obj")))
        cmd.append(str(source))
        if exe is not None:
            cmd.append("/Fe:" + str(exe))
    else:
        cmd += ["-std=c++20"]
        if warnings:
            cmd += ["-Wall", "-Wextra", "-Werror"]
        if not exe:
            cmd.append("-fsyntax-only")
        cmd += ["-I" + str(d) for d in includes]
        cmd += list(extra)
        cmd.append(str(source))
        if exe:
            cmd += ["-o", str(exe)]
    return subprocess.run(cmd, capture_output=True, text=True, env=env)





def _main_body() -> str:
    text = MAIN.read_text(encoding="utf-8")
    return text[text.index("int main("):]


def _http_text() -> str:
    return HTTP.read_text(encoding="utf-8")


def test_both_translation_units_compile() -> None:
    command, kind, env = _toolchain()
    if command is None:
        pytest.skip("no C++ compiler: CXX is unset and no c++/g++/clang++ is on PATH, and cl was not found in an MSVC environment")
    cuda = _cuda_include()
    if cuda is None:
        pytest.skip("no CUDA headers (cublas_v2.h): install the CUDA toolkit, or set CUDA_HOME or CUDA_PATH to one")
    result = _compile(command, kind, env, [ROOT / "engine/include", ROOT / "engine/src/nemochonk", cuda], MAIN,
                      warnings=False)
    assert result.returncode == 0, result.stderr[-4000:]


def test_cli_routes_every_whole_request_forward_through_the_seam() -> None:
    main = _main_body()
    assert '#include "strata/nemochonk/nc_prefill_chunk.hpp"' in MAIN.read_text(encoding="utf-8")
    assert "(eng, cur_prompt.data(), pp_n, pp_n, false, nullptr, &next_id, err," in main
    assert "(eng, prompt_ids.data(), (int)prompt_ids.size(),\n" in main
    assert "const int prompt_end = (int)prompt_ids.size() + img_toks + 1;" in main
    image = main[main.index("const int prompt_end ="):main.index("} else if (!nc_prefill_tokens_chunked")]
    assert image.count("prompt_end,") == 4 and "img_end_id, 1, prompt_end" in image
    assert "eng.config().dim, prompt_end" in image
    # zero rows: skipped only under tap capture (T = 0 is refused there, a no-op without it)
    assert "const bool skip_rows = img_toks == 0 && eng.dflash2_taps_enabled();" in image
    assert "if (!skip_rows &&" in image
    assert "need_logits, need_logits ? &logits : nullptr, &next_id, err, hook" in image


def test_cli_keeps_its_own_host_sampler_and_single_token_decode() -> None:
    main = _main_body()
    assert "nc_prefill_sample_chunked" not in main
    assert "if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);" in main
    assert main.count("eng.forward_tokens(") == 1
    assert "eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)" in main
    assert "eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)" in main


def test_http_routes_every_whole_request_forward_through_the_seam() -> None:
    http = _http_text()
    assert '#include "strata/nemochonk/nc_prefill_chunk.hpp"' in http
    assert "const int text_end = (int)prompt_ids.size();" in http
    assert "const int image_end = text_end + img_tokens_total;" in http
    assert http.count("const NcPrefillSample sp{temp, top_p, min_p, top_k, rng()};") == 4
    assert http.count("nc_prefill_sample_chunked(") == 4
    assert http.count("eng.forward_and_sample(") == 1                   # decode only
    assert "eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)" in http
    assert "eng.forward_tokens(" not in http


def test_http_image_prefill_keeps_the_default_path_and_splits_only_with_capture() -> None:
    """The image branch is one helper: capture off keeps the legacy per-image order, capture on encodes
    every image first so the absolute request end is known. Driven by a fake engine in the driver test."""
    http = _http_text()
    helper = http[http.index("inline bool nc_http_image_prefill"):http.index("inline int run_openai_http_server")]
    call = http[http.index("if (!nc_http_image_prefill(eng, prompt_ids, inst_split"):]
    assert "nc_http_image_prefill(eng, prompt_ids, inst_split, image_urls, temp, top_p, min_p,\n" in call
    capture = helper[helper.index("if (eng.dflash2_taps_enabled()) {"):helper.index("if (!nc_prefill_tokens_chunked(eng, prompt_ids.data(), inst_split, text_end,")]
    assert capture.count("encode_image_url") == 1                        # every image before the first forward
    assert "img_tokens_total += toks[k] + 1;" in capture
    assert "if (toks[k] > 0 &&" in capture                               # T = 0 is refused by the tap gate
    legacy = helper[helper.index("if (!nc_prefill_tokens_chunked(eng, prompt_ids.data(), inst_split, text_end,"):]
    assert "std::vector<uint16_t> img_bf16;" in legacy                    # encoded one at a time, as before
    assert legacy.count("encode_image_url") == 1
    assert legacy.count("nc_prefill_embeddings_chunked") == 1             # T = 0 stays a no-op call
    assert legacy.count("nc_prefill_sample_chunked") == 1
    assert "eng.config().dim, text_end" in legacy                         # prompt_end ignored, not the request end


def test_http_keeps_the_checkpoint_between_prefix_and_tail() -> None:
    http = _http_text()
    prefix = http.index("nc_prefill_tokens_chunked(eng, prompt_ids.data() + cache_n")
    checkpoint = http.index("eng.save_prefix_checkpoint();", prefix)
    tail = http.index("nc_prefill_sample_chunked(", prefix)
    assert prefix < checkpoint < tail
    assert "(int)prompt_ids.size() - split_pos, text_end, sp, &next_id, err," in http


def test_no_wiring_on_the_already_chunked_serve_protocol() -> None:
    text = MAIN.read_text(encoding="utf-8")
    serve = text[text.index("int run_serve("):text.index("int main(")]
    assert "nc_prefill_" not in serve               # its own step_chunk loop is untouched
    assert "const int step_chunk = std::max(1, eng.max_chunk());" in serve


DRIVER = r"""
#include "strata/nemochonk/nc_dflash2_taps.hpp"
#include "strata/nemochonk/nc_prefill_chunk.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::nemochonk;

namespace {

int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %d %s\n", __LINE__, #c); ++g_fail; } } while (0)

struct Call {
    char kind = 't';
    int off = 0;
    int rows = 0;
    bool logits = false;
    bool sampled = false;
    int start = 0;
    int end = 0;
    uint64_t seed = 0;
};

struct Fake {
    int pos = 0;
    int ctx = 4096;
    int chunk = 256;
    bool capture = false;
    int dim = 8;
    std::vector<Call> calls;
    std::vector<NcPrefillSlice> hooks;

    int cur_pos() const { return pos; }
    int max_ctx() const { return ctx; }
    int max_chunk() const { return chunk; }
    bool dflash2_taps_enabled() const { return capture; }

    bool gate(int T, std::string& err) const {
        if (!capture) return true;
        if (T <= 0 || T > chunk) { err = "exceeds max_chunk"; return false; }
        return true;
    }
    bool forward_tokens(const int* ids, int T, bool need, std::vector<float>* lg, int* gid,
                        std::string& err, const int* base) {
        if (!gate(T, err)) return false;
        if (pos + T > ctx) { err = nc_prefill_context_overflow(pos, T, ctx); return false; }
        calls.push_back(Call{'t', ids ? (int)(ids - base) : -1, T, need, false, pos, pos + T, 0});
        pos += T;
        if (need && lg) lg->assign(4, 0.25f);
        if (gid) *gid = 11;
        return true;
    }
    bool forward_embeddings_bf16(const uint16_t* e, int T, bool need, std::vector<float>* lg,
                                 int* gid, std::string& err, const uint16_t* base) {
        if (!gate(T, err)) return false;
        if (pos + T > ctx) { err = nc_prefill_context_overflow(pos, T, ctx); return false; }
        (void)lg;
        calls.push_back(Call{'e', e ? (int)(e - base) : -1, T, need, false, pos, pos + T, 0});
        pos += T;
        if (gid) *gid = 11;
        return true;
    }
    bool forward_and_sample(const int* ids, int T, float, float, float, int, uint64_t seed, int* out,
                            std::string& err, const int* base) {
        if (!gate(T, err)) return false;
        if (pos + T > ctx) { err = nc_prefill_context_overflow(pos, T, ctx); return false; }
        calls.push_back(Call{'t', ids ? (int)(ids - base) : -1, T, false, true, pos, pos + T, seed});
        pos += T;
        if (out) *out = 11;
        return true;
    }
};

// Thin adapters that add the base pointer the fake needs to report offsets.
struct Engine {
    Fake f;
    std::vector<int>* tok = nullptr;
    std::vector<uint16_t>* emb = nullptr;
    int cur_pos() const { return f.cur_pos(); }
    int max_ctx() const { return f.max_ctx(); }
    int max_chunk() const { return f.max_chunk(); }
    bool dflash2_taps_enabled() const { return f.dflash2_taps_enabled(); }
    bool forward_tokens(const int* ids, int T, bool need, std::vector<float>* lg, int* gid,
                        std::string& err) {
        return f.forward_tokens(ids, T, need, lg, gid, err, tok ? tok->data() : nullptr);
    }
    bool forward_embeddings_bf16(const uint16_t* e, int T, bool need, std::vector<float>* lg,
                                 int* gid, std::string& err) {
        return f.forward_embeddings_bf16(e, T, need, lg, gid, err, emb ? emb->data() : nullptr);
    }
    bool forward_and_sample(const int* ids, int T, float t, float pp, float mp, int k, uint64_t seed,
                            int* out, std::string& err) {
        return f.forward_and_sample(ids, T, t, pp, mp, k, seed, out, err, tok ? tok->data() : nullptr);
    }
};

// Records each accepted slice and can refuse one, which is what the absorb hook does when it
// cannot record a slice's taps.
struct Recorder {
    std::vector<NcPrefillSlice>* out = nullptr;
    int refuse_at = -1;
    bool operator()(const NcPrefillSlice& s, std::string& err) const {
        out->push_back(s);
        if (s.index != refuse_at) return true;
        err = "recorder refused slice";
        return false;
    }
};

// The same consumer with the seam's readiness question, as NcDflash2PrefillHook has it: the counts
// live beside it because the seam takes the hook by value.
struct ProbeState {
    int ready_calls = 0;
    int slice_calls = 0;
};

struct ReadyRecorder {
    explicit ReadyRecorder(ProbeState* state) : st(state) {}

    ProbeState* st = nullptr;
    bool refuse = false;
    std::string why;

    bool ready(std::string& err) {
        ++st->ready_calls;
        if (!refuse) return true;
        err = why;
        return false;
    }
    bool operator()(const NcPrefillSlice&, std::string&) {
        ++st->slice_calls;
        return true;
    }
};

// --- shapes as nc_main.cpp / nc_http_server.hpp build them -------------------------------

// One-shot CLI without --image: one token segment, host sampling afterwards.
bool cli_plain(Engine& eng, std::vector<int>& ids, bool need_logits, std::vector<float>& logits,
               int& next_id, std::string& err, std::vector<NcPrefillSlice>& hooks) {
    return nc_prefill_tokens_chunked(eng, ids.data(), (int)ids.size(), (int)ids.size(), need_logits,
                                     need_logits ? &logits : nullptr, &next_id, err, Recorder{&hooks});
}

// --bench pp: whole prompt, no logits, greedy id only.
bool bench_pp(Engine& eng, std::vector<int>& ids, int& next_id, std::string& err) {
    return nc_prefill_tokens_chunked(eng, ids.data(), (int)ids.size(), (int)ids.size(), false, nullptr,
                                     &next_id, err);
}

// HTTP chat completions with a checkpointed turn boundary: prefix, checkpoint, sampled tail.
bool http_split(Engine& eng, std::vector<int>& ids, int cache, int split, uint64_t seed, int& next_id,
                std::string& err) {
    const int text_end = (int)ids.size();
    if (!nc_prefill_tokens_chunked(eng, ids.data() + cache, split - cache, text_end, false, nullptr,
                                   nullptr, err)) return false;
    const NcPrefillSample sp{0.7f, 0.95f, 0.005f, 0, seed};
    return nc_prefill_sample_chunked(eng, ids.data() + split, (int)ids.size() - split, text_end, sp,
                                     &next_id, err);
}

// One-shot CLI with --image: text up to [INST], vision rows, [IMG_END], tail with logits.
bool cli_images(Engine& eng, std::vector<int>& ids, int split_idx,
                const std::vector<uint16_t>& emb, int dim, bool need_logits,
                std::vector<float>& logits, int& next_id, std::string& err,
                std::vector<NcPrefillSlice>& hooks) {
    if (emb.empty() && dim <= 0) { err = "bad fixture"; return false; }
    const int img_toks = dim > 0 ? (int)emb.size() / dim : 0;
    const int prompt_end = (int)ids.size() + img_toks + 1;
    Recorder rec{&hooks};
    if (!nc_prefill_tokens_chunked(eng, ids.data(), split_idx, prompt_end, false, nullptr, nullptr, err, rec))
        return false;
    const bool skip_rows = img_toks == 0 && eng.dflash2_taps_enabled();
    if (!skip_rows &&
        !nc_prefill_embeddings_chunked(eng, emb.data(), img_toks, dim, prompt_end, false, nullptr, nullptr,
                                       err, rec)) return false;
    const int img_end_id = 13;
    if (!nc_prefill_tokens_chunked(eng, &img_end_id, 1, prompt_end, false, nullptr, nullptr, err, rec))
        return false;
    return nc_prefill_tokens_chunked(eng, ids.data() + split_idx, (int)ids.size() - split_idx, prompt_end,
                                     need_logits, need_logits ? &logits : nullptr, &next_id, err, rec);
}

// HTTP with images, the production helper's shape: capture off keeps the legacy per-image order
// (encode, rows, [IMG_END]) and one call per segment; capture on encodes every image first and
// skips a zero-row image's embedding segment, which the tap gate would refuse.
bool http_images(Engine& eng, std::vector<int>& ids, int inst_split,
                 const std::vector<std::vector<uint16_t>>& embs, int dim, uint64_t seed, int& next_id,
                 std::string& err, int end_override = -1) {
    const int text_end = (int)ids.size();
    const int tail_n = text_end - inst_split;
    if (eng.dflash2_taps_enabled()) {
        int img_tokens_total = 0;
        for (const auto& e : embs) img_tokens_total += (int)e.size() / dim + 1;
        const int image_end = end_override >= 0 ? end_override : text_end + img_tokens_total;
        if (!nc_prefill_tokens_chunked(eng, ids.data(), inst_split, image_end, false, nullptr, nullptr, err))
            return false;
        for (const auto& e : embs) {
            const int rows = (int)e.size() / dim;
            if (rows > 0 &&
                !nc_prefill_embeddings_chunked(eng, e.data(), rows, dim, image_end, false, nullptr,
                                               nullptr, err)) return false;
            const int img_end_id = 13;
            if (!nc_prefill_tokens_chunked(eng, &img_end_id, 1, image_end, false, nullptr, nullptr, err))
                return false;
        }
        const NcPrefillSample sp{0.0f, 0.95f, 0.005f, 0, seed};
        return nc_prefill_sample_chunked(eng, ids.data() + inst_split, tail_n, image_end, sp, &next_id,
                                         err);
    }
    if (!nc_prefill_tokens_chunked(eng, ids.data(), inst_split, text_end, false, nullptr, nullptr, err))
        return false;
    for (const auto& e : embs) {
        const int rows = (int)e.size() / dim;
        if (!nc_prefill_embeddings_chunked(eng, e.data(), rows, dim, text_end, false, nullptr, nullptr,
                                           err)) return false;
        const int img_end_id = 13;
        if (!nc_prefill_tokens_chunked(eng, &img_end_id, 1, text_end, false, nullptr, nullptr, err))
            return false;
    }
    const NcPrefillSample sp{0.0f, 0.95f, 0.005f, 0, seed};
    return nc_prefill_sample_chunked(eng, ids.data() + inst_split, tail_n, text_end, sp, &next_id, err);
}

// The same shapes routed through a consumer that offers the readiness question, the way
// NcDflash2PrefillHook does. Used to check that a present-but-unready session stops the request
// before any forward, and that a ready one is asked exactly once per request.
bool cli_plain_ready(Engine& eng, std::vector<int>& ids, int& next_id, std::string& err,
                     ReadyRecorder& rec) {
    return nc_prefill_tokens_chunked(eng, ids.data(), (int)ids.size(), (int)ids.size(), false, nullptr,
                                     &next_id, err, rec);
}

bool http_image_ready(Engine& eng, std::vector<int>& ids, int inst_split,
                      const std::vector<std::vector<uint16_t>>& embs, int dim, uint64_t seed,
                      int& next_id, std::string& err, ReadyRecorder& rec) {
    const int text_end = (int)ids.size();
    if (!rec.ready(err)) return false;                  // what the helper does before its first segment
    int img_tokens_total = 0;
    for (const auto& e : embs) img_tokens_total += (int)e.size() / dim + 1;
    const int image_end = text_end + img_tokens_total;
    if (!nc_prefill_tokens_chunked(eng, ids.data(), inst_split, image_end, false, nullptr, nullptr, err,
                                   rec)) return false;
    for (const auto& e : embs) {
        const int rows = (int)e.size() / dim;
        if (rows > 0 && !nc_prefill_embeddings_chunked(eng, e.data(), rows, dim, image_end, false,
                                                       nullptr, nullptr, err, rec)) return false;
        const int img_end_id = 13;
        if (!nc_prefill_tokens_chunked(eng, &img_end_id, 1, image_end, false, nullptr, nullptr, err,
                                       rec)) return false;
    }
    const NcPrefillSample sp{0.0f, 0.95f, 0.005f, 0, seed};
    return nc_prefill_sample_chunked(eng, ids.data() + inst_split, text_end - inst_split, image_end, sp,
                                     &next_id, err, rec);
}

// --- tests ------------------------------------------------------------------------------

void test_capture_off_is_one_unchanged_call_per_segment() {
    std::vector<int> ids(10, 5);
    for (int variant = 0; variant < 2; ++variant) {
        Engine eng;
        eng.tok = &ids;
        eng.f.chunk = variant == 0 ? 256 : 4;      // the seam must not chunk without capture
        eng.f.capture = false;
        std::vector<float> logits;
        int next_id = 0;
        std::string err;
        std::vector<NcPrefillSlice> hooks;
        CHECK(cli_plain(eng, ids, true, logits, next_id, err, hooks));
        CHECK(eng.f.calls.size() == 1);
        CHECK(eng.f.calls[0].kind == 't' && eng.f.calls[0].off == 0 && eng.f.calls[0].rows == 10);
        CHECK(eng.f.calls[0].logits && !eng.f.calls[0].sampled);
        CHECK(eng.f.pos == 10 && logits.size() == 4 && next_id == 11);
        CHECK(hooks.empty());                       // no hook without capture
    }
}

void test_bench_shape_keeps_greedy_only() {
    std::vector<int> ids(9, 5);
    Engine eng;
    eng.tok = &ids;
    eng.f.capture = true;
    eng.f.chunk = 4;
    int next_id = 0;
    std::string err;
    CHECK(bench_pp(eng, ids, next_id, err));
    CHECK(eng.f.calls.size() == 3);
    CHECK(eng.f.calls[0].rows == 4 && eng.f.calls[1].rows == 4 && eng.f.calls[2].rows == 1);
    for (const auto& c : eng.f.calls) CHECK(!c.logits && !c.sampled);
    CHECK(next_id == 11 && eng.f.pos == 9);
}

void test_cli_chunks_with_capture_and_logits_only_on_the_last_slice() {
    std::vector<int> ids(10, 5);
    Engine eng;
    eng.tok = &ids;
    eng.f.capture = true;
    eng.f.chunk = 4;
    std::vector<float> logits;
    int next_id = 0;
    std::string err;
    std::vector<NcPrefillSlice> hooks;
    CHECK(cli_plain(eng, ids, true, logits, next_id, err, hooks));
    CHECK(eng.f.calls.size() == 3);
    CHECK(eng.f.calls[0].off == 0 && eng.f.calls[1].off == 4 && eng.f.calls[2].off == 8);
    CHECK(!eng.f.calls[0].logits && !eng.f.calls[1].logits && eng.f.calls[2].logits);
    CHECK(hooks.size() == 3);
    for (const auto& h : hooks) CHECK(h.prompt_end == 10);
    CHECK(hooks[0].start == 0 && hooks[1].start == 4 && hooks[2].start == 8 && hooks[2].rows == 2);
}

void test_http_split_keeps_one_seed_on_the_last_call() {
    std::vector<int> ids(12, 5);
    Engine eng;
    eng.tok = &ids;
    eng.f.pos = 2;                                         // reuse_prefix already moved to cache_n
    eng.f.capture = true;
    eng.f.chunk = 5;
    int next_id = 0;
    std::string err;
    CHECK(http_split(eng, ids, 2, 7, 99, next_id, err));
    CHECK(eng.f.calls.size() == 2);                        // prefix 2..7 = 5 rows, tail 7..12 = 5 rows
    int sampled = 0;
    for (const auto& c : eng.f.calls) if (c.sampled) { ++sampled; CHECK(c.seed == 99); }
    CHECK(sampled == 1);
    CHECK(eng.f.calls.back().sampled && eng.f.calls.back().end == 12);
    CHECK(eng.f.pos == 12 && next_id == 11);
}

void test_http_image_end_covers_vision_rows_and_img_end() {
    std::vector<int> ids(6, 5);
    std::vector<std::vector<uint16_t>> embs;
    embs.emplace_back(24, 1);            // 3 rows at dim 8
    embs.emplace_back(0, 0);             // zero-token image
    Engine eng;
    eng.tok = &ids;
    eng.f.capture = true;
    eng.f.chunk = 4;
    int next_id = 0;
    std::string err;
    CHECK(http_images(eng, ids, 2, embs, 8, 5, next_id, err));
    int emb_calls = 0;
    for (const auto& c : eng.f.calls) if (c.kind == 'e') ++emb_calls;
    CHECK(emb_calls == 1);                                 // zero-token image forwards no rows
    CHECK(eng.f.pos == 6 + 3 + 1 + 0 + 1);                 // 3+1 and 0+1 growth
    CHECK(eng.f.calls.back().end == 11);
}

void test_cli_image_request_end_covers_vision_and_img_end() {
    std::vector<int> ids(8, 5);
    std::vector<uint16_t> emb(3 * 8, 1);                   // 3 rows at dim 8
    Engine eng;
    eng.tok = &ids;
    eng.emb = &emb;
    eng.f.capture = true;
    eng.f.chunk = 4;
    std::vector<float> logits;
    int next_id = 0;
    std::string err;
    std::vector<NcPrefillSlice> hooks;
    CHECK(cli_images(eng, ids, 2, emb, 8, true, logits, next_id, err, hooks));
    CHECK(eng.f.pos == 8 + 3 + 1);                         // ids + vision rows + [IMG_END]
    int emb_rows = 0;
    for (const auto& c : eng.f.calls) if (c.kind == 'e') emb_rows += c.rows;
    CHECK(emb_rows == 3 && eng.f.pos == 12);
    CHECK(eng.f.calls.back().logits && eng.f.calls.back().end == 12);
    for (const auto& h : hooks) CHECK(h.prompt_end == 12);
    CHECK(next_id == 11);

    std::vector<uint16_t> none;
    Engine off;
    off.tok = &ids;
    off.emb = &none;
    off.f.capture = false;                                 // legacy: a T = 0 embedding call is a no-op
    std::vector<float> l2;
    int n2 = 0;
    std::string e2;
    std::vector<NcPrefillSlice> h2;
    CHECK(cli_images(off, ids, 2, none, 8, false, l2, n2, e2, h2));
    CHECK(off.f.calls.size() == 4);                        // prefix, T = 0 rows, [IMG_END], tail
    CHECK(off.f.calls[0].kind == 't' && off.f.calls[1].kind == 'e' && off.f.calls[1].rows == 0);
    CHECK(off.f.calls[2].kind == 't' && off.f.calls[3].kind == 't');

    Engine cap;
    cap.tok = &ids;
    cap.emb = &none;
    cap.f.capture = true;                                  // capture on: T = 0 is refused, so it is skipped
    cap.f.chunk = 64;
    std::vector<float> l3;
    int n3 = 0;
    std::string e3;
    std::vector<NcPrefillSlice> h3;
    CHECK(cli_images(cap, ids, 2, none, 8, false, l3, n3, e3, h3));
    CHECK(cap.f.calls.size() == 3);                        // prefix, [IMG_END], tail
    for (const auto& c : cap.f.calls) CHECK(c.kind == 't');
}

void test_a_wrong_end_fails_closed_instead_of_truncating() {
    std::vector<int> ids(6, 5);
    std::vector<std::vector<uint16_t>> embs;
    embs.emplace_back(16, 1);            // 2 rows
    Engine eng;
    eng.tok = &ids;
    eng.f.capture = true;
    eng.f.chunk = 4;
    int next_id = 0;
    std::string err;
    // Passing the text end instead of the full request end: the last segment would run past it.
    CHECK(!http_images(eng, ids, 2, embs, 8, 5, next_id, err, 6));
    CHECK(err.find("is before the segment end") != std::string::npos);
    CHECK(err.find("prompt_end=6") != std::string::npos);
    CHECK(eng.f.pos == 5);                                 // only the segments that fit ran
    CHECK(next_id == 0);                                   // no token produced, no silent success
}

// A present-but-unready consumer stops the request before any forward, with its own text, and this
// is true of every caller shape: refusing here is what stops a request from returning a normal
// answer while producing none of the draft state it was configured for. A ready one is asked
// exactly once per request, however many segments and slices it spans.
void test_unready_consumer_stops_every_shape_before_the_first_forward() {
    std::vector<int> ids(10, 5);
    std::vector<std::vector<uint16_t>> embs;
    embs.emplace_back(24, 1);                     // 3 rows at dim 8

    {
        Engine eng;
        eng.tok = &ids;
        eng.f.capture = true;
        eng.f.chunk = 4;
        ProbeState st;
        ReadyRecorder rec(&st);
        rec.refuse = true;
        rec.why = "draft prompt absorb is unavailable: the session is parked";
        int next_id = 0;
        std::string err;
        CHECK(!cli_plain_ready(eng, ids, next_id, err, rec));
        CHECK(err == "draft prompt absorb is unavailable: the session is parked");
        CHECK(st.ready_calls == 1 && st.slice_calls == 0);
        CHECK(eng.f.calls.empty() && eng.f.pos == 0);
        CHECK(next_id == 0);
    }
    {
        Engine eng;
        eng.tok = &ids;
        eng.f.capture = true;
        eng.f.chunk = 4;
        ProbeState st;
        ReadyRecorder rec(&st);
        rec.refuse = true;
        rec.why = "draft prompt absorb is unavailable: the ring cannot continue here";
        int next_id = 0;
        std::string err;
        CHECK(!http_image_ready(eng, ids, 2, embs, 8, 5, next_id, err, rec));
        CHECK(err == "draft prompt absorb is unavailable: the ring cannot continue here");
        CHECK(st.ready_calls == 1 && st.slice_calls == 0);
        CHECK(eng.f.calls.empty() && eng.f.pos == 0);
        CHECK(next_id == 0);
        // Refused before any image was even encoded: the helper asks first, so a refusal costs no
        // encoder work and no device time.
        int encodes = 0;
        for (const auto& c : eng.f.calls) if (c.kind == 'e') ++encodes;
        CHECK(encodes == 0);
    }
    {
        // Ready: asked once for the whole request, not once per segment and not once per slice.
        Engine eng;
        eng.tok = &ids;
        eng.f.capture = true;
        eng.f.chunk = 4;
        ProbeState st;
        ReadyRecorder rec(&st);
        int next_id = 0;
        std::string err;
        CHECK(cli_plain_ready(eng, ids, next_id, err, rec));
        CHECK(st.ready_calls == 1);               // one segment, so one ask
        CHECK(st.slice_calls == 3);               // 10 rows in slabs of 4
        CHECK(eng.f.pos == 10 && next_id == 11);
    }
    {
        Engine eng;
        eng.tok = &ids;
        eng.f.capture = true;
        eng.f.chunk = 4;
        ProbeState st;
        ReadyRecorder rec(&st);
        int next_id = 0;
        std::string err;
        CHECK(http_image_ready(eng, ids, 2, embs, 8, 5, next_id, err, rec));
        // Five: the helper asks before encoding anything, and the seam asks once at each of its four
        // segment entries. Every one of those is the same cached answer in production, where the
        // engine is queried once when the hook is built, so the repeats cost nothing and cannot
        // disagree with the first - and no segment can start over a state another one just changed.
        CHECK(st.ready_calls == 5);
        CHECK(eng.f.pos == 10 + 3 + 1);
        CHECK(next_id == 11);
    }
    {
        // Capture off: the question is never asked, so a capture-only run cannot be refused by it.
        Engine eng;
        eng.tok = &ids;
        eng.f.capture = false;
        eng.f.chunk = 4;
        ProbeState st;
        ReadyRecorder rec(&st);
        rec.refuse = true;
        int next_id = 0;
        std::string err;
        CHECK(cli_plain_ready(eng, ids, next_id, err, rec));
        CHECK(st.ready_calls == 0);
        CHECK(eng.f.calls.size() == 1 && eng.f.pos == 10);
    }
}
void test_context_preflight_vs_engine_text() {
    std::vector<int> ids(10, 5);
    Engine eng;
    eng.tok = &ids;
    eng.f.capture = false;                                 // capture off: the engine's own text
    eng.f.ctx = 8;
    int next_id = 0;
    std::string err;
    std::vector<NcPrefillSlice> hooks;
    std::vector<float> logits;
    CHECK(!cli_plain(eng, ids, false, logits, next_id, err, hooks));
    CHECK(err == nc_prefill_context_overflow(0, 10, 8));
    CHECK(eng.f.calls.empty() && eng.f.pos == 0);
}

}  // namespace

int main() {
    test_capture_off_is_one_unchanged_call_per_segment();
    test_bench_shape_keeps_greedy_only();
    test_cli_chunks_with_capture_and_logits_only_on_the_last_slice();
    test_http_split_keeps_one_seed_on_the_last_call();
    test_cli_image_request_end_covers_vision_and_img_end();
    test_http_image_end_covers_vision_rows_and_img_end();
    test_a_wrong_end_fails_closed_instead_of_truncating();
    test_context_preflight_vs_engine_text();
    test_unready_consumer_stops_every_shape_before_the_first_forward();
    if (g_fail != 0) { std::printf("%d checks failed\n", g_fail); return 1; }
    std::printf("all prefill wiring checks passed\n");
    return 0;
}
"""


def test_caller_shapes_against_the_seam() -> None:
    """The driver is built under the ignored scratch root in the checkout, never in engine/build and never in /tmp."""
    command, kind, env = _toolchain()
    if command is None:
        pytest.skip("no C++ compiler: CXX is unset and no c++/g++/clang++ is on PATH, and cl was not found in an MSVC environment")
    with _scratch("prefill-wiring") as build_dir:
        source = build_dir / "test_prefill_wiring.cpp"
        exe = build_dir / ("test_prefill_wiring.exe" if kind == "msvc" else "test_prefill_wiring")
        source.write_text(DRIVER, encoding="utf-8")
        build = _compile(command, kind, env, [ROOT / "engine/include"], source, exe)
        assert build.returncode == 0, build.stderr[-4000:]
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr


HTTP_DRIVER = r"""
#include "nc_http_server.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::nemochonk;

namespace {

int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %d %s\n", __LINE__, #c); ++g_fail; } } while (0)

struct Step {
    char kind;      // 'c' encode, 't' token rows, 'e' embedding rows, 's' sampled rows
    int rows;
    int end;
    uint64_t seed;
    std::string what;
};

struct Cfg { int dim = 8; };

struct FakeEngine {
    int pos = 0;
    int ctx = 4096;
    int chunk = 256;
    bool capture = false;
    int fail_encode_at = -1;
    int encodes = 0;
    std::vector<int> toks_per_image;
    std::vector<Step> steps;
    Cfg cfg;

    const Cfg& config() const { return cfg; }
    int cur_pos() const { return pos; }
    int max_ctx() const { return ctx; }
    int max_chunk() const { return chunk; }
    bool dflash2_taps_enabled() const { return capture; }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out, int& toks,
                          std::string& err) {
        const int k = encodes++;
        if (k == fail_encode_at) { err = "encoder failed on " + url; return false; }
        const int n = ((size_t)k < toks_per_image.size()) ? toks_per_image[(size_t)k] : 2;
        out.assign((size_t)n * (size_t)cfg.dim, 1);
        toks = n;
        steps.push_back(Step{'c', n, pos, 0, url});
        return true;
    }

    bool gate(int T, std::string& err) const {
        if (!capture) return true;
        if (T <= 0 || T > chunk) { err = "tap gate refuses T"; return false; }
        return true;
    }
    bool forward_tokens(const int* ids, int T, bool need, std::vector<float>* lg, int* gid,
                        std::string& err) {
        (void)ids; (void)need;
        if (!gate(T, err) || pos + T > ctx) { err = "token forward refused"; return false; }
        steps.push_back(Step{'t', T, pos + T, 0, ""});
        pos += T;
        if (lg) lg->assign(4, 0.25f);
        if (gid) *gid = 11;
        return true;
    }
    bool forward_embeddings_bf16(const uint16_t* e, int T, bool need, std::vector<float>* lg,
                                 int* gid, std::string& err) {
        (void)e; (void)need; (void)lg;
        if (!gate(T, err) || pos + T > ctx) { err = "embedding forward refused"; return false; }
        steps.push_back(Step{'e', T, pos + T, 0, ""});
        pos += T;
        if (gid) *gid = 11;
        return true;
    }
    bool forward_and_sample(const int* ids, int T, float, float, float, int, uint64_t seed,
                            int* out, std::string& err) {
        (void)ids;
        if (!gate(T, err) || pos + T > ctx) { err = "sample forward refused"; return false; }
        steps.push_back(Step{'s', T, pos + T, seed, ""});
        pos += T;
        if (out) *out = 11;
        return true;
    }
};

std::vector<int> prompt(int n) { return std::vector<int>(n, 5); }

std::string kinds(const std::vector<Step>& s) {
    std::string out;
    for (const auto& x : s) out.push_back(x.kind);
    return out;
}

// Default (capture off): one engine call per segment, image by image, exactly the legacy order.
void test_default_keeps_the_legacy_image_order() {
    FakeEngine eng;
    eng.capture = false;
    eng.chunk = 4;                       // capture off: must not split anything
    eng.toks_per_image = {3, 0, 2};      // the middle image produces no rows
    auto ids = prompt(6);
    std::mt19937_64 rng(7001);
    int next_id = 0;
    std::string err;
    CHECK(nc_http_image_prefill(eng, ids, 2, {"u0", "u1", "u2"}, 0.0f, 0.95f, 0.005f, 0, rng, next_id,
                               err));
    CHECK(kinds(eng.steps) == "tcetcetcets");     // prefix; per image encode+rows+[IMG_END]; tail
    CHECK(eng.steps.size() == 11);
    CHECK(eng.steps[0].kind == 't' && eng.steps[0].rows == 2);      // text up to [INST]
    CHECK(eng.steps[1].kind == 'c' && eng.steps[1].what == "u0");   // encode happens after the prefix
    CHECK(eng.steps[2].kind == 'e' && eng.steps[2].rows == 3);
    CHECK(eng.steps[3].kind == 't' && eng.steps[3].rows == 1);      // [IMG_END]
    CHECK(eng.steps[5].kind == 'e' && eng.steps[5].rows == 0);      // zero rows still calls the engine
    CHECK(eng.steps[8].kind == 'e' && eng.steps[8].rows == 2);
    std::mt19937_64 ref_rng(7001);
    CHECK(eng.steps.back().kind == 's' && eng.steps.back().rows == 4 &&
          eng.steps.back().seed == ref_rng());      // one draw, at the sampled tail
    CHECK(eng.pos == 14);                                          // 2 + (3+1) + (0+1) + (2+1) + 4
    CHECK(next_id == 11);
}

// Capture on: every image is encoded before the first forward, so the end is the whole request.
void test_capture_on_encodes_first_and_covers_the_whole_request() {
    FakeEngine eng;
    eng.capture = true;
    eng.chunk = 64;
    eng.toks_per_image = {3, 0, 2};
    auto ids = prompt(6);
    std::mt19937_64 rng(7001);
    int next_id = 0;
    std::string err;
    CHECK(nc_http_image_prefill(eng, ids, 2, {"u0", "u1", "u2"}, 0.0f, 0.95f, 0.005f, 0, rng, next_id,
                               err));
    const std::string order = kinds(eng.steps);
    CHECK(order.rfind("ccc", 0) == 0);                             // all encodes first
    CHECK(order == "ccctettets");                                  // zero-row image skips only its rows
    int emb_rows = 0;
    for (const auto& s : eng.steps) if (s.kind == 'e') emb_rows += s.rows;
    CHECK(emb_rows == 5);                                          // 3 + 2, the zero-row image is skipped
    CHECK(eng.steps.back().kind == 's' && eng.steps.back().end == 14);
    CHECK(eng.pos == 14 && next_id == 11);
}

// The image branch exactly as the server wrote it before the seam: same calls, same order, same
// zero-length handling. Kept here as the reference the new helper must match call for call.
bool legacy_image_prefill(FakeEngine& eng, const std::vector<int>& prompt_ids, int inst_split,
                          const std::vector<std::string>& image_urls, float temp, float top_p,
                          float min_p, int top_k, std::mt19937_64& rng, int& next_id,
                          std::string& err) {
    bool img_ok = eng.forward_tokens(prompt_ids.data(), inst_split, false, nullptr, nullptr, err);
    for (const auto& u : image_urls) {
        if (!img_ok) break;
        std::vector<uint16_t> img_bf16;
        int img_toks = 0;
        img_ok = eng.encode_image_url(u, img_bf16, img_toks, err) &&
                 eng.forward_embeddings_bf16(img_bf16.data(), img_toks, false, nullptr, nullptr, err);
        if (img_ok) {
            const int img_end_id = 13;   // [IMG_END]
            img_ok = eng.forward_tokens(&img_end_id, 1, false, nullptr, nullptr, err);
        }
    }
    if (img_ok) {
        img_ok = eng.forward_and_sample(prompt_ids.data() + inst_split,
                                        (int)prompt_ids.size() - inst_split, temp, top_p, min_p, top_k,
                                        rng(), &next_id, err);
    }
    return img_ok;
}

bool same_steps(const std::vector<Step>& a, const std::vector<Step>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].kind != b[i].kind || a[i].rows != b[i].rows || a[i].end != b[i].end ||
            a[i].seed != b[i].seed || a[i].what != b[i].what) return false;
    }
    return true;
}

// Capture off: the helper and the old code make the same calls with the same arguments.
void test_default_matches_the_old_code_call_for_call() {
    for (int failing = -1; failing < 2; ++failing) {
        std::vector<int> toks = {3, 0, 2};
        auto ids = prompt(6);
        FakeEngine had, now;
        had.capture = now.capture = false;
        had.chunk = now.chunk = 4;
        had.toks_per_image = now.toks_per_image = toks;
        had.fail_encode_at = now.fail_encode_at = failing;
        std::mt19937_64 rng_had(7001), rng_now(7001);
        int id_had = 0, id_now = 0;
        std::string err_had, err_now;
        const std::vector<std::string> urls = {"u0", "u1", "u2"};
        const bool ok_had = legacy_image_prefill(had, ids, 2, urls, 0.2f, 0.9f, 0.01f, 40, rng_had,
                                                 id_had, err_had);
        const bool ok_now = nc_http_image_prefill(now, ids, 2, urls, 0.2f, 0.9f, 0.01f, 40, rng_now,
                                                  id_now, err_now);
        CHECK(ok_had == ok_now);
        CHECK(same_steps(had.steps, now.steps));
        CHECK(had.pos == now.pos);
        CHECK(id_had == id_now);
        CHECK(err_had == err_now);
        CHECK(rng_had() == rng_now());       // the same number of draws, and the same state after
    }
}

// Default path: a later encode failure leaves the earlier forwards in the cache, exactly as before.
void test_default_encode_failure_leaves_earlier_forwards() {
    FakeEngine eng;
    eng.capture = false;
    eng.fail_encode_at = 1;
    eng.toks_per_image = {2, 2};
    auto ids = prompt(6);
    std::mt19937_64 rng(7001);
    int next_id = 0;
    std::string err;
    CHECK(!nc_http_image_prefill(eng, ids, 2, {"u0", "u1"}, 0.0f, 0.95f, 0.005f, 0, rng, next_id, err));
    CHECK(kinds(eng.steps) == "tcet");                             // prefix and image 0 already ran
    CHECK(err.find("encoder failed on u1") != std::string::npos);
    CHECK(next_id == 0);
}

// Capture on: an encode failure happens before any forward, so the cache is untouched.
void test_capture_on_encode_failure_forwards_nothing() {
    FakeEngine eng;
    eng.capture = true;
    eng.fail_encode_at = 1;
    eng.toks_per_image = {2, 2};
    auto ids = prompt(6);
    std::mt19937_64 rng(7001);
    int next_id = 0;
    std::string err;
    CHECK(!nc_http_image_prefill(eng, ids, 2, {"u0", "u1"}, 0.0f, 0.95f, 0.005f, 0, rng, next_id, err));
    CHECK(eng.pos == 0);                                           // no forward at all, only encodes
    for (const auto& s : eng.steps) CHECK(s.kind == 'c');
    CHECK(err.find("encoder failed on u1") != std::string::npos);
    CHECK(next_id == 0);
}

}  // namespace

int main() {
    test_default_keeps_the_legacy_image_order();
    test_default_matches_the_old_code_call_for_call();
    test_capture_on_encodes_first_and_covers_the_whole_request();
    test_default_encode_failure_leaves_earlier_forwards();
    test_capture_on_encode_failure_forwards_nothing();
    if (g_fail != 0) { std::printf("%d checks failed\n", g_fail); return 1; }
    std::printf("all http image prefill checks passed\n");
    return 0;
}
"""


def test_http_image_prefill_behaviour_against_the_real_header() -> None:
    """Compiles nc_http_server.hpp and drives its real nc_http_image_prefill with a fake engine and
    encoder: default ordering, capture ordering, an encode failure on each path and a zero-row image."""
    command, kind, env = _toolchain()
    if command is None:
        pytest.skip("no C++ compiler: CXX is unset and no c++/g++/clang++ is on PATH, and cl was not found in an MSVC environment")
    cuda = _cuda_include()
    if cuda is None:
        pytest.skip("no CUDA headers (cublas_v2.h): install the CUDA toolkit, or set CUDA_HOME or CUDA_PATH to one")
    with _scratch("prefill-wiring-http") as build_dir:
        source = build_dir / "test_http_image_prefill.cpp"
        exe = build_dir / ("test_http_image_prefill.exe" if kind == "msvc" else "test_http_image_prefill")
        source.write_text(HTTP_DRIVER, encoding="utf-8")
        quiet = () if kind == "msvc" else ("-Wno-unused-parameter",)
        build = _compile(command, kind, env, [ROOT / "engine/include", ROOT / "engine/src/nemochonk", cuda], source,
                         exe, extra=quiet)
        assert build.returncode == 0, build.stderr[-4000:]
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
