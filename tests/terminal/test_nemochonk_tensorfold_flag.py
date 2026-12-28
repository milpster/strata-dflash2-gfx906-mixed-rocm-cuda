"""The load-only TensorFold entry of the NemoChonk engine CLI, `--tensorfold-weights DIR`.

The three decisions the CLI makes about it live in the CUDA-free header engine/include/strata/nemochonk/
nc_tensorfold_cli.hpp, so this file compiles a small driver against that header and RUNS it: the checkpoint
directory check, the refusal of MTP / suffix lookup and the refusal of --dump-taps are exercised for real, not read
off the source. The wiring of nc_main.cpp (where the three calls sit in main()) and its help text are pinned in the
source, because the argument loop cannot be linked without the engine. No GPU, no model, no network.

The same header also holds the policy for --dflash2-draft-probe N, which the CLI now exposes: the count bound,
absent versus explicit zero, the weights requirement, the two inherited conflicts, the one-chunk bound against a
resolved chunk and the effective count a run fills. The count is draft only, and three numbers are kept apart: the
requested N (1..15), the effective N_eff = min(N, resolved chunk - 1, 5), and the 15 draft slots one probe block
always produces. The chunk bound is a hard refusal (N > chunk - 1), never a clamp, so it is exercised as a refusal;
the live cap of five is a clamp, and is exercised across its boundary. The pin tests below check that the helpers
are wired the way this file says, and that nc_max_verify_drafts_live is still five."""
from __future__ import annotations

import contextlib
import glob
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "engine/src/nemochonk/nc_main.cpp"
HEADER_OPTS = ROOT / "engine/src/nemochonk/nc_engine.hpp"
ENGINE_CU = ROOT / "engine/src/nemochonk/nc_engine.cu"
FLAG = "--tensorfold-weights"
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


@pytest.fixture
def scratch():
    """Per-test folder under the ignored project-local scratch root, removed afterwards (never /tmp)."""
    with _scratch("test") as folder:
        yield folder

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
    """(command, kind, env): CXX when it names a compiler, else c++/g++/clang++, else cl in an MSVC environment. kind is "gnu" or
    "msvc", which picks the flag spelling in _compile."""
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
    """One compiler run: the flags this file always used for c++/g++/clang++, cl spelling for MSVC. exe=None is a syntax check
    only (/Zs; no /Fo, so cl writes no .obj). With exe, cl compiles AND links in one call (never /c, which would produce no exe)
    and /Fo:<build dir>/ puts the .obj beside the exe instead of in the process's working directory."""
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

DRIVER = """
#include "strata/nemochonk/nc_tensorfold_cli.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    std::string err;
    if (argc >= 3 && std::string(argv[1]) == "dir") {
        if (!strata::nemochonk::nc_tensorfold_dir_ok(argv[2], err)) { std::printf("REFUSE %s", err.c_str()); return 3; }
        std::printf("ACCEPT");
        return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "draft") {
        const bool load_mtp = std::atoi(argv[2]) != 0;
        const int lookup = std::atoi(argv[3]);
        if (!strata::nemochonk::nc_tensorfold_no_drafting_ok(load_mtp, lookup, err)) { std::printf("REFUSE %s", err.c_str()); return 4; }
        std::printf("ACCEPT");
        return 0;
    }
    if (argc >= 3 && std::string(argv[1]) == "dump") {
        if (!strata::nemochonk::nc_tensorfold_no_dump_taps_ok(argv[2], err)) { std::printf("REFUSE %s", err.c_str()); return 6; }
        std::printf("ACCEPT");
        return 0;
    }
    if (argc >= 3 && std::string(argv[1]) == "pcount") {
        if (!strata::nemochonk::nc_tensorfold_draft_probe_count_ok(std::atoi(argv[2]), err)) { std::printf("REFUSE %s", err.c_str()); return 7; }
        std::printf("ACCEPT");
        return 0;
    }
    if (argc >= 8 && std::string(argv[1]) == "probe") {
        const bool present = std::atoi(argv[2]) != 0;
        const int n = std::atoi(argv[3]);
        const bool load_mtp = std::atoi(argv[5]) != 0;
        const int lookup = std::atoi(argv[6]);
        if (!strata::nemochonk::nc_tensorfold_draft_probe_flags_ok(present, n, argv[4], load_mtp, lookup, argv[7], err)) {
            std::printf("REFUSE %s", err.c_str());
            return 8;
        }
        std::printf("ACCEPT");
        return 0;
    }
    if (argc >= 5 && std::string(argv[1]) == "pchunk") {
        const bool present = std::atoi(argv[2]) != 0;
        if (!strata::nemochonk::nc_tensorfold_draft_probe_chunk_ok(present, std::atoi(argv[3]), std::atoi(argv[4]), err)) {
            std::printf("REFUSE %s", err.c_str());
            return 9;
        }
        std::printf("ACCEPT");
        return 0;
    }
    if (argc >= 5 && std::string(argv[1]) == "peff") {
        const bool present = std::atoi(argv[2]) != 0;
        std::printf("%d", strata::nemochonk::nc_tensorfold_draft_probe_effective_drafts(
                              present, std::atoi(argv[3]), std::atoi(argv[4])));
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "pprod") {
        std::printf("%d", strata::nemochonk::nc_tensorfold_draft_probe_produced_slots);
        return 0;
    }
    return 5;
}
"""


@pytest.fixture(scope="module")
def driver() -> Path:
    command, kind, env = _toolchain()
    if command is None:
        pytest.skip("no C++ compiler: CXX is unset and no c++/g++/clang++ is on PATH, and cl was not found in an MSVC environment")
    with _scratch("tensorfold-cli") as folder:
        source = folder / "driver.cpp"
        source.write_text(DRIVER, encoding="utf-8")
        exe = folder / ("driver.exe" if kind == "msvc" else "driver")
        build = _compile(command, kind, env, [ROOT / "engine/include"], source, exe)
        assert build.returncode == 0, build.stderr[-2000:]
        yield exe


def run(exe: Path, *args: str) -> tuple[int, str]:
    done = subprocess.run([str(exe), *args], capture_output=True, text=True)
    return done.returncode, done.stdout


def checkpoint(folder: Path, with_config: bool) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    if with_config:
        (folder / "config.json").write_text("{}", encoding="utf-8")
    return folder


def test_a_real_checkpoint_directory_is_accepted(driver, scratch) -> None:
    code, out = run(driver, "dir", str(checkpoint(scratch / "ckpt", with_config=True)))
    assert (code, out) == (0, "ACCEPT")


def test_a_directory_without_config_json_is_refused(driver, scratch) -> None:
    code, out = run(driver, "dir", str(checkpoint(scratch / "empty", with_config=False)))
    assert code == 3
    assert out.startswith("REFUSE ") and "config.json" in out and FLAG in out


def test_a_missing_path_and_an_empty_value_are_refused(driver, scratch) -> None:
    code, out = run(driver, "dir", str(scratch / "absent"))
    assert code == 3 and "not a directory" in out
    code, out = run(driver, "dir", "")
    assert code == 3 and "empty value" in out


def test_a_regular_file_is_not_a_checkpoint(driver, scratch) -> None:
    path = scratch / "weights.safetensors"
    path.write_bytes(b"")
    code, out = run(driver, "dir", str(path))
    assert code == 3 and "not a directory" in out


def test_mtp_and_lookup_are_refused_and_plain_requests_are_not(driver) -> None:
    assert run(driver, "draft", "0", "0") == (0, "ACCEPT")              # no drafting: the flag's own load is fine
    code, out = run(driver, "draft", "1", "0")                          # --mtp 1 / --mtp-dir / --mtp-gguf
    assert code == 4 and "--mtp" in out and "--tensorfold-weights" in out
    code, out = run(driver, "draft", "0", "3")                          # --lookup 3
    assert code == 4 and "--lookup" in out
    assert run(driver, "draft", "1", "5")[0] == 4                       # both: refused once, by the MTP sentence


def test_dump_taps_is_refused_beside_the_flag_and_kept_alone(driver) -> None:
    """--dump-taps covers one forward only, and its artifacts come from different points of it (embed and blocks
    from the first internal chunk, the final norm from the last), so once the prefill is sliced the dump holds only
    its first slice. The decision itself is exercised for real; an empty value means no dump and stays allowed."""
    assert run(driver, "dump", "") == (0, "ACCEPT")                       # no dump asked for
    code, out = run(driver, "dump", "out/taps")
    assert code == 6                                                      # refused before any file is written
    assert out.startswith("REFUSE ")
    assert "--dump-taps" in out and "--tensorfold-weights" in out and "partial" in out
    assert "--chunk" in out                                               # says why: the prefill is sliced
    assert "one forward only" in out                                      # the real scope of the dump
    assert "first internal chunk" in out and "last" in out                # not "every file first chunk"
    assert "longer than --chunk" in out                                   # the reason is about a sliced prefill
    assert "first chunk of the first forward only" not in out


def test_the_cli_uses_those_decisions() -> None:
    text = MAIN.read_text(encoding="utf-8")
    arm = text[text.index('a == "--tensorfold-weights"'): text.index('else if (a == "--mmproj")')]
    assert "nc_tensorfold_dir_ok(dir, tf_err)" in arm
    assert arm.index("opts.dflash2_dir = dir;") > arm.index("return 2;")     # set only after the check passes
    assert arm.count("opts.dflash2_dir = dir;") == 1
    for untouched in ("opts.load_mtp", "opts.mtp_dir", "opts.lookup_min_match"):
        assert untouched not in arm                                        # the flag sets nothing else
    main_text = text[text.index("int main("):]
    at = main_text.index("nc_tensorfold_no_drafting_ok(opts.load_mtp")
    guard = main_text.rindex("if (!opts.dflash2_dir.empty()) {", 0, at)   # off unless the flag was given
    block = main_text[guard: main_text.index("\n    }", guard)]
    assert "nc_tensorfold_no_drafting_ok(opts.load_mtp, opts.lookup_min_match, tf_err)" in block
    assert "nc_tensorfold_no_dump_taps_ok(opts.dump_taps_dir, tf_err)" in block   # same guard, same exit 2
    assert "return 2;" in block
    for later in ("tok.load_auto(", "eng.load("):                        # refused before tokenizer and device work
        assert main_text.index(later) > at
    assert main_text.index("run_info(") > at                             # --info is refused too, as a bad dir already is


def test_the_drafting_flags_keep_their_parsed_meaning() -> None:
    text = MAIN.read_text(encoding="utf-8")
    assert 'else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);' in text
    assert 'else if (a == "--mtp-dir" || a == "--mtp-gguf") { opts.mtp_dir = nx(); opts.load_mtp = true; }' in text
    assert 'else if (a == "--lookup") opts.lookup_min_match = std::atoi(nx().c_str());' in text
    assert "std::string dflash2_dir;" in HEADER_OPTS.read_text(encoding="utf-8")
    assert "bool capture_dflash2_taps = false;" in HEADER_OPTS.read_text(encoding="utf-8")
    assert "bool load_mtp = false;" in HEADER_OPTS.read_text(encoding="utf-8")
    assert "int lookup_min_match = 0;" in HEADER_OPTS.read_text(encoding="utf-8")


def test_the_dump_flag_still_parses_as_before() -> None:
    text = MAIN.read_text(encoding="utf-8")
    assert 'else if (a == "--dump-taps") opts.dump_taps_dir = nx();' in text
    # the refusal is a post-parse guard, so the order of --dump-taps and --tensorfold-weights does not matter
    main_text = text[text.index("int main("):]
    at = main_text.index("nc_tensorfold_no_dump_taps_ok(opts.dump_taps_dir")
    assert main_text.index('a == "--dump-taps"') < at
    assert main_text.index("tok.load_auto(") > at


def test_help_is_honest_about_capture() -> None:
    text = MAIN.read_text(encoding="utf-8")
    usage = text[text.index("void print_usage"): text.index("int run_serve")]
    assert "  " + FLAG + " DIR" in usage
    assert "no draft token is made" in usage          # load-only: no DFlash2 drafting path in this build
    assert "block_readout taps" in usage
    assert "must be 1..--chunk tokens" in usage        # one forward is at most one chunk while capture is on
    assert "split into slices of at most --chunk" in usage
    for wired in ("--chat/--prompt, --image, each --bench pp length, the HTTP server (--port)",
                  "stdin --serve protocol"):
        assert wired in usage                          # every long prefill is split, not refused
    assert "Without the flag each forward stays one engine call" in usage
    assert "exceeds max_chunk" not in usage            # the seam removed that limit from the callers
    assert "Exits 2 if" in usage
    assert "combined with --mtp 1, --mtp-dir, --mtp-gguf, --lookup N > 0 or" in usage
    assert "--dump-taps DIR (the dump covers one forward only, so a sliced prefill leaves only" in usage
    assert "its first slice)" in usage
    dump_help = usage[usage.index("  --dump-taps DIR"):usage.index("  --bench ")]
    assert "one forward only" in dump_help
    assert "first internal chunk for embed and blocks" in dump_help      # the mixed points, stated honestly
    assert "its last for the final norm" in dump_help
    assert "forward over --chunk is partial" in dump_help
    assert "not with --tensorfold-weights" in dump_help
    assert "first chunk of the first forward only" not in usage           # the wrong claim must not come back
    assert "generation is untouched" not in usage     # the claims the audit rejected must not come back
    assert "generation is unchanged" not in usage


def test_the_argument_block_still_compiles() -> None:
    command, kind, env = _toolchain()
    if command is None:
        pytest.skip("no C++ compiler: CXX is unset and no c++/g++/clang++ is on PATH, and cl was not found in an MSVC environment")
    cuda = _cuda_include()
    if cuda is None:
        pytest.skip("no CUDA headers (cublas_v2.h): install the CUDA toolkit, or set CUDA_HOME or CUDA_PATH to one")
    result = _compile(command, kind, env, [ROOT / "engine/include", ROOT / "engine/src/nemochonk", cuda], MAIN,
                      warnings=False)
    assert result.returncode == 0, result.stderr[-2000:]


def test_a_built_engine_really_refuses(scratch) -> None:
    """Opt-in: with STRATA_NEMOCHONK_BIN pointing at a built strata-nemochonk, the real argument loop is exercised.
    Only paths that exit before any device work are run: --help, a bad checkpoint dir, and the MTP/lookup refusal."""
    import os
    exe = os.environ.get("STRATA_NEMOCHONK_BIN")
    if not exe or not Path(exe).is_file():
        pytest.skip("set STRATA_NEMOCHONK_BIN to a built strata-nemochonk to run the real CLI")
    help_out = subprocess.run([exe, "--help"], capture_output=True, text=True)
    assert FLAG in help_out.stderr and "split into slices of at most --chunk" in help_out.stderr
    absent = subprocess.run([exe, "--tensorfold-weights", "nope-absent", "--model", "m"], capture_output=True, text=True)
    assert absent.returncode == 2 and "not a directory" in absent.stderr
    good = checkpoint(scratch / "ckpt", with_config=True)
    mtp = subprocess.run([exe, "--model", "m", "--tensorfold-weights", str(good), "--mtp", "1"], capture_output=True, text=True)
    assert mtp.returncode == 2 and "cannot be combined with --mtp" in mtp.stderr
    lookup = subprocess.run([exe, "--lookup", "3", "--tensorfold-weights", str(good), "--model", "m"], capture_output=True, text=True)
    assert lookup.returncode == 2 and "cannot be combined with --lookup" in lookup.stderr
    plain = subprocess.run([exe, "--mtp", "0", "--tensorfold-weights", str(good), "--model", "m"], capture_output=True, text=True)
    assert "cannot be combined" not in plain.stderr                      # --mtp 0 drafts nothing, so it is allowed
    # --dump-taps beside the flag is refused in either order, before any device work; alone it still parses.
    for order in (["--dump-taps", str(scratch / "taps"), "--tensorfold-weights", str(good)],
                  ["--tensorfold-weights", str(good), "--dump-taps", str(scratch / "taps")]):
        dump = subprocess.run([exe, "--model", "m", *order], capture_output=True, text=True)
        assert dump.returncode == 2 and "cannot be combined with --dump-taps" in dump.stderr, order
        assert not (scratch / "taps").exists()                          # nothing was written
    # --dump-taps alone, without --tensorfold-weights, is not refused: the run reaches the tokenizer load (a model
    # directory with no tekken.json), which is before any device work, and writes no dump.
    alone = subprocess.run([exe, "--model", "m", "--dump-taps", str(scratch / "taps-alone")],
                           capture_output=True, text=True)
    assert "cannot be combined" not in alone.stderr
    assert alone.returncode == 1 and "tekken.json" in alone.stderr, alone.stderr[-500:]
    assert not (scratch / "taps-alone").exists()                        # no artifact without a run
    assert "--dump-taps DIR (the dump covers one forward only" in help_out.stderr
    assert "first internal chunk for embed and blocks" in help_out.stderr   # the dump's real scope, in --help too
    # The parsed values decide, so a later --mtp 0 undoes an earlier --mtp-dir (last flag wins, as everywhere else);
    # what runs is what is refused. The run then stops at the tokenizer load, which proves the guard let it through.
    off_again = subprocess.run([exe, "--mtp-dir", "d", "--mtp", "0", "--tensorfold-weights", str(good), "--model", "m"],
                               capture_output=True, text=True)
    assert "cannot be combined" not in off_again.stderr
    info = subprocess.run([exe, "--info", "--mtp-dir", "d", "--tensorfold-weights", str(good), "--model", "m"], capture_output=True, text=True)
    assert info.returncode == 2 and "cannot be combined with --mtp" in info.stderr   # --info does not smuggle it past

# --- --dflash2-draft-probe N: requested N, effective N_eff, 15 produced slots -------------------------------
# The helpers below decide the policy. They are pure, take every fact as an argument and touch no engine state, so
# they are driven directly. Nothing here runs the engine or the CLI.

PROBE = "--dflash2-draft-probe"
INT_MIN = -(2**31)
INT_MAX = 2**31 - 1


def test_the_probe_count_is_one_to_fifteen(driver) -> None:
    for n in (1, 2, 5, 14, 15):
        assert run(driver, "pcount", str(n)) == (0, "ACCEPT"), n
    for n in (16, 17, 255, INT_MAX):
        code, out = run(driver, "pcount", str(n))
        assert code == 7, n
        assert out.startswith("REFUSE ") and PROBE in out and "1..15" in out


def test_an_explicit_zero_is_a_count_error_not_a_quiet_off(driver) -> None:
    """Absent and explicit zero are different questions. N=0 was stated, so it is refused and the message says how
    to switch the probe off, instead of being read as "disabled" and silently measuring nothing."""
    for n in (0, -1, INT_MIN):
        code, out = run(driver, "pcount", str(n))
        assert code == 7, n
        assert "1..15" in out
        assert "omit the flag to disable it" in out


def test_an_absent_flag_is_off_whatever_else_was_parsed(driver) -> None:
    assert run(driver, "probe", "0", "0", "", "1", "5", "out/taps") == (0, "ACCEPT")
    assert run(driver, "pchunk", "0", "0", "0") == (0, "ACCEPT")
    # absent means absent: the count is not read at all, so a nonsense value cannot leak through it
    assert run(driver, "probe", "0", str(INT_MAX), "", "1", "5", "out/taps") == (0, "ACCEPT")


def test_the_probe_needs_the_weights_flag(driver) -> None:
    code, out = run(driver, "probe", "1", "5", "", "0", "0", "")
    assert code == 8 and out.startswith("REFUSE ")
    assert PROBE in out and "--tensorfold-weights" in out and "nothing to probe" in out
    assert run(driver, "probe", "1", "5", "ckpt", "0", "0", "") == (0, "ACCEPT")
    # the weights requirement is answered before the count, so a run with both faults names the missing flag
    code, out = run(driver, "probe", "1", "0", "", "0", "0", "")
    assert code == 8 and "--tensorfold-weights" in out


def test_the_probe_inherits_the_two_conflicts_by_reusing_their_helpers(driver) -> None:
    code, out = run(driver, "probe", "1", "5", "ckpt", "1", "0", "")
    assert code == 8 and "--mtp" in out and "step_mtp_" in out          # the sentence --tensorfold-weights gives
    code, out = run(driver, "probe", "1", "5", "ckpt", "0", "3", "")
    assert code == 8 and "--lookup" in out
    code, out = run(driver, "probe", "1", "5", "ckpt", "0", "0", "out/taps")
    assert code == 8 and "--dump-taps" in out and "partial" in out
    # the inherited sentences are the ones the flag already produces, unchanged
    assert run(driver, "probe", "1", "5", "ckpt", "1", "0", "")[1] == run(driver, "draft", "1", "0")[1]
    assert run(driver, "probe", "1", "5", "ckpt", "0", "3", "")[1] == run(driver, "draft", "0", "3")[1]
    assert run(driver, "probe", "1", "5", "ckpt", "0", "0", "out/taps")[1] == run(driver, "dump", "out/taps")[1]


def test_the_count_fits_the_resolved_chunk_and_not_the_parsed_zero(driver) -> None:
    """--chunk 0 is auto-resolved inside the load (256..4096 from VRAM headroom), so the parsed value is 0 on every
    auto run. The count is judged against the resolved chunk only; a still-0 chunk is refused as unresolved. The
    check is chunk width only, so N=15 passes at chunk=16 even though only five drafts can be filled: the cap is a
    clamp (test_the_effective_count_clamps_at_five...), not part of this refusal."""
    assert run(driver, "pchunk", "1", "5", "6") == (0, "ACCEPT")          # N = max_chunk - 1: the boundary
    assert run(driver, "pchunk", "1", "1", "2") == (0, "ACCEPT")
    assert run(driver, "pchunk", "1", "15", "16") == (0, "ACCEPT")
    assert run(driver, "pchunk", "1", "15", "4096") == (0, "ACCEPT")      # auto resolution picked 4096
    code, out = run(driver, "pchunk", "1", "5", "5")
    assert code == 9 and "max_chunk - 1" in out and "max_chunk=5" in out
    assert "N + 1 = 6" in out                                             # rows one probe chunk would fill
    assert "draft slots plus the base row" in out                         # chunk width, not verified drafts
    assert "not verified drafts" in out


def test_a_probe_wider_than_the_chunk_is_refused_and_never_clamped(driver) -> None:
    """Chunk width is a refusal: a probe that quietly drafted fewer slots than asked would hide a --chunk too small
    for the request. N=15 at chunk=15 is the exact boundary case, and one row short."""
    for chunk in (5, 10, 15, 16):
        assert run(driver, "pchunk", "1", "15", str(chunk))[0] == (9 if chunk < 16 else 0), chunk
    code, out = run(driver, "pchunk", "1", "15", "15")
    assert code == 9 and "N=15" in out and "N + 1 = 16" in out
    assert "N <= max_chunk - 1" in out and "not verified drafts" in out
    assert run(driver, "pchunk", "1", "15", "16") == (0, "ACCEPT")        # 16 rows fit a 16-token chunk


def test_the_effective_count_clamps_at_five_while_the_produced_slots_stay_fifteen(driver) -> None:
    """The live verify cap is a capability of the 6-row target path, not a fault in the request, so it clamps N to
    N_eff. Six, ten and fifteen requested drafts therefore all fill five; one to five are unchanged. The fifteen
    produced slots are a separate figure and never move."""
    for n in (6, 10, 15):
        assert run(driver, "peff", "1", str(n), str(n + 1)) == (0, "5"), n
        assert run(driver, "peff", "1", str(n), "4096") == (0, "5"), n
    for n in (1, 2, 3, 4, 5):
        assert run(driver, "peff", "1", str(n), "4096") == (0, str(n)), n
    assert run(driver, "peff", "1", "15", "6") == (0, "5")               # chunk-1 = 5: both bounds meet at five
    assert run(driver, "peff", "1", "3", "4") == (0, "3")               # chunk-1 below the live cap is respected
    assert run(driver, "peff", "1", "4", "4") == (0, "3")
    assert run(driver, "pprod") == (0, "15")                            # the block's draft slots, whatever N is


def test_an_absent_probe_effective_count_is_zero(driver) -> None:
    assert run(driver, "peff", "0", "15", "4096") == (0, "0")
    assert run(driver, "peff", "0", "15", "0") == (0, "0")


def test_an_unresolved_chunk_is_refused_rather_than_read_as_a_bound(driver) -> None:
    for chunk in (0, -1, INT_MIN):
        code, out = run(driver, "pchunk", "1", "1", str(chunk))
        assert code == 9, chunk
        assert "not resolved yet" in out and PROBE in out
    # no signed subtraction is done on the chunk: INT_MIN is a refusal, never a wrapped bound
    assert run(driver, "pchunk", "1", "1", str(INT_MIN))[0] == 9


def test_the_probe_helpers_exist_in_the_header_and_name_their_numbers() -> None:
    header = (ROOT / "engine/include/strata/nemochonk/nc_tensorfold_cli.hpp").read_text(encoding="utf-8")
    for helper in ("nc_tensorfold_draft_probe_count_ok", "nc_tensorfold_draft_probe_flags_ok",
                   "nc_tensorfold_draft_probe_chunk_ok", "nc_tensorfold_draft_probe_effective_drafts"):
        assert helper + "(" in header
    assert "nc_max_verify_drafts_tensorfold" in header                     # 15 comes from the shared planner
    # the count is draft only: the header says so, and names the live verify cap as unchanged
    assert "DRAFT ONLY" in header and "NOT a claim that N drafts are" in header
    assert "nc_max_verify_drafts_live" in header and "stays" in header
    # requested N, effective N_eff and the 15 produced slots are named as three separate figures
    assert "nc_tensorfold_draft_probe_produced_slots" in header
    assert "REQUESTED N" in header and "EFFECTIVE N_eff" in header and "PRODUCED slots" in header
    # the chunk check is width only, and the effective helper clamps with the live cap
    chunk_gate = header[header.index("// The chunk bound (chunk WIDTH only)"):
                        header.index("inline constexpr int nc_tensorfold_draft_probe_produced_slots")]
    assert "chunk WIDTH only" in chunk_gate or "chunk width only" in chunk_gate
    assert "nc_max_verify_drafts_live" not in chunk_gate
    eff = header[header.index("inline int nc_tensorfold_draft_probe_effective_drafts"):]
    assert "nc_max_verify_drafts(n, resolved_max_chunk, nc_max_verify_drafts_live)" in eff


def test_the_cli_parses_the_probe_and_refuses_after_the_loop() -> None:
    """The arm records presence and the raw count only; every decision waits for the whole list, because
    --tensorfold-weights, --mtp, --lookup and --dump-taps may appear on either side. The count goes through
    parse_i32_safe, never atoi, because atoi cannot report a bad value."""
    text = MAIN.read_text(encoding="utf-8")
    assert FLAG in text and PROBE in text
    arm = text[text.index('else if (a == "--dflash2-draft-probe")'):text.index('else if (a == "--pp")')]
    assert "parse_i32_safe(raw, probe_n)" in arm
    assert "atoi" not in arm
    assert "opts.dflash2_draft_probe = true;" in arm and "opts.dflash2_draft_probe_count = probe_n;" in arm
    assert arm.index("opts.dflash2_draft_probe = true;") > arm.index("return 2;")   # set only after the parse
    main_text = text[text.index("int main("):]
    at = main_text.index("nc_tensorfold_draft_probe_flags_ok(opts.dflash2_draft_probe")
    call = main_text[at:main_text.index("\n    }", main_text.index("return 2;", at))]
    assert "opts.dflash2_draft_probe_count" in call and "opts.dflash2_dir" in call
    assert "opts.load_mtp" in call and "opts.lookup_min_match" in call and "opts.dump_taps_dir" in call
    assert "return 2;" in call
    # after the whole list, before --info, the tokenizer and any device work
    assert main_text.index('a == "--dflash2-draft-probe"') < at
    for later in ("run_info(", "tok.load_auto(", "eng.load("):
        assert main_text.index(later) > at
    for untouched in ("opts.load_mtp", "opts.mtp_dir", "opts.lookup_min_match", "opts.capture_dflash2_taps"):
        assert untouched not in arm                                     # the probe arms nothing


def test_help_reports_the_three_figures_and_the_two_bounds() -> None:
    usage = MAIN.read_text(encoding="utf-8")
    usage = usage[usage.index("void print_usage"): usage.index("int run_serve")]
    # The usage text is a chain of C string literals, so drop the quotes and both the real newlines and the literal
    # \n escapes, then collapse the runs of spaces: an assertion must not depend on where a line wraps in the source.
    usage = usage.replace("\\n", " ").replace('"', " ")
    usage = " ".join(usage.split())
    help_block = usage[usage.index(PROBE): usage.index("--mmproj PATH")]
    assert "1..15" in help_block
    assert "requested N" in help_block and "N_eff" in help_block and "15 draft slots" in help_block
    assert "N_eff = min(N, resolved --chunk - 1, 5)" in help_block
    assert "refused" in help_block and "rather than clamped" in help_block   # chunk width is a refusal
    assert "Draft only" in help_block                                        # nothing is verified
    assert "--tensorfold-weights DIR" in help_block
    assert "Default: off" in help_block
    # the two exit codes are stated apart, because they differ: the chunk gate sits inside NcEngine::load, and a
    # load failure makes main return 1. Claiming exit 2 for the chunk bound would be wrong for --chunk 5 with N=15.
    assert "errors exit 2:" in help_block
    assert "load error and the run exits 1, not 2" in help_block
    assert "Exits 2 when" not in help_block          # the old, wrong claim must not come back


def test_the_chunk_refusal_is_a_load_error_not_an_argument_error() -> None:
    """The chunk gate runs inside NcEngine::load, so its refusal is a load failure: main prints
    "ERROR loading engine" and returns 1. Only the argument-level helpers in main exit 2. Both facts are pinned here,
    on the real source lines, because the help text and the code must agree."""
    main_text = MAIN.read_text(encoding="utf-8")
    engine = ENGINE_CU.read_text(encoding="utf-8")
    load_fail = main_text[main_text.index("if (!eng.load(opts, err)) {"):]
    load_fail = load_fail[:load_fail.index("}")]
    assert "ERROR loading engine" in load_fail and "return 1;" in load_fail
    # the chunk gate is in load(), after the resolved chunk, and not in main's argument section
    assert "nc_tensorfold_draft_probe_chunk_ok(opts.dflash2_draft_probe" in engine
    assert "nc_tensorfold_draft_probe_chunk_ok" not in main_text
    # main's argument-level refusals do exit 2
    arg = main_text[main_text.index("nc_tensorfold_draft_probe_flags_ok(opts.dflash2_draft_probe"):]
    arg = arg[:arg.index("return 2;") + len("return 2;")]
    assert "return 2;" in arg


def test_the_engine_opts_carry_the_probe_as_opt_in() -> None:
    opts = HEADER_OPTS.read_text(encoding="utf-8")
    assert "bool dflash2_draft_probe = false;" in opts
    assert "int dflash2_draft_probe_count = 0;" in opts
    block = opts[opts.index("// Opt-in --dflash2-draft-probe N"):opts.index("bool quiet = false;")]
    assert "does NOT set load_mtp" in block
    # the default path is untouched: both fields sit beside the capture flag, after it
    assert opts.index("bool capture_dflash2_taps = false;") < opts.index("bool dflash2_draft_probe = false;")


def test_the_load_guards_the_probe_and_allocates_history_only_for_it() -> None:
    """Capture alone stays capture alone: with no probe the four history pointers stay null, and the default path is
    byte-identical. The probe allocates exactly the legacy 6-row histories, in both loading branches, without arming
    MTP or lookup."""
    text = ENGINE_CU.read_text(encoding="utf-8")
    assert "nc_tensorfold_draft_probe_flags_ok(opts.dflash2_draft_probe" in text      # argument gate early
    assert "nc_tensorfold_draft_probe_chunk_ok(opts.dflash2_draft_probe" in text      # chunk gate after Tmax
    chunk_gate = text.index("nc_tensorfold_draft_probe_chunk_ok(opts.dflash2_draft_probe")
    assert chunk_gate > text.index("opts_.max_chunk = Tmax;")                        # after the resolution
    flags_gate = text.index("nc_tensorfold_draft_probe_flags_ok(opts.dflash2_draft_probe")
    assert flags_gate < text.index("if (!opts.dflash2_dir.empty()) {")
    assert flags_gate < text.index("impl_->gpus.resize(")                            # before any device setup
    assert "const bool probe_hist = opts.dflash2_draft_probe;" in text
    # the two history allocation conditions, one per loading branch, exactly the legacy 6-row sizes
    assert text.count("opts.lookup_min_match > 0 || probe_hist) {") == 2
    for rows in ("(size_t)6 * cfg_.gdp_q_dim() * 3", "(size_t)6 * cfg_.gdp_k_dim() * 3",
                 "(size_t)6 * cfg_.gdp_v_dim() * 3",
                 "(size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim"):
        assert text.count(rows) == 2, rows                                          # GGUF and safetensors
    # The four allocations spell their row count as the literal 6, and the estimate spells the same count through
    # nc_verify_legacy_rows. That is only honest while the two are the same number, so the plan header is read here
    # and the literal is tied to it: a widening of the legacy row count must fail this test, not drift silently.
    plan = (ROOT / "engine/include/strata/nemochonk/nc_verify_plan.hpp").read_text(encoding="utf-8")
    legacy = plan[plan.index("inline constexpr int nc_verify_legacy_rows ="):
                 plan.index(";", plan.index("inline constexpr int nc_verify_legacy_rows ="))]
    assert legacy.replace(" ", "").endswith("nc_verify_legacy_rows=6")
    assert "nc_verify_legacy_rows==6" in plan.replace(" ", "")
    assert text.count("(size_t)6 * cfg_.gdp_") == 8                                 # q/k/v/ssm x 2 branches
    assert "(uint64_t)cfg_.num_gdp_layers * (uint64_t)nc_verify_legacy_rows" in text  # estimate uses the name
    # the probe arms no drafting: no assignment to the drafting option, and the two allocation lines that mention
    # probe_hist only add a condition - they never set load_mtp, lookup_min_match or mtp.loaded
    assert "opts_.load_mtp =" not in text and "opts_.lookup_min_match =" not in text
    hist_lines = [ln for ln in text.splitlines() if "probe_hist" in ln and "||" in ln]
    assert len(hist_lines) == 2, hist_lines
    for line in hist_lines:
        assert " = " not in line                        # a condition only, never an assignment
    # the history bytes are in the estimate, and the probe gates run before the block loop
    assert "model_bytes += (uint64_t)cfg_.num_gdp_layers * (uint64_t)nc_verify_legacy_rows" in text
    assert text.index("(uint64_t)nc_verify_legacy_rows * (hist_qkv_b + hist_ssm_b)") < text.index("const bool probe_hist")


def test_record_gdp_hist_stays_documented_and_unwired_for_the_probe() -> None:
    """The probe allocates the four history buffers but does not arm the write path: record_gdp_hist is set only by
    step_mtp_impl, around its own trunk verify pass. The header comment says so, and the code must keep saying so -
    a probe that silently recorded history on every forward would change behaviour the default path never had."""
    text = ENGINE_CU.read_text(encoding="utf-8")
    doc = text[text.index("// Arm the GDP history write path."):text.index("bool record_gdp_hist = false;")]
    assert "Only step_mtp_impl sets it today" in doc
    assert "Nothing" in doc and "sets it from the probe yet" in doc
    assert "the draft-step callback contract decides where that bracket starts and ends" in doc
    # exactly two assignments, both inside step_mtp_impl, and none guarded by the probe flag
    assigns = [ln for ln in text.splitlines() if "record_gdp_hist =" in ln and "bool record_gdp_hist" not in ln]
    assert len(assigns) == 2, assigns
    assert any("= true;" in ln for ln in assigns) and any("= false;" in ln for ln in assigns)
    for ln in assigns:
        assert "dflash2_draft_probe" not in ln and "probe_hist" not in ln
    # the write gate itself is unchanged: on, T <= 6 and an ssm_hist present
    assert "const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);" in text
    # and the assignment lives in the MTP step, after the history-recording note it belongs to
    step = text.index("bool NcEngine::step_mtp_impl(")
    assert step < text.index("impl_->record_gdp_hist = true;")
    assert text.index("impl_->record_gdp_hist = true;") < text.index("impl_->record_gdp_hist = false;")


def test_rollback_descriptors_are_rebuilt_when_their_pointers_change() -> None:
    """Each descriptor pairs a restore destination (q_conv .. ssm) with a history source (q_conv_hist .. ssm_hist),
    and the block was built lazily and never invalidated. A probe load that allocates histories an earlier build did
    not have must rebuild it instead of copying through stale pointers, so the signature covers BOTH sides."""
    text = ENGINE_CU.read_text(encoding="utf-8")
    assert "uint64_t rb_desc_sig = 0;" in text
    assert "if (g.d_rb_desc != nullptr && g.rb_desc_sig != rb_sig) {" in text
    start = text.index("uint64_t rb_sig = 1469598103934665603ull;")
    block = text[start:text.index("if (g.d_rb_desc == nullptr) {", start)]
    for both in ("gs.q_conv", "gs.q_conv_hist", "gs.k_conv", "gs.k_conv_hist",
                 "gs.v_conv", "gs.v_conv_hist", "gs.ssm", "gs.ssm_hist"):
        assert both in block, both
    # the descriptor really has two pointer sides, so hashing only one would be incomplete
    desc = (ROOT / "engine/src/nemochonk/nc_kernels.cuh").read_text(encoding="utf-8")
    d = desc[desc.index("struct NcRollbackDesc {"):]
    d = d[:d.index("};")]
    assert "void* dst;" in d and "const void* hist;" in d
    assert "g.rb_desc_sig = rb_sig;" in text                                        # published with the build
    assert "rb_desc_sig = 0;" in text                                               # released with the free
    assert text.count("rb_desc_sig") >= 4


# --- --dflash2-draft-probe-device-state: the probe's device-local seq/probs plan -----------------------------
# The flag shapes a probe and nothing else. It has no helper of its own (the argument helpers cannot carry it: the
# bench check has no parameter for it, and the probe helper answers true without looking when no probe is present),
# so its two refusals are explicit blocks in main and one parity block in load(). The pins below hold both the CLI
# and the load refusal, and the plan the option produces is exercised in the C++ buffer/selector tests.

DEVICE_STATE = "--dflash2-draft-probe-device-state"


def test_the_device_state_flag_parses_beside_the_probe_and_takes_no_value() -> None:
    text = MAIN.read_text(encoding="utf-8")
    assert DEVICE_STATE in text
    arm = text[text.index('else if (a == "--dflash2-draft-probe")'):
               text.index('else if (a == "--pp")')]
    # its own arm, after the probe's closing brace and before --pp, setting one field and consuming nothing
    assert 'else if (a == "--dflash2-draft-probe-device-state") opts.dflash2_probe_device_state = true;' in arm
    assert arm.index("--dflash2-draft-probe-device-state") > arm.index("opts.dflash2_draft_probe_count = probe_n;")
    device_arm = arm[arm.index('else if (a == "--dflash2-draft-probe-device-state")'):]
    assert "nx()" not in device_arm                     # no value
    assert "parse_i32_safe" not in device_arm and "atoi" not in device_arm
    assert "return 2;" not in device_arm                 # nothing to refuse while parsing


def test_the_device_state_flag_is_refused_alone_and_with_bench() -> None:
    text = MAIN.read_text(encoding="utf-8")
    main_text = text[text.index("int main("):]
    at = main_text.index("nc_dflash2_probe_bench_flags_ok(opts.dflash2_draft_probe")
    block = main_text[at:main_text.index("if (do_info)", at)]
    assert "opts.dflash2_probe_device_state && !opts.dflash2_draft_probe" in block
    assert "opts.dflash2_probe_device_state && do_bench" in block
    assert block.count("return 2;") >= 3                 # the two new refusals join the probe's own ones
    # both come after the whole list is parsed, before --info, the tokenizer and any device work
    assert main_text.index('a == "--dflash2-draft-probe-device-state"') < at
    for later in ("run_info(", "tok.load_auto(", "eng.load("):
        assert main_text.index(later) > at


def test_the_device_state_flag_reaches_the_plan_only_through_a_plan_fact() -> None:
    """The flag is not read at allocation time or at request time: it becomes a session plan fact, which the session
    turns into the plan option. So the plan a session validated is the one source of truth, and the gate reads the
    plan, never the flag."""
    opts = HEADER_OPTS.read_text(encoding="utf-8")
    assert "bool dflash2_probe_device_state = false;" in opts
    assert opts.index("bool dflash2_draft_probe = false;") < opts.index("bool dflash2_probe_device_state = false;")
    owner = (ROOT / "engine/include/strata/nemochonk/nc_dflash2_buffer_owner.hpp").read_text(encoding="utf-8")
    facts = owner[owner.index("struct Dflash2OwnerFacts {"):]
    facts = facts[:facts.index("};")]
    assert "bool device_local_state = false;" in facts
    session = (ROOT / "engine/src/nemochonk/nc_dflash2_session.hpp").read_text(encoding="utf-8")
    assert "plan_opts.seq_probs_device_local = facts_in.device_local_state;" in session
    engine = ENGINE_CU.read_text(encoding="utf-8")
    assert "session_facts.device_local_state = opts_.dflash2_probe_device_state;" in engine
    # the load-side parity refusal exists, before any device setup, and the message names the probe
    gate = engine[engine.index("nc_tensorfold_draft_probe_flags_ok(opts.dflash2_draft_probe"):
                  engine.index("if (!opts.dflash2_dir.empty()) {")]
    assert "opts.dflash2_probe_device_state && !opts.dflash2_draft_probe" in gate
    assert "return false;" in gate
    assert engine.index("nc_tensorfold_draft_probe_flags_ok(opts.dflash2_draft_probe") < \
        engine.index("impl_->gpus.resize(")


def test_help_documents_the_device_state_flag_and_keeps_the_default() -> None:
    usage = MAIN.read_text(encoding="utf-8")
    usage = usage[usage.index("void print_usage"): usage.index("int run_serve")]
    usage = usage.replace("\\n", " ").replace('"', " ")
    usage = " ".join(usage.split())
    help_block = usage[usage.index(DEVICE_STATE): usage.index("--mmproj PATH")]
    assert "seq and probs" in help_block
    assert "device buffers" in help_block
    assert "copy" in help_block
    assert "gfx906" in help_block and "ROCm 6.1" in help_block          # the stack it exists for
    assert "flush or invalidate" in help_block                          # why the mapped plan refuses
    assert "Exits 2" in help_block and "without " + PROBE + " N" in help_block
    assert "--bench" in help_block
    assert "Default: off" in help_block
    assert "unchanged" in help_block or "Without this flag" in help_block


def test_the_probe_header_says_which_mode_is_wired_after_the_option() -> None:
    """The three headers that documented the old gap must now say what the option changes and what stays refused."""
    wiring = (ROOT / "engine/include/strata/nemochonk/nc_dflash2_draft_probe_wiring.hpp").read_text(encoding="utf-8")
    assert "seq_probs_device_local" in wiring
    assert "seq_host_is_probe_staging" in wiring and "probs_host_is_probe_staging" in wiring
    assert "seq_plan_ownership" in wiring and "probs_plan_ownership" in wiring
    assert "HIP has no" in wiring and "flush or invalidate" in wiring
    step = (ROOT / "engine/include/strata/nemochonk/nc_dflash2_draft_step.hpp").read_text(encoding="utf-8")
    assert "seq_probs_device_local" in step
    assert "plan-ownership gap" not in step                             # the gap is closed, not restated
    selector = (ROOT / "engine/include/strata/nemochonk/nc_dflash2_selector_launch.hpp").read_text(encoding="utf-8")
    assert "device_local_ok" in selector
    assert "disagree on ownership" in selector
