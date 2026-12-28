"""The opt-in host-RAM budget entry of the NemoChonk GGUF engine, `--host-experts-gb F`.

Every decision the flag makes lives in the CUDA-free header engine/include/strata/nemochonk/
nc_host_expert_budget.hpp, so this file compiles a small driver against that header and RUNS it: the value rule, the
parse and the placement planner are exercised for real, not read off the source. The wiring in nc_main.cpp (where the
parse branch and the after-loop refusal sit in main()), nc_engine.hpp (the option and the report fields) and
nc_engine.cu (the accessor guards, the one blob reader, the four call sites, the forced staging block, the refusal
placement) are pinned in the source, because none of that links without a GPU engine. No GPU, no model, no network.

The flag is a cap in GiB on the summed host expert arena over every MoE layer, the MTP layer included. It is spent in
two phases, host-only experts first, because an expert with no VRAM slot has nowhere else to run, while a VRAM
resident only wants the host slice as a cheap promotion source. Residency is carried by a SIZE_MAX sentinel, never by
offset 0, so expert 0 keeps offset 0 and an unplaced slice can never be read as expert 0. Unset (-1) must behave and
print exactly as before, and the full-budget case is pinned byte for byte against the loader's historical layout.
"""
from __future__ import annotations

import contextlib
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
HEADER = ROOT / "engine/include/strata/nemochonk/nc_host_expert_budget.hpp"
GROUPED = ROOT / "engine/include/strata/nemochonk/nc_grouped_tokens.hpp"
KERNELS_CU = ROOT / "engine/src/nemochonk/nc_kernels.cu"
FLAG = "--host-experts-gb"
# Build artifacts live in an ignored folder inside the checkout (no /tmp), never in engine/build.
SCRATCH_ROOT = ROOT / ".pytest_cache" / "root-regress"
KEEP = ROOT / "out" / "host_ram_budget_pytest_20261228"


@contextlib.contextmanager
def _scratch(name):
    """A unique folder per call under the ignored project-local scratch root, removed on success and on failure."""
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=name + "-", dir=str(SCRATCH_ROOT)))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _cxx_command():
    """The token list CXX names, or None when it names no compiler (a Windows path with spaces survives)."""
    raw = os.environ.get("CXX", "").strip()
    if not raw:
        return None
    whole = raw.strip('"')
    if Path(whole).is_file():
        return [whole]
    for posix in (True, False):
        try:
            parts = [p.strip('"') for p in shlex.split(raw, posix=posix) if p.strip('"')]
        except ValueError:
            continue
        if parts and (shutil.which(parts[0]) or Path(parts[0]).is_file()):
            return parts
    return None


def _toolchain():
    parts = _cxx_command()
    if parts:
        return parts
    for name in ("c++", "g++", "clang++"):
        exe = shutil.which(name)
        if exe:
            return [exe]
    return None


NL = chr(10)
QUOTE = chr(34)
BQ = chr(96)

# The driver is written line by line so that the C escapes never collide with Python's own: NL is a real newline
# inside the C string literals, and the C source file itself is the joined lines.
DRIVER_LINES = [
    "#include " + QUOTE + "strata/nemochonk/nc_grouped_tokens.hpp" + QUOTE,
    "#include " + QUOTE + "strata/nemochonk/nc_host_expert_budget.hpp" + QUOTE,
    "#include <cstdio>",
    "#include <cstdlib>",
    "#include <limits>",
    "#include <string>",
    "#include <vector>",
    "",
    "using namespace strata::nemochonk;",
    "",
    "static uint64_t mib(uint64_t n) { return n << 20; }",
    "static uint64_t gib(uint64_t n) { return n << 30; }",
    "",
    "int main(int argc, char** argv) {",
    '    const std::string mode = (argc >= 2) ? argv[1] : "";',
    "    std::string err;",
    '    if (mode == "value") {',
    "        if (argc < 3) return 5;",
    "        double v = 0.0;",
    '        if (!nc_parse_host_experts_gb(argv[2], v, err)) { std::printf("REFUSE %s", err.c_str()); return 3; }',
    '        std::printf("ACCEPT %.17g", v);',
    "        return 0;",
    "    }",
    '    if (mode == "plan") {',
    '        /* plan <experts> <sizeMiB> <capMiB, -1 = no cap> <vramCopyCount> [hotOrder] */',
    "        if (argc < 6) return 5;",
    "        const int E = std::atoi(argv[2]);",
    "        const uint64_t total = mib((uint64_t)std::atoll(argv[3]));",
    "        const long long cap_mib = std::atoll(argv[4]);",
    "        const int vram_copies = std::atoi(argv[5]);",
    "        std::vector<NcHostExpertSizes> sz((size_t)E);",
    "        for (int e = 0; e < E; ++e) sz[(size_t)e] = {total, total * 3 / 4, total / 8, total / 8};",
    "        std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);",
    "        for (int e = 0; e < vram_copies && e < E; ++e) klass[(size_t)e] = NcHostExpertClass::VramCopy;",
    "        std::vector<int> order((size_t)E);",
    "        for (int e = 0; e < E; ++e) order[(size_t)e] = e;",
    "        if (argc >= 7) {",
    "            order.clear();",
    "            const std::string list = argv[6];",
    "            size_t at = 0;",
    "            while (at <= list.size()) {",
    "                const size_t comma = list.find(',', at);",
    "                const size_t len = (comma == std::string::npos) ? std::string::npos : comma - at;",
    "                order.push_back(std::atoi(list.substr(at, len).c_str()));",
    "                if (comma == std::string::npos) break;",
    "                at = comma + 1;",
    "            }",
    "        }",
    "        const uint64_t cap = (cap_mib < 0) ? std::numeric_limits<uint64_t>::max() : mib((uint64_t)cap_mib);",
    "        const NcHostArenaLayout lay = nc_plan_host_arena(sz, klass, order, cap, 64);",
    '        std::printf("arena=%llu resident=%d streamed=%d resident_bytes=%llu streamed_bytes=%llu '
    'vc_resident=%d vc_needed=%d host_only_resident=%d' + chr(92) + 'n",',
    "                    (unsigned long long)lay.arena_bytes, lay.resident_host_only, lay.streamed_host_only(),",
    "                    (unsigned long long)lay.resident_host_only_bytes,",
    "                    (unsigned long long)lay.streamed_host_only_bytes(),",
    "                    lay.resident_vram_copy, lay.needed_vram_copy, lay.resident_host_only);",
    '        std::printf("offsets=");',
    "        for (int e = 0; e < E; ++e) {",
    '            if (lay.w1_off[(size_t)e] == nc_host_expert_not_resident) std::printf("S");',
    '            else std::printf("%llu", (unsigned long long)lay.w1_off[(size_t)e]);',
    '            if (e + 1 < E) std::printf(",");',
    "        }",
    '        std::printf("' + chr(92) + 'n");',
    "        return 0;",
    "    }",
    '    if (mode == "report") {',
    "        /* report <capGiB> <arenaGiB> <hoRes> <hoTot> <hoResMiB> <vcRes> <vcTot> <vcResMiB> <streamed> <streamedMiB> */",
    "        if (argc < 12) return 5;",
    "        const std::string line = nc_host_budget_report_line(",
    "            gib((uint64_t)std::atoll(argv[2])), gib((uint64_t)std::atoll(argv[3])),",
    "            std::atoi(argv[4]), std::atoi(argv[5]), mib((uint64_t)std::atoll(argv[6])),",
    "            std::atoi(argv[7]), std::atoi(argv[8]), mib((uint64_t)std::atoll(argv[9])),",
    "            std::atoi(argv[10]), mib((uint64_t)std::atoll(argv[11])));",
    '        std::printf("%s", line.c_str());',
    "        return 0;",
    "    }",
    '    if (mode == "zerofit") {',
    "        if (argc < 4) return 5;",
    "        const std::string msg = nc_host_budget_zero_fit_error(",
    "            gib((uint64_t)std::atoll(argv[2])), mib((uint64_t)std::atoll(argv[3])));",
    '        std::printf("%s", msg.c_str());',
    "        return 0;",
    "    }",
    '    if (mode == "grp") {',
    '        /* grp <tcShape 0|1> <tcOk 0|1>: the cold-stage group cap and the use_tc flag, as one decision */',
    "        if (argc < 4) return 5;",
    "        const NcMxfp4GroupedPlan p = nc_plan_mxfp4_grouped(std::atoi(argv[2]) != 0, std::atoi(argv[3]) != 0);",
    '        std::printf("max_tokens=%d use_tc=%d", p.max_tokens, (int)p.use_tc);',
    "        return 0;",
    "    }",
    '    if (mode == "below") {',
    "        if (argc < 4) return 5;",
    "        const uint64_t cap = mib((uint64_t)std::atoll(argv[2]));",
    "        const uint64_t min_eb = mib((uint64_t)std::atoll(argv[3]));",
    '        std::printf("%d", (int)nc_host_budget_below_one_expert(cap, min_eb));',
    "        return 0;",
    "    }",
    '    if (mode == "totalvalue") {',
    "        if (argc < 3) return 5;",
    "        double v = 0.0;",
    '        if (!nc_parse_host_total_gb(argv[2], v, err)) { std::printf("REFUSE %s", err.c_str()); return 3; }',
    '        std::printf("ACCEPT %.17g", v);',
    "        return 0;",
    "    }",
    '    if (mode == "totalcap") {',
    "        /* totalcap <totalMiB> <nonArenaMiB> <expertsMiB, -1 = unset> */",
    "        if (argc < 5) return 5;",
    "        const uint64_t total = mib((uint64_t)std::atoll(argv[2]));",
    "        const uint64_t non_arena = mib((uint64_t)std::atoll(argv[3]));",
    "        const long long exp_mib = std::atoll(argv[4]);",
    "        const bool experts_set = exp_mib >= 0;",
    "        const uint64_t experts = experts_set ? mib((uint64_t)exp_mib) : 0;",
    '        std::printf("%llu", (unsigned long long)nc_host_total_arena_cap(total, non_arena, experts, experts_set));',
    "        return 0;",
    "    }",
    '    if (mode == "totalzerofit") {',
    "        if (argc < 6) return 5;",
    "        const std::string msg = nc_host_total_zero_fit_error(mib((uint64_t)std::atoll(argv[2])),",
    "            mib((uint64_t)std::atoll(argv[3])), mib((uint64_t)std::atoll(argv[4])),",
    "            mib((uint64_t)std::atoll(argv[5])));",
    '        std::printf("%s", msg.c_str());',
    "        return 0;",
    "    }",
    '    if (mode == "totalexceeded") {',
    "        if (argc < 6) return 5;",
    "        const std::string msg = nc_host_total_exceeded_error(mib((uint64_t)std::atoll(argv[2])),",
    "            mib((uint64_t)std::atoll(argv[3])), mib((uint64_t)std::atoll(argv[4])), argv[5]);",
    '        std::printf("%s", msg.c_str());',
    "        return 0;",
    "    }",
    '    if (mode == "poolbytes") {',
    "        if (argc < 7) return 5;",
    "        std::printf(\"%llu\", (unsigned long long)nc_host_cpu_pool_bytes(",
    "            std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]),",
    "            std::atoi(argv[6])));",
    "        return 0;",
    "    }",
    '    if (mode == "cpbytes") {',
    "        if (argc < 7) return 5;",
    "        std::printf(\"%llu\", (unsigned long long)nc_host_prefix_checkpoint_bytes(",
    "            std::atoi(argv[2]), std::atoi(argv[3]), (uint64_t)std::atoll(argv[4]),",
    "            std::atoi(argv[5]), std::atoi(argv[6])));",
    "        return 0;",
    "    }",
    '    if (mode == "reporttotal") {',
    "        /* reporttotal <capGiB> <arenaGiB> <totalCapGiB> <totalUsedMiB> */",
    "        if (argc < 6) return 5;",
    "        const std::string line = nc_host_budget_report_line(",
    "            gib((uint64_t)std::atoll(argv[2])), gib((uint64_t)std::atoll(argv[3])), 1, 1, mib(1024),",
    "            0, 0, 0, 0, 0, gib((uint64_t)std::atoll(argv[4])), mib((uint64_t)std::atoll(argv[5])));",
    '        std::printf("%s", line.c_str());',
    "        return 0;",
    "    }",
    "    return 5;",
    "}",
]
DRIVER = NL.join(DRIVER_LINES) + NL


@pytest.fixture(scope="module")
def driver() -> Path:
    command = _toolchain()
    if command is None:
        pytest.skip("no C++ compiler: CXX is unset and no c++/g++/clang++ is on PATH")
    with _scratch("host-expert-budget") as folder:
        source = folder / "driver.cpp"
        source.write_text(DRIVER, encoding="utf-8")
        exe = folder / "driver"
        build = subprocess.run([*command, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror",
                                "-I" + str(ROOT / "engine/include"), str(source), "-o", str(exe)],
                               capture_output=True, text=True)
        assert build.returncode == 0, build.stderr[-2000:]
        # The built driver is kept beside the other artifacts under out/ before the scratch folder is removed, so a
        # failing case can be re-run by hand without rebuilding.
        KEEP.mkdir(parents=True, exist_ok=True)
        kept = KEEP / "driver"
        shutil.copy2(exe, kept)
        yield kept


def run(exe: Path, *args: str) -> tuple[int, str]:
    done = subprocess.run([str(exe), *args], capture_output=True, text=True)
    return done.returncode, done.stdout


def plan_args(exe: Path, *args: str) -> tuple[dict, list]:
    code, out = run(exe, "plan", *args)
    assert code == 0, out
    head, _, offsets = out.partition(NL)
    fields = {}
    for part in head.split():
        key, sep, value = part.partition("=")
        if sep:
            fields[key] = value
    tail = offsets.partition("offsets=")[2]
    parsed = ["S" if v == "S" else int(v) for v in tail.strip().split(",") if v]
    return fields, parsed


# --- the value rule: exactly -1, or a positive number of GiB, nothing else -----------------------------------

def test_minus_one_is_the_only_off_spelling(driver) -> None:
    """-1 means "no cap" and must be accepted; a typo must never pass for a limit, so the accepted spellings are
    numbers only and there is no "auto" or "off" word."""
    assert run(driver, "value", "-1") == (0, "ACCEPT -1")
    for word in ("auto", "off", "none", "unlimited", "1-", "1e999", "nan", "inf", "-inf"):
        code, out = run(driver, "value", word)
        assert code == 3, word
        assert out.startswith("REFUSE ") and FLAG in out, word


def test_the_minus_one_acceptance_is_the_value_rule_not_a_lucky_parse(driver) -> None:
    """The planner and the CLI share one rule: -1 is accepted, and the first value below -1 is not."""
    for good in ("-1", "0.5", "24", "1e-3", "64"):
        code, out = run(driver, "value", good)
        assert code == 0 and out.startswith("ACCEPT "), good
    for bad in ("-1.0001", "-2", "-0.5"):
        code, out = run(driver, "value", bad)
        assert code == 3 and "positive number of GiB" in out, bad


def test_positive_values_are_accepted_and_zero_is_not(driver) -> None:
    code, out = run(driver, "value", "24")
    assert (code, out) == (0, "ACCEPT 24")
    code, out = run(driver, "value", "0.25")
    assert code == 0 and out == "ACCEPT 0.25"
    for bad in ("0", "-0", "0.0", "-2", "-1.5", "-100"):
        code, out = run(driver, "value", bad)
        assert code == 3, bad
        assert "positive number of GiB" in out and "or -1 for no cap" in out, bad


def test_garbage_is_a_number_error_with_the_flag_named(driver) -> None:
    for bad in ("", "12x", "x12", "1,5", "1 2"):
        code, out = run(driver, "value", bad)
        assert code == 3, repr(bad)
        assert "needs a number of GiB" in out and "(-1 = no cap)" in out, repr(bad)


# --- the planner ---------------------------------------------------------------------------------------------

def test_a_full_budget_reproduces_todays_layout_byte_for_byte(driver) -> None:
    """The default path (no cap) must place every needed expert in ascending index at 64-byte alignment, expert 0 at
    offset 0, exactly as the loader always did. This is the case that keeps the unset path identical."""
    fields, offsets = plan_args(driver, "8", "4", "-1", "0")
    assert offsets == [e * (4 << 20) for e in range(8)]
    assert fields["resident"] == "8" and fields["streamed"] == "0"
    assert int(fields["arena"]) == 8 * (4 << 20)
    assert int(fields["resident_bytes"]) == 8 * (4 << 20)
    assert offsets[0] == 0
    assert "S" not in offsets


def test_a_cap_keeps_the_hot_head_and_sentinels_the_tail(driver) -> None:
    """Two experts fit: the two hottest in the loader's order are resident, everything else is SIZE_MAX, and the
    offsets are assigned in ascending index over the selected set, so expert 0 can be a sentinel."""
    fields, offsets = plan_args(driver, "8", "4", "8", "0", "5,2,7,0,1,3,4,6")
    assert fields["resident"] == "2" and fields["streamed"] == "6"
    assert offsets[2] == 0                              # the lowest index of the selected set takes offset 0
    assert offsets[5] == 4 << 20                        # the other resident follows it
    assert offsets[7] == "S" and offsets[0] == "S"
    assert int(fields["streamed_bytes"]) == 6 * (4 << 20)


def test_a_budget_of_one_gib_places_exactly_what_fits(driver) -> None:
    fields, offsets = plan_args(driver, "4", "2", "8", "0")
    assert offsets == [0, 2 << 20, 4 << 20, 6 << 20]
    assert fields["resident"] == "4" and fields["streamed"] == "0"


def test_a_budget_below_one_expert_streams_all_of_them(driver) -> None:
    """The planner keeps its contract (a layout, not a refusal); the loader is what refuses this case, before it
    allocates an arena of zero bytes."""
    fields, offsets = plan_args(driver, "4", "8", "1", "0")
    assert fields["arena"] == "0" and fields["resident"] == "0" and fields["streamed"] == "4"
    assert offsets == ["S"] * 4
    assert fields["host_only_resident"] == "0"


def test_an_empty_needed_set_is_a_layout_not_a_refusal(driver) -> None:
    fields, offsets = plan_args(driver, "0", "4", "-1", "0")
    assert fields["arena"] == "0" and fields["resident"] == "0" and fields["streamed"] == "0"
    assert offsets == []


def test_vram_copies_never_take_bytes_from_a_host_only_expert(driver) -> None:
    """Two phases: every host-only expert is placed first, so a hotter VRAM resident cannot push one into
    streaming. Only the remainder of the cap goes to the promotion sources."""
    # Eight experts of 4 MiB, two of them VRAM copies (indices 0 and 1, the hottest), cap 8 MiB: the six
    # host-only experts come first, so the two VRAM copies get nothing.
    fields, offsets = plan_args(driver, "8", "4", "8", "2", "0,1,2,3,4,5,6,7")
    assert fields["resident"] == "2"
    assert offsets[0] == "S" and offsets[1] == "S"
    assert offsets[2] != "S"
    assert fields["vc_resident"] == "0"
    # With room for all six host-only experts the leftover is 8 MiB: both VRAM copies fit, and nothing streams.
    fields, offsets = plan_args(driver, "8", "4", "32", "2", "0,1,2,3,4,5,6,7")
    assert fields["streamed"] == "0"
    assert offsets[0] != "S" and offsets[1] != "S"
    assert fields["vc_resident"] == "2"


def test_the_24_gib_case_places_every_host_only_expert(driver) -> None:
    """The operator case scaled: a cap that holds every host-only expert streams nothing, and the leftover is what
    the VRAM residents get."""
    # 600 host-only experts of 4 MiB are 2.34 GiB; a 3 GiB cap holds them all and still has 660 MiB for the
    # 100 VRAM copies (400 MiB), so nothing streams.
    fields, offsets = plan_args(driver, "600", "4", "3072", "100")
    assert fields["streamed"] == "0" and fields["host_only_resident"] == "500"
    assert fields["vc_resident"] == "100"


def test_a_tight_budget_spends_nothing_on_vram_copies(driver) -> None:
    # 1 GiB holds 256 of the 500 host-only experts, so the streamed remainder is 244 and the 100 VRAM copies
    # get nothing.
    fields, offsets = plan_args(driver, "600", "4", "1024", "100")
    assert fields["resident"] == "256"
    assert fields["vc_resident"] == "0"
    assert fields["streamed"] == "244"
    assert int(fields["streamed_bytes"]) == 244 * (4 << 20)


def test_a_layer_that_finds_nothing_left_plans_all_sentinels(driver) -> None:
    """The remainder a later GPU or layer sees can be zero or smaller than one expert (hardware case 2026-12-28).
    That is a layout of sentinels with an empty arena, never a refusal: the experts stream."""
    for cap_mib in ("0", "1", "3"):
        fields, offsets = plan_args(driver, "16", "4", cap_mib, "0")
        assert fields["arena"] == "0", cap_mib
        assert fields["resident"] == "0" and fields["host_only_resident"] == "0", cap_mib
        assert fields["streamed"] == "16", cap_mib
        assert int(fields["streamed_bytes"]) == 16 * (4 << 20), cap_mib
        assert offsets == ["S"] * 16, cap_mib


# --- the cold-stage group size (the 2026-12-28 gfx906 bug) ------------------------------------------------------

def test_the_cold_group_stays_at_eight_tokens_without_tensor_cores(driver) -> None:
    """A TC-shaped mxfp4 group is 64 tokens ONLY where the TC kernels exist. On gfx906 nc_tc_ok is false and the
    WMMA grouped kernels are compiled out, so a 64-token group would reach the non-TC kernels, whose s_toks[8]
    holds 8 token ids and whose accumulation stops at 8: LDS past the array and tokens 8..63 dropped."""
    assert run(driver, "grp", "1", "0") == (0, "max_tokens=8 use_tc=0")      # gfx906 / HIP: the bug case
    assert run(driver, "grp", "0", "0") == (0, "max_tokens=8 use_tc=0")
    assert run(driver, "grp", "0", "1") == (0, "max_tokens=8 use_tc=0")      # not a TC shape: no 64 anywhere
    assert run(driver, "grp", "1", "1") == (0, "max_tokens=64 use_tc=1")     # sm_80+ with a TC shape


def test_the_cold_cap_and_the_use_tc_flag_are_the_same_decision(driver) -> None:
    """The cap must never outrun the kernels the flag selects: 64 tokens only together with use_tc, and never
    a TC flag above the non-TC capacity the other way round."""
    for shape in ("0", "1"):
        for ok in ("0", "1"):
            code, out = run(driver, "grp", shape, ok)
            assert code == 0, (shape, ok)
            fields = dict(part.split("=") for part in out.split())
            assert int(fields["max_tokens"]) <= (64 if fields["use_tc"] == "1" else 8), (shape, ok, fields)
            assert fields["max_tokens"] == ("64" if fields["use_tc"] == "1" else "8"), (shape, ok, fields)


# --- messages -------------------------------------------------------------------------------------------------

def test_the_report_line_names_every_field_in_order(driver) -> None:
    code, out = run(driver, "report", "24", "24", "7672", "7672", "25634", "38", "6664", "123", "0", "0")
    assert code == 0
    assert out.startswith("[nc] Host expert budget: 24.00 GiB | host-only 7672/7672 resident (")
    assert "GiB) | vram copies 38/6664 (" in out
    assert "GiB, promotion source) | arena 24.00 GiB total | streamed 0 experts (0.00 GiB)" in out
    code, out = run(driver, "report", "12", "12", "3856", "7672", "12300", "0", "6664", "0", "3816", "12163")
    assert "host-only 3856/7672 resident" in out and "streamed 3816 experts" in out
    assert "vram copies 0/6664 (0.00 GiB, promotion source)" in out
    code, out = run(driver, "report", "1", "0", "0", "4", "0", "0", "0", "0", "4", "32")
    assert "host-only 0/4 resident (0.00 GiB)" in out and "arena 0.00 GiB total" in out


def test_the_zero_fit_refusal_names_cap_and_smallest_expert(driver) -> None:
    """The helper's own wording is pinned; 3194 MiB is an example expert size passed in bytes, not a model value."""
    code, out = run(driver, "zerofit", "1", "3194")
    assert code == 0
    assert FLAG in out and "too small for this model" in out
    assert "cap 1.00 GiB" in out
    assert "smallest needed expert 3.12 GiB" in out
    assert "raise it or leave it unset" in out
    assert "left" not in out          # the refusal is about the cap, not about what an earlier layer spent


def test_the_refusal_compares_the_cap_with_one_expert_and_never_the_remainder(driver) -> None:
    """The 2026-12-28 hardware failure: a 12 GiB cap on two GPUs refused at load because GPU 0 had spent the cap
    and GPU 1 saw 0 left. The rule is the model-wide smallest expert against the cap, so every cap that fits one
    expert proceeds and later GPUs stream. The expert sizes below are example values in MiB, not model figures:
    3194 MiB is whatever number the test feeds the rule."""
    for cap_mib, example_expert_mib, refused in (("1024", "3194", "1"),    # cap below one expert: refused
                                                 ("3194", "3194", "0"),    # exactly one expert: accepted
                                                 ("12288", "3194", "0"),   # the hardware case: accepted, streams
                                                 ("1024", "0", "0")):      # no routed expert: nothing to refuse
        code, out = run(driver, "below", cap_mib, example_expert_mib)
        assert code == 0 and out == refused, (cap_mib, example_expert_mib, out)


# --- the wiring in the sources --------------------------------------------------------------------------------

def test_the_cli_parses_through_a_safe_parser_and_refuses_after_the_loop() -> None:
    """atof cannot fail, so a typo in a RAM cap must not reach the option: the arm uses parse_f64_safe and reads the
    raw text once (nx() advances the cursor). The value rule is judged after the whole list, so flag order is free."""
    text = MAIN.read_text(encoding="utf-8")
    assert "bool parse_f64_safe(const std::string& s, double& out) {" in text
    arm = text[text.index('a == "--host-experts-gb"'):text.index('a == "--vram-reserve-gb"')]
    assert "parse_f64_safe(raw, hv)" in arm
    assert "atof" not in arm                            # atof cannot report a bad value
    assert arm.count("= nx();") == 1                    # the argument is read exactly once
    assert "opts.host_experts_cap_gib = hv;" in arm
    assert "return 2;" in arm
    assert arm.index("opts.host_experts_cap_gib = hv;") > arm.index("return 2;")   # set only after the parse

    main_text = text[text.index("int main("):]
    start = main_text.index("if (!nc_host_experts_gb_value_ok(opts.host_experts_cap_gib")
    at = start
    guard = main_text[start:main_text.index("return 2;", start)]
    assert "nc_host_experts_gb_value_ok(opts.host_experts_cap_gib, hb_err)" in guard
    for later in ("run_info(", "tok.load_auto(", "eng.load("):
        assert main_text.index(later) > at              # refused before --info, the tokenizer and device work


def test_the_help_text_next_to_the_vram_cap_states_the_default() -> None:
    usage = MAIN.read_text(encoding="utf-8")
    usage = usage[usage.index("void print_usage"): usage.index("int run_serve")]
    flat = " ".join(usage.replace(chr(92) + "n", " ").replace('"', " ").split())
    block = flat[flat.index(FLAG + " F"): flat.index("--vram-reserve-gb F")]
    assert "Cap the host RAM expert arenas" in block
    assert "all MoE layers together" in block
    assert "read from the GGUF on demand" in block
    assert "-1 = no cap, default" in block


def test_the_option_and_the_report_fields_live_in_the_engine_header() -> None:
    opts = HEADER_OPTS.read_text(encoding="utf-8")
    assert "double host_experts_cap_gib = -1.0;" in opts
    assert opts.index("double vram_experts_cap_gib = -1.0;") < opts.index("double host_experts_cap_gib = -1.0;")
    for field in ("host_file_streams", "host_file_stream_bytes"):
        assert field in opts
    for field in ("host_budget_set", "host_budget_gib", "host_host_only_experts", "host_host_only_resident",
                  "host_vram_copy_experts", "host_vram_copy_resident", "host_streamed_experts", "host_streamed_gib"):
        assert field in opts, field


def test_the_accessors_guard_on_the_sentinel_and_one_helper_reads_the_file() -> None:
    """A getter never reads the file and never hands back expert 0's bytes for an unplaced expert: it returns
    nullptr. Every byte of a non-resident expert goes through read_expert_blob, which is the only request-time
    reader and carries the format guard, the bad_alloc catch and the counters."""
    text = ENGINE_CU.read_text(encoding="utf-8")
    for acc in ("host_w1_p", "host_w1_s", "host_w2_p", "host_w2_s"):
        start = text.index("host_resident(int e) const {")
        body = text[text.index("const uint8_t* " + acc + "(int e) const {", start):]
        body = body[:body.index(chr(10) + "    }")]
        assert "SIZE_MAX" in body and "return nullptr" in body, acc
    assert "bool host_resident(int e) const {" in text
    assert "slices[(size_t)e].w1_off != SIZE_MAX" in text
    blob = text[text.index("bool read_expert_blob(const MoeLayerWeights& m, int e, const NcConfig& cfg"):]
    blob = blob[:blob.index("bool gguf_load_moe_experts_placed(")]
    assert "catch (const std::bad_alloc&)" in blob
    assert "cannot be streamed with --host-experts-gb" in blob          # the format guard
    assert "host_file_streams" in blob and "count_stats" in blob
    assert "gguf_read_one_expert(m, e, cfg, dst, err)" in blob


def test_the_gguf_loader_plans_the_arena_and_refuses_a_failed_allocation() -> None:
    text = ENGINE_CU.read_text(encoding="utf-8")
    loader = text[text.index("bool gguf_load_moe_experts_placed("):text.index("void run_dsa_mixer(")]
    assert "nc_plan_host_arena(hs, klass, exp_order, host_left, 64)" in loader
    assert "host expert arena allocation of" in loader and "lower --host-experts-gb" in loader
    assert "host_budget.absorb(lay)" in loader
    assert "if (!lay.resident[(size_t)e]) continue;" in loader          # the fill loop skips on the layout
    # the VRAM upload can no longer assume a host slice: it branches on nullptr and reads through the helper
    assert "const uint8_t* src = m.host_w1_p(e);" in loader
    assert "read_expert_blob(m, e, cfg, load_stage.data(), lerr, /*count_stats=*/false)" in loader
    # sentinel, not 0, for every unplaced slice: the slice default and both loaders' excluded branches
    assert "size_t w1_off = SIZE_MAX, s1_off = SIZE_MAX, w2_off = SIZE_MAX, s2_off = SIZE_MAX;" in text
    st_loader = text[text.index("bool load_moe_experts_placed("):text.index("bool gguf_upload_bf16(")]
    assert "sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = SIZE_MAX;" in st_loader
    assert "sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;" not in text


def test_the_four_call_sites_read_through_the_one_helper() -> None:
    text = ENGINE_CU.read_text(encoding="utf-8")
    assert "read_expert_blob(m, e, cfg, h_stage_base + off, rerr)" in text       # the cold stage
    assert "read_expert_blob(m, cand, cfg, g.h_promo_ring[ri], perr)" in text    # the promotion ring
    assert "std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand)" not in text
    # the decode else branch pushes an unplaced expert into the cold stage instead of a CPU group
    assert "plan.cold_pcie.push_back({e, {{0, wt}}});" in text
    # the prefill bucket loop sends an unplaced bucket to the cold stage regardless of the resident gate
    assert "if (!m.host_resident(e) ||" in text
    # the load upload reads a VRAM slot whose host slice is past the budget
    assert "g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess" in text


def test_the_cold_stage_takes_its_cap_from_nc_tc_ok_and_never_from_the_shape_alone() -> None:
    """The cold path used to choose 64 from the SHAPE alone and pass that same true into the dispatch, so on
    gfx906 every streamed group carried up to 64 tokens into the 8-token kernels. The cap and the use_tc
    argument are now one value, and the shape on its own never selects it."""
    text = ENGINE_CU.read_text(encoding="utf-8")
    for stale in ("(mxfp4_tc_shape ? 64u : 8u)",
                  "const size_t max_cg = m.is_kquant ? ((L > 1024) ? 4u : 8u) : (mxfp4_tc_shape ? 64u : 8u);"):
        assert stale not in text, stale
    cold = text[text.index("if (!plan.cold_pcie.empty()) {"):]
    cold = cold[:cold.index("nc_kquant_experts_gpu_grouped(")]
    assert "nc_plan_mxfp4_grouped(mxfp4_tc_shape, nc_tc_ok(g.sm_version))" in cold
    assert "const size_t max_cg = (size_t)cold_grp.max_tokens;" in cold
    # the dispatch passes the same decision, never the shape test
    dispatch = text[text.index("g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,"):]
    dispatch = dispatch[:dispatch.index(");")]
    assert "cold_grp.use_tc" in dispatch
    assert "mxfp4_tc_shape);" not in dispatch


def test_the_non_tc_grouped_kernels_can_never_be_handed_more_than_eight_tokens() -> None:
    """Both non-TC grouped kernels hold s_toks[8] and accumulate m < 8, and the host passes the group count
    straight through, so the kernels clamp it themselves: an out-of-range cnt can never write past the array."""
    text = KERNELS_CU.read_text(encoding="utf-8")
    w1_at = text.index("__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped(")
    w2_at = text.index("__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped(")
    host_at = text.index("void nc_mxfp4_w1_act_grouped(")
    w1, w2 = text[w1_at:w2_at], text[w2_at:host_at]
    # Both stop at 8 tokens, so neither drops or misreads a wider group as 8.
    for kernel, body in (("k_mxfp4_w1_act_grouped", w1), ("k_mxfp4_w2_accum_grouped", w2)):
        assert "grp.count < 8 ? grp.count : 8" in body, kernel
        assert "for (int m = 0; m < 8; ++m)" in body, kernel
        for wide in ("m < 64", "m < 16"):
            assert wide not in body, (kernel, wide)
    # w1 holds the ids in shared memory, so that is the array the guard must protect.
    assert "__shared__ int32_t s_toks[8];" in w1
    assert "if (threadIdx.x < cnt) s_toks[threadIdx.x]" in w1
    assert "s_toks[m]" in w1
    # w2 reads the ids through group_tok_ids, so its only bound is the clamped count.
    assert "s_toks" not in w2
    assert "group_tok_ids[grp.tok_offset + m]" in w2
    # the wide TC kernels keep their own 64-token array, which is why only use_tc may ask for 64
    tc_at = text.index("__global__ void __launch_bounds__(64, 8) k_mxfp4_w1_tc_grouped(")
    tc = text[tc_at:text.index("__global__ void ", tc_at + 40)]
    assert "__shared__ int32_t s_toks[64];" in tc


def test_the_staging_force_and_the_report_print_sit_inside_the_flag_guard() -> None:
    """The performance gate and probe stay exactly as they were; only a second decision, inside the flag guard, makes
    the stage mandatory. The report line prints after the load lines and only under the same guard."""
    text = ENGINE_CU.read_text(encoding="utf-8")
    force = text[text.index("const bool host_budget_stage = (opts.host_experts_cap_gib > 0.0)"):]
    force = force[:force.index("if (enable_cold_stage) {", 200)]
    # a model with no routed expert geometry has no buffer to size: the stage is neither forced nor needed
    assert "impl_->max_eb_total > 0;" in force.split(chr(10))[0]
    assert "enable_cold_stage = true;" in force
    assert "STRATA_PCIE_COLD_PREFILL=0" in force                        # the env override refuses, never falls back
    assert "const int floor_sl = std::max(4, cfg_.num_experts_per_tok);" in text
    assert "std::clamp((int)((32ULL << 20) / impl_->max_eb_total), 4, 32)" not in text
    # the report print is the block that reads the counter into the placement summary, not the earlier
    # model-wide minimum the refusal rule needs
    body_at = text.index("const Impl::NcHostBudget& hb = impl_->host_budget;")
    report_at = text.rindex("if (impl_->host_budget.set) {", 0, body_at)
    report = text[report_at:]
    report = report[:report.index(NL + "    }")]
    assert "nc_host_budget_report_line(" in report
    assert "if (!opts.quiet)" in report
    assert text.index("Total VRAM experts") < report_at
    # the stage is guaranteed whenever the flag is set, so the executor's step cannot divide by zero; the defensive
    # refusal sits before any asynchronous work is launched
    guard = text[text.index("is streamed but no cold staging buffer exists"):]
    guard = guard[:guard.index(NL + "            return false;")]
    assert "plan.cold_pcie.empty()" in text[text.rindex("if (!plan.cold_pcie.empty() && g.cold_stage_slots <= 0) {",
                                                        0, text.index("is streamed but no cold staging buffer exists")):]
    assert text.index("is streamed but no cold staging buffer exists") < text.index(
        "// Launch Peer GPU experts asynchronously", text.index("is streamed but no cold staging buffer exists"))


def test_the_safetensors_path_never_sees_the_budget_and_the_refusal_sits_after_is_gguf() -> None:
    text = ENGINE_CU.read_text(encoding="utf-8")
    st_loader = text[text.index("bool load_moe_experts_placed("):text.index("bool gguf_upload_bf16(")]
    for forbidden in ("host_budget", "host_experts_cap_gib", "nc_plan_host_arena", "read_expert_blob"):
        assert forbidden not in st_loader, forbidden
    at = text.index("impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);")
    refusal = text[at:text.index("if (impl_->is_gguf) {", at)]
    assert "opts.host_experts_cap_gib > 0.0" in refusal
    assert "needs a GGUF checkpoint; this model is safetensors" in refusal
    assert "return false;" in refusal


def test_the_zero_fit_refusal_is_a_load_error_before_the_first_layer_arena() -> None:
    """The budget-below-one-expert refusal needs the expert geometry, so it is a load failure (exit 1), placed where
    slots_per_layer and the peer slots are final and before that GPU's first loader call. The rule is the cap
    against the model-wide smallest needed expert (amendment 2026-12-28), never remaining(): a later GPU whose
    remainder is small plans zero resident experts and streams, which is the case the flag exists for."""
    text = ENGINE_CU.read_text(encoding="utf-8")
    at = text.index("nc_host_budget_zero_fit_error(impl_->host_budget.cap_b, host_min_eb_all)")
    block = text[text.rindex("if (impl_->host_budget.set && !gpu_moes.empty()) {", 0, at):]
    block = block[:block.index("placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;")]
    assert "const bool skip_hfv" in block                # the empty-needed-set case is not a refusal
    assert "return false;" in block
    assert "nc_host_budget_below_one_expert(impl_->host_budget.cap_b, host_min_eb_all)" in block
    assert "remaining()" not in block                    # the remainder may not decide a refusal
    assert at < text.index("? impl_->gguf_load_moe_experts_placed(")
    # the model-wide minimum is computed once, before the GPU loop, over every MoE layer and the MTP layer
    min_at = text.index("uint64_t host_min_eb_all = 0;")
    assert min_at < text.index("for (int gi = 0; gi < n_gpus; ++gi) {", min_at)
    min_block = text[min_at:text.index("for (int gi = 0; gi < n_gpus; ++gi) {", min_at)]
    assert "bw.spec.ffn != FfnKind::MOE" in min_block
    assert "impl_->mtp.moe.eb.total()" in min_block
    main_text = MAIN.read_text(encoding="utf-8")
    load_fail = main_text[main_text.index("if (!eng.load(opts, err)) {"):]
    load_fail = load_fail[:load_fail.index("}")]
    assert "ERROR loading engine" in load_fail and "return 1;" in load_fail


def test_a_failed_read_is_a_bool_error_and_poisons_the_state() -> None:
    """Both MoE phases answer bool + err now, and a failure that begins a chunk poisons the engine: every later
    forward refuses with the position, and reset_state() is the one recovery."""
    text = ENGINE_CU.read_text(encoding="utf-8")
    assert "bool sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg," in text
    assert "MoeDispatchPlan& plan, std::string& err) {" in text
    assert "bool finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg," in text
    assert "NcStats& stats, MoeDispatchPlan& plan, std::string& err) {" in text
    assert "bool run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids," in text
    assert "bool forward_poisoned = false;" in text
    assert "engine state poisoned by a failed expert read at position " in text
    assert text.count("if (impl_->forward_poisoned) {") >= 2       # the trunk and the MTP entry
    reset = text[text.index("void NcEngine::reset_state() {"):]
    reset = reset[:reset.index(NL + "}")]
    assert "impl_->forward_poisoned = false;" in reset


def test_the_header_helpers_exist_and_the_two_phases_are_ordered() -> None:
    header = HEADER.read_text(encoding="utf-8")
    for helper in ("nc_plan_host_arena(", "nc_host_experts_gb_value_ok(", "nc_parse_host_experts_gb(",
                   "nc_host_budget_report_line(", "nc_host_budget_zero_fit_error(",
                   "nc_host_budget_below_one_expert("):
        assert helper in header, helper
    assert "nc_host_expert_not_resident = std::numeric_limits<uint64_t>::max()" in header
    assert "enum Kind : uint8_t { HostOnly = 0, VramCopy = 1, Exempt = 2 };" in header
    assert "spend(NcHostExpertClass::HostOnly);" in header
    assert header.index("spend(NcHostExpertClass::HostOnly);") < header.index("spend(NcHostExpertClass::VramCopy);")
    assert "#include <cuda" not in header and "cublas" not in header     # CUDA-free, so the tests can build it


def test_the_pack_suite_registers_the_same_source() -> None:
    pack = (ROOT / "engine/src/nemochonk/pack/CMakeLists.txt").read_text(encoding="utf-8")
    host = (ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
    assert "nemochonk_add_test(test_host_expert_budget)" in pack
    assert "add_test(NAME test_host_expert_budget COMMAND test_host_expert_budget)" in host
    assert "tests/nemochonk/test_host_expert_budget.cpp" in host


# --- the fixed total host cap, --host-total-gb ---------------------------------------------------------------

TOTAL_FLAG = "--host-total-gb"


def test_total_flag_value_rule_and_parse(driver) -> None:
    """The total cap takes the same spellings as the arena cap: exactly -1, or a positive number of GiB."""
    assert run(driver, "totalvalue", "-1") == (0, "ACCEPT -1")
    for good in ("0.5", "12", "24", "1e-3"):
        code, out = run(driver, "totalvalue", good)
        assert code == 0 and out.startswith("ACCEPT "), good
    for bad in ("0", "-0", "-2", "-1.5", "nan", "inf", "auto", "off", "12x", "x12", "1e999", ""):
        code, out = run(driver, "totalvalue", bad)
        assert code == 3, bad
        assert out.startswith("REFUSE ") and TOTAL_FLAG in out, bad


def test_total_cap_derives_the_arena_cap(driver) -> None:
    """cap 12 GiB with 2.5 GiB of planned non-arena host bytes leaves 9.5 GiB for the arena; with both flags the
    smaller wins; a total cap below the non-arena bytes leaves 0, never an underflow."""
    code, out = run(driver, "totalcap", "12288", "2560", "-1")
    assert code == 0 and int(out) == (12288 - 2560) << 20
    # both flags: the explicit arena cap wins when it is smaller, the derived one when it is smaller
    code, out = run(driver, "totalcap", "12288", "2560", "24576")
    assert code == 0 and int(out) == (12288 - 2560) << 20
    code, out = run(driver, "totalcap", "12288", "2560", "4096")
    assert code == 0 and int(out) == 4096 << 20
    # non-arena alone at or above the cap: nothing left for the arena
    code, out = run(driver, "totalcap", "12288", "12288", "-1")
    assert code == 0 and int(out) == 0
    code, out = run(driver, "totalcap", "12288", "13312", "-1")
    assert code == 0 and int(out) == 0


def test_total_zero_fit_refusal_names_the_total_cap(driver) -> None:
    """The refusal names the total cap, the planned non-arena bytes, the derived arena and the smallest expert."""
    code, out = run(driver, "totalzerofit", "12288", "11264", "1024", "3194")
    assert code == 0
    assert TOTAL_FLAG in out and "too little" in out
    assert "total cap 12.00 GiB" in out
    assert "planned non-arena 11.00 GiB" in out
    assert "arena 1.00 GiB" in out
    assert "smallest needed expert 3.12 GiB" in out
    assert "raise it or leave it unset" in out


def test_total_exceeded_refusal_names_the_allocation(driver) -> None:
    """A host allocation that would push the planned total past the cap refuses with its own name and size."""
    code, out = run(driver, "totalexceeded", "12288", "11776", "1024", "the pinned cold staging buffers")
    assert code == 0
    assert TOTAL_FLAG in out and "would exceed" in out
    assert "the pinned cold staging buffers" in out
    assert "1.00 GiB" in out
    assert "cap 12.00 GiB" in out
    assert "already planned 11.50 GiB" in out
    assert "raise it or leave it unset" in out


def test_report_line_grows_a_total_field_only_when_set(driver) -> None:
    """The unset line is byte-identical to the pinned one; with a total cap the line ends with total X / Y GiB."""
    code, out = run(driver, "reporttotal", "24", "24", "0", "0")
    assert code == 0
    assert out == ("[nc] Host expert budget: 24.00 GiB | host-only 1/1 resident (1.00 GiB) | "
                   "vram copies 0/0 (0.00 GiB, promotion source) | arena 24.00 GiB total | "
                   "streamed 0 experts (0.00 GiB)")
    code, out = run(driver, "reporttotal", "9", "9", "12", "11776")
    assert code == 0
    assert out.endswith(" | total 11.50 / 12.00 GiB")


def test_the_total_flag_is_parsed_after_the_vram_reserve_and_validated_after_the_loop() -> None:
    """The parse arm sits after --vram-reserve-gb so the arena-cap arm slice stays one arm; the value rule is
    judged after the whole list, before --info, the tokenizer and device work."""
    text = MAIN.read_text(encoding="utf-8")
    assert 'a == "--host-total-gb"' in text
    arm = text[text.index('a == "--host-total-gb"'):]
    arm = arm[:arm.index('a == "--elastic"')]
    assert "parse_f64_safe(raw, hv)" in arm
    assert "atof" not in arm
    assert arm.count("= nx();") == 1
    assert "opts.host_total_cap_gib = hv;" in arm
    assert "return 2;" in arm
    assert arm.index("opts.host_total_cap_gib = hv;") > arm.index("return 2;")
    main_text = text[text.index("int main("):]
    start = main_text.index("if (!nc_host_total_gb_value_ok(opts.host_total_cap_gib")
    guard = main_text[start:main_text.index("return 2;", start)]
    assert "nc_host_total_gb_value_ok(opts.host_total_cap_gib, ht_err)" in guard
    for later in ("run_info(", "tok.load_auto(", "eng.load("):
        assert main_text.index(later) > start


def test_the_total_help_text_states_the_default() -> None:
    usage = MAIN.read_text(encoding="utf-8")
    usage = usage[usage.index("void print_usage"): usage.index("int run_serve")]
    flat = " ".join(usage.replace(chr(92) + "n", " ").replace('"', " ").split())
    block = flat[flat.index(TOTAL_FLAG + " F"): flat.index("--vram-reserve-gb F")]
    assert "total planned host memory" in block
    assert "expert arena is derived" in block
    assert "-1 = no cap, default" in block


def test_the_total_option_lives_in_the_engine_header() -> None:
    opts = HEADER_OPTS.read_text(encoding="utf-8")
    assert "double host_total_cap_gib = -1.0;" in opts
    assert opts.index("double host_experts_cap_gib = -1.0;") < opts.index("double host_total_cap_gib = -1.0;")


def test_the_engine_charges_every_host_allocation_and_derives_the_arena() -> None:
    """Every host allocation site charges the total ledger before allocating, the arena cap is derived after
    the non-arena charges, and the refusal picks the total message when the derived cap is the smaller one."""
    text = ENGINE_CU.read_text(encoding="utf-8")
    for charge in ("the fixed host slack", "the token embedding", "the pinned embedding stage",
                   "the pinned streams bridge", "the per-GPU pinned routing buffers",
                   "the pinned promotion ring", "the pinned cold staging buffers",
                   "the peer context pinned buffers", "the load-time expert staging"):
        assert charge in text, charge
    # the derivation sits before the model-wide minimum and the GPU loop that allocates the arena
    derive_at = text.index("nc_host_total_arena_cap(impl_->host_budget.total_cap_b")
    assert derive_at < text.index("uint64_t host_min_eb_all = 0;")
    assert derive_at < text.index("? impl_->gguf_load_moe_experts_placed(")
    derive = text[text.rindex("if (impl_->host_budget.total_set) {", 0, derive_at):]
    derive = derive[:derive.index("uint64_t host_min_eb_all = 0;")]
    assert "impl_->host_budget.non_arena_b = impl_->host_budget.total_used_b;" in derive
    assert "impl_->host_budget.binding_total =" in derive
    assert "impl_->host_budget.cap_b = derived;" in derive
    # the refusal picks the total message when the derived cap binds, the arena message otherwise
    at = text.index("nc_host_budget_zero_fit_error(impl_->host_budget.cap_b, host_min_eb_all)")
    block = text[text.rindex("if (impl_->host_budget.set && !gpu_moes.empty()) {", 0, at):]
    block = block[:block.index("placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;")]
    assert "impl_->host_budget.binding_total" in block
    assert "nc_host_total_zero_fit_error(impl_->host_budget.total_cap_b" in block
    # the report line passes the total cap and the planned total
    assert "hb.total_cap_b, hb.total_used_b).c_str());" in text
    # the total cap alone forces the cold stage too, so a derived arena that streams has a stage
    assert "const bool host_total_stage = (opts.host_total_cap_gib > 0.0) && impl_->max_eb_total > 0;" in text
    assert "(host_budget_stage || host_total_stage) && !enable_cold_stage" in text
    # safetensors is refused for the total cap as well, before any expert allocation
    at = text.index("impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);")
    refusal = text[at:text.index("if (impl_->is_gguf) {", at)]
    assert "opts.host_total_cap_gib > 0.0" in refusal
    assert "--host-total-gb needs a GGUF checkpoint; this model is safetensors" in refusal


def test_the_per_request_host_buffers_are_charged_at_the_planning_point(driver) -> None:
    """D1: the CPU expert pool work buffers, the suffix lookup tables and the prefix checkpoint snapshots are
    charged before the arena is derived, with their sizes computed from the chunk and the config."""
    # tmax 8, k 4, latent 256, inter 512, 2 threads: 65536 + 16384 + 2560 + 20480 + 4096
    code, out = run(driver, "poolbytes", "8", "4", "256", "512", "2")
    assert code == 0 and int(out) == 65536 + 16384 + 2560 + 20480 + 4096
    code, out = run(driver, "poolbytes", "1024", "8", "768", "4096", "16")
    assert code == 0
    expected = (1024 * 8 * 4096 * 4) + (16 * 1024 * 768 * 4) + (1024 * 24 * 40) + (1024 * 8 * 128 * 40) + \
               (1024 * 12 * 128)
    assert int(out) == expected
    # 4 checkpoints, 2 GDP layers of 1000 B, dim 3072, ctx 8192
    code, out = run(driver, "cpbytes", "4", "2", "1000", "3072", "8192")
    assert code == 0 and int(out) == 4 * (2000 + 6144 + 65536)
    code, out = run(driver, "cpbytes", "0", "2", "1000", "3072", "8192")
    assert code == 0 and int(out) == 0
    text = ENGINE_CU.read_text(encoding="utf-8")
    derive_at = text.index("nc_host_total_arena_cap(impl_->host_budget.total_cap_b")
    for charge in ("the CPU expert pool work buffers", "the suffix lookup tables",
                   "the prefix checkpoint snapshots", "the load-time expert staging"):
        assert charge in text, charge
        assert text.index('"' + charge + '"') < derive_at, charge
    # the suffix tables are charged only when --lookup is on, from the drafter's own formula
    assert "if (opts.lookup_min_match > 0) {" in text
    assert "strata::spec::SuffixDrafter::host_bytes(" in text
    # the CPU pool figure is charged for the pool that is really built, --cpu-threads or auto
    assert "(opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads()" in text


def test_the_excluded_allocations_are_named_and_the_total_is_a_lower_bound() -> None:
    """The mmproj host tensors and the DFlash2 draft host-mapped buffers cannot be sized from this file, so the
    header names them as excluded and says the planned total is a lower bound against the scope's MemoryMax."""
    header = HEADER.read_text(encoding="utf-8")
    assert "the mmproj encoder's" in header
    assert "DFlash2 draft host-mapped buffers" in header
    assert "DFlash2 multi-GPU tap staging buffer" in header
    assert "lower bound" in header and "MemoryMax" in header
    # the header no longer claims per-call temporaries are simply covered by the slack
    assert "Per-call temporaries and the DFlash2" not in header
    assert "per-request host buffers charged at the planning" in header
    # the drafter's own allocator formula is the one charged
    drafter = (ROOT / "engine/src/spec/suffix_drafter.cpp").read_text(encoding="utf-8")
    assert "uint64_t SuffixDrafter::host_bytes(size_t capacity_tokens) {" in drafter
    assert "while (cap < capacity_tokens * 2) cap <<= 1;" in drafter
    assert "table6_.assign(cap, Slot{});" in drafter          # the two tables the formula counts


def test_the_total_ledger_helpers_exist_and_the_slack_is_documented() -> None:
    header = HEADER.read_text(encoding="utf-8")
    for helper in ("nc_host_total_gb_value_ok(", "nc_parse_host_total_gb(", "nc_host_total_arena_cap(",
                   "nc_host_total_zero_fit_error(", "nc_host_total_exceeded_error("):
        assert helper in header, helper
    assert "inline constexpr uint64_t nc_host_total_slack_bytes = 256ull * 1024ull * 1024ull;" in header
    assert "glibc malloc arenas" in header and "thread" in header
    assert "Host KV does not exist" in header
    assert "total_cap_b = 0, uint64_t total_used_b = 0" in header