#!/usr/bin/env python3
"""Dry proof of run_arm's composed runner argv and env refusal.

No boot, no :8009, no GPU read.  Each case imports a fresh run_arm and runs
_take_selector_args over a synthetic argv, exactly what main() does.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evidence" / "argv-probe"
ARM_CFG = ROOT / "arms" / "stage0_repro_gate.json"
PROFILE = ("STRATA_VERIFY_PROFILE", "STRATA_ENGINE_SPANS", "STRATA_HELPER_WAIT_TRACE")


def fresh():
    sys.path.insert(0, str(ROOT))
    sys.modules.pop("run_arm", None)
    import run_arm
    return run_arm


def compose(argv, extra_env=None):
    for k in PROFILE:
        os.environ.pop(k, None)
    for k, v in (extra_env or {}).items():
        os.environ[k] = v
    try:
        run_arm = fresh()
        run_arm.ARM_CONFIG = ARM_CFG
        argv = list(argv)
        try:
            run_arm._take_selector_args(argv)
            return argv, None
        except SystemExit as e:
            return argv, str(e.code)
    finally:
        for k in PROFILE:
            os.environ.pop(k, None)


def has(argv, name):
    return name in argv or any(a.startswith(name + "=") for a in argv)


def count(argv, name):
    return sum(1 for a in argv if a == name or a.startswith(name + "="))


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label}{(' :: ' + detail) if detail else ''}")
    if not ok:
        raise SystemExit(1)


base = ["--legs", "S", "--no-step5", "--no-parity-gate", "--out", str(OUT)]

# A: plain timed leg -> --no-gpu-smi injected, one token log defaulted.
argv, err = compose(base)
check("A timed leg composes", err is None, str(err))
check("A --no-gpu-smi injected", has(argv, "--no-gpu-smi"))
check("A exactly one --token-log", count(argv, "--token-log") == 1)
check("A token log defaults under <out>",
      argv[argv.index("--token-log") + 1] == str((OUT / "tokens.txt").resolve()),
      argv[argv.index("--token-log") + 1])
print("   A argv:", " ".join(a for a in argv if a.startswith("--") or a.endswith(".txt")))

# B: --allow-gpu-smi on a timed leg is refused.
argv, err = compose(base + ["--allow-gpu-smi"])
check("B --allow-gpu-smi refused on timed leg",
      err is not None and "diagnostic-only" in err, str(err))

# C: diagnostic boot may allow gpu-smi and then omits --no-gpu-smi.
argv, err = compose(["--helper-wait-diagnostic", str(ROOT / "evidence" / "dx"),
                     "--allow-gpu-smi", "--out", str(OUT)])
check("C diagnostic --allow-gpu-smi accepted", err is None, str(err))
check("C --no-gpu-smi omitted only here", not has(argv, "--no-gpu-smi"))
check("C exactly one --token-log", count(argv, "--token-log") == 1)

# D: two token logs refuse the composed argv.
argv, err = compose(base + ["--token-log", "/x/a", "--token-log", "/x/b"])
check("D duplicate --token-log refused",
      err is not None and "exactly once" in err, str(err))

# E: a profiler env key refuses before execution.
argv, err = compose(base, extra_env={"STRATA_VERIFY_PROFILE": "1"})
check("E profiler env refused",
      err is not None and "profiler" in err, str(err))

# F: the derived window config carries the literal prod rocBLAS string.
import run_phase0_window as rb

cfg = {"env": {"STRATA_KEEP": "1"}, "lib_dirs": ["/wrong/lib"]}
rb.force_custom_rocblas(cfg)
check("F engine env forced literal",
      cfg["env"]["LD_LIBRARY_PATH"] == rb.CUSTOM_ROCBLAS_LD_LIBRARY_PATH,
      cfg["env"]["LD_LIBRARY_PATH"])
check("F lib_dirs cleared", cfg["lib_dirs"] == [])
check("F exact string is prod parity",
      rb.CUSTOM_ROCBLAS_LD_LIBRARY_PATH
      == "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib")

# G: a timed leg refuses a different BLAS path from --arm-env.
argv, err = compose(base + ["--arm-env", "LD_LIBRARY_PATH=/wrong/lib"])
check("G timed BLAS override refused",
      err is not None and "refusing a timed leg" in err, str(err))

# H: a diagnostic may opt out explicitly.
argv, err = compose(["--helper-wait-diagnostic", str(ROOT / "evidence" / "dx"),
                     "--allow-blas-override", "--out", str(OUT),
                     "--arm-env", "LD_LIBRARY_PATH=/wrong/lib"])
check("H diagnostic opt-out accepted", err is None, str(err))

# I: the boot-gate verdict is decided from the mapping paths alone.
custom = rb.CUSTOM_ROCBLAS_SO
paths = rb.parse_rocblas_maps(f"7f00-7f01 r-xp 00000000 00:00 0 {custom}\n")
check("I parser finds the custom mapping", paths == [custom], str(paths))
check("I custom-only verdict is clear", rb.rocblas_gate_problem(paths) is None)
check("I 6.4.4 only is refused",
      "maps no" in (rb.rocblas_gate_problem(
          ["/opt/rocm-6.4.4/lib/librocblas.so.4"]) or ""))
check("I custom plus forbidden is refused",
      "forbidden" in (rb.rocblas_gate_problem(
          [custom, "/opt/rocm-6.4.4/lib/librocblas.so.4"]) or ""))
check("I gate exit code is 8", rb.EXIT_ROCBLAS_GATE == 8,
      str(rb.EXIT_ROCBLAS_GATE))

print("PASS: composed argv/env proof")