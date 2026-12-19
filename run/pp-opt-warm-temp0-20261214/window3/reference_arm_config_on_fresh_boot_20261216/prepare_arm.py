import json, os, shutil, subprocess
from pathlib import Path

ARM = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/reference_arm_config_on_fresh_boot_20261216")
FROZEN = Path("/mnt/srcds/Strata/run/pp-opt-isolated-20261212")
ENGINE = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/candidate-pin-warm-repeat-0e8782e2/rpcw-hip/strata")
ENGINE_SHA = "638131f96072725aee12a5442fd214d22cce4b90211f4e5703e3e48d8522016d"
HELPER = ENGINE.parents[1] / "rpcw-cuda/strata-expert-helper"
HELPER_SHA = "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b"
ROCBLAS = Path("/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1")
ROCBLAS_SHA = "2689620a99fa1ceafe7e5acbeb9e628ba6e366f64b71210a45e56143b84c9aab"
LIBPATH = "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib"
EXPECT = {
    "libhipblas.so.2": "/opt/rocm-6.1.0/lib",
    "libamdhip64.so.6": "/opt/rocm-6.1.0/lib",
    "librocblas.so.4": "/home/srcds/rocm-gfx906-xnack/lib",
}

def sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

(ARM / "logs").mkdir(parents=True, exist_ok=True)
(ARM / "records").mkdir(parents=True, exist_ok=True)
dst = ARM / "serve"
if not (dst / "server.py").is_file():
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(FROZEN / "serve", dst, symlinks=True)
assert (dst / "server.py").is_file()

res = {"engine": {"path": str(ENGINE), "sha256": sha(ENGINE)}, "engine_sha_expected": ENGINE_SHA,
       "engine_sha_ok": sha(ENGINE) == ENGINE_SHA,
       "helper": {"path": str(HELPER), "sha256": sha(HELPER), "expected": HELPER_SHA,
                  "ok": sha(HELPER) == HELPER_SHA},
       "rocblas": {"path": str(ROCBLAS), "sha256": sha(ROCBLAS), "expected": ROCBLAS_SHA,
                   "ok": sha(ROCBLAS) == ROCBLAS_SHA},
       "server_py": {"path": str(dst / "server.py"), "sha256": sha(dst / "server.py")},
       "linkage_method": "ldd under LD_LIBRARY_PATH=" + LIBPATH + " (bare ldd deliberately not used)"}
assert res["engine_sha_ok"], "engine sha mismatch"
assert res["helper"]["ok"], "helper sha mismatch"
assert res["rocblas"]["ok"], "rocblas sha mismatch"

env = {**os.environ, "LD_LIBRARY_PATH": LIBPATH}
p = subprocess.run(["ldd", str(ENGINE)], capture_output=True, text=True, env=env)
res["ldd_exit"] = p.returncode
res["ldd_stdout"] = p.stdout
rows = {}
for ln in p.stdout.splitlines():
    for lib, want in EXPECT.items():
        if lib in ln:
            parts = ln.split("=>")
            rows[lib] = {"line": ln.strip(), "resolved_dir": parts[1].strip().split(" (")[0].rsplit("/", 1)[0] if "=>" in ln else None}
res["linkage_rows"] = rows
res["linkage_ok"] = all(rows.get(lib, {}).get("resolved_dir") == want for lib, want in EXPECT.items())
res["linkage_problems"] = [f"{lib} -> {rows.get(lib, {}).get('resolved_dir')} expected {want}"
                           for lib, want in EXPECT.items()
                           if rows.get(lib, {}).get("resolved_dir") != want]
(ARM / "records/prepare.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k not in ("ldd_stdout",)}, indent=1))
