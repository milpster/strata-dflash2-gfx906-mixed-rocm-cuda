import shutil, sys, json
from pathlib import Path

ARM = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/control_arm_three_warm_legs_fresh_boot_20261216")
FROZEN = Path("/mnt/srcds/Strata/run/pp-opt-isolated-20261212")
ENGINE = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/candidate-pin-warm-repeat-0e8782e2/rpcw-hip/strata")
ENGINE_SHA = "638131f96072725aee12a5442fd214d22cce4b90211f4e5703e3e48d8522016d"
ROCBLAS = Path("/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1")
ROCBLAS_SHA = "2689620a99fa1ceafe7e5acbeb9e628ba6e366f64b71210a45e56143b84c9aab"

import hashlib
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

(ARM / "logs").mkdir(parents=True, exist_ok=True)
(ARM / "records").mkdir(parents=True, exist_ok=True)
dst = ARM / "serve"
if not dst.exists():
    shutil.copytree(FROZEN / "serve", dst, symlinks=True)
assert (dst / "server.py").is_file()
assert sha(ENGINE) == ENGINE_SHA, "window engine sha mismatch"
assert sha(ROCBLAS) == ROCBLAS_SHA, "custom rocblas sha mismatch"
print(json.dumps({"serve": str(dst), "server_py": sha(dst / "server.py"),
                  "engine_sha256": sha(ENGINE), "rocblas_sha256": sha(ROCBLAS),
                  "engine_takes_native_object_reader": True}, indent=1))
