#!/usr/bin/env python3
"""Generate arms/stage0_repro_gate.json from the loop-speed-readahead split-30 arm.

Only these change: exe -> the staged Stage #0 pin, --loop-adapter -> the pinned
adapter, --conversation-cache-dir/log -> this round, and
STRATA_PREFILL_ATOMICS=not_allowed.  Every other arg/env value is copied
verbatim from the reference arm.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = Path("/mnt/srcds/Strata/run/loop-speed-readahead-20261212/arms/split-30/config.json")
OUT = ROOT / "arms" / "stage0_repro_gate.json"


def set_arg(args, name, value):
    i = args.index(name)
    args[i + 1] = value


cfg = json.loads(REF.read_text(encoding="utf-8"))
args = cfg["args"]
set_arg(args, "--loop-adapter", str(ROOT / "adapter" / "ckpt_final.safetensors"))
set_arg(args, "--conversation-cache-dir",
        str(ROOT / "arms" / "stage0_repro_gate" / "window-cache"))
cfg["exe"] = str(ROOT / "pins" / "stage0-gate" / "rpcw-hip" / "strata")
cfg["log"] = str(ROOT / "arms" / "stage0_repro_gate" / "logs" / "engine.log")
cfg["env"]["STRATA_PREFILL_ATOMICS"] = "not_allowed"
for k in ("STRATA_VERIFY_PROFILE", "STRATA_ENGINE_SPANS", "STRATA_HELPER_WAIT_TRACE"):
    cfg["env"].pop(k, None)
cfg["derived_from"] = str(REF)
cfg["derived_note"] = ("stage0_repro_gate: split-30 shape; exe -> staged Stage #0 pin, "
                       "adapter -> the round's ckpt_final, cache/log -> this round, "
                       "STRATA_PREFILL_ATOMICS=not_allowed")
cfg["stage0_note"] = ("Stage #0 repro gate: engine sha256 3231978d..., adapter "
                      "021b46c8..., T=2, split 30; no profiler switches")
cfg["trial_note"] = ("stage0 repro gate derived from loop-speed-readahead split-30; "
                     "not a champion promotion")
cfg["split_ab_note"] = ("stage0_repro_gate: one engine/helper/adapter, T=2, "
                        "262144 KV cells; only layer_split/log/cache/env differ")
cfg["rocblas_library"] = {
    "ld_library_path": "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib",
    "lib_dirs": ["/home/srcds/rocm-gfx906-xnack/lib", "/opt/rocm-6.1.0/lib"],
    "helper_needs_it": False,
    "helper_evidence": ("readelf -d pins/stage0-gate/rpcw-cuda/strata-expert-helper: "
                        "NEEDED libcudart.so.13, libstdc++.so.6, libm.so.6, "
                        "libgcc_s.so.1, libc.so.6; no librocblas or ROCm library. The "
                        "launcher starts the helper with env -i (PATH/HOME/TERM only), "
                        "so it already runs without LD_LIBRARY_PATH in prod."),
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
print(f"wrote {OUT}")