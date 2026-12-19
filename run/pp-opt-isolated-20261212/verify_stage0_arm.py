#!/usr/bin/env python3
"""Dry check: arms/stage0_repro_gate.json parses and resolves every pin/adapter/SHA.

No boot, no :8009, no GPU read.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CFG = ROOT / "arms" / "stage0_repro_gate.json"
STAGE0 = ROOT / "pins" / "stage0-gate" / "rpcw-hip" / "strata"
HELPER = ROOT / "pins" / "stage0-gate" / "rpcw-cuda" / "strata-expert-helper"
ADAPTER = ROOT / "adapter" / "ckpt_final.safetensors"
ADAPTER_JSON = ROOT / "adapter" / "ckpt_final.json"
WANT = {
    "stage0": "3231978daa65ddda874dba4758ad1fb9156fd5a280cfa103068c50051b70fd3b",
    "helper": "bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b",
    "adapter": "021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602",
    "adapter_json": "18abd13b055cfa771783d9141380b9f27cd800b1da2613f620a1fd86eacaf8b7",
}
PROFILE = ("STRATA_VERIFY_PROFILE", "STRATA_ENGINE_SPANS", "STRATA_HELPER_WAIT_TRACE")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pair(args, name):
    i = args.index(name)
    return args[i + 1]


cfg = json.loads(CFG.read_text(encoding="utf-8"))
args = cfg["args"]
assert cfg["exe"] == str(STAGE0), cfg["exe"]
assert Path(cfg["exe"]).is_file()
assert sha(STAGE0) == WANT["stage0"], sha(STAGE0)
assert sha(HELPER) == WANT["helper"], sha(HELPER)
assert Path(pair(args, "--loop-adapter")) == ADAPTER
assert sha(ADAPTER) == WANT["adapter"], sha(ADAPTER)
assert sha(ADAPTER_JSON) == WANT["adapter_json"], sha(ADAPTER_JSON)
assert pair(args, "--loop-passes") == "2"
assert pair(args, "--prefill") == "16384"
assert pair(args, "--spec") == "5"
assert pair(args, "--dflash-block") == "7"
assert cfg["layer_split"] == 30
assert cfg["env"]["STRATA_PREFILL_ATOMICS"] == "not_allowed"
present = [k for k in PROFILE if k in cfg["env"]]
assert not present, present
cache = Path(pair(args, "--conversation-cache-dir"))
log = Path(cfg["log"])
assert ROOT in cache.parents and ROOT in log.parents, (cache, log)
blas = cfg.get("rocblas_library") or {}
assert blas.get("ld_library_path") == \
    "/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib", blas
assert blas.get("lib_dirs") == ["/home/srcds/rocm-gfx906-xnack/lib", "/opt/rocm-6.1.0/lib"], blas
assert blas.get("helper_needs_it") is False, blas
print("PASS: stage0_repro_gate.json")
print(f"  exe      {STAGE0}")
print(f"           sha256 {WANT['stage0']}")
print(f"  helper   sha256 {WANT['helper']}")
print(f"  adapter  sha256 {WANT['adapter']}")
print(f"  adapter json sha256 {WANT['adapter_json']}")
print("  args     --loop-passes 2 --prefill 16384 --spec 5 --dflash-block 7")
print("  layer_split 30")
print("  env      STRATA_PREFILL_ATOMICS=not_allowed; profilers absent")
print(f"  rocblas  {blas.get('ld_library_path')}")
print("  helper   needs LD_LIBRARY_PATH: no (no rocBLAS/ROCm NEEDED)")
print(f"  cache    {cache}")
print(f"  log      {log}")