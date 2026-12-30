"""tools/bench_nemochonk_quality_gate_head.py - the measured cost of the host output head the rounding quality
gate applies, on the real pack, with the variants that decide its determinism.

The gate's design (journal/nemochonk_quality_gate_design_20261229.md:120) estimated 45-90 s per 4096-row window
for a host float32 head over output.weight. This measures the real figure and where it goes, so the W3 window can
budget the offline head instead of trusting the estimate.

    python3 tools/bench_nemochonk_quality_gate_head.py                     # every variant, 64 rows
    python3 tools/bench_nemochonk_quality_gate_head.py --rows 128 --k-block 3072

Variants, all on the SAME dequantised weight so only the arithmetic differs:
  k1024_f64   K split at 1024, per-split float64 accumulation (the gate's production path)
  k3072_f32   one float32 matmul over the full K, no float64 pass (the fastest, least deterministic)
  k3072_f64   one float64 matmul over the full K (most expensive, most accurate)
Determinism is checked by running each variant twice and comparing bytes, and the float32 path is compared
against the float64 one to bound the logit error the f32 accumulation introduces.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "tools" / "nemochonk_quality_gate_metrics.py"
PACK = Path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL")
SHARDS = ("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
          "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf")


def metrics():
    spec = importlib.util.spec_from_file_location("nemochonk_quality_gate_metrics_bench", METRICS)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_head(m):
    t0 = time.time()
    head = m.HeadF32.load([PACK / s for s in SHARDS])
    return head, time.time() - t0


def f64_path(a, w, k_block):
    rows = a.shape[0]
    acc = np.zeros((rows, w.shape[0]), dtype=np.float64)
    for k0 in range(0, w.shape[1], k_block):
        k1 = min(k0 + k_block, w.shape[1])
        acc += (a[:, k0:k1] @ w[:, k0:k1].T).astype(np.float64)
    return acc.astype(np.float32)


def f32_path(a, w):
    return a @ w.T


def f64_matmul(a, w):
    return (a.astype(np.float64) @ w.T.astype(np.float64)).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=int, default=64, help="hidden rows per timing block (default 64)")
    ap.add_argument("--k-block", type=int, default=1024, help="K split of the production path (default 1024)")
    ap.add_argument("--window", type=int, default=4095, help="rows of a scored window (default 4095)")
    ap.add_argument("--repeats", type=int, default=3, help="timed repeats per variant (default 3)")
    a = ap.parse_args()
    m = metrics()
    head, load_s = load_head(m)
    print(f"head {head.V} x {head.H} {head.digest['qtype']}, dequant and load {load_s:.1f} s, "
          f"{head.V * head.H * 4 / 1e9:.2f} GB f32, sha256 {head.digest['dequant_sha256'][:16]}")
    rng = np.random.default_rng(3)
    hidden = rng.standard_normal((a.rows, head.H)).astype(np.float32)
    reference = None
    print(f"load average before: {open('/proc/loadavg').read().split()[0]}, threads "
          f"{os.environ.get('OPENBLAS_NUM_THREADS', 'unset')}, repeats {a.repeats}")
    reference = f64_matmul(hidden, head.W)
    print(f"{'variant':<12}{'best s':>9}{'worst s':>9}{'median s':>10}{'s/window':>10}{'s/row':>9}"
          f"  deterministic  max|d| vs f64")
    for name, fn in (("k%d_f64" % a.k_block, lambda x: f64_path(x, head.W, a.k_block)),
                     ("k%d_f32" % head.H, lambda x: f32_path(x, head.W)),
                     ("k%d_f64" % head.H, lambda x: f64_matmul(x, head.W))):
        times, first, same = [], None, True
        for _ in range(a.repeats):
            t0 = time.time()
            out = fn(hidden)
            times.append(time.time() - t0)
            if first is None:
                first = out
            elif not np.array_equal(first, out):
                same = False
        best, median = min(times), float(np.median(times))
        delta = f"{float(np.abs(first - reference).max()):.3e}"
        print(f"{name:<12}{best:>9.2f}{max(times):>9.2f}{median:>10.2f}{best * a.window / a.rows:>10.1f}"
              f"{best / a.rows:>9.4f}  {str(same):<14}  {delta}")
    print(f"load average after: {open('/proc/loadavg').read().split()[0]}")
    print("the gate itself pins the BLAS threads (HEAD_THREADS), so a window's head cost is comparable to another's")
    return 0


if __name__ == "__main__":
    sys.exit(main())