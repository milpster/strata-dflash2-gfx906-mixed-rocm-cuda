"""tools/nemochonk_quality_gate_metrics.py - the host head and the offline maths of the NemoChonk rounding
quality gate.

Loaded by tools/nemochonk_rounding_quality_gate.py.  Nothing here touches a GPU, the engine or the network: the
taps are files on disk and the head is a GGUF tensor read from disk.

Why a host head: --dump-taps writes final_norm.bin, the whole normalised hidden state of the last prefill chunk
(chunk x H float32, engine/src/nemochonk/nc_engine.cu:7353-7356, bf16 widened by dump_bf16_as_f32_device at
:1490-1503), and only the LAST row's logits.  The head above that state is one linear map, output.weight^T
(nc_lnear_f32 call at nc_engine.cu:7359-7360), so one host matmul turns a window of hidden rows into
full-vocabulary logits for every row.  That is a full-vocabulary PPL and a full-vocabulary KL in both directions
from ONE prefill, with no engine change.

The head arithmetic is COMMON to both arms, so an arm-versus-base delta is unaffected by it.  An absolute PPL
from this module is "engine trunk and final norm, our f32 head" and is never quoted as a published figure.

Determinism: the matmul runs in fixed row blocks with the reduction split over K and accumulated in float64, at a
fixed thread count, so the same hidden state gives the same logits byte for byte.  That is what the C0 floor of
the gate measures; a head whose own output wobbled would show up there and nowhere else.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


_QUANTS = None


def quants():
    """terminal/tools/strata_quants.py: the numpy dequantizers, bit-identical to llama.cpp's gguf-py."""
    global _QUANTS
    if _QUANTS is None:
        path = ROOT / "terminal" / "tools" / "strata_quants.py"
        for extra in (str(ROOT / "terminal" / "tools"), str(ROOT / "tools")):
            if extra not in sys.path:
                sys.path.insert(0, extra)
        _QUANTS = _load_module("strata_quants_quality_gate", path)
    return _QUANTS


_GGUF = None


def gguf_reader():
    """tools/gguf_reader.py: header and tensor directory only, it never reads tensor data."""
    global _GGUF
    if _GGUF is None:
        _GGUF = _load_module("gguf_reader_quality_gate", ROOT / "tools" / "gguf_reader.py")
    return _GGUF


# ------------------------------------------------------------------ digests and files
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk: int = 1 << 22, limit: int | None = None) -> dict:
    """sha256 of a file, optionally over its first `limit` bytes; a missing file is recorded, not raised."""
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "exists": False, "bytes": None, "sha256": None}
    h = hashlib.sha256()
    read = 0
    with path.open("rb") as fh:
        while True:
            if limit is not None and read >= limit:
                break
            want = chunk if limit is None else min(chunk, limit - read)
            block = fh.read(want)
            if not block:
                break
            h.update(block)
            read += len(block)
    return {"path": str(path), "exists": True, "bytes": path.stat().st_size, "sha256": h.hexdigest(),
            "hashed_bytes": read}


def read_shard_meta(gguf_path) -> dict:
    """Architecture facts from one GGUF shard: vocab, hidden width, tensor directory, header sha256.

    The header is hashed, not the tensor data, so this stays cheap on a 47 GB shard.
    """
    f = gguf_reader().GGUFFile(Path(gguf_path))
    meta = f.metadata
    head = f.data_start
    return {"path": str(gguf_path), "bytes": Path(gguf_path).stat().st_size,
            "header_sha256": sha256_file(gguf_path, limit=head)["sha256"],
            "vocab": meta.get("nemochonk.vocab_size"),
            "hidden": meta.get("nemochonk.embedding_length"),
            "blocks": meta.get("nemochonk.block_count"),
            "name": meta.get("general.name"),
            "tensors": len(f.tensors)}


# ------------------------------------------------------------------ the head
class HeadF32:
    """output.weight dequantised to float32 (V rows of H), applied to hidden rows in fixed blocks."""

    def __init__(self, weight, rows_block: int = 32, k_block: int = 1024):
        self.W = weight
        self.V, self.H = int(weight.shape[0]), int(weight.shape[1])
        self.rows_block = int(rows_block)
        self.k_block = int(k_block)
        self.digest = None

    @classmethod
    def load(cls, gguf_paths, *, vocab=None, hidden=None, rows_block: int = 32, k_block: int = 1024,
             progress=None) -> "HeadF32":
        """Find output.weight across the shards, dequantise it in row blocks, and pin it by digest."""
        reader = gguf_reader().GGUFFile
        target = None
        for path in gguf_paths:
            f = reader(Path(path))
            for tensor in f.tensors:
                if tensor.name == "output.weight":
                    target = (Path(path), f.data_start, tensor)
                    break
            if target:
                break
        if target is None:
            raise SystemExit(f"no output.weight in {', '.join(str(p) for p in gguf_paths)}")
        path, data_start, tensor = target
        if len(tensor.shape) < 2:
            raise SystemExit(f"output.weight has shape {tensor.shape}, expected two or more dimensions")
        h, v = int(tensor.shape[0]), int(tensor.shape[1])
        if hidden and h != hidden:
            raise SystemExit(f"output.weight is {h} wide, --hidden says {hidden}")
        if vocab and v != vocab:
            raise SystemExit(f"output.weight has {v} rows, --vocab says {vocab}")
        geom = quants().BLOCK.get(tensor.type_name)
        if geom is None:
            raise SystemExit(f"output.weight is {tensor.type_name}, which strata_quants cannot dequantise")
        block_elems, block_bytes = geom
        if h % block_elems:
            raise SystemExit(f"output.weight is {h} wide, not a whole number of {tensor.type_name} blocks of "
                             f"{block_elems}")
        row_bytes = h // block_elems * block_bytes
        weight = np.empty((v, h), dtype=np.float32)
        digest = hashlib.sha256()
        step = max(1, (1 << 25) // max(1, row_bytes))
        with path.open("rb") as fh:
            for start in range(0, v, step):
                stop = min(start + step, v)
                fh.seek(data_start + tensor.offset + start * row_bytes)
                raw = fh.read((stop - start) * row_bytes)
                if len(raw) != (stop - start) * row_bytes:
                    raise SystemExit(f"{path}: short read of output.weight rows {start}..{stop}")
                block = quants().dequantize(np.frombuffer(raw, np.uint8).reshape(stop - start, row_bytes),
                                           tensor.type_name)
                weight[start:stop] = block.reshape(stop - start, h)
                digest.update(np.ascontiguousarray(weight[start:stop]).tobytes())
                if progress:
                    progress(stop, v)
        head = cls(weight, rows_block=rows_block, k_block=k_block)
        head.digest = {"qtype": tensor.type_name, "shape": [v, h], "dequant_sha256": digest.hexdigest(),
                       "shard": str(path), "tensor_offset": int(tensor.offset)}
        return head

    def logits(self, hidden_rows) -> np.ndarray:
        """(rows, V) float32: hidden_rows (rows, H) float32 times W^T, f64 accumulation per K split."""
        a = np.ascontiguousarray(hidden_rows, dtype=np.float32)
        rows = int(a.shape[0])
        if a.shape[1] != self.H:
            raise SystemExit(f"{rows} x {a.shape[1]} hidden rows do not fit a head {self.V} x {self.H}")
        out = np.empty((rows, self.V), dtype=np.float32)
        for start in range(0, rows, self.rows_block):
            stop = min(start + self.rows_block, rows)
            acc = np.zeros((stop - start, self.V), dtype=np.float64)
            for k0 in range(0, self.H, self.k_block):
                k1 = min(k0 + self.k_block, self.H)
                acc += (a[start:stop, k0:k1] @ self.W[:, k0:k1].T).astype(np.float64)
            out[start:stop] = acc
        return out


def load_taps(taps_dir, rows: int, hidden: int, name: str = "final_norm.bin") -> np.ndarray:
    """The first `rows` hidden rows of a --dump-taps file, with its size checked against the window geometry.

    final_norm.bin is the whole LAST chunk (nc_engine.cu:7354, chunk x H). A 4096-token window dumped under
    --chunk 8192 therefore holds 4096 rows while only rows 0..4094 are scored, because row r predicts token
    r + 1 and the last row would predict a token outside the window. The file is checked to hold at least
    `rows` rows and exactly a whole number of them; the extra row is dropped, never read as a scored position.
    """
    path = Path(taps_dir) / name
    if not path.is_file():
        raise SystemExit(f"{path} is missing: --dump-taps did not write {name}")
    size = path.stat().st_size
    want = rows * hidden * 4
    if size < want or size % (hidden * 4):
        raise SystemExit(f"{path} is {size} bytes, which is not at least {rows} rows x {hidden} x 4 B = {want} "
                         f"in whole rows. With --chunk 8192 and a {rows + 1}-token window the last chunk is the "
                         f"whole window, so a short or ragged file means the dump was taken under another chunk "
                         f"size or the window outgrew it")
    data = np.fromfile(path, dtype="<f4")
    if data.size % hidden:
        raise SystemExit(f"{path}: {data.size} values is not a whole number of {hidden}-value rows")
    dropped = data.size // hidden - rows
    if dropped:
        data = data[:rows * hidden]
    return data.reshape(rows, hidden)


# ------------------------------------------------------------------ per-row metrics
def _logsumexp_rows(x: np.ndarray) -> np.ndarray:
    mx = x.max(axis=1)
    return mx + np.log(np.exp(x - mx[:, None]).sum(axis=1))


def pair_row_metrics(logits_a: np.ndarray, logits_b: np.ndarray, targets, tie_eps: float = 0.0) -> dict:
    """Per-row NLL, the two full-vocabulary KLs, top-1 agreement and max |dlogit| for two logit blocks.

    p(v) = exp(L(v) - lse) in float64 over the FULL vocabulary.  KL(A||B) is summed as
    sum_v exp(LA - lseA) (LA - LB) - (lseA - lseB), which is the same number with one pass over the support and
    no division by a probability that may underflow to zero.
    """
    la = np.asarray(logits_a, dtype=np.float32)
    lb = np.asarray(logits_b, dtype=np.float32)
    if la.shape != lb.shape:
        raise SystemExit(f"two logit blocks of different shapes: {la.shape} and {lb.shape}")
    rows = int(la.shape[0])
    tgt = np.asarray(targets, dtype=np.int64)
    if tgt.shape[0] != rows:
        raise SystemExit(f"{tgt.shape[0]} targets for {rows} logit rows")
    bad_a = int((~np.isfinite(la)).sum(axis=1).astype(bool).sum())
    bad_b = int((~np.isfinite(lb)).sum(axis=1).astype(bool).sum())
    a64 = la.astype(np.float64)
    b64 = lb.astype(np.float64)
    lse_a = _logsumexp_rows(a64)
    lse_b = _logsumexp_rows(b64)
    idx = np.arange(rows)
    nll_a = lse_a - a64[idx, tgt]
    nll_b = lse_b - b64[idx, tgt]
    pa = np.exp(a64 - lse_a[:, None])
    kl_ab = (pa * (a64 - b64)).sum(axis=1) - (lse_a - lse_b)
    mass_a = pa.sum(axis=1)
    del pa
    pb = np.exp(b64 - lse_b[:, None])
    kl_ba = (pb * (b64 - a64)).sum(axis=1) - (lse_b - lse_a)
    mass_b = pb.sum(axis=1)
    del pb
    max_a = a64.max(axis=1)
    max_b = b64.max(axis=1)
    arg_a = a64.argmax(axis=1)
    arg_b = b64.argmax(axis=1)
    agree = arg_a == arg_b
    if tie_eps >= 0.0:
        if np.any(~agree):
            near = (~agree) & ((a64[idx, arg_b] >= max_a - tie_eps) | (b64[idx, arg_a] >= max_b - tie_eps))
            agree = agree | near
    dlogit = np.abs(a64 - b64).max(axis=1)
    return {"rows": rows, "nll_a": nll_a, "nll_b": nll_b, "kl_ab": kl_ab, "kl_ba": kl_ba,
            "max_dlogit": dlogit,
            "top1_agree": agree.astype(np.int8),
            "top1_strict_agree": (arg_a == arg_b).astype(np.int8),
            "argmax_a": arg_a.astype(np.int64), "argmax_b": arg_b.astype(np.int64),
            "support_mass_min": float(min(mass_a.min(), mass_b.min())),
            "support_mass_max_dev": float(max(np.abs(mass_a - 1.0).max(), np.abs(mass_b - 1.0).max())),
            "nonfinite_rows_a": bad_a, "nonfinite_rows_b": bad_b}


def single_row_metrics(logits: np.ndarray, targets) -> dict:
    """Per-row NLL for one arm, with no KL (a single arm cannot have one)."""
    la = np.asarray(logits, dtype=np.float32)
    rows = int(la.shape[0])
    tgt = np.asarray(targets, dtype=np.int64)
    a64 = la.astype(np.float64)
    lse = _logsumexp_rows(a64)
    nll = lse - a64[np.arange(rows), tgt]
    del a64
    return {"rows": rows, "nll": nll, "nonfinite_rows": int((~np.isfinite(la)).sum(axis=1).astype(bool).sum()),
            "argmax": np.asarray(la).argmax(axis=1).astype(np.int64)}


# ------------------------------------------------------------------ statistics
def wilson(count: int, n: int, z: float = 1.959963984540054) -> tuple:
    """(lower, upper) Wilson score bounds at 95 % for a binomial proportion, as fractions."""
    if n <= 0:
        return (0.0, 1.0)
    p = count / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(0.0, p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile(values, q: float) -> float:
    """numpy's linear interpolation, the same call engine/tests/qwen4/q4_exact.py makes for its p99."""
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, q)) if arr.size else 0.0


def block_bootstrap_indices(n_blocks: int, iters: int, seed: int = 7) -> np.ndarray:
    """(iters, n_blocks) resampled block indices; the block is one whole window, as the design requires."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_blocks, size=(int(iters), int(n_blocks)))


def bootstrap_pooled_dppl(nll_a_by_window, nll_b_by_window, iters: int = 2000, seed: int = 7) -> dict:
    """Pooled delta PPL percent with its 95 % interval, resampling whole windows.

    Pooling is a sum of NLLs over a sum of counted tokens, never a mean of per-window PPLs.
    """
    a = [np.asarray(x, dtype=np.float64) for x in nll_a_by_window]
    b = [np.asarray(x, dtype=np.float64) for x in nll_b_by_window]
    if len(a) != len(b) or not a:
        raise SystemExit("bootstrap needs one NLL array per window on both sides")
    n = len(a)
    point_a = float(np.concatenate(a).mean())
    point_b = float(np.concatenate(b).mean())
    point = 100.0 * (math.exp(point_a - point_b) - 1.0)
    idx = block_bootstrap_indices(n, iters, seed)
    draws = np.empty(int(iters), dtype=np.float64)
    for i in range(int(iters)):
        take = idx[i]
        ma = float(np.concatenate([a[j] for j in take]).mean())
        mb = float(np.concatenate([b[j] for j in take]).mean())
        draws[i] = 100.0 * (math.exp(ma - mb) - 1.0)
    return {"point_pct": point, "lo_pct": percentile(draws, 2.5), "hi_pct": percentile(draws, 97.5),
            "windows": n, "iters": int(iters), "seed": int(seed)}


def bootstrap_pooled_mean(per_window, iters: int = 2000, seed: int = 7) -> dict:
    """Mean of a per-position series, pooled over windows, with its 95 % interval."""
    arrays = [np.asarray(x, dtype=np.float64) for x in per_window]
    if not arrays:
        raise SystemExit("bootstrap needs at least one window")
    point = float(np.concatenate(arrays).mean())
    idx = block_bootstrap_indices(len(arrays), iters, seed)
    draws = np.array([float(np.concatenate([arrays[j] for j in take]).mean()) for take in idx])
    return {"point": point, "lo": percentile(draws, 2.5), "hi": percentile(draws, 97.5),
            "windows": len(arrays), "iters": int(iters), "seed": int(seed)}


def bootstrap_pooled_quantile(per_window, q: float, iters: int = 2000, seed: int = 7) -> dict:
    """A pooled quantile (the p99 tail) with its 95 % interval, resampling whole windows."""
    arrays = [np.asarray(x, dtype=np.float64) for x in per_window]
    if not arrays:
        raise SystemExit("bootstrap needs at least one window")
    point = percentile(np.concatenate(arrays), q)
    idx = block_bootstrap_indices(len(arrays), iters, seed)
    draws = np.array([percentile(np.concatenate([arrays[j] for j in take]), q) for take in idx])
    return {"point": point, "lo": percentile(draws, 2.5), "hi": percentile(draws, 97.5),
            "windows": len(arrays), "iters": int(iters), "seed": int(seed), "quantile": q}


def token_byte_lengths(token_bytes, ids) -> np.ndarray:
    """Byte length of every target id, from the tokenizer's own byte span, so bits per byte is exact.

    bpb = sum -log2 p(t) / sum len(bytes(t)) is then comparable across tokenizers, which a PPL is not.
    """
    return np.array([len(token_bytes(int(i))) for i in ids], dtype=np.int64)


def bits_per_byte(nll_nats, byte_lengths) -> float:
    nll = np.asarray(nll_nats, dtype=np.float64)
    nbytes = int(np.asarray(byte_lengths, dtype=np.int64).sum())
    if nbytes <= 0:
        raise SystemExit("bits per byte needs a positive byte count over the scored positions")
    return float(nll.sum() / math.log(2.0) / nbytes)


def ppl_from_nll(nll_nats) -> float:
    """exp of the mean NLL per token; an overflow is reported as inf and fails the finiteness check."""
    nll = np.asarray(nll_nats, dtype=np.float64)
    if nll.size == 0:
        return float("nan")
    try:
        return float(math.exp(float(nll.mean())))
    except OverflowError:
        return float("inf")