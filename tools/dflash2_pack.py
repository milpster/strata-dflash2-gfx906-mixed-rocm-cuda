#!/usr/bin/env python3
"""Pack the incoai DFlash2 drafter for Qwen3.8-Flash-Next (safetensors) into the engine's runtime file.

    python tools/dflash2_pack.py model.safetensors config.json out.pack [--q4_0] [--q4_0-selector] [--source <checkpoint>]
    python tools/dflash2_pack.py --convert-selector in.pack out.pack      (a finished Q4_0 pack: its bf16 selector codebooks become Q4_0, nothing else changes)

Format (little endian): "DF2P", u32 version (1), u32 index_len, a text index (padded with spaces so the data starts on a 4096 multiple), then
the tensors, each 256-byte aligned at its offset (from the end of the index).  Index lines: "cfg <key> <value>", "t <name> <dtype> <rows>
<cols> <offset> <bytes>" (a matrix [out][in] is rows x cols; a vector or codebook row set is the leading dims folded into rows), "end".
dtypes: "q8_0" (ggml Q8_0 blocks, 34 bytes per 32 values, rows of the weight matrix [out][in] one after the other: what the engine's
multi-column MMVQ reads), "f32" (norms, the two conv base kernels), "q4_0" (--q4_0: ggml Q4_0 blocks, 18 bytes per 32 values, the matrices only; the engine tiles them like Q8_0, see gemm4_kernel in
src/kernels/cuda/dflash2.cu), "bf16" (the selector's two codebooks: only gathered rows are read; with --q4_0-selector they are "q4_0" rows in block order, not tiled).
The matrices' quantization matches ggml's quantize_row_q8_0 (d = amax / 127, q = round(x / d), d stored as fp16); the research harness
(tools/dflash2/q8test.py) measured no acceptance loss from it.

A pack is refused (ValueError, no file written) when the config asks for something the engine would not do, instead of being written with
that fact dropped. Three such cases: a DF2P v1 index has no field at all for the attention schedule per layer, the rotary placement per layer, the
tap readout mode, rope scaling, a bias or a second head; the block size, the convolution kernel, the convolution group and the selector top-k are
fixed by the kernels while the loader does not check them, so a pack that says otherwise would be loaded and run with the fixed values; and the
config's activation, dropout, norm, sink, attention scaling, projector and logit scaling have no tensor or index field to carry them. See
unsupported(). An is_causal config is accepted only for the Qwen4 geometry whose service runs causal block attention (2048 wide, taps
19/23/27/31/35): the pack keeps the `causal 1` line the pinned Qwen4 pack holds, and a non-causal config at that geometry is refused, because the
line is the only way a pack could say so. Every other geometry runs non-causal, so a causal config there is refused instead of written. After the config, the file's own
tensor shapes are checked against it (check_tensors): the loader never compares a tensor to the manifest, so a mismatched tensor would be read as
whatever its neighbour happens to hold.

Rules the engine already enforces are not restated: the loader's shape gate (src/core/dflash2.cpp, load()) rejects heads, KV heads, head_dim,
rank, hidden size, layer count and the window it cannot hold, and tools/dflash_gguf.py validates the config for the GGUF path. That shared
validator cannot be called from here (the packaged Control ships gguf_reader.py and this file, while dflash_gguf.py imports gguf_writer), so its
config rules are held in unsupported() and tools/test_dflash2_pack.py runs both against the same configs.

The provenance line is what the caller states (--source, or pack(source=...)), else the config's own name (source, _name_or_path, name_or_path),
else "unspecified", which names no checkpoint at all. Geometry is not consulted: the same weights under another name are another checkpoint, and
only the caller or the config can say which one. The official fetch path states the pinned repository and revision itself
(strata_control/drafting_fetch.py: f"{drafting.REPO} {drafting.REVISION[:8]}"), because its config.json names no source.
"""
import json
import math
import struct
import sys

import numpy as np


class SafeTensors:
    """A .safetensors file read with numpy alone (no torch, no safetensors package: this runs on the person's PC, where neither is
    installed). The format is a little-endian u64 header length, a JSON header {name: {dtype, shape, data_offsets}}, then the raw data."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            if n > (64 << 20):
                raise ValueError("not a safetensors file (header too large)")
            self.header = json.loads(fh.read(n))
        self.base = 8 + n
        self.header.pop("__metadata__", None)

    def raw(self, name):
        """-> (dtype string, shape, uint8 memmap of the tensor's bytes)"""
        info = self.header[name]
        lo, hi = info["data_offsets"]
        return info["dtype"], info["shape"], np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.base + lo, shape=(hi - lo,))

    def get_float32(self, name):
        """-> float32 ndarray (bf16 and f16 tensors are widened exactly)"""
        dtype, shape, data = self.raw(name)
        if dtype == "BF16":
            return (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        raise ValueError("%s: unsupported dtype %s" % (name, dtype))

    def get_bf16_bits(self, name):
        dtype, shape, data = self.raw(name)
        if dtype != "BF16":
            raise ValueError("%s: expected BF16, found %s" % (name, dtype))
        return np.frombuffer(data, dtype=np.uint16).reshape(shape).copy()


def load_tensor(f, name):
    """-> float32 ndarray (bf16 tensors are widened exactly)"""
    return f.get_float32(name)


def raw_bf16(f, name):
    return np.ascontiguousarray(f.get_bf16_bits(name))


def quant_q8_0(w):
    """w: float32 [rows, cols], cols % 32 == 0 -> bytes of rows * cols/32 blocks (fp16 d, 32 int8)"""
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(axis=-1)
    d = amax / 127.0
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0)
    q = np.rint(b * inv[..., None]).astype(np.int8)       # round half to even; ggml uses roundf (ties are measure-zero for these weights)
    out = np.empty((rows, cols // 32, 34), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


def quant_q4_0(w):
    """w: float32 [rows, cols], cols % 32 == 0 -> bytes of rows * cols/32 ggml Q4_0 blocks (fp16 d, 16 bytes: value i in the low nibble of byte i, value i + 16 in the high
    nibble).  ggml's quantize_row_q4_0_ref: d = (the value of largest magnitude) / -8, q = min(15, int(x / d + 8.5)); the scale is stored as fp16, q uses the float d."""
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32).astype(np.float32)
    idx = np.abs(b).argmax(axis=-1)
    mx = np.take_along_axis(b, idx[..., None], axis=-1)[..., 0]
    d = mx / np.float32(-8.0)
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0).astype(np.float32)
    q = np.minimum(15, (b * inv[..., None] + np.float32(8.5)).astype(np.int32)).astype(np.uint8)
    out = np.empty((rows, cols // 32, 18), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return out.tobytes()


TAP_MODES = ("token", "token_readout")   # the engine's readout: one tap per target layer at a token (Verifier::gather_taps)

# Keys that describe a scaled rope. The engine stores one base and rotates every head at every position with plain neox rope, so a config that
# states any of them differently from the identity is refused. original_max_position_embeddings has no identity value: stating it at all is a
# scaled-rope statement.
ROPE_FACTORS = ("factor", "alpha", "beta", "low_freq_factor", "high_freq_factor")

# The keys a rope mapping may hold. rope_theta and partial_rotary_factor are checked for agreement, rope_type and type for the default kind,
# use_fope for false, and the factor keys for the identity; any other key is a rotary fact a pack has no field for (mscale, attention_factor,
# a nested rope_scaling), so it is refused instead of silently dropped.
ROPE_KEYS = ("rope_theta", "partial_rotary_factor", "rope_type", "type", "use_fope", "original_max_position_embeddings") + ROPE_FACTORS

# Geometry the kernels fix while the loader does not check the manifest: a pack that says otherwise is loaded and run with these values, so the packer
# refuses to write numbers the engine will not honour. Only what the loader itself rejects loudly (heads, KV heads, head_dim, rank, hidden, layers,
# window - load() in src/core/dflash2.cpp) is left to it.
FIXED_GEOMETRY = (
    ("block_size", 8, "the block is 8 rows: kRows, include/strata/core/dflash2.hpp"),
    ("conv_kernel_size", 2, "the convolutions are 2-tap: src/kernels/cuda/dflash2.cu"),
    ("conv_group_size", 16, "the dynamic coefficients are two rows of hidden/16 per convolution: dyn_stride 640 and dyn + 320, src/core/dflash2.cpp"),
    ("selector_top_k", 16, "the top-k kernel scores 16 candidates a row: kDf2TopK, include/strata/kernels/dflash2.hpp"),
)

# The provenance line of a pack whose caller and config both say nothing: it names no checkpoint, which is true. The official fetch path states the
# pinned repository and revision explicitly so its pack keeps the bytes and SHA-256 strata_control/drafting.py pins.
UNSPECIFIED_SOURCE = "unspecified"


def merged_config(cfg):
    """The config as one flat dict: the HF layout keeps the drafter's own keys in `dflash_config`, a flattened config (the GGUF converters' shape)
    keeps them at the top level. Nested keys win when both are there."""
    d = dict(cfg)
    d.update(cfg.get("dflash_config") or {})
    return d


def no_rope_layers(value, layers=None):
    """-> (layer ids, note) for a no-rope field. A bool mask, or a 0/1 mask whose length is the model's layer count, is read as a mask; any other
    list is read as layer ids. A 0/1 list that cannot be a mask for this model is read as ids and gets a note, so a no-rope fact is never dropped
    in silence: [0] marks layer 0, while [0, 0] on a two-layer model marks nothing. A one-layer model cannot tell a [0] mask from layer 0, so that
    one list is refused rather than read either way."""
    if value is None:
        return [], None
    if isinstance(value, bool):
        return ([0] if value else []), None
    if isinstance(value, int):
        return [value], None
    if not isinstance(value, (list, tuple)):
        return [], "is neither a mask nor layer ids"
    values = list(value)
    if all(v is True or v is False for v in values):
        note = None if layers is None or len(values) == layers else "a mask of %d for %d layers" % (len(values), layers)
        return [i for i, v in enumerate(values) if v], note
    if all(type(v) is int for v in values) and all(v >= 0 for v in values):
        if all(v in (0, 1) for v in values):
            if layers == 1 and values == [0]:   # a mask that marks nothing or layer 0: refused, never guessed
                return values, "is ambiguous for 1 layer (a mask that marks nothing or layer 0); it is read as layer 0"
            if layers is None or len(values) == layers:
                return [i for i, v in enumerate(values) if v], None
            return values, "a 0/1 list of %d is not a mask for %d layers; it is read as layer ids" % (len(values), layers)
        return values, None
    return [], "is neither a mask nor layer ids"


def rope_facts(d):
    """-> (rope_theta, gaps) for a merged config, fail-closed. A config may state the base and the rotation width at the top level, under
    `rope_parameters`, and again under a `rope_scaling` mirror; a pack stores exactly one of each, so every place that states one must state the
    same one (an explicit null is "not set") and the mirror may only repeat it. The pinned Qwen4 config repeats rope_theta 10000000,
    partial_rotary_factor 1.0, rope_type default and use_fope false exactly that way, which is what this accepts. Everything the engine does not do
    is refused instead: a non-default rope_type or type, a scaling factor or original length in either mapping, a rotary key the pack has no
    field for, a fope switch, an interleaved rope, a base that is not a positive finite number. The engine's rope is neox-style and rotates every
    head (engine/src/kernels/cuda/rope.cu: rope_neox_kernel)."""
    gaps = []
    views = []
    for name in ("rope_parameters", "rope_scaling"):
        value = d.get(name)
        if value is None:
            views.append({})
        elif isinstance(value, dict):
            views.append(value)
        else:
            gaps.append("%s %s (a mapping of rotary facts, not a %s)" % (name, value, type(value).__name__))
            views.append({})
    rope, scaling = views

    def agree(key, default=None):
        stated = [v for v in (d.get(key), rope.get(key), scaling.get(key)) if v is not None]
        if stated and any(v != stated[0] for v in stated[1:]):
            gaps.append("%s %s (the config states it in more than one place with different values)"
                        % (key, "/".join(str(v) for v in stated)))
            return None, False
        return (stated[0] if stated else default), True

    theta, theta_stated = agree("rope_theta")
    partial, partial_stated = agree("partial_rotary_factor", 1.0)
    if theta_stated and theta is None:
        gaps.append("rope_theta missing (the config names no rope_theta: neither rope_parameters nor the top level states one)")
    elif theta_stated and (isinstance(theta, bool) or not isinstance(theta, (int, float)) or not math.isfinite(theta) or theta <= 0):
        gaps.append("rope_theta %s (a rotary base must be a positive finite number)" % (theta,))
    if partial_stated and (isinstance(partial, bool) or not isinstance(partial, (int, float)) or partial != 1.0):
        gaps.append("partial_rotary_factor %s (the engine rotates every head at every layer)" % (partial,))
    def identity(value):
        return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and value == 1.0)

    # both mappings are read the same way: the pinned Qwen4 config repeats its whole rope under rope_scaling, so a scaling statement is a
    # scaling statement wherever it sits, and a key the pack cannot carry is refused rather than passed over because it was in the other mapping
    kinds = sorted({str(m[name]) for m in (rope, scaling) for name in ("rope_type", "type")
                    if m.get(name) is not None and m.get(name) != "default"})
    scaled = sorted({"%s %s" % (name, m[name]) for m in (rope, scaling) for name in ROPE_FACTORS if not identity(m.get(name))})
    original = sorted({str(m["original_max_position_embeddings"]) for m in (rope, scaling)
                       if m.get("original_max_position_embeddings") is not None})
    if original:
        scaled.append("original_max_position_embeddings " + "/".join(original))
    unknown = sorted({"%s %s in %s" % (name, m[name], where) for where, m in (("rope_parameters", rope), ("rope_scaling", scaling))
                      for name in m if name not in ROPE_KEYS})
    if kinds or scaled:
        gaps.append("scaled rope %s (the engine stores one rope_theta and applies no scaling)" % "/".join(kinds + scaled))
    if unknown:
        gaps.append("rope key %s (the pack stores one rope_theta and no other rotary fact)" % "/".join(unknown))
    if d.get("use_fope") or rope.get("use_fope") or scaling.get("use_fope"):
        gaps.append("use_fope true (the engine rotates positions with plain rope)")
    for key in ("rope_is_neox_style", "is_neox_style"):
        value = d.get(key)
        if value is not None and value is not True:
            gaps.append("%s %s (the engine's rope is neox-style: the first half of each head rotates against the second)" % (key, value))
    return theta, gaps


def unsupported(cfg):
    """-> everything a DF2P v1 pack cannot carry for this config, as readable strings. Three classes: facts with no index field at all (the per-layer
    attention schedule, the per-layer rotary placement, a rope that is scaled, contradictory or not plain neox, a bias, a second head, a mask token
    outside the vocabulary, a causal config outside the Qwen4 geometry or a non-causal one at it); geometry the kernels fix while the loader does not
    check it (FIXED_GEOMETRY); and config facts with no tensor or index field to carry them (activation, dropout, norm, sink, attention scaling,
    projector, logit scaling). An explicit null reads as "not set", the way the pinned Qwen4 config states softcapping and the unused heads.
    The rules tools/dflash_gguf.py.normalize_config states for the GGUF path are mirrored here because that module cannot be imported into the
    packaged Control (it needs gguf_writer); tools/test_dflash2_pack.py runs both over the same configs. Rules the loader enforces loudly are
    deliberately not restated."""
    d = merged_config(cfg)
    gaps = []
    archs = d.get("architectures")
    if archs and any(a != "DFlash2DraftModel" for a in archs):
        gaps.append("architectures %s (this packer writes the DFlash2DraftModel layout)" % "/".join(str(a) for a in archs))
    if d.get("hidden_act", "silu") != "silu":
        gaps.append("hidden_act %s (the engine's MLP is SiLU)" % d["hidden_act"])
    if d.get("attention_bias") or d.get("mlp_bias") or d.get("qkv_bias"):
        gaps.append("attention_bias/mlp_bias (the pack carries no bias tensor)")
    if d.get("is_causal") and not qwen4_geometry(d):
        gaps.append("is_causal true (only the Qwen4 geometry runs causal block attention: 2048 wide, taps 19/23/27/31/35)")
    if qwen4_geometry(d) and not d.get("is_causal"):
        gaps.append("is_causal %s (the Qwen4 geometry runs causal block attention and its pack states `causal 1`, so a non-causal config at it "
                    "cannot be packed faithfully)" % ("not set" if d.get("is_causal") is None else d.get("is_causal"),))
    if d.get("attention_dropout"):
        gaps.append("attention_dropout %s (the engine applies no dropout)" % d["attention_dropout"])
    for key, want in (("input_embedding_scale", 1.0), ("output_multiplier", 1.0), ("final_logit_softcapping", 0.0)):
        value = d.get(key)
        if value is not None and value != want:   # an explicit null is "not set": the pinned Qwen4 config writes softcapping as null
            gaps.append("%s %s (the engine scales no embedding or logit)" % (key, value))
    if d.get("use_gemma_norm"):
        gaps.append("use_gemma_norm true (the engine's RMSNorm is plain)")
    if d.get("attention_sink_bias"):
        gaps.append("attention_sink_bias true (the engine's attention has no sink term)")
    if d.get("attention_value_scale") not in (None, 1.0):
        gaps.append("attention_value_scale %s (the engine scales no attention value)" % (d["attention_value_scale"],))
    if d.get("projector_type"):
        gaps.append("projector_type %s (the pack carries no projector)" % d["projector_type"])
    if d.get("markov_rank") or d.get("enable_confidence_head"):
        gaps.append("markov_rank %s / enable_confidence_head %s (the pack carries no such head)" % (d.get("markov_rank"), d.get("enable_confidence_head")))
    if d.get("sample_from_anchor"):
        gaps.append("sample_from_anchor true (the engine reads the target's own taps)")
    mode = d.get("tap_mode")
    if mode is not None and mode not in TAP_MODES:
        gaps.append("tap_mode %s (the engine reads one tap per layer at a token)" % mode)
    types = d.get("layer_types")
    if types is not None:
        if len(types) != d.get("num_hidden_layers"):
            gaps.append("layer_types has %d entries for %s layers" % (len(types), d.get("num_hidden_layers")))
        if any(t != "sliding_attention" for t in types):
            gaps.append("layer_types %s (the engine has one uniform sliding-window attention)" % "/".join(str(t) for t in types))
    if d.get("use_sliding_window") is False and d.get("sliding_window"):
        gaps.append("use_sliding_window false with sliding_window %s (the engine always slides)" % d["sliding_window"])
    interval = d.get("full_attention_interval")
    if interval:
        gaps.append("full_attention_interval %s (the engine has no full-attention layer)" % interval)
    gaps.extend(rope_facts(d)[1])
    layers = d.get("num_hidden_layers")
    for key in ("no_rope_layers", "no_rope_layer_ids", "nope_layer_ids"):
        if key in d:
            ids, note = no_rope_layers(d.get(key), layers)
            if ids:
                gaps.append("%s %s (the engine has no unrotated layer)" % (key, ",".join(str(x) for x in ids)))
            if note:
                gaps.append("%s %s %s" % (key, d.get(key), note))
    taps = d.get("target_layer_ids")
    if not isinstance(taps, list) or not taps or any(type(x) is not int or x < 0 for x in taps) or taps != sorted(set(taps)):
        gaps.append("target_layer_ids %s (the engine reads one tap per target layer, strictly increasing)" % (taps,))
    else:
        num_target = d.get("num_target_layers")
        if num_target is not None and (not isinstance(num_target, int) or isinstance(num_target, bool) or num_target <= max(taps)):
            gaps.append("target_layer_ids %s outside num_target_layers %s" % (",".join(str(x) for x in taps), num_target))
    vocab = d.get("vocab_size")
    if not isinstance(vocab, int) or isinstance(vocab, bool) or vocab <= 0:
        gaps.append("vocab_size %s (the pack writes a codebook row per token)" % (vocab,))
    mask = d.get("mask_token_id")
    if not isinstance(mask, int) or isinstance(mask, bool) or mask < 0 or (isinstance(vocab, int) and not isinstance(vocab, bool) and mask >= vocab):
        gaps.append("mask_token_id %s (must be a token id inside vocab_size %s)" % (mask, d.get("vocab_size")))
    for key, want, why in FIXED_GEOMETRY:
        if d.get(key) != want:
            gaps.append("%s %s, the engine fixes it at %d (%s)" % (key, d.get(key), want, why))
    group = d.get("conv_group_size")
    if isinstance(group, int) and not isinstance(group, bool) and group > 0 and isinstance(d.get("hidden_size"), int) and d["hidden_size"] % group:
        gaps.append("conv_group_size %d does not divide hidden_size %d" % (group, d["hidden_size"]))
    return gaps


def rope_theta(cfg):
    """The rotary base: the HF layout nests it in rope_parameters, a flat config keeps it at the top level. Missing, stated twice with different
    values, or not a positive finite number is a clear refusal, not a KeyError from a subscript or a nonsensical index line."""
    theta, gaps = rope_facts(merged_config(cfg))
    gaps = [g for g in gaps if g.startswith("rope_theta ")]
    if gaps:
        raise ValueError("dflash2: " + "; ".join(gaps))
    return theta


def qwen4_geometry(d):
    """True for the one shape whose service runs causal block attention inside the drafted rows: the RadixArk Qwen4-35B-A3B-Dflash2 drafter,
    2048 wide with the five taps 19/23/27/31/35. Its q4_lite program defaults causal from the geometry and reads a `causal` index line when one is
    present (engine/src/q4lite/q4_dflash2_bw.cu), so a config at this geometry packs with the `causal 1` line the pinned Qwen4 pack holds. A
    non-causal config at it is refused, because the pack would have to say so with the same line the pinned pack uses for the opposite; every other
    geometry runs non-causal, so a causal config there is refused instead of packed."""
    return d.get("hidden_size") == 2048 and d.get("target_layer_ids") == [19, 23, 27, 31, 35]


def provenance(d, explicit=None):
    """What the pack may say it came from, in this order: the source the caller states, the config's own name, else UNSPECIFIED_SOURCE. Geometry
    plays no part: the same weights under another name are another checkpoint, and only the caller or the config can say which one."""
    if explicit:
        return explicit
    return d.get("source") or d.get("_name_or_path") or d.get("name_or_path") or UNSPECIFIED_SOURCE


def metadata_lines(cfg, source=None):
    """The index's `cfg` lines for a config, in a fixed order: a pack written from an unchanged config must not move a byte, and the order is
    what an older pack holds. Only values the engine honours reach a pack (unsupported()); this builder still records whatever the config says, so
    the refusal and the record can be read together. `causal 1` follows the source line, where the pinned Qwen4 pack holds it, and only for the
    Qwen4 geometry whose service runs causal."""
    d = merged_config(cfg)
    meta = {
        "hidden": d["hidden_size"], "layers": d["num_hidden_layers"], "heads": d["num_attention_heads"], "kv_heads": d["num_key_value_heads"],
        "head_dim": d["head_dim"], "inter": d["intermediate_size"], "window": d["sliding_window"], "rope_theta": rope_theta(cfg),
        "eps": d["rms_norm_eps"], "block": d["block_size"], "conv_group": d["conv_group_size"], "conv_kernel": d["conv_kernel_size"],
        "mask_token": d["mask_token_id"], "rank": d["selector_rank"], "top_k": d["selector_top_k"], "taps": d["target_layer_ids"],
        "vocab": d["vocab_size"], "source": provenance(d, source),
    }
    lines = []
    for k, v in meta.items():
        if k == "taps":
            v = ",".join(str(x) for x in v)
        lines.append("cfg %s %s" % (k, str(v).replace(" ", "_")))
    if d.get("is_causal") and qwen4_geometry(d):
        lines.append("cfg causal 1")   # last, after the source line: the pinned Qwen4 pack's ordering
    return lines


def expected_shapes(d):
    """-> [(tensor, shape)] the pack writes for a config. It is the layout src/core/dflash2.cpp reads, so the loader can compare a tensor to the
    manifest: without this a mismatched tensor is read at whatever offset follows, and a taps list that does not match fc.weight silently fans in
    the wrong columns."""
    H, HD = d["hidden_size"], d["head_dim"]
    q, kv, inter = d["num_attention_heads"] * HD, d["num_key_value_heads"] * HD, d["intermediate_size"]
    conv = (4 * H // d["conv_group_size"], H)
    out = [("fc.weight", (H, len(d["target_layer_ids"]) * H)), ("hidden_norm.weight", (H,)), ("norm.weight", (H,))]
    for l in range(d["num_hidden_layers"]):
        p = "layers.%d." % l
        out += [
            (p + "self_attn.q_proj.weight", (q, H)), (p + "self_attn.k_proj.weight", (kv, H)), (p + "self_attn.v_proj.weight", (kv, H)),
            (p + "self_attn.o_proj.weight", (H, q)), (p + "mlp.gate_proj.weight", (inter, H)), (p + "mlp.up_proj.weight", (inter, H)),
            (p + "mlp.down_proj.weight", (H, inter)), (p + "attention_conv.base_kernel", (2, 2, H)), (p + "mlp_conv.base_kernel", (2, 2, H)),
            (p + "attention_conv.kernel_projection.weight", conv), (p + "mlp_conv.kernel_projection.weight", conv),
            (p + "input_layernorm.weight", (H,)), (p + "post_attention_layernorm.weight", (H,)),
            (p + "self_attn.q_norm.weight", (HD,)), (p + "self_attn.k_norm.weight", (HD,)),
        ]
    out += [
        ("candidate_selector.hidden_projection.weight", (d["selector_rank"], H)),
        ("candidate_selector.predecessor_codebook", (d["vocab_size"], d["selector_rank"])),
        ("candidate_selector.successor_codebook", (d["vocab_size"], d["selector_rank"])),
    ]
    return out


def check_tensors(header, d):
    """Refuse a file whose tensors do not fit the config, before a byte of the pack is written: every tensor the pack copies must have the shape
    the engine reads it as."""
    bad = []
    for name, want in expected_shapes(d):
        info = header.get(name)
        if info is None:
            bad.append("%s is missing" % name)
        elif tuple(info["shape"]) != want:
            bad.append("%s is %s, the pack layout wants %s" % (name, tuple(info["shape"]), want))
    if bad:
        raise ValueError("dflash2: the tensors do not fit this config: %s; no pack is written" % "; ".join(bad))


def pack(st_path, cfg_path, out_path, say=print, q4=False, q4_selector=False, source=None):
    """Write the engine's runtime file for the drafter in `st_path` (+ its config.json). `source` states the checkpoint's provenance.
    Returns the number of bytes written."""
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    d = merged_config(cfg)
    gaps = unsupported(cfg)
    if gaps:
        raise ValueError("dflash2: %s cannot be packed for this engine: %s; no pack is written" % (cfg_path, "; ".join(gaps)))
    lines = metadata_lines(cfg, source)   # also refuses a config with no rope_theta, before any weight is read
    f = SafeTensors(st_path)
    check_tensors(f.header, d)
    tensors = []
    blobs = []

    def add(name, dtype, shape, data):
        tensors.append({"name": name, "dtype": dtype, "shape": list(shape), "bytes": len(data)})
        blobs.append(data)

    def mat(name, new=None):
        w = load_tensor(f, name)
        assert w.ndim == 2
        if q4:
            add(new or name, "q4_0", w.shape, quant_q4_0(w))
        else:
            add(new or name, "q8_0", w.shape, quant_q8_0(w))

    def vec(name, new=None):
        w = load_tensor(f, name)
        add(new or name, "f32", w.shape, np.ascontiguousarray(w, np.float32).tobytes())

    L = d["num_hidden_layers"]   # merged: the index says cfg layers L, so the writer counts the same layers
    mat("fc.weight")
    vec("hidden_norm.weight")
    vec("norm.weight")
    for l in range(L):
        p = "layers.%d." % l
        for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                  "mlp.down_proj", "attention_conv.kernel_projection", "mlp_conv.kernel_projection"):
            mat(p + n + ".weight")
        for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            vec(p + n + ".weight")
        vec(p + "attention_conv.base_kernel")
        vec(p + "mlp_conv.base_kernel")
    mat("candidate_selector.hidden_projection.weight")
    for n in ("predecessor_codebook", "successor_codebook"):
        if q4_selector:   # --q4_0-selector: ggml Q4_0 rows in block order (NOT tiled): 8 blocks of 18 bytes a row of 256, the community GGUF's selector_* bytes
            w = load_tensor(f, "candidate_selector." + n)
            add("candidate_selector." + n, "q4_0", w.shape, quant_q4_0(w))
            continue
        a = raw_bf16(f, "candidate_selector." + n)
        add("candidate_selector." + n, "bf16", a.shape, a.tobytes())

    # offsets: relative to the end of the (padded) index; 256-byte aligned
    off = 0
    for t in tensors:
        off = (off + 255) & ~255
        t["offset"] = off
        off += t["bytes"]
    for t in tensors:
        sh = t["shape"] + [1] * (2 - len(t["shape"])) if len(t["shape"]) < 2 else t["shape"]
        lines.append("t %s %s %d %d %d %d" % (t["name"], t["dtype"], int(np.prod(sh[:-1])), sh[-1], t["offset"], t["bytes"]))
    lines.append("end")
    js = ("\n".join(lines) + "\n").encode()
    js += b" " * ((-(len(js) + 12)) % 4096)
    with open(out_path, "wb") as o:
        o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
        base = o.tell()
        for t, b in zip(tensors, blobs):
            o.seek(base + t["offset"])
            o.write(b)
    say("wrote %s: %d tensors, %.1f MB" % (out_path, len(tensors), (base + off) / 1e6))
    return base + off


def convert_selector_q4(src_path, dst_path, say=print, rows_per_step=16384):
    """Rewrite a finished DF2P pack with the selector's two codebooks as Q4_0 rows: every other tensor's bytes are carried over unchanged, the two bf16 codebooks
    (tensors `candidate_selector.predecessor_codebook` / `successor_codebook`, [vocab x 256]) are widened exactly to float32 and quantized by quant_q4_0, which is
    ggml's quantize_row_q4_0_ref.  The result is byte-identical to `pack(..., q4=True, q4_selector=True)` from the same safetensors file (and the codebooks are the
    bytes of the community GGUF nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF, selector_predecessor / selector_successor).  Memory stays under ~300 MB: the codebooks go
    through `rows_per_step` rows at a time.  Returns the size written.  Needs only numpy, no network."""
    with open(src_path, "rb") as fh:
        if fh.read(4) != b"DF2P":
            raise ValueError("not a DF2P pack")
        version, index_len = struct.unpack("<II", fh.read(8))
        if version != 1:
            raise ValueError("unknown DF2P version %d" % version)
        index = fh.read(index_len).decode()
        base = 12 + index_len
        cfg_lines, tensors = [], []
        for line in index.split("\n"):
            w = line.split()
            if not w or w[0] == "end":
                continue
            if w[0] == "cfg":
                cfg_lines.append(line)
            elif w[0] == "t":
                tensors.append({"name": w[1], "dtype": w[2], "rows": int(w[3]), "cols": int(w[4]), "offset": int(w[5]), "bytes": int(w[6])})
        books = ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")
        for t in tensors:
            if t["name"] in books:
                if t["dtype"] != "bf16":
                    raise ValueError("%s is already %s" % (t["name"], t["dtype"]))
                if t["cols"] % 32:
                    raise ValueError("%s: %d columns" % (t["name"], t["cols"]))
        off = 0
        for t in tensors:
            if t["name"] in books:
                t["new_bytes"] = t["rows"] * (t["cols"] // 32) * 18
                t["new_dtype"] = "q4_0"
            else:
                t["new_bytes"], t["new_dtype"] = t["bytes"], t["dtype"]
            off = (off + 255) & ~255
            t["new_offset"] = off
            off += t["new_bytes"]
        lines = list(cfg_lines)
        for t in tensors:
            lines.append("t %s %s %d %d %d %d" % (t["name"], t["new_dtype"], t["rows"], t["cols"], t["new_offset"], t["new_bytes"]))
        lines.append("end")
        js = ("\n".join(lines) + "\n").encode()
        js += b" " * ((-(len(js) + 12)) % 4096)
        with open(dst_path, "wb") as out:
            out.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
            new_base = out.tell()
            for t in tensors:
                out.seek(new_base + t["new_offset"])
                fh.seek(base + t["offset"])
                if t["name"] not in books:
                    left = t["bytes"]
                    while left:
                        block = fh.read(min(left, 1 << 24))
                        if not block:
                            raise ValueError("%s: the pack is shorter than its index" % t["name"])
                        out.write(block)
                        left -= len(block)
                    continue
                for r0 in range(0, t["rows"], rows_per_step):
                    n = min(rows_per_step, t["rows"] - r0)
                    raw = np.frombuffer(fh.read(n * t["cols"] * 2), dtype=np.uint16)
                    if raw.size != n * t["cols"]:
                        raise ValueError("%s: the pack is shorter than its index" % t["name"])
                    w = (raw.astype(np.uint32) << 16).view(np.float32).reshape(n, t["cols"])
                    out.write(quant_q4_0(w))
            out.seek(new_base + off)        # the last tensor ends the file (the pack writer's size is base + off too)
            out.truncate(new_base + off)
    say("wrote %s: %d tensors, %.1f MB" % (dst_path, len(tensors), (new_base + off) / 1e6))
    return new_base + off


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--convert-selector":
        convert_selector_q4(sys.argv[2], sys.argv[3])
        return
    rest = list(sys.argv[1:])
    source = None
    for a in list(rest):
        if a == "--source":
            i = rest.index(a)
            if i + 1 >= len(rest):
                sys.exit("--source needs a value")
            source = rest[i + 1]
            del rest[i:i + 2]
        elif a.startswith("--source="):
            source = a.split("=", 1)[1]
            rest.remove(a)
    if source is not None and not source.strip():
        sys.exit("--source needs a value")
    q4 = "--q4_0" in rest or "--q4_0-selector" in rest
    q4_selector = "--q4_0-selector" in rest
    args = [a for a in rest if a not in ("--q4_0", "--q4_0-selector")]
    if len(args) < 3:
        sys.exit(__doc__)
    pack(*args[:3], q4=q4, q4_selector=q4_selector, source=source)


if __name__ == "__main__":
    main()
