#!/usr/bin/env python3
"""terminal/tools/dflash2_pack.py reads a .safetensors file with numpy alone (the person's PC has neither torch nor the safetensors package), writes
the same runtime file the torch-based version wrote, and refuses - before it opens the output - a config the engine would not honour or a tensor set
that does not fit the config.

    python terminal/tools/test_dflash2_pack.py
"""
import copy
import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dflash2_pack as new  # noqa: E402

# terminal/tools/dflash2_pack.py as it was imported (the Strata 0.2.37 Qwen4 overhaul): the writer whose bytes the pins were measured on.
STAGED = "642d27b6a5"

L, H, INTER, HEADS, KV, HD, RANK, VOCAB = 2, 64, 96, 2, 1, 32, 32, 128
# A synthetic block-8 draft for the packer's own tests: the geometry the flash_next kernels fix, scaled until a pack is a few hundred KB. It is not
# a published checkpoint and claims none (the source line is the one the pinned packs hold).
CFG = {"num_hidden_layers": L, "hidden_size": H, "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HD,
       "intermediate_size": INTER, "sliding_window": 128, "rope_parameters": {"rope_theta": 1000000.0}, "rms_norm_eps": 1e-6, "vocab_size": VOCAB,
       "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 7, "selector_rank": RANK,
                         "selector_top_k": 16, "target_layer_ids": [1, 2, 3]}}

# A synthetic drafter of the Qwen4 shape: 2048 wide with the five taps of the RadixArk Qwen4-35B-A3B-Dflash2 drafter, which is the one geometry
# whose service runs causal block attention. Small heads, one layer, a 64-token vocabulary: the identifying facts are the width and the taps.
QWEN4 = {"num_hidden_layers": 1, "hidden_size": 2048, "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 128,
         "intermediate_size": 32, "sliding_window": 128, "rope_parameters": {"rope_theta": 1000000.0}, "rms_norm_eps": 1e-6,
         "vocab_size": 64, "is_causal": True,
         "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 7, "selector_rank": 8,
                           "selector_top_k": 16, "target_layer_ids": [19, 23, 27, 31, 35]}}

# The pinned checkpoint's own config.json (strata_control/drafting.py: REPO/REVISION; sha256 2409575986f9...4cc3b1b9 of the file)
OFFICIAL = {
    "architectures": ["DFlash2DraftModel"], "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 248044,
    "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248077, "selector_rank": 256,
                      "selector_top_k": 16, "target_layer_ids": [5, 15, 25, 35, 45]},
    "dtype": "bfloat16", "eos_token_id": 248044, "head_dim": 128, "hidden_act": "silu", "hidden_size": 2560, "initializer_range": 0.02,
    "intermediate_size": 7680, "is_causal": False, "layer_types": ["sliding_attention"] * 5, "max_position_embeddings": 262144,
    "max_window_layers": 5, "model_type": "qwen3", "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
    "num_target_layers": 48, "pad_token_id": None, "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
    "sliding_window": 2048, "tie_word_embeddings": False, "transformers_version": "5.12.1", "use_cache": False, "use_sliding_window": True,
    "vocab_size": 248320,
}

# Verbatim config.json of the published NemoChonk-Nano-95B-A7B-DFlash2 drafter (engine/tests/nemochonk/test_dflash2_config.cpp: kPublishedConfig):
# blocks of 16, a 4-tap convolution, top-k 32, a 4096 window, four sliding layers to one full layer, a block readout tap mode, no rope on layer 4,
# taps 0/10/19/29/39 and model_type qwen3 - a different architecture, not a scaled variant of the one this packer writes.
PUBLISHED = json.loads(r"""
{
  "architectures": ["DFlash2DraftModel"],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 1,
  "dflash_config": {
    "block_size": 16,
    "conv_group_size": 16,
    "conv_kernel_size": 4,
    "mask_token_id": 999,
    "selector_rank": 256,
    "selector_top_k": 32,
    "tap_mode": "block_readout",
    "target_layer_ids": [0, 10, 19, 29, 39]
  },
  "draft_vocab_size": 262144,
  "dtype": "bfloat16",
  "eos_token_id": 2,
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 3072,
  "initializer_range": 0.02,
  "intermediate_size": 12288,
  "is_causal": false,
  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
  "max_position_embeddings": 1048576,
  "max_window_layers": 5,
  "model_type": "qwen3",
  "no_rope_layers": [4],
  "num_attention_heads": 24,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "num_target_layers": 40,
  "pad_token_id": 11,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
  "rope_theta": 10000.0,
  "sliding_window": 4096,
  "tie_word_embeddings": false,
  "use_cache": true,
  "use_sliding_window": true,
  "vocab_size": 262144
}
""")


# The pinned RadixArk/Qwen4-35B-A3B-Dflash2 config.json, verbatim (revision e2d573467f835d61d460885e34eb2b0fdd52f187, sha256
# 62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f): the published drafter whose service runs causal block attention, and the
# config the QWEN4 pin was measured on. The test re-checks the hash, so this copy cannot drift from the pin.
QWEN4_PIN_JSON = r'''{
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "initializer_range": 0.02,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "is_causal": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "max_window_layers": 5,
  "rope_theta": 10000000,
  "partial_rotary_factor": 1.0,
  "rope_scaling": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_is_neox_style": true,
  "is_neox_style": true,
  "attention_sink_bias": false,
  "pad_token_id": null,
  "bos_token_id": null,
  "eos_token_id": null,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [
      19,
      23,
      27,
      31,
      35
    ],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": [
    "DFlash2DraftModel"
  ],
  "torch_dtype": "bfloat16",
  "specforge_artifact": {
    "format": "sglang",
    "version": 1,
    "converter_version": 1,
    "sglang_commit": "c19e9c7d19a873498c4fee1d789596c1a2b6e6f0"
  },
  "dtype": "bfloat16"
}
'''

QWEN4_PIN = json.loads(QWEN4_PIN_JSON)


def bf16(a):
    """float32 -> BF16 bytes by truncation (what torch's .to(bfloat16) does for these values up to rounding; the test only needs a valid BF16 file)."""
    return (np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def tensors():
    rng = np.random.default_rng(7)
    r = lambda *shape: rng.standard_normal(shape).astype(np.float32) * 0.1
    t = {"fc.weight": r(H, H * 3), "hidden_norm.weight": r(H), "norm.weight": r(H)}
    for l in range(L):
        p = "layers.%d." % l
        t[p + "self_attn.q_proj.weight"] = r(HEADS * HD, H)
        t[p + "self_attn.k_proj.weight"] = r(KV * HD, H)
        t[p + "self_attn.v_proj.weight"] = r(KV * HD, H)
        t[p + "self_attn.o_proj.weight"] = r(H, HEADS * HD)
        t[p + "mlp.gate_proj.weight"] = r(INTER, H)
        t[p + "mlp.up_proj.weight"] = r(INTER, H)
        t[p + "mlp.down_proj.weight"] = r(H, INTER)
        t[p + "attention_conv.kernel_projection.weight"] = r(4 * H // 16, H)   # dyn: two rows of hidden/16 per convolution
        t[p + "mlp_conv.kernel_projection.weight"] = r(4 * H // 16, H)
        for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            t[p + n + ".weight"] = r(HD if "_norm" in n else H)
        t[p + "attention_conv.base_kernel"] = r(2, 2, H)
        t[p + "mlp_conv.base_kernel"] = r(2, 2, H)
    t["candidate_selector.hidden_projection.weight"] = r(RANK, H)
    t["candidate_selector.predecessor_codebook"] = r(VOCAB, RANK)
    t["candidate_selector.successor_codebook"] = r(VOCAB, RANK)
    return t


def qwen4_tensors():
    """The Qwen4 fixture's tensors, written out rather than derived: one 2048-wide layer, 128-high single query and KV head, 32-wide MLP, the
    512 dynamic rows of 4*hidden/16, two 2x2x2048 convolution kernels, a 45-tap fc and a 64-token 8-high selector."""
    rng = np.random.default_rng(11)
    r = lambda *shape: rng.standard_normal(shape).astype(np.float32) * 0.1
    t = {"fc.weight": r(2048, 5 * 2048), "hidden_norm.weight": r(2048), "norm.weight": r(2048)}
    p = "layers.0."
    for name, shape in (("self_attn.q_proj.weight", (128, 2048)), ("self_attn.k_proj.weight", (128, 2048)),
                        ("self_attn.v_proj.weight", (128, 2048)), ("self_attn.o_proj.weight", (2048, 128)),
                        ("mlp.gate_proj.weight", (32, 2048)), ("mlp.up_proj.weight", (32, 2048)), ("mlp.down_proj.weight", (2048, 32)),
                        ("attention_conv.kernel_projection.weight", (512, 2048)), ("mlp_conv.kernel_projection.weight", (512, 2048)),
                        ("attention_conv.base_kernel", (2, 2, 2048)), ("mlp_conv.base_kernel", (2, 2, 2048)),
                        ("input_layernorm.weight", (2048,)), ("post_attention_layernorm.weight", (2048,)),
                        ("self_attn.q_norm.weight", (128,)), ("self_attn.k_norm.weight", (128,))):
        t[p + name] = r(*shape)
    t["candidate_selector.hidden_projection.weight"] = r(8, 2048)
    t["candidate_selector.predecessor_codebook"] = r(64, 8)
    t["candidate_selector.successor_codebook"] = r(64, 8)
    return t


def write_safetensors(path, arrays):
    """A BF16 safetensors file written by hand (the format is documented: u64 header length, JSON header, raw data)."""
    header, blobs, at = {}, [], 0
    for name, a in arrays.items():
        data = bf16(a).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [at, at + len(data)]}
        blobs.append(data)
        at += len(data)
    js = json.dumps(header).encode()
    js += b" " * ((8 - len(js) % 8) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(js)) + js + b"".join(blobs))


def index_of(path):
    """The index lines of a pack (u32 version, u32 index_len after the magic)."""
    data = Path(path).read_bytes()
    n = struct.unpack("<I", data[8:12])[0]
    return data[12:12 + n].decode().splitlines()


class PackWithoutTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.arrays = tensors()
        write_safetensors(cls.dir / "model.safetensors", cls.arrays)
        (cls.dir / "config.json").write_text(json.dumps(CFG))
        write_safetensors(cls.dir / "qwen4.safetensors", qwen4_tensors())
        (cls.dir / "qwen4.json").write_text(json.dumps(QWEN4))
        (cls.dir / "qwen4-noncausal.json").write_text(json.dumps(dict(QWEN4, is_causal=False)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def pack(self, out, **kw):
        return new.pack(str(self.dir / "model.safetensors"), str(self.dir / "config.json"), str(out), say=lambda *_: None, **kw)

    def pack_config(self, cfg, name, out):
        (self.dir / name).write_text(json.dumps(cfg))
        return new.pack(str(self.dir / "model.safetensors"), str(self.dir / name), str(out), say=lambda *_: None)

    def pack_arrays(self, arrays, cfg, out, name):
        model = self.dir / (name + ".safetensors")
        write_safetensors(model, arrays)
        cfgp = self.dir / (name + ".json")
        cfgp.write_text(json.dumps(cfg))
        return new.pack(str(model), str(cfgp), str(out), say=lambda *_: None)

    def clean(self, **kw):
        cfg = copy.deepcopy(CFG)
        cfg.update(kw)
        return cfg

    def pack_qwen4(self, cfg_name, out):
        return new.pack(str(self.dir / "qwen4.safetensors"), str(self.dir / cfg_name), str(out), say=lambda *_: None)

    def staged(self):
        """The imported writer's own module, so a supported pack can be compared byte for byte with what the pins were measured on. Skips when
        the import commit is not in this clone."""
        src = subprocess.run(["git", "show", STAGED + ":terminal/tools/dflash2_pack.py"], cwd=HERE, capture_output=True, text=True)
        if src.returncode != 0:
            self.skipTest("the imported writer (%s) is not in this clone" % STAGED)
        path = self.dir / "staged_pack.py"
        path.write_text(src.stdout)
        spec = importlib.util.spec_from_file_location("staged_pack", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def staged_pack(self, module, model, cfg, out):
        return module.pack(str(model), str(cfg), str(out), say=lambda *_: None)

    def test_the_published_flash_next_config_passes_the_gate(self):
        self.assertEqual(new.unsupported(OFFICIAL), [])
        self.assertEqual(new.metadata_lines(OFFICIAL), [
            "cfg hidden 2560", "cfg layers 5", "cfg heads 32", "cfg kv_heads 8", "cfg head_dim 128", "cfg inter 7680",
            "cfg window 2048", "cfg rope_theta 10000", "cfg eps 1e-06", "cfg block 8", "cfg conv_group 16", "cfg conv_kernel 2",
            "cfg mask_token 248077", "cfg rank 256", "cfg top_k 16", "cfg taps 5,15,25,35,45", "cfg vocab 248320",
            "cfg source incoai/Qwen3.8-Flash-Next-DFlash2_a22a1744"])

    def test_the_published_flash_next_shapes_are_the_engine_layout(self):
        """expected_shapes() is the layout engine/src/core/dflash2.cpp reads: five 2560-wide layers, 32 query heads of 128, 8 KV heads of 128,
        7680-wide MLP, two 2x2x2560 convolution kernels, 4*hidden/16 dynamic rows, 45-tap fc, 256-high selector over 248320 tokens."""
        shapes = dict(new.expected_shapes(new.merged_config(OFFICIAL)))
        self.assertEqual(len(shapes), 3 + 5 * 15 + 3)
        for name, want in (("fc.weight", (2560, 5 * 2560)), ("hidden_norm.weight", (2560,)), ("norm.weight", (2560,)),
                           ("layers.4.self_attn.q_proj.weight", (32 * 128, 2560)), ("layers.4.self_attn.k_proj.weight", (8 * 128, 2560)),
                           ("layers.4.self_attn.v_proj.weight", (8 * 128, 2560)), ("layers.4.self_attn.o_proj.weight", (2560, 32 * 128)),
                           ("layers.4.mlp.gate_proj.weight", (7680, 2560)), ("layers.0.mlp.down_proj.weight", (2560, 7680)),
                           ("layers.2.attention_conv.kernel_projection.weight", (4 * 2560 // 16, 2560)),
                           ("layers.2.mlp_conv.base_kernel", (2, 2, 2560)), ("layers.2.self_attn.k_norm.weight", (128,)),
                           ("candidate_selector.hidden_projection.weight", (256, 2560)),
                           ("candidate_selector.predecessor_codebook", (248320, 256)),
                           ("candidate_selector.successor_codebook", (248320, 256))):
            self.assertEqual(shapes[name], want, name)

    def test_the_published_tensorfold_config_is_refused_not_packed(self):
        out = self.dir / "published.pack"
        with self.assertRaises(ValueError) as caught:
            self.pack_config(PUBLISHED, "published.json", out)
        message = str(caught.exception)
        for want in ("tap_mode block_readout", "layer_types", "full_attention", "no_rope_layers 4", "block_size 16",
                     "conv_kernel_size 4", "selector_top_k 32"):
            self.assertIn(want, message)
        self.assertFalse(out.exists(), "no pack is written for a config the engine cannot honour")

    def test_the_geometry_the_kernels_fix_is_refused(self):
        for key, value in (("block_size", 16), ("conv_kernel_size", 4), ("selector_top_k", 32), ("conv_group_size", 8)):
            cfg = self.clean()
            cfg["dflash_config"][key] = value
            gaps = new.unsupported(cfg)
            self.assertTrue(any(g.startswith("%s %s," % (key, value)) for g in gaps), (key, value, gaps))
            out = self.dir / ("fixed-%s.pack" % key)
            with self.assertRaises(ValueError):
                self.pack_config(cfg, "fixed-%s.json" % key, out)
            self.assertFalse(out.exists(), key)
        cfg = self.clean(hidden_size=H + 8)   # 72 is not a multiple of the 16-value convolution group
        self.assertTrue(any("does not divide hidden_size" in g for g in new.unsupported(cfg)))

    def test_config_facts_the_pack_would_drop_are_refused(self):
        cases = (("hidden_act", "gelu"), ("attention_bias", True), ("is_causal", True), ("attention_dropout", 0.1),
                 ("output_multiplier", 2.0), ("input_embedding_scale", 0.5), ("final_logit_softcapping", 30.0),
                 ("markov_rank", 8), ("enable_confidence_head", True), ("sample_from_anchor", True),
                 ("use_sliding_window", False), ("full_attention_interval", 4),
                 ("architectures", ["DFlash2DraftModel", "OtherDraft"]), ("use_gemma_norm", True), ("attention_sink_bias", True),
                 ("attention_value_scale", 0.5), ("projector_type", "mlp"))
        for key, value in cases:
            cfg = self.clean(**{key: value})
            gaps = new.unsupported(cfg)
            self.assertTrue(gaps, key)
            out = self.dir / ("sem-%s.pack" % key)
            with self.assertRaises(ValueError):
                self.pack_config(cfg, "sem-%s.json" % key, out)
            self.assertFalse(out.exists(), key)
        self.assertTrue(any("is_causal true" in g for g in new.unsupported(self.clean(is_causal=True))),
                        "the flash_next block attention is non-causal, so a causal config on that geometry is refused instead of written")

    def test_scaled_rope_and_partial_rotary_are_refused(self):
        cfg = self.clean(rope_parameters={"rope_theta": 1000000.0, "rope_type": "yarn"})
        self.assertTrue(any("scaled rope yarn" in g for g in new.unsupported(cfg)))
        cfg = self.clean(rope_scaling={"rope_type": "linear", "factor": 2.0})
        self.assertTrue(any("scaled rope linear" in g for g in new.unsupported(cfg)))
        cfg = self.clean(rope_scaling={"type": "dynamic", "factor": 4.0})
        self.assertTrue(any("scaled rope dynamic" in g for g in new.unsupported(cfg)))
        cfg = self.clean(rope_scaling={"rope_type": "default", "partial_rotary_factor": 1.0})   # the pinned Qwen4 mirror
        self.assertEqual(new.unsupported(cfg), [])
        cfg = self.clean(rope_parameters={"rope_theta": 1000000.0, "use_fope": True})
        self.assertTrue(any("use_fope true" in g for g in new.unsupported(cfg)))
        cfg = self.clean(rope_parameters={"rope_theta": 1000000.0, "partial_rotary_factor": 0.5})
        self.assertTrue(any("partial_rotary_factor 0.5" in g for g in new.unsupported(cfg)))
        for scaling in ({"factor": 2.0}, {"alpha": 1.5}, {"low_freq_factor": 2.0}, {"original_max_position_embeddings": 4096}):
            cfg = self.clean(rope_scaling=scaling)
            gaps = new.unsupported(cfg)
            self.assertTrue(any(g.startswith("scaled rope ") for g in gaps), (scaling, gaps))

    def test_a_scaling_fact_is_refused_in_either_rope_mapping(self):
        """rope_parameters is where HF nests the rope and rope_scaling is the mirror the pinned Qwen4 config repeats it in, so a check that read
        scaling only from the mirror would pack a yarn or linear config as plain rope. Both mappings are read the same way, and a key the pack has
        no field for is refused instead of dropped."""
        for field in ("rope_parameters", "rope_scaling"):
            for rope, want in (({"rope_theta": 1000000.0, "factor": 2.0}, "scaled rope factor 2.0"),
                               ({"rope_theta": 1000000.0, "type": "linear"}, "scaled rope linear"),
                               ({"rope_theta": 1000000.0, "low_freq_factor": 2.0}, "scaled rope low_freq_factor 2.0"),
                               ({"rope_theta": 1000000.0, "original_max_position_embeddings": 4096},
                                "scaled rope original_max_position_embeddings 4096"),
                               ({"rope_theta": 1000000.0, "mscale": 2.0}, "rope key mscale 2.0 in " + field),
                               ({"rope_theta": 1000000.0, "attention_factor": 1.5}, "rope key attention_factor 1.5 in " + field)):
                cfg = self.clean(**{field: rope})
                gaps = new.unsupported(cfg)
                self.assertTrue(any(g.startswith(want) for g in gaps), (field, rope, gaps))
                out = self.dir / ("rope-fact-%s.pack" % field)
                with self.assertRaises(ValueError):
                    self.pack_config(cfg, "rope-fact-%s.json" % field, out)
                self.assertFalse(out.exists(), (field, rope))
            cfg = self.clean(**{field: {"rope_theta": 1000000.0, "factor": 1.0, "rope_type": "default"}})
            self.assertEqual(new.unsupported(cfg), [], "the identity states no scaling in %s" % field)
        cfg = self.clean(rope_scaling={"rope_type": "default", "factor": 1.0})   # the identity states no scaling
        self.assertEqual(new.unsupported(cfg), [])

    def test_rope_stated_in_two_places_must_not_disagree(self):
        """A pack stores one base and one rotation width, so the top level, rope_parameters and the rope_scaling mirror must say the same thing:
        a mirror is a repeat, never an override."""
        cfg = self.clean(rope_theta=10000.0)   # against rope_parameters' 1000000.0
        gaps = new.unsupported(cfg)
        self.assertTrue(any(g.startswith("rope_theta 10000.0/1000000.0 ") for g in gaps), gaps)
        with self.assertRaises(ValueError) as caught:
            new.metadata_lines(cfg)   # there is no one base to write
        self.assertIn("more than one place", str(caught.exception))
        cfg = self.clean(rope_scaling={"rope_theta": 5000.0})
        gaps = new.unsupported(cfg)
        self.assertTrue(any(g.startswith("rope_theta 1000000.0/5000.0 ") for g in gaps), gaps)
        cfg = self.clean(partial_rotary_factor=0.5, rope_parameters={"rope_theta": 1000000.0, "partial_rotary_factor": 0.25})
        self.assertTrue(any(g.startswith("partial_rotary_factor 0.5/0.25 ") for g in new.unsupported(cfg)), new.unsupported(cfg))
        cfg = self.clean(rope_parameters={"rope_theta": 1000000.0, "rope_type": "default"}, rope_scaling={"rope_type": "yarn"})
        self.assertTrue(any("scaled rope yarn" in g for g in new.unsupported(cfg)), new.unsupported(cfg))
        cfg = self.clean(rope_theta=None)   # an explicit null at the top level states nothing, so the nested base stands
        self.assertEqual(new.unsupported(cfg), [])

    def test_a_rope_field_that_is_not_a_mapping_is_refused(self):
        for key in ("rope_parameters", "rope_scaling"):
            cfg = self.clean(**{key: [1000000.0]})
            gaps = new.unsupported(cfg)
            self.assertTrue(any(g.startswith(key + " [1000000.0] (a mapping") for g in gaps), (key, gaps))
            out = self.dir / ("rope-%s.pack" % key)
            with self.assertRaises(ValueError):
                self.pack_config(cfg, "rope-%s.json" % key, out)
            self.assertFalse(out.exists(), key)
        cfg = self.clean(rope_parameters=[1000000.0])   # nothing states a base any more
        with self.assertRaises(ValueError) as caught:
            new.metadata_lines(cfg)
        self.assertIn("names no rope_theta", str(caught.exception))

    def test_an_interleaved_rope_is_refused(self):
        for key in ("rope_is_neox_style", "is_neox_style"):
            cfg = self.clean(**{key: False})
            self.assertTrue(any(g.startswith(key + " False ") for g in new.unsupported(cfg)), new.unsupported(cfg))
            cfg = self.clean(**{key: True})   # what the pinned Qwen4 config says, and what the engine does
            self.assertEqual(new.unsupported(cfg), [])

    def test_the_merged_layer_count_is_what_the_writer_writes(self):
        """merged_config lets a nested key win, so the index's `cfg layers` and the tensors the writer copies must both come from it: a model with
        two layers can never be packed under a config that says one."""
        cfg = self.clean()
        cfg["dflash_config"]["num_hidden_layers"] = 1
        self.assertEqual(new.metadata_lines(cfg)[1], "cfg layers 1")
        self.assertEqual(len(new.expected_shapes(new.merged_config(cfg))), 3 + 1 * 15 + 3)
        out = self.dir / "one-layer.pack"
        self.pack_config(cfg, "one-layer.json", out)
        index = index_of(out)
        self.assertIn("cfg layers 1", index)
        self.assertFalse([l for l in index if l.startswith("t layers.1.")], "no tensor of the layer the config does not have")
        self.assertEqual(len([l for l in index if l.startswith("t ")]), 3 + 1 * 15 + 3)

    def test_rope_theta_falls_back_or_fails_clearly(self):
        cfg = self.clean()
        cfg["rope_parameters"] = {}
        cfg["rope_theta"] = 10000
        self.assertIn("cfg rope_theta 10000", new.metadata_lines(cfg))
        cfg.pop("rope_theta")
        with self.assertRaises(ValueError) as caught:
            new.metadata_lines(cfg)
        self.assertIn("names no rope_theta", str(caught.exception))
        out = self.dir / "no-theta.pack"
        with self.assertRaises(ValueError):
            self.pack_config(self.clean(rope_parameters={}), "no-theta.json", out)
        self.assertFalse(out.exists())
        for value in (0, -1.0, float("inf"), float("nan"), "10000", True):
            cfg = self.clean(rope_parameters={"rope_theta": value})
            self.assertTrue(any(g.startswith("rope_theta ") for g in new.unsupported(cfg)), value)
            with self.assertRaises(ValueError):
                self.pack_config(cfg, "theta.json", out)
            self.assertFalse(out.exists(), value)

    def test_no_rope_masks_are_read_not_guessed(self):
        for value, layers in (([0, 1], "1"), ([False, True], "1"), ([1, 0], "0"), ([0], "0"), ([4, 9], "4,9")):
            cfg = self.clean()
            cfg["dflash_config"]["no_rope_layers"] = value
            gaps = [g for g in new.unsupported(cfg) if g.startswith("no_rope_layers ")]
            self.assertIn("no_rope_layers %s (the engine has no unrotated layer)" % layers, gaps, value)
        for value in ([0, 0], [False, False]):
            cfg = self.clean()
            cfg["dflash_config"]["no_rope_layers"] = value
            self.assertEqual(new.unsupported(cfg), [], value)

    def test_the_qwen4_geometry_keeps_its_causal_line(self):
        self.assertEqual(new.unsupported(QWEN4), [])
        self.assertEqual(new.metadata_lines(QWEN4)[-2:], ["cfg source RadixArk/Qwen4-35B-A3B-Dflash2", "cfg causal 1"])

    def test_a_noncausal_qwen4_config_is_refused(self):
        """The pack states `causal 1` at this geometry and the q4_lite service runs causal block attention there, so a non-causal config would be
        packed as a different model than the config describes. Refused rather than guessed, and nothing is written."""
        noncausal = dict(QWEN4, is_causal=False)
        absent = copy.deepcopy(QWEN4)
        absent.pop("is_causal")
        for cfg, want in ((noncausal, "is_causal False"), (absent, "is_causal not set")):
            gaps = new.unsupported(cfg)
            self.assertTrue(any(g.startswith(want) for g in gaps), (want, gaps))
            self.assertNotIn("cfg causal 1", new.metadata_lines(cfg), "the record keeps the config's own fact")
        out = self.dir / "qwen4-noncausal.pack"
        with self.assertRaises(ValueError):
            self.pack_qwen4("qwen4-noncausal.json", out)
        self.assertFalse(out.exists())

    def test_the_pinned_qwen4_config_passes_the_gate_and_keeps_its_causal_line(self):
        self.assertEqual(hashlib.sha256(QWEN4_PIN_JSON.encode()).hexdigest(),
                         "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f")
        self.assertTrue(new.qwen4_geometry(new.merged_config(QWEN4_PIN)))
        self.assertEqual(new.unsupported(QWEN4_PIN), [])
        self.assertEqual(new.metadata_lines(QWEN4_PIN), [
            "cfg hidden 2048", "cfg layers 5", "cfg heads 16", "cfg kv_heads 2", "cfg head_dim 128", "cfg inter 6144",
            "cfg window 2048", "cfg rope_theta 10000000", "cfg eps 1e-06", "cfg block 8", "cfg conv_group 16",
            "cfg conv_kernel 2", "cfg mask_token 248077", "cfg rank 256", "cfg top_k 16", "cfg taps 19,23,27,31,35",
            "cfg vocab 248320", "cfg source RadixArk/Qwen4-35B-A3B-Dflash2", "cfg causal 1"])

    def test_the_pinned_qwen4_null_fields_are_not_gaps(self):
        """softcapping, the unused heads, the value scale and the projector are stated as null, and rope_scaling mirrors rope_parameters with
        rope_type default: every one of them means "not set", so none of them is a refusal."""
        nested = QWEN4_PIN["dflash_config"]
        for key in ("final_logit_softcapping", "projector_type", "attention_value_scale"):
            self.assertIsNone(nested[key], key)
        self.assertEqual(QWEN4_PIN["rope_scaling"]["rope_type"], "default")
        self.assertEqual(new.unsupported(QWEN4_PIN), [])

    def test_the_pinned_qwen4_shapes_are_the_engine_layout(self):
        shapes = dict(new.expected_shapes(new.merged_config(QWEN4_PIN)))
        self.assertEqual(len(shapes), 3 + 5 * 15 + 3)
        for name, want in (("fc.weight", (2048, 5 * 2048)), ("hidden_norm.weight", (2048,)), ("norm.weight", (2048,)),
                           ("layers.4.self_attn.q_proj.weight", (16 * 128, 2048)), ("layers.4.self_attn.k_proj.weight", (2 * 128, 2048)),
                           ("layers.4.self_attn.v_proj.weight", (2 * 128, 2048)), ("layers.4.self_attn.o_proj.weight", (2048, 16 * 128)),
                           ("layers.4.mlp.gate_proj.weight", (6144, 2048)), ("layers.0.mlp.down_proj.weight", (2048, 6144)),
                           ("layers.2.attention_conv.kernel_projection.weight", (512, 2048)),
                           ("layers.2.mlp_conv.kernel_projection.weight", (512, 2048)), ("layers.2.attention_conv.base_kernel", (2, 2, 2048)),
                           ("layers.2.self_attn.k_norm.weight", (128,)), ("candidate_selector.hidden_projection.weight", (256, 2048)),
                           ("candidate_selector.predecessor_codebook", (248320, 256)),
                           ("candidate_selector.successor_codebook", (248320, 256))):
            self.assertEqual(shapes[name], want, name)

    def test_a_causal_config_outside_the_qwen4_geometry_is_refused(self):
        cfg = copy.deepcopy(QWEN4)   # 2048 wide but the flash_next taps: not a shape any service runs causally
        cfg["dflash_config"]["target_layer_ids"] = [5, 15, 25, 35, 45]
        gaps = new.unsupported(cfg)
        self.assertTrue(any(g.startswith("is_causal true") for g in gaps), gaps)
        out = self.dir / "causal-other.pack"
        with self.assertRaises(ValueError):
            self.pack_arrays(qwen4_tensors(), cfg, out, "causal-other")
        self.assertFalse(out.exists())

    def test_a_block_readout_mode_alone_is_refused_before_writing(self):
        cfg = self.clean(tap_mode="block_readout")
        out = self.dir / "block-readout.pack"
        self.assertTrue(any(g.startswith("tap_mode block_readout") for g in new.unsupported(cfg)))
        with self.assertRaises(ValueError):
            self.pack_config(cfg, "block-readout.json", out)
        self.assertFalse(out.exists())

    def test_the_gate_runs_before_the_weights_are_read(self):
        (self.dir / "published.json").write_text(json.dumps(PUBLISHED))
        out = self.dir / "missing.pack"
        with self.assertRaises(ValueError):
            new.pack(str(self.dir / "missing.safetensors"), str(self.dir / "published.json"), str(out), say=lambda *_: None)
        self.assertFalse(out.exists())

    def test_the_taps_must_be_a_strictly_increasing_target_list(self):
        for value in ([5, 5, 9], [9, 5], [-1, 5], []):
            cfg = self.clean()
            cfg["dflash_config"]["target_layer_ids"] = value
            self.assertTrue(any("target_layer_ids" in g for g in new.unsupported(cfg)), value)
        cfg = self.clean(num_target_layers=2)
        self.assertTrue(any("outside num_target_layers 2" in g for g in new.unsupported(cfg)))

    def test_the_mask_token_must_be_inside_the_vocabulary(self):
        for value in (-1, VOCAB, VOCAB + 1, "7", None, True):
            cfg = self.clean()
            cfg["dflash_config"]["mask_token_id"] = value
            self.assertTrue(any(g.startswith("mask_token_id ") for g in new.unsupported(cfg)), value)
            out = self.dir / "mask.pack"
            with self.assertRaises(ValueError):
                self.pack_config(cfg, "mask.json", out)
            self.assertFalse(out.exists(), value)
        self.assertTrue(any("vocab_size 0" in g for g in new.unsupported(self.clean(vocab_size=0))))

    def test_the_nested_config_wins_over_a_top_level_copy(self):
        cfg = self.clean(block_size=16, selector_top_k=4)   # a flat copy that disagrees with dflash_config
        out = self.dir / "precedence.pack"
        self.pack_arrays(self.arrays, cfg, out, "precedence")
        index = index_of(out)
        self.assertIn("cfg block 8", index)
        self.assertIn("cfg top_k 16", index)

    def test_a_flat_config_packs_like_the_nested_one(self):
        nested = self.dir / "nested.pack"
        self.pack(nested)
        flat_cfg = dict(CFG)
        flat_cfg.pop("dflash_config")
        flat_cfg.update(CFG["dflash_config"])
        flat = self.dir / "flat.pack"
        self.pack_arrays(self.arrays, flat_cfg, flat, "flat")
        self.assertEqual(flat.read_bytes(), nested.read_bytes())

    def test_tensors_that_do_not_fit_the_config_are_refused(self):
        arrays = tensors()
        arrays["fc.weight"] = arrays["fc.weight"][:, :2 * H]   # two taps of columns for a three-tap config
        out = self.dir / "taps.pack"
        with self.assertRaises(ValueError) as caught:
            self.pack_arrays(arrays, self.clean(), out, "taps")
        self.assertIn("fc.weight is", str(caught.exception))
        self.assertFalse(out.exists(), "no pack is written for a file that does not fit its config")

    def test_conv_tensors_must_match_the_engine_layout(self):
        for name, value, want in (("layers.0.attention_conv.base_kernel", np.zeros((2, H), np.float32), "base_kernel is"),
                                  ("layers.1.mlp_conv.kernel_projection.weight", np.zeros((H, H), np.float32), "kernel_projection.weight is"),
                                  ("candidate_selector.predecessor_codebook", np.zeros((VOCAB, RANK + 1), np.float32), "predecessor_codebook is")):
            arrays = tensors()
            arrays[name] = value
            with self.assertRaises(ValueError) as caught:
                self.pack_arrays(arrays, self.clean(), self.dir / "conv.pack", "conv")
            self.assertIn(want, str(caught.exception), name)
        arrays = tensors()
        del arrays["layers.1.mlp_conv.base_kernel"]
        with self.assertRaises(ValueError) as caught:
            self.pack_arrays(arrays, self.clean(), self.dir / "missing-tensor.pack", "missing-tensor")
        self.assertIn("layers.1.mlp_conv.base_kernel is missing", str(caught.exception))

    def test_reader_widens_bf16_exactly(self):
        f = new.SafeTensors(str(self.dir / "model.safetensors"))
        got = f.get_float32("fc.weight")
        want = (bf16(self.arrays["fc.weight"]).astype(np.uint32) << 16).view(np.float32)
        self.assertTrue(np.array_equal(got, want))
        self.assertEqual(f.get_bf16_bits("candidate_selector.predecessor_codebook").dtype, np.uint16)
        self.assertEqual(f.raw("norm.weight")[0], "BF16")

    def test_the_file_has_the_header_the_engine_reads(self):
        out = self.dir / "out.pack"
        size = self.pack(out)
        data = out.read_bytes()
        self.assertEqual(data[:4], b"DF2P")
        version, index_len = struct.unpack("<II", data[4:12])
        self.assertEqual(version, 1)
        self.assertEqual((12 + index_len) % 4096, 0, "the data starts on a 4096 multiple")
        index = index_of(out)
        self.assertEqual(index[:18], new.metadata_lines(CFG), "the cfg lines are the writer's, in a fixed order")
        self.assertNotIn("cfg causal 1", index, "a supported config is non-causal; a causal one is refused")
        self.assertIn("end", [l.strip() for l in index])
        names = [l.split()[1] for l in index if l.startswith("t ")]
        self.assertIn("fc.weight", names)
        self.assertIn("candidate_selector.successor_codebook", names)
        self.assertEqual(len(data), size)

    def test_a_matrix_is_ggml_q8_0_of_the_widened_values(self):
        out = self.dir / "q8.pack"
        self.pack(out)
        data = out.read_bytes()
        index_len = struct.unpack("<I", data[8:12])[0]
        base = 12 + index_len
        row = next(l.split() for l in data[12:base].decode().splitlines() if l.startswith("t fc.weight "))
        _t, _name, dtype, rows, cols, off, nbytes = row
        self.assertEqual(dtype, "q8_0")
        got = data[base + int(off): base + int(off) + int(nbytes)]
        widened = (bf16(self.arrays["fc.weight"]).astype(np.uint32) << 16).view(np.float32)
        self.assertEqual(got, new.quant_q8_0(widened))

    def test_q4_0_blocks_are_ggml_q4_0_and_only_the_matrices_change(self):
        q8, q4 = self.dir / "q8b.pack", self.dir / "q4.pack"
        self.pack(q8)
        self.pack(q4, q4=True)
        rows = {}
        for path in (q8, q4):
            data = path.read_bytes()
            index_len = struct.unpack("<I", data[8:12])[0]
            rows[path] = (data, 12 + index_len, {l.split()[1]: l.split() for l in data[12:12 + index_len].decode().splitlines() if l.startswith("t ")})
        d8, b8, t8 = rows[q8]
        d4, b4, t4 = rows[q4]
        self.assertEqual(set(t8), set(t4))
        for name, r in t4.items():
            dtype4, nbytes4 = r[2], int(r[6])
            if t8[name][2] == "q8_0":
                self.assertEqual(dtype4, "q4_0", name)
                self.assertEqual(nbytes4, int(r[3]) * int(r[4]) // 32 * 18, name)
            else:   # norms, conv kernels and the codebooks are byte for byte the same
                self.assertEqual(d4[b4 + int(r[5]): b4 + int(r[5]) + nbytes4], d8[b8 + int(t8[name][5]): b8 + int(t8[name][5]) + int(t8[name][6])], name)
        # one matrix: dequantize the blocks and check the error is within one step of each block scale (the +8 end is clamped to 7)
        w = (bf16(self.arrays["fc.weight"]).astype(np.uint32) << 16).view(np.float32)
        r = t4["fc.weight"]
        blocks = np.frombuffer(d4[b4 + int(r[5]): b4 + int(r[5]) + int(r[6])], np.uint8).reshape(w.shape[0], w.shape[1] // 32, 18)
        d = blocks[..., :2].copy().view(np.float16)[..., 0].astype(np.float32)
        q = np.concatenate([blocks[..., 2:] & 15, blocks[..., 2:] >> 4], axis=-1).astype(np.float32) - 8
        deq = (q * d[..., None]).reshape(w.shape)
        step = np.abs(d)[..., None].repeat(32, -1).reshape(w.shape)
        self.assertTrue(np.all(np.abs(deq - w) <= 1.01 * step + 1e-6))

    def test_the_qwen4_geometry_is_named(self):
        cfg = self.clean(hidden_size=2048, is_causal=True)
        cfg["dflash_config"]["target_layer_ids"] = [19, 23, 27, 31, 35]
        self.assertIn("cfg source RadixArk/Qwen4-35B-A3B-Dflash2", new.metadata_lines(cfg))
        self.assertEqual(new.metadata_lines(cfg)[-1], "cfg causal 1")
        self.assertIn("cfg source incoai/Qwen3.8-Flash-Next-DFlash2_a22a1744", new.metadata_lines(self.clean()))

    def test_the_imported_writer_still_produces_the_same_flash_pack(self):
        staged = self.staged()
        a, b = self.dir / "staged-flash.pack", self.dir / "gated-flash.pack"
        self.staged_pack(staged, self.dir / "model.safetensors", self.dir / "config.json", a)
        self.pack(b)
        self.assertEqual(a.read_bytes(), b.read_bytes(), "the non-causal pinned path must not move a byte")

    def test_the_imported_writer_still_produces_the_same_qwen4_causal_pack(self):
        staged = self.staged()
        a, b = self.dir / "staged-qwen4.pack", self.dir / "gated-qwen4.pack"
        self.staged_pack(staged, self.dir / "qwen4.safetensors", self.dir / "qwen4.json", a)
        self.pack_qwen4("qwen4.json", b)
        self.assertEqual(a.read_bytes(), b.read_bytes(), "the Qwen4 causal pack keeps the imported bytes and the causal line order")
        self.assertEqual([l for l in index_of(b) if l.startswith("cfg ")], new.metadata_lines(QWEN4))
        self.assertEqual([l for l in index_of(b) if l.startswith("cfg ")][-1], "cfg causal 1")

    def test_a_noncausal_qwen4_config_is_refused_where_the_imported_writer_packed_it(self):
        staged = self.staged()
        a = self.dir / "staged-qwen4n.pack"
        self.staged_pack(staged, self.dir / "qwen4.safetensors", self.dir / "qwen4-noncausal.json", a)
        self.assertTrue(a.exists())
        self.assertNotIn("cfg causal 1", index_of(a), "the imported writer wrote no line, so the q4_lite program ran causal from the geometry")
        b = self.dir / "gated-qwen4n.pack"
        with self.assertRaises(ValueError) as caught:
            self.pack_qwen4("qwen4-noncausal.json", b)
        self.assertIn("is_causal False", str(caught.exception))
        self.assertFalse(b.exists())

    def test_a_causal_flash_config_is_refused_where_the_imported_writer_wrote_it(self):
        staged = self.staged()
        (self.dir / "flash-causal.json").write_text(json.dumps(self.clean(is_causal=True)))
        a = self.dir / "staged-flash-causal.pack"
        self.staged_pack(staged, self.dir / "model.safetensors", self.dir / "flash-causal.json", a)
        self.assertIn("cfg causal 1", index_of(a), "the imported writer wrote the line the non-causal kernels ignored")
        b = self.dir / "gated-flash-causal.pack"
        with self.assertRaises(ValueError) as caught:
            new.pack(str(self.dir / "model.safetensors"), str(self.dir / "flash-causal.json"), str(b), say=lambda *_: None)
        self.assertIn("is_causal true", str(caught.exception))
        self.assertFalse(b.exists())

    def test_it_matches_the_torch_version_when_torch_is_here(self):
        try:
            import torch  # noqa: F401
            import safetensors  # noqa: F401
        except ImportError:
            self.skipTest("torch or safetensors is not installed here (the point of the change)")
        old_src = subprocess.run(["git", "show", "f1b6a2144:tools/dflash2_pack.py"], cwd=HERE, capture_output=True, text=True)
        if old_src.returncode != 0:
            self.skipTest("the earlier version is not in this clone")
        old_path = self.dir / "old_pack.py"
        old_path.write_text(old_src.stdout)
        spec = importlib.util.spec_from_file_location("old_pack", old_path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        a, b = self.dir / "a.pack", self.dir / "b.pack"
        sys.argv = ["x", str(self.dir / "model.safetensors"), str(self.dir / "config.json"), str(a)]
        old.main()
        self.pack(b)
        self.assertEqual(a.read_bytes(), b.read_bytes(), "byte for byte the same file")


if __name__ == "__main__":
    unittest.main()
