#!/usr/bin/env python3
"""tools/dflash2_pack.py reads a .safetensors file with numpy alone (the person's PC has neither torch nor the safetensors package) and writes
the same runtime file the torch-based version wrote.

    python tools/test_dflash2_pack.py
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

L, H, INTER, HEADS, KV, HD, RANK, VOCAB = 2, 64, 96, 2, 1, 32, 32, 128
# Unnamed, like the pinned config.json: a pack of it claims no checkpoint unless the caller states one.
CFG = {"num_hidden_layers": L, "hidden_size": H, "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HD,
       "intermediate_size": INTER, "sliding_window": 128, "rope_parameters": {"rope_theta": 1000000.0}, "rms_norm_eps": 1e-6, "vocab_size": VOCAB,
       "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 7, "selector_rank": RANK, "selector_top_k": 16,
                         "target_layer_ids": [1, 2, 3]}}

# the pinned checkpoint's own config.json (strata_control/drafting.py: REPO/REVISION; sha256 2409575986f9...4cc3b1b9 of the file)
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


# The pinned RadixArk/Qwen4-35B-A3B-Dflash2 config.json, verbatim (revision e2d573467f835d61d460885e34eb2b0fdd52f187, sha256
# 62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f): the checkpoint docs/QWEN4_35B.md packs with this tool, and the one whose
# service runs causal block attention. The test re-checks the hash, so this copy cannot drift from the pin.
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


def index_of(path):
    """The index lines of a pack (u32 version, u32 index_len after the magic)."""
    data = Path(path).read_bytes()
    n = struct.unpack("<I", data[8:12])[0]
    return data[12:12 + n].decode().splitlines()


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


class PackWithoutTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.arrays = tensors()
        write_safetensors(cls.dir / "model.safetensors", cls.arrays)
        (cls.dir / "config.json").write_text(json.dumps(CFG))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def pack(self, out, **kw):
        return new.pack(str(self.dir / "model.safetensors"), str(self.dir / "config.json"), str(out), say=lambda *_: None, **kw)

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
        index = data[12:12 + index_len].decode().splitlines()
        self.assertTrue(any(l.startswith("cfg hidden %d" % H) for l in index))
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
        new.pack(str(self.dir / "model.safetensors"), str(self.dir / "config.json"), str(q4), say=lambda *_: None, q4=True)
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
        self.pack(b, source="incoai/Qwen3.8-Flash-Next-DFlash2 a22a1744")   # the line the old tool always wrote, now stated by the caller
        self.assertEqual(a.read_bytes(), b.read_bytes(), "byte for byte the same file")


class TensorFoldConfig(unittest.TestCase):
    """The TensorFold drafter's config: blocks of 16, a 4-tap convolution over groups of 16, 24 query and 8 KV heads, top-k 32, a 4096 window,
    four sliding layers to one full/no-rope layer, a block readout tap mode, and taps 0/10/19/29/39. The recorder writes the geometry verbatim,
    but a pack must not be emitted for it: the attention schedule, the rotary placement and the tap mode have no index field at all, and the
    block, the convolution kernel, the convolution group and the top-k are fixed by the kernels while the loader does not check them."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=HERE)
        cls.dir = Path(cls.tmp.name)
        cls.model = cls.dir / "model.safetensors"
        write_safetensors(cls.model, tensors())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def config(self, **flat):
        cfg = copy.deepcopy(CFG)
        cfg["dflash_config"].update(block_size=16, conv_kernel_size=4, conv_group_size=16, selector_top_k=32,
                                    target_layer_ids=[0, 10, 19, 29, 39])
        cfg.update(flat)
        return cfg

    def clean(self, **flat):
        """A config with nothing to refuse, for a test that adds one unsupported fact at a time."""
        cfg = copy.deepcopy(CFG)
        cfg.update(flat)
        return cfg

    def pack(self, cfg, out, name="config.json", **kw):
        (self.dir / name).write_text(json.dumps(cfg))
        return new.pack(str(self.model), str(self.dir / name), str(out), say=lambda *_: None, **kw)

    def pack_arrays(self, arrays, cfg, out, name="bad"):
        """Pack a hand-written tensor set (for the shapes the good fixture does not have)."""
        model, cfgp = self.dir / (name + ".safetensors"), self.dir / (name + ".json")
        write_safetensors(model, arrays)
        cfgp.write_text(json.dumps(cfg))
        return new.pack(str(model), str(cfgp), str(out), say=lambda *_: None)

    def test_the_cfg_lines_of_the_old_config_are_unchanged(self):
        self.assertEqual(new.metadata_lines(CFG), [
            "cfg hidden %d" % H, "cfg layers %d" % L, "cfg heads %d" % HEADS, "cfg kv_heads %d" % KV, "cfg head_dim %d" % HD,
            "cfg inter %d" % INTER, "cfg window 128", "cfg rope_theta 1000000.0", "cfg eps 1e-06", "cfg block 8",
            "cfg conv_group 16", "cfg conv_kernel 2", "cfg mask_token 7", "cfg rank %d" % RANK, "cfg top_k 16",
            "cfg taps 1,2,3", "cfg vocab %d" % VOCAB, "cfg source unspecified"])

    def test_the_official_config_keeps_its_metadata_byte_for_byte(self):
        self.assertEqual(new.unsupported(OFFICIAL), [])
        self.assertEqual(new.metadata_lines(OFFICIAL), [
            "cfg hidden 2560", "cfg layers 5", "cfg heads 32", "cfg kv_heads 8", "cfg head_dim 128", "cfg inter 7680",
            "cfg window 2048", "cfg rope_theta 10000", "cfg eps 1e-06", "cfg block 8", "cfg conv_group 16", "cfg conv_kernel 2",
            "cfg mask_token 248077", "cfg rank 256", "cfg top_k 16", "cfg taps 5,15,25,35,45", "cfg vocab 248320",
            "cfg source unspecified"])
        # the official fetch path states the checkpoint itself (strata_control/drafting_fetch.py): that line is the one the pinned pack holds
        stated = new.metadata_lines(OFFICIAL, source="incoai/Qwen3.8-Flash-Next-DFlash2 a22a1744")
        self.assertEqual(stated[-1], "cfg source incoai/Qwen3.8-Flash-Next-DFlash2_a22a1744")
        self.assertEqual(stated[:-1], new.metadata_lines(OFFICIAL)[:-1])

    def test_the_pinned_qwen4_config_passes_the_gate_with_the_causal_line_last(self):
        """docs/QWEN4_35B.md packs this checkpoint with tools/dflash2_pack.py. Its config is causal, so the pack keeps the `causal 1` line the pinned
        Qwen4 pack holds: last, after the source line, exactly where the imported writer put it."""
        self.assertEqual(hashlib.sha256(QWEN4_PIN_JSON.encode()).hexdigest(),
                         "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f")
        self.assertTrue(new.qwen4_geometry(new.merged_config(QWEN4_PIN)))
        self.assertEqual(new.unsupported(QWEN4_PIN), [])
        lines = new.metadata_lines(QWEN4_PIN, source="RadixArk/Qwen4-35B-A3B-Dflash2")
        self.assertEqual(lines, [
            "cfg hidden 2048", "cfg layers 5", "cfg heads 16", "cfg kv_heads 2", "cfg head_dim 128", "cfg inter 6144",
            "cfg window 2048", "cfg rope_theta 10000000", "cfg eps 1e-06", "cfg block 8", "cfg conv_group 16",
            "cfg conv_kernel 2", "cfg mask_token 248077", "cfg rank 256", "cfg top_k 16", "cfg taps 19,23,27,31,35",
            "cfg vocab 248320", "cfg source RadixArk/Qwen4-35B-A3B-Dflash2", "cfg causal 1"])
        self.assertEqual(lines[-2:], ["cfg source RadixArk/Qwen4-35B-A3B-Dflash2", "cfg causal 1"])

    def test_the_pinned_qwen4_pack_claims_no_checkpoint_unless_one_is_stated(self):
        self.assertEqual(new.provenance(new.merged_config(QWEN4_PIN)), "unspecified")
        self.assertEqual(new.metadata_lines(QWEN4_PIN)[-2:], ["cfg source unspecified", "cfg causal 1"],
                         "the causal line follows the source line whatever the source says")

    def test_the_merged_layer_count_is_what_the_writer_writes(self):
        """merged_config lets a nested key win, so the index's `cfg layers` and the tensors the writer copies must both come from it: a model with
        two layers can never be packed under a config that says one."""
        cfg = self.clean()
        cfg["dflash_config"]["num_hidden_layers"] = 1
        self.assertEqual(new.metadata_lines(cfg)[1], "cfg layers 1")
        self.assertEqual(len(new.expected_shapes(new.merged_config(cfg))), 3 + 1 * 15 + 3)
        out = self.dir / "one-layer.pack"
        self.pack(cfg, out, "one-layer.json")
        index = index_of(out)
        self.assertIn("cfg layers 1", index)
        self.assertFalse([l for l in index if l.startswith("t layers.1.")], "no tensor of the layer the config does not have")
        self.assertEqual(len([l for l in index if l.startswith("t ")]), 3 + 1 * 15 + 3)

    def test_the_causal_line_is_the_last_cfg_line_and_only_for_the_qwen4_geometry(self):
        """At the Qwen4 geometry the line follows every other cfg line; a non-causal config at it records no line and is refused by the gate, so no
        pack can claim the opposite of what the service runs."""
        self.assertEqual(new.metadata_lines(QWEN4_PIN)[-2:], ["cfg source unspecified", "cfg causal 1"])
        noncausal = copy.deepcopy(QWEN4_PIN)
        noncausal["is_causal"] = False
        self.assertNotIn("cfg causal 1", new.metadata_lines(noncausal), "the record keeps the config's fact; the gate refuses it")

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

    def test_the_pinned_qwen4_tensor_bytes_are_the_documented_sizes(self):
        """docs/QWEN4_35B.md: "81 tensors, 405.4 MB (--q4_0) or 222.7 MB (--q4_0 --q4_0-selector)". Those are these tensor bytes plus the 12-byte
        header and the page-aligned index, so a single wrong shape would move them off the documented size."""
        shapes = list(new.expected_shapes(new.merged_config(QWEN4_PIN)))

        def total(q4, q4_selector):
            def size(name, shape):
                if name.startswith("candidate_selector.") and "codebook" in name:
                    return shape[0] * shape[1] * 2 if not q4_selector else shape[0] * (shape[1] // 32) * 18
                if len(shape) == 2:
                    return shape[0] * (shape[1] // 32) * (18 if q4 else 34)
                return int(np.prod(shape)) * 4   # the norms and the 2x2 convolution kernels stay f32
            return sum(size(name, shape) for name, shape in shapes)

        self.assertEqual(total(True, False), 405410816)
        self.assertEqual(total(True, True), 222647296)
        self.assertEqual(total(False, False), 539366400)

    def test_a_noncausal_config_at_the_qwen4_geometry_is_refused(self):
        """The pack states `causal 1` at this geometry and the service runs causal block attention there, so a non-causal config at this shape
        would be packed as a different model than the config describes. Refused rather than guessed."""
        for stated in (False, None):
            cfg = copy.deepcopy(QWEN4_PIN)
            cfg["is_causal"] = stated
            gaps = new.unsupported(cfg)
            self.assertTrue(any(g.startswith("is_causal") for g in gaps), (stated, gaps))
        absent = copy.deepcopy(QWEN4_PIN)
        absent.pop("is_causal")
        self.assertTrue(any(g.startswith("is_causal not set") for g in new.unsupported(absent)), new.unsupported(absent))
        out = self.dir / "qwen4-noncausal.pack"
        with self.assertRaises(ValueError):
            self.pack(dict(QWEN4_PIN, is_causal=False), out, "qwen4-noncausal.json")
        self.assertFalse(out.exists())

    def test_a_causal_config_outside_the_qwen4_geometry_is_refused(self):
        cfg = copy.deepcopy(QWEN4_PIN)   # 2048 wide but the flash_next taps: not a shape any service runs causally
        cfg["dflash_config"]["target_layer_ids"] = [5, 15, 25, 35, 45]
        gaps = new.unsupported(cfg)
        self.assertTrue(any(g.startswith("is_causal true") for g in gaps), gaps)
        out = self.dir / "causal-other.pack"
        with self.assertRaises(ValueError):
            self.pack(cfg, out, "causal-other.json")
        self.assertFalse(out.exists())

    def test_a_written_pack_keeps_the_legacy_source_line_when_it_is_stated(self):
        out = self.dir / "official-shape.pack"
        self.pack(self.clean(), out, source="incoai/Qwen3.8-Flash-Next-DFlash2 a22a1744")
        index = index_of(out)
        self.assertIn("cfg source incoai/Qwen3.8-Flash-Next-DFlash2_a22a1744", index)
        self.assertIn("cfg top_k 16", index)
        unnamed = self.dir / "unnamed.pack"
        self.pack(self.clean(), unnamed)
        self.assertIn("cfg source unspecified", index_of(unnamed), "an unnamed pack claims no checkpoint")

    def test_a_stated_source_is_written_verbatim(self):
        self.assertIn("cfg source acme/drafter_1", new.metadata_lines(self.clean(), source="acme/drafter 1"))
        out = self.dir / "stated.pack"
        self.pack(self.clean(), out, source="acme/drafter 1")
        self.assertIn("cfg source acme/drafter_1", index_of(out))

    def test_a_foreign_checkpoint_states_its_own_source(self):
        cfg = self.clean(sliding_window=4096)   # a geometry the loader rejects loudly, with the tensors the fixture has
        out = self.dir / "foreign.pack"
        self.pack(cfg, out, "foreign.json", source="acme/other-drafter")
        self.assertIn("cfg source acme/other-drafter", index_of(out))
        self.assertTrue(out.exists(), "a foreign geometry the loader rejects loudly still packs when it is stated")

    def test_the_configs_own_name_wins_over_the_neutral_default(self):
        cfg = self.clean(_name_or_path="acme/drafter")
        self.assertIn("cfg source acme/drafter", new.metadata_lines(cfg))
        self.assertIn("cfg source acme/x", new.metadata_lines(cfg, source="acme/x"), "a stated source comes first")

    def test_an_unnamed_config_claims_no_checkpoint(self):
        """Geometry must not become a name: these are the official numbers, and the pack still says nothing about where they came from."""
        self.assertEqual(new.provenance({}), "unspecified")
        self.assertEqual(new.provenance({"num_attention_heads": 32, "hidden_size": 2560, "head_dim": 128,
                                         "num_key_value_heads": 8, "target_layer_ids": [5, 15, 25, 35, 45]}), "unspecified")
        self.assertEqual(new.provenance(OFFICIAL), "unspecified")
        self.assertEqual(new.provenance({"num_attention_heads": 24}, explicit="acme/x"), "acme/x")
        self.assertNotIn("incoai", new.metadata_lines(OFFICIAL)[-1])

    def test_the_recorder_keeps_the_tensorfold_geometry_verbatim(self):
        lines = new.metadata_lines(self.config(sliding_window=4096, num_attention_heads=24, num_key_value_heads=8))
        for want in ("cfg block 16", "cfg conv_kernel 4", "cfg conv_group 16", "cfg top_k 32", "cfg window 4096",
                     "cfg heads 24", "cfg kv_heads 8", "cfg taps 0,10,19,29,39"):
            self.assertIn(want, lines)

    def test_the_tensorfold_config_is_refused_not_packed(self):
        cfg = self.config(sliding_window=4096, num_attention_heads=24, num_key_value_heads=8)
        cfg["dflash_config"]["tap_mode"] = "block_readout"
        cfg["layer_types"] = ["sliding_attention"] * 4 + ["full_attention"]
        cfg["no_rope_layers"] = [4]
        out = self.dir / "refused.pack"
        with self.assertRaises(ValueError) as caught:
            self.pack(cfg, out, "tensorfold.json")
        message = str(caught.exception)
        for want in ("tap_mode block_readout", "layer_types", "full_attention", "no_rope_layers 4",
                     "block_size 16", "conv_kernel_size 4", "selector_top_k 32"):
            self.assertIn(want, message)
        self.assertFalse(out.exists(), "no pack is written for a config the engine cannot honour")

    def test_no_rope_layers_are_detected(self):
        for value, layers in (([0, 1], "1"), ([False, True], "1"), ([1, 0], "0"), ([0], "0"), ([4, 9], "4,9")):
            cfg = self.clean()   # L = 2 layers: [0, 1] is a mask, [0] cannot be one and is read as layer 0
            cfg["dflash_config"]["no_rope_layers"] = value
            gaps = [g for g in new.unsupported(cfg) if g.startswith("no_rope_layers ")]
            self.assertIn("no_rope_layers %s (the engine has no unrotated layer)" % layers, gaps, value)

    def test_a_no_rope_mask_that_marks_nothing_is_not_a_gap(self):
        for value in ([0, 0], [False, False]):
            cfg = self.clean()
            cfg["dflash_config"]["no_rope_layers"] = value
            self.assertEqual(new.unsupported(cfg), [], value)

    def test_a_zero_one_list_that_cannot_be_a_mask_is_not_dropped(self):
        cfg = self.clean()
        cfg["dflash_config"]["no_rope_layers"] = [0, 0, 0, 0]   # four entries for two layers: not a mask, read as ids
        gaps = new.unsupported(cfg)
        self.assertTrue(any(g.startswith("no_rope_layers 0,0,0,0 ") for g in gaps), gaps)
        self.assertTrue(any("is not a mask for 2 layers" in g for g in gaps), gaps)
        cfg["dflash_config"]["no_rope_layers"] = ["x"]
        self.assertTrue(any("is neither a mask nor layer ids" in g for g in new.unsupported(cfg)))

    def test_a_one_layer_zero_is_ambiguous_and_refused(self):
        ids, note = new.no_rope_layers([0], 1)
        self.assertEqual(ids, [0])
        self.assertIn("ambiguous for 1 layer", note)
        cfg = self.clean(num_hidden_layers=1)
        cfg["dflash_config"]["no_rope_layers"] = [0]
        gaps = new.unsupported(cfg)
        self.assertTrue(any(g.startswith("no_rope_layers 0 ") for g in gaps), gaps)
        self.assertTrue(any("ambiguous for 1 layer" in g for g in gaps), gaps)
        out = self.dir / "one-layer.pack"
        with self.assertRaises(ValueError):
            self.pack(cfg, out, "one-layer.json")
        self.assertFalse(out.exists(), "an ambiguous no-rope fact is never resolved by guessing")
        cfg["dflash_config"]["no_rope_layers"] = [False]   # an unambiguous mask that marks nothing
        self.assertEqual(new.unsupported(cfg), [])

    def test_the_fixed_geometry_is_refused(self):
        for key, value, want in (("block_size", 16, "block_size 16, the engine fixes it at 8"),
                                 ("conv_kernel_size", 4, "conv_kernel_size 4, the engine fixes it at 2"),
                                 ("conv_group_size", 32, "conv_group_size 32, the engine fixes it at 16"),
                                 ("selector_top_k", 32, "selector_top_k 32, the engine fixes it at 16")):
            cfg = self.clean()
            cfg["dflash_config"][key] = value
            self.assertIn(want, " ".join(new.unsupported(cfg)))
            out = self.dir / ("fixed-%s.pack" % key)
            with self.assertRaises(ValueError):
                self.pack(cfg, out, "fixed-%s.json" % key)
            self.assertFalse(out.exists())

    def test_the_conv_group_must_divide_the_hidden_size(self):
        gaps = new.unsupported(self.clean(hidden_size=100))
        self.assertTrue(any("conv_group_size 16 does not divide hidden_size 100" in g for g in gaps), gaps)

    def test_each_missing_field_names_itself(self):
        for key, value, want in (("tap_mode", "block_readout", "tap_mode block_readout"),
                                 ("layer_types", ["sliding_attention", "full_attention"], "full_attention"),
                                 ("full_attention_interval", 5, "full_attention_interval 5"),
                                 ("no_rope_layer_ids", [3], "no_rope_layer_ids 3")):
            cfg = self.clean()
            cfg[key] = value
            gaps = new.unsupported(cfg)
            self.assertTrue(any(want in gap for gap in gaps), (key, gaps))

    def test_partial_rotary_is_refused(self):
        cfg = self.clean(rope_parameters={"rope_theta": 1000000.0, "partial_rotary_factor": 0.5})
        self.assertTrue(any("partial_rotary_factor 0.5" in gap for gap in new.unsupported(cfg)), new.unsupported(cfg))
        cfg = self.clean(partial_rotary_factor=0.5)
        self.assertTrue(any("partial_rotary_factor 0.5" in gap for gap in new.unsupported(cfg)), new.unsupported(cfg))

    def test_scaled_rope_is_refused(self):
        cfg = self.clean(rope_parameters={"rope_theta": 1000000.0, "rope_type": "yarn"})
        self.assertTrue(any("scaled rope yarn" in gap for gap in new.unsupported(cfg)), new.unsupported(cfg))
        for scaling in ({"rope_type": "linear", "factor": 2.0}, {"type": "dynamic", "factor": 4.0}, {"factor": 2.0},
                        {"alpha": 1.5}, {"low_freq_factor": 2.0}, {"original_max_position_embeddings": 4096}):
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
                    self.pack(cfg, out, "rope-fact-%s.json" % field)
                self.assertFalse(out.exists(), (field, rope))
            cfg = self.clean(**{field: {"rope_theta": 1000000.0, "factor": 1.0, "rope_type": "default"}})
            self.assertEqual(new.unsupported(cfg), [], "the identity states no scaling in %s" % field)
        cfg = self.clean(rope_scaling={"rope_type": "default", "factor": 1.0})   # the identity states no scaling
        self.assertEqual(new.unsupported(cfg), [])
        cfg = self.clean(rope_scaling={"rope_type": "default", "partial_rotary_factor": 1.0})   # the pinned Qwen4 mirror shape
        self.assertEqual(new.unsupported(cfg), [])
        cfg = self.clean(rope_parameters={"rope_theta": 1000000.0, "use_fope": True})
        self.assertTrue(any("use_fope true" in gap for gap in new.unsupported(cfg)), new.unsupported(cfg))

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
                self.pack(cfg, out, "rope-%s.json" % key)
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

    def test_rope_theta_falls_back_or_fails_clearly(self):
        cfg = self.clean()
        cfg.pop("rope_parameters")
        cfg["rope_theta"] = 10000
        self.assertIn("cfg rope_theta 10000", new.metadata_lines(cfg))
        cfg.pop("rope_theta")
        with self.assertRaises(ValueError) as caught:
            new.metadata_lines(cfg)
        self.assertIn("names no rope_theta", str(caught.exception))
        with self.assertRaises(ValueError):
            self.pack(self.clean(**{"rope_parameters": {}}), self.dir / "no-theta.pack", "no-theta.json")

    def test_rope_theta_must_be_a_positive_finite_number(self):
        for value in (0, -1.0, float("inf"), float("nan"), "10000", True):
            cfg = self.clean(rope_parameters={"rope_theta": value})
            gaps = new.unsupported(cfg)
            self.assertTrue(any(g.startswith("rope_theta ") for g in gaps), value)
            out = self.dir / "theta.pack"
            with self.assertRaises(ValueError):
                self.pack(cfg, out, "theta.json")
            self.assertFalse(out.exists(), value)
        cfg = self.clean()
        cfg.pop("rope_parameters")
        cfg["rope_theta"] = -5
        with self.assertRaises(ValueError) as caught:
            new.rope_theta(cfg)
        self.assertIn("positive finite", str(caught.exception))
        self.assertEqual(new.rope_theta(self.clean()), 1000000.0)

    def test_a_flat_config_reads_like_the_nested_one(self):
        nested = self.config(sliding_window=4096)
        flat = dict(nested)
        flat.update(flat.pop("dflash_config"))
        self.assertEqual(new.metadata_lines(flat), new.metadata_lines(nested))
        self.assertEqual(new.unsupported(flat), new.unsupported(nested))

    def test_the_supported_layer_schedule_is_not_a_gap(self):
        cfg = self.clean(layer_types=["sliding_attention"] * L)
        self.assertEqual(new.unsupported(cfg), [])

    def test_config_facts_the_pack_would_drop_are_refused(self):
        cases = (("hidden_act", "gelu"), ("attention_bias", True), ("is_causal", True), ("attention_dropout", 0.1),
                 ("output_multiplier", 2.0), ("input_embedding_scale", 0.5), ("final_logit_softcapping", 30.0),
                 ("markov_rank", 8), ("enable_confidence_head", True), ("sample_from_anchor", True),
                 ("use_gemma_norm", True), ("attention_sink_bias", True), ("attention_value_scale", 0.5), ("projector_type", "mlp"))
        for key, value in cases:
            cfg = self.clean(**{key: value})
            gaps = new.unsupported(cfg)
            self.assertTrue(gaps, key)
            out = self.dir / ("sem-%s.pack" % key)
            with self.assertRaises(ValueError):
                self.pack(cfg, out, "sem-%s.json" % key)
            self.assertFalse(out.exists(), key)

    def test_the_taps_must_be_a_strictly_increasing_target_list(self):
        for value in ([5, 5, 9], [9, 5], [-1, 5], []):
            cfg = self.clean()
            cfg["dflash_config"]["target_layer_ids"] = value
            self.assertTrue(any("target_layer_ids" in g for g in new.unsupported(cfg)), value)
        cfg = self.clean(num_target_layers=2)   # the fixture's taps are 1,2,3
        self.assertTrue(any("outside num_target_layers 2" in g for g in new.unsupported(cfg)))

    def test_the_mask_token_must_be_inside_the_vocabulary(self):
        for value in (-1, VOCAB, VOCAB + 1, "7", None, True):
            cfg = self.clean()
            cfg["dflash_config"]["mask_token_id"] = value
            gaps = new.unsupported(cfg)
            self.assertTrue(any(g.startswith("mask_token_id ") for g in gaps), value)
            out = self.dir / "mask.pack"
            with self.assertRaises(ValueError):
                self.pack(cfg, out, "mask.json")
            self.assertFalse(out.exists(), value)
        self.assertTrue(any("vocab_size 0" in g for g in new.unsupported(self.clean(vocab_size=0))))
        self.assertEqual(new.metadata_lines(self.clean())[12], "cfg mask_token 7")

    def test_tensors_that_do_not_fit_the_taps_are_refused(self):
        arrays = tensors()
        arrays["fc.weight"] = arrays["fc.weight"][:, :2 * H]   # two taps of columns for a three-tap config
        out = self.dir / "taps.pack"
        with self.assertRaises(ValueError) as caught:
            self.pack_arrays(arrays, self.clean(), out, "taps")
        self.assertIn("fc.weight is", str(caught.exception))
        self.assertFalse(out.exists(), "no pack is written for a file that does not fit its config")

    def test_conv_tensors_must_match_the_engine_layout(self):
        for name, value, want in (("layers.0.attention_conv.base_kernel", np.zeros((2, H), np.float32), "base_kernel is"),
                                  ("layers.1.mlp_conv.kernel_projection.weight", np.zeros((H, H), np.float32), "kernel_projection.weight is")):
            arrays = tensors()
            arrays[name] = value
            with self.assertRaises(ValueError) as caught:
                self.pack_arrays(arrays, self.clean(), self.dir / "conv.pack", "conv")
            self.assertIn(want, str(caught.exception), name)
        arrays = tensors()
        del arrays["layers.1.mlp_conv.base_kernel"]
        with self.assertRaises(ValueError) as caught:
            self.pack_arrays(arrays, self.clean(), self.dir / "missing.pack", "missing")
        self.assertIn("layers.1.mlp_conv.base_kernel is missing", str(caught.exception))

    def test_the_shared_validator_rejects_the_same_config_facts(self):
        """tools/dflash_gguf.py states the config rules for the GGUF path. The packer cannot import it (the packaged Control ships gguf_reader.py
        and dflash2_pack.py only, and dflash_gguf imports gguf_writer), so this keeps the two lists level where both are available."""
        spec = importlib.util.spec_from_file_location("dflash_gguf", HERE / "dflash_gguf.py")
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as exc:   # noqa: BLE001 - a missing writer is a reason to skip, not to fail
            self.skipTest("tools/dflash_gguf.py cannot be loaded here: %r" % (exc,))
        mod.normalize_config(copy.deepcopy(OFFICIAL))   # the one config both accept
        cases = (("hidden_act", "gelu"), ("attention_bias", True), ("is_causal", True), ("attention_dropout", 0.1),
                 ("output_multiplier", 2.0), ("input_embedding_scale", 0.5), ("final_logit_softcapping", 30.0),
                 ("markov_rank", 8), ("enable_confidence_head", True), ("sample_from_anchor", True), ("use_sliding_window", False),
                 ("num_target_layers", 40),
                 ("layer_types", ["sliding_attention"] * 4 + ["full_attention"]),
                 ("rope_parameters", {"rope_theta": 10000, "rope_type": "yarn"}),
                 ("rope_parameters", {"rope_theta": 0}),
                 ("rope_parameters", {"rope_theta": float("nan")}),
                 ("partial_rotary_factor", 0.5))
        for key, value in cases:
            cfg = copy.deepcopy(OFFICIAL)
            cfg[key] = value
            with self.assertRaises(ValueError, msg=key):
                mod.normalize_config(copy.deepcopy(cfg))
            self.assertTrue(new.unsupported(cfg), key)
        for key, value in (("target_layer_ids", [5, 15, 15]), ("target_layer_ids", [45, 5]),
                           ("mask_token_id", 248320), ("mask_token_id", -1)):   # dflash_config's keys win over a top-level copy
            cfg = copy.deepcopy(OFFICIAL)
            cfg["dflash_config"][key] = value
            with self.assertRaises(ValueError, msg=(key, value)):
                mod.normalize_config(copy.deepcopy(cfg))
            self.assertTrue(new.unsupported(cfg), (key, value))


if __name__ == "__main__":
    unittest.main()
