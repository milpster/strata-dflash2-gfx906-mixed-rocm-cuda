#!/usr/bin/env python3
"""Synthetic DFlash2 export/quantization checks plus the published TensorFold config's explicit
refusals and tensor-shape formulas; no trained checkpoint or GPU needed.  The TensorFold fixture is
the published config verbatim, so the refusals and shapes are checked against the numbers the real
checkpoint carries while the suite itself stays portable."""
import copy
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dflash_gguf as d
from gguf_reader import GGUFFile

CONFIG = dict(architectures=['DFlash2DraftModel'], hidden_size=32, intermediate_size=32,
              head_dim=8, num_attention_heads=4, num_key_value_heads=1, num_hidden_layers=2,
              vocab_size=64, rope_parameters={'rope_theta': 1e7}, rms_norm_eps=1e-6,
              dflash_config=dict(block_size=3, mask_token_id=7, target_layer_ids=[0, 1],
                                 conv_kernel_size=2, conv_group_size=8, selector_rank=4,
                                 selector_top_k=3, sample_from_anchor=False))

# TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 revision 58774b4a72a121a0ed1dfdb33de1504649b11a3f, config
# verbatim (sha256 2e7da728c699d63ec70df78eb96647f78b66127209450f143bbd6351e3669045).  The checkpoint is
# 81 BF16 tensors / 921720064 params; only the optional cross-check below reads it.
TENSORFOLD = {
    'architectures': ['DFlash2DraftModel'], 'attention_bias': False, 'attention_dropout': 0.0,
    'bos_token_id': 1,
    'dflash_config': {'block_size': 16, 'conv_group_size': 16, 'conv_kernel_size': 4, 'mask_token_id': 999,
                      'selector_rank': 256, 'selector_top_k': 32, 'tap_mode': 'block_readout',
                      'target_layer_ids': [0, 10, 19, 29, 39]},
    'draft_vocab_size': 262144, 'dtype': 'bfloat16', 'eos_token_id': 2, 'head_dim': 128,
    'hidden_act': 'silu', 'hidden_size': 3072, 'initializer_range': 0.02, 'intermediate_size': 12288,
    'is_causal': False,
    'layer_types': ['sliding_attention', 'sliding_attention', 'sliding_attention', 'sliding_attention',
                    'full_attention'],
    'max_position_embeddings': 1048576, 'max_window_layers': 5, 'model_type': 'qwen3',
    'no_rope_layers': [4], 'num_attention_heads': 24, 'num_hidden_layers': 5, 'num_key_value_heads': 8,
    'num_target_layers': 40, 'pad_token_id': 11, 'rms_norm_eps': 1e-06,
    'rope_parameters': {'rope_theta': 10000.0, 'rope_type': 'default'}, 'rope_theta': 10000.0,
    'sliding_window': 4096, 'tie_word_embeddings': False, 'use_cache': True, 'use_sliding_window': True,
    'vocab_size': 262144,
}

NO_ROPE_KEYS = ('no_rope_layers', 'no_rope_layer_ids', 'nope_layer_ids')
TENSORFOLD_PARAMS = 921720064
TENSORFOLD_WEIGHTS = Path(os.environ.get('STRATA_TENSORFOLD_WEIGHTS',
                                         '/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2/model.safetensors'))


def flattened(raw):
    """The published config keeps the drafter keys in dflash_config; expected() reads them flat."""
    cfg = dict(raw)
    cfg.update(raw.get('dflash_config') or {})
    return cfg

class Export(unittest.TestCase):
    def source(self, root, bare=False):
        cfg = d.normalize_config(CONFIG)
        want = d.expected(cfg)
        header, chunks, offset = {}, [], 0
        for idx, (name, shape) in enumerate(want.items()):
            if bare and name.endswith('codebook.weight'):
                name = name.removesuffix('.weight')
            # Non-uniform finite BF16 values reveal reordering and wrong 3D shapes.
            count = int(np.prod(shape))
            raw = (np.arange(count, dtype=np.uint16) % 32 + 0x3e00 + idx).astype('<u2').tobytes()
            header[name] = dict(dtype='BF16', shape=shape, data_offsets=[offset, offset + len(raw)])
            chunks.append(raw); offset += len(raw)
        encoded = json.dumps(header).encode()
        source = root / 'model.safetensors'
        source.write_bytes(struct.pack('<Q', len(encoded)) + encoded + b''.join(chunks))
        (root / 'config.json').write_text(json.dumps(CONFIG))
        return source, want

    def test_export_and_quantization_preserve_extensions(self):
        # This import uses the same gguf-py dependency as the existing quantizer.
        import dflash_quantize as q
        for bare in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, want = self.source(root, bare)
                out = root / 'draft.gguf'
                result = subprocess.run([sys.executable, str(Path(d.__file__)), str(source), '-o', str(out)],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                self.assertIn('SELF-CHECK PASS', result.stdout)
                g = GGUFFile(out)
                self.assertEqual(len(g.tensors), len(want))
                self.assertEqual(g.metadata['dflash.target_layer_inputs'], 'false')
                self.assertEqual(g.metadata['dflash.sample_from_anchor'], 'false')
                self.assertEqual(g.metadata['dflash.selector_rank'], 4)
                base = next(t for t in g.tensors if t.name == 'blk.0.attn_conv_base')
                self.assertEqual(base.shape, [32, 2, 2])
                raw = out.read_bytes()
                for kind in ('Q4_0', 'Q5_0', 'Q8_0'):
                    dest = root / (kind + '.gguf')
                    q.export(out, dest, kind, chunk_rows=3)
                    quant = GGUFFile(dest)
                    by = {t.name: t for t in quant.tensors}
                    packed = dest.read_bytes()
                    for t in g.tensors:
                        if 'conv_' in t.name or 'selector_' in t.name:
                            qt = by[t.name]
                            self.assertEqual(qt.type_id, 30)
                            self.assertEqual(raw[g.data_start+t.offset:g.data_start+t.offset+t.expected_bytes()],
                                             packed[quant.data_start+qt.offset:quant.data_start+qt.offset+qt.expected_bytes()])

    def test_unsupported_contracts_fail(self):
        cases = [('conv_group_size', 3), ('block_size', 9), ('selector_rank', 0),
                 ('selector_top_k', 65), ('conv_kernel_size', 9), ('sample_from_anchor', True),
                 ('output_multiplier', 2), ('final_logit_softcapping', 5)]
        for key, value in cases:
            cfg = copy.deepcopy(CONFIG); cfg['dflash_config'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): d.normalize_config(cfg)
        for key, value in [('rms_norm_eps', 1e-5), ('hidden_act', 'gelu'), ('use_sliding_window', True)]:
            cfg = copy.deepcopy(CONFIG); cfg[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): d.normalize_config(cfg)

    def test_official_sliding_contract(self):
        cfg = copy.deepcopy(CONFIG)
        cfg.update(is_causal=False, use_sliding_window=True, sliding_window=2048,
                   layer_types=['sliding_attention'] * cfg['num_hidden_layers'])
        self.assertEqual(d.normalize_config(cfg)['sliding_window'], 2048)
        self.assertFalse(d.normalize_config(cfg)['target_hc_mean'])
        official = copy.deepcopy(cfg)
        official.update(hidden_size=2560, head_dim=128, num_attention_heads=32, num_key_value_heads=8)
        official['dflash_config']['target_layer_ids'] = [5,15,25,35,45]
        self.assertTrue(d.normalize_config(official)['target_hc_mean'])
        official['is_causal'] = True
        with self.assertRaisesRegex(ValueError, 'non-causal'): d.normalize_config(official)
        cfg['layer_types'][0] = 'full_attention'
        with self.assertRaisesRegex(ValueError, 'uniform'): d.normalize_config(cfg)

    def test_math_changing_options_are_not_silently_dropped(self):
        for modern in (False, True):
            cfg = copy.deepcopy(CONFIG)
            if not modern:
                cfg.pop('architectures'); cfg.update(cfg.pop('dflash_config')); cfg['sample_from_anchor'] = True
            for key, value in [('input_embedding_scale', 2), ('attention_bias', True),
                               ('is_causal', True), ('rms_norm_eps', 1e-5), ('hidden_act', 'gelu'),
                               ('markov_rank', 16), ('enable_confidence_head', True)]:
                bad = copy.deepcopy(cfg); bad[key] = value
                with self.subTest(modern=modern,key=key), self.assertRaises(ValueError): d.normalize_config(bad)
            bad = copy.deepcopy(cfg); bad['rope_parameters']['rope_type'] = 'linear'
            with self.assertRaises(ValueError): d.normalize_config(bad)
            bad = copy.deepcopy(cfg); bad['layer_types'] = ['sliding_attention'] * bad['num_hidden_layers']
            bad['sliding_window'] = 2048; bad['use_sliding_window'] = False
            with self.assertRaises(ValueError): d.normalize_config(bad)

    def test_corrupt_safetensor_ranges_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for offsets in ([0, 1], [0, 100], [-2, 0]):
                h = json.dumps({'x': dict(dtype='BF16',shape=[1],data_offsets=offsets)}).encode()
                f = root/'bad.safetensors'; f.write_bytes(struct.pack('<Q',len(h))+h+b'\0\0')
                with self.subTest(offsets=offsets), self.assertRaises(ValueError): d.read_safetensors(f)

    def test_converter_does_not_replace_its_source(self):
        with tempfile.TemporaryDirectory() as folder:
            source,_ = self.source(Path(folder)); before=source.read_bytes()
            r = subprocess.run([sys.executable,d.__file__,str(source),'-o',str(source)],capture_output=True)
            self.assertNotEqual(r.returncode,0)
            self.assertEqual(source.read_bytes(),before)

    def test_plain_dflash_contract_retained(self):
        cfg = dict(CONFIG); cfg.pop('architectures'); cfg.update(cfg.pop('dflash_config')); cfg['sample_from_anchor'] = True
        self.assertEqual(len(d.expected(cfg)), 3 + 11 * cfg['num_hidden_layers'])
        self.assertIs(d.normalize_config(cfg), cfg)
        cfg['sample_from_anchor'] = False
        with self.assertRaisesRegex(ValueError, 'anchor'): d.normalize_config(cfg)


class TensorFold(unittest.TestCase):
    def test_the_published_config_is_refused_for_tap_and_no_rope(self):
        # The two facts the real checkpoint declares and this pack cannot carry are refused together,
        # with the format fact that fixes each, instead of being written as token taps/all-rotated.
        with self.assertRaises(ValueError) as raised:
            d.normalize_config(copy.deepcopy(TENSORFOLD))
        message = str(raised.exception)
        self.assertIn('tap_mode block_readout', message)
        self.assertIn('has no tap_mode field', message)
        self.assertIn('the runtime reads one tap per target layer at a token', message)
        self.assertIn('no_rope_layers [4]', message)
        self.assertIn('has no unrotated-layer field', message)
        self.assertIn('the runtime rotates every layer', message)

    def test_token_tap_and_absent_or_empty_no_rope_stay_supported(self):
        cfg = copy.deepcopy(CONFIG)
        cfg['dflash_config']['tap_mode'] = 'token'
        self.assertEqual(d.normalize_config(cfg)['block_size'], 3)
        for key in NO_ROPE_KEYS:
            for where in ('nested', 'top'):
                for value in (None, []):
                    cfg = copy.deepcopy(CONFIG)
                    target = cfg['dflash_config'] if where == 'nested' else cfg
                    target[key] = copy.deepcopy(value)
                    with self.subTest(key=key, where=where, value=value):
                        self.assertEqual(d.normalize_config(cfg)['num_hidden_layers'], 2)

    def test_malformed_tap_modes_are_refused(self):
        # Any declared mode is a fact this pack cannot carry (no readout, no tap_mode field): refused
        # as ValueError in either nesting, never accepted and never a TypeError from the new check.
        for value in ('block_readout', 'token_readout', ['token'], {'mode': 'block_readout'}, 1, 0, False, ''):
            for where in ('nested', 'top'):
                cfg = copy.deepcopy(CONFIG)
                target = cfg['dflash_config'] if where == 'nested' else cfg
                target['tap_mode'] = copy.deepcopy(value)
                with self.subTest(tap_mode=value, where=where), self.assertRaisesRegex(ValueError, 'tap_mode'):
                    d.normalize_config(cfg)

    def test_every_declared_no_rope_key_and_value_is_refused(self):
        # All three aliases, both nestings, and every non-empty or malformed value (falsy scalars and
        # objects included) are refused rather than silently written as all-rotated.
        for key in NO_ROPE_KEYS:
            for where in ('nested', 'top'):
                for value in ([4], [0], 'yes', ['x'], {'4': True}, {'4': False}, True, 1, 0, False, ''):
                    cfg = copy.deepcopy(CONFIG)
                    target = cfg['dflash_config'] if where == 'nested' else cfg
                    target[key] = copy.deepcopy(value)
                    with self.subTest(key=key, where=where, value=value), self.assertRaisesRegex(ValueError, key):
                        d.normalize_config(cfg)

    def test_shape_formulas_reproduce_the_published_inventory(self):
        cfg = flattened(TENSORFOLD)
        want = d.expected(cfg)
        self.assertEqual(len(want), 81)
        self.assertEqual(sum(math.prod(shape) for shape in want.values()), TENSORFOLD_PARAMS)
        self.assertEqual(want['fc.weight'], [3072, 15360])
        self.assertEqual(want['layers.0.self_attn.q_proj.weight'], [3072, 3072])
        self.assertEqual(want['layers.0.self_attn.k_proj.weight'], [1024, 3072])
        self.assertEqual(want['layers.0.mlp.down_proj.weight'], [3072, 12288])
        self.assertEqual(want['layers.4.attention_conv.base_kernel'], [2, 4, 3072])
        self.assertEqual(want['layers.4.attention_conv.kernel_projection.weight'], [1536, 3072])
        self.assertEqual(want['candidate_selector.predecessor_codebook.weight'], [262144, 256])
        self.assertEqual(want['candidate_selector.hidden_projection.weight'], [256, 3072])

    @unittest.skipUnless(TENSORFOLD_WEIGHTS.exists(), 'the TensorFold checkpoint is not on this machine')
    def test_formulas_match_the_checkpoint_tensor_inventory(self):
        have = d.read_safetensors(TENSORFOLD_WEIGHTS)
        for name in ('candidate_selector.predecessor_codebook', 'candidate_selector.successor_codebook'):
            if name in have:
                have[name + '.weight'] = have.pop(name)
        want = d.expected(flattened(TENSORFOLD))
        self.assertEqual(sorted(have), sorted(want))
        self.assertEqual({name: list(shape) for name, (_, shape, _) in have.items()},
                         {name: want[name] for name in want})

if __name__ == '__main__': unittest.main()
