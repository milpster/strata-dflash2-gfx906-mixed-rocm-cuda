import ast
import copy
import json
import unittest
from pathlib import Path

import selector_evidence as s

CHILD = dict(exe=s.ENGINE, sha256=s.ENGINE_SHA, pid=123, stat_start_ticks=5678)
BOOT = dict(engine=CHILD, helper_disk_sha256=s.HELPER_SHA, problems=[])
PREFIX = (f'strata generate: loop adapter loaded (synthetic) from {s.ADAPTER}\n'
          f'adapter loaded sha256={s.ADAPTER_SHA}\n'
          'loop depth fixed T=2 (adapter declares 1)\n'
          'strata prefill: HIP device 0 gfx906 - mock\n'
          'strata prefill: HIP device 1 gfx906 - mock\n').encode() + b'\0\0mock boot tail\n'
QSA = b'strata prefill: QSA layers: norm + rope in one pass on, attention gate in the attention epilogue off\n'
DONE = (b'strata serve: prompt 154734 tokens = 0 reused + 154734 read in 10 ms (15473400.0 tok/s), '
        b'37 generated in 100 ms (370.0 tok/s), drafts accepted 4 of 6, 0 checkpoints\n')


def env_bytes(mode):
    return b''.join(f'{k}={v}\0'.encode() for k, v in {**s.COMMON, s.SELECTOR: mode}.items())


def capture(mode, extra=b''):
    return s.guard_request(BOOT, mode, lambda _: CHILD, lambda _: env_bytes(mode) + extra)


def example(span, prefix=PREFIX, name='warmup'):
    leg = dict(leg=name, engine_pid=CHILD['pid'], proc_before=CHILD, proc_after=CHILD,
               same_process=True, valid=True, http_status=200, retry_markers=[], payload_sha256=s.PAYLOAD,
               prompt_tokens=154734, cached_tokens=0, completion_tokens=37,
               request_body_sha256_unpinned_record=s.BODY, log_offsets=[len(prefix), len(prefix + span)],
               first_leg_stage_audit_problems=[], first_leg_stage_audits={'stage_audits': [
                   {'stage': [0, 30], 'visits': 2, 'passes': [0, 1]},
                   {'stage': [30, 48], 'visits': 2, 'passes': [0, 1]},
               ]})
    return prefix + span + b'outside-span\n', leg


class SelectorEvidence(unittest.TestCase):
    def grade(self, mode, span, prefix=PREFIX, name='warmup'):
        return s.grade(*example(span, prefix, name), BOOT, mode, capture(mode))

    def test_config_changes_only_mode_common_unsets_and_output_log(self):
        base = s.baseline()
        output = s.HERE / 'mock-engine.log'
        for mode in '012':
            with self.subTest(mode=mode):
                cfg = s.config(mode, output, generated={**base, 'log': str(output)})
                self.assertEqual(cfg['env'].pop(s.SELECTOR), mode)
                self.assertEqual(cfg['env_unset'][-3:], list(s.ABSENT[:3]))
                cfg['env_unset'] = cfg['env_unset'][:-3]
                cfg['log'] = base['log']
                self.assertEqual(cfg, base)
        with self.assertRaisesRegex(ValueError, 'generated config differs'):
            s.config('1', output, generated={**base, 'log': str(output), 'chunk_tokens': 8192})
        with self.assertRaisesRegex(ValueError, 'historical log'):
            s.config('1', base['log'])

    def test_exact_name_absence_includes_zero_and_empty(self):
        self.assertEqual(capture('2', b'STRATA_SELECT_OLD_SUFFIX=0\0')['absent'], list(s.ABSENT))
        for key in s.ABSENT:
            for value in ('0', ''):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, 'exact-name absences'):
                    capture('2', f'{key}={value}\0'.encode())

    def test_missing_duplicate_wrong_env_and_reused_pid(self):
        for raw in (b'', b'STRATA_SELECT_SIMT=1', env_bytes('2'), env_bytes('1') + b'STRATA_SELECT_SIMT=1\0'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                s.guard_request(BOOT, '1', lambda _: CHILD, lambda _: raw)
        changed = {**CHILD, 'stat_start_ticks': 5679}
        sequence = iter((CHILD, changed))
        with self.assertRaisesRegex(ValueError, 'identity disagrees'):
            s.guard_request(BOOT, '1', lambda _: next(sequence), lambda _: env_bytes('1'))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            s.guard_request(BOOT, '1', lambda _: {**CHILD, 'sha256': '0' * 64}, lambda _: env_bytes('1'))
        with self.assertRaises(PermissionError):
            def unreadable(_):
                raise PermissionError('mock')
            s.guard_request(BOOT, '1', lambda _: CHILD, unreadable)

    def test_three_modes_and_raw_byte_offsets(self):
        v = self.grade('0', QSA + DONE)
        self.assertIn('source-inferred', v['scope'])
        self.assertIsNone(v['marker_raw_offsets'])
        for mode in ('1', '2'):
            with self.subTest(mode=mode):
                padding = b'\0\0\n'
                mark = s.MARKERS[mode] + b'\0\n'
                v = self.grade(mode, padding + mark + QSA + DONE)
                start = len(PREFIX) + len(padding)
                self.assertEqual(v['marker_raw_offsets'], [start, start + len(mark)])
                self.assertEqual(v['qsa_raw_offsets'][0], start + len(mark))
                self.assertEqual(v['site'], s.SITE)
                self.assertIn('precedes dispatch', v['scope'])

    def test_missing_ambiguous_and_out_of_order_site_evidence(self):
        mark = s.MARKERS['1'] + b'\n'
        cases = ((mark + DONE, 'locate run_impl'), (QSA + QSA + mark + DONE, 'locate run_impl'),
                 (QSA + mark + DONE, 'out-of-order'), (QSA + DONE, 'missing, wrong'),
                 (s.MARKERS['2'] + b'\n' + QSA + DONE, 'missing, wrong'),
                 (mark + QSA + DONE + DONE, 'ambiguous'),
                 (mark + b'strata batch: co-read starting\n' + QSA + DONE, 'alternate route'),
                 (mark + b'qsa_block_scores (simt): error\n' + QSA + DONE, 'selector error'),
                 (mark + QSA + DONE.replace(b'0 reused', b'1 reused'), 'does not match'),
                 (mark + QSA + DONE.rstrip(b'\n'), 'partial line'))
        for span, err in cases:
            with self.subTest(err=err), self.assertRaisesRegex(ValueError, err):
                self.grade('1', span)
        with self.assertRaisesRegex(ValueError, 'earlier request or selector'):
            self.grade('1', mark + QSA + DONE, PREFIX + mark)
        with self.assertRaisesRegex(ValueError, 'mode 0 is silent'):
            self.grade('0', mark + QSA + DONE)

    def test_source_guards_and_same_engine_request(self):
        for prefix, err in ((PREFIX.replace(s.ADAPTER_SHA.encode(), b'x' * 64), 'adapter source guard'),
                            (PREFIX.replace(b'device 1 gfx906', b'device 1 gfx1201'), 'gfx906 startup')):
            with self.subTest(err=err), self.assertRaisesRegex(ValueError, err):
                self.grade('0', QSA + DONE, prefix)
        raw, leg = example(QSA + DONE)
        with self.assertRaisesRegex(ValueError, 'request engine identity mismatch'):
            s.grade(raw, {**leg, 'proc_after': {**CHILD, 'pid': 124}}, BOOT, '0', capture('0'))
        with self.assertRaisesRegex(ValueError, 'warmup stage audits'):
            broken = copy.deepcopy(leg)
            broken['first_leg_stage_audits']['stage_audits'][0]['passes'] = [0]
            s.grade(raw, broken, BOOT, '0', capture('0'))
        self.assertNotIn('site', self.grade('1', DONE, name='warm_repeat_1'))
        with self.assertRaisesRegex(ValueError, 'late selector marker'):
            self.grade('1', s.MARKERS['1'] + b'\n' + DONE, name='warm_repeat_1')

    def test_archived_run_is_not_selector_evidence(self):
        base = s.REFERENCE / 'fastest_looped_speed'
        boot = json.loads((base / 'records/boot_identity.json').read_bytes())
        leg = json.loads((base / 'records/leg_warmup.json').read_bytes())
        raw = (base / 'logs/engine.log').read_bytes()
        self.assertNotIn(s.SELECTOR, boot['env'])
        with self.assertRaisesRegex(ValueError, 'missing or mismatched pre-request'):
            s.grade(raw, leg, boot, '0', None)

    def test_pinned_source_and_runner_gate_order_without_importing_runner(self):
        s.verify_source(s.WINDOW.parents[2])
        tree = ast.parse((s.HERE / 'draft_runner.py').read_text())
        run_legs = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run_legs')
        rendered = ast.unparse(run_legs)
        self.assertEqual(rendered.count('post_chat_body(req_body)'), 1)
        self.assertLess(rendered.index('selector.guard_request('), rendered.index('post_chat_body(req_body)'))
        self.assertLess(rendered.index('selector.validate_capture('), rendered.index('post_chat_body(req_body)'))
        self.assertLess(rendered.index('post_chat_body(req_body)'), rendered.index('selector.grade('))


if __name__ == '__main__':
    unittest.main(verbosity=2)
