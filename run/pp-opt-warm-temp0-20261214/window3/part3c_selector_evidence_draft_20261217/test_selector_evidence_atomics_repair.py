import ast
import json
import re
import tempfile
import unittest
from pathlib import Path

import selector_evidence as s
from test_selector_evidence import BOOT, CHILD, capture

HERE = Path(__file__).resolve().parent
RUNNER = HERE / 'draft_runner_atomics_repair.py'
CONSTANTS = {
    'FASTEST_ARM', 'LEG_NAMES', 'STARTED_MARK', 'DRAFT_POSITIVE_GATES',
    'SHARE_RB_RE', 'MTMIN_RB_RE', 'CLAIM_BATCH_OK', 'ON_READBACK_MARK',
    'REFUSAL_SNIPPETS', 'EVIDENCE_LIMITATIONS', 'GPU_MARKERS', 'BUCKETS',
}
FUNCTIONS = {
    'pin_scan', 'selector_atomics_absence_problem', 'pin_evidence_gates', 'run_variant',
    'new_outcome', 'retry_of_field', 'declare_lost', 'may_retry', 'retry_gate',
    'retry_disabled_for', 'last_log_lines', 'gpu_error_lines', 'write_failure_json', 'attempt_dir',
}
NA = {f'{site}_pin_took_not_applicable_atomics_unrequested' for site in ('prefill', 'loop')}


def blocked(*args, **kwargs):
    raise AssertionError('unexpected runtime or retry call in offline verdict test')


def load_verdict():
    tree = ast.parse(RUNNER.read_text())
    tree.body = [node for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS
        or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in CONSTANTS for t in node.targets)
        or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_block_may_retry' for t in node.targets)
    )]
    scope = dict(Path=Path, json=json, re=re, selector=s, SELECTOR_MODE='1',
                 BOUNDARY_CAPTURE=False, BOUNDARY_VARIANT=None, ENGINE_ENV={},
                 SINGLE_ARM_TRACE_COVERAGE=False, warm_flag_supported=lambda: False,
                 stop_requested=lambda: False, ensure_drained=blocked, log=print,
                 BootFailed=type('BootFailed', (RuntimeError,), {}),
                 LegInvalid=type('LegInvalid', (RuntimeError,), {}),
                 StopRequested=type('StopRequested', (Exception,), {}))
    exec(compile(tree, str(RUNNER), 'exec'), scope)
    return scope


class AtomicsRepair(unittest.TestCase):
    def exercise(self, marker='', *, at_boot=False, capture_problem=None, leg_ok=True):
        scope = load_verdict()
        events = []
        with tempfile.TemporaryDirectory(prefix='mock_atomics_verdict_', dir=HERE) as tmp:
            scope['OUT'] = Path(tmp)
            scope['variant_config'] = lambda *_args, **_kwargs: events.append('mock_config')
            scope['stop_stack'] = lambda: events.append('mock_stop')

            def boot(adir, variant):
                events.append('mock_boot')
                log = adir / 'logs/engine.log'
                log.write_text((marker if at_boot else '') + '\n')
                return {**BOOT, 'pin_scan': scope['pin_scan'](log)}

            def legs(adir, variant):
                events.append('mock_legs')
                records = []
                for i, name in enumerate(s.LEGS):
                    span = [i * 10, i * 10 + 10]
                    leg = dict(leg=name, valid=True, proc_before=CHILD, proc_after=CHILD, log_offsets=span)
                    saved = dict(status='graded', child_env=capture('1'),
                                 evidence=dict(leg=name, mode='1', engine=CHILD, request_raw_offsets=span))
                    if i == 4 and capture_problem == 'missing':
                        records.append(leg)
                        continue
                    if i == 4 and capture_problem == 'wrong_start_ticks':
                        saved['child_env']['identity'] = {**CHILD, 'stat_start_ticks': CHILD['stat_start_ticks'] + 1}
                    (adir / f'records/leg_{name}.selector-evidence.json').write_text(json.dumps(saved))
                    records.append(leg)
                if not at_boot:
                    with (adir / 'logs/engine.log').open('a') as log:
                        log.write(marker + '\n')
                return records

            scope['boot'] = boot
            scope['run_legs'] = legs
            scope['early_natural_eos_proof'] = lambda *args: {'ok': False}
            scope['judge'] = lambda rows, _adir: {
                'evidence': {r['leg']: {'same_process': leg_ok} for r in rows},
                'evidence_missing_legs': [], 'one_engine_process_all_legs': {'pass': True},
                'warm_gate_repeat1_vs_repeat2': {'pass': True},
            }
            result = scope['run_variant'](scope['FASTEST_ARM'], 0, 'on')
            evidence = json.loads((scope['OUT'] / scope['FASTEST_ARM'] / 'records/evidence.json').read_text())
        self.assertEqual(events, ['mock_config', 'mock_boot', 'mock_legs', 'mock_stop'])
        self.assertEqual(len(result['attempts']), 1)
        self.assertEqual(result['retries_used'], 0)
        return result, evidence

    def assert_lost(self, result, evidence, key):
        self.assertEqual(result['status'], 'lost')
        self.assertEqual(result['lost_cause']['fail_class'], 'invalid_evidence')
        self.assertEqual(result['attempts'][0]['status'], 'invalid_evidence')
        self.assertIn(key, result['attempts'][0]['invalid_evidence'])
        self.assertIn(key, evidence['bad'])

    def assert_exact_na(self, evidence):
        gates = evidence['pin_gates']
        self.assertEqual({k for k in gates if k.endswith('_not_applicable_atomics_unrequested')}, NA)
        self.assertTrue(all(gates[k] is True for k in NA))
        self.assertNotIn('prefill_pin_took_present', gates)
        self.assertNotIn('loop_pin_took_present', gates)

    def test_absent_opt_in_only_two_positive_gates_newly_na(self):
        result, evidence = self.exercise()
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(evidence['bad'], [])
        self.assertIsNone(evidence['selector_atomics_absence_problem'])
        self.assert_exact_na(evidence)
        gates = evidence['pin_gates']
        self.assertTrue(all(ok is True for ok in gates.values()))
        self.assertEqual({k for k in gates if 'not_applicable' in k},
                         NA | {'on_readback_not_applicable_engine_lacks_flag',
                               'claim_batch_1_not_applicable_engine_lacks_flag'})

    def test_took_marker_vetoes(self):
        for site, line in (
            ('prefill', "strata prefill gemm: STRATA_PREFILL_ATOMICS=not_allowed: this prompt handle's GEMMs run with atomics disallowed (the pin took)"),
            ('loop', 'strata loop_adapter: STRATA_PREFILL_ATOMICS=not_allowed: loop BLAS handle atomics disallowed (the pin took)'),
        ):
            for at_boot in (True, False):
                with self.subTest(site=site, at_boot=at_boot):
                    result, evidence = self.exercise(line, at_boot=at_boot)
                    self.assert_exact_na(evidence)
                    self.assert_lost(result, evidence, f'pin:unexpected_{site}_pin_took_absent')

    def test_explicit_off_vetoes(self):
        for site, component in (('prefill', 'prefill gemm'), ('loop', 'loop_adapter')):
            with self.subTest(site=site):
                result, evidence = self.exercise(
                    f"strata {component}: STRATA_PREFILL_ATOMICS='' is not 'not_allowed': the pin is OFF")
                self.assert_exact_na(evidence)
                self.assert_lost(result, evidence, f'pin:unexpected_{site}_pin_off_absent')

    def test_failure_status_vetoes(self):
        for line, gate in (
            ('prefill gemm: cublasSetAtomicsMode: cuBLAS status 7 (continuing)', 'atomics_failure_status_absent'),
            ('strata loop_adapter: STRATA_PREFILL_ATOMICS=not_allowed: loop BLAS handle atomics disallowed (the pin FAILED, the library default stands)', 'pin_failed_absent'),
        ):
            with self.subTest(gate=gate):
                result, evidence = self.exercise(line)
                self.assert_exact_na(evidence)
                self.assert_lost(result, evidence, f'pin:{gate}')

    def test_refusal_vetoes(self):
        result, evidence = self.exercise('strata: --warm-repeat-determinism: read-back mismatch: test refusal')
        self.assert_exact_na(evidence)
        self.assert_lost(result, evidence, 'pin:refusal_lines_absent')

    def test_missing_or_mismatched_capture_cannot_mark_na(self):
        for problem in ('missing', 'wrong_start_ticks'):
            with self.subTest(problem=problem):
                result, evidence = self.exercise(capture_problem=problem)
                self.assert_lost(result, evidence, 'pin:selector_atomics_absence_verified')
                self.assertFalse(set(evidence['pin_gates']) & NA)
                self.assertTrue(evidence['selector_atomics_absence_problem'])

    def test_unrelated_gates_remain_vetoes(self):
        result, evidence = self.exercise('strata: prefill helper: claim batch 2 armed', leg_ok=False)
        self.assert_exact_na(evidence)
        self.assert_lost(result, evidence, 'pin:claim_batch_other_than_1_absent')
        self.assertIn('warmup:same_process', evidence['bad'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
