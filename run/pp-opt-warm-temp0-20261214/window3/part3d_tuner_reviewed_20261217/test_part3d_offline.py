import json
import subprocess
import unittest
from unittest.mock import MagicMock, Mock, patch

import quiet_arm
import selected_case_tuner as tuner

ENV = {tuner.APPROVAL: 'APPROVED', tuner.ATOMICS: 'not_allowed',
       'LD_LIBRARY_PATH': tuner.LD_PATH, 'HSA_OVERRIDE_GFX_VERSION': '9.0.6'}
CASE = tuner.Case(65, 2560, 640, 2560, 128, 605556491)
PASS = (tuner.PROFILE_LINE + '\nselected T=65 N=2560 K=640 ldy=2560 ldc=5120 solution=605556491 '
        'relative_l2=0.002 max_abs=0.125 max_abs_limit=0.125 finite=1 '
        'reference_padding_writes=0 selected_padding_writes=0\n')


def finished(stdout=PASS, status=0, stderr=''):
    return subprocess.CompletedProcess([], status, stdout, stderr)


class TunerTests(unittest.TestCase):
    def test_nearest_tie_and_actual_width(self):
        self.assertEqual(tuner.select_case(*CASE.dims()), CASE)
        self.assertEqual(tuner.select_case(192, *CASE.dims()[1:]).bucket, 128)
        self.assertEqual(tuner.select_case(193, *CASE.dims()[1:]).bucket, 256)
        self.assertEqual(tuner.select_case(7271, *CASE.dims()[1:]).solution, 605556578)

    def test_unknown_gate_up_shape_refuses_by_name(self):
        with self.assertRaisesRegex(tuner.Refused, '^UNKNOWN_OBSERVED_SHAPE$'):
            tuner.select_case(65, 1280, 2560, 1280)

    def test_known_non_down_and_invalid_shapes_refuse(self):
        with self.assertRaisesRegex(tuner.Refused, '^NOT_DOWN_PROJECTION_SHAPE$'):
            tuner.select_case(65, 640, 2560, 640)
        with self.assertRaisesRegex(tuner.Refused, '^INVALID_OBSERVED_SHAPE$'):
            tuner.select_case(0, 2560, 640, 2560)

    def test_nearest_default_is_not_skipped_for_a_tuned_row(self):
        for t in (4096, 8192, 16384):
            with self.subTest(t=t), self.assertRaisesRegex(tuner.Refused, '^NEAREST_ROW_IS_UNTUNED$'):
                tuner.select_case(t, *CASE.dims()[1:])

    def test_window_and_wrong_env_never_launch(self):
        for key, value, name in [(tuner.APPROVAL, 'NO', 'WINDOW_NOT_APPROVED'),
                                 (tuner.ATOMICS, 'allowed', 'ATOMICS_NOT_NOT_ALLOWED'),
                                 ('LD_LIBRARY_PATH', '/opt/rocm/lib', 'ROCBLAS_PROFILE_MISMATCH'),
                                 ('HSA_OVERRIDE_GFX_VERSION', '10.3.0', 'ROCBLAS_PROFILE_MISMATCH'),
                                 ('LD_PRELOAD', 'alternative.so', 'ROCBLAS_PROFILE_MISMATCH')]:
            with self.subTest(key=key), patch.object(tuner.subprocess, 'run') as launch:
                with self.assertRaisesRegex(tuner.Refused, f'^{name}$'):
                    tuner.run(None, None, tuner.TUNER_SHA, None, dict(ENV, **{key: value}))
                launch.assert_not_called()

    def test_same_soname_wrong_build_never_launches(self):
        with patch.object(tuner, 'ROCBLAS_SHA', '0' * 64), patch.object(tuner.subprocess, 'run') as launch:
            with self.assertRaisesRegex(tuner.Refused, '^ROCBLAS_PROFILE_MISMATCH$'):
                tuner.run(None, None, tuner.TUNER_SHA, None, ENV)
            launch.assert_not_called()

    def test_reported_profile_and_atomics_readback_refuse(self):
        with self.assertRaisesRegex(tuner.Refused, '^ROCBLAS_PROFILE_MISMATCH$'):
            tuner.verify_result(CASE, finished(PASS.replace('cefa4a9b', 'aaaaaaaa')))
        with self.assertRaisesRegex(tuner.Refused, '^ATOMICS_NOT_NOT_ALLOWED$'):
            tuner.verify_result(CASE, finished(status=2, stderr='ATOMICS_NOT_NOT_ALLOWED\n'))

    def test_parity_limits_and_both_canaries(self):
        tuner.verify_result(CASE, finished())
        for original, wrong in [('relative_l2=0.002', 'relative_l2=0.0020001'),
                                ('max_abs=0.125', 'max_abs=0.126'), ('finite=1', 'finite=0'),
                                ('max_abs=0.125', 'max_abs=nan'),
                                ('reference_padding_writes=0', 'reference_padding_writes=1'),
                                ('selected_padding_writes=0', 'selected_padding_writes=1')]:
            with self.subTest(wrong=wrong), self.assertRaisesRegex(tuner.Refused, '^GEMM_PARITY_MISMATCH$'):
                tuner.verify_result(CASE, finished(PASS.replace(original, wrong)))
        with self.assertRaisesRegex(tuner.Refused, '^GEMM_PARITY_MISMATCH$'):
            tuner.verify_result(CASE, finished(status=2, stderr='GEMM_PARITY_MISMATCH\n'))

    def test_zero_exit_with_default_wrong_id_or_bucket_width_is_not_a_pass(self):
        for line in ('default T=65\n', PASS.splitlines()[1].replace('605556491', '0') + '\n',
                     PASS.splitlines()[1].replace('T=65 ', 'T=128 ') + '\n'):
            with self.subTest(line=line), self.assertRaisesRegex(tuner.Refused, '^SELECTED_EXECUTION_NOT_PROVEN$'):
                tuner.verify_result(CASE, finished(tuner.PROFILE_LINE + '\n' + line))

    def test_approved_engagement_actual_pick_has_to_match(self):
        def observed(solution):
            return json.dumps({'engine': {'exe': str(tuner.ENGINE), 'sha256': tuner.ENGINE_SHA,
                                          'pid': 12, 'stat_start_ticks': 34},
                               'table_sha256': tuner.table_evidence().TABLE_SHA,
                               'arch': 'gfx906', 'rocblas_version': '4.1.0.cefa4a9b-dirty',
                               'atomics': 'not_allowed', 'fallbacks': 0, 'tuned_launches': 1,
                               'shape_N_K_ldy': [2560, 640, 2560], 'log_sha256': 'a' * 64,
                               'shutdown_summaries': ['mock'],
                               'down_picks': [{'T': 65, 'bucket': 128, 'solution': solution}]})
        for solution in (CASE.solution, 1):
            with self.subTest(solution=solution), patch.object(tuner, 'pinned', wraps=tuner.pinned) as reader:
                read_pin = reader._mock_wraps
                reader.side_effect = lambda p, s, code: (observed(solution) if code == 'ENGAGEMENT_PIN_MISMATCH'
                                                           else read_pin(p, s, code))
                if solution == CASE.solution:
                    self.assertEqual(tuner.cases_from_engagement(None, None), [CASE])
                else:
                    with self.assertRaisesRegex(tuner.Refused, '^OBSERVED_SOLUTION_MISMATCH$'):
                        tuner.cases_from_engagement(None, None)

    def test_failed_selected_call_never_retries_with_default(self):
        target = tuner.HERE / 'unused_mock_receipt.json'
        writer = MagicMock()
        with (patch.object(tuner, 'cases_from_engagement', return_value=[CASE]),
              patch.object(tuner.Path, 'open', autospec=True) as mock_open,
              patch.object(tuner, 'pinned', return_value=b'pinned'),
              patch.object(tuner.os, 'fsync'),
              patch.object(tuner.subprocess, 'run', return_value=finished(
                  status=2, stderr='SELECTED_SOLUTION_REFUSED\n')) as launch):
            mock_open.return_value = writer
            with self.assertRaisesRegex(tuner.Refused, '^SELECTED_SOLUTION_REFUSED$'):
                tuner.run(None, 'mock', tuner.TUNER_SHA, target, ENV)
            launch.assert_called_once_with([str(tuner.TUNER), '--selected-case', '65,2560,640,2560',
                                            '605556491'], env=ENV, capture_output=True, text=True, check=False)
            result = json.loads(writer.write.call_args.args[0])
            self.assertEqual(result['status'], 'rejected')
            self.assertEqual(result['cases'][0]['exit_status'], 2)

    def test_binary_pin_static(self):
        raw = tuner.pinned(tuner.TUNER, tuner.TUNER_SHA, 'TUNER_PIN_MISMATCH')
        self.assertEqual(raw[:4], b'\x7fELF')


    def test_native_source_dispatches_only_default_reference_then_selected_id(self):
        delta = (tuner.HERE / 'selected_case_rocblas.patch').read_text()
        additions = [line[1:].strip() for line in delta.splitlines()
                     if line.startswith('+') and not line.startswith('+++')]
        calls = [line for line in additions if 'gemm(rocblas_gemm_algo_' in line]
        self.assertEqual(calls, [
            'if (!gemm(rocblas_gemm_algo_standard, 0, ref)) return refuse("UNTUNED_REFERENCE_REFUSED");',
            'if (!gemm(rocblas_gemm_algo_solution_index, solution, got)) return refuse("SELECTED_SOLUTION_REFUSED");',
        ])


class QuietArmTests(unittest.TestCase):
    def test_existing_pair_and_runner_bind_without_operational_callbacks(self):
        on, off = quiet_arm.configs()
        draft = quiet_arm._draft()
        self.assertEqual(on['env'][draft.TUNING], str(draft.TABLE))
        self.assertNotIn(draft.TUNING, off['env'])
        for cfg in (on, off):
            self.assertEqual(cfg['env'][draft.ATOMICS], 'not_allowed')
            self.assertIn(draft.VERBOSE, cfg['env_unset'])
            self.assertEqual(cfg['env']['STRATA_PREFILL_HELPER'], '1')
            for flag, value in [('--loop-passes', '2'), ('--prompt-cache', '0'), ('--conversation-cache-mib', '0')]:
                self.assertEqual(cfg['args'][cfg['args'].index(flag)+1], value)
            self.assertEqual(cfg['sampling']['temperature'], 1.0)
            self.assertNotIn('--warm-repeat-determinism', cfg['args'])
        entry = {'boot_profile': 'tuned_table', 'pin_profile': 'tuned_not_allowed',
                 'exe': str(draft.ENGINE), 'sha256': draft.ENGINE_SHA,
                 'helper': {'path': str(draft.HELPER), 'sha256': draft.HELPER_SHA},
                 'runtime': {'path': str(draft.RUNTIME), 'sha256': draft.RUNTIME_SHA},
                 'set': {draft.ATOMICS: 'not_allowed', draft.TUNING: str(draft.TABLE)},
                 'unset': [draft.VERBOSE], 'depends': [],
                 'config': {'path': str(quiet_arm.ON_CONFIG), 'sha256': quiet_arm.ON_SHA}}
        boot, transport = Mock(), Mock()
        runner = quiet_arm.bind_arm(draft.RUNNER, draft.RUNNER_SHA, entry, draft.OUTPUT,
                                    trial_boot=boot, post_chat_body=transport)
        boot.assert_not_called()
        transport.assert_not_called()
        self.assertEqual(runner.LEG_NAMES, ('warmup', *(f'warm_repeat_{i}' for i in range(1, 5))))
        self.assertTrue(all(runner.leg_purpose_for(name) == runner.LEG_PURPOSE_SPEED for name in runner.LEG_NAMES))
        self.assertTrue(runner.retry_disabled_for(runner.FASTEST_ARM, 0))
        self.assertEqual(runner.USAGE_PROMPT_TOKENS, 154734)
        self.assertEqual(runner.FROZEN_PAYLOAD_SHA, '1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581')


if __name__ == '__main__':
    unittest.main(verbosity=2)
