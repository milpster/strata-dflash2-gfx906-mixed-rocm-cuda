import hashlib
import json
from pathlib import Path
import unittest

import verify_bindings as v


HERE = Path(__file__).resolve().parent
ARMS = ('01_attention_all_off_control', '02_selector_mode_zero_control',
        '03_down_projection_default_control', '04_simt_mode_1', '05_simt_mode_2',
        '06_down_projection_table_on', '07_wave64')


class StaticBindingTests(unittest.TestCase):
    def test_all_arm_roles_are_present_and_release_disabled(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                record = json.loads((HERE / f'{arm}.record.json').read_bytes())
                self.assertFalse(record['release'])
                self.assertFalse(record['executed'])
                self.assertEqual(record['qualification_required'], arm[:2] in {'03', '06', '07'})
                self.assertIn('graded', record['roles'])
                expected_roles = {'graded', 'qualification'} if arm[:2] in {'03', '06', '07'} else {'graded'}
                self.assertEqual(set(record['roles']), expected_roles)
                for role in record['roles'].values():
                    self.assertFalse(role['release'])
                    self.assertEqual(role['launcher_argv'], [str(v.RUNNER / 'trial-launcher.sh')])
                    self.assertEqual(role['server_argv'][-2:], ['--port', '8009'])
                    self.assertEqual(role['environment']['full_environment_status'], 'HOLD')

    def test_trial_projection_and_regime_are_unchanged(self):
        for path in sorted(HERE.glob('*.config.json')):
            with self.subTest(path=path.name):
                cfg = json.loads(path.read_bytes())
                self.assertEqual(cfg['port'], 8009)
                self.assertEqual(cfg['host'], '127.0.0.1')
                self.assertEqual(cfg['expert_helper_socket'], str(v.ROOT / 'run/trial-spill40.sock'))
                self.assertEqual(cfg['expert_helper_socket2'], str(v.ROOT / 'run/trial-spill40-2.sock'))
                self.assertEqual(cfg['args'].count('--loop-passes'), 1)
                self.assertEqual(cfg['args'][cfg['args'].index('--loop-passes') + 1], '2')
                self.assertEqual(cfg['args'][cfg['args'].index('--prompt-cache') + 1], '0')
                self.assertEqual(cfg['args'][cfg['args'].index('--conversation-cache-mib') + 1], '0')

    def test_candidate_hashes_and_sidecar_hashes_match(self):
        for path in sorted(HERE.glob('*.record.json')):
            record = json.loads(path.read_bytes())
            engine = Path(record['engine']['path'])
            self.assertEqual(engine.stat().st_size, record['engine']['bytes'])
            self.assertEqual(hashlib.sha256(engine.read_bytes()).hexdigest(), record['engine']['sha256'])
            helper = Path(record['helper']['path'])
            self.assertEqual(hashlib.sha256(helper.read_bytes()).hexdigest(), record['helper']['sha256'])
            self.assertEqual(record['status'], 'STATIC_PROJECTION_ONLY')

    def test_no_qualification_receipt_or_live_identity(self):
        for path in HERE.glob('*.record.json'):
            record = json.loads(path.read_bytes())
            self.assertIsNone(record['qualification_receipt'])
            for role in record['roles'].values():
                self.assertNotIn('identity', role)
                self.assertFalse(role['release'])


if __name__ == '__main__':
    unittest.main()
