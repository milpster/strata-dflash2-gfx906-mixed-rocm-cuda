import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import sequence_dispatcher as d


class DispatcherTest(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parent)))
        self.enterContext(patch.object(d, 'OUT', self.scratch / 'window'))
        self.base = d._load_base()
        self.enterContext(patch.dict(os.environ, self.base.RUNTIME, clear=True))
        self.manifest = {'output': str(d.OUT), 'owner': 'mock-owner', 'port': 8009,
                         'sockets': list(d.SOCKETS[:2]), 'cutoff': 10000, 'reserve': 1000,
                         'pins': [self.ref()], 'arms': {}}
        # Use small mock binary pins, distinct from the production registry.
        profiles = dict(d.REGISTRY)
        self.enterContext(patch.object(d, 'REGISTRY', profiles))
        for arm in (d.SWIZZLE, d.REDUCE, d.LANE):
            boot, pin, _, _, on, off, deps = profiles[arm]
            exe = self.ref()
            profiles[arm] = boot, pin, exe['path'], exe['sha256'], on, off, deps
            self.manifest['arms'][arm] = {
                'exe': exe['path'], 'sha256': exe['sha256'], 'helper': self.ref(), 'runtime': self.ref(),
                'set': on, 'unset': list(off), 'depends': list(deps), 'boot_profile': boot, 'pin_profile': pin,
                'arm_bound': 600, 'leg_bound': 100, 'config': self.ref(), 'binding': self.ref(),
                'prerequisites': [self.ref()], 'controls': [self.ref()]}
        self.events = []
        self.reject = set()
        self.fail_teardown = False
        self.fail_restore = False
        self.drain_in_recovery = False
        self.old_stop = Mock(side_effect=AssertionError('ungraded stop called'))
        self.io = SimpleNamespace(
            authorized=Mock(return_value=True), shared_safe=Mock(return_value=True), now=Mock(return_value=12),
            pin_checked_stop=Mock(side_effect=lambda base: self.stop),
            inspect_stack=Mock(return_value={'ok': True, 'empty': True, 'raw': 'mock empty'}),
            inspect_port=Mock(return_value={'ok': True, 'empty': True, 'raw': 'mock empty'}),
            inspect_socket=Mock(side_effect=self.socket), sleep=Mock(), bind_recovery=Mock(side_effect=self.bind_recovery),
            bind_arm=Mock(side_effect=self.arm), before_request=Mock(return_value=True),
            boot_evidence=Mock(side_effect=self.boot_evidence), arm_evidence=Mock(side_effect=self.arm_evidence),
            complete_swift=Mock(side_effect=self.complete))
        self.stop = Mock(side_effect=self.stop_once)

    def ref(self, data=None):
        path = self.scratch / f'pin{len(list(self.scratch.iterdir()))}'
        raw = (data or ('seed artifact ' + path.name)).encode()
        path.write_bytes(raw)
        return {'path': str(path), 'sha256': d._sha(raw)}

    def release(self):
        pin = self.ref(json.dumps(self.manifest))
        approval = self.ref(json.dumps({'go': True, 'manifest_sha256': pin['sha256'], 'owner': 'mock-owner',
                                        'arms': list(self.manifest['arms']), 'cutoff': 10000, 'reserve': 1000}))
        return pin, approval

    def stop_once(self, *, evidence):
        self.events.append('stop')
        evidence['raw'] = 'mock exact stop receipt'
        return 0

    def socket(self, name):
        busy = (self.fail_teardown and not self.drain_in_recovery and self.stop.call_count >= 2
                and name == d.SOCKETS[0])
        return {'ok': True, 'absent': not busy, 'raw': 'mock dangling link' if busy else 'mock ENOENT'}

    def bind_recovery(self, module):
        self.events.append('recovery')
        self.drain_in_recovery = True
        module.log = Mock()
        module.time = SimpleNamespace(sleep=Mock())
        original = module.restore

        def mock_restore(*, drain, stop_exit_code, clear_attention=False, failures=None):
            if not drain:
                return original(drain=drain, stop_exit_code=stop_exit_code, failures=failures)
            self.events.append('launch')
            record = {'drain': drain, 'stop_exit_code': stop_exit_code,
                      'engine': {'sha256': 'f' * 64 if self.fail_restore else module.PROD_ENGINE_SHA},
                      'helper_sockets': {s: {'exists': True, 'accepts': True} for s in module.PROD_RESTORE_SOCKETS},
                      'health_probes': [{'i': i, 'ok': True} for i in range(5)]}
            module.write_restore_record(record)
            return record

        module.restore = mock_restore

    def boot_evidence(self, entry, identity, adir):
        return {'verified': True, 'observed': {'exe': entry['exe'], 'env': identity['env']}, 'pid': 812,
                'start_ticks': 9901, 'boot_log': {'path': str(adir / 'boot.log'), 'span': [0, 19], 'sha256': 'a' * 64}}

    def arm_evidence(self, entry, adir, result):
        return {'verified': True, 'leg_records': [{'path': str(adir / leg), 'sha256': 'b' * 64} for leg in d.LEGS],
                'source_gates': {'first_leg': {'audit': True}}, 'qualification_records': entry['prerequisites'],
                'pin_scans': [{}, {}], 'qualification': {}}

    def arm(self, base, path, sha, entry, adir):
        runner = SimpleNamespace(FASTEST_ARM='fastest_looped_speed', stop_stack=self.old_stop)
        identity = {'child_env_capture_ok': True, 'env': {**dict.fromkeys(entry['unset']), **entry['set']}, 'pin_scan': {}}
        runner.boot = Mock(return_value=identity)
        runner.post_chat_body = Mock(return_value=('mock leg',))

        def run(variant, retries, drafting):
            self.assertEqual((variant, retries, drafting), ('fastest_looped_speed', 0, 'on'))
            self.events.append(adir.name)
            try:
                runner.boot(adir, variant)
                if adir.name in self.reject:
                    return {'status': 'lost'}
                for _ in range(5):
                    runner.post_chat_body({'mock': 'unchanged'}, 70)
                return {'status': 'pass'}
            finally:
                runner.stop_stack()

        runner.run_variant = run
        return runner

    def complete(self, endpoint, payload, *, deadline, retries):
        self.events.append('completion')
        self.assertEqual((endpoint, payload['max_tokens'], payload['stream'], deadline, retries),
                         ('http://127.0.0.1:8009/v1/chat/completions', 16, False, 60, 0))
        return {'model': 'ud-iq3_xxs', 'http_status': 200, 'answer': ' OK\n', 'tokens': 2, 'elapsed': 4.25}

    def run_block(self):
        result = d.dispatch(self.io, *self.release())
        self.old_stop.assert_not_called()
        self.io.bind_recovery.assert_called_once()
        return result

    def receipt(self, arm):
        return json.loads((d.OUT / 'arms' / arm / 'records/sequence_arm_evidence.json').read_text())

    def fail_write(self, file):
        write = d._write

        def fail(path, item):
            if path.name == file:
                raise OSError('injected receipt fault')
            return write(path, item)

        return patch.object(d, '_write', side_effect=fail)

    def test_clean_multi_arm(self):
        with patch.object(d, '_write', wraps=d._write) as written:
            result = self.run_block()
        self.assertTrue(result['closed'])
        self.assertEqual(self.stop.call_count, 5)
        self.assertEqual(self.events, ['stop', d.SWIZZLE, 'stop', d.REDUCE, 'stop', d.LANE, 'stop',
                                       'recovery', 'stop', 'launch', 'completion'])
        self.assertEqual(self.io.before_request.call_count, 15)
        for arm in self.manifest['arms']:
            row = self.receipt(arm)
            self.assertEqual((row['requests_sent'], row['leg_ids'], row['outcome']), (5, list(d.LEGS), 'passed'))
        self.assertEqual(self.receipt(d.MODE1)['requests_sent'], 0)
        self.assertIsNone(self.receipt(d.MODE1)['observed'])
        self.assertEqual(sum(c.args[0].name == 'sequence_arm_evidence.json' for c in written.call_args_list), 8)

    def test_rejection_skips_dependent_but_continues_unaffected_arm(self):
        self.reject.add(d.SWIZZLE)
        result = self.run_block()
        self.assertTrue(result['closed'])
        self.assertEqual(self.receipt(d.SWIZZLE)['outcome'], 'rejected')
        self.assertEqual(self.receipt(d.REDUCE)['outcome'], 'skipped_dependency')
        self.assertEqual(self.receipt(d.REDUCE)['requests_sent'], 0)
        self.assertEqual(self.receipt(d.LANE)['outcome'], 'passed')
        self.assertEqual(self.io.bind_arm.call_count, 2)

    def test_shared_drain_failure_stops_block(self):
        self.fail_teardown = True
        result = self.run_block()
        self.assertTrue(result['closed'])
        self.assertIn('teardown', result['block_error'])
        self.assertFalse(self.receipt(d.SWIZZLE)['teardown']['verified'])
        self.assertEqual(self.receipt(d.LANE)['outcome'], 'blocked')
        self.io.bind_arm.assert_called_once()
        self.io.complete_swift.assert_called_once()

    def test_before_first_arm_stop_error_still_completes(self):
        self.stop.side_effect = [OSError('stop error'), 0]
        result = self.run_block()
        self.assertTrue(result['closed'])
        self.assertIn('stop error', result['block_error'])
        self.io.bind_arm.assert_not_called()
        self.io.complete_swift.assert_called_once()

    def test_preflight_write_error_no_stop(self):
        with self.fail_write('preflight.json'), self.assertRaises(OSError):
            d.dispatch(self.io, *self.release())
        self.stop.assert_not_called()
        self.io.bind_recovery.assert_not_called()

    def test_initial_receipt_error_after_stop_recovers_once(self):
        with self.fail_write('initial_stop.json'):
            result = self.run_block()
        self.assertFalse(result['closed'])
        self.assertIn('initial_stop.json', result['persistence_errors'][0]['path'])
        self.assertEqual(self.events.count('launch'), 1)
        self.io.bind_arm.assert_not_called()
        self.io.complete_swift.assert_called_once()

    def test_final_verdict_error_leaves_unclosed(self):
        with self.fail_write('sequence_verdict.json'):
            result = self.run_block()
        self.assertFalse(result['closed'])
        self.assertFalse((d.OUT / 'records/sequence_verdict.json').exists())
        self.assertEqual(result['restore'], 'verified')
        self.io.complete_swift.assert_called_once()

    def test_unverified_current_restore_no_retry_or_completion(self):
        self.fail_restore = True
        result = self.run_block()
        self.assertFalse(result['closed'])
        self.assertEqual(self.events.count('launch'), 1)
        self.io.complete_swift.assert_not_called()
        self.assertFalse((d.OUT / 'records/checked_restore_evidence.json').exists())

    def test_final_drain_inspection_error_or_dangling_socket_refuses_launch(self):
        def inspect(name):
            if not self.drain_in_recovery:
                return {'ok': True, 'absent': True}
            if name == d.SOCKETS[2]:
                raise PermissionError('mock denied')
            return {'ok': True, 'absent': name != d.SOCKETS[1], 'raw': 'mock dangling link'}

        self.io.inspect_socket.side_effect = inspect
        result = self.run_block()
        self.assertFalse(result['closed'])
        self.assertNotIn('launch', self.events)
        self.io.complete_swift.assert_not_called()
        raw = json.loads((d.OUT / 'records/restore.json').read_text())
        samples = raw['failures'][0]['samples']
        self.assertIn('mock denied', samples[0]['error'])
        self.assertEqual(raw['failures'][0]['failed_check'], 'independent_drain')
        self.assertIn('RestoreRefused', result['recovery_or_handoff_error'])

    def test_wrong_completion_or_unrecorded_completion_is_not_closure(self):
        self.io.complete_swift.side_effect = None
        self.io.complete_swift.return_value = {'model': 'ud-iq3_xxs', 'http_status': 200, 'answer': 'wrong',
                                               'tokens': 2, 'elapsed': 3}
        with self.fail_write('swift_completion.json'):
            result = self.run_block()
        self.assertEqual(result['restore'], 'verified')
        self.assertEqual(result['completion'], 'failed')
        self.assertFalse(result['closed'])
        self.io.complete_swift.assert_called_once()

    def test_missing_approval_no_stop(self):
        manifest, approval = self.release()
        Path(approval['path']).unlink()
        with self.assertRaises(FileNotFoundError):
            d.dispatch(self.io, manifest, approval)
        self.stop.assert_not_called()

    def test_helper_and_runtime_pins_fail_before_stop(self):
        entry = self.manifest['arms'][d.SWIZZLE]
        for key in ('helper', 'runtime'):
            with self.subTest(pin=key):
                path = Path(entry[key]['path'])
                seed = path.read_bytes()
                path.write_bytes(b'not the pinned bytes')
                try:
                    with self.assertRaisesRegex(d.Refused, 'pin mismatch'):
                        d.dispatch(self.io, *self.release())
                finally:
                    path.write_bytes(seed)
                self.stop.assert_not_called()
                self.assertFalse(d.OUT.exists())

    def test_cutoff_preserves_recovery_reserve(self):
        self.io.now.return_value = 8600
        result = self.run_block()
        self.assertIn('recovery-reserve', result['block_error'])
        self.io.before_request.assert_not_called()
        self.io.complete_swift.assert_called_once()

    def test_pin_profiles_do_not_accept_each_others_evidence(self):
        absent = {'env': {d.ATOMICS: None}}
        set_pin = {'env': {d.ATOMICS: 'not_allowed'}}
        scans = [{'prefill_pin_took': True}, {}]
        qual = {'tuned_positive_pin_at_approved_phase': True}
        self.assertTrue(d._unpinned(absent, [{}, {}]))
        self.assertFalse(d._unpinned(absent, scans))
        self.assertFalse(d._unpinned(set_pin, [{}, {}]))
        self.assertFalse(d._tuned(absent, scans, qual))
        self.assertFalse(d._tuned(set_pin, scans, {}))
        self.assertTrue(d._tuned(set_pin, scans, qual))


if __name__ == '__main__':
    unittest.main(verbosity=2)