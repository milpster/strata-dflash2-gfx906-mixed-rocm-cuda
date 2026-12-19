"""Offline tests: every launch, stop, /proc read and HTTP operation is faked."""
from contextlib import redirect_stdout
import io
import errno
import hashlib
import hmac
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import admission
import window_runner as w
import prompt_identity as prompt
import leg_only as leg


SAMPLE = [
    '--host', 'approved-prod-host', '--expected-live-config', 'prod-config-fastest-on-record-6e2b48f4-9d16742d.json',
    '--out', 'run/combined-window-20261217-execution',
]
for name in ('01_attention_all_off_control', '02_selector_mode_zero_control', '04_simt_mode_1', '05_simt_mode_2'):
    SAMPLE.extend(('--arm', str(w.ARM_RECORDS / f'{name}.config.json'), w.ARM_ENGINE_SHA))


class WindowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=w.RUN, prefix='.mock-')
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.args = w.parse(SAMPLE)
        self.args.out = self.tmp / 'results'
        self.arm = w.Arm(self.tmp / 'control.json', self.tmp / 'control.record.json', 'a'*64,
                         Path('/fixture/strata'), 'b'*64, {}, ['/fixture/strata', '--serve'],
                         self.tmp / 'engine.log', {'helper_sha256': 'c'*64}, b'{}', 'd'*64)
        self.before = {'state': {'generation': 7}, 'live': (71, '80', []), 'history': b'gen 7\n'}
        for n, peer in enumerate(('engine','server','helper'), 72):
            self.before['state'].update({peer+'_pid': n, peer+'_start': 81})
        self.before['rows'] = [(w.STATE, self.before['state'], self.before['live'])]
        self.host = Mock(spec=w.Host)
        self.host.out = self.args.out
        self.test_key = bytes(range(32)).hex()
        self.host.approval_key = self.test_key
        anchor = patch.object(w, 'operator_key_commitment', return_value=hashlib.sha256(bytes.fromhex(self.test_key)).hexdigest())
        anchor.start()
        self.addCleanup(anchor.stop)
        self.host.cancelled = False
        self.host.stop_used = False
        self.host.cleanup_hold = None
        self.host.cleanup_complete = False
        self.host.restore_plan = {'authorization': self.approval(), 'authorization_sha256': 'a'*64}
        self.host.accept_cleanup_receipt.side_effect = lambda before: w.Host.accept_cleanup_receipt(self.host, before)
        self.host.apply_restore_disposition.side_effect = lambda before: self.host.accept_cleanup_receipt(before)
        self.phase = 'live'
        self.host.preflight.return_value = [self.arm]
        self.host.trial_lane_absence.return_value = {}
        self.host.prepare_restore.return_value = {}
        self.files = patch.object(w, 'process_file_identities', return_value={}).start()
        self.addCleanup(patch.stopall)
        self.logs = patch.object(w, 'verify_log_slices').start()
        self.host.port_free.side_effect = lambda: self.phase == 'quiet'
        self.host.stack_clear.side_effect = lambda: self.phase == 'quiet'
        self.host.production_drain.side_effect = self.mock_drain
        self.host.live_production.side_effect = self.mock_live
        self.host.stop_once.side_effect = self.mock_stop
        self.host.preboot_quiet.side_effect = lambda before: w.Host.preboot_quiet(self.host, before)
        self.host.launch.side_effect = self.mock_launch
        self.host.teardown.side_effect = lambda *_: setattr(self, 'phase', 'quiet')
        self.host.restore.side_effect = lambda *_: setattr(self, 'phase', 'restored')
        self.host.identity.side_effect = self.fake_identity

    def approval(self):
        return {'host': self.args.host, 'window': str(self.args.out), 'window_id': 'a'*32,
                'owner_uid': os.geteuid(), 'expires_unix': int(w.time.time()) + 600,
                'approval_reference': w.RESTORE_APPROVAL_REFERENCE,
                'exclusive_socket_control': 'no_other_same_uid_or_privileged_socket_writers',
                'production': w.production_generation(self.before['state'], self.before['live']),
                'paths': {str(path): 'unlink_if_pinned_socket_is_drained' for path in w.SOCKETS[:2]}}

    def mock_live(self, _):
        self.assertEqual(self.phase, 'live')
        return self.before

    def mock_stop(self, _):
        self.assertEqual(self.phase, 'live')
        self.host.stop_used = True
        self.phase = 'quiet'

    def mock_drain(self, _):
        self.assertNotEqual(self.phase, 'live')
        return {str(p): {'node': 'file', 'residual': True, 'drained': True}
                for p in (*w.SOCKETS, w.STATE, w.PROD_LOCK)}, [{'gone': True, 'pid': 71, 'start_ticks': '80'}]

    def mock_launch(self, *_):
        self.assertEqual(self.phase, 'quiet')
        self.assertTrue((self.args.out / 'preboot-quiet.json').exists())
        self.phase = 'arm'
        return Mock(pid=300)

    def fake_identity(self, arm, output, process, state):
        value = {'state': {'generation': 1}, 'boot_logs': {'engine': 'fixture'},
                 'config_sha256': arm.sha if arm else 'a'*64, 'engine_sha256': arm.engine_sha if arm else 'b'*64,
                 'peers': {'server': {'pid': 300}}, 'supervisor': {}, 'scripts': {}, 'process_files': {},
                 'peer_argv': dict.fromkeys(('engine','server','helper'), ['fake']), 'listener': {'pid': 300}}
        w.write_json(output / ('arm-identity.json' if arm else 'restore-identity.json'), value)
        return value

    def test_missing_config_refuses_before_stop(self):
        self.host.preflight.side_effect = lambda _: [w.load_arm(self.arm.path, self.arm.engine_sha)]
        with self.assertRaisesRegex(RuntimeError, 'missing arm config'):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()
        self.host.restore.assert_not_called()
        self.assertFalse(self.args.out.exists())

    def test_live_production_precondition_refuses_wrong_owner(self):
        self.args.expected_live_config = self.tmp / 'approved.json'
        self.args.expected_live_config.touch()
        self.host.health.return_value = True
        self.host.supervisor_rows.return_value = [(w.STATE, {}, (71, '80', ['--config', '/wrong.json']))]
        self.host.live_production.side_effect = lambda a: w.Host.live_production(self.host, a)
        with self.assertRaisesRegex(RuntimeError, 'healthy production config does not match'):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()
        self.host.launch.assert_not_called()

    def test_live_production_precondition_refuses_bad_health(self):
        self.host.health.return_value = False
        self.host.live_production.side_effect = lambda a: w.Host.live_production(self.host, a)
        with self.assertRaisesRegex(RuntimeError, 'health is not HTTP 200'):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()

    def test_a_second_stop_is_impossible(self):
        self.host.stop_used = False
        self.host.environment = {}
        with patch.object(w, 'owner', return_value=(self.before['state'], self.before['live'])), \
             patch.object(w, 'consume_restore_approval'), patch.object(w.subprocess, 'run') as run:
            w.Host.stop_once(self.host, self.before)
            with self.assertRaisesRegex(RuntimeError, 'second production stop'):
                w.Host.stop_once(self.host, self.before)
        run.assert_called_once_with([str(w.STOP)], check=True, cwd=w.ROOT, timeout=120, env={})
        self.host.end_supervisor.assert_not_called()
        self.host.quiet.assert_not_called()

    def test_teardown_missing_state_refuses_without_signaling(self):
        process = Mock(pid=42)
        with patch.object(w, 'TRIAL_STATE', self.tmp / 'missing-supervisor.json'):
            with self.assertRaisesRegex(RuntimeError, 'missing or unsafe supervisor state'):
                w.Host.teardown(self.host, process, None)
        self.host.end_supervisor.assert_not_called()
        self.host.quiet.assert_not_called()

    def test_leg_failure_restores_before_exit_and_does_not_retry(self):
        self.host.grade.side_effect = RuntimeError('mock leg failed')
        self.assertEqual(w.execute_window(self.host, self.args), 1)
        methods = [c[0] for c in self.host.method_calls if c[0] in ('live_production','stop_once','preboot_quiet','launch','grade','teardown','restore')]
        self.assertEqual(methods, ['live_production','stop_once','preboot_quiet','launch','grade','teardown','restore'])
        self.assertTrue((self.args.out / 'window-result.json').is_file())

    def test_continue_only_after_arm_teardown(self):
        self.args.continue_on_arm_failure = True
        other = replace(self.arm, path=self.tmp / 'other.json', log=self.tmp / 'other.log')
        self.host.preflight.return_value = [self.arm, other]
        self.host.grade.side_effect = [RuntimeError('mock leg failed'), None]
        self.assertEqual(w.execute_window(self.host, self.args), 1)
        steps = [c[0] for c in self.host.method_calls]
        self.assertEqual([s for s in steps if s in ('stop_once', 'launch', 'grade', 'teardown', 'restore')],
                         ['stop_once', 'launch', 'grade', 'teardown', 'launch', 'grade', 'teardown', 'restore'])

    def test_teardown_failure_cannot_continue_even_with_flag(self):
        self.args.continue_on_arm_failure = True
        other = replace(self.arm, path=self.tmp / 'other.json', log=self.tmp / 'other.log')
        self.host.preflight.return_value = [self.arm, other]
        self.host.teardown.side_effect = RuntimeError('no state')
        self.assertEqual(w.execute_window(self.host, self.args), 1)
        self.host.launch.assert_called_once()
        self.host.restore.assert_called_once()

    def test_unproven_arms_refused_before_socket_or_health(self):
        self.args.host = 'mock-prod'
        self.host.preflight.side_effect = lambda a: w.Host.preflight(self.host, a)
        # 06 is a dependent arm, so its listed predecessor 03 is submitted before it; both
        # are the wrong (arm_boot) path for a held arm and are refused by arm_id().
        for name, before in (('03_down_projection_default_control', ()),
                             ('06_down_projection_table_on', ('03_down_projection_default_control',)),
                             ('07_wave64', ())):
            with self.subTest(arm=name), patch.object(w.os, 'uname', return_value=SimpleNamespace(nodename='mock-prod')):
                path = w.ARM_RECORDS / f'{name}.config.json'
                self.args.arm = [(w.ARM_RECORDS / f'{p}.config.json', w.ARM_ENGINE_SHA) for p in before]
                self.args.arm.append((path, w.ARM_ENGINE_SHA))
                with self.assertRaisesRegex(RuntimeError, 'UNPROVEN_ARM_BOOT_BINDING'):
                    w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()
        self.host.health.assert_not_called()
        self.host.launch.assert_not_called()

    def trial_fixture(self):
        src = self.tmp / 'arm.json'
        cfg = {'exe': '/fixture/strata', 'host': '127.0.0.1', 'port': 8009,
               'expert_helper_socket': str(w.SOCKETS[0]), 'expert_helper_socket2': str(w.SOCKETS[1])}
        src.write_text(json.dumps(cfg))
        record = {'effective_args': ['--expert-helper-socket', str(w.SOCKETS[0]),
                                     '--expert-helper-socket2', str(w.SOCKETS[1])]}
        raw, argv = w.trial_config(src, cfg, record)
        return src, raw, argv

    def test_trial_copy_changes_only_socket_bytes(self):
        src, raw, argv = self.trial_fixture()
        for trial, prod in zip(w.TRIAL_SOCKETS, w.SOCKETS):
            raw = raw.replace(str(trial).encode(), str(prod).encode())
        self.assertEqual(raw, src.read_bytes())
        self.assertEqual(argv[1], '--serve')

    def test_historical_launcher_refused(self):
        _, raw, argv = self.trial_fixture()
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: unapproved launcher'):
            w.require_trial_sockets(w.ARM_LAUNCH, json.loads(raw), argv)

    def test_changed_launcher_wiring_refused(self):
        _, raw, argv = self.trial_fixture()
        for old in ('--socket "$SOCKET" --socket', '--socket2 "$SOCKET2"',
                    '--lock "$ROOT/run/trial-spill40.lock"'):
            changed = w.TRIAL_LAUNCH.read_text().replace(old, '--wrong')
            with self.subTest(old=old), patch.object(w, 'digest', return_value=w.TRIAL_LAUNCH_SHA), \
                 patch.object(Path, 'read_text', return_value=changed):
                with self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: supervisor/helper'):
                    w.require_trial_sockets(w.TRIAL_LAUNCH, json.loads(raw), argv)

    def test_changed_config_socket_refused(self):
        _, raw, argv = self.trial_fixture()
        for key in ('expert_helper_socket', 'expert_helper_socket2'):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: engine config'):
                w.require_trial_sockets(w.TRIAL_LAUNCH, {**json.loads(raw), key: '/wrong'}, argv)

    def test_changed_argv_socket_refused(self):
        _, raw, argv = self.trial_fixture()
        for flag in ('--expert-helper-socket', '--expert-helper-socket2'):
            changed = argv.copy()
            changed[changed.index(flag)+1] = '/wrong'
            with self.subTest(flag=flag), self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: effective engine'):
                w.require_trial_sockets(w.TRIAL_LAUNCH, json.loads(raw), changed)

    def test_wrong_port_refused(self):
        _, raw, argv = self.trial_fixture()
        for change in ({'port': 8019}, {'host': '0.0.0.0'}):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: HTTP'):
                w.require_trial_sockets(w.TRIAL_LAUNCH, {**json.loads(raw), **change}, argv)
        altered = w.TRIAL_LAUNCH.read_text().replace('--port "$PORT"', '--port 8019')
        with patch.object(w, 'digest', return_value=w.TRIAL_LAUNCH_SHA), patch.object(Path, 'read_text', return_value=altered):
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH: HTTP'):
                w.require_trial_sockets(w.TRIAL_LAUNCH, json.loads(raw), argv)

    def test_socket_gate_precedes_stop(self):
        self.args.host = 'mock-prod'
        self.host.preflight.side_effect = lambda a: w.Host.preflight(self.host, a)
        with patch.object(w.os, 'uname', return_value=SimpleNamespace(nodename='mock-prod')), \
             patch.object(w, 'load_arm', side_effect=lambda *_: self.trial_fixture()), \
             patch.object(w, 'TRIAL_LAUNCH_SHA', '0'*64):
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_TRIAL_SOCKET_MISMATCH'):
                w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()
        self.host.health.assert_not_called()

    def quiet_fixture(self):
        self.addCleanup(patch.stopall)
        patch.object(w, 'STATE', self.tmp / 'prod-supervisor.json').start()
        patch.object(w, 'TRIAL_STATE', self.tmp / 'trial-supervisor.json').start()
        patch.object(w, 'PROD_LOCK', self.tmp / 'prod.lock').start()
        patch.object(w, 'TRIAL_LOCK', self.tmp / 'trial.lock').start()
        patch.object(w, 'SOCKETS', (self.tmp/'prod-a.sock', self.tmp/'prod-b.sock')).start()
        patch.object(w, 'TRIAL_SOCKETS', (self.tmp/'trial-a.sock', self.tmp/'trial-b.sock')).start()

    def refuses_after_stop(self, refusal):
        self.assertEqual(w.execute_window(self.host, self.args), 1)
        self.host.stop_once.assert_called_once()
        self.host.restore.assert_called_once()
        self.host.launch.assert_not_called()
        self.assertIn(refusal, (self.args.out / 'window-result.json').read_text())

    def test_busy_port_after_stop_restores(self):
        self.host.port_free.side_effect = None
        self.host.port_free.return_value = False
        self.refuses_after_stop('REFUSE_PREBOOT_PORT_BUSY')

    def test_dangling_socket_refuses_before_stop(self):
        self.quiet_fixture()
        self.host.trial_lane_absence.side_effect = lambda: w.Host.trial_lane_absence(self.host)
        w.TRIAL_SOCKETS[1].symlink_to(self.tmp/'nonexistent')
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_STALE_TRIAL_ARTIFACT: .*trial-b.sock'):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()

    def test_leftover_state_and_lock_refuse_before_stop(self):
        self.quiet_fixture()
        self.host.trial_lane_absence.side_effect = lambda: w.Host.trial_lane_absence(self.host)
        w.TRIAL_STATE.write_text('{}')
        w.TRIAL_LOCK.touch()
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_STALE_TRIAL_ARTIFACT: .*trial-supervisor.json, .*trial.lock'):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()
        self.assertTrue(w.TRIAL_STATE.exists() and w.TRIAL_LOCK.exists())

    def test_unverified_inspection_restores(self):
        self.host.port_free.side_effect = OSError('mock inspection unavailable')
        self.refuses_after_stop('REFUSE_PREBOOT_QUIET_INSPECTION')

    def test_orphan_stack_restores(self):
        self.host.stack_clear.side_effect = None
        self.host.stack_clear.return_value = False
        self.refuses_after_stop('REFUSE_PREBOOT_STACK_LIVE')

    def test_stateful_window(self):
        self.assertFalse(self.host.port_free())
        self.host.stop_once.side_effect = lambda before: w.Host.stop_once(self.host, before)
        self.host.environment = {}

        def approved_stop(argv, **kwargs):
            self.assertEqual(argv, [str(w.STOP)])
            self.assertFalse((self.args.out / 'preboot-quiet.json').exists())
            self.assertEqual(self.phase, 'live')
            self.phase = 'quiet'

        def verify_quiet(before):
            self.assertIs(before, self.before)
            self.assertTrue(self.host.port_free())

        self.host.quiet.side_effect = verify_quiet
        with patch.object(w, 'owner', return_value=(self.before['state'], self.before['live'])), \
             patch.object(w, 'consume_restore_approval'), \
             patch.object(w.subprocess, 'run', side_effect=approved_stop) as stop:
            self.assertEqual(w.execute_window(self.host, self.args), 0)
        self.assertEqual(self.phase, 'restored')
        stop.assert_called_once()
        self.host.quiet.assert_called_once()
        self.host.end_supervisor.assert_not_called()
        self.host.restore.assert_called_once()
        receipt = json.loads((self.args.out / 'preboot-quiet.json').read_text())
        self.assertTrue(receipt['port_free'])
        self.assertIs(receipt['stack_clear'], True)
        self.assertEqual(set(receipt['production_artifacts']), set(map(str, (*w.SOCKETS[:2], w.STATE, w.PROD_LOCK))))
        self.assertEqual(set(receipt['legacy_socket_observations']), set(map(str, w.SOCKETS[2:])))
        self.assertNotIn('trial_absence', receipt)
        self.assertTrue(receipt['production_artifacts'][str(w.PROD_LOCK)]['residual'])

    def test_mismatched_quiet_receipt_restores(self):
        original = w.require_quiet_receipt
        def corrupt(path, data):
            w.write_json(path, {**data, 'port_free': False})
            original(path, data)
        with patch.object(w, 'require_quiet_receipt', side_effect=corrupt):
            self.refuses_after_stop('REFUSE_PREBOOT_QUIET_RECEIPT')

    def test_quiet_receipt_requires_stack_clear(self):
        path = self.tmp / 'preboot-quiet.json'
        self.phase = 'quiet'
        receipt = w.Host.preboot_quiet(self.host, self.before)
        receipt['stack_clear'] = False
        w.write_json(path, receipt)
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_PREBOOT_QUIET_RECEIPT'):
            w.require_quiet_receipt(path, receipt)

    def test_quiet_receipt_requires_legacy_drain(self):
        path = self.tmp / 'preboot-quiet.json'
        self.phase = 'quiet'
        receipt = w.Host.preboot_quiet(self.host, self.before)
        receipt['legacy_socket_observations'][str(w.SOCKETS[2])]['drained'] = False
        w.write_json(path, receipt)
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_PREBOOT_QUIET_RECEIPT'):
            w.require_quiet_receipt(path, receipt)

    def check_identity_refusal(self, lane, refusal, *, port=8009, healthy=True, unpinned=False):
        cfg = self.tmp / 'fixture-config.json'
        elog = self.tmp / 'engine.log'
        elog.touch()
        socks = w.TRIAL_SOCKETS if lane == 'ARM' else w.SOCKETS[:2]
        x, y = map(str, socks)
        cfg.write_text(json.dumps({'exe': '/fixture/strata', 'log': str(elog), 'host': '127.0.0.1',
                                   'port': port, 'expert_helper_socket': x, 'expert_helper_socket2': y}))
        config_sha = '0'*64 if unpinned else w.digest(cfg)
        arm = replace(self.arm, path=cfg, sha=config_sha) if lane == 'ARM' else None
        launcher = w.TRIAL_LAUNCH if arm else w.LAUNCH
        lock = w.TRIAL_LOCK if arm else w.PROD_LOCK
        sup = ['--config', str(cfg), '--launcher', str(launcher), '--lock', str(lock),
               '--state', str(w.TRIAL_STATE if arm else w.STATE), '--socket', x, '--socket', y]
        data = {'state': 'attached', 'generation': 1, 'attached_at': 2, 'engine_stderr_log': str(elog)}
        for n, peer in enumerate(('engine', 'helper', 'server'), 901):
            data.update({peer + '_pid': n, peer + '_start': '4'})
        argv = {901: ['/fixture/strata', '--serve', '--expert-helper-socket', x, '--expert-helper-socket2', y],
                902: ['helper', '--socket', x, '--socket2', y], 903: ['python', 'server.py', '--port', '8009']}
        self.host.launch_started_at = 1
        self.host.listener_owned.return_value = {'pid': 903}
        self.host.health.side_effect = lambda: w.Host.health(self.host)
        self.host.request.return_value = (200 if healthy else 404, {'loaded': healthy}, '', 0)
        with patch.object(w, 'RESTORE_CONFIG', cfg), patch.object(w, 'RESTORE_CONFIG_SHA', config_sha), \
             patch.object(w, 'owner', return_value=(data, (900, '4', sup))), \
             patch.object(w, 'ticks', return_value='4'), patch.object(w, 'cmdline', side_effect=argv.__getitem__), \
             patch.object(w, 'digest', return_value='f'*64):
            with self.assertRaisesRegex(RuntimeError, refusal):
                w.Host.identity(self.host, arm, self.tmp, SimpleNamespace(pid=900), data)
        self.assertFalse((self.tmp / (lane.lower() + '-identity.json')).exists())

    def test_wrong_live_engine_digest_refuses_before_any_leg(self):
        self.check_identity_refusal('ARM', 'REFUSE_ARM_IDENTITY: live engine digest mismatch')

    def test_wrong_restore_binary_refuses_identity(self):
        self.check_identity_refusal('RESTORE', 'REFUSE_RESTORE_IDENTITY: live engine digest mismatch')

    def test_live_config_port_wins_over_digest(self):
        self.check_identity_refusal('ARM', 'REFUSE_TRIAL_SOCKET_MISMATCH: live config HTTP', port=8019, unpinned=True)

    def test_live_health_path_wins_over_digest(self):
        self.check_identity_refusal('ARM', 'REFUSE_TRIAL_SOCKET_MISMATCH: .* /health', healthy=False, unpinned=True)
        self.host.request.assert_called_once_with(w.HEALTH)

    def test_missing_arm_receipt_refuses_before_leg(self):
        self.host.identity.side_effect = None
        self.host.identity.return_value = {}
        self.assertEqual(w.execute_window(self.host, self.args), 1)
        self.host.grade.assert_not_called()
        self.assertIn('REFUSE_ARM_IDENTITY_RECEIPT', (self.args.out / 'window-result.json').read_text())

    def test_wrong_restore_receipt_refuses(self):
        path = self.tmp / 'restore-identity.json'
        expected = self.fake_identity(None, self.tmp, None, None)
        w.write_json(path, {**expected, 'config_sha256': '0'*64})
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_RESTORE_IDENTITY_RECEIPT: incomplete or changed evidence'):
            w.require_identity_receipt(path, expected, 'RESTORE')

    def test_plan_is_read_only(self):
        text = io.StringIO()
        with redirect_stdout(text), patch.object(w, 'Host') as host, patch.object(w, 'execute_window') as run, \
             patch.object(w.os, 'open', side_effect=AssertionError('PLAN opened a file descriptor')), \
             patch.object(Path, 'mkdir', side_effect=AssertionError('PLAN tried to mkdir')), \
             patch.object(w.subprocess, 'run', side_effect=AssertionError('PLAN tried to run a command')):
            self.assertEqual(w.main(SAMPLE), 0)
        host.assert_not_called()
        run.assert_not_called()
        output = text.getvalue()
        self.assertIn('PLAN ONLY', output)
        self.assertIn('No aggregate window deadline; each readiness check and request remains bounded.', output)
        self.assertNotIn('restore reserve:', output)
        self.assertLess(output.index('01 Arm:'), output.index('02 Arm:'))
        self.assertEqual(output.count(str(w.STOP)), 1)
        self.assertIn('Restore once:', output)


    def test_production_residuals_and_live_bindings(self):
        self.quiet_fixture()
        w.STATE.write_text('{}')
        w.PROD_LOCK.touch()
        for path in w.SOCKETS:
            path.touch()
        header = 'Num RefCount Protocol Flags Type St Inode Path\n'
        real_read = Path.read_text
        def observe(path, *args, **kwargs):
            if path == Path('/proc/net/unix'):
                return unix[0]
            return real_read(path, *args, **kwargs)
        unix = [header]
        with patch.object(Path, 'read_text', observe), patch.object(w, 'ticks', return_value=None), \
             patch.object(w, 'owner', return_value=({'supervisor_pid': 71}, None)):
            artifacts, supervisors = w.Host.production_drain(self.host, self.before)
            self.assertTrue(all(row['drained'] and row['residual'] for row in artifacts.values()))
            self.assertTrue(supervisors[0]['gone'])
            for endpoint in w.SOCKETS:
                unix[0] = header + f'000 1 0 00010000 0001 01 123 {endpoint}\n'
                with self.subTest(endpoint=endpoint), self.assertRaisesRegex(RuntimeError, 'REFUSE_PRODUCTION_SOCKET_LIVE'):
                    w.Host.production_drain(self.host, self.before)
        self.assertTrue(all(path.exists() for path in (*w.SOCKETS, w.STATE, w.PROD_LOCK)))

    def check_drain_refusal(self, message, *, found_ticks=None, state_pid=71, owner_live=None):
        self.quiet_fixture()
        w.STATE.touch()
        with patch.object(Path, 'read_text', return_value='Num RefCount Protocol Flags Type St Inode Path\n'), \
             patch.object(w, 'ticks', side_effect=lambda pid: (found_ticks or {}).get(pid)), \
             patch.object(w, 'owner', return_value=({'supervisor_pid': state_pid}, owner_live)):
            with self.assertRaisesRegex(RuntimeError, message):
                w.Host.production_drain(self.host, self.before)

    def test_recorded_supervisor_live_refuses(self):
        self.check_drain_refusal('original PID/start still live', found_ticks={71: '80'})

    def test_recorded_peer_live_refuses(self):
        self.check_drain_refusal('REFUSE_PREBOOT_PEER_LIVE', found_ticks={72: '81'})

    def test_residual_state_live_owner_refuses(self):
        self.check_drain_refusal('residual production state has a live owner', owner_live=(500, '5', []))

    def test_residual_state_changed_owner_refuses(self):
        self.check_drain_refusal('REFUSE_PRODUCTION_STATE_CHANGED', state_pid=500)

    def test_restore_cannot_bind_residual_socket(self):
        remaining = self.tmp / 'production.sock'
        remaining.symlink_to(self.tmp / 'missing')
        with self.assertRaisesRegex(RuntimeError, 'RESTORE_SOCKET_PATH_BLOCKED'):
            w.require_restore_paths((remaining,))
        self.assertTrue(remaining.is_symlink())

    def test_changed_prestop_owner_never_invokes_stop(self):
        self.host.stop_used = False
        with patch.object(w, 'owner', return_value=(self.before['state'], None)), patch.object(w.subprocess, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_PRESTOP_OWNER_CHANGED'):
                w.Host.stop_once(self.host, self.before)
        run.assert_not_called()
        self.assertFalse(self.host.stop_used)

    def test_surviving_fastest_launcher_breaks_quiet(self):
        self.host.supervisor_rows.return_value = []
        self.host.port_free.side_effect = None
        self.host.port_free.return_value = True
        self.host.stack_clear.side_effect = lambda: w.Host.stack_clear(self.host)
        with patch.object(Path, 'glob', return_value=[Path('/proc/300')]), \
             patch.object(w, 'cmdline', return_value=['bash', str(w.LAUNCH), '--pair-child']):
            with self.assertRaisesRegex(RuntimeError, 'live serving process'):
                w.Host.quiet(self.host, self.before)

    def test_legacy_timing_flags_are_unknown(self):
        for flag in ('--cutoff-hours', '--reserve-minutes'):
            for tail in ([flag, '10'], [f'{flag}=45'], [flag]):
                buf = io.StringIO()
                with self.subTest(tail=tail), patch.object(w.sys, 'stderr', buf), self.assertRaises(SystemExit) as exc:
                    w.parse(SAMPLE + tail)
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(f'unrecognized arguments: {flag}', buf.getvalue())

    def exercise_unlimited_schedule(self, stop_after_first=False):
        clock = [0]
        dispatched, graded, readiness = [], [], []
        trial_state = self.tmp / 'mock-trial-state.json'
        second = replace(self.arm, path=self.tmp / 'second.json', log=self.tmp / 'second.log')
        self.host.preflight.return_value = [self.arm, second]
        self.host.recorders = {}
        self.host.pack_count = Mock(return_value=154734)
        self.host.health.return_value = True

        def stop(before):
            self.mock_stop(before)
            clock[0] += 11 * 3600

        def ready(process, deadline):
            self.assertEqual(deadline - clock[0], 900)
            readiness.append(deadline)
            process.poll.return_value = None
            return {'supervisor_pid': process.pid, 'generation': 1, 'engine_pid': 301}

        def grade(arm, output, process, identity):
            trial_state.write_text(json.dumps({'supervisor_pid': process.pid, 'generation': 1, 'engine_pid': 301}))
            self.host.recorders[output] = SimpleNamespace(FASTEST_ARM='fixture')
            identity['peers']['server']['start_ticks'] = '1'
            w.Host.grade(self.host, arm, output, process, identity)

        def request(url, body, timeout):
            self.assertEqual((url, timeout), (w.CHAT, 1800))
            self.assertGreater(clock[0], 10 * 3600)
            dispatched.append(json.loads(body)['name'])
            clock[0] += timeout - 1
            if stop_after_first:
                (self.host.out / 'STOP').touch()
            return 200, {}, '', 0

        def record(archive, _arm, output, _identity, check, wire, health):
            used = set()
            before_leg = lambda: check(301, '1', entering=True)

            def run_leg(_, variant):
                (name,) = archive.LEG_NAMES
                self.assertEqual(variant, 'fixture' if name == 'warmup' else None)
                leg.claim_leg(name, used, {'temperature': 1.0})
                self.assertEqual(wire({'name': name})[0], 200)
                return [{'leg': name}]

            archive.run_legs = run_leg
            leg.drive_legs(archive, output, before_leg, graded.append, used, lambda _: None, health)

        self.host.stop_once.side_effect = stop
        self.host.ready.side_effect = ready
        self.host.grade.side_effect = grade
        self.host.request.side_effect = request
        with patch.object(w, 'TRIAL_STATE', trial_state), patch.object(w, 'ticks', return_value='1'), \
             patch.object(w, 'digest', return_value=self.arm.sha), patch.object(w, 'bind', side_effect=record), \
             patch.object(w, 'dispatch', side_effect=lambda body, *, speed, count, send: send(json.dumps(body).encode())), \
             patch.object(w.time, 'monotonic', side_effect=lambda: clock[0]), patch.object(leg.time, 'sleep'):
            result = w.execute_window(self.host, self.args)
        outcome = json.loads((self.host.out / 'window-result.json').read_text())
        self.assertEqual(result, int(stop_after_first), outcome['errors'])
        expected = list(leg.LEG_NAMES[:1] if stop_after_first else leg.LEG_NAMES * 2)
        self.assertEqual(dispatched, expected)
        self.assertEqual(graded, expected)
        self.assertEqual(len(readiness), 1 if stop_after_first else 2)
        self.assertEqual(self.host.teardown.call_count, len(readiness))
        self.host.stop_once.assert_called_once_with(self.before)
        self.host.restore.assert_called_once_with(self.before)
        self.assertEqual(self.phase, 'restored')

    def test_unlimited_schedule_keeps_order_and_finite_operation_timeouts(self):
        self.exercise_unlimited_schedule()

    def test_stop_during_leg_prevents_next_dispatch_and_restores(self):
        self.exercise_unlimited_schedule(stop_after_first=True)

    def test_trial_readiness_stops_on_marker_during_poll(self):
        self.host.out.mkdir()
        state = self.tmp / 'trial-readiness.json'
        process = Mock(pid=42)
        process.poll.return_value = None
        with patch.object(w.time, 'monotonic', side_effect=[0, 2, 900]), \
             patch.object(w.time, 'sleep', side_effect=lambda _: (self.host.out / 'STOP').touch()), \
             self.assertRaisesRegex(RuntimeError, 'operator cancellation'):
            w.Host.ready(self.host, process, 900, state_path=state)
        process.poll.assert_called_once_with()

    def test_trial_readiness_checks_stop_before_accepting_attached_state(self):
        self.host.out.mkdir()
        state = self.tmp / 'trial-readiness.json'
        data = {'supervisor_pid': 42, 'state': 'attached', 'engine_pid': 43}
        state.touch()
        process = Mock(pid=42)
        process.poll.return_value = None

        def read_state(_):
            (self.host.out / 'STOP').touch()
            return json.dumps(data)

        with patch.object(Path, 'read_text', read_state), patch.object(w.time, 'monotonic', side_effect=[0, 900]), \
             self.assertRaisesRegex(RuntimeError, 'operator cancellation'):
            w.Host.ready(self.host, process, 900, state_path=state)

    def test_restore_readiness_ignores_stop_and_cancel_flag(self):
        self.host.out.mkdir()
        (self.host.out / 'STOP').touch()
        self.host.cancelled = True
        state = self.tmp / 'restore-readiness.json'
        data = {'supervisor_pid': 42, 'state': 'attached', 'engine_pid': 43}
        w.write_json(state, data)
        process = Mock(pid=42)
        process.poll.return_value = None
        with patch.object(w.time, 'monotonic', return_value=0):
            self.assertEqual(w.Host.ready(self.host, process, 10, check_cancel=False, state_path=state), data)
        process.poll.assert_called_once_with()

    def test_final_send_refuses_stop_or_cancel_flag_after_token_count(self):
        self.host.out.mkdir()
        stop = self.host.out / 'STOP'
        state = self.tmp / 'trial-dispatch.json'
        self.arm.path.write_bytes(self.arm.trial_bytes)
        arm = replace(self.arm, sha=hashlib.sha256(self.arm.trial_bytes).hexdigest())
        w.write_json(state, {'supervisor_pid': 42, 'generation': 1, 'engine_pid': 43})
        process = Mock(pid=42)
        process.poll.return_value = None
        identity = {'state': {'generation': 1}, 'peers': {}}
        body = {'temperature': 1.0, 'messages': [{'role': 'user', 'content': 'fixture'}]}
        message_pin = hashlib.sha256(prompt.canonical(body['messages'])).hexdigest()
        body_pin = hashlib.sha256(prompt.canonical(body)).hexdigest()
        self.host.recorders = {self.host.out: object()}

        def record(_archived, _arm, _out, _identity, check, wire, _health):
            check(43, '1', entering=True)
            check(43, '1', entering=True)
            leg.claim_leg('warmup', set(), body)
            self.assertEqual(wire(body), (None, None, 'REFUSE_TRIAL_CANCELLED: operator cancellation before POST', 0))

        for trigger in ('STOP', 'cancel_flag'):
            def count(_):
                if trigger == 'STOP':
                    stop.touch()
                else:
                    self.host.cancelled = True
                return 154734

            with self.subTest(trigger=trigger), patch.object(w, 'TRIAL_STATE', state), \
                 patch.object(w, 'ticks', return_value='1'), patch.object(w, 'bind', side_effect=record), \
                 patch.object(prompt, 'MESSAGES_SHA', message_pin), patch.object(prompt, 'SPEED_BODY_SHA', body_pin):
                self.host.pack_count = Mock(side_effect=count)
                w.Host.grade(self.host, arm, self.host.out, process, identity)
                self.host.pack_count.assert_called_once_with(body)
                self.host.request.assert_not_called()
            stop.unlink(missing_ok=True)
            self.host.cancelled = False

    def check_live_mismatch(self, part, number):
        x, y = map(str, w.TRIAL_SOCKETS)
        sup = ['--socket', x, '--socket', y]
        argv = {'helper': ['--socket', x, '--socket2', y],
                'engine': ['--expert-helper-socket', x, '--expert-helper-socket2', y],
                'server': ['--port', '8009']}
        cfg = {'expert_helper_socket': x, 'expert_helper_socket2': y, 'port': 8009, 'host': '127.0.0.1'}
        listener = {'pid': 9}
        endpoint = x if number == 1 else y
        if part in ('helper','engine'):
            argv[part][argv[part].index(endpoint)] = '/wrong'
        elif part == 'supervisor':
            sup[sup.index(endpoint)] = '/wrong'
        elif part == 'config':
            cfg['expert_helper_socket' + ('2' if number == 2 else '')] = '/wrong'
        elif part == 'server':
            argv['server'][-1] = '8019'
        elif part == 'address':
            cfg['host'] = '0.0.0.0'
        elif part == 'listener':
            listener = None
        with self.assertRaisesRegex(w.TrialSocketMismatch, 'REFUSE_TRIAL_SOCKET_MISMATCH'):
            w.require_live_lane(cfg, sup, argv, (x,y), listener, True)

    def test_live_supervisor_socket_1(self): self.check_live_mismatch('supervisor', 1)
    def test_live_supervisor_socket_2(self): self.check_live_mismatch('supervisor', 2)
    def test_live_helper_socket_1(self): self.check_live_mismatch('helper', 1)
    def test_live_helper_socket_2(self): self.check_live_mismatch('helper', 2)
    def test_live_engine_socket_1(self): self.check_live_mismatch('engine', 1)
    def test_live_engine_socket_2(self): self.check_live_mismatch('engine', 2)
    def test_live_config_socket_1(self): self.check_live_mismatch('config', 1)
    def test_live_config_socket_2(self): self.check_live_mismatch('config', 2)
    def test_live_server_port(self): self.check_live_mismatch('server', 1)
    def test_live_config_address(self): self.check_live_mismatch('address', 1)
    def test_live_listener_owner(self): self.check_live_mismatch('listener', 1)

    def test_peer_start_must_be_fresh(self):
        with patch.object(w, 'ticks', return_value='10'), self.assertRaisesRegex(RuntimeError, 'peer PID/start'):
            w.fresh_peer(55, '10', '10', '11')

    def test_boot_log_must_be_owned_by_peer(self):
        logs = self.tmp / 'logs'
        logs.mkdir()
        path = logs / 'server.log'
        path.write_text('not the peer log')
        fd = self.tmp / 'other.log'
        fd.touch()
        with patch.object(w, 'ROOT', self.tmp), \
             self.assertRaisesRegex(RuntimeError, 'inode does not match'):
            w.bound_log(path, fd, 0, None, set(), 0)


    def exercise_restore(self, fault=None):
        self.quiet_fixture()
        self.before['rows'] = [(w.STATE, self.before['state'], self.before['live'])]
        w.STATE.write_text('{}')
        w.PROD_LOCK.touch()
        for endpoint in w.SOCKETS[:2]:
            os.mknod(endpoint, w.stat.S_IFSOCK | 0o600)
        self.assertTrue(all(w.stat.S_ISSOCK(p.lstat().st_mode) for p in w.SOCKETS[:2]))
        history = self.tmp / 'production-events.log'
        delta = b'2026-12-17T12:00:00 gen 7 stopping: stop requested\n2026-12-17T12:00:01 gen 7 stopped: stop requested\n'
        history.write_bytes(self.before['history'] + (b'bad prefix\n' if fault == 'history' else delta))
        if fault == 'history':
            history.write_bytes(b'bad prefix\n' + delta)
        self.host.out.mkdir()
        quarantine = self.host.out / 'socket-quarantine'
        quarantine.mkdir(mode=0o700)
        self.host.stop_used = True
        self.host.restore_plan = {'directory': w.directory_identity(self.tmp.stat()),
                                  'quarantine': w.directory_identity(quarantine.stat()),
                                  'authorization': self.approval(),
                                  'nodes': {str(p): w.node_identity(p.lstat()) for p in w.SOCKETS[:2]},
                                  'authorization_sha256': 'a'*64}
        self.host.restore_actions = {}
        self.host.restore_process = None
        self.host.restore_launch_attempted = fault == 'relaunch'
        self.host.sent_restore_probe = fault == 'repeat'
        self.host.pending_arm = None
        self.phase = 'quiet'
        self.host.quiet.side_effect = lambda before: self.assertTrue(self.host.stack_clear())
        self.host.production_drain.side_effect = lambda before: w.Host.production_drain(self.host, before)
        self.host.record_restore_actions.side_effect = lambda: w.Host.record_restore_actions(self.host)
        self.host.apply_restore_disposition.side_effect = lambda before: w.Host.apply_restore_disposition(self.host, before)
        self.host.require_restore_owner.side_effect = lambda identity: w.Host.require_restore_owner(self.host, identity)
        self.host.listener_owned.return_value = {} if fault == 'owner' else {'pid': 300}
        self.host.health.side_effect = lambda: self.phase == 'restored' and fault != 'health'
        self.host.ready.return_value = {'generation': 1}

        def launch(*_):
            self.assertTrue(all(not p.exists() for p in w.SOCKETS[:2]))
            self.phase = 'restored'
            return Mock(pid=300)

        def identity(*args):
            val = self.fake_identity(*args)
            if fault == 'receipt':
                (self.host.out / 'restore-identity.json').write_text('{}')
            return val

        self.host.launch.side_effect = launch
        self.host.identity.side_effect = identity
        self.host.request.return_value = (200, {'choices': [{'message': {'content': 'ready'}}]}, '', 0)
        if fault == 'completion':
            self.host.request.return_value = (200, {'choices': []}, '', 0)
        if fault == 'replacement':
            w.SOCKETS[1].unlink()
            w.SOCKETS[1].touch()
        if fault == 'lock':
            lock = w.PROD_LOCK.open('rb')
            self.addCleanup(lock.close)
            w.fcntl.flock(lock, w.fcntl.LOCK_EX | w.fcntl.LOCK_NB)
        exchange = w.rename_socket_entry
        injected = {}
        replacement = w.SOCKETS[1]
        originals = {p: w.node_identity(p.lstat()) for p in w.SOCKETS[:2]}
        if fault in ('shared_group', 'group_unreadable', 'other_writable', 'owner_only_group'):
            self.tmp.chmod(0o777 if fault == 'other_writable' else 0o775)
            self.host.restore_plan['directory'] = w.directory_identity(self.tmp.stat())
        if fault == 'occupied_quarantine':
            (quarantine / 'unidentified').write_text('leave me')

        def replace_at_exchange(source, src, dest, dst, flags):
            if flags == w.RENAME_EXCHANGE and src == replacement.name and not injected:
                replacement.rename(self.tmp / 'original.socket')
                replacement.write_text('unidentified')
                injected.update(w.node_identity(replacement.lstat()))
            exchange(source, src, dest, dst, flags)

        exchange_errno = {'exchange_einval': errno.EINVAL, 'exchange_enosys': errno.ENOSYS}.get(fault)
        def fail_exchange(*_):
            w.ctypes.set_errno(exchange_errno)
            return -1

        fake_libc = SimpleNamespace(renameat2=Mock(side_effect=fail_exchange))
        cdll = patch.object(w.ctypes, 'CDLL', return_value=fake_libc) if exchange_errno else w.ExitStack()
        account = w.pwd.getpwuid(os.geteuid())
        gid = self.tmp.stat().st_gid
        group = SimpleNamespace(gr_name='fixture', gr_gid=gid, gr_mem=[account.pw_name])
        accounts = [account]
        if fault == 'shared_group':
            accounts.append(SimpleNamespace(pw_uid=os.geteuid()+1, pw_name='unapproved-writer', pw_gid=gid))
        if fault == 'owner_only_group':
            fault = None
        def get_group(_):
            if fault == 'group_unreadable':
                raise OSError('mock group database unavailable')
            return group

        read_text = Path.read_text
        def read_receipt(path, *args, **kwargs):
            if path == self.host.out / 'preboot-quiet.json' and fault == 'quiet_read':
                raise OSError('mock read failure')
            return read_text(path, *args, **kwargs)

        if fault == 'quiet_write':
            (self.host.out / 'preboot-quiet.json').mkdir()
        with cdll, patch.object(Path, 'read_text', read_receipt), \
             patch.object(w, 'rename_socket_entry', side_effect=replace_at_exchange if fault == 'capture_race' else exchange) as moved, \
             patch.object(w.os, 'unlink', wraps=os.unlink) as removed, \
             patch.object(w.grp, 'getgrgid', side_effect=get_group), \
             patch.object(w.pwd, 'getpwall', return_value=accounts), \
             patch.object(w, 'HISTORY', history), patch.object(w, 'unix_bindings', return_value=[]), \
             patch.object(w, 'ticks', return_value=None), \
             patch.object(w, 'owner', return_value=({'supervisor_pid': 71}, None)), \
             patch.object(w.time, 'sleep', side_effect=RuntimeError('mock recovery hold')):
            if fault:
                with self.assertRaisesRegex(RuntimeError, {'repeat': 'second recovery completion',
                                                            'completion': 'single restore completion'}.get(fault, 'mock recovery hold')):
                    w.Host.restore(self.host, self.before)
            else:
                w.Host.restore(self.host, self.before)
        if fault in ('lock', 'replacement', 'relaunch', 'quiet_read', 'quiet_write'):
            self.assertTrue(all(p.exists() for p in w.SOCKETS[:2]))
            self.host.launch.assert_not_called()
        if fault == 'capture_race':
            self.assertEqual(replacement.read_text(), 'unidentified')
            self.assertEqual(w.node_identity(replacement.lstat()), injected)
            self.assertEqual(w.node_identity(w.SOCKETS[0].lstat()), originals[w.SOCKETS[0]])
            self.assertEqual(w.node_identity((self.tmp / 'original.socket').lstat()), originals[replacement])
            self.assertEqual({p.name for p in quarantine.iterdir()}, {p.name for p in w.SOCKETS[:2]})
            self.assertTrue(all(p.stat().st_size == 0 and p.is_file() for p in quarantine.iterdir()))
            actions = json.loads((self.host.out / 'restore-socket-disposition.json').read_text())['actions']
            for path in w.SOCKETS[:2]:
                self.assertEqual(actions[str(path)]['exchanges'], ['exchanged', 'exchanged_back'])
            removed.assert_not_called()
            self.host.launch.assert_not_called()
        if exchange_errno:
            fake_libc.renameat2.assert_called_once()
            self.assertEqual(fake_libc.renameat2.call_args.args[-1], w.RENAME_EXCHANGE)
            self.assertEqual({p: w.node_identity(p.lstat()) for p in w.SOCKETS[:2]}, originals)
            self.assertTrue(all(p.is_file() and p.stat().st_size == 0 for p in quarantine.iterdir()))
            removed.assert_not_called()
            self.host.launch.assert_not_called()
        if fault in ('replacement', 'shared_group', 'group_unreadable', 'other_writable', 'occupied_quarantine'):
            moved.assert_not_called()
            removed.assert_not_called()
            self.host.launch.assert_not_called()
            if fault == 'shared_group':
                evidence = json.loads((self.host.out / 'restore-socket-control.json').read_text())
                self.assertIn('unapproved-writer', evidence['source']['group']['primary_members'])
            if fault == 'occupied_quarantine':
                self.assertEqual(sorted(p.name for p in quarantine.iterdir()), ['unidentified'])
                self.assertEqual((quarantine / 'unidentified').read_text(), 'leave me')
            if fault == 'replacement':
                self.assertTrue(w.SOCKETS[1].is_file())
                self.assertEqual(w.node_identity(w.SOCKETS[0].lstat()), originals[w.SOCKETS[0]])
                actions = json.loads((self.host.out / 'restore-socket-disposition.json').read_text())['actions']
                self.assertEqual(actions[str(w.SOCKETS[1])]['observed_at_source'], w.node_identity(w.SOCKETS[1].lstat()))
        if fault not in (None, 'completion'):
            self.host.request.assert_not_called()
        else:
            self.host.request.assert_called_once()
        if not fault:
            self.host.launch.assert_called_once()
            self.assertTrue(w.STATE.exists() and w.PROD_LOCK.exists())
            self.assertEqual(self.host.request.call_args.kwargs['timeout'], 120)
            receipt = json.loads((self.host.out / 'restore-completion.json').read_text())
            self.assertEqual(set(receipt['socket_disposition']), set(map(str, w.SOCKETS[:2])))
            for row in receipt['socket_disposition'].values():
                self.assertEqual((row['node'], row['action']), ('socket', 'unlinked'))
                self.assertIn('authorized', row['reason'])
        return self.host.note

    def test_stateful_restore_with_both_residual_sockets(self):
        self.exercise_restore()

    def test_recovery_without_accepted_receipt_preserves_nodes(self):
        self.assertIn('REFUSE_PREBOOT_QUIET_RECEIPT', str(self.exercise_restore('quiet_read').call_args))

    def test_recovery_receipt_write_failure_preserves_nodes(self):
        self.assertIn('REFUSE_PREBOOT_QUIET_RECEIPT', str(self.exercise_restore('quiet_write').call_args))

    def test_capture_race_returns_unidentified_inode_to_original_path(self):
        note = str(self.exercise_restore('capture_race').call_args)
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED: exchange captured an unidentified replacement', note)

    def test_exchange_einval_holds_without_unlink(self):
        note = str(self.exercise_restore('exchange_einval').call_args)
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED: renameat2 flags=2', note)
        self.assertIn(f'Errno {errno.EINVAL}', note)

    def test_exchange_enosys_holds_without_unlink(self):
        note = str(self.exercise_restore('exchange_enosys').call_args)
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED: renameat2 flags=2', note)
        self.assertIn(f'Errno {errno.ENOSYS}', note)

    def test_owner_only_group_allows_cleanup(self):
        self.exercise_restore('owner_only_group')
        proof = json.loads((self.host.out / 'restore-socket-control.json').read_text())
        self.assertEqual(proof['source']['group']['members'], [w.pwd.getpwuid(os.geteuid()).pw_name])
        self.assertEqual(w.stat.S_IMODE(proof['source']['mode']), 0o775)

    def test_group_primary_member_refuses_without_capture(self):
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED', str(self.exercise_restore('shared_group').call_args))

    def test_unreadable_group_refuses_without_capture(self):
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED', str(self.exercise_restore('group_unreadable').call_args))

    def test_other_writable_directory_refuses_without_capture(self):
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED', str(self.exercise_restore('other_writable').call_args))

    def test_occupied_quarantine_refuses_without_capture(self):
        self.assertIn('RESTORE_SOCKET_CONTROL_UNVERIFIED: unexpected quarantine entries',
                      str(self.exercise_restore('occupied_quarantine').call_args))

    def test_restore_refuses_replaced_residual(self):
        self.assertIn('unidentified residual', str(self.exercise_restore('replacement').call_args))

    def test_restore_refuses_held_production_lock(self):
        self.assertIn('REFUSE_PRODUCTION_LOCK_HELD', str(self.exercise_restore('lock').call_args))

    def test_restore_refuses_changed_owner(self):
        self.assertIn('RESTORE_OWNER_CHANGED', str(self.exercise_restore('owner').call_args))

    def test_restore_health_precedes_completion(self):
        self.assertIn('RESTORE_HEALTH_UNVERIFIED', str(self.exercise_restore('health').call_args))

    def test_restore_rereads_written_receipt(self):
        self.assertIn('REFUSE_RESTORE_IDENTITY_RECEIPT', str(self.exercise_restore('receipt').call_args))

    def test_restore_requires_history_prefix(self):
        self.assertIn('generation history lost', str(self.exercise_restore('history').call_args))

    def test_restore_does_not_launch_twice(self):
        self.assertIn('no second launch', str(self.exercise_restore('relaunch').call_args))

    def test_restore_does_not_send_twice(self):
        self.exercise_restore('repeat')

    def test_restore_requires_successful_completion(self):
        self.exercise_restore('completion')

    def test_prestop_peer_change_refuses(self):
        self.args.expected_live_config = self.tmp / 'approved.json'
        self.args.expected_live_config.touch()
        self.host.health.return_value = True
        self.before['live'][2].extend(['--config', str(self.args.expected_live_config)])
        self.host.supervisor_rows.return_value = [(w.STATE, self.before['state'], self.before['live'])]
        self.host.live_production.side_effect = lambda args: w.Host.live_production(self.host, args)
        pid = self.before['state']['server_pid']
        with patch.object(w, 'ticks', side_effect=lambda p: '81' if p == pid else None), \
             patch.object(w, 'cmdline', return_value=['--config', str(self.args.expected_live_config)]), \
             patch.object(w.subprocess, 'run', return_value=SimpleNamespace(stdout=f'LISTEN 0 0 127.0.0.1:8009 *:* users:((x,pid={pid},fd=3))')):
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_PRESTOP_PEER_CHANGED'):
                w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()

    def test_restore_authorization_required_before_stop(self):
        self.host.prepare_restore.side_effect = lambda args, before: w.Host.prepare_restore(self.host, args, before)
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_RESTORE_DISPOSITION: missing or invalid owner authorization') as exc:
            w.execute_window(self.host, self.args)
        for path in w.SOCKETS[:2]:
            self.assertIn(str(path), str(exc.exception))
        self.host.stop_once.assert_not_called()

    def write_approval(self, *, proof_key=None, **changes):
        self.args.window_id = 'a'*32
        self.args.restore_disposition = self.tmp / 'approval.json'
        record = {**self.approval(), **changes}
        proof_key = self.test_key if proof_key is None else proof_key
        mac = hmac.digest(bytes.fromhex(proof_key), w.APPROVAL_DOMAIN + w.canonical_approval(record), 'sha256').hex()
        w.write_json(self.args.restore_disposition, {'approval': record, 'hmac_sha256': mac})
        self.args.restore_disposition.chmod(0o600)
        return record

    def test_restore_authorization_names_exact_paths(self):
        record = self.write_approval()
        self.assertEqual(w.read_restore_disposition(self.args, self.args.out, self.before, self.test_key)[1], record)
        self.write_approval(paths={**record['paths'], '/unidentified': 'unlink_if_pinned_socket_is_drained'})
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_RESTORE_DISPOSITION'):
            w.read_restore_disposition(self.args, self.args.out, self.before, self.test_key)

    def check_approval_refusal(self, code, **changes):
        self.write_approval(**changes)
        self.host.prepare_restore.side_effect = lambda args, before: w.Host.prepare_restore(self.host, args, before)
        with self.assertRaisesRegex(RuntimeError, code):
            w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()

    def test_expired_approval_refuses(self):
        self.check_approval_refusal('REFUSE_RESTORE_DISPOSITION_EXPIRED', expires_unix=1)

    def test_other_window_approval_refuses(self):
        self.check_approval_refusal('REFUSE_RESTORE_DISPOSITION_WINDOW', window_id='b'*32)

    def test_stale_generation_approval_refuses(self):
        production = self.approval()['production']
        self.check_approval_refusal('REFUSE_RESTORE_DISPOSITION_GENERATION', production={**production, 'generation': 6})

    def test_control_attestation_is_informational(self):
        record = self.write_approval(exclusive_socket_control=None)
        self.assertEqual(w.read_restore_disposition(self.args, self.args.out, self.before, self.test_key)[1], record)

    def test_self_issued_approval_cannot_stop(self):
        self.check_approval_refusal('REFUSE_RESTORE_DISPOSITION_ISSUANCE', proof_key='f'*64)

    def test_caller_selected_key_cannot_stop(self):
        self.host.approval_key = 'f'*64
        self.check_approval_refusal('key does not match the operator-controlled commitment', proof_key='f'*64)

    def test_missing_operator_key_cannot_stop(self):
        self.host.approval_key = ''
        self.check_approval_refusal('REFUSE_RESTORE_DISPOSITION_ISSUANCE')

    def test_approval_replay_refuses_before_second_stop(self):
        record = self.write_approval()
        self.host.restore_plan['authorization'] = record
        self.host.environment = {}
        with patch.object(w, 'RUN', self.tmp), \
             patch.object(w, 'owner', return_value=(self.before['state'], self.before['live'])), \
             patch.object(w.subprocess, 'run') as stop:
            w.Host.stop_once(self.host, self.before)
            self.host.stop_used = False
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_RESTORE_DISPOSITION_REPLAY'):
                w.Host.stop_once(self.host, self.before)
            stop.assert_called_once()

    def check_unverified_lock(self, module, name, error):
        path = self.tmp / 'probe.lock'
        path.touch()
        expected = w.node_identity(path.lstat())
        with patch.object(module, name, side_effect=error), self.assertRaisesRegex(RuntimeError, 'REFUSE_PRODUCTION_LOCK_UNVERIFIED'):
            w.lock_drain(path, expected)

    def test_lock_open_error_unverified(self):
        self.check_unverified_lock(w.os, 'open', OSError(errno.EACCES, 'open denied'))

    def test_lock_stat_error_unverified(self):
        self.check_unverified_lock(w.os, 'fstat', OSError(errno.EIO, 'stat failed'))

    def test_lock_flock_error_unverified(self):
        self.check_unverified_lock(w.fcntl, 'flock', OSError(errno.EIO, 'flock failed'))

    def test_benchmark_initialization_failure_precedes_stop(self):
        self.host.prepare_benchmark.side_effect = lambda *args: w.Host.prepare_benchmark(self.host, *args)
        with patch.object(w, 'probe_log_birth_time'), patch.object(w, 'load_pack_counter', side_effect=ImportError('mock dependency')):
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_BENCHMARK_INIT: mock dependency'):
                w.execute_window(self.host, self.args)
        self.host.stop_once.assert_not_called()

    def test_stale_renamed_or_hardlinked_log_refused(self):
        logs = self.tmp / 'logs'
        logs.mkdir()
        old = logs / 'old.log'
        old.write_bytes(b'old bytes')
        target = logs / 'new.log'
        with patch.object(w, 'ROOT', self.tmp), patch.object(w, 'file_birth_time', return_value=100):
            prior = w.log_inventory()
            os.link(old, target)
            with self.assertRaisesRegex(RuntimeError, 'stale or replaced boot log'):
                w.bound_log(target, target, 0, None, prior, 50)
            target.unlink()
            old.rename(target)
            with self.assertRaisesRegex(RuntimeError, 'stale or replaced boot log'):
                w.bound_log(target, target, 0, None, prior, 50)
            with patch.object(w, 'file_birth_time', return_value=10):
                with self.assertRaisesRegex(RuntimeError, 'stale or replaced boot log'):
                    w.bound_log(target, target, 0, None, set(), 50)

    def test_receipt_refuses_changed_process_inode(self):
        path = self.tmp / 'restore-identity.json'
        identity = self.fake_identity(None, self.tmp, None, None)
        self.files.return_value = {'engine': {'executable': {'device': 1, 'inode': 9}}}
        with self.assertRaisesRegex(RuntimeError, 'live process file identity changed'):
            w.require_identity_receipt(path, identity, 'RESTORE')

class LegDriverTests(unittest.TestCase):
    def test_duplicate_dispatch_refused(self):
        used = set()
        leg.claim_leg('warmup', used, {'temperature': 1.0})
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_LEG_REPEAT'):
            leg.claim_leg('warmup', used, {'temperature': 1.0})

    def test_non_speed_dispatch_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_LEG_TEMPERATURE'):
            leg.claim_leg('warmup', set(), {'temperature': 0.0})

    def drive(self, change=None):
        used, graded = set(), []
        model = SimpleNamespace(FASTEST_ARM='fastest')
        def record(_, variant):
            (name,) = model.LEG_NAMES
            self.assertEqual(graded, list(leg.LEG_NAMES[:leg.LEG_NAMES.index(name)]))
            self.assertEqual(variant, 'fastest' if name == 'warmup' else None)
            leg.claim_leg(name, used, {'temperature': 1.0})
            return [{'leg': name if change != 'record' else 'wrong'}]
        model.run_legs = record
        def grade(name):
            graded.append(name)
            if change == 'set' and name == leg.LEG_NAMES[-1]:
                used.remove(name)
        with patch.object(leg.time, 'sleep'):
            return leg.drive_legs(model, None, lambda: None, grade, used, lambda _: None, lambda _: (True,''))

    def test_driver_owns_five_legs_and_grades_warmup_first(self):
        self.assertEqual(tuple(row['leg'] for row in self.drive()), leg.LEG_NAMES)

    def test_wrong_archived_leg_record_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_LEG_RECORD'):
            self.drive('record')

    def test_incomplete_leg_set_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_LEG_SET'):
            self.drive('set')


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.good = {'temperature': 1.0, 'messages': [{'role': 'user', 'content': 'good'}]}
        self.bad = {'temperature': 1.0, 'messages': [{'role': 'user', 'content': 'changed'}]}
        self.hash = lambda x: hashlib.sha256(prompt.canonical(x)).hexdigest()
        mock = patch.object(prompt, 'MESSAGES_SHA', self.hash(self.good['messages']))
        mock.start()
        self.addCleanup(mock.stop)
        self.count = Mock(return_value=154734)
        self.send = Mock(return_value=(200, {}, '', 0))

    def check_driver_refusal(self, bodies):
        host = Mock(spec=w.Host)
        host.request = self.send
        host.cancelled = False
        host.out = MagicMock()
        (host.out / 'STOP').exists.return_value = False
        def leg_sends(_archived, _arm, _output, _identity, _check, wire, _health):
            for body in bodies:
                # Give even the mutated fixture a matching speed-body pin. Only the
                # historical messages comparison being tested can refuse it.
                with patch.object(prompt, 'SPEED_BODY_SHA', self.hash(body)):
                    status, _, error, _ = wire(body)
                    if status is None:
                        raise RuntimeError(error)
        host.recorders = {None: object()}
        host.pack_count = self.count
        with patch.object(w, 'bind', side_effect=leg_sends):
            with self.assertRaisesRegex(RuntimeError, 'REFUSE_PROMPT_MESSAGES_DIGEST'):
                w.Host.grade(host, None, None, None, None)

    def test_first_leg_messages_refused(self):
        self.check_driver_refusal([self.bad])
        self.send.assert_not_called()
        self.count.assert_not_called()

    def test_second_leg_messages_refused(self):
        self.check_driver_refusal([self.good, self.bad])
        self.send.assert_called_once()
        self.count.assert_called_once_with(self.good)
        self.assertEqual(self.send.call_args.args[1], prompt.canonical(self.good))

    def test_speed_body_digest_refused(self):
        with patch.object(prompt, 'SPEED_BODY_SHA', '0'*64), self.assertRaisesRegex(RuntimeError, 'REFUSE_SPEED_BODY_DIGEST'):
            prompt.dispatch(self.good, speed=True, count=self.count, send=self.send)
        self.send.assert_not_called()

    def test_temperature_zero_does_not_get_speed_pin(self):
        body = {**self.good, 'temperature': 0.0}
        with patch.object(prompt, 'SPEED_BODY_SHA', '0'*64):
            prompt.dispatch(body, speed=False, count=self.count, send=self.send)
        self.send.assert_called_once_with(prompt.canonical(body))

    def test_wrong_rendered_count_refused_separately(self):
        self.count.return_value = 154733
        with patch.object(prompt, 'SPEED_BODY_SHA', self.hash(self.good)), self.assertRaisesRegex(RuntimeError, 'REFUSE_RENDERED_TOKEN_COUNT'):
            prompt.dispatch(self.good, speed=True, count=self.count, send=self.send)
        self.count.assert_called_once_with(self.good)
        self.send.assert_not_called()

    def test_hashed_bytes_are_http_request_data(self):
        host = Mock(spec=w.Host)
        host.http = MagicMock()
        response = host.http.open.return_value.__enter__.return_value
        response.status, response.read.return_value = 200, b'{}'
        with patch.object(w.signal, 'signal'), patch.object(w.signal, 'setitimer'), \
             patch.object(prompt, 'SPEED_BODY_SHA', self.hash(self.good)):
            prompt.dispatch(self.good, speed=True, count=self.count,
                            send=lambda wire: w.Host.request(host, w.CHAT, wire))
        self.assertEqual(host.http.open.call_args.args[0].data, prompt.canonical(self.good))

HERE = Path(__file__).resolve().parent

class SevenArmAdmissionTests(unittest.TestCase):
    """Offline admission tests: no socket, port, process, GPU or network access."""

    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE, prefix='.admit-')
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.out = self.tmp / 'window'
        self.out.mkdir()
        self.key = 'ab' * 32
        self.commit = self.tmp / 'commitment'
        # The real anchor requires a root-owned commitment file. Offline tests supply the
        # verified value for the fixture path and delegate every other path to the real check,
        # so the ownership guard itself stays under test.
        anchor = patch.object(admission, 'commitment_digest',
                              return_value=hashlib.sha256(bytes.fromhex(self.key)).hexdigest())
        anchor.start()
        self.addCleanup(anchor.stop)
        self.pins = {name: hashlib.sha256(name.encode()).hexdigest() for name in admission.PINS}
        self.now = 1_000
        self.authorization = {'host': 'fixture-host', 'window': str(self.out),
                              'expires_unix': self.now + 100, 'pins': self.pins,
                              'arms': {name: {'release': True, 'engine_sha256': admission.ENGINE[name][0],
                                              'qualification_opens': 500, 'qualification_closes': 1200}
                                       for name in admission.BOUND}}

    def proof(self, name):
        number = name[:2]
        if number == '03':
            return {'atomics': 'not_allowed', 'table': None, 'atomics_evidence': '7' * 64,
                    'matched_default_profile': '8' * 64}
        if number == '06':
            return {'probe_tokens': 65, 'atomics': 'not_allowed', 'table': admission.TABLE_SHA,
                    'actual_T': 1, 'nearest_row': 2, 'solution': 3, 'request_digest': '7' * 64,
                    'dispatch_witness': '8' * 64, 'parity': '9' * 64, 'matched_03_control': 'a' * 64,
                    'request_bound_complete': True, 'accepted_down_dispatches': 1, 'fallbacks': 0,
                    'refusals': 0, 'default_bucket_hits': 0, 'table_misses': 0,
                    'unobservable_dispatches': 0}
        if number in ('08', '09'):
            return {'matched_swizzle_off_control': '7' * 64, 'parity': '8' * 64,
                    'serving_evidence': '9' * 64, 'swizzle_mode': 'on', 'lane_cell': '0',
                    'reduce12_mode': 'on' if number == '09' else 'off',
                    'off_on_cases_complete': True}
        if number == '10':
            return {'swizzle_off_evidence': '7' * 64, 'parity': '8' * 64,
                    'serving_evidence': '9' * 64, 'swizzle_mode': 'off', 'reduce12_mode': 'off',
                    'lane_cell': '1', 'off_on_cases_complete': True}
        return {'serving_candidate': admission.A0FE, 'accepted_device_gate': '7' * 64,
                'off_dispatch': '8' * 64, 'on_dispatch': '9' * 64, 'parity': 'a' * 64,
                'serving_evidence': 'b' * 64, 'off_on_cases_complete': True}

    def witness(self, name):
        """A well-formed request-1 per-query engagement witness for a swizzle arm."""
        row = {'requests': [1, 2, 3], 'served_path': 'per_query', 'declined_path': 'batched_slots',
               'swizzle_mode': 'on', 'lane_cell': '0'}
        if name[:2] == '09':
            row['reduce12_mode'] = 'on'
        return row

    def receipt(self, name, out=None):
        record = json.loads((admission.arm_dir(name) / f'{name}.record.json').read_bytes())
        peers = ('supervisor', 'launcher', 'engine', 'helper', 'server')
        receipt = {'live_evidence': True, 'release': False, 'arm': name, 'role': 'qualification',
                   'created_for_role': 'qualification', 'bindings_sha256': admission.bindings_pin(name),
                   'window': str(self.out if out is None else out), 'pins': dict(self.pins),
                   'started': 600, 'finished': 700,
                   'generation': 1,
                   'hashes': {'config': admission.ROLE_CONFIG_SHA[(name, 'qualification')],
                              'engine': admission.ENGINE[name][0], 'helper': admission.HELPER_SHA,
                              'server': admission.SERVER_SHA},
                   'processes': {peer: [10 + i, 100 + i] for i, peer in enumerate(peers)},
                   'logs': {log: f'fixture:{name}:{log}' for log in ('engine', 'helper', 'server', 'launcher')},
                   'receipt_path': record['roles']['qualification']['planned_outputs']['receipt'],
                   'proof': self.proof(name),
                   'drain': {'departed': True, 'lane_absent': True, 'quiet_from': 710, 'quiet_until': 730}}
        if name[:2] in admission.ENGAGEMENT_ARMS:
            receipt[admission.ENGAGEMENT_FIELD] = self.witness(name)
        return receipt

    def sign(self, record):
        return hmac.digest(bytes.fromhex(self.key),
                           admission.QUALIFICATION_DOMAIN + admission.canonical(record), 'sha256').hex()

    def write(self, name, record, out=None):
        path = (self.out if out is None else out) / 'qualification' / f'{name}.identity.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({'receipt': record, 'hmac_sha256': self.sign(record)}))
        return path

    def config_path(self, name):
        """Mirror the real coordinates: proven arms in arm_boot, held arms in their package."""
        suffix = '.graded.config.json' if name in admission.BOUND else '.config.json'
        base = w.ARM_RECORDS if name in admission.PROVEN else admission.arm_dir(name)
        return base / f'{name}{suffix}'

    def arms(self, names):
        return [w.Arm(self.config_path(name), admission.arm_dir(name) / f'{name}.record.json',
                      'a' * 64, Path('/fixture/strata'), admission.ENGINE[name][0], {},
                      ['/fixture/strata', '--serve'], self.tmp / f'{name}.log',
                      {'helper_sha256': admission.HELPER_SHA}, b'{}', 'd' * 64) for name in names]

    def admit(self, name, authorization=None):
        value = self.authorization if authorization is None else authorization
        return admission.admit(name, self.out, value, self.key, self.now, commitment_path=self.commit)

    def test_plan_lists_ten_arms_in_order_with_held_ones_named(self):
        args = w.parse(SAMPLE)
        args.arm = [(str(self.config_path(name)), admission.ENGINE[name][0])
                    for name in admission.ORDER]
        text = w.plan(args)
        positions = [text.index(f'{index:02d} Arm: {self.config_path(name)}')
                     for index, name in enumerate(admission.ORDER, 1)]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(text.count('Arm: '), 10)
        self.assertIn('Ten-arm binding order', text)
        for name in admission.BOUND:
            self.assertIn(f'{name}: QUALIFICATION REQUIRED', text)
        for name in admission.PROVEN:
            self.assertIn(f'{name}: NO QUALIFICATION REQUIRED', text)
        # The three valid contrasts are stated, and the invalid attribution is refused in words.
        self.assertIn('08 vs 01 isolates query swizzle', text)
        self.assertIn('09 vs 08 isolates reduce12', text)
        self.assertIn('10 vs 01 isolates lane-cell', text)
        self.assertIn('08 or 09 vs 10 is NOT a valid attribution', text)

    def test_plan_does_not_authorize_a_run(self):
        text = w.plan(w.parse(SAMPLE))
        self.assertIn('PLAN ONLY', text)
        self.assertNotIn('AUTHORIZED', text)
        self.assertNotIn('release=true', text)
        self.assertIs(admission.WORKLOAD['temperature'], 1)
        self.assertEqual(admission.WORKLOAD['retries'], 0)

    def test_proven_arms_admit_without_qualification_receipt(self):
        for name in admission.PROVEN:
            with self.subTest(arm=name):
                self.assertEqual(w.arm_source(self.config_path(name)), 'arm_boot')
                self.assertIn('NO QUALIFICATION REQUIRED', admission.static_status(name))
        self.assertEqual(w.admit_bound_arms(self.arms(admission.PROVEN), self.authorization, self.out), ({}, []))
        self.assertFalse((self.out / 'qualification').exists())

    def test_held_arms_refuse_without_receipt(self):
        for name in admission.BOUND:
            with self.subTest(arm=name):
                with self.assertRaises(admission.Refusal) as caught:
                    self.admit(name)
                self.assertEqual(caught.exception.code, admission.MISSING)
        for name in admission.BOUND:
            with self.subTest(arm=name):
                admitted, refusals = w.admit_bound_arms(self.arms([name]), self.authorization,
                                                        self.out, now=self.now)
                self.assertEqual(admitted, {})
                self.assertEqual([arm for arm, _ in refusals], [name])
                self.assertTrue(refusals[0][1].startswith('REFUSE_QUALIFICATION_MISSING'), refusals[0][1])

    def test_valid_receipt_admits_each_held_arm(self):
        for name in admission.BOUND:
            with self.subTest(arm=name):
                self.write(name, self.receipt(name))
                result = self.admit(name)
                self.assertEqual(result['status'], 'ADMITTED_WITH_QUALIFICATION')
                self.assertIs(result['release'], True)

    def test_arm_10_refuses_missing_stale_unsigned_and_hash_mismatched_receipts(self):
        name = '10_lane_cell_on'
        with self.assertRaises(admission.Refusal) as caught:
            self.admit(name)
        self.assertEqual(caught.exception.code, admission.MISSING)

        stale = self.receipt(name)
        stale['started'] = 100
        self.write(name, stale)
        with self.assertRaises(admission.Refusal) as caught:
            self.admit(name)
        self.assertEqual(caught.exception.code, admission.STALE)

        unsigned = self.receipt(name)
        path = self.out / 'qualification' / f'{name}.identity.json'
        path.write_text(json.dumps({'receipt': unsigned, 'hmac_sha256': 'f' * 64}))
        with self.assertRaises(admission.Refusal) as caught:
            self.admit(name)
        self.assertEqual(caught.exception.code, admission.UNSIGNED)

        mismatched = self.receipt(name)
        mismatched['hashes']['engine'] = '0' * 64
        self.write(name, mismatched)
        with self.assertRaises(admission.Refusal) as caught:
            self.admit(name)
        self.assertEqual(caught.exception.code, admission.HASH_MISMATCH)

        self.write(name, self.receipt(name))
        self.assertEqual(self.admit(name)['status'], 'ADMITTED_WITH_QUALIFICATION')

    def test_arm_10_needs_no_swizzle_engagement_witness(self):
        name = '10_lane_cell_on'
        record = self.receipt(name)
        self.assertNotIn(admission.ENGAGEMENT_FIELD, record)
        self.write(name, record)
        self.assertEqual(self.admit(name)['status'], 'ADMITTED_WITH_QUALIFICATION')

    def test_arm_10_refuses_a_receipt_that_does_not_show_lane_cell_on(self):
        """Arm 10 is the lane-cell arm: a receipt claiming lane-cell absent or 0 is refused."""
        name = '10_lane_cell_on'
        for lane_cell in ('0', '', None):
            with self.subTest(lane_cell=lane_cell):
                record = self.receipt(name)
                record['proof'].update({'lane_cell': lane_cell, 'swizzle_mode': 'off',
                                        'reduce12_mode': 'off'})
                self.write(name, record)
                with self.assertRaises(admission.Refusal) as caught:
                    self.admit(name)
                self.assertEqual(caught.exception.code, admission.UNSIGNED)
        record = self.receipt(name)
        record['proof'].pop('lane_cell')
        self.write(name, record)
        with self.assertRaises(admission.Refusal) as caught:
            self.admit(name)
        self.assertEqual(caught.exception.code, admission.UNSIGNED)

    def test_arm_10_refuses_a_receipt_that_shows_swizzle_or_reduce12_on(self):
        name = '10_lane_cell_on'
        for change in ({'swizzle_mode': 'on'}, {'reduce12_mode': 'on'}):
            with self.subTest(change=sorted(change)):
                record = self.receipt(name)
                record['proof'].update(change)
                self.write(name, record)
                with self.assertRaises(admission.Refusal) as caught:
                    self.admit(name)
                self.assertEqual(caught.exception.code, admission.UNSIGNED)

    def test_live_feature_proof_requires_lane_cell_on_and_swizzle_off(self):
        """The runner proves the switches on the live engine process, not just in the config."""
        name = '10_lane_cell_on'
        self.assertEqual(w.require_live_feature_env(name, {'STRATA_ATTN_LANECELL': '1'}),
                         {'STRATA_ATTN_LANECELL': '1', 'STRATA_GFX906_ATTN_QUERY_SWIZZLE': None,
                          'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE': None,
                          'STRATA_GFX906_ATTN_REDUCE12': None,
                          'STRATA_GFX906_ATTN_REDUCE12_TRACE': None})
        for lane_cell in (None, '0', ''):
            with self.subTest(lane_cell=lane_cell):
                env = {} if lane_cell is None else {'STRATA_ATTN_LANECELL': lane_cell}
                with self.assertRaisesRegex(RuntimeError, 'REFUSE_REGIME_DRIFT: live lane-cell'):
                    w.require_live_feature_env(name, env)
        for key in w.LIVE_FEATURE_OFF:
            with self.subTest(key=key):
                with self.assertRaisesRegex(RuntimeError, f'REFUSE_REGIME_DRIFT: live {key} is enabled'):
                    w.require_live_feature_env(name, {'STRATA_ATTN_LANECELL': '1', key: '1'})

    def test_live_feature_proof_holds_the_swizzle_arms_to_their_own_switches(self):
        """08 must show swizzle on with lane-cell 0, and every key it does not set stays off."""
        name = '08_query_swizzle'
        on = {'STRATA_ATTN_LANECELL': '0', 'STRATA_GFX906_ATTN_QUERY_SWIZZLE': '1',
              'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE': '1'}
        self.assertEqual(w.require_live_feature_env(name, dict(on))['STRATA_GFX906_ATTN_QUERY_SWIZZLE'], '1')
        for change in ({'STRATA_ATTN_LANECELL': '1'}, {'STRATA_GFX906_ATTN_QUERY_SWIZZLE': '0'},
                       {'STRATA_GFX906_ATTN_REDUCE12': '1'}):
            with self.subTest(change=sorted(change)):
                with self.assertRaisesRegex(RuntimeError, 'REFUSE_REGIME_DRIFT'):
                    w.require_live_feature_env(name, {**on, **change})
        # A proven arm sets none of these keys, so it is not subjected to the feature proof.
        self.assertEqual(w.require_live_feature_env('01_attention_all_off_control',
                                                    {'STRATA_ATTN_LANECELL': '1'}), {})

    def test_swizzle_arms_refuse_without_a_request_1_engagement_witness(self):
        for name, change in (
            ('08_query_swizzle', 'absent'),
            ('09_query_swizzle_reduce12', 'absent'),
            ('08_query_swizzle', 'late-only'),
            ('09_query_swizzle_reduce12', 'late-only'),
        ):
            with self.subTest(arm=name, change=change):
                record = self.receipt(name)
                if change == 'absent':
                    record.pop(admission.ENGAGEMENT_FIELD)
                else:
                    record[admission.ENGAGEMENT_FIELD]['requests'] = [2, 3]
                self.write(name, record)
                with self.assertRaises(admission.Refusal) as caught:
                    self.admit(name)
                self.assertEqual(caught.exception.code, admission.ENGAGEMENT)

    def test_swizzle_arms_refuse_an_ambiguous_or_wrong_mode_witness(self):
        name = '08_query_swizzle'
        for change in ({'requests': [1, 1, 2]},
                       {'served_path': 'batched_slots'},
                       {'declined_path': 'per_query'},
                       {'swizzle_mode': 'off'},
                       {'lane_cell': '1'}):
            with self.subTest(change=sorted(change)):
                record = self.receipt(name)
                record[admission.ENGAGEMENT_FIELD].update(change)
                self.write(name, record)
                with self.assertRaises(admission.Refusal) as caught:
                    self.admit(name)
                self.assertEqual(caught.exception.code, admission.ENGAGEMENT)

    def test_arm_09_witness_must_show_reduce12_engaged(self):
        name = '09_query_swizzle_reduce12'
        record = self.receipt(name)
        record[admission.ENGAGEMENT_FIELD]['reduce12_mode'] = 'off'
        self.write(name, record)
        with self.assertRaises(admission.Refusal) as caught:
            self.admit(name)
        self.assertEqual(caught.exception.code, admission.ENGAGEMENT)

    def test_proven_arm_admission_is_unchanged_by_the_extension(self):
        """Positive control: 01/02/04/05 stay admitted, with no receipt and no authorization."""
        self.assertEqual(list(admission.PROVEN),
                         ['01_attention_all_off_control', '02_selector_mode_zero_control',
                          '04_simt_mode_1', '05_simt_mode_2'])
        self.assertEqual(set(admission.PROVEN).intersection(admission.BOUND), set())
        arms = self.arms(admission.PROVEN)
        for arm in arms:
            self.assertEqual(w.arm_source(arm.path), 'arm_boot')
            self.assertEqual(w.arm_id(arm.path), w.arm_name(arm.path))
        # Without any authorization at all the proven arms still need no qualification.
        self.assertEqual(w.admit_bound_arms(arms, None, self.out, now=self.now), ({}, []))
        self.assertEqual(w.admit_bound_arms(arms, {}, self.out, now=self.now), ({}, []))
        self.assertFalse((self.out / 'qualification').exists())
        for name in admission.PROVEN:
            self.assertIn('NO QUALIFICATION REQUIRED', admission.static_status(name))
            with self.assertRaises(admission.Refusal) as caught:
                admission.admit(name, self.out, self.authorization, self.key, self.now,
                                commitment_path=self.commit)
            self.assertEqual(caught.exception.code, admission.DRIFT)

    def test_forged_receipt_refuses(self):
        record = self.receipt('03_down_projection_default_control')
        path = self.out / 'qualification' / '03_down_projection_default_control.identity.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({'receipt': record, 'hmac_sha256': 'f' * 64}))
        with self.assertRaises(admission.Refusal) as caught:
            self.admit('03_down_projection_default_control')
        self.assertEqual(caught.exception.code, admission.UNSIGNED)

    def test_receipt_signed_by_another_key_refuses(self):
        record = self.receipt('06_down_projection_table_on')
        other = hmac.digest(bytes.fromhex('cd' * 32),
                            admission.QUALIFICATION_DOMAIN + admission.canonical(record), 'sha256').hex()
        path = self.out / 'qualification' / '06_down_projection_table_on.identity.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({'receipt': record, 'hmac_sha256': other}))
        with self.assertRaises(admission.Refusal) as caught:
            self.admit('06_down_projection_table_on')
        self.assertEqual(caught.exception.code, admission.UNSIGNED)

    def test_commitment_requires_a_root_owned_file(self):
        # Calls the real ownership guard directly; only commitment_digest is a test seam.
        other = self.tmp / 'other-commitment'
        other.write_text(hashlib.sha256(bytes.fromhex(self.key)).hexdigest() + '\n')
        if os.geteuid() == 0:
            self.assertEqual(admission.key_commitment(other),
                             hashlib.sha256(bytes.fromhex(self.key)).hexdigest())
        else:
            with self.assertRaises(admission.Refusal) as caught:
                admission.key_commitment(other)
            self.assertEqual(caught.exception.code, admission.UNSIGNED)
        with self.assertRaises(admission.Refusal) as caught:
            admission.key_commitment(self.tmp / 'absent')
        self.assertEqual(caught.exception.code, admission.UNSIGNED)

    def test_missing_key_refuses(self):
        self.write('07_wave64', self.receipt('07_wave64'))
        with self.assertRaises(admission.Refusal) as caught:
            admission.admit('07_wave64', self.out, self.authorization, '', self.now,
                            commitment_path=self.commit)
        self.assertEqual(caught.exception.code, admission.UNSIGNED)

    def test_stale_receipt_refuses(self):
        record = self.receipt('03_down_projection_default_control')
        record['started'] = 100
        self.write('03_down_projection_default_control', record)
        with self.assertRaises(admission.Refusal) as caught:
            self.admit('03_down_projection_default_control')
        self.assertEqual(caught.exception.code, admission.STALE)

    def test_receipt_from_another_window_refuses(self):
        record = self.receipt('03_down_projection_default_control')
        record['window'] = str(self.tmp / 'another')
        self.write('03_down_projection_default_control', record)
        with self.assertRaises(admission.Refusal) as caught:
            self.admit('03_down_projection_default_control')
        self.assertEqual(caught.exception.code, admission.STALE)

    def test_short_drain_refuses(self):
        record = self.receipt('03_down_projection_default_control')
        record['drain']['quiet_until'] = record['drain']['quiet_from'] + 19
        self.write('03_down_projection_default_control', record)
        with self.assertRaises(admission.Refusal) as caught:
            self.admit('03_down_projection_default_control')
        self.assertEqual(caught.exception.code, admission.STALE)

    def test_receipt_generation_must_be_first_boot(self):
        record = self.receipt('03_down_projection_default_control')
        record['generation'] = 2
        self.write('03_down_projection_default_control', record)
        with self.assertRaises(admission.Refusal) as caught:
            self.admit('03_down_projection_default_control')
        self.assertEqual(caught.exception.code, admission.STALE)

    def test_held_arm_path_must_be_the_accepted_graded_config(self):
        for name in admission.BOUND:
            with self.subTest(arm=name):
                with self.assertRaisesRegex(RuntimeError, 'UNPROVEN_ARM_BOOT_BINDING'):
                    w.arm_id(admission.BINDINGS / f'{name}.config.json')
                with self.assertRaisesRegex(RuntimeError, 'UNPROVEN_ARM_BOOT_BINDING'):
                    w.arm_id(w.ARM_RECORDS / f'{name}.config.json')
                self.assertEqual(w.arm_id(self.config_path(name)), name)

    def test_held_arm_loader_refuses_an_unheld_record(self):
        name = admission.BOUND[0]
        record = json.loads((admission.BINDINGS / f'{name}.record.json').read_bytes())
        for change in ({'release': True}, {'executed': True}, {'status': 'BOOTABLE'},
                       {'qualification_required': False}):
            with self.subTest(change=sorted(change)):
                with patch.object(w, 'binding_record', return_value={**record, **change}):
                    with self.assertRaisesRegex(RuntimeError, 'UNPROVEN_ARM_BOOT_BINDING'):
                        w.load_binding_arm(self.config_path(name), admission.ENGINE[name][0],
                                           self.tmp / 'engine.log')

    def test_check_receipt_requires_a_receipt_object(self):
        with self.assertRaises(admission.Refusal) as caught:
            admission.check_receipt(None, admission.BOUND[0], self.out, self.pins, 500, 1200, self.now)
        self.assertEqual(caught.exception.code, admission.MISSING)

    def test_hash_mismatched_receipt_refuses(self):
        record = self.receipt('06_down_projection_table_on')
        record['hashes']['engine'] = '0' * 64
        self.write('06_down_projection_table_on', record)
        with self.assertRaises(admission.Refusal) as caught:
            self.admit('06_down_projection_table_on')
        self.assertEqual(caught.exception.code, admission.HASH_MISMATCH)

    def test_wrong_bindings_receipt_refuses(self):
        record = self.receipt('07_wave64')
        record['bindings_sha256'] = '0' * 64
        self.write('07_wave64', record)
        with self.assertRaises(admission.Refusal) as caught:
            self.admit('07_wave64')
        self.assertEqual(caught.exception.code, admission.HASH_MISMATCH)

    def test_incomplete_qualification_proof_refuses(self):
        for name, change in (('06_down_projection_table_on', {'probe_tokens': 66}),
                             ('06_down_projection_table_on', {'default_bucket_hits': 1}),
                             ('07_wave64', {'off_on_cases_complete': False})):
            with self.subTest(change=change):
                record = self.receipt(name)
                record['proof'].update(change)
                self.write(name, record)
                with self.assertRaises(admission.Refusal) as caught:
                    self.admit(name)
                self.assertEqual(caught.exception.code, admission.UNSIGNED)

    def test_receipt_without_authorization_refuses(self):
        self.write('03_down_projection_default_control', self.receipt('03_down_projection_default_control'))
        with self.assertRaises(admission.Refusal) as caught:
            admission.admit('03_down_projection_default_control', self.out, None, self.key, self.now,
                            commitment_path=self.commit)
        self.assertEqual(caught.exception.code, admission.RELEASE)

    def test_authorization_must_name_the_arm_and_engine(self):
        self.write('03_down_projection_default_control', self.receipt('03_down_projection_default_control'))
        engine = admission.ENGINE['03_down_projection_default_control'][0]
        for change in ({'arms': {}},
                       {'arms': {'03_down_projection_default_control':
                                 {'release': False, 'engine_sha256': engine}}},
                       {'arms': {'03_down_projection_default_control':
                                 {'release': True, 'engine_sha256': '0' * 64}}},
                       {'expires_unix': 1}, {'window': '/elsewhere'}, {'pins': {}}):
            with self.subTest(change=sorted(change)):
                with self.assertRaises(admission.Refusal) as caught:
                    self.admit('03_down_projection_default_control', {**self.authorization, **change})
                self.assertEqual(caught.exception.code, admission.RELEASE)

    def test_binding_plan_must_stay_held(self):
        rows = dict(admission.verify_bindings())
        plan = json.loads(rows['binding_plan.json'])
        for change in ({'release': True}, {'executed': True}):
            with self.subTest(change=sorted(change)):
                altered = dict(rows)
                altered['binding_plan.json'] = json.dumps({**plan, **change}).encode()
                with patch.object(admission, 'verify_manifest', return_value=altered):
                    with self.assertRaises(admission.Refusal) as caught:
                        admission.verify_bindings(self.tmp)
                self.assertEqual(caught.exception.code, admission.DRIFT)

    def test_binding_drift_refuses(self):
        for pin in (admission.BINDINGS_PIN, admission.MATRIX_PIN):
            with self.subTest(pin=pin[:8]):
                with self.assertRaises(admission.Refusal) as caught:
                    admission.verify_manifest(self.tmp, pin, {'missing.txt'})
                self.assertEqual(caught.exception.code, admission.DRIFT)

    def test_altered_bindings_file_refuses(self):
        copy = self.tmp / 'bindings'
        copy.mkdir()
        for entry in admission.bindings_files():
            (copy / entry).write_bytes((admission.BINDINGS / entry).read_bytes())
        (copy / 'SHA256SUMS').write_bytes((admission.BINDINGS / 'SHA256SUMS').read_bytes())
        with self.assertRaises(admission.Refusal) as caught:
            admission.verify_manifest(copy, 'f' * 64, admission.bindings_files())
        self.assertEqual(caught.exception.code, admission.DRIFT)
        target = copy / 'binding_plan.json'
        target.write_bytes(target.read_bytes().replace(b'"release": false', b'"release": true', 1))
        with self.assertRaises(admission.Refusal) as caught:
            admission.verify_bindings(copy)
        self.assertEqual(caught.exception.code, admission.DRIFT)

    def test_regime_constants_unchanged(self):
        source = (HERE / 'window_runner.py').read_text()
        self.assertIn("START_RETRIES = '0'", source)
        self.assertIn("'--loop-passes', '2'", source)
        self.assertIn("'--prompt-cache', '0'", source)
        self.assertIn("'--conversation-cache-mib', '0'", source)
        self.assertEqual(w.START_RETRIES, '0')
        self.assertEqual(leg.LEG_NAMES,
                         ('warmup', 'warm_repeat_1', 'warm_repeat_2', 'warm_repeat_3', 'warm_repeat_4'))
        self.assertEqual(admission.WORKLOAD['graded_legs'], list(leg.LEG_NAMES))
        self.assertIs(admission.WORKLOAD['warmup_is_graded'], True)
        self.assertIs(admission.WORKLOAD['helper'], True)
        self.assertEqual(admission.WORKLOAD['loop_passes'], 2)
        self.assertEqual(admission.WORKLOAD['prompt_cache'], 0)
        self.assertEqual(admission.WORKLOAD['conversation_cache_mib'], 0)
        self.assertEqual(admission.WORKLOAD['retries'], 0)
        self.assertEqual(admission.WORKLOAD['rendered_prompt_tokens'], 154734)
        self.assertEqual(admission.WORKLOAD['memory'],
                         ['per-card VRAM', 'peak host RSS', 'minimum MemAvailable', 'peak swap'])
        self.assertEqual(admission.WORKLOAD['messages_sha256'], prompt.MESSAGES_SHA)
        self.assertEqual(admission.WORKLOAD['speed_body_sha256'], prompt.SPEED_BODY_SHA)
        self.assertEqual(prompt.RENDERED_TOKENS, 154734)
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_LEG_TEMPERATURE'):
            leg.claim_leg('warmup', set(), {'temperature': 0.0})
        self.assertNotIn('WINDOW_SECONDS', source)
        self.assertNotIn('NO_NEW_LEG_SECONDS', source)
        self.assertNotIn('REFUSE_WINDOW_TIMING', source)

    def test_finite_operation_timeouts_retained(self):
        source = (HERE / 'window_runner.py').read_text()
        self.assertIn('timeout=1800', source)
        self.assertIn('time.monotonic() + 900', source)
        self.assertIn('timeout=120', source)

    def test_stop_marker_and_cancel_still_prevent_a_stop(self):
        real_mkdir = Path.mkdir

        def tolerant(directory, *args, **kwargs):
            try:
                return real_mkdir(directory, *args, **kwargs)
            except FileExistsError:
                return None

        for marker, cancelled in (('STOP file', False), ('cancel flag', True)):
            with self.subTest(marker=marker):
                args = w.parse(SAMPLE)
                args.out = self.tmp / f'results-{marker.replace(" ", "-")}'
                if marker == 'STOP file':
                    # A STOP marker is honoured before the output shape is judged.
                    args.out.mkdir()
                    (args.out / 'STOP').touch()
                host = Mock(spec=w.Host)
                host.out = args.out
                host.cancelled = cancelled
                host.preflight.return_value = [self.arms(admission.PROVEN)[0]]
                host.trial_lane_absence.return_value = {}
                host.live_production.return_value = {'state': {}, 'live': (1, '2', []),
                                                     'rows': [], 'history': b''}
                host.prepare_restore.return_value = {}
                with patch.object(Path, 'mkdir', tolerant):
                    with self.assertRaisesRegex(RuntimeError, 'cancelled before stop'):
                        w.execute_window(host, args)
                host.stop_once.assert_not_called()
                host.restore.assert_not_called()

    def test_held_arm_refusal_keeps_proven_arms_admitted(self):
        names = list(admission.PROVEN) + [admission.BOUND[0]]
        admitted, refusals = w.admit_bound_arms(self.arms(names), self.authorization, self.out,
                                                now=self.now)
        self.assertEqual(admitted, {})
        self.assertEqual([arm for arm, _ in refusals], [admission.BOUND[0]])
        self.assertTrue(refusals[0][1].startswith('REFUSE_QUALIFICATION_MISSING'))
        for name in admission.PROVEN:
            self.assertNotIn(name, {arm for arm, _ in refusals})
            self.assertIn('NO QUALIFICATION REQUIRED', admission.static_status(name))

    def test_all_held_request_removes_only_held_arms(self):
        args = w.parse(SAMPLE)
        args.out = self.tmp / 'results-all'
        host = Mock(spec=w.Host)
        host.out = args.out
        host.cancelled = False
        host.preflight.return_value = self.arms([admission.PROVEN[0], admission.BOUND[0]])
        host.trial_lane_absence.return_value = {}
        host.prepare_benchmark.side_effect = RuntimeError('REFUSE_BENCHMARK_INIT: fixture stop point')
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_BENCHMARK_INIT'):
            w.execute_window(host, args)
        self.assertEqual([arm for arm, _ in host.arm_refusals], [admission.BOUND[0]])
        host.stop_once.assert_not_called()

    def test_only_held_arms_request_refuses_the_window(self):
        args = w.parse(SAMPLE)
        args.out = self.tmp / 'results-held-only'
        host = Mock(spec=w.Host)
        host.out = args.out
        host.cancelled = False
        host.preflight.return_value = self.arms(list(admission.BOUND))
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_ALL_REQUESTED_ARMS_HELD'):
            w.execute_window(host, args)
        host.stop_once.assert_not_called()
        host.launch.assert_not_called()
        self.assertFalse(args.out.exists())

    def test_held_arm_refuses_before_any_stop(self):
        args = w.parse(SAMPLE)
        args.out = self.out / 'results'
        host = Mock(spec=w.Host)
        host.out = args.out
        host.cancelled = False
        host.preflight.return_value = self.arms(['03_down_projection_default_control'])
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_RELEASE_NOT_AUTHORIZED'):
            w.execute_window(host, args)
        host.stop_once.assert_not_called()
        host.launch.assert_not_called()
        self.assertFalse(args.out.exists())

    def test_arm_authorization_file_is_required_and_owner_controlled(self):
        args = w.parse(SAMPLE)
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_RELEASE_NOT_AUTHORIZED'):
            w.read_arm_authorization(args)
        args.arm_authorization = self.tmp / 'missing.json'
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_RELEASE_NOT_AUTHORIZED'):
            w.read_arm_authorization(args)
        args.arm_authorization = self.tmp / 'authorization.json'
        args.arm_authorization.write_text(json.dumps(self.authorization))
        args.arm_authorization.chmod(0o600)
        self.assertEqual(w.read_arm_authorization(args), self.authorization)
        args.arm_authorization.chmod(0o666)
        with self.assertRaisesRegex(RuntimeError, 'owner-controlled regular file'):
            w.read_arm_authorization(args)

    def seeded(self, *extra, qualification=True):
        """A pre-seeded window output: mode 0o700, holding only a qualification directory."""
        self.seeded_count = getattr(self, 'seeded_count', 0) + 1
        out = self.tmp / f'seeded-{self.seeded_count}'
        out.mkdir(mode=0o700)
        if qualification:
            (out / 'qualification').mkdir(mode=0o700)
        for name in extra:
            (out / name).write_text('{}')
        return out

    def live_receipt(self, name, out):
        """A receipt and matching authorization dated against the real clock."""
        now = int(w.time.time())
        record = self.receipt(name, out=out)
        record.update({'started': now - 100, 'finished': now - 50})
        record['drain'].update({'quiet_from': now - 40, 'quiet_until': now - 20,
                                'departed': True, 'lane_absent': True})
        authorization = json.loads(json.dumps(self.authorization))
        authorization.update({'window': str(out), 'expires_unix': now + 600})
        authorization['arms'][name].update({'qualification_opens': now - 200,
                                            'qualification_closes': now + 300})
        return record, authorization

    def execute(self, out, arms, **stubs):
        """Run execute_window with a mocked host, as the rest of this file does."""
        args = w.parse(SAMPLE)
        args.out = out
        args.arm = [(str(arm.path), arm.engine_sha) for arm in arms]
        host = Mock(spec=w.Host)
        host.out = out
        host.cancelled = False
        host.stop_used = False
        host.preflight.return_value = arms
        host.trial_lane_absence.return_value = {}
        host.live_production.return_value = {'state': {}, 'live': (1, '2', []), 'rows': [],
                                             'history': b'gen 1\n'}
        host.prepare_restore.return_value = {}
        for method, value in stubs.items():
            setattr(host, method, value)
        return args, host

    def test_held_arm_with_receipt_in_a_seeded_output_is_admitted_and_launched(self):
        """The blocker: admission needs receipts inside an output that must not pre-exist."""
        name = '10_lane_cell_on'
        out = self.seeded()
        record, authorization = self.live_receipt(name, out)
        self.write(name, record, out=out)
        args, host = self.execute(out, self.arms([name]))
        args.arm_authorization = self.tmp / f'{name}-authorization.json'
        args.arm_authorization.write_text(json.dumps(authorization))
        args.arm_authorization.chmod(0o600)

        def identity(arm, output, process, state):
            value = {'state': {'generation': 1}, 'boot_logs': {'engine': 'fixture'},
                     'config_sha256': arm.sha, 'engine_sha256': arm.engine_sha,
                     'peers': {'server': {'pid': 300}}, 'supervisor': {}, 'scripts': {},
                     'process_files': {}, 'peer_argv': dict.fromkeys(('engine', 'server', 'helper'),
                                                                   ['fake']),
                     'listener': {'pid': 300}}
            w.write_json(output / 'arm-identity.json', value)
            return value

        host.launch.return_value = Mock(pid=300)
        host.ready.return_value = {'state': {'generation': 1}}
        host.identity.side_effect = identity
        with patch.object(w, 'process_file_identities', return_value={}), \
             patch.object(w, 'verify_log_slices'), \
             patch.dict(os.environ, {admission.QUALIFICATION_KEY_ENV: self.key}):
            self.assertEqual(w.execute_window(host, args), 0)
        host.launch.assert_called_once()
        host.stop_once.assert_called_once()
        recorded = json.loads((out / 'arm-admission.json').read_text())
        self.assertIn(name, recorded['admitted'])
        self.assertEqual(recorded['admitted'][name]['status'], 'ADMITTED_WITH_QUALIFICATION')
        self.assertEqual(recorded['refusals'], [])
        self.assertIs(recorded['authorization_supplied'], True)

    def test_pre_seeded_output_with_any_extra_entry_is_refused_without_a_stop(self):
        proven = self.arms(admission.PROVEN)[0]
        for extra in ('notes.txt', 'restore-launch.log'):
            with self.subTest(extra=extra):
                out = self.seeded(extra)
                (out / 'qualification' / 'unused.identity.json').write_text('{}')
                args, host = self.execute(out, [proven])
                with self.assertRaisesRegex(RuntimeError, 'output must be either absent'):
                    w.execute_window(host, args)
                host.stop_once.assert_not_called()
                host.launch.assert_not_called()

    def test_symlinked_output_qualification_or_receipt_is_refused(self):
        proven = self.arms(admission.PROVEN)[0]
        real = self.tmp / 'real-directory'
        real.mkdir()
        results = {}
        out = self.tmp / 'symlinked-output'
        out.symlink_to(real)
        results['output'] = out
        out = self.seeded(qualification=False)
        (out / 'qualification').symlink_to(real)
        results['qualification'] = out
        out = self.seeded()
        target = self.tmp / 'real-receipt.json'
        target.write_text('{}')
        (out / 'qualification' / '03.identity.json').symlink_to(target)
        results['receipt'] = out
        for shape, path in results.items():
            with self.subTest(shape=shape):
                args, host = self.execute(path, [proven])
                with self.assertRaisesRegex(RuntimeError, 'output must be either absent'):
                    w.execute_window(host, args)
                host.stop_once.assert_not_called()

    def test_a_second_run_into_the_same_output_refuses(self):
        proven = self.arms(admission.PROVEN)[0]
        out = self.tmp / 'repeated-output'
        args, host = self.execute(out, [proven])
        host.prepare_benchmark.side_effect = RuntimeError('REFUSE_BENCHMARK_INIT: fixture stop point')
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_BENCHMARK_INIT'):
            w.execute_window(host, args)
        self.assertTrue((out / 'restore-launch.log').is_file())
        args, second = self.execute(out, [proven])
        with self.assertRaisesRegex(RuntimeError, 'output must be either absent'):
            w.execute_window(second, args)
        second.stop_once.assert_not_called()
        second.launch.assert_not_called()

    def test_seeded_output_must_be_0700_and_hold_a_regular_receipt(self):
        """Mode, an empty qualification directory, and extra nesting are all refused."""
        proven = self.arms(admission.PROVEN)[0]
        shapes = {}
        # The two mode shapes carry a real receipt, so only the mode check can refuse them.
        out = self.seeded()
        (out / 'qualification' / '03.identity.json').write_text('{}')
        out.chmod(0o755)
        shapes['output not 0700'] = out
        out = self.seeded()
        (out / 'qualification' / '03.identity.json').write_text('{}')
        (out / 'qualification').chmod(0o755)
        shapes['qualification not 0700'] = out
        out = self.seeded()
        shapes['empty qualification'] = out
        out = self.seeded()
        (out / 'qualification' / 'nested').mkdir()
        shapes['extra nesting'] = out
        for shape, path in shapes.items():
            with self.subTest(shape=shape):
                args, host = self.execute(path, [proven])
                with self.assertRaisesRegex(RuntimeError,
                                            'real directory with mode 0o700|output must be either absent'):
                    w.execute_window(host, args)
                host.stop_once.assert_not_called()
                host.launch.assert_not_called()

    def test_dependent_arms_are_refused_before_any_stop(self):
        for order in (('09_query_swizzle_reduce12',), ('09_query_swizzle_reduce12', '08_query_swizzle'),
                      ('06_down_projection_table_on',)):
            with self.subTest(order=order):
                arms = self.arms(order)
                args, host = self.execute(self.tmp / f'dependency-{len(order)}-{order[0][:2]}', arms)
                with self.assertRaisesRegex(RuntimeError, 'REFUSE_ARM_DEPENDENCY_ORDER'):
                    w.execute_window(host, args)
                host.preflight.assert_not_called()
                host.stop_once.assert_not_called()
                host.launch.assert_not_called()
                self.assertFalse(args.out.exists())
        args, host = self.execute(self.tmp / 'dependency-06-first',
                                  self.arms(['06_down_projection_table_on']))
        with self.assertRaisesRegex(RuntimeError, 'requires 03_down_projection_default_control earlier'):
            w.execute_window(host, args)

    def test_proven_arm_order_is_still_accepted(self):
        arms = self.arms(admission.PROVEN)
        args, host = self.execute(self.tmp / 'proven-order', arms)
        host.prepare_benchmark.side_effect = RuntimeError('REFUSE_BENCHMARK_INIT: fixture stop point')
        with self.assertRaisesRegex(RuntimeError, 'REFUSE_BENCHMARK_INIT'):
            w.execute_window(host, args)
        host.preflight.assert_called_once()
        self.assertEqual([arm_name for arm_name in (a.path.name for a in arms)],
                         ['01_attention_all_off_control.config.json',
                          '02_selector_mode_zero_control.config.json',
                          '04_simt_mode_1.config.json', '05_simt_mode_2.config.json'])

    def test_engagement_spec_names_only_the_swizzle_arms(self):
        """Arm 10 proves the opposite case, so it can never produce a swizzle witness."""
        self.assertEqual(admission.ENGAGEMENT_SPEC['arms'], list(admission.ENGAGEMENT_ARMS))
        self.assertEqual(admission.ENGAGEMENT_SPEC['arms'], ['08', '09'])
        self.assertNotIn('10', admission.ENGAGEMENT_SPEC['arms'])
        self.assertEqual(admission.ENGAGEMENT_SPEC['field'], admission.ENGAGEMENT_FIELD)
        self.assertEqual(admission.ENGAGEMENT_SPEC['path'], admission.ENGAGEMENT_SERVED)
        self.assertEqual(admission.ENGAGEMENT_SPEC['declined'], admission.ENGAGEMENT_DECLINED)


if __name__ == '__main__':
    if sys.argv[1:] == ['--collect-only']:
        for suite in unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]):
            for test in suite:
                print(test.id())
    elif sys.argv[1:] == ['--sample-plan']:
        print(w.plan(w.parse(SAMPLE)))
    else:
        unittest.main(verbosity=2)
