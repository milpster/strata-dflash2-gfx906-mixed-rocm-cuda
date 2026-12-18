import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import linux_transport as host
import live_harness as live
from route_adapter import BootRoute, ENGINE, ENGINE_SHA, HOST, LAUNCHER, LAUNCHER_SHA, PORT, Refusal, digest


class LiveRouteTest(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory(prefix='offline_', dir=live.HERE)))
        self.port = live.load_port()
        self.baseline = self.port.load_pinned(self.port.BASELINE, self.port.BASELINE_SHA, 'test_baseline')
        self.archived = json.loads((self.baseline.OUT / self.port.ARCHIVED_CONFIG).read_bytes())
        self.owner = {name: Mock(side_effect=AssertionError(name)) for name in self.port.LIFECYCLE}
        original_run = subprocess.run

        def git_show_only(argv, **kw):
            self.assertEqual(argv[:2], ['git', 'show'])
            return original_run(argv, **kw)

        self.enterContext(patch.object(subprocess, 'run', side_effect=git_show_only))
        original_popen = subprocess.Popen
        self.spawn = self.enterContext(patch.object(host.subprocess, 'Popen', side_effect=self.only_git(original_popen)))
        self.send_signal = self.enterContext(patch.object(host.signal, 'pidfd_send_signal',
                                                          side_effect=AssertionError('live signal')))
        self.http = self.enterContext(patch.object(live.http.client, 'HTTPConnection',
                                                   side_effect=AssertionError('live HTTP')))
        self.processes = self.enterContext(patch.object(host, 'processes', return_value={}))
        self.listeners = self.enterContext(patch.object(host, 'listeners', return_value={}))
        self.enterContext(patch.object(host, 'PRODUCTION_RUN', self.folder))

    def only_git(self, popen):
        def start(argv, *args, **kw):
            self.assertEqual(argv[:2], ['git', 'show'])
            return popen(argv, *args, **kw)
        return start

    def config(self, mode='1'):
        return self.port.configure(self.archived, self.archived, mode, self.archived['log'])

    def route(self, cfg=None, **changes):
        path = self.folder / 'boot.json'
        raw = json.dumps(self.config() if cfg is None else cfg).encode()
        path.write_bytes(raw)
        return BootRoute(**(dict(exe=ENGINE, engine_sha256=ENGINE_SHA, config=path, config_sha256=digest(raw),
                                 launcher=LAUNCHER, host=HOST, port=PORT) | changes))

    def run_arm(self, route, **kw):
        return live.run_arm(route=route, mode='1', output_name='offline_fenced_out', **(self.owner | kw))

    def assert_refuses(self, code, action):
        with self.assertRaises(Refusal) as raised:
            action()
        self.assertEqual(raised.exception.code, code)

    def assert_no_action(self):
        for op in (*self.owner.values(), self.spawn, self.send_signal, self.http):
            op.assert_not_called()

    def fake_disk_pins(self):
        self.enterContext(patch('route_adapter.file_sha', side_effect=lambda path, _: {ENGINE: ENGINE_SHA, LAUNCHER: LAUNCHER_SHA}[path]))

    def test_wrong_declared_engine_digest_refuses_before_any_arm_action(self):
        self.fake_disk_pins()
        route = self.route(engine_sha256='0' * 64)
        self.assert_refuses('route_engine_digest', lambda: self.run_arm(route))
        self.listeners.assert_not_called()
        self.assert_no_action()

    def test_wrong_engine_bytes_refuse_before_any_arm_action(self):
        route = self.route()
        with patch('route_adapter.file_sha', return_value='0' * 64):
            self.assert_refuses('route_engine_digest', lambda: self.run_arm(route))
        self.assert_no_action()

    def test_wrong_port_in_route_or_json_refuses_before_any_arm_action(self):
        self.fake_disk_pins()
        for route in (self.route(port=8019), self.route(self.config() | {'port': 8019})):
            self.assert_refuses('route_endpoint', lambda: self.run_arm(route))
        self.assert_no_action()

    def test_missing_explicit_cache_off_refuses_before_any_arm_action(self):
        self.fake_disk_pins()
        cfg = self.config()
        i = cfg['args'].index('--conversation-cache-mib')
        del cfg['args'][i:i + 2]
        self.assert_refuses('arm_caches_not_disabled', lambda: self.run_arm(self.route(cfg)))
        self.assert_no_action()

    def test_listener_refuses_before_even_owner_stop_or_signal(self):
        self.fake_disk_pins()
        self.listeners.return_value = {'15': ('tcp', '0100007F')}
        with patch.object(live.Callbacks, 'bind', side_effect=AssertionError('arm entered')):
            self.assert_refuses('production_live', lambda: self.run_arm(self.route()))
        self.assert_no_action()

    def test_prod_engine_or_supervisor_refuses_without_listener(self):
        self.fake_disk_pins()
        for process in (host.Process(1, 0, 7, 'strata', (str(ENGINE),)),
                        host.Process(1, 0, 7, 'python', ('python', '/x/pair_supervisor.py', 'run'))):
            self.processes.return_value = {1: process}
            with patch.object(live.Callbacks, 'bind', side_effect=AssertionError('arm entered')):
                self.assert_refuses('production_live', lambda: self.run_arm(self.route()))
        self.assert_no_action()

    def callbacks(self, cfg=None):
        cfg = self.config() if cfg is None else cfg
        runner = SimpleNamespace(HELPER=self.folder / 'helper')
        return live.Callbacks(self.route(cfg), live.read_profile('1'), cfg, self.archived,
                              self.port, self.baseline, runner, self.folder, self.owner)

    def test_race_at_standalone_boundary_does_not_call_owner_restore(self):
        bound = self.callbacks()
        self.listeners.return_value = {'15': ('tcp', '0100007F')}
        guard = self.port.load_pinned(self.baseline.GUARD, self.baseline.GUARD_SHA, 'test_guard')
        self.assert_refuses('production_live', lambda: guard.run_with_stop_recovery(
            standalone_stop=bound.standalone_stop, independent_quiet=bound.independent_quiet,
            invoke_runner=Mock(side_effect=AssertionError('entered runner')), checked_restore=bound.checked_restore))
        self.assert_no_action()

    def test_final_boot_boundary_rechecks_prod_before_spawn(self):
        self.listeners.return_value = {'15': ('tcp', '0100007F')}
        launch = host.OwnedLaunch()
        with patch.object(host.os, 'pidfd_open', return_value=11), patch.object(host.os, 'close'):
            self.assert_refuses('production_live', lambda: launch.start(self.route(), {}, self.folder / 'boot.log'))
        self.assert_no_action()

    def test_production_state_owned_refuses_before_lifecycle_entry_or_spawn(self):
        self.fake_disk_pins()
        route = self.route()
        bound = self.callbacks()
        guard = self.port.load_pinned(self.baseline.GUARD, self.baseline.GUARD_SHA, 'test_guard')
        for name in ('prod-swift15-f16kv-mixed-supervisor.json', 'mixed-supervisor.lock',
                     'prod-iq3xxs-ud-mixed.sock', 'prod-iq3xxs-ud-mixed2.sock'):
            with self.subTest(resource=name):
                resource = self.folder / name
                if name.endswith('.sock'):
                    resource.symlink_to(self.folder / 'absent')
                else:
                    resource.touch()
                try:
                    with patch.object(live.Callbacks, 'bind', side_effect=AssertionError('arm entered')):
                        self.assert_refuses('production_state_owned', lambda: self.run_arm(route))
                    self.assert_refuses('production_state_owned', lambda: guard.run_with_stop_recovery(
                        standalone_stop=bound.standalone_stop, independent_quiet=bound.independent_quiet,
                        invoke_runner=Mock(side_effect=AssertionError('entered runner')),
                        checked_restore=bound.checked_restore))
                    launch = host.OwnedLaunch()
                    with patch.object(host.os, 'pidfd_open', return_value=11), patch.object(host.os, 'close'):
                        self.assert_refuses('production_state_owned', lambda: launch.start(
                            route, {}, self.folder / f'{name}.boot.log'))
                finally:
                    resource.unlink()
        self.assert_no_action()

    def test_teardown_timeout_does_not_signal_twice(self):
        launch = host.OwnedLaunch()
        launch.pidfd = 11
        launch.child = Mock()
        launch.child.poll.return_value = None
        launch.child.wait.side_effect = subprocess.TimeoutExpired('mock', 60)
        self.send_signal.side_effect = None
        for _ in range(2):
            self.assert_refuses('arm_teardown_unverified', launch.close)
        self.send_signal.assert_called_once_with(11, host.signal.SIGTERM)

    def test_no_second_mode_selection_or_launch_even_after_failed_boot(self):
        self.fake_disk_pins()
        bound = self.callbacks()
        bound.adir.mkdir()
        (bound.adir / 'window-config.json').write_text(json.dumps(bound.cfg | {'log': str(bound.adir / 'logs/engine.log')}))
        with patch.object(live, 'file_sha', return_value=live.SERVER_SHA), \
             patch.object(bound.launch, 'start', side_effect=RuntimeError('synthetic launch failure')) as start:
            with self.assertRaisesRegex(RuntimeError, 'synthetic launch failure'):
                bound.select_mode(bound.adir, self.port.ARM)
            self.assert_refuses('arm_mode_already_selected', lambda: bound.select_mode(bound.adir, self.port.ARM))
            start.assert_called_once()
            self.assertEqual(json.loads((bound.adir / 'launch-config.json').read_bytes())['env']['STRATA_SELECT_SIMT'], '1')
        self.assert_no_action()

    def test_child_reporting_wrong_mode_refuses_before_requests(self):
        bound = self.callbacks()
        with patch.object(bound, 'select_mode'), patch.object(bound, 'wait_health', return_value=(True, 'ok')), \
             patch.object(bound, 'engine_pid', return_value=9), patch.object(bound, 'proc_sha_and_ticks', return_value={}), \
             patch.object(bound, 'read_environ', return_value=b'STRATA_SELECT_SIMT=2\x00'):
            self.assert_refuses('arm_mode_mismatch', lambda: bound.boot(bound.adir, self.port.ARM))
        self.assert_no_action()

    def test_harness_wrong_or_missing_saved_marker_blocks_leg_two(self):
        bound = self.callbacks()
        (bound.adir / 'logs').mkdir(parents=True)
        (bound.adir / 'records').mkdir()
        wrong = live.read_profile('2')['first_request_marker']['line'].encode() + b'\n'
        correct = live.read_profile('1')['first_request_marker']['line'].encode() + b'\n'
        log = bound.adir / 'logs/engine.log'
        evidence = bound.adir / 'records/leg_warmup.selector-evidence.json'
        with patch.object(bound, 'live', return_value=True), patch.object(live, 'request', return_value=(200, {}, '', 0)) as send:
            self.assertEqual(bound.post_chat_body({})[0], 200)
            self.assert_refuses('arm_first_marker_missing', lambda: bound.post_chat_body({}))
            log.write_bytes(wrong)
            evidence.write_text(json.dumps(dict(status='graded', evidence=dict(mode='1', marker_raw_offsets=[0, len(wrong)]))))
            self.assert_refuses('arm_first_marker_mismatch', lambda: bound.post_chat_body({}))
            self.assertEqual(send.call_count, 1)
            log.write_bytes(correct)
            evidence.write_text(json.dumps(dict(status='graded', evidence=dict(mode='1', marker_raw_offsets=[0, len(correct)]))))
            self.assertEqual(bound.post_chat_body({})[0], 200)
        self.assert_no_action()

    def test_all_profiles_pin_real_revision3_config_and_marker(self):
        self.fake_disk_pins()
        draft = self.port.load_pinned(self.port.DRAFT_EVIDENCE, self.port.DRAFT_EVIDENCE_SHA, 'test_selector')
        for mode in ('0', '1', '2'):
            profile = live.read_profile(mode)
            cfg = self.config(mode)
            self.assertEqual(self.route(cfg).verify(profile, self.archived), cfg)
            self.assertEqual(profile['first_request_marker'], dict(field='marker_raw_offsets',
                             line=draft.MARKERS[mode].decode() if mode != '0' else None))
        self.assert_no_action()

    def revision3_fixture(self):
        path = live.PORT_DIR / 'test_selector_evidence_port.py'
        module = ModuleType('selector_fixture')
        with patch.dict(sys.modules, {'selector_evidence_port': self.port}):
            exec(compile(path.read_bytes(), str(path), 'exec'), vars(module))
        return module

    def test_real_revision3_cannot_report_restore_success_without_verified_receipt(self):
        fixture = self.revision3_fixture()
        for receipt in (None, {'restore_verified': False, 'evidence_ref': 'offline-ref'},
                        {'restore_verified': True}, {'restore_verified': True, 'evidence_ref': 'offline-ref'}):
            with self.subTest(receipt=receipt):
                tmp = Path(self.enterContext(TemporaryDirectory(prefix='offline_restore_', dir=self.folder)))
                out = tmp / 'attempt'
                bound = self.callbacks()
                bound.owner = {**self.owner, 'standalone_stop': Mock(return_value=0),
                               'independent_quiet': Mock(return_value=True),
                               'checked_restore': Mock(return_value=receipt)}
                window = fixture.OfflineWindow(out, '1')
                callbacks = window.callbacks() | dict(standalone_stop=bound.standalone_stop,
                    independent_quiet=bound.independent_quiet, checked_restore=bound.checked_restore)
                def invoke():
                    return self.port.execute_selector_window(mode='1', out=out, **callbacks)
                with patch.object(self.port, 'HERE', tmp):
                    if receipt and receipt.get('restore_verified') is True and receipt.get('evidence_ref'):
                        self.assertIs(invoke()['restore_verified'], True)
                    else:
                        self.assert_refuses('production_restore_unverified', invoke)
                        status = json.loads((out / 'ladder_status.json').read_text())
                        self.assertIsNot(status.get('restore_ok'), True)
                self.assertEqual(len(window.requests), 5)
                bound.owner['checked_restore'].assert_called_once_with()
        self.send_signal.assert_not_called()
        self.http.assert_not_called()

    def test_real_revision3_refuses_wrong_or_missing_marker_before_leg_two(self):
        module = self.revision3_fixture()
        for label, marker in (('wrong', module.MARKERS['2']), ('missing', '')):
            tmp = Path(self.enterContext(TemporaryDirectory(prefix=f'offline_{label}_', dir=self.folder)))
            out = tmp / 'attempt'
            with patch.object(self.port, 'HERE', tmp):
                window = module.OfflineWindow(out, '1', marker=marker)
                result = self.port.execute_selector_window(mode='1', out=out, **window.callbacks())
            self.assertEqual(len(window.requests), 1)
            self.assertEqual(window.calls.count('restore'), 1)
            self.assertIn('missing, wrong or out-of-order first SIMT branch marker', json.dumps(result))
        self.send_signal.assert_not_called()
        self.http.assert_not_called()
