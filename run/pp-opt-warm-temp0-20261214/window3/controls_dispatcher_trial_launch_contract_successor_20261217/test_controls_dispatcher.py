import builtins
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import controls_dispatcher as d
import private_controls_binding as private
import trial_launch as trial


FIXED_REGISTRY = d.REGISTRY.copy()
FIXTURE_RESTORE_SHA = d._sha(b'mocked restored engine; not a live tuple')
TRIAL_PINS = {'expert_helper_socket': 'run/trial-spill40.sock',
              'expert_helper_socket2': 'run/trial-spill40-2.sock',
              'trial_state_path': 'run/trial-spill40-supervisor.json',
              'trial_lock_path': 'run/trial-spill40.lock',
              'port': 8009, 'server_args': ['--port', '8009']}


class TrialIsolationTest(unittest.TestCase):
    def runner_bytes(self):
        return d._read_pin(d.RUNNER, d.PINS[d.RUNNER])

    def test_each_packaged_arm_config_is_repinned(self):
        self.assertEqual(tuple(FIXED_REGISTRY), ('01_attention_all_off_control', '02_selector_mode_zero_control',
                                                '03_down_projection_default_control'))
        config_dir = Path(__file__).with_name('arm_configs')
        self.assertEqual({p.name for p in config_dir.iterdir()}, {arm + '.json' for arm in FIXED_REGISTRY})
        raw = self.runner_bytes()
        for arm, (_, _, exe, sha, helper, helper_sha, env, absent) in FIXED_REGISTRY.items():
            with self.subTest(arm=arm):
                entry = {'exe': exe, 'sha256': sha, 'helper': {'path': helper, 'sha256': helper_sha},
                         'runtime': {'path': '/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1',
                                     'sha256': '2689620a99fa1ceafe7e5acbeb9e628ba6e366f64b71210a45e56143b84c9aab'},
                         'set': env, 'unset': absent}
                adir = d.OUT / 'arms' / arm
                config_bytes = (config_dir / (arm + '.json')).read_bytes()
                config = json.loads(config_bytes)
                self.assertEqual({key: config[key] for key in TRIAL_PINS}, TRIAL_PINS)
                runner = private.bind(d.RUNNER, raw, entry, adir, config_bytes)
                self.assertEqual(runner.trial_state_path, TRIAL_PINS['trial_state_path'])
                self.assertEqual(runner.trial_lock_path, TRIAL_PINS['trial_lock_path'])
                self.assertFalse(hasattr(runner, 'LAUNCHER'))
                with patch.object(runner, 'wait_health', side_effect=AssertionError('live health check barred')):
                    with self.assertRaisesRegex(RuntimeError, 'explicit host binding'):
                        runner.boot(adir, runner.FASTEST_ARM)


class ControlsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parent)))
        for key, path in {'OUT': 'out', 'MANIFEST': 'manifest.json', 'PIN_APPROVAL': 'pin.json',
                          'RELEASE_GATE': 'gate.json'}.items():
            self.enterContext(patch.object(d, key, self.root / path))
        self.enterContext(patch.dict(os.environ, d._load_base().RUNTIME, clear=True))
        self.events = []
        self.bad_boot = set()
        self.bad_pin = set()
        self.no_positive = set()
        self.bad_transport = set()
        self.bad_restore = False
        self.log_fault = False
        self.stop_fault = None
        self.delivery = d.DELIVERED
        self.delivery_advance = None
        self.initial_signals = 0
        self.launch_plan_change = None
        self.ownership_change = None
        self.teardown_fault = False
        self.drain_fault = None
        self.clock = 12
        self.armed = False
        self.bindings = {}
        self.old_stop = Mock(side_effect=AssertionError('original stop ran'))
        self.stop = Mock(side_effect=self.stop_once)
        self.inventory = {'dispatcher_sha256': d._sha(Path(d.__file__).read_bytes()),
                          'private_binding_sha256': d._sha(d.PRIVATE.read_bytes()),
                          'trial_launch_sha256': d._sha(d.TRIAL.read_bytes()),
                          'trial_server_sha256': d._sha(d.TRIAL_SERVER.read_bytes())}
        self.manifest = {'release': True, 'output': str(d.OUT), 'owner': 'fixture-owner', 'port': 8009,
                         'sockets': list(d.SOCKETS[:2]), 'cutoff': 10000, 'reserve': 2000,
                         'initial_bound': 100, 'recovery_bound': 35, 'fallback_bound': 60,
                         'restore_launch_bound': 150, 'restore_verify_bound': 15, 'journal_bound': 20,
                         'pins': [self.ref()], 'arm_order': list(d.REGISTRY), 'arms': {}}
        self.inventory['owner_binding'] = self.manifest['owner_binding'] = self.ref()
        hold = {'protocol': 'supervisor-in-process-generation-hold-v1', 'identity': [51, 61, 7],
                'worker': self.inventory['owner_binding'], 'owner': self.manifest['owner']}
        self.inventory['supervisor_hold_receipt'] = self.ref(json.dumps(hold).encode())
        self.manifest['pins'].append(self.inventory['supervisor_hold_receipt'])
        profiles = FIXED_REGISTRY.copy()
        self.enterContext(patch.object(d, 'REGISTRY', profiles))
        source = d._read_pin(d.RUNNER, d.PINS[d.RUNNER])
        for arm, (boot, atomics, _, _, _, _, env, absent) in profiles.items():
            exe, helper = self.ref(), self.ref()
            profiles[arm] = boot, atomics, exe['path'], exe['sha256'], helper['path'], helper['sha256'], env, absent
            entry = {'id': arm, 'kind': 'control', 'variant': False, 'exe': exe['path'], 'sha256': exe['sha256'],
                     'helper': helper, 'runtime': self.ref(), 'binding': {'path': str(d.PRIVATE),
                     'sha256': self.inventory['private_binding_sha256']}, 'workload_pin': self.ref(),
                     'prerequisites': [self.ref()], 'controls': [self.ref()], 'boot_profile': boot,
                     'pin_profile': atomics, 'set': env, 'unset': list(absent), 'leg_ids': list(d.LEGS),
                     'all_legs_graded': True, 'retries': 0, 'request_cap': 5, 'speed_bar': None,
                     'arm_bound': 750, 'leg_bound': 100, 'teardown_bound': 100,
                     'depends': [d.ATTENTION] if arm == d.SELECTOR else []}
            adir = d.OUT / 'arms' / arm
            module = private.load_runner(d.RUNNER, source, entry, adir)
            config = private.expected_config(module, entry, adir)
            entry['config'] = self.ref(json.dumps(config).encode())
            if arm == d.DEFAULT:
                table = entry['tuning_table'] = self.ref()
                tuned = {**config, 'env': {**config['env'], private.TABLE: table['path']},
                         'env_unset': [k for k in config['env_unset'] if k != private.TABLE]}
                entry['matched_tuned_config'] = self.ref(json.dumps(tuned).encode())
            self.manifest['arms'][arm] = entry
        self.io = SimpleNamespace(accepted_inventory=lambda: self.inventory.copy(),
                                  authorized=Mock(return_value=True), shared_safe=Mock(return_value=True),
                                  owner_identity=Mock(return_value='fixture-owner'),
                                  readiness_verified=Mock(return_value=True), gpu_exclusive=Mock(return_value=True),
                                  now=lambda: self.clock, verify_arm_pin_source=Mock(return_value=True),
                                  bind_generation_signal=Mock(side_effect=self.bind_signal), bind_recovery=Mock(side_effect=self.recovery),
                                  inspect_stack=lambda **kw: self.inspect('process', **kw),
                                  inspect_port=lambda port, **kw: self.inspect('port', **kw), inspect_socket=self.inspect,
                                  sleep=Mock(side_effect=self.advance), bind_arm_operations=self.operations, before_request=Mock(return_value=True),
                                  boot_evidence=self.boot_evidence, arm_evidence=self.arm_evidence,
                                  complete_swift=Mock(side_effect=self.complete))

    def ref(self, data=b'fixture bytes, not an executable'):
        path = self.root / f'input{len(list(self.root.iterdir()))}'
        path.write_bytes(data)
        return {'path': str(path), 'sha256': d._sha(data)}

    def save(self, path, data, key):
        raw = json.dumps(data).encode()
        path.write_bytes(raw)
        self.inventory[key] = d._sha(raw)
        return {'path': str(path), 'sha256': d._sha(raw)}

    def release(self, *, gate=None, pin=None):
        m = self.save(d.MANIFEST, self.manifest, 'manifest_sha256')
        arm = self.manifest['arms'].get(d.DEFAULT, {})
        self.save(d.PIN_APPROVAL, {'schema_version': 1, 'record_type': 'arm_pin_approval',
                  'approval_text': 'Approve ac44ee86 with table off', 'approved_on': '2026-12-17',
                  'arm_id': d.DEFAULT, 'engine_path': arm.get('exe'), 'engine_sha256': arm.get('sha256'),
                  'table_state': 'absent', 'required_atomics': 'not_allowed', 'window_authorized': False,
                  'final_manifest_sha256': m['sha256'], 'approver_id': 'fixture',
                  'approval_source_ref': 'fixture', **(pin or {})}, 'arm_pin_approval_sha256')
        g = self.save(d.RELEASE_GATE, {'schema_version': 1, 'record_type': 'release_gate',
                      'gate_kind': 'operator_local_record', 'final_manifest_sha256': m['sha256'],
                      'owner': self.manifest['owner'], 'arms': list(d.REGISTRY), 'operations': list(d.OPERATIONS),
                      'measurement_requests': 15, 'requests_per_arm': 5, 'retries': 0,
                      'cutoff': self.manifest['cutoff'], 'reserve': self.manifest['reserve'],
                      'authorship_proven': False, 'risk_acknowledgement': d.RISK_ACKNOWLEDGEMENT,
                      **(gate or {})}, 'release_gate_sha256')
        return m, g

    def advance(self, seconds):
        self.clock += seconds

    def bind_signal(self, owner_binding):
        self.assertEqual(owner_binding, self.inventory['owner_binding'])
        return {'protocol': 'supervisor-in-process-generation-hold-v1', 'identity': [51, 61, 7],
                'worker': owner_binding, 'signal': self.stop, 'hold_receipt': self.inventory['supervisor_hold_receipt']}

    def stop_once(self, *, generation, signal_deadline, before_delivery):
        self.assertEqual(generation, (51, 61, 7))
        self.assertTrue((d.OUT / 'records/preflight.json').is_file())
        self.assertTrue((d.OUT / 'records/initial_delivery_prepared.json').is_file())
        if self.delivery == d.NOT_SENT:
            return {'delivery': d.NOT_SENT, 'reason': 'fixture pre-delivery refusal'}
        if self.delivery_advance is not None:
            self.clock = signal_deadline + self.delivery_advance
        before_delivery(generation)
        self.assertTrue((d.OUT / 'records/initial_delivery_possible.json').is_file())
        self.initial_signals += 1
        self.events.append('stop')
        if isinstance(self.stop_fault, Exception):
            raise self.stop_fault
        if isinstance(self.stop_fault, dict):
            return self.stop_fault
        return {'delivery': self.delivery}

    def inspect(self, name, *, timeout=None):
        if timeout is not None:
            self.assertGreater(timeout, 0)
        if self.drain_fault and name == self.drain_fault[0] and (2 if (d.OUT / 'records/checked_recovery_entry.json').exists() else self.stop.call_count) in self.drain_fault[1]:
            if self.drain_fault[2] == 'dangling':
                return {'ok': True, 'absent': True, 'dangling': True}
            raise OSError('fixture inspection error')
        return {'ok': True, 'absent': True, 'empty': True}

    def recovery(self, paths, *, owner_binding, recovery_bound, fallback_bound):
        self.assertEqual(owner_binding, self.inventory['owner_binding'])
        self.assertEqual((recovery_bound, fallback_bound), (35, 60))
        self.events.append('bind_recovery')
        self.assertEqual(paths.out, d.OUT)

        def restore(*, drain, stop_exit_code, clear_attention, deadline):
            self.assertGreater(deadline, self.clock)
            self.assertTrue(clear_attention)
            self.events.append('launch')
            if isinstance(self.bad_restore, Exception):
                raise self.bad_restore
            return {'drain': drain, 'stop_exit_code': stop_exit_code,
                    'engine': {'sha256': 'wrong' if self.bad_restore else FIXTURE_RESTORE_SHA},
                    'helper_sockets': {s: {'exists': True, 'accepts': True} for s in d.SOCKETS[2:]},
                    'health_probes': []}

        return {'restore': restore, 'engine_sha256': FIXTURE_RESTORE_SHA,
                'health_probe': lambda i, current, *, deadline: {'i': i, 'ok': deadline > self.clock},
                'log': Mock(side_effect=OSError('diagnostic write failed') if self.log_fault else None)}

    def operations(self, mod, entry, adir, *, trial_plan):
        arm = entry['id']
        self.bindings[arm] = mod
        pid = {'pid': 12345, 'stat_start_ticks': 67, 'sha256': entry['sha256'], 'exe': entry['exe']}
        elog = adir / 'logs/engine.log'
        srv = adir / 'logs/server.log'
        calls = 0

        def boot(path, variant):
            self.events.append(arm)
            prefix = 'engine started: fixture\n'
            if arm == d.SELECTOR:
                prefix += ('adapter loaded sha256=021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602\n'
                           'strata generate: loop adapter loaded (fixture) from /mnt/srcds/Strata/run/pp-opt-isolated-20261212/adapter/ckpt_final.safetensors\n'
                           'loop depth fixed T=2 (adapter declares 1)\n'
                           'strata prefill: HIP device 0 gfx906 - fixture\n'
                           'strata prefill: HIP device 1 gfx906 - fixture\n')
            elog.write_text(prefix)
            base = mod.RECORDED_EXPECTED_CONFIG_SAMPLING_DEFAULTS
            srv.write_text('[strata] sampling defaults from the config: ' +
                           ', '.join(f'{k}={v}' for k, v in base.items()) + '\n')
            env = {**dict.fromkeys(entry['unset']), **entry['set'],
                   **mod.FASTEST_DECLARED_ENV, 'HSA_OVERRIDE_GFX_VERSION': '9.0.6'}
            if arm in self.bad_boot:
                env.pop(d.ATOMICS)
            return {'env': env, 'engine': pid, 'child_env_capture_ok': True,
                    'problems': [], 'helper_disk_sha256': entry['helper']['sha256'],
                    'pin_scan': mod.pin_scan(elog, variant=variant)}

        def post(endpoint, body, timeout):
            nonlocal calls
            self.assertEqual(endpoint, 'http://127.0.0.1:8009/v1/chat/completions')
            calls += 1
            self.events.append('send:' + arm)
            if arm in self.bad_transport:
                raise OSError('fixture transport error')
            self.assertEqual(body['max_tokens'], 3600)
            self.assertEqual(body['temperature'], 1.0)
            self.assertIs(body['stream'], False)
            with (adir / 'tokens.txt').open('a') as stream:
                stream.write('T 23\nT 248044\n')
            with elog.open('a') as stream:
                if calls == 1:
                    stream.write('verify: loop plan audit ok: stage [0,30) visits 2 passes {0,1}\n'
                                 'verify: loop plan audit ok: stage [30,48) visits 2 passes {0,1}\n')
                    if (entry['pin_profile'] != 'unpinned' and arm not in self.no_positive) or arm in self.bad_pin:
                        stream.write(private.PROMPT_PIN + '\n' + private.LOOP_PIN + '\n')
                        if entry['pin_profile'] == 'tuned_not_allowed':
                            stream.write(private.TUNED_PIN + '\n')
                    if arm == d.SELECTOR:
                        stream.write('strata prefill: QSA layers: norm + rope in one pass on, attention gate in the attention epilogue off\n')
                stream.write('strata serve: prompt 154734 tokens = 0 reused + 154734 read in 1s, 2 generated in 1s '
                             'helper=reqs=5 rows=4 bytes=10 timeouts=0 fallbacks=0 drafts accepted 0 of 0\n')
            return 200, {'choices': [{'message': {'content': 'fixture'}, 'finish_reason': 'stop'}],
                         'usage': {'prompt_tokens': 154734, 'completion_tokens': 2}}, '', 1.0

        def offline_open(path, *args, **kwargs):
            if str(path).startswith('/proc/'):
                raise OSError('live proc access barred')
            return builtins.open(path, *args, **kwargs)

        handle = 'fixture:' + arm
        plan_sha = trial.digest(trial.encode(trial_plan))

        def launch(plan, *, before_exec, deadline, capture_only):
            self.assertGreater(deadline, self.clock)
            if capture_only:
                return before_exec(plan)
            if self.launch_plan_change and arm == d.ATTENTION:
                self.launch_plan_change(plan)
            before_exec(plan)
            return {'handle': handle, 'captured_plan': plan, 'identity': boot(adir, mod.FASTEST_ARM)}

        def observe(generation_handle, plan, *, deadline):
            self.assertEqual(generation_handle, handle)
            self.assertGreater(deadline, self.clock)
            sup, helper, server = [71, 81], [72, 82], [73, 83]
            def owned(path, process, inode):
                return {'path': path, 'owner': process, 'node': [1, inode]}
            evidence = {'handle': handle, 'generation': 1, 'plan_sha256': plan_sha, 'supervisor': sup,
                        'helper': helper, 'server': server, 'engine': [pid['pid'], pid['stat_start_ticks']],
                        'state': owned(plan['state'], sup, 4), 'lock': owned(plan['lock'], sup, 5),
                        'sockets': [owned(path, helper, i) for i, path in enumerate(plan['sockets'], 6)],
                        'listeners': [{'host': '127.0.0.1', 'port': 8009, 'process': server}]}
            if self.ownership_change and arm == d.ATTENTION:
                self.ownership_change(evidence)
            return evidence

        def teardown(generation_handle, plan, proof, *, deadline):
            self.assertGreater(deadline, self.clock)
            self.assertEqual(generation_handle, handle)
            self.assertEqual(plan, trial_plan)
            self.events.append('trial_teardown:' + arm)
            return {'handle': handle, 'plan_sha256': plan_sha, 'generation': 1,
                    'processes_absent': not self.teardown_fault, 'state_stopped': True, 'lock_released': True,
                    'sockets_absent': plan['sockets'], 'listener_absent': True}

        mod.stop_stack = self.old_stop
        mod.open = offline_open
        mod.log = Mock()
        mod.engine_pid = lambda: pid['pid']
        mod.proc_sha_and_ticks = lambda _: pid.copy()
        mod.proc_mem = mod.host_mem = mod.vram_snapshot = lambda *args: {}
        mod.newest_server_log = lambda: srv
        mod.start_leg_sampler = lambda *args: {}
        mod.stop_leg_sampler = lambda _: {}
        mod.wait_health = lambda _: (True, 'fixture')
        mod.time = SimpleNamespace(sleep=Mock())
        return {'boot': lambda capture: capture(trial_plan), 'plan': trial_plan, 'launch': launch,
                'observe': observe, 'teardown': teardown, 'send': post}

    def boot_evidence(self, entry, identity, adir):
        path = adir / 'logs/engine.log'
        return {'verified': True, 'observed': identity['engine'], 'pid': 12345, 'start_ticks': 67,
                'boot_log': {'path': str(path), 'span': [0, path.stat().st_size], 'sha256': d._sha(path.read_bytes())}}

    def arm_evidence(self, entry, adir, result):
        paths = [adir / f'records/leg_{leg}.json' for leg in d.LEGS]
        return {'verified': True, 'leg_records': [{'path': str(p), 'sha256': d._sha(p.read_bytes())} for p in paths if p.is_file()],
                'source_gates': {}, 'qualification_records': []}

    def complete(self, endpoint, payload, *, deadline, retries):
        self.events.append('completion')
        self.assertEqual((endpoint, payload, deadline, retries),
                         ('http://127.0.0.1:8009/v1/chat/completions', d.COMPLETION, 60, 0))
        return {'model': 'ud-iq3_xxs', 'http_status': 200, 'answer': 'OK', 'tokens': 2, 'elapsed': 4.25}

    def run_block(self):
        value = d.dispatch(self.io, *self.release())
        self.old_stop.assert_not_called()
        return value

    def receipt(self, arm):
        return json.loads((d.OUT / 'arms' / arm / 'records/sequence_arm_evidence.json').read_text())

    def no_stop(self, error=d.Refused, *, refs=None, **kw):
        with self.assertRaises(error):
            d.dispatch(self.io, *(refs if refs is not None else self.release(**kw)))
        self.stop.assert_not_called()
        self.io.complete_swift.assert_not_called()

    def fail_write(self, name):
        write = d._write

        def fail(path, item):
            if path.name == name:
                raise OSError('fixture receipt fault')
            return write(path, item)

        return patch.object(d, '_write', side_effect=fail)

    def test_operator_local_record_gate_stops_once_after_all_checks(self):
        result = self.run_block()
        self.assertTrue(result['closed'])
        self.assertEqual(self.events[:3], ['bind_recovery', 'stop', d.ATTENTION])
        self.assertEqual(self.events.count('stop'), 1)
        self.assertEqual(result['recovery_entries'], 1)
        self.assertEqual(self.stop.call_count, 1)
        self.assertEqual([x for x in self.events if x.startswith('trial_teardown:')],
                         ['trial_teardown:' + arm for arm in d.REGISTRY])
        self.assertEqual(self.events.count('launch'), 1)
        self.assertEqual(self.events.count('completion'), 1)
        initial = json.loads((d.OUT / 'records/initial_stop.json').read_text())
        self.assertEqual(len(initial['samples']), 6)

    def test_clean_multi_arm_replaces_old_stop(self):
        result = self.run_block()
        self.assertEqual(result['arms'], dict.fromkeys(d.REGISTRY, 'passed'))
        for arm in d.REGISTRY:
            self.assertEqual(self.events.count('send:' + arm), 5)
            self.assertEqual(self.receipt(arm)['leg_ids'], list(d.LEGS))

    def test_release_gate_unavailable_refuses(self):
        self.no_stop(d.ReleaseGateUnavailable, gate={'gate_kind': 'unavailable'})

    def test_signed_gate_refused_until_enabled(self):
        for kind in ('signed', 'cryptographic', 'operator_stopped'):
            with self.subTest(kind=kind):
                self.no_stop(d.UnsupportedReleaseGateKind, gate={'gate_kind': kind})

    def test_record_claiming_authorship_proven_is_refused(self):
        self.no_stop(d.LocalRecordRiskRefused, gate={'authorship_proven': True})

    def test_risk_acknowledgement_is_required_and_carried_into_evidence(self):
        self.no_stop(d.LocalRecordRiskRefused, gate={'risk_acknowledgement': None})
        result = self.run_block()
        for data in (result, *(json.loads((d.OUT / 'records' / f).read_text()) for f in
                               ('preflight.json', 'initial_stop.json', 'sequence_verdict.json'))):
            self.assertIs(data['release_gate_risk']['authorship_proven'], False)
            self.assertEqual(data['release_gate_risk']['risk_acknowledgement'], d.RISK_ACKNOWLEDGEMENT)

    def test_window_go_requires_exact_digest_owner_scope_and_budget(self):
        wrong = {'final_manifest_sha256': 'wrong', 'owner': 'other', 'arms': list(reversed(d.REGISTRY)),
                 'operations': ['initial_stop'], 'measurement_requests': 16, 'requests_per_arm': 6,
                 'retries': 1, 'cutoff': 10001, 'reserve': 1999}
        for key, value in wrong.items():
            with self.subTest(key=key):
                self.no_stop(gate={key: value})
        m, g = self.release()
        d.RELEASE_GATE.write_bytes(d.RELEASE_GATE.read_bytes() + b' ')
        self.no_stop(refs=(m, g))

    def test_controls_registry_rejects_wrong_ids_or_order(self):
        ids = list(d.REGISTRY)
        for order in (ids[:-1], ids[::-1], [*ids[:2], ids[1]], [*ids, 'other'],
                      ['fastest_looped_speed', *ids[1:]], [ids[0].lower() + '_alias', *ids[1:]]):
            with self.subTest(order=order):
                self.manifest['arm_order'] = order
                self.no_stop(d.ArmOrderMismatch if set(order) <= set(ids) else d.UnknownArmID)

    def test_missing_or_changed_pin_is_no_stop(self):
        e = self.manifest['arms'][d.ATTENTION]
        for ref, error in (({'path': e['exe']}, d.EnginePinMismatch), (e['helper'], d.HelperPinMismatch),
                           (e['runtime'], d.Refused)):
            with self.subTest(error=error):
                p = Path(ref['path'])
                raw = p.read_bytes()
                p.write_bytes(b'changed')
                self.no_stop(error)
                if error is not d.Refused:
                    p.unlink()
                    self.no_stop(error)
                p.write_bytes(raw)

    def test_preflight_write_failure_is_no_stop(self):
        with self.fail_write('preflight.json'):
            self.no_stop(d.PreflightReceiptUnwritable)
        self.assertNotIn('launch', self.events)

    def test_preflight_receipt_cannot_consume_the_recovery_reserve(self):
        observed = self.observe_pre_guard_boundary()
        write = d._write

        def delay_receipt(path, value):
            write(path, value)
            if path.name == 'preflight.json':
                self.clock = self.manifest['cutoff'] - self.manifest['reserve'] - 1

        with patch.object(d, '_write', side_effect=delay_receipt):
            with self.assertRaisesRegex(d.Refused, 'do not fit before recovery reserve'):
                d.dispatch(self.io, *self.release())
        self.stop.assert_not_called()
        observed.restore.assert_not_called()
        self.assertTrue((d.OUT / 'records/preflight.json').is_file())
        self.assertFalse((d.OUT / 'records/initial_stop.json').exists())

    def test_clock_advance_after_post_receipt_check_cannot_restart_initial_stop_budget(self):
        observed = self.observe_pre_guard_boundary()
        preflight = d.OUT / 'records/preflight.json'
        after_receipt = []
        late = self.manifest['cutoff'] + 1

        def now():
            if not preflight.is_file():
                return self.clock
            value = late if after_receipt else self.clock
            after_receipt.append(value)
            return value

        self.io.now = now
        with self.assertRaisesRegex(d.StopPhaseRefused, 'initial stop deadline leaves no positive signal budget'):
            d.dispatch(self.io, *self.release())
        self.assertEqual(after_receipt, [self.clock, late])
        self.stop.assert_not_called()
        self.old_stop.assert_not_called()
        observed.raw_stop.assert_not_called()
        observed.restore.assert_not_called()
        self.assertNotIn('launch', self.events)
        self.io.complete_swift.assert_not_called()
        self.assertTrue(preflight.is_file())
        self.assertFalse((d.OUT / 'records/initial_delivery_possible.json').exists())

    def test_arm_pin_approval_alone_is_no_stop(self):
        m, _ = self.release()
        self.no_stop(d.ApprovalAbsent, refs=(m, None))

    def test_manifest_byte_edit_or_substitution_is_no_stop(self):
        m, g = self.release()
        raw = d.MANIFEST.read_bytes()
        for content in (raw + b' ', b'{"unreleased":true}'):
            d.MANIFEST.write_bytes(content)
            self.no_stop(d.ManifestDigestMismatch, refs=(m, g))

    def test_editing_manifest_and_arm_approval_cannot_replace_accepted_pins(self):
        self.release()
        old = self.inventory.copy()
        self.manifest['unrelated_byte_edit'] = True
        m, g = self.release()
        self.inventory = old
        self.no_stop(d.ManifestDigestMismatch, refs=(m, g))

    def test_missing_mismatched_or_unverified_arm_pin_no_stop(self):
        m, g = self.release()
        d.PIN_APPROVAL.unlink()
        self.no_stop(d.ApprovalAbsent, refs=(m, g))
        self.no_stop(d.ApprovalManifestMismatch, pin={'final_manifest_sha256': 'other'})
        self.io.verify_arm_pin_source.return_value = False
        self.no_stop()

    def test_recovery_binding_failure_is_no_stop(self):
        self.io.bind_recovery.side_effect = d.Refused('no approved recovery binding')
        self.no_stop()

    def test_historical_restore_tuple_is_refused_before_stop(self):
        historical = d._load_base()._load_pinned(d.RESTORE, d.PINS[d.RESTORE], 'historical_restore')

        def bind(paths, **kwargs):
            return {**self.recovery(paths, **kwargs), 'engine_sha256': historical.PROD_ENGINE_SHA}

        self.io.bind_recovery.side_effect = bind
        with self.assertRaisesRegex(d.Refused, 'nonhistorical engine digest'):
            d.dispatch(self.io, *self.release())
        self.stop.assert_not_called()
        self.assertNotIn('launch', self.events)
        self.assertFalse(d.OUT.exists())

    def observe_pre_guard_boundary(self, at_guard_entry=None):
        base = d._load_base()
        load = base._load_pinned
        observed = SimpleNamespace(raw_stop=Mock(return_value=0), restore=Mock(), accepted=Mock())

        def load_observed(path, digest, name):
            mod = load(path, digest, name)
            if path == d.RESTORE:
                observed.recovery = mod
                mod.stop_stack = observed.raw_stop
                observed.restore.side_effect = mod.restore_after_drain
                mod.restore_after_drain = observed.restore
            if path == d.GUARD and at_guard_entry is not None:
                run_guard = mod.run_with_stop_recovery

                def enter_guard(**callbacks):
                    at_guard_entry(observed, callbacks)
                    observed.accepted()
                    return run_guard(**callbacks)

                mod.run_with_stop_recovery = enter_guard
            return mod

        base._load_pinned = load_observed
        self.enterContext(patch.object(d, '_load_base', return_value=base))
        return observed

    def assert_premature_stop_refused(self, observed, message):
        with patch.object(d, '_write', wraps=d._write) as write:
            with self.assertRaisesRegex(d.StopPhaseRefused, message):
                d.dispatch(self.io, *self.release())
            write.assert_not_called()
        self.stop.assert_not_called()
        self.old_stop.assert_not_called()
        observed.raw_stop.assert_not_called()
        observed.restore.assert_not_called()
        observed.accepted.assert_not_called()
        self.assertNotIn('launch', self.events)
        self.io.complete_swift.assert_not_called()
        self.assertFalse(d.OUT.exists())

    def test_preflight_callback_retains_recovery_module_and_attempts_early_stop(self):
        observed = self.observe_pre_guard_boundary()
        retained = []

        def bind(paths, **kwargs):
            retained.append(paths)
            return self.recovery(paths, **kwargs)

        def attempt_stop(*args, **kwargs):
            self.assertIsNot(retained[0], observed.recovery)
            retained[0].stop_stack(evidence={'attempt': 0})

        self.io.bind_recovery.side_effect = bind
        self.io.bind_arm_operations = attempt_stop
        self.assert_premature_stop_refused(observed, 'stop is not available from preflight binding')

    def test_preflight_callback_holding_preinstallation_raw_stop_is_refused(self):
        observed = self.observe_pre_guard_boundary()
        retained = []

        def bind(paths, **kwargs):
            retained.append(paths.stop_stack)
            return self.recovery(paths, **kwargs)

        def attempt_captured_stop(*args, **kwargs):
            self.assertIsNot(retained[0], observed.raw_stop)
            retained[0](evidence={'attempt': 0})

        self.io.bind_recovery.side_effect = bind
        self.io.bind_arm_operations = attempt_captured_stop
        self.assert_premature_stop_refused(observed, 'stop is not available from preflight binding')

    def test_stop_after_final_checks_before_guard_acceptance_is_refused(self):
        entered = Mock()

        def before_acceptance(observed, callbacks):
            entered()
            observed.recovery.stop_stack(evidence={'attempt': 0})

        observed = self.observe_pre_guard_boundary(before_acceptance)
        self.assert_premature_stop_refused(observed, 'stop is not available from preflight binding')
        entered.assert_called_once_with()

    def test_initial_and_arm_receipt_failures_each_recover_once(self):
        for name, requests in (('initial_stop.json', 0), ('sequence_arm_evidence.json', 5)):
            with self.subTest(name=name):
                self.setUp()
                with self.fail_write(name):
                    result = self.run_block()
                self.assertFalse(result['closed'])
                self.assertEqual(self.events.count('launch'), 1)
                self.assertEqual(sum(e.startswith('send:') for e in self.events), requests)

    def test_recovery_log_failure_does_not_block_restore(self):
        self.log_fault = True
        self.assertTrue(self.run_block()['closed'])
        self.io.complete_swift.assert_called_once()

    def test_original_error_survives_recovery_error(self):
        self.stop_fault = OSError('original stop failure')
        self.bad_restore = RuntimeError('separate recovery failure')
        result = self.run_block()
        self.assertIn('original stop failure', result['block_error'])
        self.assertIn('separate recovery failure', result['recovery_error'])
        self.assertFalse(result['closed'])

    def test_final_verdict_write_failure_leaves_unclosed(self):
        with self.fail_write('sequence_verdict.json'):
            self.assertFalse(self.run_block()['closed'])

    def test_legacy_stop_marker_cannot_replace_worker_receipt(self):
        self.stop_fault = {'exit_code': 0, 'stdout': 'stop-all: before=0 after=0 — ALL STOPPED'}
        result = self.run_block()
        self.assertEqual(result['measurement'], 'not_run')
        self.assertEqual(result['restore'], 'verified')

    def test_drain_fails_closed(self):
        for name in ('process', 'port', *d.SOCKETS):
            for mode in (('error', 'dangling') if name in d.SOCKETS else ('error',)):
                with self.subTest(name=name, mode=mode):
                    self.setUp()
                    self.drain_fault = (name, (2, 3), mode)
                    self.run_block()
                    self.assertNotIn('launch', self.events)
                    self.io.complete_swift.assert_not_called()

    def test_insufficient_initial_budget_is_no_stop(self):
        self.clock = 7300
        self.no_stop()

    def test_reserve_covers_restore_fallback_and_completion(self):
        self.manifest['reserve'] = 1659
        self.no_stop()

    def test_cutoff_blocks_next_boot_or_send_but_not_recovery(self):
        for advance in ('send', 'boot'):
            with self.subTest(advance=advance):
                self.setUp()
                def request(*args):
                    if advance == 'send' or self.io.before_request.call_count == 5:
                        self.clock = 7300 if advance == 'boot' else 7801
                    return True
                self.io.before_request.side_effect = request
                result = self.run_block()
                self.assertEqual(self.receipt(d.ATTENTION)['requests_sent'], 0 if advance == 'send' else 5)
                self.assertNotIn(d.SELECTOR, self.events)
                self.assertEqual(result['restore'], 'verified')

    def test_local_rejection_skips_dependents_and_continues_unaffected_arm(self):
        self.bad_boot.add(d.ATTENTION)
        result = self.run_block()
        self.assertEqual(list(result['arms'].values()), ['rejected', 'skipped_dependency', 'passed'])
        self.assertEqual(self.receipt(d.ATTENTION)['requests_sent'], 0)
        self.assertEqual(self.receipt(d.SELECTOR)['requests_sent'], 0)

    def test_changed_shared_pin_aborts_block(self):
        def change(*args):
            d.MANIFEST.write_bytes(d.MANIFEST.read_bytes() + b' ')
            return True
        self.io.before_request.side_effect = change
        result = self.run_block()
        self.assertIn('pin mismatch', result['block_error'])
        self.assertNotIn(d.SELECTOR, self.events)
        self.assertEqual(result['restore'], 'verified')

    def test_arm_receipts_preserve_request_counts(self):
        self.bad_transport.add(d.ATTENTION)
        result = self.run_block()
        self.assertEqual(result['arms'][d.ATTENTION], 'rejected')
        self.assertEqual(self.receipt(d.ATTENTION)['requests_sent'], 1)
        self.assertEqual(self.receipt(d.SELECTOR)['requests_sent'], 0)
        self.assertEqual(self.receipt(d.DEFAULT)['requests_sent'], 5)

    def test_actual_runner_binding_accepts_only_its_atomics_profile(self):
        for profile, positive in (('unpinned', False), ('unpinned', True), ('default_not_allowed', False),
                                  ('default_not_allowed', True), ('tuned_not_allowed', False), ('tuned_not_allowed', True)):
            with self.subTest(profile=profile, positive=positive):
                self.setUp()
                is_unpinned = profile == 'unpinned'
                arm = d.ATTENTION if is_unpinned else d.DEFAULT
                if profile == 'tuned_not_allowed':
                    entry = self.manifest['arms'][arm]
                    entry['pin_profile'] = profile
                    entry['set'] = {**entry['set'], private.TABLE: '/fixture/table'}
                    entry['unset'].remove(private.TABLE)
                    current = d.REGISTRY[arm]
                    d.REGISTRY[arm] = (current[0], profile, *current[2:6], entry['set'], tuple(entry['unset']))
                    adir = d.OUT / 'arms' / arm
                    mod = private.load_runner(d.RUNNER, d.RUNNER.read_bytes(), entry, adir)
                    config = private.expected_config(mod, entry, adir)
                    entry['config'] = self.ref(json.dumps(config).encode())
                if is_unpinned and positive:
                    self.bad_pin.add(arm)
                if not is_unpinned and not positive:
                    self.no_positive.add(arm)
                result = self.run_block()
                self.assertEqual(result['arms'][arm], 'passed' if positive != is_unpinned else 'rejected')
                evidence = json.loads((d.OUT / 'arms' / arm / 'records/evidence.json').read_text())
                self.assertEqual(bool(evidence['bad']), positive == is_unpinned)

    def test_runner_binding_cannot_send_sixth_retry_or_send_after_latched_fault(self):
        for abuse, sent in (('sixth', 5), ('duplicate', 5), ('order', 0), ('second_boot', 0)):
            with self.subTest(abuse=abuse):
                self.setUp()
                original = self.operations
                def hook(mod, entry, adir, **kwargs):
                    binding = original(mod, entry, adir, **kwargs)
                    if entry['id'] != d.ATTENTION:
                        return binding
                    legs = mod.run_legs
                    def adversarial(path, variant):
                        if abuse == 'second_boot':
                            with self.assertRaises(d.SharedFailure):
                                mod.boot(path, variant)
                        elif abuse == 'order':
                            with self.assertRaises(d.SharedFailure):
                                mod.post_named_control_leg(d.LEGS[1], {})
                        else:
                            records = legs(path, variant)
                            name = d.LEGS[0] if abuse == 'duplicate' else 'sixth'
                            with self.assertRaises(d.SharedFailure):
                                mod.post_named_control_leg(name, {})
                        with self.assertRaises(d.SharedFailure):
                            mod.post_named_control_leg(d.LEGS[0], {})
                        return records if abuse in ('sixth', 'duplicate') else []
                    mod.run_legs = adversarial
                    return binding
                self.io.bind_arm_operations = hook
                result = self.run_block()
                self.assertIn('SharedFailure', result['block_error'])
                self.assertEqual(self.receipt(d.ATTENTION)['requests_sent'], sent)
                self.assertNotIn(d.SELECTOR, self.events)

    def test_guard_error_path_verified_restore_completes_once(self):
        self.stop_fault = OSError('fixture initial stop failure')
        result = self.run_block()
        self.assertEqual(result['completion'], 'verified')
        self.assertIn('fixture initial stop failure', result['block_error'])
        self.io.complete_swift.assert_called_once()

    def test_unverified_restore_has_no_completion_or_relaunch(self):
        self.bad_restore = True
        self.assertFalse(self.run_block()['closed'])
        self.assertEqual(self.events.count('launch'), 1)
        self.io.complete_swift.assert_not_called()

    def test_completion_timeout_does_not_close(self):
        self.io.complete_swift.side_effect = TimeoutError('fixture timeout')
        self.assertFalse(self.run_block()['closed'])
        self.io.complete_swift.assert_called_once()

    def test_wrong_completion_does_not_close(self):
        self.io.complete_swift.side_effect = None
        self.io.complete_swift.return_value = {'model': 'ud-iq3_xxs', 'http_status': 200,
                                               'answer': 'wrong', 'tokens': 2, 'elapsed': 2}
        self.assertFalse(self.run_block()['closed'])

    def test_successful_but_unsaved_completion_does_not_close(self):
        with self.fail_write('swift_completion.json'):
            result = self.run_block()
        self.assertFalse(result['closed'])
        self.assertEqual(result['completion'], 'verified')


    def test_all_socket_inspections_fail_closed_before_stop(self):
        for name in d.SOCKETS:
            with self.subTest(socket=name):
                self.drain_fault = (name, (0,), 'error')
                self.no_stop(d.SocketInspectionRefused)

    def test_dangling_output_is_no_stop(self):
        d.OUT.symlink_to(self.root / 'nonexistent')
        self.no_stop(d.PreflightReceiptUnwritable)

    def test_unverified_host_preflight_is_no_stop(self):
        for key, bad in (('owner_identity', 'not-the-owner'), ('readiness_verified', False),
                         ('gpu_exclusive', False), ('shared_safe', False)):
            with self.subTest(key=key), patch.object(self.io, key, return_value=bad):
                self.no_stop()
        self.inventory['owner_binding'] = self.ref()
        self.no_stop()

    def test_expired_release_is_no_stop(self):
        self.clock = self.manifest['cutoff'] - self.manifest['reserve']
        self.no_stop()

    def test_quiet_comparator_rejects_verbose_config(self):
        item = self.manifest['arms'][d.DEFAULT]
        original = json.loads(Path(item['matched_tuned_config']['path']).read_bytes())
        original['env'][private.VERBOSE] = '1'
        item['matched_tuned_config'] = self.ref(json.dumps(original).encode())
        self.no_stop()

    def test_trial_config_refuses_production_sockets(self):
        self.assert_bad_trial_pins({'expert_helper_socket': '/mnt/srcds/Strata/run/prod-iq3xxs-ud-mixed.sock',
                                    'expert_helper_socket2': '/mnt/srcds/Strata/run/prod-iq3xxs-ud-mixed2.sock'})

    def test_trial_config_refuses_missing_or_production_supervisor_paths(self):
        self.assert_bad_trial_pins({'trial_state_path': 'run/prod-swift15-f16kv-mixed-supervisor.json',
                                    'trial_lock_path': 'run/mixed-supervisor.lock'})

    def test_trial_config_requires_literal_8009(self):
        self.assert_bad_trial_pins({'server_args': ['--port', '8019'], 'port': 8019})

    def assert_zero_trial_actions(self, reason):
        with self.assertRaisesRegex(d.Refused, reason):
            d.dispatch(self.io, *self.release())
        self.stop.assert_not_called()
        self.assertEqual(self.initial_signals, 0)
        self.assertFalse(set(d.REGISTRY) & set(self.events))
        self.assertFalse(any(x.startswith('send:') for x in self.events))
        self.assertFalse(d.OUT.exists())

    def test_absent_or_noop_boot_binding_refuses_before_signal(self):
        original = self.operations
        for value, reason in ((None, 'missing explicit trial boot capability'),
                              ({}, 'missing explicit trial boot capability'),
                              ('boot', 'no-op trial boot declaration'), ('launch', 'no-op trial launch transport')):
            with self.subTest(value=value):
                def bind(*args, **kwargs):
                    if not isinstance(value, str):
                        return value
                    result = original(*args, **kwargs)
                    result[value] = lambda *a, **kw: None
                    return result
                self.io.bind_arm_operations = bind
                self.assert_zero_trial_actions(reason)

    def test_wrong_config_digest_refuses_before_signal(self):
        self.manifest['arms'][d.ATTENTION]['config']['sha256'] = '0' * 64
        self.assert_zero_trial_actions('pin mismatch')

    def test_five_leg_workload_refused_by_name(self):
        def five_leg_workload(*args, **kwargs):
            self.fail('five_leg_workload must never be invoked')
        self.io.bind_arm_operations = five_leg_workload
        self.assert_zero_trial_actions('TRIAL_ROUTE_CONFUSION: five_leg_workload belongs to restore v3 five-leg')

    def test_other_route_lock_refused_by_name(self):
        entry = self.manifest['arms'][d.ATTENTION]
        config = json.loads(Path(entry['config']['path']).read_bytes())
        config['trial_lock_path'] = 'run/trial-spill40-supervisor.lock'
        entry['config'] = self.ref(json.dumps(config).encode())
        self.assert_zero_trial_actions('TRIAL_ROUTE_CONFUSION: trial-spill40-supervisor.lock belongs to restore v3 five-leg')

    def test_supervisor_without_accepted_in_process_hold_refuses(self):
        del self.inventory['supervisor_hold_receipt']
        self.io.bind_generation_signal.side_effect = None
        self.io.bind_generation_signal.return_value = {'protocol': 'supervisor-in-process-generation-hold-v1'}
        self.assert_zero_trial_actions('SUPERVISOR_GENERATION_HOLD_UNAVAILABLE')

    def test_production_generation_history_refusals_preserved(self):
        for reason in d.HISTORY_REFUSALS:
            with self.subTest(reason=reason):
                self.io.bind_generation_signal.side_effect = None
                self.io.bind_generation_signal.return_value = {'refusal': reason}
                self.assert_zero_trial_actions(reason)

    def test_captured_launch_boundary_refuses_missing_wrong_or_competing_values(self):
        cases = (
            lambda p: p.pop('state'),
            lambda p: p.update(lock='/mnt/srcds/Strata/run/mixed-supervisor.lock'),
            lambda p: p['sockets'].__setitem__(0, 'run/trial-spill40.sock'),
            lambda p: p['server_exec']['argv'].__delitem__(slice(-2, None)),
            lambda p: p['server_exec']['argv'].__setitem__(-1, '8019'),
            lambda p: p['server_exec']['argv'].extend(['--port', '8095']),
            lambda p: p['server_exec']['argv'].extend(['--config', '/wrong/config.json']),
            lambda p: p['server_exec']['env'].update(STRATA_PORT='8019'),
            lambda p: p.update(generation_limit=2),
        )
        for change in cases:
            with self.subTest(change=change):
                self.setUp()
                self.launch_plan_change = change
                self.run_block()
                self.assertNotIn(d.ATTENTION, self.events)
                self.assertEqual(self.receipt(d.ATTENTION)['requests_sent'], 0)
                self.assertEqual(self.initial_signals, 1)

    def test_generation_ownership_refuses_changed_listener_or_socket(self):
        for change in (lambda x: x['listeners'][0].update(port=8019),
                       lambda x: x['sockets'][0].update(owner=[30, 40]),
                       lambda x: x.update(generation=2)):
            with self.subTest(change=change):
                self.setUp()
                self.ownership_change = change
                self.run_block()
                self.assertEqual(self.receipt(d.ATTENTION)['requests_sent'], 0)
                self.assertEqual(self.events.count('trial_teardown:' + d.ATTENTION), 1)
                self.assertEqual(self.stop.call_count, 1)

    def test_trial_teardown_failure_never_uses_production_signal_worker(self):
        self.teardown_fault = True
        result = self.run_block()
        self.assertIn('trial teardown did not verify', result['block_error'])
        self.assertNotIn(d.SELECTOR, self.events)
        self.stop.assert_called_once()

    def test_worker_delivery_states_have_exact_recovery_entry_counts(self):
        for state, signals, entries in ((d.NOT_SENT, 0, 0), (d.DELIVERED, 1, 1), (d.DELIVERY_UNKNOWN, 1, 1)):
            with self.subTest(state=state):
                self.setUp()
                observed = self.observe_pre_guard_boundary(lambda *_: None)
                self.delivery = state
                if state == d.NOT_SENT:
                    with self.assertRaisesRegex(d.StopPhaseRefused, 'NOT_SENT: fixture pre-delivery refusal'):
                        d.dispatch(self.io, *self.release())
                else:
                    self.assertEqual(self.run_block()['recovery_entries'], entries)
                observed.accepted.assert_called_once()
                self.stop.assert_called_once()
                self.assertEqual(self.initial_signals, signals)
                rec = d.OUT / 'records'
                self.assertEqual(json.loads((rec / 'initial_delivery_result.json').read_bytes())['delivery'], state)
                self.assertEqual(int((rec / 'checked_recovery_entry.json').exists()), entries)
                self.assertEqual(self.events.count('launch'), entries)
                if state == d.DELIVERY_UNKNOWN:
                    self.assertFalse(set(d.REGISTRY) & set(self.events))

    def test_signal_worker_checks_deadline_at_delivery_boundary(self):
        self.delivery_advance = 0
        with self.assertRaisesRegex(d.StopPhaseRefused, 'no positive signal budget'):
            d.dispatch(self.io, *self.release())
        self.stop.assert_called_once()
        self.assertEqual(self.initial_signals, 0)
        self.assertFalse((d.OUT / 'records/checked_recovery_entry.json').exists())

    def test_fresh_controller_holds_after_possible_delivery(self):
        rec = d.OUT / 'records'
        rec.mkdir(parents=True)
        d._write(rec / 'initial_delivery_possible.json', {'delivery': d.DELIVERY_UNKNOWN})
        self.no_stop(d.Refused)
        self.assertEqual(self.events, [])

    def test_receipt_syncs_file_then_containing_directory(self):
        import stat
        actual = os.fsync
        syncs = []
        def synced(fd):
            syncs.append(stat.S_ISDIR(os.fstat(fd).st_mode))
            actual(fd)
        with patch.object(os, 'fsync', side_effect=synced):
            d._write(self.root / 'durable.json', {'delivery': d.NOT_SENT})
        self.assertEqual(syncs, [False, True])

    def test_mock_sleep_cannot_fake_recovery_health_spacing(self):
        def bind(*args, **kwargs):
            result = self.recovery(*args, **kwargs)
            first = result['health_probe']
            def probe(*args, **kwargs):
                self.io.sleep = Mock()
                return first(*args, **kwargs)
            result['health_probe'] = probe
            return result
        self.io.bind_recovery.side_effect = bind
        result = self.run_block()
        self.assertIn('sample spacing did not elapse', result['recovery_error'])
        self.io.complete_swift.assert_not_called()

    def assert_bad_trial_pins(self, bad_pins):
        entry = self.manifest['arms'][d.ATTENTION]
        original = json.loads(Path(entry['config']['path']).read_bytes())
        raw = d._read_pin(d.RUNNER, d.PINS[d.RUNNER])
        for key, wrong in bad_pins.items():
            missing = original.copy()
            missing.pop(key)
            for config in (missing, {**original, key: wrong}):
                with self.subTest(key=key, value=config.get(key)):
                    with self.assertRaisesRegex(ValueError, 'pinned config differs from the frozen control transform'):
                        private.bind(d.RUNNER, raw, entry, d.OUT / 'arms' / d.ATTENTION, json.dumps(config).encode())

    def test_selector_proof_is_written_for_successful_mode_zero(self):
        self.assertEqual(self.run_block()['arms'][d.SELECTOR], 'passed')
        path = d.OUT / 'arms' / d.SELECTOR / 'records/selector_mode_zero_evidence.json'
        warmup, *repeats = json.loads(path.read_bytes())
        self.assertIn('source-inferred qsa_block_scores fallback', warmup['scope'])
        self.assertIsNone(warmup['marker_raw_offsets'])
        self.assertEqual(len(repeats), 4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
