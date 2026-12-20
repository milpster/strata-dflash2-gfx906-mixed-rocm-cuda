"""Offline mocked tests for the held-arm diagnostic collector."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.dont_write_bytecode = True

import collector_arm06 as A6
import collector_arm07 as A7
import collector_common as C
import collector_main as M
import collector_pins as P

HERE = Path(__file__).resolve().parent


def owner_write(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_bytes(raw)
    os.chmod(path, 0o600)
    return path


def _symbol_for_route(route):
    symbols = A7.ROUTE_TO_EMITTED_SYMBOLS.get(route)
    if not symbols:
        return route
    return sorted(symbols)[0]


def packet_text(route, block, grid, dispatch_id=1, pid=1234, tid=7, packet_dispatch_id=None):
    grid_raw = [g * w for g, w in zip(grid, block)]
    symbol = _symbol_for_route(route)
    packet_id = dispatch_id if packet_dispatch_id is None else packet_dispatch_id
    prefix = f":1:1: 1: 1 us: [pid:{pid} tid:0x{tid:x}]"
    return (
        f"{prefix} dispatch_id=0x{dispatch_id:x} ShaderName : {symbol}\n"
        f"{prefix} dispatch_id=0x{packet_id:x} HWq=0x8000000000000001, "
        "Dispatch Header = 0x1 (type=2, barrier=0, acquire=0, release=0), setup=1, "
        f"grid=[{grid_raw[0]}, {grid_raw[1]}, {grid_raw[2]}], "
        f"workgroup=[{block[0]}, {block[1]}, {block[2]}], "
        "private_seg_size=0, group_seg_size=0, "
        f"kernel_obj=0x7f{dispatch_id:04x}1000, kernarg_address=0x7f{dispatch_id:04x}2000, "
        f"completion_signal=0x7f{dispatch_id:04x}3000\n"
    )


def fixture_completion_evidence(E):
    return {f"fixture:{name}": {"launch_status": "ok", "sync_status": "ok",
                                "readback_status": "ok", "reviewed_ref": "test-reviewed"}
            for name in E.FIXTURE_NAMES}


def build_iq_raw(E, arm, with_dispatch=True):
    parts = []
    seq = 1
    fx = E.ARM07_FIXTURE[arm]
    for name in E.FIXTURE_NAMES:
        parts.append(f'case begin {name}\n')
        parts.append(packet_text(fx['route'], fx['block'], fx['grid'], dispatch_id=seq))
        seq += 1
        parts.append(packet_text('quantize_q8_1_kernel', (32, 1, 1), (1, 1, 1),
                                 dispatch_id=seq))
        seq += 1
        parts.append(packet_text('mmvq_multi_kernel<16,1,false,true>', (32, 1, 1), (1, 1, 1),
                                 dispatch_id=seq))
        seq += 1
        parts.append(packet_text('native_mmvq_wave_kernel<IQ4XSTraits,1,1,false>',
                                 (32, 1, 1), (1, 1, 1), dispatch_id=seq))
        seq += 1
        parts.append(f"{name:<8} type 40   32 x   256  dequant rel 0.00e+00  "
                     f"mmvq rel 0.00e+00 (ncols 1..8)  ok\n")
        parts.append(f'case end {name}\n')
    for cid in E.CASE_IDS:
        ex = E.ARM07_SYNTHETIC[arm][cid]
        parts.append(f'case begin {cid}\n')
        parts.append(packet_text(ex['route'], ex['block'], ex['grid'], dispatch_id=seq))
        seq += 1
        if cid.startswith('3f flat-f16'):
            split = cid.split()
            parts.append("nvfp4-synth flat f16 scale   n_blocks 5 (odd)  ok\n")
            parts.append(f"3f {split[1]} count {split[3]} ok\n")
        elif cid.startswith('3f flat-f32'):
            parts.append("nvfp4-synth flat f32         n_blocks 5 (odd)  ok\n")
            parts.append(f"3f flat-f32 count {cid.split()[3]} ok\n")
        elif cid.startswith('3f gate-up'):
            split = cid.split()
            parts.append("nvfp4-synth gu   f16 tail    total 15 (odd)   ok\n")
            parts.append(f"3f {split[1]} rows {split[3]} per-row {split[5]} ok\n")
        else:
            parts.append("q2_0-synth  flat f32         n_blocks 3 (odd)  ok\n")
        parts.append(f'case end {cid}\n')
    parts.append("iq_parity: 0 failures\n")
    raw = ''.join(parts).encode('ascii')
    if not with_dispatch:
        raw = raw.replace(b'dispatch_id=', b'did=')
    return raw


def build_q2_raw(E, arm, markers=True):
    expected = E.ARM07_HIP_Q2[arm]
    body = (packet_text(expected['route'], expected['block'], expected['grid'], dispatch_id=1)
            + 'hip_q2_zero: 1024 values, 0 failures\n')
    if markers:
        body = 'case begin hip_q2_zero\n' + body + 'case end hip_q2_zero\n'
    return body.encode('ascii')


def clean_integrity():
    return {'eof_complete': True, 'ordering_verified': True}


def strip_markers(raw):
    return b''.join(line for line in raw.splitlines(True)
                    if not line.startswith(b'case begin ')
                    and not line.startswith(b'case end '))


def make_caps(E, arm, exact, fixture_ev, device, staging_root=None,
              run_id='test-run-1', raw_iq=None, raw_q2=None):
    raw_iq = build_iq_raw(E, arm) if raw_iq is None else raw_iq
    raw_q2 = build_q2_raw(E, arm) if raw_q2 is None else raw_q2
    parsed_iq = A7.evaluate_iq_capture(
        raw_iq, arm, probe_exit=0, device_id=device['id'], exact_proof=exact,
        fixture_completion_evidence=fixture_ev, capture_integrity=clean_integrity())
    parsed_q2 = A7.evaluate_q2zero_capture(
        raw_q2, arm, probe_exit=0, device_id=device['id'],
        capture_integrity=clean_integrity())
    verdict_path = None
    if staging_root is not None:
        stage = Path(staging_root) / arm
        stage.mkdir(parents=True, exist_ok=True, mode=0o700)
        verdict_path = A7.write_case_verdicts(stage, arm, run_id, parsed_iq, parsed_q2)
        C.validate_case_verdicts(verdict_path, arm=arm)
    caps = {}
    for name, raw, parsed in (('iq_parity', raw_iq, parsed_iq),
                              ('hip_q2_zero', raw_q2, parsed_q2)):
        sampling = C.ResourceSampler(interval_s=0.05, device=device).start().stop()
        if name == 'hip_q2_zero':
            exe = P.OFF_HIP_Q2 if arm == 'OFF' else P.ON_HIP_Q2
            exe_sha = P.OFF_HIP_Q2_SHA if arm == 'OFF' else P.ON_HIP_Q2_SHA
        else:
            exe = P.OFF_IQ if arm == 'OFF' else P.ON_IQ
            exe_sha = P.OFF_IQ_SHA if arm == 'OFF' else P.ON_IQ_SHA
        caps[name] = {
            'raw': raw, 'raw_sha256': C.sha_bytes(raw), 'raw_bytes': len(raw),
            'parsed': parsed, 'status': parsed.get('status'),
            'collector_status': 'ok', 'integrity': 'ok',
            'eof_complete': True, 'ordering_verified': True, 'collector_exit': 0,
            'probe_exit': 0, 'signal': None, 'timeout': False,
            'sampling': sampling,
            'case_verdicts_path': str(verdict_path) if verdict_path else None,
            'integrity_record': {
                'schema': 'wave64-gate-collector-integrity-v1', 'arm': arm,
                'capture': name, 'sampling': sampling,
                'executable': str(exe), 'executable_sha256': exe_sha,
                'raw_sha256': C.sha_bytes(raw), 'raw_bytes': len(raw),
                'collector_status': 'ok',
                'integrity': 'ok', 'eof_complete': True, 'ordering_verified': True,
                'collector_exit': 0, 'probe_exit': 0, 'signal': None, 'timeout': False,
            },
        }
    return caps


class CollectorPinAndIdleTests(unittest.TestCase):
    def test_pin_manifest_and_device_refusals(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            target = owner_write(root / 'file.bin', b'abc')
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_PACKAGE_DRIFT'):
                P.verify_file(target, '0' * 64, 'synthetic')
            self.assertEqual(P.verify_file(target, hashlib.sha256(b'abc').hexdigest(),
                                           'synthetic')['bytes'], 3)
            manifest_dir = root / 'pkg'
            manifest_dir.mkdir(mode=0o700)
            entry = owner_write(manifest_dir / 'entry.txt', b'data')
            digest = hashlib.sha256(b'data').hexdigest()
            manifest = owner_write(manifest_dir / 'SHA256SUMS',
                                   f'{digest}  entry.txt\n'.encode('ascii'))
            msha = C.sha_bytes(manifest.read_bytes())
            rows = P.verify_manifest(manifest_dir, msha, 1, 'synthetic')
            self.assertIn('entry.txt', rows)
            bad = owner_write(manifest_dir / 'bad-SHA256SUMS',
                              f'{digest}  missing.txt\n'.encode('ascii'))
            bad_manifest = manifest_dir / 'SHA256SUMS'
            owner_write(bad_manifest, bad.read_bytes())
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_PACKAGE_DRIFT'):
                P.verify_manifest(manifest_dir, msha, 1, 'synthetic')
            fake_dev = root / 'dev'
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_PRESTART'):
                device = P.verify_device_presence(sysfs_nodes=root / 'no-sysfs', dev_root=fake_dev)
                C.need(device['pinned'], 'REFUSE_PRESTART', 'device absent')

    def test_timeout_pin_and_frozen_check_before_live_prereqs(self):
        record = P.verify_timeout()
        self.assertEqual(record['version'], P.TIMEOUT_VERSION)
        self.assertEqual(record['sha256'], P.TIMEOUT_SHA)
        self.assertTrue(Path(record['real_path']).is_file())
        with mock.patch.object(P, 'verify_frozen_packages',
                               side_effect=C.Refusal('REFUSE_PACKAGE_DRIFT: synthetic')) as frozen, \
             mock.patch.object(P, 'verify_arm_pins') as arms:
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_PACKAGE_DRIFT'):
                P.verify_live_prerequisites()
            self.assertEqual(frozen.call_count, 1)
            arms.assert_not_called()

    def test_arm07_config_drift_refusal(self):
        C_H, E = P.load_harness()
        record = C_H.record_for('07')
        bad = json.loads(json.dumps(record))
        bad['roles']['qualification']['config_sha256'] = '0' * 64
        with mock.patch.object(C_H, 'record_for', return_value=bad):
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_BINDING_DRIFT'):
                A7._verified_serving_source()

    def test_prod_active_listener_socket_and_state_refusals(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            ok = C.prod_idle_check(run_dir=root, rows=[], listener_output='',
                                   sockets=[], state_files=[])
            self.assertTrue(ok['ok'])
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_PROD_LISTENING'):
                C.prod_idle_check(run_dir=root, rows=[], listener_output='LISTEN 0 128 127.0.0.1:8009',
                                  sockets=[], state_files=[])
            state = owner_write(root / 'state.json',
                                json.dumps({'supervisor_pid': 4242}).encode('ascii'))
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_PROD_ACTIVE'):
                C.prod_idle_check(run_dir=root, rows=[{'pid': 4242, 'argv': ['x']}],
                                  listener_output='', sockets=[], state_files=[state])
            self.assertTrue(C.prod_idle_check(run_dir=root, rows=[], listener_output='',
                                              sockets=[root / 'residual.sock'],
                                              state_files=[])['ok'])
            (root / 'residual.sock').write_text('x')
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_STATE_INCONSISTENT'):
                C.prod_idle_check(run_dir=root, rows=[], listener_output='',
                                  sockets=[root / 'residual.sock'], state_files=[])
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_PROD_ACTIVE'):
                C.prod_idle_check(run_dir=root, rows=[{'pid': 7, 'argv': ['/x/strata', '--serve']}],
                                  listener_output='', sockets=[], state_files=[])

    def test_refuse_if_prod_up_shortcuts_live_probe(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            out = Path(tmp) / 'out'
            with mock.patch.object(C, 'prod_idle_check',
                                   side_effect=C.Refusal('REFUSE_PROD_ACTIVE: synthetic prod up')), \
                 mock.patch.object(P, 'verify_live_prerequisites', return_value={'device': {}}):
                with self.assertRaisesRegex(C.Refusal, 'REFUSE_PROD_ACTIVE'):
                    A6.run_live_probe(str(out), C.StopControl(Path(tmp) / 'STOP'))
            self.assertFalse(out.exists())

    def test_process_identity_uses_proc_exe_and_cmdline(self):
        pid = os.getpid()
        exe = Path(os.readlink(f'/proc/{pid}/exe'))
        digest = C.sha_file(exe)
        rec = C.verify_process_identity(pid, exe, digest)
        self.assertEqual(rec['exe_path'], str(exe))
        self.assertEqual(rec['exe_sha256'], digest)
        self.assertTrue(rec['cmdline'])
        with self.assertRaisesRegex(C.Refusal, 'REFUSE_IDENTITY'):
            C.verify_process_identity(pid, exe, '0' * 64)
        with self.assertRaisesRegex(C.Refusal, 'REFUSE_IDENTITY'):
            C.verify_process_identity(pid, exe, digest, cmdline_contains=['no-such-arg'])

    def test_sampler_schema_validation_and_refusal(self):
        device = {'gfx': 'gfx906', 'pinned': True, 'id': 'gfx906:test-node'}
        record = C.ResourceSampler(interval_s=0.05, device=device).start().stop()
        C.validate_measurement_record(record)
        self.assertGreaterEqual(record['sample_count'], 1)
        self.assertIn('peak_note', record)
        with self.assertRaisesRegex(C.Refusal, 'REFUSE_MEASUREMENT'):
            C.validate_measurement_record(dict(record, sample_count=0))
        with self.assertRaisesRegex(C.Refusal, 'REFUSE_MEASUREMENT'):
            C.validate_measurement_record(dict(record, device_identity={'gfx': 'gfx906'}))

    def test_restore_verify_records_timing_and_refuses_bad_completion(self):
        device = {'gfx': 'gfx906', 'pinned': True, 'id': 'gfx906:test-node'}
        sampling = C.ResourceSampler(interval_s=0.05, device=device).start().stop()
        body = {'model': A7.MODEL,
                'choices': [{'message': {'content': 'Service is ready.'},
                             'finish_reason': 'stop'}],
                'usage': {'total_tokens': 9}}
        response = {'ok': True, 'http_status': 200, 'json': body, 'body': b'{}'}
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            out = Path(tmp) / 'restore_out'
            C.ensure_output_root(out)
            records = C.child_dir(out, 'records')
            measurements = {
                'schema': 'wave64-window-measurements-v1', 'run_id': 'r1', 'arm': '07',
                'collector_window': {'started_unix': 1000.0, 'finished_unix': 1100.0,
                                     'elapsed_seconds': 100.0},
                'sampler': sampling, 'executions': {}, 'restore_timing': None,
            }
            C.write_json_owner(records / 'window_measurements.json', measurements)
            with mock.patch.object(C, 'http_post_local', return_value=response):
                code = M.run(['restore-verify', '--out', str(out),
                              '--stop-started-unix', '900',
                              '--window-started-unix', '950'])
            self.assertEqual(code, M.EXIT_PASS)
            timing = json.loads((records / 'restore_timing.json').read_bytes())
            self.assertTrue(timing['ok'])
            self.assertEqual(timing['stop_started_unix'], 900.0)
            self.assertTrue(timing['stop_to_verified_restore_seconds'] >= 0)
            self.assertTrue(timing['whole_window_seconds'] >= 0)
            updated = json.loads((records / 'window_measurements.json').read_bytes())
            self.assertEqual(updated['restore_timing']['verification_sha256'],
                             timing['verification_sha256'])
            bad_out = Path(tmp) / 'restore_bad'
            bad_body = {'model': A7.MODEL,
                        'choices': [{'message': {'content': '   '}}]}
            with mock.patch.object(C, 'http_post_local',
                                   return_value=dict(response, json=bad_body)):
                code = M.run(['restore-verify', '--out', str(bad_out)])
            self.assertEqual(code, M.EXIT_REFUSED)


class StopAndDeadlineTests(unittest.TestCase):
    def test_stop_file_and_cli_stop_exit(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            stop_file = root / 'STOP'
            control = C.StopControl(stop_file)
            control.check()
            stop_file.write_text('stop')
            self.assertIn('stop file', control.requested())
            with self.assertRaises(C.StopRequested):
                control.check()
            out = root / 'cli_out'
            code = M.run(['arm06-diagnostic', '--out', str(out), '--stop-file', str(stop_file)])
            self.assertEqual(code, M.EXIT_STOPPED)
            status = json.loads((out / 'records/collector_run_status.json').read_bytes())
            self.assertEqual(status['result'], 'stopped')
            self.assertEqual(status['exit'], M.EXIT_STOPPED)

    def test_bounded_timeout_kills_process_group(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            out = Path(tmp) / 'probe.raw.log'
            argv = [sys.executable, '-B', '-c', 'import time; time.sleep(30)']
            started = time.monotonic()
            res = C.run_bounded(argv, timeout_s=0.5, stdout_path=out, kill_grace_s=1.0)
            elapsed = time.monotonic() - started
            self.assertTrue(res['timeout'])
            self.assertLess(elapsed, 5.0)
            self.assertTrue(out.is_file())
            self.assertIsNone(res['cancelled'] or None)

    def test_run_bounded_stop_control_cancels(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            stop_file = root / 'STOP'
            stop_file.write_text('stop')
            control = C.StopControl(stop_file)
            out = root / 'probe.raw.log'
            argv = [sys.executable, '-B', '-c', 'import time; time.sleep(30)']
            res = C.run_bounded(argv, timeout_s=10, stdout_path=out, kill_grace_s=1.0,
                                stop_control=control)
            self.assertTrue(res['cancelled'])
            self.assertFalse(res['timeout'])


class Arm06OfflineTests(unittest.TestCase):
    LOAD = "prefill gemm: rocBLAS tuning enabled (115 rows, 94 with a solution, gfx906, rocBLAS 4.1.0.cefa4a9b-dirty)"
    PIN = "prefill gemm: STRATA_PREFILL_ATOMICS=not_allowed: this tuned rocBLAS handle's GEMMs run with atomics disallowed (the pin took)"
    PICK = "prefill gemm: rocBLAS solution 605556491 for T=65 N=2560 K=640 ldy=2560"
    SUMMARY = "prefill gemm: rocBLAS tuning summary tuned_launches=1 fallbacks=0"
    DEVICE = 'gfx906:node0:domain0:loc0+node1:domain1:loc1'
    HANDLE = 'rocblas-handle-observed-7'

    def _fixture(self, root):
        log = owner_write(root / 'engine.log',
                          b'engine started: synth\n' + self.LOAD.encode() + b'\n'
                          + self.PIN.encode() + b'\n' + self.PICK.encode() + b'\n'
                          + self.SUMMARY.encode() + b'\n')
        raw = log.read_bytes()
        pick = (self.PICK + '\n').encode()
        start = raw.index(pick)
        row = {
            'phase': 'request', 'request_number': 1, 'request_scoped': True, 'ordinal': 1,
            'T': 65, 'N': 2560, 'K': 640, 'ldy': 2560, 'handle': self.HANDLE,
            'device': self.DEVICE, 'row_type': 'numeric', 'row_line': 58,
            'bucket': 128, 'solution': 605556491, 'disposition': 'accepted', 'cache_hit': False,
            'refusal_status': None, 'refusal_ordinal': None, 'quiet_suppressed': False,
            'log': {'path': str(log), 'sha256': C.sha_bytes(raw), 'offset': start,
                    'length': len(pick)},
        }
        obs = owner_write(root / 'observer.jsonl',
                          (json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode())
        return log, obs, start, start + len(pick), row

    def test_observer_witness_and_parity_validate_against_harness(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            log, obs, start, end, row = self._fixture(root)
            result = A6.evaluate_observer_rows(
                obs, log, start, end, self.DEVICE, self.HANDLE,
                P.ARM06_ENGINE_SHA, P.HELPER_SHA)
            self.assertEqual(len(result['witness']['rows']), 1)
            self.assertEqual(result['witness']['request_counts']['accepted'], 1)
            parity = A6.build_parity_from_witness(
                result['witness'], {'path': str(log), 'sha256': C.sha_file(log)},
                P.ARM06_ENGINE_SHA, P.HELPER_SHA)
            self.assertEqual(parity['down_solution'], 605556491)
            self.assertEqual(parity['T'], 65)
            bad = dict(row)
            bad['solution'] = 605556492
            bad_obs = owner_write(root / 'bad.jsonl', (json.dumps(bad) + '\n').encode())
            with self.assertRaises(C.Refusal):
                A6.evaluate_observer_rows(bad_obs, log, start, end, self.DEVICE,
                                          self.HANDLE, P.ARM06_ENGINE_SHA, P.HELPER_SHA)
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_OBSERVER'):
                A6.evaluate_observer_rows(obs, log, start, end, self.DEVICE,
                                          'different-handle', P.ARM06_ENGINE_SHA,
                                          P.HELPER_SHA)
            owner_write(root / 'other.log', log.read_bytes())
            wrong_log = dict(row)
            wrong_log['log'] = dict(row['log'], path=str(root / 'other.log'))
            wrong_obs = owner_write(root / 'wrong_log.jsonl',
                                    (json.dumps(wrong_log) + '\n').encode())
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_OBSERVER'):
                A6.evaluate_observer_rows(wrong_obs, log, start, end, self.DEVICE,
                                          self.HANDLE, P.ARM06_ENGINE_SHA, P.HELPER_SHA)
            E = P.load_harness()[1]
            with self.assertRaises(E.EvidenceRefusal):
                E.validate_arm06_parity(dict(parity, bucket=256), root)

    def test_observer_requires_pinned_review_approval_and_live_provenance(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            log, obs, start, end, row = self._fixture(root)
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_OBSERVER_UNREVIEWED'):
                P.verify_arm06_observer_approval(obs)
            approval = owner_write(
                root / 'approval.json',
                json.dumps({'approved': True, 'observer_sha256': C.sha_file(obs),
                            'reviewed_by': 'reviewer', 'review_ref': 'review-1'}).encode())
            with mock.patch.object(P, 'ARM06_APPROVED_OBSERVER_SHA', C.sha_file(obs)), \
                 mock.patch.object(P, 'ARM06_OBSERVER_APPROVAL_PATH', str(approval)), \
                 mock.patch.object(P, 'ARM06_OBSERVER_APPROVAL_SHA', C.sha_file(approval)):
                record = P.verify_arm06_observer_approval(obs)
                self.assertEqual(record['observer_sha256'], C.sha_file(obs))
                self.assertEqual(record['approval']['review_ref'], 'review-1')
                handle = A6._observer_provenance_from_artifact(obs, self.DEVICE)
                self.assertEqual(handle, self.HANDLE)
                with self.assertRaisesRegex(C.Refusal, 'REFUSE_OBSERVER'):
                    A6._observer_provenance_from_artifact(obs, 'gfx906:other')
            env = {'HIP_VISIBLE_DEVICES': '0', 'CUDA_VISIBLE_DEVICES': '0',
                   'HSA_OVERRIDE_GFX_VERSION': '9.0.6'}
            device = {'gfx': 'gfx906', 'pinned': True, 'id': self.DEVICE}
            with mock.patch.object(C, 'capture_effective_env', return_value=env), \
                 mock.patch.object(C, 'device_identity', return_value=device):
                captured = A6.capture_device_provenance(1234)
            self.assertEqual(captured['device_provenance'], self.DEVICE)
            with mock.patch.object(C, 'capture_effective_env', return_value=env), \
                 mock.patch.object(C, 'device_identity',
                                   return_value={'gfx': 'gfx906', 'pinned': False,
                                                 'id': 'gfx906:absent'}):
                with self.assertRaisesRegex(C.Refusal, 'REFUSE_IDENTITY'):
                    A6.capture_device_provenance(1234)

    def test_fail_closed_coverage_unobservable_and_config(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            log, obs, start, end, row = self._fixture(root)
            info = A6.parse_stock_evidence(log, start, end)
            verdict, status = A6.fail_closed_verdict(root, info, 'a' * 64)
            self.assertEqual(verdict['status'], 'fail')
            self.assertFalse(verdict['coverage_complete'])
            self.assertEqual(verdict['named_failure_reason'], A6.COVERAGE_UNOBSERVABLE)
            self.assertEqual(status['code'], 'coverage_unobservable')
            self.assertFalse((root / 'witness.jsonl').exists())
            self.assertFalse((root / 'parity.json').exists())
            rows = A6._fail_closed_rows('run-1', A6.COVERAGE_UNOBSERVABLE)
            tsv = A6.write_case_verdicts(root / 'verdict_out', 'run-1', rows)
            checked = C.validate_case_verdicts(tsv, arm='06')
            self.assertEqual(checked['verdicts'], ['fail'])
            out = root / 'offline_report'
            report, cov = A6.prepare_offline_report(out)
            self.assertEqual(cov['code'], 'coverage_unobservable')
            cfg = json.loads((out / 'config/arm06-verbose-probe.config.json').read_bytes())
            self.assertEqual(cfg['env']['STRATA_ROCBLAS_VERBOSE'], '1')
            self.assertNotIn('STRATA_ROCBLAS_VERBOSE', cfg.get('env_unset', []))
            code = M.run(['arm06-offline-report', '--out', str(root / 'cli_report')])
            self.assertEqual(code, M.EXIT_FAILED)

    def test_probe_payload_is_65_tokens(self):
        self.assertEqual(A6.probe_token_count(), 65)
        payload = A6.probe_payload()
        self.assertEqual(payload['max_tokens'], 1)

    def _run_live_probe_mocked(self, root, events=None, samplers=None,
                               engine_alive=None):
        events = events if events is not None else []
        samplers = samplers if samplers is not None else []
        alive = engine_alive if engine_alive is not None else {'value': True}
        out = root / 'arm06_live_out'
        log_path = out / 'logs/engine.log'
        config_path = out / 'config/arm06-verbose-probe.config.json'
        state_path = root / 'trial-state.json'
        owner_write(state_path, json.dumps({
            'engine_pid': 111, 'engine_start': 100,
            'helper_pid': 222, 'helper_start': 200,
            'server_pid': 333, 'server_start': 300,
        }).encode('ascii'))
        env = dict(A6.EXPECTED_RUNTIME_ENV)
        env.update({'HIP_VISIBLE_DEVICES': '0', 'CUDA_VISIBLE_DEVICES': '0'})
        device = {'gfx': 'gfx906', 'pinned': True, 'id': self.DEVICE,
                  'ordinals': [0, 1], 'visibility_env': {
                      'HIP_VISIBLE_DEVICES': '0', 'CUDA_VISIBLE_DEVICES': '0',
                      'HSA_OVERRIDE_GFX_VERSION': '9.0.6'}}

        def launch_trial_lane(config, launcher_set, output_dir, stop_control, timeout_s=900):
            owner_write(log_path, b'engine started: synth\n')
            alive['value'] = True
            return {'handle': 1}

        def verify_identity(pid, expected_exe, expected_sha, cmdline_contains=None):
            return {'pid': pid, 'exe_path': str(expected_exe),
                    'exe_sha256': expected_sha,
                    'start_ticks': 100 if pid == 111 else 200,
                    'cmdline': [str(expected_exe), '--serve']}

        def process_identity(pid):
            return {'pid': pid, 'exe_path': str(P.SERVER_SCRIPT),
                    'start_ticks': 300,
                    'cmdline': ['python3', str(P.SERVER_SCRIPT), '--config',
                                str(config_path), '--engine', 'strata']}

        def capture_env(pid):
            events.append('capture_env')
            if not alive['value']:
                raise AssertionError('capture_effective_env called after stop_trial_lane')
            return dict(env)

        def device_identity(visibility_env=None):
            events.append('device_identity')
            if not alive['value']:
                raise AssertionError('device_identity called after stop_trial_lane')
            return dict(device, visibility_env=visibility_env)

        def http_post(url, raw, timeout_s=None):
            with log_path.open('ab') as handle:
                handle.write(b'strata serve: prompt 65 tokens = 0 reused + 65\n')
            return {'http_status': 200, 'error': None,
                    'json': {'model': A6.MODEL, 'usage': {'total_tokens': 2},
                             'choices': [{'message': {'content': 'ok'}}]}}

        def stop_lane(handle, stop_control=None, timeout_s=140):
            events.append('stop_trial_lane')
            alive['value'] = False

        def parse_evidence(path, *args, **kwargs):
            raw = Path(path).read_bytes()
            return {
                'log_path': str(path), 'log_sha256': C.sha_bytes(raw), 'bytes': len(raw),
                'logcheck': {'launches': 1, 'fallbacks': 0, 'summaries': [],
                             'first_two_refusals': [], 'third_refusals': [],
                             'dedup_refusals': []},
                'events': [], 'observed_counts': {'pick': 0, 'default': 0, 'refused': 0},
                'request_observed_counts': {'pick': 0, 'default': 0, 'refused': 0},
                'offset_before': 0, 'offset_after': len(raw),
                'serve_spans': [((65, 0, 65), [0, len(raw)])],
                'serve_records': [(65, 0, 65)],
            }

        class TrackingSampler(C.ResourceSampler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.device_at_start = self.device
                self.device_at_stop = None
                samplers.append(self)

            def stop(self):
                self.device_at_stop = self.device
                events.append('sampler_stop')
                return super().stop()

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(P, 'verify_live_prerequisites'))
            stack.enter_context(mock.patch.object(C, 'prod_idle_check'))
            stack.enter_context(mock.patch.object(
                A6, 'verbose_probe_config',
                return_value={'log': log_path,
                              'config': {'exe': str(P.ARM06_ENGINE), 'env': {}}}))
            stack.enter_context(mock.patch.object(
                A6, 'verified_source_config',
                return_value=({'roles': {'qualification': {
                    'environment': {'launcher_set': {}}}}},
                    {}, P.SERVER_SCRIPT, b'{}', {})))
            stack.enter_context(mock.patch.object(C, 'launch_trial_lane',
                                                  side_effect=launch_trial_lane))
            stack.enter_context(mock.patch.object(C, 'wait_health'))
            stack.enter_context(mock.patch.object(P, 'TRIAL_STATE', state_path))
            stack.enter_context(mock.patch.object(C, 'verify_process_identity',
                                                  side_effect=verify_identity))
            stack.enter_context(mock.patch.object(C, 'process_identity',
                                                  side_effect=process_identity))
            stack.enter_context(mock.patch.object(C, 'capture_effective_env',
                                                  side_effect=capture_env))
            stack.enter_context(mock.patch.object(C, 'device_identity',
                                                  side_effect=device_identity))
            stack.enter_context(mock.patch.object(C, 'http_post_local',
                                                  side_effect=http_post))
            stack.enter_context(mock.patch.object(C, 'stop_trial_lane',
                                                  side_effect=stop_lane))
            stack.enter_context(mock.patch.object(A6, 'parse_stock_evidence',
                                                  side_effect=parse_evidence))
            stack.enter_context(mock.patch.object(C, 'ResourceSampler', TrackingSampler))
            with self.assertRaises(A6.CoverageUnobservable):
                A6.run_live_probe(str(out), C.StopControl(root / 'STOP'))
        return out, device, env

    def test_live_probe_flow_validates_sampler_and_writes_fail_closed_records(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            out, device, env = self._run_live_probe_mocked(root)
            records = out / 'records'
            measurements = json.loads((records / 'window_measurements.json').read_bytes())
            C.validate_measurement_record(measurements['sampler'])
            self.assertEqual(measurements['sampler']['device_identity']['id'], self.DEVICE)
            self.assertTrue(measurements['sampler']['device_identity']['pinned'])
            verdict = json.loads((records / 'verbose_engagement_verdict.json').read_bytes())
            self.assertEqual(verdict['status'], 'fail')
            self.assertFalse(verdict['coverage_complete'])
            self.assertEqual(verdict['named_failure_reason'], A6.COVERAGE_UNOBSERVABLE)
            tsv = out / 'case-verdicts.tsv'
            self.assertEqual(str(tsv), verdict['case_verdicts'])
            checked = C.validate_case_verdicts(tsv, arm='06')
            self.assertEqual(checked['verdicts'], ['fail'])
            request = json.loads((records / 'verbose_engagement_request.json').read_bytes())
            self.assertEqual(request['device_provenance'], self.DEVICE)
            self.assertEqual(request['device_provenance_record']['id'], self.DEVICE)
            self.assertEqual(request['effective_child_env']['STRATA_ROCBLAS_VERBOSE'], '1')
            self.assertEqual(request['effective_child_env']['HIP_VISIBLE_DEVICES'], '0')
            self.assertFalse((out / 'witness.jsonl').exists())
            self.assertFalse((out / 'parity.json').exists())

    def test_live_probe_captures_env_and_device_before_stop_and_sampler_stop(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            events = []
            samplers = []
            alive = {'value': True}
            out, device, env = self._run_live_probe_mocked(
                root, events=events, samplers=samplers, engine_alive=alive)
            self.assertEqual(events.count('capture_env'), 1)
            self.assertEqual(events.count('device_identity'), 1)
            self.assertLess(events.index('capture_env'), events.index('device_identity'))
            self.assertLess(events.index('device_identity'), events.index('stop_trial_lane'))
            self.assertLess(events.index('stop_trial_lane'), events.index('sampler_stop'))
            self.assertEqual(len(samplers), 1)
            self.assertEqual(samplers[0].device_at_stop['id'], self.DEVICE)
            request = json.loads(
                (out / 'records/verbose_engagement_request.json').read_bytes())
            self.assertEqual(request['device_provenance'], self.DEVICE)
            self.assertEqual(request['effective_child_env']['LD_LIBRARY_PATH'],
                             env['LD_LIBRARY_PATH'])
            self.assertFalse(alive['value'])


class Arm07ParserAndBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.C_H, cls.E = P.load_harness()
        cls.exact = A7.exact_mode_proof()
        cls.emitted = A7.emitted_symbol_proof()
        cls.fixture_ev = fixture_completion_evidence(cls.E)

    def setUp(self):
        self.device = {'gfx': 'gfx906', 'pinned': True, 'id': 'gfx906:test-node',
                       'ordinals': [0, 1],
                       'visibility_env': {'HIP_VISIBLE_DEVICES': '0',
                                          'CUDA_VISIBLE_DEVICES': '0'}}

    def test_exact_mode_proof_is_derived_from_pinned_binaries(self):
        self.assertEqual(self.exact['status'], 'proved')
        for arm in ('OFF', 'ON'):
            proof = self.exact['arms'][arm]
            self.assertEqual(proof['status'], 'proved')
            self.assertEqual(proof['default_byte'], '01')
            self.assertGreaterEqual(proof['getter_call_sites'], 1)
            self.assertEqual(proof['setter_call_sites'], 0)
            self.assertTrue(proof['getter_references_g_multi_exact'])

    def test_parsers_accept_complete_matrix_and_refuse_bad_captures(self):
        for arm in ('OFF', 'ON'):
            raw = build_iq_raw(self.E, arm)
            parsed = A7.evaluate_iq_capture(
                raw, arm, probe_exit=0, device_id=self.device['id'],
                exact_proof=self.exact, capture_integrity=clean_integrity())
            self.assertEqual(parsed['status'], 'pass')
            self.assertEqual(len(parsed['cases']), 16)
            self.assertEqual(len(parsed['fixtures']), 10)
            self.assertTrue(parsed['ordering_ok'])
            self.assertEqual(parsed['marker_errors'], [])
            self.assertEqual(parsed['pairing_errors'], [])
            self.assertEqual(parsed['excluded_outside_packets'], [])
            first = parsed['cases'][0]
            self.assertEqual(first['pid'], 1234)
            self.assertEqual(first['tid'], '0x7')
            self.assertEqual(first['link'], A7.ATTRIBUTION_METHOD)
            self.assertIsNotNone(first['kernel_obj'])
            self.assertIsNotNone(first['completion_signal'])
            self.assertEqual(first['symbol_to_object_mapping']['basis'],
                             A7.ATTRIBUTION_METHOD)
            expected_symbol = _symbol_for_route(
                self.E.ARM07_SYNTHETIC[arm][first['case_id']]['route'])
            self.assertEqual(first['observed_symbol'], expected_symbol)
            self.assertEqual(first['shader_name'], expected_symbol)
            self.assertEqual(first['decoded_route'],
                             self.E.ARM07_SYNTHETIC[arm][first['case_id']]['route'])
            self.assertEqual(first['correlation_method'], A7.ATTRIBUTION_METHOD)
            self.assertTrue(first['correlation_basis'])
            self.assertEqual(first['marker_id'], first['case_id'])
            self.assertEqual(len(first['marker_range']), 2)
            self.assertEqual(len(first['shader_line_range']), 2)
            self.assertEqual(len(first['packet_line_range']), 2)
            self.assertEqual(first['raw']['observed_symbol'], expected_symbol)
            self.assertEqual(first['raw']['correlation_method'], A7.ATTRIBUTION_METHOD)
            self.assertEqual(first['raw']['marker_range'], first['marker_range'])
            fixture = parsed['fixtures'][0]
            self.assertEqual(fixture['status'], 'pass')
            self.assertEqual(fixture['fixture_completion_evidence']['source'],
                             'checked_probe_result_and_case_markers')
            self.assertEqual(fixture['launch_status'], 'ok')
            self.assertEqual(fixture['sync_status'], 'ok')
            self.assertEqual(fixture['readback_status'], 'ok')
            q2 = A7.evaluate_q2zero_capture(
                build_q2_raw(self.E, arm), arm, probe_exit=0,
                device_id=self.device['id'], capture_integrity=clean_integrity())
            self.assertEqual(q2['status'], 'pass')
            self.assertEqual(q2['row']['values'], 1024)
            self.assertEqual(q2['row']['marker_id'], 'hip_q2_zero')
            self.assertEqual(q2['row']['link'], A7.ATTRIBUTION_METHOD)
        off_raw = build_iq_raw(self.E, 'OFF')
        opposite = A7.evaluate_iq_capture(
            off_raw, 'ON', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(opposite['status'], 'fail')
        no_dispatch = A7.evaluate_iq_capture(
            build_iq_raw(self.E, 'OFF', with_dispatch=False), 'OFF', probe_exit=0,
            exact_proof=self.exact, capture_integrity=clean_integrity())
        self.assertEqual(no_dispatch['status'], 'pass')
        unproven_exact = A7.evaluate_iq_capture(
            off_raw, 'OFF', probe_exit=0, exact_proof={'status': 'unproven', 'arms': {}},
            capture_integrity=clean_integrity())
        self.assertEqual(unproven_exact['status'], 'inconclusive')
        incomplete = A7.evaluate_iq_capture(
            off_raw, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity={'eof_complete': False, 'ordering_verified': True})
        self.assertEqual(incomplete['status'], 'inconclusive')
        q2_incomplete = A7.evaluate_q2zero_capture(
            build_q2_raw(self.E, 'OFF'), 'OFF', probe_exit=0,
            capture_integrity={'eof_complete': True, 'ordering_verified': False})
        self.assertEqual(q2_incomplete['status'], 'inconclusive')
        no_packets = A7.evaluate_iq_capture(b'iq_parity: 0 failures\n', 'OFF', probe_exit=0,
                                            capture_integrity=clean_integrity())
        self.assertNotEqual(no_packets['status'], 'pass')
        duplicated = off_raw.replace(b'iq_parity: 0 failures\n',
                                     b'iq_parity: 0 failures\niq_parity: 0 failures\n')
        self.assertNotEqual(A7.evaluate_iq_capture(
            duplicated, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())['status'], 'pass')
        external = {f'fixture:{name}': {'launch_status': 'ok', 'sync_status': 'ok',
                                        'readback_status': 'ok',
                                        'reviewed_ref': 'fake-external'}
                    for name in self.E.FIXTURE_NAMES}
        no_markers = strip_markers(off_raw)
        substitute = A7.evaluate_iq_capture(
            no_markers, 'OFF', probe_exit=0, exact_proof=self.exact,
            fixture_completion_evidence=external, capture_integrity=clean_integrity())
        self.assertEqual(substitute['status'], 'inconclusive')
        bad_fixture = off_raw.replace(b'dequant rel 0.00e+00', b'dequant rel 0.50e+00', 1)
        rescued = A7.evaluate_iq_capture(
            bad_fixture, 'OFF', probe_exit=0, exact_proof=self.exact,
            fixture_completion_evidence=external, capture_integrity=clean_integrity())
        self.assertNotEqual(rescued['status'], 'pass')

    def test_marker_correlations_fail_closed_and_outside_packets(self):
        raw = build_iq_raw(self.E, 'OFF')
        define = self.device['id']
        parsed = A7.evaluate_iq_capture(raw, 'OFF', probe_exit=0, device_id=define,
                                        exact_proof=self.exact,
                                        capture_integrity=clean_integrity())
        self.assertEqual(parsed['status'], 'pass')
        missing_all = strip_markers(raw)
        self.assertEqual(A7.evaluate_iq_capture(
            missing_all, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())['status'], 'inconclusive')
        missing_one = raw.replace(b'case begin IQ2_XXS\n', b'', 1)
        self.assertEqual(A7.evaluate_iq_capture(
            missing_one, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())['status'], 'inconclusive')
        duplicate = raw.replace(b'case end IQ2_XXS\n',
                                b'case end IQ2_XXS\ncase end IQ2_XXS\n', 1)
        dup_parsed = A7.evaluate_iq_capture(
            duplicate, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(dup_parsed['status'], 'inconclusive')
        self.assertTrue(any('duplicate_marker' in err for err in dup_parsed['marker_errors']))
        reordered = raw.replace(b'case begin IQ2_XXS\n', b'CASE_SWAP_A\n', 1)
        reordered = reordered.replace(b'case begin IQ2_XS\n',
                                      b'case begin IQ2_XXS\n', 1)
        reordered = reordered.replace(b'CASE_SWAP_A\n', b'case begin IQ2_XS\n', 1)
        re_parsed = A7.evaluate_iq_capture(
            reordered, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(re_parsed['status'], 'inconclusive')
        self.assertTrue(any('reorder' in err for err in re_parsed['marker_errors']))
        nested = raw.replace(b'case begin IQ2_XXS\n',
                             b'case begin IQ2_XXS\ncase begin IQ2_XS\n', 1)
        nested_parsed = A7.evaluate_iq_capture(
            nested, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(nested_parsed['status'], 'inconclusive')
        self.assertTrue(any('nested' in err for err in nested_parsed['marker_errors']))
        unknown = raw + b'case begin UNKNOWN_CASE\ncase end UNKNOWN_CASE\n'
        unknown_parsed = A7.evaluate_iq_capture(
            unknown, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(unknown_parsed['status'], 'inconclusive')
        self.assertTrue(any('unknown_marker' in err
                            for err in unknown_parsed['marker_errors']))
        malformed = raw.replace(b'case end IQ2_XXS\n', b'case end IQ2_XXS extra\n', 1)
        malformed_parsed = A7.evaluate_iq_capture(
            malformed, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(malformed_parsed['status'], 'inconclusive')
        fx_packet = packet_text(self.E.ARM07_FIXTURE['OFF']['route'],
                                self.E.ARM07_FIXTURE['OFF']['block'],
                                self.E.ARM07_FIXTURE['OFF']['grid'], dispatch_id=1)
        first_begin = b'case begin IQ2_XXS\n'
        result_line = (b'IQ2_XXS  type 40   32 x   256  dequant rel 0.00e+00  '
                       b'mmvq rel 0.00e+00 (ncols 1..8)  ok\n')
        out_result = raw.replace(first_begin, b'', 1)
        out_result = out_result.replace(result_line, result_line + first_begin, 1)
        out_result_parsed = A7.evaluate_iq_capture(
            out_result, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(out_result_parsed['status'], 'inconclusive')
        self.assertTrue(any('result_outside_marker_interval' in err
                            for err in out_result_parsed['alignment_errors']))
        shader_line, packet_line = fx_packet.splitlines(True)
        crossing = raw.replace(
            first_begin + fx_packet.encode('ascii'),
            shader_line.encode('ascii') + first_begin + packet_line.encode('ascii'), 1)
        crossing_parsed = A7.evaluate_iq_capture(
            crossing, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(crossing_parsed['status'], 'inconclusive')
        self.assertTrue(crossing_parsed['crossing_packets'])
        outside_nd = packet_text('quantize_q8_1_kernel', (32, 1, 1), (1, 1, 1),
                                 dispatch_id=700)
        excluded_raw = outside_nd.encode('ascii') + raw
        excluded_parsed = A7.evaluate_iq_capture(
            excluded_raw, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(excluded_parsed['status'], 'pass')
        self.assertEqual(len(excluded_parsed['excluded_outside_packets']), 1)
        self.assertIn('excluded', excluded_parsed['excluded_outside_packets'][0]['basis'])
        outside_dequant = packet_text(
            self.E.ARM07_FIXTURE['OFF']['route'],
            self.E.ARM07_FIXTURE['OFF']['block'],
            self.E.ARM07_FIXTURE['OFF']['grid'], dispatch_id=701)
        outside_dq_raw = outside_dequant.encode('ascii') + raw
        self.assertEqual(A7.evaluate_iq_capture(
            outside_dq_raw, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())['status'], 'inconclusive')
        no_shader_packet = packet_line
        unpaired = raw.replace(
            first_begin + fx_packet.encode('ascii'),
            first_begin + no_shader_packet.encode('ascii'), 1)
        unpaired_parsed = A7.evaluate_iq_capture(
            unpaired, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(unpaired_parsed['status'], 'inconclusive')
        self.assertTrue(any(err['error'] == 'packet_without_preceding_shader_name'
                            for err in unpaired_parsed['pairing_errors']))
        unconsumed = raw.replace(
            result_line, b'ShaderName : native_mmvq\n' + result_line, 1)
        unconsumed_parsed = A7.evaluate_iq_capture(
            unconsumed, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(unconsumed_parsed['status'], 'inconclusive')
        self.assertTrue(any(err['error'] == 'unconsumed_shader_name'
                            for err in unconsumed_parsed['pairing_errors']))
        prefixed_shader = (b':1:1: 1: 1 us: [pid:1234 tid:0x7] dispatch_id=0x1 '
                           b'ShaderName : native_mmvq\n')
        pending_two = raw.replace(
            shader_line.encode('ascii'),
            prefixed_shader + shader_line.encode('ascii'), 1)
        pending_parsed = A7.evaluate_iq_capture(
            pending_two, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(pending_parsed['status'], 'inconclusive')
        self.assertTrue(any(err['error'] == 'multiple_pending_shader_names'
                            for err in pending_parsed['pairing_errors']))
        invalid_route = raw.replace(
            _symbol_for_route(self.E.ARM07_FIXTURE['OFF']['route']).encode('ascii'),
            b'_ZN6strata7kernels12_GLOBAL__N_119dequant_flat_bogus_kernelIfEEviPKvPT_PKf',
            1)
        invalid_parsed = A7.evaluate_iq_capture(
            invalid_route, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(invalid_parsed['status'], 'inconclusive')
        q2_no_markers = build_q2_raw(self.E, 'OFF', markers=False)
        self.assertEqual(A7.evaluate_q2zero_capture(
            q2_no_markers, 'OFF', probe_exit=0,
            capture_integrity=clean_integrity())['status'], 'inconclusive')
        q2_dup = build_q2_raw(self.E, 'OFF').replace(
            b'case end hip_q2_zero\n',
            b'case end hip_q2_zero\ncase end hip_q2_zero\n')
        self.assertEqual(A7.evaluate_q2zero_capture(
            q2_dup, 'OFF', probe_exit=0,
            capture_integrity=clean_integrity())['status'], 'inconclusive')

    def test_emitted_symbol_proof_and_mapping_reconciliation(self):
        proof = A7.emitted_symbol_proof()
        self.assertEqual(proof['status'], 'proved')
        self.assertEqual(proof['arms']['OFF']['status'], 'proved')
        self.assertEqual(proof['arms']['ON']['status'], 'proved')
        self.assertEqual(proof['arms']['OFF']['schema'], 'arm07-emitted-symbol-proof-arm-v1')
        self.assertEqual(proof['arms']['OFF']['required_symbol_count'], 78)
        self.assertEqual(proof['arms']['ON']['required_symbol_count'], 81)
        self.assertEqual(proof['arms']['OFF']['missing_symbol_count'], 0)
        self.assertEqual(proof['arms']['ON']['missing_symbol_count'], 0)
        self.assertEqual(proof['arms']['OFF']['missing_kd_count'], 0)
        self.assertEqual(proof['arms']['ON']['missing_kd_count'], 0)
        self.assertEqual(proof['arms']['OFF']['missing_symbols'], [])
        self.assertEqual(proof['arms']['ON']['missing_kd_descriptors'], [])
        self.assertGreaterEqual(proof['arms']['ON']['embedded_et_dyn_elf_count'], 1)
        self.assertGreaterEqual(proof['arms']['OFF']['embedded_et_dyn_elf_count'], 1)
        for arm in ('OFF', 'ON'):
            hip = proof['arms'][arm]['hip_q2_zero']
            self.assertEqual(hip['schema'], 'arm07-emitted-symbol-proof-binary-v1')
            self.assertEqual(hip['status'], 'proved')
            self.assertEqual(hip['required_symbol_count'], 1)
            self.assertEqual(hip['missing_symbol_count'], 0)
            self.assertEqual(hip['missing_kd_count'], 0)
            self.assertEqual(hip['missing_symbols'], [])
            self.assertEqual(hip['missing_kd_descriptors'], [])
            self.assertGreaterEqual(hip['embedded_et_dyn_elf_count'], 1)
        self.assertEqual(A7.HIP_Q2_EMITTED_SYMBOLS, self.E.ARM07_HIP_Q2_EMITTED_SYMBOLS)
        self.assertEqual(sorted(A7.ARM07_EMITTED_SYMBOLS['OFF']),
                         self.E.arm07_required_emitted_symbols('OFF'))
        self.assertEqual(sorted(A7.ARM07_EMITTED_SYMBOLS['ON']),
                         self.E.arm07_required_emitted_symbols('ON'))
        wave_symbol = _symbol_for_route('native_mmvq_wave_kernel<IQ4XSTraits,1,1,false>')
        self.assertIn(wave_symbol, A7.ARM07_EMITTED_SYMBOLS['OFF'])
        self.assertFalse(any('pairs_kernel' in sym for sym in A7.ARM07_EMITTED_SYMBOLS['OFF']))
        self.assertEqual(len(A7.ARM07_EMITTED_SYMBOLS['OFF']), 78)
        self.assertEqual(A7.SYMBOL_TO_ROUTE, self.E.ARM07_EMITTED_SYMBOL_TO_ROUTE)
        self.assertEqual(A7.ATTRIBUTION_METHOD, self.E.ARM07_ATTRIBUTION_METHOD)
        self.assertEqual(len(A7.SYMBOL_TO_ROUTE), 81)
        self.assertEqual(len(A7.ROUTE_TO_EMITTED_SYMBOLS['quantize_q8_1_kernel']), 1)
        self.assertEqual(sum(1 for r in A7.ROUTE_TO_EMITTED_SYMBOLS
                             if r.startswith('mmvq_multi_kernel<')), 42)
        self.assertEqual(sum(1 for r in A7.ROUTE_TO_EMITTED_SYMBOLS
                             if r.startswith('native_mmvq_wave_kernel<')), 32)
        self.assertFalse(A7.CORRELATION_PROOF['linkage']['shared_dispatch_id_emitted'])
        self.assertIn('3016', A7.CORRELATION_PROOF['shader_name']['source'])
        self.assertTrue(A7.CORRELATION_PROOF['live_only'])

    def test_demangled_symbol_and_dispatch_id_mismatch_fail_closed(self):
        fx = self.E.ARM07_FIXTURE['OFF']
        fx_symbol = _symbol_for_route(fx['route'])
        raw = build_iq_raw(self.E, 'OFF')
        demangled = raw.replace(fx_symbol.encode('ascii'),
                                fx['route'].encode('ascii'), 1)
        parsed = A7.evaluate_iq_capture(
            demangled, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertNotEqual(parsed['status'], 'pass')
        mismatched_packet = packet_text(fx['route'], fx['block'], fx['grid'],
                                        dispatch_id=1, packet_dispatch_id=2)
        good_packet = packet_text(fx['route'], fx['block'], fx['grid'], dispatch_id=1)
        mismatched = raw.replace(good_packet.encode('ascii'),
                                 mismatched_packet.encode('ascii'), 1)
        parsed_mismatch = A7.evaluate_iq_capture(
            mismatched, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertNotEqual(parsed_mismatch['status'], 'pass')
        self.assertTrue(any(err['error'] == 'dispatch_id_mismatch'
                            for err in parsed_mismatch['pairing_errors']))

    def test_full_fixture_kernel_inventory_and_interleaved_threads(self):
        fx = self.E.ARM07_FIXTURE['OFF']
        raw = build_iq_raw(self.E, 'OFF')
        parsed = A7.evaluate_iq_capture(
            raw, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(parsed['status'], 'pass')
        wave_symbol = _symbol_for_route('native_mmvq_wave_kernel<IQ4XSTraits,1,1,false>')
        self.assertEqual(raw.count(wave_symbol.encode('ascii')), len(self.E.FIXTURE_NAMES))
        for report in parsed['reports']:
            if report['case_id'].startswith('fixture:'):
                self.assertGreaterEqual(report['other_packets'], 3)
        on_parsed = A7.evaluate_iq_capture(
            build_iq_raw(self.E, 'ON'), 'ON', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(on_parsed['status'], 'pass')
        fixture_report = [r for r in on_parsed['reports']
                          if r['case_id'].startswith('fixture:')][0]
        self.assertGreaterEqual(fixture_report['other_packets'], 3)
        main_packet = packet_text(fx['route'], fx['block'], fx['grid'], dispatch_id=1)
        support_tid8 = packet_text('quantize_q8_1_kernel', (32, 1, 1), (1, 1, 1),
                                   dispatch_id=90, tid=8)
        main_shader, main_pkt = main_packet.splitlines(True)
        interleaved = (main_shader + support_tid8 + main_pkt)
        raw_interleaved = raw.replace(main_packet.encode('ascii'),
                                      interleaved.encode('ascii'), 1)
        inter_parsed = A7.evaluate_iq_capture(
            raw_interleaved, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertEqual(inter_parsed['status'], 'pass')
        cross_thread = raw.replace(
            main_packet.encode('ascii'),
            (main_shader + main_pkt.replace('tid:0x7', 'tid:0x8')).encode('ascii'), 1)
        cross_parsed = A7.evaluate_iq_capture(
            cross_thread, 'OFF', probe_exit=0, exact_proof=self.exact,
            capture_integrity=clean_integrity())
        self.assertNotEqual(cross_parsed['status'], 'pass')
        self.assertTrue(cross_parsed['pairing_errors'])

    def test_q2zero_process_failure_precedence(self):
        q2 = build_q2_raw(self.E, 'OFF')
        no_markers = build_q2_raw(self.E, 'OFF', markers=False)
        unclosed = q2.replace(b'case end hip_q2_zero\n', b'')
        for raw in (no_markers, unclosed):
            self.assertEqual(A7.evaluate_q2zero_capture(
                raw, 'OFF', probe_exit=0, capture_integrity=clean_integrity())['status'],
                'inconclusive')
            for kwargs in ({'probe_exit': 2}, {'timeout': True},
                           {'signal': 'SIGTERM'}, {'timeout': True, 'probe_exit': 2}):
                res = A7.evaluate_q2zero_capture(
                    raw, 'OFF', capture_integrity=clean_integrity(), **kwargs)
                self.assertEqual(res['status'], 'fail')
                self.assertTrue(res['report']['problems'])
        result_line = b'hip_q2_zero: 1024 values, 0 failures\n'
        outside = q2.replace(result_line, b'', 1).replace(
            b'case begin hip_q2_zero\n', result_line + b'case begin hip_q2_zero\n', 1)
        self.assertEqual(A7.evaluate_q2zero_capture(
            outside, 'OFF', probe_exit=0, capture_integrity=clean_integrity())['status'],
            'inconclusive')
        outside_exit = A7.evaluate_q2zero_capture(
            outside, 'OFF', probe_exit=2, capture_integrity=clean_integrity())
        self.assertEqual(outside_exit['status'], 'fail')
        self.assertIn('probe_exit:2', outside_exit['report']['problems'])
        outside_sig = A7.evaluate_q2zero_capture(
            outside, 'OFF', signal='SIGSEGV', capture_integrity=clean_integrity())
        self.assertEqual(outside_sig['status'], 'fail')
        no_result = b'case begin hip_q2_zero\ncase end hip_q2_zero\n'
        self.assertEqual(A7.evaluate_q2zero_capture(
            no_result, 'OFF', probe_exit=2, capture_integrity=clean_integrity())['status'],
            'fail')

    def test_timeout_pin_wrapper_and_child_outcome_provenance(self):
        timeout_record = P.verify_timeout()
        self.assertEqual(timeout_record['version'], P.TIMEOUT_VERSION)
        argv, exe, timeout_path, record = A7._capture_argv('hip_q2_zero', 'OFF', 60)
        self.assertEqual(argv[:3], [str(P.STDBUF), '-oL', '-eL'])
        self.assertEqual(argv[3:8], [str(P.TIMEOUT), '--preserve-status',
                                     '--kill-after=5s', '60s', str(P.OFF_HIP_Q2)])
        self.assertEqual(timeout_path, P.TIMEOUT)
        self.assertEqual(record['sha256'], P.TIMEOUT_SHA)
        ok = A7._derive_probe_outcome({'returncode': 0, 'duration_seconds': 1.0,
                                       'timeout': False}, 60)
        self.assertEqual(ok['child_exit'], 0)
        self.assertIsNone(ok['child_signal'])
        self.assertFalse(ok['timed_out'])
        self.assertEqual(ok['probe_status'], 'ok')
        signaled = A7._derive_probe_outcome({'returncode': 143, 'duration_seconds': 1.0,
                                             'timeout': False}, 60)
        self.assertIsNone(signaled['child_exit'])
        self.assertEqual(signaled['child_signal'], 15)
        self.assertFalse(signaled['timed_out'])
        self.assertEqual(signaled['probe_status'], 'fail')
        timed = A7._derive_probe_outcome({'returncode': 143, 'duration_seconds': 60.0,
                                          'timeout': False}, 60)
        self.assertTrue(timed['wrapper_timeout'])
        self.assertTrue(timed['timed_out'])
        self.assertEqual(timed['timeout_signal_sent'], 'TERM')
        self.assertIsNone(timed['child_signal'])
        self.assertEqual(timed['probe_status'], 'timeout')
        outer = A7._derive_probe_outcome({'returncode': -15, 'duration_seconds': 65.0,
                                          'timeout': True}, 60)
        self.assertTrue(outer['timed_out'])
        self.assertEqual(outer['timeout_signal_sent'], 'collector_group_termination')

    def test_drain_and_pipeline_selfcheck_are_independent_evidence(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            complete = owner_write(root / 'complete.log', b'one\ntwo\n')
            partial = owner_write(root / 'partial.log', b'one\ntw')
            self.assertTrue(A7._drain_capture(complete, None)['eof_complete'])
            self.assertFalse(A7._drain_capture(partial, None)['eof_complete'])
            out = root / 'selfcheck_out'
            control = C.StopControl(root / 'STOP')
            record = A7.pipeline_selfcheck(out, control)
            self.assertEqual(record['status'], 'pass')
            self.assertTrue(record['ordering_proved'])
            self.assertTrue(record['drain']['eof_complete'])
            self.assertEqual(record['lines'], ['S1', 'E1', 'S2', 'E2', 'S3', 'E3'])

    def test_bundle_validation_and_tamper_refusals(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            bundle = root / 'bundle'
            bundle.mkdir(mode=0o700)
            staging = root / 'staging'
            staging.mkdir(mode=0o700)
            caps = {}
            for arm in ('OFF', 'ON'):
                caps[arm] = make_caps(self.E, arm, self.exact, self.fixture_ev,
                                      self.device, staging_root=staging)
            parity = {
                'status': 'pass', 'comparator_exit': 0, 'iq_parity_failures': 0,
                'hip_q2_zero_failures': 0, 'named_rows_ok': True,
                'comparator_lines': ['iq_parity: 0 failures', 'iq_parity exit 0',
                                     'hip_q2_zero: 1024 values, 0 failures',
                                     'hip_q2_zero exit 0'],
            }
            serving = {'status': 'pass', 'engine_sha256': self.E.A0FE,
                       'helper_sha256': self.E.HELPER_SHA, 'server_sha256': self.E.SERVER_SHA,
                       'http_status': 200, 'response_sha256': 'a' * 64, 'model': A7.MODEL}
            info = A7.write_gate_bundle(bundle, 'test-run-1', caps, self.device, parity,
                                        serving, 'records/serving_evidence.json',
                                        exact_proof=self.exact)
            self.assertIn('verdict', info['validated_digests'])
            self.assertEqual(len(list(bundle.glob('*.json'))), 5)
            self.assertTrue((bundle / 'control/iq_parity.raw.log').is_file())
            self.assertTrue((bundle / 'candidate/hip_q2_zero.raw.log').is_file())
            self.assertTrue((bundle / 'control/case-verdicts.tsv').is_file())
            C.validate_case_verdicts(bundle / 'control/case-verdicts.tsv', arm='OFF')
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_ARM07_GATE'):
                A7.write_gate_bundle(root / 'bad-serving', 'test-run-2', caps, self.device,
                                     parity, dict(serving, helper_sha256='0' * 64),
                                     'records/serving_evidence.json', exact_proof=self.exact)
            no_verdicts = {}
            for arm in ('OFF', 'ON'):
                no_verdicts[arm] = make_caps(self.E, arm, self.exact, self.fixture_ev,
                                             self.device, staging_root=None)
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_MEASUREMENT'):
                A7.write_gate_bundle(root / 'no-verdicts', 'test-run-3', no_verdicts,
                                     self.device, parity, serving,
                                     'records/serving_evidence.json', exact_proof=self.exact)
            bad_tsv = owner_write(root / 'bad.tsv', b'run_id\tarm\tcase_id\n')
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_MEASUREMENT'):
                C.validate_case_verdicts(bad_tsv, arm='OFF')
            tampered = bundle / 'off_dispatch.json'
            data = json.loads(tampered.read_bytes())
            data['cases'][0]['canary_pattern'] = '0x0000'
            C.write_json_owner(tampered, data)
            with self.assertRaises(self.E.EvidenceRefusal):
                self.E.validate_arm07_bundle(bundle, 'REFUSE_ARM07_GATE')

    def test_proof_metadata_fail_closed_in_dispatch_and_bundle(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            staging = root / 'staging'
            staging.mkdir(mode=0o700)
            caps = {}
            for arm in ('OFF', 'ON'):
                caps[arm] = make_caps(self.E, arm, self.exact, self.fixture_ev,
                                      self.device, staging_root=staging)
            bad_emitted = json.loads(json.dumps(self.emitted))
            bad_emitted['status'] = 'unproven'
            bad_emitted['arms']['OFF']['status'] = 'unproven'
            bad_exact = json.loads(json.dumps(self.exact))
            bad_exact['status'] = 'unproven'
            bad_exact['arms']['OFF']['status'] = 'unproven'
            for kwargs in ({'exact_proof': self.exact, 'emitted_proof': bad_emitted},
                           {'exact_proof': bad_exact, 'emitted_proof': self.emitted},
                           {'exact_proof': self.exact, 'emitted_proof': None}):
                dispatch = A7._arm_dispatch('OFF', caps['OFF'], self.device, root, 'run-x',
                                            **kwargs)
                self.assertEqual(dispatch['status'], 'fail')
            parity = {
                'status': 'pass', 'comparator_exit': 0, 'iq_parity_failures': 0,
                'hip_q2_zero_failures': 0, 'named_rows_ok': True,
                'comparator_lines': ['iq_parity: 0 failures', 'iq_parity exit 0',
                                     'hip_q2_zero: 1024 values, 0 failures',
                                     'hip_q2_zero exit 0'],
            }
            serving = {'status': 'pass', 'engine_sha256': self.E.A0FE,
                       'helper_sha256': self.E.HELPER_SHA,
                       'server_sha256': self.E.SERVER_SHA,
                       'http_status': 200, 'response_sha256': 'b' * 64, 'model': A7.MODEL}
            with self.assertRaisesRegex(C.Refusal, 'REFUSE_ARM07_GATE'):
                A7.write_gate_bundle(root / 'bad-proof-bundle', 'run-bad', caps, self.device,
                                     parity, serving, 'records/serving_evidence.json',
                                     exact_proof=self.exact, emitted_proof=bad_emitted)
            bundle = root / 'bundle'
            bundle.mkdir(mode=0o700)
            A7.write_gate_bundle(bundle, 'run-good', caps, self.device, parity, serving,
                                 'records/serving_evidence.json',
                                 exact_proof=self.exact, emitted_proof=self.emitted)
            dispatch_path = bundle / 'off_dispatch.json'
            original = dispatch_path.read_bytes()
            base = json.loads(original)
            mutations = [
                lambda d: d.pop('exact_mode_proof', None),
                lambda d: d.pop('emitted_symbol_proof', None),
                lambda d: d['exact_mode_proof'].update({'status': 'unproven'}),
                lambda d: d['exact_mode_proof'].pop('schema', None),
                lambda d: d['emitted_symbol_proof'].update({'status': 'unproven'}),
                lambda d: d['emitted_symbol_proof'].pop('schema', None),
                lambda d: d['emitted_symbol_proof'].update({'required_symbol_count': 46}),
                lambda d: d['emitted_symbol_proof'].update(
                    {'missing_symbol_count': 1, 'missing_symbols': ['missing']}),
                lambda d: d['emitted_symbol_proof'].update(
                    {'missing_kd_count': 1, 'missing_kd_descriptors': ['missing.kd']}),
                lambda d: d['emitted_symbol_proof']['hip_q2_zero'].update(
                    {'status': 'unproven'}),
                lambda d: d['emitted_symbol_proof']['hip_q2_zero'].update(
                    {'required_symbol_count': 2}),
                lambda d: d['emitted_symbol_proof']['hip_q2_zero'].update(
                    {'missing_kd_count': 1, 'missing_kd_descriptors': ['missing.kd']}),
                lambda d: d.pop('emitted_symbol_proof', None),
            ]
            for mutate in mutations:
                bad = json.loads(json.dumps(base))
                mutate(bad)
                C.write_json_owner(dispatch_path, bad)
                with self.assertRaises(self.E.EvidenceRefusal):
                    self.E.validate_arm07_bundle(bundle, 'REFUSE_ARM07_GATE')
            dispatch_path.write_bytes(original)
            os.chmod(dispatch_path, 0o600)
            verdict_path = bundle / 'verdict.json'
            verdict_original = verdict_path.read_bytes()
            verdict = json.loads(verdict_original)
            verdict['emitted_symbol_proof'] = 'unproven'
            C.write_json_owner(verdict_path, verdict)
            with self.assertRaises(self.E.EvidenceRefusal):
                self.E.validate_arm07_bundle(bundle, 'REFUSE_ARM07_GATE')
            verdict_path.write_bytes(verdict_original)
            os.chmod(verdict_path, 0o600)
            integrity_path = bundle / 'control/iq_parity_collector_integrity.json'
            integrity_original = integrity_path.read_bytes()
            integrity = json.loads(integrity_original)
            integrity['sampling'] = {'schema': 'bogus'}
            C.write_json_owner(integrity_path, integrity)
            with self.assertRaises(self.E.EvidenceRefusal):
                self.E.validate_arm07_bundle(bundle, 'REFUSE_ARM07_GATE')
            integrity = json.loads(integrity_original)
            integrity['executable_sha256'] = '0' * 64
            C.write_json_owner(integrity_path, integrity)
            with self.assertRaises(self.E.EvidenceRefusal):
                self.E.validate_arm07_bundle(bundle, 'REFUSE_ARM07_GATE')
            integrity_path.write_bytes(integrity_original)
            os.chmod(integrity_path, 0o600)
            self.E.validate_arm07_bundle(bundle, 'REFUSE_ARM07_GATE')

    def test_comparator_success_cannot_override_capture_status(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            run_root = root / 'run'
            for sub in ('control', 'candidate'):
                d = run_root / sub
                d.mkdir(parents=True, mode=0o700)
                (d / 'iq_parity.log').write_text('iq_parity: 0 failures\niq_parity exit 0\n')
                (d / 'hip_q2_zero.log').write_text(
                    'hip_q2_zero: 1024 values, 0 failures\nhip_q2_zero exit 0\n')
            comp = {'argv': ['comparator'], 'returncode': 0,
                    'stdout': 'iq_parity: 0 failures\niq_parity exit 0\n'
                              'hip_q2_zero: 1024 values, 0 failures\nhip_q2_zero exit 0\n',
                    'stderr': ''}
            clean = {arm: {name: {'status': 'pass', 'integrity': 'ok',
                                  'eof_complete': True, 'ordering_verified': True}
                           for name in ('iq_parity', 'hip_q2_zero')}
                     for arm in ('OFF', 'ON')}
            with mock.patch.object(C, 'run_quick', return_value=comp):
                parity_ok, _ = A7._run_comparator('run-1', run_root, root, caps_by_arm=clean)
            self.assertEqual(parity_ok['status'], 'pass')
            inconclusive = json.loads(json.dumps(clean))
            inconclusive['OFF']['iq_parity']['status'] = 'inconclusive'
            with tempfile.TemporaryDirectory(dir=HERE) as tmp2:
                run_root2 = Path(tmp2) / 'run2'
                for sub in ('control', 'candidate'):
                    d = run_root2 / sub
                    d.mkdir(parents=True, mode=0o700)
                    (d / 'iq_parity.log').write_text('iq_parity: 0 failures\niq_parity exit 0\n')
                    (d / 'hip_q2_zero.log').write_text(
                        'hip_q2_zero: 1024 values, 0 failures\nhip_q2_zero exit 0\n')
                with mock.patch.object(C, 'run_quick', return_value=comp):
                    parity_bad, _ = A7._run_comparator('run-2', run_root2, root,
                                                       caps_by_arm=inconclusive)
            self.assertEqual(parity_bad['status'], 'fail')
            self.assertFalse(parity_bad['captures_ok'])

    def test_capture_metadata_requires_fresh_clean_refs(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            arm_dir = Path(tmp) / 'control'
            arm_dir.mkdir(mode=0o700)
            raw = build_q2_raw(self.E, 'OFF')
            meta = A7._meta_from_capture(
                {'raw_sha256': C.sha_bytes(raw), 'raw_bytes': len(raw),
                 'collector_status': 'ok', 'integrity': 'ok', 'eof_complete': True,
                 'ordering_verified': True, 'collector_exit': 0, 'probe_exit': 0,
                 'signal': None, 'timeout': False}, 'hip_q2_zero', 'OFF',
                'control/hip_q2_zero.raw.log')
            self.assertEqual(meta['arm'], 'OFF')
            bad = A7.evaluate_q2zero_capture(raw, 'OFF', probe_exit=1, timeout=False)
            self.assertNotEqual(bad['status'], 'pass')
            bad_timeout = A7.evaluate_iq_capture(build_iq_raw(self.E, 'OFF'), 'OFF',
                                                 probe_exit=124, timeout=True)
            self.assertNotEqual(bad_timeout['status'], 'pass')

    def test_offline_cli_plan_and_no_bytecode(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            plan_code = M.run(['plan', '--out', str(root / 'plan')])
            self.assertEqual(plan_code, M.EXIT_PASS)
            plan = json.loads((root / 'plan/records/collector_plan.json').read_bytes())
            self.assertEqual(plan['probe_tokens'], 65)
            self.assertEqual(plan['arm06']['status'], 'not_run')
            pre_code = M.run(['arm07-offline-preflight', '--out', str(root / 'pre')])
            self.assertEqual(pre_code, M.EXIT_PASS)
            pre = json.loads((root / 'pre/records/arm07_preflight.json').read_bytes())
            self.assertEqual(pre['serving_probe_model'], A7.MODEL)
            self.assertEqual(pre['live_status'], 'not_run')
        caches = list(HERE.rglob('__pycache__')) + list(HERE.rglob('*.pyc'))
        self.assertEqual(caches, [])


if __name__ == '__main__':
    unittest.main()
