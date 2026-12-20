"""Offline mocked tests for the held-arm qualification harness. No live access or production signals."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.dont_write_bytecode = True
os.umask(0o077)

import hq_common as C
import hq_evidence as E
import hq_mint as M
import hq_prepare as P
import hq_qualify as Q


def synthetic_arm03(root, now, *, tamper_log=False, tamper_drain=False, tamper_profile=False):
    qual = Path(root) / 'qual'
    arm_dir = qual / '01-03_down_projection_default_control'
    records = arm_dir / 'records'
    records.mkdir(parents=True, mode=0o700)
    name = C.ARM_NAMES['03']
    runtime_cfg = records / 'runtime-config.json'
    runtime_cfg.write_bytes(b'{"env": {"STRATA_PREFILL_ATOMICS": "not_allowed"}}\n')
    cfg_sha = C.sha_file(runtime_cfg)
    source_sha = C.admission.ROLE_CONFIG_SHA[(name, 'qualification')]
    engine_log = records / 'engine.log'
    body = '\n'.join([
        'engine started: /fixture/strata --serve',
        E.PROMPT_PIN_LINE,
        E.LOOP_PIN_LINE,
    ])
    if tamper_log:
        body = '\n'.join(['engine started: /fixture/strata --serve', E.PROMPT_PIN_LINE])
    engine_log.write_text(body + '\n')
    logref = {'path': '01-03_down_projection_default_control/records/engine.log',
              'sha256': C.sha_file(engine_log), 'bytes': engine_log.stat().st_size}
    helper_log = records / 'helper.log'
    helper_log.write_text('helper\n')
    server_log = records / 'server.log'
    server_log.write_text('server\n')
    launcher_log = records / 'launcher.log'
    launcher_log.write_text('launcher\n')
    boot_logs = {
        'engine': {'path': str(engine_log), 'sha256': C.sha_file(engine_log), 'bytes': engine_log.stat().st_size},
        'helper': {'path': str(helper_log), 'sha256': C.sha_file(helper_log), 'bytes': helper_log.stat().st_size},
        'server': {'path': str(server_log), 'sha256': C.sha_file(server_log), 'bytes': server_log.stat().st_size},
    }
    peers = {'engine': {'pid': 101, 'start_ticks': '1001'},
             'helper': {'pid': 102, 'start_ticks': '1002'},
             'server': {'pid': 103, 'start_ticks': '1003'}}
    supervisor = {'pid': 99, 'start_ticks': '999'}
    launcher = {'pid': 100, 'start_ticks': 1000}
    state = {'generation': 1, 'launcher_pid': 100}
    identity = {
        'config': str(runtime_cfg), 'config_sha256': cfg_sha,
        'source_config_sha256': source_sha,
        'engine_sha256': C.admission.ENGINE[name][0],
        'helper_sha256': C.admission.HELPER_SHA,
        'launcher_sha256': C.admission.LAUNCHER_SHA,
        'state': state, 'supervisor': supervisor, 'launcher': launcher,
        'peers': peers, 'boot_logs': boot_logs, 'env': {}, 'launcher_log': str(launcher_log),
        'peer_argv': {'engine': [], 'helper': [], 'server': []}, 'listener': '127.0.0.1:8009',
        'process_files': {},
    }
    identity_path = arm_dir / 'arm-identity.json'
    C.write_json(identity_path, identity)
    profile = {'feature_env': {'STRATA_PREFILL_ATOMICS': 'not_allowed',
                               'STRATA_ROCBLAS_TUNING': None, 'STRATA_SELECT_SIMT': None},
               'engine_sha256': C.admission.ENGINE[name][0],
               'source_config_sha256': source_sha,
               'table_absent': True, 'simt_absent': True,
               'table_path_absent': True, 'simt_path_absent': True}
    if tamper_profile:
        profile['table_absent'] = False
    started, finished = now - 90, now - 70
    drain = {'departed': True, 'lane_absent': True,
             'quiet_from': now - 60, 'quiet_until': now - 30}
    if tamper_drain:
        drain['quiet_until'] = drain['quiet_from'] + 5
    obs = {
        'schema': 'held-arm-qualification-observation-v1',
        'arm': name, 'number': '03', 'live_evidence': True,
        'source_config_sha256': source_sha,
        'runtime_config_sha256': cfg_sha, 'runtime_config_path': str(runtime_cfg),
        'identity': {'path': '01-03_down_projection_default_control/arm-identity.json',
                     'sha256': C.sha_file(identity_path), 'bytes': identity_path.stat().st_size},
        'processes': {
            'supervisor': [99, 999], 'launcher': [100, 1000],
            'engine': [101, 1001], 'helper': [102, 1002], 'server': [103, 1003]},
        'logs': {'engine': str(engine_log), 'helper': str(helper_log),
                 'server': str(server_log), 'launcher': str(launcher_log)},
        'started': started, 'finished': finished,
        'live_engine_env': {'STRATA_PREFILL_ATOMICS': 'not_allowed',
                            'STRATA_ROCBLAS_TUNING': None, 'STRATA_SELECT_SIMT': None,
                            'STRATA_ROCBLAS_VERBOSE': None},
        'live_env_sha256': C.sha_obj({'env': 'synthetic'}),
        'drain': drain,
        'atomics_evidence': {'STRATA_PREFILL_ATOMICS': 'not_allowed', 'table': None, 'log': logref},
        'default_profile': profile,
        'probe_result': {'ok': True, 'http_status': 200, 'response_sha256': 'ab' * 32,
                         'model': C.window_runner.MODEL, 'finish_reason': 'stop',
                         'usage': {'prompt_tokens': 65, 'completion_tokens': 1,
                                   'total_tokens': 66}},
    }
    obs_path = E.observation_path(qual, 1, '03')
    C.write_json(obs_path, obs)
    return qual, obs, obs_path


def make_auth(root, now, arms=('03',)):
    qual = Path(root) / 'qual'
    graded = Path(root) / 'graded'
    args = type('Args', (), {})()
    args.arms = ','.join(arms)
    args.qualification_window = str(qual)
    args.graded_window = str(graded)
    args.qualification_window_id = C.DEFAULT_QUAL_ID
    args.graded_window_id = C.DEFAULT_GRADED_ID
    args.qualification_opens = now - 3600
    args.qualification_closes = now + 3600
    args.expires_unix = now + 7200
    args.host = os.uname().nodename
    args.owner_uid = os.geteuid()
    return P.build_authorization(args), qual, graded


class HarnessOfflineTests(unittest.TestCase):
    def test_frozen_packages_and_probe_pin(self):
        self.assertTrue(C.verify_frozen_packages())
        self.assertEqual(Q.probe_count(), 65)

    def test_all_qualification_configs_load_and_arm06_verbose(self):
        hashes = {}
        for number in C.ROLES:
            record, source_raw, trial_bytes, argv, cfg = Q.qualification_config(
                number, C.DEFAULT_QUAL_WINDOW / 'x' / 'engine.log')
            hashes[number] = C.sha_bytes(trial_bytes)
            if number == '06':
                self.assertEqual(cfg['env'].get('STRATA_ROCBLAS_VERBOSE'), '1')
                self.assertNotIn('STRATA_ROCBLAS_VERBOSE', cfg.get('env_unset', []))
                self.assertEqual(C.sha_bytes(source_raw),
                                 C.admission.ROLE_CONFIG_SHA[(C.ARM_NAMES['06'], 'qualification')])
            else:
                self.assertIn('STRATA_ROCBLAS_VERBOSE', cfg.get('env_unset', []))
            if number == '03':
                self.assertEqual(C.sha_bytes(source_raw)[:8], '16e16559')
                self.assertEqual(hashes['03'][:8], '0cc4edbd')
            if number == '06':
                self.assertEqual(C.sha_bytes(source_raw)[:8], '418d8913')
                self.assertEqual(hashes['06'][:8], '236d4c2a')

    def test_table_and_arm06_log_parser(self):
        shapes, buckets = E.load_table()
        self.assertEqual(len(shapes), 14)
        self.assertEqual(len(buckets), 11)
        self.assertIsInstance(buckets[128], int)
        self.assertIsNone(buckets[4096])
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            log = Path(tmp) / 'engine.log'
            good = [
                'engine started: /fixture/strata --serve',
                E.LOAD_LINE,
                E.PIN_LINE,
                'prefill gemm: rocBLAS solution 605556491 for T=100 N=2560 K=640 ldy=2560',
                'prefill gemm: rocBLAS tuning summary tuned_launches=1 fallbacks=0',
            ]
            log.write_text('\n'.join(good) + '\n')
            ref = {'path': 'engine.log', 'sha256': C.sha_file(log), 'bytes': log.stat().st_size}
            check = E.verify_arm06_log(ref, tmp)
            self.assertEqual(check['launches'], 1)
            self.assertEqual(check['picks'][0], (605556491, 100, 2560, 640, 2560))
            bad_cases = [
                'prefill gemm: rocBLAS default kernel; no row for T=1 N=2 K=3 ldy=4',
                'prefill gemm: rocBLAS solution 1 for T=1 N=2 K=3 ldy=4: the default kernel this time',
                'prefill gemm: STRATA_PREFILL_ATOMICS=not_allowed: this tuned rocBLAS handle\'s GEMMs run with atomics disallowed (the pin FAILED, the library default stands)',
            ]
            for line in bad_cases:
                log.write_text('\n'.join(good + [line]) + '\n')
                ref['sha256'] = C.sha_file(log)
                ref['bytes'] = log.stat().st_size
                with self.assertRaises(C.HarnessRefusal):
                    E.verify_arm06_log(ref, tmp)

    def test_authorization_pins_and_refusal(self):
        now = int(time.time())
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            auth, qual, graded = make_auth(tmp, now, ('03',))
            self.assertIsNotNone(auth['pins']['observer'])
            Q.check_authorization(auth, os.uname().nodename, qual.resolve(), graded.resolve(),
                                  ['03'], now)
            bad = json.loads(json.dumps(auth))
            bad['pins']['argv_env'] = '0' * 64
            with self.assertRaises(C.HarnessRefusal):
                Q.check_authorization(bad, os.uname().nodename, qual.resolve(), graded.resolve(),
                                      ['03'], now)
            bad = json.loads(json.dumps(auth))
            bad['expires_unix'] = now - 1
            with self.assertRaises(C.HarnessRefusal):
                Q.check_authorization(bad, os.uname().nodename, qual.resolve(), graded.resolve(),
                                      ['03'], now)

    def test_arm03_observation_valid_and_refusals(self):
        now = int(time.time())
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            qual, obs, _ = synthetic_arm03(tmp, now)
            checked = E.verify_observation(obs, qual, '03')
            self.assertEqual(checked['arm'], C.ARM_NAMES['03'])
            self.assertEqual(checked['processes']['engine'], [101, 1001])
            self.assertEqual(checked['proof']['table'], None)
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            qual, obs, _ = synthetic_arm03(tmp, now, tamper_log=True)
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM03_EVIDENCE'):
                E.verify_observation(obs, qual, '03')
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            qual, obs, _ = synthetic_arm03(tmp, now, tamper_drain=True)
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_OBSERVATION'):
                E.verify_observation(obs, qual, '03')
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            qual, obs, _ = synthetic_arm03(tmp, now, tamper_profile=True)
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM03_EVIDENCE'):
                E.verify_observation(obs, qual, '03')

    def test_mint_arm03_plan_execute_and_refusals(self):
        now = int(time.time())
        key_hex = '11' * 32
        key_bytes = bytes.fromhex(key_hex)
        commitment = C.sha_bytes(key_bytes)
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            qual, obs, obs_path = synthetic_arm03(tmp, now)
            auth, qual_path, graded_path = make_auth(tmp, now, ('03',))
            auth_path = Path(tmp) / 'arm-authorization.json'
            C.write_json(auth_path, auth)
            key_file = Path(tmp) / 'operator.hex'
            key_file.write_text(key_hex + '\n')
            os.chmod(key_file, 0o600)
            review_path = Path(tmp) / 'review.json'
            C.write_json(review_path, {
                'schema': 'held-arm-qualification-review-v1', 'reviewer': 'oracle',
                'reviewed_observations': {C.ARM_NAMES['03']: C.sha_file(obs_path)}})
            args = type('Args', (), {})()
            args.arms = 'all'
            args.qualification_out = str(qual_path.resolve())
            args.graded_out = str(graded_path.resolve())
            args.arm_authorization = auth_path
            args.review_attestation = review_path
            args.key_file = str(key_file)
            args.commitment = Path(tmp) / 'commitment'
            args.test_only_commitment = True
            args.now = now
            args.execute = False
            with mock.patch.object(C.admission, 'key_commitment', return_value=commitment):
                code = M.run(args)
                self.assertEqual(code, 0)
                self.assertFalse(graded_path.exists())
                args.execute = True
                code = M.run(args)
                self.assertEqual(code, 0)
                receipt_path = graded_path / 'qualification' / f'{C.ARM_NAMES["03"]}.identity.json'
                self.assertTrue(receipt_path.is_file())
                self.assertTrue(C.window_runner.fresh_out(graded_path))
                envelope = json.loads(receipt_path.read_bytes())
                self.assertEqual(set(envelope), {'receipt', 'hmac_sha256'})
                check = C.admission.check_receipt(
                    envelope['receipt'], C.ARM_NAMES['03'], graded_path.resolve(),
                    auth['pins'], auth['arms'][C.ARM_NAMES['03']]['qualification_opens'],
                    auth['arms'][C.ARM_NAMES['03']]['qualification_closes'], now)
                self.assertEqual(check['role'], 'qualification')
                admitted = C.admission.admit(C.ARM_NAMES['03'], graded_path.resolve(), auth,
                                             key_hex, now)
                self.assertEqual(admitted['status'], 'ADMITTED_WITH_QUALIFICATION')
                second = json.loads(receipt_path.read_bytes())
                second['receipt']['started'] += 1
                receipt_path.write_bytes(C.canonical(second))
                with self.assertRaises(C.admission.Refusal):
                    C.admission.admit(C.ARM_NAMES['03'], graded_path.resolve(), auth,
                                      key_hex, now)
            bad_review = Path(tmp) / 'bad-review.json'
            C.write_json(bad_review, {
                'schema': 'held-arm-qualification-review-v1', 'reviewer': 'oracle',
                'reviewed_observations': {C.ARM_NAMES['03']: '0' * 64}})
            args.execute = False
            args.review_attestation = bad_review
            with mock.patch.object(C.admission, 'key_commitment', return_value=commitment):
                with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_REVIEW_MISSING'):
                    M.run(args)
            args.review_attestation = Path(tmp) / 'missing-review.json'
            with mock.patch.object(C.admission, 'key_commitment', return_value=commitment):
                with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_REVIEW_MISSING'):
                    M.run(args)
            wrong_key = Path(tmp) / 'wrong.hex'
            wrong_key.write_text('22' * 32 + '\n')
            os.chmod(wrong_key, 0o600)
            args.key_file = str(wrong_key)
            args.review_attestation = review_path
            with mock.patch.object(C.admission, 'key_commitment', return_value=commitment):
                with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_QUALIFICATION_UNSIGNED'):
                    M.run(args)

    def test_engagement_witness_refusals(self):
        good = {'requests': [1], 'served_path': 'per_query', 'declined_path': 'batched_slots',
                'swizzle_mode': 'on', 'lane_cell': '0'}
        self.assertEqual(C.admission.engagement_witness(C.ARM_NAMES['08'],
                                                        {'request1_per_query_witness': good}), good)
        late = dict(good, requests=[2])
        with self.assertRaises(C.admission.Refusal):
            C.admission.engagement_witness(C.ARM_NAMES['08'], {'request1_per_query_witness': late})
        dup = dict(good, requests=[1, 1])
        with self.assertRaises(C.admission.Refusal):
            C.admission.engagement_witness(C.ARM_NAMES['08'], {'request1_per_query_witness': dup})
        wrong_path = dict(good, served_path='batched_slots')
        with self.assertRaises(C.admission.Refusal):
            C.admission.engagement_witness(C.ARM_NAMES['08'],
                                           {'request1_per_query_witness': wrong_path})
        arm09 = dict(good)
        with self.assertRaises(C.admission.Refusal):
            C.admission.engagement_witness(C.ARM_NAMES['09'], {'request1_per_query_witness': arm09})
        arm09['reduce12_mode'] = 'on'
        self.assertEqual(C.admission.engagement_witness(C.ARM_NAMES['09'],
                                                        {'request1_per_query_witness': arm09}), arm09)


def write_owner(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_bytes(raw)
    os.chmod(path, 0o600)
    return path


def arm06_row(tmp, name='row.log', phase='request', t=128, ordinal=1, cache_hit=False):
    table_rows = E.load_table_rows()
    replay = E.replay_expected(table_rows, t, 2560, 640, 2560)
    if replay['solution'] is not None:
        text = f"prefill gemm: rocBLAS solution {replay['solution']} for T={t} N=2560 K=640 ldy=2560"
        disposition = 'accepted'
    else:
        text = f"prefill gemm: rocBLAS default kernel; no row for T={t} N=2560 K=640 ldy=2560"
        disposition = 'default_bucket'
    raw = (text + '\n').encode('ascii')
    log = write_owner(Path(tmp) / name, raw)
    return {
        'phase': phase, 'request_number': 1 if phase == 'request' else None,
        'request_scoped': phase == 'request', 'ordinal': ordinal,
        'T': t, 'N': 2560, 'K': 640, 'ldy': 2560,
        'handle': 'rocblas-handle-1', 'device': 'gfx906-pinned',
        'row_type': replay['row_type'], 'row_line': replay['row_line'],
        'bucket': replay['bucket'], 'solution': replay['solution'],
        'disposition': disposition, 'cache_hit': cache_hit,
        'refusal_status': None, 'refusal_ordinal': None, 'quiet_suppressed': False,
        'log': {'path': str(log), 'sha256': C.sha_bytes(raw), 'bytes': len(raw),
                'offset': 0, 'length': len(raw)},
    }


def build_arm07_dispatch(tmp, arm):
    binary = C.OFF_SHA if arm == 'OFF' else C.ON_SHA
    case_dir = Path(tmp) / f'gate_{arm}'
    case_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    captures = {'iq_parity': [], 'hip_q2_zero': []}

    def add_raw(capture, route, block, grid):
        grid_raw = [g * w for g, w in zip(grid, block)]
        symbol = sorted(E.ARM07_ROUTE_TO_EMITTED_SYMBOLS[route])[0]
        kernel_obj = '0x7f001000'
        packet_line = (
            f'dispatch_id=0x1 HWq=0x1, '
            'Dispatch Header = 0x1 (type=2, barrier=0, acquire=0, release=0), setup=1, '
            f"grid=[{grid_raw[0]}, {grid_raw[1]}, {grid_raw[2]}], "
            f"workgroup=[{block[0]}, {block[1]}, {block[2]}], "
            f'private_seg_size=0, group_seg_size=0, kernel_obj={kernel_obj}')
        shader_line = f"dispatch_id=0x1 ShaderName : {symbol}"
        text = f"{shader_line}\n{packet_line}\n"
        raw = text.encode('ascii')
        start = sum(len(chunk) for chunk in captures[capture])
        captures[capture].append(raw)
        return {'capture': capture, 'byte_range': [start, start + len(raw)],
                'shader_name': symbol, 'observed_symbol': symbol,
                'decoded_route': route, 'shader_line': shader_line,
                'shader_dispatch_id': '0x1', 'dispatch_id': '0x1',
                'dispatch_packet': {'type': 2, 'grid': grid_raw, 'workgroup': list(block),
                                    'kernel_obj': kernel_obj},
                'symbol_to_object_mapping': {
                    'basis': E.ARM07_ATTRIBUTION_METHOD, 'kernel_symbol': symbol,
                    'decoded_route': route,
                    'symbol_basis': 'exact_pinned_binary_emitted_symbol_to_route',
                    'kernel_obj': kernel_obj,
                    'dispatch_id_linkage': {'status': 'equal',
                                            'shader_dispatch_id': '0x1',
                                            'packet_dispatch_id': '0x1'}},
                'packet_line': packet_line}

    cases = []
    for cid in E.CASE_IDS:
        expected = E.ARM07_SYNTHETIC[arm][cid]
        raw = add_raw('iq_parity', expected['route'], expected['block'], expected['grid'])
        cases.append({'case_id': cid, 'route': expected['route'],
                      'block': list(expected['block']), 'grid': list(expected['grid']),
                      'status': 'pass', 'completion': 'ok', 'dequant_dispatches': 1,
                      'launch_status': 'ok', 'sync_status': 'ok', 'readback_status': 'ok',
                      'output_comparison': 'exact', 'sentinel_overwritten': True,
                      'canary_intact': True, 'canary_words': 512,
                      'canary_pattern': expected['canary'], 'raw': raw})
    hip = E.ARM07_HIP_Q2[arm]
    hip_raw = add_raw('hip_q2_zero', hip['route'], hip['block'], hip['grid'])
    hip_row = {'case_id': 'hip_q2_zero', 'route': hip['route'], 'block': list(hip['block']),
               'grid': list(hip['grid']), 'status': 'pass', 'completion': 'ok',
               'dequant_dispatches': 1, 'launch_status': 'ok', 'sync_status': 'ok',
               'readback_status': 'ok', 'output_comparison': 'exact_signed_zero',
               'values': 1024, 'failures': 0, 'raw': hip_raw}
    fixtures = []
    for name in E.FIXTURE_NAMES:
        expected = E.ARM07_FIXTURE[arm]
        raw = add_raw('iq_parity', expected['route'], expected['block'], expected['grid'])
        fixtures.append({'case_id': f'fixture:{name}', 'route': expected['route'],
                         'block': list(expected['block']), 'grid': list(expected['grid']),
                         'status': 'pass', 'completion': 'ok', 'dequant_dispatches': 1,
                         'launch_status': 'ok', 'sync_status': 'ok', 'readback_status': 'ok',
                         'output_comparison': 'tolerance', 'dequant_rel_error': 0.0,
                         'mmvq_rel_error': 0.0, 'exact_mode_bit_ok': True, 'raw': raw})
    device = {'gfx': 'gfx906', 'pinned': True, 'id': 'pci:0000:0a:00.0',
              'ordinals': {'HIP_VISIBLE_DEVICES': '0'}}
    sampling = {
        'schema': 'held-arm-resource-sampler-v1',
        'sampler': {'interval_seconds': 0.25,
                    'units': {'memory': 'KiB', 'vram': 'bytes', 'elapsed': 'seconds'}},
        'device_identity': device, 'started_unix': 1000.0, 'finished_unix': 1001.0,
        'elapsed_seconds': 1.0, 'sample_count': 1, 'sample_unix_times': [1000.0],
        'gaps': [], 'faults': [], 'peak_note': 'sampled peak only; test fixture',
    }
    raw_refs = {}
    for capture_name, chunks in captures.items():
        raw_bytes = b''.join(chunks)
        path = write_owner(case_dir / f'{capture_name}.raw.log', raw_bytes)
        raw_refs[capture_name] = {
            'path': f'{capture_name}.raw.log', 'sha256': C.sha_bytes(raw_bytes),
            'bytes': len(raw_bytes), 'collector_status': 'ok', 'integrity': 'ok',
            'eof_complete': True, 'ordering_verified': True, 'collector_exit': 0,
            'probe_exit': 0, 'signal': None, 'timeout': False, 'arm': arm}
        if capture_name == 'hip_q2_zero':
            exe = C.OFF_HIP_Q2 if arm == 'OFF' else C.ON_HIP_Q2
            exe_sha = C.OFF_HIP_Q2_SHA if arm == 'OFF' else C.ON_HIP_Q2_SHA
        else:
            exe = C.OFF_BIN if arm == 'OFF' else C.ON_BIN
            exe_sha = C.OFF_SHA if arm == 'OFF' else C.ON_SHA
        C.write_json(case_dir / f'{capture_name}_collector_integrity.json', {
            'schema': 'wave64-gate-collector-integrity-v1', 'arm': arm,
            'capture': capture_name, 'executable': str(exe), 'executable_sha256': exe_sha,
            'raw_sha256': C.sha_bytes(raw_bytes), 'raw_bytes': len(raw_bytes),
            'collector_status': 'ok', 'integrity': 'ok', 'eof_complete': True,
            'ordering_verified': True, 'collector_exit': 0, 'probe_exit': 0,
            'signal': None, 'timeout': False, 'sampling': sampling,
        })
    required = E.arm07_required_emitted_symbols(arm)
    required_sha = C.sha_bytes('\n'.join(required).encode('ascii'))
    hip_required = sorted(E.ARM07_HIP_Q2_EMITTED_SYMBOLS[arm])
    hip_required_sha = C.sha_bytes('\n'.join(hip_required).encode('ascii'))
    hip_bin = C.OFF_HIP_Q2 if arm == 'OFF' else C.ON_HIP_Q2
    hip_sha = C.OFF_HIP_Q2_SHA if arm == 'OFF' else C.ON_HIP_Q2_SHA
    exact_proof = {
        'schema': 'arm07-exact-mode-proof-arm-v1', 'arm': arm,
        'binary_path': str(C.OFF_BIN if arm == 'OFF' else C.ON_BIN),
        'binary_sha256': binary, 'status': 'proved', 'reason': None,
        'section': '.data', 'g_multi_exact_value_addr': '0x1000',
        'default_byte': '01', 'getter_call_sites': 1, 'setter_call_sites': 0,
        'getter_references_g_multi_exact': True,
        'basis': 'test fixture exact-mode proof',
    }
    emitted_proof = {
        'schema': 'arm07-emitted-symbol-proof-arm-v1', 'arm': arm,
        'binary_path': str(C.OFF_BIN if arm == 'OFF' else C.ON_BIN),
        'binary_sha256': binary, 'status': 'proved', 'reason': None,
        'embedded_et_dyn_elf_count': 1, 'symbol_count_in_binary': 1000,
        'required_symbol_count': len(required), 'required_symbols_sha256': required_sha,
        'missing_symbols': [], 'missing_kd_descriptors': [],
        'missing_symbol_count': 0, 'missing_kd_count': 0,
        'scope': 'test fixture emitted symbol scope',
        'basis': 'test fixture emitted-symbol proof',
        'hip_q2_zero': {
            'schema': 'arm07-emitted-symbol-proof-binary-v1',
            'binary_path': str(hip_bin), 'binary_sha256': hip_sha,
            'status': 'proved', 'reason': None, 'embedded_et_dyn_elf_count': 1,
            'symbol_count_in_binary': 1000,
            'required_symbol_count': len(hip_required),
            'required_symbols_sha256': hip_required_sha,
            'missing_symbols': [], 'missing_kd_descriptors': [],
            'missing_symbol_count': 0, 'missing_kd_count': 0,
            'scope': 'hip_q2_zero dequant_flat kernel and .kd descriptor',
            'basis': 'test fixture hip_q2_zero emitted-symbol proof',
        },
    }
    data = {
        'schema': 'wave64-device-gate-dispatch-v1', 'arm': arm, 'binary_sha256': binary,
        'status': 'pass', 'cases_complete': True,
        'runtime': {'LD_LIBRARY_PATH': '/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib',
                    'HSA_OVERRIDE_GFX_VERSION': '9.0.6', 'AMD_LOG_LEVEL': '4',
                    'AMD_LOG_MASK': '65672', 'AMD_LOG_LEVEL_FILE': None},
        'device': device,
        'raw_captures': raw_refs, 'cases': cases, 'hip_q2_zero': hip_row, 'fixtures': fixtures,
        'exact_mode_proof': exact_proof, 'emitted_symbol_proof': emitted_proof,
    }
    path = case_dir / 'dispatch.json'
    C.write_json(path, data)
    return path, data, case_dir


def prepare_args(tmp, now, sign_graded=True):
    args = type('Args', (), {})()
    args.arms = '03'
    args.host = os.uname().nodename
    args.owner_uid = os.geteuid()
    args.qualification_window = str(Path(tmp) / 'qual')
    args.qualification_window_id = C.DEFAULT_QUAL_ID
    args.graded_window = str(Path(tmp) / 'graded')
    args.graded_window_id = C.DEFAULT_GRADED_ID
    args.qualification_opens = now - 3600
    args.qualification_closes = now + 3600
    args.expires_unix = now + 7200
    args.production_json = None
    args.generation = 1
    args.supervisor_pid = 99
    args.supervisor_start_ticks = '999'
    args.out_dir = str(Path(tmp) / 'prep')
    args.sign_restores = False
    args.sign_qualification_restore = False
    args.sign_graded_restore = sign_graded
    return args


class ExpandedHarnessTests(unittest.TestCase):
    def test_frozen_manifests_pins_and_missing_diagnostics(self):
        rows = C.verify_frozen_manifest()
        self.assertEqual(len(rows), 37)
        self.assertEqual(len(C.FROZEN_HELPERS), 3)
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            directory = Path(tmp)
            write_owner(directory / 'file', b'x')
            raw = ('0' * 64 + '  file\n').encode('ascii')
            write_owner(directory / 'SHA256SUMS', raw)
            digest = C.sha_bytes(raw)
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_PACKAGE_DRIFT'):
                C.verify_manifest_entries(directory, '0' * 64, 1, 'fake')
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_PACKAGE_DRIFT'):
                C.verify_manifest_entries(directory, digest, 2, 'fake')
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_PACKAGE_DRIFT'):
                C.verify_manifest_entries(directory, digest, 1, 'fake')
            with mock.patch.object(C, 'OFF_BIN', directory / 'missing'):
                with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_PACKAGE_DRIFT'):
                    C.pin_assets(['03'])

    def test_arm06_witness_parity_and_table_refusals(self):
        rows = E.load_table_rows()
        self.assertEqual(sum(len(buckets) for buckets in rows.values()), 115)
        self.assertEqual(sum(1 for buckets in rows.values() for row in buckets.values()
                             if row['row_type'] == 'numeric'), 94)
        self.assertEqual(E.nearest_table_row(rows, E.DOWN, 384)['bucket'], 256)
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            row = arm06_row(tmp)
            info = E.validate_arm06_witness_rows([row], tmp)
            self.assertEqual(len(info['accepted_down']), 1)
            default_row = arm06_row(tmp, name='default.log', t=4096, ordinal=2)
            self.assertEqual(default_row['disposition'], 'default_bucket')
            default_info = E.validate_arm06_witness_rows([default_row], tmp, require_down=False)
            self.assertEqual(default_info['lifetime_counts']['default_bucket'], 1)
            bad = json.loads(json.dumps(row))
            bad['disposition'] = 'unobservable'
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM06_EVIDENCE'):
                E.validate_arm06_witness_rows([bad], tmp)
            bad = json.loads(json.dumps(row))
            bad.update({'N': 1280, 'K': 2560, 'ldy': 1280})
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM06_EVIDENCE'):
                E.validate_arm06_witness_rows([bad], tmp)
            bad = json.loads(json.dumps(row))
            bad['cache_hit'] = True
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM06_EVIDENCE'):
                E.validate_arm06_witness_rows([bad], tmp)
            bad = json.loads(json.dumps(row))
            bad['solution'] += 1
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM06_EVIDENCE'):
                E.validate_arm06_witness_rows([bad], tmp)
            bad = json.loads(json.dumps(row))
            bad['log']['sha256'] = '0' * 64
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM06_EVIDENCE'):
                E.validate_arm06_witness_rows([bad], tmp)
            evidence = write_owner(Path(tmp) / 'parity-evidence.log', b'parity evidence line\n')
            eraw = evidence.read_bytes()
            parity = {'status': 'pass', 'request_number': 1, 'down_solution': 605556491,
                      'bucket': 128, 'row_type': 'numeric', 'N': 2560, 'K': 640,
                      'ldy': 2560, 'T': 128, 'engine_sha256': E.AC44,
                      'helper_sha256': E.HELPER_SHA,
                      'evidence': {'path': str(evidence), 'sha256': C.sha_bytes(eraw),
                                   'bytes': len(eraw), 'offset': 0, 'length': len(eraw)}}
            self.assertEqual(E.validate_arm06_parity(parity, tmp)['bucket'], 128)
            bad_parity = json.loads(json.dumps(parity))
            bad_parity['bucket'] = 256
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM06_EVIDENCE'):
                E.validate_arm06_parity(bad_parity, tmp)

    def test_arm07_emitted_symbol_inventory(self):
        routes = E.ARM07_ROUTE_TO_EMITTED_SYMBOLS
        self.assertEqual(len(E.ARM07_EMITTED_SYMBOL_TO_ROUTE), 81)
        self.assertEqual(len(E.ARM07_DEQUANT_EMITTED_SYMBOL_TO_ROUTE), 6)
        self.assertEqual(len(E.ARM07_SUPPORT_EMITTED_SYMBOL_TO_ROUTE), 75)
        self.assertEqual(len(routes['quantize_q8_1_kernel']), 1)
        self.assertEqual(sum(1 for r in routes if r.startswith('mmvq_multi_kernel<')), 42)
        self.assertEqual(sum(1 for r in routes if r.startswith('native_mmvq_wave_kernel<')), 32)
        for route, symbols in routes.items():
            for symbol in symbols:
                self.assertTrue(symbol.startswith('_ZN6strata7kernels'))
                self.assertEqual(E.ARM07_EMITTED_SYMBOL_TO_ROUTE[symbol], route)
        self.assertEqual(len(E.arm07_required_emitted_symbols('OFF')), 78)
        self.assertEqual(len(E.arm07_required_emitted_symbols('ON')), 81)
        self.assertFalse(any('pairs_kernel' in s
                             for s in E.arm07_required_emitted_symbols('OFF')))
        self.assertEqual(E.ARM07_HIP_Q2_EMITTED_SYMBOLS['OFF'],
                         frozenset({'_ZN6strata7kernels12_GLOBAL__N_119dequant_flat_kernelI6__halfEEviPKvPT_PKf'}))
        self.assertEqual(E.ARM07_HIP_Q2_EMITTED_SYMBOLS['ON'], frozenset({
            '_ZN6strata7kernels12_GLOBAL__N_125dequant_flat_pairs_kernelI6__halfEEviPKvPT_PKf'}))

    def test_arm07_dispatch_validation_and_refusals(self):
        for arm, binary in (('OFF', C.OFF_SHA), ('ON', C.ON_SHA)):
            with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
                path, data, case_dir = build_arm07_dispatch(tmp, arm)
                info = E.validate_dispatch_file(path, path.read_bytes(), arm, binary,
                                                'REFUSE_ARM07_GATE')
                self.assertEqual(info['device_id'], 'pci:0000:0a:00.0')
                other_binary = C.ON_SHA if arm == 'OFF' else C.OFF_SHA
                with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM07_GATE'):
                    E.validate_dispatch_file(path, path.read_bytes(), arm, other_binary,
                                             'REFUSE_ARM07_GATE')
                tamper_cases = [
                    lambda d: d['cases'][0].update({'route': 'dequant_wrong_kernel'}),
                    lambda d: d['cases'][0].update({'grid': [9, 1, 1]}),
                    lambda d: d['cases'][0].update({'canary_pattern': '0x0000'}),
                    lambda d: d['cases'][0].update({'sentinel_overwritten': False}),
                    lambda d: d['fixtures'][0].update({'dequant_rel_error': 1e-3}),
                    lambda d: d['hip_q2_zero'].update({'failures': 1}),
                    lambda d: d['device'].update({'gfx': 'gfx908'}),
                    lambda d: d['runtime'].update({'AMD_LOG_MASK': '0'}),
                    lambda d: d['raw_captures']['iq_parity'].update({'integrity': 'bad'}),
                    lambda d: d['cases'][0]['raw'].update({'shader_name': 'dequant_wrong_kernel'}),
                    lambda d: d['cases'][0]['raw'].update(
                        {'observed_symbol': 'dequant_flat_kernel<__half>',
                         'shader_name': 'dequant_flat_kernel<__half>'}),
                    lambda d: d['cases'][0]['raw'].update(
                        {'shader_line': 'ShaderName : dequant_flat_kernel<__half>'}),
                    lambda d: d['cases'][0]['raw']['symbol_to_object_mapping'].update(
                        {'dispatch_id_linkage': {'status': 'equal',
                                                 'shader_dispatch_id': '0x1',
                                                 'packet_dispatch_id': '0x2'}}),
                    lambda d: d['cases'][0]['raw'].update({'dispatch_id': '0x2'}),
                    lambda d: d['cases'][0]['raw']['symbol_to_object_mapping'].update(
                        {'kernel_obj': '0x7f009999'}),
                    lambda d: d.pop('exact_mode_proof', None),
                    lambda d: d.pop('emitted_symbol_proof', None),
                    lambda d: d['exact_mode_proof'].update({'status': 'unproven'}),
                    lambda d: d['exact_mode_proof'].pop('schema', None),
                    lambda d: d['exact_mode_proof'].update({'arm': 'ON' if arm == 'OFF' else 'OFF'}),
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
                ]
                for mutate in tamper_cases:
                    bad = json.loads(json.dumps(data))
                    mutate(bad)
                    bad_path = case_dir / 'tampered.json'
                    C.write_json(bad_path, bad)
                    with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM07_GATE'):
                        E.validate_dispatch_file(bad_path, bad_path.read_bytes(), arm, binary,
                                                 'REFUSE_ARM07_GATE')
                integrity_path = case_dir / 'iq_parity_collector_integrity.json'
                integrity_original = integrity_path.read_bytes()
                for mutate_integrity in (
                        lambda rec: rec['sampling'].update({'schema': 'bogus'}),
                        lambda rec: rec.update({'executable_sha256': '0' * 64}),
                        lambda rec: rec.update({'raw_sha256': '0' * 64}),
                        lambda rec: rec['sampling'].update({'sample_count': 0})):
                    rec = json.loads(integrity_original)
                    mutate_integrity(rec)
                    C.write_json(integrity_path, rec)
                    with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM07_GATE'):
                        E.validate_dispatch_file(path, path.read_bytes(), arm, binary,
                                                 'REFUSE_ARM07_GATE')
                integrity_path.write_bytes(integrity_original)
                os.chmod(integrity_path, 0o600)

    def test_preflight_external_inputs_and_builder_refusals(self):
        host = type('Host', (), {})()
        args = type('Args', (), {})()
        args.arm06_witness = None
        args.arm06_parity = None
        args.arm07_evidence = None
        with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM06_EVIDENCE'):
            Q.preflight_external_inputs(host, args, ['06'])
        with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM07_GATE'):
            Q.preflight_external_inputs(host, args, ['07'])
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            row = arm06_row(tmp)
            witness_path = Path(tmp) / 'witness.jsonl'
            write_owner(witness_path, (json.dumps(row) + '\n').encode('ascii'))
            args.arm06_witness = witness_path
            args.arm06_parity = None
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM06_EVIDENCE'):
                Q.preflight_external_inputs(host, args, ['06'])
            args.arm07_evidence = Path(tmp) / 'missing-bundle'
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM07_GATE'):
                Q.preflight_external_inputs(host, args, ['07'])

    def test_mint_atomic_cleanup_and_commitment_guard(self):
        now = int(time.time())
        key_hex = '33' * 32
        commitment = C.sha_bytes(bytes.fromhex(key_hex))
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            qual, obs, obs_path = synthetic_arm03(tmp, now)
            auth, qual_path, graded_path = make_auth(tmp, now, ('03',))
            auth_path = Path(tmp) / 'arm-authorization.json'
            C.write_json(auth_path, auth)
            key_file = Path(tmp) / 'operator.hex'
            write_owner(key_file, (key_hex + '\n').encode('ascii'))
            review_path = Path(tmp) / 'review.json'
            C.write_json(review_path, {
                'schema': 'held-arm-qualification-review-v1', 'reviewer': 'oracle',
                'reviewed_observations': {C.ARM_NAMES['03']: C.sha_file(obs_path)}})
            args = type('Args', (), {})()
            args.arms = 'all'
            args.qualification_out = str(qual_path.resolve())
            args.graded_out = str(graded_path.resolve())
            args.arm_authorization = auth_path
            args.review_attestation = review_path
            args.key_file = str(key_file)
            args.commitment = Path(tmp) / 'commitment'
            args.test_only_commitment = False
            args.now = now
            args.execute = False
            with mock.patch.object(C.admission, 'key_commitment', return_value=commitment):
                with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_QUALIFICATION_UNSIGNED'):
                    M.run(args)
                self.assertFalse(graded_path.exists())
                args.test_only_commitment = True
                bad_review = Path(tmp) / 'bad-review.json'
                C.write_json(bad_review, {
                    'schema': 'held-arm-qualification-review-v1', 'reviewer': 'oracle',
                    'reviewed_observations': {C.ARM_NAMES['03']: {'observation_sha256': '0' * 64}}})
                args.review_attestation = bad_review
                args.execute = True
                with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_REVIEW_MISSING'):
                    M.run(args)
                self.assertFalse(graded_path.exists())
                args.review_attestation = review_path
                with mock.patch.object(C.admission, 'admit',
                                       side_effect=C.admission.Refusal('refused')):
                    with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_MINT_RECEIPT'):
                        M.run(args)
                self.assertFalse(graded_path.exists())
                self.assertEqual(list(Path(tmp).glob('**/.*.tmp-*')), [])

    def test_prepare_graded_restore_early_refusal(self):
        now = int(time.time())
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            auth, qual, graded = make_auth(tmp, now, ('03',))
            args = prepare_args(tmp, now)
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_GRADED_RESTORE_EARLY'):
                P.verify_qualification_admitted(args, auth, ['03'], now)
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_GRADED_RESTORE_EARLY'):
                P.run(args)
            out_dir = Path(args.out_dir)
            self.assertEqual(list(out_dir.iterdir()), [])

    def test_arm03_probe_result_refusal_and_response_checks(self):
        now = int(time.time())
        good = {'id': 'x', 'model': C.window_runner.MODEL,
                'choices': [{'finish_reason': 'stop',
                             'message': {'role': 'assistant', 'content': 'hi'}}],
                'usage': {'prompt_tokens': 65, 'completion_tokens': 1, 'total_tokens': 66}}
        self.assertTrue(E.response_ok(200, good, C.window_runner.MODEL))
        self.assertFalse(E.response_ok(200, dict(good, model='wrong'), C.window_runner.MODEL))
        self.assertFalse(E.response_ok(200, dict(good, choices=[]), C.window_runner.MODEL))
        bad_choice = dict(good, choices=[{'finish_reason': 'tool_calls',
                                          'message': {'role': 'assistant', 'content': 'hi'}}])
        self.assertFalse(E.response_ok(200, bad_choice, C.window_runner.MODEL))
        empty = dict(good, choices=[{'finish_reason': 'stop',
                                     'message': {'role': 'assistant', 'content': '  '}}])
        self.assertFalse(E.response_ok(200, empty, C.window_runner.MODEL))
        self.assertFalse(E.response_ok(200, dict(good, usage='bad'), C.window_runner.MODEL))
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            qual, obs, _ = synthetic_arm03(tmp, now)
            obs['probe_result']['ok'] = False
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM03_EVIDENCE'):
                E.verify_observation(obs, qual, '03')
        with tempfile.TemporaryDirectory(dir=C.HARNESS) as tmp:
            qual, obs, _ = synthetic_arm03(tmp, now)
            obs['probe_result']['model'] = 'wrong'
            with self.assertRaisesRegex(C.HarnessRefusal, 'REFUSE_ARM03_EVIDENCE'):
                E.verify_observation(obs, qual, '03')

    def test_readme_runbook_updates(self):
        text = (C.HARNESS / 'README.md').read_text()
        self.assertNotIn('unsiged', text)
        self.assertIn('--test-only-commitment', text)
        self.assertIn('REFUSE_GRADED_RESTORE_EARLY', text)
        self.assertIn('--arm06-witness', text)
        self.assertIn('--arm07-evidence', text)
        self.assertIn('full teardown', text)
        self.assertIn('qualification_closes', text)


if __name__ == '__main__':
    unittest.main()
