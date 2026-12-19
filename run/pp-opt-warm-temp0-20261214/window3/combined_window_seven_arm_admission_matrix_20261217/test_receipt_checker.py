import copy
import unittest

from receipt_checker import FIXTURE, PIN, Refusal, checked_matrix, compare_synthetic, receipt_sha

SYNTHETIC_PINS = {'argv_env': '1' * 64, 'assets': '2' * 64, 'runtime_devices': '3' * 64,
                  'observer': '4' * 64, 'payload_scope': '5' * 64, 'host_window_owner': '6' * 64}
PROOFS = {
    '03': {'atomics': 'not_allowed', 'table': None, 'atomics_evidence': '7' * 64,
           'matched_default_profile': '8' * 64},
    '06': {'probe_tokens': 65, 'atomics': 'not_allowed',
           'table': '1d3a9254ed6a14b818650331a9ee7b643e030340fda2fd5d11cccd2292a52346',
           'actual_T': 100, 'nearest_row': 101, 'solution': 102, 'request_digest': '7' * 64,
           'dispatch_witness': '8' * 64, 'parity': '9' * 64, 'matched_03_control': 'a' * 64,
           'request_bound_complete': True, 'accepted_down_dispatches': 1,
           'fallbacks': 0, 'refusals': 0, 'default_bucket_hits': 0,
           'table_misses': 0, 'unobservable_dispatches': 0},
    '07': {'serving_candidate': 'a0fe216e61caf4acab90310a88267c16f662ffd8711dda132f238eaee8c15e35',
           'accepted_device_gate': '7' * 64, 'off_dispatch': '8' * 64, 'on_dispatch': '9' * 64,
           'parity': 'a' * 64, 'serving_evidence': 'b' * 64, 'off_on_cases_complete': True},
}


def expected_fixture(arm):
    return {'fixture': FIXTURE, 'arm': arm, 'window': 'synthetic-window-not-live', 'opens': 100,
            'now': 200, 'closes': 210, 'pins': copy.deepcopy(SYNTHETIC_PINS),
            'proof': copy.deepcopy(PROOFS.get(arm)),
            'processes': {
                role: {name: [base + i, base * 10 + i] for i, name in enumerate(
                    ('supervisor', 'launcher', 'engine', 'helper', 'server'))}
                for role, base in (('qualification', 1000), ('graded', 2000))
            },
            'logs': {role: {name: f'fixture:{arm}:{role}:{name}' for name in ('engine', 'helper', 'server', 'launcher')}
                     for role in ('qualification', 'graded')}}


class SyntheticReceipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = checked_matrix()

    def fixture(self, arm='03'):
        expected = expected_fixture(arm)
        a = self.matrix['arms'][arm]

        def receipt(role, start, end):
            r = a['roles'][role]
            return {'fixture': FIXTURE, 'live_evidence': False, 'release': False, 'window': expected['window'],
                    'bindings_sha256': PIN, 'arm': arm, 'role': role, 'created_for_role': role,
                    'pins': copy.deepcopy(expected['pins']),
                    'hashes': {'config': r['config_sha256'], 'engine': a['engine']['sha256'],
                               'helper': a['helper']['sha256'], 'server': self.matrix['known']['server']['sha256']},
                    'started': start, 'finished': end, 'generation': 1,
                    'processes': copy.deepcopy(expected['processes'][role]), 'logs': copy.deepcopy(expected['logs'][role]),
                    'receipt_path': r['planned_outputs']['receipt']}

        graded = receipt('graded', 155, 170)
        graded['leg_plan'] = self.matrix['workload']['graded_legs'][:]
        qualification = None
        if arm in PROOFS:
            qualification = receipt('qualification', 105, 120)
            qualification.update(proof=copy.deepcopy(expected['proof']), drain={
                'departed': True, 'lane_absent': True, 'quiet_from': 125, 'quiet_until': 145})
            graded['qualification_sha256'] = receipt_sha(qualification)
        return expected, qualification, graded

    def rejects(self, reason, mutate, arm='03'):
        expected, qualification, graded = self.fixture(arm)
        mutate(expected, qualification, graded)
        with self.assertRaisesRegex(Refusal, f'^{reason}$'):
            compare_synthetic(self.matrix, expected, arm, qualification, graded)

    def test_manifest_linked_matrix_and_only_synthetic_comparison(self):
        for arm in self.matrix['arms']:
            with self.subTest(arm=arm):
                expected, qualification, graded = self.fixture(arm)
                self.assertIsNone(compare_synthetic(self.matrix, expected, arm, qualification, graded))
                self.assertIs(self.matrix['arms'][arm]['release'], False)
        self.assertEqual(self.matrix['qualification_receipts'], dict.fromkeys(('03', '06', '07')))

    def test_missing_receipt(self):
        for arm in ('03', '06', '07'):
            with self.subTest(arm=arm), self.assertRaisesRegex(Refusal, '^RECEIPT_REQUIRED$'):
                expected, _, graded = self.fixture(arm)
                compare_synthetic(self.matrix, expected, arm, None, graded)

    def test_live_or_release_claim_refused(self):
        for key in ('live_evidence', 'release'):
            with self.subTest(key=key):
                self.rejects('SYNTHETIC_ONLY', lambda e, q, g: q.update({key: True}))

    def test_wrong_role(self):
        self.rejects('WRONG_ROLE', lambda e, q, g: q.update(role='graded'))

    def test_wrong_process_start_or_generation(self):
        self.rejects('WRONG_PROCESS_IDENTITY', lambda e, q, g: q['processes']['engine'].__setitem__(1, 99))
        for value in (2, True):
            with self.subTest(generation=value):
                self.rejects('WRONG_GENERATION', lambda e, q, g: q.update(generation=value))

    def test_wrong_manifest_and_artifact_hashes(self):
        self.rejects('WRONG_BINDINGS', lambda e, q, g: q.update(bindings_sha256='0' * 64))
        for field in ('config', 'engine', 'helper', 'server'):
            with self.subTest(field=field):
                self.rejects('WRONG_ARTIFACT_HASH', lambda e, q, g: q['hashes'].update({field: '0' * 64}))

    def test_independent_pin_missing_or_not_matched(self):
        self.rejects('INDEPENDENT_PINS_REQUIRED', lambda e, q, g: e['pins'].pop('observer'))
        self.rejects('INDEPENDENT_PINS_REQUIRED', lambda e, q, g: q['pins'].update(observer='0' * 64))

    def test_wrong_window_stale_time_and_receipt_link(self):
        self.rejects('WRONG_WINDOW', lambda e, q, g: q.update(window='another-window'))
        self.rejects('STALE_OR_FUTURE', lambda e, q, g: q.update(started=99))
        self.rejects('STALE_QUALIFICATION_LINK', lambda e, q, g: g.update(qualification_sha256='0' * 64))

    def test_03_requires_literal_atomics_and_explicit_absent_table(self):
        self.rejects('ATOMICS_OR_DEFAULT_MISSING', lambda e, q, g: q['proof'].update(atomics='default'))
        self.rejects('ATOMICS_OR_DEFAULT_MISSING', lambda e, q, g: q['proof'].pop('table'))

    def test_06_refuses_incomplete_dispatch_even_if_expected_also_omits_it(self):
        def omit(e, q, g):
            e['proof'].pop('dispatch_witness')
            q['proof'].pop('dispatch_witness')

        self.rejects('WITNESS_06_INCOMPLETE', omit, '06')
        self.rejects('WITNESS_06_INCOMPLETE', lambda e, q, g: q['proof'].update(probe_tokens=66), '06')
        self.rejects('WITNESS_06_INCOMPLETE', lambda e, q, g: q['proof'].update(request_bound_complete=False), '06')
        for field in ('default_bucket_hits', 'table_misses', 'unobservable_dispatches', 'refusals', 'fallbacks'):
            with self.subTest(agreeing_nonzero=field):
                def agree(e, q, g, field=field):
                    e['proof'][field] = 1
                    q['proof'][field] = 1
                self.rejects('WITNESS_06_INCOMPLETE', agree, '06')
        self.rejects('WITNESS_06_INCOMPLETE', lambda e, q, g: q['proof'].update(accepted_down_dispatches=0), '06')
        def no_down(e, q, g):
            e['proof'].pop('accepted_down_dispatches')
            q['proof'].pop('accepted_down_dispatches')
        self.rejects('WITNESS_06_INCOMPLETE', no_down, '06')

    def test_07_refuses_incomplete_off_on_and_historical_binary(self):
        self.rejects('DEVICE_PROOF_07_INCOMPLETE', lambda e, q, g: q['proof'].pop('off_dispatch'), '07')
        historical = '89afe1696114b4f990426d54e57b45b6ad4276879f9e31c0249bf16a2afa42b4'
        self.rejects('DEVICE_PROOF_07_INCOMPLETE', lambda e, q, g: q['proof'].update(serving_candidate=historical), '07')

    def test_failed_drain_and_graded_boot_before_drain(self):
        self.rejects('DRAIN_FAILED', lambda e, q, g: q['drain'].update(lane_absent=False))
        self.rejects('DRAIN_FAILED', lambda e, q, g: q['drain'].update(quiet_until=144))
        self.rejects('BOOT_BEFORE_DRAIN', lambda e, q, g: g.update(started=140))

    def test_cross_role_receipt_logs_processes_and_legs(self):
        self.rejects('WRONG_ROLE_LOG_OR_RECEIPT', lambda e, q, g: g.update(receipt_path=q['receipt_path']))
        self.rejects('ROLE_CROSS_CONTAMINATION', lambda e, q, g: g.update(proof=q['proof']))
        self.rejects('ROLE_CROSS_CONTAMINATION', lambda e, q, g: g['leg_plan'].append('qualification'))
        for key in ('logs', 'processes'):
            with self.subTest(key=key):
                def reuse(e, q, g):
                    e[key]['graded'] = copy.deepcopy(e[key]['qualification'])
                    g[key] = copy.deepcopy(q[key])
                self.rejects('ROLE_CROSS_CONTAMINATION', reuse)
