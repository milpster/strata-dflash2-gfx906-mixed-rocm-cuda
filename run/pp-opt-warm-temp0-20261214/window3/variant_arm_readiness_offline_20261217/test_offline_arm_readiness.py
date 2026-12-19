import ast
import hashlib
import json
from pathlib import Path
import re
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ARM = HERE / '06_down_projection_quiet_arm.py'
A = runpy.run_path(str(ARM))
W = A['WINDOW']
ROOT = W.parents[2]
RUNNER = A['RUNNER']
ARCHIVE = W / 'speed_five_warm_legs_d995df88_e4863709_fresh_20261217'
LEGS = ('warmup', 'warm_repeat_1', 'warm_repeat_2', 'warm_repeat_3', 'warm_repeat_4')
PHASE = ROOT / 'run/pp-opt-isolated-20261212/phase0_window.py'
NEEDLE = ROOT / 'tools/needle_bench.py'
MANIFEST = A['PREDECESSOR'] / 'SHA256SUMS'
SOURCE_INVENTORY = RUNNER.parent / 'SHA256SUMS'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, digest):
    data = path.read_bytes()
    if sha(data) != digest:
        raise AssertionError(f'pin mismatch: {path}')
    return data


def names(node):
    if isinstance(node, ast.FunctionDef):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [target.id for target in node.targets if isinstance(target, ast.Name)]
    return []


def selected(tree, symbols, scope, path):
    nodes = [node for node in tree.body if set(names(node)) & set(symbols)]
    if len(nodes) != len(symbols):
        raise AssertionError(f'incomplete or ambiguous AST selection: {symbols}')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope


def parse(path, digest):
    return ast.parse(pinned(path, digest), filename=str(path))


def frozen_entry():
    return {
        'boot_profile': 'tuned_table', 'pin_profile': 'tuned_not_allowed',
        'exe': str(A['ENGINE']), 'sha256': A['ENGINE_SHA'],
        'helper': {'path': str(A['HELPER']), 'sha256': A['HELPER_SHA']},
        'runtime': {'path': str(A['RUNTIME']), 'sha256': A['RUNTIME_SHA']},
        'set': {A['ATOMICS']: 'not_allowed', A['TUNING']: str(A['TABLE'])},
        'unset': [A['VERBOSE']], 'depends': [],
        'config': {'path': str(A['CONFIG']), 'sha256': A['CONFIG_SHA']},
    }


def bind(binder=A['bind_arm'], entry=None, **kwargs):
    return binder(RUNNER, A['RUNNER_SHA'], frozen_entry() if entry is None else entry,
                  A['OUTPUT'], **kwargs)


class OfflineBoundary(unittest.TestCase):
    def check_role(self, binder, role, refusal):
        invoked, returned = [], []

        def forbidden(*args, **kwargs):
            invoked.append(role)
            raise AssertionError(f'{role} callback executed')

        try:
            with self.assertRaisesRegex(A['OperationRefused'], f'^{refusal}$'):
                returned.append(bind(binder, **{role: forbidden}))
        finally:
            self.assertEqual(invoked, [])
        self.assertEqual(returned, [])

    def test_boot_refusal(self):
        self.check_role(A['bind_arm'], 'trial_boot', 'offline_boot_forbidden')

    def test_start_refusal(self):
        self.check_role(A['bind_arm'], 'engine_start', 'offline_start_forbidden')

    def test_transport_refusal(self):
        self.check_role(A['bind_arm'], 'post_chat_body', 'offline_transport_forbidden')

    def test_send_refusal(self):
        self.check_role(A['bind_arm'], 'send', 'offline_send_forbidden')

    def test_signal_refusal(self):
        self.check_role(A['bind_arm'], 'signal', 'offline_signal_forbidden')

    def test_teardown_refusal(self):
        self.check_role(A['bind_arm'], 'teardown', 'offline_teardown_forbidden')

    def test_restore_refusal(self):
        self.check_role(A['bind_arm'], 'restore', 'offline_restore_forbidden')

    def test_removing_each_role_entry_breaks_its_refusal_test(self):
        for alias, role in (
            ('boot', 'boot'), ('start', 'start'), ('transport', 'transport'),
            ('post_named_control_leg', 'send'), ('stop_stack', 'signal'),
        ):
            with self.subTest(alias=alias):
                self.check_role(A['bind_arm'], alias, f'offline_{role}_forbidden')
        for role, refusal in A['FORBIDDEN_ROLES'].items():
            with self.subTest(role=role):
                globals_ = A['bind_arm'].__globals__
                with patch.dict(globals_, {'FORBIDDEN_ROLES': {k: v for k, v in A['FORBIDDEN_ROLES'].items() if k != role}}):
                    with self.assertRaisesRegex(AssertionError, 'offline_unknown_argument'):
                        self.check_role(A['bind_arm'], role, refusal)

    def test_removing_early_guard_breaks_each_named_refusal(self):
        tree = ast.parse(ARM.read_bytes())
        node = next(n for n in tree.body if names(n) == ['bind_arm'])
        guard, = [n for n in node.body if isinstance(n, ast.For)]
        node.body.remove(guard)
        mutant = selected(tree, ['bind_arm'], dict(A['bind_arm'].__globals__), ARM)['bind_arm']
        for role, refusal in A['FORBIDDEN_ROLES'].items():
            with self.subTest(role=role), self.assertRaisesRegex(AssertionError, 'not raised'):
                self.check_role(mutant, role, refusal)

    def test_nested_and_unknown_callbacks_do_not_bind(self):
        callback = lambda: self.fail('callback executed')
        with self.assertRaisesRegex(A['OperationRefused'], '^offline_signal_forbidden$'):
            bind(entry=frozen_entry() | {'nested': {'signal': callback}})
        with self.assertRaisesRegex(A['OperationRefused'], '^offline_non_data_entry$'):
            bind(entry=frozen_entry() | {'nested': [callback]})
        with self.assertRaisesRegex(A['OperationRefused'], '^offline_unknown_argument$'):
            bind(unrecognized=callback)

    def test_success_returns_only_non_operational_bytes(self):
        original = A['bind_arm'].__globals__['_pinned_bytes']
        paths = []

        def observe(path, digest):
            paths.append(path)
            return original(path, digest)

        with patch.dict(A['bind_arm'].__globals__, {'_pinned_bytes': observe}):
            result = bind()
        self.assertEqual(type(result), bytes)
        data = json.loads(result)
        self.assertEqual(data, {'kind': 'offline_arm_description', 'arm': A['OUTPUT'].name,
                                'release': False, 'runner_source': {'path': str(RUNNER), 'sha256': A['RUNNER_SHA']},
                                'output': str(A['OUTPUT']), 'pins': frozen_entry()})
        for operation in (*A['FORBIDDEN_ROLES'], 'run_variant', 'main'):
            with self.subTest(operation=operation), self.assertRaises(AttributeError):
                getattr(result, operation)()
        self.assertFalse(callable(result))
        self.assertEqual(paths, [RUNNER, A['CONFIG'], A['TABLE'],
                                 A['PREDECESSOR'] / 'arm_configs/03_down_projection_default_control.json',
                                 A['PREDECESSOR'] / 'private_controls_binding.py'])


class FrozenEvidence(unittest.TestCase):
    def test_canonical_pins_quiet_pair_and_grader_dispatch(self):
        manifest = pinned(MANIFEST, '88cc03dedf064db3a045434b7b681a5c7d7fd984df43b08a783ed96034a96ec0')
        known = {file: digest for digest, file in (line.split(maxsplit=1) for line in manifest.decode().splitlines())}
        binding = 'private_controls_binding.py'
        self.assertEqual(known[binding], A['BINDING_SHA'])
        self.assertEqual(known['arm_configs/03_down_projection_default_control.json'], A['DEFAULT_SHA'])
        default = json.loads(pinned(A['PREDECESSOR'] / 'arm_configs/03_down_projection_default_control.json', A['DEFAULT_SHA']))
        pair = A['expected_config']()
        self.assertEqual(pair, json.loads(pinned(A['CONFIG'], A['CONFIG_SHA'])))
        with self.assertRaisesRegex(ValueError, 'quiet tuned comparator'):
            A['_quiet_pair_check'](default, pair | {'sampling': {'temperature': 0}})
        pin, path = SOURCE_INVENTORY.read_text().splitlines()[0].split()
        self.assertEqual((pin, path), (A['RUNNER_SHA'], RUNNER.name))
        fixed = parse(W / 'fixed_five_leg_window_e4863709/fixed_baseline_operation.py',
                      '851654fc79531d060ec30fed544210e3b7ec7b4cedf38a89bcb8e2c890c27a1e')
        fixed_pin, = [node for node in fixed.body if names(node) == ['RUNNER_SHA']]
        self.assertEqual(ast.literal_eval(fixed_pin.value), pin)
        tree = parse(RUNNER, pin)
        variant, = [node for node in tree.body if names(node) == ['run_variant']]
        grader, = [node for node in tree.body if names(node) == ['judge']]
        walk = {ast.unparse(n) for n in ast.walk(variant) if isinstance(n, ast.Assign)}
        self.assertIn('records = run_legs(adir, variant)', walk)
        self.assertIn('verdict = judge(records, adir)', walk)
        self.assertFalse(any(isinstance(n, ast.FunctionDef) and n.name == grader.name for n in ast.walk(variant)))
        self.assertFalse(any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == grader.name
                             for n in ast.walk(variant)))
        self.assertEqual(json.loads(bind())['runner_source'], {'path': str(RUNNER), 'sha256': pin})

    def test_frozen_request_and_archive_token_count(self):
        tree = parse(RUNNER, A['RUNNER_SHA'])
        phase = parse(PHASE, 'c7793fea38f93b36d5409865626b7ff5b7f9b8abf84819c97badedb373d1dc9f')
        needle = parse(NEEDLE, 'eb55ad42a0846057e20a2f0ca53112502dd78f5407bf8470b82b2a16698945d2')
        corpus = selected(needle, ['SOURCES', 'CHARS_PER_TOKEN', 'haystack'], {'ROOT': ROOT}, NEEDLE)
        phw = selected(phase, ['build_documents', 'sha256_text', 'Q_A1'], corpus | {'hashlib': hashlib}, PHASE)
        request = selected(tree, ['MODEL', 'FROZEN_PAYLOAD_SHA', 'USAGE_PROMPT_TOKENS', 'REQUEST_MAX_TOKENS',
                                  'LEG_PURPOSE_SPEED', 'LEG_PURPOSE_DETERMINISM', 'REGIME_REQUEST_TEMPERATURE',
                                  'REGIME_SPEED_REQUEST_TEMPERATURE', 'LEG_PURPOSE_REQUIRED_TEMPERATURE',
                                  'build_msgs', 'build_chat_body'], {'phw': SimpleNamespace(**phw)}, RUNNER)
        msgs = request['build_msgs']()
        payload = sha(json.dumps(msgs, sort_keys=True).encode())
        self.assertEqual(payload, request['FROZEN_PAYLOAD_SHA'])
        body = request['build_chat_body'](msgs, request['REQUEST_MAX_TOKENS'], request['LEG_PURPOSE_SPEED'])
        self.assertEqual(body['temperature'], 1.0)
        body_hash = sha(json.dumps(body, sort_keys=True).encode())
        for leg in LEGS:
            data = json.loads((ARCHIVE / 'fastest_looped_speed/records' / f'leg_{leg}.json').read_bytes())
            self.assertEqual(data['payload_sha256'], payload)
            self.assertEqual(data['request_body_sha256_unpinned_record'], body_hash)
            self.assertEqual(data['prompt_tokens'], request['USAGE_PROMPT_TOKENS'])
            self.assertEqual(data['prompt_tokens'], 154734)
            self.assertEqual(data['cached_tokens'], 0)

    def test_frozen_legs_metrics_and_config(self):
        tree = parse(RUNNER, A['RUNNER_SHA'])
        code = selected(tree, ['FASTEST_ARM', 'LEG_NAMES', 'retry_disabled_for', 'SERVE_TIMING_RE', 'DECODE_TIMING_RE',
                               'HELPER_RE', 'VERIFY_ROUNDS_SOURCE_NOTE', 'serve_measurements', 'REPEAT_RATE_FIELDS',
                               'rate_mean_and_spread', 'repeat_leg_grading', 'judge', 'FROZEN_TOKEN_COUNT',
                               'FROZEN_TOKEN_SHA', 'FROZEN_PAYLOAD_SHA', 'LEG_PURPOSE_SPEED',
                               'LEG_PURPOSE_DETERMINISM', 'LEG_PURPOSES', 'LEG_PURPOSE_REQUIRED_TEMPERATURE',
                               'REGIME_REQUEST_TEMPERATURE', 'REGIME_SPEED_REQUEST_TEMPERATURE',
                               'NEUTRAL_FREQUENCY_PENALTY', 'NEUTRAL_PRESENCE_PENALTY', 'NEUTRAL_REPETITION_PENALTY',
                               'REQUEST_MAX_TOKENS', 'USAGE_PROMPT_TOKENS', 'SENT_FIELDS_NOT_PERMITTED',
                               'ALLOWED_REQUEST_BODY_FIELDS', 'RECORDED_EXPECTED_CONFIG_SAMPLING_DEFAULTS',
                               'TRUNCATION_KEYS_GATED_FOR_SPEED', 'truncation_keys_match_recorded_defaults',
                               'PROMPT_RE', 'WARM_RE', 'DRAFTS_RE', 'sha256_file', 'leg_evidence'],
                        {'re': re, 'Path': Path, 'hashlib': hashlib}, RUNNER)
        cfg = A['expected_config']()
        for flag, value in (('--prompt-cache', '0'), ('--conversation-cache-mib', '0'), ('--loop-passes', '2')):
            self.assertEqual(cfg['args'].count(flag), 1)
            self.assertEqual(cfg['args'][cfg['args'].index(flag) + 1], value)
        self.assertEqual(cfg['env']['STRATA_PREFILL_HELPER'], '1')
        self.assertEqual(cfg['sampling'], code['RECORDED_EXPECTED_CONFIG_SAMPLING_DEFAULTS'])
        verdict = json.loads(pinned(ARCHIVE / 'ladder_verdict.json',
                                   '5bd1e59ad9a96c9295ff3f7dfd68d2e7fea8b373efd197e32dfe3385a9c0c701'))
        arm, = verdict['variants']
        attempt, = arm['attempts']
        self.assertEqual((verdict['drafting'], verdict['lost_reruns'], arm['retries_used'], arm['burns']), ('on', 0, 0, 0))
        self.assertIs(arm['retry_disabled'], True)
        self.assertTrue(code['retry_disabled_for'](code['FASTEST_ARM'], 0))
        adir = ARCHIVE / code['FASTEST_ARM']
        self.assertEqual(code['LEG_NAMES'], LEGS)
        run_legs, = [node for node in tree.body if names(node) == ['run_legs']]
        self.assertIn('for name in LEG_NAMES:', ast.unparse(run_legs))
        self.assertIn("'measurements': serve_measurements(leg_text)", ast.unparse(run_legs))
        self.assertIn('records.append(rec)', ast.unparse(run_legs))
        recorded = []
        for leg in LEGS:
            rec = json.loads((adir / 'records' / f'leg_{leg}.json').read_bytes())
            log = (adir / 'records' / f'leg_{leg}.engine-log.txt').read_text()
            self.assertEqual(rec['leg'], leg)
            self.assertEqual(code['serve_measurements'](log), rec['measurements'])
            self.assertEqual(rec['mem_peaks'], rec['mem']['peaks'])
            self.assertEqual(set(rec['mem_peaks']), {'max_rss_mib', 'min_avail_mib', 'max_swap_used_mib', 'max_vram_mib',
                                                    'mem_peak_rss_reset_ok', 'error', 'bound'})
            recorded.append(rec)
        graded = []

        archived_gates = attempt['verdict']['evidence']
        warm_flag_unsupported = all('warm_flag_proof_not_applicable_engine_lacks_flag' in archived_gates[leg]
                                    for leg in LEGS)
        self.assertTrue(warm_flag_unsupported)
        code['warm_flag_supported'] = lambda: not warm_flag_unsupported
        canonical_leg_evidence = code['leg_evidence']

        def record_grader_call(record, path):
            self.assertEqual(path, adir)
            graded.append(record['leg'])
            return canonical_leg_evidence(record, path)

        code['leg_evidence'] = record_grader_call
        result = code['judge'](recorded, adir)
        self.assertEqual(tuple(graded), LEGS)
        self.assertEqual(result, attempt['verdict'])
        self.assertEqual(tuple(attempt['verified_leg_gates']), LEGS)
        self.assertIs(attempt['verified_leg_gates']['warmup']['usage_prompt_154734'], True)
        self.assertEqual(tuple(row['leg'] for row in result['repeat_leg_grading']['legs']), LEGS)
        self.assertEqual(tuple(result['repeat_leg_grading']['rates']), code['REPEAT_RATE_FIELDS'])


if __name__ == '__main__':
    unittest.main()
