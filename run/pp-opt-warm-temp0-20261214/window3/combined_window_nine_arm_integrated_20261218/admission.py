"""Fail-closed admission for the held arms 03, 06, 07, 08, 09 and 10. Pure offline code; no live access.

Arms 08 and 09 are the query-swizzle arms. They are held exactly like 03/06/07 and add one
extra receipt requirement: a request-1 dispatch witness that shows the per-query path served
instead of the batched slots path. Timing cannot prove swizzle engagement, so a missing,
ambiguous, wrong-mode or late-only witness refuses the arm and withholds leg 2.

Arm 10 is the lane-cell arm, lane-cell on and nothing else. Swizzle is unreachable in it
(qsa_decode_attn.cu:972 gates the swizzle path on !lane_cell), so it needs no engagement
witness; the runner instead requires the live environment to show lane-cell on.
"""

import hashlib
import hmac
import json
from pathlib import Path
import re
import stat

HERE = Path(__file__).resolve().parent
WINDOW = HERE.parent

BINDINGS = WINDOW / 'combined_window_seven_arm_bindings_20261217'
MATRIX = WINDOW / 'combined_window_seven_arm_admission_matrix_20261217'
# Arms 08 and 09 were never in the accepted seven-arm binding package, so their static
# projections live in this package's own extension directory. The accepted package is read
# only and stays byte-identical.
EXTENSION = HERE / 'query_swizzle_extension_bindings_20261218'
ARM01_CONFIG = WINDOW / 'arm_boot_configs_20261217/01_attention_all_off_control.config.json'
BINDINGS_PIN = '76a6971075758b8cc3cec56ab9a88bc1d8f4f7966973b6ce5e218db3ff46f7bd'
MATRIX_PIN = '44dbbc8e578546afb9037acc8cf56214aa76bc4694a7fdacab3bb3c7cea1c788'
EXTENSION_PIN = '1b865d28a9d9bd254b3e78742078580c5d926c63eb4584fdd6191e86b29d5109'
ARM01_PIN = 'a4abfc1a87ad267b0d56299f6036498e31227a0ef05a4d0a472bb7fb29d2851a'
RUNNER_PIN = 'e4c4c2b02b8a92a14cc65bfe1a60441d029cb2cc838b81492ccbe998a54797bf'
MATRIX_STATUS = 'ACCEPT_FOR_DESIGN_HOLD_INTEGRATION'

# SEVEN is the accepted baseline order; ORDER is this package's ten-arm order.
SEVEN = ('01_attention_all_off_control', '02_selector_mode_zero_control',
         '03_down_projection_default_control', '04_simt_mode_1', '05_simt_mode_2',
         '06_down_projection_table_on', '07_wave64')
SWIZZLE_ARMS = ('08_query_swizzle', '09_query_swizzle_reduce12')
EXTENSION_ARMS = SWIZZLE_ARMS + ('10_lane_cell_on',)
ORDER = SEVEN + EXTENSION_ARMS
PROVEN = SEVEN[:2] + SEVEN[3:5]
BOUND = ('03_down_projection_default_control', '06_down_projection_table_on', '07_wave64') + EXTENSION_ARMS
QUALIFY = {'03', '06', '07', '08', '09', '10'}
SEVEN_QUALIFY = {'03', '06', '07'}
# 09 needs 08: reduce12 on top of swizzle is only readable against swizzle alone.
# 08 and 10 are each a single change against arm 01 and need no other arm first:
# 08 sets swizzle with lane-cell still off (unset means off on gfx906, qsa_decode_attn.cu:919),
# 10 sets lane-cell on with swizzle unreachable (qsa_decode_attn.cu:972 gates on !lane_cell).
NEEDS = {'04': ['02'], '05': ['02'], '06': ['03'], '09': ['08']}
ROLES = {arm: ({'graded', 'qualification'} if arm[:2] in QUALIFY else {'graded'}) for arm in ORDER}
# Settings each query-swizzle arm sets, and the keys it must therefore drop from env_unset.
SWIZZLE_SET = {
    '08_query_swizzle': {'STRATA_ATTN_LANECELL': '0',
                         'STRATA_GFX906_ATTN_QUERY_SWIZZLE': '1',
                         'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE': '1'},
    '09_query_swizzle_reduce12': {'STRATA_ATTN_LANECELL': '0',
                                  'STRATA_GFX906_ATTN_QUERY_SWIZZLE': '1',
                                  'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE': '1',
                                  'STRATA_GFX906_ATTN_REDUCE12': '1',
                                  'STRATA_GFX906_ATTN_REDUCE12_TRACE': '1'},
    # Lane-cell on alone. Swizzle is unreachable while lane-cell is on (qsa_decode_attn.cu:972
    # gates on !lane_cell), and both swizzle keys and both reduce12 keys stay in env_unset.
    '10_lane_cell_on': {'STRATA_ATTN_LANECELL': '1'},
}
# Lane-cell must be exactly this: swizzle needs it off, the lane-cell arm needs it on.
LANECELL_REQUIRED = {'08_query_swizzle': '0', '09_query_swizzle_reduce12': '0',
                     '10_lane_cell_on': '1'}
# Query-swizzle arms: the request-1 dispatch witness is a mandatory receipt field. Timing cannot
# prove engagement, so an absent, ambiguous, wrong-mode or late-only request-1 witness refuses the
# arm and withholds leg 2. Lane-cell stays 0 because the swizzle path requires it (qsa_decode_attn.cu:972).
# Arm 10 (lane-cell on) is deliberately absent: swizzle is unreachable in it, so it can never
# produce this witness.
ENGAGEMENT_ARMS = ('08', '09')
ENGAGEMENT_FIELD = 'request1_per_query_witness'
ENGAGEMENT_SERVED = 'per_query'
ENGAGEMENT_DECLINED = 'batched_slots'
# Derived once from ENGAGEMENT_ARMS so the witness contract cannot name an arm that cannot witness.
ENGAGEMENT_SPEC = {'required': True,
                   'arms': list(ENGAGEMENT_ARMS),
                   'field': ENGAGEMENT_FIELD,
                   'path': ENGAGEMENT_SERVED,
                   'declined': ENGAGEMENT_DECLINED}

RECORD_SHA = {
    '01_attention_all_off_control': 'f85cb4d67c8da0095e6e89c331241f673312287c6496a880f293b82c047ef74f',
    '02_selector_mode_zero_control': 'd2e25b322fd1c331f5ad7ab3bfe993d2da8a25016d1b84edae2d64337a4f0ecb',
    '03_down_projection_default_control': 'ad5ce70f91578e2fa0f8f03372ae0b1087c61910b56b2e8066fabd84acdc9318',
    '04_simt_mode_1': '90c76f126cdd221c09a2f375451d6ff4e21b99bed64a0d262b128e05afe8116b',
    '05_simt_mode_2': '34be2a0fbba61a34bbe50da2f4facead902dec4a966c6ed8cd23156fbae514d5',
    '06_down_projection_table_on': '8dd53f614bd1ecde6ccaa9317ac9522859bf568d6f6af7beee3a3c84f9d5af75',
    '07_wave64': '68f038c3c1fb36e902f4098737b2069de885bf46bb7aeb70490b16a703d36861',
    '08_query_swizzle': '8900056a4b6002dcc1a84dbefcf32fcc20c007ab9a978772a7308a8b16b5361a',
    '09_query_swizzle_reduce12': '83900a1240f44399a4df3cf2039dd91bd06d56a1caf1f7902bd31d38c66034de',
    '10_lane_cell_on': '93478f79f46d54bce99e3848112eeb1e19ed834f1c9244695289602b4f17261c',
}
ROLE_CONFIG_SHA = {
    ('01_attention_all_off_control', 'graded'): 'ad5455824bc94b17a426b1d95243d534fc65b87889a40908aa923ea8b2d09905',
    ('02_selector_mode_zero_control', 'graded'): 'cd49fa373a5c5e4a589261785fd92e44694fb10524260ccb3a9ee2eb4b9e16fb',
    ('03_down_projection_default_control', 'graded'): '3f4e21256a84e9fcee60b8af21f3afdd4da8634cab5dced8bcd0587d740ed72e',
    ('03_down_projection_default_control', 'qualification'): '16e165593bf2f447ff4070cc2078d622df5b82cb04965bd61e9a721754b3a0f3',
    ('04_simt_mode_1', 'graded'): 'c6ec5b4201dd8aa8aaf4cca3ff1c8d45d5431f6b48f9b9648acb2a3d95723213',
    ('05_simt_mode_2', 'graded'): 'ce18cbf2949e1e4d37381ee052d57c879539fd42bcef80759bd49b3ec0483a70',
    ('06_down_projection_table_on', 'graded'): '24ccd4229f0f45d32047549b0f3c1c1959888eb88dbdd35b16305a32a82dae05',
    ('06_down_projection_table_on', 'qualification'): '418d8913fea38e5819162303d24a4674fcbe12302d2d2180aea57e04c4f6e2f2',
    ('07_wave64', 'graded'): 'e6ce7a4ce71d4a8dea35361d0ea4149c1e7a889bb3e468f1778e28e2aadec7b4',
    ('07_wave64', 'qualification'): '53d48944315639f2b2cc11fbf4f03c7819d1a217a811ff9b2b5f078522bbbd23',
    ('08_query_swizzle', 'graded'): '386de3fbed0ecf5a0cb3afc8570879a1e8f3b0d0cb875d0a9c17c940e21464c1',
    ('08_query_swizzle', 'qualification'): '31355297ea7d6bfb4e945ef642bb17da883e94db318d13d241b0aad0ce7db82e',
    ('09_query_swizzle_reduce12', 'graded'): 'daef0ae9d9776de31fa5e82998b47adc0189d1c003a04e1a9916f724c29d2964',
    ('09_query_swizzle_reduce12', 'qualification'): '19630318587bd954ea8f1c1e33f4bb64ff7bd1881dcb9d461cd80e178c4b4964',
    ('10_lane_cell_on', 'graded'): '943404ed2760cbba8cfa39b55d833df5afdb357e6940b3b3066a00c5d116ad2d',
    ('10_lane_cell_on', 'qualification'): '20938c43074bd5236834d31f79bdd7a87a31b22bc79b9ca1d916a84431106101',
}
ENGINE = {
    '01_attention_all_off_control': ('d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2', 50649640),
    '02_selector_mode_zero_control': ('d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2', 50649640),
    '03_down_projection_default_control': ('ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891', 50653920),
    '04_simt_mode_1': ('d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2', 50649640),
    '05_simt_mode_2': ('d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2', 50649640),
    '06_down_projection_table_on': ('ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891', 50653920),
    '07_wave64': ('a0fe216e61caf4acab90310a88267c16f662ffd8711dda132f238eaee8c15e35', 50647928),
    '08_query_swizzle': ('d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2', 50649640),
    '09_query_swizzle_reduce12': ('d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2', 50649640),
    '10_lane_cell_on': ('d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2', 50649640),
}
HELPER_SHA = 'bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b'
HELPER_BYTES = 53247136
SERVER_SHA = 'beaacc55d325e6bad553b5a7442d548fab9ffb0e18f84defe491c8a067a579e5'
SERVER_BYTES = 705270
LAUNCHER_SHA = '49182bd4a6c2b7d82fbfdf9656533f53b31a5c553ddc4c05acd773e21aa29e32'
D995 = 'd995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2'
AC44 = 'ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891'
A0FE = 'a0fe216e61caf4acab90310a88267c16f662ffd8711dda132f238eaee8c15e35'
# The frozen launcher resolves its precheck from the arm-01 bin, so arm 07 records d995
# as precheck while serving the delivered a0fe engine. Both are pinned exactly.
PRECHECK = {
    '01_attention_all_off_control': D995,
    '02_selector_mode_zero_control': D995,
    '03_down_projection_default_control': AC44,
    '04_simt_mode_1': D995,
    '05_simt_mode_2': D995,
    '06_down_projection_table_on': AC44,
    '07_wave64': D995,
    '08_query_swizzle': D995,
    '09_query_swizzle_reduce12': D995,
    '10_lane_cell_on': D995,
}
TABLE_SHA = '1d3a9254ed6a14b818650331a9ee7b643e030340fda2fd5d11cccd2292a52346'
TABLE_BYTES = 6941
SOCKET_PATHS = ('/mnt/srcds/Strata/run/trial-spill40.sock', '/mnt/srcds/Strata/run/trial-spill40-2.sock')
LANE = {'host': '127.0.0.1', 'port': 8009, 'sockets': list(SOCKET_PATHS),
        'state': '/mnt/srcds/Strata/run/trial-spill40-supervisor.json',
        'lock': '/mnt/srcds/Strata/run/trial-spill40.lock'}
FEATURE_ENV = {
    '01_attention_all_off_control': (None, None, None),
    '02_selector_mode_zero_control': (None, None, '0'),
    '03_down_projection_default_control': ('not_allowed', None, None),
    '04_simt_mode_1': (None, None, '1'),
    '05_simt_mode_2': (None, None, '2'),
    '06_down_projection_table_on': ('not_allowed', '/mnt/srcds/Strata/tuning/gfx906-down-dense-v1.txt', None),
    '07_wave64': (None, None, None),
    '08_query_swizzle': (None, None, None),
    '09_query_swizzle_reduce12': (None, None, None),
    '10_lane_cell_on': (None, None, None),
}
WORKLOAD = {
    'conversation_cache_mib': 0,
    'graded_legs': ['warmup', 'warm_repeat_1', 'warm_repeat_2', 'warm_repeat_3', 'warm_repeat_4'],
    'helper': True,
    'loop_passes': 2,
    'memory': ['per-card VRAM', 'peak host RSS', 'minimum MemAvailable', 'peak swap'],
    'messages_sha256': '1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581',
    'prompt_cache': 0,
    'rendered_prompt_tokens': 154734,
    'retries': 0,
    'speed_body_sha256': 'ec98ceef55f7d9f0fc048e2a713dd81df27174acdc362a2b893498e0029806eb',
    'temperature': 1,
    'warmup_is_graded': True,
}
MIN_QUIET = 20
PINS = ('argv_env', 'assets', 'runtime_devices', 'observer', 'payload_scope', 'host_window_owner')
PEERS = ('supervisor', 'launcher', 'engine', 'helper', 'server')
LOGS = ('engine', 'helper', 'server', 'launcher')
PROOF_HASHES = {
    '03': ('atomics_evidence', 'matched_default_profile'),
    '06': ('request_digest', 'dispatch_witness', 'parity', 'matched_03_control'),
    '07': ('accepted_device_gate', 'off_dispatch', 'on_dispatch', 'parity', 'serving_evidence'),
    '08': ('matched_swizzle_off_control', 'parity', 'serving_evidence'),
    '09': ('matched_swizzle_off_control', 'parity', 'serving_evidence'),
    '10': ('swizzle_off_evidence', 'parity', 'serving_evidence'),
}
ZERO_TOLERANCE = ('fallbacks', 'refusals', 'default_bucket_hits', 'table_misses', 'unobservable_dispatches')
QUALIFICATION_DOMAIN = b'strata-qualification-receipt-v1' + bytes([0])
QUALIFICATION_KEY_COMMITMENT = '/etc/strata/production-window-hmac.sha256'
QUALIFICATION_KEY_ENV = 'STRATA_QUALIFICATION_KEY_HEX'

MISSING = 'REFUSE_QUALIFICATION_MISSING'
STALE = 'REFUSE_QUALIFICATION_STALE'
HASH_MISMATCH = 'REFUSE_QUALIFICATION_HASH_MISMATCH'
UNSIGNED = 'REFUSE_QUALIFICATION_UNSIGNED'
ENGAGEMENT = 'REFUSE_ENGAGEMENT_WITNESS'
DRIFT = 'REFUSE_BINDING_DRIFT'
RELEASE = 'REFUSE_RELEASE_NOT_AUTHORIZED'
REGIME = 'REFUSE_REGIME_DRIFT'
CODES = (MISSING, STALE, HASH_MISMATCH, UNSIGNED, ENGAGEMENT, DRIFT, RELEASE, REGIME)


class Refusal(ValueError):
    """A named, fail-closed refusal. The code prefix is machine-readable."""

    @property
    def code(self):
        return str(self).split(':', 1)[0]


def need(ok, code, detail):
    if not ok:
        raise Refusal(f'{code}: {detail}')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def is_int(value):
    return type(value) is int


def arm_no(name):
    return name[:2]


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                       allow_nan=False) + '\n').encode('ascii')


def receipt_sha(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def verify_manifest(directory, pin, expected):
    directory = Path(directory)
    try:
        need(directory.is_dir() and not directory.is_symlink(), DRIFT, f'missing package directory: {directory}')
        raw = (directory / 'SHA256SUMS').read_bytes()
    except OSError as exc:
        raise Refusal(f'{DRIFT}: cannot read package manifest: {exc}') from exc
    need(sha(raw) == pin, DRIFT, f'manifest digest differs from the accepted package: {directory}')
    rows = {}
    for line in raw.decode().splitlines():
        digest, name = line.split('  ', 1)
        need(Path(name).name == name and name not in rows, DRIFT, f'unusable manifest entry: {name}')
        try:
            body = (directory / name).read_bytes()
        except OSError as exc:
            raise Refusal(f'{DRIFT}: cannot read manifest entry {name}: {exc}') from exc
        need(sha(body) == digest, DRIFT, f'file digest mismatch: {name}')
        rows[name] = body
    need(set(rows) == set(expected), DRIFT, f'manifest entry set differs: {directory}')
    return rows


def bindings_files():
    """The accepted seven-arm package manifest. Arms 08/09 are never part of it."""
    files = {'binding_plan.json', 'README.txt', 'verify_bindings.py', 'test_verify_bindings.py'}
    files |= {f'{arm}.record.json' for arm in SEVEN}
    files |= {f'{arm}.{role}.config.json' for (arm, role) in ROLE_CONFIG_SHA if arm in SEVEN}
    return files


def extension_files():
    """This package's own static projections for arms 08 and 09."""
    files = {'binding_plan.json'}
    files |= {f'{arm}.record.json' for arm in EXTENSION_ARMS}
    files |= {f'{arm}.{role}.config.json' for (arm, role) in ROLE_CONFIG_SHA if arm in EXTENSION_ARMS}
    return files


def arm_dir(arm):
    """Where the static projection for an arm lives: accepted package, or this extension.

    All three extension arms (08, 09, 10) live in this package; 03/06/07 stay in the accepted
    seven-arm package, which is read only.
    """
    return EXTENSION if arm in EXTENSION_ARMS else BINDINGS


def bindings_pin(arm):
    """Manifest digest a receipt must bind for this arm."""
    return EXTENSION_PIN if arm in EXTENSION_ARMS else BINDINGS_PIN


def matrix_files():
    return {'README.txt', 'admission_matrix.json', 'receipt_checker.py',
            'receipt_contract.json', 'test_receipt_checker.py'}


def verify_bindings(directory=BINDINGS):
    rows = verify_manifest(directory, BINDINGS_PIN, bindings_files())
    plan = json.loads(rows['binding_plan.json'])
    need(plan['release'] is False and plan['executed'] is False, DRIFT, 'binding plan claims release or execution')
    need(plan['runner_manifest_sha256'] == RUNNER_PIN, DRIFT, 'binding plan names another frozen runner')
    need(list(plan['arm_records']) == list(SEVEN), DRIFT, 'binding order differs from the accepted order')
    need(plan['workload'] == {**WORKLOAD, 'temperature': 1.0}, DRIFT, 'grading regime differs from the accepted regime')
    need(plan['lane'] == LANE, DRIFT, 'trial lane differs from the accepted lane')
    need(plan['trial_launcher']['sha256'] == LAUNCHER_SHA, DRIFT, 'binding launcher pin differs')
    need(plan['trial_server']['sha256'] == SERVER_SHA and plan['trial_server']['bytes'] == SERVER_BYTES,
         DRIFT, 'binding server pin differs')
    need(plan['tuning_table']['sha256'] == TABLE_SHA and plan['tuning_table']['bytes'] == TABLE_BYTES,
         DRIFT, 'binding table pin differs')
    for arm in SEVEN:
        record = json.loads(rows[f'{arm}.record.json'])
        need(sha(rows[f'{arm}.record.json']) == RECORD_SHA[arm], DRIFT, f'record digest differs: {arm}')
        need(record['arm'] == arm and record['release'] is False and record['executed'] is False
             and record['status'] == 'STATIC_PROJECTION_ONLY', DRIFT, f'record is not a held projection: {arm}')
        need(record['qualification_required'] is (arm_no(arm) in SEVEN_QUALIFY), DRIFT, f'qualification flag differs: {arm}')
        need(record['qualification_receipt'] is None, DRIFT, f'record carries a qualification receipt: {arm}')
        need(record['engine']['sha256'] == ENGINE[arm][0] and record['engine']['bytes'] == ENGINE[arm][1],
             DRIFT, f'engine pin differs: {arm}')
        need(record['helper']['sha256'] == HELPER_SHA and record['helper']['bytes'] == HELPER_BYTES,
             DRIFT, f'helper pin differs: {arm}')
        need(record['launcher_precheck_only']['sha256'] == PRECHECK[arm], DRIFT, f'launcher precheck differs: {arm}')
        need(record['historical_production_launcher']['trial_route'] is False, DRIFT, f'launcher marked as trial: {arm}')
        need(set(record['roles']) == ROLES[arm], DRIFT, f'role set differs: {arm}')
        for role, want in record['roles'].items():
            need(sha(rows[want['config_file']]) == want['config_sha256'] == ROLE_CONFIG_SHA[(arm, role)],
                 DRIFT, f'{role} config digest differs: {arm}')
            need(want['release'] is False and want['graded'] is (role == 'graded'), DRIFT, f'{role} role flags differ: {arm}')
            need(len(want['launcher_argv']) == 1 and want['launcher_argv'][0].endswith('/trial-launcher.sh'),
                 DRIFT, f'{role} launcher argv differs: {arm}')
            need(want['server_argv'][-2:] == ['--port', '8009'], DRIFT, f'{role} server port differs: {arm}')
            need(want['environment']['full_environment_status'] == 'HOLD', DRIFT, f'{role} environment is not held: {arm}')
            regime_ok(rows[want['config_file']], arm, role, record['engine']['path'])
    return rows


def regime_ok(raw, arm, role, engine_path):
    config = json.loads(raw)
    args = config['args']
    flags = (('--loop-passes', str(WORKLOAD['loop_passes'])),
             ('--prompt-cache', str(WORKLOAD['prompt_cache'])),
             ('--conversation-cache-mib', str(WORKLOAD['conversation_cache_mib'])))
    need(all(args.count(flag) == 1 and args[args.index(flag) + 1] == value for flag, value in flags),
         REGIME, f'{role} regime flags differ: {arm}')
    atomics, tuning, simt = FEATURE_ENV[arm]
    need(config['env'].get('STRATA_PREFILL_ATOMICS') == atomics
         and config['env'].get('STRATA_ROCBLAS_TUNING') == tuning
         and config['env'].get('STRATA_SELECT_SIMT') == simt, DRIFT, f'{role} feature environment differs: {arm}')
    need(config['port'] == 8009 and config['host'] == '127.0.0.1', DRIFT, f'{role} listener differs: {arm}')
    need(config['exe'] == engine_path, DRIFT, f'{role} config engine differs: {arm}')
    return config


def verify_matrix(directory=MATRIX):
    rows = verify_manifest(directory, MATRIX_PIN, matrix_files())
    matrix = json.loads(rows['admission_matrix.json'])
    need(matrix['release'] is False and matrix['status'] == MATRIX_STATUS, DRIFT, 'matrix is not held design')
    need(matrix['accepted_bindings']['manifest_sha256'] == BINDINGS_PIN, DRIFT, 'matrix links another bindings package')
    need(matrix['qualification_receipts'] == dict.fromkeys(SEVEN_QUALIFY), DRIFT, 'matrix supplies qualification receipts')
    need(matrix['minimum_quiet_seconds'] == MIN_QUIET, DRIFT, 'matrix quiet interval differs')
    need(matrix['workload'] == WORKLOAD, DRIFT, 'matrix regime differs from the accepted regime')
    need(set(matrix['arms']) == {arm_no(arm) for arm in SEVEN}, DRIFT, 'matrix arm set differs')
    for arm in SEVEN:
        row = matrix['arms'][arm_no(arm)]
        need(row['arm'] == arm and row['release'] is False and row['status'] == 'HOLD'
             and row['needs'] == NEEDS.get(arm_no(arm), []), DRIFT, f'matrix arm is not held: {arm}')
        need(row['engine']['sha256'] == ENGINE[arm][0] and row['engine']['bytes'] == ENGINE[arm][1],
             DRIFT, f'matrix engine differs: {arm}')
        need(row['helper']['sha256'] == HELPER_SHA and row['helper']['bytes'] == HELPER_BYTES,
             DRIFT, f'matrix helper differs: {arm}')
        need(set(row['roles']) == ROLES[arm], DRIFT, f'matrix role set differs: {arm}')
        for role, want in row['roles'].items():
            need(want['release'] is False and want['config_sha256'] == ROLE_CONFIG_SHA[(arm, role)],
                 DRIFT, f'matrix {role} binding differs: {arm}')
    need(matrix['known']['launcher']['sha256'] == LAUNCHER_SHA, DRIFT, 'matrix launcher pin differs')
    need(matrix['known']['server']['sha256'] == SERVER_SHA and matrix['known']['server']['bytes'] == SERVER_BYTES,
         DRIFT, 'matrix server pin differs')
    need(matrix['known']['lane'] == {key: LANE[key] for key in ('host', 'port', 'sockets', 'state', 'lock')},
         DRIFT, 'matrix trial lane differs')
    need(matrix['arms']['06']['table']['sha256'] == TABLE_SHA and matrix['arms']['06']['table']['bytes'] == TABLE_BYTES,
         DRIFT, 'matrix table pin differs')
    return matrix


def proof_shape(number, proof):
    if not isinstance(proof, dict) or not all(is_sha(proof.get(key)) for key in PROOF_HASHES[number]):
        return False
    if number == '03':
        return proof.get('atomics') == 'not_allowed' and 'table' in proof and proof['table'] is None
    if number == '06':
        return (is_int(proof.get('probe_tokens')) and proof['probe_tokens'] == 65
                and proof.get('atomics') == 'not_allowed' and proof.get('table') == TABLE_SHA
                and all(is_int(proof.get(key)) and proof[key] > 0 for key in ('actual_T', 'nearest_row', 'solution'))
                and proof.get('request_bound_complete') is True
                and is_int(proof.get('accepted_down_dispatches')) and proof['accepted_down_dispatches'] >= 1
                and all(is_int(proof.get(key)) and proof[key] == 0 for key in ZERO_TOLERANCE))
    if number == '10':
        # The lane-cell arm: lane-cell on, with swizzle and reduce12 off or dead. No engagement
        # witness is required because swizzle cannot engage while lane-cell is on
        # (qsa_decode_attn.cu:972 gates the swizzle path on !lane_cell).
        return (proof.get('swizzle_mode') == 'off'
                and proof.get('reduce12_mode') == 'off'
                and proof.get('lane_cell') == '1'
                and proof.get('off_on_cases_complete') is True)
    if number in ENGAGEMENT_ARMS:
        return (proof.get('swizzle_mode') == 'on'
                and proof.get('lane_cell') == '0'
                and proof.get('off_on_cases_complete') is True
                and (number == '08' or proof.get('reduce12_mode') == 'on'))
    return (proof.get('serving_candidate') == ENGINE['07_wave64'][0]
            and proof.get('off_on_cases_complete') is True)


def engagement_witness(arm, receipt):
    """Mandatory request-1 dispatch witness for the query-swizzle arms.

    Timing cannot prove swizzle engagement. The witness must show request 1 served through the
    per-query path while the batched slots path declined. A missing, ambiguous, wrong-mode or
    late-only witness refuses the arm and withholds leg 2.
    """
    number = arm_no(arm)
    witness = receipt.get(ENGAGEMENT_FIELD)
    need(isinstance(witness, dict), ENGAGEMENT,
         f'{arm} has no request-1 engagement witness; timing cannot prove swizzle engagement')
    need(set(witness) == {'requests', 'served_path', 'declined_path', 'swizzle_mode', 'lane_cell',
                          'reduce12_mode'} if number == '09' else
         {'requests', 'served_path', 'declined_path', 'swizzle_mode', 'lane_cell'},
         ENGAGEMENT, f'{arm} engagement witness has unexpected or missing fields')
    requests = witness.get('requests')
    need(isinstance(requests, list) and requests and all(is_int(ordinal) for ordinal in requests),
         ENGAGEMENT, f'{arm} engagement witness has no request ordinals')
    need(1 in requests, ENGAGEMENT,
         f'{arm} engagement witness is late-only or absent for request 1; leg 2 is withheld')
    need(min(requests) == 1, ENGAGEMENT, f'{arm} engagement witness does not start at request 1')
    need(len(set(requests)) == len(requests), ENGAGEMENT, f'{arm} engagement witness repeats an ordinal (ambiguous)')
    need(witness.get('served_path') == ENGAGEMENT_SERVED, ENGAGEMENT,
         f'{arm} engagement witness does not show the per-query path served')
    need(witness.get('declined_path') == ENGAGEMENT_DECLINED, ENGAGEMENT,
         f'{arm} engagement witness does not show the batched slots path declined')
    need(witness.get('swizzle_mode') == 'on' and witness.get('lane_cell') == '0', ENGAGEMENT,
         f'{arm} engagement witness was taken in the wrong mode')
    if number == '09':
        need(witness.get('reduce12_mode') == 'on', ENGAGEMENT,
             f'{arm} engagement witness was taken without reduce12 engaged')
    return witness


def key_commitment(path=None):
    target = Path(path or QUALIFICATION_KEY_COMMITMENT)
    try:
        info = target.lstat()
        need(stat.S_ISREG(info.st_mode) and info.st_uid == 0 and not info.st_mode & 0o022,
             UNSIGNED, 'untrusted qualification key commitment')
        commitment = target.read_bytes()
    except OSError as exc:
        raise Refusal(f'{UNSIGNED}: qualification key commitment unavailable: {exc}') from exc
    need(re.fullmatch(rb'[0-9a-f]{64}\n?', commitment) is not None, UNSIGNED, 'invalid qualification key commitment')
    return commitment.strip().decode('ascii')


def commitment_digest(path=None):
    """Operator key commitment used by signature checks; tests inject only this seam."""
    return key_commitment(path)


def signature_ok(envelope, secret, commitment_path=None):
    need(isinstance(envelope, dict) and set(envelope) == {'receipt', 'hmac_sha256'},
         UNSIGNED, 'receipt envelope must hold exactly receipt and hmac_sha256')
    need(isinstance(secret, str) and re.fullmatch(r'[0-9a-f]{64}', secret) is not None,
         UNSIGNED, 'no usable operator qualification key was supplied')
    key = bytes.fromhex(secret)
    need(hmac.compare_digest(sha(key), commitment_digest(commitment_path)),
         UNSIGNED, 'key does not match the operator-controlled commitment')
    proof = envelope['hmac_sha256']
    need(isinstance(proof, str) and re.fullmatch(r'[0-9a-f]{64}', proof) is not None,
         UNSIGNED, 'missing or invalid receipt signature')
    expected = hmac.digest(key, QUALIFICATION_DOMAIN + canonical(envelope['receipt']), 'sha256').hex()
    need(hmac.compare_digest(expected, proof), UNSIGNED, 'signature does not match the canonical receipt')
    return envelope['receipt']


def check_receipt(receipt, arm, out, pins, opens, closes, now):
    number = arm_no(arm)
    need(isinstance(receipt, dict), MISSING, f'no qualification receipt for {arm}')
    need('fixture' not in receipt and receipt.get('live_evidence') is True,
         UNSIGNED, 'receipt is not declared live evidence')
    need(receipt.get('release') is False, UNSIGNED, 'receipt claims release')
    need(receipt.get('arm') == arm and receipt.get('role') == 'qualification'
         and receipt.get('created_for_role') == 'qualification',
         UNSIGNED, f'receipt names another arm or role: {arm}')
    need(receipt.get('bindings_sha256') == bindings_pin(arm), HASH_MISMATCH,
         'receipt binds another bindings package')
    need(receipt.get('window') == str(out), STALE, 'receipt belongs to another window')
    need(receipt.get('hashes') == {'config': ROLE_CONFIG_SHA[(arm, 'qualification')],
                                   'engine': ENGINE[arm][0], 'helper': HELPER_SHA, 'server': SERVER_SHA},
         HASH_MISMATCH, f'receipt artifact hashes differ from the accepted bindings: {arm}')
    need('proof' in receipt and 'drain' in receipt, UNSIGNED, 'qualification receipt lacks proof or drain evidence')
    need('leg_plan' not in receipt and 'qualification_sha256' not in receipt,
         UNSIGNED, 'qualification receipt carries graded fields')
    need(isinstance(pins, dict) and set(pins) == set(PINS) and all(map(is_sha, pins.values()))
         and receipt.get('pins') == pins, UNSIGNED, 'independent pins are missing or not the authorized pins')
    started, finished = receipt.get('started'), receipt.get('finished')
    need(is_int(opens) and is_int(closes) and is_int(started) and is_int(finished)
         and opens <= started < finished <= now <= closes, STALE,
         'receipt is stale, future-dated or outside the authorized qualification interval')
    need(is_int(receipt.get('generation')) and receipt['generation'] == 1,
         STALE, 'receipt is not a first attached generation')
    processes = receipt.get('processes')
    need(isinstance(processes, dict) and set(processes) == set(PEERS)
         and all(isinstance(row, list) and len(row) == 2 and all(is_int(x) and x > 0 for x in row)
                 for row in processes.values()), UNSIGNED, 'receipt process identities are incomplete')
    logs = receipt.get('logs')
    need(isinstance(logs, dict) and set(logs) == set(LOGS)
         and all(isinstance(value, str) and value for value in logs.values())
         and len(set(logs.values())) == len(LOGS), UNSIGNED, 'receipt log identities are incomplete or reused')
    record = json.loads((arm_dir(arm) / f'{arm}.record.json').read_bytes())
    need(receipt.get('receipt_path') == record['roles']['qualification']['planned_outputs']['receipt'],
         HASH_MISMATCH, 'receipt path differs from the accepted binding')
    need(proof_shape(number, receipt['proof']), UNSIGNED, f'{number} qualification proof is incomplete')
    if number in ENGAGEMENT_ARMS:
        engagement_witness(arm, receipt)
    drain = receipt['drain']
    need(isinstance(drain, dict) and drain.get('departed') is True and drain.get('lane_absent') is True
         and is_int(drain.get('quiet_from')) and is_int(drain.get('quiet_until'))
         and finished <= drain['quiet_from'] <= drain['quiet_until'] <= now
         and drain['quiet_until'] - drain['quiet_from'] >= MIN_QUIET,
         STALE, f'{arm} did not finish with a verified {MIN_QUIET}-second drain')
    return receipt


def check_authorization(authorization, arm, out, now):
    need(isinstance(authorization, dict), RELEASE, 'no operator arm authorization supplied')
    need(bool(authorization.get('host')) and authorization.get('window') == str(out),
         RELEASE, 'authorization is for another host or window')
    need(is_int(authorization.get('expires_unix')) and authorization['expires_unix'] > now,
         RELEASE, 'authorization has no current expiry')
    entries = authorization.get('arms')
    need(isinstance(entries, dict) and arm in entries, RELEASE, f'authorization does not name {arm}')
    entry = entries[arm]
    need(isinstance(entry, dict) and entry.get('release') is True, RELEASE, f'authorization does not release {arm}')
    need(entry.get('engine_sha256') == ENGINE[arm][0], RELEASE, f'authorization names another engine for {arm}')
    need(isinstance(authorization.get('pins'), dict) and set(authorization['pins']) == set(PINS),
         RELEASE, 'authorization does not carry the independent pins')
    return entry


def admit(arm, out, authorization, secret, now, commitment_path=None):
    need(arm in BOUND, DRIFT, f'{arm} needs no qualification receipt')
    entry = check_authorization(authorization, arm, out, now)
    path = Path(out) / 'qualification' / f'{arm}.identity.json'
    need(path.is_file() and not path.is_symlink(), MISSING, f'no qualification receipt at {path}')
    try:
        envelope = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise Refusal(f'{MISSING}: unreadable qualification receipt: {exc}') from exc
    receipt = signature_ok(envelope, secret, commitment_path)
    checked = check_receipt(receipt, arm, out, authorization['pins'],
                            entry.get('qualification_opens'), entry.get('qualification_closes'), now)
    return {'arm': arm, 'role': 'qualification', 'release': True,
            'receipt_sha256': receipt_sha(checked), 'status': 'ADMITTED_WITH_QUALIFICATION'}


def verify_extension(directory=EXTENSION):
    """Verify this package's own static projections for arms 08 and 09.

    The accepted seven-arm package is not involved; it stays byte-identical and read-only.
    """
    rows = verify_manifest(directory, EXTENSION_PIN, extension_files())
    plan = json.loads(rows['binding_plan.json'])
    need(plan['release'] is False and plan['executed'] is False, DRIFT,
         'extension plan claims release or execution')
    need(plan['schema'] == 'query-swizzle-extension-binding-v1', DRIFT, 'extension schema differs')
    need(plan['workload'] == {**WORKLOAD, 'temperature': 1.0}, DRIFT,
         'extension grading regime differs from the accepted regime')
    need(plan['lane'] == LANE, DRIFT, 'extension trial lane differs from the accepted lane')
    need(plan['trial_launcher']['sha256'] == LAUNCHER_SHA, DRIFT, 'extension launcher pin differs')
    need(plan['trial_server']['sha256'] == SERVER_SHA and plan['trial_server']['bytes'] == SERVER_BYTES,
         DRIFT, 'extension server pin differs')
    need(plan['tuning_table']['sha256'] == TABLE_SHA and plan['tuning_table']['bytes'] == TABLE_BYTES,
         DRIFT, 'extension table pin differs')
    need(plan['qualification_receipts'] == dict.fromkeys(EXTENSION_ARMS), DRIFT,
         'extension supplies qualification receipts')
    need(list(plan['arms']) == list(EXTENSION_ARMS), DRIFT, 'extension arm order differs')
    witness = plan['engagement_witness']
    need(witness['required'] is True and witness['arms'] == list(SWIZZLE_ARMS)
         and witness['receipt_field'] == ENGAGEMENT_FIELD
         and witness['must_show_path'] == ENGAGEMENT_SERVED
         and witness['must_show_declined_path'] == ENGAGEMENT_DECLINED
         and witness['must_show_ordinal'] == 1, DRIFT, 'extension engagement witness contract differs')
    need(list(witness['not_required']) == ['10_lane_cell_on'], DRIFT,
         'extension does not record why arm 10 needs no engagement witness')
    need(plan['evidence']['arm_boot_config_01']['sha256'] == ARM01_PIN, DRIFT,
         'extension does not cite arm 01 as its shape authority')
    for arm in EXTENSION_ARMS:
        raw_record = rows[f'{arm}.record.json']
        need(sha(raw_record) == RECORD_SHA[arm], DRIFT, f'record digest differs: {arm}')
        need(plan['arms'][arm]['record_sha256'] == RECORD_SHA[arm], DRIFT,
             f'extension plan names another record digest: {arm}')
        record = json.loads(raw_record)
        need(record['arm'] == arm and record['release'] is False and record['executed'] is False
             and record['status'] == 'STATIC_PROJECTION_ONLY', DRIFT,
             f'record is not a held projection: {arm}')
        need(record['qualification_required'] is True, DRIFT, f'qualification flag differs: {arm}')
        need(record['qualification_receipt'] is None, DRIFT, f'record carries a receipt: {arm}')
        need(record['engine']['sha256'] == ENGINE[arm][0] and record['engine']['bytes'] == ENGINE[arm][1],
             DRIFT, f'engine pin differs: {arm}')
        need(record['helper']['sha256'] == HELPER_SHA and record['helper']['bytes'] == HELPER_BYTES,
             DRIFT, f'helper pin differs: {arm}')
        need(record['launcher_precheck_only']['sha256'] == PRECHECK[arm], DRIFT,
             f'launcher precheck differs: {arm}')
        need(record['historical_production_launcher']['trial_route'] is False, DRIFT,
             f'launcher marked as trial: {arm}')
        derivation = record['derivation']
        need(derivation['base_config_sha256'] == ARM01_PIN, DRIFT,
             f'{arm} is not derived from arm 01 as its shape authority')
        need(derivation['env_set'] == SWIZZLE_SET[arm], DRIFT, f'{arm} env delta differs from the brief')
        need(sorted(derivation['env_unset_removed']) == sorted(SWIZZLE_SET[arm]), DRIFT,
             f'{arm} env_unset delta differs from the brief')
        need(set(record['roles']) == ROLES[arm], DRIFT, f'role set differs: {arm}')
        for role, want in record['roles'].items():
            need(sha(rows[want['config_file']]) == want['config_sha256'] == ROLE_CONFIG_SHA[(arm, role)],
                 DRIFT, f'{role} config digest differs: {arm}')
            need(want['release'] is False and want['graded'] is (role == 'graded'), DRIFT,
                 f'{role} role flags differ: {arm}')
            need(want['environment']['full_environment_status'] == 'HOLD', DRIFT,
                 f'{role} environment is not held: {arm}')
            config = regime_ok(rows[want['config_file']], arm, role, record['engine']['path'])
            need(config['env'].get('STRATA_ATTN_LANECELL') == LANECELL_REQUIRED[arm], DRIFT,
                 f'{role} lane-cell must be exactly {LANECELL_REQUIRED[arm]} for {arm}')
            for key, value in SWIZZLE_SET[arm].items():
                need(config['env'].get(key) == value, DRIFT, f'{role} {key} differs: {arm}')
                need(key not in config['env_unset'], DRIFT, f'{role} {key} is still unset: {arm}')
            for key in ('STRATA_GFX906_ATTN_QUERY_SWIZZLE', 'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE',
                        'STRATA_GFX906_ATTN_REDUCE12', 'STRATA_GFX906_ATTN_REDUCE12_TRACE'):
                if key not in SWIZZLE_SET[arm]:
                    need(key in config['env_unset'] and key not in config['env'],
                         DRIFT, f'{role} {key} must stay provably off: {arm}')
    return rows


def static_status(arm):
    if arm_no(arm) in ENGAGEMENT_ARMS:
        return (f'QUALIFICATION REQUIRED: {arm} needs a signed in-window receipt carrying a '
                'request-1 per-query engagement witness and an operator authorization; neither is '
                'supplied by this package')
    if arm_no(arm) in QUALIFY:
        return (f'QUALIFICATION REQUIRED: {arm} needs a signed in-window receipt and an operator '
                'authorization; neither is supplied by this package')
    return f'NO QUALIFICATION REQUIRED: {arm} is an accepted binding with a proven boot record'
