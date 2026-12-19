"""Pure comparisons for predeclared synthetic fixtures. No live admission API."""
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BINDINGS = HERE.parent / 'combined_window_seven_arm_bindings_20261217'
PIN = '76a6971075758b8cc3cec56ab9a88bc1d8f4f7966973b6ce5e218db3ff46f7bd'
FIXTURE = 'synthetic-not-live-v1'
QUALIFY = {'03', '06', '07'}
PEERS = {'supervisor', 'launcher', 'engine', 'helper', 'server'}
PINS = {'argv_env', 'assets', 'runtime_devices', 'observer', 'payload_scope', 'host_window_owner'}
HOLD_KEYS = {'full_role_argv_and_environment', 'model_and_auxiliary_assets',
             'runtime_loader_tool_and_device_closure', 'observer_executable_and_contract',
             'qualification_payload_and_scope', 'window_host_and_owner_authorization'}
PROOF_HASHES = {
    '03': {'atomics_evidence', 'matched_default_profile'},
    '06': {'request_digest', 'dispatch_witness', 'parity', 'matched_03_control'},
    '07': {'accepted_device_gate', 'off_dispatch', 'on_dispatch', 'parity', 'serving_evidence'},
}
LOGS = {'engine', 'helper', 'server', 'launcher'}


class Refusal(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Refusal(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def receipt_sha(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def checked_matrix():
    raw = (BINDINGS / 'SHA256SUMS').read_bytes()
    require(sha(raw) == PIN, 'BINDINGS_MANIFEST')
    bound = {}
    for line in raw.decode().splitlines():
        digest, name = line.split('  ')
        require(Path(name).name == name and name not in bound, 'BINDINGS_ENTRY')
        bound[name] = (BINDINGS / name).read_bytes()
        require(sha(bound[name]) == digest, 'BINDINGS_BYTES')
    plan = json.loads(bound['binding_plan.json'])
    m = json.loads((HERE / 'admission_matrix.json').read_bytes())
    require(m['release'] is False and m['status'] == 'ACCEPT_FOR_DESIGN_HOLD_INTEGRATION'
            and m['accepted_bindings']['manifest_sha256'] == PIN and m['workload'] == plan['workload']
            and m['known'] == {'server': plan['trial_server'], 'launcher': plan['trial_launcher'], 'lane': plan['lane']}
            and m['qualification_receipts'] == dict.fromkeys(QUALIFY) and m['minimum_quiet_seconds'] == 20,
            'MATRIX_HOLD_OR_BINDINGS')
    require(set(m['independent_pre_stop_holds']) == HOLD_KEYS and all(
        h == {'status': 'HOLD', 'expected_sha256': None} for h in m['independent_pre_stop_holds'].values()),
        'MATRIX_EXPECTED_PINS_NOT_HELD')
    require(set(m['arms']) == {'01', '02', '03', '04', '05', '06', '07'}, 'MATRIX_ARM_SET')
    for arm, name in plan['arm_records'].items():
        a = m['arms'][arm[:2]]
        record = json.loads(bound[name])
        deps = {'04': ['02'], '05': ['02'], '06': ['03']}.get(arm[:2], [])
        require(a['arm'] == arm and a['release'] is False and a['status'] == 'HOLD' and a['needs'] == deps
                and a['engine'] == record['engine'] and a['helper'] == record['helper']
                and set(a['roles']) == set(record['roles']), 'MATRIX_ARM_BINDING')
        for role, r in record['roles'].items():
            want = {k: r[k] for k in ('release', 'config_file', 'config_sha256', 'planned_outputs')}
            require(a['roles'][role] == want and want['release'] is False
                    and sha(bound[want['config_file']]) == want['config_sha256'], 'MATRIX_ROLE_BINDING')
    require(m['arms']['06']['table'] == plan['tuning_table'], 'MATRIX_TABLE_BINDING')
    return m


def proof_shape(m, arm_id, proof):
    if not isinstance(proof, dict) or not all(is_sha(proof.get(k)) for k in PROOF_HASHES[arm_id]):
        return False
    if arm_id == '03':
        return (proof.get('atomics') == 'not_allowed' and 'table' in proof and proof['table'] is None)
    if arm_id == '06':
        return (type(proof.get('probe_tokens')) is int and proof['probe_tokens'] == 65
                and proof.get('atomics') == 'not_allowed'
                and proof.get('table') == m['arms']['06']['table']['sha256']
                and all(type(proof.get(k)) is int and proof[k] > 0 for k in ('actual_T', 'nearest_row', 'solution'))
                and proof.get('request_bound_complete') is True
                and type(proof.get('accepted_down_dispatches')) is int and proof['accepted_down_dispatches'] >= 1
                and all(type(proof.get(k)) is int and proof[k] == 0 for k in (
                    'fallbacks', 'refusals', 'default_bucket_hits', 'table_misses', 'unobservable_dispatches')))
    return (proof.get('serving_candidate') == m['arms']['07']['engine']['sha256']
            and proof.get('off_on_cases_complete') is True)


def match(m, expected, receipt, arm_id, role):
    require(isinstance(receipt, dict), 'RECEIPT_REQUIRED')
    require(isinstance(expected, dict) and expected.get('fixture') == FIXTURE
            and receipt.get('fixture') == FIXTURE and receipt.get('live_evidence') is False
            and receipt.get('release') is False, 'SYNTHETIC_ONLY')
    require(receipt.get('arm') == arm_id and receipt.get('role') == role, 'WRONG_ROLE')
    require(receipt.get('bindings_sha256') == PIN, 'WRONG_BINDINGS')
    require(expected.get('window') and receipt.get('window') == expected['window'], 'WRONG_WINDOW')
    require(receipt.get('created_for_role') == role, 'ROLE_CROSS_CONTAMINATION')
    arm = m['arms'][arm_id]
    require(role in arm['roles'], 'WRONG_ROLE')
    want = arm['roles'][role]
    require(receipt.get('hashes') == {'config': want['config_sha256'], 'engine': arm['engine']['sha256'],
            'helper': arm['helper']['sha256'], 'server': m['known']['server']['sha256']}, 'WRONG_ARTIFACT_HASH')
    pins = expected.get('pins')
    require(isinstance(pins, dict) and set(pins) == PINS and all(map(is_sha, pins.values()))
            and receipt.get('pins') == pins, 'INDEPENDENT_PINS_REQUIRED')
    start, end = receipt.get('started'), receipt.get('finished')
    require(type(start) is int and type(end) is int
            and expected['opens'] <= start < end <= expected['now'] <= expected['closes'], 'STALE_OR_FUTURE')
    require(type(receipt.get('generation')) is int and receipt['generation'] == 1, 'WRONG_GENERATION')
    procs = expected.get('processes', {}).get(role)
    require(isinstance(procs, dict) and set(procs) == PEERS and receipt.get('processes') == procs
            and all(isinstance(p, list) and len(p) == 2 and all(type(i) is int and i > 0 for i in p)
                    for p in procs.values()), 'WRONG_PROCESS_IDENTITY')
    logs = expected.get('logs', {}).get(role)
    require(isinstance(logs, dict) and set(logs) == LOGS
            and all(isinstance(x, str) and x for x in logs.values())
            and len(set(logs.values())) == len(LOGS) and receipt.get('logs') == logs
            and receipt.get('receipt_path') == want['planned_outputs']['receipt'], 'WRONG_ROLE_LOG_OR_RECEIPT')
    if role == 'qualification':
        code = {'03': 'ATOMICS_OR_DEFAULT_MISSING', '06': 'WITNESS_06_INCOMPLETE', '07': 'DEVICE_PROOF_07_INCOMPLETE'}[arm_id]
        proof = receipt.get('proof')
        require(proof_shape(m, arm_id, proof) and proof == expected.get('proof'), code)
        require('leg_plan' not in receipt and 'qualification_sha256' not in receipt, 'ROLE_CROSS_CONTAMINATION')
        drain = receipt.get('drain')
        require(isinstance(drain, dict) and drain.get('departed') is True and drain.get('lane_absent') is True
                and type(drain.get('quiet_from')) is int and type(drain.get('quiet_until')) is int
                and end <= drain['quiet_from'] <= drain['quiet_until'] <= expected['now']
                and drain['quiet_until'] - drain['quiet_from'] >= m['minimum_quiet_seconds'], 'DRAIN_FAILED')
    else:
        require('proof' not in receipt and 'drain' not in receipt
                and receipt.get('leg_plan') == m['workload']['graded_legs'], 'ROLE_CROSS_CONTAMINATION')


def compare_synthetic(m, expected, arm_id, qualification, graded):
    """Return no admission state; raise on a mismatching synthetic comparison."""
    require(arm_id in m['arms'], 'WRONG_ROLE')
    require(isinstance(expected, dict) and expected.get('arm') == arm_id, 'INDEPENDENT_PINS_REQUIRED')
    if arm_id in QUALIFY:
        match(m, expected, qualification, arm_id, 'qualification')
    else:
        require(qualification is None, 'ROLE_CROSS_CONTAMINATION')
    match(m, expected, graded, arm_id, 'graded')
    if arm_id in QUALIFY:
        require(graded.get('qualification_sha256') == receipt_sha(qualification), 'STALE_QUALIFICATION_LINK')
        require(qualification['drain']['quiet_until'] <= graded['started'], 'BOOT_BEFORE_DRAIN')
        require(not ({tuple(p) for p in graded['processes'].values()}
                     & {tuple(p) for p in qualification['processes'].values()})
                and not (set(graded['logs'].values()) & set(qualification['logs'].values())), 'ROLE_CROSS_CONTAMINATION')
    else:
        require('qualification_sha256' not in graded, 'ROLE_CROSS_CONTAMINATION')
