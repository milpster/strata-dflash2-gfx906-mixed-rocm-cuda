"""Offline controls-only dispatcher; no installed host binding or live CLI."""

import hashlib
import json
import math
import os
from pathlib import Path
from types import ModuleType

WINDOW = Path('/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3')
OUT = WINDOW / 'controls_only_window_20261217'
GUARD = WINDOW / 'five_leg_stop_recovery_boundary.py'
BASE = WINDOW / 'fixed_five_leg_window_e4863709/fixed_baseline_operation.py'
RUNNER = WINDOW / 'fastest_atom_pin_evidence_draft_20261217/run_warm_temp0_ladder.boundary_candidate.py'
RESTORE = WINDOW / 'part3e_registry_draft_20261217/draft_runner.py'
PINS = {
    GUARD: 'f9eb7453948004ca1c2479d4b9ba0521039e02fb72ba4b6238fe09ab05ab4ad2',
    BASE: '851654fc79531d060ec30fed544210e3b7ec7b4cedf38a89bcb8e2c890c27a1e',
    RUNNER: 'e486370919d5d510c7cbc1d619852bdb6c57a78d6c64dd0b577df3feeaa5e15c',
    RESTORE: 'd73bf6a528250cfcdc07fd34dc48d8b55e731d2c1b05288f5899f3628128e6d1',
    WINDOW / 'direct_sequence_window_plan_20261217/SEQUENCE_SPEC.txt':
        '6279c51180e84ae80cff1a747780843cbe6fa6d62a2208232a567b344d34610b',
    WINDOW / 'direct_sequence_window_plan_20261217/SEQUENCE_SPEC_v2.txt':
        'da3643f2572f0fbab2049281ec3bf867c0558a777e5c0e02a2032b7a2fb6b4c3',
}
SOCKETS = ('trial-spill40.sock', 'trial-spill40-2.sock',
           'prod-iq3xxs-ud-mixed.sock', 'prod-iq3xxs-ud-mixed2.sock')
LEGS = ('warmup', 'warm_repeat_1', 'warm_repeat_2', 'warm_repeat_3', 'warm_repeat_4')
ATOMICS = 'STRATA_PREFILL_ATOMICS'
CONTROL_DIR = WINDOW / 'controls_block_manifest_20261217'
MANIFEST = CONTROL_DIR / 'controls_manifest.json'
DRAFT_MANIFEST_SHA = '1ae428f138ce72d61fbef1a7b79bb9251fce43ea537a5f9e0e42f309d8a7b8b2'
PIN_APPROVAL = CONTROL_DIR / 'arm_pin_approval.json'
RELEASE_GATE = CONTROL_DIR / 'release_gate.json'
PRIVATE = Path(__file__).with_name('private_controls_binding.py').resolve()
SELECTOR_GRADER = WINDOW / 'part3c_selector_evidence_draft_20261217/selector_evidence.py'
SELECTOR_SHA = 'b3cdaca630f025159e266e08c9011903dd9e1e7b2f097495d2605801a88f6e46'
STOP_MARKER = 'stop-all: before=0 after=0 — ALL STOPPED'
OPERATIONS = ('initial_stop', 'control_boot', 'measurement', 'trial_teardown', 'checked_restore', 'swift_completion')
E = '/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin/rpcw-hip/strata'
D = str(WINDOW / 'candidate-pin-part3d-23c03e0ea4/rpcw-hip/strata')
E_SHA = 'd995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2'
D_SHA = 'ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891'
HELPER_SHA = 'bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b'
E_HELPER = '/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin/rpcw-cuda/strata-expert-helper'
D_HELPER = str(WINDOW / 'candidate-pin-part3d-23c03e0ea4/rpcw-cuda/strata-expert-helper')
COMMON_ABSENT = ('STRATA_LOOP_ALLOC_CD', 'STRATA_PF_GEMM', 'STRATA_WMMA_GEMM', 'STRATA_IQ_MT_MIN',
                 'STRATA_GFX906_ATTN_QUERY_SWIZZLE', 'STRATA_GFX906_ATTN_REDUCE12', 'STRATA_ATTN_LANECELL',
                 'STRATA_ATTN_PRE75', 'STRATA_ATTN_DAILY', 'STRATA_ATTN_MERGE_V2', 'STRATA_ATTN_V3',
                 'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE', 'STRATA_GFX906_ATTN_REDUCE12_TRACE')
SELECT_ABSENT = ('STRATA_SELECT_OLD', 'STRATA_SELECT_WMMA', 'STRATA_SELECT_ALT_MIN_TOKENS')
ATTENTION = '01_attention_all_off_control'
SELECTOR = '02_selector_mode_zero_control'
DEFAULT = '03_down_projection_default_control'
REGISTRY = {
    ATTENTION: ('attention_all_off', 'unpinned', E, E_SHA, E_HELPER, HELPER_SHA, {}, (*COMMON_ABSENT, ATOMICS)),
    SELECTOR: ('selector_mode_zero', 'unpinned', E, E_SHA, E_HELPER, HELPER_SHA,
               {'STRATA_SELECT_SIMT': '0'}, (*COMMON_ABSENT, ATOMICS, *SELECT_ABSENT)),
    DEFAULT: ('down_projection_default', 'default_not_allowed', D, D_SHA, D_HELPER, HELPER_SHA,
              {ATOMICS: 'not_allowed'}, (*COMMON_ABSENT, 'STRATA_ROCBLAS_TUNING', 'STRATA_ROCBLAS_VERBOSE')),
}
COMPLETION = {'model': 'ud-iq3_xxs', 'messages': [{'role': 'user', 'content': 'Reply with only OK.'}],
              'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False},
              'max_tokens': 16, 'stream': False}
ERRORS = (Exception, KeyboardInterrupt, SystemExit)


class Refused(RuntimeError):
    pass


class SharedFailure(RuntimeError):
    pass


class UnknownArmID(Refused):
    pass


class ArmOrderMismatch(Refused):
    pass


class ManifestDigestMismatch(Refused):
    pass


class EnginePinMismatch(Refused):
    pass


class HelperPinMismatch(Refused):
    pass


class ApprovalAbsent(Refused):
    pass


class ApprovalManifestMismatch(Refused):
    pass


class ReleaseGateUnavailable(Refused):
    pass


class UnsupportedReleaseGateKind(Refused):
    pass


class LocalRecordRiskRefused(Refused):
    pass


class PreflightReceiptUnwritable(Refused):
    pass


class StopPhaseRefused(Refused):
    pass


def _unavailable_stop(*args, **kwargs):
    raise StopPhaseRefused('stop is not available from preflight binding')


class RecoveryPaths:
    __slots__ = ('out',)
    stop_stack = staticmethod(_unavailable_stop)

    def __init__(self, out):
        self.out = out


class SocketInspectionRefused(SharedFailure):
    pass

def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read_pin(path, digest):
    if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_file():
        raise Refused(f'not a literal pinned file: {path}')
    data = path.read_bytes()
    if _sha(data) != digest:
        raise Refused(f'pin mismatch: {path}')
    return data


def _load_base():
    base = ModuleType('sequence_pinned_baseline')
    base.__file__ = str(BASE)
    exec(compile(_read_pin(BASE, PINS[BASE]), str(BASE), 'exec'), vars(base))
    return base


def _write(path, item):
    data = (json.dumps(item, sort_keys=True, allow_nan=False) + '\n').encode()
    staged = path.with_suffix(path.suffix + '.pending')
    created = False
    try:
        with staged.open('xb') as out:
            created = True
            if out.write(data) != len(data):
                raise OSError(f'short receipt write: {path}')
            out.flush()
            os.fsync(out.fileno())
        if staged.read_bytes() != data:
            raise OSError(f'receipt read-back mismatch: {path}')
        os.link(staged, path)
    finally:
        if created:
            staged.unlink()


def _error(error):
    return f'{type(error).__name__}: {error}'


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _refs(refs):
    if not isinstance(refs, list) or not refs:
        raise Refused('required evidence pins missing')
    for ref in refs:
        _read_pin(Path(ref['path']), ref['sha256'])


def _strict_json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise Refused(f'duplicate JSON key: {key}')
            result[key] = value
        return result

    def invalid(value):
        raise Refused(f'invalid JSON number: {value}')

    try:
        result = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)
    except (ValueError, TypeError) as error:
        raise Refused('invalid JSON record') from error
    if type(result) is not dict:
        raise Refused('expected a JSON record')
    return result


def _read_approval(path, digest):
    if not path or not digest:
        raise ApprovalAbsent('approval record and pin are required')
    try:
        raw = _read_pin(Path(path), digest)
    except FileNotFoundError as error:
        raise ApprovalAbsent(f'approval record absent: {path}') from error
    return raw, _strict_json(raw)

def _ordered_arms(manifest):
    entries, order = manifest.get('arms'), manifest.get('arm_order')
    if not isinstance(entries, dict) or not isinstance(order, list):
        raise ArmOrderMismatch('expected the complete fixed controls order')
    if any(type(k) is not str for k in order):
        raise ArmOrderMismatch('arm order must contain literal strings')
    unknown = (set(entries) | set(order)) - set(REGISTRY)
    if unknown:
        raise UnknownArmID(f'unknown arm IDs: {sorted(unknown)}')
    if list(entries) != list(REGISTRY) or order != list(REGISTRY):
        raise ArmOrderMismatch('missing, duplicate or reordered control arm')
    return entries


def _pin_artifact(path, digest, refusal):
    try:
        _read_pin(Path(path), digest)
    except (OSError, Refused, ValueError, TypeError) as error:
        raise refusal(f'cannot verify literal path and SHA-256: {path}') from error


def _arm_refs(entry):
    _pin_artifact(entry['exe'], entry['sha256'], EnginePinMismatch)
    _pin_artifact(entry['helper']['path'], entry['helper']['sha256'], HelperPinMismatch)
    _refs([entry['runtime'], entry['config'], entry['binding'], entry['workload_pin']])
    _refs(entry['prerequisites'])
    _refs(entry['controls'])
    if entry['id'] == DEFAULT:
        _refs([entry['matched_tuned_config'], entry['tuning_table']])


RISK_ACKNOWLEDGEMENT = 'The operator accepted that a locally written record cannot prove who approved it.'


def _release_gate(manifest, gate_pin, inventory):
    """The local record binds bytes and scope, not who approved the stop."""
    if gate_pin is None or not inventory.get('release_gate_sha256'):
        raise ApprovalAbsent('independently pinned release gate is required')
    if gate_pin != {'path': str(RELEASE_GATE), 'sha256': inventory['release_gate_sha256']}:
        raise ApprovalManifestMismatch('release gate reference disagrees with accepted inventory')
    _, gate = _read_approval(RELEASE_GATE, inventory['release_gate_sha256'])
    kind = gate.get('gate_kind')
    if kind == 'unavailable':
        raise ReleaseGateUnavailable('no trustworthy release gate is available')
    if kind != 'operator_local_record':
        raise UnsupportedReleaseGateKind(f'release gate kind not implemented: {kind!r}')
    if (gate.get('authorship_proven') is not False
            or gate.get('risk_acknowledgement') != RISK_ACKNOWLEDGEMENT):
        raise LocalRecordRiskRefused('local record must disclaim authorship and preserve the exact risk acknowledgement')
    digest = inventory['manifest_sha256']
    if gate.get('final_manifest_sha256') != digest:
        raise ApprovalManifestMismatch('release gate is for a different manifest')
    expected = {'schema_version': 1, 'record_type': 'release_gate', 'gate_kind': 'operator_local_record',
                'final_manifest_sha256': digest, 'owner': manifest.get('owner'), 'arms': list(REGISTRY),
                'operations': list(OPERATIONS), 'measurement_requests': 15, 'requests_per_arm': 5,
                'retries': 0, 'cutoff': manifest.get('cutoff'), 'reserve': manifest.get('reserve'),
                'authorship_proven': False, 'risk_acknowledgement': RISK_ACKNOWLEDGEMENT}
    if (gate != expected or any(type(gate.get(k)) is not int for k in
                                ('schema_version', 'measurement_requests', 'requests_per_arm', 'retries'))
            or not _positive(gate.get('cutoff')) or not _positive(gate.get('reserve'))
            or not isinstance(manifest.get('owner'), str) or not manifest['owner'].strip()):
        raise Refused('release gate owner, scope or budget mismatch')
    return gate


def _host_ready(io, owner_id):
    return (io.owner_identity() == owner_id and io.readiness_verified() is True
            and io.gpu_exclusive() is True and io.shared_safe() is True)


def _release(io, manifest_pin, gate_pin, inventory):
    digest = inventory['manifest_sha256']
    if manifest_pin != {'path': str(MANIFEST), 'sha256': digest}:
        raise ManifestDigestMismatch('manifest reference disagrees with accepted inventory')
    try:
        raw = _read_pin(MANIFEST, digest)
    except (OSError, Refused, ValueError) as error:
        raise ManifestDigestMismatch('manifest bytes do not match accepted digest') from error
    manifest = _strict_json(raw)
    entries = _ordered_arms(manifest)
    gate = _release_gate(manifest, gate_pin, inventory)
    pin_raw, pin = _read_approval(PIN_APPROVAL, inventory['arm_pin_approval_sha256'])
    if pin.get('final_manifest_sha256') != digest:
        raise ApprovalManifestMismatch('arm-3 pin approval is for a different manifest')
    arm3 = entries[DEFAULT]
    expected_pin = {'schema_version': 1, 'record_type': 'arm_pin_approval',
                    'approval_text': 'Approve ac44ee86 with table off', 'approved_on': '2026-12-17',
                    'arm_id': DEFAULT, 'engine_path': arm3['exe'], 'engine_sha256': arm3['sha256'],
                    'table_state': 'absent', 'required_atomics': 'not_allowed',
                    'window_authorized': False, 'final_manifest_sha256': digest,
                    'approver_id': pin.get('approver_id'), 'approval_source_ref': pin.get('approval_source_ref')}
    if (pin != expected_pin or type(pin.get('schema_version')) is not int
            or pin.get('window_authorized') is not False
            or not all(isinstance(pin[k], str) and pin[k].strip() for k in ('approver_id', 'approval_source_ref'))
            or not callable(getattr(io, 'verify_arm_pin_source', None))
            or io.verify_arm_pin_source(pin_raw) is not True):
        raise Refused('arm-pin approval identity or source not independently verified, or record is malformed or out of scope')
    if (manifest.get('release') is not True or manifest.get('output') != str(OUT)
            or manifest.get('port') != 8009 or manifest.get('sockets') != list(SOCKETS[:2])):
        raise Refused('controls manifest is not released for this fixed output and route')
    for key in ('cutoff', 'reserve', 'initial_bound', 'recovery_bound', 'fallback_bound'):
        if not _positive(manifest.get(key)):
            raise Refused(f'missing approved timing bound: {key}')
    if io.now() >= manifest['cutoff'] - manifest['reserve']:
        raise Refused('release gate expired or recovery reserve reached')
    if (manifest['initial_bound'] <= 5 or manifest['recovery_bound'] <= 5
            or manifest['fallback_bound'] <= 35):
        raise Refused('stop and drain bounds omit quiet sampling or fallback wait')
    if manifest['reserve'] < manifest['recovery_bound'] + manifest['fallback_bound'] + 60:
        raise Refused('reserve does not cover recovery, fallback and full completion')
    binding = manifest.get('owner_binding')
    if binding != inventory.get('owner_binding') or not isinstance(binding, dict) or set(binding) != {'path', 'sha256'}:
        raise Refused('owner binding differs from the accepted inventory')
    _refs([binding, *manifest['pins']])
    for i, (arm, entry) in enumerate(entries.items()):
        boot, pin_profile, exe, sha, helper, helper_sha, set_env, unset = REGISTRY[arm]
        if (entry['exe'], entry['sha256']) != (exe, sha):
            raise EnginePinMismatch(f'wrong engine reference for {arm}')
        if entry['helper'] != {'path': helper, 'sha256': helper_sha}:
            raise HelperPinMismatch(f'wrong helper reference for {arm}')
        if (entry['id'] != arm or entry['kind'] != 'control' or entry['variant'] is not False
                or entry['boot_profile'] != boot or entry['pin_profile'] != pin_profile
                or entry['set'] != set_env or len(entry['unset']) != len(unset) or set(entry['unset']) != set(unset)
                or entry['leg_ids'] != list(LEGS) or entry['all_legs_graded'] is not True
                or type(entry['retries']) is not int or entry['retries'] != 0
                or type(entry['request_cap']) is not int or entry['request_cap'] != 5 or entry['speed_bar'] is not None
                or not _positive(entry['arm_bound']) or not _positive(entry['leg_bound'])
                or not _positive(entry['teardown_bound']) or entry['teardown_bound'] <= 5
                or entry['arm_bound'] < 5 * entry['leg_bound'] + entry['teardown_bound']):
            raise Refused(f'control profile mismatch: {arm}')
        deps = entry['depends']
        if not isinstance(deps, list) or deps != list(dict.fromkeys(deps)) or any(
                dep not in list(REGISTRY)[:i] for dep in deps):
            raise Refused(f'dependencies must name earlier controls only: {arm}')
        _arm_refs(entry)
    return raw, manifest, gate

def _boot_env(entry, identity):
    env = identity.get('env')
    if identity.get('child_env_capture_ok') is not True or not isinstance(env, dict):
        return False
    return (all(env.get(key) == value for key, value in entry['set'].items())
            and all(key in env and env[key] is None for key in entry['unset']))


def _socket_evidence(io, row, limit=None):
    row['sockets'] = {}
    errors = []
    for name in SOCKETS:
        try:
            observed = (io.inspect_socket(name, timeout=_remaining(io, limit)) if limit is not None
                        else io.inspect_socket(name))
            if (not isinstance(observed, dict) or observed.get('ok') is not True
                    or type(observed.get('absent')) is not bool):
                row['sockets'][name] = observed
                raise SocketInspectionRefused(f'unverified socket observation: {name}')
            row['sockets'][name] = observed
            if observed.get('dangling') is True:
                row['sockets'][name] = {**observed, 'absent': False}
        except ERRORS as error:
            row['sockets'].setdefault(name, {'inspection_error': _error(error)})
            errors.append(f'{name}: {_error(error)}')
    if errors:
        raise SocketInspectionRefused('; '.join(errors))
    return all(item['absent'] is True for item in row['sockets'].values())


def _remaining(io, deadline):
    remaining = deadline - io.now()
    if not _positive(remaining):
        raise TimeoutError('stop and drain budget exhausted')
    return remaining


def _drain(io, evidence):
    limit = evidence['drain_deadline']
    samples = evidence.setdefault('samples', [])
    for i in range(6):
        row = {'sample': i}
        samples.append(row)
        try:
            absent = _socket_evidence(io, row, limit)
            row['process'] = io.inspect_stack(timeout=_remaining(io, limit))
            row['port'] = io.inspect_port(8009, timeout=_remaining(io, limit))
            _remaining(io, limit)
            row['quiet'] = (row['process']['ok'] is True and row['process']['empty'] is True
                            and row['port']['ok'] is True and row['port']['empty'] is True and absent)
        except ERRORS as error:
            row.update(quiet=False, error=_error(error))
        if not row['quiet']:
            evidence.update(failed_check='independent_drain', sample=i)
            return False
        if i < 5:
            if limit - io.now() <= 1:
                evidence.update(failed_check='drain_budget', sample=i)
                return False
            io.sleep(1)
    return True

def _stop(io, signal_stop, evidence, bound, *, drain_deadline=None):
    evidence['bound_seconds'] = bound
    evidence['drain_deadline'] = io.now() + bound if drain_deadline is None else drain_deadline
    raw = signal_stop(signal_deadline=evidence['drain_deadline'] - 5)
    evidence['raw_stop'] = raw
    code = raw['exit_code']
    evidence['exit_code'] = code
    return 0 if (type(code) is int and code == 0 and
                 STOP_MARKER in raw['stdout'].splitlines()) else 1


def _no_boot(arm, entry, manifest_sha):
    return {'arm_id': arm, 'manifest_sha256': manifest_sha,
            'config_sha256': entry['config']['sha256'] if entry else None,
            'expected': ({k: entry[k] for k in ('exe', 'sha256', 'helper', 'runtime', 'set', 'unset')}
                         if entry else None),
            'boot_profile': entry['boot_profile'] if entry else REGISTRY[arm][0],
            'pin_profile': entry['pin_profile'] if entry else REGISTRY[arm][1],
            'observed': None, 'boot_log': None, 'pid': None, 'start_ticks': None,
            'prerequisites': entry['prerequisites'] if entry else [], 'controls': entry['controls'] if entry else [],
            'requests_sent': 0, 'leg_ids': [], 'leg_records': [], 'source_gates': None,
            'qualification_records': [], 'teardown': None, 'evidence_obtained': False,
            'outcome': 'blocked', 'reason': 'not released'}


def _run_arm(io, private, runner, entry, row, adir, stop, deadline, check_shared):
    """Private released runner copy: replace its final stop, never wrap it."""
    boot, send, old_stop = runner.boot, runner.post_chat_body, runner.stop_stack
    tried_boot = False
    boot_ok = False
    attempts_closed = 0
    identity = {}
    evidence = {}
    shared = []

    def safe(bound):
        if shared:
            raise shared[0]
        check_shared()
        try:
            _arm_refs(entry)
        except (Refused, OSError, ValueError) as error:
            raise SharedFailure(_error(error)) from error
        if io.shared_safe() is not True or io.now() + bound > deadline:
            raise SharedFailure('ownership, shared safety, STOP or recovery-reserve boundary')

    def boot_once(path, variant):
        nonlocal tried_boot, boot_ok, identity, evidence
        safe(entry['arm_bound'])
        if tried_boot:
            raise SharedFailure('second boot refused')
        tried_boot = True
        identity = boot(path, variant)
        evidence = io.boot_evidence(entry, identity, adir)
        for k in ('observed', 'boot_log', 'pid', 'start_ticks'):
            row[k] = evidence[k]
        engine = identity.get('engine', {})
        boot_ok = (evidence['verified'] is True and _boot_env(entry, identity)
                   and engine.get('exe') == entry['exe'] and engine.get('sha256') == entry['sha256']
                   and type(evidence['pid']) is int and evidence['pid'] > 0
                   and type(evidence['start_ticks']) is int and evidence['start_ticks'] > 0
                   and (engine.get('pid'), engine.get('stat_start_ticks')) == (evidence['pid'], evidence['start_ticks']))
        if boot_ok:
            boot_ok = all(private.atomics_gates(entry['pin_profile'], identity, identity.get('pin_scan'), None, table=entry['set'].get(private.TABLE)).values())
        if not boot_ok:
            raise Refused('arm boot evidence did not verify')
        return identity

    def send_once(name, body, timeout=1800.0):
        safe(entry['leg_bound'] + entry['teardown_bound'])
        count = row['requests_sent']
        if count >= len(LEGS) or not boot_ok or name != LEGS[count]:
            raise SharedFailure('request before verified boot, out of order, repeated or beyond five legs')
        if io.before_request(entry, identity, adir, LEGS[count]) is not True:
            raise Refused('request-phase evidence did not verify')
        safe(entry['leg_bound'] + entry['teardown_bound'])
        row['requests_sent'] += 1
        row['leg_ids'].append(LEGS[count])
        try:
            return send(body, min(timeout, entry['leg_bound']))
        except ERRORS as error:
            row['send_error'] = _error(error)
            raise

    def teardown():
        nonlocal attempts_closed
        attempts_closed += 1
        receipt = row['teardown'] = {'verified': False}
        if attempts_closed != 1:
            raise SharedFailure('second teardown refused')
        try:
            receipt['verified'] = _stop(io, stop, receipt, entry['teardown_bound']) == 0 and _drain(io, receipt)
        except ERRORS as error:
            receipt['error'] = _error(error)
        if not receipt['verified']:
            raise SharedFailure('trial teardown did not verify')

    safe(entry['arm_bound'])
    # The accepted runner catches RuntimeError inside attempts. Preserve a shared
    # boundary fault even when that runner translates it to its normal lost verdict.
    def watch(fn):
        def call(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except SharedFailure as error:
                shared.append(error)
                raise
        return call

    runner.boot, runner.post_named_control_leg, runner.stop_stack = watch(boot_once), watch(send_once), watch(teardown)
    try:
        result = runner.run_variant(runner.FASTEST_ARM, 0, 'on')
    finally:
        runner.boot, runner.stop_stack = boot, old_stop
        del runner.post_named_control_leg
    if shared:
        raise shared[0]
    if attempts_closed != 1 or row['teardown']['verified'] is not True:
        raise SharedFailure('released runner did not close the attempt with checked teardown')
    attempts = result.get('attempts', [])
    if len(attempts) == 1:
        attempt = attempts[0]
        row['runner_outcome'] = {key: attempt[key] for key in
            ('status', 'error', 'fail_class', 'invalid_evidence', 'invalid_legs', 'pin_evidence_gates') if key in attempt}
    if row['requests_sent'] or (tried_boot and boot_ok):
        observed = io.arm_evidence(entry, adir, result)
        row.update(leg_records=observed['leg_records'], source_gates=observed['source_gates'],
                   qualification_records=observed['qualification_records'], evidence_obtained=boot_ok)
        gate = True  # The runner itself applied atomics at its verdict point.
    else:
        gate = False
    if (result.get('status') != 'pass' or not gate or row['requests_sent'] != 5
            or len(row['leg_records']) != 5 or observed['verified'] is not True):
        runner_reason = row.get('runner_outcome')
        raise Refused(f'runner, pin profile, request count or arm evidence rejected: {runner_reason!r}')


def _completion(observed):
    return (observed['model'] == COMPLETION['model'] and type(observed['http_status']) is int
            and observed['http_status'] == 200 and type(observed['tokens']) is int and 1 <= observed['tokens'] <= 16
            and type(observed['elapsed']) in (int, float) and 0 <= observed['elapsed'] <= 60
            and observed['answer'].strip() == 'OK')


def _preflight_receipt(base, manifest, manifest_pin, gate_pin, inventory, risk, sockets_before_stop):
    OUT.mkdir(mode=0o700)
    rec = OUT / 'records'
    rec.mkdir()
    (OUT / 'logs').mkdir()
    entries = manifest['arms']
    for arm in REGISTRY:
        records = OUT / 'arms' / arm / 'records'
        records.mkdir(parents=True)
        probe = records / 'preflight_write_test.json'
        _write(probe, {'arm': arm})
        probe.unlink()
    _write(rec / 'preflight.json', {'manifest': manifest, 'manifest_pin': manifest_pin, 'release_gate_pin': gate_pin,
                                   'included': list(entries), 'socket_inspection': sockets_before_stop, 'release_gate_risk': risk, 'arm_pin_approval_sha256': inventory['arm_pin_approval_sha256'],
                                   'mechanics': {str(p): sha for p, sha in (*PINS.items(), *base.PREFLIGHT_PINS)}})


def dispatch(io, manifest_pin, gate_pin):
    """Testable block entry. io is a trusted released binding, not CLI input."""
    base = _load_base()
    for path, digest in (*PINS.items(), *base.PREFLIGHT_PINS):
        base._pinned_bytes(path, digest)
    guard = base._load_pinned(GUARD, PINS[GUARD], 'sequence_guard')
    recovery = base._load_pinned(RESTORE, PINS[RESTORE], 'sequence_recovery')
    inventory = io.accepted_inventory()
    if not isinstance(inventory, dict) or not all(inventory.get(k) for k in (
            'manifest_sha256', 'arm_pin_approval_sha256', 'dispatcher_sha256', 'private_binding_sha256')):
        raise Refused('independently accepted package inventory missing')
    _read_pin(Path(__file__).resolve(), inventory['dispatcher_sha256'])
    private_raw = _read_pin(PRIVATE, inventory['private_binding_sha256'])
    private = ModuleType('pinned_private_controls_binding')
    exec(compile(private_raw, str(PRIVATE), 'exec'), vars(private))
    raw_manifest, manifest, gate = _release(io, manifest_pin, gate_pin, inventory)
    if (dict(os.environ) != base.RUNTIME or io.authorized(manifest, gate_pin) is not True
            or not _host_ready(io, manifest['owner'])):
        raise Refused('unverified owner, scope or safety')
    deadline = manifest['cutoff'] - manifest['reserve']
    if io.now() >= deadline or OUT.parent.resolve(strict=True) != OUT.parent:
        raise Refused('no measurement time or nonliteral output parent')
    sockets_before_stop = {}
    _socket_evidence(io, sockets_before_stop)  # May be present; inspection must succeed.
    risk = {k: gate[k] for k in ('gate_kind', 'authorship_proven', 'risk_acknowledgement')}
    rec = OUT / 'records'
    entries = manifest['arms']
    rows = {arm: _no_boot(arm, entries[arm], inventory['manifest_sha256']) for arm in REGISTRY}
    for path, digest in (*PINS.items(), *base.PREFLIGHT_PINS):
        base._pinned_bytes(path, digest)

    raw_stop = io.pin_checked_stop(base.STOP, dict(base.PREFLIGHT_PINS)[base.STOP], manifest['owner_binding'])
    if io.authorized(manifest, gate_pin) is not True or io.shared_safe() is not True or io.now() >= deadline:
        raise Refused('owner, safety or cutoff changed before stop')
    _socket_evidence(io, {})
    verdict = {'closed': False, 'measurement': 'not_run', 'restore': 'not_verified',
               'completion': 'not_attempted', 'persistence_errors': []}
    verdict['release_gate_risk'] = risk
    initial, raw_restore, emitted = {'release_gate_risk': risk}, [], set()
    checked = None
    phase = 'preflight'
    initial_started = False

    def require_stop_phase(required_phase):
        if phase != required_phase:
            raise StopPhaseRefused(f'{required_phase} stop refused in {phase}')
        if required_phase == 'initial_stop' and initial_started:
            raise StopPhaseRefused('initial stop already started')
        if required_phase != 'initial_stop' and not initial_started:
            raise StopPhaseRefused(f'{required_phase} stop refused before initial stop starts')

    def stop_for(required_phase):
        def signal(*, signal_deadline):
            nonlocal initial_started
            require_stop_phase(required_phase)
            try:
                timeout = _remaining(io, signal_deadline)
            except TimeoutError as error:
                if required_phase == 'initial_stop':
                    raise StopPhaseRefused('initial stop deadline leaves no positive signal budget') from error
                raise
            if required_phase == 'initial_stop':
                initial_started = True
            return raw_stop(timeout=timeout)
        return signal

    def persist(path, data):
        try:
            _write(path, data)
            return True
        except ERRORS as error:
            verdict['persistence_errors'].append({'path': str(path), 'error': _error(error)})
            return False

    def emit(arm):
        emitted.add(arm)
        return persist(OUT / 'arms' / arm / 'records/sequence_arm_evidence.json', rows[arm])

    def standalone():
        nonlocal phase
        if phase != 'awaiting_guard':
            raise StopPhaseRefused(f'initial stop refused in {phase}')
        phase = 'preparing_stop'
        try:
            _preflight_receipt(base, manifest, manifest_pin, gate_pin, inventory, risk, sockets_before_stop)
        except (OSError, ValueError) as error:
            raise PreflightReceiptUnwritable('cannot reserve output and persist preflight receipt') from error
        checked_at = io.now()
        check_initial_budget(checked_at)
        drain_deadline = min(checked_at + checked_manifest['initial_bound'], deadline - first['arm_bound'])
        phase = 'initial_stop'
        try:
            code = _stop(io, stop_for('initial_stop'), initial, manifest['initial_bound'], drain_deadline=drain_deadline)
        except ERRORS as error:
            if initial_started:
                verdict['block_error'] = initial['stop_error'] = _error(error)
                persist(rec / 'initial_stop.json', initial)
            raise
        finally:
            phase = 'initial_drain'
        if code != 0:
            verdict['block_error'] = 'standalone stop exit or exact marker did not verify'
            persist(rec / 'initial_stop.json', initial)
        return code

    def quiet():
        initial['verified'] = _drain(io, initial)
        saved = persist(rec / 'initial_stop.json', initial)
        return initial['verified'] and saved

    binding = io.bind_recovery(RecoveryPaths(OUT), owner_binding=manifest['owner_binding'],
                               recovery_bound=manifest['recovery_bound'], fallback_bound=manifest['fallback_bound'])
    if (not isinstance(binding, dict) or not all(callable(binding.get(k)) for k in ('restore', 'log', 'sleep'))
            or not isinstance(binding.get('engine_sha256'), str)
            or len(binding['engine_sha256']) != 64 or any(c not in '0123456789abcdef' for c in binding['engine_sha256'])
            or binding['engine_sha256'] == recovery.PROD_ENGINE_SHA):
        raise Refused('recovery binding must supply explicit hooks and a nonhistorical engine digest')
    recovery.PROD_ENGINE_SHA = binding['engine_sha256']
    recovery.OUT = OUT
    recovery.time = type('RecoveryClock', (), {'sleep': staticmethod(binding['sleep'])})
    historical_restore = recovery.restore
    launch = binding['restore']

    def restore_bound(*, drain, stop_exit_code, clear_attention=False, failures=None):
        if drain is False:
            return historical_restore(drain=False, stop_exit_code=stop_exit_code, failures=failures)
        current = launch(drain=drain, stop_exit_code=stop_exit_code, clear_attention=clear_attention)
        recovery.write_restore_record(current)
        return current

    recovery.restore = restore_bound
    recovery_samples = []

    def recovery_stop(*, evidence):
        require_stop_phase('recovery')
        recovery_samples.append(evidence)
        bound = manifest['recovery_bound'] if evidence['attempt'] == 0 else manifest['fallback_bound'] - 30
        return _stop(io, stop_for('recovery'), evidence, bound)

    recovery.stop_stack = recovery_stop

    def recovery_drain(evidence):
        return _drain(io, evidence)

    recovery.restore_drain_ok = recovery_drain
    recovery.write_restore_record = raw_restore.append
    diagnostic = binding['log']

    def safe_log(message):
        try:
            diagnostic(message)
        except ERRORS as error:
            verdict.setdefault('recovery_diagnostic_errors', []).append(_error(error))

    recovery.log = safe_log
    restore = recovery.restore_after_drain
    verify = recovery.restore_verification_failures
    if not callable(restore) or not callable(verify) or not callable(raw_stop):
        raise Refused('stop or recovery binding failed')

    def checked_restore():
        nonlocal checked, phase
        if not initial_started:
            # The pinned guard can call back after a receipt or timeout failure before any signal.
            return
        if phase not in ('initial_drain', 'measurement'):
            raise StopPhaseRefused(f'checked recovery refused in {phase}')
        phase = 'recovery'
        try:
            current = restore(clear_attention=True)
        except ERRORS as error:
            verdict['recovery_error'] = _error(error)
            raise
        finally:
            phase = 'finishing'
        failures = verify(current)
        if (not recovery_samples or recovery_samples[-1].get('exit_code') != 0
                or len(recovery_samples[-1].get('samples', ())) != 6
                or not all(x.get('quiet') is True for x in recovery_samples[-1]['samples'])):
            failures = [*failures, 'current independent drain']
        if failures or len(raw_restore) != 1 or raw_restore[0] is not current:
            raise Refused(f'current restore evidence did not verify: {failures}')
        checked = {**current, 'independent_drain': recovery_samples[-1]}
        verdict['restore'] = 'verified'

    def check_shared():
        try:
            for path, digest in (*PINS.items(), *base.PREFLIGHT_PINS):
                base._pinned_bytes(path, digest)
            _read_pin(PRIVATE, inventory['private_binding_sha256'])
            _read_pin(SELECTOR_GRADER, SELECTOR_SHA)
            _read_pin(Path(__file__).resolve(), inventory['dispatcher_sha256'])
            _refs([manifest['owner_binding'], *manifest['pins']])
            for entry in manifest['arms'].values():
                _arm_refs(entry)
            if not _host_ready(io, manifest['owner']):
                raise Refused('owner, readiness, GPU exclusivity or shared safety changed')
            _read_pin(MANIFEST, inventory['manifest_sha256'])
            _read_pin(RELEASE_GATE, inventory['release_gate_sha256'])
            _read_pin(PIN_APPROVAL, inventory['arm_pin_approval_sha256'])
        except (OSError, Refused, ValueError) as error:
            raise SharedFailure(_error(error)) from error

    # Load and configure the exact private bindings before the guard may stop.
    runners = {}
    runner_raw = _read_pin(RUNNER, PINS[RUNNER])
    selector_raw = _read_pin(SELECTOR_GRADER, SELECTOR_SHA)
    for arm, entry in entries.items():
        if entry['binding'] != {'path': str(PRIVATE), 'sha256': inventory['private_binding_sha256']}:
            raise Refused('arm binding does not match the accepted private binding')
        adir = OUT / 'arms' / arm
        cfg_raw = _read_pin(Path(entry['config']['path']), entry['config']['sha256'])
        config = _strict_json(cfg_raw)
        if arm == DEFAULT and entry['pin_profile'] == 'default_not_allowed':
            ref = entry['matched_tuned_config']
            tuned = _strict_json(_read_pin(Path(ref['path']), ref['sha256']))
            try:
                private.verify_quiet_pair(config, tuned, entry['tuning_table']['path'])
            except ValueError as error:
                raise Refused(str(error)) from error
        grader = None
        if arm == SELECTOR:
            grader = ModuleType('pinned_mode_zero_grader')
            grader.__file__ = str(SELECTOR_GRADER)
            exec(compile(selector_raw, str(SELECTOR_GRADER), 'exec'), vars(grader))
            # The engine paths are the independently pinned registry entries.
            grader.ENGINE, grader.ENGINE_SHA = entry['exe'], entry['sha256']
            if grader.HELPER_SHA != entry['helper']['sha256'] and grader.ENGINE_SHA == E_SHA:
                raise HelperPinMismatch('selector grader helper disagrees with fixed registry')
            grader.HELPER_SHA = entry['helper']['sha256']
        runner = private.bind(RUNNER, runner_raw, entry, adir, cfg_raw, selector=grader)
        runner.stop_stack = _unavailable_stop
        io.bind_arm_operations(runner, entry, adir)
        runners[arm] = runner

    def invoke(recover):
        nonlocal phase
        phase = 'measurement'
        original = None
        try:
            for arm, row in rows.items():
                entry = entries.get(arm)
                if entry and any(rows[dep]['outcome'] != 'passed' for dep in entry['depends']):
                    row.update(outcome='skipped_dependency', reason='required constituent did not pass')
                elif entry:
                    verdict['measurement'] = 'incomplete'
                    row.update(outcome='rejected', reason='attempt not accepted')
                    try:
                        base._pinned_bytes(RUNNER, PINS[RUNNER])
                        try:
                            _arm_refs(entry)
                        except (Refused, OSError) as error:
                            raise SharedFailure(_error(error)) from error
                        _run_arm(io, private, runners[arm], entry, row, OUT / 'arms' / arm, stop_for('measurement'), deadline, check_shared)
                    except Refused as error:
                        row['reason'] = _error(error)
                    except ERRORS as error:
                        row['reason'] = verdict['block_error'] = _error(error)
                        emit(arm)
                        raise
                    else:
                        row.update(outcome='passed', reason='all arm gates passed')
                if not emit(arm):
                    raise SharedFailure('arm receipt not persisted')
            verdict['measurement'] = 'complete'
        except ERRORS as error:
            original = error
            verdict.setdefault('block_error', _error(error))
            raise
        finally:
            try:
                recover()
            except ERRORS as error:
                verdict['recovery_error'] = _error(error)
                if original is None:
                    raise

    def check_initial_budget(now):
        if now + checked_manifest['initial_bound'] + first['arm_bound'] > deadline:
            raise Refused('initial stop, drain and first arm do not fit before recovery reserve')

    checked_raw, checked_manifest, checked_gate = _release(io, manifest_pin, gate_pin, inventory)
    if (dict(os.environ) != base.RUNTIME or checked_raw != raw_manifest or checked_gate != gate or not _host_ready(io, checked_manifest['owner'])
            or io.authorized(checked_manifest, gate_pin) is not True):
        raise Refused('release, owner or shared safety changed before stop')
    first = checked_manifest['arms'][next(iter(REGISTRY))]
    entries = checked_manifest['arms']
    _socket_evidence(io, {})
    try:
        check_shared()
    except SharedFailure as error:
        raise Refused('shared pins changed before stop') from error
    check_initial_budget(io.now())
    phase = 'awaiting_guard'
    try:
        guard.run_with_stop_recovery(standalone_stop=standalone, independent_quiet=quiet,
                                     invoke_runner=invoke, checked_restore=checked_restore)
    except ERRORS as error:
        if not initial_started:
            raise
        verdict.setdefault('block_error', _error(error))
        if checked is None:
            verdict['recovery_or_handoff_error'] = _error(error)
    finally:
        phase = 'finishing'
    if recovery_samples:
        persist(rec / 'recovery_drain.json', recovery_samples)
    if raw_restore:
        persist(rec / 'restore.json', raw_restore[-1])
    if checked is not None:
        persist(rec / 'checked_restore_evidence.json', checked)
        observation = None
        try:
            if io.owner_identity() != manifest['owner']:
                raise Refused('completion owner no longer verified')
            observation = io.complete_swift('http://127.0.0.1:8009/v1/chat/completions',
                                            json.loads(json.dumps(COMPLETION)), deadline=60, retries=0)
            verdict['completion'] = 'verified' if _completion(observation) else 'failed'
        except ERRORS as error:
            verdict.update(completion='failed', completion_error=_error(error))
        persist(rec / 'swift_completion.json', {'outcome': verdict['completion'], 'observed': observation,
                 'error': verdict.get('completion_error'), 'restore_evidence_sha256': _sha(
                     (json.dumps(checked, sort_keys=True, allow_nan=False) + '\n').encode())})
    for arm, row in rows.items():
        if arm not in emitted:
            if arm in entries:
                row['reason'] = 'block ended before this arm booted'
            emit(arm)
    verdict['arms'] = {arm: row['outcome'] for arm, row in rows.items()}
    verdict['closed'] = (verdict['restore'] == verdict['completion'] == 'verified'
                         and not verdict['persistence_errors'])
    if not persist(rec / 'sequence_verdict.json', verdict):
        verdict['closed'] = False
    return verdict
