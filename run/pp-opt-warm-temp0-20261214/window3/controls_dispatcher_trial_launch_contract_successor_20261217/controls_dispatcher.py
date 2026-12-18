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
TRIAL = Path(__file__).with_name('trial_launch.py').resolve()
TRIAL_SERVER = Path(__file__).with_name('trial_server_once.py').resolve()
SELECTOR_GRADER = WINDOW / 'part3c_selector_evidence_draft_20261217/selector_evidence.py'
SELECTOR_SHA = 'b3cdaca630f025159e266e08c9011903dd9e1e7b2f097495d2605801a88f6e46'
NOT_SENT, DELIVERED, DELIVERY_UNKNOWN = 'NOT_SENT', 'DELIVERED', 'DELIVERY_UNKNOWN'
QUIET_SPACING, HEALTH_SPACING, HEALTH_CAP, COMPLETION_CAP = 1, 30, 300, 60
HISTORY_REFUSALS = ('PRODUCTION_GENERATION_HISTORY_MISSING',
                    'PRODUCTION_GENERATION_HISTORY_UNREADABLE', 'PRODUCTION_GENERATION_HISTORY_INVALID',
                    'PRODUCTION_GENERATION_HISTORY_MISMATCH')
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
    _sync_dir(path.parent)


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _shared_pins(base):
    return (*PINS.items(), *((p, h) for p, h in base.PREFLIGHT_PINS if p != base.STOP))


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
    for key in ('cutoff', 'reserve', 'initial_bound', 'recovery_bound', 'fallback_bound',
                'restore_launch_bound', 'restore_verify_bound', 'journal_bound'):
        if not _positive(manifest.get(key)):
            raise Refused(f'missing approved timing bound: {key}')
    if io.now() >= manifest['cutoff'] - manifest['reserve']:
        raise Refused('release gate expired or recovery reserve reached')
    if (manifest['initial_bound'] <= 5 * QUIET_SPACING or manifest['recovery_bound'] <= 5 * QUIET_SPACING
            or manifest['fallback_bound'] <= HEALTH_SPACING + 5 * QUIET_SPACING):
        raise Refused('stop and drain bounds omit quiet sampling or fallback wait')
    recovery_caps = sum(manifest[k] for k in ('recovery_bound', 'fallback_bound', 'restore_launch_bound',
                                               'restore_verify_bound', 'journal_bound'))
    if manifest['reserve'] < recovery_caps + 5 * HEALTH_CAP + 4 * HEALTH_SPACING + COMPLETION_CAP:
        raise Refused('reserve does not cover independent recovery stages and full completion')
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


def _space(io, target, limit):
    if target >= limit:
        raise TimeoutError('spacing would exceed stage deadline')
    delay = target - io.now()
    if delay > 0:
        io.sleep(delay)
    if io.now() < target:
        raise Refused('sample spacing did not elapse')
    _remaining(io, limit)


def _drain(io, evidence):
    limit = evidence['drain_deadline']
    samples = evidence.setdefault('samples', [])
    earliest = None
    for i in range(6):
        row = {'sample': i}
        samples.append(row)
        try:
            if earliest is not None:
                _space(io, earliest, limit)
            row['sampled_at'] = io.now()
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
        earliest = io.now() + QUIET_SPACING
    return True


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


def _run_arm(io, private, runner, capability, entry, row, adir, deadline, check_shared):
    """Private released runner copy: replace its final stop, never wrap it."""
    boot = runner.bind_control_boot(lambda path, variant: capability.boot(
        deadline=min(deadline, io.now() + entry['arm_bound'])))
    send, old_boot, old_stop = runner.post_chat_body, runner.boot, runner.stop_stack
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
        request_deadline = min(deadline - entry['teardown_bound'], io.now() + entry['leg_bound'])
        try:
            capability.ownership(identity['engine'], deadline=request_deadline)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise SharedFailure('trial generation ownership changed before request') from error
        row['requests_sent'] += 1
        row['leg_ids'].append(LEGS[count])
        try:
            return send(body, min(timeout, _remaining(io, request_deadline)))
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
            limit = min(deadline, io.now() + entry['teardown_bound'])
            receipt['generation'] = capability.teardown(deadline=limit)
            _remaining(io, limit)
            receipt['verified'] = True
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
        runner.boot, runner.stop_stack = old_boot, old_stop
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
    _sync_dir(OUT.parent)
    _sync_dir(OUT)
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
                                   'mechanics': {str(p): sha for p, sha in _shared_pins(base)}})


def dispatch(io, manifest_pin, gate_pin):
    """Testable block entry. io is a trusted released binding, not CLI input."""
    if OUT.exists() or OUT.is_symlink():
        raise PreflightReceiptUnwritable('CONTROLLER_REENTRY_HOLD: existing output; never signal or recover from a prior journal')
    base = _load_base()
    for path, digest in _shared_pins(base):
        base._pinned_bytes(path, digest)
    guard = base._load_pinned(GUARD, PINS[GUARD], 'sequence_guard')
    recovery = base._load_pinned(RESTORE, PINS[RESTORE], 'sequence_recovery')
    inventory = io.accepted_inventory()
    if not isinstance(inventory, dict) or not all(inventory.get(k) for k in (
            'manifest_sha256', 'arm_pin_approval_sha256', 'dispatcher_sha256', 'private_binding_sha256',
            'trial_launch_sha256', 'trial_server_sha256')):
        raise Refused('independently accepted package inventory missing')
    _read_pin(Path(__file__).resolve(), inventory['dispatcher_sha256'])
    private_raw = _read_pin(PRIVATE, inventory['private_binding_sha256'])
    private = ModuleType('pinned_private_controls_binding')
    exec(compile(private_raw, str(PRIVATE), 'exec'), vars(private))
    trial = ModuleType('pinned_trial_launch')
    exec(compile(_read_pin(TRIAL, inventory['trial_launch_sha256']), str(TRIAL), 'exec'), vars(trial))
    _read_pin(TRIAL_SERVER, inventory['trial_server_sha256'])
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
    for path, digest in _shared_pins(base):
        base._pinned_bytes(path, digest)

    if io.authorized(manifest, gate_pin) is not True or io.shared_safe() is not True or io.now() >= deadline:
        raise Refused('owner, safety or cutoff changed before stop')
    _socket_evidence(io, {})
    verdict = {'closed': False, 'measurement': 'not_run', 'restore': 'not_verified',
               'completion': 'not_attempted', 'persistence_errors': []}
    verdict['release_gate_risk'] = risk
    initial, emitted = {'release_gate_risk': risk}, set()
    checked = None
    phase = 'preflight'
    delivery = NOT_SENT
    initial_attempted = False
    recovery_entered = False

    prepare_signal = getattr(io, 'bind_generation_signal', None)
    participant = prepare_signal(manifest['owner_binding']) if callable(prepare_signal) else None
    if type(participant) is dict and participant.get('refusal') in HISTORY_REFUSALS:
        raise Refused(participant['refusal'])
    if (type(participant) is not dict or set(participant) != {'protocol', 'identity', 'worker', 'signal', 'hold_receipt'}
            or participant['protocol'] != 'supervisor-in-process-generation-hold-v1'
            or participant['worker'] != manifest['owner_binding']
            or not isinstance(participant['hold_receipt'], dict)
            or participant['hold_receipt'] != inventory.get('supervisor_hold_receipt')
            or participant['hold_receipt'] not in manifest['pins']
            or not callable(participant['signal']) or not trial.token(participant['identity'][:2] if
                type(participant['identity']) is list else None)
            or len(participant['identity']) != 3 or type(participant['identity'][2]) is not int
            or participant['identity'][2] < 1):
        raise Refused('SUPERVISOR_GENERATION_HOLD_UNAVAILABLE: captured supervisor cannot participate in delivery')
    captured_generation = tuple(participant['identity'])
    worker_signal = participant['signal']
    hold_ref = participant['hold_receipt']
    hold_expected = {'protocol': participant['protocol'], 'identity': list(captured_generation),
                     'worker': participant['worker'], 'owner': manifest['owner']}
    try:
        if _strict_json(_read_pin(Path(hold_ref['path']), hold_ref['sha256'])) != hold_expected:
            raise ValueError('captured supervisor participation does not match the accepted receipt')
    except (ValueError, OSError, Refused, KeyError, TypeError) as error:
        raise Refused('SUPERVISOR_GENERATION_HOLD_UNAVAILABLE: no matching accepted participation receipt') from error

    def deliver_initial(signal_deadline):
        nonlocal delivery, initial_attempted
        if phase != 'initial_stop' or initial_attempted:
            raise StopPhaseRefused('initial stop delivery attempted outside its one-shot phase')
        initial_attempted = True
        attempted = False
        fenced = False
        journal = {'generation': captured_generation, 'signal_deadline': signal_deadline,
                   'manifest_sha256': inventory['manifest_sha256'], 'owner': manifest['owner']}
        _write(rec / 'initial_delivery_prepared.json', {**journal, 'delivery': NOT_SENT})

        def before_delivery(held_generation):
            nonlocal attempted, fenced
            if attempted or phase != 'initial_stop':
                raise StopPhaseRefused('initial delivery fence cannot be replayed')
            attempted = True
            if held_generation != captured_generation:
                raise StopPhaseRefused('captured supervisor generation hold changed')
            if io.now() >= signal_deadline:
                raise StopPhaseRefused('initial stop deadline leaves no positive signal budget')
            _write(rec / 'initial_delivery_possible.json', {**journal, 'delivery': DELIVERY_UNKNOWN})
            remaining = signal_deadline - io.now()
            if remaining <= 0:
                raise StopPhaseRefused('initial stop deadline leaves no positive signal budget after journal sync')
            fenced = True
            return remaining

        try:
            if io.now() >= signal_deadline:
                raise StopPhaseRefused('initial stop deadline leaves no positive signal budget')
            receipt = worker_signal(generation=captured_generation, signal_deadline=signal_deadline,
                                    before_delivery=before_delivery)
            state = receipt.get('delivery') if type(receipt) is dict else None
            if state not in (NOT_SENT, DELIVERED, DELIVERY_UNKNOWN) or (not fenced and state != NOT_SENT):
                raise StopPhaseRefused('invalid signal-worker delivery receipt')
            delivery = state
            if io.now() >= signal_deadline and state == DELIVERED:
                raise TimeoutError('signal worker returned after the delivery deadline')
        except ERRORS as error:
            if delivery != DELIVERED:
                delivery = DELIVERY_UNKNOWN if fenced else NOT_SENT
            receipt = {'error': _error(error)}
            raise
        finally:
            initial['delivery'] = delivery
            _write(rec / 'initial_delivery_result.json', {**journal, 'delivery': delivery, 'receipt': receipt})
        if delivery != DELIVERED:
            raise StopPhaseRefused(f'initial stop {delivery}: {receipt.get("reason", "no verified delivery")}')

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
            initial['drain_deadline'] = drain_deadline
            deliver_initial(drain_deadline - 5 * QUIET_SPACING)
        except ERRORS as error:
            if initial_attempted:
                verdict['block_error'] = initial['stop_error'] = _error(error)
                persist(rec / 'initial_stop.json', initial)
            raise
        finally:
            phase = 'initial_drain'
        return 0

    def quiet():
        initial['verified'] = _drain(io, initial)
        saved = persist(rec / 'initial_stop.json', initial)
        return initial['verified'] and saved

    recovery_binding = io.bind_recovery(RecoveryPaths(OUT), owner_binding=manifest['owner_binding'],
                               recovery_bound=manifest['recovery_bound'], fallback_bound=manifest['fallback_bound'])
    if (not isinstance(recovery_binding, dict)
            or not all(callable(recovery_binding.get(k)) for k in ('restore', 'health_probe', 'log'))
            or not isinstance(recovery_binding.get('engine_sha256'), str)
            or len(recovery_binding['engine_sha256']) != 64
            or any(c not in '0123456789abcdef' for c in recovery_binding['engine_sha256'])
            or recovery_binding['engine_sha256'] == recovery.PROD_ENGINE_SHA):
        raise Refused('recovery binding must supply explicit hooks and a nonhistorical engine digest')
    recovery.PROD_ENGINE_SHA = recovery_binding['engine_sha256']
    recovery.stop_stack = _unavailable_stop
    recovery_samples = []
    verified_restore = []
    verify = recovery.restore_verification_failures
    recovery_limit = manifest['cutoff'] - manifest['journal_bound'] - COMPLETION_CAP

    def checked_restore():
        nonlocal checked, phase, recovery_entered
        if delivery == NOT_SENT:
            return
        if phase not in ('initial_drain', 'measurement'):
            raise StopPhaseRefused(f'checked recovery refused in {phase}')
        if recovery_entered:
            raise StopPhaseRefused('checked recovery already entered')
        recovery_entered = True
        phase = 'recovery'
        verdict['recovery_entries'] = 1
        try:
            _write(rec / 'checked_recovery_entry.json', {'delivery': delivery, 'generation': captured_generation})
            drained = False
            for attempt, key in enumerate(('recovery_bound', 'fallback_bound')):
                started = io.now()
                limit = min(recovery_limit, started + manifest[key])
                evidence = {'attempt': attempt, 'drain_deadline': limit}
                recovery_samples.append(evidence)
                if attempt:
                    _space(io, started + HEALTH_SPACING, limit)
                drained = _drain(io, evidence)
                if drained:
                    break
            if not drained:
                raise Refused('restore refused: independent drain did not verify; no repeat signal')
            try:
                recovery_binding['log']('independent drain verified; one approved restore launch')
            except ERRORS as error:
                verdict.setdefault('recovery_diagnostic_errors', []).append(_error(error))
            launch_limit = min(recovery_limit, io.now() + manifest['restore_launch_bound'])
            _remaining(io, launch_limit)
            current = recovery_binding['restore'](drain=True, stop_exit_code=0, clear_attention=True, deadline=launch_limit)
            _remaining(io, launch_limit)
            probes = []
            for i in range(5):
                if probes:
                    _space(io, earliest, recovery_limit)
                cap = min(recovery_limit, io.now() + HEALTH_CAP)
                _remaining(io, cap)
                observed = recovery_binding['health_probe'](i, current, deadline=cap)
                _remaining(io, cap)
                if type(observed) is not dict or observed.get('ok') is not True or observed.get('i') != i:
                    raise Refused('checked restore health probe failed')
                probes.append({**observed, 'sampled_at': io.now()})
                earliest = io.now() + HEALTH_SPACING
            verify_limit = min(recovery_limit, io.now() + manifest['restore_verify_bound'])
            _remaining(io, verify_limit)
            current = {**current, 'health_probes': probes}
            failures = verify(current)
            _remaining(io, verify_limit)
            if failures:
                raise Refused(f'current restore evidence did not verify: {failures}')
            verified_restore.append(current)
            checked = {**current, 'independent_drain': recovery_samples[-1]}
            verdict['restore'] = 'verified'
        except ERRORS as error:
            verdict['recovery_error'] = _error(error)
            raise
        finally:
            phase = 'finishing'

    def check_shared():
        try:
            for path, digest in _shared_pins(base):
                base._pinned_bytes(path, digest)
            _read_pin(PRIVATE, inventory['private_binding_sha256'])
            _read_pin(TRIAL, inventory['trial_launch_sha256'])
            _read_pin(TRIAL_SERVER, inventory['trial_server_sha256'])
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
        try:
            trial.effective_config(config)
            runner = private.bind(RUNNER, runner_raw, entry, adir, cfg_raw, selector=grader)
            unbound_boot = runner.boot
            runner.stop_stack = _unavailable_stop
            selected = trial.plan(entry, adir, cfg_raw,
                {'path': str(Path(__file__).resolve()), 'sha256': inventory['dispatcher_sha256']},
                {'path': str(TRIAL), 'sha256': inventory['trial_launch_sha256']},
                {'path': str(TRIAL_SERVER), 'sha256': inventory['trial_server_sha256']})
            sealed = trial.encode(selected)
            bind_arm = getattr(io, 'bind_arm_operations', None)
            trial.refuse_other_route(bind_arm)
            binding = bind_arm(runner, entry, adir, trial_plan=json.loads(sealed)) if callable(bind_arm) else None
            callbacks = ('boot', 'launch', 'observe', 'teardown', 'send')
            if type(binding) is dict:
                trial.refuse_other_route(binding.get('entry_point'), *(binding.get(k) for k in callbacks))
            if (type(binding) is not dict or set(binding) != {*callbacks, 'plan'}
                    or not all(callable(binding[k]) for k in callbacks) or runner.boot is not unbound_boot):
                raise ValueError('missing explicit trial boot capability or forbidden runner boot mutation')
            trial.check_boundary(sealed, binding['plan'], _read_pin)
            grant = object()
            captured = []

            def capture(candidate):
                if captured:
                    raise ValueError('trial boot declaration repeated')
                trial.require_plan(sealed, candidate)
                captured.append(True)
                return grant

            if binding['boot'](capture) is not grant or captured != [True]:
                raise ValueError('no-op trial boot declaration')
            captured.clear()
            if (binding['launch'](json.loads(sealed), before_exec=capture, deadline=deadline, capture_only=True)
                    is not grant or captured != [True]):
                raise ValueError('no-op trial launch transport')
            runner.build_variant_config = lambda *args, raw=cfg_raw: trial.effective_config(_strict_json(raw))
            sender = binding['send']
            runner.post_chat_body = lambda body, timeout, send=sender: send(trial.ROUTE, body, timeout)
            runners[arm] = runner, trial.TrialBoot(sealed, binding['launch'], binding['observe'], binding['teardown'], _read_pin)
        except (ValueError, OSError, TypeError, KeyError) as error:
            raise Refused(f'trial binding refused before initial stop: {error}') from error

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
                        runner, capability = runners[arm]
                        _run_arm(io, private, runner, capability, entry, row, OUT / 'arms' / arm, deadline, check_shared)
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
    try:
        for _, capability in runners.values():
            trial.check_boundary(capability.sealed, json.loads(capability.sealed), _read_pin)
    except (ValueError, OSError) as error:
        raise Refused(f'trial launch pin changed before initial stop: {error}') from error
    phase = 'awaiting_guard'
    try:
        guard.run_with_stop_recovery(standalone_stop=standalone, independent_quiet=quiet,
                                     invoke_runner=invoke, checked_restore=checked_restore)
    except ERRORS as error:
        if delivery == NOT_SENT:
            raise
        verdict.setdefault('block_error', _error(error))
        if checked is None:
            verdict['recovery_or_handoff_error'] = _error(error)
    finally:
        phase = 'finishing'
    if recovery_samples:
        persist(rec / 'recovery_drain.json', recovery_samples)
    if verified_restore:
        persist(rec / 'restore.json', verified_restore[-1])
    if checked is not None:
        persist(rec / 'checked_restore_evidence.json', checked)
        observation = None
        try:
            if io.owner_identity() != manifest['owner']:
                raise Refused('completion owner no longer verified')
            completion_limit = min(manifest['cutoff'] - manifest['journal_bound'], io.now() + COMPLETION_CAP)
            observation = io.complete_swift(trial.ROUTE, json.loads(json.dumps(COMPLETION)),
                                            deadline=_remaining(io, completion_limit), retries=0)
            _remaining(io, completion_limit)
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
    if io.now() >= manifest['cutoff']:
        verdict['persistence_errors'].append({'error': 'journal or completion exceeded cutoff'})
    verdict['initial_delivery'] = delivery
    verdict['closed'] = (verdict['restore'] == verdict['completion'] == 'verified'
                         and not verdict['persistence_errors'])
    if not persist(rec / 'sequence_verdict.json', verdict):
        verdict['closed'] = False
    return verdict
