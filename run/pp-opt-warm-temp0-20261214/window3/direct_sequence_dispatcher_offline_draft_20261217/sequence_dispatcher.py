"""Offline direct-sequence dispatcher; no installed host binding or live CLI."""

import hashlib
import json
import math
import os
from pathlib import Path
from types import ModuleType

WINDOW = Path('/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3')
OUT = WINDOW / 'direct_sequence_speed_window_20261217'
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
E = '/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin/rpcw-hip/strata'
D = str(WINDOW / 'candidate-pin-part3d-23c03e0ea4/rpcw-hip/strata')
E_SHA = 'd995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2'
D_SHA = 'ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891'
TABLE = '/mnt/srcds/Strata/tuning/gfx906-down-dense-v1.txt'
ATTN = ('STRATA_GFX906_ATTN_QUERY_SWIZZLE', 'STRATA_GFX906_ATTN_REDUCE12', 'STRATA_ATTN_LANECELL')
TRACE = (ATTN[0] + '_TRACE', ATTN[1] + '_TRACE', 'STRATA_ATTN_MERGE_V2')
SELECT_ABSENT = ('STRATA_SELECT_OLD', 'STRATA_SELECT_WMMA', 'STRATA_SELECT_ALT_MIN_TOKENS')
SWIZZLE = '01_attention_query_swizzle'
REDUCE = '02_attention_swizzle_reduce12'
LANE = '03_attention_lane_cell'
MODE1 = '04_selector_simt_mode_one'
MODE2 = '05_selector_simt_mode_two'
TUNED = '06_down_projection_tuned_table'
WAVE = '07_wave64_dequantization'
COMBO = '08_confirm_fastest_qualified_combination'
REGISTRY = {
    SWIZZLE: ('attention', 'unpinned', E, E_SHA, {ATTN[0]: '1'}, (ATTN[1], ATTN[2], *TRACE, ATOMICS), ()),
    REDUCE: ('attention', 'unpinned', E, E_SHA, {ATTN[0]: '1', ATTN[1]: '1'}, (ATTN[2], *TRACE, ATOMICS), (SWIZZLE,)),
    LANE: ('attention', 'unpinned', E, E_SHA, {ATTN[2]: '1'}, (*ATTN[:2], *TRACE, ATOMICS), ()),
    MODE1: ('selector', 'unpinned', E, E_SHA, {'STRATA_SELECT_SIMT': '1'}, (*SELECT_ABSENT, ATOMICS), ()),
    MODE2: ('selector', 'unpinned', E, E_SHA, {'STRATA_SELECT_SIMT': '2'}, (*SELECT_ABSENT, ATOMICS), ()),
    TUNED: ('tuned_table', 'tuned_not_allowed', D, D_SHA, {ATOMICS: 'not_allowed', 'STRATA_ROCBLAS_TUNING': TABLE},
            ('STRATA_ROCBLAS_VERBOSE',), ()),
    WAVE: ('wave64', 'unpinned', None, None, {}, (ATOMICS,), ()),
    COMBO: ('combination', None, None, None, {}, (), ()),
}
COMPLETION = {'model': 'ud-iq3_xxs', 'messages': [{'role': 'user', 'content': 'Reply with only OK.'}],
              'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False},
              'max_tokens': 16, 'stream': False}
ERRORS = (Exception, KeyboardInterrupt, SystemExit)


class Refused(RuntimeError):
    pass


class SharedFailure(RuntimeError):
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
    try:
        with staged.open('xb') as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        if staged.read_bytes() != data:
            raise OSError(f'receipt read-back mismatch: {path}')
        os.link(staged, path)
    finally:
        try:
            staged.unlink()
        except OSError:
            pass


def _error(error):
    return f'{type(error).__name__}: {error}'


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _refs(refs):
    if not isinstance(refs, list) or not refs:
        raise Refused('required evidence pins missing')
    for ref in refs:
        _read_pin(Path(ref['path']), ref['sha256'])


def _arm_refs(entry):
    _refs([{'path': entry['exe'], 'sha256': entry['sha256']}, entry['helper'], entry['runtime'],
           entry['config'], entry['binding']])
    _refs(entry['prerequisites'])
    _refs(entry['controls'])


def _release(manifest_pin, approval_pin):
    _refs([manifest_pin, approval_pin])
    manifest = json.loads(_read_pin(Path(manifest_pin['path']), manifest_pin['sha256']))
    approval = json.loads(_read_pin(Path(approval_pin['path']), approval_pin['sha256']))
    entries = manifest['arms']
    order = [arm for arm in REGISTRY if arm in entries]
    if (not order or len(order) != len(entries) or manifest['output'] != str(OUT)
            or manifest['port'] != 8009 or manifest['sockets'] != list(SOCKETS[:2])
            or not manifest['owner'] or approval != {
                'go': True, 'manifest_sha256': manifest_pin['sha256'], 'owner': manifest['owner'],
                'arms': order, 'cutoff': manifest['cutoff'], 'reserve': manifest['reserve']}):
        raise Refused('missing or mismatched exact operator go')
    if (not _positive(manifest['cutoff']) or not _positive(manifest['reserve'])
            or manifest['reserve'] < 60):
        raise Refused('missing cutoff or recovery reserve')
    _refs(manifest['pins'])
    for arm in order:
        entry = entries[arm]
        boot, pin, exe, sha, set_env, unset, depends = REGISTRY[arm]
        if (entry['boot_profile'] != boot or (pin and entry['pin_profile'] != pin)
                or (exe and (entry['exe'], entry['sha256']) != (exe, sha))
                or not _positive(entry['arm_bound']) or not _positive(entry['leg_bound'])
                or entry['arm_bound'] < 5 * entry['leg_bound']
                or (arm != COMBO and (entry['set'] != set_env or entry['unset'] != list(unset)
                                      or entry['depends'] != list(depends)))):
            raise Refused(f'arm profile mismatch: {arm}')
        _arm_refs(entry)
        if arm == COMBO:
            _combination(entry, entries)
    return manifest


def _combination(entry, entries):
    deps = entry['depends']
    if (len(deps) != len(set(deps)) or any(dep not in entries or dep == COMBO for dep in deps)
            or deps != [arm for arm in REGISTRY if arm in deps]
            or (LANE in deps and any(a in deps for a in (SWIZZLE, REDUCE)))
            or (MODE1 in deps and MODE2 in deps) or (TUNED in deps and WAVE in deps)):
        raise Refused('unapproved combination constituents')
    expected_set, expected_absent = {}, set()
    for dep in deps:
        expected_set.update(entries[dep]['set'])
        expected_absent.update(entries[dep]['unset'])
    expected_pin = 'tuned_not_allowed' if TUNED in deps else 'unpinned'
    if expected_pin == 'unpinned':
        expected_absent.add(ATOMICS)
    if (entry['set'] != expected_set or set(entry['unset']) != expected_absent - expected_set.keys()
            or entry['pin_profile'] != expected_pin):
        raise Refused('combination delta disagrees with released constituents')


def _boot_env(entry, identity):
    env = identity.get('env')
    if identity.get('child_env_capture_ok') is not True or not isinstance(env, dict):
        return False
    return (all(env.get(key) == value for key, value in entry['set'].items())
            and all(key in env and env[key] is None for key in entry['unset']))


def _unpinned(identity, scans):
    env = identity.get('env', {})
    return (ATOMICS in env and env[ATOMICS] is None and all(
        not any(scan.get(key) for key in ('prefill_pin_took', 'loop_pin_took', 'prefill_pin_off',
                                          'loop_pin_off', 'pin_failed', 'refusal_lines')) for scan in scans))


def _tuned(identity, scans, qualification):
    return (identity.get('env', {}).get(ATOMICS) == 'not_allowed'
            and qualification.get('tuned_positive_pin_at_approved_phase') is True
            and all(not any(scan.get(key) for key in ('prefill_pin_off', 'loop_pin_off', 'pin_failed',
                                                      'refusal_lines')) for scan in scans))


def _drain(io, evidence):
    samples = evidence.setdefault('samples', [])
    for i in range(6):
        row = {'sample': i}
        samples.append(row)
        try:
            row['process'] = io.inspect_stack()
            row['port'] = io.inspect_port(8009)
            row['sockets'] = {name: io.inspect_socket(name) for name in SOCKETS}
            row['quiet'] = (row['process']['ok'] is True and row['process']['empty'] is True
                            and row['port']['ok'] is True and row['port']['empty'] is True
                            and all(s['ok'] is True and s['absent'] is True for s in row['sockets'].values()))
        except ERRORS as error:
            row.update(quiet=False, error=_error(error))
        if not row['quiet']:
            evidence.update(failed_check='independent_drain', sample=i)
            return False
        if i < 5:
            io.sleep(1)
    return True


def _stop(stop, evidence):
    code = stop(evidence=evidence)
    evidence['exit_code'] = code
    return 0 if type(code) is int and code == 0 else 1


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


def _run_arm(io, runner, entry, row, adir, stop, deadline):
    """Private released runner copy: replace its final stop, never wrap it."""
    boot, send, old_stop = runner.boot, runner.post_chat_body, runner.stop_stack
    tried_boot = False
    boot_ok = False
    attempts_closed = 0
    identity = {}
    evidence = {}

    def safe(bound):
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
        boot_ok = evidence['verified'] is True and _boot_env(entry, identity)
        if boot_ok:
            scans = [identity['pin_scan']]
            boot_ok = (_unpinned(identity, scans) if entry['pin_profile'] == 'unpinned'
                       else _tuned(identity, scans, evidence['qualification']))
        if not boot_ok:
            raise Refused('arm boot evidence did not verify')
        return identity

    def send_once(body, timeout=1800.0):
        safe(entry['leg_bound'])
        count = row['requests_sent']
        if count >= len(LEGS) or not boot_ok:
            raise SharedFailure('request before verified boot or beyond five legs')
        if io.before_request(entry, identity, adir, LEGS[count]) is not True:
            raise Refused('request-phase evidence did not verify')
        safe(entry['leg_bound'])
        row['requests_sent'] += 1
        row['leg_ids'].append(LEGS[count])
        return send(body, min(timeout, entry['leg_bound']))

    def teardown():
        nonlocal attempts_closed
        attempts_closed += 1
        receipt = row['teardown'] = {'verified': False}
        if attempts_closed != 1:
            raise SharedFailure('second teardown refused')
        try:
            receipt['verified'] = _stop(stop, receipt) == 0 and _drain(io, receipt)
        except ERRORS as error:
            receipt['error'] = _error(error)
        if not receipt['verified']:
            raise SharedFailure('trial teardown did not verify')

    safe(entry['arm_bound'])
    # The accepted runner catches RuntimeError inside attempts. Preserve a shared
    # boundary fault even when that runner translates it to its normal lost verdict.
    shared = []

    def watch(fn):
        def call(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except SharedFailure as error:
                shared.append(error)
                raise
        return call

    runner.boot, runner.post_chat_body, runner.stop_stack = watch(boot_once), watch(send_once), teardown
    try:
        result = runner.run_variant(runner.FASTEST_ARM, 0, 'on')
    finally:
        runner.boot, runner.post_chat_body, runner.stop_stack = boot, send, old_stop
    if shared:
        raise shared[0]
    if attempts_closed != 1 or row['teardown']['verified'] is not True:
        raise SharedFailure('released runner did not close the attempt with checked teardown')
    if tried_boot:
        observed = io.arm_evidence(entry, adir, result)
        row.update(leg_records=observed['leg_records'], source_gates=observed['source_gates'],
                   qualification_records=observed['qualification_records'], evidence_obtained=boot_ok)
        scans = observed['pin_scans']
        gate = (_unpinned(identity, scans) if entry['pin_profile'] == 'unpinned'
                else _tuned(identity, scans, observed['qualification'])) if boot_ok else False
    else:
        gate = False
    if (result.get('status') != 'pass' or not gate or row['requests_sent'] != 5
            or len(row['leg_records']) != 5 or observed['verified'] is not True):
        raise Refused('runner, pin profile, request count or arm evidence rejected')


def _completion(observed):
    return (observed['model'] == COMPLETION['model'] and type(observed['http_status']) is int
            and observed['http_status'] == 200 and type(observed['tokens']) is int and 1 <= observed['tokens'] <= 16
            and type(observed['elapsed']) in (int, float) and 0 <= observed['elapsed'] <= 60
            and observed['answer'].strip() == 'OK')


def dispatch(io, manifest_pin, approval_pin):
    """Testable block entry. io is a trusted released binding, not CLI input."""
    base = _load_base()
    for path, digest in (*PINS.items(), *base.PREFLIGHT_PINS):
        base._pinned_bytes(path, digest)
    guard = base._load_pinned(GUARD, PINS[GUARD], 'sequence_guard')
    recovery = base._load_pinned(RESTORE, PINS[RESTORE], 'sequence_recovery')
    manifest = _release(manifest_pin, approval_pin)
    if dict(os.environ) != base.RUNTIME or io.authorized(manifest, approval_pin) is not True or io.shared_safe() is not True:
        raise Refused('unverified owner, scope or safety')
    deadline = manifest['cutoff'] - manifest['reserve']
    if io.now() >= deadline or OUT.parent.resolve(strict=True) != OUT.parent:
        raise Refused('no measurement time or nonliteral output parent')
    OUT.mkdir(mode=0o700)
    rec = OUT / 'records'
    rec.mkdir()
    (OUT / 'logs').mkdir()
    entries = manifest['arms']
    rows = {arm: _no_boot(arm, entries.get(arm), manifest_pin['sha256']) for arm in REGISTRY}
    for arm in rows:
        (OUT / 'arms' / arm / 'records').mkdir(parents=True)
    _write(rec / 'preflight.json', {'manifest': manifest, 'manifest_pin': manifest_pin, 'approval_pin': approval_pin,
                                   'blocked': [arm for arm in rows if arm not in entries],
                                   'included': [arm for arm in rows if arm in entries],
                                   'mechanics': {str(p): sha for p, sha in (*PINS.items(), *base.PREFLIGHT_PINS)}})
    for path, digest in (*PINS.items(), *base.PREFLIGHT_PINS):
        base._pinned_bytes(path, digest)
    if _release(manifest_pin, approval_pin) != manifest or io.shared_safe() is not True:
        raise Refused('release or shared safety changed before stop')

    stop = io.pin_checked_stop(base)
    if io.authorized(manifest, approval_pin) is not True or io.shared_safe() is not True or io.now() >= deadline:
        raise Refused('owner, safety or cutoff changed before stop')
    verdict = {'closed': False, 'measurement': 'not_run', 'restore': 'not_verified',
               'completion': 'not_attempted', 'persistence_errors': []}
    initial, raw_restore, emitted = {}, [], set()
    checked = None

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
        try:
            code = _stop(stop, initial)
        except ERRORS as error:
            verdict['block_error'] = _error(error)
            initial['stop_error'] = _error(error)
            persist(rec / 'initial_stop.json', initial)
            raise
        if code != 0:
            persist(rec / 'initial_stop.json', initial)
        return code

    def quiet():
        initial['verified'] = _drain(io, initial)
        saved = persist(rec / 'initial_stop.json', initial)
        return initial['verified'] and saved

    def checked_restore():
        nonlocal checked
        io.bind_recovery(recovery)
        recovery.OUT = OUT
        recovery.stop_stack = stop
        recovery.restore_drain_ok = lambda evidence: _drain(io, evidence)
        recovery.write_restore_record = raw_restore.append
        current = recovery.restore_after_drain(clear_attention=True)
        failures = recovery.restore_verification_failures(current)
        if failures or len(raw_restore) != 1 or raw_restore[0] is not current:
            raise Refused(f'current restore evidence did not verify: {failures}')
        checked = current
        verdict['restore'] = 'verified'

    def invoke(recover):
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
                        _arm_refs(entry)
                        runner = io.bind_arm(base, RUNNER, PINS[RUNNER], entry, OUT / 'arms' / arm)
                        _run_arm(io, runner, entry, row, OUT / 'arms' / arm, stop, deadline)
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
        finally:
            recover()

    try:
        guard.run_with_stop_recovery(standalone_stop=standalone, independent_quiet=quiet,
                                     invoke_runner=invoke, checked_restore=checked_restore)
    except ERRORS as error:
        verdict.setdefault('block_error', _error(error))
        if checked is None:
            verdict['recovery_or_handoff_error'] = _error(error)
    if raw_restore:
        persist(rec / 'restore.json', raw_restore[-1])
    if checked is not None:
        persist(rec / 'checked_restore_evidence.json', checked)
        observation = None
        try:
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