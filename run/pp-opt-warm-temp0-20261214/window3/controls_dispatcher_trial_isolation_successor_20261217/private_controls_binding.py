"""Private adapter for the pinned runner. No installed operational callbacks."""

import json
from pathlib import Path
from types import ModuleType


ATOMICS = 'STRATA_PREFILL_ATOMICS'
NEGATIVE = ('prefill_pin_off', 'loop_pin_off', 'pin_failed', 'refusal_lines')
POSITIVE = ('prefill_pin_took', 'loop_pin_took')
PROMPT_PIN = "strata prefill gemm: STRATA_PREFILL_ATOMICS=not_allowed: this prompt handle's GEMMs run with atomics disallowed (the pin took)"
LOOP_PIN = 'strata loop_adapter: STRATA_PREFILL_ATOMICS=not_allowed: loop BLAS handle atomics disallowed (the pin took)'
TUNED_PIN = "prefill gemm: STRATA_PREFILL_ATOMICS=not_allowed: this tuned rocBLAS handle's GEMMs run with atomics disallowed (the pin took)"
TABLE = 'STRATA_ROCBLAS_TUNING'
VERBOSE = 'STRATA_ROCBLAS_VERBOSE'


def scan_ok(scan):
    return (type(scan) is dict and all(type(scan.get(k)) is list
            and all(isinstance(line, str) and line.strip() for line in scan[k])
            for k in (*NEGATIVE, *POSITIVE)))


def atomics_gates(profile, identity, boot, after, *, table=None):
    """Boot and pre-teardown scans come from the runner's two original sites."""
    env = identity.get('env')
    captured = identity.get('child_env_capture_ok') is True and type(env) is dict
    samples = scan_ok(boot) and (after is None or scan_ok(after))
    phases = (boot,) if after is None else (boot, after)
    clean = samples and not any(scan[k] for scan in phases for k in NEGATIVE)
    if profile == 'unpinned':
        return {'verified_absence': bool(captured and ATOMICS in env and env[ATOMICS] is None and clean
                                       and not any(scan[k] for scan in phases for k in POSITIVE))}
    table_ok = captured and VERBOSE in env and env[VERBOSE] is None and TABLE in env
    if profile == 'default_not_allowed':
        table_ok = table_ok and env[TABLE] is None
    elif profile == 'tuned_not_allowed':
        table_ok = table_ok and isinstance(table, str) and bool(table) and env[TABLE] == table
    else:
        return {'unknown_profile': False}
    # These two handle markers can be lazy; they count only at the runner's
    # verdict, before teardown. They cannot establish verified boot identity.
    return {'verified_child_not_allowed': bool(captured and env.get(ATOMICS) == 'not_allowed'),
            'table_and_verbose': bool(table_ok), 'no_off_failure_or_refusal': bool(clean),
            **({'both_positive_handle_markers': bool(clean and all(after[k] for k in POSITIVE))}
               if after is not None else {})}


def load_runner(runner_path, runner_bytes, entry, adir):
    """Load verified source bytes in a private namespace; do not call its main."""
    source = runner_bytes.decode()
    old = 'status, out, err, seconds = post_chat_body(req_body)'
    if source.count(old) != 1:
        raise ValueError('pinned runner send site changed')
    source = source.replace(old, 'status, out, err, seconds = post_named_control_leg(name, req_body)')
    capture = '    if variant == FASTEST_ARM:\n        identity["child_env_capture_ok"] = True'
    if source.count(capture) != 1:
        raise ValueError('pinned runner environment capture site changed')
    source = source.replace(capture, capture +
                            '\n        identity["env"].update({k: envr.get(k) for k in CONTROLS_ADDITIONAL_ENV})')
    runner = ModuleType('private_controls_runner')
    runner.__file__ = str(runner_path)
    exec(compile(source, str(runner_path), 'exec'), vars(runner))
    # The frozen runner's launcher is production-only. Require a host trial boot.
    del runner.LAUNCHER
    runner.boot = _unbound_trial_boot
    runner.trial_state_path = 'run/trial-spill40-supervisor.json'
    runner.trial_lock_path = 'run/trial-spill40.lock'
    runner.ENGINE = Path(entry['exe'])
    runner.ENGINE_SHA = entry['sha256']
    engine_pid = runner.engine_pid
    runner.engine_pid = lambda expected=runner.ENGINE: engine_pid(expected)
    runner.HELPER = Path(entry['helper']['path'])
    runner.HELPER_SHA = entry['helper']['sha256']
    runner.ROCBLAS = Path(entry['runtime']['path'])
    runner.ROCBLAS_SHA = entry['runtime']['sha256']
    runner.OUT = adir.parent.parent
    runner.attempt_dir = lambda variant, i: adir if i == 0 else _refuse_retry()
    runner.ENGINE_ENV = {}
    runner.CONTROLS_ADDITIONAL_ENV = tuple((*entry['set'], *entry['unset']))
    runner.FASTEST_REQUIRED_ABSENT_ENV = tuple(k for k in runner.FASTEST_REQUIRED_ABSENT_ENV
                                               if k not in entry['set'])
    return runner


def expected_config(runner, entry, adir):
    # Start with the frozen generator, then apply trial pins and control overlays.
    expected = runner.build_variant_config(runner.FASTEST_ARM, 'on', adir)
    expected['expert_helper_socket'] = 'run/trial-spill40.sock'
    expected['expert_helper_socket2'] = 'run/trial-spill40-2.sock'
    expected['trial_state_path'] = runner.trial_state_path
    expected['trial_lock_path'] = runner.trial_lock_path
    expected['port'] = 8009
    expected['server_args'] = ['--port', '8009']
    env = expected['env']
    for key in entry['unset']:
        env.pop(key, None)
    env.update(entry['set'])
    expected['env_unset'] = list(dict.fromkeys((*expected.get('env_unset', ()), *entry['unset'])))
    expected['env_unset'] = [k for k in expected['env_unset'] if k not in entry['set']]
    return expected


def verify_quiet_pair(default, tuned, table_path):
    default_env, tuned_env = default.get('env', {}), tuned.get('env', {})
    default_unset, tuned_unset = set(default.get('env_unset', ())), set(tuned.get('env_unset', ()))
    if (TABLE in default_env or VERBOSE in default_env or VERBOSE in tuned_env
            or TABLE not in default_unset or VERBOSE not in default_unset or VERBOSE not in tuned_unset
            or TABLE in tuned_unset or tuned_env.get(TABLE) != table_path
            or default_env.get(ATOMICS) != 'not_allowed' or tuned_env.get(ATOMICS) != 'not_allowed'
            or {k: val for k, val in tuned_env.items() if k != TABLE} != default_env
            or default_unset - {TABLE} != tuned_unset
            or {k: val for k, val in default.items() if k not in ('log', 'env', 'env_unset')}
            != {k: val for k, val in tuned.items() if k not in ('log', 'env', 'env_unset')}):
        raise ValueError('default config does not match the quiet tuned comparator except for table policy')


def bind(runner_path, runner_bytes, entry, adir, config_bytes, *, selector=None):
    runner = load_runner(runner_path, runner_bytes, entry, adir)
    config = json.loads(config_bytes)
    if config != expected_config(runner, entry, adir):
        raise ValueError('pinned config differs from the frozen control transform')
    runner.build_variant_config = lambda variant, drafting, path: json.loads(config_bytes)
    original_gate = runner.pin_evidence_gates
    original_boot = runner.boot
    log_path = adir / 'logs/engine.log'

    def bind_boot(boot):
        def invoke(path, variant):
            identity = boot(path, variant)
            raw = log_path.read_bytes()
            if not raw or len(raw) > 64 * 1024 * 1024 or raw.count(b'engine started:') != 1:
                raise runner.BootFailed('boot log has no unique engine start')
            stat = log_path.stat()
            identity['control_log_inode'] = [stat.st_dev, stat.st_ino]
            identity['control_log_prefix_size'] = len(raw)
            identity['control_log_prefix_sha256'] = runner.hashlib.sha256(raw).hexdigest()
            return identity
        return invoke

    runner.bind_control_boot = bind_boot
    runner.boot = bind_boot(original_boot)

    def phase_gates(identity):
        try:
            raw = log_path.read_bytes()
            stat = log_path.stat()
            n = identity['control_log_prefix_size']
            if (len(raw) <= n or len(raw) > 64 * 1024 * 1024
                    or [stat.st_dev, stat.st_ino] != identity['control_log_inode']
                    or runner.hashlib.sha256(raw[:n]).hexdigest() != identity['control_log_prefix_sha256']
                    or raw.count(b'engine started:') != 1):
                return {'current_boot_log': False}
            engine = identity['engine']
            keys = ('exe', 'sha256', 'pid', 'stat_start_ticks')
            current = runner.proc_sha_and_ticks(engine['pid'])
            if any(engine[k] != current[k] for k in keys):
                return {'current_boot_process': False}
            records = [json.loads((adir / f'records/leg_{leg}.json').read_bytes()) for leg in runner.LEG_NAMES]
            if any(record['leg'] != leg or any(record[phase][k] != engine[k]
                   for phase in ('proc_before', 'proc_after') for k in keys)
                   for record, leg in zip(records, runner.LEG_NAMES)):
                return {'all_legs_bound_to_boot': False}
            if selector is not None:
                env = identity['env']
                captured = {'identity': engine, 'present': {key: env[key] for key in (*selector.COMMON, selector.SELECTOR)},
                            'absent': [key for key in selector.ABSENT if key in env and env[key] is None]}
                proofs = [selector.grade(raw, rec, identity, '0', captured) for rec in records]
                (adir / 'records/selector_mode_zero_evidence.json').write_text(json.dumps(proofs, indent=1))
            suffix = raw[n:records[-1]['log_offsets'][1]].replace(b'\x00', b'').decode().splitlines()
            all_lines = raw.replace(b'\x00', b'').decode().splitlines()
            profile = entry['pin_profile']
            gates = {'current_boot_log': True, 'all_legs_bound_to_boot': True}
            if profile != 'unpinned':
                gates['phase_correct_prompt_and_loop_pins'] = PROMPT_PIN in suffix and LOOP_PIN in suffix
                expected_tuned = profile == 'tuned_not_allowed'
                gates['profile_specific_tuned_marker'] = (TUNED_PIN in suffix if expected_tuned else
                    not any(TUNED_PIN in line or 'rocBLAS tuning enabled' in line for line in all_lines))
            return gates
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            return {'phase_or_selector_evidence_verified': False}

    def gate(boot, after, *, variant=None, identity=None):
        old_gates = original_gate(boot, after, variant=variant, identity=identity)
        if entry['pin_profile'] != 'unpinned':
            # Retain warm flag, claim-batch and unrelated read-back gates.
            for key in ('fastest_verified_child_env_atomics_absent', 'prefill_pin_took_present',
                        'loop_pin_took_present'):
                old_gates.pop(key, None)
        old_gates.update(atomics_gates(entry['pin_profile'], identity or {}, boot, after, table=entry['set'].get(TABLE)))
        old_gates.update(phase_gates(identity or {}))
        return old_gates

    runner.pin_evidence_gates = gate
    return runner


def _refuse_retry():
    raise RuntimeError('control attempts cannot retry')


def _unbound_trial_boot(path, variant):
    raise RuntimeError('trial boot requires an explicit host binding')
