"""Offline Part 3D arm description; never constructs an executable runner."""

import ast
import hashlib
import json
from pathlib import Path

WINDOW = Path(__file__).resolve().parents[1]
OUTPUT = WINDOW / 'direct_sequence_speed_window_20261217' / 'arms' / '06_down_projection_tuned_table'
ENGINE = WINDOW / 'candidate-pin-part3d-23c03e0ea4/rpcw-hip/strata'
HELPER = WINDOW / 'candidate-pin-part3d-23c03e0ea4/rpcw-cuda/strata-expert-helper'
RUNTIME = Path('/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1')
TABLE = WINDOW.parents[2] / 'tuning/gfx906-down-dense-v1.txt'
RUNNER = WINDOW / 'fastest_atom_pin_evidence_draft_20261217/run_warm_temp0_ladder.boundary_candidate.py'
PREDECESSOR = WINDOW / 'controls_dispatcher_trial_isolation_successor_20261217'
ENGINE_SHA = 'ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891'
HELPER_SHA = 'bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b'
RUNTIME_SHA = '2689620a99fa1ceafe7e5acbeb9e628ba6e366f64b71210a45e56143b84c9aab'
TABLE_SHA = '1d3a9254ed6a14b818650331a9ee7b643e030340fda2fd5d11cccd2292a52346'
RUNNER_SHA = 'e486370919d5d510c7cbc1d619852bdb6c57a78d6c64dd0b577df3feeaa5e15c'
BINDING_SHA = '40dfe335148e60d41a2e070ec7080ce6955e679092e497ec1f5e0378bdf0b972'
DEFAULT_SHA = 'c63e0f1d3f401adb35156b9d628a92741d92fa72e4106bb2f6d1802a558df501'
ATOMICS = 'STRATA_PREFILL_ATOMICS'
TUNING = 'STRATA_ROCBLAS_TUNING'
VERBOSE = 'STRATA_ROCBLAS_VERBOSE'
CONFIG = Path(__file__).resolve().with_name('06_down_projection_quiet_config.offline.json')
CONFIG_SHA = 'a07c15a623cc36c5fa7a03cc57004d302095dd0c191e7ffa994cc8d34ff7c2ff'
FORBIDDEN_ROLES = {
    'trial_boot': 'offline_boot_forbidden', 'boot': 'offline_boot_forbidden',
    'start': 'offline_start_forbidden', 'engine_start': 'offline_start_forbidden',
    'post_chat_body': 'offline_transport_forbidden', 'transport': 'offline_transport_forbidden',
    'send': 'offline_send_forbidden', 'post_named_control_leg': 'offline_send_forbidden',
    'signal': 'offline_signal_forbidden', 'stop_stack': 'offline_signal_forbidden',
    'teardown': 'offline_teardown_forbidden', 'restore': 'offline_restore_forbidden',
}


class OperationRefused(RuntimeError):
    pass


def _pinned_bytes(path, digest):
    if path.resolve(strict=True) != path:
        raise OperationRefused(f'not the pinned path: {path}')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise OperationRefused(f'pin mismatch: {path}')
    return data


def _quiet_pair_check(default, tuned):
    path = PREDECESSOR / 'private_controls_binding.py'
    tree = ast.parse(_pinned_bytes(path, BINDING_SHA), filename=str(path))
    matches = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name == 'verify_quiet_pair']
    if len(matches) != 1:
        raise OperationRefused('canonical quiet-pair check missing')
    scope = {'ATOMICS': ATOMICS, 'TABLE': TUNING, 'VERBOSE': VERBOSE}
    module = ast.Module(body=matches, type_ignores=[])
    exec(compile(module, str(path), 'exec'), scope)
    scope['verify_quiet_pair'](default, tuned, str(TABLE))


def expected_config():
    _pinned_bytes(TABLE, TABLE_SHA)
    baseline = _pinned_bytes(PREDECESSOR / 'arm_configs/03_down_projection_default_control.json', DEFAULT_SHA)
    default = json.loads(baseline)
    tuned = json.loads(baseline)
    tuned['log'] = str(OUTPUT / 'logs/engine.log')
    tuned['env'][TUNING] = str(TABLE)
    tuned['env_unset'].remove(TUNING)
    _quiet_pair_check(default, tuned)
    return tuned


def _plain_data(value):
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                return False
            if key in FORBIDDEN_ROLES:
                raise OperationRefused(FORBIDDEN_ROLES[key])
            if not _plain_data(item):
                return False
        return True
    if type(value) is list:
        return all(_plain_data(item) for item in value)
    return type(value) in (str, int, float, bool, type(None))


def bind_arm(runner_path, runner_sha, entry, adir, **operational_roles):
    """Validate a frozen arm and return JSON bytes only, not a runner or a hook."""
    for role in operational_roles:
        if role in FORBIDDEN_ROLES:
            raise OperationRefused(FORBIDDEN_ROLES[role])
        raise OperationRefused('offline_unknown_argument')
    if (type(runner_path) is not type(RUNNER) or type(runner_sha) is not str
            or type(adir) is not type(OUTPUT) or (runner_path, runner_sha, adir) != (RUNNER, RUNNER_SHA, OUTPUT)):
        raise OperationRefused('wrong runner pin or arm destination')
    if type(entry) is not dict or not _plain_data(entry):
        raise OperationRefused('offline_non_data_entry')
    pins = {
        'boot_profile': 'tuned_table', 'pin_profile': 'tuned_not_allowed',
        'exe': str(ENGINE), 'sha256': ENGINE_SHA,
        'helper': {'path': str(HELPER), 'sha256': HELPER_SHA},
        'runtime': {'path': str(RUNTIME), 'sha256': RUNTIME_SHA},
        'set': {ATOMICS: 'not_allowed', TUNING: str(TABLE)}, 'unset': [VERBOSE], 'depends': [],
        'config': {'path': str(CONFIG), 'sha256': CONFIG_SHA},
    }
    if any(entry.get(key) != value for key, value in pins.items()):
        raise OperationRefused('not the pinned quiet Part 3D arm')
    _pinned_bytes(RUNNER, RUNNER_SHA)
    raw = _pinned_bytes(CONFIG, CONFIG_SHA)
    if json.loads(raw) != expected_config():
        raise OperationRefused('config differs from the frozen default plus the quiet table delta')
    return json.dumps({'kind': 'offline_arm_description', 'arm': OUTPUT.name, 'release': False,
                       'runner_source': {'path': str(RUNNER), 'sha256': RUNNER_SHA},
                       'output': str(OUTPUT), 'pins': pins}, sort_keys=True).encode()
