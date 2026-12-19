"""One-stop sequential benchmark window. The default is a read-only plan."""
import argparse
from contextlib import ExitStack
import ctypes
from datetime import datetime
import errno
import fcntl
import grp
import hashlib
import hmac
import importlib.util
import json
import os
from pathlib import Path
import pwd
import re
import shutil
import signal
import subprocess
import sys
import stat
import time
from tempfile import TemporaryDirectory
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from dataclasses import dataclass, replace

if __name__ == '__main__':
    sys.dont_write_bytecode = True

import admission
from leg_only import ARCHIVED_ARGS, LEG_NAMES, bind, claim_leg, write_json
from prompt_identity import canonical, dispatch, load_pack_counter
from stop_supervisor import cmdline, need, option, owner, ticks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUN = ROOT / 'run'
LAUNCH = ROOT / 'launch-prod-fastest-on-record-6e2b48f4-9d16742d.sh'
RESTORE_CONFIG = ROOT / 'prod-config-fastest-on-record-6e2b48f4-9d16742d.json'
STOP = ROOT / 'stop-prod.sh'
STATE = RUN / 'prod-swift15-f16kv-mixed-supervisor.json'
HISTORY = STATE.with_name(STATE.stem + '-events.log')
TRIAL_SOCKETS = (RUN / 'trial-spill40.sock', RUN / 'trial-spill40-2.sock')
TRIAL_LAUNCH = HERE / 'trial-launcher.sh'
TRIAL_LAUNCH_SHA = '49182bd4a6c2b7d82fbfdf9656533f53b31a5c553ddc4c05acd773e21aa29e32'
TRIAL_STATE = RUN / 'trial-spill40-supervisor.json'
TRIAL_LOCK = RUN / 'trial-spill40.lock'
PROD_LOCK = RUN / 'mixed-supervisor.lock'
ARM_LAUNCH = ROOT / 'launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh'
ARM_RECORDS = HERE.parent / 'arm_boot_configs_20261217'
ARM_ENGINE_SHA = 'd995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2'
ARM_ENGINE_SIZE = 50_649_640
START_RETRIES = '0'
# (sidecar digest or None, selector mode or None, binding source). Listed in window order
# 01,02,03,04,05,06,07,08,09,10. The four proven arms keep their arm_boot_configs sidecars.
# 03/06/07 are bound to the accepted seven-arm bindings package. 08/09/10 are the query-swizzle
# extension arms, bound to this package's own static projections. All six held arms are refused
# unless a signed in-window qualification receipt and an operator authorization exist, and
# 08/09 additionally need a request-1 per-query engagement witness. Arm 10 is the lane-cell-on
# arm: it needs no engagement witness because swizzle is unreachable with lane-cell on
# (qsa_decode_attn.cu:972 gates the swizzle path on !lane_cell), and the live environment must
# instead show STRATA_ATTN_LANECELL=1 with both swizzle keys absent or not starting with 1.
ARM_TABLE = {
    '01_attention_all_off_control': ('1aef791de29a6ab9c474891a5b0c47b998095cd06cc1cf0bb4870b6f30adf600', None, 'arm_boot'),
    '02_selector_mode_zero_control': ('0bc39e0ec59e5e027937e59126ea4ea9ed3be9b60c49c9f5b1c183482679de5f', '0', 'arm_boot'),
    '03_down_projection_default_control': (None, None, 'bindings'),
    '04_simt_mode_1': ('34a98c336361814a2d9b01a2c5201afa42554bee9ad38c940c1652636e4055f2', '1', 'arm_boot'),
    '05_simt_mode_2': ('b2db49fed29a02e89a83f648c1523ca7209a87d1275e945987be206b37e21ccd', '2', 'arm_boot'),
    '06_down_projection_table_on': (None, None, 'bindings'),
    '07_wave64': (None, None, 'bindings'),
    '08_query_swizzle': (None, None, 'bindings'),
    '09_query_swizzle_reduce12': (None, None, 'bindings'),
    '10_lane_cell_on': (None, None, 'bindings'),
}
SOCKETS = tuple(RUN / name for name in ('prod-iq3xxs-ud-mixed.sock', 'prod-iq3xxs-ud-mixed2.sock',
                                        'prod-swift15-f16kv-mixed.sock', 'prod-swift15-f16kv-mixed2.sock'))
HEALTH = 'http://127.0.0.1:8009/health'
CHAT = 'http://127.0.0.1:8009/v1/chat/completions'
MODEL = 'swift-1.5-ud-iq3xxs-managed'
ARCHIVE = HERE.parent / 'fastest_atom_pin_evidence_draft_20261217/run_warm_temp0_ladder.boundary_candidate.py'
PHASE0 = RUN / 'pp-opt-isolated-20261212/phase0_window.py'
PHASE0_SHA = 'c7793fea38f93b36d5409865626b7ff5b7f9b8abf84819c97badedb373d1dc9f'
ARCHIVE_SHA = 'e486370919d5d510c7cbc1d619852bdb6c57a78d6c64dd0b577df3feeaa5e15c'
SAMPLER = ROOT / 'bench/ab-v0210/rpcprof/ab9_driver.py'
SAMPLER_SHA = '12c453cb662e6984ad59a4e997545729d67ee3fe1a86622b932e1a0c5ff2b7a4'
CHECKLIST = HERE.parent / 'controls_only_production_window_no_stop_20261217/records/LEG_EXECUTION_CHECKLIST.txt'
CHECKLIST_SHA = '8fe1339dd45a93898a79cfa4f940710a8c5cfb8911773f0ce658368058f3cc9a'
RESTORE_APPROVAL_REFERENCE = '2026-12-17 operator: Yes, authorize that removal'
APPROVAL_KEY_COMMITMENT = Path('/etc/strata/production-window-hmac.sha256')
APPROVAL_KEY_ENV = 'STRATA_WINDOW_APPROVAL_KEY_HEX'
APPROVAL_DOMAIN = b'strata-production-window-approval-v1\0'
LINUX_X86_64_RENAMEAT2_SYSCALL = 316
RENAME_NOREPLACE = 1
RENAME_EXCHANGE = 2
RESTORE_LAUNCH_SHA = '1226104b3c9546deb2f4ce07160af3616dd648c44deae98b9f7d96a2fd260ce0'
RESTORE_CONFIG_SHA = '49856f999700e3d776ab54d6e77cb79634732320e9bc3f0851a5e430c0b8d8f7'
RESTORE_EXE_SHA = '6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c'
HELPER_SHA = '9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2'
LAUNCHER_BIN = RUN / 'candidate-pin-20261201-upstream-ports'
SPECIAL_ENV = ('STRATA_SELECT_SIMT', 'STRATA_ROCBLAS_TUNING', 'STRATA_PREFILL_ATOMICS')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def absent(path):
    return not os.path.lexists(path)


def fresh_out(path):
    """Two accepted window-output shapes: absent, or pre-seeded with signed receipts only.

    A held arm is admitted before the window reserves its output, and admission reads
    <out>/qualification/<arm>.identity.json. So an output that carries receipts must already
    exist, and nothing else may be pre-seeded. Everything else is refused.
    """
    path = Path(path)
    if absent(path):
        return True
    try:
        info = path.lstat()
    except OSError:
        return False
    if not stat.S_ISDIR(info.st_mode):
        return False
    try:
        entries = list(path.iterdir())
    except OSError:
        return False
    if len(entries) != 1 or entries[0].name != 'qualification':
        return False
    qualification = entries[0]
    try:
        if not stat.S_ISDIR(qualification.lstat().st_mode):
            return False
        receipts = list(qualification.iterdir())
    except OSError:
        return False
    if not receipts:
        return False
    for receipt in receipts:
        if not stat.S_ISREG(receipt.lstat().st_mode):
            return False
    return True


def reserve_output(out):
    """Reserve the window output before any stop, honouring both accepted shapes.

    Absent: created 0o700, refusing to reuse an existing directory. Pre-seeded: never created,
    but it must be a 0o700 directory holding only a 0o700 qualification directory.
    A second run into the same directory is refused, because it no longer has either shape.
    """
    out = Path(out)
    need(not (out / 'STOP').exists(), 'cancelled before stop')
    if absent(out):
        out.mkdir(mode=0o700)
        return 'created'
    need(fresh_out(out),
         'output must be either absent (it is then created with mode 0o700), or an existing '
         f'directory with mode 0o700 holding only a qualification directory of signed arm receipts: {out}')
    info = out.lstat()
    need(not stat.S_ISLNK(info.st_mode) and stat.S_ISDIR(info.st_mode) and info.st_mode & 0o777 == 0o700,
         f'output must be a real directory with mode 0o700, not a symlink or another mode: {out}')
    qualification = out / 'qualification'
    mode = qualification.lstat().st_mode
    need(not stat.S_ISLNK(mode) and stat.S_ISDIR(mode) and mode & 0o777 == 0o700,
         f'qualification must be a real directory with mode 0o700, not a symlink or another mode: {qualification}')
    return 'seeded'


def require_arm_order(args):
    """Enforce admission.NEEDS on the submitted arm order, before any output or stop.

    A dependent arm whose listed predecessor is not requested, or is requested after it, would
    produce an unattributable number, so it is refused by name.
    """
    submitted = [arm_name(local_path(path)) for path, _ in args.arm]
    numbers = [admission.arm_no(name) for name in submitted]
    for position, (name, number) in enumerate(zip(submitted, numbers)):
        for predecessor in admission.NEEDS.get(number, []):
            required = next((arm for arm in admission.ORDER if admission.arm_no(arm) == predecessor),
                            predecessor)
            need(predecessor in numbers and numbers.index(predecessor) < position,
                 f'REFUSE_ARM_DEPENDENCY_ORDER: {name} requires {required} earlier in the same '
                 f'invocation; submitted order is {", ".join(submitted)}')


def local_path(text):
    return (ROOT / text).resolve()


@dataclass(frozen=True)
class Arm:
    path: Path
    sidecar: Path
    sha: str
    exe: Path
    engine_sha: str
    env: dict
    argv: list
    log: Path
    launch: dict
    trial_bytes: bytes
    source_sha: str


def arm_name(path):
    """Arm name for a config file, tolerating the accepted role suffixes.

    A qualification-role config file still reduces to its arm name, so a misplaced or
    unadmitted role path is refused by arm_id() instead of being treated as an unknown arm.
    """
    name = Path(path).name.removesuffix('.config.json')
    return name.removesuffix('.graded').removesuffix('.qualification')


def arm_output(out, index, path):
    return Path(out) / f'{index:02d}-{arm_name(path)}'


def arm_engine_log(out, index, path):
    return arm_output(out, index, path) / 'engine.log'


def arm_id(path):
    """One guard, one marker: a misplaced or unknown arm never reaches a socket or health check."""
    name = arm_name(path)
    held = ARM_TABLE.get(name, (None, None, None))[2] == 'bindings'
    expected = (admission.arm_dir(name) / f'{name}.graded.config.json' if held
                else ARM_RECORDS / f'{name}.config.json')
    need(name in ARM_TABLE and path == expected, f'UNPROVEN_ARM_BOOT_BINDING: {path}')
    return name


def require_trial_sockets(launcher, cfg, argv):
    refusal = 'REFUSE_TRIAL_SOCKET_MISMATCH'
    need(launcher == TRIAL_LAUNCH and launcher.is_file() and os.access(launcher, os.X_OK) and
         digest(launcher) == TRIAL_LAUNCH_SHA, f'{refusal}: unapproved launcher {launcher}')
    text = launcher.read_text()
    expected = tuple(map(str, TRIAL_SOCKETS))
    bindings = tuple(re.findall(r'^SOCKET2?="\$ROOT(/run/[^"\n]+)"$', text, re.M))
    supervisor = [line.strip() for line in text.splitlines() if '--socket "$SOCKET" --socket "$SOCKET2" --nice' in line]
    helper = [line.strip() for line in text.splitlines() if '--socket "$SOCKET" --fill-mib' in line]
    need(tuple(str(ROOT) + x for x in bindings) == expected and len(supervisor) == 1 and
         len(helper) == 1 and '--socket2 "$SOCKET2"' in helper[0] and
         f'--state "$ROOT/run/{TRIAL_STATE.name}" --lock "$ROOT/run/{TRIAL_LOCK.name}"' in text,
         f'{refusal}: supervisor/helper socket or lane wiring')
    need(tuple(cfg.get(key) for key in ('expert_helper_socket', 'expert_helper_socket2')) == expected,
         f'{refusal}: engine config socket keys')
    need(all(argv.count(key) == 1 and option(argv, key) == value for key, value in
             zip(('--expert-helper-socket', '--expert-helper-socket2'), expected)),
         f'{refusal}: effective engine socket argv')
    need(cfg.get('port') == 8009 and cfg.get('host') == '127.0.0.1' and
         'PORT=${STRATA_PORT:-8009}' in text and '[[ $PORT == 8009 ]]' in text and
         '--engine strata --config "$CONFIG" --port "$PORT"' in text,
         f'{refusal}: HTTP must stay on loopback port 8009')


def trial_config(path, cfg, record):
    raw = path.read_bytes()
    argv = [cfg['exe'], '--serve', *record['effective_args']]
    for key, flag, previous, trial in zip(('expert_helper_socket', 'expert_helper_socket2'),
            ('--expert-helper-socket', '--expert-helper-socket2'), SOCKETS, TRIAL_SOCKETS):
        old, new = str(previous), str(trial)
        need(cfg.get(key) == old and argv.count(flag) == 1 and option(argv, flag) == old,
             'REFUSE_TRIAL_SOCKET_MISMATCH: source config/argv does not match historical socket pin')
        quoted = json.dumps(old).encode()
        need(raw.count(quoted) == 1, 'REFUSE_TRIAL_SOCKET_MISMATCH: ambiguous source socket bytes')
        raw = raw.replace(quoted, json.dumps(new).encode())
        argv[argv.index(flag) + 1] = new
    transformed = json.loads(raw)
    need(transformed == {**cfg, 'expert_helper_socket': str(TRIAL_SOCKETS[0]),
                         'expert_helper_socket2': str(TRIAL_SOCKETS[1])},
         'REFUSE_TRIAL_SOCKET_MISMATCH: non-socket config delta')
    require_trial_sockets(TRIAL_LAUNCH, transformed, argv)
    return raw, argv


def load_arm(path, expected_sha):
    need(path.is_file(), f'missing arm config: {path}')
    name = arm_id(path)
    sidecar = ARM_RECORDS / f'{name}.record.json'
    sidecar_sha, mode = ARM_TABLE[name]
    need(digest(sidecar) == sidecar_sha, f'arm sidecar digest mismatch: {sidecar}')
    record = json.loads(sidecar.read_text())
    sha = digest(path)
    need(sha == record['json_sha256'] and record['config_file'] == path.name,
         f'config digest differs from sidecar: {path}')
    cfg = json.loads(path.read_text())
    launch = record['launch']
    need(record['status'] == 'BOOTABLE' and record['arm'] == name and
         launch['argv'] == [str(ARM_LAUNCH)] and launch['cwd'] == str(ROOT),
         f'UNPROVEN_ARM_BOOT_BINDING: {path}')
    need(record['client_contract'] == {'temperature': 1, 'leg_order': list(LEG_NAMES),
                                      'grade_warmup': True, 'retries': 0}, 'invalid arm client contract')
    exe = Path(cfg['exe'])
    args = cfg['args']
    env = {**cfg['env'], **record['engine_env_expected'], **dict.fromkeys(cfg.get('env_unset', []))}
    need(env.get('STRATA_SELECT_SIMT') == mode and env.get('STRATA_ROCBLAS_TUNING') is None,
         'SIMT/tuning environment does not match the recorded arm')
    need('STRATA_START_RETRIES' not in env and launch['environment_set'].get('STRATA_START_RETRIES') == START_RETRIES,
         'server startup retry budget must be zero')
    need(expected_sha == ARM_ENGINE_SHA == record['exe_sha256'] and record['exe_size_bytes'] == ARM_ENGINE_SIZE
         and str(exe) == record['exe'], f'engine pin differs from proven arm binding: {path}')
    need(args == record['args'] and all(option(args, key) == value for key, value in
         {'--loop-passes': '2', '--prompt-cache': '0', '--conversation-cache-mib': '0'}.items()),
         'arm argv differs from the archived workload')
    trial_bytes, argv = trial_config(path, cfg, record)
    need(exe.is_absolute() and exe.is_file() and os.access(exe, os.X_OK), f'engine missing/not executable: {exe}')
    need(exe.stat().st_size == ARM_ENGINE_SIZE and digest(exe) == expected_sha, f'engine digest mismatch: {exe}')
    launcher_exe = Path(launch['argv'][0])
    server = Path(launch['environment_set']['STRATA_PROD_WORK']) / 'serve/server.py'
    helper = Path(launch['helper'])
    for artifact, key in ((launcher_exe, 'launcher_sha256'), (server, 'server_sha256'), (helper, 'helper_sha256')):
        need(artifact.is_file() and digest(artifact) == launch[key], f'arm boot artifact drift: {artifact}')
    need(cfg.get('port', 8009) == 8009 and cfg.get('host', '127.0.0.1') == '127.0.0.1', 'wrong arm listener')
    log = Path(cfg['log'])
    need(log.is_absolute() and log == log.resolve() and log.parent.is_dir() and os.access(log.parent, os.W_OK) and absent(log),
         f'arm log must be an unused absolute path in a writable directory: {log}')
    need(absent(path.with_suffix('.shared-settings.json')), 'arm shared settings must be absent')
    return Arm(path, sidecar, hashlib.sha256(trial_bytes).hexdigest(), exe, expected_sha, env, argv, log,
               {**launch, 'argv': [str(TRIAL_LAUNCH)]}, trial_bytes, sha)


def binding_record(name):
    """Static projection for a held arm: accepted package for 03/06/07, extension for 08/09/10."""
    path = admission.arm_dir(name) / f'{name}.record.json'
    need(path.is_file() and not path.is_symlink(), f'REFUSE_BINDING_DRIFT: missing accepted record: {path}')
    need(digest(path) == admission.RECORD_SHA[name], f'REFUSE_BINDING_DRIFT: record digest differs: {path}')
    return json.loads(path.read_text())


def binding_config(record, name, role, log):
    """Return the accepted role config and its argv with the engine log relocated into this window.

    The accepted coordinates point inside the frozen bindings package, which is never written.
    The accepted coordinate is still checked for exact fidelity before it is relocated.
    """
    binding = record['roles'][role]
    source = Path(binding['config_path'])
    need(source.is_file() and not source.is_symlink(), f'REFUSE_BINDING_DRIFT: missing accepted config: {source}')
    raw = source.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == binding['config_sha256'] == admission.ROLE_CONFIG_SHA[(name, role)],
         f'REFUSE_BINDING_DRIFT: accepted config digest differs: {source}')
    cfg = json.loads(raw)
    old = cfg['log']
    need(old == binding['planned_outputs']['engine_log'],
         f'REFUSE_BINDING_DRIFT: accepted log coordinate differs from the binding: {source}')
    quoted = json.dumps(old).encode()
    need(raw.count(quoted) == 1, f'REFUSE_BINDING_DRIFT: ambiguous accepted log coordinate: {source}')
    relogged = json.loads(raw.replace(quoted, json.dumps(str(log)).encode()))
    need(relogged == {**cfg, 'log': str(log)}, f'REFUSE_BINDING_DRIFT: {name} non-log config delta')
    trial_bytes = raw.replace(quoted, json.dumps(str(log)).encode())
    argv = list(record['engine_argv'])
    need(argv[:2] == [cfg['exe'], '--serve'] and '--log' not in argv,
         f'REFUSE_BINDING_DRIFT: accepted engine argv is not the reviewed projection: {name}')
    return trial_bytes, argv, cfg


def load_binding_arm(path, expected_sha, log):
    """Fail-closed loader for the held arms 03/06/07/08/09/10. A held record never authorizes a boot."""
    name = arm_id(path)
    role = 'graded'
    record = binding_record(name)
    number = name[:2]
    need(number in admission.QUALIFY and record['qualification_required'] is True
         and record['release'] is False and record['executed'] is False
         and record['status'] == 'STATIC_PROJECTION_ONLY',
         f'UNPROVEN_ARM_BOOT_BINDING: {name} is not a held qualification-required projection')
    need(expected_sha == record['engine']['sha256'], f'UNPROVEN_ARM_BOOT_BINDING: {name} engine pin differs')
    need(path == admission.arm_dir(name) / f'{name}.graded.config.json',
         f'UNPROVEN_ARM_BOOT_BINDING: {name} is not the accepted graded config path')
    need(hashlib.sha256(path.read_bytes()).hexdigest() == record['roles'][role]['config_sha256'],
         f'UNPROVEN_ARM_BOOT_BINDING: {name} graded config digest differs')
    trial_bytes, argv, cfg = binding_config(record, name, role, log)
    atomics, tuning, simt = admission.FEATURE_ENV[name]
    env = {**cfg['env'], **dict.fromkeys(cfg.get('env_unset', []))}
    need(env.get('STRATA_PREFILL_ATOMICS') == atomics and env.get('STRATA_ROCBLAS_TUNING') == tuning
         and env.get('STRATA_SELECT_SIMT') == simt,
         f'UNPROVEN_ARM_BOOT_BINDING: {name} feature environment differs')
    args = cfg['args']
    extra = record['engine_argv'][2 + len(args):]
    need(record['engine_argv'][2:2 + len(args)] == args
         and all(option(args, key) == value for key, value in
                 (('--loop-passes', '2'), ('--prompt-cache', '0'), ('--conversation-cache-mib', '0'))),
         f'REFUSE_REGIME_DRIFT: {name} argv differs from the accepted grading regime')
    need(extra.count('--layer-split') == 1 and all(option(extra, key) == value for key, value in
         zip(('--expert-helper-socket', '--expert-helper-socket2'), map(str, TRIAL_SOCKETS))),
         f'REFUSE_TRIAL_SOCKET_MISMATCH: {name} accepted argv does not carry the pinned trial sockets')
    need(record['roles'][role]['environment']['full_environment_status'] == 'HOLD',
         f'UNPROVEN_ARM_BOOT_BINDING: {name} environment is not held')
    exe = Path(cfg['exe'])
    size = record['engine']['bytes']
    need(exe.is_absolute() and exe.is_file() and os.access(exe, os.X_OK), f'engine missing/not executable: {exe}')
    need(exe.stat().st_size == size and digest(exe) == expected_sha, f'engine digest mismatch: {exe}')
    helper = Path(record['helper']['path'])
    need(helper.is_file() and digest(helper) == record['helper']['sha256'], f'arm boot artifact drift: {helper}')
    server = Path(record['roles'][role]['server_argv'][1])
    need(server.is_file() and digest(server) == admission.SERVER_SHA, f'arm boot artifact drift: {server}')
    need(cfg.get('port') == 8009 and cfg.get('host') == '127.0.0.1', 'wrong arm listener')
    log = Path(log)
    need(log.is_absolute() and log == log.resolve() and absent(log),
         f'arm log must be an unused absolute path: {log}')
    launch = {'argv': [str(TRIAL_LAUNCH)], 'cwd': str(ROOT),
              'environment_set': record['roles'][role]['environment']['launcher_set'],
              'helper': str(helper), 'helper_sha256': record['helper']['sha256'],
              'server_sha256': admission.SERVER_SHA, 'launcher_sha256': admission.LAUNCHER_SHA}
    return Arm(path, admission.BINDINGS / f'{name}.record.json', hashlib.sha256(trial_bytes).hexdigest(), exe,
               expected_sha, env, argv, log, launch, trial_bytes,
               hashlib.sha256(path.read_bytes()).hexdigest())


LIVE_FEATURE_OFF = ('STRATA_GFX906_ATTN_QUERY_SWIZZLE', 'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE',
                    'STRATA_GFX906_ATTN_REDUCE12', 'STRATA_GFX906_ATTN_REDUCE12_TRACE')


def require_live_feature_env(name, env):
    """Prove the booted engine carries the arm's feature switches, not just its config file.

    A config is a claim. This reads the engine's own /proc environment, so the switches are
    proved on the process that actually serves. Lane-cell must equal its exact per-arm value,
    every key the arm sets must carry its exact value, and every key the arm does not set must
    be absent or provably not enabled. Proven arms set none of these keys and are not checked.
    """
    want = admission.SWIZZLE_SET.get(name)
    if want is None:
        return {}
    need(env.get('STRATA_ATTN_LANECELL') == admission.LANECELL_REQUIRED[name],
         f'REFUSE_REGIME_DRIFT: live lane-cell is not {admission.LANECELL_REQUIRED[name]} for {name}')
    for key, value in want.items():
        need(env.get(key) == value, f'REFUSE_REGIME_DRIFT: live {key} is not {value} for {name}')
    for key in LIVE_FEATURE_OFF:
        if key not in want:
            live = env.get(key)
            need(live is None or not str(live).startswith('1'),
                 f'REFUSE_REGIME_DRIFT: live {key} is enabled but must be off for {name}')
    return {key: env.get(key) for key in ('STRATA_ATTN_LANECELL',) + LIVE_FEATURE_OFF}


def arm_source(path):
    """Binding source for a known arm name; unknown names are not held arms.

    arm_id() still refuses an unknown or misplaced arm before any socket or health check,
    so this helper stays tolerant of fixture paths instead of refusing early.
    """
    entry = ARM_TABLE.get(arm_name(path))
    return entry[2] if entry else None


def admit_bound_arms(arms, authorization, out, now=None):
    """Return admitted held arms and named per-arm refusals.

    A refusal names one arm and never raises for the window, so 01/02/04/05 keep their
    admission when any of 03/06/07/08/09/10 cannot be proved.
    """
    held = [arm for arm in arms if arm_source(arm.path) == 'bindings']
    if not held:
        return {}, []
    now = int(time.time()) if now is None else now
    secret = os.environ.pop(admission.QUALIFICATION_KEY_ENV, '')
    admitted, refusals = {}, []
    try:
        for arm in held:
            name = arm_name(arm.path)
            try:
                admitted[name] = admission.admit(name, out, authorization, secret, now,
                                                 commitment_path=admission.QUALIFICATION_KEY_COMMITMENT)
            except admission.Refusal as exc:
                refusals.append((name, str(exc)))
    finally:
        del secret
    return admitted, refusals


class TrialSocketMismatch(RuntimeError):
    pass


def lane_need(ok, detail, trial):
    if not ok:
        if trial:
            raise TrialSocketMismatch(f'REFUSE_TRIAL_SOCKET_MISMATCH: {detail}')
        raise RuntimeError(detail)


def option_is(argv, flag, expected):
    return argv.count(flag) == 1 and argv[argv.index(flag)+1:argv.index(flag)+2] == [expected]


def require_live_lane(cfg, supervisor, argv, sockets, listener, trial):
    for index, endpoint in enumerate(sockets):
        sup_sockets = [supervisor[i+1] for i, flag in enumerate(supervisor[:-1]) if flag == '--socket']
        suffix = str(index + 1) if index else ''
        lane_need(len(sup_sockets) == 2 and sup_sockets[index] == endpoint, f'live supervisor socket {index+1}', trial)
        lane_need(option_is(argv['helper'], '--socket' + suffix, endpoint), f'live helper socket {index+1}', trial)
        lane_need(option_is(argv['engine'], '--expert-helper-socket' + suffix, endpoint), f'live engine socket {index+1}', trial)
        lane_need(cfg.get('expert_helper_socket' + suffix) == endpoint, f'live config socket {index+1}', trial)
    lane_need(option_is(argv['server'], '--port', '8009'), 'live server argv port', trial)
    lane_need(cfg.get('port') == 8009 and cfg.get('host') == '127.0.0.1', 'live config HTTP coordinate', trial)
    lane_need(bool(listener), 'live HTTP listener/owner', trial)


def fresh_peer(pid, start, previous, supervisor_start):
    need(start == previous and ticks(pid) == start and int(start) >= int(supervisor_start), 'peer PID/start is not fresh for supervisor launch')


def process_file_identities(peers, supervisor, scripts):
    result = {}
    for name, row in {**peers, 'supervisor': supervisor}.items():
        proc = Path('/proc') / str(row['pid'])
        executable = (proc / 'exe').stat()
        result[name] = {'executable': {'device': executable.st_dev, 'inode': executable.st_ino}}
        if name in scripts:
            path = Path(scripts[name])
            script = path.stat()
            result[name]['script'] = {'path': str(path), 'device': script.st_dev, 'inode': script.st_ino}
        need(ticks(row['pid']) == row['start_ticks'], f'{name} changed during file identity inspection')
    return result


def file_birth_time(fd):
    value = subprocess.run(['stat', '-Lc', '%w', '--', f'/proc/{os.getpid()}/fd/{fd}'], check=True,
                           capture_output=True, text=True, timeout=5).stdout.strip()
    return datetime.fromisoformat(value).timestamp()


def probe_log_birth_time(logs):
    fd = os.open(logs, os.O_TMPFILE | os.O_RDWR, 0o600)
    try:
        need(0 < file_birth_time(fd) <= time.time(), 'filesystem birth-time proof unavailable')
    finally:
        os.close(fd)


def log_inventory():
    observed = set()
    for path in (ROOT / 'logs').iterdir():
        info = path.lstat()
        observed.add((info.st_dev, info.st_ino))
        if path.is_symlink():
            try:
                target = path.stat()
                observed.add((target.st_dev, target.st_ino))
            except FileNotFoundError:
                pass
    return observed

def bound_log(path, fd, offset, previous_inode, preexisting, launch_started):
    need(path.is_file() and not path.is_symlink() and path.parent == ROOT / 'logs', 'unowned boot log')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        info = os.fstat(stream.fileno())
        inode = (info.st_dev, info.st_ino)
        peer = fd.stat()
        need((peer.st_dev, peer.st_ino) == inode, 'boot log inode does not match live peer descriptor')
        need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and
             (inode == previous_inode if previous_inode else
              inode not in preexisting and file_birth_time(stream.fileno()) >= launch_started),
             'stale or replaced boot log')
        stream.seek(offset)
        chunk = stream.read()
    need(bool(chunk), 'missing fresh boot log bytes')
    return chunk, {'path': str(path), 'offset': offset, 'length': len(chunk),
                   'sha256': hashlib.sha256(chunk).hexdigest(), 'device': inode[0], 'inode': inode[1]}


def prepare_archive(arm, output):
    spec = importlib.util.spec_from_file_location('combined_archived_arm', ARCHIVE)
    archived = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archived)
    need(archived.LEG_NAMES == LEG_NAMES and archived.FASTEST_ARM == ARCHIVED_ARGS[5] and
         not archived.BOUNDARY_CAPTURE and not archived.STEP2_SEQUENCE, 'archived speed regime changed')
    sampler = archived.load_mem_sampler()(None)
    need(not sampler.is_alive() and not sampler.stop_evt.is_set() and callable(sampler.join),
         'archived sampler API unavailable')
    archived.OUT, archived.DRAFTING, archived.ENGINE = output, ARCHIVED_ARGS[1], arm.exe
    settings = archived.shared_settings_path_for(arm.path)
    need(settings.parent == output and absent(settings), f'unexpected shared settings: {settings}')
    archived.shared_settings_path_for = lambda _: settings
    return archived


def smoke_archive(archived, count):
    messages = archived.build_msgs()
    for name in LEG_NAMES:
        purpose = archived.leg_purpose_for(name)
        body = archived.build_chat_body(messages, archived.REQUEST_MAX_TOKENS, purpose)
        claim_leg(name, set(), body)
        dispatch(body, speed=True, count=count, send=lambda wire: None)
        archived.request_sampling_as_sent(body)


def node_identity(info):
    return {'device': info.st_dev, 'inode': info.st_ino, 'uid': info.st_uid,
            'mode': info.st_mode, 'links': info.st_nlink}


def unix_bindings():
    lines = Path('/proc/net/unix').read_text().splitlines()
    need(bool(lines) and lines[0].rstrip().endswith('Path'), 'unrecognizable kernel Unix socket table')
    rows = []
    for line in lines[1:]:
        fields = line.split(maxsplit=7)
        need(len(fields) >= 7, 'unrecognizable Unix socket row')
        if len(fields) == 8 and not fields[7].startswith('@'):
            rows.append((fields[7], fields[6]))
    return rows


def matching_bindings(path, rows):
    targets = {str(path), str(path.resolve())}
    return [(name, inode) for name, inode in rows if name in targets or
            (not name.startswith('/') and Path(name).name == path.name)]


def lock_drain(path, expected):
    try:
        if expected is None:
            try:
                path.lstat()
            except FileNotFoundError:
                return 'absent'
            raise OSError('lock appeared during drain check')
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or node_identity(info) != expected:
                raise OSError('lock is not the observed regular file')
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    raise RuntimeError(f'REFUSE_PRODUCTION_LOCK_HELD: {path}') from exc
                raise
            if node_identity(path.lstat()) != expected:
                raise OSError('lock replaced during probe')
        finally:
            os.close(fd)
        return 'exclusive_nonblocking_acquired_and_released'
    except OSError as exc:
        raise RuntimeError(f'REFUSE_PRODUCTION_LOCK_UNVERIFIED: {path}: {exc}') from exc


def production_generation(state, live):
    return {'generation': state['generation'], 'supervisor_pid': live[0], 'supervisor_start_ticks': live[1]}


def require_approval_current(record, state, live):
    need(type(record.get('expires_unix')) is int and time.time() < record['expires_unix'],
         'REFUSE_RESTORE_DISPOSITION_EXPIRED: approval requires a future absolute Unix expiry')
    need(record.get('production') == production_generation(state, live),
         'REFUSE_RESTORE_DISPOSITION_GENERATION: approval does not identify the current production generation')


def canonical_approval(record):
    return (json.dumps(record, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')


def operator_key_commitment():
    with ExitStack() as stack:
        fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, fd)
        for component in APPROVAL_KEY_COMMITMENT.parts[1:-1]:
            fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            need(info.st_uid == 0 and not info.st_mode & 0o022, 'untrusted key-commitment directory')
        fd = os.open(APPROVAL_KEY_COMMITMENT.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=fd)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            need(stat.S_ISREG(info.st_mode) and info.st_uid == 0 and not info.st_mode & 0o022,
                 'untrusted key-commitment file')
            commitment = stream.read(66)
        need(re.fullmatch(rb'[0-9a-f]{64}\n?', commitment), 'invalid operator key commitment')
        return commitment.strip().decode('ascii')


def verify_approval_issuance(raw, secret):
    code = 'REFUSE_RESTORE_DISPOSITION_ISSUANCE'
    need(re.fullmatch(r'[0-9a-f]{64}', secret), f'{code}: unusable out-of-band operator key')
    try:
        key = bytes.fromhex(secret)
        commitment = operator_key_commitment()
        need(hmac.compare_digest(hashlib.sha256(key).hexdigest(), commitment),
             'key does not match the operator-controlled commitment')
        envelope = json.loads(raw)
        need(type(envelope) is dict and set(envelope) == {'approval', 'hmac_sha256'}, 'invalid approval envelope')
        record, proof = envelope['approval'], envelope['hmac_sha256']
        need(type(record) is dict and isinstance(proof, str) and re.fullmatch(r'[0-9a-f]{64}', proof),
             'missing or invalid HMAC proof')
        canonical = canonical_approval(record)
        expected = hmac.digest(key, APPROVAL_DOMAIN + canonical, 'sha256').hex()
        need(hmac.compare_digest(expected, proof), 'HMAC does not match the canonical approval')
        return record, {'mechanism': 'operator-supplied HMAC-SHA256',
                        'canonical_sha256': hashlib.sha256(canonical).hexdigest(),
                        'key_commitment_path': str(APPROVAL_KEY_COMMITMENT), 'key_commitment': commitment}
    except (OSError, RuntimeError, ValueError, RecursionError) as exc:
        raise RuntimeError(f'{code}: {exc}') from exc


def read_restore_disposition(args, out, before, secret):
    paths = {str(path): 'unlink_if_pinned_socket_is_drained' for path in SOCKETS[:2]}
    prefix = 'REFUSE_RESTORE_DISPOSITION: missing or invalid owner authorization for ' + ', '.join(paths)
    try:
        need(bool(args.restore_disposition), '--restore-disposition is required')
        fd = os.open(args.restore_disposition, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            need(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o022,
                 'authorization must be an owner-controlled regular file')
            raw = stream.read(8193)
        need(len(raw) <= 8192, 'authorization exceeds 8192 bytes')
        record, issuance = verify_approval_issuance(raw, secret)
        need(isinstance(record, dict) and record.get('host') == args.host and
             type(record.get('owner_uid')) is int and record['owner_uid'] == os.geteuid() and
             record.get('approval_reference') == RESTORE_APPROVAL_REFERENCE and
             record.get('paths') == paths, 'authorization must match the owner, host and both exact dispositions')
        need(isinstance(args.window_id, str) and re.fullmatch(r'[0-9a-f]{32}', args.window_id) and
             record.get('window_id') == args.window_id and record.get('window') == str(out),
             'REFUSE_RESTORE_DISPOSITION_WINDOW: approval is not for this window ID and output path')
        require_approval_current(record, before['state'], before['live'])
        return raw, record, issuance
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        raise RuntimeError(f'{prefix}: {exc}') from exc


def consume_restore_approval(record, approval_sha, out):
    ledger = RUN / '.combined-window-approvals'
    need(re.fullmatch(r'[0-9a-f]{32}', record['window_id']), 'REFUSE_RESTORE_DISPOSITION_WINDOW: invalid ledger key')
    try:
        ledger.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(ledger, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            need(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700,
                 'approval ledger is not a private owner directory')
            try:
                entry = os.open(record['window_id'], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                0o600, dir_fd=fd)
            except FileExistsError as exc:
                raise RuntimeError('REFUSE_RESTORE_DISPOSITION_REPLAY: window approval already consumed') from exc
            with os.fdopen(entry, 'w', encoding='utf-8') as stream:
                json.dump({'sha256': approval_sha, 'window': str(out), 'consumed_unix': time.time()}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.fsync(fd)
            parent = os.open(RUN, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        finally:
            os.close(fd)
    except OSError as exc:
        raise RuntimeError(f'REFUSE_RESTORE_DISPOSITION: cannot consume approval: {exc}') from exc


def directory_identity(info):
    return {**node_identity(info), 'gid': info.st_gid}


def directory_control(fd, evidence, *, quarantine=False):
    info = os.fstat(fd)
    evidence.update(directory_identity(info))
    need(not info.st_mode & 0o002, 'other-writable directory')
    if info.st_mode & 0o020:
        group = grp.getgrgid(info.st_gid)
        executing = pwd.getpwuid(os.geteuid()).pw_name
        accounts = pwd.getpwall()
        need(any(entry.pw_uid == os.geteuid() and entry.pw_name == executing for entry in accounts),
             'executing account missing from password database enumeration')
        primary = {entry.pw_name for entry in accounts if entry.pw_gid == info.st_gid}
        members = set(group.gr_mem) | primary
        evidence['group'] = {'name': group.gr_name, 'gid': group.gr_gid, 'executing_user': executing,
                             'listed_members': sorted(group.gr_mem), 'primary_members': sorted(primary),
                             'members': sorted(members)}
        need(group.gr_gid == info.st_gid and members <= {executing}, 'directory group has another writer')
    need(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid(), 'directory is not owned by executing UID')
    if quarantine:
        need(stat.S_IMODE(info.st_mode) == 0o700, 'quarantine mode is not 0700')
    try:
        os.getxattr(fd, 'system.posix_acl_access')
    except OSError as exc:
        if exc.errno not in (errno.ENODATA, errno.ENOTSUP):
            raise
        evidence['extended_access_acl'] = False
    else:
        evidence['extended_access_acl'] = True
        raise RuntimeError('directory has an extended access ACL')
    return info


def restore_directory_control(out, held, evidence, *, plan=None, allowed=()):
    source, private = SOCKETS[0].parent, out / 'socket-quarantine'
    try:
        need(all(p.parent == source for p in SOCKETS[:2]), 'socket paths do not share a directory')
        fds = []
        for path, name in ((source, 'source'), (private, 'quarantine')):
            evidence[name] = {'path': str(path)}
            need(path.resolve(strict=True) == path, 'socket directory path is not canonical')
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            held.callback(os.close, fd)
            info = directory_control(fd, evidence[name], quarantine=name == 'quarantine')
            need(directory_identity(path.lstat()) == directory_identity(info), 'directory changed while opening')
            if plan is not None:
                expected = plan['directory' if name == 'source' else 'quarantine']
                need(all(evidence[name][k] == expected[k] for k in ('device', 'inode', 'uid', 'gid', 'mode')),
                     'directory differs from pre-stop proof')
            fds.append(fd)
        evidence['quarantine']['entries'] = sorted(os.listdir(fds[1]))
        need(evidence['quarantine']['entries'] == sorted(allowed), 'unexpected quarantine entries')
        need(evidence['source']['device'] == evidence['quarantine']['device'], 'quarantine is on another device')
        return tuple(fds)
    except (RuntimeError, OSError, KeyError, ValueError) as exc:
        raise RuntimeError(f'RESTORE_SOCKET_CONTROL_UNVERIFIED: {exc}') from exc


def rename_socket_entry(src_fd, src, dst_fd, dst, flags):
    need(sys.platform == 'linux' and os.uname().machine == 'x86_64',
         f'RESTORE_SOCKET_CONTROL_UNVERIFIED: renameat2 syscall {LINUX_X86_64_RENAMEAT2_SYSCALL} assumes Linux x86_64')
    try:
        rename = ctypes.CDLL('libc.so.6', use_errno=True).renameat2
        rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        rename.restype = ctypes.c_int
        if rename(src_fd, os.fsencode(src), dst_fd, os.fsencode(dst), flags) != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
    except (AttributeError, OSError) as exc:
        raise RuntimeError(f'RESTORE_SOCKET_CONTROL_UNVERIFIED: renameat2 flags={flags}: {exc}') from exc


def entry_identity(dirfd, name, held):
    try:
        fd = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=dirfd)
    except FileNotFoundError:
        return None
    held.callback(os.close, fd)
    return node_identity(os.fstat(fd))


def probe_socket_exchange(private):
    with TemporaryDirectory(dir=private, prefix='.exchange-probe-') as scratch, ExitStack() as held:
        path = Path(scratch)
        fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
        held.callback(os.close, fd)
        for name in ('source', 'sentinel'):
            (path / name).touch(exist_ok=False)
        original = entry_identity(fd, 'source', held)
        rename_socket_entry(fd, 'source', fd, 'sentinel', RENAME_EXCHANGE)
        need(entry_identity(fd, 'sentinel', held) == original, 'RESTORE_SOCKET_CONTROL_UNVERIFIED: exchange probe failed')
        rename_socket_entry(fd, 'source', fd, 'parked', RENAME_NOREPLACE)



def pinned_restore_nodes(before, hold, source_fd):
    paths = SOCKETS[:2]
    info = os.fstat(source_fd)
    need(os.access('.', os.W_OK | os.X_OK, dir_fd=source_fd, effective_ids=True),
         'RESTORE_SOCKET_CONTROL_UNVERIFIED: source directory is not writable by the executing UID')
    pid = before['state']['helper_pid']
    rows = unix_bindings()
    fds = set()
    for fd in (Path('/proc') / str(pid) / 'fd').iterdir():
        try:
            fds.add(os.readlink(fd))
        except FileNotFoundError:
            continue
    nodes = {}
    for path in paths:
        node = os.stat(path.name, dir_fd=source_fd, follow_symlinks=False)
        matches = matching_bindings(path, rows)
        need(stat.S_ISSOCK(node.st_mode) and node.st_uid == os.geteuid() and node.st_nlink == 1 and node.st_dev == info.st_dev and
             len(matches) == 1 and f'socket:[{matches[0][1]}]' in fds,
             f'{path} is not an exclusively identified socket of the approved live helper')
        fd = os.open(path.name, os.O_PATH | os.O_NOFOLLOW, dir_fd=source_fd)
        hold.callback(os.close, fd)
        need(node_identity(os.fstat(fd)) == node_identity(node), f'{path} changed while pinning')
        nodes[str(path)] = node_identity(node)
    need(ticks(pid) == str(before['state']['helper_start']), 'approved live helper changed during socket pinning')
    return {'directory': directory_identity(info), 'nodes': nodes}


def require_restore_paths(paths):
    need(all(absent(path) for path in paths),
         'RESTORE_SOCKET_PATH_BLOCKED: approved restore launcher cannot bind a residual socket path; operator action required')


def require_quiet_receipt(path, expected):
    try:
        receipt = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError('REFUSE_PREBOOT_QUIET_RECEIPT: cannot read receipt') from exc
    need(receipt == expected and receipt.get('port') == 8009 and receipt.get('port_free') is True and
         receipt.get('stack_clear') is True and
         set(receipt.get('production_artifacts', {})) == set(map(str, (*SOCKETS[:2], STATE, PROD_LOCK))) and
         set(receipt.get('legacy_socket_observations', {})) == set(map(str, SOCKETS[2:])) and
         all(item.get('drained') is True for item in receipt['legacy_socket_observations'].values()) and
         all(item.get('drained') is True for item in receipt['production_artifacts'].values()) and
         bool(receipt.get('recorded_supervisors')) and all(row['gone'] for row in receipt['recorded_supervisors']),
         'REFUSE_PREBOOT_QUIET_RECEIPT: incomplete or changed evidence')


def verify_log_slices(logs):
    for row in logs.values():
        path = Path(row['path'])
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
            info = os.fstat(stream.fileno())
            need((info.st_dev, info.st_ino) == (row['device'], row['inode']), 'verified boot log replaced')
            stream.seek(row['offset'])
            chunk = stream.read(row['length'])
            need(len(chunk) == row['length'] and hashlib.sha256(chunk).hexdigest() == row['sha256'],
                 'verified boot log slice changed')


def require_identity_receipt(path, expected, lane):
    try:
        receipt = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'REFUSE_{lane}_IDENTITY_RECEIPT: cannot read {path}') from exc
    need(receipt == expected and bool(receipt.get('boot_logs')) and
         receipt.get('config_sha256') and receipt.get('engine_sha256') and receipt.get('state', {}).get('generation') == 1 and
         set(receipt.get('peer_argv', {})) == {'engine', 'server', 'helper'} and bool(receipt.get('listener')),
         f'REFUSE_{lane}_IDENTITY_RECEIPT: incomplete or changed evidence')
    try:
        files = process_file_identities(receipt['peers'], receipt['supervisor'], receipt['scripts'])
        need(files == receipt['process_files'], 'live process file identity changed after receipt write')
        verify_log_slices(receipt['boot_logs'])
    except (RuntimeError, OSError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f'REFUSE_{lane}_IDENTITY_RECEIPT: {exc}') from exc


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Host:
    def __init__(self, out):
        self.approval_key = os.environ.pop(APPROVAL_KEY_ENV, '')
        self.out = out
        self.http = build_opener(ProxyHandler({}), NoRedirect())
        self.ss = shutil.which('ss')
        self.cancelled = False
        self.stop_used = False
        self.cleanup_hold = None
        self.cleanup_complete = False
        self.launch_started_at = None
        self.sent_restore_probe = False
        self.environment = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_') and
                            k not in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'BASH_ENV', 'ENV', 'PYTHONPATH')}
        self.environment['STRATA_PROD_TREE'] = str(ROOT)

    def note(self, text):
        print(text, flush=True)

    def request(self, url, body=None, timeout=5):
        start = time.monotonic()
        previous = signal.signal(signal.SIGALRM, request_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout)
        try:
            req = Request(url, body if isinstance(body, bytes) or body is None else json.dumps(body).encode(),
                          {'Content-Type': 'application/json'})
            with self.http.open(req, timeout=timeout) as res:
                return res.status, json.loads(res.read()), '', time.monotonic() - start
        except Exception as exc:
            return None, None, str(exc), time.monotonic() - start
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    def health(self):
        code, body, _, _ = self.request(HEALTH)
        return code == 200 and isinstance(body, dict) and body.get('loaded') is True

    def port_free(self):
        result = subprocess.run([self.ss, '-H', '-tnap', 'sport = :8009'], check=True,
                                capture_output=True, text=True, timeout=5)
        # TIME-WAIT has no serving process; listener, handshake and live connections block.
        return all(line.split()[0].upper() == 'TIME-WAIT' for line in result.stdout.splitlines() if line.strip())

    def supervisor_rows(self):
        rows = []
        for path in sorted(RUN.glob('*-supervisor.json')):
            data, live = owner(path)
            if live:
                rows.append((path, data, live))
        return rows

    def stack_clear(self):
        if self.supervisor_rows() or not self.port_free():
            return False
        for p in Path('/proc').glob('[0-9]*'):
            try:
                argv = cmdline(int(p.name))
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            names = [Path(arg).name for arg in argv[:2]]
            if (any(n.startswith(('launch-prod-', 'launch-trial-', 'trial-launcher.sh', 'strata-expert-helper')) for n in names)
                    or ('--serve' in argv and names and names[0].startswith('strata'))
                    or ('--engine' in argv and 'strata' in argv and 'server.py' in names)):
                return False
        return True

    def trial_lane_absence(self):
        paths = (*TRIAL_SOCKETS, TRIAL_STATE, TRIAL_LOCK)
        result = {str(path): absent(path) for path in paths}
        present = [path for path, missing in result.items() if not missing]
        need(not present, 'REFUSE_STALE_TRIAL_ARTIFACT: ' + ', '.join(present))
        return result

    def production_drain(self, before):
        rows = unix_bindings()
        observed = {}
        for path in (*SOCKETS, STATE, PROD_LOCK):
            try:
                info = path.lstat()
                mode = info.st_mode
                node = ('symlink' if stat.S_ISLNK(mode) else 'socket' if stat.S_ISSOCK(mode) else
                        'file' if stat.S_ISREG(mode) else 'other')
            except FileNotFoundError:
                node, info = 'absent', None
            except OSError as exc:
                if path == PROD_LOCK:
                    raise RuntimeError(f'REFUSE_PRODUCTION_LOCK_UNVERIFIED: {path}: {exc}') from exc
                raise
            observed[str(path)] = {'node': node, 'residual': info is not None,
                                   'identity': node_identity(info) if info is not None else None}
            if path in SOCKETS:
                matches = matching_bindings(path, rows)
                need(not matches, f'REFUSE_PRODUCTION_SOCKET_LIVE: {path} has a kernel Unix socket binding')
                observed[str(path)]['kernel_bindings'] = matches
            if path == PROD_LOCK:
                observed[str(path)]['lock_probe'] = lock_drain(path, observed[str(path)]['identity'])
        for peer in ('server', 'helper', 'engine'):
            pid, start = before['state'][f'{peer}_pid'], str(before['state'][f'{peer}_start'])
            need(ticks(pid) != start, f'REFUSE_PREBOOT_PEER_LIVE: original {peer} PID/start still live')
        recorded = []
        for state_path, _, live in before['rows']:
            pid, start, _ = live
            gone = ticks(pid) != start
            need(gone, 'REFUSE_PREBOOT_SUPERVISOR_LIVE: original PID/start still live')
            recorded.append({'state': str(state_path), 'pid': pid, 'start_ticks': start, 'gone': gone})
        if not absent(STATE):
            state, live = owner(STATE)
            need(live is None, 'REFUSE_PREBOOT_SUPERVISOR_LIVE: residual production state has a live owner')
            need(state['supervisor_pid'] == before['live'][0], 'REFUSE_PRODUCTION_STATE_CHANGED: residual state changed owner')
            observed[str(STATE)].update(supervisor_pid=state['supervisor_pid'], start_ticks=before['live'][1])
        for row in observed.values():
            row['drained'] = True
        return observed, recorded

    def quiet(self, before, peers=None):
        until = time.monotonic() + 20
        while True:
            need(all(ticks(pid) != start for pid, start in (peers or ())) and self.stack_clear(),
                 'live serving process, supervisor or port during quiet check')
            if peers is not None:
                need(all(absent(path) for path in TRIAL_SOCKETS), 'trial helper sockets not drained')
            self.production_drain(before)
            remaining = until - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(1, remaining))

    def preboot_quiet(self, before):
        try:
            free = self.port_free()
            production, recorded = self.production_drain(before)
            clear = self.stack_clear()
        except (OSError, ValueError, KeyError) as exc:
            raise RuntimeError(f'REFUSE_PREBOOT_QUIET_INSPECTION: {exc}') from exc
        need(free, 'REFUSE_PREBOOT_PORT_BUSY: port 8009 is not free after stop')
        need(clear, 'REFUSE_PREBOOT_STACK_LIVE: serving process is still present after stop')
        legacy = {str(path): production.pop(str(path)) for path in SOCKETS[2:]}
        return {'observed_at_unix': time.time(), 'port': 8009, 'port_free': free, 'stack_clear': clear,
                'recorded_supervisors': recorded, 'production_artifacts': production,
                'legacy_socket_observations': legacy}

    def preflight(self, args):
        need(args.host == os.uname().nodename, 'execution must be on the named production host')
        for p, _ in args.arm:
            arm_id(local_path(p))
        arms = []
        for index, (p, sha) in enumerate(args.arm, 1):
            source = local_path(p)
            if arm_source(source) == 'bindings':
                arms.append(load_binding_arm(source, sha, arm_engine_log(local_path(args.out), index, source)))
            else:
                arms.append(load_arm(source, sha))
        need(self.ss and hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'), 'ss and pidfd support required')
        helper = LAUNCHER_BIN / 'rpcw-cuda/strata-expert-helper'
        launcher_exe = LAUNCHER_BIN / 'rpcw-hip/strata'
        for path in (LAUNCH, STOP, ROOT / '.venv/bin/python', helper, launcher_exe):
            need(path.is_file() and os.access(path, os.X_OK), f'missing executable: {path}')
        need(all(shutil.which(cmd) for cmd in ('bash', 'jq', 'nice', 'pgrep', 'tail', 'timeout', 'stat')), 'launcher/stop command missing')
        need({3, 5, 7, 9, 11, 13, 15} <= os.sched_getaffinity(0), 'launcher stage CPU set unavailable')
        need(digest(ARCHIVE) == ARCHIVE_SHA and digest(PHASE0) == PHASE0_SHA and digest(SAMPLER) == SAMPLER_SHA and
             digest(CHECKLIST) == CHECKLIST_SHA, 'archived evidence/runner/sampler drift')
        need(digest(LAUNCH) == RESTORE_LAUNCH_SHA and digest(RESTORE_CONFIG) == RESTORE_CONFIG_SHA and digest(launcher_exe) == RESTORE_EXE_SHA and
             digest(helper) == HELPER_SHA, 'restore config/engine/helper digest mismatch')
        need((RUN / 'port0218-server/serve/server.py').is_file() and
             Path('/mnt/srcds/dflash2/artifacts/inco-dflash2-q4_0.gguf').is_file(), 'launcher dependencies missing')
        need(len({a.path for a in arms}) == len(arms) == len({a.log for a in arms}), 'duplicate arm config or log')
        need(all(absent(a.log) for a in arms), 'arm logs are no longer fresh')
        return arms

    def live_production(self, args):
        need(self.health(), 'production precondition refused: direct health is not HTTP 200 loaded')
        rows = self.supervisor_rows()
        prod = [(data, live) for path, data, live in rows if path == STATE]
        need(len(prod) == 1, 'healthy listener has no owned production supervisor')
        need(len(rows) == 1, 'REFUSE_PRESTOP_FOREIGN_SUPERVISOR: another supervisor is live')
        data, live = prod[0]
        expected = local_path(args.expected_live_config)
        need(expected.is_file() and Path(option(live[2], '--config')).resolve() == expected,
             'healthy production config does not match approved pre-stop config')
        need(all(ticks(data[f'{peer}_pid']) == str(data[f'{peer}_start']) for peer in ('engine', 'helper', 'server')),
             'REFUSE_PRESTOP_PEER_CHANGED: production state describes a stale peer identity')
        pid = data['server_pid']
        need(ticks(pid) == str(data['server_start']) and str(expected) == option(cmdline(pid), '--config'),
             'production server is not owned by approved config')
        listen = subprocess.run([self.ss, '-H', '-ltnp', 'sport = :8009'], check=True,
                                capture_output=True, text=True, timeout=5).stdout.splitlines()
        need(len(listen) == 1 and listen[0].split()[3:4] == ['127.0.0.1:8009'] and
             re.findall(r'pid=(\d+),', listen[0]) == [str(pid)],
             'port 8009 is not exclusively owned by approved production server')
        connections = subprocess.run([self.ss, '-H', '-tn', 'sport = :8009'], check=True,
                                     capture_output=True, text=True, timeout=5).stdout.splitlines()
        need(all(row.split()[0].upper() == 'TIME-WAIT' for row in connections if row.strip()),
             'active port 8009 connection; refusing to stop production')
        old = HISTORY.read_bytes() if HISTORY.exists() else b''
        need(not old or old.endswith(b'\n'), 'production history has incomplete last record')
        return {'state': data, 'live': live, 'rows': rows, 'history': old}

    def prepare_restore(self, args, before):
        secret, self.approval_key = self.approval_key, ''
        try:
            raw, authorization, issuance = read_restore_disposition(args, self.out, before, secret)
        finally:
            del secret
        try:
            self.restore_pins = ExitStack()
            quarantine = self.out / 'socket-quarantine'
            quarantine.mkdir(mode=0o700)
            control = {}
            with ExitStack() as dirs:
                try:
                    source_fd, quarantine_fd = restore_directory_control(self.out, dirs, control)
                finally:
                    write_json(self.out / 'pre-stop-socket-control.json', control)
                pins = pinned_restore_nodes(before, self.restore_pins, source_fd)
                probe_socket_exchange(quarantine)
                qinfo = os.fstat(quarantine_fd)
            self.restore_engine_log = Path(json.loads(RESTORE_CONFIG.read_bytes())['log'])
            need(self.restore_engine_log.is_absolute() and self.restore_engine_log.parent == ROOT / 'logs' and
                 not self.restore_engine_log.is_symlink() and
                 (absent(self.restore_engine_log) or (self.restore_engine_log.is_file() and
                  os.access(self.restore_engine_log, os.R_OK | os.W_OK))), 'unsafe restore engine log path')
            lock = PROD_LOCK.lstat()
            need(stat.S_ISREG(lock.st_mode) and lock.st_uid == os.geteuid() and
                 lock.st_nlink == 1 and os.access(PROD_LOCK, os.R_OK | os.W_OK),
                 'production lock is not an accessible owned regular file')
            for path in (STATE, HISTORY):
                need(path.is_file() and not path.is_symlink() and path.stat().st_uid == os.geteuid(),
                     f'unsafe restore state/history path: {path}')
            with (self.out / 'restore-authorization.json').open('xb') as stream:
                stream.write(raw)
            self.restore_plan = {**pins, 'quarantine': directory_identity(qinfo), 'authorization': authorization,
                                 'directory_control': control,
                                 'authorization_sha256': hashlib.sha256(raw).hexdigest(), 'issuance': issuance}
            self.restore_actions = {}
            self.record_restore_actions()
            return self.restore_plan
        except (RuntimeError, OSError, KeyError, ValueError) as exc:
            self.restore_pins.close()
            raise RuntimeError(f'REFUSE_RESTORE_DISPOSITION: {", ".join(map(str, SOCKETS[:2]))}: {exc}') from exc

    def record_restore_actions(self):
        path = self.out / 'restore-socket-disposition.json'
        write_json(path, {'authorization_sha256': self.restore_plan['authorization_sha256'], 'actions': self.restore_actions})
        with path.open('rb') as stream:
            os.fsync(stream.fileno())
        fd = os.open(self.out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def accept_cleanup_receipt(self, before):
        self.quiet(before)
        quiet = self.preboot_quiet(before)
        quiet['approval_sha256'] = self.restore_plan['authorization_sha256']
        quiet['window_id'] = self.restore_plan['authorization']['window_id']
        path = self.out / 'preboot-quiet.json'
        try:
            with path.open('x', encoding='utf-8') as stream:
                json.dump(quiet, stream, indent=2)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            require_quiet_receipt(path, quiet)
        except (OSError, RuntimeError, ValueError) as exc:
            self.cleanup_hold = f'REFUSE_PREBOOT_QUIET_RECEIPT: cannot accept fresh post-stop receipt: {exc}'
            raise RuntimeError(self.cleanup_hold) from exc
        return quiet

    def apply_restore_disposition(self, before):
        if self.cleanup_hold:
            raise RuntimeError(self.cleanup_hold)
        if self.cleanup_complete:
            return
        need(self.stop_used, 'REFUSE_PREBOOT_QUIET_RECEIPT: approved stop has not been invoked')
        accepted = self.accept_cleanup_receipt(before)
        try:
            need(self.stack_clear(), 'RESTORE_SOCKET_PATH_BLOCKED: lane is no longer quiet')
            observed, _ = self.production_drain(before)
            paths = SOCKETS[:2]
            with ExitStack() as held:
                control = {}
                try:
                    source, private = restore_directory_control(self.out, held, control, plan=self.restore_plan)
                finally:
                    write_json(self.out / 'restore-socket-control.json', control)
                pending = []
                for path in paths:
                    row = observed[str(path)]
                    approved = self.restore_plan['nodes'][str(path)]
                    prior = accepted['production_artifacts'][str(path)]
                    original = entry_identity(source, path.name, held)
                    action = {'observed_at_source': original, 'prestop_pin': approved, 'accepted_identity': prior['identity'],
                              'action': 'held', 'reason': 'unidentified residual or changed identity at the original path'}
                    self.restore_actions[str(path)] = action
                    if original is None and not row['residual'] and not prior['residual']:
                        action.update(node='absent', action='already_absent', reason='verified absent after teardown')
                        continue
                    self.record_restore_actions()
                    need(original is not None and stat.S_ISSOCK(original['mode']) and
                         original['device'] == control['quarantine']['device'] and original == approved == prior['identity'] == row['identity'],
                         f'RESTORE_SOCKET_PATH_BLOCKED: unidentified residual {path}; original path untouched')
                    action.update(node='socket', identity=original, action='exchange_pending',
                                  exchanges=[], quarantine=str(self.out / 'socket-quarantine' / path.name),
                                  reason='authorized pre-stop socket inode; recorded owners gone and no kernel binding')
                    sentinel_fd = os.open(path.name, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY,
                                          0o600, dir_fd=private)
                    held.callback(os.close, sentinel_fd)
                    sentinel = node_identity(os.fstat(sentinel_fd))
                    action['sentinel'] = sentinel
                    pending.append((path, action, sentinel))
                self.record_restore_actions()
                exchanged = []
                parked = []
                try:
                    self.production_drain(before)
                    need(self.stack_clear(), 'RESTORE_SOCKET_PATH_BLOCKED: serving lane changed during cleanup')
                    need(sorted(os.listdir(private)) == sorted(path.name for path, _, _ in pending),
                         'RESTORE_SOCKET_CONTROL_UNVERIFIED: unexpected quarantine entries before exchange')
                    for path, action, sentinel in pending:
                        current = entry_identity(source, path.name, held)
                        action['observed_at_exchange'] = current
                        need(current == action['identity'] and entry_identity(private, path.name, held) == sentinel,
                             f'RESTORE_SOCKET_PATH_BLOCKED: unidentified residual or sentinel drift at {path}')
                        rename_socket_entry(source, path.name, private, path.name, RENAME_EXCHANGE)
                        exchanged.append((path, action, sentinel))
                        action['exchanges'].append('exchanged')
                        captured = entry_identity(private, path.name, held)
                        action['captured_identity'] = captured
                        need(captured == action['identity'] and entry_identity(source, path.name, held) == sentinel,
                             f'RESTORE_SOCKET_CONTROL_UNVERIFIED: exchange captured an unidentified replacement at {path}')
                        action['action'] = 'captured'
                    self.production_drain(before)
                    for path, action, sentinel in exchanged:
                        need(self.stack_clear() and not matching_bindings(Path(action['quarantine']), unix_bindings()) and
                             entry_identity(private, path.name, held) == action['identity'] and
                             entry_identity(source, path.name, held) == sentinel,
                             f'RESTORE_SOCKET_CONTROL_UNVERIFIED: captured node or sentinel changed or became bound: {path}')
                        parking = '.sentinel-' + path.name
                        rename_socket_entry(source, path.name, private, parking, RENAME_NOREPLACE)
                        parked.append((path, parking, sentinel))
                        action['sentinel_parked'] = parking
                        need(entry_identity(private, parking, held) == sentinel,
                             'RESTORE_SOCKET_CONTROL_UNVERIFIED: parked entry is not the runner sentinel')
                    require_restore_paths(paths)
                    self.record_restore_actions()
                    need(sorted(os.listdir(private)) == sorted(name for path, _, _ in exchanged
                         for name in (path.name, '.sentinel-' + path.name)),
                         'RESTORE_SOCKET_CONTROL_UNVERIFIED: unexpected entries after exchange')
                    for path, action, _ in exchanged:
                        need(entry_identity(private, path.name, held) == action['identity'],
                             'RESTORE_SOCKET_CONTROL_UNVERIFIED: final quarantined socket identity changed')
                except Exception as exc:
                    reversal_errors = []
                    for path, parking, sentinel in reversed(parked):
                        try:
                            need(entry_identity(private, parking, held) == sentinel, 'parked sentinel changed')
                            rename_socket_entry(private, parking, source, path.name, RENAME_NOREPLACE)
                        except Exception as failure:
                            reversal_errors.append(f'{path}: {failure}')
                    for path, action, sentinel in reversed(exchanged):
                        try:
                            captured = entry_identity(private, path.name, held)
                            need(captured is not None and captured == action.get('captured_identity', captured) and
                                 entry_identity(source, path.name, held) == sentinel,
                                 'exchange-back paths changed; do not overwrite either entry')
                            rename_socket_entry(source, path.name, private, path.name, RENAME_EXCHANGE)
                            action['exchanges'].append('exchanged_back')
                            need(entry_identity(source, path.name, held) == captured and
                                 entry_identity(private, path.name, held) == sentinel, 'exchange-back identity unverified')
                            action.update(action='reversed', returned_identity=captured)
                        except Exception as failure:
                            action.update(action='reversal_unverified', reversal_error=str(failure))
                            reversal_errors.append(f'{path}: {failure}')
                    self.record_restore_actions()
                    if reversal_errors:
                        raise RuntimeError('RESTORE_SOCKET_CONTROL_UNVERIFIED: exchange-back failed; nothing unlinked: ' +
                                           '; '.join(reversal_errors)) from exc
                    raise
                for path, action, _ in exchanged:
                    os.unlink(path.name, dir_fd=private)
                    action['action'] = 'unlinked'
                    self.record_restore_actions()
                require_restore_paths(paths)
                self.record_restore_actions()
        except Exception as exc:
            self.cleanup_hold = f'RESTORE_SOCKET_PATH_BLOCKED: {exc}; owner review required'
            raise RuntimeError(self.cleanup_hold) from exc
        self.cleanup_complete = True

    def end_supervisor(self, state, live):
        need(state == TRIAL_STATE, 'trial supervisor helper cannot stop production')
        subprocess.run([sys.executable, '-B', str(HERE / 'stop_supervisor.py'), str(state), str(live[0]), live[1]],
                       check=True, cwd=ROOT, timeout=110)

    def stop_once(self, before):
        need(not self.stop_used, 'second production stop refused')
        # stop-prod.sh owns production state-file termination and orphan teardown.
        data, current = owner(STATE, before['live'][0], before['live'][1])
        pinned = ('generation', 'engine_pid', 'engine_start', 'server_pid', 'server_start', 'helper_pid', 'helper_start')
        need(current == before['live'] and all(data[key] == before['state'][key] for key in pinned), 'REFUSE_PRESTOP_OWNER_CHANGED: production supervisor changed before stop')
        approval = self.restore_plan['authorization']
        require_approval_current(approval, data, current)
        consume_restore_approval(approval, self.restore_plan['authorization_sha256'], self.out)
        data, current = owner(STATE, before['live'][0], before['live'][1])
        need(current == before['live'] and all(data[key] == before['state'][key] for key in pinned),
             'REFUSE_PRESTOP_OWNER_CHANGED: production supervisor changed after approval consumption')
        require_approval_current(approval, data, current)
        self.stop_used = True
        subprocess.run([str(STOP)], check=True, cwd=ROOT, timeout=120, env=self.environment)

    def launch(self, log, arm=None, output=None):
        need(self.stack_clear() and all(absent(p) for p in TRIAL_SOCKETS), 'cannot launch into live lane')
        if arm is None:
            require_restore_paths(SOCKETS[:2])
        else:
            self.production_drain(self.before)
        environment = dict(self.environment)
        launcher = LAUNCH
        if arm:
            launcher = Path(arm.launch['argv'][0])
            require_trial_sockets(launcher, json.loads(arm.path.read_text()), arm.argv)
            environment.update(arm.launch['environment_set'])
            need(digest(arm.path) == arm.sha and digest(arm.exe) == arm.engine_sha and absent(arm.log),
                 'arm artifact changed before launch')
            environment.update(STRATA_PROD_CONFIG=str(arm.path), STRATA_LOG_TOKENS=str(output / 'tokens.txt'),
                               STRATA_DISK_BEST_TRACE='1', STRATA_START_RETRIES=START_RETRIES, STRATA_PORT='8009')
        self.prior_log_inodes = log_inventory()
        engine_log = arm.log if arm else self.restore_engine_log
        if engine_log.exists():
            info = engine_log.stat()
            self.engine_log_boundary = info.st_size
            self.engine_log_inode = (info.st_dev, info.st_ino)
        else:
            self.engine_log_boundary, self.engine_log_inode = 0, None
        with log.open('ab') as stream:
            if arm is None:
                need(not getattr(self, 'restore_launch_attempted', False), 'second restore launch refused')
                self.restore_launch_attempted = True
            self.launch_started_at = time.time()
            return subprocess.Popen([str(launcher)], cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)

    def ready(self, process, deadline, check_cancel=True, state_path=TRIAL_STATE):
        def require_not_cancelled(stage):
            need(not check_cancel or (not self.cancelled and not (self.out / 'STOP').exists()),
                 f'operator cancellation {stage}')

        while time.monotonic() < deadline:
            require_not_cancelled('during readiness')
            need(process.poll() is None, 'launcher/supervisor exited before readiness')
            if state_path.is_file():
                data = json.loads(state_path.read_text())
                if data.get('supervisor_pid') == process.pid and data.get('state') == 'attached' and data.get('engine_pid'):
                    require_not_cancelled('before accepting trial readiness')
                    return data
            time.sleep(2)
        raise RuntimeError('readiness deadline exceeded')

    def identity(self, arm, output, process, data):
        lane = 'ARM' if arm else 'RESTORE'
        refusal = f'REFUSE_{lane}_IDENTITY'
        state_path = TRIAL_STATE if arm else STATE
        config = arm.path if arm else RESTORE_CONFIG
        config_sha = arm.sha if arm else RESTORE_CONFIG_SHA
        engine_sha = arm.engine_sha if arm else RESTORE_EXE_SHA
        helper_sha = arm.launch['helper_sha256'] if arm else HELPER_SHA
        launcher = TRIAL_LAUNCH if arm else LAUNCH
        sockets = tuple(map(str, TRIAL_SOCKETS if arm else SOCKETS[:2]))
        expected_lock = TRIAL_LOCK if arm else PROD_LOCK
        try:
            current, live = owner(state_path, process.pid)
            need(live and current.get('state') == 'attached' and current.get('generation') == data.get('generation') == 1
                 and current.get('attached_at', 0) >= self.launch_started_at, 'not a fresh first attached generation')
            raw_config = config.read_bytes()
            cfg = json.loads(raw_config)
            sup_argv = live[2]
            lane_need(option_is(sup_argv, '--lock', str(expected_lock)) and
                      option_is(sup_argv, '--state', str(state_path)), 'live supervisor state/lock', bool(arm))
            need(option_is(sup_argv, '--config', str(config)) and option(sup_argv, '--launcher') == str(launcher),
                 'supervisor launcher/config mismatch')
            peers, actual_argv = {}, {}
            for peer in ('engine', 'helper', 'server'):
                pid = current[f'{peer}_pid']
                start = str(current[f'{peer}_start'])
                need(pid == data[f'{peer}_pid'], f'{peer} PID changed since readiness')
                fresh_peer(pid, start, str(data[f'{peer}_start']), live[1])
                actual_argv[peer] = cmdline(pid)
                peers[peer] = {'pid': pid, 'start_ticks': start}
            engine, helper, server = (actual_argv[k] for k in ('engine', 'helper', 'server'))
            listener = self.listener_owned(peers['server']['pid'])
            require_live_lane(cfg, sup_argv, actual_argv, sockets, listener, bool(arm))
            lane_need(self.health(), 'selected HTTP owner did not answer loaded /health', bool(arm))
            need(hashlib.sha256(raw_config).hexdigest() == config_sha, 'live config digest mismatch')
            engine_log = arm.log if arm else Path(cfg['log'])
            need(Path(current['engine_stderr_log']).resolve() == engine_log and engine_log.is_file(), 'unowned engine log')
            proc = Path('/proc') / str(peers['engine']['pid'])
            need(digest(proc / 'exe') == engine_sha and digest(Path(cfg['exe'])) == engine_sha, 'live engine digest mismatch')
            need(digest(Path('/proc') / str(peers['helper']['pid']) / 'exe') == helper_sha, 'live helper digest mismatch')
            server_script = (Path(arm.launch['environment_set']['STRATA_PROD_WORK']) if arm else RUN / 'port0218-server') / 'serve/server.py'
            need(len(server) >= 2 and server[1] == str(server_script) and option_is(server, '--config', str(config)) and
                 option_is(server, '--engine', 'strata'), 'live server script/config/engine mismatch')
            need(engine[:2] == [cfg['exe'], '--serve'] and (not arm or engine == arm.argv), 'live engine argv mismatch')
            scripts = {'server': str(server_script), 'supervisor': str(ROOT / 'tools/mixed_gpu/pair_supervisor.py')}
            supervisor = {'pid': live[0], 'start_ticks': live[1]}
            files = process_file_identities(peers, supervisor, scripts)
            environment, features = {}, {}
            if arm:
                need(json.loads(arm.sidecar.read_text())['json_sha256'] == arm.source_sha, 'arm source sidecar mismatch')
                raw = (proc / 'environ').read_bytes()
                need(raw.endswith(b'\0'), 'cannot prove live environment')
                env = dict(os.fsdecode(v).split('=', 1) for v in raw[:-1].split(b'\0'))
                environment = {**arm.env, 'STRATA_START_RETRIES': START_RETRIES,
                               'STRATA_LOG_TOKENS': str(output / 'tokens.txt'), 'STRATA_PROD_CONFIG': str(config)}
                need(all(env.get(k) == v for k, v in environment.items()), 'live environment does not match arm')
                features = require_live_feature_env(arm_name(config), env)
            logs, started = {}, []
            for name, path, offset in (('engine', engine_log, self.engine_log_boundary),
                                        ('server', Path(current['engine_log']), 0),
                                        ('helper', Path(current['helper_log']), 0)):
                fd = Path('/proc') / str(peers[name]['pid']) / 'fd' / ('2' if name == 'engine' else '1')
                chunk, logs[name] = bound_log(path, fd, offset, self.engine_log_inode if name == 'engine' else None,
                                              self.prior_log_inodes, self.launch_started_at)
                logs[name].update(peers[name])
                if name == 'engine':
                    started = [ln for ln in chunk.replace(b'\0', b'').decode(errors='replace').splitlines()
                               if 'engine started:' in ln]
            need(len(started) == 1 and started[0].split('engine started:', 1)[1].split() == engine,
                 'fresh boot marker does not match live argv')
            need(ticks(live[0]) == live[1] and all(ticks(p['pid']) == p['start_ticks'] for p in peers.values()) and
                 json.loads(state_path.read_text()).get('generation') == current['generation'], 'process replaced during identity capture')
            identity = {'state': current, 'state_path': str(state_path), 'supervisor': supervisor, 'scripts': scripts, 'process_files': files,
                        'peers': peers, 'argv': engine, 'peer_argv': actual_argv, 'supervisor_argv': sup_argv,
                        'listener': listener, 'env': environment, 'engine_sha256': engine_sha,
                        'helper_sha256': helper_sha, 'config': str(config), 'config_sha256': config_sha,
                        'launcher_sha256': digest(launcher), 'port': 8009, 'sockets': list(sockets),
                        'boot_logs': logs, 'started_lines': started, 'live_feature_env': features}
            if arm:
                identity['source_config_sha256'] = arm.source_sha
                (output / 'records/boot_log_markers.txt').write_text('\n'.join(started) + '\n')
            write_json(output / ('arm-identity.json' if arm else 'restore-identity.json'), identity)
        except TrialSocketMismatch:
            raise
        except Exception as exc:
            raise RuntimeError(f'{refusal}: {exc}') from exc
        return identity

    def listener_owned(self, pid):
        listen = subprocess.run([self.ss, '-H', '-ltnp', 'sport = :8009'], check=True,
                                capture_output=True, text=True, timeout=5).stdout.splitlines()
        if (len(listen) == 1 and listen[0].split()[3:4] == ['127.0.0.1:8009'] and
                re.findall(r'pid=(\d+),', listen[0]) == [str(pid)]):
            return {'address': '127.0.0.1:8009', 'pid': pid, 'ss_row': listen[0]}
        return None

    def teardown(self, process, saved):
        data, live = owner(TRIAL_STATE, process.pid)
        peers = set()
        for row in (data, saved or {}):
            for name in ('engine', 'helper', 'server'):
                if row.get(name + '_pid') and row.get(name + '_start'):
                    peers.add((row[name + '_pid'], str(row[name + '_start'])))
        if live:
            self.end_supervisor(TRIAL_STATE, live)
        process.wait(timeout=5)
        self.quiet(self.before, peers)
        self.pending_arm = None

    def prepare_benchmark(self, arms, outputs):
        try:
            logs = ROOT / 'logs'
            need(logs.is_dir() and os.access(logs, os.R_OK | os.W_OK | os.X_OK), 'logs directory unavailable')
            probe_log_birth_time(logs)
            count = load_pack_counter(RUN / 'port0218-server')
            checked_counts = {}

            def preflight_count(payload):
                wire = canonical(payload)
                if wire not in checked_counts:
                    checked_counts[wire] = count(payload)
                return checked_counts[wire]

            self.recorders = {}
            for arm, output in zip(arms, outputs, strict=True):
                archived = prepare_archive(arm, output)
                smoke_archive(archived, preflight_count)
                self.recorders[output] = archived
            self.pack_count = lambda payload: checked_counts.get(canonical(payload))
        except Exception as exc:
            raise RuntimeError(f'REFUSE_BENCHMARK_INIT: {exc}') from exc

    def grade(self, arm, output, process, identity):
        archived = self.recorders[output]
        count = self.pack_count

        def check(pid, start, entering=False):
            if entering:
                need(not self.cancelled and not (self.out / 'STOP').exists(), 'operator cancellation')
            state = json.loads(TRIAL_STATE.read_text())
            need(process.poll() is None and state.get('supervisor_pid') == process.pid and
                 state.get('generation') == identity['state']['generation'] and state.get('engine_pid') == pid and
                 ticks(pid) == start and digest(arm.path) == arm.sha and
                 all(ticks(peer['pid']) == peer['start_ticks'] for peer in identity['peers'].values()),
                 'arm identity changed between legs')

        def send(wire_bytes):
            need(not self.cancelled and not (self.out / 'STOP').exists(),
                 'REFUSE_TRIAL_CANCELLED: operator cancellation before POST')
            return self.request(CHAT, wire_bytes, timeout=1800)

        def wire(body):
            try:
                return dispatch(body, speed=True, count=count, send=send)
            except Exception as exc:
                return None, None, str(exc), 0

        def health(seconds):
            until = time.monotonic() + seconds
            while time.monotonic() < until and not self.cancelled and not (self.out / 'STOP').exists():
                if self.health():
                    return True, 'ok'
                time.sleep(2)
            return False, 'deadline, cancellation or lost health'

        bind(archived, arm, output, identity, check, wire, health)

    def require_restore_owner(self, identity):
        pid = identity['peers']['server']['pid']
        need(bool(self.listener_owned(pid)) and
             process_file_identities(identity['peers'], identity['supervisor'], identity['scripts']) == identity['process_files'],
             'RESTORE_OWNER_CHANGED: restored listener or process file identity changed')

    def restore(self, before):
        # Never guess a PID or launch into an occupied lane. Hold for operator recovery
        # if ownership/restore cannot be proved.
        restored = None
        while restored is None:
            try:
                if not getattr(self, 'restore_process', None) and self.health():
                    _, live = owner(STATE)
                    if live and live[:2] == before['live'][:2]:
                        current = self.live_production(self.args)
                        if current['history'].startswith(before['history']):
                            raise OriginalStillServing('pre-stop production still serving; no replacement started')
                if not getattr(self, 'restore_process', None):
                    if self.cleanup_hold:
                        raise RuntimeError(self.cleanup_hold)
                    need(not getattr(self, 'restore_launch_attempted', False), 'restore invocation failed; no second launch')
                    if getattr(self, 'pending_arm', None):
                        process, saved = self.pending_arm
                        if process.poll() is None or saved is not None:
                            self.teardown(process, saved)
                        # A child that exited before publishing state cannot be signaled.
                        # The independent global quiet/port/socket check still must pass.
                    if self.cleanup_complete:
                        self.quiet(before)
                    self.apply_restore_disposition(before)
                    self.restore_process = self.launch(self.out / 'restore-launch.log')
                restored = self.ready(self.restore_process, time.monotonic() + 10, check_cancel=False, state_path=STATE)
                identity = self.identity(None, self.out, self.restore_process, restored)
                require_identity_receipt(self.out / 'restore-identity.json', identity, 'RESTORE')
                self.require_restore_owner(identity)
                need(self.health(), 'RESTORE_HEALTH_UNVERIFIED: expected loaded /health HTTP 200 before completion')
                history = HISTORY.read_bytes()
                prefix = before['history']
                delta = history[len(prefix):]
                need(history.startswith(prefix) and b' stopping: ' in delta and b' stopped: ' in delta, 'generation history lost or not advanced')
                write_json(self.out / 'restore-history.json', {'before_sha256': hashlib.sha256(prefix).hexdigest(),
                           'after_sha256': hashlib.sha256(history).hexdigest(), 'appended': delta.decode(),
                           'state_before': before['state'], 'state_after': restored})
            except OriginalStillServing:
                raise
            except Exception as exc:
                restored = None
                self.note(f'RECOVERY HOLD: {exc}; operator action may be required')
                time.sleep(5)
        need(not self.sent_restore_probe, 'second recovery completion refused')
        self.sent_restore_probe = True
        body = {'model': MODEL, 'messages': [{'role': 'user', 'content': 'Reply with one short sentence confirming service is ready.'}],
                'max_tokens': 64, 'temperature': 0.0, 'stream': False, 'chat_template_kwargs': {'enable_thinking': False}}
        code, response, error, seconds = self.request(CHAT, body, timeout=120)
        write_json(self.out / 'restore-completion.json', {'status': code, 'request': body, 'response': response,
                                                         'error': error, 'seconds': seconds,
                                                          'socket_disposition': self.restore_actions,
                                                          'authorization_sha256': self.restore_plan['authorization_sha256']})
        while not self.health():
            self.note('RECOVERY HOLD: service health lost after the only completion; operator action required')
            time.sleep(5)
        self.require_restore_owner(identity)
        need(code == 200 and isinstance(response, dict) and bool((response.get('choices') or [{}])[0]
             .get('message', {}).get('content', '').strip()), 'single restore completion did not succeed; health is up')
        self.note('Restore verified: health, preserved/advanced history, one completion receipt')


def read_arm_authorization(args):
    """Read the operator's arm authorization file. Nothing else releases a held arm."""
    code = 'REFUSE_RELEASE_NOT_AUTHORIZED'
    need(bool(getattr(args, 'arm_authorization', None)), f'{code}: --arm-authorization is required for 03/06/07')
    path = Path(args.arm_authorization)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            need(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o022,
                 f'{code}: authorization must be an owner-controlled regular file')
            raw = stream.read(131073)
    except OSError as exc:
        raise RuntimeError(f'{code}: cannot read arm authorization: {exc}') from exc
    need(len(raw) <= 131072, f'{code}: authorization exceeds 131072 bytes')
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise RuntimeError(f'{code}: arm authorization is not JSON: {exc}') from exc


def execute_window(host, args):
    host.args = args
    # A dependent arm must follow its predecessor in the submitted order. Refuse by name
    # before any output is reserved and before any stop, so no number is ever unattributable.
    require_arm_order(args)
    arms = host.preflight(args)
    # Held arms must be proved before any output is reserved and before any stop. A refusal
    # removes only that arm; the proven arms keep their admission.
    host.arm_admission, host.arm_refusals, host.arm_authorization = {}, [], None
    if any(arm_source(arm.path) == 'bindings' for arm in arms):
        # A missing or unusable authorization file refuses the held arms by name; it never
        # refuses the proven arms and never starts a stop by itself.
        try:
            host.arm_authorization = read_arm_authorization(args)
        except RuntimeError as exc:
            host.arm_authorization = {'error': str(exc)}
        admitted, refusals = admit_bound_arms(arms, host.arm_authorization, local_path(args.out))
        host.arm_admission, host.arm_refusals = admitted, refusals
        refused = {name for name, _ in refusals}
        arms = [arm for arm in arms if arm_name(arm.path) not in refused]
        need(bool(arms), 'REFUSE_ALL_REQUESTED_ARMS_HELD: ' +
             '; '.join(f'{name}: {detail}' for name, detail in refusals))
    # Reserve all output before the stop. Window callers serialize via a host-wide lock.
    reserve_output(host.out)
    (host.out / 'restore-launch.log').touch(exist_ok=False)
    arm_outputs = []
    bound_arms = []
    positions = {arm_name(local_path(p)): index for index, (p, _) in enumerate(args.arm, 1)}
    for position, arm in enumerate(arms, 1):
        index = positions.get(arm_name(arm.path), position)
        output = arm_output(host.out, index, arm.path)
        (output / 'records').mkdir(parents=True)
        (output / 'logs').mkdir()
        (output / 'logs/launcher.log').touch(exist_ok=False)
        (output / 'logs/engine.log').symlink_to(arm.log)
        trial_path = output / 'window-config.json'
        with trial_path.open('xb') as stream:
            stream.write(arm.trial_bytes)
        bound_arms.append(replace(arm, path=trial_path))
        (output / 'tokens.txt').touch(exist_ok=False)
        arm_outputs.append(output)
    host.trial_lane_absence()
    host.prepare_benchmark(bound_arms, arm_outputs)
    trial_absence = host.trial_lane_absence()
    before = host.live_production(args)
    host.before = before
    restore_plan = host.prepare_restore(args, before)
    with (host.out / 'production-history-before.log').open('xb') as stream:
        stream.write(before['history'])
    write_json(host.out / 'arm-admission.json', {'admitted': host.arm_admission,
               'refusals': [{'arm': name, 'reason': detail} for name, detail in host.arm_refusals],
               'release_flags_default_false': True,
               'authorization_supplied': bool(host.arm_authorization and 'error' not in host.arm_authorization)})
    write_json(host.out / 'pre-stop.json', {'state': before['state'], 'supervisor': before['live'], 'trial_absence': trial_absence,
               'restore_disposition': restore_plan,
               'history_sha256': hashlib.sha256(before['history']).hexdigest(),
               'arms': [{'source_config': str(a.path), 'source_sha256': a.source_sha,
                         'trial_config': str(b.path), 'trial_sha256': b.sha, 'engine_sha256': a.engine_sha}
                        for a, b in zip(arms, bound_arms)]})
    need(not host.cancelled and not (host.out / 'STOP').exists(), 'cancelled before stop')
    errors = []
    try:
        host.stop_once(before)
        host.apply_restore_disposition(before)
        for arm, output in zip(bound_arms, arm_outputs):
            need(not host.cancelled and not (host.out / 'STOP').exists(), 'operator cancellation before arm')
            process, data, arm_error = None, None, None
            try:
                host.note(f'Arm {output.name}: launch, prove identity, grade five legs')
                process = host.launch(output / 'logs/launcher.log', arm, output)
                host.pending_arm = (process, None)
                data = host.ready(process, time.monotonic() + 900)
                host.pending_arm = (process, data)
                identity = host.identity(arm, output, process, data)
                require_identity_receipt(output / 'arm-identity.json', identity, 'ARM')
                host.grade(arm, output, process, identity)
            except Exception as exc:
                arm_error = exc
            finally:
                if process is not None:
                    host.teardown(process, data)
            if arm_error:
                errors.append(f'{arm.path}: {arm_error}')
                host.note(f'Arm refused: {errors[-1]}')
                if not args.continue_on_arm_failure or process is None:
                    break
    except Exception as exc:
        errors.append(str(exc))
    finally:
        if host.stop_used:
            host.restore(before)
    write_json(host.out / 'window-result.json', {'errors': errors, 'restore_verified': host.stop_used,
               'arm_admission': host.arm_admission,
               'arm_refusals': [{'arm': name, 'reason': detail} for name, detail in host.arm_refusals]})
    return 1 if errors else 0


class OriginalStillServing(RuntimeError):
    pass


def request_timeout(*_):
    raise TimeoutError('HTTP request wall-clock deadline exceeded')


def plan(args):
    lines = ['PLAN ONLY — no health, process inspection, writes, or commands',
             f'Host: {args.host}; output: {local_path(args.out)}',
             f'Before stop: validate configs, sidecars, engine, launcher, restore material; require owned loaded HTTP 200 at {HEALTH}',
             f'  Expected live config: {local_path(args.expected_live_config)}',
             f'  Snapshot state/history: {STATE}; {HISTORY}',
             '  Trial sockets must be absent: ' + ', '.join(map(str, TRIAL_SOCKETS)),
             f'  Trial state/lock must be absent: {TRIAL_STATE}; {TRIAL_LOCK}',
             '  REFUSE_STALE_TRIAL_ARTIFACT lists any present paths before stop; operator archives identified stale artifacts.',
             '  Initialize archived recorder and CPU tokenizer; check all five requests without sending.',
             '  Require a fresh --window-id and one-use --restore-disposition with an operator HMAC for both live production socket paths.',
             f'Stop: same owner invokes {STOP} standalone once (state-file TERM within the script)',
             '  Verify 20s quiet: peer identities gone, port free, no surviving launcher, production drained',
             '  Production sockets: ' + ', '.join(map(str, SOCKETS)),
             f'  Require fresh post-stop quiet receipt: {local_path(args.out) / "preboot-quiet.json"}',
             '  After stop only: busy port or undrained production enters restore/recovery hold.',
             '  Apply and audit approved disposition only to identified drained residuals; verify both restore paths absent.',
             'No aggregate window deadline; each readiness check and request remains bounded.']
    for index, (p, sha) in enumerate(args.arm, 1):
        p = local_path(p)
        output = arm_output(local_path(args.out), index, p)
        name = p.name.removesuffix('.config.json')
        source = arm_source(p)
        admitted = source == 'arm_boot' and p == ARM_RECORDS / f'{name}.config.json'
        held = (source == 'bindings'
                and p == admission.arm_dir(arm_name(p)) / f'{name}.config.json')
        sidecar = (admission.arm_dir(arm_name(p)) / f'{arm_name(p)}.record.json' if held
                   else ARM_RECORDS / f'{name}.record.json')
        lines += [f'{index:02d} Arm: {p}',
                  f'  Sidecar: {sidecar}; expected engine SHA256: {sha}',
                  (f'  Isolated {TRIAL_LAUNCH}; STRATA_PROD_CONFIG={output / "window-config.json"}; STRATA_START_RETRIES=0' if admitted
                   else (f'  HELD BINDING: {admission.static_status(name)}' if held
                         else '  UNPROVEN_ARM_BOOT_BINDING')),
                  (f'  Require {output / "arm-identity.json"} before legs' if admitted
                   else ('  HOLD: needs a signed in-window qualification receipt and --arm-authorization'
                         if held else '  HOLD: no approved arm binding')),
                  '  Prove live config, executable, argv and environment before POST',
                  f'  {ARCHIVE} --out {output} {" ".join(ARCHIVED_ARGS)} (leg-only import; not CLI)',
                  '  Grade: ' + ', '.join(LEG_NAMES) + '; zero retries, no speed threshold; EOS and four memory fields',
                  f'  Teardown through {TRIAL_STATE}; verify peers gone, port/sockets drained, 20s quiet']
    lines += ['Ten-arm binding order (seven accepted bindings plus this package\'s 08/09/10 extension, release=false):']
    lines += [f'  {position:02d} {name}: {admission.static_status(name)}'
              for position, name in enumerate(admission.ORDER, 1)]
    lines += ['Contrasts (only these three are valid):',
              '  08 vs 01 isolates query swizzle: lane-cell is off in both, because unset means off on gfx906',
              '  09 vs 08 isolates reduce12: both have lane-cell off and swizzle on, and 09 adds reduce12',
              '  10 vs 01 isolates lane-cell: 10 sets lane-cell on and leaves swizzle unreachable',
              '  08 or 09 vs 10 is NOT a valid attribution: it moves lane-cell and swizzle together']
    lines += ['Arm failures: ' + ('continue only after verified teardown' if args.continue_on_arm_failure else 'stop window and restore'),
              f'Restore once: {LAUNCH} (default config {RESTORE_CONFIG}); HTTP 200, intact/newer history, exactly one POST to {CHAT}',
              f'  Save identity: {local_path(args.out) / "restore-identity.json"}; completion: {local_path(args.out) / "restore-completion.json"}']
    return '\n'.join(lines)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', action='append', nargs=2, metavar=('CONFIG', 'ENGINE_SHA256'), required=True)
    parser.add_argument('--host', required=True, help='exact nodename of the operator-approved production host')
    parser.add_argument('--expected-live-config', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--continue-on-arm-failure', action='store_true')
    parser.add_argument('--window-id', help='operator-issued 32-character lowercase hexadecimal window ID')
    parser.add_argument('--restore-disposition', type=Path, metavar='APPROVAL_JSON')
    parser.add_argument('--arm-authorization', type=Path, metavar='ARM_AUTHORIZATION_JSON',
                        help='operator release file for held arms 03/06/07; never supplied by this package')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if any(not re.fullmatch(r'[0-9a-f]{64}', sha) for _, sha in args.arm):
        parser.error('each engine SHA256 must be 64 lowercase hex characters')
    return args


def main(argv=None):
    args = parse(argv)
    if not args.execute:
        print(plan(args))
        return 0
    try:
        need(args.host == os.uname().nodename, 'wrong host: refusing execution')
        out = local_path(args.out)
        need(out.is_relative_to(RUN) and fresh_out(out) and out.parent.is_dir(),
             'output must be under run/ as either an absent directory or an existing directory holding only a qualification directory of signed arm receipts')
        lock_path = RUN / '.combined-window.lock'
        fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            host = Host(out)
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(sig, lambda *_: setattr(host, 'cancelled', True))
            try:
                return execute_window(host, args)
            finally:
                if hasattr(host, 'restore_pins'):
                    host.restore_pins.close()
    except Exception as exc:
        print(f'Window refused or failed: {exc}', file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
