"""Part 3E observed-identity recovery. No CLI and no stop, launch or network binding."""

import hashlib
import inspect
import json
import os
import re
import stat
from pathlib import Path
from types import ModuleType, SimpleNamespace

ROOT = Path('/mnt/srcds/Strata')
STATE = ROOT / 'run/prod-swift15-f16kv-mixed-supervisor.json'
LOCK = STATE.with_name('mixed-supervisor.lock')
PRODUCTION_SOCKETS = tuple(str(STATE.with_name(name)) for name in
                           ('prod-iq3xxs-ud-mixed.sock', 'prod-iq3xxs-ud-mixed2.sock'))
HISTORY_DIGEST_ENV = 'STRATA_EXPECTED_PRODUCTION_HISTORY_SHA256'
HISTORY_STATES = ('starting', 'monitoring', 'attached', 'stopping', 'recovering', 'stopped', 'failed', 'backoff')
SUPERVISOR = ROOT / 'tools/mixed_gpu/pair_supervisor.py'
ROLES = ('supervisor', 'launcher', 'helper', 'server', 'engine')
START_FIELDS = ('helper', 'server', 'engine')
MODEL = 'swift-1.5-ud-iq3xxs-managed'
SCHEMA = 'part3e-observed-identity-v1'
ASSET_ROLES = ('launcher', 'config', 'engine')
RETIRED_ENGINE_FINGERPRINT = 'c8f79187f3c986cb55d2c2833c4b6b4f4d0b77a43dcadbec4acdf643c1a5235e'
CONTINUITY_SHA256 = '78a02a90353d7cb12fa464710bfbd8a6b32b182919732bc36fe11977d4f0a6ab'
POLICED = frozenset('''STRATA_PROD_WORK STRATA_PROD_BIN STRATA_PROD_CONFIG
STRATA_LOG_TOKENS STRATA_DISK_BEST_TRACE STRATA_PREFILL_ATOMICS STRATA_IQ_MT_MIN
STRATA_POOL_SCAN_RESIST STRATA_LOGPOS STRATA_LOGPOS_TOPK STRATA_LOGPOS_EXTRA
STRATA_ATTN_PRE75 STRATA_ATTN_DAILY STRATA_ATTN_V3 STRATA_ATTN_MERGE_V2
STRATA_ATTN_LANECELL STRATA_GFX906_ATTN_QUERY_SWIZZLE STRATA_GFX906_ATTN_REDUCE12
STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE STRATA_GFX906_ATTN_REDUCE12_TRACE
STRATA_SELECT_SIMT STRATA_SELECT_OLD STRATA_SELECT_WMMA STRATA_SELECT_ALT_MIN_TOKENS
STRATA_PREFILL_CPU_SHARE STRATA_PREFILL_HELPER STRATA_VERIFY_PROFILE STRATA_LOOP_PLAN_AUDIT
STRATA_WINDOW_POPULATE STRATA_CLAIM_BATCH STRATA_LOOP_ALLOC_CD STRATA_PF_GEMM STRATA_WMMA_GEMM
STRATA_ROCBLAS_TUNING STRATA_ROCBLAS_VERBOSE HSA_OVERRIDE_GFX_VERSION LD_LIBRARY_PATH'''.split())
PREFIXES = ('STRATA_SELECT_', 'STRATA_ATTN_', 'STRATA_GFX906_ATTN_', 'STRATA_DF_',
            'STRATA_DFLASH_', 'STRATA_DUMP_', 'STRATA_WINDOW_')
CONFIG_KEYS = frozenset(('STRATA_PREFILL_CPU_SHARE', 'STRATA_PREFILL_HELPER'))
RUNTIME_KEYS = ('HOME', 'PATH', 'TERM', 'LC_ALL', 'LANG', 'LOGNAME', 'USER', 'TZ')
LAUNCH_KEYS = ('STRATA_AI_DIR', 'STRATA_ROCM_ROOT', 'STRATA_DFLASH2_DIR', 'STRATA_KSM',
               'STRATA_PROD_HELPER_FILL_MIB', 'STRATA_PROD_HELPER_SLOTS',
               'STRATA_PROD_HELPER_RESERVE_MIB', 'STRATA_RAM_BUDGET_MIB')


class Refusal(RuntimeError):
    def __init__(self, code, detail=''):
        self.code = code
        super().__init__(f'{code}: {detail}' if detail else code)


def policed(key):
    return key in POLICED or key.startswith(PREFIXES)


def library_set(raw):
    if raw is None:
        return frozenset()
    # An empty/relative entry searches relative to cwd; do not discard it.
    return frozenset(os.path.normpath(part or '.') for part in raw.split(os.pathsep))


def _literal(value):
    if not isinstance(value, str) or not os.path.isabs(value) or os.path.normpath(value) != value:
        raise Refusal('NON_LITERAL_PATH', 'absolute normalized path required')
    return Path(value)


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _file_id(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _read_file(path, *, proc_link=False, contents=False):
    try:
        if not proc_link and path.resolve(strict=True) != path:
            raise Refusal('ASSET_PATH_CHANGED', str(path))
        with path.open('rb') as stream:
            start = os.fstat(stream.fileno())
            if not stat.S_ISREG(start.st_mode):
                raise Refusal('ASSET_NOT_REGULAR', str(path))
            payload = stream.read() if contents else None
            digest = (hashlib.sha256(payload) if contents else hashlib.file_digest(stream, 'sha256')).hexdigest()
            if _file_id(start) != _file_id(os.fstat(stream.fileno())) or _file_id(start) != _file_id(path.stat()):
                raise Refusal('ASSET_CHANGED_DURING_READ', str(path))
        if not proc_link and path.resolve(strict=True) != path:
            raise Refusal('ASSET_PATH_CHANGED', str(path))
    except OSError as exc:
        raise Refusal('ASSET_UNREADABLE', str(path)) from exc
    return {'path': str(path), 'sha256': digest, 'size': start.st_size}, payload


def _tokens(raw):
    if not raw or not raw.endswith(b'\0'):
        raise ValueError('missing NUL terminator')
    return [os.fsdecode(item) for item in raw[:-1].split(b'\0')]


def _one(argv, option):
    values = _all(argv, option)
    if len(values) != 1:
        raise Refusal('CMDLINE_OPTION_MISSING_OR_AMBIGUOUS', option)
    return values[0]


def _all(argv, option):
    if argv and argv[-1] == option or any(x.startswith(option + '=') for x in argv):
        raise Refusal('CMDLINE_OPTION_MISSING_OR_AMBIGUOUS', option)
    return [argv[i + 1] for i, arg in enumerate(argv[:-1]) if arg == option]


class HostReads:
    """Linux file reads only. Tests point proc/state at an isolated project fixture."""

    def __init__(self, state=STATE, proc=Path('/proc'), supervisor=SUPERVISOR):
        self.state_path, self.proc, self.supervisor = state, proc, supervisor

    def history(self):
        try:
            if self.state_path != STATE or self.state_path.parent.resolve() != self.state_path.parent:
                raise Refusal('PRODUCTION_COORDINATES_INVALID')
            fd = os.open(self.state_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, 'rb') as stream:
                start = os.fstat(stream.fileno())
                if not stat.S_ISREG(start.st_mode):
                    raise OSError('not a regular state file')
                if start.st_nlink != 1:
                    raise Refusal('PRODUCTION_GENERATION_HISTORY_MISMATCH')
                raw = stream.read()
                if _file_id(start) != _file_id(os.fstat(stream.fileno())) or _file_id(start) != _file_id(self.state_path.lstat()):
                    raise Refusal('PRODUCTION_GENERATION_HISTORY_MISMATCH')
        except FileNotFoundError as exc:
            raise Refusal('PRODUCTION_GENERATION_HISTORY_MISSING') from exc
        except OSError as exc:
            raise Refusal('PRODUCTION_GENERATION_HISTORY_UNREADABLE') from exc
        try:
            value = json.loads(raw)
            if (type(value) is not dict or type(value.get('generation')) is not int or value['generation'] < 1
                    or value.get('state') not in HISTORY_STATES or not all(
                        type(value.get(key)) is int and value[key] > 0 for key in ('supervisor_pid', 'launcher_pid'))):
                raise ValueError('invalid generation history')
        except (ValueError, RecursionError) as exc:
            raise Refusal('PRODUCTION_GENERATION_HISTORY_INVALID') from exc
        return value, hashlib.sha256(raw).hexdigest()

    def state(self):
        return self.history()[0]

    def lock_identity(self):
        try:
            fd = os.open(LOCK, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            raise Refusal('PRODUCTION_LOCK_UNAVAILABLE') from exc
        try:
            held, current = os.fstat(fd), LOCK.lstat()
            key = (held.st_dev, held.st_ino)
            if not stat.S_ISREG(held.st_mode) or held.st_nlink != 1:
                raise Refusal('PRODUCTION_COORDINATES_INVALID')
            if (LOCK.parent.resolve() != LOCK.parent or not stat.S_ISREG(current.st_mode)
                    or current.st_nlink != 1 or key != (current.st_dev, current.st_ino)):
                raise Refusal('PRODUCTION_LOCK_IDENTITY_CHANGED')
            return list(key)
        except OSError as exc:
            raise Refusal('PRODUCTION_LOCK_IDENTITY_CHANGED') from exc
        finally:
            os.close(fd)

    def identity(self, pid):
        try:
            proc = self.proc / str(pid)
            boot = (self.proc / 'sys/kernel/random/boot_id').read_text().strip()
            raw = (proc / 'stat').read_bytes()
            left, sep, rest = raw.rpartition(b') ')
            fields = rest.split()
            if not boot or not sep or left.split(b' ', 1)[0] != str(pid).encode() or fields[0] in (b'Z', b'X'):
                raise ValueError('invalid process stat')
            exe = os.readlink(proc / 'exe')
            if exe.endswith(' (deleted)'):
                raise ValueError('deleted executable')
            _literal(exe)
            return {'pid': pid, 'start_ticks': int(fields[19]), 'ppid': int(fields[1]),
                    'boot_id': boot, 'exe': exe}
        except (OSError, ValueError, IndexError) as exc:
            raise Refusal('PROCESS_IDENTITY_UNAVAILABLE', str(pid)) from exc

    def snapshot(self, pid, role):
        before = self.identity(pid)
        proc = self.proc / str(pid)
        try:
            argv = _tokens((proc / 'cmdline').read_bytes())
            env = {}
            for item in _tokens((proc / 'environ').read_bytes()):
                key, sep, value = item.partition('=')
                if not sep or not key or key in env:
                    raise ValueError('ambiguous environment')
                env[key] = value
        except (OSError, ValueError) as exc:
            raise Refusal('PROCESS_SNAPSHOT_UNREADABLE', role) from exc
        result = {'before': before, 'cmdline': argv, 'environment': env,
                  'ld_library_path_raw': env.get('LD_LIBRARY_PATH')}
        if role == 'engine':
            try:
                asset, _ = _read_file(proc / 'exe', proc_link=True)
            except Refusal as exc:
                raise Refusal('MISSING_ENGINE_HASH', str(pid)) from exc
            result['engine'] = dict(asset, path=before['exe'])
        after = self.identity(pid)
        if before != after:
            raise Refusal('PROCESS_SNAPSHOT_DRIFT', role)
        result['after'] = after
        return result


def _scope(state):
    if state.get('state') != 'attached':
        raise Refusal('CAPTURE_NOT_ATTACHED')
    pids = {role: state.get(f'{role}_pid') for role in ROLES}
    if any(type(pid) is not int or pid < 1 for pid in pids.values()) or len(set(pids.values())) != len(ROLES):
        raise Refusal('SUPERVISOR_PIDS_MISSING')
    return {'generation': state['generation'], 'pids': pids,
            'starts': {role: str(state.get(f'{role}_start')) for role in START_FIELDS}}


def _same_scope(host, scope):
    try:
        now = _scope(host.state())
    except Refusal as exc:
        if exc.code.startswith('PRODUCTION_'):
            raise
        raise Refusal('CAPTURE_GENERATION_DRIFT', 'state no longer attached/usable; re-capture') from exc
    if now != scope:
        raise Refusal('CAPTURE_GENERATION_DRIFT', f"captured {scope['generation']}; stop/current {now['generation']}; re-capture")


def _read_bracket(host, scope, processes):
    _same_scope(host, scope)
    for role in ROLES:
        try:
            current = host.identity(scope['pids'][role])
        except Refusal as exc:
            _same_scope(host, scope)
            raise Refusal('CAPTURE_PROCESS_DRIFT', f'{role}; re-capture') from exc
        if current != processes[role]['after']:
            _same_scope(host, scope)
            raise Refusal('CAPTURE_PROCESS_DRIFT', f'{role}; re-capture')
    _same_scope(host, scope)


def _observe(host, health_once, socket_evidence):
    lock_identity = host.lock_identity()
    scope = _scope(host.state())
    try:
        peers = {r: host.snapshot(scope['pids'][r], r) for r in ROLES}
    except Refusal:
        _same_scope(host, scope)
        raise
    for role in START_FIELDS:
        if str(peers[role]['before']['start_ticks']) != scope['starts'][role]:
            raise Refusal('STATE_PROCESS_START_MISMATCH', role)
    for child, parent in (('launcher', 'supervisor'), ('helper', 'launcher'), ('server', 'launcher'), ('engine', 'server')):
        if peers[child]['before']['ppid'] != scope['pids'][parent]:
            raise Refusal('STATE_PROCESS_ANCESTRY_MISMATCH', child)
    sup, launcher, helper, server, engine = (peers[r]['cmdline'] for r in ROLES)
    if (str(host.supervisor) not in sup or _one(sup, '--state') != str(STATE)
            or _one(sup, '--lock') != str(LOCK)
            or _one(server, '--port') != '8009'):
        raise Refusal('WRONG_SUPERVISOR_OR_SERVER_CMDLINE')
    launcher_path = _literal(_one(sup, '--launcher'))
    config_path = _literal(_one(sup, '--config'))
    if launcher_path.as_posix() not in launcher or '--pair-child' not in launcher or _one(server, '--config') != str(config_path):
        raise Refusal('CAPTURE_CMDLINE_TUPLE_MISMATCH')
    engine_asset = peers['engine'].get('engine')
    if not isinstance(engine_asset, dict) or not _sha(engine_asset.get('sha256')):
        raise Refusal('MISSING_ENGINE_HASH')
    script = [x for x in server if x.endswith('/serve/server.py')]
    if len(script) != 1:
        raise Refusal('SERVER_SCRIPT_UNIDENTIFIED')
    sockets = _all(sup, '--socket')
    if tuple(sockets) != PRODUCTION_SOCKETS or sockets != [_one(helper, '--socket'), _one(helper, '--socket2')]:
        raise Refusal('CAPTURE_SOCKET_TUPLE_MISMATCH')
    for name in sockets:
        path = _literal(name)
        if path.parent.resolve() != path.parent:
            raise Refusal('PRODUCTION_COORDINATES_INVALID')
    try:
        launch_asset, _ = _read_file(launcher_path)
    except Refusal as exc:
        raise Refusal('LAUNCH_EVIDENCE_UNAVAILABLE', str(launcher_path)) from exc
    config_asset, config_bytes = _read_file(config_path, contents=True)
    _check_config(config_bytes, engine_asset, sockets)
    health, socket_status = _sample_health_and_sockets(health_once, socket_evidence, sockets)
    _read_bracket(host, scope, peers)
    _require_lock_identity(host, lock_identity)
    return {'schema': SCHEMA, 'scope': scope, 'processes': peers, 'lock_identity': lock_identity,
            'assets': {'launcher': launch_asset, 'config': config_asset, 'engine': engine_asset},
            'server_script': str(_literal(script[0])), 'model': health['model'], 'health': health,
            'sockets': sockets, 'socket_evidence': socket_status}


def _check_config(raw, engine, sockets):
    try:
        config = json.loads(raw)
        env = config.get('env') or {}
        if not isinstance(env, dict) or config.get('env_unset') is not None:
            raise ValueError('unsupported config environment')
        if (config['exe'] != engine['path'] or config.get('model_name') != MODEL or
                [config.get('expert_helper_socket'), config.get('expert_helper_socket2')] != sockets):
            raise Refusal('CONFIG_TUPLE_MISMATCH')
        return env
    except (ValueError, KeyError, AttributeError) as exc:
        raise Refusal('CONFIG_UNSUPPORTED_OR_INVALID') from exc


def _check_health(value):
    if (not isinstance(value, dict) or type(value.get('status')) is not int or value['status'] != 200
            or not isinstance(value.get('body'), str) or not value['body']):
        raise Refusal('MISSING_HEALTH_200')
    try:
        body = json.loads(value['body'])
        if body.get('status') != 'ok' or body.get('service') != 'strata' or body.get('loaded') is not True:
            raise ValueError('service is not loaded')
    except (ValueError, AttributeError) as exc:
        raise Refusal('MISSING_HEALTH_200', 'missing loaded Strata health body') from exc
    if body.get('model') != MODEL or value.get('model') != body['model']:
        raise Refusal('RESTORE_MODEL_MISMATCH', MODEL)


def _check_sockets(paths, observed):
    for path in paths:
        item = observed.get(path) if isinstance(observed, dict) else None
        if not isinstance(item, dict) or item.get('exists') is not True or item.get('accepts') is not True:
            raise Refusal('MISSING_RESTORE_SOCKET', path)


def _sample_health_and_sockets(health_once, socket_evidence, paths):
    try:
        health = health_once()
    except Refusal:
        raise
    except Exception as exc:
        raise Refusal('MISSING_HEALTH_200', type(exc).__name__) from exc
    _check_health(health)
    sockets = {}
    for path in paths:
        try:
            sockets[path] = socket_evidence(path)
        except Refusal:
            raise
        except Exception as exc:
            raise Refusal('MISSING_RESTORE_SOCKET', path) from exc
    _check_sockets(paths, sockets)
    return health, sockets


def _write_private(path, value):
    raw = json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True).encode() + b'\n'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    directory = os.open(path.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return hashlib.sha256(raw).hexdigest()


def capture(path, *, host, health_once, socket_evidence):
    """Fresh named evidence; caller must provide a private literal directory."""
    if (path.suffix != '.json' or path.parent.resolve(strict=True) != path.parent
            or path.parent.stat().st_uid != os.geteuid() or path.parent.stat().st_mode & 0o077
            or os.path.lexists(path)):
        raise Refusal('CAPTURE_RECORD_NOT_FRESH_PRIVATE', str(path))
    value = _observe(host, health_once, socket_evidence)
    return _write_private(path, value)


def load_capture(path, receipt):
    asset, raw = _read_file(path, contents=True)
    if asset['sha256'] != receipt:
        raise Refusal('CAPTURE_RECORD_CHANGED', str(path))
    try:
        record = json.loads(raw)
        _validate_record(record)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise Refusal('INVALID_CAPTURE_RECORD') from exc
    return record


def _validate_record(record):
    peers = record.get('processes')
    for role in ROLES:
        p = peers.get(role) if isinstance(peers, dict) else None
        if (not isinstance(p, dict) or not p.get('before') or p.get('before') != p.get('after')
                or not p.get('cmdline') or not isinstance(p.get('environment'), dict) or not p['environment']
                or 'ld_library_path_raw' not in p or p['ld_library_path_raw'] != p['environment'].get('LD_LIBRARY_PATH')):
            raise Refusal('MISSING_PROCESS_SNAPSHOT', role)
    assets = record.get('assets')
    if not isinstance(assets, dict):
        raise Refusal('INVALID_CAPTURE_RECORD')
    for role, code in (('launcher', 'LAUNCH_EVIDENCE_UNAVAILABLE'), ('config', 'INVALID_CAPTURE_RECORD')):
        asset = assets.get(role)
        if (not isinstance(asset, dict) or not _sha(asset.get('sha256'))
                or type(asset.get('size')) is not int or asset['size'] <= 0):
            raise Refusal(code, role)
        _literal(asset.get('path'))
    if set(assets) != set(ASSET_ROLES):
        raise Refusal('INVALID_CAPTURE_RECORD')
    engine = assets.get('engine')
    if not isinstance(engine, dict) or not _sha(engine.get('sha256')):
        raise Refusal('MISSING_ENGINE_HASH')
    if (record.get('schema') != SCHEMA or type(engine.get('size')) is not int or engine['size'] <= 0
            or engine != peers['engine'].get('engine')):
        raise Refusal('INVALID_CAPTURE_RECORD')
    _check_health(record.get('health'))
    paths = record.get('sockets')
    if not isinstance(paths, list) or len(paths) != 2 or len(set(paths)) != 2:
        raise Refusal('MISSING_RESTORE_SOCKET', 'capture socket pair incomplete')
    _check_sockets(paths, record.get('socket_evidence'))


def _check_engine_eligibility(digest):
    if hashlib.sha256(digest.encode('ascii')).hexdigest() == RETIRED_ENGINE_FINGERPRINT:
        raise Refusal('RETIRED_ENGINE_NOT_APPROVABLE')


def _validate_approval(approval):
    if approval is None:
        raise Refusal('APPROVED_TUPLE_REQUIRED')
    if type(approval) is not dict or set(approval) != set(ASSET_ROLES):
        raise Refusal('APPROVED_TUPLE_INVALID', 'launcher, config and engine required')
    verified = {}
    for role in ASSET_ROLES:
        asset = approval[role]
        if type(asset) is not dict or set(asset) != {'path', 'sha256'} or not _sha(asset['sha256']):
            raise Refusal('APPROVED_TUPLE_INVALID', role)
        try:
            path = _literal(asset['path'])
        except Refusal as exc:
            raise Refusal('APPROVED_TUPLE_INVALID', role) from exc
        verified[role] = {'path': str(path), 'sha256': asset['sha256']}
    _check_engine_eligibility(verified['engine']['sha256'])
    return verified


def _require_approved_match(record, approved):
    observed = {role: {key: record['assets'][role][key] for key in ('path', 'sha256')} for role in ASSET_ROLES}
    _check_engine_eligibility(observed['engine']['sha256'])
    if observed != approved:
        raise Refusal('OBSERVED_TUPLE_DIFFERS_FROM_APPROVAL',
                      ', '.join(role for role in ASSET_ROLES if observed[role] != approved[role]))


def _check_assets(record):
    for role, expected in record['assets'].items():
        asset, raw = _read_file(_literal(expected['path']), contents=(role == 'config'))
        if asset != expected:
            raise Refusal('RESTORE_ASSET_PATH_OR_HASH_CHANGED', f'{role}: expected {expected}; found {asset}')
        if role == 'config':
            config = _check_config(raw, record['assets']['engine'], record['sockets'])
    return config


def _check_generation_source(host):
    asset, _ = _read_file(host.supervisor)
    if asset['sha256'] != CONTINUITY_SHA256:
        raise Refusal('GENERATION_CONTINUITY_UNAVAILABLE', str(host.supervisor))


def validate_clean_environment(env):
    bad = sorted(key for key in env if policed(key))
    if bad:
        raise Refusal('POLICED_KEY_IN_RESTORE_ENVIRONMENT', ', '.join(bad))


def restore_environment(record, config):
    old = record['processes']['supervisor']['environment']
    base = {key: old[key] for key in RUNTIME_KEYS + LAUNCH_KEYS if key in old}
    if not base.get('PATH') or not base.get('HOME'):
        raise Refusal('RESTORE_RUNTIME_ENVIRONMENT_MISSING')
    validate_clean_environment(base)
    # These are observed coordinates, not caller shell overrides.
    engine = _literal(record['assets']['engine']['path'])
    script = _literal(record['server_script'])
    observed = {'STRATA_PROD_BIN': str(engine.parents[1]),
                'STRATA_PROD_CONFIG': record['assets']['config']['path'],
                'STRATA_PROD_WORK': str(script.parents[1])}
    for key in ('STRATA_PROD_TREE',):
        if key in old and old[key] != str(ROOT):
            raise Refusal('UNSUPPORTED_CAPTURED_LAUNCH_ROOT', key)
    engine_env = record['processes']['engine']['environment']
    for key in sorted(engine_env.keys() | config.keys()):
        if key.startswith(('STRATA_DF_', 'STRATA_DFLASH_')) and key in config and engine_env.get(key) == str(config[key]):
            continue
        if not policed(key) or key in observed or key in ('LD_LIBRARY_PATH', 'HSA_OVERRIDE_GFX_VERSION'):
            continue
        if key in CONFIG_KEYS and key in config and engine_env.get(key) == str(config[key]):
            continue
        raise Refusal('POLICED_KEY_IN_RESTORE_ENVIRONMENT', key)
    if engine_env.get('HSA_OVERRIDE_GFX_VERSION') != '9.0.6':
        raise Refusal('CAPTURE_HSA_OVERRIDE_MISMATCH')
    engine_libs = library_set(engine_env.get('LD_LIBRARY_PATH'))
    server_libs = library_set(record['processes']['server']['ld_library_path_raw'])
    if not engine_libs or engine_libs != server_libs or any(not os.path.isabs(p) for p in engine_libs):
        raise Refusal('CAPTURE_LIBRARY_PATH_MISMATCH')
    return {**base, **observed}


def _require_lock_identity(host, expected):
    if host.lock_identity() != expected:
        raise Refusal('PRODUCTION_LOCK_IDENTITY_CHANGED')


def stop_fence(host, record):
    _require_lock_identity(host, record['lock_identity'])
    _read_bracket(host, record['scope'], record['processes'])
    _require_lock_identity(host, record['lock_identity'])


def _restore_verify(captured, current, probes, launched_pid):
    live_sha = current['assets']['engine'].get('sha256')
    if not _sha(live_sha):
        raise Refusal('MISSING_ENGINE_HASH')
    if live_sha != captured['assets']['engine']['sha256']:
        raise Refusal('RESTORED_ENGINE_HASH_MISMATCH', f"expected {captured['assets']['engine']['sha256']}; found {live_sha}")
    for role in captured['assets']:
        if captured['assets'][role] != current['assets'][role]:
            raise Refusal('RESTORED_TUPLE_PATH_OR_HASH_MISMATCH', role)
    if (current['scope']['generation'] <= captured['scope']['generation'] or
            current['scope']['pids']['supervisor'] != launched_pid or
            current['processes']['supervisor']['before'] == captured['processes']['supervisor']['before']):
        raise Refusal('RESTORE_GENERATION_NOT_ADVANCED_OR_NOT_OWNED')
    if (current['sockets'] != captured['sockets'] or current['server_script'] != captured['server_script']):
        raise Refusal('RESTORED_TUPLE_PATH_OR_HASH_MISMATCH', 'server or sockets')
    if not isinstance(probes, list) or len(probes) != 5:
        raise Refusal('MISSING_HEALTH_200', 'five ordered probes required')
    for index, probe in enumerate(probes):
        if not isinstance(probe, dict) or type(probe.get('i')) is not int or probe['i'] != index:
            raise Refusal('MISSING_HEALTH_200', 'out-of-order probe')
        _check_health(probe)
    for role in ('server', 'engine'):
        if library_set(current['processes'][role]['ld_library_path_raw']) != library_set(captured['processes'][role]['ld_library_path_raw']):
            raise Refusal('RESTORE_LIBRARY_PATH_MISMATCH', role)


def _require_callback(name, callback, /, *args, **kwargs):
    try:
        if not callable(callback):
            raise TypeError('not callable')
        inspect.signature(callback).bind(*args, **kwargs)
    except (TypeError, ValueError) as exc:
        raise Refusal('PRESTOP_CALLBACK_INVALID', name) from exc


def run_window(*, record_dir, name, host, guard, stop_captured=None, stop=None, quiet=None,
               workload=None, launch=None, health_once=None, health_probe=None,
               socket_evidence=None, delay=None, approval=None):
    """Use owner-approved bindings with the unchanged one-shot recovery guard.

    The adapter checks and records the fence before handing off to stop_captured.
    The owner must serialize the lane and bind a stop targeting the passed identities.
    Signature checks do not verify a callback's implementation or grant authority.
    health_probe samples a new generation after launch; health_once checks the current one.
    """
    approved = _validate_approval(approval)
    _require_callback('stop_captured', stop_captured, scope=None, identities=None)
    _require_callback('stop', stop)
    _require_callback('quiet', quiet)
    _require_callback('workload', workload, None)
    _require_callback('launch', launch, (), env={})
    _require_callback('health_once', health_once)
    _require_callback('health_probe', health_probe, timeout=300, supervisor_pid=1)
    _require_callback('socket_evidence', socket_evidence, '')
    _require_callback('delay', delay, 30)
    guard_run = getattr(guard, 'run_with_stop_recovery', None)
    _require_callback('guard', guard_run, standalone_stop=None, independent_quiet=None,
                      invoke_runner=None, checked_restore=None)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name):
        raise Refusal('CAPTURE_NAME_INVALID')
    path = record_dir / (name + '.capture.json')
    result_path = record_dir / (name + '.restore.json')
    fence_path = record_dir / (name + '.prestop.json')
    if os.path.lexists(result_path):
        raise Refusal('RESTORE_RECORD_NOT_FRESH')
    if os.path.lexists(fence_path):
        raise Refusal('PRESTOP_RECEIPT_NOT_FRESH')
    receipt = capture(path, host=host, health_once=health_once, socket_evidence=socket_evidence)
    record = load_capture(path, receipt)
    _require_approved_match(record, approved)
    _check_generation_source(host)
    restore_environment(record, _check_assets(record))
    stop_entered = False
    stopped_digest = None

    def standalone_stop():
        nonlocal stop_entered, stopped_digest
        record = load_capture(path, receipt)
        _check_generation_source(host)
        _require_approved_match(record, approved)
        restore_environment(record, _check_assets(record))
        stop_fence(host, record)
        health, sockets = _sample_health_and_sockets(health_once, socket_evidence, record['sockets'])
        _check_generation_source(host)
        _check_assets(record)
        stop_fence(host, record)
        identities = {r: record['processes'][r]['after'] for r in ROLES}
        try:
            _write_private(fence_path, {'status': 'checks_passed', 'capture': path.name,
                           'capture_sha256': receipt, 'scope': record['scope'],
                           'identities': identities, 'health': health, 'socket_evidence': sockets})
        except (OSError, TypeError, ValueError) as exc:
            raise Refusal('PRESTOP_RECEIPT_WRITE_FAILED', str(fence_path)) from exc
        _check_generation_source(host)
        _check_assets(record)
        stop_fence(host, record)
        stop_entered = True
        outcome = stop_captured(scope=record['scope'], identities=identities)
        stopped_digest = _fence_stopped(host, record)
        return outcome

    def restore():
        if not stop_entered:
            return  # Guard invokes recovery on pre-stop refusal too; no boot or second stop.
        evidence = {'capture': path.name, 'capture_sha256': receipt, 'status': 'failed'}
        try:
            record = load_capture(path, receipt)
            acknowledged = _fence_stopped(host, record)
            if stopped_digest is not None and stopped_digest != acknowledged:
                raise Refusal('PRODUCTION_GENERATION_HISTORY_MISMATCH')
            evidence['drain_attempts'] = attempts = []
            for i in range(2):
                if i:
                    delay(30)
                code = stop()
                drained = type(code) is int and code == 0 and quiet() is True
                attempts.append({'attempt': i, 'stop_exit_code': code, 'drain': drained})
                if drained:
                    break
            if not drained:
                raise Refusal('RESTORE_DRAIN_FAILED')
            if _fence_stopped(host, record) != acknowledged:
                raise Refusal('PRODUCTION_GENERATION_HISTORY_MISMATCH')
            _check_generation_source(host)
            config = _check_assets(record)
            env = restore_environment(record, config)
            if _fence_stopped(host, record) != acknowledged:
                raise Refusal('PRODUCTION_GENERATION_HISTORY_MISMATCH')
            env[HISTORY_DIGEST_ENV] = acknowledged
            launched_pid = launch((record['assets']['launcher']['path'], '--recover'), env=env)
            if type(launched_pid) is not int or launched_pid <= 0:
                raise Refusal('RESTORE_LAUNCH_PID_MISSING')
            probes = evidence['health_probes'] = []
            scope = None
            for i in range(5):
                if i:
                    delay(30)
                    _same_scope(host, scope)
                probe = health_probe(timeout=300, supervisor_pid=launched_pid)
                _check_health(probe)
                if i == 0:
                    scope = _scope(host.state())
                    if scope['generation'] <= record['scope']['generation'] or scope['pids']['supervisor'] != launched_pid:
                        raise Refusal('RESTORE_GENERATION_NOT_ADVANCED_OR_NOT_OWNED')
                _same_scope(host, scope)
                probes.append(dict(probe, i=i))
                evidence['scope'] = scope
            current = _observe(host, lambda: probes[-1], socket_evidence)
            if current['scope'] != scope:
                raise Refusal('RESTORE_GENERATION_DRIFT')
            _restore_verify(record, current, probes, launched_pid)
            restore_environment(current, _check_assets(current))
            evidence.update(status='verified', observed_assets=current['assets'], scope=scope,
                            health=current['health'], socket_evidence=current['socket_evidence'],
                            ld_library_path_raw={r: current['processes'][r]['ld_library_path_raw']
                                                 for r in ('server', 'engine')})
        except Refusal as exc:
            evidence['refusal'] = exc.code
            raise
        except (Exception, SystemExit, KeyboardInterrupt) as exc:
            evidence['error_type'] = type(exc).__name__
            raise
        finally:
            _write_private(result_path, evidence)

    return guard_run(standalone_stop=standalone_stop, independent_quiet=quiet,
                     invoke_runner=workload, checked_restore=restore)


def _fence_stopped(host, record):
    _require_lock_identity(host, record['lock_identity'])
    state, digest = host.history()
    _require_lock_identity(host, record['lock_identity'])
    if (state['generation'] != record['scope']['generation'] or state.get('state') != 'stopped'
            or any(state.get(f'{r}_pid') != record['scope']['pids'][r] for r in ROLES)
            or any(str(state.get(f'{r}_start')) != record['scope']['starts'][r] for r in START_FIELDS)):
        raise Refusal('CAPTURE_GENERATION_DRIFT', f"captured {record['scope']['generation']}; stop {state['generation']}; re-capture")
    return digest


FIVE_LEG_SOURCE = ROOT / 'run/pp-opt-warm-temp0-20261214/window3/part3e_registry_draft_20261217/draft_runner.py'
FIVE_LEG_SOURCE_SHA256 = '622828926362fdbf7fb8141ec01444deadc339275dccc62a01580b41f331b699'
FIVE_LEG_VARIANTS = frozenset(('fastest_looped_speed', 'part3e_swizzle',
                              'part3e_swizzle_reduce12', 'part3e_lanecell'))


def _restricted_five_leg_code():
    asset, source = _read_file(FIVE_LEG_SOURCE, contents=True)
    if asset['sha256'] != FIVE_LEG_SOURCE_SHA256:
        raise Refusal('FIVE_LEG_SOURCE_NOT_APPROVED')
    lines = source.splitlines(keepends=True)
    cuts = ((b'LAUNCHER = ', b'STOP_ALL = '),
            (b'PROD_ENGINE = ', b'ROCBLAS = '),
            (b'def restore(', b'def staged_binary_pin_problems('),
            (b'def main(', None))
    for start, end in cuts:
        starts = [i for i, line in enumerate(lines) if line.startswith(start)]
        ends = [i for i, line in enumerate(lines) if line.startswith(end)] if end else [len(lines)]
        if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
            raise Refusal('FIVE_LEG_SOURCE_LAYOUT_INVALID')
        lines[starts[0]:ends[0]] = [b'\n'] * (ends[0] - starts[0])
    return compile(b''.join(lines), str(FIVE_LEG_SOURCE), 'exec')


def _standalone_restore_forbidden(*args, **kwargs):
    raise Refusal('FIVE_LEG_STANDALONE_RESTORE_FORBIDDEN')


def _load_five_leg_runner(code, checked_restore):
    runner = ModuleType('_approved_five_leg_workload')
    runner.__file__ = code.co_filename
    exec(code, vars(runner))

    def recovered_summary(record):
        record.pop('restore_ok', None)
        try:
            checked_restore()
        except Refusal as exc:
            record['status'] = 'restore_refused'
            record['restore'] = {'status': 'restore_refused', 'failed_check': exc.code}
            raise
        except (Exception, SystemExit, KeyboardInterrupt) as exc:
            record['status'] = 'restore_error'
            record['restore'] = {'status': 'restore_error', 'error_type': type(exc).__name__}
            raise
        record['restore_ok'] = True

    runner.restore = runner.restore_after_drain = _standalone_restore_forbidden
    runner.restore_with_summary = recovered_summary
    return runner


def _trial_isolation(*, trial_state_path, trial_lock, trial_socket_pair):
    if trial_state_path is None or trial_lock is None or trial_socket_pair is None:
        raise Refusal('TRIAL_ISOLATION_REQUIRED')
    if type(trial_socket_pair) not in (tuple, list) or len(trial_socket_pair) != 2:
        raise Refusal('TRIAL_ISOLATION_INVALID', 'trial_socket_pair')
    values = (trial_state_path, trial_lock, *trial_socket_pair)
    if any(not isinstance(v, (str, Path)) for v in values):
        raise Refusal('TRIAL_ISOLATION_INVALID')
    paths = tuple(Path(v) for v in values)
    trial = ROOT / 'run'
    expected = (trial / 'trial-spill40-supervisor.json', trial / 'trial-spill40-supervisor.lock',
                trial / 'trial-spill40.sock', trial / 'trial-spill40-2.sock')
    try:
        aliased = any(str(path) != str(value) or path.resolve() != path or (
            path.exists() and path.stat().st_nlink != 1) for path, value in zip(paths, values))
    except (OSError, RuntimeError) as exc:
        raise Refusal('TRIAL_ISOLATION_INVALID') from exc
    if paths != expected or aliased:
        raise Refusal('TRIAL_ISOLATION_INVALID', 'trial_state_path, trial_lock, trial_socket_pair')
    return dict(trial_state_path=str(paths[0]), trial_lock=str(paths[1]),
                trial_socket_pair=tuple(str(path) for path in paths[2:]))


def five_leg_workload(*, command, output, variant, route=None, trial_state_path=None, trial_lock=None,
                      trial_socket_pair=None, trial_boot=None):
    """Build the five-leg draft callback; the controls block is a separate route."""
    if route == 'controls_only':
        raise Refusal('FIVE_LEG_CONTROLS_ROUTE_FORBIDDEN')
    if route != 'five_leg_draft':
        raise Refusal('FIVE_LEG_ROUTE_NOT_APPROVED')
    if command == 'restore':
        raise Refusal('FIVE_LEG_STANDALONE_RESTORE_FORBIDDEN')
    if command != 'run' or type(variant) is not str or variant not in FIVE_LEG_VARIANTS:
        raise Refusal('FIVE_LEG_INVOCATION_NOT_APPROVED')
    output = _literal(str(output))
    if not output.is_relative_to(ROOT) or re.fullmatch(r'/[A-Za-z0-9_./-]+', str(output)) is None:
        raise Refusal('FIVE_LEG_OUTPUT_PATH_INVALID')
    if output.resolve() != output or os.path.lexists(output):
        raise Refusal('FIVE_LEG_OUTPUT_NOT_FRESH')
    trial_inputs = dict(trial_state_path=trial_state_path, trial_lock=trial_lock, trial_socket_pair=trial_socket_pair)
    isolation = _trial_isolation(**trial_inputs)
    _require_callback('trial_boot', trial_boot, config=None, env={}, log_path=None, **isolation)
    code = _restricted_five_leg_code()

    def bound_trial_boot(*, config, env, log_path):
        if _trial_isolation(**isolation) != isolation:
            raise Refusal('TRIAL_ISOLATION_INVALID')
        try:
            _, raw = _read_file(config, contents=True)
            cfg = json.loads(raw)
        except (Refusal, ValueError, RecursionError) as exc:
            raise Refusal('TRIAL_CONFIG_SOCKET_PAIR_MISMATCH') from exc
        if not isinstance(cfg, dict) or tuple(cfg.get(key) for key in
                ('expert_helper_socket', 'expert_helper_socket2')) != isolation['trial_socket_pair']:
            raise Refusal('TRIAL_CONFIG_SOCKET_PAIR_MISMATCH')
        return trial_boot(config=config, env=env, log_path=log_path, **isolation)

    def workload(checked_restore):
        if output.resolve() != output or os.path.lexists(output):
            raise Refusal('FIVE_LEG_OUTPUT_NOT_FRESH')
        runner = _load_five_leg_runner(code, checked_restore)
        if not runner.uses_speed_route(variant):
            raise Refusal('FIVE_LEG_INVOCATION_NOT_APPROVED')
        runner.OUT = output
        runner.TRIAL_BOOT = bound_trial_boot
        runner.TRIAL_SOCKET_PAIR = isolation['trial_socket_pair']
        args = SimpleNamespace(variants=variant, drafting='on', lost_reruns=0)
        runner.prepare(args)
        return runner.run_ladder(args)

    return workload
