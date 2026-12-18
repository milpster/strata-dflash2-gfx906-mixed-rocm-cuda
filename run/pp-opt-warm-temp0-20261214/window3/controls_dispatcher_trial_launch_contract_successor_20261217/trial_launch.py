"""Exact launch contract for the controls trial; no host transport is installed."""

import hashlib
import json
from pathlib import Path

ROOT = Path('/mnt/srcds/Strata')
WORK = ROOT / 'v0215'
PYTHON = '/home/srcds/.pyenv/versions/3.11.9/bin/python3.11'
PYTHON_SHA = 'b28c7031b2009806b48f0463e7a367f1246f7ba9a99a399810c2ee03842e2871'
SERVER = WORK / 'serve/server.py'
SERVER_SHA = 'b6463e7b99a0d74cb5bee783e41e401bb5728abccf8870fea13f5c44951c1182'
TRIAL_PATHS = {'expert_helper_socket': 'run/trial-spill40.sock',
               'expert_helper_socket2': 'run/trial-spill40-2.sock',
               'trial_state_path': 'run/trial-spill40-supervisor.json',
               'trial_lock_path': 'run/trial-spill40.lock'}
OTHER_LOCK = 'trial-spill40-supervisor.lock'
ENTRY_POINT = 'controls_trial_single_generation'
ROUTE = 'http://127.0.0.1:8009/v1/chat/completions'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(path):
    path = Path(path)
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError(f'noncanonical launch path: {path}')
    try:
        info = path.stat()
    except FileNotFoundError:
        pass
    else:
        if not path.is_dir() and info.st_nlink != 1:
            raise ValueError(f'aliased launch path: {path}')
    return str(path)


def effective_config(config):
    if Path(str(config.get('trial_lock_path'))).name == OTHER_LOCK:
        raise ValueError('TRIAL_ROUTE_CONFUSION: trial-spill40-supervisor.lock belongs to restore v3 five-leg')
    if (any(config.get(k) != v for k, v in TRIAL_PATHS.items())
            or config.get('host') != '127.0.0.1' or type(config.get('port')) is not int
            or config['port'] != 8009 or config.get('server_args') != ['--port', '8009']
            or config.get('cwd') != str(WORK)):
        raise ValueError('wrong controls trial path or loopback route')
    return {**config, **{key: canonical(ROOT / value) for key, value in TRIAL_PATHS.items()}}


def plan(entry, adir, raw, dispatch, contract, wrapper):
    if digest(raw) != entry['config']['sha256']:
        raise ValueError('wrong verified trial config digest')
    config = effective_config(json.loads(raw))
    path = canonical(adir / 'window-config.json')
    socket1, socket2, state, lock = (config[key] for key in TRIAL_PATHS)
    helper = entry['helper']
    return {
        'arm': entry['id'], 'entry_point': ENTRY_POINT, 'source_config_sha256': digest(raw),
        'config_path': path, 'effective_config_sha256': digest(json.dumps(config, indent=1).encode()),
        'launcher': dispatch, 'supervisor': contract, 'server_wrapper': wrapper,
        'server_source': {'path': str(SERVER), 'sha256': SERVER_SHA},
        'python': {'path': PYTHON, 'sha256': PYTHON_SHA},
        'helper': helper.copy(), 'engine': {'path': entry['exe'], 'sha256': entry['sha256']},
        'generation_limit': 1, 'state': state, 'lock': lock, 'sockets': [socket1, socket2], 'route': ROUTE,
        'helper_exec': {
            'argv': [helper['path'], '--pack', '/mnt/srcds/ai/iq3xxs-ud', '--experts',
                     '../Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf', '--device', '0', '--slots',
                     str(config['expert_helper_slots']), '--reserve-mib', '0', '--timeout', '63115200000',
                     '--begin-timeout', '63115200000', '--socket', socket1, '--fill-mib', '7500',
                     '--socket2', socket2],
            'cwd': str(ROOT), 'env': {'STRATA_HELPER_REPLY_TIMEOUT_MS': '600000', 'PATH': '/usr/bin:/bin',
                                     'HOME': '/home/srcds', 'TERM': 'dumb'}},
        'server_exec': {
            'argv': [PYTHON, '-I', '-B', wrapper['path'], str(SERVER), SERVER_SHA, '--engine', 'strata',
                     '--config', path, '--host', '127.0.0.1', *config['server_args']],
            'cwd': str(WORK), 'env': {'PATH': '/usr/bin:/bin', 'HOME': '/home/srcds', 'TERM': 'dumb',
                                     'HSA_OVERRIDE_GFX_VERSION': '9.0.6', 'GPU_MAX_ALLOC_PERCENT': '100',
                                     'STRATA_ENGINE_READY_S': '2400',
                                     'LD_LIBRARY_PATH': '/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib'}},
    }


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def require_plan(expected, observed):
    if type(observed) is dict:
        refuse_other_route(observed.get('entry_point'))
        if Path(str(observed.get('lock'))).name == OTHER_LOCK:
            raise ValueError('TRIAL_ROUTE_CONFUSION: trial-spill40-supervisor.lock belongs to restore v3 five-leg')
    if type(observed) is not dict or encode(observed) != expected:
        raise ValueError('captured trial launch plan differs from the pinned plan')


def refuse_other_route(*values):
    for value in values:
        name = value if isinstance(value, str) else getattr(value, '__name__', '')
        if name.rsplit('.', 1)[-1] == 'five_leg_workload':
            raise ValueError('TRIAL_ROUTE_CONFUSION: five_leg_workload belongs to restore v3 five-leg')


def check_boundary(sealed, observed, read_pin):
    require_plan(sealed, observed)
    current = json.loads(sealed)
    for key in ('launcher', 'supervisor', 'server_wrapper', 'server_source', 'python', 'helper', 'engine'):
        ref = current[key]
        read_pin(Path(ref['path']), ref['sha256'])
    for path in (current['state'], current['lock'], *current['sockets'], current['config_path']):
        canonical(path)
    return current


class TrialBoot:
    """Single-use capability, issued by the dispatcher, never by a runner mutation."""

    def __init__(self, sealed, launch, observe, close, read_pin):
        self.sealed, self.launch, self.observe, self.close = sealed, launch, observe, close
        self.read_pin = read_pin
        self.attempted, self.crossed_boundary = False, False
        self.handle, self.proof, self.closed = None, None, False

    def boot(self, *, deadline):
        if self.attempted or self.closed:
            raise ValueError('trial boot capability already consumed')
        plan = check_boundary(self.sealed, json.loads(self.sealed), self.read_pin)
        self.read_pin(Path(plan['config_path']), plan['effective_config_sha256'])
        self.attempted = True
        boundary = []

        def before_exec(actual):
            if boundary or self.closed:
                raise ValueError('trial execution boundary cannot be replayed')
            check_boundary(self.sealed, actual, self.read_pin)
            self.read_pin(Path(plan['config_path']), plan['effective_config_sha256'])
            boundary.append(True)
            self.crossed_boundary = True

        result = self.launch(plan, before_exec=before_exec, deadline=deadline, capture_only=False)
        if type(result) is not dict or set(result) != {'handle', 'identity', 'captured_plan'}:
            raise ValueError('trial launch did not return a generation handle and captured plan')
        handle = result['handle']
        if not isinstance(handle, str) or not handle:
            raise ValueError('missing trial generation handle')
        self.handle = handle
        if boundary != [True]:
            raise ValueError('trial launch bypassed the execution boundary')
        require_plan(self.sealed, result['captured_plan'])
        identity = result['identity']
        self.proof = self.ownership(identity['engine'], deadline=deadline)
        return identity

    def ownership(self, engine, *, deadline):
        plan = json.loads(self.sealed)
        for path in (plan['state'], plan['lock'], *plan['sockets'], plan['config_path']):
            canonical(path)
        evidence = self.observe(self.handle, plan, deadline=deadline)
        if type(evidence) is not dict or set(evidence) != {'handle', 'generation', 'plan_sha256', 'supervisor',
                'helper', 'server', 'engine', 'state', 'lock', 'sockets', 'listeners'}:
            raise ValueError('trial ownership evidence incomplete')
        if (evidence['handle'] != self.handle or type(evidence['generation']) is not int
                or evidence['generation'] != 1 or evidence['plan_sha256'] != digest(self.sealed)):
            raise ValueError('trial generation or plan changed')
        procs = [evidence[k] for k in ('supervisor', 'helper', 'server', 'engine')]
        if not all(token(p) for p in procs) or len({p[0] for p in procs}) != 4:
            raise ValueError('missing or ambiguous trial process identities')
        sup, helper, server, owned_engine = procs
        if (owned_engine != [engine['pid'], engine['stat_start_ticks']]
                or not resource(evidence['state'], plan['state'], sup)
                or not resource(evidence['lock'], plan['lock'], sup)
                or type(evidence['sockets']) is not list or len(evidence['sockets']) != 2
                or not all(resource(item, path, helper) for path, item in zip(plan['sockets'], evidence['sockets']))
                or evidence['listeners'] != [{'host': '127.0.0.1', 'port': 8009, 'process': server}]):
            raise ValueError('trial state, lock, socket or listener ownership did not verify')
        nodes = [evidence['state']['node'], evidence['lock']['node'], *(x['node'] for x in evidence['sockets'])]
        if len({tuple(n) for n in nodes}) != 4:
            raise ValueError('trial resources alias each other')
        current = encode(evidence)
        if self.proof is not None and current != self.proof:
            raise ValueError('trial generation ownership changed')
        return current

    def teardown(self, *, deadline):
        if self.closed:
            raise ValueError('trial capability already closed')
        self.closed = True
        if not self.crossed_boundary and self.handle:
            raise ValueError('unfenced trial generation; no trial signal permitted')
        if not self.crossed_boundary:
            return {'not_launched': True}
        if not self.handle:
            raise ValueError('no owned generation handle; no trial signal permitted')
        proof = json.loads(self.proof) if self.proof else None
        plan = json.loads(self.sealed)
        result = self.close(self.handle, plan, proof, deadline=deadline)
        expected = {'handle': self.handle, 'plan_sha256': digest(self.sealed), 'generation': 1,
                    'processes_absent': True, 'state_stopped': True, 'lock_released': True,
                    'sockets_absent': plan['sockets'], 'listener_absent': True}
        if type(result) is not dict or encode(result) != encode(expected):
            raise ValueError('trial generation teardown did not verify')
        return result


def token(value):
    return type(value) is list and len(value) == 2 and all(type(x) is int and x > 0 for x in value)


def resource(value, path, owner):
    return (type(value) is dict and set(value) == {'path', 'owner', 'node'} and value['path'] == path
            and value['owner'] == owner and token(value['node']))
