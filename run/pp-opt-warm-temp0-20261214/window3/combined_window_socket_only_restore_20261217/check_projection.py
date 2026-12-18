import ast
import json
import re
import shlex
from copy import deepcopy
from pathlib import Path, PurePosixPath
from stat import S_IFSOCK, S_ISSOCK
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROD = '/mnt/srcds/Strata'
LBASE = 'launch-prod-fastest-on-record-6e2b48f4-9d16742d'
CBASE = 'prod-config-fastest-on-record-6e2b48f4-9d16742d'
L0, L1 = f'{PROD}/{LBASE}.sh', f'{PROD}/{LBASE}-socket-restore.sh'
C0, C1 = f'{PROD}/{CBASE}.json', f'{PROD}/{CBASE}-socket-restore.json'
KEYS = ('expert_helper_socket', 'expert_helper_socket2')
OLD = tuple(f'{PROD}/run/prod-iq3xxs-ud-mixed{s}.sock' for s in ('', '2'))
NEW = ('/run/strata-restore-20261217/primary.sock', '/run/strata-restore-20261217/prompt.sock')


def exactly_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def selected(path, names, **namespace):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    nodes = [n for n in tree.body if getattr(n, 'name', None) in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def command(text, prefix, sockets, launcher_path, config_path):
    line, = (x.strip() for x in text.replace('\\\n', '').splitlines() if x.lstrip().startswith(prefix))
    line = line.split('>>', 1)[0].split(';;', 1)[0]
    return expand(line, sockets, launcher_path, config_path)


def expand(line, sockets, launcher_path, config_path):
    values = {'ROOT': PROD, 'WORK': PROD + '/run/port0218-server', 'PY': PROD + '/.venv/bin/python',
              'SOCKET': sockets[0], 'SOCKET2': sockets[1], 'CONFIG': config_path, '0': launcher_path,
              'HELPER': PROD + '/run/candidate-pin-20261201-upstream-ports/rpcw-cuda/strata-expert-helper'}
    defaults = {'STRATA_AI_DIR', 'STRATA_PROD_HELPER_SLOTS', 'STRATA_PROD_HELPER_RESERVE_MIB',
                'STRATA_PROD_HELPER_FILL_MIB', 'STRATA_ROCM_ROOT'}
    def default(match):
        assert match[1] in defaults
        return match[2]
    line = line.replace('"${helper_env[@]}"', 'FIXTURE_HELPER_ENV')
    line = re.sub(r'\$\{([A-Z_]+):-([^}]+)\}', default, line)
    return shlex.split(re.sub(r'\$([A-Z_0-9]+)', lambda m: values[m[1]], line))


def expect_refusal(check, cfg, supervisor, argv, listener, expected):
    try:
        check(cfg, supervisor, argv, NEW, listener, False)
    except RuntimeError as exc:
        assert str(exc) == expected, str(exc)
    else:
        raise AssertionError(f'accepted: {expected}')


base_l = (ROOT / (LBASE + '.sh')).read_bytes()
proj_l = (HERE / (LBASE + '-socket-restore.sh.projection')).read_bytes()
base_c = (ROOT / (CBASE + '.json')).read_bytes()
proj_c = (HERE / (CBASE + '-socket-restore.json.projection')).read_bytes()
old_cfg = next(x for x in base_l.splitlines() if x.startswith(b'CONFIG='))
assert old_cfg.startswith(b'CONFIG=${STRATA_PROD_CONFIG:-"$ROOT/' + (CBASE + '.json').encode() + b'"}')
expected_l = exactly_once(base_l, old_cfg, f'CONFIG="$ROOT/{Path(C1).name}"'.encode())
expected_c = base_c
for var, old, new in zip(('SOCKET', 'SOCKET2'), OLD, NEW):
    expected_l = exactly_once(expected_l, f'{var}="$ROOT{old[len(PROD):]}"'.encode(),
                              f'{var}="{new}"'.encode())
    expected_c = exactly_once(expected_c, json.dumps(old).encode(), json.dumps(new).encode())
assert (proj_l, proj_c) == (expected_l, expected_c)
assert not (HERE / (LBASE + '-socket-restore.sh.projection')).stat().st_mode & 0o111
base, candidate = map(json.loads, (base_c, proj_c))
assert tuple(base[k] for k in KEYS) == OLD and tuple(candidate[k] for k in KEYS) == NEW
assert candidate == {**base, **dict(zip(KEYS, NEW))}
assert candidate['model_name'] == 'swift-1.5-ud-iq3xxs-managed'
assert candidate['cwd'] == PROD + '/v0215'
assert all(x not in proj_l and x not in proj_c for x in [b'prod-iq3xxs-ud-mixed.sock', b'prod-iq3xxs-ud-mixed2.sock'])
assert len(set(OLD + NEW)) == 4
assert all(PurePosixPath(p).parent == PurePosixPath('/run/strata-restore-20261217') and str(PurePosixPath(p)) == p
           and 1 < len(p.encode('ascii')) <= 107 for p in NEW)
print(f'PASS exact byte edits: launcher 3 lines; config 2 values; new socket lengths {tuple(len(x) for x in NEW)} bytes')

server = ROOT / 'run/port0218-server/serve/server.py'
engine_delta = selected(server, {'expert_helper_args'})['expert_helper_args']
assert 'args += expert_helper_args(cfg, args)' in server.read_text()
assert not set(('--expert-helper-socket', '--expert-helper-socket2')) & set(base['args'])
runner = HERE.parent / 'combined_window_runner_20261217/window_runner.py'
check = selected(runner, {'require_live_lane', 'lane_need', 'TrialSocketMismatch', 'option_is'})['require_live_lane']
roles = ('supervisor', 'helper', 'server')
prefixes = ('exec "$PY" "$ROOT/tools/mixed_gpu/pair_supervisor.py" run', 'env -i "${helper_env[@]}"', 'env -u CUDA_VISIBLE_DEVICES')

def mock_processes(cfg, raw, pair, launcher, config):
    text = raw.decode()
    assert "ss -H -ltn 'sport = :8009'" in text
    assert '[[ ! -e "$SOCKET" && ! -L "$SOCKET" ]]' in text
    assert '[[ ! -e "$SOCKET2" && ! -L "$SOCKET2" ]]' in text
    assert text.count('[[ -S "$SOCKET" && -S "$SOCKET2" ]]') == 2
    commands = {r: command(text, p, pair, launcher, config) for r, p in zip(roles, prefixes)}
    commands['engine'] = [cfg['exe'], '--serve', *cfg['args'], *engine_delta(cfg, cfg['args'])]
    commands['supervised child'] = ['nice', '-n', '1', 'bash', launcher, '--pair-child']
    return commands


original = mock_processes(base, base_l, OLD, L0, C0)
projected = mock_processes(candidate, proj_l, NEW, L1, C1)
expected = {'supervisor': (L0, C0, *OLD), 'helper': OLD, 'server': (C0,), 'engine': OLD, 'supervised child': (L0,)}
replacements = dict(zip((L0, C0, *OLD), (L1, C1, *NEW)))
for role, argv in original.items():
    assert tuple(arg for arg in argv if arg in replacements) == expected[role], (role, argv)
    assert projected[role] == [replacements.get(arg, arg) for arg in argv], role
assert engine_delta(candidate, candidate['args']) == [
    '--expert-helper-socket', NEW[0], '--expert-helper-socket2', NEW[1], '--expert-helper-timeout-ms', '10000']
check(base, original['supervisor'], original, OLD, True, False)
check(candidate, projected['supervisor'], projected, NEW, True, False)
for index, (old, new) in enumerate(zip(OLD, NEW), 1):
    for role in ('supervisor', 'helper', 'engine'):
        mismatch = deepcopy(projected)
        mismatch[role][mismatch[role].index(new)] = old
        expect_refusal(check, candidate, mismatch['supervisor'], mismatch, True, f'live {role} socket {index}')
    bad_cfg = {**candidate, KEYS[index - 1]: old}
    expect_refusal(check, bad_cfg, projected['supervisor'], projected, True, f'live config socket {index}')
expect_refusal(check, candidate, projected['supervisor'], projected, False, 'live HTTP listener/owner')
print('PASS mocked argv delta: supervisor 4, helper 2, server 1, engine 2, supervised child 1; 9 lane refusals')


class MockPath:
    def __init__(self, name, node_map, touches):
        self.name, self.node_map, self.touches = name, node_map, touches

    def lstat(self):
        self.touches.append(('lstat', self.name))
        if self.name not in self.node_map:
            raise FileNotFoundError(self.name)
        return SimpleNamespace(st_mode=S_IFSOCK, st_uid=1000, st_dev=1, st_ino=self.node_map[self.name])

    def unlink(self):
        self.touches.append(('unlink', self.name))
        del self.node_map[self.name]


supervisor = ROOT / 'tools/mixed_gpu/pair_supervisor.py'
source = supervisor.read_text()
assert '"bash", str(args.launcher), "--pair-child"' in source
assert 'for path in args.socket:' in source and 'if path.exists() or path.is_symlink():' in source
assert source.count('capture_sockets(args.socket, owned)') == 2
assert source.count('release_sockets(owned)') == 1
assert 'if len(args.socket) > 1:\n                                    attached &= helper_second_channel' in source
cleanup = selected(supervisor, {'socket_token', 'capture_sockets', 'release_sockets'}, Path=MockPath,
                   stat=SimpleNamespace(S_ISSOCK=S_ISSOCK), os=SimpleNamespace(getuid=lambda: 1000))
node_map = dict(zip(OLD + NEW, range(1, 5)))
touches, owned = [], {}
options = projected['supervisor']
paths = [MockPath(options[i+1], node_map, touches) for i, flag in enumerate(options[:-1]) if flag == '--socket']
cleanup['capture_sockets'](paths, owned)
cleanup['release_sockets'](owned)
assert node_map == dict(zip(OLD, (1, 2)))
assert touches == [('lstat', p) for p in NEW] + [(op, p) for p in NEW for op in ('lstat', 'unlink')]
print('PASS mocked supervisor cleanup: only new names observed/unlinked; legacy nodes untouched')

for suffix in ('.shared-settings.json', '.tool-media'):
    assert PurePosixPath(C0).with_suffix(suffix) != PurePosixPath(C1).with_suffix(suffix)
assert 'svc.config_path = a.config' in server.read_text()
assert 'svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"' in server.read_text()
assert 'hub.media_dir = Path(a.config).with_suffix(".tool-media")' in server.read_text()
print('HOLD non-socket config-path effects: Settings target, shared settings, conditional tool media; no sidecar changes staged')