"""Shared static facts for the held-arm qualification harness. Offline imports only; no live access."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

sys.dont_write_bytecode = True

HARNESS = Path(__file__).resolve().parent
WINDOW = HARNESS.parent
ROOT = WINDOW.parents[2]
RUN = ROOT / 'run'
FROZEN = WINDOW / 'combined_window_nine_arm_integrated_20261218'
if str(FROZEN) not in sys.path:
    sys.path.insert(0, str(FROZEN))
import admission
import window_runner

ROLES = ('03', '06', '07', '08', '09', '10')
ARM_NAMES = {
    '03': '03_down_projection_default_control',
    '06': '06_down_projection_table_on',
    '07': '07_wave64',
    '08': '08_query_swizzle',
    '09': '09_query_swizzle_reduce12',
    '10': '10_lane_cell_on',
}
DEFAULT_QUAL_WINDOW = WINDOW / 'held_arm_qualification_20261220'
DEFAULT_GRADED_WINDOW = WINDOW / 'graded_ten_arm_window_20261220'
DEFAULT_QUAL_ID = '20261220a1b2c3d4e5f60718293a4b5c'
DEFAULT_GRADED_ID = '20261220f1e2d3c4b5a69788796a5b4d'
KEY_FILE = RUN / 'window3_operator_hmac_key_20261219.hex'
COMMITMENT = Path('/etc/strata/production-window-hmac.sha256')
PROBE_SPEC = WINDOW / 'part3d_tuned_engagement_probe_plan_20261217/TUNED_ENGAGEMENT_PROBE_SPEC.txt'
PROBE_SPEC_SHA = 'fd4facccc3a0677838c6601a0a3606e6880be948a846d40f7fbcd101a82a79a3'
ADDENDUM = WINDOW / 'part3d_tuner_reviewed_20261217/VERBOSE_ENGAGEMENT_ADDENDUM.txt'
ADDENDUM_SHA = '283b6962a777ff7a5d5c7bad82654c04037cc411203459980efe1904211ef039'
TABLE = Path('/mnt/srcds/Strata/tuning/gfx906-down-dense-v1.txt')
GATE_RUNBOOK = WINDOW / 'wave64_device_gate_plan_revision2_20261217/WAVE64_DEVICE_GATE_RUNBOOK.txt'
GATE_RUNBOOK_SHA = '70d52bb392d977addfa7f93283b2d6a596ea6a5ee6710c1b037ba043911a978c'
OFF_BIN = WINDOW / 'arm07_checked_diagnostic_probe_20261220/control/iq_parity'
ON_BIN = WINDOW / 'arm07_checked_diagnostic_probe_20261220/candidate/iq_parity'
OFF_SHA = '29278a3ac1fa106a49dcf2e327963a9cd6856ccaef77d5633578943d93bd3d93'
OFF_BYTES = 11447728
ON_SHA = 'c732c60f3469104d246ba9428c061fb234305ce59687d1e1b117ba146ffc43e8'
ON_BYTES = 11512160
OFF_HIP_Q2 = WINDOW / 'arm07_checked_diagnostic_probe_20261220/control/hip_q2_zero'
ON_HIP_Q2 = WINDOW / 'arm07_checked_diagnostic_probe_20261220/candidate/hip_q2_zero'
OFF_HIP_Q2_SHA = '7e29ea2c4f13f0b3e430f0e533396c752d8573ba48dca8fba76c315c9555a9ef'
OFF_HIP_Q2_BYTES = 5951880
ON_HIP_Q2_SHA = '563263c4a72d48ff616c79fdfc0d0fdeccfac7b46c3fc4da11e68dee35556f0b'
ON_HIP_Q2_BYTES = 6020392
PAYLOAD_SHA = '1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581'
FROZEN_MANIFEST_SHA = '3aa6215b06a4b6a01136370e12bf5ba49dade2507fcb5fc48040aa4e5f8bcc79'
FROZEN_ENTRY_COUNT = 37
SEVEN_BINDINGS = WINDOW / 'combined_window_seven_arm_bindings_20261217'
SEVEN_MANIFEST_SHA = '76a6971075758b8cc3cec56ab9a88bc1d8f4f7966973b6ce5e218db3ff46f7bd'
SEVEN_ENTRY_COUNT = 21
EXTENSION_BINDINGS = FROZEN / 'query_swizzle_extension_bindings_20261218'
EXTENSION_MANIFEST_SHA = '1b865d28a9d9bd254b3e78742078580c5d926c63eb4584fdd6191e86b29d5109'
EXTENSION_ENTRY_COUNT = 10
WAVE64_CONTROL = WINDOW / 'wave64_pairs_off_control_20261218'
WAVE64_MANIFEST_SHA = '428af4d2fc82284c88f06b9c98cc9651ed8da67276055545f4ca43fab96d55a4'
WAVE64_ENTRY_COUNT = 1
FROZEN_HELPERS = ('leg_only.py', 'prompt_identity.py', 'stop_supervisor.py')
FROZEN_PINS = {
    'admission.py': '22e5cb62545da600c0f074203164cd7eebaf1e2564ec987e70a5836eae07be5f',
    'window_runner.py': '7bbd78160c2b9ef38af1edc1d8a19ae6c2ca9708a723513877b910c4259b2884',
    'leg_only.py': 'b18e547a0343657531db6989167ae2e5d19425c2707fbd63bc134a1d4279f8ee',
    'prompt_identity.py': 'd14c121b87f3f0056ef76ecb05f5898beee17edaf7394dd72067c77b917ad54e',
    'stop_supervisor.py': '4d21021eb4ee40a71a1554a947d62f26646d8b9c86ae6087c41d96a70fddf46a',
    'trial-launcher.sh': '49182bd4a6c2b7d82fbfdf9656533f53b31a5c553ddc4c05acd773e21aa29e32',
}
PROBE_TOKENS = 65
EXPECTED_OFF_WORDS = 4
OFF_WORDS = ('dequant_flat_kernel', 'dequant_gu_kernel')
ON_WORDS = ('dequant_flat_pairs_kernel', 'dequant_gu_pairs_kernel')
SWIZZLE_ARMS = ('08', '09')


class HarnessRefusal(RuntimeError):
    pass


def need(ok, code, detail):
    if not ok:
        raise HarnessRefusal(f'{code}: {detail}')


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                       allow_nan=False) + '\n').encode('ascii')


def sha_obj(value):
    return sha_bytes(canonical(value))


def write_json(path, value, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def read_owner_json(path, limit=131072):
    path = Path(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            need(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o022,
                 'REFUSE_OWNER_FILE', f'not an owner-controlled regular file: {path}')
            raw = stream.read(limit + 1)
    except OSError as exc:
        raise HarnessRefusal(f'REFUSE_OWNER_FILE: cannot read {path}: {exc}') from exc
    need(len(raw) <= limit, 'REFUSE_OWNER_FILE', f'file too large: {path}')
    try:
        return json.loads(raw), raw
    except ValueError as exc:
        raise HarnessRefusal(f'REFUSE_OWNER_FILE: invalid JSON in {path}: {exc}') from exc


def load_operator_key(env_name='STRATA_QUALIFICATION_KEY_HEX', key_file=KEY_FILE):
    value = os.environ.get(env_name, '')
    if not value:
        path = Path(key_file)
        try:
            info = path.lstat()
            need(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode), 'REFUSE_QUALIFICATION_UNSIGNED',
                 'on-disk key must be a regular non-symlink file')
            need(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) & 0o077 == 0,
                 'REFUSE_QUALIFICATION_UNSIGNED', 'on-disk key must be owner-only (0600)')
            value = path.read_text().strip()
        except OSError as exc:
            raise HarnessRefusal(f'REFUSE_QUALIFICATION_UNSIGNED: key unavailable: {exc}') from exc
    need(re.fullmatch(r'[0-9a-f]{64}', value) is not None, 'REFUSE_QUALIFICATION_UNSIGNED',
         'operator key must be 64 lowercase hex characters')
    return value


def verify_key_commitment(secret, commitment_path=None):
    path = Path(commitment_path or COMMITMENT)
    need(re.fullmatch(r'[0-9a-f]{64}', secret or '') is not None, 'REFUSE_QUALIFICATION_UNSIGNED',
         'no usable operator key')
    try:
        commitment = admission.key_commitment(path)
    except admission.Refusal as exc:
        raise HarnessRefusal(str(exc)) from exc
    need(sha_bytes(bytes.fromhex(secret)) == commitment, 'REFUSE_QUALIFICATION_UNSIGNED',
         'operator key does not match the root-owned commitment')
    return commitment


def verify_manifest_entries(directory, manifest_sha, entry_count, label):
    directory = Path(directory)
    need(directory.is_dir() and not directory.is_symlink(), 'REFUSE_PACKAGE_DRIFT',
         f'missing frozen package directory: {directory}')
    manifest = directory / 'SHA256SUMS'
    try:
        need(manifest.is_file() and not manifest.is_symlink(), 'REFUSE_PACKAGE_DRIFT',
             f'missing frozen manifest: {manifest}')
        raw = manifest.read_bytes()
    except OSError as exc:
        raise HarnessRefusal(f'REFUSE_PACKAGE_DRIFT: cannot read frozen manifest: {exc}') from exc
    need(sha_bytes(raw) == manifest_sha, 'REFUSE_PACKAGE_DRIFT',
         f'{label} manifest digest differs from the accepted package')
    lines = raw.decode('ascii').splitlines()
    need(len(lines) == entry_count, 'REFUSE_PACKAGE_DRIFT',
         f'{label} manifest entry count differs: {len(lines)}')
    rows = {}
    for line in lines:
        need('  ' in line, 'REFUSE_PACKAGE_DRIFT', f'unusable frozen manifest line: {line!r}')
        digest, name = line.split('  ', 1)
        need(re.fullmatch(r'[0-9a-f]{64}', digest) is not None, 'REFUSE_PACKAGE_DRIFT',
             f'invalid frozen manifest digest: {line!r}')
        relative = Path(name)
        need(name and not relative.is_absolute() and '..' not in relative.parts and name not in rows,
             'REFUSE_PACKAGE_DRIFT', f'unusable frozen manifest name: {name!r}')
        entry = directory / relative
        try:
            need(entry.is_file() and not entry.is_symlink() and entry.resolve().is_relative_to(directory.resolve()),
                 'REFUSE_PACKAGE_DRIFT', f'frozen manifest entry is not a regular package file: {name}')
            body = entry.read_bytes()
        except OSError as exc:
            raise HarnessRefusal(f'REFUSE_PACKAGE_DRIFT: cannot read frozen manifest entry {name}: {exc}') from exc
        need(sha_bytes(body) == digest, 'REFUSE_PACKAGE_DRIFT',
             f'{label} file digest mismatch: {name}')
        rows[name] = {'sha256': digest, 'bytes': len(body)}
    return rows


def verify_frozen_manifest(directory=None):
    rows = verify_manifest_entries(Path(directory or FROZEN), FROZEN_MANIFEST_SHA, FROZEN_ENTRY_COUNT,
                                   'ten-arm package')
    for name in FROZEN_HELPERS:
        need(name in rows, 'REFUSE_PACKAGE_DRIFT', f'frozen helper module missing from manifest: {name}')
    for name, digest in FROZEN_PINS.items():
        need(rows.get(name, {}).get('sha256') == digest, 'REFUSE_PACKAGE_DRIFT',
             f'frozen pinned file differs: {name}')
    return rows


def verify_all_frozen_manifests():
    ten = verify_frozen_manifest()
    verify_manifest_entries(SEVEN_BINDINGS, SEVEN_MANIFEST_SHA, SEVEN_ENTRY_COUNT, 'seven-arm bindings')
    verify_manifest_entries(EXTENSION_BINDINGS, EXTENSION_MANIFEST_SHA, EXTENSION_ENTRY_COUNT,
                            'swizzle extension bindings')
    verify_manifest_entries(WAVE64_CONTROL, WAVE64_MANIFEST_SHA, WAVE64_ENTRY_COUNT,
                            'wave64 pairs-OFF control')
    return ten


def verify_frozen_packages():
    verify_all_frozen_manifests()
    try:
        admission.verify_bindings()
        admission.verify_matrix()
        admission.verify_extension()
    except admission.Refusal as exc:
        raise HarnessRefusal(str(exc)) from exc
    try:
        need(TABLE.is_file() and not TABLE.is_symlink(), 'REFUSE_PACKAGE_DRIFT',
             f'missing pinned tuning table: {TABLE}')
        need(sha_file(TABLE) == admission.TABLE_SHA and TABLE.stat().st_size == admission.TABLE_BYTES,
             'REFUSE_PACKAGE_DRIFT', 'tuning table pin differs')
    except OSError as exc:
        raise HarnessRefusal(f'REFUSE_PACKAGE_DRIFT: cannot read tuning table: {exc}') from exc
    need(sha_file(window_runner.TRIAL_LAUNCH) == admission.LAUNCHER_SHA, 'REFUSE_PACKAGE_DRIFT',
         'frozen trial launcher pin differs')
    for label, path, digest, size in (('probe spec', PROBE_SPEC, PROBE_SPEC_SHA, None),
                                       ('verbose addendum', ADDENDUM, ADDENDUM_SHA, None),
                                       ('gate runbook', GATE_RUNBOOK, GATE_RUNBOOK_SHA, None),
                                       ('off iq_parity', OFF_BIN, OFF_SHA, OFF_BYTES),
                                       ('on iq_parity', ON_BIN, ON_SHA, ON_BYTES),
                                       ('off hip_q2_zero', OFF_HIP_Q2, OFF_HIP_Q2_SHA, OFF_HIP_Q2_BYTES),
                                       ('on hip_q2_zero', ON_HIP_Q2, ON_HIP_Q2_SHA, ON_HIP_Q2_BYTES)):
        try:
            need(path.is_file() and not path.is_symlink(), 'REFUSE_PACKAGE_DRIFT',
                 f'missing pinned {label}: {path}')
            actual = sha_file(path)
            actual_size = path.stat().st_size
        except OSError as exc:
            raise HarnessRefusal(f'REFUSE_PACKAGE_DRIFT: cannot read pinned {label}: {exc}') from exc
        need(actual == digest, 'REFUSE_PACKAGE_DRIFT', f'{label} digest differs: {path}')
        if size is not None:
            need(actual_size == size, 'REFUSE_PACKAGE_DRIFT',
                 f'{label} byte size differs: {path}')
    need(admission.WORKLOAD.get('messages_sha256') == PAYLOAD_SHA, 'REFUSE_PACKAGE_DRIFT',
         'frozen workload payload pin differs')
    return True


def arm_dir_for(number):
    return admission.arm_dir(ARM_NAMES[number])


def record_for(number):
    name = ARM_NAMES[number]
    path = arm_dir_for(number) / f'{name}.record.json'
    raw = path.read_bytes()
    need(sha_bytes(raw) == admission.RECORD_SHA[name], 'REFUSE_BINDING_DRIFT', f'record digest differs: {name}')
    return json.loads(raw)


def qual_config_for(number):
    name = ARM_NAMES[number]
    path = arm_dir_for(number) / f'{name}.qualification.config.json'
    cfg = json.loads(path.read_bytes())
    need(sha_file(path) == admission.ROLE_CONFIG_SHA[(name, 'qualification')], 'REFUSE_BINDING_DRIFT',
         f'qualification config digest differs: {name}')
    return path, cfg


def selected_arm_numbers(value):
    if value in (None, '', 'all'):
        return list(ROLES)
    items = []
    for part in value.split(','):
        part = part.strip()
        need(part in ROLES, 'REFUSE_UNKNOWN_ARM', f'unknown qualification arm: {part}')
        if part not in items:
            items.append(part)
    return items


def load_authorization_file(path):
    auth, raw = read_owner_json(path, 131072)
    return auth, raw


def pin_argv_env(numbers):
    data = {}
    for number in numbers:
        name = ARM_NAMES[number]
        record = record_for(number)
        _, cfg = qual_config_for(number)
        role = record['roles']['qualification']
        data[number] = {
            'arm': name,
            'engine_argv': record['engine_argv'],
            'engine_cwd': record['engine_cwd'],
            'config_env': cfg['env'],
            'config_env_unset': sorted(cfg.get('env_unset', [])),
            'launcher_set': role['environment']['launcher_set'],
            'server_argv': role['server_argv'],
            'helper_argv': role['helper_argv'],
            'launcher_argv': role['launcher_argv'],
        }
    return sha_obj(data)


def pin_assets(numbers):
    data = {'frozen': {}, 'arms': {}}
    manifest_rows = verify_frozen_manifest()
    for name in ('admission.py', 'window_runner.py', 'SHA256SUMS', 'trial-launcher.sh'):
        path = FROZEN / 'SHA256SUMS' if name == 'SHA256SUMS' else FROZEN / name
        data['frozen'][name] = {'sha256': sha_file(path), 'bytes': path.stat().st_size}
    for name in FROZEN_HELPERS:
        data['frozen'][name] = dict(manifest_rows[name])
    data['frozen']['manifest_files'] = manifest_rows
    data['frozen']['table'] = {'sha256': sha_file(TABLE), 'bytes': TABLE.stat().st_size}
    for label, path in (('off_iq_parity', OFF_BIN), ('on_iq_parity', ON_BIN),
                        ('off_hip_q2_zero', OFF_HIP_Q2), ('on_hip_q2_zero', ON_HIP_Q2)):
        need(path.is_file() and not path.is_symlink(), 'REFUSE_PACKAGE_DRIFT',
             f'missing pinned diagnostic binary: {path}')
        data['frozen'][label] = {'sha256': sha_file(path), 'bytes': path.stat().st_size}
    for number in numbers:
        name = ARM_NAMES[number]
        record = record_for(number)
        path, _ = qual_config_for(number)
        helper = Path(record['helper']['path'])
        server = Path(record['roles']['qualification']['server_argv'][1])
        data['arms'][number] = {
            'engine_sha256': record['engine']['sha256'],
            'engine_bytes': record['engine']['bytes'],
            'helper_sha256': record['helper']['sha256'],
            'helper_bytes': record['helper']['bytes'],
            'server_sha256': admission.SERVER_SHA,
            'server_bytes': admission.SERVER_BYTES,
            'qualification_config_sha256': sha_file(path),
            'record_sha256': admission.RECORD_SHA[name],
            'bindings_sha256': admission.bindings_pin(name),
            'helper_path': str(helper),
            'server_path': str(server),
        }
    return sha_obj(data)


def pin_runtime_devices(dev_root='/dev', gfx='gfx906', hsa_override='9.0.6',
                        library_path='/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib',
                        nodename=None, machine=None):
    dev_root = Path(dev_root)
    devices = []
    for path in sorted([dev_root / 'kfd'] + list(dev_root.glob('dri/renderD*'))):
        try:
            info = path.lstat()
            devices.append({'name': path.name, 'real': os.path.realpath(path),
                            'mode': stat.S_IMODE(info.st_mode), 'rdev': info.st_rdev})
        except OSError:
            devices.append({'name': path.name, 'absent': True})
    data = {
        'host': nodename if nodename is not None else os.uname().nodename,
        'machine': machine if machine is not None else os.uname().machine,
        'gfx': gfx,
        'hsa_override': hsa_override,
        'library_path': library_path,
        'devices': devices,
    }
    return sha_obj(data)


def pin_observer(harness_dir=None):
    root = Path(harness_dir or HARNESS)
    names = ('hq_common.py', 'hq_prepare.py', 'hq_evidence.py', 'hq_qualify.py', 'hq_mint.py')
    files = {}
    for name in names:
        path = root / name
        files[name] = sha_file(path) if path.is_file() else None
    for name in ('admission.py', 'window_runner.py') + FROZEN_HELPERS:
        path = FROZEN / name
        files['frozen/' + name] = sha_file(path)
    return sha_obj(files)


def pin_payload_scope(numbers):
    data = {
        'arms': list(numbers),
        'workload': admission.WORKLOAD,
        'probe_spec_sha256': PROBE_SPEC_SHA,
        'probe_tokens': PROBE_TOKENS,
        'frozen_payload_sha256': PAYLOAD_SHA,
        'addendum_sha256': ADDENDUM_SHA,
        'gate_runbook_sha256': GATE_RUNBOOK_SHA,
        'off_iq_parity_sha256': OFF_SHA,
        'on_iq_parity_sha256': ON_SHA,
        'table_sha256': admission.TABLE_SHA,
    }
    return sha_obj(data)


def pin_host_window_owner(host, owner_uid, window_id, window, graded_window_id, graded_window):
    data = {
        'host': host,
        'owner_uid': owner_uid,
        'window_id': window_id,
        'window': str(window),
        'graded_window_id': graded_window_id,
        'graded_window': str(graded_window),
    }
    return sha_obj(data)


def compute_pins(numbers, host, window_id, window, graded_window_id, graded_window,
                owner_uid=None, dev_root='/dev', harness_dir=None):
    numbers = list(numbers)
    return {
        'argv_env': pin_argv_env(numbers),
        'assets': pin_assets(numbers),
        'runtime_devices': pin_runtime_devices(dev_root=dev_root, nodename=host),
        'observer': pin_observer(harness_dir=harness_dir),
        'payload_scope': pin_payload_scope(numbers),
        'host_window_owner': pin_host_window_owner(host, os.geteuid() if owner_uid is None else owner_uid,
                                                    window_id, window, graded_window_id, graded_window),
    }


def restore_template(window_id, window, host, production, expires_unix, owner_uid=None):
    return {
        'host': host,
        'owner_uid': os.geteuid() if owner_uid is None else owner_uid,
        'window_id': window_id,
        'window': str(window),
        'expires_unix': expires_unix,
        'approval_reference': window_runner.RESTORE_APPROVAL_REFERENCE,
        'production': production,
        'paths': {str(path): 'unlink_if_pinned_socket_is_drained' for path in window_runner.SOCKETS[:2]},
    }


def qualification_arms_from_configs(paths):
    names = []
    for path in paths:
        name = window_runner.arm_name(Path(path))
        number = name[:2]
        need(number in ROLES and name == ARM_NAMES[number], 'REFUSE_UNKNOWN_ARM', f'not a held qualification arm: {path}')
        names.append(number)
    return names
