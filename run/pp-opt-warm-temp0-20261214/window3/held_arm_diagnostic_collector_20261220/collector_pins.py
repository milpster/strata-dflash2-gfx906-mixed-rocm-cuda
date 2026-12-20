"""Frozen pin verification for the held-arm diagnostic collector."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

sys.dont_write_bytecode = True

ROOT = Path('/mnt/srcds/Strata')
WINDOW = ROOT / 'run/pp-opt-warm-temp0-20261214/window3'
HARNESS = WINDOW / 'held_arm_qualification_harness_20261220'
FROZEN = WINDOW / 'combined_window_nine_arm_integrated_20261218'
SEVEN = WINDOW / 'combined_window_seven_arm_bindings_20261217'
EXTENSION = FROZEN / 'query_swizzle_extension_bindings_20261218'
WAVE64_CONTROL = WINDOW / 'wave64_pairs_off_control_20261218'
PARTS = WINDOW / 'part3f_diagnostic_executables_20261217'
R = ROOT / 'v0240_iq_odd_tail_parity_20261217'
V = R / 'revision_even_pairs_gfx906'
BUILD3F = ROOT / 'build-3f-wave64-diagnostic'
RUN = ROOT / 'run'

HARNESS_MANIFEST_SHA = '60617edc851cbdd1dca5ebe6daa2021e64f59e0e967b7bcca20e31f97cbfbb51'
HARNESS_ENTRY_COUNT = 7
HARNESS_FILE_PINS = {
    'hq_common.py': '7410ef3d97f478cbe5581526eb833a739820fa7fbed9c70cfcea82756bf70673',
    'hq_evidence.py': 'a54a7bc6d48b1e236bc3188c675abb8dce18e2dc734897818fab11c5819bbcf9',
    'hq_qualify.py': '2a0397da000cd63c2f7b3cef66eeefbfd2a7bdf1b5e933b87fa9d19cdee9c974',
    'hq_prepare.py': 'ff358366f939cb1736ecde8537377333fe15949d068a609ef5732e0e1d20aac2',
    'hq_mint.py': '9ab62a637984414111c7f667cf66baee9c34b5155e0ef2fea5532c3c11def2b9',
}

FIXTURES = R / 'fixtures/iq_fixture'
FIXTURE_MANIFEST_SHA = '1dded2c9b810ec21f9ac96d254cd55e472c6f4d2fb56763310c87ccc234c5d30'
FIXTURE_ENTRY_COUNT = 20
FIXTURE_NAMES = ('IQ2_XXS', 'IQ2_XS', 'IQ2_S', 'IQ3_XXS', 'IQ3_S', 'IQ1_M',
                 'IQ4_NL', 'IQ4_XS', 'Q2_0', 'Q3_K')
COMPARATOR = R / 'scripts/40_compare_results.sh'
COMPARATOR_SHA = '540e230181b0edcc07f7b82097596cacd8ac2928aa3fbe0c2e204bdaa6992aa7'
REVISION_MANIFEST_SHA = '3c9bfafc7808905b77f01c9eab2fd1046f9d1cf7969cf93ca5e3943e28728212'
REPAIR_SHA = '73d9dcb4ff2119be5a6e735a91cedb8b0febf6a3205f619608e7c90d1f91db98'
OVERLAY_SHA = 'e81b62ddb2059ae3952a810358ee08aef5df54708f3242d2b79069ef4ad4e088'

ARM07_PROBE = WINDOW / 'arm07_checked_diagnostic_probe_20261220'
OFF_IQ = ARM07_PROBE / 'control/iq_parity'
ON_IQ = ARM07_PROBE / 'candidate/iq_parity'
OFF_IQ_SHA = '29278a3ac1fa106a49dcf2e327963a9cd6856ccaef77d5633578943d93bd3d93'
OFF_IQ_BYTES = 11447728
ON_IQ_SHA = 'c732c60f3469104d246ba9428c061fb234305ce59687d1e1b117ba146ffc43e8'
ON_IQ_BYTES = 11512160
OFF_HIP_Q2 = ARM07_PROBE / 'control/hip_q2_zero'
ON_HIP_Q2 = ARM07_PROBE / 'candidate/hip_q2_zero'
OFF_HIP_Q2_SHA = '7e29ea2c4f13f0b3e430f0e533396c752d8573ba48dca8fba76c315c9555a9ef'
OFF_HIP_Q2_BYTES = 5951880
ON_HIP_Q2_SHA = '563263c4a72d48ff616c79fdfc0d0fdeccfac7b46c3fc4da11e68dee35556f0b'
ON_HIP_Q2_BYTES = 6020392

ARM06_ENGINE = WINDOW / 'candidate-pin-part3d-23c03e0ea4/rpcw-hip/strata'
ARM06_ENGINE_SHA = 'ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891'
ARM06_ENGINE_BYTES = 50653920
ARM06_HELPER = WINDOW / 'candidate-pin-part3d-23c03e0ea4/rpcw-cuda/strata-expert-helper'
ARM07_ENGINE = WINDOW / 'wave64_serving_build_20261217/strata'
ARM07_ENGINE_SHA = 'a0fe216e61caf4acab90310a88267c16f662ffd8711dda132f238eaee8c15e35'
ARM07_ENGINE_BYTES = 50647928
ARM07_HELPER = Path('/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin/rpcw-cuda/strata-expert-helper')
HELPER_SHA = 'bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b'
HELPER_BYTES = 53247136
SERVER_SCRIPT = WINDOW / 'speed_five_warm_legs_d995df88_e4863709_fresh_20261217/serve/server.py'
SERVER_SHA = 'beaacc55d325e6bad553b5a7442d548fab9ffb0e18f84defe491c8a067a579e5'
SERVER_BYTES = 705270
TRIAL_LAUNCHER = FROZEN / 'trial-launcher.sh'
TRIAL_LAUNCHER_SHA = '49182bd4a6c2b7d82fbfdf9656533f53b31a5c553ddc4c05acd773e21aa29e32'
TRIAL_STATE = RUN / 'trial-spill40-supervisor.json'
TRIAL_LOCK = RUN / 'trial-spill40.lock'
TRIAL_SOCKETS = (RUN / 'trial-spill40.sock', RUN / 'trial-spill40-2.sock')
PROD_STATE = RUN / 'prod-swift15-f16kv-mixed-supervisor.json'
PROD_SOCKETS = (RUN / 'prod-swift15-f16kv-mixed.sock', RUN / 'prod-swift15-f16kv-mixed2.sock',
                RUN / 'prod-iq3xxs-ud-mixed.sock', RUN / 'prod-iq3xxs-ud-mixed2.sock')

STOP_PROD = ROOT / 'stop-prod.sh'
STOP_PROD_SHA = 'fbbaaab4da17bc4504f38754a72ba3b925cdcd79e201c05c19799b5e3fee3b01'
RESTORE_LAUNCH = ROOT / 'launch-prod-fastest-on-record-6e2b48f4-9d16742d.sh'
RESTORE_LAUNCH_SHA = '1226104b3c9546deb2f4ce07160af3616dd648c44deae98b9f7d96a2fd260ce0'
RESTORE_CONFIG = ROOT / 'prod-config-fastest-on-record-6e2b48f4-9d16742d.json'
RESTORE_CONFIG_SHA = '49856f999700e3d776ab54d6e77cb79634732320e9bc3f0851a5e430c0b8d8f7'
RESTORE_ENGINE = ROOT / 'run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata'
RESTORE_ENGINE_SHA = '6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c'
RESTORE_HELPER = ROOT / 'run/candidate-pin-20261201-upstream-ports/rpcw-cuda/strata-expert-helper'
RESTORE_HELPER_SHA = '9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2'
RESTORE_SERVER = ROOT / 'run/port0218-server/serve/server.py'
RESTORE_SERVER_SHA = '2d6f2f6bcbb38272a95926b93c2693193a1ff62bfd22dd88a818731a53b5a7f1'

RUNTIME_LIBS = {
    '/opt/rocm-6.1.0/lib/libamdhip64.so.6': 'b1b098b501c38760b9b10255ab70ee1c86464e04a2efd85742996f1f649bfcd1',
    '/opt/rocm-6.1.0/lib/libhipblas.so.2': 'a8ad15e9e656b1aa942f766840d8a2e258a883b30ffa2ec5dd4e54ad65c43096',
    '/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4': '2689620a99fa1ceafe7e5acbeb9e628ba6e366f64b71210a45e56143b84c9aab',
}
STDBUF = Path('/usr/bin/stdbuf')
STDBUF_SHA = 'f84e76ea4da1e0c4e92254bd0d7dccdabe2c8b3098e734f27997dae3ee5d8e02'
LIBSTDBUF = Path('/usr/libexec/coreutils/libstdbuf.so')
LIBSTDBUF_SHA = '3d2a7582a8ca6cb3abc8e8dbddeb4175bba2eaba690e82973c3826b6a7963e52'
TIMEOUT = Path('/usr/bin/timeout')
TIMEOUT_SHA = 'f84e76ea4da1e0c4e92254bd0d7dccdabe2c8b3098e734f27997dae3ee5d8e02'
TIMEOUT_VERSION = 'timeout (uutils coreutils) 0.10.0'
EXPECTED_GFX906_NODES = 2
ARM06_OBSERVER_APPROVAL_PATH = None
ARM06_OBSERVER_APPROVAL_SHA = None
ARM06_APPROVED_OBSERVER_SHA = None


class Refusal(RuntimeError):
    pass


def need(ok, code, detail):
    if not ok:
        raise Refusal(f'{code}: {detail}')


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(directory, manifest_sha, entry_count, label, entry_root=None):
    directory = Path(directory)
    entry_root = Path(entry_root) if entry_root is not None else directory
    need(entry_root.is_dir() and not entry_root.is_symlink(), 'REFUSE_PACKAGE_DRIFT',
         f'missing frozen package directory: {entry_root}')
    need(directory.is_dir() and not directory.is_symlink(), 'REFUSE_PACKAGE_DRIFT',
         f'missing frozen manifest directory: {directory}')
    manifest = directory / 'SHA256SUMS'
    need(manifest.is_file() and not manifest.is_symlink(), 'REFUSE_PACKAGE_DRIFT',
         f'missing frozen manifest: {manifest}')
    raw = manifest.read_bytes()
    need(sha_bytes(raw) == manifest_sha, 'REFUSE_PACKAGE_DRIFT',
         f'{label} manifest digest differs')
    lines = raw.decode('ascii').splitlines()
    need(len(lines) == entry_count, 'REFUSE_PACKAGE_DRIFT',
         f'{label} manifest entry count differs: {len(lines)}')
    rows = {}
    for line in lines:
        need('  ' in line, 'REFUSE_PACKAGE_DRIFT', f'unusable manifest line: {line!r}')
        digest, name = line.split('  ', 1)
        need(re.fullmatch(r'[0-9a-f]{64}', digest) is not None, 'REFUSE_PACKAGE_DRIFT',
             f'invalid manifest digest: {line!r}')
        relative = Path(name)
        need(name and not relative.is_absolute() and '..' not in relative.parts and name not in rows,
             'REFUSE_PACKAGE_DRIFT', f'unusable manifest name: {name!r}')
        entry = entry_root / relative
        need(entry.is_file() and not entry.is_symlink()
             and entry.resolve().is_relative_to(entry_root.resolve()), 'REFUSE_PACKAGE_DRIFT',
             f'manifest entry is not a regular package file: {name}')
        body = entry.read_bytes()
        need(sha_bytes(body) == digest, 'REFUSE_PACKAGE_DRIFT',
             f'{label} file digest mismatch: {name}')
        rows[name] = {'sha256': digest, 'bytes': len(body)}
    return rows


def verify_file(path, digest, label, code='REFUSE_PACKAGE_DRIFT', size=None, allow_symlink=False):
    path = Path(path)
    if allow_symlink:
        need(path.exists() and path.resolve().is_file(), code, f'missing pinned {label}: {path}')
        target = path.resolve()
        actual = sha_file(target)
        info = target.stat()
        record = {'path': str(path), 'real_path': str(target), 'sha256': actual, 'bytes': info.st_size}
    else:
        need(path.is_file() and not path.is_symlink(), code, f'missing pinned {label}: {path}')
        actual = sha_file(path)
        info = path.stat()
        record = {'path': str(path), 'sha256': actual, 'bytes': info.st_size}
    need(actual == digest, code, f'{label} digest differs: {path}')
    if size is not None:
        need(info.st_size == size, code, f'{label} size differs: {path}')
    return record


def verify_timeout():
    record = verify_file(TIMEOUT, TIMEOUT_SHA, 'timeout', allow_symlink=True)
    try:
        proc = subprocess.run([str(TIMEOUT), '--version'], capture_output=True, text=True,
                              timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Refusal(f'REFUSE_PRESTART: timeout version check failed: {exc}') from exc
    version_line = proc.stdout.splitlines()[0].strip() if proc.stdout else ''
    need(proc.returncode == 0 and version_line == TIMEOUT_VERSION, 'REFUSE_PRESTART',
         f'timeout version differs: {version_line!r} expected {TIMEOUT_VERSION!r}')
    record['version'] = version_line
    return record


def verify_arm06_observer_approval(observer_path):
    observer_path = Path(observer_path)
    need(observer_path.is_file() and not observer_path.is_symlink(),
         'REFUSE_OBSERVER_UNREVIEWED', f'missing observer artifact: {observer_path}')
    observer_sha = sha_file(observer_path)
    need(ARM06_APPROVED_OBSERVER_SHA is not None
         and ARM06_OBSERVER_APPROVAL_PATH is not None
         and ARM06_OBSERVER_APPROVAL_SHA is not None,
         'REFUSE_OBSERVER_UNREVIEWED',
         'no pinned review/approval reference exists for any arm06 observer artifact; '
         'a reviewed observer must be pinned by digest and approval record before use')
    need(observer_sha == ARM06_APPROVED_OBSERVER_SHA, 'REFUSE_OBSERVER_UNREVIEWED',
         f'observer artifact digest {observer_sha} differs from approved pin')
    approval_path = Path(ARM06_OBSERVER_APPROVAL_PATH)
    need(approval_path.is_file() and not approval_path.is_symlink(),
         'REFUSE_OBSERVER_UNREVIEWED', f'missing pinned observer approval record: {approval_path}')
    raw = approval_path.read_bytes()
    need(sha_bytes(raw) == ARM06_OBSERVER_APPROVAL_SHA, 'REFUSE_OBSERVER_UNREVIEWED',
         'observer approval record digest differs from pin')
    try:
        approval = json.loads(raw)
    except ValueError as exc:
        raise Refusal(f'REFUSE_OBSERVER_UNREVIEWED: invalid approval record: {exc}') from exc
    need(isinstance(approval, dict) and approval.get('approved') is True
         and approval.get('observer_sha256') == observer_sha
         and isinstance(approval.get('reviewed_by'), str) and approval['reviewed_by'].strip()
         and isinstance(approval.get('review_ref'), str) and approval['review_ref'].strip(),
         'REFUSE_OBSERVER_UNREVIEWED',
         'approval record does not approve this observer artifact and review reference')
    return {'observer_path': str(observer_path), 'observer_sha256': observer_sha,
            'approval_path': str(approval_path),
            'approval_sha256': ARM06_OBSERVER_APPROVAL_SHA, 'approval': approval}


def load_harness():
    verify_manifest(HARNESS, HARNESS_MANIFEST_SHA, HARNESS_ENTRY_COUNT, 'harness')
    for name, digest in HARNESS_FILE_PINS.items():
        verify_file(HARNESS / name, digest, f'harness {name}')
    for directory in (HARNESS, FROZEN):
        text = str(directory)
        if text not in sys.path:
            sys.path.insert(0, text)
    import hq_common as C
    import hq_evidence as E
    return C, E


def verify_frozen_packages():
    C, E = load_harness()
    C.verify_frozen_packages()
    return C, E


def read_record(number):
    C, _ = load_harness()
    return C.record_for(number)


def verify_arm_pins():
    C, E = load_harness()
    rows = {}
    checks = [
        (ARM06_ENGINE, ARM06_ENGINE_SHA, 'arm06 engine', ARM06_ENGINE_BYTES),
        (ARM06_HELPER, HELPER_SHA, 'arm06 helper', HELPER_BYTES),
        (ARM07_ENGINE, ARM07_ENGINE_SHA, 'arm07 engine', ARM07_ENGINE_BYTES),
        (ARM07_HELPER, HELPER_SHA, 'arm07 helper', HELPER_BYTES),
        (SERVER_SCRIPT, SERVER_SHA, 'server script', None),
        (TRIAL_LAUNCHER, TRIAL_LAUNCHER_SHA, 'trial launcher', None),
        (OFF_IQ, OFF_IQ_SHA, 'control iq_parity', OFF_IQ_BYTES),
        (ON_IQ, ON_IQ_SHA, 'candidate iq_parity', ON_IQ_BYTES),
        (OFF_HIP_Q2, OFF_HIP_Q2_SHA, 'control hip_q2_zero', OFF_HIP_Q2_BYTES),
        (ON_HIP_Q2, ON_HIP_Q2_SHA, 'candidate hip_q2_zero', ON_HIP_Q2_BYTES),
        (COMPARATOR, COMPARATOR_SHA, 'comparator script', None),
    ]
    for path, digest, label, size in checks:
        rows[label] = verify_file(path, digest, label, size=size)
    for number, name, path_key in (('06', '06_down_projection_table_on', 'arm06'),
                                   ('07', '07_wave64', 'arm07')):
        record = C.record_for(number)
        cfg_path, cfg = C.qual_config_for(number)
        binding = record['roles']['qualification']
        need(Path(binding['config_path']).resolve() == Path(cfg_path).resolve(),
             'REFUSE_BINDING_DRIFT', f'{name} config path differs from record binding')
        cfg_sha = binding.get('config_sha256')
        need(isinstance(cfg_sha, str) and re.fullmatch(r'[0-9a-f]{64}', cfg_sha) is not None,
             'REFUSE_BINDING_DRIFT', f'{name} config record lacks a pinned digest')
        need(cfg.get('port') == 8009 and cfg.get('host') == '127.0.0.1', 'REFUSE_BINDING_DRIFT',
             f'{name} listener differs')
        rows[f'{path_key} config'] = verify_file(cfg_path, cfg_sha, f'{name} config')
        engine = Path(record['engine']['path'])
        need(engine.resolve() == (ARM06_ENGINE if number == '06' else ARM07_ENGINE).resolve()
             and record['engine']['sha256'] == (ARM06_ENGINE_SHA if number == '06' else ARM07_ENGINE_SHA),
             'REFUSE_BINDING_DRIFT', f'{name} engine record differs')
        helper = Path(record['helper']['path'])
        need(record['helper']['sha256'] == HELPER_SHA, 'REFUSE_BINDING_DRIFT',
             f'{name} helper record differs')
        server = Path(record['roles']['qualification']['server_argv'][1])
        need(server.resolve() == SERVER_SCRIPT.resolve(), 'REFUSE_BINDING_DRIFT',
             f'{name} server path differs')
    return rows


def verify_fixture_and_source_pins():
    rows = verify_manifest(FIXTURES.parent, FIXTURE_MANIFEST_SHA, FIXTURE_ENTRY_COUNT, 'iq fixture',
                           entry_root=FIXTURES)
    names = {Path(name).stem for name in rows}
    need(names == set(FIXTURE_NAMES), 'REFUSE_PACKAGE_DRIFT', 'fixture names differ')
    verify_file(COMPARATOR, COMPARATOR_SHA, 'comparator script')
    revision = V / 'SHA256SUMS'
    need(revision.is_file() and not revision.is_symlink()
         and sha_file(revision) == REVISION_MANIFEST_SHA, 'REFUSE_PACKAGE_DRIFT',
         'revision even-pairs manifest digest differs')
    need(len(revision.read_bytes().decode('ascii').splitlines()) == 10, 'REFUSE_PACKAGE_DRIFT',
         'revision even-pairs manifest entry count differs')
    verify_file(V / 'even_pairs_gfx906.patch', REPAIR_SHA, 'repair patch')
    verify_file(V / 'iq_parity_dispatch_fixtures.patch', OVERLAY_SHA, 'overlay patch')
    return rows


def verify_runtime_and_controls():
    rows = {}
    for path, digest in RUNTIME_LIBS.items():
        rows[path] = verify_file(path, digest, f'runtime {Path(path).name}', allow_symlink=True)
    rows['stdbuf'] = verify_file(STDBUF, STDBUF_SHA, 'stdbuf', allow_symlink=True)
    rows['libstdbuf'] = verify_file(LIBSTDBUF, LIBSTDBUF_SHA, 'libstdbuf')
    rows['timeout'] = verify_timeout()
    rows['stop-prod'] = verify_file(STOP_PROD, STOP_PROD_SHA, 'stop-prod script')
    rows['restore launcher'] = verify_file(RESTORE_LAUNCH, RESTORE_LAUNCH_SHA, 'restore launcher')
    rows['restore config'] = verify_file(RESTORE_CONFIG, RESTORE_CONFIG_SHA, 'restore config')
    rows['restore engine'] = verify_file(RESTORE_ENGINE, RESTORE_ENGINE_SHA, 'restore engine')
    rows['restore helper'] = verify_file(RESTORE_HELPER, RESTORE_HELPER_SHA, 'restore helper', allow_symlink=True)
    rows['restore server'] = verify_file(RESTORE_SERVER, RESTORE_SERVER_SHA, 'restore server')
    cfg = json.loads(RESTORE_CONFIG.read_bytes())
    need(cfg.get('env', {}).get('STRATA_RAM_BUDGET_MIB') == '36864'
         and cfg.get('port') == 8009 and cfg.get('host') == '127.0.0.1'
         and Path(cfg.get('exe', '')).resolve() == RESTORE_ENGINE.resolve(),
         'REFUSE_PRESTART', 'restore config pins differ')
    return rows


def verify_device_presence(sysfs_nodes=None, dev_root='/dev'):
    nodes_root = Path(sysfs_nodes or '/sys/class/kfd/kfd/topology/nodes')
    dev_root = Path(dev_root)
    devices = []
    if nodes_root.is_dir():
        for node in sorted(nodes_root.iterdir(), key=lambda p: p.name):
            props = node / 'properties'
            if not props.is_file():
                continue
            text = props.read_text(errors='replace')
            gfx = re.search(r'^gfx_target_version\s+(\d+)$', text, re.M)
            if gfx and int(gfx.group(1)) == 90006:
                loc = re.search(r'^location_id\s+(\d+)$', text, re.M)
                dom = re.search(r'^domain\s+(\d+)$', text, re.M)
                devices.append({'node': node.name,
                                'location_id': int(loc.group(1)) if loc else None,
                                'domain': int(dom.group(1)) if dom else None})
    render = sorted(p.name for p in dev_root.glob('dri/renderD*')) if (dev_root / 'dri').is_dir() else []
    kfd = (dev_root / 'kfd').exists()
    return {'kfd_present': kfd, 'render_nodes': render, 'gfx906_nodes': devices,
            'gfx906_count': len(devices),
            'pinned': kfd and len(devices) == EXPECTED_GFX906_NODES}


def verify_live_prerequisites(sysfs_nodes=None, dev_root='/dev'):
    C, E = verify_frozen_packages()
    verify_arm_pins()
    verify_fixture_and_source_pins()
    verify_runtime_and_controls()
    device = verify_device_presence(sysfs_nodes=sysfs_nodes, dev_root=dev_root)
    need(device['pinned'], 'REFUSE_PRESTART',
         f'pinned gfx906 device set not present: {device}')
    need(all(Path(p).is_file() for p in (TRIAL_LAUNCHER, ROOT / '.venv/bin/python',
                                          ROOT / 'tools/mixed_gpu/pair_supervisor.py')),
         'REFUSE_PRESTART', 'trial launcher dependencies missing')
    need({3, 5, 7, 9, 11, 13, 15} <= os.sched_getaffinity(0), 'REFUSE_PRESTART',
         'stage CPU set unavailable')
    return {'device': device}


def preflight_hash_snapshot():
    C, E = verify_frozen_packages()
    arms = verify_arm_pins()
    fixtures = verify_fixture_and_source_pins()
    runtime = verify_runtime_and_controls()
    return {
        'harness_manifest_sha256': HARNESS_MANIFEST_SHA,
        'frozen_manifest_sha256': C.FROZEN_MANIFEST_SHA,
        'seven_manifest_sha256': C.SEVEN_MANIFEST_SHA,
        'extension_manifest_sha256': C.EXTENSION_MANIFEST_SHA,
        'wave64_manifest_sha256': C.WAVE64_MANIFEST_SHA,
        'fixture_manifest_sha256': FIXTURE_MANIFEST_SHA,
        'revision_manifest_sha256': REVISION_MANIFEST_SHA,
        'arms': arms,
        'fixtures': fixtures,
        'runtime': runtime,
    }
