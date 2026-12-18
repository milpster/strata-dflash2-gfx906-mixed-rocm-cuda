"""Build or check review-only projections; never invoke a launch or inspect a process."""

import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WINDOW = HERE.parent
ROOT = WINDOW.parents[2]
SOURCE = WINDOW / 'arm_boot_configs_20261217'
RUNNER = WINDOW / 'combined_window_runner_20261217'
WAVE = WINDOW / 'wave64_serving_build_20261217'
SERVER_WORK = WINDOW / 'speed_five_warm_legs_d995df88_e4863709_fresh_20261217'
TABLE = ROOT / 'tuning/gfx906-down-dense-v1.txt'
D995 = 'd995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2'
AC44 = 'ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891'
A0FE = 'a0fe216e61caf4acab90310a88267c16f662ffd8711dda132f238eaee8c15e35'
HELPER = 'bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b'
SERVER = 'beaacc55d325e6bad553b5a7442d548fab9ffb0e18f84defe491c8a067a579e5'
LAUNCHER = '49182bd4a6c2b7d82fbfdf9656533f53b31a5c553ddc4c05acd773e21aa29e32'
TABLE_SHA = '1d3a9254ed6a14b818650331a9ee7b643e030340fda2fd5d11cccd2292a52346'
SOURCE_SHA = 'db801de7087f1117c111d3f44fbc9573fcfa27b3b663701ef7ce31a53c16082f'
RUNNER_SHA = 'e4c4c2b02b8a92a14cc65bfe1a60441d029cb2cc838b81492ccbe998a54797bf'
WAVE_MANIFEST_SHA = '8ba85b1efb5b6e009020a5ff9a4731dde76bb3a6d780512fb948d2214a2d8aa0'
ALL = ('01_attention_all_off_control', '02_selector_mode_zero_control',
       '03_down_projection_default_control', '04_simt_mode_1', '05_simt_mode_2',
       '06_down_projection_table_on', '07_wave64')
QUALIFY = {'03', '06', '07'}
POLICY = 'HOLD until the exact inherited environment is independently approved; reject extras, missing keys, duplicate keys or different values at each boundary.'


def need(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def artifact(path, digest, size=None, executable=False):
    need(path.is_absolute() and path.is_file(), f'missing file: {path}')
    need(not executable or os.access(path, os.X_OK), f'not executable: {path}')
    need(size is None or path.stat().st_size == size, f'size mismatch: {path}')
    with path.open('rb') as stream:
        need(hashlib.file_digest(stream, 'sha256').hexdigest() == digest, f'SHA-256 mismatch: {path}')
    return {'path': str(path), 'sha256': digest, 'bytes': path.stat().st_size}


def verify_input_manifest(directory, expected):
    raw = (directory / 'SHA256SUMS').read_bytes()
    need(sha(raw) == expected, f'manifest digest mismatch: {directory}')
    for line in raw.decode().splitlines():
        digest, name = line.split('  ', 1)
        need(Path(name).name == name, f'nonlocal manifest entry: {name}')
        artifact(directory / name, digest)


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + '\n').encode()


def replace_value(raw, key, old, new):
    marker = f' "{key}": {json.dumps(old)}'.encode()
    need(raw.count(marker) == 1, f'ambiguous projection of {key}')
    return raw.replace(marker, f' "{key}": {json.dumps(new)}'.encode())


def common(w):
    python = ROOT / '.venv/bin/python'
    need(os.access(python, os.X_OK), f'missing launcher interpreter: {python}')
    need((ROOT / 'v0215').is_dir(), 'missing pinned engine cwd coordinate')
    return {
        'schema': 'seven-arm-static-binding-v1', 'release': False, 'executed': False,
        'source_manifest_sha256': SOURCE_SHA, 'runner_manifest_sha256': RUNNER_SHA,
        'wave64_build_manifest_sha256': WAVE_MANIFEST_SHA,
        'trial_launcher': artifact(w.TRIAL_LAUNCH, LAUNCHER, executable=True),
        'trial_server': artifact(SERVER_WORK / 'serve/server.py', SERVER),
        'supervisor_source': artifact(ROOT / 'tools/mixed_gpu/pair_supervisor.py',
                                      '1ff44134e73f4006f962bad25ed344b921ec18326f84321b09741ec4db7ed7a6'),
        'staging_affinity_source': artifact(ROOT / 'tools/mixed_gpu/staging_affinity.py',
                                            '14cbe9476e503890c5d37172cf7efbbca397d65855337ae0b434ebf383824aa5'),
        'tuning_table': artifact(TABLE, TABLE_SHA, 6941),
        'lane': {'host': '127.0.0.1', 'port': 8009, 'sockets': list(map(str, w.TRIAL_SOCKETS)),
                 'state': str(w.TRIAL_STATE), 'lock': str(w.TRIAL_LOCK)},
        'workload': {'graded_legs': list(w.LEG_NAMES), 'warmup_is_graded': True, 'retries': 0,
                     'temperature': 1.0, 'loop_passes': 2, 'helper': True,
                     'prompt_cache': 0, 'conversation_cache_mib': 0, 'rendered_prompt_tokens': 154734,
                     'messages_sha256': '1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581',
                     'speed_body_sha256': 'ec98ceef55f7d9f0fc048e2a713dd81df27174acdc362a2b893498e0029806eb',
                     'memory': ['per-card VRAM', 'peak host RSS', 'minimum MemAvailable', 'peak swap']},
        'held_runtime': {
            'python': {'entry': str(python), 'status': 'HOLD: interpreter, packages and server imports not independently pinned'},
            'host_environment': {'status': POLICY, 'known_runner_scrub': ['STRATA_*', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'BASH_ENV', 'ENV', 'PYTHONPATH'],
                                 'missing': 'Exact reviewed base maps and absolute tool resolution for PATH, bash, nice, env, ss, grep, sleep, mkdir and date; HOME/TERM, locale, temporary directories, device masks, loader/observer variables, and any other inherited values.'},
            'runtime_libraries': 'HOLD: exact resolved and loaded dependency paths and SHA-256s for engine (ROCm 6.1.0 HIP/hipBLAS and gfx906 xnack rocBLAS/Tensile), CUDA helper (libcudart.so.13 and driver), Python/server and system libraries.',
            'physical_devices': 'HOLD: physical gfx906 and CUDA helper device IDs, visibility/ordinal mapping and runtime compatibility.',
            'host_inputs': 'HOLD: reviewed content manifests for all model/input/asset paths listed below, launch working-directory dependencies and no unexpected shared settings.',
        },
    }


def inputs_for(cfg):
    args = cfg['args']
    flags = ('--pack', '--native', '--native-dense-gguf', '--ple-gguf', '--expert-profile', '--dflash', '--loop-adapter')
    paths = {key: [args[i + 1] for i, item in enumerate(args) if item == key] for key in flags}
    return {**paths, 'server_pack': cfg['pack'], 'tokenizer': cfg['tokenizer'],
            'vision': {key: cfg['vision'][key] for key in ('exe', 'mmproj', 'model')},
            'helper_pack': '/mnt/srcds/ai/iq3xxs-ud',
            'helper_experts_arg': '../Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf'}


def project():
    verify_input_manifest(SOURCE, SOURCE_SHA)
    verify_input_manifest(RUNNER, RUNNER_SHA)
    sys.path.insert(0, str(RUNNER))
    import window_runner as w

    need(w.ROOT == ROOT and w.TRIAL_LAUNCH == RUNNER / 'trial-launcher.sh', 'wrong trial source coordinates')
    result = {}
    plan = common(w)
    plan['input_asset_paths_with_content_pins_held'] = inputs_for(json.loads((SOURCE / f'{ALL[0]}.config.json').read_bytes()))
    plan['arm_records'] = {}
    for arm in ALL:
        no = arm[:2]
        source_arm = ALL[0] if no == '07' else arm
        p = SOURCE / f'{source_arm}.config.json'
        record_path = SOURCE / f'{source_arm}.record.json'
        source_rec = json.loads(record_path.read_bytes())
        orig = json.loads(p.read_bytes())
        raw, argv = w.trial_config(p, orig, source_rec)
        cfg = json.loads(raw)
        need(cfg['args'] == source_rec['args'] and inputs_for(cfg) == plan['input_asset_paths_with_content_pins_held'], f'{arm}: input or base argv drift')
        expect = {'STRATA_SELECT_SIMT': {'02': '0', '04': '1', '05': '2'}.get(no),
                  'STRATA_PREFILL_ATOMICS': 'not_allowed' if no in {'03', '06'} else None,
                  'STRATA_ROCBLAS_TUNING': str(TABLE) if no == '06' else None,
                  'STRATA_ROCBLAS_VERBOSE': None}
        env = {**cfg['env'], **source_rec['engine_env_expected'], **dict.fromkeys(cfg['env_unset'])}
        need(all(env.get(k) == v for k, v in expect.items()), f'{arm}: feature environment mismatch')
        engine_sha, size = ((AC44, 50653920) if no in {'03', '06'} else (D995, 50649640))
        launch0 = source_rec['launch']
        bin_path = Path(launch0['environment_set']['STRATA_PROD_BIN'])
        helper = bin_path / 'rpcw-cuda/strata-expert-helper'
        need(str(helper) == launch0['helper'] and launch0['helper_sha256'] == HELPER and
             launch0['server_sha256'] == SERVER and launch0['environment_set']['STRATA_PROD_WORK'] == str(SERVER_WORK), f'{arm}: helper or server drift')
        need(cfg['exe'] == str(bin_path / 'rpcw-hip/strata') and source_rec['exe_sha256'] == engine_sha,
             f'{arm}: source precheck no longer matches config provenance')
        check = artifact(bin_path / 'rpcw-hip/strata', engine_sha, size, executable=True)
        if no == '07':
            old_exe = cfg['exe']
            exe = str(WAVE / 'strata')
            engine_sha, size = A0FE, 50647928
            replacement = {'path': exe, 'pin': 'wave64_serving_candidate', 'sha256': engine_sha,
                           'size': size, 'source': exe, 'source_commit': 'c0a5b11fda'}
            old_engine = json.dumps(cfg['engine'], indent=1).replace('\n', '\n ')
            new_engine = json.dumps(replacement, indent=1).replace('\n', '\n ')
            need(raw.count(old_engine.encode()) == 1, 'ambiguous Wave64 provenance metadata')
            raw = replace_value(raw, 'exe', old_exe, exe).replace(old_engine.encode(), new_engine.encode())
            cfg = {**cfg, 'exe': exe, 'engine': replacement}
            argv[0] = exe
        engine = artifact(Path(cfg['exe']), engine_sha, size, executable=True)
        rec = {
            'arm': arm, 'release': False, 'executed': False, 'status': 'STATIC_PROJECTION_ONLY',
            'profile_source': {'config': str(p), 'sha256': sha(p.read_bytes()),
                               'record': str(record_path), 'record_sha256': sha(record_path.read_bytes())},
            'historical_production_launcher': {'path': source_rec['launcher'], 'trial_route': False},
            'qualification_required': no in QUALIFY, 'qualification_receipt': None,
            'engine': engine, 'engine_argv': argv, 'engine_cwd': cfg['cwd'],
            'launcher_precheck_only': check,
            'helper': artifact(helper, HELPER, 53247136, executable=True), 'roles': {},
        }
        for role in (('graded', 'qualification') if no in QUALIFY else ('graded',)):
            stem = f'{arm}.{role}'
            name = f'{stem}.config.json'
            out = HERE / 'future_outputs' / stem
            engine_log = str(out / 'engine.log')
            role_raw = replace_value(raw, 'log', cfg['log'], engine_log)
            actual = json.loads(role_raw)
            need(actual == {**cfg, 'log': engine_log}, f'{stem}: non-log profile change')
            w.require_trial_sockets(w.TRIAL_LAUNCH, actual, argv)
            for key in ('log', 'expert_helper_socket', 'expert_helper_socket2', 'exe', 'engine'):
                actual.pop(key)
            old = {k: v for k, v in orig.items() if k not in ('log', 'expert_helper_socket', 'expert_helper_socket2', 'exe', 'engine')}
            need(actual == old, f'{stem}: unauthorized arm profile delta')
            need((cfg['exe'], cfg['engine']) == (orig['exe'], orig['engine']) or no == '07', f'{stem}: changed reviewed engine')
            for flag, value in (('--loop-passes', '2'), ('--prompt-cache', '0'), ('--conversation-cache-mib', '0')):
                need(cfg['args'].count(flag) == 1 and w.option(cfg['args'], flag) == value, f'{stem}: benchmark regime drift')
            conf = str(HERE / name)
            token_log = str(out / 'tokens.txt')
            launch_env = {**launch0['environment_set'], 'STRATA_PROD_CONFIG': conf,
                          'STRATA_LOG_TOKENS': token_log, 'STRATA_PORT': '8009'}
            server_env = {**launch_env, 'GPU_MAX_ALLOC_PERCENT': '100', 'STRATA_ENGINE_READY_S': '2400',
                          'HSA_OVERRIDE_GFX_VERSION': '9.0.6', 'LD_LIBRARY_PATH': cfg['env']['LD_LIBRARY_PATH'],
                          'STRATA_RAM_BUDGET_MIB': '43008'}
            sockets = plan['lane']['sockets']
            py = plan['held_runtime']['python']['entry']
            launcher = str(w.TRIAL_LAUNCH)
            rec['roles'][role] = {
                'release': False, 'config_file': name, 'config_path': conf, 'config_sha256': sha(role_raw),
                'graded': role == 'graded', 'launcher_argv': [launcher], 'launcher_cwd': str(ROOT),
                'supervisor_argv': [py, str(ROOT / 'tools/mixed_gpu/pair_supervisor.py'), 'run', '--launcher', launcher,
                                    '--config', conf, '--state', str(w.TRIAL_STATE), '--lock', str(w.TRIAL_LOCK),
                                    '--socket', sockets[0], '--socket', sockets[1], '--nice', '1', '--stage-cpus',
                                    '3,5,7,9,11,13,15', '--stall-timeout', '600', '--startup-timeout', '900'],
                'helper_argv': [str(helper), '--pack', '/mnt/srcds/ai/iq3xxs-ud', '--experts', plan['input_asset_paths_with_content_pins_held']['helper_experts_arg'],
                                '--device', '0', '--slots', '4600', '--reserve-mib', '0', '--timeout', '63115200000',
                                '--begin-timeout', '63115200000', '--socket', sockets[0], '--fill-mib', '7500', '--socket2', sockets[1]],
                'helper_cwd': str(ROOT),
                'server_argv': [py, str(SERVER_WORK / 'serve/server.py'), '--engine', 'strata', '--config', conf, '--port', '8009'],
                'server_cwd': str(SERVER_WORK),
                'environment': {'policy': POLICY, 'launcher_set': launch_env,
                                'launcher_scrub_from_source': launch0['environment_unset'],
                                'server_fixed_subset': server_env,
                                'server_absent': ['CUDA_VISIBLE_DEVICES', 'STRATA_ARENA_MMAP', 'GPU_PINNED_MIN_XFER_SIZE',
                                                  'HSA_USERPTR_FOR_PAGED_MEM', 'LD_PRELOAD', 'STRATA_PREFILL_HELPER',
                                                  'STRATA_DF_*', 'STRATA_DFLASH_*', 'STRATA_DUMP_*', 'STRATA_WINDOW_*'],
                                'engine_fixed_or_absent_subset': {**server_env, 'HIP_VISIBLE_DEVICES': '0,1', **env},
                                'helper_exact_keys': ['STRATA_HELPER_REPLY_TIMEOUT_MS', 'PATH', 'HOME', 'TERM'],
                                'helper_fixed': {'STRATA_HELPER_REPLY_TIMEOUT_MS': '600000'},
                                'dynamic_key': {'STRATA_PAIR_RECORD': 'Supervisor-generated private record path; bind by reviewed ownership/format rule, not a learned environment exception.'},
                                'full_environment_status': 'HOLD', 'unapproved_overrides': False},
                'planned_outputs': {'engine_log': engine_log, 'launcher_log': str(out / 'launcher.log'),
                                    'token_log': token_log, 'receipt': str(out / 'identity.json'),
                                    'server_and_helper_logs': 'Frozen launcher allocates trial-spill40-combined-<timestamp>-<pid>{,-helper}.log; bind fresh inodes to the role receipt.'},
            }
            result[name] = role_raw
        record_name = f'{arm}.record.json'
        plan['arm_records'][arm] = record_name
        result[record_name] = json_bytes(rec)
        print(f'{arm}: {len(rec["roles"])} role(s), exact trial socket/argv projection; release=false')
    result['binding_plan.json'] = json_bytes(plan)
    return result


def main():
    need(sys.argv[1:] in ([], ['--stage']), 'usage: verify_bindings.py [--stage]')
    result = project()
    for name, content in result.items():
        path = HERE / name
        if sys.argv[1:]:
            with path.open('xb') as stream:
                stream.write(content)
        else:
            need(path.is_file() and not path.is_symlink() and path.read_bytes() == content, f'projection drift: {name}')
    print(f'{len(result)} deterministic files; no launcher, server or engine executed')


if __name__ == '__main__':
    main()
