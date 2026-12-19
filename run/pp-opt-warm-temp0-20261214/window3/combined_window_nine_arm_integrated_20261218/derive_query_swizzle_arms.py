import hashlib
import json
from pathlib import Path

ROOT = Path('/mnt/srcds/Strata')
W = ROOT / 'run/pp-opt-warm-temp0-20261214/window3'
DST = W / 'combined_window_nine_arm_integrated_20261218'
EXT = DST / 'query_swizzle_extension_bindings_20261218'
A = W / 'arm_boot_configs_20261217'
WORK = W / 'speed_five_warm_legs_d995df88_e4863709_fresh_20261217'
BIN = Path('/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin')
ENGINE = BIN / 'rpcw-hip/strata'
HELPER = BIN / 'rpcw-cuda/strata-expert-helper'
ENGINE_SHA = 'd995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2'
ENGINE_BYTES = 50649640
HELPER_SHA = 'bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b'
HELPER_BYTES = 53247136
TABLE_SHA = '1d3a9254ed6a14b818650331a9ee7b643e030340fda2fd5d11cccd2292a52346'
TABLE_BYTES = 6941
SERVER_SHA = 'beaacc55d325e6bad553b5a7442d548fab9ffb0e18f84defe491c8a067a579e5'
SERVER_BYTES = 705270
LAUNCHER = DST / 'trial-launcher.sh'
SOCKETS = (ROOT / 'run/trial-spill40.sock', ROOT / 'run/trial-spill40-2.sock')
ARM01 = A / '01_attention_all_off_control.config.json'
ARM01_RECORD = A / '01_attention_all_off_control.record.json'
PART3E = ROOT / 'run/pp-opt-isolated-20261212-nopark/arms'

ARMS = {
    '08_query_swizzle': {
        'set': {'STRATA_ATTN_LANECELL': '0',
                'STRATA_GFX906_ATTN_QUERY_SWIZZLE': '1',
                'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE': '1'},
        'definition': 'part3e_swizzle.json',
        'settings': 'gfx906 decode attention query swizzle with lane-cell off',
    },
    '09_query_swizzle_reduce12': {
        'set': {'STRATA_ATTN_LANECELL': '0',
                'STRATA_GFX906_ATTN_QUERY_SWIZZLE': '1',
                'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE': '1',
                'STRATA_GFX906_ATTN_REDUCE12': '1',
                'STRATA_GFX906_ATTN_REDUCE12_TRACE': '1'},
        'definition': 'part3e_swizzle_reduce12.json',
        'settings': 'query swizzle plus the fused two-part reduce12 reduction',
    },
    '10_lane_cell_on': {
        'set': {'STRATA_ATTN_LANECELL': '1'},
        'definition': None,
        'settings': 'lane-cell on its own, with query swizzle and reduce12 provably off; isolates the lane-cell switch',
    },
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump_config(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=True))


def dump_record(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=True) + '\n')


def role_config(base, name, role):
    cfg = json.loads(json.dumps(base))
    cfg['expert_helper_socket'] = str(SOCKETS[0])
    cfg['expert_helper_socket2'] = str(SOCKETS[1])
    cfg['log'] = str(EXT / 'future_outputs' / f'{name}.{role}' / 'engine.log')
    return cfg


def environment(cfg, name, role):
    tokens = str(EXT / 'future_outputs' / f'{name}.{role}' / 'tokens.txt')
    config_path = str(EXT / f'{name}.{role}.config.json')
    launcher_set = {
        'STRATA_DISK_BEST_TRACE': '1',
        'STRATA_LOG_TOKENS': tokens,
        'STRATA_PORT': '8009',
        'STRATA_PROD_BIN': str(BIN),
        'STRATA_PROD_CONFIG': config_path,
        'STRATA_PROD_TREE': str(ROOT),
        'STRATA_PROD_WORK': str(WORK),
        'STRATA_START_RETRIES': '0',
    }
    engine_subset = {**cfg['env'], **{key: None for key in cfg['env_unset']},
                     'GPU_MAX_ALLOC_PERCENT': '100', 'HIP_VISIBLE_DEVICES': '0,1',
                     'STRATA_ENGINE_READY_S': '2400', **launcher_set}
    server_subset = {
        'GPU_MAX_ALLOC_PERCENT': '100',
        'HSA_OVERRIDE_GFX_VERSION': '9.0.6',
        'LD_LIBRARY_PATH': '/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib',
        'STRATA_DISK_BEST_TRACE': '1',
        'STRATA_ENGINE_READY_S': '2400',
        'STRATA_LOG_TOKENS': tokens,
        'STRATA_PORT': '8009',
        'STRATA_PROD_BIN': str(BIN),
        'STRATA_PROD_CONFIG': config_path,
        'STRATA_PROD_TREE': str(ROOT),
        'STRATA_PROD_WORK': str(WORK),
        'STRATA_RAM_BUDGET_MIB': '43008',
        'STRATA_START_RETRIES': '0',
    }
    return {
        'dynamic_key': {'STRATA_PAIR_RECORD': 'Supervisor-generated private record path; bind by reviewed ownership/format rule, not a learned environment exception.'},
        'engine_fixed_or_absent_subset': engine_subset,
        'full_environment_status': 'HOLD',
        'helper_exact_keys': ['STRATA_HELPER_REPLY_TIMEOUT_MS', 'PATH', 'HOME', 'TERM'],
        'helper_fixed': {'STRATA_HELPER_REPLY_TIMEOUT_MS': '600000'},
        'launcher_scrub_from_source': ['STRATA_SELECT_SIMT', 'STRATA_ROCBLAS_TUNING', 'STRATA_PREFILL_ATOMICS'],
        'launcher_set': launcher_set,
        'policy': 'HOLD until the exact inherited environment is independently approved; reject extras, missing keys, duplicate keys or different values at each boundary.',
        'server_absent': ['CUDA_VISIBLE_DEVICES', 'STRATA_ARENA_MMAP', 'GPU_PINNED_MIN_XFER_SIZE',
                          'HSA_USERPTR_FOR_PAGED_MEM', 'LD_PRELOAD', 'STRATA_PREFILL_HELPER',
                          'STRATA_DF_*', 'STRATA_DFLASH_*', 'STRATA_DUMP_*', 'STRATA_WINDOW_*'],
        'server_fixed_subset': server_subset,
        'unapproved_overrides': False,
    }


def role_block(cfg, name, role, graded):
    tokens = str(EXT / 'future_outputs' / f'{name}.{role}' / 'tokens.txt')
    config_path = str(EXT / f'{name}.{role}.config.json')
    return {
        'config_file': f'{name}.{role}.config.json',
        'config_path': config_path,
        'config_sha256': hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        'environment': environment(cfg, name, role),
        'graded': graded,
        'helper_argv': [str(HELPER), '--pack', '/mnt/srcds/ai/iq3xxs-ud', '--experts',
                        '../Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf', '--device', '0',
                        '--slots', '4600', '--reserve-mib', '0', '--timeout', '63115200000',
                        '--begin-timeout', '63115200000', '--socket', str(SOCKETS[0]),
                        '--fill-mib', '7500', '--socket2', str(SOCKETS[1])],
        'helper_cwd': str(ROOT),
        'launcher_argv': [str(LAUNCHER)],
        'launcher_cwd': str(ROOT),
        'planned_outputs': {
            'engine_log': str(EXT / 'future_outputs' / f'{name}.{role}' / 'engine.log'),
            'launcher_log': str(EXT / 'future_outputs' / f'{name}.{role}' / 'launcher.log'),
            'receipt': str(EXT / 'future_outputs' / f'{name}.{role}' / 'identity.json'),
            'server_and_helper_logs': 'Frozen launcher allocates trial-spill40-combined-<timestamp>-<pid>{,-helper}.log; bind fresh inodes to the role receipt.',
            'token_log': tokens,
        },
        'release': False,
        'server_argv': [str(ROOT / '.venv/bin/python'), str(WORK / 'serve/server.py'),
                        '--engine', 'strata', '--config', config_path, '--port', '8009'],
        'server_cwd': str(WORK),
        'supervisor_argv': [str(ROOT / '.venv/bin/python'), str(ROOT / 'tools/mixed_gpu/pair_supervisor.py'),
                            'run', '--launcher', str(LAUNCHER), '--config', config_path,
                            '--state', str(ROOT / 'run/trial-spill40-supervisor.json'),
                            '--lock', str(ROOT / 'run/trial-spill40.lock'),
                            '--socket', str(SOCKETS[0]), '--socket', str(SOCKETS[1]),
                            '--nice', '1', '--stage-cpus', '3,5,7,9,11,13,15',
                            '--stall-timeout', '600', '--startup-timeout', '900'],
    }


def main():
    EXT.mkdir(parents=True, exist_ok=True)
    base = json.loads(ARM01.read_text())
    pins = {}
    for name, spec in ARMS.items():
        cfg = json.loads(json.dumps(base))
        cfg['env'].update(spec['set'])
        cfg['env_unset'] = [key for key in base['env_unset'] if key not in spec['set']]
        graded = role_config(cfg, name, 'graded')
        qualification = role_config(cfg, name, 'qualification')
        dump_config(graded, EXT / f'{name}.graded.config.json')
        dump_config(qualification, EXT / f'{name}.qualification.config.json')
        engine_argv = ([str(ENGINE), '--serve'] + graded['args'] +
                       ['--layer-split', '30', '--expert-helper-socket', str(SOCKETS[0]),
                        '--expert-helper-socket2', str(SOCKETS[1]),
                        '--expert-helper-timeout-ms', '10000'])
        record = {
            'arm': name,
            'derivation': {
                'base_config': str(ARM01),
                'base_config_sha256': digest(ARM01),
                'base_record': str(ARM01_RECORD),
                'base_record_sha256': digest(ARM01_RECORD),
                'env_set': dict(spec['set']),
                'env_unset_removed': sorted(spec['set']),
                **({'source_arm_definition': str(PART3E / spec['definition']),
                    'source_arm_definition_sha256': digest(PART3E / spec['definition'])}
                   if spec['definition'] else
                   {'source_arm_definition': None, 'source_arm_definition_sha256': None}),
                'settings': spec['settings'],
            },
            'engine': {'bytes': ENGINE_BYTES, 'path': str(ENGINE), 'sha256': ENGINE_SHA},
            'engine_argv': engine_argv,
            'engine_cwd': graded['cwd'],
            'executed': False,
            'helper': {'bytes': HELPER_BYTES, 'path': str(HELPER), 'sha256': HELPER_SHA},
            'historical_production_launcher': {'path': str(ROOT / 'launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh'), 'trial_route': False},
            'launcher_precheck_only': {'bytes': ENGINE_BYTES, 'path': str(ENGINE), 'sha256': ENGINE_SHA},
            'profile_source': {
                'config': str(ARM01),
                'record': str(ARM01_RECORD),
                'record_sha256': digest(ARM01_RECORD),
                'sha256': digest(ARM01),
            },
            'qualification_receipt': None,
            'qualification_required': True,
            'release': False,
            'roles': {
                'graded': role_block(graded, name, 'graded', True),
                'qualification': role_block(qualification, name, 'qualification', False),
            },
            'status': 'STATIC_PROJECTION_ONLY',
        }
        dump_record(record, EXT / f'{name}.record.json')
        pins[name] = {
            'record_sha256': digest(EXT / f'{name}.record.json'),
            'graded_sha256': digest(EXT / f'{name}.graded.config.json'),
            'qualification_sha256': digest(EXT / f'{name}.qualification.config.json'),
        }
    plan = {
        'arms': {name: {'record': f'{name}.record.json',
                        'record_sha256': pins[name]['record_sha256'],
                        'graded_config_sha256': pins[name]['graded_sha256'],
                        'qualification_config_sha256': pins[name]['qualification_sha256'],
                        'release': False, 'executed': False, 'status': 'STATIC_PROJECTION_ONLY'}
                 for name in ARMS},
        'engagement_witness': {
            'required': True,
            'arms': ['08_query_swizzle', '09_query_swizzle_reduce12'],
            'not_required': {'10_lane_cell_on':
                             'swizzle is unreachable in this arm because lane-cell is on, so there is no swizzle engagement to witness'},
            'receipt_field': 'request1_per_query_witness',
            'must_show_path': 'per_query',
            'must_show_declined_path': 'batched_slots',
            'must_show_ordinal': 1,
            'rule': 'A missing, ambiguous, wrong-mode or late-only request-1 witness refuses the arm and withholds leg 2; timing cannot prove engagement.',
        },
        'evidence': {
            'arm_boot_config_01': {'path': str(ARM01), 'sha256': digest(ARM01)},
            'arm_definitions': {name: {'path': str(PART3E / spec['definition']),
                                       'sha256': digest(PART3E / spec['definition'])}
                                for name, spec in ARMS.items() if spec['definition']},
        },
        'executed': False,
        'lane': {'host': '127.0.0.1', 'port': 8009,
                 'sockets': [str(SOCKETS[0]), str(SOCKETS[1])],
                 'state': str(ROOT / 'run/trial-spill40-supervisor.json'),
                 'lock': str(ROOT / 'run/trial-spill40.lock')},
        'qualification_receipts': {name: None for name in ARMS},
        'release': False,
        'schema': 'query-swizzle-extension-binding-v1',
        'trial_launcher': {'bytes': LAUNCHER.stat().st_size, 'path': str(LAUNCHER), 'sha256': digest(LAUNCHER)},
        'trial_server': {'bytes': SERVER_BYTES, 'path': str(WORK / 'serve/server.py'), 'sha256': SERVER_SHA},
        'tuning_table': {'bytes': TABLE_BYTES, 'path': str(ROOT / 'tuning/gfx906-down-dense-v1.txt'), 'sha256': TABLE_SHA},
        'workload': {'conversation_cache_mib': 0,
                     'graded_legs': ['warmup', 'warm_repeat_1', 'warm_repeat_2', 'warm_repeat_3', 'warm_repeat_4'],
                     'helper': True, 'loop_passes': 2,
                     'memory': ['per-card VRAM', 'peak host RSS', 'minimum MemAvailable', 'peak swap'],
                     'messages_sha256': '1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581',
                     'prompt_cache': 0, 'rendered_prompt_tokens': 154734, 'retries': 0,
                     'speed_body_sha256': 'ec98ceef55f7d9f0fc048e2a713dd81df27174acdc362a2b893498e0029806eb',
                     'temperature': 1.0, 'warmup_is_graded': True},
    }
    dump_record(plan, EXT / 'binding_plan.json')
    print('PIN_RECORD_SHA')
    for name in ARMS:
        print(f"    '{name}': '{pins[name]['record_sha256']}',")
    print('PIN_ROLE_CONFIG_SHA')
    for name in ARMS:
        print(f"    ('{name}', 'graded'): '{pins[name]['graded_sha256']}',")
        print(f"    ('{name}', 'qualification'): '{pins[name]['qualification_sha256']}',")


main()
