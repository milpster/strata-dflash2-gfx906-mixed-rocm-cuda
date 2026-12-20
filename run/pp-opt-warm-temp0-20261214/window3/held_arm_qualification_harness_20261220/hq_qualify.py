"""Operator-side qualification window for held arms 03/06/07/08/09/10.

Offline-built. Execution is a separate approved live operator step; nothing here runs by itself.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import sys
import time

sys.dont_write_bytecode = True

import hq_common as C
import hq_evidence as E

admission = C.admission
wr = C.window_runner
MODEL = wr.MODEL
CHAT = wr.CHAT
PROBE_CONTENT = ' '.join(['hello'] * 53)
PROBE_TOKENS = 65
SERVER_PROMPT_RE = re.compile(r'strata serve: (?:session \d+: )?prompt (\d+) tokens = (\d+) reused \+ (\d+)')
SYSTEM_PROMPT_TOKENS = 65


class QualificationRefusal(C.HarnessRefusal):
    pass


def need_q(ok, code, detail):
    if not ok:
        raise QualificationRefusal(f'{code}: {detail}')


def write_bytes_new(path, raw, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def rel_path(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def file_ref(path, root):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return {'path': rel_path(path, root), 'sha256': C.sha_bytes(raw), 'bytes': len(raw)}


def load_json_file(path, code):
    try:
        return json.loads(Path(path).read_bytes())
    except (OSError, ValueError) as exc:
        raise QualificationRefusal(f'{code}: cannot read JSON {path}: {exc}') from exc


def read_owner_file(path, code, limit=131072):
    path = Path(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            need_q(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o022,
                   code, f'not an owner-controlled regular file: {path}')
            raw = stream.read(limit + 1)
    except OSError as exc:
        raise QualificationRefusal(f'{code}: cannot read {path}: {exc}') from exc
    need_q(len(raw) <= limit, code, f'file too large: {path}')
    return raw


def probe_payload():
    return {'model': MODEL,
            'messages': [{'role': 'user', 'content': PROBE_CONTENT}],
            'max_tokens': 1,
            'temperature': 0,
            'stream': False,
            'chat_template_kwargs': {'enable_thinking': False}}


def probe_count():
    counter = wr.load_pack_counter(C.RUN / 'port0218-server')
    return counter(probe_payload())


def parse_proc_environ(pid):
    raw = (Path('/proc') / str(pid) / 'environ').read_bytes()
    need_q(raw.endswith(b'\0'), 'REFUSE_QUALIFICATION_PROBE', 'engine environment is unreadable')
    env = {}
    for entry in raw[:-1].split(b'\0'):
        text = os.fsdecode(entry)
        key, sep, value = text.partition('=')
        if sep:
            env[key] = value
    return env


RUNTIME_ENV_KEYS = ('LD_LIBRARY_PATH', 'HSA_OVERRIDE_GFX_VERSION', 'AMD_LOG_LEVEL', 'AMD_LOG_MASK',
                    'AMD_LOG_LEVEL_FILE', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'LD_PRELOAD',
                    'STRATA_PREFILL_ATOMICS', 'STRATA_ROCBLAS_TUNING', 'STRATA_ROCBLAS_VERBOSE',
                    'STRATA_SELECT_SIMT', 'STRATA_IQ_DEQUANT_GFX906_PAIRS', 'STRATA_ATTN_LANECELL',
                    'STRATA_GFX906_ATTN_QUERY_SWIZZLE', 'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE',
                    'STRATA_GFX906_ATTN_REDUCE12', 'STRATA_GFX906_ATTN_REDUCE12_TRACE',
                    'STRATA_HIP_PROMPT_F16', 'STRATA_PREFILL_MMQ', 'STRATA_PF_GEMM', 'STRATA_WMMA_GEMM')


def env_snapshot(cfg, env):
    keys = set(cfg.get('env', {})) | set(cfg.get('env_unset', [])) | set(RUNTIME_ENV_KEYS)
    keys |= {key for key in env if key.startswith('STRATA_')}
    return {key: env.get(key) for key in sorted(keys)}


def qualification_config(number, log):
    name = C.ARM_NAMES[number]
    record = C.record_for(number)
    role = 'qualification'
    binding = record['roles'][role]
    source = admission.arm_dir(name) / f'{name}.qualification.config.json'
    need_q(Path(binding['config_path']) == source and source.is_file() and not source.is_symlink(),
           'REFUSE_BINDING_DRIFT', f'qualification config coordinate differs: {source}')
    raw = source.read_bytes()
    need_q(C.sha_bytes(raw) == binding['config_sha256'] == admission.ROLE_CONFIG_SHA[(name, role)],
           'REFUSE_BINDING_DRIFT', f'qualification config digest differs: {source}')
    trial_bytes, argv, _ = wr.binding_config(record, name, role, log)
    derived = json.loads(trial_bytes)
    if number == '06':
        derived.setdefault('env', {})['STRATA_ROCBLAS_VERBOSE'] = '1'
        derived['env_unset'] = [key for key in derived.get('env_unset', []) if key != 'STRATA_ROCBLAS_VERBOSE']
        trial_bytes = (json.dumps(derived, indent=1) + '\n').encode('utf-8')
    cfg = json.loads(trial_bytes)
    return record, raw, trial_bytes, argv, cfg


def load_qualification_arm(path, expected_sha, log, number):
    name = C.ARM_NAMES[number]
    source = admission.arm_dir(name) / f'{name}.qualification.config.json'
    need_q(path == source, 'REFUSE_BINDING_DRIFT', f'not the accepted qualification config: {path}')
    record, source_raw, trial_bytes, argv, cfg = qualification_config(number, log)
    need_q(number in admission.QUALIFY and record.get('qualification_required') is True
           and record.get('release') is False and record.get('executed') is False
           and record.get('status') == 'STATIC_PROJECTION_ONLY',
           'REFUSE_BINDING_DRIFT', f'{name} is not a held qualification-required projection')
    need_q(expected_sha == record['engine']['sha256'], 'REFUSE_BINDING_DRIFT', f'{name} engine pin differs')
    need_q(record['roles']['qualification']['environment']['full_environment_status'] == 'HOLD',
           'REFUSE_BINDING_DRIFT', f'{name} environment is not held')
    atomics, tuning, simt = admission.FEATURE_ENV[name]
    env = {**cfg['env'], **dict.fromkeys(cfg.get('env_unset', []))}
    need_q(env.get('STRATA_PREFILL_ATOMICS') == atomics and env.get('STRATA_ROCBLAS_TUNING') == tuning
           and env.get('STRATA_SELECT_SIMT') == simt,
           'REFUSE_BINDING_DRIFT', f'{name} feature environment differs')
    if number == '06':
        need_q(env.get('STRATA_ROCBLAS_VERBOSE') == '1' and 'STRATA_ROCBLAS_VERBOSE' not in cfg.get('env_unset', []),
               'REFUSE_ARM06_EVIDENCE', 'derived probe config does not carry literal STRATA_ROCBLAS_VERBOSE=1')
    args = cfg['args']
    extra = record['engine_argv'][2 + len(args):]
    need_q(record['engine_argv'][2:2 + len(args)] == args
           and all(wr.option(args, key) == value for key, value in
                   (('--loop-passes', '2'), ('--prompt-cache', '0'), ('--conversation-cache-mib', '0'))),
           'REFUSE_REGIME_DRIFT', f'{name} argv differs from the accepted grading regime')
    need_q(extra.count('--layer-split') == 1 and all(wr.option(extra, key) == value for key, value in
           zip(('--expert-helper-socket', '--expert-helper-socket2'), map(str, wr.TRIAL_SOCKETS))),
           'REFUSE_TRIAL_SOCKET_MISMATCH', f'{name} accepted argv does not carry the pinned trial sockets')
    exe = Path(cfg['exe'])
    size = record['engine']['bytes']
    need_q(exe.is_absolute() and exe.is_file() and os.access(exe, os.X_OK),
           'REFUSE_ENGINE_MISSING', f'engine missing/not executable: {exe}')
    need_q(exe.stat().st_size == size and wr.digest(exe) == expected_sha,
           'REFUSE_ENGINE_MISSING', f'engine digest mismatch: {exe}')
    helper = Path(record['helper']['path'])
    need_q(helper.is_file() and wr.digest(helper) == record['helper']['sha256'],
           'REFUSE_HELPER_MISSING', f'helper digest mismatch: {helper}')
    server = Path(record['roles']['qualification']['server_argv'][1])
    need_q(server.is_file() and wr.digest(server) == admission.SERVER_SHA,
           'REFUSE_SERVER_MISSING', f'server digest mismatch: {server}')
    need_q(cfg.get('port') == 8009 and cfg.get('host') == '127.0.0.1', 'REFUSE_REGIME_DRIFT', 'wrong arm listener')
    log = Path(log)
    need_q(log.is_absolute() and log == log.resolve() and wr.absent(log),
           'REFUSE_ARM_LOG', f'arm log must be an unused absolute path: {log}')
    launch = {'argv': [str(wr.TRIAL_LAUNCH)], 'cwd': str(C.ROOT),
              'environment_set': record['roles']['qualification']['environment']['launcher_set'],
              'helper': str(helper), 'helper_sha256': record['helper']['sha256'],
              'server_sha256': admission.SERVER_SHA, 'launcher_sha256': admission.LAUNCHER_SHA}
    arm = wr.Arm(source, admission.arm_dir(name) / f'{name}.record.json', C.sha_bytes(trial_bytes), exe,
                 expected_sha, env, argv, log, launch, trial_bytes, C.sha_bytes(source_raw))
    return arm, cfg


def bind_engine_log(path, fd, offset, previous_inode, preexisting, launch_started, parent):
    need_q(path.is_file() and not path.is_symlink() and path.parent == Path(parent),
           'REFUSE_ARM_IDENTITY', 'unowned engine log')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        info = os.fstat(stream.fileno())
        inode = (info.st_dev, info.st_ino)
        peer = fd.stat()
        need_q((peer.st_dev, peer.st_ino) == inode, 'REFUSE_ARM_IDENTITY',
               'engine log inode does not match live peer descriptor')
        need_q(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and
               (inode == previous_inode if previous_inode else
                inode not in preexisting and wr.file_birth_time(stream.fileno()) >= launch_started),
               'REFUSE_ARM_IDENTITY', 'stale or replaced engine log')
        stream.seek(offset)
        chunk = stream.read()
    need_q(bool(chunk), 'REFUSE_ARM_IDENTITY', 'missing fresh engine log bytes')
    return chunk, {'path': str(path), 'offset': offset, 'length': len(chunk),
                   'sha256': C.sha_bytes(chunk), 'device': inode[0], 'inode': inode[1]}


class QualificationHost(wr.Host):
    def preflight(self, args):
        need_q(args.host == os.uname().nodename, 'REFUSE_HOST', 'execution must be on the named production host')
        C.verify_frozen_packages()
        arms = []
        for index, (p, sha) in enumerate(args.arm, 1):
            source = wr.local_path(p)
            name = wr.arm_name(source)
            number = name[:2]
            need_q(number in C.ROLES and name == C.ARM_NAMES[number], 'REFUSE_UNKNOWN_ARM',
                   f'not a held qualification arm: {source}')
            log = wr.arm_engine_log(wr.local_path(args.out), index, source)
            arm, _ = load_qualification_arm(source, sha, log, number)
            arms.append(arm)
        need_q(self.ss and hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'),
               'REFUSE_PRESTART', 'ss and pidfd support required')
        helper = wr.LAUNCHER_BIN / 'rpcw-cuda/strata-expert-helper'
        launcher_exe = wr.LAUNCHER_BIN / 'rpcw-hip/strata'
        for path in (wr.LAUNCH, wr.STOP, C.ROOT / '.venv/bin/python', helper, launcher_exe):
            need_q(path.is_file() and os.access(path, os.X_OK), 'REFUSE_PRESTART', f'missing executable: {path}')
        need_q(all(shutil.which(cmd) for cmd in ('bash', 'jq', 'nice', 'pgrep', 'tail', 'timeout', 'stat')),
               'REFUSE_PRESTART', 'launcher/stop command missing')
        need_q({3, 5, 7, 9, 11, 13, 15} <= os.sched_getaffinity(0), 'REFUSE_PRESTART', 'stage CPU set unavailable')
        need_q(wr.digest(wr.ARCHIVE) == wr.ARCHIVE_SHA and wr.digest(wr.PHASE0) == wr.PHASE0_SHA
               and wr.digest(wr.SAMPLER) == wr.SAMPLER_SHA and wr.digest(wr.CHECKLIST) == wr.CHECKLIST_SHA,
               'REFUSE_PRESTART', 'archived evidence/runner/sampler drift')
        need_q(wr.digest(wr.LAUNCH) == wr.RESTORE_LAUNCH_SHA and wr.digest(wr.RESTORE_CONFIG) == wr.RESTORE_CONFIG_SHA
               and wr.digest(launcher_exe) == wr.RESTORE_EXE_SHA and wr.digest(helper) == wr.HELPER_SHA,
               'REFUSE_PRESTART', 'restore config/engine/helper digest mismatch')
        need_q((C.RUN / 'port0218-server/serve/server.py').is_file()
               and Path('/mnt/srcds/dflash2/artifacts/inco-dflash2-q4_0.gguf').is_file(),
               'REFUSE_PRESTART', 'launcher dependencies missing')
        need_q(len({a.path for a in arms}) == len(arms) == len({a.log for a in arms}),
               'REFUSE_PRESTART', 'duplicate arm config or log')
        need_q(all(wr.absent(a.log) for a in arms), 'REFUSE_PRESTART', 'arm logs are no longer fresh')
        try:
            count = probe_count()
        except Exception as exc:
            raise QualificationRefusal(f'REFUSE_QUALIFICATION_PROBE: tokenizer count failed: {exc}') from exc
        need_q(count == PROBE_TOKENS, 'REFUSE_QUALIFICATION_PROBE',
               f'probe payload must be {PROBE_TOKENS} tokens after chat templating, got {count}')
        return arms

    def identity(self, arm, output, process, data):
        if arm is None:
            return super().identity(arm, output, process, data)
        refusal = 'REFUSE_ARM_IDENTITY'
        state_path = wr.TRIAL_STATE
        config = arm.path
        config_sha = arm.sha
        engine_sha = arm.engine_sha
        helper_sha = arm.launch['helper_sha256']
        launcher = wr.TRIAL_LAUNCH
        sockets = tuple(map(str, wr.TRIAL_SOCKETS))
        expected_lock = wr.TRIAL_LOCK
        number = arm.sidecar.name[:2]
        record = C.record_for(number)
        name = record['arm']
        try:
            current, live = wr.owner(state_path, process.pid)
            need_q(live and current.get('state') == 'attached' and current.get('generation') == data.get('generation') == 1
                   and current.get('attached_at', 0) >= self.launch_started_at,
                   refusal, 'not a fresh first attached generation')
            raw_config = config.read_bytes()
            cfg = json.loads(raw_config)
            sup_argv = live[2]
            wr.lane_need(wr.option_is(sup_argv, '--lock', str(expected_lock))
                         and wr.option_is(sup_argv, '--state', str(state_path)), 'live supervisor state/lock', True)
            need_q(wr.option_is(sup_argv, '--config', str(config)) and wr.option(sup_argv, '--launcher') == str(launcher),
                   refusal, 'supervisor launcher/config mismatch')
            peers, actual_argv = {}, {}
            for peer in ('engine', 'helper', 'server'):
                pid = current[f'{peer}_pid']
                start = str(current[f'{peer}_start'])
                need_q(pid == data[f'{peer}_pid'], refusal, f'{peer} PID changed since readiness')
                wr.fresh_peer(pid, start, str(data[f'{peer}_start']), live[1])
                actual_argv[peer] = wr.cmdline(pid)
                peers[peer] = {'pid': pid, 'start_ticks': start}
            launcher_pid = current.get('launcher_pid')
            launcher_start = wr.ticks(launcher_pid) if isinstance(launcher_pid, int) and launcher_pid > 1 else None
            need_q(launcher_start is not None and int(launcher_start) >= int(live[1]), refusal,
                   'launcher process identity missing')
            engine, helper, server = (actual_argv[k] for k in ('engine', 'helper', 'server'))
            listener = self.listener_owned(peers['server']['pid'])
            wr.require_live_lane(cfg, sup_argv, actual_argv, sockets, listener, True)
            wr.lane_need(self.health(), 'selected HTTP owner did not answer loaded /health', True)
            need_q(C.sha_bytes(raw_config) == config_sha, refusal, 'live config digest mismatch')
            engine_log = arm.log
            need_q(engine_log == output / 'engine.log' and Path(current['engine_stderr_log']).resolve() == engine_log.resolve()
                   and engine_log.is_file() and not engine_log.is_symlink(),
                   refusal, 'unowned engine log')
            proc = Path('/proc') / str(peers['engine']['pid'])
            need_q(wr.digest(proc / 'exe') == engine_sha and wr.digest(Path(cfg['exe'])) == engine_sha,
                   refusal, 'live engine digest mismatch')
            need_q(wr.digest(Path('/proc') / str(peers['helper']['pid']) / 'exe') == helper_sha,
                   refusal, 'live helper digest mismatch')
            server_script = Path(arm.launch['environment_set']['STRATA_PROD_WORK']) / 'serve/server.py'
            need_q(len(server) >= 2 and server[1] == str(server_script)
                   and wr.option_is(server, '--config', str(config)) and wr.option_is(server, '--engine', 'strata'),
                   refusal, 'live server script/config/engine mismatch')
            need_q(engine[:2] == [cfg['exe'], '--serve'] and engine == arm.argv, refusal, 'live engine argv mismatch')
            scripts = {'server': str(server_script),
                       'supervisor': str(C.ROOT / 'tools/mixed_gpu/pair_supervisor.py')}
            supervisor = {'pid': live[0], 'start_ticks': live[1]}
            files = wr.process_file_identities(peers, supervisor, scripts)
            live_env = parse_proc_environ(peers['engine']['pid'])
            environment = {**arm.env, 'STRATA_START_RETRIES': wr.START_RETRIES,
                           'STRATA_LOG_TOKENS': str(output / 'tokens.txt'), 'STRATA_PROD_CONFIG': str(config)}
            need_q(all(live_env.get(key) == value for key, value in environment.items()),
                   refusal, 'live environment does not match arm')
            features = wr.require_live_feature_env(name, live_env)
            snapshot = env_snapshot(cfg, live_env)
            logs, started = {}, []
            for log_name, path, offset in (('engine', engine_log, self.engine_log_boundary),
                                            ('server', Path(current['engine_log']), 0),
                                            ('helper', Path(current['helper_log']), 0)):
                fd = Path('/proc') / str(peers[log_name]['pid']) / 'fd' / ('2' if log_name == 'engine' else '1')
                if log_name == 'engine':
                    need_q(path == output / 'engine.log', refusal, 'unexpected engine log path')
                    chunk, logs[log_name] = bind_engine_log(path, fd, offset, self.engine_log_inode,
                                                            self.prior_log_inodes, self.launch_started_at, output)
                else:
                    chunk, logs[log_name] = wr.bound_log(path, fd, offset, None,
                                                          self.prior_log_inodes, self.launch_started_at)
                logs[log_name].update(peers[log_name])
                if log_name == 'engine':
                    started = [ln for ln in chunk.replace(b'\0', b'').decode(errors='replace').splitlines()
                               if 'engine started:' in ln]
            launcher_log = output / 'logs/launcher.log'
            need_q(launcher_log.is_file() and not launcher_log.is_symlink(), refusal, 'launcher log missing')
            need_q(len(started) == 1 and started[0].split('engine started:', 1)[1].split() == engine,
                   refusal, 'fresh boot marker does not match live argv')
            need_q(wr.ticks(live[0]) == live[1] and all(wr.ticks(p['pid']) == p['start_ticks'] for p in peers.values())
                   and wr.ticks(launcher_pid) == launcher_start
                   and json.loads(state_path.read_text()).get('generation') == current['generation'],
                   refusal, 'process replaced during identity capture')
            identity = {'state': current, 'state_path': str(state_path), 'supervisor': supervisor,
                        'launcher': {'pid': launcher_pid, 'start_ticks': launcher_start},
                        'scripts': scripts, 'process_files': files, 'peers': peers, 'argv': engine,
                        'peer_argv': actual_argv, 'supervisor_argv': sup_argv, 'listener': listener,
                        'env': environment, 'live_engine_env': snapshot, 'live_env_sha256': C.sha_obj(snapshot),
                        'engine_sha256': engine_sha, 'helper_sha256': helper_sha, 'config': str(config),
                        'config_sha256': config_sha, 'launcher_sha256': wr.digest(launcher), 'port': 8009,
                        'sockets': list(sockets), 'boot_logs': logs, 'started_lines': started,
                        'live_feature_env': features, 'source_config_sha256': arm.source_sha,
                        'launcher_log': str(launcher_log)}
            (output / 'records/boot_log_markers.txt').write_text('\n'.join(started) + '\n')
            wr.write_json(output / 'arm-identity.json', identity)
        except wr.TrialSocketMismatch:
            raise
        except Exception as exc:
            raise RuntimeError(f'{refusal}: {exc}') from exc
        return identity

    def stop_arm(self, process, saved):
        data, live = wr.owner(wr.TRIAL_STATE, process.pid)
        peers = set()
        for row in (data, saved or {}):
            for name in ('engine', 'helper', 'server'):
                if row.get(name + '_pid') and row.get(name + '_start'):
                    peers.add((row[name + '_pid'], str(row[name + '_start'])))
        if live:
            self.end_supervisor(wr.TRIAL_STATE, live)
        process.wait(timeout=5)
        deadline = time.monotonic() + 15
        while any(wr.ticks(pid) == start for pid, start in peers):
            need_q(time.monotonic() < deadline, 'REFUSE_DRAIN', 'arm peers still live after supervisor stop')
            time.sleep(0.2)
        return peers

    def drain_quiet(self, peers):
        need_q(all(wr.ticks(pid) != start for pid, start in peers), 'REFUSE_DRAIN', 'arm peers still live')
        self.quiet(self.before, peers)
        absence = self.trial_lane_absence()
        need_q(all(absence.values()), 'REFUSE_DRAIN', 'trial lane artifacts remain')
        return absence


def response_ok(code, response):
    return E.response_ok(code, response, MODEL)


def probe_result_record(probe_rec):
    response = probe_rec.get('response') if isinstance(probe_rec.get('response'), dict) else {}
    choices = response.get('choices')
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    return {'ok': probe_rec.get('ok'), 'http_status': probe_rec.get('http_status'),
            'response_sha256': probe_rec.get('response_sha256'),
            'model': response.get('model'), 'finish_reason': choice.get('finish_reason'),
            'usage': probe_rec.get('usage')}


DEVICE_PROVENANCE = 'gfx906-pinned'
HANDLE_PROVENANCE = 'rocblas-handle-1'


def parse_engine_prompt_spans(engine_log, offset_before, offset_after):
    raw = Path(engine_log).read_bytes()
    segment = raw[offset_before:offset_after]
    found = []
    position = offset_before
    for raw_line in segment.splitlines(keepends=True):
        line = raw_line.decode('utf-8', errors='replace').replace('\x00', '').rstrip('\r\n')
        match = SERVER_PROMPT_RE.search(line)
        if match:
            found.append((tuple(map(int, match.groups())), [position, position + len(raw_line)]))
        position += len(raw_line)
    return found


def preflight_external_inputs(host, args, numbers):
    if '06' in numbers:
        need_q(args.arm06_witness is not None and args.arm06_parity is not None,
               'REFUSE_ARM06_EVIDENCE',
               'arm 06 requires both --arm06-witness and --arm06-parity before any stop')
        witness_path = Path(args.arm06_witness).resolve()
        info = E.load_arm06_witness_file(witness_path, 'REFUSE_ARM06_EVIDENCE')
        host.arm06_witness_rows = info['rows']
        host.arm06_witness_sha = C.sha_file(witness_path)
        parity_path = Path(args.arm06_parity).resolve()
        parity_raw = read_owner_file(parity_path, 'REFUSE_ARM06_EVIDENCE')
        try:
            parity = json.loads(parity_raw)
        except ValueError as exc:
            raise QualificationRefusal(f'REFUSE_ARM06_EVIDENCE: invalid parity JSON: {exc}') from exc
        parity = E.validate_arm06_parity(parity, parity_path.parent, 'REFUSE_ARM06_EVIDENCE')
        need_q(any(row['T'] == parity['T'] and row['solution'] == parity['down_solution']
                   and row['bucket'] == parity['bucket'] and row['row_type'] == 'numeric'
                   for row in info['accepted_down']), 'REFUSE_ARM06_EVIDENCE',
               'arm 06 parity witness does not match an accepted down dispatch')
        host.arm06_parity = parity
        host.arm06_parity_sha = C.sha_file(parity_path)
    else:
        host.arm06_witness_rows = None
        host.arm06_parity = None
    if '07' in numbers:
        need_q(args.arm07_evidence is not None, 'REFUSE_ARM07_GATE',
               'arm 07 requires --arm07-evidence DIR before any stop')
        bundle_dir = Path(args.arm07_evidence).resolve()
        E.validate_arm07_bundle(bundle_dir, 'REFUSE_ARM07_GATE')
        host.arm07_evidence = bundle_dir
    else:
        host.arm07_evidence = None


def send_probe(host, output, identity):
    payload = probe_payload()
    raw = C.canonical(payload)
    payload_path = output / 'records/probe-request-payload.json'
    write_bytes_new(payload_path, raw)
    engine_log = Path(identity['boot_logs']['engine']['path'])
    engine_before = engine_log.stat().st_size
    started = time.time()
    code, response, error, seconds = host.request(CHAT, raw, timeout=1800)
    finished = time.time()
    engine_after = engine_log.stat().st_size
    record = {'request_number': 1, 'request_id': 'request-1', 'payload_path': rel_path(payload_path, Path(host.out)),
              'payload_sha256': C.sha_bytes(raw), 'payload_bytes': len(raw), 'http_status': code,
              'response': response, 'response_sha256': C.sha_obj(response), 'error': error,
              'seconds': seconds, 'request_started_unix': started, 'request_finished_unix': finished,
              'engine_log_offset_before': engine_before, 'engine_log_offset_after': engine_after,
              'ok': response_ok(code, response), 'usage': (response or {}).get('usage') if isinstance(response, dict) else None}
    wr.write_json(output / 'records/probe-request.json', record)
    return record, payload_path, raw, engine_before, engine_after


def pick_records_from_log(log_path, offset_before):
    raw = Path(log_path).read_bytes()
    lines = raw[offset_before:].decode('utf-8', errors='replace').replace('\x00', '').splitlines()
    picks = []
    for index, line in enumerate(lines, 1):
        match = E.PICK_RE.fullmatch(line)
        if match:
            solution, t, n, k, ldy = map(int, match.groups())
            picks.append({'solution': solution, 'T': t, 'N': n, 'K': k, 'ldy': ldy, 'line': index})
    return picks


def log_snapshot_ref(path, root):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return {'path': rel_path(path, root), 'sha256': C.sha_bytes(raw), 'bytes': len(raw)}


def parse_engine_prompt(engine_log, offset):
    raw = Path(engine_log).read_bytes()[offset:]
    text = raw.decode('utf-8', errors='replace').replace('\x00', '')
    found = []
    for line in text.splitlines():
        match = SERVER_PROMPT_RE.search(line)
        if match:
            found.append(tuple(map(int, match.groups())))
    return found


def common_observation(host, arm, output, number, identity, started, finished, drain):
    name = C.ARM_NAMES[number]
    identity_path = output / 'arm-identity.json'
    identity_raw = identity_path.read_bytes()
    live_env = identity['live_engine_env']
    processes = {'supervisor': [identity['supervisor']['pid'], int(identity['supervisor']['start_ticks'])],
                 'launcher': [identity['launcher']['pid'], int(identity['launcher']['start_ticks'])],
                 'engine': [identity['peers']['engine']['pid'], int(identity['peers']['engine']['start_ticks'])],
                 'helper': [identity['peers']['helper']['pid'], int(identity['peers']['helper']['start_ticks'])],
                 'server': [identity['peers']['server']['pid'], int(identity['peers']['server']['start_ticks'])]}
    logs = {key: str(identity['boot_logs'][key]['path']) for key in ('engine', 'helper', 'server')}
    logs['launcher'] = identity['launcher_log']
    need_q(len(set(logs.values())) == 4, 'REFUSE_IDENTITY', 'receipt log identities are not four distinct paths')
    return {
        'schema': 'held-arm-qualification-observation-v1',
        'arm': name,
        'number': number,
        'live_evidence': True,
        'source_config_sha256': identity['source_config_sha256'],
        'runtime_config_sha256': identity['config_sha256'],
        'runtime_config_path': str(Path(identity['config'])),
        'identity': {'path': rel_path(identity_path, host.out), 'sha256': C.sha_bytes(identity_raw),
                     'bytes': len(identity_raw)},
        'processes': processes,
        'logs': logs,
        'started': started,
        'finished': finished,
        'live_engine_env': live_env,
        'live_env_sha256': identity['live_env_sha256'],
        'drain': drain,
    }


def build_arm03(host, arm, output, number, identity, probe_rec, started, drain, log_root, earlier_obs=None):
    engine_log = Path(identity['boot_logs']['engine']['path'])
    logref = log_snapshot_ref(engine_log, log_root)
    cfg = json.loads(Path(identity['config']).read_bytes())
    snapshot = identity['live_engine_env']
    atomics = {'STRATA_PREFILL_ATOMICS': 'not_allowed', 'table': None, 'log': logref,
               'observed_env': {k: snapshot.get(k) for k in ('STRATA_PREFILL_ATOMICS', 'STRATA_ROCBLAS_TUNING',
                                                             'STRATA_SELECT_SIMT')}}
    atomics_path = output / 'records/atomics-evidence.json'
    wr.write_json(atomics_path, atomics)
    profile = {'feature_env': {'STRATA_PREFILL_ATOMICS': 'not_allowed', 'STRATA_ROCBLAS_TUNING': None,
                               'STRATA_SELECT_SIMT': None},
               'engine_sha256': identity['engine_sha256'],
               'source_config_sha256': identity['source_config_sha256'],
               'table_absent': snapshot.get('STRATA_ROCBLAS_TUNING') is None,
               'simt_absent': snapshot.get('STRATA_SELECT_SIMT') is None,
               'table_path_absent': 'STRATA_ROCBLAS_TUNING' not in cfg.get('env', {}),
               'simt_path_absent': 'STRATA_SELECT_SIMT' not in cfg.get('env', {})}
    profile_path = output / 'records/default-profile.json'
    wr.write_json(profile_path, profile)
    obs = common_observation(host, arm, output, number, identity, started, int(time.time()), drain)
    obs['probe_result'] = probe_result_record(probe_rec)
    obs['atomics_evidence'] = atomics
    obs['default_profile'] = profile
    obs['evidence_refs'] = {'atomics_evidence': file_ref(atomics_path, log_root),
                            'default_profile': file_ref(profile_path, log_root)}
    return obs


def build_arm06(host, arm, output, number, identity, probe_rec, started, drain, log_root, earlier_obs):
    engine_log = Path(identity['boot_logs']['engine']['path'])
    logref = log_snapshot_ref(engine_log, log_root)
    for key in ('device', 'inode'):
        if key in identity['boot_logs']['engine']:
            logref[key] = identity['boot_logs']['engine'][key]
    payload_path = output / 'records/probe-request-payload.json'
    payload_sha = C.sha_bytes(payload_path.read_bytes())
    prompt_lines = parse_engine_prompt(engine_log, 0)
    span_info = parse_engine_prompt_spans(engine_log, probe_rec['engine_log_offset_before'],
                                          probe_rec['engine_log_offset_after'])
    matching = [item for item in span_info if item[0] == (PROBE_TOKENS, 0, PROBE_TOKENS)]
    need_q(len(matching) == 1, 'REFUSE_ARM06_EVIDENCE',
           'request-1 serve line must show exactly one 65-token read with zero reuse')
    reused = matching[0][0][1]
    read = matching[0][0][2]
    serve_spans = [span for _, span in span_info]
    snapshot = identity['live_engine_env']
    probe_request_path = output / 'records/probe-request.json'
    req = {
        'request_id': 'request-1',
        'payload_path': rel_path(payload_path, log_root),
        'payload_sha256': payload_sha,
        'http_status': probe_rec['http_status'],
        'reused_tokens': reused,
        'read_tokens': read,
        'executable_sha256': identity['engine_sha256'],
        'helper_sha256': identity['helper_sha256'],
        'table_sha256': C.sha_file(C.TABLE),
        'config_sha256': identity['config_sha256'],
        'engine_pid': identity['peers']['engine']['pid'],
        'engine_start_ticks': int(identity['peers']['engine']['start_ticks']),
        'device_provenance': DEVICE_PROVENANCE,
        'handle_provenance': HANDLE_PROVENANCE,
        'effective_child_env': snapshot,
        'engine_log': logref,
        'engine_prompt_records': prompt_lines,
        'serve_line_spans': serve_spans,
        'response_sha256': probe_rec['response_sha256'],
        'usage': probe_rec.get('usage'),
        'engine_log_offset_before': probe_rec['engine_log_offset_before'],
        'engine_log_offset_after': probe_rec['engine_log_offset_after'],
    }
    req_path = output / 'records/verbose_engagement_request.json'
    wr.write_json(req_path, req)
    probe_config = file_ref(Path(identity['config']), log_root)
    raw_bytes = engine_log.read_bytes()
    raw_text = raw_bytes.decode('utf-8', errors='replace').replace('\x00', '')
    summaries = []
    for line in raw_text.splitlines():
        match = E.SUMMARY_RE.fullmatch(line)
        if match:
            summaries.append([int(match.group(1)), int(match.group(2))])
    launches = sum(row[0] for row in summaries)
    fallbacks = sum(row[1] for row in summaries)
    shutdown = {'schema': 'tuned-shutdown-evidence-v1', 'tuned_launches': launches,
                'fallbacks': fallbacks, 'summaries': summaries,
                'engine_log_sha256': logref['sha256'],
                'request_digest': C.sha_file(req_path)}
    shutdown_path = output / 'records/tuned_shutdown_evidence.json'
    wr.write_json(shutdown_path, shutdown)
    if host.arm06_witness_rows is None:
        raise QualificationRefusal('REFUSE_ARM06_EVIDENCE: approved per-dispatch witness missing')
    rows = [dict(row) for row in host.arm06_witness_rows]
    dispatch_bytes = b''.join((json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode('ascii')
                              for row in rows)
    dispatch_path = output / 'records/verbose_engagement_dispatches.jsonl'
    write_bytes_new(dispatch_path, dispatch_bytes)
    dispositions = dict.fromkeys(E.ARM06_DISPOSITIONS, 0)
    for row in rows:
        key = row.get('disposition', 'unobservable')
        dispositions[key] = dispositions.get(key, 0) + 1
    request_rows = [row for row in rows if row.get('phase') == 'request']
    request_dispositions = dict.fromkeys(E.ARM06_DISPOSITIONS, 0)
    by_shape = {}
    for row in request_rows:
        key = row.get('disposition', 'unobservable')
        request_dispositions[key] = request_dispositions.get(key, 0) + 1
        shape_key = f"{row.get('N')}/{row.get('K')}/{row.get('ldy')}"
        by_shape.setdefault(shape_key, dict.fromkeys(E.ARM06_DISPOSITIONS, 0))
        by_shape[shape_key][key] += 1
    down_accepted = [row for row in request_rows
                     if row.get('disposition') == 'accepted'
                     and (row.get('N'), row.get('K'), row.get('ldy')) == E.DOWN]
    matched_down = [{'ordinal': row.get('ordinal'), 'T': row.get('T'), 'N': row.get('N'),
                     'K': row.get('K'), 'ldy': row.get('ldy'), 'bucket': row.get('bucket'),
                     'row_line': row.get('row_line'), 'solution': row.get('solution')}
                    for row in down_accepted]
    coverage_complete = (bool(rows) and all(row.get('disposition') != 'unobservable' for row in rows)
                         and bool(down_accepted))
    accepted = dispositions.get('accepted', 0)
    passing = (coverage_complete
               and all(dispositions.get(k, 0) == 0 for k in
                       ('refused', 'default_bucket', 'miss', 'unobservable'))
               and fallbacks == 0 and launches > 0 and accepted == launches and bool(down_accepted))
    failed_reason = None if passing else (
        'strict verbose per-dispatch coverage is unobservable from stock log alone'
        if not coverage_complete else 'strict verbose acceptance counters are not clean')
    parity_override = getattr(host, 'arm06_parity', None)
    if parity_override is None:
        raise QualificationRefusal('REFUSE_ARM06_EVIDENCE: approved arm 06 parity witness missing')
    parity = parity_override
    parity_path = output / 'records/parity.json'
    wr.write_json(parity_path, parity)
    control_path = output / 'records/matched_03_control.json'
    control = {'matched': False, 'same_base_profile': False,
               'reason': 'arm 03 observation not present earlier in this qualification invocation'}
    if earlier_obs:
        obs03_path = Path(earlier_obs['_path'])
        raw03 = obs03_path.read_bytes()
        obs03 = json.loads(raw03)
        profile = obs03.get('default_profile') or {}
        feature_env = {'STRATA_PREFILL_ATOMICS': 'not_allowed', 'STRATA_ROCBLAS_TUNING': None,
                       'STRATA_ROCBLAS_VERBOSE': None}
        env_ok = all(obs03.get('live_engine_env', {}).get(k) == v for k, v in feature_env.items())
        matched = (obs03.get('number') == '03' and obs03.get('source_config_sha256')
                   == admission.ROLE_CONFIG_SHA[(C.ARM_NAMES['03'], 'qualification')] and env_ok
                   and profile.get('table_absent') is True and profile.get('simt_absent') is True)
        control = {'matched': matched, 'same_base_profile': matched,
                   'arm03_observation_path': rel_path(obs03_path, log_root),
                   'arm03_observation_sha256': C.sha_bytes(raw03),
                   'arm03_feature_env': {k: obs03.get('live_engine_env', {}).get(k) for k in feature_env}}
    wr.write_json(control_path, control)
    verdict = {
        'coverage_complete': coverage_complete,
        'status': 'pass' if passing else 'fail',
        'named_failure_reason': failed_reason,
        'fallbacks': fallbacks,
        'refusals': dispositions.get('refused', 0),
        'default_bucket_hits': dispositions.get('default_bucket', 0),
        'table_misses': dispositions.get('miss', 0),
        'unobservable_dispatches': dispositions.get('unobservable', 0),
        'accepted_dispatches': accepted,
        'accepted_down_dispatches': len(down_accepted),
        'request_digest': C.sha_file(req_path),
        'dispatch_witness': C.sha_bytes(dispatch_bytes),
        'parity_sha256': C.sha_file(parity_path),
        'matched_03_control_sha256': C.sha_file(control_path),
        'probe_config_sha256': probe_config['sha256'],
        'probe_request_sha256': C.sha_file(probe_request_path),
        'shutdown_evidence_sha256': C.sha_file(shutdown_path),
        'tuned_launches': launches,
        'shutdown_fallbacks': fallbacks,
        'first_two_refusals': sum(1 for row in rows if row.get('refusal_ordinal') in (1, 2)),
        'third_refusals': sum(1 for row in rows if row.get('refusal_ordinal') == 3),
        'shutdown_summaries': summaries,
        'disposition_counts': dispositions,
        'request_dispositions': request_dispositions,
        'request_counts_by_shape': by_shape,
        'matched_down_cases': matched_down,
        'stock_pick_count': len(prompt_lines),
        'witness_override': True,
        'evidence_sha256': {'request': C.sha_file(req_path),
                            'dispatches': C.sha_bytes(dispatch_bytes),
                            'parity': C.sha_file(parity_path),
                            'matched_03_control': C.sha_file(control_path),
                            'probe_request': C.sha_file(probe_request_path),
                            'probe_config': probe_config['sha256'],
                            'shutdown_evidence': C.sha_file(shutdown_path),
                            'engine_log': logref['sha256']},
    }
    verdict_path = output / 'records/verbose_engagement_verdict.json'
    wr.write_json(verdict_path, verdict)
    obs = common_observation(host, arm, output, number, identity, started, int(time.time()), drain)
    obs['probe_result'] = probe_result_record(probe_rec)
    obs['probe_config'] = probe_config
    obs['probe_config_sha256'] = probe_config['sha256']
    obs['evidence_payload'] = {'request': file_ref(req_path, log_root),
                               'dispatches': file_ref(dispatch_path, log_root),
                               'verdict': file_ref(verdict_path, log_root),
                               'parity': file_ref(parity_path, log_root),
                               'matched_03_control': file_ref(control_path, log_root),
                               'probe_request': file_ref(probe_request_path, log_root),
                               'shutdown_evidence': file_ref(shutdown_path, log_root)}
    return obs


def copy_gate_bundle(host, output, log_root):
    source = getattr(host, 'arm07_evidence', None)
    need_q(source and Path(source).is_dir(), 'REFUSE_ARM07_GATE',
           'arm 07 qualification requires --arm07-evidence DIR with the reviewed OFF/ON gate bundle')
    dest = output / 'records/device_gate'
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    copied = {}
    for path in sorted(Path(source).rglob('*')):
        if path.is_dir():
            continue
        rel = path.relative_to(source)
        need_q(len(rel.parts) <= 2 and '..' not in rel.parts, 'REFUSE_ARM07_GATE',
               f'unexpected nested gate bundle file: {rel}')
        raw = read_owner_file(path, 'REFUSE_ARM07_GATE', limit=64 * 1024 * 1024)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_bytes_new(target, raw)
        copied[str(rel)] = file_ref(target, log_root)
    names = ('verdict', 'off_dispatch', 'on_dispatch', 'parity', 'serving_evidence')
    refs = {}
    for name in names:
        need_q(f'{name}.json' in copied, 'REFUSE_ARM07_GATE', f'gate bundle lacks {name}.json')
        refs[name] = copied[f'{name}.json']
    return refs


def build_arm07(host, arm, output, number, identity, probe_rec, started, drain, log_root, earlier_obs=None):
    gate_refs = copy_gate_bundle(host, output, log_root)
    response = probe_rec.get('response') if isinstance(probe_rec.get('response'), dict) else {}
    choices = response.get('choices')
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    obs = common_observation(host, arm, output, number, identity, started, int(time.time()), drain)
    obs['probe_result'] = probe_result_record(probe_rec)
    obs['device_gate'] = gate_refs
    obs['serving_probe'] = {'http_status': probe_rec['http_status'],
                            'response_sha256': probe_rec['response_sha256'],
                            'ok': probe_rec['ok'], 'model': response.get('model'),
                            'finish_reason': choice.get('finish_reason'),
                            'usage': probe_rec.get('usage')}
    return obs


def trace_lines(engine_log, start, end):
    raw = Path(engine_log).read_bytes()
    segment = raw[start:end].decode('utf-8', errors='replace').replace('\x00', '')
    return segment.splitlines()


def swizzle_evidence(engine_log, offset_before, offset_after):
    lines = trace_lines(engine_log, offset_before, offset_after)
    swizzle, reduce12 = [], []
    for line in lines:
        match = E.SWIZZLE_RE.fullmatch(line)
        if match:
            swizzle.append(tuple(map(int, match.groups())))
        match = E.REDUCE12_RE.fullmatch(line)
        if match:
            reduce12.append(tuple(map(int, match.groups())))
    return swizzle, reduce12


def build_swizzle(host, arm, output, number, identity, probe_rec, started, drain, log_root, earlier_obs=None):
    name = C.ARM_NAMES[number]
    engine_log = Path(identity['boot_logs']['engine']['path'])
    offset_before = probe_rec['engine_log_offset_before']
    offset_after = probe_rec['engine_log_offset_after']
    logref = log_snapshot_ref(engine_log, log_root)
    swizzle, reduce12 = swizzle_evidence(engine_log, offset_before, offset_after)
    active = any(row[0] == 1 and row[1] > 0 and row[2] > 0 and row[3] == 1 and row[4] == 0 for row in swizzle)
    reduce_active = any(row[0] == 1 and row[1] == 1 and row[2] == 1 and row[3] > 0 and row[4] > 0
                        for row in reduce12)
    witness = {'served_path': 'per_query' if active else 'unobserved',
               'declined_path': 'batched_slots' if active else 'unobserved',
               'swizzle_mode': 'on' if active else 'unobserved',
               'lane_cell': '0',
               'requests': [1]}
    if number == '09':
        witness['reduce12_mode'] = 'on' if reduce_active else 'unobserved'
    record = {'request_number': 1, 'live_evidence': True,
              'live_env_sha256': identity['live_env_sha256'],
              'witness': witness,
              'trace': {'log': logref, 'request_offsets': [offset_before, offset_after], 'request_index': 1,
                        'swizzle_lines': [list(row) for row in swizzle],
                        'reduce12_lines': [list(row) for row in reduce12]}}
    witness_path = output / 'records/engagement_witness.json'
    wr.write_json(witness_path, record)
    response_sha = probe_rec['response_sha256']
    request_ok = bool(probe_rec['ok'])
    parity = {'status': 'pass' if request_ok else 'fail', 'request_index': 1,
              'response_sha256': response_sha, 'arm': name,
              'request_digest': C.sha_file(output / 'records/probe-request.json'),
              'http_status': probe_rec['http_status'], 'swizzle_observed': active,
              'reduce12_observed': reduce_active if number == '09' else None}
    parity_path = output / 'records/parity.json'
    wr.write_json(parity_path, parity)
    serving = {'status': 'pass' if request_ok else 'fail', 'engine_sha256': identity['engine_sha256'],
               'helper_sha256': identity['helper_sha256'], 'server_sha256': admission.SERVER_SHA,
               'http_status': probe_rec['http_status'], 'response_sha256': response_sha,
               'model': MODEL, 'request_payload_sha256': probe_rec['payload_sha256'],
               'response_usage': probe_rec.get('usage')}
    serving_path = output / 'records/serving_evidence.json'
    wr.write_json(serving_path, serving)
    arm01_sha = C.sha_file(admission.ARM01_CONFIG)
    need_q(arm01_sha == admission.ARM01_PIN, 'REFUSE_BINDING_DRIFT', 'frozen arm 01 control digest differs')
    arm01_env = json.loads(admission.ARM01_CONFIG.read_bytes()).get('env', {})
    control_ok = (str(arm01_env.get('STRATA_ATTN_LANECELL') if arm01_env.get('STRATA_ATTN_LANECELL') is not None else '0') != '1'
                  and arm01_env.get('STRATA_GFX906_ATTN_QUERY_SWIZZLE') is None
                  and arm01_env.get('STRATA_GFX906_ATTN_REDUCE12') is None)
    control = {'arm01_config_sha256': arm01_sha, 'swizzle_off_control': control_ok, 'matched': control_ok,
               'base_profile_note': 'arm 08/09 derived from arm 01 with only the swizzle delta'}
    control_path = output / 'records/matched_swizzle_off_control.json'
    wr.write_json(control_path, control)
    obs = common_observation(host, arm, output, number, identity, started, int(time.time()), drain)
    obs['probe_result'] = probe_result_record(probe_rec)
    obs['engagement_witness'] = file_ref(witness_path, log_root)
    obs['evidence_payload'] = {'parity': file_ref(parity_path, log_root),
                               'serving_evidence': file_ref(serving_path, log_root),
                               'matched_swizzle_off_control': file_ref(control_path, log_root),
                               'probe_request': file_ref(output / 'records/probe-request.json', log_root)}
    return obs


def build_arm10(host, arm, output, number, identity, probe_rec, started, drain, log_root, earlier_obs=None):
    name = C.ARM_NAMES[number]
    snapshot = identity['live_engine_env']
    env_ok = (snapshot.get('STRATA_ATTN_LANECELL') == '1'
              and snapshot.get('STRATA_GFX906_ATTN_QUERY_SWIZZLE') is None
              and snapshot.get('STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE') is None
              and snapshot.get('STRATA_GFX906_ATTN_REDUCE12') is None
              and snapshot.get('STRATA_GFX906_ATTN_REDUCE12_TRACE') is None)
    request_ok = bool(probe_rec['ok']) and env_ok
    response_sha = probe_rec['response_sha256']
    sw_off = {'status': 'pass' if request_ok else 'fail', 'lane_cell': '1',
              'swizzle_mode': 'off', 'reduce12_mode': 'off',
              'live_env_sha256': identity['live_env_sha256'], 'arm': name,
              'live_env_checks': {k: snapshot.get(k) for k in
                                  ('STRATA_ATTN_LANECELL', 'STRATA_GFX906_ATTN_QUERY_SWIZZLE',
                                   'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE',
                                   'STRATA_GFX906_ATTN_REDUCE12', 'STRATA_GFX906_ATTN_REDUCE12_TRACE')}}
    sw_path = output / 'records/swizzle_off_evidence.json'
    wr.write_json(sw_path, sw_off)
    parity = {'status': 'pass' if request_ok else 'fail', 'request_index': 1,
              'response_sha256': response_sha, 'arm': name,
              'http_status': probe_rec['http_status'],
              'request_digest': C.sha_file(output / 'records/probe-request.json')}
    parity_path = output / 'records/parity.json'
    wr.write_json(parity_path, parity)
    serving = {'status': 'pass' if request_ok else 'fail', 'engine_sha256': identity['engine_sha256'],
               'helper_sha256': identity['helper_sha256'], 'server_sha256': admission.SERVER_SHA,
               'http_status': probe_rec['http_status'], 'response_sha256': response_sha,
               'model': MODEL, 'request_payload_sha256': probe_rec['payload_sha256'],
               'response_usage': probe_rec.get('usage')}
    serving_path = output / 'records/serving_evidence.json'
    wr.write_json(serving_path, serving)
    obs = common_observation(host, arm, output, number, identity, started, int(time.time()), drain)
    obs['probe_result'] = probe_result_record(probe_rec)
    obs['evidence_payload'] = {'swizzle_off_evidence': file_ref(sw_path, log_root),
                               'parity': file_ref(parity_path, log_root),
                               'serving_evidence': file_ref(serving_path, log_root),
                               'probe_request': file_ref(output / 'records/probe-request.json', log_root)}
    return obs


BUILDERS = {'03': build_arm03, '06': build_arm06, '07': build_arm07, '08': build_swizzle, '09': build_swizzle, '10': build_arm10}


def read_authorization(path):
    raw = read_owner_file(path, 'REFUSE_RELEASE_NOT_AUTHORIZED')
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise QualificationRefusal(f'REFUSE_RELEASE_NOT_AUTHORIZED: authorization is not JSON: {exc}') from exc


def check_authorization(auth, host_name, qual_out, graded_out, numbers, now):
    need_q(isinstance(auth, dict) and auth.get('schema') == 'held-arm-qualification-authorization-v1'
           and auth.get('release') is False,
           'REFUSE_RELEASE_NOT_AUTHORIZED', 'authorization schema or release flag differs')
    need_q(auth.get('host') == host_name and auth.get('host'), 'REFUSE_RELEASE_NOT_AUTHORIZED', 'authorization host differs')
    need_q(auth.get('qualification_window') == str(qual_out) and auth.get('window') == str(graded_out),
           'REFUSE_RELEASE_NOT_AUTHORIZED', 'authorization window binding differs')
    need_q(isinstance(auth.get('expires_unix'), int) and auth['expires_unix'] > now,
           'REFUSE_RELEASE_NOT_AUTHORIZED', 'authorization has no current expiry')
    need_q(type(auth.get('owner_uid')) is int and auth['owner_uid'] == os.geteuid(),
           'REFUSE_RELEASE_NOT_AUTHORIZED', 'authorization owner differs from current user')
    for label in ('qualification_window_id', 'window_id'):
        need_q(isinstance(auth.get(label), str) and re.fullmatch(r'[0-9a-f]{32}', auth[label]) is not None,
               'REFUSE_RELEASE_NOT_AUTHORIZED', f'authorization {label} is invalid')
    need_q(auth.get('qualification_window_id') != auth.get('window_id'),
           'REFUSE_RELEASE_NOT_AUTHORIZED', 'qualification and graded window IDs coincide')
    need_q(auth.get('qualification_window') != auth.get('window'),
           'REFUSE_RELEASE_NOT_AUTHORIZED', 'qualification and graded output paths coincide')
    need_q(auth.get('arm_order') == list(numbers), 'REFUSE_RELEASE_NOT_AUTHORIZED',
           'authorization arm order differs from submitted order')
    expected_pins = C.compute_pins(numbers, host_name, auth['qualification_window_id'], qual_out,
                                   auth['window_id'], graded_out, owner_uid=auth['owner_uid'])
    need_q(auth.get('pins') == expected_pins, 'REFUSE_RELEASE_NOT_AUTHORIZED',
           'authorization pins do not match recomputed static pins')
    for number in numbers:
        name = C.ARM_NAMES[number]
        entry = (auth.get('arms') or {}).get(name)
        need_q(isinstance(entry, dict) and entry.get('release') is True,
               'REFUSE_RELEASE_NOT_AUTHORIZED', f'authorization does not release {name}')
        need_q(entry.get('engine_sha256') == C.record_for(number)['engine']['sha256'],
               'REFUSE_RELEASE_NOT_AUTHORIZED', f'authorization names another engine for {name}')
        source = admission.arm_dir(name) / f'{name}.qualification.config.json'
        need_q(entry.get('qualification_config_sha256') == C.sha_file(source)
               == admission.ROLE_CONFIG_SHA[(name, 'qualification')],
               'REFUSE_BINDING_DRIFT', f'authorization qualification config differs for {name}')
        opens, closes = entry.get('qualification_opens'), entry.get('qualification_closes')
        need_q(isinstance(opens, int) and isinstance(closes, int) and opens <= now <= closes,
               'REFUSE_QUALIFICATION_STALE', f'qualification interval does not cover now for {name}')


def execute_qualification(host, args):
    host.args = args
    qual_out = wr.local_path(args.out)
    graded_out = Path(args.graded_out).resolve()
    numbers = [wr.arm_name(Path(p))[:2] for p, _ in args.arm]
    need_q(len(set(numbers)) == len(numbers), 'REFUSE_ARM_ORDER', 'duplicate qualification arm')
    for number in numbers:
        need_q(number in C.ROLES, 'REFUSE_UNKNOWN_ARM', f'not a held qualification arm: {number}')
    if '06' in numbers:
        need_q('03' in numbers and numbers.index('03') < numbers.index('06'),
               'REFUSE_ARM_DEPENDENCY_ORDER', 'arm 06 requires arm 03 earlier in the same invocation')
    if '09' in numbers:
        need_q('08' in numbers and numbers.index('08') < numbers.index('09'),
               'REFUSE_ARM_DEPENDENCY_ORDER', 'arm 09 requires arm 08 earlier in the same invocation')
    now = int(time.time())
    auth = read_authorization(args.arm_authorization)
    check_authorization(auth, args.host, qual_out, graded_out, numbers, now)
    need_q(args.window_id == auth['qualification_window_id'], 'REFUSE_RELEASE_NOT_AUTHORIZED',
           'qualification --window-id differs from the authorization')
    preflight_external_inputs(host, args, numbers)
    arms = host.preflight(args)
    need_q(wr.absent(qual_out), 'REFUSE_QUALIFICATION_OUTPUT_EXISTS',
           f'qualification output must be fresh and absent: {qual_out}')
    wr.reserve_output(qual_out)
    try:
        (qual_out / 'restore-launch.log').touch(exist_ok=False)
        arm_outputs, bound_arms = [], []
        for index, arm in enumerate(arms, 1):
            output = wr.arm_output(qual_out, index, arm.path)
            (output / 'records').mkdir(parents=True, mode=0o700)
            (output / 'logs').mkdir(mode=0o700)
            (output / 'logs/launcher.log').touch(exist_ok=False)
            (output / 'logs/engine.log').symlink_to(arm.log)
            trial_path = output / 'window-config.json'
            write_bytes_new(trial_path, arm.trial_bytes)
            bound_arms.append(wr.replace(arm, path=trial_path))
            (output / 'tokens.txt').touch(exist_ok=False)
            arm_outputs.append(output)
        host.trial_lane_absence()
        before = host.live_production(args)
        host.before = before
        host.prepare_restore(args, before)
        with (qual_out / 'production-history-before.log').open('xb') as stream:
            stream.write(before['history'])
        wr.write_json(qual_out / 'pre-stop.json',
                      {'state': before['state'], 'supervisor': before['live'],
                       'history_sha256': C.sha_bytes(before['history']),
                       'arms': [{'source_config': str(a.path), 'source_sha256': a.source_sha,
                                 'trial_config': str(b.path), 'trial_sha256': b.sha,
                                 'engine_sha256': a.engine_sha} for a, b in zip(arms, bound_arms)],
                       'authorization_sha256': host.restore_plan['authorization_sha256']})
        need_q(not host.cancelled and not (qual_out / 'STOP').exists(), 'REFUSE_CANCELLED',
               'cancelled before stop')
    except Exception:
        if not getattr(host, 'stop_used', False):
            shutil.rmtree(qual_out, ignore_errors=True)
        raise
    errors = []
    observations = {}
    try:
        host.stop_once(before)
        host.apply_restore_disposition(before)
        for index, (arm, output, source_number) in enumerate(zip(bound_arms, arm_outputs, numbers), 1):
            number = source_number
            need_q(not host.cancelled and not (qual_out / 'STOP').exists(),
                   'REFUSE_CANCELLED', 'operator cancellation before arm')
            process, data, error = None, None, None
            peers = None
            started = int(time.time())
            drained = False
            try:
                host.note(f'Qualification arm {output.name}: launch, prove identity, capture evidence')
                process = host.launch(output / 'logs/launcher.log', arm, output)
                host.pending_arm = (process, None)
                data = host.ready(process, time.monotonic() + 900)
                host.pending_arm = (process, data)
                identity = host.identity(arm, output, process, data)
                wr.require_identity_receipt(output / 'arm-identity.json', identity, 'ARM')
                probe_rec, _, _, _, _ = send_probe(host, output, identity)
                peers = host.stop_arm(process, data)
                host.pending_arm = None
                obs = BUILDERS[number](host, arm, output, number, identity, probe_rec, started, {},
                                       qual_out, observations.get('03'))
                obs_path = E.observation_path(qual_out, index, number)
                obs['_path'] = str(obs_path)
                obs_for_disk = {k: v for k, v in obs.items() if not k.startswith('_')}
                wr.write_json(obs_path, obs_for_disk)
                finalize_drain(host, obs, obs_path, qual_out, peers)
                drained = True
                observations[number] = obs
            except Exception as exc:
                error = exc
            finally:
                if process is not None and not drained:
                    if host.pending_arm is not None:
                        try:
                            peers = host.stop_arm(process, data)
                            host.pending_arm = None
                        except Exception as stop_exc:
                            if error is None:
                                error = stop_exc
                    try:
                        host.quiet(host.before, peers or set())
                        host.trial_lane_absence()
                    except Exception:
                        pass
            if error:
                errors.append(f'{arm.path}: {error}')
                host.note(f'Qualification arm refused: {errors[-1]}')
                if not args.continue_on_arm_failure or process is None:
                    break
        for number, obs in observations.items():
            try:
                E.verify_observation(obs, qual_out, number)
            except Exception as exc:
                errors.append(f'VERIFY {number}: {exc}')
    except Exception as exc:
        errors.append(str(exc))
    finally:
        if host.stop_used:
            host.restore(before)
    wr.write_json(qual_out / 'qualification-window-result.json',
                  {'errors': errors, 'restore_verified': host.stop_used,
                   'authorization_sha256': host.restore_plan['authorization_sha256'],
                   'arms': numbers})
    return 1 if errors else 0


def finalize_drain(host, obs, obs_path, log_root, peers):
    need_q(all(wr.ticks(pid) != start for pid, start in (peers or ())), 'REFUSE_DRAIN',
           'arm peers still live')
    quiet_from = int(time.time())
    need_q(obs.get('finished', quiet_from + 1) <= quiet_from, 'REFUSE_DRAIN',
           'observation finished after drain start')
    host.quiet(host.before, peers or set())
    absence = host.trial_lane_absence()
    need_q(all(absence.values()), 'REFUSE_DRAIN', f'trial lane artifacts remain: {absence}')
    need_q(not any(str(path) == str(wr.TRIAL_STATE) for path, _, _ in host.supervisor_rows()),
           'REFUSE_DRAIN', 'trial supervisor still live')
    quiet_until = int(time.time())
    need_q(quiet_until - quiet_from >= admission.MIN_QUIET, 'REFUSE_DRAIN',
           'drain quiet interval short')
    obs['drain'] = {'departed': True, 'lane_absent': True,
                    'quiet_from': quiet_from, 'quiet_until': quiet_until}
    obs_for_disk = {k: v for k, v in obs.items() if not k.startswith('_')}
    wr.write_json(obs_path, obs_for_disk)


def read_arm_arguments(values):
    arms = []
    for item in values:
        if len(item) != 2:
            raise QualificationRefusal('REFUSE_ARM_ARGUMENT: --arm expects CONFIG ENGINE_SHA256')
        config, sha = item
        need_q(re.fullmatch(r'[0-9a-f]{64}', sha) is not None, 'REFUSE_ARM_ARGUMENT',
               'engine SHA256 must be 64 lowercase hex characters')
        arms.append((config, sha))
    need_q(bool(arms), 'REFUSE_ARM_ARGUMENT', 'at least one --arm is required')
    return arms


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', action='append', nargs=2, metavar=('CONFIG', 'ENGINE_SHA256'), default=[])
    parser.add_argument('--host', required=True)
    parser.add_argument('--expected-live-config', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--graded-out', default=str(C.DEFAULT_GRADED_WINDOW))
    parser.add_argument('--window-id', required=True)
    parser.add_argument('--restore-disposition', type=Path)
    parser.add_argument('--arm-authorization', type=Path, required=True)
    parser.add_argument('--arm06-witness', type=Path)
    parser.add_argument('--arm06-parity', type=Path)
    parser.add_argument('--arm07-evidence', type=Path)
    parser.add_argument('--continue-on-arm-failure', action='store_true')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    args.arm = read_arm_arguments(args.arm)
    return args


def plan(args):
    lines = ['QUALIFICATION PLAN ONLY — no health, process inspection, writes, stops or launches',
             f'Host: {args.host}; qualification output: {wr.local_path(args.out)}',
             f'Graded output (receipt location): {Path(args.graded_out).resolve()}',
             f'Qualification window ID: {args.window_id}',
             f'Authorization: {args.arm_authorization}',
             f'Restore disposition: {args.restore_disposition}',
             'Execution requires the operator-approved qualification restore approval bound to this window.',
             'Order:']
    for index, (p, sha) in enumerate(args.arm, 1):
        name = wr.arm_name(Path(p))
        number = name[:2]
        lines.append(f'  {index:02d} {number} {p} engine={sha} config={C.ARM_NAMES.get(number, "?")}')
    lines += ['Receipts are never minted by this runner; review observations and run hq_mint.py afterwards.',
              'Arm 06 requires --arm06-witness and --arm06-parity for a passing strict verbose qualification.',
              'Arm 07 requires --arm07-evidence DIR with verdict/off_dispatch/on_dispatch/parity/serving_evidence JSON.',
              'Arm 08/09 require live query-swizzle trace evidence; arm 10 requires lane-cell env evidence.']
    return '\n'.join(lines)


def main(argv=None):
    args = parse(argv)
    if args.plan or not args.execute:
        print(plan(args))
        return 0
    try:
        need_q(args.host == os.uname().nodename, 'REFUSE_HOST', 'wrong host: refusing execution')
        need_q(args.restore_disposition is not None, 'REFUSE_RELEASE_NOT_AUTHORIZED',
               '--restore-disposition is required')
        out = wr.local_path(args.out)
        need_q(out.is_relative_to(C.RUN) and out.parent.is_dir(), 'REFUSE_QUALIFICATION_OUTPUT',
               'qualification output must be under run/ with an existing parent')
        lock_path = C.RUN / '.combined-window.lock'
        fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'w') as lock:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            host = QualificationHost(out)
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(sig, lambda *_: setattr(host, 'cancelled', True))
            try:
                return execute_qualification(host, args)
            finally:
                if hasattr(host, 'restore_pins'):
                    host.restore_pins.close()
    except Exception as exc:
        print(f'Qualification refused or failed: {exc}', file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
