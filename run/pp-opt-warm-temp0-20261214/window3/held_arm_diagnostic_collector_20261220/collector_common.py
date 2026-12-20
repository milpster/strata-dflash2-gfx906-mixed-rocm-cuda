"""Owner-safe output, STOP handling, bounded subprocess and prod-idle checks."""
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True

import collector_pins as P


Refusal = P.Refusal


class StopRequested(P.Refusal):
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


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                       allow_nan=False) + '\n').encode('ascii')


def sha_obj(value):
    return sha_bytes(canonical_json(value))


def owner_dir(path, mode=0o700):
    path = Path(path)
    if path.exists() or path.is_symlink():
        info = path.lstat()
        need(stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode), 'REFUSE_OUTPUT',
             f'not a regular directory: {path}')
        need(info.st_uid == os.geteuid() and not info.st_mode & 0o022, 'REFUSE_OUTPUT',
             f'directory is not owner-controlled: {path}')
        return path
    path.mkdir(mode=mode, parents=False)
    os.chmod(path, mode)
    return path


def ensure_output_root(path):
    path = Path(path).absolute()
    need(path.name and not path.is_symlink(), 'REFUSE_OUTPUT', 'unsafe output path')
    if path.exists():
        owner_dir(path)
        need(path.resolve() == path, 'REFUSE_OUTPUT', f'output path is not canonical: {path}')
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(mode=0o700)
    os.chmod(path, 0o700)
    return owner_dir(path)


def child_dir(root, *parts):
    root = Path(root).resolve()
    path = Path(root, *parts)
    if path.exists() or path.is_symlink():
        owner_dir(path)
        need(path.resolve().is_relative_to(root), 'REFUSE_OUTPUT', f'child escapes output root: {path}')
        return path
    path.mkdir(parents=True, mode=0o700)
    os.chmod(path, 0o700)
    owner_dir(path)
    need(path.resolve().is_relative_to(root), 'REFUSE_OUTPUT', f'child escapes output root: {path}')
    return path


def write_bytes_new(path, raw, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise
    return path


def write_json_new(path, value, mode=0o600):
    raw = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')
    return write_bytes_new(path, raw, mode)


def write_json_owner(path, value, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        info = path.lstat()
        need(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode)
             and info.st_uid == os.geteuid() and not info.st_mode & 0o022, 'REFUSE_OUTPUT',
             f'unsafe existing output file: {path}')
    raw = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def read_owner_bytes(path, limit=256 * 1024 * 1024):
    path = Path(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            need(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                 and not info.st_mode & 0o022, 'REFUSE_OWNER_FILE',
                 f'not an owner-controlled regular file: {path}')
            raw = stream.read(limit + 1)
    except OSError as exc:
        raise Refusal(f'REFUSE_OWNER_FILE: cannot read {path}: {exc}') from exc
    need(len(raw) <= limit, 'REFUSE_OWNER_FILE', f'file too large: {path}')
    return raw


def file_ref(path, root=None):
    path = Path(path)
    raw = path.read_bytes()
    result = {'path': str(path), 'sha256': sha_bytes(raw), 'bytes': len(raw)}
    if root is not None:
        result['path'] = str(path.resolve().relative_to(Path(root).resolve()))
    return result


class StopControl:
    def __init__(self, stop_file):
        self.stop_file = Path(stop_file)
        self.signal_seen = None
        self.install()

    def handler(self, signum, frame):
        self.signal_seen = signum

    def install(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self.handler)
            except (ValueError, OSError):
                pass

    def requested(self):
        if self.signal_seen is not None:
            return f'signal {self.signal_seen}'
        if self.stop_file.exists():
            return f'stop file {self.stop_file}'
        return None

    def check(self):
        reason = self.requested()
        if reason:
            raise StopRequested(f'REFUSE_CANCELLED: {reason}')


def run_quick(argv, timeout_s=30, cwd=None, env=None):
    try:
        proc = subprocess.run([str(x) for x in argv], cwd=cwd, env=env, capture_output=True,
                              text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Refusal(f'REFUSE_PRESTART: command failed: {argv}: {exc}') from exc
    return {'argv': [str(x) for x in argv], 'returncode': proc.returncode,
            'stdout': proc.stdout, 'stderr': proc.stderr}


def _terminate_group(proc, grace_s):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.wait()


def run_bounded(argv, timeout_s, stdout_path=None, env=None, cwd=None, kill_grace_s=5.0,
                stop_control=None, stdin_devnull=True):
    argv = [str(x) for x in argv]
    output_path = None
    fd = None
    if stdout_path is not None:
        output_path = Path(stdout_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    started = time.monotonic()
    deadline = started + timeout_s
    timed_out = False
    cancelled = False
    try:
        if fd is None:
            stdout_arg = subprocess.DEVNULL
        else:
            stdout_arg = fd
        proc = subprocess.Popen(argv, cwd=cwd, env=env,
                                stdin=subprocess.DEVNULL if stdin_devnull else None,
                                stdout=stdout_arg, stderr=subprocess.STDOUT if fd is not None else subprocess.DEVNULL,
                                start_new_session=True)
    except OSError:
        if fd is not None:
            os.close(fd)
            try:
                output_path.unlink()
            except OSError:
                pass
        raise
    if fd is not None:
        os.close(fd)
    while True:
        rc = proc.poll()
        if rc is not None:
            break
        if stop_control is not None and stop_control.requested():
            cancelled = True
            _terminate_group(proc, kill_grace_s)
            break
        if time.monotonic() >= deadline:
            timed_out = True
            _terminate_group(proc, kill_grace_s)
            break
        time.sleep(0.05)
    rc = proc.wait()
    finished = time.monotonic()
    signalled = -rc if rc is not None and rc < 0 else None
    exit_code = rc if rc is not None and rc >= 0 else None
    return {
        'argv': argv,
        'pid': proc.pid,
        'pgid': proc.pid,
        'cwd': str(cwd) if cwd else None,
        'timeout_seconds': timeout_s,
        'kill_grace_seconds': kill_grace_s,
        'duration_seconds': round(finished - started, 6),
        'returncode': rc,
        'exit_code': exit_code,
        'signal': signalled,
        'timeout': timed_out,
        'cancelled': cancelled,
        'stdout_path': str(output_path) if output_path is not None else None,
    }


def proc_start_ticks(pid, proc_root='/proc'):
    try:
        fields = (Path(proc_root) / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
    except (OSError, IndexError):
        return None
    if not fields or fields[0] in ('Z', 'X'):
        return None
    return int(fields[19])


def proc_table(proc_root='/proc'):
    rows = []
    root = Path(proc_root)
    if not root.is_dir():
        return rows
    for entry in root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            raw = (entry / 'cmdline').read_bytes()
            argv = [os.fsdecode(x) for x in raw.rstrip(b'\0').split(b'\0')] if raw else []
            start = proc_start_ticks(pid, root)
        except (OSError, PermissionError):
            continue
        if start is None:
            continue
        rows.append({'pid': pid, 'argv': argv, 'start_ticks': start})
    return rows


def listener_probe(ss_path=None, timeout_s=10):
    ss = ss_path or shutil.which('ss')
    need(bool(ss), 'REFUSE_PRESTART', 'ss not available')
    result = run_quick([ss, '-H', '-ltn', 'sport = :8009'], timeout_s=timeout_s)
    need(result['returncode'] == 0, 'REFUSE_PRESTART', f'ss failed: {result["stderr"]}')
    return result['stdout']


def _state_owner_live(path, proc_root='/proc', rows=None):
    if not path.exists() and not path.is_symlink():
        return None
    info = path.lstat()
    need(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode), 'REFUSE_STATE_INCONSISTENT',
         f'state path is not a regular file: {path}')
    try:
        data = json.loads(path.read_bytes())
        pid = data.get('supervisor_pid')
    except (ValueError, OSError) as exc:
        raise Refusal(f'REFUSE_STATE_INCONSISTENT: unreadable state {path}: {exc}') from exc
    need(type(pid) is int and pid > 1, 'REFUSE_STATE_INCONSISTENT', f'invalid supervisor pid in {path}')
    if rows is not None:
        live = any(row['pid'] == pid for row in rows)
    else:
        live = proc_start_ticks(pid, proc_root) is not None
    return {'path': str(path), 'supervisor_pid': pid, 'live': live}


def _process_matches_lane(row):
    argv = row.get('argv') or []
    if not argv:
        return False
    names = [Path(arg).name for arg in argv[:2] if arg]
    if any(name in ('strata-expert-helper', 'trial-launcher.sh', 'pair_supervisor.py')
           or name.startswith('launch-prod-') for name in names):
        return True
    if names and names[0] == 'strata' and '--serve' in argv:
        return True
    if any(arg.endswith('stop-prod.sh') or arg.endswith('launch-prod-fastest-on-record-6e2b48f4-9d16742d.sh')
           for arg in argv):
        return True
    return False


def prod_idle_check(run_dir=None, proc_root='/proc', rows=None, listener_output=None,
                    ss_path=None, sockets=None, state_files=None):
    run_dir = Path(run_dir or P.RUN)
    product_sockets = tuple(sockets if sockets is not None else (P.PROD_SOCKETS + P.TRIAL_SOCKETS))
    states = tuple(state_files if state_files is not None else (P.PROD_STATE, P.TRIAL_STATE))
    checked = {'states': [], 'sockets': [], 'listener': None, 'processes': []}
    for state in states:
        owner = _state_owner_live(Path(state), proc_root=proc_root, rows=rows)
        if owner is not None:
            checked['states'].append(owner)
            code = 'REFUSE_PROD_ACTIVE' if owner['live'] else 'REFUSE_STATE_INCONSISTENT'
            raise Refusal(f'{code}: residual state file {state} live={owner["live"]}')
    for sock in product_sockets:
        path = Path(sock) if Path(sock).is_absolute() else run_dir / Path(sock).name
        present = os.path.lexists(path)
        checked['sockets'].append({'path': str(path), 'present': present})
        if present:
            raise Refusal(f'REFUSE_STATE_INCONSISTENT: residual socket path {path}')
    output = listener_output if listener_output is not None else listener_probe(ss_path=ss_path)
    checked['listener'] = output.strip()
    if checked['listener']:
        raise Refusal(f'REFUSE_PROD_LISTENING: port 8009 listener present: {checked["listener"]}')
    table = rows if rows is not None else proc_table(proc_root)
    matches = [row for row in table if _process_matches_lane(row)]
    checked['processes'] = matches
    if matches:
        raise Refusal(f'REFUSE_PROD_ACTIVE: serving/helper process present: {matches}')
    return {'ok': True, 'checked': checked}


def clean_launcher_env():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith('STRATA_') and k not in
           ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'BASH_ENV', 'ENV', 'PYTHONPATH')}
    env['STRATA_PROD_TREE'] = str(P.ROOT)
    return env


def trial_state_ready(proc_pid):
    path = P.TRIAL_STATE
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_bytes())
    except (ValueError, OSError):
        return None
    if data.get('supervisor_pid') == proc_pid and data.get('state') == 'attached' and data.get('engine_pid'):
        return data
    return None


def wait_trial_ready(proc, log_path, stop_control, timeout_s=900):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        stop_control.check()
        if proc.poll() is not None:
            raise Refusal(f'REFUSE_TRIAL_START: launcher exited early rc={proc.returncode}: {log_path}')
        state = trial_state_ready(proc.pid)
        if state is not None:
            server_pid = state.get('server_pid')
            ss = shutil.which('ss')
            if ss and server_pid:
                row = run_quick([ss, '-H', '-ltnp', 'sport = :8009'], timeout_s=10)
                if row['returncode'] == 0 and f'pid={server_pid},' in row['stdout']:
                    return state
        time.sleep(1)
    raise Refusal(f'REFUSE_TRIAL_START: readiness deadline exceeded: {log_path}')


def launch_trial_lane(config_path, launcher_set, output_dir, stop_control, timeout_s=900):
    lane_log = Path(output_dir) / 'logs/lane-launcher.log'
    lane_log.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lane_log, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    env = clean_launcher_env()
    env.update({k: str(v) for k, v in launcher_set.items()})
    env['STRATA_PROD_CONFIG'] = str(config_path)
    env['STRATA_START_RETRIES'] = '0'
    env['STRATA_PORT'] = '8009'
    env['STRATA_DISK_BEST_TRACE'] = '1'
    try:
        proc = subprocess.Popen([str(P.TRIAL_LAUNCHER)], cwd=str(P.ROOT), env=env,
                                stdin=subprocess.DEVNULL, stdout=fd, stderr=subprocess.STDOUT,
                                start_new_session=True)
    except OSError:
        os.close(fd)
        raise
    os.close(fd)
    try:
        state = wait_trial_ready(proc, lane_log, stop_control, timeout_s=timeout_s)
    except BaseException:
        stop_trial_lane({'proc': proc, 'state': None}, stop_control)
        raise
    return {'proc': proc, 'log_path': str(lane_log), 'state': state,
            'env': {k: env.get(k) for k in sorted(k for k in env if k.startswith('STRATA_'))}}


def stop_trial_lane(handle, stop_control=None, timeout_s=140):
    proc = handle.get('proc')
    state_path = P.TRIAL_STATE
    data = None
    attempts = 0
    if state_path.is_file() and not state_path.is_symlink():
        try:
            data = json.loads(state_path.read_bytes())
        except (ValueError, OSError):
            data = None
    if data and type(data.get('supervisor_pid')) is int:
        pid = data['supervisor_pid']
        ticks = proc_start_ticks(pid)
        if ticks is not None:
            result = run_quick([sys.executable, '-B', str(P.FROZEN / 'stop_supervisor.py'),
                                str(state_path), str(pid), str(ticks)], timeout_s=min(timeout_s, 120))
            attempts += 1
            if result['returncode'] != 0:
                raise Refusal(f'REFUSE_TEARDOWN: stop_supervisor failed: {result["stderr"]}')
    if proc is not None and proc.poll() is None:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and proc.poll() is None:
            time.sleep(0.5)
        if proc.poll() is None:
            _terminate_group(proc, 10.0)
    deadline = time.monotonic() + 20
    while True:
        rows = proc_table()
        live = [row for row in rows if _process_matches_lane(row)]
        residual = [str(path) for path in (P.TRIAL_STATE, P.TRIAL_LOCK, *P.TRIAL_SOCKETS)
                    if os.path.lexists(path)]
        if not live and not residual:
            break
        if time.monotonic() >= deadline:
            raise Refusal(f'REFUSE_TEARDOWN: residual trial lane live={live} residual={residual}')
        time.sleep(1)
    return {'stop_attempts': attempts, 'residual_live': [], 'residual_paths': []}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def http_post_local(url, payload_bytes, timeout_s):
    request = urllib.request.Request(url, data=payload_bytes, method='POST',
                                     headers={'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=timeout_s) as response:
            status = response.status
            body = response.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
        body = exc.read()
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return {'ok': False, 'http_status': None, 'error': str(exc)}
    try:
        parsed = json.loads(body)
    except ValueError:
        parsed = None
    return {'ok': True, 'http_status': status, 'body': body, 'json': parsed}


def http_get_local(url, timeout_s):
    request = urllib.request.Request(url, method='GET')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=timeout_s) as response:
            return {'ok': response.status == 200, 'http_status': response.status}
    except urllib.error.HTTPError as exc:
        return {'ok': False, 'http_status': exc.code}
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return {'ok': False, 'http_status': None, 'error': str(exc)}


def wait_health(stop_control, timeout_s=900, url='http://127.0.0.1:8009/health', poll_s=1.0):
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        stop_control.check()
        last = http_get_local(url, timeout_s=5)
        if last.get('ok'):
            return last
        time.sleep(poll_s)
    raise Refusal(f'REFUSE_TRIAL_START: health did not reach HTTP 200: {last}')


def validate_measurement_record(record, code='REFUSE_MEASUREMENT', require_device=True):
    need(isinstance(record, dict) and record.get('schema') == 'held-arm-resource-sampler-v1',
         code, 'measurement record schema differs')
    sampler = record.get('sampler')
    need(isinstance(sampler, dict), code, 'measurement sampler block missing')
    interval = sampler.get('interval_seconds')
    need(isinstance(interval, (int, float)) and interval > 0, code,
         'measurement cadence missing or non-positive')
    units = sampler.get('units')
    need(isinstance(units, dict) and units.get('memory') == 'KiB'
         and units.get('vram') == 'bytes' and units.get('elapsed') == 'seconds',
         code, 'measurement units differ')
    for key in ('started_unix', 'finished_unix', 'elapsed_seconds'):
        need(isinstance(record.get(key), (int, float)), code,
             f'measurement timestamp/elapsed missing: {key}')
    need(record['finished_unix'] >= record['started_unix'], code,
         'measurement finish precedes start')
    need(type(record.get('sample_count')) is int and record['sample_count'] >= 1, code,
         'measurement has no samples')
    times = record.get('sample_unix_times')
    need(isinstance(times, list) and len(times) == record['sample_count']
         and all(isinstance(v, (int, float)) for v in times), code,
         'measurement sample timestamps differ from sample count')
    need(isinstance(record.get('gaps'), list) and isinstance(record.get('faults'), list), code,
         'measurement gaps/faults list missing')
    need(isinstance(record.get('peak_note'), str) and record['peak_note'].strip(), code,
         'measurement sampled-peak note missing')
    if require_device:
        device = record.get('device_identity')
        need(isinstance(device, dict) and device.get('gfx') == 'gfx906'
             and device.get('pinned') is True and isinstance(device.get('id'), str)
             and device['id'].strip(), code, 'measurement GPU identity missing or unpinned')
    return record


def validate_case_verdicts(path, arm=None, code='REFUSE_MEASUREMENT'):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), code,
         f'missing case-verdicts.tsv: {path}')
    raw = path.read_bytes()
    lines = raw.decode('utf-8').splitlines()
    need(bool(lines) and lines[0].split('	') == CASE_VERDICT_COLUMNS, code,
         'case-verdicts.tsv header differs')
    need(len(lines) >= 2, code, 'case-verdicts.tsv has no case rows')
    verdicts = set()
    rows = 0
    for line in lines[1:]:
        cols = line.split('	')
        need(len(cols) == len(CASE_VERDICT_COLUMNS), code,
             f'case-verdicts.tsv row has {len(cols)} columns, expected {len(CASE_VERDICT_COLUMNS)}')
        need(cols[0].strip() != '' and cols[2].strip() != '', code,
             'case-verdicts.tsv row lacks run ID or case ID')
        if arm is not None:
            need(cols[1] == arm, code,
                 f'case-verdicts.tsv arm {cols[1]!r} differs from {arm!r}')
        verdict = cols[18]
        need(verdict in ('pass', 'fail', 'inconclusive'), code,
             f'case-verdicts.tsv invalid verdict: {verdict!r}')
        verdicts.add(verdict)
        rows += 1
    need(rows >= 1, code, 'case-verdicts.tsv has no non-empty rows')
    return {'path': str(path), 'sha256': sha_bytes(raw), 'rows': rows,
            'verdicts': sorted(verdicts)}


def verify_restore_serving(output_dir, model='swift-1.5-ud-iq3xxs-managed',
                           url='http://127.0.0.1:8009/v1/chat/completions', timeout_s=180):
    payload = {'model': model,
               'messages': [{'role': 'user',
                             'content': 'Reply with one short sentence confirming service is ready.'}],
               'max_tokens': 64, 'temperature': 0.0, 'stream': False,
               'chat_template_kwargs': {'enable_thinking': False}}
    raw = canonical_json(payload)
    started = time.time()
    response = http_post_local(url, raw, timeout_s=timeout_s)
    finished = time.time()
    record = {'schema': 'restore-serving-verification-v1', 'url': url, 'model': model,
              'request_payload_sha256': sha_bytes(raw),
              'request_started_unix': started, 'request_finished_unix': finished,
              'http_status': response.get('http_status'), 'error': response.get('error')}
    body = response.get('json')
    choices = body.get('choices') if isinstance(body, dict) else None
    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = first.get('message') if isinstance(first, dict) else None
    content = message.get('content') if isinstance(message, dict) else None
    ok = (response.get('http_status') == 200 and isinstance(body, dict)
          and body.get('model') == model and isinstance(choices, list) and bool(choices)
          and isinstance(message, dict) and isinstance(content, str) and bool(content.strip()))
    record['ok'] = ok
    record['request_payload'] = payload
    record['response_sha256'] = sha_obj(body) if isinstance(body, dict) else None
    record['response_model'] = body.get('model') if isinstance(body, dict) else None
    record['finish_reason'] = first.get('finish_reason') if isinstance(first, dict) else None
    record['content'] = content
    record['usage'] = body.get('usage') if isinstance(body, dict) else None
    records = child_dir(ensure_output_root(output_dir), 'records')
    path = records / 'restore-serving-verification.json'
    need(not os.path.lexists(path), 'REFUSE_OUTPUT',
         f'restore verification record already exists: {path}')
    write_json_owner(path, record)
    if not ok:
        raise Refusal(f'REFUSE_RESTORE_UNVERIFIED: Swift completion did not verify: {path}')
    return record


def record_restore_verification(output_dir, model='swift-1.5-ud-iq3xxs-managed',
                                url='http://127.0.0.1:8009/v1/chat/completions',
                                timeout_s=180, stop_started_unix=None,
                                window_started_unix=None):
    verification = verify_restore_serving(output_dir, model=model, url=url,
                                          timeout_s=timeout_s)
    root = ensure_output_root(output_dir)
    records = child_dir(root, 'records')
    verification_path = records / 'restore-serving-verification.json'
    started = verification['request_started_unix']
    finished = verification['request_finished_unix']
    timing = {
        'schema': 'wave64-restore-timing-v1',
        'verification_path': str(verification_path),
        'verification_sha256': sha_file(verification_path),
        'restore_verification_started_unix': started,
        'restore_verification_finished_unix': finished,
        'restore_verification_seconds': round(finished - started, 6),
        'stop_started_unix': stop_started_unix,
        'window_started_unix': window_started_unix,
        'stop_to_verified_restore_seconds': (round(finished - stop_started_unix, 6)
                                             if stop_started_unix is not None else None),
        'whole_window_seconds': (round(finished - window_started_unix, 6)
                                 if window_started_unix is not None else None),
        'ok': verification.get('ok'),
    }
    measurements_path = records / 'window_measurements.json'
    existing = None
    if measurements_path.is_file() and not measurements_path.is_symlink():
        existing = json.loads(read_owner_bytes(measurements_path))
        need(isinstance(existing, dict)
             and existing.get('schema') == 'wave64-window-measurements-v1',
             'REFUSE_MEASUREMENT', 'existing window measurements schema differs')
        if window_started_unix is None:
            window = existing.get('collector_window')
            if isinstance(window, dict) and isinstance(window.get('started_unix'),
                                                        (int, float)):
                window_started_unix = window['started_unix']
                timing['window_started_unix'] = window_started_unix
                timing['whole_window_seconds'] = round(finished - window_started_unix, 6)
    timing_path = records / 'restore_timing.json'
    need(not os.path.lexists(timing_path), 'REFUSE_OUTPUT',
         f'restore timing record already exists: {timing_path}')
    write_json_owner(timing_path, timing)
    if existing is not None:
        existing['restore_timing'] = timing
        existing['restore_note'] = 'restore verified with one real Swift completion'
        write_json_owner(measurements_path, existing)
    return timing, verification


def device_identity(sysfs_nodes=None, dev_root='/dev', visibility_env=None):
    nodes_root = Path(sysfs_nodes or '/sys/class/kfd/kfd/topology/nodes')
    dev_root = Path(dev_root)
    nodes = []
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
                nodes.append({'node': node.name,
                              'location_id': int(loc.group(1)) if loc else None,
                              'domain': int(dom.group(1)) if dom else None})
    render = sorted(p.name for p in dev_root.glob('dri/renderD*')) if (dev_root / 'dri').is_dir() else []
    kfd = (dev_root / 'kfd').exists()
    pinned = kfd and len(nodes) == P.EXPECTED_GFX906_NODES
    id_text = 'gfx906:' + '+'.join(f'node{n["node"]}:domain{n["domain"]}:loc{n["location_id"]}'
                                    for n in nodes) if nodes else 'gfx906:absent'
    env = visibility_env if visibility_env is not None else {
        'HIP_VISIBLE_DEVICES': os.environ.get('HIP_VISIBLE_DEVICES'),
        'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'HSA_OVERRIDE_GFX_VERSION': os.environ.get('HSA_OVERRIDE_GFX_VERSION'),
    }
    return {'gfx': 'gfx906', 'pinned': pinned, 'id': id_text,
            'ordinals': list(range(len(nodes))) if pinned else None,
            'nodes': nodes, 'render_nodes': render, 'kfd_present': kfd,
            'visibility_env': env}


def capture_effective_env(pid):
    raw = (Path('/proc') / str(pid) / 'environ').read_bytes()
    need(raw.endswith(b'\0'), 'REFUSE_PRESTART', f'process {pid} environment unreadable')
    env = {}
    for entry in raw[:-1].split(b'\0'):
        text = os.fsdecode(entry)
        key, sep, value = text.partition('=')
        if sep:
            env[key] = value
    return env


def process_identity(pid, proc_root='/proc'):
    root = Path(proc_root) / str(pid)
    try:
        exe = os.readlink(root / 'exe')
    except OSError as exc:
        raise Refusal(f'REFUSE_IDENTITY: cannot resolve process {pid} exe: {exc}') from exc
    need(not exe.endswith(' (deleted)'), 'REFUSE_IDENTITY',
         f'process {pid} executable is deleted: {exe}')
    exe_path = Path(exe)
    need(exe_path.is_file(), 'REFUSE_IDENTITY',
         f'process {pid} executable missing: {exe}')
    try:
        argv_raw = (root / 'cmdline').read_bytes()
    except OSError as exc:
        raise Refusal(f'REFUSE_IDENTITY: cannot read process {pid} cmdline: {exc}') from exc
    argv = [os.fsdecode(x) for x in argv_raw.rstrip(b'\0').split(b'\0')] if argv_raw else []
    need(bool(argv), 'REFUSE_IDENTITY', f'process {pid} cmdline is empty')
    start = proc_start_ticks(pid, proc_root)
    need(start is not None, 'REFUSE_IDENTITY', f'process {pid} is not live')
    return {'pid': pid, 'exe_path': str(exe_path), 'exe_sha256': sha_file(exe_path),
            'cmdline': argv, 'start_ticks': start}


def verify_process_identity(pid, expected_exe, expected_sha, cmdline_contains=None,
                            proc_root='/proc'):
    rec = process_identity(pid, proc_root)
    exp = Path(expected_exe)
    need(Path(rec['exe_path']).resolve() == exp.resolve(), 'REFUSE_IDENTITY',
         f'process {pid} exe {rec["exe_path"]} differs from pinned {expected_exe}')
    need(rec['exe_sha256'] == expected_sha, 'REFUSE_IDENTITY',
         f'process {pid} executable digest {rec["exe_sha256"]} differs from pin')
    if cmdline_contains:
        need(all(arg in rec['cmdline'] for arg in cmdline_contains), 'REFUSE_IDENTITY',
             f'process {pid} cmdline {rec["cmdline"]} lacks {list(cmdline_contains)}')
    return rec


def _read_meminfo(path='/proc/meminfo'):
    out = {}
    try:
        for line in Path(path).read_text().splitlines():
            key, sep, rest = line.partition(':')
            if not sep:
                continue
            parts = rest.split()
            if parts:
                out[key.strip()] = int(parts[0])
    except (OSError, ValueError):
        return None
    return out


def _read_vram(card_root='/sys/class/drm'):
    values = {}
    root = Path(card_root)
    if not root.is_dir():
        return values
    for path in sorted(root.glob('card*/device/mem_info_vram_used')):
        card = path.parent.parent.name
        try:
            values[card] = int(path.read_text().strip())
        except (OSError, ValueError):
            values[card] = None
    return values


def _proc_vmhwm_kib(pid, proc_root='/proc'):
    try:
        for line in (Path(proc_root) / str(pid) / 'status').read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1])
    except (OSError, ValueError):
        return None
    return None


def _proc_vmrss_kib(pid, proc_root='/proc'):
    try:
        for line in (Path(proc_root) / str(pid) / 'status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1])
    except (OSError, ValueError):
        return None
    return None


def _matched_pids(watch_exe, watch_pid, proc_root='/proc'):
    pids = []
    if watch_pid:
        if proc_start_ticks(watch_pid, proc_root) is not None:
            pids.append(watch_pid)
    if watch_exe:
        root = Path(proc_root)
        target = str(Path(watch_exe).resolve())
        if root.is_dir():
            for entry in root.iterdir():
                if not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                if pid in pids:
                    continue
                try:
                    if os.readlink(entry / 'exe') == target:
                        pids.append(pid)
                except OSError:
                    continue
    return pids


CASE_VERDICT_COLUMNS = [
    'run_id', 'arm', 'case_id', 'inputs', 'expected_route', 'observed_route',
    'expected_block_xyz', 'observed_block_xyz', 'expected_grid_xyz', 'observed_grid_xyz',
    'dequant_count', 'raw_values', 'raw_byte_range', 'launch_status', 'sync_status',
    'readback_status', 'output_comparison', 'sentinel_canary', 'verdict', 'reason',
]


class ResourceSampler:
    def __init__(self, watch_pid=None, watch_exe=None, interval_s=0.25, proc_root='/proc',
                 card_root='/sys/class/drm', meminfo_path='/proc/meminfo', device=None):
        self.watch_pid = watch_pid
        self.watch_exe = watch_exe
        self.interval_s = interval_s
        self.device = device
        self.proc_root = proc_root
        self.card_root = card_root
        self.meminfo_path = meminfo_path
        self.samples = []
        self.faults = []
        self.gaps = []
        self.baseline = None
        self.started_unix = None
        self.started_monotonic = None
        self.finished_unix = None
        self.finished_monotonic = None
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()

    def _sample(self):
        stamp = time.time()
        mem = _read_meminfo(self.meminfo_path)
        if mem is None:
            self.faults.append({'unix': stamp, 'fault': 'meminfo_unreadable'})
        vram = _read_vram(self.card_root)
        rss_kib = None
        pids = _matched_pids(self.watch_exe, self.watch_pid, self.proc_root)
        for pid in pids:
            value = _proc_vmhwm_kib(pid, self.proc_root)
            if value is not None and (rss_kib is None or value > rss_kib):
                rss_kib = value
        return {'unix': stamp, 'mem': mem, 'vram_bytes': vram,
                'peak_rss_kib': rss_kib, 'matched_pids': pids}

    def _loop(self):
        last = None
        while not self._stop.is_set():
            sample = self._sample()
            now = time.monotonic()
            if last is not None and self.interval_s > 0 and now - last > self.interval_s * 3:
                self.gaps.append({'start_unix': sample['unix'] - (now - last),
                                  'end_unix': sample['unix'],
                                  'gap_seconds': round(now - last, 6)})
            last = now
            with self._lock:
                self.samples.append(sample)
            self._stop.wait(self.interval_s)

    def start(self):
        self.started_unix = time.time()
        self.started_monotonic = time.monotonic()
        self.baseline = self._sample()
        with self._lock:
            self.samples.append(self.baseline)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_s * 4))
        self.finished_unix = time.time()
        self.finished_monotonic = time.monotonic()
        return self.summary()

    def summary(self):
        with self._lock:
            samples = list(self.samples)
        base = self.baseline or (samples[0] if samples else None)
        min_avail_kib = None
        max_swap_kib = None
        peak_rss_kib = None
        vram_base = {k: v for k, v in (base['vram_bytes'].items() if base else [])}
        vram_peak = {}
        for sample in samples:
            mem = sample.get('mem')
            if isinstance(mem, dict):
                avail = mem.get('MemAvailable')
                swap_used = mem.get('SwapTotal', 0) - mem.get('SwapFree', 0)
                if avail is not None:
                    min_avail_kib = avail if min_avail_kib is None else min(min_avail_kib, avail)
                max_swap_kib = swap_used if max_swap_kib is None else max(max_swap_kib, swap_used)
            rss = sample.get('peak_rss_kib')
            if rss is not None:
                peak_rss_kib = rss if peak_rss_kib is None else max(peak_rss_kib, rss)
            for card, value in (sample.get('vram_bytes') or {}).items():
                if value is not None:
                    vram_peak[card] = value if card not in vram_peak else max(vram_peak[card], value)
        vram_delta = {}
        for card in sorted(set(vram_base) | set(vram_peak)):
            b, p = vram_base.get(card), vram_peak.get(card)
            vram_delta[card] = (p - b) if (b is not None and p is not None) else None
        duration = None
        if self.started_monotonic is not None and self.finished_monotonic is not None:
            duration = round(self.finished_monotonic - self.started_monotonic, 6)
        return {
            'schema': 'held-arm-resource-sampler-v1',
            'sampler': {'interval_seconds': self.interval_s, 'units': {
                'memory': 'KiB', 'vram': 'bytes', 'elapsed': 'seconds'}},
            'watch_pid': self.watch_pid,
            'watch_exe': (str(self.watch_exe) if self.watch_exe is not None else None),
            'device_identity': self.device,
            'started_unix': self.started_unix, 'finished_unix': self.finished_unix,
            'elapsed_seconds': duration, 'sample_count': len(samples),
            'sample_unix_times': [s['unix'] for s in samples],
            'gaps': list(self.gaps), 'faults': list(self.faults),
            'peak_process_rss_kib': peak_rss_kib,
            'min_host_mem_available_kib': min_avail_kib,
            'peak_swap_used_kib': max_swap_kib,
            'vram_baseline_bytes': vram_base, 'vram_sampled_peak_bytes': vram_peak,
            'vram_sampled_delta_bytes': vram_delta,
            'peak_note': 'sampled peak only; a short run can fall between VRAM samples',
        }
