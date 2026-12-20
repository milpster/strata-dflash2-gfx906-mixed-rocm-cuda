"""Arm 06 strict verbose/dispatch collector. The probe renders to 65 prompt tokens with max_tokens: 1; fails closed when coverage is unobservable."""
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True

import collector_pins as P
import collector_common as C

MODEL = 'swift-1.5-ud-iq3xxs-managed'
CHAT = 'http://127.0.0.1:8009/v1/chat/completions'
HEALTH = 'http://127.0.0.1:8009/health'
PROBE_CONTENT = ' '.join(['hello'] * 53)
PROBE_TOKENS = 65
COVERAGE_UNOBSERVABLE = 'strict verbose per-dispatch coverage is unobservable from stock log alone'
SERVER_PROMPT_RE = re.compile(r'strata serve: (?:session \d+: )?prompt (\d+) tokens = (\d+) reused \+ (\d+)')
EXPECTED_RUNTIME_ENV = {
    'LD_LIBRARY_PATH': '/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib',
    'HSA_OVERRIDE_GFX_VERSION': '9.0.6',
    'STRATA_HIP_PROMPT_F16': '1',
    'STRATA_PREFILL_MMQ': '0',
    'STRATA_PREFILL_ATOMICS': 'not_allowed',
    'STRATA_ROCBLAS_VERBOSE': '1',
}
ABSENT_ENV = ('STRATA_PF_GEMM', 'STRATA_WMMA_GEMM', 'STRATA_SELECT_SIMT')


class CoverageUnobservable(C.Refusal):
    pass


def probe_payload():
    return {'model': MODEL,
            'messages': [{'role': 'user', 'content': PROBE_CONTENT}],
            'max_tokens': 1,
            'temperature': 0,
            'stream': False,
            'chat_template_kwargs': {'enable_thinking': False}}


def probe_token_count():
    frozen = str(P.FROZEN)
    if frozen not in sys.path:
        sys.path.insert(0, frozen)
    import prompt_identity
    counter = prompt_identity.load_pack_counter(P.RUN / 'port0218-server')
    count = counter(probe_payload())
    C.need(count == PROBE_TOKENS, 'REFUSE_PROBE_SPEC_DRIFT',
           f'probe payload renders to {count} tokens, expected {PROBE_TOKENS}')
    return count


def verified_source_config():
    C_H, E = P.load_harness()
    record = C_H.record_for('06')
    binding = record['roles']['qualification']
    source = Path(binding['config_path'])
    C.need(source.is_file() and not source.is_symlink(), 'REFUSE_BINDING_DRIFT',
           f'missing frozen arm06 qualification config: {source}')
    raw = source.read_bytes()
    C.need(C.sha_bytes(raw) == binding['config_sha256'], 'REFUSE_BINDING_DRIFT',
           f'arm06 qualification config digest differs: {source}')
    cfg = json.loads(raw)
    old = cfg['log']
    C.need(old == binding['planned_outputs']['engine_log'], 'REFUSE_BINDING_DRIFT',
           'arm06 accepted log coordinate differs from binding')
    return record, binding, source, raw, cfg


def verbose_probe_config(output_dir):
    record, binding, source, raw, cfg = verified_source_config()
    C_H, E = P.load_harness()
    log_path = Path(output_dir).resolve() / 'logs/engine.log'
    C.need(log_path.is_absolute() and not os.path.lexists(log_path), 'REFUSE_OUTPUT',
           f'arm06 engine log path must be unused: {log_path}')
    probe = json.loads(raw)
    probe['log'] = str(log_path)
    probe['port'] = 8009
    probe['host'] = '127.0.0.1'
    env = dict(probe.get('env') or {})
    env.update({
        'STRATA_ROCBLAS_VERBOSE': '1',
        'STRATA_ROCBLAS_TUNING': str(C_H.TABLE),
        'STRATA_PREFILL_ATOMICS': 'not_allowed',
        'STRATA_HIP_PROMPT_F16': '1',
        'STRATA_PREFILL_MMQ': '0',
        'LD_LIBRARY_PATH': '/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib',
        'HSA_OVERRIDE_GFX_VERSION': '9.0.6',
    })
    for key in ABSENT_ENV:
        env.pop(key, None)
    probe['env'] = env
    unsets = [key for key in (probe.get('env_unset') or []) if key != 'STRATA_ROCBLAS_VERBOSE']
    for key in ABSENT_ENV:
        if key not in unsets:
            unsets.append(key)
    probe['env_unset'] = unsets
    C.need(probe.get('exe') and Path(probe['exe']).resolve() == P.ARM06_ENGINE.resolve(),
           'REFUSE_BINDING_DRIFT', 'arm06 probe config exe differs from pinned engine')
    return {'config': probe, 'log': log_path, 'source_path': str(source),
            'source_sha256': C.sha_bytes(raw), 'binding': binding}


def _engine_prompt_spans(raw, before, after):
    found = []
    position = before
    segment = raw[before:after]
    for raw_line in segment.splitlines(keepends=True):
        text = raw_line.decode('utf-8', errors='replace').replace('\x00', '').rstrip('\r\n')
        match = SERVER_PROMPT_RE.search(text)
        if match:
            found.append((tuple(map(int, match.groups())), [position, position + len(raw_line)]))
        position += len(raw_line)
    return found


def _engine_prompt_records(raw, offset=0):
    text = raw[offset:].decode('utf-8', errors='replace').replace('\x00', '')
    return [tuple(map(int, m.groups())) for m in SERVER_PROMPT_RE.finditer(text)]


def parse_stock_evidence(log_path, offset_before=None, offset_after=None, base=None):
    C_H, E = P.load_harness()
    raw = Path(log_path).read_bytes()
    logcheck = E.parse_arm06_log(raw)
    table_rows = E.load_table_rows()
    events = E.parse_lookup_events(raw, table_rows, 'ARM06_COLLECT')
    if offset_before is None or offset_after is None:
        before, after = 0, len(raw)
    else:
        before, after = offset_before, offset_after
    counts = {'pick': 0, 'default': 0, 'refused': 0}
    request_counts = {'pick': 0, 'default': 0, 'refused': 0}
    for event in events:
        counts[event['kind']] += 1
        if before <= event['line_start'] < after:
            request_counts[event['kind']] += 1
    return {'log_path': str(Path(log_path)), 'log_sha256': logcheck['log_sha256'],
            'bytes': len(raw), 'logcheck': logcheck, 'events': events,
            'observed_counts': counts, 'request_observed_counts': request_counts,
            'offset_before': before, 'offset_after': after,
            'serve_spans': _engine_prompt_spans(raw, before, after),
            'serve_records': _engine_prompt_records(raw)}


def device_provenance_from_env(env):
    device = C.device_identity(visibility_env={
        'HIP_VISIBLE_DEVICES': env.get('HIP_VISIBLE_DEVICES'),
        'CUDA_VISIBLE_DEVICES': env.get('CUDA_VISIBLE_DEVICES'),
        'HSA_OVERRIDE_GFX_VERSION': env.get('HSA_OVERRIDE_GFX_VERSION')})
    C.need(device.get('pinned') is True and isinstance(device.get('id'), str)
           and device['id'].strip(), 'REFUSE_IDENTITY',
           'live gfx906 device identity is not pinned')
    return {'device_provenance': device['id'], 'device_identity': device}


def capture_device_provenance(engine_pid, env=None):
    env = C.capture_effective_env(engine_pid) if env is None else env
    return device_provenance_from_env(env)


def _observer_provenance_from_artifact(observer_path, device_provenance):
    raw_obs = C.read_owner_bytes(observer_path)
    handles = set()
    devices = set()
    for line in raw_obs.decode('utf-8').splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        C.need(isinstance(value, dict), 'REFUSE_OBSERVER',
               'observer JSONL row is not an object')
        handle = value.get('handle')
        device = value.get('device')
        C.need(isinstance(handle, str) and handle.strip(), 'REFUSE_OBSERVER',
               'observer row lacks actual handle provenance')
        C.need(isinstance(device, str) and device.strip(), 'REFUSE_OBSERVER',
               'observer row lacks actual device provenance')
        handles.add(handle)
        devices.add(device)
    C.need(len(handles) == 1, 'REFUSE_OBSERVER',
           'observer rows do not share one actual handle provenance')
    C.need(devices == {device_provenance}, 'REFUSE_OBSERVER',
           'observer device provenance differs from live pinned device identity')
    return next(iter(handles))


def evaluate_observer_rows(observer_path, log_path, offset_before, offset_after,
                           device_provenance, handle_provenance, engine_sha256,
                           helper_sha256, base=None):
    C_H, E = P.load_harness()
    raw_obs = C.read_owner_bytes(observer_path)
    rows = []
    for line in raw_obs.decode('utf-8').splitlines():
        if line.strip():
            value = json.loads(line)
            C.need(isinstance(value, dict), 'REFUSE_OBSERVER', 'observer JSONL row is not an object')
            rows.append(value)
    base_dir = Path(observer_path).parent if base is None else Path(base)
    try:
        witness_info = E.validate_arm06_witness_rows(rows, base_dir)
    except C_H.HarnessRefusal as exc:
        raise C.Refusal(str(exc)) from exc
    raw_log = Path(log_path).read_bytes()
    live_path = Path(log_path).resolve()
    live_stat = Path(log_path).stat()
    logcheck = E.parse_arm06_log(raw_log)
    table_rows = E.load_table_rows()
    events = E.parse_lookup_events(raw_log, table_rows, 'ARM06_COLLECT')
    for row in witness_info['rows']:
        C.need(row['device'] == device_provenance and row['handle'] == handle_provenance,
               'REFUSE_OBSERVER', 'observer row device/handle provenance differs')
        ref = row.get('log')
        C.need(isinstance(ref, dict) and isinstance(ref.get('path'), str) and ref['path'],
               'REFUSE_OBSERVER', 'observer row lacks a log reference')
        C.need(Path(ref['path']).resolve() == live_path, 'REFUSE_OBSERVER',
               f'observer row log path {ref["path"]} differs from live engine log {live_path}')
        C.need(ref.get('sha256') == logcheck['log_sha256'], 'REFUSE_OBSERVER',
               'observer row log digest differs from live engine log')
        if 'device' in ref:
            C.need(ref['device'] == live_stat.st_dev, 'REFUSE_OBSERVER',
                   'observer row log device differs from live engine log')
        if 'inode' in ref:
            C.need(ref['inode'] == live_stat.st_ino, 'REFUSE_OBSERVER',
                   'observer row log inode differs from live engine log')
    used = set()
    for event in events:
        phase = 'request' if offset_before <= event['line_start'] < offset_after else 'startup'
        shape = (event['T'], event['N'], event['K'], event['ldy'])
        matched_index = None
        for index, row in enumerate(witness_info['rows']):
            if index in used:
                continue
            if row['phase'] != phase or (row['T'], row['N'], row['K'], row['ldy']) != shape:
                continue
            matched = False
            if event['kind'] == 'pick':
                matched = (row['row_type'] == 'numeric' and row['cache_hit'] is False
                           and row['disposition'] in ('accepted', 'refused')
                           and row['solution'] == event['solution'])
            elif event['kind'] == 'default':
                if event['expected_kind'] == 'miss':
                    matched = (row['row_type'] == 'miss' and row['cache_hit'] is False
                               and row['disposition'] == 'miss' and row['bucket'] is None)
                else:
                    matched = (row['row_type'] == 'default' and row['cache_hit'] is False
                               and row['disposition'] == 'default_bucket'
                               and row['bucket'] == event['bucket']
                               and row['row_line'] == event['row_line'])
            elif event['kind'] == 'refused':
                matched = (row['row_type'] == 'numeric' and row['disposition'] == 'refused'
                           and row['solution'] == event['solution']
                           and row['refusal_status'] == event['status'])
            if matched:
                matched_index = index
                break
        C.need(matched_index is not None, 'REFUSE_OBSERVER',
               f'stock verbose event lacks a distinct bound observer row: {event["kind"]}')
        used.add(matched_index)
    non_cached = [i for i, row in enumerate(witness_info['rows']) if row['cache_hit'] is False]
    C.need(set(non_cached) == used, 'REFUSE_OBSERVER',
           'non-cached observer rows do not exactly cover the stock verbose event stream')
    C.need(witness_info['lifetime_counts']['refused'] == logcheck['dedup_refusals'] == logcheck['fallbacks'],
           'REFUSE_OBSERVER', 'refusal total does not reconcile with shutdown fallbacks')
    C.need(witness_info['lifetime_counts']['accepted'] == logcheck['launches'],
           'REFUSE_OBSERVER', 'accepted total does not reconcile with tuned launches')
    C.need(logcheck['refusal_stream_complete'], 'REFUSE_OBSERVER', 'refusal event stream is incomplete')
    for key in ('refused', 'default_bucket', 'miss', 'unobservable'):
        C.need(witness_info['lifetime_counts'].get(key, 0) == 0, 'REFUSE_OBSERVER',
               f'zero-tolerance counter is not zero: {key}')
    C.need(logcheck['fallbacks'] == 0 and logcheck['launches'] > 0, 'REFUSE_OBSERVER',
           'shutdown counters are not clean')
    C.need(bool(witness_info['accepted_down']), 'REFUSE_OBSERVER',
           'no accepted down-shape dispatch in request witness')
    return {'witness': witness_info, 'logcheck': logcheck, 'events': events}


def build_parity_from_witness(witness_info, log_ref, engine_sha256, helper_sha256):
    accepted_down = witness_info['accepted_down']
    C.need(bool(accepted_down), 'REFUSE_OBSERVER', 'no accepted down dispatch for parity')
    first = accepted_down[0]
    C.need(first['T'] > 0 and first['N'] == 2560 and first['K'] == 640 and first['ldy'] == 2560
           and first['solution'] == 605556491 and first['bucket'] == 128
           and first['row_type'] == 'numeric', 'REFUSE_OBSERVER',
           'accepted down dispatch does not match reviewed bucket/solution')
    log = first['log']
    evidence = {'path': log['path'], 'sha256': log['sha256'],
                'offset': log['offset'], 'length': log['length']}
    parity = {'status': 'pass', 'request_number': 1, 'down_solution': first['solution'],
              'bucket': first['bucket'], 'row_type': first['row_type'],
              'N': first['N'], 'K': first['K'], 'ldy': first['ldy'], 'T': first['T'],
              'engine_sha256': engine_sha256, 'helper_sha256': helper_sha256,
              'evidence': evidence}
    C_H, E = P.load_harness()
    try:
        E.validate_arm06_parity(parity, Path(log['path']).parent)
    except C_H.HarnessRefusal as exc:
        raise C.Refusal(str(exc)) from exc
    return parity


def _tsv(value):
    if value is None:
        return ''
    return str(value).replace('\t', ' ').replace('\r', ' ').replace('\n', ' ')


def write_case_verdicts(output_dir, run_id, rows):
    lines = ['\t'.join(C.CASE_VERDICT_COLUMNS)]
    for row in rows:
        C.need(len(row) == len(C.CASE_VERDICT_COLUMNS), 'REFUSE_OUTPUT',
               'arm06 case-verdicts row width differs')
        lines.append('\t'.join(_tsv(cell) for cell in row))
    payload = ('\n'.join(lines) + '\n').encode('utf-8')
    root = C.ensure_output_root(output_dir)
    path = root / 'case-verdicts.tsv'
    C.write_bytes_new(path, payload)
    C.validate_case_verdicts(path, arm='06')
    return path


def _fail_closed_rows(run_id, reason):
    return [[run_id, '06', 'process:arm06-diagnostic', 'request-1', '', '', '', '', '',
             '', '', '', '', 'unknown', 'unknown', 'unknown', '', '', 'fail',
             json.dumps([reason])]]


def _pass_rows(run_id, witness):
    rows = []
    for case in witness['matched_down_cases']:
        rows.append([
            run_id, '06',
            f"down:T{case['T']}:N{case['N']}:K{case['K']}:ldy{case['ldy']}",
            f"N{case['N']}/K{case['K']}/ldy{case['ldy']}",
            '', f"rocblas_solution:{case['solution']}", '', '', '', '',
            witness['lifetime_counts']['accepted'],
            json.dumps({'bucket': case['bucket'], 'row_line': case['row_line'],
                        'ordinal': case['ordinal']}, sort_keys=True),
            '', 'not_applicable_observer', 'not_applicable_observer',
            'not_applicable_observer', 'reviewed_observer_harness_validated', '',
            'pass', json.dumps([]),
        ])
    return rows


def fail_closed_verdict(output_dir, log_info, request_digest, reason=COVERAGE_UNOBSERVABLE,
                        reviewed_observer=False, case_verdicts_path=None):
    output_dir = Path(output_dir)
    records = C.child_dir(output_dir, 'records')
    verdict = {
        'schema': 'verbose-engagement-verdict-diagnostic-v1',
        'coverage_complete': False,
        'status': 'fail',
        'named_failure_reason': reason,
        'reviewed_observer_present': reviewed_observer,
        'fallbacks': log_info['logcheck']['fallbacks'],
        'tuned_launches': log_info['logcheck']['launches'],
        'shutdown_summaries': [list(row) for row in log_info['logcheck']['summaries']],
        'first_two_refusals': log_info['logcheck']['first_two_refusals'],
        'third_refusals': log_info['logcheck']['third_refusals'],
        'refusals': log_info['logcheck']['dedup_refusals'],
        'accepted_dispatches': log_info['observed_counts']['pick'],
        'default_bucket_hits': None,
        'table_misses': None,
        'unobservable_dispatches': None,
        'dispatches_written': False,
        'parity_written': False,
        'request_digest': request_digest,
        'engine_log': {'path': log_info['log_path'], 'sha256': log_info['log_sha256'],
                       'bytes': log_info['bytes']},
        'observed_disposition_counts': log_info['observed_counts'],
        'request_observed_counts': log_info['request_observed_counts'],
        'offset_before': log_info['offset_before'],
        'offset_after': log_info['offset_after'],
        'serve_spans': log_info['serve_spans'],
        'note': ('Stock verbose stderr records cache insertions, not every call; cached-hit '
                 'coverage cannot be reconstructed without a separately reviewed complete observer '
                 '(VERBOSE_ENGAGEMENT_ADDENDUM.txt:19).'),
        'case_verdicts': case_verdicts_path,
    }
    verdict_path = records / 'verbose_engagement_verdict.json'
    C.write_json_owner(verdict_path, verdict)
    status = {'code': 'coverage_unobservable', 'status': 'fail', 'reason': reason,
              'verdict_path': str(verdict_path), 'verdict_sha256': C.sha_file(verdict_path),
              'reviewed_observer_present': reviewed_observer}
    status_path = records / 'verbose_engagement_coverage_status.json'
    C.write_json_owner(status_path, status)
    return verdict, status


def write_witness_and_parity(output_dir, witness_info, parity, witness_name='witness.jsonl',
                             parity_name='parity.json'):
    output_dir = Path(output_dir)
    witness_path = Path(output_dir) / witness_name
    rows = witness_info['rows']
    payload = b''.join((json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode('ascii')
                       for row in rows)
    C.write_bytes_new(witness_path, payload)
    parity_path = Path(output_dir) / parity_name
    C.write_json_new(parity_path, parity)
    return {'witness_path': str(witness_path), 'witness_sha256': C.sha_bytes(payload),
            'witness_rows': len(rows), 'parity_path': str(parity_path),
            'parity_sha256': C.sha_file(parity_path)}


def prepare_offline_report(output_dir):
    output_dir = C.ensure_output_root(output_dir)
    C_H, E = P.load_harness()
    P.verify_frozen_packages()
    P.verify_arm_pins()
    P.verify_fixture_and_source_pins()
    P.verify_runtime_and_controls()
    tokens = probe_token_count()
    probe = verbose_probe_config(output_dir)
    table_rows = E.load_table_rows()
    report = {
        'schema': 'arm06-diagnostic-preflight-v1',
        'probe_tokens': tokens,
        'probe_payload_sha256': C.sha_bytes(C.canonical_json(probe_payload())),
        'source_config_path': probe['source_path'],
        'source_config_sha256': probe['source_sha256'],
        'probe_config': probe['config'],
        'engine_sha256': P.ARM06_ENGINE_SHA,
        'helper_sha256': P.HELPER_SHA,
        'table_sha256': E.TABLE_SHA,
        'table_rows_checked': sum(len(v) for v in table_rows.values()),
        'device': C.device_identity(),
        'coverage_status': 'coverage_unobservable',
        'blocker': COVERAGE_UNOBSERVABLE,
        'blocker_source': 'VERBOSE_ENGAGEMENT_ADDENDUM.txt:19',
        'reviewed_complete_observer_available': False,
        'status': 'fail',
    }
    records = C.child_dir(output_dir, 'records')
    config_dir = C.child_dir(output_dir, 'config')
    C.write_json_owner(records / 'arm06_preflight.json', report)
    C.write_json_owner(config_dir / 'arm06-verbose-probe.config.json', probe['config'])
    status = {'code': 'coverage_unobservable', 'status': 'fail',
              'reason': COVERAGE_UNOBSERVABLE,
              'reviewed_observer_present': False,
              'preflight_path': str(records / 'arm06_preflight.json')}
    C.write_json_owner(records / 'verbose_engagement_coverage_status.json', status)
    return report, status


def _http_get(url, timeout_s=5):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout_s) as response:
            return response.status == 200, response.status
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return False, str(exc)


def run_live_probe(output_dir, stop_control, reviewed_observer=None, launcher_timeout_s=900,
                   probe_timeout_s=1800):
    P.verify_live_prerequisites()
    C.prod_idle_check()
    output_dir = C.ensure_output_root(output_dir)
    probe = verbose_probe_config(output_dir)
    log_path = probe['log']
    C.child_dir(output_dir, 'logs')
    config_dir = C.child_dir(output_dir, 'config')
    config_path = config_dir / 'arm06-verbose-probe.config.json'
    C.write_json_new(config_path, probe['config'])
    record, binding, source, raw, cfg = verified_source_config()
    launcher_set = {k: str(v) for k, v in record['roles']['qualification']['environment']['launcher_set'].items()}
    launcher_set['STRATA_PROD_CONFIG'] = str(config_path)
    launcher_set['STRATA_PROD_BIN'] = str(P.ARM06_ENGINE.parent.parent)
    launcher_set['STRATA_PORT'] = '8009'
    launcher_set['STRATA_START_RETRIES'] = '0'
    launcher_set['STRATA_DISK_BEST_TRACE'] = '1'
    sampler = C.ResourceSampler(watch_exe=P.ARM06_ENGINE, interval_s=0.25).start()
    try:
        handle = C.launch_trial_lane(config_path, launcher_set, output_dir, stop_control,
                                     timeout_s=launcher_timeout_s)
    except BaseException:
        sampler.stop()
        raise
    stopped = False
    try:
        stop_control.check()
        C.wait_health(stop_control, timeout_s=launcher_timeout_s)
        state_path = P.TRIAL_STATE
        state = json.loads(state_path.read_bytes())
        engine_pid = state.get('engine_pid')
        engine_start = state.get('engine_start')
        helper_pid = state.get('helper_pid')
        helper_start = state.get('helper_start')
        server_pid = state.get('server_pid')
        server_start = state.get('server_start')
        C.need(type(engine_pid) is int and engine_pid > 1 and engine_start is not None
               and type(helper_pid) is int and helper_pid > 1 and helper_start is not None
               and type(server_pid) is int and server_pid > 1 and server_start is not None,
               'REFUSE_IDENTITY', 'trial state lacks engine/helper/server identity')
        engine_identity = C.verify_process_identity(
            engine_pid, P.ARM06_ENGINE, P.ARM06_ENGINE_SHA, cmdline_contains=['--serve'])
        helper_identity = C.verify_process_identity(
            helper_pid, P.ARM06_HELPER, P.HELPER_SHA)
        ticks = engine_identity['start_ticks']
        C.need(str(ticks) == str(engine_start), 'REFUSE_IDENTITY',
               'engine start ticks differ from trial state')
        C.need(str(helper_identity['start_ticks']) == str(helper_start), 'REFUSE_IDENTITY',
               'helper start ticks differ from trial state')
        server_interp = C.process_identity(server_pid)
        C.need(str(server_interp['start_ticks']) == str(server_start), 'REFUSE_IDENTITY',
               'server start ticks differ from trial state')
        server_script = None
        for arg in server_interp['cmdline'][1:]:
            candidate = Path(arg)
            if candidate.name == 'server.py':
                server_script = candidate
                break
        C.need(server_script is not None and server_script.is_file()
               and not server_script.is_symlink(), 'REFUSE_IDENTITY',
               'live server process cmdline lacks a server script path')
        C.need(server_script.resolve() == P.SERVER_SCRIPT.resolve(), 'REFUSE_IDENTITY',
               f'live server script {server_script} differs from pinned {P.SERVER_SCRIPT}')
        server_script_sha = C.sha_file(server_script)
        C.need(server_script_sha == P.SERVER_SHA, 'REFUSE_IDENTITY',
               f'live server script digest {server_script_sha} differs from pin')
        cmd = server_interp['cmdline']
        C.need('--config' in cmd and cmd.index('--config') + 1 < len(cmd)
               and Path(cmd[cmd.index('--config') + 1]).resolve() == config_path.resolve(),
               'REFUSE_IDENTITY', 'live server cmdline config differs')
        C.need('--engine' in cmd and cmd.index('--engine') + 1 < len(cmd)
               and cmd[cmd.index('--engine') + 1] == 'strata',
               'REFUSE_IDENTITY', 'live server cmdline engine differs')
        server_identity = {**server_interp, 'script_path': str(server_script),
                           'script_sha256': server_script_sha}
        env_snapshot = C.capture_effective_env(engine_pid)
        for key, value in EXPECTED_RUNTIME_ENV.items():
            C.need(env_snapshot.get(key) == value, 'REFUSE_RUNTIME_ENV',
                   f'engine child {key} is {env_snapshot.get(key)!r}, expected {value!r}')
        for key in ABSENT_ENV:
            C.need(env_snapshot.get(key) is None, 'REFUSE_RUNTIME_ENV',
                   f'engine child {key} must be absent')
        device_prov = capture_device_provenance(engine_pid, env=env_snapshot)
        sampler.device = device_prov['device_identity']
        payload = probe_payload()
        raw_payload = C.canonical_json(payload)
        payload_path = C.child_dir(output_dir, 'records') / 'probe-request-payload.json'
        C.write_bytes_new(payload_path, raw_payload)
        before = log_path.stat().st_size
        started = time.time()
        response = C.http_post_local(CHAT, raw_payload, timeout_s=probe_timeout_s)
        finished = time.time()
        after = log_path.stat().st_size
        body = response.get('json') if isinstance(response.get('json'), dict) else None
        choices = body.get('choices') if isinstance(body, dict) else None
        content = None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            content = (choices[0].get('message') or {}).get('content')
        probe_ok = (response.get('http_status') == 200 and isinstance(body, dict)
                    and body.get('model') == MODEL and isinstance(content, str) and bool(content.strip()))
        probe_rec = {'request_number': 1, 'request_id': 'request-1',
                     'payload_path': str(payload_path.relative_to(output_dir)),
                     'payload_sha256': C.sha_bytes(raw_payload), 'payload_bytes': len(raw_payload),
                     'http_status': response.get('http_status'), 'error': response.get('error'),
                     'response_sha256': C.sha_obj(body) if isinstance(body, dict) else None,
                     'usage': body.get('usage') if isinstance(body, dict) else None,
                     'ok': probe_ok, 'request_started_unix': started,
                     'request_finished_unix': finished,
                     'engine_log_offset_before': before, 'engine_log_offset_after': after}
        C.write_json_owner(C.child_dir(output_dir, 'records') / 'probe-request.json', probe_rec)
        C.stop_trial_lane(handle, stop_control)
        stopped = True
    finally:
        if not stopped:
            try:
                C.stop_trial_lane(handle, stop_control)
            except Exception:
                pass
        sampling = sampler.stop()
    C.need(probe_ok, 'REFUSE_PROBE', f'65-token probe failed: HTTP {response.get("http_status")}')
    info = parse_stock_evidence(log_path, before, after, base=output_dir)
    spans = info['serve_spans']
    matching = [item for item in spans if item[0] == (PROBE_TOKENS, 0, PROBE_TOKENS)]
    C.need(len(matching) == 1, 'REFUSE_PROBE',
           'request-1 serve line must show exactly one 65-token read with zero reuse')
    raw_log = log_path.read_bytes()
    log_ref = {'path': str(log_path.relative_to(output_dir)), 'sha256': C.sha_bytes(raw_log),
               'bytes': len(raw_log), 'device': log_path.stat().st_dev,
               'inode': log_path.stat().st_ino}
    records = C.child_dir(output_dir, 'records')
    device_provenance = device_prov['device_provenance']
    approval_record = None
    approval_error = None
    handle_provenance = None
    if reviewed_observer is not None:
        try:
            approval_record = P.verify_arm06_observer_approval(reviewed_observer)
            handle_provenance = _observer_provenance_from_artifact(
                reviewed_observer, device_provenance)
        except C.Refusal as exc:
            approval_error = str(exc)
            approval_record = None
            handle_provenance = None
    handle_basis = ('approved_observer_artifact' if handle_provenance is not None
                    else 'unobservable:rocblas-handle-not-exposed-by-stock-log')
    if handle_provenance is None:
        handle_provenance = handle_basis
    request_record = {
        'request_id': 'request-1', 'payload_path': probe_rec['payload_path'],
        'payload_sha256': probe_rec['payload_sha256'], 'http_status': probe_rec['http_status'],
        'reused_tokens': matching[0][0][1], 'read_tokens': matching[0][0][2],
        'executable_sha256': engine_identity['exe_sha256'],
        'helper_sha256': helper_identity['exe_sha256'],
        'server_script_sha256': server_identity['script_sha256'],
        'table_sha256': P.load_harness()[1].TABLE_SHA,
        'config_sha256': C.sha_file(config_path),
        'engine_pid': engine_pid, 'engine_start_ticks': int(ticks),
        'helper_pid': helper_pid, 'server_pid': server_pid,
        'live_processes': {'engine': engine_identity, 'helper': helper_identity,
                           'server': server_identity},
        'device_provenance': device_provenance,
        'device_provenance_record': device_prov['device_identity'],
        'handle_provenance': handle_provenance,
        'handle_provenance_basis': handle_basis,
        'observer_approval': approval_record,
        'effective_child_env': {k: env_snapshot.get(k) for k in sorted(set(env_snapshot) | set(EXPECTED_RUNTIME_ENV))},
        'engine_log': log_ref,
        'engine_prompt_records': info['serve_records'],
        'serve_line_spans': [span for _, span in spans],
        'response_sha256': probe_rec['response_sha256'], 'usage': probe_rec['usage'],
        'engine_log_offset_before': before, 'engine_log_offset_after': after,
    }
    request_path = records / 'verbose_engagement_request.json'
    C.write_json_owner(request_path, request_record)
    C.validate_measurement_record(sampling)
    measurement = {
        'schema': 'wave64-window-measurements-v1', 'run_id': output_dir.name, 'arm': '06',
        'collector_window': {
            'started_unix': sampling['started_unix'],
            'finished_unix': sampling['finished_unix'],
            'elapsed_seconds': sampling['elapsed_seconds']},
        'sampler': sampling,
        'executions': {'probe_request': {
            'started_unix': probe_rec['request_started_unix'],
            'finished_unix': probe_rec['request_finished_unix'],
            'elapsed_seconds': round(probe_rec['request_finished_unix']
                                     - probe_rec['request_started_unix'], 6),
            'http_status': probe_rec['http_status']}},
        'restore_timing': None,
        'restore_note': ('prod stop and restore are owned by the approved window owner; invoke '
                         'collector_main.py restore-verify --out <OUT> after operator restore to '
                         'record restore timing and the whole stop-to-verified-restore window'),
    }
    C.write_json_owner(records / 'window_measurements.json', measurement)
    summary = info['logcheck']
    shutdown = {'schema': 'tuned-shutdown-evidence-v1',
                'tuned_launches': summary['launches'], 'fallbacks': summary['fallbacks'],
                'summaries': [list(row) for row in summary['summaries']],
                'engine_log_sha256': log_ref['sha256'],
                'request_digest': C.sha_file(request_path)}
    shutdown_path = records / 'tuned_shutdown_evidence.json'
    C.write_json_owner(shutdown_path, shutdown)
    if approval_record is None:
        reason = COVERAGE_UNOBSERVABLE
        if approval_error is not None:
            reason = f'{COVERAGE_UNOBSERVABLE}; observer_unreviewed: {approval_error}'
        case_verdicts = write_case_verdicts(
            output_dir, output_dir.name, _fail_closed_rows(output_dir.name, reason))
        verdict, status = fail_closed_verdict(output_dir, info, C.sha_file(request_path),
                                              reason, reviewed_observer=False,
                                              case_verdicts_path=str(case_verdicts))
        raise CoverageUnobservable(
            f'REFUSE_ARM06_COVERAGE_UNOBSERVABLE: {reason} ({status["verdict_path"]})')
    observed = evaluate_observer_rows(
        reviewed_observer, log_path, before, after, device_provenance, handle_provenance,
        engine_identity['exe_sha256'], helper_identity['exe_sha256'])
    parity = build_parity_from_witness(
        observed['witness'], log_ref, engine_identity['exe_sha256'],
        helper_identity['exe_sha256'])
    emitted = write_witness_and_parity(output_dir, observed['witness'], parity)
    case_verdicts = write_case_verdicts(
        output_dir, output_dir.name, _pass_rows(output_dir.name, observed['witness']))
    verdict = {
        'schema': 'verbose-engagement-verdict-diagnostic-v1',
        'coverage_complete': True, 'status': 'pass', 'named_failure_reason': None,
        'reviewed_observer_present': True,
        'tuned_launches': summary['launches'], 'fallbacks': summary['fallbacks'],
        'accepted_dispatches': observed['witness']['lifetime_counts']['accepted'],
        'accepted_down_dispatches': len(observed['witness']['accepted_down']),
        'request_dispositions': observed['witness']['request_counts'],
        'disposition_counts': observed['witness']['lifetime_counts'],
        'request_counts_by_shape': observed['witness']['request_counts_by_shape'],
        'matched_down_cases': observed['witness']['matched_down_cases'],
        'engine_log': log_ref, 'request_digest': C.sha_file(request_path),
        'device_provenance': device_provenance,
        'handle_provenance': handle_provenance,
        'observer_approval': approval_record,
        'case_verdicts': {'path': str(case_verdicts), 'sha256': C.sha_file(case_verdicts)},
        'witness_sha256': emitted['witness_sha256'], 'parity_sha256': emitted['parity_sha256'],
    }
    C.write_json_owner(records / 'verbose_engagement_verdict.json', verdict)
    return {'status': 'pass', 'verdict': verdict, 'emitted': emitted,
            'request_path': str(request_path), 'shutdown_path': str(shutdown_path)}
