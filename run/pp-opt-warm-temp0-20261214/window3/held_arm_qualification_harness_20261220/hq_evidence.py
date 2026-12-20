"""Fail-closed semantic verification of qualification observations and proof evidence."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

sys.dont_write_bytecode = True

import hq_common as C

admission = C.admission
TABLE_SHA = admission.TABLE_SHA
AC44 = admission.AC44
A0FE = admission.A0FE
D995 = admission.D995
HELPER_SHA = admission.HELPER_SHA
SERVER_SHA = admission.SERVER_SHA
LAUNCHER_SHA = admission.LAUNCHER_SHA
DOWN = (2560, 640, 2560)

PICK_RE = re.compile(r'prefill gemm: rocBLAS solution (-?\d+) for T=(\d+) N=(\d+) K=(\d+) ldy=(\d+)')
DEFAULT_RE = re.compile(r'prefill gemm: rocBLAS default kernel; no row for T=(\d+) N=(\d+) K=(\d+) ldy=(\d+)')
SUMMARY_RE = re.compile(r'prefill gemm: rocBLAS tuning summary tuned_launches=(\d+) fallbacks=(\d+)')
REFUSAL12_RE = re.compile(r'prefill gemm: rocBLAS solution (-?\d+) refused \(status (-?\d+)\) for T=(\d+) N=(\d+) K=(\d+) ldy=(\d+); the default kernel this time')
REFUSAL3_RE = re.compile(r'prefill gemm: rocBLAS solution (-?\d+) refused \(status (-?\d+)\) for T=(\d+) N=(\d+) K=(\d+) ldy=(\d+) three times; the default kernel runs for this shape')
SERVER_PROMPT_RE = re.compile(r'strata serve: (?:session \d+: )?prompt (\d+) tokens = (\d+) reused \+ (\d+)')
EXACT_SHAPES = frozenset({
    (1, 2560, 1), (4, 10240, 4), (48, 2560, 48), (128, 2560, 128),
    (320, 10240, 320), (512, 2560, 512), (640, 2560, 640), (2560, 640, 2560),
    (2560, 2560, 2560), (2560, 6144, 2560), (6144, 2560, 6144), (10240, 320, 10240),
    (10240, 2560, 10240), (12288, 2560, 12288),
})
GATE_UP_SHAPE = (1280, 2560, 1280)
DOWN_NUMERIC_BUCKETS = frozenset({128, 256, 512, 768, 1024, 1536, 2048, 7271})
DOWN_DEFAULT_BUCKETS = frozenset({4096, 8192, 16384})
EXPECTED_TABLE_ROWS = 115
EXPECTED_NUMERIC_ROWS = 94
RUNTIME_EXPECTED = {
    'LD_LIBRARY_PATH': '/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib',
    'HSA_OVERRIDE_GFX_VERSION': '9.0.6',
    'STRATA_HIP_PROMPT_F16': '1',
    'STRATA_PREFILL_MMQ': '0',
    'STRATA_PREFILL_ATOMICS': 'not_allowed',
    'STRATA_ROCBLAS_VERBOSE': '1',
    'STRATA_ROCBLAS_TUNING': '/mnt/srcds/Strata/tuning/gfx906-down-dense-v1.txt',
}
ABSENT_ENV = ('STRATA_PF_GEMM', 'STRATA_WMMA_GEMM', 'STRATA_SELECT_SIMT')
FIXTURE_NAMES = ('IQ2_XXS', 'IQ2_XS', 'IQ2_S', 'IQ3_XXS', 'IQ3_S', 'IQ1_M',
                 'IQ4_NL', 'IQ4_XS', 'Q2_0', 'Q3_K')
PIN_LINE = ("prefill gemm: STRATA_PREFILL_ATOMICS=not_allowed: this tuned rocBLAS "
            "handle's GEMMs run with atomics disallowed (the pin took)")
PROMPT_PIN_LINE = ("strata prefill gemm: STRATA_PREFILL_ATOMICS=not_allowed: this prompt "
                   "handle's GEMMs run with atomics disallowed (the pin took)")
LOOP_PIN_LINE = ("strata loop_adapter: STRATA_PREFILL_ATOMICS=not_allowed: loop BLAS "
                 "handle atomics disallowed (the pin took)")
LOAD_LINE = ("prefill gemm: rocBLAS tuning enabled (115 rows, 94 with a solution, "
             "gfx906, rocBLAS 4.1.0.cefa4a9b-dirty)")
REFUSAL_SNIPPETS = ('the default kernel this time', 'three times; the default kernel runs for this shape')
SWIZZLE_RE = re.compile(r'strata attn-query-swizzle: active=(\d+) nq=(\d+) cap=(\d+) kv_mode=(\d+) lane_cell=(\d+)')
REDUCE12_RE = re.compile(r'strata attn-reduce12: selected=(\d+) query_swizzle=(\d+) kv_mode=(\d+) nq=(\d+) cap=(\d+)')

CASE_IDS = (
    '3f flat-f16-unscaled count 1', '3f flat-f16-scaled count 1',
    '3f flat-f16-unscaled count 5', '3f flat-f16-scaled count 5',
    '3f flat-f16-unscaled count 6', '3f flat-f16-scaled count 6',
    '3f flat-f32 count 1', '3f flat-f32 count 5', '3f flat-f32 count 6',
    '3f gate-up-f16-unscaled rows 1 per-row 1', '3f gate-up-f16-scaled rows 1 per-row 1',
    '3f gate-up-f16-unscaled rows 3 per-row 5', '3f gate-up-f16-scaled rows 3 per-row 5',
    '3f gate-up-f16-unscaled rows 2 per-row 5', '3f gate-up-f16-scaled rows 2 per-row 5',
    'q2_0-synth flat-f32 count 3',
)


class EvidenceRefusal(C.HarnessRefusal):
    pass


def wr_model():
    return C.window_runner.MODEL


def need_evidence(ok, code, detail):
    if not ok:
        raise EvidenceRefusal(f'{code}: {detail}')


def load_table_rows():
    raw = C.TABLE.read_bytes()
    need_evidence(C.sha_bytes(raw) == TABLE_SHA, 'REFUSE_ARM06_EVIDENCE', 'tuning table digest differs')
    lines = raw.decode('ascii').splitlines()
    need_evidence(len(lines) == EXPECTED_TABLE_ROWS + 1
                  and lines[0].split()[:3] == ['STRATA_ROCBLAS_TUNING_V1', 'gfx906', '4.1.0.cefa4a9b-dirty'],
                  'REFUSE_ARM06_EVIDENCE', 'tuning table header differs')
    shapes = {}
    numeric = 0
    for line_no, line in enumerate(lines[1:], 2):
        parts = line.split('#', 1)[0].split()
        need_evidence(len(parts) == 6 and parts[0] == 'f16o', 'REFUSE_ARM06_EVIDENCE',
                      'tuning table row format differs')
        _, n, k, ldy, t, solution = parts
        n, k, ldy, t = map(int, (n, k, ldy, t))
        need_evidence(solution == 'default' or re.fullmatch(r'-?\d+', solution), 'REFUSE_ARM06_EVIDENCE',
                      'tuning table solution is not numeric or default')
        sol = None if solution == 'default' else int(solution)
        if sol is not None:
            numeric += 1
        shapes.setdefault((n, k, ldy), {})[t] = {
            'solution': sol, 'line': line_no,
            'row_type': 'numeric' if sol is not None else 'default',
        }
    need_evidence(set(shapes) == set(EXACT_SHAPES) and numeric == EXPECTED_NUMERIC_ROWS,
                  'REFUSE_ARM06_EVIDENCE', 'tuning table exact shape repertoire or numeric row count differs')
    down = shapes[DOWN]
    need_evidence(frozenset(down) == DOWN_NUMERIC_BUCKETS | DOWN_DEFAULT_BUCKETS
                  and all((down[t]['solution'] is not None) is (t in DOWN_NUMERIC_BUCKETS) for t in down),
                  'REFUSE_ARM06_EVIDENCE', 'down table buckets differ from the reviewed addendum')
    return shapes


def load_table():
    rows = load_table_rows()
    shapes = {shape: {t: row['solution'] for t, row in buckets.items()}
              for shape, buckets in rows.items()}
    return shapes, shapes[DOWN]


def nearest(buckets, actual_t):
    bucket = min(buckets, key=lambda b: (abs(b - actual_t), b))
    return bucket, buckets[bucket]


def nearest_table_row(table_rows, shape, actual_t):
    buckets = table_rows.get(shape)
    if not buckets:
        return None
    bucket = min(buckets, key=lambda b: (abs(b - actual_t), b))
    row = buckets[bucket]
    return {'bucket': bucket, 'row_type': row['row_type'], 'row_line': row['line'],
            'solution': row['solution']}


def replay_expected(table_rows, t, n, k, ldy):
    return nearest_table_row(table_rows, (n, k, ldy), t)


ARM06_ROW_FIELDS = ('phase', 'request_number', 'request_scoped', 'ordinal', 'T', 'N', 'K', 'ldy',
                    'handle', 'device', 'row_type', 'row_line', 'bucket', 'solution',
                    'disposition', 'cache_hit', 'refusal_status', 'refusal_ordinal',
                    'quiet_suppressed', 'log')
ARM06_DISPOSITIONS = ('accepted', 'refused', 'default_bucket', 'miss', 'unobservable')


def _has_int_token(text, value):
    return re.search(r'(?<!\d)' + re.escape(str(value)) + r'(?!\d)', text) is not None


def _normalise_ref(record, base):
    need_evidence(isinstance(record, dict), 'REFUSE_ARM06_EVIDENCE',
                  'evidence reference is not an object')
    path_text = record.get('path')
    need_evidence(isinstance(path_text, str) and path_text, 'REFUSE_ARM06_EVIDENCE',
                  'evidence reference path missing')
    path = Path(path_text)
    if not path.is_absolute() and base is not None:
        path = Path(base) / path
    normalised = dict(record)
    normalised['path'] = str(path)
    return normalised


def _check_row_log_binding(row, base, shape, code):
    ref = _normalise_ref(row['log'], base)
    for field in ('offset', 'length'):
        need_evidence(field in ref, code, f'dispatch row log reference lacks {field}')
    _, _, slice_bytes = bounded_evidence_ref(ref, None, code)
    text = decoded_slice(slice_bytes).strip()
    t, n, k, ldy = shape
    parsed = False
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = PICK_RE.fullmatch(line)
        if match and row['disposition'] in ('accepted', 'refused'):
            solution, lt, ln, lk, lldy = map(int, match.groups())
            if (lt, ln, lk, lldy) == shape and solution == row['solution']:
                parsed = True
        match = DEFAULT_RE.fullmatch(line)
        if match and row['disposition'] in ('default_bucket', 'miss'):
            lt, ln, lk, lldy = map(int, match.groups())
            if (lt, ln, lk, lldy) == shape:
                parsed = True
        for pattern in (REFUSAL12_RE, REFUSAL3_RE):
            match = pattern.fullmatch(line)
            if match and row['disposition'] == 'refused':
                solution, status, lt, ln, lk, lldy = map(int, match.groups())
                if ((lt, ln, lk, lldy) == shape and solution == row['solution']
                        and status == row['refusal_status']):
                    parsed = True
        if not parsed:
            try:
                value = json.loads(line)
            except ValueError:
                value = None
            if isinstance(value, dict):
                same_shape = all(value.get(key) == row[key] for key in ('T', 'N', 'K', 'ldy'))
                same_shape = same_shape and all(value.get(key) == row[key] for key in
                    ('solution', 'row_type', 'row_line', 'bucket', 'disposition', 'refusal_status',
                     'refusal_ordinal', 'ordinal'))
                if same_shape:
                    parsed = True
    need_evidence(parsed, code,
                  'dispatch log/witness slice lacks a matching bound verbose line or reviewed record')
    return ref


def validate_arm06_witness_rows(rows, base, code='REFUSE_ARM06_EVIDENCE', require_down=True):
    need_evidence(isinstance(rows, list) and rows, code, 'per-dispatch witness is empty')
    table_rows = load_table_rows()
    normalised = []
    seen_ordinals = set()
    previous_ordinal = 0
    for raw_row in rows:
        need_evidence(isinstance(raw_row, dict), code, 'dispatch row is not an object')
        missing = [field for field in ARM06_ROW_FIELDS if field not in raw_row]
        need_evidence(not missing, code, f'dispatch row is missing required fields: {missing}')
        row = dict(raw_row)
        phase = row['phase']
        need_evidence(phase in ('startup', 'request'), code, 'dispatch phase is not startup/request')
        if phase == 'request':
            need_evidence(row['request_scoped'] is True and row['request_number'] == 1, code,
                          'request dispatch is not bound to request 1')
        else:
            need_evidence(row['request_scoped'] is False and row['request_number'] is None, code,
                          'startup dispatch is marked as request-scoped')
        ordinal = row['ordinal']
        need_evidence(type(ordinal) is int and ordinal > 0 and ordinal not in seen_ordinals
                      and ordinal > previous_ordinal, code,
                      'dispatch ordinal repeats, decreases or is invalid')
        seen_ordinals.add(ordinal)
        previous_ordinal = ordinal
        for field in ('T', 'N', 'K', 'ldy'):
            need_evidence(type(row[field]) is int and row[field] > 0, code,
                          f'dispatch {field} must be a positive integer')
        for field in ('handle', 'device', 'row_type', 'disposition'):
            need_evidence(isinstance(row[field], str) and row[field], code,
                          f'dispatch {field} must be a non-empty string')
        need_evidence(row['handle'] != 'stock_log' and row['device'] != 'stock_log', code,
                      'stock-log-only rows are unobservable, not accepted evidence')
        need_evidence(row['disposition'] in ARM06_DISPOSITIONS, code,
                      'unknown dispatch disposition')
        need_evidence(row['disposition'] != 'unobservable', code,
                      'strict verbose dispatch is unobservable; coverage is not proven')
        need_evidence(isinstance(row['cache_hit'], bool), code, 'cache_hit must be boolean')
        line = row['row_line']
        need_evidence(type(line) is int and line >= 0, code, 'row_line must be a non-negative integer')
        for field in ('bucket', 'solution', 'refusal_status', 'refusal_ordinal'):
            value = row[field]
            need_evidence(value is None or type(value) is int, code,
                          f'dispatch {field} must be int or null')
        need_evidence(row['quiet_suppressed'] is False, code,
                      'verbose refusal evidence must not be quiet-suppressed')
        if row['disposition'] == 'refused':
            need_evidence(row['row_type'] == 'numeric' and row['solution'] is not None
                          and row['refusal_status'] not in (None, 0)
                          and row['refusal_ordinal'] in (1, 2, 3), code,
                          'refused dispatch lacks numeric selection/status/ordinal')
        else:
            need_evidence(row['refusal_status'] is None and row['refusal_ordinal'] is None, code,
                          'non-refused dispatch carries refusal fields')
        shape = (row['T'], row['N'], row['K'], row['ldy'])
        need_evidence((row['N'], row['K'], row['ldy']) != GATE_UP_SHAPE, code,
                      'gate/up shape must not traverse the tuned lookup')
        replay = replay_expected(table_rows, *shape)
        if replay is None:
            need_evidence(row['row_type'] == 'miss' and row['row_line'] == 0
                          and row['bucket'] is None and row['solution'] is None
                          and row['disposition'] == 'miss', code,
                          'no-row shape must be recorded as an explicit miss')
        else:
            need_evidence(row['row_type'] == replay['row_type']
                          and row['row_line'] == replay['row_line']
                          and row['bucket'] == replay['bucket']
                          and row['solution'] == replay['solution'], code,
                          'dispatch row differs from exact frozen-table replay')
            if replay['solution'] is None:
                need_evidence(row['disposition'] == 'default_bucket', code,
                              'explicit default row must be recorded as default_bucket')
            else:
                need_evidence(row['disposition'] in ('accepted', 'refused'), code,
                              'numeric table row must be accepted or refused')
        row['log'] = _check_row_log_binding(row, base, (row['T'], row['N'], row['K'], row['ldy']), code)
        normalised.append(row)
    request_rows = [row for row in normalised if row['phase'] == 'request']
    need_evidence(bool(request_rows), code, 'request-scoped dispatch witness is empty')
    seen_keys = {}
    for row in normalised:
        key = (row['T'], row['N'], row['K'], row['ldy'])
        if row['cache_hit'] is True:
            need_evidence(key in seen_keys, code,
                          'cached dispatch row has no earlier lookup/insertion witness for its key')
            need_evidence(row['disposition'] == 'accepted' and row['solution'] == seen_keys[key],
                          code, 'cached dispatch row differs from its earlier selected solution')
        else:
            seen_keys[key] = row['solution'] if row['disposition'] == 'accepted' else seen_keys.get(key)
    accepted_down = [row for row in request_rows
                     if row['disposition'] == 'accepted'
                     and (row['N'], row['K'], row['ldy']) == DOWN]
    if require_down:
        need_evidence(bool(accepted_down), code,
                      'no accepted exact down-shape dispatch at N=2560 K=640 ldy=2560')
    def counts(items):
        result = dict.fromkeys(ARM06_DISPOSITIONS, 0)
        for item in items:
            result[item['disposition']] += 1
        return result
    by_shape = {}
    for row in request_rows:
        key = f"{row['N']}/{row['K']}/{row['ldy']}"
        by_shape.setdefault(key, dict.fromkeys(ARM06_DISPOSITIONS, 0))
        by_shape[key][row['disposition']] += 1
    matched_down = [{'ordinal': row['ordinal'], 'T': row['T'], 'N': row['N'], 'K': row['K'],
                     'ldy': row['ldy'], 'bucket': row['bucket'], 'row_line': row['row_line'],
                     'solution': row['solution']} for row in accepted_down]
    return {'rows': normalised, 'request_rows': request_rows,
            'request_counts': counts(request_rows), 'lifetime_counts': counts(normalised),
            'request_counts_by_shape': by_shape, 'accepted_down': accepted_down,
            'matched_down_cases': matched_down}


def load_arm06_witness_file(path, code='REFUSE_ARM06_EVIDENCE'):
    path = Path(path)
    raw = owner_file_bytes(path, code)
    rows = []
    try:
        for line in raw.decode('utf-8').splitlines():
            if line.strip():
                value = json.loads(line)
                need_evidence(isinstance(value, dict), code, 'witness JSONL row is not an object')
                rows.append(value)
    except (UnicodeDecodeError, ValueError) as exc:
        raise EvidenceRefusal(f'{code}: invalid witness JSONL {path}: {exc}') from exc
    return validate_arm06_witness_rows(rows, path.parent, code)


def validate_arm06_parity(record, base, code='REFUSE_ARM06_EVIDENCE'):
    need_evidence(isinstance(record, dict), code, 'arm 06 parity witness missing')
    need_evidence(record.get('status') == 'pass' and record.get('request_number') == 1, code,
                  'arm 06 parity witness is not a request-1 pass')
    need_evidence(record.get('down_solution') == 605556491 and record.get('bucket') == 128
                  and record.get('row_type') == 'numeric', code,
                  'arm 06 parity witness is not the reviewed down bucket/solution')
    need_evidence(record.get('N') == 2560 and record.get('K') == 640
                  and record.get('ldy') == 2560 and type(record.get('T')) is int
                  and record['T'] > 0, code, 'arm 06 parity witness shape differs')
    need_evidence(record.get('engine_sha256') == AC44 and record.get('helper_sha256') == HELPER_SHA,
                  code, 'arm 06 parity witness engine/helper pins differ')
    evidence = _normalise_ref(record.get('evidence'), base)
    bounded_evidence_ref(evidence, None, code)
    output = dict(record)
    output['evidence'] = evidence
    return output


def read_ref(base, record, code, require_true_bytes=False):
    need_evidence(isinstance(record, dict) and isinstance(record.get('path'), str) and record['path'],
                  code, 'evidence path missing')
    path = resolve_evidence_path(record['path'], base)
    raw = owner_file_bytes(path, code)
    digest = record.get('sha256')
    need_evidence(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) is not None,
                  code, f'evidence digest missing: {path}')
    need_evidence(C.sha_bytes(raw) == digest, code, f'evidence digest differs: {path}')
    if 'bytes' in record:
        need_evidence(len(raw) == record['bytes'], code, f'evidence size differs: {path}')
    return path, raw


def response_ok(code, response, model):
    if code != 200 or not isinstance(response, dict) or response.get('model') != model:
        return False
    choices = response.get('choices')
    if not isinstance(choices, list) or len(choices) != 1:
        return False
    choice = choices[0]
    if not isinstance(choice, dict) or choice.get('finish_reason') not in ('stop', 'length'):
        return False
    message = choice.get('message')
    if not isinstance(message, dict) or message.get('role') != 'assistant':
        return False
    content = message.get('content')
    if not isinstance(content, str) or not content.strip():
        return False
    usage = response.get('usage')
    if not isinstance(usage, dict):
        return False
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        if key in usage and (type(usage[key]) is not int or usage[key] < 0):
            return False
    return True


def validate_probe_request(record, code, model=None):
    model = model or wr_model()
    need_evidence(isinstance(record, dict), code, 'probe request record missing')
    need_evidence(record.get('request_number') == 1 and record.get('request_id') == 'request-1',
                  code, 'probe request is not request 1')
    need_evidence(record.get('http_status') == 200, code, 'probe request HTTP status is not 200')
    response = record.get('response')
    need_evidence(response_ok(record.get('http_status'), response, model), code,
                  'probe response lacks model/choice/finish/message/usage')
    need_evidence(record.get('ok') is True, code, 'probe request was not marked ok')
    need_evidence(record.get('response_sha256') == C.sha_obj(response), code,
                  'probe response digest differs from response body')
    need_evidence(isinstance(record.get('payload_sha256'), str)
                  and re.fullmatch(r'[0-9a-f]{64}', record['payload_sha256']) is not None,
                  code, 'probe payload digest missing')
    usage = record.get('usage')
    need_evidence(isinstance(usage, dict) and usage == response.get('usage'), code,
                  'probe usage differs from response usage')
    return record


def load_json_ref(base, record, code):
    path, raw = read_ref(base, record, code)
    try:
        return path, raw, json.loads(raw)
    except ValueError as exc:
        raise EvidenceRefusal(f'{code}: invalid JSON evidence {path}: {exc}') from exc


def ref_for(path):
    path = Path(path)
    raw = path.read_bytes()
    return {'path': str(path), 'sha256': C.sha_bytes(raw), 'bytes': len(raw)}


def validate_probe_result(obs, code):
    result = obs.get('probe_result')
    need_evidence(isinstance(result, dict) and result.get('ok') is True
                  and result.get('http_status') == 200
                  and isinstance(result.get('response_sha256'), str)
                  and re.fullmatch(r'[0-9a-f]{64}', result['response_sha256']) is not None
                  and result.get('model') == wr_model()
                  and result.get('finish_reason') in ('stop', 'length')
                  and isinstance(result.get('usage'), dict), code,
                  'live request-1 probe result is missing or not a clean completion')
    return result


def validate_identity(obs, qual_out, number):
    code = 'REFUSE_OBSERVATION'
    name = C.ARM_NAMES[number]
    need_evidence(isinstance(obs, dict) and obs.get('schema') == 'held-arm-qualification-observation-v1',
                  code, 'observation schema differs')
    need_evidence(obs.get('arm') == name and obs.get('number') == number, code, 'observation names another arm')
    need_evidence(obs.get('live_evidence') is True, code, 'observation is not declared live evidence')
    need_evidence(obs.get('source_config_sha256') == admission.ROLE_CONFIG_SHA[(name, 'qualification')],
                  code, 'observation source config differs from frozen qualification binding')
    ident = obs.get('identity')
    need_evidence(isinstance(ident, dict) and ident.get('path') and ident.get('sha256'), code, 'identity evidence missing')
    ipath, iraw, identity = load_json_ref(qual_out, ident, code)
    need_evidence(identity.get('config_sha256') == obs.get('runtime_config_sha256'),
                  code, 'identity runtime config digest mismatch')
    need_evidence(identity.get('source_config_sha256') == obs.get('source_config_sha256') ==
                  admission.ROLE_CONFIG_SHA[(name, 'qualification')],
                  code, 'identity source config differs from frozen qualification binding')
    need_evidence(identity.get('engine_sha256') == admission.ENGINE[name][0], code, 'identity engine differs')
    need_evidence(identity.get('helper_sha256') == HELPER_SHA and identity.get('launcher_sha256') == LAUNCHER_SHA,
                  code, 'identity helper/launcher differs')
    need_evidence(isinstance(identity.get('state'), dict) and identity['state'].get('generation') == 1,
                  code, 'identity is not first attached generation')
    need_evidence(set(identity.get('peers', {})) == {'engine', 'helper', 'server'}, code, 'identity peer set incomplete')
    need_evidence(isinstance(identity.get('boot_logs'), dict) and set(identity['boot_logs']) >= {'engine', 'helper', 'server'},
                  code, 'identity boot logs incomplete')
    need_evidence(isinstance(identity.get('env'), dict), code, 'identity env missing')
    runtime_path = obs.get('runtime_config_path')
    need_evidence(runtime_path and Path(runtime_path).is_file(), code, 'runtime config file missing')
    need_evidence(C.sha_file(runtime_path) == obs['runtime_config_sha256'], code, 'runtime config digest mismatch')
    need_evidence(identity.get('config') and Path(identity['config']).resolve() == Path(runtime_path).resolve(),
                  code, 'runtime config path differs from captured identity')
    return identity, ipath, iraw


def processes_from_identity(identity, obs):
    state = identity.get('state') or {}
    peers = identity.get('peers') or {}
    supervisor = identity.get('supervisor') or {}
    rows = obs.get('processes')
    need_evidence(isinstance(rows, dict) and set(rows) == set(admission.PEERS), 'REFUSE_OBSERVATION',
                  'receipt processes are incomplete')
    for key, row in rows.items():
        need_evidence(isinstance(row, list) and len(row) == 2 and all(type(x) is int and x > 0 for x in row),
                      'REFUSE_OBSERVATION', f'invalid process identity: {key}')
    need_evidence(rows['supervisor'] == [supervisor.get('pid'), int(supervisor.get('start_ticks', 0))],
                  'REFUSE_OBSERVATION', 'supervisor process differs from identity')
    launcher = identity.get('launcher') or {}
    need_evidence(state.get('launcher_pid') and rows['launcher'][0] == state['launcher_pid']
                  and rows['launcher'][1] == int(launcher.get('start_ticks', 0)),
                  'REFUSE_OBSERVATION', 'launcher process differs from identity state')
    for peer in ('engine', 'helper', 'server'):
        need_evidence(rows[peer] == [peers[peer].get('pid'), int(peers[peer].get('start_ticks', 0))],
                      'REFUSE_OBSERVATION', f'{peer} process differs from identity')
    return rows


def logs_from_identity(identity, obs):
    logs = obs.get('logs')
    need_evidence(isinstance(logs, dict) and set(logs) == set(admission.LOGS) and
                  all(isinstance(v, str) and v for v in logs.values()) and len(set(logs.values())) == 4,
                  'REFUSE_OBSERVATION', 'receipt log identities are incomplete or reused')
    boot = identity.get('boot_logs') or {}
    for key in ('engine', 'helper', 'server'):
        need_evidence(str(boot.get(key, {}).get('path')) == logs[key],
                      'REFUSE_OBSERVATION', f'{key} log identity differs from captured identity')
    need_evidence(logs['launcher'] == identity.get('launcher_log'),
                  'REFUSE_OBSERVATION', 'launcher log identity differs from captured identity')
    return logs


def drain_evidence(obs):
    drain = obs.get('drain')
    need_evidence(isinstance(drain, dict) and drain.get('departed') is True and drain.get('lane_absent') is True
                  and type(drain.get('quiet_from')) is int and type(drain.get('quiet_until')) is int
                  and drain['quiet_until'] - drain['quiet_from'] >= admission.MIN_QUIET,
                  'REFUSE_OBSERVATION', '20-second drain evidence missing or short')
    return drain


def check_live_env(obs, expected_checks, code):
    env = obs.get('live_engine_env')
    need_evidence(isinstance(env, dict), code, 'live engine environment snapshot missing')
    for key, value in expected_checks.items():
        if value is None:
            need_evidence(env.get(key) is None, code, f'live {key} must be absent, got {env.get(key)!r}')
        else:
            need_evidence(env.get(key) == value, code, f'live {key} is not {value!r}')
    return env


def parse_log_lines(text):
    lines = text.replace('\x00', '').splitlines()
    return lines


def verify_log_snapshot(ref, base, code):
    path, raw = read_ref(base, ref, code)
    return path, raw, parse_log_lines(raw.decode('utf-8', errors='replace'))


def arm03_proof(obs, qual_out):
    code = 'REFUSE_ARM03_EVIDENCE'
    identity, ipath, iraw = validate_identity(obs, qual_out, '03')
    processes_from_identity(identity, obs)
    logs_from_identity(identity, obs)
    drain_evidence(obs)
    validate_probe_result(obs, code)
    check_live_env(obs, {'STRATA_PREFILL_ATOMICS': 'not_allowed', 'STRATA_ROCBLAS_TUNING': None,
                         'STRATA_SELECT_SIMT': None}, code)
    atomics = obs.get('atomics_evidence')
    need_evidence(isinstance(atomics, dict), code, 'atomics evidence missing')
    logref = atomics.get('log')
    _, _, lines = verify_log_snapshot(logref, qual_out, code)
    need_evidence(lines.count(PROMPT_PIN_LINE) >= 1 and lines.count(LOOP_PIN_LINE) >= 1,
                  code, 'prompt/loop atomics pin took lines are missing')
    need_evidence(not any('pin FAILED' in line or "pin is OFF" in line for line in lines),
                  code, 'atomics pin failed or was off')
    need_evidence(lines.count(PIN_LINE) == 0, code, 'tuned handle pin appeared without a tuning table')
    need_evidence(atomics.get('STRATA_PREFILL_ATOMICS') == 'not_allowed' and atomics.get('table') is None,
                  code, 'atomics evidence record differs')
    profile = obs.get('default_profile')
    need_evidence(isinstance(profile, dict), code, 'default profile evidence missing')
    need_evidence(profile.get('feature_env') == {'STRATA_PREFILL_ATOMICS': 'not_allowed',
                                                'STRATA_ROCBLAS_TUNING': None, 'STRATA_SELECT_SIMT': None},
                  code, 'default profile feature env differs')
    need_evidence(profile.get('engine_sha256') == AC44 and profile.get('source_config_sha256') ==
                  admission.ROLE_CONFIG_SHA[(C.ARM_NAMES['03'], 'qualification')],
                  code, 'default profile pins differ')
    need_evidence(profile.get('table_absent') is True and profile.get('simt_absent') is True
                  and profile.get('table_path_absent') is True and profile.get('simt_path_absent') is True,
                  code, 'default profile is not the default path')
    proof = {
        'atomics_evidence': C.sha_obj(atomics),
        'matched_default_profile': C.sha_obj(profile),
        'atomics': 'not_allowed',
        'table': None,
    }
    need_evidence(admission.proof_shape('03', proof), code, 'arm 03 proof shape refused')
    return {'proof': proof, 'witness': None, 'identity': identity, 'source_config_sha256': obs['source_config_sha256']}


def owner_file_bytes(path, code, limit=256 * 1024 * 1024):
    path = Path(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            need_evidence(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                          and not info.st_mode & 0o022, code,
                          f'not an owner-controlled regular file: {path}')
            raw = stream.read(limit + 1)
    except OSError as exc:
        raise EvidenceRefusal(f'{code}: cannot read {path}: {exc}') from exc
    need_evidence(len(raw) <= limit, code, f'evidence file too large: {path}')
    return raw


def resolve_evidence_path(path_text, base):
    path = Path(path_text)
    if not path.is_absolute() and base is not None:
        path = Path(base) / path
    return path


def bounded_evidence_ref(record, base, code):
    need_evidence(isinstance(record, dict) and isinstance(record.get('path'), str) and record['path'],
                  code, 'evidence reference path missing')
    path = resolve_evidence_path(record['path'], base)
    raw = owner_file_bytes(path, code)
    digest = record.get('sha256')
    need_evidence(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) is not None,
                  code, f'evidence reference digest missing: {path}')
    need_evidence(C.sha_bytes(raw) == digest, code, f'evidence digest differs: {path}')
    if 'bytes' in record:
        need_evidence(len(raw) == record['bytes'], code, f'evidence size differs: {path}')
    offset, length = record.get('offset'), record.get('length')
    need_evidence(type(offset) is int and type(length) is int and offset >= 0 and length > 0
                  and offset + length <= len(raw), code,
                  f'evidence offset/length invalid: {path}')
    return path, raw, raw[offset:offset + length]


def decoded_slice(slice_bytes):
    return slice_bytes.decode('utf-8', errors='replace').replace('\x00', '')


def check_runtime_env(env, code, prefix='effective'):
    need_evidence(isinstance(env, dict), code, f'{prefix} environment missing')
    for key, value in RUNTIME_EXPECTED.items():
        need_evidence(env.get(key) == value, code, f'{prefix} {key} is not {value!r}')
    for key in ABSENT_ENV:
        need_evidence(env.get(key) is None, code, f'{prefix} {key} must be absent')
    for key in ('STRATA_ROCBLAS_VERBOSE',):
        need_evidence(env.get(key) == '1', code, f'{prefix} {key} is not 1')


def _line_table(raw):
    rows = []
    offset = 0
    for raw_line in raw.splitlines(keepends=True):
        text = raw_line.decode('utf-8', errors='replace').replace('\x00', '').rstrip('\r\n')
        rows.append({'text': text, 'start': offset, 'end': offset + len(raw_line)})
        offset += len(raw_line)
    return rows


def parse_arm06_log(raw, code='REFUSE_ARM06_EVIDENCE'):
    text = raw.decode('utf-8', errors='replace').replace('\x00', '')
    line_rows = _line_table(raw)
    lines = [row['text'] for row in line_rows]
    need_evidence('engine started:' in text, code, 'engine start marker missing')
    loads = lines.count(LOAD_LINE)
    need_evidence(loads >= 1 and lines.count(PIN_LINE) == loads,
                  code, 'tuned table load/atomics pin took lines missing or mismatched')
    need_evidence(not any('pin FAILED' in line or "pin is OFF" in line for line in lines),
                  code, 'atomics pin failed or was off')
    need_evidence(not any(marker in text for marker in
                          ('rocBLAS tuning architecture mismatch', 'rocBLAS version mismatch',
                           'rocBLAS handle creation failed', 'rocBLAS version query failed',
                           'HIP device query failed', 'community-made and STRATA_AMD_COMMUNITY_TUNING=0',
                           'rocBLAS tuning file', 'invalid rocBLAS tuning')),
                  code, 'tuned table did not load cleanly')
    table_rows = load_table_rows()
    summaries = []
    for line in lines:
        if 'rocBLAS tuning summary' in line:
            match = SUMMARY_RE.fullmatch(line)
            need_evidence(match is not None, code, 'malformed shutdown tuning summary line')
            summaries.append((int(match.group(1)), int(match.group(2))))
    need_evidence(bool(summaries), code, 'shutdown tuning summary missing')
    launches = sum(row[0] for row in summaries)
    fallbacks = sum(row[1] for row in summaries)
    picks, pick_events, defaults, default_events, refusal_events = [], [], [], [], []
    groups = {}
    for row in line_rows:
        line = row['text']
        if 'prefill gemm: rocBLAS solution ' in line and 'refused' not in line:
            match = PICK_RE.fullmatch(line)
            need_evidence(match is not None, code, 'malformed verbose solution line')
            solution, t, n, k, ldy = map(int, match.groups())
            picks.append((solution, t, n, k, ldy))
            event = {'kind': 'pick', 'solution': solution, 'T': t, 'N': n, 'K': k, 'ldy': ldy,
                     'line_no': len(pick_events) + len(default_events) + len(refusal_events) + 1,
                     'line_start': row['start'], 'line_end': row['end'], 'line': line}
            pick_events.append(event)
            continue
        if 'prefill gemm: rocBLAS default kernel' in line:
            match = DEFAULT_RE.fullmatch(line)
            need_evidence(match is not None, code, 'malformed verbose default/miss line')
            t, n, k, ldy = map(int, match.groups())
            defaults.append((t, n, k, ldy))
            event = {'kind': 'default', 'solution': None, 'T': t, 'N': n, 'K': k, 'ldy': ldy,
                     'line_start': row['start'], 'line_end': row['end'], 'line': line}
            default_events.append(event)
            continue
        match3 = REFUSAL3_RE.fullmatch(line)
        match12 = REFUSAL12_RE.fullmatch(line)
        if match3 or match12:
            match = match3 or match12
            solution, status, t, n, k, ldy = map(int, match.groups())
            kind = 'third' if match3 else 'early'
            event = {'kind': kind, 'solution': solution, 'status': status, 'T': t, 'N': n,
                     'K': k, 'ldy': ldy, 'ordinal_class': kind, 'quiet_suppressed': False,
                     'implied': False, 'line_start': row['start'], 'line_end': row['end'], 'line': line}
            replay = replay_expected(table_rows, t, n, k, ldy)
            need_evidence(replay is not None and replay['row_type'] == 'numeric'
                          and replay['solution'] == solution and status != 0,
                          code, 'refusal line does not match a numeric frozen table row')
            refusal_events.append(event)
            groups.setdefault((t, n, k, ldy), {'early': [], 'third': []})[kind].append(event)
            continue
        if 'refused' in line or 'the default kernel' in line:
            need_evidence(False, code, f'malformed refusal line: {line}')
    early_total = third_total = implied_total = dedup_total = 0
    stream_complete = True
    for key, group in sorted(groups.items()):
        early, third = group['early'], group['third']
        if len(early) > 2 or len(third) > 1:
            stream_complete = False
        for index, event in enumerate(early, 1):
            event['ordinal'] = min(index, 3)
        for event in third:
            event['ordinal'] = 3
        missing = 0
        if third and len(early) < 2:
            missing = 2 - len(early)
            implied_total += missing
            stream_complete = False
        early_total += len(early)
        third_total += len(third)
        if len(early) > 2 or len(third) > 1:
            dedup_total += len(early) + len(third)
        elif third:
            dedup_total += 3
        else:
            dedup_total += len(early)
    result = {
        'picks': picks, 'defaults': defaults, 'launches': launches, 'fallbacks': fallbacks,
        'summaries': summaries, 'refusal_events': refusal_events,
        'pick_events': pick_events, 'default_events': default_events,
        'first_two_refusals': early_total, 'third_refusals': third_total,
        'implied_refusals': implied_total, 'dedup_refusals': dedup_total,
        'refusal_stream_complete': stream_complete,
        'log_sha256': C.sha_bytes(raw), 'raw': raw, 'lines': lines,
    }
    return result


def verify_arm06_log(logref, base):
    code = 'REFUSE_ARM06_EVIDENCE'
    _, raw, _ = verify_log_snapshot(logref, base, code)
    result = parse_arm06_log(raw, code)
    need_evidence(result['launches'] > 0, code, 'shutdown counters require tuned_launches>0')
    need_evidence(not result['defaults'], code, 'table miss/default kernel line present')
    need_evidence(not result['refusal_events'], code, 'solution refusal line present')
    return result


def parse_lookup_events(raw_segment, table_rows, code):
    events = []
    for row in _line_table(raw_segment):
        line = row['text']
        if 'prefill gemm: rocBLAS solution ' in line and 'refused' not in line:
            match = PICK_RE.fullmatch(line)
            need_evidence(match is not None, code, 'malformed verbose solution line')
            solution, t, n, k, ldy = map(int, match.groups())
            replay = replay_expected(table_rows, t, n, k, ldy)
            need_evidence(replay is not None and replay['solution'] is not None
                          and replay['solution'] == solution, code,
                          'log solution line contradicts frozen table replay')
            events.append({'kind': 'pick', 'solution': solution, 'T': t, 'N': n, 'K': k,
                           'ldy': ldy, 'line_start': row['start'], 'line_end': row['end']})
            continue
        if 'prefill gemm: rocBLAS default kernel' in line:
            match = DEFAULT_RE.fullmatch(line)
            need_evidence(match is not None, code, 'malformed verbose default/miss line')
            t, n, k, ldy = map(int, match.groups())
            replay = replay_expected(table_rows, t, n, k, ldy)
            need_evidence(replay is None or replay['solution'] is None, code,
                          'log default line contradicts numeric frozen table row')
            events.append({'kind': 'default', 'T': t, 'N': n, 'K': k, 'ldy': ldy,
                           'expected_kind': 'miss' if replay is None else 'default_bucket',
                           'bucket': None if replay is None else replay['bucket'],
                           'row_line': 0 if replay is None else replay['row_line'],
                           'line_start': row['start'], 'line_end': row['end']})
            continue
        match3 = REFUSAL3_RE.fullmatch(line)
        match12 = REFUSAL12_RE.fullmatch(line)
        if match3 or match12:
            match = match3 or match12
            solution, status, t, n, k, ldy = map(int, match.groups())
            replay = replay_expected(table_rows, t, n, k, ldy)
            need_evidence(replay is not None and replay['solution'] == solution and status != 0,
                          code, 'log refusal line contradicts frozen table replay')
            events.append({'kind': 'refused', 'solution': solution, 'status': status,
                           'T': t, 'N': n, 'K': k, 'ldy': ldy,
                           'line_start': row['start'], 'line_end': row['end']})
    return events


def arm06_proof(obs, qual_out):
    code = 'REFUSE_ARM06_EVIDENCE'
    identity, ipath, iraw = validate_identity(obs, qual_out, '06')
    processes_from_identity(identity, obs)
    logs_from_identity(identity, obs)
    drain_evidence(obs)
    env = check_live_env(obs, {'STRATA_PREFILL_ATOMICS': 'not_allowed',
                               'STRATA_ROCBLAS_TUNING': str(C.TABLE),
                               'STRATA_ROCBLAS_VERBOSE': '1', 'STRATA_SELECT_SIMT': None}, code)
    probe_config = obs.get('probe_config')
    need_evidence(isinstance(probe_config, dict) and probe_config.get('path'), code,
                  'probe config evidence missing')
    ppath, praw = read_ref(qual_out, probe_config, code)
    cfg = json.loads(praw)
    need_evidence(cfg.get('env', {}).get('STRATA_ROCBLAS_VERBOSE') == '1'
                  and 'STRATA_ROCBLAS_VERBOSE' not in cfg.get('env_unset', []),
                  code, 'probe config does not carry literal STRATA_ROCBLAS_VERBOSE=1')
    need_evidence(obs.get('source_config_sha256') ==
                  admission.ROLE_CONFIG_SHA[(C.ARM_NAMES['06'], 'qualification')],
                  code, 'frozen source config binding differs')
    need_evidence(probe_config.get('sha256') == obs.get('probe_config_sha256'),
                  code, 'probe config digest differs')
    payload = obs.get('evidence_payload')
    need_evidence(isinstance(payload, dict), code, 'request evidence files missing')
    for key in ('request', 'dispatches', 'verdict', 'parity', 'matched_03_control',
                'probe_request', 'shutdown_evidence'):
        need_evidence(key in payload, code, f'evidence payload lacks {key}')
    reqpath, reqraw, req = load_json_ref(qual_out, payload.get('request'), code)
    dispref = payload.get('dispatches')
    need_evidence(isinstance(dispref, dict) and dispref.get('path'), code,
                  'dispatches JSONL missing')
    dpath, draw = read_ref(qual_out, dispref, code)
    vpath, vraw, verdict = load_json_ref(qual_out, payload.get('verdict'), code)
    parityref = payload.get('parity')
    parity_path, parity_raw, parity = load_json_ref(qual_out, parityref, code)
    controlref = payload.get('matched_03_control')
    cpath, craw, control = load_json_ref(qual_out, controlref, code)
    probepath, proberaw, probe_record = load_json_ref(qual_out, payload.get('probe_request'), code)
    validate_probe_request(probe_record, code, model=wr_model())
    shutdown_path, shutdown_raw, shutdown = load_json_ref(qual_out, payload.get('shutdown_evidence'), code)
    required_req = ('request_id', 'payload_path', 'payload_sha256', 'http_status',
                    'reused_tokens', 'read_tokens', 'executable_sha256', 'helper_sha256',
                    'table_sha256', 'config_sha256', 'engine_pid', 'engine_start_ticks',
                    'effective_child_env', 'engine_log', 'engine_log_offset_before',
                    'engine_log_offset_after', 'response_sha256', 'usage',
                    'device_provenance', 'handle_provenance', 'serve_line_spans')
    need_evidence(all(k in req for k in required_req), code,
                  'verbose request record is incomplete')
    need_evidence(req['request_id'] == 'request-1' and req['http_status'] == 200
                  and req['reused_tokens'] == 0 and req['read_tokens'] == 65, code,
                  'request must be one completed 65-token read with zero reuse')
    need_evidence(req['response_sha256'] == probe_record['response_sha256']
                  and req['usage'] == probe_record['usage'], code,
                  'verbose request response differs from probe request evidence')
    need_evidence(req['executable_sha256'] == AC44 and req['helper_sha256'] == HELPER_SHA
                  and req['table_sha256'] == TABLE_SHA, code,
                  'request executable/helper/table pin differs')
    need_evidence(req['config_sha256'] == probe_config['sha256'], code,
                  'request config pin differs from probe config')
    need_evidence(req['engine_pid'] == identity['peers']['engine']['pid']
                  and req['engine_start_ticks'] == int(identity['peers']['engine']['start_ticks']),
                  code, 'request engine identity differs from captured identity')
    for field in ('device_provenance', 'handle_provenance'):
        need_evidence(isinstance(req[field], str) and req[field].strip(), code,
                      f'request lacks {field}')
    check_runtime_env(req['effective_child_env'], code, 'effective child')
    payload_path = Path(req['payload_path'])
    if not payload_path.is_absolute():
        payload_path = Path(qual_out) / payload_path
    need_evidence(payload_path.is_file() and C.sha_file(payload_path) == req['payload_sha256'],
                  code, 'request payload file/digest missing')
    req_payload = json.loads(payload_path.read_bytes())
    need_evidence(req_payload.get('max_tokens') == 1 and req_payload.get('temperature') == 0
                  and req_payload.get('stream') is False, code,
                  'probe payload fields differ')
    log_path, lograw = read_ref(qual_out, req['engine_log'], code)
    need_evidence(log_path.resolve() == Path(identity['boot_logs']['engine']['path']).resolve(),
                  code, 'request engine log differs from captured engine log')
    for field in ('device', 'inode'):
        need_evidence(type(req['engine_log'].get(field)) is int and req['engine_log'][field] >= 0,
                      code, f'request engine log reference lacks {field}')
    logcheck = parse_arm06_log(lograw, code)
    need_evidence(logcheck['log_sha256'] == req['engine_log'].get('sha256'), code,
                  'engine log digest differs')
    need_evidence(logcheck['launches'] > 0, code,
                  'shutdown counters require tuned_launches>0')
    need_evidence(logcheck['refusal_stream_complete'], code,
                  'refusal event stream is incomplete or ambiguous')
    before, after = req['engine_log_offset_before'], req['engine_log_offset_after']
    need_evidence(type(before) is int and type(after) is int
                  and 0 <= before < after <= len(lograw), code,
                  'request engine-log byte boundaries are invalid')
    spans = req['serve_line_spans']
    need_evidence(isinstance(spans, list) and spans, code, 'serve-line byte spans missing')
    serve_seen = False
    for span in spans:
        need_evidence(isinstance(span, list) and len(span) == 2
                      and all(type(v) is int for v in span)
                      and before <= span[0] < span[1] <= after, code,
                      'serve-line span is outside request boundaries')
        serve_text = decoded_slice(lograw[span[0]:span[1]])
        for line in serve_text.splitlines():
            match = SERVER_PROMPT_RE.search(line)
            if match and tuple(map(int, match.groups())) == (65, 0, 65):
                serve_seen = True
    need_evidence(serve_seen, code, 'serve-line spans do not show a 65-token read with zero reuse')
    need_evidence(shutdown.get('schema') == 'tuned-shutdown-evidence-v1'
                  and shutdown.get('tuned_launches') == logcheck['launches']
                  and shutdown.get('fallbacks') == logcheck['fallbacks']
                  and shutdown.get('summaries') == [list(row) for row in logcheck['summaries']]
                  and shutdown.get('engine_log_sha256') == logcheck['log_sha256']
                  and shutdown.get('request_digest') == C.sha_file(reqpath), code,
                  'separate tuned shutdown evidence does not reconcile with log/request')
    table_rows = load_table_rows()
    raw_rows = []
    try:
        for line in draw.decode('utf-8').splitlines():
            if line.strip():
                value = json.loads(line)
                need_evidence(isinstance(value, dict), code, 'dispatch row is not an object')
                raw_rows.append(value)
    except (UnicodeDecodeError, ValueError) as exc:
        raise EvidenceRefusal(f'{code}: invalid dispatch JSONL: {exc}') from exc
    witness_info = validate_arm06_witness_rows(raw_rows, qual_out, code)
    rows = witness_info['rows']
    for row in rows:
        need_evidence(row['device'] == req['device_provenance']
                      and row['handle'] == req['handle_provenance'], code,
                      'dispatch handle/device differs from request provenance')
    stock_events = parse_lookup_events(lograw, table_rows, code)
    used_rows = set()
    for event in stock_events:
        phase = 'request' if before <= event['line_start'] < after else 'startup'
        shape = (event['T'], event['N'], event['K'], event['ldy'])
        matched_index = None
        for index, row in enumerate(rows):
            if index in used_rows:
                continue
            if row['phase'] != phase or (row['T'], row['N'], row['K'], row['ldy']) != shape:
                continue
            matched = False
            if event['kind'] == 'pick':
                if (row['row_type'] == 'numeric' and row['cache_hit'] is False
                        and row['disposition'] in ('accepted', 'refused')
                        and row['solution'] == event['solution']):
                    matched = True
            elif event['kind'] == 'default':
                if event['expected_kind'] == 'miss':
                    if (row['row_type'] == 'miss' and row['cache_hit'] is False
                            and row['disposition'] == 'miss' and row['bucket'] is None):
                        matched = True
                elif (row['row_type'] == 'default' and row['cache_hit'] is False
                      and row['disposition'] == 'default_bucket'
                      and row['bucket'] == event['bucket']
                      and row['row_line'] == event['row_line']):
                    matched = True
            elif event['kind'] == 'refused':
                if (row['row_type'] == 'numeric' and row['disposition'] == 'refused'
                        and row['solution'] == event['solution']
                        and row['refusal_status'] == event['status']):
                    matched = True
            if matched:
                matched_index = index
                break
        need_evidence(matched_index is not None, code,
                      f'stock verbose event lacks a distinct bound witness row: {event["kind"]} T={event["T"]}')
        used_rows.add(matched_index)
    non_cached = [index for index, row in enumerate(rows) if row['cache_hit'] is False]
    need_evidence(set(non_cached) == used_rows, code,
                  'non-cached witness rows do not exactly cover the stock verbose event stream')
    request_rows = witness_info['request_rows']
    request_events = [event for event in stock_events if before <= event['line_start'] < after]
    for row in request_rows:
        if row['cache_hit'] is True:
            continue
        shape = (row['T'], row['N'], row['K'], row['ldy'])
        matching = [event for event in request_events
                    if (event['T'], event['N'], event['K'], event['ldy']) == shape]
        if row['disposition'] == 'accepted':
            ok = any(event['kind'] == 'pick' and event['solution'] == row['solution']
                     for event in matching)
        elif row['disposition'] == 'refused':
            ok = any(event['kind'] == 'refused' and event['solution'] == row['solution']
                     and event['status'] == row['refusal_status'] for event in matching)
        elif row['disposition'] == 'default_bucket':
            ok = any(event['kind'] == 'default' and event['expected_kind'] == 'default_bucket'
                     and event['bucket'] == row['bucket'] for event in matching)
        else:
            ok = any(event['kind'] == 'default' and event['expected_kind'] == 'miss'
                     for event in matching)
        need_evidence(ok, code,
                      'non-cached request witness row lacks matching stock verbose line')
    refusal_by_key = {}
    for event in logcheck['refusal_events']:
        key = (event['T'], event['N'], event['K'], event['ldy'])
        refusal_by_key.setdefault(key, []).append(event)
    for key, events in refusal_by_key.items():
        early = sum(1 for event in events if event['ordinal_class'] == 'early')
        third = sum(1 for event in events if event['ordinal_class'] == 'third')
        expected_dedup = 3 if third else early
        witness_count = sum(1 for row in rows if row['disposition'] == 'refused'
                            and (row['T'], row['N'], row['K'], row['ldy']) == key)
        need_evidence(witness_count == expected_dedup, code,
                      'refused witness count does not reconcile with refusal log stream')
        for phase in ('request', 'startup'):
            in_request = phase == 'request'
            phase_events = [event for event in events
                            if (before <= event['line_start'] < after) is in_request]
            phase_early = sum(1 for event in phase_events if event['ordinal_class'] == 'early')
            phase_third = sum(1 for event in phase_events if event['ordinal_class'] == 'third')
            phase_count = sum(1 for row in rows if row['phase'] == phase
                              and row['disposition'] == 'refused'
                              and (row['T'], row['N'], row['K'], row['ldy']) == key)
            need_evidence(phase_count == (3 if phase_third else phase_early), code,
                          'refused witness phase count does not reconcile with refusal log stream')
    need_evidence(witness_info['lifetime_counts']['refused'] == logcheck['dedup_refusals']
                  == logcheck['fallbacks'], code,
                  'deduplicated refusal total does not reconcile with shutdown fallbacks')
    need_evidence(witness_info['lifetime_counts']['accepted'] == logcheck['launches'], code,
                  'accepted dispatch total does not reconcile with shutdown tuned launches')
    need_evidence(verdict.get('coverage_complete') is True and verdict.get('status') == 'pass'
                  and verdict.get('named_failure_reason') in (None, ''), code,
                  'strict verbose verdict is not pass')
    zero_keys = ('fallbacks', 'refusals', 'default_bucket_hits', 'table_misses',
                 'unobservable_dispatches')
    expected_zero = {
        'fallbacks': logcheck['fallbacks'],
        'refusals': witness_info['lifetime_counts']['refused'],
        'default_bucket_hits': witness_info['lifetime_counts']['default_bucket'],
        'table_misses': witness_info['lifetime_counts']['miss'],
        'unobservable_dispatches': witness_info['lifetime_counts']['unobservable'],
    }
    for key in zero_keys:
        need_evidence(verdict.get(key) == expected_zero[key], code,
                      f'verdict {key} does not reconcile with evidence')
        need_evidence(verdict.get(key) == 0, code, f'zero-tolerance counter is not zero: {key}')
    need_evidence(verdict.get('accepted_dispatches') == witness_info['lifetime_counts']['accepted']
                  == logcheck['launches'], code,
                  'accepted dispatch total does not reconcile')
    need_evidence(verdict.get('accepted_down_dispatches')
                  == len(witness_info['accepted_down']) >= 1, code,
                  'accepted down count does not reconcile')
    need_evidence(verdict.get('request_dispositions') == witness_info['request_counts']
                  and verdict.get('disposition_counts') == witness_info['lifetime_counts']
                  and verdict.get('request_counts_by_shape') == witness_info['request_counts_by_shape']
                  and verdict.get('matched_down_cases') == witness_info['matched_down_cases'],
                  code, 'verdict request/lifetime disposition or down-case counts differ')
    need_evidence(verdict.get('tuned_launches') == logcheck['launches']
                  and verdict.get('shutdown_fallbacks') == logcheck['fallbacks']
                  and verdict.get('first_two_refusals') == logcheck['first_two_refusals']
                  and verdict.get('third_refusals') == logcheck['third_refusals']
                  and verdict.get('shutdown_summaries') == [list(row) for row in logcheck['summaries']],
                  code, 'verdict lifetime counters do not reconcile with shutdown summaries')
    need_evidence(verdict.get('request_digest') == C.sha_file(reqpath)
                  and verdict.get('dispatch_witness') == C.sha_bytes(draw)
                  and verdict.get('parity_sha256') == C.sha_file(parity_path)
                  and verdict.get('matched_03_control_sha256') == C.sha_file(cpath)
                  and verdict.get('probe_config_sha256') == probe_config['sha256']
                  and verdict.get('probe_request_sha256') == C.sha_file(probepath)
                  and verdict.get('shutdown_evidence_sha256') == C.sha_file(shutdown_path),
                  code, 'verdict does not link request/dispatch/parity/control/shutdown evidence')
    evidence_map = verdict.get('evidence_sha256')
    need_evidence(isinstance(evidence_map, dict)
                  and evidence_map.get('request') == C.sha_file(reqpath)
                  and evidence_map.get('dispatches') == C.sha_bytes(draw)
                  and evidence_map.get('parity') == C.sha_file(parity_path)
                  and evidence_map.get('matched_03_control') == C.sha_file(cpath)
                  and evidence_map.get('probe_request') == C.sha_file(probepath)
                  and evidence_map.get('probe_config') == probe_config['sha256']
                  and evidence_map.get('shutdown_evidence') == C.sha_file(shutdown_path)
                  and evidence_map.get('engine_log') == logcheck['log_sha256'],
                  code, 'verdict evidence digest map differs')
    parity = validate_arm06_parity(parity, qual_out, code)
    need_evidence(any(row['T'] == parity['T'] and row['solution'] == parity['down_solution']
                      and row['bucket'] == parity['bucket'] and row['row_type'] == 'numeric'
                      for row in witness_info['accepted_down']), code,
                  'arm 06 parity witness does not match an accepted down dispatch')
    need_evidence(control.get('matched') is True and control.get('same_base_profile') is True
                  and isinstance(control.get('arm03_observation_sha256'), str)
                  and re.fullmatch(r'[0-9a-f]{64}', control['arm03_observation_sha256']) is not None,
                  code, 'matched 03 control missing')
    a3rel = control.get('arm03_observation_path')
    need_evidence(isinstance(a3rel, str) and a3rel, code, 'matched 03 observation path missing')
    a3path = Path(a3rel)
    if not a3path.is_absolute():
        a3path = Path(qual_out) / a3path
    a3raw = owner_file_bytes(a3path, code)
    need_evidence(C.sha_bytes(a3raw) == control['arm03_observation_sha256'], code,
                  'matched 03 observation digest differs')
    a3 = json.loads(a3raw)
    arm03_proof(a3, qual_out)
    a3env = check_live_env(a3, {'STRATA_PREFILL_ATOMICS': 'not_allowed',
                                'STRATA_ROCBLAS_TUNING': None,
                                'STRATA_ROCBLAS_VERBOSE': None}, code)
    need_evidence(a3env.get('STRATA_PREFILL_ATOMICS') == 'not_allowed', code,
                  'matched 03 observation is not the default control')
    first = witness_info['accepted_down'][0]
    proof = {
        'request_digest': C.sha_file(reqpath),
        'dispatch_witness': C.sha_bytes(draw),
        'parity': C.sha_file(parity_path),
        'matched_03_control': C.sha_file(cpath),
        'probe_tokens': 65,
        'atomics': 'not_allowed',
        'table': TABLE_SHA,
        'actual_T': first['T'],
        'nearest_row': first['row_line'],
        'solution': first['solution'],
        'request_bound_complete': True,
        'accepted_down_dispatches': len(witness_info['accepted_down']),
        'fallbacks': 0,
        'refusals': 0,
        'default_bucket_hits': 0,
        'table_misses': 0,
        'unobservable_dispatches': 0,
        'probe_config_sha256': probe_config['sha256'],
        'evidence_sha256': {'request': C.sha_file(reqpath), 'dispatches': C.sha_bytes(draw),
                            'verdict': C.sha_file(vpath), 'parity': C.sha_file(parity_path),
                            'matched_03_control': C.sha_file(cpath),
                            'probe_request': C.sha_file(probepath),
                            'probe_config': probe_config['sha256'],
                            'shutdown_evidence': C.sha_file(shutdown_path),
                            'engine_log': logcheck['log_sha256']},
    }
    need_evidence(admission.proof_shape('06', proof), code, 'arm 06 proof shape refused')
    return {'proof': proof, 'witness': None, 'identity': identity,
            'source_config_sha256': obs['source_config_sha256']}


def _arm07_expected(arm):
    rows = {}
    for cid in CASE_IDS:
        if cid.startswith('3f flat-f16'):
            count = int(cid.rsplit(' ', 1)[1])
            half = '<__half>'
            if arm == 'ON' and count == 6:
                route, block, grid = 'dequant_flat_pairs_kernel' + half, (64, 1, 1), (3, 1, 1)
            else:
                route, block, grid = 'dequant_flat_kernel' + half, (32, 1, 1), (count, 1, 1)
            canary = '0x5555'
        elif cid.startswith('3f flat-f32'):
            count = int(cid.rsplit(' ', 1)[1])
            if arm == 'ON' and count == 6:
                route, block, grid = 'dequant_flat_pairs_kernel<float>', (64, 1, 1), (3, 1, 1)
            else:
                route, block, grid = 'dequant_flat_kernel<float>', (32, 1, 1), (count, 1, 1)
            canary = '0x55555555'
        elif cid.startswith('3f gate-up'):
            canary = '0x5555'
            if 'rows 1' in cid:
                route, block, grid = 'dequant_gu_kernel', (32, 1, 1), (1, 2, 1)
            elif 'rows 3' in cid:
                route, block, grid = 'dequant_gu_kernel', (32, 1, 1), (15, 2, 1)
            elif arm == 'ON':
                route, block, grid = 'dequant_gu_pairs_kernel', (64, 1, 1), (5, 2, 1)
            else:
                route, block, grid = 'dequant_gu_kernel', (32, 1, 1), (10, 2, 1)
        else:
            route, block, grid = 'dequant_flat_kernel<float>', (32, 1, 1), (3, 1, 1)
            canary = '0x55555555'
        rows[cid] = {'route': route, 'block': block, 'grid': grid, 'canary': canary}
    return rows


ARM07_SYNTHETIC = {'OFF': _arm07_expected('OFF'), 'ON': _arm07_expected('ON')}
ARM07_HIP_Q2 = {
    'OFF': {'route': 'dequant_flat_kernel<__half>', 'block': (32, 1, 1), 'grid': (4, 1, 1)},
    'ON': {'route': 'dequant_flat_pairs_kernel<__half>', 'block': (64, 1, 1), 'grid': (2, 1, 1)},
}
ARM07_FIXTURE = {
    'OFF': {'route': 'dequant_flat_kernel<float>', 'block': (32, 1, 1), 'grid': (32, 1, 1)},
    'ON': {'route': 'dequant_flat_pairs_kernel<float>', 'block': (64, 1, 1), 'grid': (16, 1, 1)},
}


def check_gate_runtime(runtime, device, code):
    need_evidence(isinstance(runtime, dict)
                  and runtime.get('LD_LIBRARY_PATH') ==
                  '/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib'
                  and runtime.get('HSA_OVERRIDE_GFX_VERSION') == '9.0.6'
                  and runtime.get('AMD_LOG_LEVEL') == '4'
                  and runtime.get('AMD_LOG_MASK') == '65672'
                  and runtime.get('AMD_LOG_LEVEL_FILE') is None,
                  code, 'gate runtime/logging environment differs')
    need_evidence(isinstance(device, dict) and device.get('gfx') == 'gfx906'
                  and device.get('pinned') is True
                  and isinstance(device.get('id'), str) and device['id'].strip()
                  and device.get('ordinals') is not None,
                  code, 'gate physical device is not pinned gfx906')
    return device['id']


ARM07_ATTRIBUTION_METHOD = 'rocclr_native_serial_case_markers_v1'
ARM07_DEQUANT_EMITTED_SYMBOL_TO_ROUTE = {
    '_ZN6strata7kernels12_GLOBAL__N_117dequant_gu_kernelEiPKvS3_lP6__halfPKf':
        'dequant_gu_kernel',
    '_ZN6strata7kernels12_GLOBAL__N_119dequant_flat_kernelI6__halfEEviPKvPT_PKf':
        'dequant_flat_kernel<__half>',
    '_ZN6strata7kernels12_GLOBAL__N_119dequant_flat_kernelIfEEviPKvPT_PKf':
        'dequant_flat_kernel<float>',
    '_ZN6strata7kernels12_GLOBAL__N_123dequant_gu_pairs_kernelEiPKvS3_lP6__halfPKf':
        'dequant_gu_pairs_kernel',
    '_ZN6strata7kernels12_GLOBAL__N_125dequant_flat_pairs_kernelI6__halfEEviPKvPT_PKf':
        'dequant_flat_pairs_kernel<__half>',
    '_ZN6strata7kernels12_GLOBAL__N_125dequant_flat_pairs_kernelIfEEviPKvPT_PKf':
        'dequant_flat_pairs_kernel<float>',
}
ARM07_SUPPORT_EMITTED_SYMBOL_TO_ROUTE = {
    '_ZN6strata7kernels12_GLOBAL__N_120quantize_q8_1_kernelEPKfP10block_q8_1x':
        'quantize_q8_1_kernel',
}
for _t in (16, 17, 18, 21, 22, 29):
    for _n in (1, 2, 3, 4, 5, 6):
        ARM07_SUPPORT_EMITTED_SYMBOL_TO_ROUTE[
            f'_ZN6strata7kernels12_GLOBAL__N_117mmvq_multi_kernelILi{_t}ELi{_n}ELb0ELb1EEEvPKhmPK10block_q8_1Pfiii'
        ] = f'mmvq_multi_kernel<{_t},{_n},false,true>'
    ARM07_SUPPORT_EMITTED_SYMBOL_TO_ROUTE[
        f'_ZN6strata7kernels12_GLOBAL__N_117mmvq_multi_kernelILi{_t}ELi8ELb0ELb0EEEvPKhmPK10block_q8_1Pfiii'
    ] = f'mmvq_multi_kernel<{_t},8,false,false>'
for _traits_mangled, _traits_route in (
        ('11SmallTraitsINS1_10IQ4NLBlockELi4EE', 'SmallTraits<IQ4NLBlock,4>'),
        ('11IQ4XSTraits', 'IQ4XSTraits'),
        ('9Q20Traits', 'Q20Traits'),
        ('9Q3KTraits', 'Q3KTraits')):
    for _n in (1, 2, 3, 4, 5, 6, 7, 8):
        ARM07_SUPPORT_EMITTED_SYMBOL_TO_ROUTE[
            f'_ZN6strata7kernels12_GLOBAL__N_123native_mmvq_wave_kernelINS1_{_traits_mangled}ELi{_n}ELi1ELb0EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfiiPKi'
        ] = f'native_mmvq_wave_kernel<{_traits_route},{_n},1,false>'
ARM07_EMITTED_SYMBOL_TO_ROUTE = {
    **ARM07_DEQUANT_EMITTED_SYMBOL_TO_ROUTE, **ARM07_SUPPORT_EMITTED_SYMBOL_TO_ROUTE}
ARM07_ROUTE_TO_EMITTED_SYMBOLS = {}
for _sym, _route in ARM07_EMITTED_SYMBOL_TO_ROUTE.items():
    ARM07_ROUTE_TO_EMITTED_SYMBOLS.setdefault(_route, set()).add(_sym)
ARM07_HIP_Q2_EMITTED_SYMBOLS = {
    'OFF': frozenset({
        '_ZN6strata7kernels12_GLOBAL__N_119dequant_flat_kernelI6__halfEEviPKvPT_PKf'}),
    'ON': frozenset({
        '_ZN6strata7kernels12_GLOBAL__N_125dequant_flat_pairs_kernelI6__halfEEviPKvPT_PKf'}),
}
ARM07_EMITTED_REQUIRED_COUNTS = {'OFF': 78, 'ON': 81}
ARM07_CAPTURE_BINARIES = {
    ('iq_parity', 'OFF'): (C.OFF_BIN, C.OFF_SHA),
    ('iq_parity', 'ON'): (C.ON_BIN, C.ON_SHA),
    ('hip_q2_zero', 'OFF'): (C.OFF_HIP_Q2, C.OFF_HIP_Q2_SHA),
    ('hip_q2_zero', 'ON'): (C.ON_HIP_Q2, C.ON_HIP_Q2_SHA),
}


def arm07_required_emitted_symbols(arm):
    return sorted(sym for sym in ARM07_EMITTED_SYMBOL_TO_ROUTE
                  if arm == 'ON' or 'pairs_kernel' not in sym)


def _validate_case_raw(row, capture_name, expected_route, expected_block, expected_grid,
                       raw_bytes, code):
    raw = row.get('raw')
    need_evidence(isinstance(raw, dict), code, 'case raw evidence missing')
    need_evidence(raw.get('capture') == capture_name, code, 'case names another raw capture')
    byte_range = raw.get('byte_range')
    need_evidence(isinstance(byte_range, list) and len(byte_range) == 2
                  and all(type(v) is int for v in byte_range)
                  and 0 <= byte_range[0] < byte_range[1] <= len(raw_bytes), code,
                  'case raw byte range is invalid')
    slice_text = decoded_slice(raw_bytes[byte_range[0]:byte_range[1]])
    observed = raw.get('observed_symbol')
    need_evidence(isinstance(observed, str)
                  and observed in ARM07_EMITTED_SYMBOL_TO_ROUTE
                  and ARM07_EMITTED_SYMBOL_TO_ROUTE[observed] == expected_route, code,
                  'case raw emitted symbol is not proven for the expected route')
    need_evidence(raw.get('shader_name') == observed
                  and raw.get('decoded_route') == expected_route, code,
                  'case raw observed symbol or decoded route differs')
    shader_line = raw.get('shader_line')
    need_evidence(isinstance(shader_line, str)
                  and f'ShaderName : {observed}' in shader_line
                  and shader_line in slice_text
                  and f'ShaderName : {observed}' in slice_text, code,
                  'case raw slice lacks the emitted ShaderName line')
    mapping = raw.get('symbol_to_object_mapping')
    packet = raw.get('dispatch_packet')
    need_evidence(isinstance(mapping, dict)
                  and mapping.get('basis') == ARM07_ATTRIBUTION_METHOD
                  and mapping.get('kernel_symbol') == observed
                  and mapping.get('decoded_route') == expected_route
                  and mapping.get('symbol_basis') == 'exact_pinned_binary_emitted_symbol_to_route',
                  code, 'case raw symbol-to-object mapping is not proven')
    if isinstance(packet, dict):
        need_evidence(mapping.get('kernel_obj') == packet.get('kernel_obj'), code,
                      'case raw symbol-to-object mapping kernel_obj differs')
    linkage = mapping.get('dispatch_id_linkage')
    shader_did, packet_did = raw.get('shader_dispatch_id'), raw.get('dispatch_id')
    need_evidence(isinstance(linkage, dict)
                  and linkage.get('shader_dispatch_id') == shader_did
                  and linkage.get('packet_dispatch_id') == packet_did, code,
                  'case raw dispatch-id linkage differs')
    if shader_did is None and packet_did is None:
        need_evidence(linkage.get('status') == 'both_absent_serial_submit_context', code,
                      'case raw absent dispatch-id linkage status differs')
    else:
        need_evidence(shader_did is not None and packet_did is not None
                      and shader_did == packet_did
                      and linkage.get('status') == 'equal', code,
                      'case raw dispatch-id linkage is mismatched or one-sided')
    need_evidence(isinstance(packet, dict) and packet.get('type') == 2, code,
                  'case dispatch packet is not type=2')
    grid_raw, workgroup = packet.get('grid'), packet.get('workgroup')
    need_evidence(isinstance(grid_raw, list) and isinstance(workgroup, list)
                  and len(grid_raw) == 3 and len(workgroup) == 3
                  and all(type(v) is int and v > 0 for v in grid_raw + workgroup), code,
                  'case dispatch packet grid/workgroup is invalid')
    need_evidence(all(g % w == 0 for g, w in zip(grid_raw, workgroup)), code,
                  'case raw grid is not an exact multiple of workgroup')
    normalized = tuple(g // w for g, w in zip(grid_raw, workgroup))
    need_evidence(tuple(workgroup) == tuple(expected_block), code,
                  'case workgroup differs from expected block')
    need_evidence(normalized == tuple(expected_grid), code,
                  'case normalized grid differs from expected grid')
    packet_line = raw.get('packet_line')
    grid_text = f"grid=[{grid_raw[0]}, {grid_raw[1]}, {grid_raw[2]}]"
    workgroup_text = f"workgroup=[{workgroup[0]}, {workgroup[1]}, {workgroup[2]}]"
    need_evidence(isinstance(packet_line, str) and 'type=2' in packet_line
                  and grid_text in packet_line and workgroup_text in packet_line
                  and packet_line in slice_text, code,
                  'case raw slice lacks the matching type=2 packet line and geometry')


def _validate_dispatch_case(row, arm, expected, capture_name, raw_bytes, code, kind):
    need_evidence(isinstance(row, dict), code, 'dispatch case is not an object')
    need_evidence(row.get('case_id') in ARM07_SYNTHETIC[arm] if kind == 'synthetic'
                  else True, code, 'dispatch case id is invalid')
    need_evidence(row.get('route') == expected['route'], code, 'dispatch route differs')
    need_evidence(row.get('block') == list(expected['block']), code, 'dispatch block differs')
    need_evidence(row.get('grid') == list(expected['grid']), code, 'dispatch grid differs')
    need_evidence(row.get('status') == 'pass' and row.get('completion') == 'ok'
                  and row.get('dequant_dispatches') == 1, code,
                  'dispatch case failed, incomplete or wrong dequant count')
    need_evidence(row.get('launch_status') == 'ok' and row.get('sync_status') == 'ok'
                  and row.get('readback_status') == 'ok', code,
                  'dispatch case lacks checked launch/sync/readback status')
    if kind == 'fixture':
        need_evidence(row.get('output_comparison') == 'tolerance', code,
                      'fixture output comparison mode differs')
        de, mm = row.get('dequant_rel_error'), row.get('mmvq_rel_error')
        need_evidence(type(de) in (int, float) and 0 <= de < 1e-6, code,
                      'fixture dequant relative error is not < 1e-6')
        need_evidence(type(mm) in (int, float) and 0 <= mm < 2e-2, code,
                      'fixture MMVQ relative error is not < 2e-2')
        need_evidence(row.get('exact_mode_bit_ok') is True, code,
                      'fixture exact-mode bit comparison failed')
    elif kind == 'hip_q2_zero':
        need_evidence(row.get('output_comparison') in ('exact', 'exact_signed_zero')
                      and row.get('values') == 1024 and row.get('failures') == 0, code,
                      'hip_q2_zero exact result differs')
    else:
        need_evidence(row.get('output_comparison') == 'exact', code,
                      'synthetic output bit comparison is not exact')
        need_evidence(row.get('sentinel_overwritten') is True, code,
                      'synthetic output sentinel was not overwritten')
        need_evidence(row.get('canary_intact') is True and row.get('canary_words') == 512
                      and row.get('canary_pattern') == expected['canary'], code,
                      'synthetic trailing canary differs')
    _validate_case_raw(row, capture_name, expected['route'], expected['block'],
                       expected['grid'], raw_bytes, code)


def _validate_exact_mode_proof(record, arm, binary_sha, code):
    need_evidence(isinstance(record, dict)
                  and record.get('schema') == 'arm07-exact-mode-proof-arm-v1'
                  and record.get('arm') == arm
                  and record.get('status') == 'proved'
                  and record.get('binary_sha256') == binary_sha, code,
                  f'{arm} dispatch exact-mode proof is missing, unproved or drift')
    need_evidence(record.get('default_byte') == '01'
                  and type(record.get('getter_call_sites')) is int
                  and record['getter_call_sites'] >= 1
                  and record.get('setter_call_sites') == 0
                  and record.get('getter_references_g_multi_exact') is True, code,
                  f'{arm} dispatch exact-mode proof details differ')


def _validate_emitted_symbol_proof(record, arm, binary_sha, code):
    need_evidence(isinstance(record, dict)
                  and record.get('schema') == 'arm07-emitted-symbol-proof-arm-v1'
                  and record.get('arm') == arm
                  and record.get('status') == 'proved'
                  and record.get('binary_sha256') == binary_sha, code,
                  f'{arm} dispatch emitted-symbol proof is missing, unproved or drift')
    required = arm07_required_emitted_symbols(arm)
    required_sha = C.sha_bytes('\n'.join(required).encode('ascii'))
    need_evidence(record.get('required_symbol_count') == ARM07_EMITTED_REQUIRED_COUNTS[arm]
                  and record.get('required_symbol_count') == len(required)
                  and record.get('required_symbols_sha256') == required_sha
                  and record.get('missing_symbol_count') == 0
                  and record.get('missing_kd_count') == 0
                  and record.get('missing_symbols') == []
                  and record.get('missing_kd_descriptors') == []
                  and type(record.get('embedded_et_dyn_elf_count')) is int
                  and record['embedded_et_dyn_elf_count'] >= 1, code,
                  f'{arm} dispatch emitted-symbol proof counts, missing symbols or descriptors differ')
    hip = record.get('hip_q2_zero')
    hip_bin, hip_sha = ARM07_CAPTURE_BINARIES[('hip_q2_zero', arm)]
    hip_required = sorted(ARM07_HIP_Q2_EMITTED_SYMBOLS[arm])
    hip_sha_required = C.sha_bytes('\n'.join(hip_required).encode('ascii'))
    need_evidence(isinstance(hip, dict)
                  and hip.get('schema') == 'arm07-emitted-symbol-proof-binary-v1'
                  and hip.get('status') == 'proved'
                  and hip.get('binary_path') == str(hip_bin)
                  and hip.get('binary_sha256') == hip_sha
                  and hip.get('required_symbol_count') == len(hip_required)
                  and hip.get('required_symbols_sha256') == hip_sha_required
                  and hip.get('missing_symbol_count') == 0
                  and hip.get('missing_kd_count') == 0
                  and hip.get('missing_symbols') == []
                  and hip.get('missing_kd_descriptors') == []
                  and type(hip.get('embedded_et_dyn_elf_count')) is int
                  and hip['embedded_et_dyn_elf_count'] >= 1, code,
                  f'{arm} dispatch hip_q2_zero emitted-symbol proof is missing, unproved or differs')


def _validate_collector_sampling(record, code):
    need_evidence(isinstance(record, dict)
                  and record.get('schema') == 'held-arm-resource-sampler-v1', code,
                  'collector sampling record schema differs')
    sampler = record.get('sampler')
    need_evidence(isinstance(sampler, dict), code, 'collector sampling block missing')
    interval = sampler.get('interval_seconds')
    need_evidence(isinstance(interval, (int, float)) and interval > 0, code,
                  'collector sampling cadence missing or non-positive')
    units = sampler.get('units')
    need_evidence(isinstance(units, dict) and units.get('memory') == 'KiB'
                  and units.get('vram') == 'bytes' and units.get('elapsed') == 'seconds', code,
                  'collector sampling units differ')
    for key in ('started_unix', 'finished_unix', 'elapsed_seconds'):
        need_evidence(isinstance(record.get(key), (int, float)), code,
                      f'collector sampling timestamp/elapsed missing: {key}')
    need_evidence(record['finished_unix'] >= record['started_unix'], code,
                  'collector sampling finish precedes start')
    need_evidence(type(record.get('sample_count')) is int and record['sample_count'] >= 1, code,
                  'collector sampling has no samples')
    times = record.get('sample_unix_times')
    need_evidence(isinstance(times, list) and len(times) == record['sample_count']
                  and all(isinstance(v, (int, float)) for v in times), code,
                  'collector sampling sample timestamps differ from sample count')
    need_evidence(isinstance(record.get('gaps'), list)
                  and isinstance(record.get('faults'), list), code,
                  'collector sampling gaps/faults list missing')
    need_evidence(isinstance(record.get('peak_note'), str)
                  and record['peak_note'].strip(), code,
                  'collector sampling peak note missing')
    device = record.get('device_identity')
    need_evidence(isinstance(device, dict) and device.get('gfx') == 'gfx906'
                  and device.get('pinned') is True and isinstance(device.get('id'), str)
                  and device['id'].strip(), code,
                  'collector sampling GPU identity missing or unpinned')


def _validate_collector_integrity(path, ref, arm, capture, expected_bin, expected_sha,
                                  device_id, code):
    integrity_path = Path(path).parent / f'{capture}_collector_integrity.json'
    raw = owner_file_bytes(integrity_path, code)
    try:
        rec = json.loads(raw)
    except ValueError as exc:
        raise EvidenceRefusal(f'{code}: invalid collector integrity JSON: {exc}') from exc
    need_evidence(isinstance(rec, dict)
                  and rec.get('schema') == 'wave64-gate-collector-integrity-v1'
                  and rec.get('arm') == arm and rec.get('capture') == capture, code,
                  f'{capture} collector integrity identity differs')
    exe = rec.get('executable')
    need_evidence(isinstance(exe, str) and exe
                  and Path(exe).resolve() == Path(expected_bin).resolve()
                  and rec.get('executable_sha256') == expected_sha, code,
                  f'{capture} collector integrity executable differs from pinned binary')
    need_evidence(rec.get('raw_sha256') == ref.get('sha256')
                  and rec.get('raw_bytes') == ref.get('bytes')
                  and rec.get('collector_status') == ref.get('collector_status')
                  and rec.get('integrity') == ref.get('integrity')
                  and rec.get('eof_complete') is True and rec.get('ordering_verified') is True
                  and rec.get('collector_exit') == 0 and rec.get('probe_exit') == 0
                  and rec.get('signal') is None and rec.get('timeout') is False, code,
                  f'{capture} collector integrity record differs from raw capture reference')
    _validate_collector_sampling(rec.get('sampling'), code)
    need_evidence(isinstance(device_id, str) and device_id.strip()
                  and rec['sampling'].get('device_identity', {}).get('id') == device_id, code,
                  f'{capture} collector sampling device identity differs')


def _validate_raw_capture_refs(data, arm, base, code):
    captures = data.get('raw_captures')
    need_evidence(isinstance(captures, dict) and set(captures) == {'iq_parity', 'hip_q2_zero'},
                  code, 'raw capture references are incomplete')
    device_id = (data.get('device') or {}).get('id')
    result = {}
    for name in ('iq_parity', 'hip_q2_zero'):
        ref = captures[name]
        need_evidence(isinstance(ref, dict) and isinstance(ref.get('path'), str)
                      and ref['path'], code, f'raw capture {name} reference missing')
        path, raw = read_ref(base, ref, code)
        need_evidence(ref.get('collector_status') == 'ok' and ref.get('integrity') == 'ok'
                      and ref.get('eof_complete') is True and ref.get('ordering_verified') is True
                      and ref.get('collector_exit') == 0 and ref.get('probe_exit') == 0
                      and ref.get('signal') is None and ref.get('timeout') is False
                      and ref.get('arm') == arm, code,
                      f'raw capture {name} collector/integrity/exit evidence is not clean')
        expected_bin, expected_sha = ARM07_CAPTURE_BINARIES[(name, arm)]
        _validate_collector_integrity(path, ref, arm, name, expected_bin, expected_sha,
                                      device_id, code)
        result[name] = (path, raw)
    return result


def validate_dispatch_file(path, raw, arm, binary_sha, code):
    need_evidence(arm in ('OFF', 'ON'), code, 'arm 07 dispatch arm invalid')
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise EvidenceRefusal(f'{code}: invalid device gate dispatch JSON: {exc}') from exc
    need_evidence(isinstance(data, dict) and data.get('arm') == arm
                  and data.get('binary_sha256') == binary_sha
                  and data.get('schema') == 'wave64-device-gate-dispatch-v1', code,
                  f'{arm} dispatch witness identity differs')
    need_evidence(data.get('status') == 'pass' and data.get('cases_complete') is True, code,
                  f'{arm} dispatch witness is not complete/pass')
    _validate_exact_mode_proof(data.get('exact_mode_proof'), arm, binary_sha, code)
    _validate_emitted_symbol_proof(data.get('emitted_symbol_proof'), arm, binary_sha, code)
    check_gate_runtime(data.get('runtime'), data.get('device'), code)
    base = Path(path).parent
    captures = _validate_raw_capture_refs(data, arm, base, code)
    rows = data.get('cases')
    need_evidence(isinstance(rows, list) and len(rows) == len(CASE_IDS), code,
                  f'{arm} case count is not the full 16-case matrix')
    seen = set()
    for row in rows:
        need_evidence(isinstance(row, dict) and row.get('case_id') in CASE_IDS
                      and row['case_id'] not in seen, code, f'{arm} case id invalid or repeated')
        seen.add(row['case_id'])
        expected = ARM07_SYNTHETIC[arm][row['case_id']]
        _validate_dispatch_case(row, arm, expected, 'iq_parity', captures['iq_parity'][1], code,
                                'synthetic')
    hip = data.get('hip_q2_zero')
    need_evidence(isinstance(hip, dict) and hip.get('case_id') == 'hip_q2_zero', code,
                  f'{arm} hip_q2_zero case missing')
    _validate_dispatch_case(hip, arm, ARM07_HIP_Q2[arm], 'hip_q2_zero',
                            captures['hip_q2_zero'][1], code, 'hip_q2_zero')
    fixtures = data.get('fixtures')
    need_evidence(isinstance(fixtures, list) and len(fixtures) == len(FIXTURE_NAMES), code,
                  f'{arm} fixture case count is not ten')
    fixture_seen = set()
    for row in fixtures:
        need_evidence(isinstance(row, dict)
                      and isinstance(row.get('case_id'), str)
                      and row['case_id'].startswith('fixture:')
                      and row['case_id'][8:] in FIXTURE_NAMES
                      and row['case_id'] not in fixture_seen, code,
                      f'{arm} fixture id invalid or repeated')
        fixture_seen.add(row['case_id'])
        _validate_dispatch_case(row, arm, ARM07_FIXTURE[arm], 'iq_parity',
                                captures['iq_parity'][1], code, 'fixture')
    return {'data': data, 'captures': captures,
            'device_id': data['device']['id']}


def validate_arm07_bundle(directory, code='REFUSE_ARM07_GATE'):
    directory = Path(directory)
    try:
        info = directory.lstat()
    except OSError as exc:
        raise EvidenceRefusal(f'{code}: cannot stat gate bundle: {exc}') from exc
    need_evidence(stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)
                  and info.st_uid == os.geteuid() and not info.st_mode & 0o022, code,
                  'gate bundle directory is not owner-controlled')
    names = ('verdict', 'off_dispatch', 'on_dispatch', 'parity', 'serving_evidence')
    paths, datas, raws = {}, {}, {}
    for name in names:
        path = directory / f'{name}.json'
        raw = owner_file_bytes(path, code)
        try:
            value = json.loads(raw)
        except ValueError as exc:
            raise EvidenceRefusal(f'{code}: invalid {name} JSON: {exc}') from exc
        paths[name], datas[name], raws[name] = path, value, raw
    verdict, parity = datas['verdict'], datas['parity']
    need_evidence(verdict.get('schema') == 'wave64-device-gate-verdict-v1'
                  and verdict.get('status') == 'pass' and verdict.get('off_on_cases_complete') is True
                  and verdict.get('off_binary_sha256') == C.OFF_SHA
                  and verdict.get('on_binary_sha256') == C.ON_SHA
                  and verdict.get('exact_mode_proof') == 'proved'
                  and verdict.get('emitted_symbol_proof') == 'proved', code,
                  'device gate verdict is not a complete pass with proved diagnostic proofs')
    need_evidence(verdict.get('off_dispatch_sha256') == C.sha_bytes(raws['off_dispatch'])
                  and verdict.get('on_dispatch_sha256') == C.sha_bytes(raws['on_dispatch'])
                  and verdict.get('parity_sha256') == C.sha_bytes(raws['parity'])
                  and verdict.get('serving_evidence_sha256') == C.sha_bytes(raws['serving_evidence']),
                  code, 'verdict evidence links differ')
    verdict_device = check_gate_runtime(verdict.get('runtime'), verdict.get('device'), code)
    off_info = validate_dispatch_file(paths['off_dispatch'], raws['off_dispatch'], 'OFF', C.OFF_SHA, code)
    on_info = validate_dispatch_file(paths['on_dispatch'], raws['on_dispatch'], 'ON', C.ON_SHA, code)
    need_evidence(off_info['device_id'] == on_info['device_id'] == verdict_device, code,
                  'gate arms used different physical gfx906 devices')
    for name in ('iq_parity', 'hip_q2_zero'):
        need_evidence(C.sha_bytes(off_info['captures'][name][1])
                      != C.sha_bytes(on_info['captures'][name][1]), code,
                      f'{name} raw capture bytes were reused between OFF and ON arms')
    lines = parity.get('comparator_lines')
    need_evidence(parity.get('comparator_exit') == 0 and parity.get('status') == 'pass'
                  and parity.get('iq_parity_failures') == 0
                  and parity.get('hip_q2_zero_failures') == 0
                  and parity.get('named_rows_ok') is True
                  and isinstance(lines, list) and all(isinstance(line, str) for line in lines)
                  and any('iq_parity: 0 failures' in line for line in lines)
                  and any('iq_parity exit 0' in line for line in lines)
                  and any('hip_q2_zero: 1024 values, 0 failures' in line for line in lines)
                  and any('hip_q2_zero exit 0' in line for line in lines), code,
                  'comparator parity evidence is not an exact clean pass')
    serving = datas['serving_evidence']
    need_evidence(serving.get('status') == 'pass' and serving.get('engine_sha256') == A0FE
                  and serving.get('helper_sha256') == HELPER_SHA and serving.get('server_sha256') == SERVER_SHA
                  and serving.get('http_status') == 200 and isinstance(serving.get('response_sha256'), str)
                  and re.fullmatch(r'[0-9a-f]{64}', serving['response_sha256']) is not None
                  and serving.get('model') == wr_model(), code,
                  'serving evidence for a0fe is missing or not pass')
    return {'paths': paths, 'data': datas, 'raws': raws,
            'digests': {name: C.sha_bytes(raws[name]) for name in names},
            'device_id': verdict_device, 'off_info': off_info, 'on_info': on_info}


def arm07_proof(obs, qual_out):
    code = 'REFUSE_ARM07_GATE'
    identity, ipath, iraw = validate_identity(obs, qual_out, '07')
    processes_from_identity(identity, obs)
    logs_from_identity(identity, obs)
    drain_evidence(obs)
    validate_probe_result(obs, code)
    check_live_env(obs, {'STRATA_PREFILL_ATOMICS': None, 'STRATA_ROCBLAS_TUNING': None,
                         'STRATA_SELECT_SIMT': None, 'STRATA_IQ_DEQUANT_GFX906_PAIRS': None}, code)
    need_evidence(identity.get('engine_sha256') == A0FE,
                  code, 'serving candidate is not the pinned a0fe engine')
    gate = obs.get('device_gate')
    need_evidence(isinstance(gate, dict), code, 'device gate evidence missing')
    refs = {}
    for name in ('verdict', 'off_dispatch', 'on_dispatch', 'parity', 'serving_evidence'):
        path, raw, value = load_json_ref(qual_out, gate.get(name), code)
        need_evidence(path.name == f'{name}.json', code, f'gate {name} file name differs')
        refs[name] = (path, raw)
    parents = {path.resolve().parent for path, _ in refs.values()}
    need_evidence(len(parents) == 1, code, 'gate bundle files are not in one directory')
    bundle_dir = next(iter(parents))
    bundle = validate_arm07_bundle(bundle_dir, code)
    for name, (path, raw) in refs.items():
        need_evidence(C.sha_bytes(raw) == bundle['digests'][name], code,
                      f'gate {name} reference differs from validated bundle')
    probe = obs.get('serving_probe')
    need_evidence(isinstance(probe, dict) and probe.get('ok') is True and probe.get('http_status') == 200
                  and isinstance(probe.get('response_sha256'), str)
                  and re.fullmatch(r'[0-9a-f]{64}', probe['response_sha256']) is not None
                  and probe.get('model') == wr_model()
                  and probe.get('finish_reason') in ('stop', 'length')
                  and isinstance(probe.get('usage'), dict), code,
                  'live qualification serving probe for arm 07 is absent or not pass')
    proof = {
        'accepted_device_gate': bundle['digests']['verdict'],
        'off_dispatch': bundle['digests']['off_dispatch'],
        'on_dispatch': bundle['digests']['on_dispatch'],
        'parity': bundle['digests']['parity'],
        'serving_evidence': bundle['digests']['serving_evidence'],
        'serving_candidate': A0FE,
        'off_on_cases_complete': True,
    }
    need_evidence(admission.proof_shape('07', proof), code, 'arm 07 proof shape refused')
    return {'proof': proof, 'witness': None, 'identity': identity, 'source_config_sha256': obs['source_config_sha256']}


def verify_engagement_evidence(obs, qual_out, number):
    code = 'REFUSE_ENGAGEMENT_WITNESS'
    name = C.ARM_NAMES[number]
    identity, ipath, iraw = validate_identity(obs, qual_out, number)
    processes_from_identity(identity, obs)
    logs_from_identity(identity, obs)
    drain_evidence(obs)
    env = obs.get('live_engine_env') or {}
    required = dict(admission.SWIZZLE_SET[name])
    for key, value in required.items():
        need_evidence(env.get(key) == value, code, f'live {key} is not {value} for {number}')
    for key in ('STRATA_ATTN_LANECELL',):
        need_evidence(env.get(key) == admission.LANECELL_REQUIRED[name], code, 'lane-cell mode differs')
    for key in ('STRATA_GFX906_ATTN_REDUCE12', 'STRATA_GFX906_ATTN_REDUCE12_TRACE'):
        if key not in required:
            need_evidence(env.get(key) is None or not str(env.get(key)).startswith('1'), code,
                          f'{key} must be off for {number}')
    witness_ref = obs.get('engagement_witness')
    wpath, wraw, record = load_json_ref(qual_out, witness_ref, code)
    witness = record.get('witness')
    trace = record.get('trace')
    need_evidence(isinstance(witness, dict) and isinstance(trace, dict), code, 'engagement witness record incomplete')
    need_evidence(record.get('request_number') == 1 and record.get('live_evidence') is True
                  and record.get('live_env_sha256') == obs.get('live_env_sha256'), code,
                  'engagement witness is not bound to request 1 and live env')
    need_evidence(witness.get('served_path') == 'per_query' and witness.get('declined_path') == 'batched_slots'
                  and witness.get('swizzle_mode') == 'on' and witness.get('lane_cell') == '0',
                  code, 'witness mode or paths differ')
    if number == '09':
        need_evidence(witness.get('reduce12_mode') == 'on', code, 'arm 09 witness lacks reduce12 on')
    need_evidence(isinstance(witness.get('requests'), list) and 1 in witness['requests']
                  and min(witness['requests']) == 1 and len(set(witness['requests'])) == len(witness['requests']),
                  code, 'witness request ordinals are missing, late-only or ambiguous')
    log_path, log_raw, lines = verify_log_snapshot(trace.get('log'), qual_out, code)
    need_evidence(C.sha_bytes(log_raw) == trace.get('log', {}).get('sha256'), code, 'trace log digest differs')
    offsets = trace.get('request_offsets')
    need_evidence(isinstance(offsets, list) and len(offsets) == 2 and all(type(x) is int for x in offsets)
                  and trace.get('request_index') == 1 and 0 <= offsets[0] < offsets[1] <= len(log_raw),
                  code, 'request-1 trace offsets missing')
    segment = log_raw[offsets[0]:offsets[1]].decode('utf-8', errors='replace').replace('\x00', '')
    lines = segment.splitlines()
    sw = [SWIZZLE_RE.fullmatch(line) for line in lines if 'strata attn-query-swizzle:' in line]
    sw = [m for m in sw if m]
    need_evidence(bool(sw), code, 'query swizzle trace line missing')
    need_evidence(any(int(m.group(1)) == 1 and int(m.group(2)) > 0 and int(m.group(3)) > 0
                      and int(m.group(4)) == 1 and int(m.group(5)) == 0 for m in sw),
                  code, 'query swizzle active proof not observed')
    sw_rows = [[int(x) for x in m.groups()] for m in sw]
    need_evidence(trace.get('swizzle_lines') == sw_rows, code, 'recorded swizzle lines differ from request trace')
    if number == '09':
        r12 = [REDUCE12_RE.fullmatch(line) for line in lines if 'strata attn-reduce12:' in line]
        r12 = [m for m in r12 if m]
        need_evidence(bool(r12) and any(int(m.group(1)) == 1 and int(m.group(2)) == 1
                                        and int(m.group(3)) == 1 and int(m.group(4)) > 0
                                        and int(m.group(5)) > 0 for m in r12),
                      code, 'reduce12 selection trace missing')
        r12_rows = [[int(x) for x in m.groups()] for m in r12]
        need_evidence(trace.get('reduce12_lines') == r12_rows, code,
                      'recorded reduce12 lines differ from request trace')
    return witness, wpath, wraw, identity


def swizzle_arm_proof(obs, qual_out, number):
    code = 'REFUSE_ARM%s_EVIDENCE' % number
    witness, wpath, wraw, identity = verify_engagement_evidence(obs, qual_out, number)
    payload = obs.get('evidence_payload')
    need_evidence(isinstance(payload, dict), code, 'proof evidence refs missing')
    parity_path, parity_raw, parity = load_json_ref(qual_out, payload.get('parity'), code)
    serving_path, serving_raw, serving = load_json_ref(qual_out, payload.get('serving_evidence'), code)
    need_evidence(parity.get('status') == 'pass' and parity.get('request_index') == 1
                  and re.fullmatch(r'[0-9a-f]{64}', parity.get('response_sha256') or ''), code,
                  'request-1 parity/serving record is not pass')
    need_evidence(serving.get('status') == 'pass' and serving.get('engine_sha256') == D995
                  and serving.get('helper_sha256') == HELPER_SHA and serving.get('server_sha256') == SERVER_SHA
                  and serving.get('http_status') == 200, code, 'serving evidence differs')
    arm01_sha = C.sha_file(admission.ARM01_CONFIG)
    need_evidence(arm01_sha == admission.ARM01_PIN, code, 'frozen arm 01 control digest differs')
    cpath, craw, control = load_json_ref(qual_out, payload.get('matched_swizzle_off_control'), code)
    need_evidence(isinstance(control, dict) and control.get('arm01_config_sha256') == arm01_sha
                  and control.get('swizzle_off_control') is True and control.get('matched') is True,
                  code, 'matched swizzle-off control record differs')
    proof = {
        'matched_swizzle_off_control': C.sha_file(cpath),
        'parity': C.sha_file(parity_path),
        'serving_evidence': C.sha_file(serving_path),
        'swizzle_mode': 'on',
        'lane_cell': '0',
        'off_on_cases_complete': True,
    }
    if number == '09':
        proof['reduce12_mode'] = 'on'
    need_evidence(admission.proof_shape(number, proof), code, f'arm {number} proof shape refused')
    return {'proof': proof, 'witness': witness, 'identity': identity,
            'source_config_sha256': obs['source_config_sha256']}


def arm10_proof(obs, qual_out):
    code = 'REFUSE_ARM10_EVIDENCE'
    identity, ipath, iraw = validate_identity(obs, qual_out, '10')
    processes_from_identity(identity, obs)
    logs_from_identity(identity, obs)
    drain_evidence(obs)
    env = check_live_env(obs, {'STRATA_ATTN_LANECELL': '1',
                               'STRATA_GFX906_ATTN_QUERY_SWIZZLE': None,
                               'STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE': None,
                               'STRATA_GFX906_ATTN_REDUCE12': None,
                               'STRATA_GFX906_ATTN_REDUCE12_TRACE': None}, code)
    payload = obs.get('evidence_payload')
    need_evidence(isinstance(payload, dict), code, 'proof evidence refs missing')
    ev_path, ev_raw, sw_off = load_json_ref(qual_out, payload.get('swizzle_off_evidence'), code)
    parity_path, parity_raw, parity = load_json_ref(qual_out, payload.get('parity'), code)
    serving_path, serving_raw, serving = load_json_ref(qual_out, payload.get('serving_evidence'), code)
    need_evidence(sw_off.get('status') == 'pass' and sw_off.get('lane_cell') == '1'
                  and sw_off.get('swizzle_mode') == 'off' and sw_off.get('reduce12_mode') == 'off'
                  and sw_off.get('live_env_sha256') == obs.get('live_env_sha256'), code,
                  'swizzle-off/lane-cell-on evidence differs')
    need_evidence(parity.get('status') == 'pass' and parity.get('request_index') == 1
                  and re.fullmatch(r'[0-9a-f]{64}', parity.get('response_sha256') or ''), code,
                  'arm 10 parity record not pass')
    need_evidence(serving.get('status') == 'pass' and serving.get('engine_sha256') == D995
                  and serving.get('helper_sha256') == HELPER_SHA and serving.get('server_sha256') == SERVER_SHA
                  and serving.get('http_status') == 200, code, 'arm 10 serving evidence differs')
    proof = {
        'swizzle_off_evidence': C.sha_file(ev_path),
        'parity': C.sha_file(parity_path),
        'serving_evidence': C.sha_file(serving_path),
        'swizzle_mode': 'off',
        'reduce12_mode': 'off',
        'lane_cell': '1',
        'off_on_cases_complete': True,
    }
    need_evidence(admission.proof_shape('10', proof), code, 'arm 10 proof shape refused')
    return {'proof': proof, 'witness': None, 'identity': identity,
            'source_config_sha256': obs['source_config_sha256']}


def verify_observation(obs, qual_out, number=None):
    need_evidence(isinstance(obs, dict), 'REFUSE_OBSERVATION', 'observation is not an object')
    number = number or obs.get('number')
    need_evidence(number in C.ROLES, 'REFUSE_OBSERVATION', 'observation arm number invalid')
    if number == '03':
        result = arm03_proof(obs, qual_out)
    elif number == '06':
        result = arm06_proof(obs, qual_out)
    elif number == '07':
        result = arm07_proof(obs, qual_out)
    elif number in C.SWIZZLE_ARMS:
        result = swizzle_arm_proof(obs, qual_out, number)
    elif number == '10':
        result = arm10_proof(obs, qual_out)
    else:
        raise EvidenceRefusal(f'REFUSE_OBSERVATION: unsupported arm {number}')
    return {
        'number': number,
        'arm': C.ARM_NAMES[number],
        'proof': result['proof'],
        'witness': result['witness'],
        'processes': processes_from_identity(result['identity'], obs),
        'logs': logs_from_identity(result['identity'], obs),
        'drain': obs['drain'],
        'started': obs.get('started'),
        'finished': obs.get('finished'),
        'source_config_sha256': result['source_config_sha256'],
        'identity_sha256': C.sha_file(Path(obs['identity']['path']) if Path(obs['identity']['path']).is_absolute()
                                     else Path(qual_out) / obs['identity']['path']),
    }


def observation_path(qual_out, index, number):
    return Path(qual_out) / f'{index:02d}-{C.ARM_NAMES[number]}' / 'records/qualification-observation.json'
