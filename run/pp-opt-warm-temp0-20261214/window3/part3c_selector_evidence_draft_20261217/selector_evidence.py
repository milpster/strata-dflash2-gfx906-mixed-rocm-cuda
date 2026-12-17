import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOW = HERE.parent
REFERENCE = WINDOW / 'speed_five_warm_legs_d995df88_3d95e7bd_fresh_20261217'
BASELINE = REFERENCE / 'configs/fastest_looped_speed.json'
BASELINE_SHA = 'b5b37cc00ca5a9be6c685504b4c64de3748e05bfd2240d5d33bc4f054afb5424'
ENGINE = '/mnt/srcds/Strata-wt-stack-s123-r2/build-stage-bin/rpcw-hip/strata'
ENGINE_SHA = 'd995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2'
HELPER_SHA = 'bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b'
ADAPTER = '/mnt/srcds/Strata/run/pp-opt-isolated-20261212/adapter/ckpt_final.safetensors'
ADAPTER_SHA = '021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602'
COMMIT = 'c0a5b11fdae64a69302e580a8f914fddc91168d7'
SOURCE = {
    'src/prefill/prefill.cpp': '1c76c716187b56dd0ff603a1f064f5accdf89cc70d64b7e4070469119b26fc7f',
    'src/kernels/cuda/qsa_select.cu': 'f2981cf7bad1f323a312471df23d76b5f07f4c3914543d942927f7c637245006',
    'src/program/generate.cpp': '0335b1c7816062dbe9db69afb9fb350f049941bdf9dd27d43350565c302e3c9b',
    'src/prefill/gemm.cu': 'c7e3261edbe4cd7e899b3a2710b960f6f56bcf916d2c8df4b8a8ac1ce2198ae1',
    'src/core/arch_defaults.cpp': '37ab31e7843404185bdad27b79f3db92d11f53a8250eb71f93e17c80d9b0c41a',
    'include/strata/core/gfx12_extra.hpp': '769d1c3105022b14e447d5dcd2838e09655384a0dafdc34e3c6de37f3f43c3b7',
}
SITE = 'Prefill::run_impl src/prefill/prefill.cpp:5497-5503'
SELECTOR = 'STRATA_SELECT_SIMT'
ABSENT = ('STRATA_SELECT_OLD', 'STRATA_SELECT_WMMA', 'STRATA_SELECT_ALT_MIN_TOKENS',
          'STRATA_LOOP_ALLOC_CD', 'STRATA_PF_GEMM', 'STRATA_WMMA_GEMM',
          'STRATA_PREFILL_ATOMICS', 'STRATA_IQ_MT_MIN')
COMMON = {'HSA_OVERRIDE_GFX_VERSION': '9.0.6', 'STRATA_POOL_SCAN_RESIST': '1',
          'STRATA_PREFILL_CPU_SHARE': 'auto', 'STRATA_PREFILL_HELPER': '1'}
PAYLOAD = '1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581'
BODY = 'ec98ceef55f7d9f0fc048e2a713dd81df27174acdc362a2b893498e0029806eb'
LEGS = ('warmup', 'warm_repeat_1', 'warm_repeat_2', 'warm_repeat_3', 'warm_repeat_4')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def baseline():
    raw = BASELINE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == BASELINE_SHA, 'generated baseline digest mismatch')
    cfg = json.loads(raw)
    require(set(cfg['env_unset']) == set(ABSENT[3:]), 'baseline absent names changed')
    require(not set((SELECTOR, *ABSENT)) & cfg['env'].keys(), 'baseline selector/absent collision')
    require(cfg['backend'] == 'hip' and cfg['engine']['source_commit'] == COMMIT[:10]
            and cfg['exe'] == ENGINE and cfg['engine']['sha256'] == ENGINE_SHA, 'baseline engine provenance')
    return cfg


def verify_source(root):
    for path, sha in SOURCE.items():
        blob = subprocess.check_output(['git', 'show', f'{COMMIT}:{path}'], cwd=root)
        require(hashlib.sha256(blob).hexdigest() == sha, f'selector source digest mismatch: {path}')


def config(mode, log_path, generated=None):
    require(type(mode) is str and mode in ('0', '1', '2'), 'invalid selector mode')
    cfg = baseline()
    require(Path(log_path).resolve() != Path(cfg['log']).resolve(), 'historical log is read-only')
    cfg['log'] = str(log_path)
    if generated is not None:
        require(generated == cfg, 'runner-generated config differs from pinned baseline beyond output log path')
    cfg['env'][SELECTOR] = mode
    cfg['env_unset'].extend(ABSENT[:3])
    return cfg


def identity(info):
    require(isinstance(info, dict) and info.get('exe') == ENGINE and info.get('sha256') == ENGINE_SHA,
            'engine exe path or digest mismatch')
    require(all(type(info.get(k)) is int and info[k] > 0 for k in ('pid', 'stat_start_ticks')),
            'missing engine PID/start ticks')
    return {k: info[k] for k in ('exe', 'sha256', 'pid', 'stat_start_ticks')}


def proc_identity(pid):
    proc = Path('/proc') / str(pid)
    exe = proc / 'exe'
    before = int((proc / 'stat').read_bytes().rsplit(b')', 1)[1].split()[19])
    path = os.readlink(exe)
    with exe.open('rb') as fd:
        sha = hashlib.file_digest(fd, 'sha256').hexdigest()
    after = int((proc / 'stat').read_bytes().rsplit(b')', 1)[1].split()[19])
    require(before == after and path == os.readlink(exe), 'engine changed during exe capture')
    return identity(dict(exe=path, sha256=sha, pid=pid, stat_start_ticks=before))


def capture(expected, mode, identify, read_environ):
    expected = identity(expected)
    pid = expected['pid']
    before = identity(identify(pid))
    raw = read_environ(pid)
    after = identity(identify(pid))
    require(before == expected == after, 'child environment capture identity disagrees')
    require(isinstance(raw, bytes) and raw.endswith(b'\0') and len(raw) > 1,
            'child environment not captured as NUL-delimited bytes')
    tracked = {k.encode(): k for k in (SELECTOR, *ABSENT, *COMMON)}
    seen = {}
    for item in raw[:-1].split(b'\0'):
        name, sep, value = item.partition(b'=')
        if name in tracked:
            key = tracked[name]
            require(sep and key not in seen, f'malformed/duplicate child environment name {key}')
            seen[key] = value.decode('ascii')
    record = {'identity': before, 'present': seen, 'absent': [k for k in ABSENT if k not in seen]}
    validate_capture(record, expected, mode)
    return record


def validate_capture(record, expected, mode):
    require(type(mode) is str and mode in ('0', '1', '2'), 'invalid selector mode')
    require(isinstance(record, dict) and identity(record.get('identity')) == identity(expected),
            'missing or mismatched pre-request child environment capture')
    require(record.get('present') == {**COMMON, SELECTOR: mode} and record.get('absent') == list(ABSENT),
            'child selector/common values or exact-name absences disagree')


def guard_request(boot, mode, identify=proc_identity,
                  read_environ=lambda pid: Path(f'/proc/{pid}/environ').read_bytes()):
    require(boot.get('problems') == [] and boot.get('helper_disk_sha256') == HELPER_SHA,
            'boot/helper identity not accepted')
    return capture(boot.get('engine'), mode, identify, read_environ)


def check_body(digest, leg):
    require(leg in LEGS and digest == BODY, 'request body or leg not the pinned speed workload')


def raw_lines(raw, start, end):
    require(type(start) is int and type(end) is int and 0 <= start < end <= len(raw), 'invalid raw log range')
    require((start == 0 or raw[start-1:start] == b'\n') and raw[end-1:end] == b'\n', 'partial line at raw log boundary')
    result = []
    for line in raw[start:end].split(b'\n')[:-1]:
        next_offset = start + len(line) + 1
        result.append((start, next_offset, line.replace(b'\0', b'')))
        start = next_offset
    return result


QSA = re.compile(rb'strata prefill: QSA layers: norm \+ rope in one pass (?:on|off), attention gate in the attention epilogue (?:on|off)')
MARKER = b'qsa select: FP32 tiled scorer (STRATA_SELECT_SIMT='
MARKERS = {'1': MARKER + b'1), tiles 32/64/32/4', '2': MARKER + b'2), tiles simt2 32x128 (#2071)'}
DONE = re.compile(rb'strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in [^,]+, (\d+) generated in .+')
CONFLICTS = (b'strata batch: co-read', b'strata prefill: layer-major (', b'qsa_block_scores (simt',
             b'qsa_block_scores_tc:', b'prefill indexer:', b'(cancelled)')


def grade(raw, leg, boot, mode, captured):
    child = identity(boot.get('engine'))
    validate_capture(captured, child, mode)
    require(boot.get('problems') == [] and boot.get('helper_disk_sha256') == HELPER_SHA, 'invalid boot/helper evidence')
    require(identity(leg.get('proc_before')) == child == identity(leg.get('proc_after'))
            and leg.get('engine_pid') == child['pid'] and leg.get('same_process') is True, 'request engine identity mismatch')
    require(leg.get('valid') is True and leg.get('http_status') == 200 and leg.get('retry_markers') == [],
            'request did not complete successfully without retries')
    require(leg.get('payload_sha256') == PAYLOAD and leg.get('prompt_tokens') == 154734
            and leg.get('cached_tokens') == 0, 'prompt/cache evidence mismatch')
    check_body(leg.get('request_body_sha256_unpinned_record'), leg.get('leg'))
    start, end = leg['log_offsets']
    request = raw_lines(raw, start, end)
    completed = [(lo, hi, DONE.fullmatch(text)) for lo, hi, text in request if text.startswith(b'strata serve: prompt ')]
    require(len(completed) == 1 and completed[0][2] is not None, 'missing/ambiguous successful prompt summary')
    done_start, done_end, match = completed[0]
    output = leg.get('completion_tokens')
    require(type(output) is int and output > 0 and tuple(map(int, match.groups())) == (154734, 0, 154734, output),
            'prompt summary does not match successful uncached request')
    require(not any(term in row[2] for row in request for term in CONFLICTS), 'alternate route, cancellation or selector error')
    evidence = {'mode': mode, 'leg': leg['leg'], 'request_raw_offsets': [start, end],
                'summary_raw_offsets': [done_start, done_end], 'engine': child,
                'raw_span_sha256': hashlib.sha256(raw[start:end]).hexdigest()}
    if leg['leg'] != LEGS[0]:
        require(not any(MARKER in row[2] for row in request), 'unexpected late selector marker')
        return {**evidence, 'scope': 'successful prompt only; no additional selector attribution'}
    require(start > 0, 'missing boot prefix before warmup')
    prefix = raw_lines(raw, 0, start)
    require(not any(MARKER in row[2] or QSA.fullmatch(row[2]) or row[2].startswith(b'strata serve: prompt ')
                    or any(term in row[2] for term in CONFLICTS) for row in prefix),
            'earlier request or selector evidence in boot prefix')
    require(sum(row[2] == f'adapter loaded sha256={ADAPTER_SHA}'.encode() for row in prefix) == 1
            and sum(row[2].startswith(b'strata generate: loop adapter loaded (')
                    and row[2].endswith(b' from ' + ADAPTER.encode()) for row in prefix) == 1
            and sum(row[2] == b'loop depth fixed T=2 (adapter declares 1)' for row in prefix) == 1,
            'loaded adapter source guard not proven')
    audits = (leg.get('first_leg_stage_audits') or {}).get('stage_audits', [])
    require(leg.get('first_leg_stage_audit_problems') == [] and len(audits) == 2
            and all(isinstance(a.get('stage'), list) and len(a['stage']) == 2
                    and all(type(n) is int for n in a['stage']) and a['stage'][0] < a['stage'][1]
                    and a.get('visits') == 2 and a.get('passes') == [0, 1] for a in audits)
            and audits[0]['stage'][1] == audits[1]['stage'][0],
            'missing accepted two-pass warmup stage audits')
    devices = [re.fullmatch(rb'strata prefill: HIP device ([01]) gfx906[^ ]* - .+', text)
               for _, _, text in prefix if text.startswith(b'strata prefill: HIP device ')]
    require(len(devices) == 2 and all(devices) and {m[1] for m in devices} == {b'0', b'1'},
            'missing/unexpected gfx906 startup identities')
    site = [(lo, hi) for lo, hi, text in request if QSA.fullmatch(text)]
    require(len(site) == 1 and site[0][1] <= done_start, 'saved lines do not locate run_impl QSA before success')
    markers = [(lo, hi, text) for lo, hi, text in request if MARKER in text]
    if mode == '0':
        require(not markers, 'mode 0 is silent in pinned HIP selector; found a marker')
        selector = 'source-inferred qsa_block_scores fallback at named run_impl site; no kernel-launch observation'
        marker_offsets = None
    else:
        require(len(markers) == 1 and markers[0][2] == MARKERS[mode] and markers[0][1] <= site[0][0],
                'missing, wrong or out-of-order first SIMT branch marker')
        selector = 'source-corroborated first SIMT branch entry at named run_impl site; marker precedes dispatch'
        marker_offsets = list(markers[0][:2])
    return {**evidence, 'scope': selector, 'site': SITE, 'source_commit': COMMIT,
            'qsa_raw_offsets': list(site[0]), 'marker_raw_offsets': marker_offsets}
