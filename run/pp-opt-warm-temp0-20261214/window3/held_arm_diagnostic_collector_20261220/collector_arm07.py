"""Arm 07 OFF/ON device-gate capture parser, bundle builder and serving probe (65-token rendered prompt with max_tokens: 1)."""
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

sys.dont_write_bytecode = True

import collector_common as C
import collector_pins as P

MODEL = 'swift-1.5-ud-iq3xxs-managed'
CHAT = 'http://127.0.0.1:8009/v1/chat/completions'
HEALTH = 'http://127.0.0.1:8009/health'
PROBE_CONTENT = ' '.join(['hello'] * 53)
PROBE_TOKENS = 65
RUNTIME_RECORD = {
    'LD_LIBRARY_PATH': '/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib',
    'HSA_OVERRIDE_GFX_VERSION': '9.0.6',
    'AMD_LOG_LEVEL': '4',
    'AMD_LOG_MASK': '65672',
    'AMD_LOG_LEVEL_FILE': None,
}
Q2_LIMIT_S = 60
IQ_LIMIT_S = 300
KILL_GRACE_S = 5
RUN_ID_RE = re.compile(r'^[a-zA-Z0-9_-]+$')
RUN_PREFIX_RE = re.compile(
    r':(\d+):([^:]+):\s*(\d+):\s*(\d+)\s*us:\s*\[pid:(\d+)\s+tid:0x([0-9a-fA-F]+)\]\s*(.*)$')
SHADER_RE = re.compile(r'ShaderName\s*:\s*(\S.*?)\s*$')
DISPATCH_ID_RE = re.compile(r'(?:dispatch_id|dispatch)\s*=\s*(0x[0-9a-fA-F]+|[A-Za-z0-9_.:-]+)')
PACKET_RE = re.compile(
    r'HWq=(0x[0-9a-fA-F]+),\s*Dispatch Header = (0x[0-9a-fA-F]+)\s*'
    r'\(type=(\d+),\s*barrier=(\d+),\s*acquire=(\d+),\s*release=(\d+)\),\s*'
    r'setup=(\d+),\s*grid=\[(\d+),\s*(\d+),\s*(\d+)\],\s*'
    r'workgroup=\[(\d+),\s*(\d+),\s*(\d+)\],\s*'
    r'private_seg_size=(\d+),\s*group_seg_size=(\d+),\s*'
    r'kernel_obj=(0x[0-9a-fA-F]+),\s*kernarg_address=(0x[0-9a-fA-F]+),\s*'
    r'completion_signal=(0x[0-9a-fA-F]+)')
FIXTURE_RE = re.compile(
    r'^(IQ2_XXS|IQ2_XS|IQ2_S|IQ3_XXS|IQ3_S|IQ1_M|IQ4_NL|IQ4_XS|Q2_0|Q3_K)\s+'
    r'type\s+(\d+)\s+(\d+)\s+x\s+(\d+)\s+dequant rel\s+([0-9.eE+\-]+)\s+'
    r'mmvq rel\s+([0-9.eE+\-]+)\s+\(ncols 1\.\.(\d+)\)\s+(ok|FAIL)$')
FLAT16_RE = re.compile(r'^3f flat-f16-(unscaled|scaled) count (\d+) (ok|FAIL)$')
FLAT32_RE = re.compile(r'^3f flat-f32 count (\d+) (ok|FAIL)$')
GU_RE = re.compile(r'^3f gate-up-f16-(unscaled|scaled) rows (\d+) per-row (\d+) (ok|FAIL)$')
Q2SYN_RE = re.compile(r'^q2_0-synth\s+flat f32\s+n_blocks (\d+) \(odd\)\s+(ok|FAIL)$')
Q2ZERO_RE = re.compile(r'^hip_q2_zero: (\d+) values, (\d+) failures$')
NON_DEQUANT_TOKENS = ('mmvq', 'quantize', 'copy', 'fill', 'clear', 'memset', 'blit',
                      'barrier', 'wait', 'signal', 'scratch', 'reduce', 'norm', 'rope',
                      'attention', 'attn', 'gemm', 'rocblas')


def need(ok, code, detail):
    C.need(ok, code, detail)


class GateFailure(C.Refusal):
    pass


def runtime_env():
    env = {k: v for k, v in os.environ.items()
           if k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'TERM', 'USER')}
    env.update({
        'LD_LIBRARY_PATH': RUNTIME_RECORD['LD_LIBRARY_PATH'],
        'HSA_OVERRIDE_GFX_VERSION': RUNTIME_RECORD['HSA_OVERRIDE_GFX_VERSION'],
        'AMD_LOG_LEVEL': RUNTIME_RECORD['AMD_LOG_LEVEL'],
        'AMD_LOG_MASK': RUNTIME_RECORD['AMD_LOG_MASK'],
        'HIP_VISIBLE_DEVICES': '0',
        'CUDA_VISIBLE_DEVICES': '0',
    })
    env.pop('AMD_LOG_LEVEL_FILE', None)
    return env


def runtime_record():
    return dict(RUNTIME_RECORD)


def device_core():
    device = C.device_identity(visibility_env={'HIP_VISIBLE_DEVICES': '0',
                                               'CUDA_VISIBLE_DEVICES': '0'})
    need(device.get('pinned') is True and device.get('id'), 'REFUSE_PRESTART',
         f'pinned gfx906 device set not present: {device}')
    return {'gfx': 'gfx906', 'pinned': True, 'id': device['id'],
            'ordinals': device['ordinals'], 'nodes': device.get('nodes'),
            'visibility_env': device.get('visibility_env')}


def expected_cases(arm):
    C_H, E = P.load_harness()
    need(arm in ('OFF', 'ON'), 'REFUSE_ARM07_GATE', f'invalid arm {arm}')
    return E.ARM07_SYNTHETIC[arm], E.ARM07_HIP_Q2[arm], E.ARM07_FIXTURE[arm]


def line_rows(raw):
    rows = []
    offset = 0
    for raw_line in raw.splitlines(keepends=True):
        text = raw_line.decode('utf-8', errors='replace').replace('\x00', '').rstrip('\r\n')
        rows.append({'start': offset, 'end': offset + len(raw_line), 'text': text})
        offset += len(raw_line)
    return rows


def _prefix(text):
    match = RUN_PREFIX_RE.search(text)
    if not match:
        return {'pid': None, 'tid': None, 'log_time_us': None, 'message': text}
    return {'pid': int(match.group(5)), 'tid': '0x' + match.group(6).lower(),
            'log_time_us': int(match.group(4)), 'message': match.group(7)}


def _dispatch_id(message):
    match = DISPATCH_ID_RE.search(message)
    return match.group(1) if match else None


def parse_packets(rows):
    packets = []
    unattributed = []
    pending = {}
    for row in rows:
        prefix = _prefix(row['text'])
        message = prefix['message']
        shader = SHADER_RE.search(message)
        if shader:
            key = (prefix['pid'], prefix['tid'])
            pending.setdefault(key, []).append({
                'name': shader.group(1), 'row': row, 'pid': prefix['pid'],
                'tid': prefix['tid'], 'log_time_us': prefix['log_time_us'],
                'dispatch_id': _dispatch_id(message), 'shader_line': message,
            })
            continue
        if 'Dispatch Header =' not in message:
            continue
        packet = PACKET_RE.search(message)
        if not packet:
            entry = {'shader_name': None, 'start': row['start'], 'end': row['end'],
                     'packet_line': row['text'], 'packet_start': row['start'],
                     'packet_end': row['end'], 'type': None, 'grid': None,
                     'workgroup': None, 'pid': prefix['pid'], 'tid': prefix['tid'],
                     'log_time_us': prefix['log_time_us'],
                     'dispatch_id': _dispatch_id(message), 'attributable': False,
                     'link': 'malformed_packet', 'link_reason': 'packet_fields_missing',
                     'kernel_symbol': None, 'kernel_obj': None}
            unattributed.append(entry)
            packets.append(entry)
            continue
        entry = {
            'type': int(packet.group(3)),
            'barrier': int(packet.group(4)),
            'acquire': int(packet.group(5)),
            'release_scope': int(packet.group(6)),
            'setup': int(packet.group(7)),
            'grid': [int(packet.group(8)), int(packet.group(9)), int(packet.group(10))],
            'workgroup': [int(packet.group(11)), int(packet.group(12)), int(packet.group(13))],
            'private_seg_size': int(packet.group(14)),
            'group_seg_size': int(packet.group(15)),
            'hwq': packet.group(1).lower(),
            'dispatch_header': packet.group(2).lower(),
            'kernel_obj': packet.group(16).lower(),
            'kernarg_address': packet.group(17).lower(),
            'completion_signal': packet.group(18).lower(),
            'packet_line': row['text'],
            'packet_start': row['start'],
            'packet_end': row['end'],
            'pid': prefix['pid'], 'tid': prefix['tid'],
            'log_time_us': prefix['log_time_us'],
            'dispatch_id': _dispatch_id(message),
        }
        key = (prefix['pid'], prefix['tid'])
        queue = pending.get(key) or []
        shader_info = queue.pop(0) if queue else None
        if shader_info is None:
            entry.update({'shader_name': None, 'start': row['start'], 'end': row['end'],
                          'attributable': False, 'link': 'unattributed',
                          'link_reason': 'no_matching_shader_record',
                          'kernel_symbol': None, 'symbol_to_object_mapping': None})
            unattributed.append(entry)
            packets.append(entry)
            continue
        shared = (shader_info['dispatch_id'] is not None
                  and entry['dispatch_id'] is not None
                  and shader_info['dispatch_id'] == entry['dispatch_id'])
        entry.update({
            'shader_name': shader_info['name'],
            'shader_line': shader_info['shader_line'],
            'shader_pid': shader_info['pid'], 'shader_tid': shader_info['tid'],
            'shader_dispatch_id': shader_info['dispatch_id'],
            'start': shader_info['row']['start'], 'end': row['end'],
            'kernel_symbol': shader_info['name'],
            'attributable': bool(shared),
            'link': 'shared_dispatch_id' if shared else 'unproven',
            'link_reason': None if shared else 'no_shared_dispatch_id_or_reviewed_correlation',
            'symbol_to_object_mapping': ({'kernel_symbol': shader_info['name'],
                                          'kernel_obj': entry['kernel_obj'],
                                          'basis': 'shared_dispatch_id'}
                                         if shared else None),
        })
        if not shared:
            unattributed.append(entry)
        packets.append(entry)
    return packets, unattributed


def packet_kind(packet):
    name = (packet.get('shader_name') or '').lower()
    if 'dequant' in name:
        return 'dequant'
    if any(token in name for token in NON_DEQUANT_TOKENS):
        return 'other_known'
    return 'unexplained'


def result_entries(rows):
    entries = []
    for row in rows:
        text = row['text']
        match = FIXTURE_RE.fullmatch(text)
        if match:
            name = match.group(1)
            entries.append({'kind': 'fixture', 'key': f'fixture:{name}', 'name': name,
                            'type': int(match.group(2)), 'rows': int(match.group(3)),
                            'cols': int(match.group(4)), 'dequant_rel': float(match.group(5)),
                            'mmvq_rel': float(match.group(6)), 'ncols': int(match.group(7)),
                            'ok': match.group(8) == 'ok', 'row': row})
            continue
        match = FLAT16_RE.fullmatch(text)
        if match:
            cid = f'3f flat-f16-{match.group(1)} count {int(match.group(2))}'
            entries.append({'kind': 'synthetic', 'key': cid, 'ok': match.group(3) == 'ok',
                            'row': row})
            continue
        match = FLAT32_RE.fullmatch(text)
        if match:
            cid = f'3f flat-f32 count {int(match.group(1))}'
            entries.append({'kind': 'synthetic', 'key': cid, 'ok': match.group(2) == 'ok',
                            'row': row})
            continue
        match = GU_RE.fullmatch(text)
        if match:
            cid = (f'3f gate-up-f16-{match.group(1)} rows {int(match.group(2))} '
                   f'per-row {int(match.group(3))}')
            entries.append({'kind': 'synthetic', 'key': cid, 'ok': match.group(4) == 'ok',
                            'row': row})
            continue
        match = Q2SYN_RE.fullmatch(text)
        if match:
            cid = f'q2_0-synth flat-f32 count {int(match.group(1))}'
            entries.append({'kind': 'synthetic', 'key': cid, 'ok': match.group(2) == 'ok',
                            'row': row})
            continue
        match = Q2ZERO_RE.fullmatch(text)
        if match:
            entries.append({'kind': 'q2_zero', 'key': 'hip_q2_zero',
                            'values': int(match.group(1)), 'failures': int(match.group(2)),
                            'ok': int(match.group(2)) == 0, 'row': row})
    return entries


def geometry_matches(packet, expected):
    if packet.get('type') != 2:
        return False
    grid_raw = packet.get('grid')
    workgroup = packet.get('workgroup')
    if not isinstance(grid_raw, list) or not isinstance(workgroup, list):
        return False
    if len(grid_raw) != 3 or len(workgroup) != 3:
        return False
    if any(type(v) is not int or v <= 0 for v in grid_raw + workgroup):
        return False
    if any(g % w != 0 for g, w in zip(grid_raw, workgroup)):
        return False
    normalized = tuple(g // w for g, w in zip(grid_raw, workgroup))
    return (tuple(workgroup) == tuple(expected['block'])
            and normalized == tuple(expected['grid'])
            and packet.get('shader_name') == expected['route'])


def interval_packets(packets, start, end):
    inside = []
    crossing = []
    for packet in packets:
        if packet['start'] >= start and packet['end'] <= end:
            inside.append(packet)
        elif packet['start'] < end and packet['end'] > start:
            crossing.append(packet)
    return inside, crossing


def raw_packet_ref(capture_name, packet):
    return {
        'capture': capture_name,
        'byte_range': [packet['start'], packet['end']],
        'shader_name': packet['shader_name'],
        'dispatch_packet': {
            'type': packet['type'], 'grid': packet['grid'],
            'workgroup': packet['workgroup'], 'hwq': packet.get('hwq'),
            'dispatch_header': packet.get('dispatch_header'),
            'kernel_obj': packet.get('kernel_obj'),
            'kernarg_address': packet.get('kernarg_address'),
            'completion_signal': packet.get('completion_signal'),
            'private_seg_size': packet.get('private_seg_size'),
            'group_seg_size': packet.get('group_seg_size'),
        },
        'packet_line': packet['packet_line'],
        'shader_line': packet.get('shader_line'),
        'pid': packet.get('pid'), 'tid': packet.get('tid'),
        'dispatch_id': packet.get('dispatch_id'),
        'link': packet.get('link'), 'link_reason': packet.get('link_reason'),
        'symbol_to_object_mapping': packet.get('symbol_to_object_mapping'),
    }


def _tool(name):
    path = shutil.which(name)
    return Path(path) if path else None


def _exact_proof_arm(arm, path, expected_sha):
    rec = {'arm': arm, 'binary_path': str(path), 'binary_sha256': expected_sha,
           'status': 'unproven', 'reason': None}
    try:
        P.verify_file(path, expected_sha, f'{arm} iq_parity')
    except P.Refusal as exc:
        rec['reason'] = f'pin_check_failed:{exc}'
        return rec
    nm, objdump, readelf = _tool('nm'), _tool('objdump'), _tool('readelf')
    if not (nm and objdump and readelf):
        rec['reason'] = 'binutils_unavailable'
        return rec
    try:
        sym = C.run_quick([str(nm), '-C', str(path)], timeout_s=60)
        dis = C.run_quick([str(objdump), '-d', '--demangle', str(path)], timeout_s=180)
        sec = C.run_quick([str(readelf), '-S', '-W', str(path)], timeout_s=60)
    except C.Refusal as exc:
        rec['reason'] = f'tool_failed:{exc}'
        return rec
    if any(item['returncode'] != 0 for item in (sym, dis, sec)):
        rec['reason'] = 'tool_nonzero_exit'
        return rec
    g_addr = getter_addr = setter_addr = None
    for line in sym['stdout'].splitlines():
        parts = line.split(None, 2)
        if len(parts) != 3:
            continue
        addr, _typ, name = parts
        try:
            value = int(addr, 16)
        except ValueError:
            continue
        if name == 'strata::kernels::(anonymous namespace)::g_multi_exact':
            g_addr = value
        elif name == 'strata::kernels::native_mmvq_multi_exact()':
            getter_addr = value
        elif name == 'strata::kernels::native_mmvq_set_multi_exact(bool)':
            setter_addr = value
    if g_addr is None or getter_addr is None or setter_addr is None:
        rec['reason'] = 'required_symbol_missing'
        return rec
    section = None
    for line in sec['stdout'].splitlines():
        match = re.match(r'\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+'
                         r'([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)', line)
        if not match:
            continue
        name, typ, addr_s, off_s, size_s = match.groups()
        base, off, size = int(addr_s, 16), int(off_s, 16), int(size_s, 16)
        if base <= g_addr < base + size:
            section = (name, typ, base, off, size)
            break
    if section is None or section[1] != 'PROGBITS':
        rec['reason'] = f'g_multi_exact_not_in_progbits_section:{section}'
        return rec
    name, typ, base, off, size = section
    file_offset = off + (g_addr - base)
    with Path(path).open('rb') as stream:
        stream.seek(file_offset)
        default_byte = stream.read(1)
    rec['section'] = name
    rec['g_multi_exact_value_addr'] = hex(g_addr)
    rec['default_byte'] = default_byte.hex() if default_byte else None
    getter_calls = len(re.findall(rf'call\s+[0-9a-f]*{getter_addr:x}\b', dis['stdout']))
    setter_calls = len(re.findall(rf'call\s+[0-9a-f]*{setter_addr:x}\b', dis['stdout']))
    references_g = f'# {g_addr:x} <' in dis['stdout']
    rec['getter_call_sites'] = getter_calls
    rec['setter_call_sites'] = setter_calls
    rec['getter_references_g_multi_exact'] = references_g
    if default_byte != b'\x01':
        rec['reason'] = 'g_multi_exact_default_not_true'
    elif setter_calls != 0:
        rec['reason'] = 'setter_is_called_in_binary'
    elif getter_calls < 1:
        rec['reason'] = 'getter_not_called_in_fixture_loop'
    elif not references_g:
        rec['reason'] = 'getter_does_not_reference_g_multi_exact'
    else:
        rec['status'] = 'proved'
        rec['basis'] = ('pinned ELF static proof: g_multi_exact default byte 0x01 in PROGBITS '
                        'section, getter called from main, setter never called')
    return rec


def exact_mode_proof():
    arms = {}
    for arm, path, expected in (('OFF', P.OFF_IQ, P.OFF_IQ_SHA),
                                ('ON', P.ON_IQ, P.ON_IQ_SHA)):
        arms[arm] = _exact_proof_arm(arm, path, expected)
    status = 'proved' if all(item['status'] == 'proved' for item in arms.values()) else 'unproven'
    return {'schema': 'arm07-exact-mode-proof-v1', 'status': status, 'arms': arms}


def _identity_fields(packet, device_id):
    if packet is None:
        return {'pid': None, 'tid': None, 'device': device_id, 'queue': None,
                'dispatch_id': None, 'kernel_symbol': None, 'kernel_obj': None,
                'kernarg_address': None, 'completion_signal': None,
                'symbol_to_object_mapping': None, 'link': None, 'link_reason': None}
    return {
        'pid': packet.get('pid'), 'tid': packet.get('tid'), 'device': device_id,
        'queue': packet.get('hwq'), 'dispatch_id': packet.get('dispatch_id'),
        'kernel_symbol': packet.get('shader_name'), 'kernel_obj': packet.get('kernel_obj'),
        'kernarg_address': packet.get('kernarg_address'),
        'completion_signal': packet.get('completion_signal'),
        'symbol_to_object_mapping': packet.get('symbol_to_object_mapping'),
        'link': packet.get('link'), 'link_reason': packet.get('link_reason'),
    }


def _fixture_completion_status(entry, evidence):
    if not isinstance(evidence, dict):
        return 'unknown', None
    rec = evidence.get(entry['key'])
    if (isinstance(rec, dict) and rec.get('launch_status') == 'ok'
            and rec.get('sync_status') == 'ok' and rec.get('readback_status') == 'ok'
            and isinstance(rec.get('reviewed_ref'), str) and rec['reviewed_ref'].strip()):
        return 'ok', rec
    return 'unknown', None


def evaluate_case(entry, packets, arm, expected, capture_name, kind, device_id=None,
                  exact_proof=None, fixture_completion_evidence=None):
    start = entry.get('interval_start', 0)
    end = entry['row']['end']
    inside, crossing = interval_packets(packets, start, end)
    dequant_all = [p for p in inside if packet_kind(p) == 'dequant']
    dequant = [p for p in dequant_all if p.get('attributable') is True]
    unproven = [p for p in dequant_all if p.get('attributable') is not True]
    unexplained = [p for p in inside if packet_kind(p) == 'unexplained']
    other = [p for p in inside if packet_kind(p) == 'other_known']
    failures = []
    inconclusive = []
    if crossing:
        inconclusive.append('dispatch_crosses_case_boundary')
    if unexplained:
        inconclusive.append('unexplained_packets')
    if unproven:
        inconclusive.append('dispatch_identity_unproven')
    chosen = dequant[0] if len(dequant) == 1 else None
    if len(dequant) == 0:
        if other and not dequant_all:
            failures.append('proven_zero_dequant_dispatch')
        else:
            inconclusive.append('no_attributable_dequant_dispatch')
    elif len(dequant) != 1:
        failures.append(f'dequant_dispatch_count={len(dequant)}')
    if chosen is not None and not geometry_matches(chosen, expected):
        failures.append('route_or_geometry_differs')
    if not entry['ok']:
        failures.append('result_not_ok')
    if entry['kind'] == 'fixture':
        if not (0 <= entry['dequant_rel'] < 1e-6):
            failures.append('dequant_rel_error_out_of_tolerance')
        if not (0 <= entry['mmvq_rel'] < 2e-2):
            failures.append('mmvq_rel_error_out_of_tolerance')
        if entry['ncols'] != 8:
            failures.append('ncols_differs')
    if failures:
        status = 'fail'
    elif inconclusive:
        status = 'inconclusive'
    else:
        status = 'pass'
    if kind == 'fixture':
        comp_status, comp_ref = _fixture_completion_status(entry, fixture_completion_evidence)
        launch_status = sync_status = readback_status = comp_status
        if comp_status != 'ok':
            inconclusive.append('fixture_checked_status_unproven')
    else:
        comp_ref = None
        base = 'ok' if entry['ok'] else 'fail'
        launch_status = sync_status = readback_status = base
    if kind == 'fixture':
        arm_proof = (exact_proof or {}).get('arms', {}).get(arm, {})
        if arm_proof.get('status') == 'proved' and entry['ok']:
            exact_ok = True
        else:
            exact_ok = False
            inconclusive.append('fixture_exact_mode_unproven')
    else:
        exact_ok = None
    problems = failures + inconclusive
    if failures:
        status = 'fail'
    elif inconclusive:
        status = 'inconclusive'
    else:
        status = 'pass'
    row = {
        'case_id': entry['key'], 'route': chosen['shader_name'] if chosen else None,
        'block': chosen['workgroup'] if chosen else None,
        'grid': ([g // w for g, w in zip(chosen['grid'], chosen['workgroup'])]
                 if chosen else None),
        'status': status, 'completion': 'ok' if entry['ok'] else 'fail',
        'dequant_dispatches': len(dequant),
        'launch_status': launch_status, 'sync_status': sync_status,
        'readback_status': readback_status,
    }
    row.update(_identity_fields(chosen, device_id))
    if kind == 'fixture':
        arm_proof = (exact_proof or {}).get('arms', {}).get(arm, {})
        row.update({'output_comparison': 'tolerance',
                    'dequant_rel_error': entry['dequant_rel'],
                    'mmvq_rel_error': entry['mmvq_rel'],
                    'exact_mode_bit_ok': exact_ok,
                    'exact_mode_evidence': arm_proof,
                    'fixture_completion_evidence': comp_ref})
    elif kind == 'hip_q2_zero':
        row.update({'output_comparison': 'exact_signed_zero',
                    'values': entry.get('values'), 'failures': entry.get('failures')})
    else:
        row.update({'output_comparison': 'exact', 'sentinel_overwritten': bool(entry['ok']),
                    'canary_intact': bool(entry['ok']), 'canary_words': 512,
                    'canary_pattern': expected['canary']})
    if chosen is not None:
        row['raw'] = raw_packet_ref(capture_name, chosen)
    else:
        row['raw'] = None
    return row, {'case_id': entry['key'], 'status': status, 'problems': problems,
                 'dequant_packets': len(dequant), 'unproven_dequant_packets':
                 [p.get('shader_name') for p in unproven],
                 'other_packets': len(other),
                 'unexplained_packets': [p.get('shader_name') for p in unexplained],
                 'interval': [start, end]}


def _combine_status(failures, inconclusive):
    if failures:
        return 'fail'
    if inconclusive:
        return 'inconclusive'
    return 'pass'


def evaluate_iq_capture(raw, arm, probe_exit=None, timeout=None, signal=None,
                        device_id=None, exact_proof=None,
                        fixture_completion_evidence=None, capture_integrity=None):
    C_H, E = P.load_harness()
    rows = line_rows(raw)
    packets, unattributed = parse_packets(rows)
    entries = result_entries(rows)
    expected_order = [f'fixture:{name}' for name in E.FIXTURE_NAMES] + list(E.CASE_IDS)
    found_order = [entry['key'] for entry in entries]
    ordering_ok = found_order == expected_order
    summary_lines = [row['text'] for row in rows if row['text'].startswith('iq_parity:')]
    no_device = any('no CUDA device' in line for line in summary_lines)
    missing = any('missing fixture' in row['text'] for row in rows)
    zero_failures = summary_lines.count('iq_parity: 0 failures') == 1
    errors = [row['text'] for row in rows
              if '3f synthetic GPU API failure' in row['text']
              or 'mmvq ncols' in row['text']
              or 'missing fixture' in row['text']]
    hard_errors = [row['text'] for row in rows
                   if '3f synthetic GPU API failure' in row['text']
                   or 'mmvq ncols' in row['text']]
    expected_synth, _, expected_fixture = expected_cases(arm)
    cases = []
    fixtures = []
    reports = []
    previous_end = 0
    for entry in entries:
        entry['interval_start'] = previous_end
        previous_end = entry['row']['end']
    if ordering_ok:
        for entry in entries:
            if entry['kind'] == 'fixture':
                row, report = evaluate_case(
                    entry, packets, arm, expected_fixture, 'iq_parity', 'fixture',
                    device_id=device_id, exact_proof=exact_proof,
                    fixture_completion_evidence=fixture_completion_evidence)
                fixtures.append(row)
            elif entry['kind'] == 'synthetic':
                expected = expected_synth[entry['key']]
                row, report = evaluate_case(
                    entry, packets, arm, expected, 'iq_parity', 'synthetic',
                    device_id=device_id, exact_proof=exact_proof)
                cases.append(row)
            else:
                continue
            reports.append(report)
    failures = []
    inconclusive = []
    if not ordering_ok:
        inconclusive.append('required_result_order_missing_or_duplicate')
    if not zero_failures:
        inconclusive.append('missing_zero_failure_summary')
    if no_device:
        inconclusive.append('no_device_skip')
    if missing:
        inconclusive.append('missing_fixture')
    if hard_errors:
        failures.extend(f'probe_error:{line}' for line in hard_errors)
    if unattributed:
        inconclusive.append('unattributed_or_unproven_packets')
    if timeout:
        failures.append('probe_timed_out')
    if signal is not None:
        failures.append(f'probe_signal:{signal}')
    if probe_exit not in (None, 0):
        failures.append(f'probe_exit:{probe_exit}')
    integrity = capture_integrity or {}
    if capture_integrity is not None:
        if not integrity.get('eof_complete'):
            inconclusive.append('capture_eof_incomplete')
        if not integrity.get('ordering_verified'):
            inconclusive.append('capture_ordering_unverified')
    for row in cases + fixtures:
        if row['status'] == 'fail':
            failures.append(f'case_fail:{row["case_id"]}')
        elif row['status'] == 'inconclusive':
            inconclusive.append(f'case_inconclusive:{row["case_id"]}')
    status = _combine_status(failures, inconclusive)
    return {
        'capture': 'iq_parity', 'arm': arm, 'ordering_ok': ordering_ok,
        'eof_complete': bool(integrity.get('eof_complete')),
        'ordering_verified': bool(integrity.get('ordering_verified')),
        'status': status,
        'problems': failures + inconclusive,
        'cases': cases, 'fixtures': fixtures, 'reports': reports,
        'summary_lines': summary_lines, 'errors': errors,
        'unattributed_packets': [p.get('shader_name') for p in unattributed],
        'entry_order': found_order,
    }


def evaluate_q2zero_capture(raw, arm, probe_exit=None, timeout=None, signal=None,
                            device_id=None, capture_integrity=None):
    rows = line_rows(raw)
    packets, unattributed = parse_packets(rows)
    entries = [entry for entry in result_entries(rows) if entry['kind'] == 'q2_zero']
    expected = expected_cases(arm)[1]
    integrity = capture_integrity or {}
    if len(entries) != 1:
        return {'capture': 'hip_q2_zero', 'arm': arm, 'status': 'inconclusive',
                'ordering_ok': False, 'eof_complete': bool(integrity.get('eof_complete')),
                'ordering_verified': bool(integrity.get('ordering_verified')),
                'row': None,
                'report': {'problems': ['missing_or_duplicate_result']}}
    entry = entries[0]
    entry['interval_start'] = 0
    row, report = evaluate_case(entry, packets, arm, expected, 'hip_q2_zero', 'hip_q2_zero',
                                device_id=device_id)
    if entry['values'] != 1024 or entry['failures'] != 0:
        row['status'] = 'fail'
        report['problems'].append('values_or_failures_differ')
    if unattributed:
        report['problems'].append('unattributed_or_unproven_packets')
    process_failures = []
    if timeout:
        process_failures.append('probe_timed_out')
    if signal is not None:
        process_failures.append(f'probe_signal:{signal}')
    if probe_exit not in (None, 0):
        process_failures.append(f'probe_exit:{probe_exit}')
    if process_failures:
        report['problems'].extend(process_failures)
        row['status'] = 'fail'
    if capture_integrity is not None:
        if not integrity.get('eof_complete'):
            report['problems'].append('capture_eof_incomplete')
        if not integrity.get('ordering_verified'):
            report['problems'].append('capture_ordering_unverified')
    if (unattributed or (capture_integrity is not None
                         and not (integrity.get('eof_complete')
                                  and integrity.get('ordering_verified')))) \
            and row['status'] == 'pass':
        row['status'] = 'inconclusive'
    status = row['status']
    return {'capture': 'hip_q2_zero', 'arm': arm,
            'ordering_ok': row['raw'] is not None,
            'eof_complete': bool(integrity.get('eof_complete')),
            'ordering_verified': bool(integrity.get('ordering_verified')),
            'status': status, 'problems': report['problems'],
            'row': row, 'report': report}


def _timeout_binary():
    try:
        record = P.verify_timeout()
    except P.Refusal as exc:
        raise C.Refusal(str(exc)) from exc
    return P.TIMEOUT, record


def _derive_probe_outcome(result, limit_s):
    wrapper_rc = result.get('returncode')
    wrapper_duration = result.get('duration_seconds') or 0.0
    outer_timeout = bool(result.get('timeout'))
    wrapper_timeout = bool(
        outer_timeout or wrapper_rc == 124 or
        (wrapper_duration >= float(limit_s) - 0.05 and wrapper_rc in (15, 137, 143)))
    child_exit = None
    child_signal = None
    if not wrapper_timeout and wrapper_rc is not None and wrapper_rc >= 0:
        if wrapper_rc > 128:
            child_signal = wrapper_rc - 128
        else:
            child_exit = wrapper_rc
    timeout_signal_sent = None
    if wrapper_timeout:
        if wrapper_rc == 137:
            timeout_signal_sent = 'KILL'
        elif wrapper_rc in (15, 143):
            timeout_signal_sent = 'TERM'
        elif outer_timeout:
            timeout_signal_sent = 'collector_group_termination'
        elif wrapper_rc == 124:
            timeout_signal_sent = 'timeout_exit_124'
    timed_out = bool(wrapper_timeout or outer_timeout)
    probe_status = ('ok' if (child_exit == 0 and child_signal is None and not timed_out)
                    else ('timeout' if timed_out else 'fail'))
    return {'wrapper_rc': wrapper_rc, 'wrapper_duration': wrapper_duration,
            'outer_timeout': outer_timeout, 'wrapper_timeout': wrapper_timeout,
            'timeout_signal_sent': timeout_signal_sent,
            'child_exit': child_exit, 'child_signal': child_signal,
            'timed_out': timed_out, 'probe_status': probe_status}


def _capture_argv(name, arm, limit_s):
    timeout_path, timeout_record = _timeout_binary()
    if name == 'hip_q2_zero':
        exe = P.OFF_HIP_Q2 if arm == 'OFF' else P.ON_HIP_Q2
        args = []
    else:
        exe = P.OFF_IQ if arm == 'OFF' else P.ON_IQ
        args = [str(P.FIXTURES)]
    argv = [str(P.STDBUF), '-oL', '-eL', str(timeout_path), '--preserve-status',
            '--kill-after=5s', f'{limit_s}s', str(exe)] + args
    return argv, exe, timeout_path, timeout_record


def _wait_group_drained(pgid, timeout_s=10.0):
    if not pgid:
        return True
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        time.sleep(0.05)
    try:
        os.killpg(pgid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


def _drain_capture(raw_path, pgid, timeout_s=10.0):
    drained = _wait_group_drained(pgid, timeout_s)
    first = raw_path.stat().st_size
    time.sleep(0.1)
    second = raw_path.stat().st_size
    raw = C.read_owner_bytes(raw_path)
    ends_newline = (not raw) or raw.endswith(b'\n')
    eof_complete = drained and first == second and len(raw) == second and ends_newline
    return {'schema': 'wave64-capture-drain-v1', 'process_group': pgid,
            'group_drained': drained, 'size_first': first, 'size_second': second,
            'raw_bytes': len(raw), 'ends_with_newline': ends_newline,
            'eof_complete': eof_complete,
            'basis': 'process group absent, size stable across quiet interval, complete final line'}


def pipeline_selfcheck(output_dir, stop_control):
    output_dir = Path(output_dir)
    records = C.child_dir(output_dir, 'records')
    timeout_path, timeout_record = _timeout_binary()
    script = ("printf 'S1\\n'; printf 'E1\\n' >&2; sleep 0.05; "
              "printf 'S2\\n'; printf 'E2\\n' >&2; sleep 0.05; "
              "printf 'S3\\n'; printf 'E3\\n' >&2")
    argv = [str(P.STDBUF), '-oL', '-eL', str(timeout_path), '--preserve-status',
            '--kill-after=5s', '5s', '/bin/sh', '-c', script]
    raw_path = records / 'capture-pipeline-selfcheck.raw.log'
    need(not os.path.lexists(raw_path), 'REFUSE_OUTPUT',
         f'selfcheck raw already exists: {raw_path}')
    result = C.run_bounded(argv, timeout_s=15, stdout_path=raw_path, env=runtime_env(),
                           cwd=str(P.ROOT), kill_grace_s=KILL_GRACE_S, stop_control=stop_control)
    if result.get('cancelled'):
        raise C.StopRequested('REFUSE_CANCELLED: stop requested during capture selfcheck')
    drain = _drain_capture(raw_path, result.get('pgid') or result.get('pid'))
    raw = C.read_owner_bytes(raw_path)
    lines = raw.decode('utf-8', errors='replace').replace('\x00', '').splitlines()
    expected = ['S1', 'E1', 'S2', 'E2', 'S3', 'E3']
    order_ok = lines == expected
    status = 'pass' if (order_ok and drain['eof_complete'] and result.get('exit_code') == 0) else 'fail'
    record = {'schema': 'wave64-capture-pipeline-selfcheck-v1', 'argv': argv,
              'timeout': timeout_record, 'stdbuf_sha256': P.STDBUF_SHA,
              'libstdbuf_sha256': P.LIBSTDBUF_SHA, 'raw_path': str(raw_path),
              'raw_sha256': C.sha_bytes(raw), 'lines': lines, 'expected_lines': expected,
              'ordering_proved': order_ok, 'drain': drain, 'collector_result': result,
              'status': status}
    path = records / 'capture-pipeline-selfcheck.json'
    C.write_json_new(path, record)
    need(status == 'pass', 'REFUSE_CAPTURE', f'capture pipeline selfcheck failed: {path}')
    return record


def capture_invocation(arm, name, arm_dir, stop_control, pipeline_check=None,
                       exact_proof=None, fixture_completion_evidence=None, device_id=None,
                       device_record=None):
    limit = Q2_LIMIT_S if name == 'hip_q2_zero' else IQ_LIMIT_S
    argv, exe, timeout_path, timeout_record = _capture_argv(name, arm, limit)
    raw_path = Path(arm_dir) / f'{name}.raw.log'
    need(not os.path.lexists(raw_path), 'REFUSE_OUTPUT', f'raw capture already exists: {raw_path}')
    env = runtime_env()
    sampler = C.ResourceSampler(watch_exe=exe, interval_s=0.25,
                                device=device_record).start()
    try:
        result = C.run_bounded(argv, timeout_s=limit + KILL_GRACE_S + 10,
                               stdout_path=raw_path, env=env, cwd=str(P.ROOT),
                               kill_grace_s=KILL_GRACE_S, stop_control=stop_control)
    except BaseException:
        sampler.stop()
        raise
    if result.get('cancelled'):
        sampler.stop()
        raise C.StopRequested('REFUSE_CANCELLED: stop requested during arm 07 capture')
    drain = _drain_capture(raw_path, result.get('pgid') or result.get('pid'))
    sampling = sampler.stop()
    raw = C.read_owner_bytes(raw_path)
    outcome = _derive_probe_outcome(result, limit)
    wrapper_rc = outcome['wrapper_rc']
    wrapper_duration = outcome['wrapper_duration']
    outer_timeout = outcome['outer_timeout']
    wrapper_timeout = outcome['wrapper_timeout']
    timeout_signal_sent = outcome['timeout_signal_sent']
    child_exit = outcome['child_exit']
    child_signal = outcome['child_signal']
    timed_out = outcome['timed_out']
    probe_status = outcome['probe_status']
    ordering_selfcheck_ok = bool((pipeline_check or {}).get('status') == 'pass')
    capture_errors = []
    if not drain['eof_complete']:
        capture_errors.append('eof_drain_incomplete')
    if not ordering_selfcheck_ok:
        capture_errors.append('pipeline_order_unproved')
    try:
        C.validate_measurement_record(sampling)
    except C.Refusal as exc:
        capture_errors.append(f'measurement_invalid:{exc}')
    collector_ok = not capture_errors and bool(raw) and raw.endswith(b'\n')
    collector_status = 'ok' if collector_ok else 'error'
    capture_integrity = {'eof_complete': bool(drain['eof_complete'] and ordering_selfcheck_ok),
                         'ordering_verified': bool(ordering_selfcheck_ok and drain['eof_complete'])}
    if name == 'hip_q2_zero':
        parsed = evaluate_q2zero_capture(
            raw, arm, probe_exit=child_exit, timeout=timed_out, signal=child_signal,
            device_id=device_id, capture_integrity=capture_integrity)
    else:
        parsed = evaluate_iq_capture(
            raw, arm, probe_exit=child_exit, timeout=timed_out, signal=child_signal,
            device_id=device_id, exact_proof=exact_proof,
            fixture_completion_evidence=fixture_completion_evidence,
            capture_integrity=capture_integrity)
    if capture_errors:
        overall = 'inconclusive'
    elif timed_out or child_signal is not None or child_exit not in (None, 0):
        overall = 'fail'
    else:
        overall = parsed.get('status')
    log_path = Path(arm_dir) / f'{name}.log'
    need(not os.path.lexists(log_path), 'REFUSE_OUTPUT', f'comparator input exists: {log_path}')
    if timed_out:
        status_line = f'{name} timeout {limit}s\n'
    elif child_signal is not None:
        status_line = f'{name} signal {child_signal}\n'
    elif child_exit is not None:
        status_line = f'{name} exit {child_exit}\n'
    else:
        status_line = f'{name} status unknown\n'
    C.write_bytes_new(log_path, raw + status_line.encode('ascii'))
    integrity = {
        'schema': 'wave64-gate-collector-integrity-v1', 'arm': arm, 'capture': name,
        'argv': argv, 'cwd': str(P.ROOT), 'executable': str(exe),
        'executable_sha256': C.sha_file(exe),
        'timeout_binary': str(timeout_path),
        'timeout_binary_sha256': C.sha_file(timeout_path),
        'timeout_binary_version': timeout_record.get('version'),
        'stdbuf_sha256': P.STDBUF_SHA, 'libstdbuf_sha256': P.LIBSTDBUF_SHA,
        'runtime': runtime_record(),
        'effective_env_keys': {k: env.get(k) for k in
                               ('LD_LIBRARY_PATH', 'HSA_OVERRIDE_GFX_VERSION', 'AMD_LOG_LEVEL',
                                'AMD_LOG_MASK', 'AMD_LOG_LEVEL_FILE', 'HIP_VISIBLE_DEVICES',
                                'CUDA_VISIBLE_DEVICES')},
        'raw_path': str(raw_path), 'raw_sha256': C.sha_bytes(raw), 'raw_bytes': len(raw),
        'collector_result': result,
        'wrapper_outcome': {'returncode': wrapper_rc, 'duration_seconds': wrapper_duration,
                            'outer_timeout': outer_timeout,
                            'wrapper_timeout': wrapper_timeout,
                            'timeout_signal_sent': timeout_signal_sent},
        'probe_exit': child_exit, 'signal': child_signal, 'timeout': timed_out,
        'probe_status': probe_status,
        'collector_exit': 0 if collector_ok else 1,
        'collector_status': collector_status,
        'integrity': 'ok' if collector_ok and capture_integrity['eof_complete']
        and capture_integrity['ordering_verified'] else 'fail',
        'capture_errors': capture_errors,
        'eof_complete': capture_integrity['eof_complete'],
        'ordering_verified': capture_integrity['ordering_verified'],
        'drain': drain, 'sampling': sampling,
        'wall_time_seconds': wrapper_duration,
        'pipeline_selfcheck_sha256': (pipeline_check or {}).get('raw_sha256'),
        'parse_status': parsed.get('status'), 'parsed': parsed,
    }
    return {'raw_path': raw_path, 'raw': raw, 'raw_sha256': C.sha_bytes(raw),
            'raw_bytes': len(raw), 'log_path': log_path, 'result': result,
            'probe_exit': child_exit, 'signal': child_signal, 'timeout': timed_out,
            'probe_status': probe_status, 'status': overall,
            'collector_status': collector_status,
            'collector_exit': integrity['collector_exit'],
            'integrity': integrity['integrity'],
            'eof_complete': integrity['eof_complete'],
            'ordering_verified': integrity['ordering_verified'],
            'wrapper_outcome': integrity['wrapper_outcome'],
            'sampling': sampling,
            'parsed': parsed, 'integrity_record': integrity}


def run_id_paths(run_id, bundle_dir):
    need(isinstance(run_id, str) and RUN_ID_RE.fullmatch(run_id) is not None,
         'REFUSE_ARM07_GATE', f'invalid run id: {run_id!r}')
    results_root = P.R / 'results'
    run_root = results_root / run_id
    need(not os.path.lexists(run_root), 'REFUSE_OUTPUT', f'run id already exists: {run_root}')
    return results_root, run_root


def _ensure_results_run_root(run_root):
    parent = run_root.parent
    if not parent.exists():
        parent.mkdir(parents=True, mode=0o700)
        os.chmod(parent, 0o700)
    C.owner_dir(parent)
    run_root.mkdir(mode=0o700)
    os.chmod(run_root, 0o700)
    C.owner_dir(run_root)
    C.child_dir(run_root, 'control')
    C.child_dir(run_root, 'candidate')


def _meta_from_capture(cap, capture_name, arm, rel_path):
    return {
        'path': rel_path, 'sha256': cap['raw_sha256'], 'bytes': cap['raw_bytes'],
        'collector_status': cap['collector_status'], 'integrity': cap['integrity'],
        'eof_complete': cap['eof_complete'], 'ordering_verified': cap['ordering_verified'],
        'collector_exit': cap['collector_exit'], 'probe_exit': cap['probe_exit'],
        'signal': cap['signal'], 'timeout': cap['timeout'], 'arm': arm,
        'probe_status': cap.get('probe_status'),
        'wrapper_outcome': cap.get('wrapper_outcome'),
    }


def _mirror_raw(bundle_dir, arm, capture_name, raw):
    sub = 'control' if arm == 'OFF' else 'candidate'
    directory = C.child_dir(bundle_dir, sub)
    path = directory / f'{capture_name}.raw.log'
    C.write_bytes_new(path, raw)
    return path


def _arm_dispatch(arm, caps, device, bundle_dir, run_id, exact_proof=None):
    C_H, E = P.load_harness()
    binary = C_H.OFF_SHA if arm == 'OFF' else C_H.ON_SHA
    raw_refs = {}
    for name in ('iq_parity', 'hip_q2_zero'):
        cap = caps[name]
        rel = f'{"control" if arm == "OFF" else "candidate"}/{name}.raw.log'
        raw_refs[name] = _meta_from_capture(cap, name, arm, rel)
        need(cap.get('case_verdicts_path') is not None, 'REFUSE_OUTPUT',
             f'{arm} {name} case-verdicts.tsv path missing')
    iq = caps['iq_parity']['parsed']
    q2 = caps['hip_q2_zero']['parsed']
    exact_arm = (exact_proof or {}).get('arms', {}).get(arm, {})
    all_rows = (iq.get('cases') or []) + (iq.get('fixtures') or []) + ([q2.get('row')] if q2.get('row') else [])
    cases_complete = bool(iq.get('ordering_ok')
                          and len(iq.get('cases') or []) == len(E.CASE_IDS)
                          and len(iq.get('fixtures') or []) == len(E.FIXTURE_NAMES)
                          and all(row.get('status') == 'pass' for row in all_rows))
    capture_clean = all(
        caps[name].get('collector_status') == 'ok' and caps[name].get('integrity') == 'ok'
        and caps[name].get('eof_complete') is True
        and caps[name].get('ordering_verified') is True
        and caps[name].get('collector_exit') == 0 and caps[name].get('probe_exit') == 0
        and caps[name].get('signal') is None and caps[name].get('timeout') is False
        and caps[name].get('status') == 'pass'
        for name in ('iq_parity', 'hip_q2_zero'))
    dispatch = {
        'schema': 'wave64-device-gate-dispatch-v1', 'arm': arm,
        'binary_sha256': binary,
        'status': 'pass' if (capture_clean and iq['status'] == 'pass' and q2['status'] == 'pass'
                             and exact_arm.get('status') == 'proved') else 'fail',
        'cases_complete': cases_complete,
        'runtime': runtime_record(),
        'device': {k: device[k] for k in ('gfx', 'pinned', 'id', 'ordinals', 'visibility_env')},
        'raw_captures': raw_refs,
        'cases': iq['cases'],
        'hip_q2_zero': q2['row'],
        'fixtures': iq['fixtures'],
        'exact_mode_proof': exact_arm,
        'run_id': run_id,
    }
    return dispatch


def _copy_logs_to_bundle(bundle_dir, arm, caps):
    sub = 'control' if arm == 'OFF' else 'candidate'
    directory = C.child_dir(bundle_dir, sub)
    for name in ('iq_parity', 'hip_q2_zero'):
        path = directory / f'{name}.raw.log'
        if path.exists() or path.is_symlink():
            need(path.is_file() and not path.is_symlink()
                 and C.read_owner_bytes(path) == caps[name]['raw'],
                 'REFUSE_OUTPUT', f'existing raw capture differs: {path}')
        else:
            C.write_bytes_new(path, caps[name]['raw'])
        integrity_path = directory / f'{name}_collector_integrity.json'
        if integrity_path.exists() or integrity_path.is_symlink():
            need(integrity_path.is_file() and not integrity_path.is_symlink(),
                 'REFUSE_OUTPUT', f'existing integrity record is not a file: {integrity_path}')
        else:
            C.write_json_new(integrity_path, caps[name]['integrity_record'])
        verdict_src = caps[name].get('case_verdicts_path')
        if verdict_src and Path(verdict_src).is_file():
            verdict_dst = directory / 'case-verdicts.tsv'
            if not (verdict_dst.exists() or verdict_dst.is_symlink()):
                C.write_bytes_new(verdict_dst, Path(verdict_src).read_bytes())


CASE_VERDICT_HEADER = C.CASE_VERDICT_COLUMNS


def _tsv(value):
    if value is None:
        return ''
    return str(value).replace('\t', ' ').replace('\r', ' ').replace('\n', ' ')


def _xyz(value):
    if isinstance(value, (list, tuple)):
        return 'x'.join(str(v) for v in value)
    return '' if value is None else str(value)


def write_case_verdicts(arm_dir, arm, run_id, parsed_iq, parsed_q2):
    expected_synth, _, expected_fixture = expected_cases(arm)
    reasons = {report['case_id']: report.get('problems') for report in parsed_iq.get('reports', [])}
    rows = []
    for kind, items in (('synthetic', parsed_iq.get('cases') or []),
                        ('fixture', parsed_iq.get('fixtures') or [])):
        for row in items:
            cid = row['case_id']
            expected = expected_synth.get(cid) if kind == 'synthetic' else expected_fixture
            raw = row.get('raw') or {}
            raw_values = {
                'pid': row.get('pid'), 'tid': row.get('tid'), 'device': row.get('device'),
                'queue': row.get('queue'), 'dispatch_id': row.get('dispatch_id'),
                'kernel_obj': row.get('kernel_obj'),
                'completion_signal': row.get('completion_signal'),
                'kernarg_address': row.get('kernarg_address'),
                'link': row.get('link'),
            }
            if kind == 'synthetic':
                sentinel = (f"sentinel_overwritten={row.get('sentinel_overwritten')};"
                            f"canary_intact={row.get('canary_intact')};"
                            f"pattern={row.get('canary_pattern')}")
            else:
                sentinel = (f"exact_mode_bit_ok={row.get('exact_mode_bit_ok')};"
                            f"dequant_rel={row.get('dequant_rel_error')};"
                            f"mmvq_rel={row.get('mmvq_rel_error')}")
            rows.append([
                run_id, arm, cid, cid,
                expected.get('route') if expected else '',
                row.get('route'),
                _xyz(expected.get('block')) if expected else '',
                _xyz(row.get('block')),
                _xyz(expected.get('grid')) if expected else '',
                _xyz(row.get('grid')),
                row.get('dequant_dispatches'), json.dumps(raw_values, sort_keys=True),
                json.dumps(raw.get('byte_range')) if raw.get('byte_range') else '',
                row.get('launch_status'), row.get('sync_status'), row.get('readback_status'),
                row.get('output_comparison'), sentinel, row.get('status'),
                json.dumps(reasons.get(cid, [])),
            ])
    q2 = parsed_q2.get('row')
    if q2 is not None:
        expected = expected_cases(arm)[1]
        raw = q2.get('raw') or {}
        raw_values = {
            'pid': q2.get('pid'), 'tid': q2.get('tid'), 'device': q2.get('device'),
            'queue': q2.get('queue'), 'dispatch_id': q2.get('dispatch_id'),
            'kernel_obj': q2.get('kernel_obj'),
            'completion_signal': q2.get('completion_signal'),
            'kernarg_address': q2.get('kernarg_address'), 'link': q2.get('link'),
        }
        rows.append([
            run_id, arm, 'hip_q2_zero', 'hip_q2_zero',
            expected.get('route'), q2.get('route'),
            _xyz(expected.get('block')), _xyz(q2.get('block')),
            _xyz(expected.get('grid')), _xyz(q2.get('grid')),
            q2.get('dequant_dispatches'), json.dumps(raw_values, sort_keys=True),
            json.dumps(raw.get('byte_range')) if raw.get('byte_range') else '',
            q2.get('launch_status'), q2.get('sync_status'), q2.get('readback_status'),
            q2.get('output_comparison'),
            f"values={q2.get('values')};failures={q2.get('failures')};no_canary",
            q2.get('status'), json.dumps(parsed_q2.get('report', {}).get('problems', [])),
        ])
    else:
        rows.append([
            run_id, arm, 'process:hip_q2_zero', 'hip_q2_zero', '', '', '', '', '', '',
            '', '', '', 'unknown', 'unknown', 'unknown', '', '',
            parsed_q2.get('status', 'inconclusive'),
            json.dumps(parsed_q2.get('report', {}).get('problems', [])),
        ])
    if not (parsed_iq.get('cases') or parsed_iq.get('fixtures')):
        rows.append([
            run_id, arm, 'process:iq_parity', 'iq_parity', '', '', '', '', '', '',
            '', '', '', 'unknown', 'unknown', 'unknown', '', '',
            parsed_iq.get('status', 'inconclusive'),
            json.dumps(parsed_iq.get('problems', [])),
        ])
    lines = ['\t'.join(CASE_VERDICT_HEADER)]
    lines.extend('\t'.join(_tsv(cell) for cell in row) for row in rows)
    payload = ('\n'.join(lines) + '\n').encode('utf-8')
    path = Path(arm_dir) / 'case-verdicts.tsv'
    C.write_bytes_new(path, payload)
    return path


def run_gate_captures(arm, run_dir, stop_control, pipeline_check=None, exact_proof=None,
                      device_id=None, fixture_completion_evidence=None, device_record=None):
    arm_dir = Path(run_dir) / ('control' if arm == 'OFF' else 'candidate')
    C.owner_dir(arm_dir)
    caps = {}
    for name in ('hip_q2_zero', 'iq_parity'):
        stop_control.check()
        caps[name] = capture_invocation(
            arm, name, arm_dir, stop_control, pipeline_check=pipeline_check,
            exact_proof=exact_proof, device_id=device_id,
            fixture_completion_evidence=fixture_completion_evidence,
            device_record=device_record)
    verdict_path = write_case_verdicts(arm_dir, arm, run_dir.name, caps['iq_parity']['parsed'],
                                       caps['hip_q2_zero']['parsed'])
    C.validate_case_verdicts(verdict_path, arm=arm)
    for name in caps:
        caps[name]['case_verdicts_path'] = str(verdict_path)
    clean = all(caps[name]['status'] == 'pass'
                for name in caps)
    return caps, clean


def _run_comparator(run_id, run_root, bundle_dir, caps_by_arm=None):
    C_H, E = P.load_harness()
    comp = C.run_quick([str(P.COMPARATOR), run_id, 'even-pairs'], timeout_s=120, cwd=str(P.R))
    stdout_lines = comp['stdout'].splitlines()
    required = ('iq_parity: 0 failures', 'iq_parity exit 0',
                'hip_q2_zero: 1024 values, 0 failures', 'hip_q2_zero exit 0')
    log_lines = []
    for sub in ('control', 'candidate'):
        for name in ('iq_parity', 'hip_q2_zero'):
            raw = (Path(run_root) / sub / f'{name}.log').read_bytes().decode('utf-8', errors='replace')
            log_lines.extend(raw.splitlines())
    combined = stdout_lines + log_lines
    iq_zero = all(any(line.strip() == 'iq_parity: 0 failures'
                      for line in (Path(run_root) / sub / 'iq_parity.log').read_bytes()
                      .decode('utf-8', errors='replace').splitlines())
                  for sub in ('control', 'candidate'))
    q2_zero = all(any(line.strip() == 'hip_q2_zero: 1024 values, 0 failures'
                      for line in (Path(run_root) / sub / 'hip_q2_zero.log').read_bytes()
                      .decode('utf-8', errors='replace').splitlines())
                  for sub in ('control', 'candidate'))
    named_ok = comp['returncode'] == 0 and not any(line.startswith('VERDICT: FAIL')
                                                   or line.rstrip().endswith('FAIL')
                                                   for line in stdout_lines)
    contains = all(any(req in line for line in combined) for req in required)
    captures_ok = True
    if caps_by_arm is not None:
        captures_ok = all(
            caps_by_arm[arm][name].get('status') == 'pass'
            and caps_by_arm[arm][name].get('integrity') == 'ok'
            and caps_by_arm[arm][name].get('eof_complete') is True
            and caps_by_arm[arm][name].get('ordering_verified') is True
            for arm in ('OFF', 'ON') for name in ('iq_parity', 'hip_q2_zero'))
    status = 'pass' if (captures_ok and comp['returncode'] == 0 and iq_zero and q2_zero
                        and named_ok and contains) else 'fail'
    parity = {
        'schema': 'wave64-device-gate-parity-v1', 'status': status,
        'comparator_argv': comp['argv'], 'comparator_exit': comp['returncode'],
        'comparator_stdout': comp['stdout'], 'comparator_stderr': comp['stderr'],
        'comparator_stdout_sha256': C.sha_bytes(comp['stdout'].encode('utf-8')),
        'comparator_lines': combined,
        'iq_parity_failures': 0 if iq_zero else 1,
        'hip_q2_zero_failures': 0 if q2_zero else 1,
        'named_rows_ok': named_ok, 'required_lines_present': contains,
        'captures_clean_required': True, 'captures_ok': captures_ok,
    }
    path = Path(run_root) / 'parity.json'
    C.write_json_new(path, parity)
    return parity, path


def _verified_serving_source():
    C_H, E = P.load_harness()
    record = C_H.record_for('07')
    binding = record['roles']['qualification']
    source = Path(binding['config_path'])
    need(source.is_file() and not source.is_symlink(), 'REFUSE_BINDING_DRIFT',
         f'missing frozen arm07 qualification config: {source}')
    raw = source.read_bytes()
    need(C.sha_bytes(raw) == binding['config_sha256'] ==
         C_H.admission.ROLE_CONFIG_SHA[('07_wave64', 'qualification')],
         'REFUSE_BINDING_DRIFT', f'arm07 qualification config digest differs: {source}')
    cfg = json.loads(raw)
    need(cfg.get('port') == 8009 and cfg.get('host') == '127.0.0.1'
         and Path(cfg.get('exe', '')).resolve() == P.ARM07_ENGINE.resolve(),
         'REFUSE_BINDING_DRIFT', 'arm07 qualification config coordinate differs')
    env = cfg.get('env') or {}
    need(env.get('STRATA_RAM_BUDGET_MIB') == '36864'
         and env.get('STRATA_PREFILL_MMQ') == '0'
         and env.get('STRATA_HIP_PROMPT_F16') == '1'
         and env.get('LD_LIBRARY_PATH') == RUNTIME_RECORD['LD_LIBRARY_PATH']
         and env.get('HSA_OVERRIDE_GFX_VERSION') == '9.0.6',
         'REFUSE_BINDING_DRIFT', 'arm07 qualification runtime env differs')
    for key in ('STRATA_ROCBLAS_VERBOSE', 'STRATA_PREFILL_ATOMICS'):
        need(key not in env and key in (cfg.get('env_unset') or []),
             'REFUSE_BINDING_DRIFT', f'arm07 qualification config must unset {key}')
    return record, binding, source, raw, cfg


def serving_config(output_dir):
    record, binding, source, raw, cfg = _verified_serving_source()
    output_dir = C.ensure_output_root(output_dir)
    C.child_dir(output_dir, 'logs')
    C.child_dir(output_dir, 'config')
    log_path = output_dir / 'logs/engine.log'
    need(not os.path.lexists(log_path), 'REFUSE_OUTPUT', f'engine log path must be unused: {log_path}')
    old = cfg['log']
    need(old == binding['planned_outputs']['engine_log'], 'REFUSE_BINDING_DRIFT',
         'arm07 accepted log coordinate differs from binding')
    quoted = json.dumps(old).encode()
    need(raw.count(quoted) == 1, 'REFUSE_BINDING_DRIFT', 'ambiguous accepted log coordinate')
    relocated = raw.replace(quoted, json.dumps(str(log_path)).encode())
    new_cfg = json.loads(relocated)
    need(new_cfg == {**cfg, 'log': str(log_path)}, 'REFUSE_BINDING_DRIFT',
         'arm07 config altered beyond log relocation')
    config_path = output_dir / 'config/arm07-serving.config.json'
    C.write_bytes_new(config_path, relocated)
    launcher_set = {k: str(v) for k, v in
                    record['roles']['qualification']['environment']['launcher_set'].items()}
    launcher_set.update({
        'STRATA_PROD_CONFIG': str(config_path),
        'STRATA_PROD_TREE': str(P.ROOT),
        'STRATA_PORT': '8009',
        'STRATA_START_RETRIES': '0',
        'STRATA_DISK_BEST_TRACE': '1',
        'STRATA_LOG_TOKENS': str(output_dir / 'logs/tokens.txt'),
    })
    return {'config': new_cfg, 'config_path': config_path,
            'source_path': str(source), 'source_sha256': C.sha_bytes(raw),
            'log': log_path, 'launcher_set': launcher_set, 'record': record}


def probe_payload():
    return {'model': MODEL,
            'messages': [{'role': 'user', 'content': PROBE_CONTENT}],
            'max_tokens': 1, 'temperature': 0, 'stream': False,
            'chat_template_kwargs': {'enable_thinking': False}}


def run_serving_probe(output_dir, stop_control, launcher_timeout_s=900, probe_timeout_s=1800,
                      device=None):
    P.verify_live_prerequisites()
    C.prod_idle_check()
    prepared = serving_config(output_dir)
    output_dir = C.ensure_output_root(output_dir)
    device_record = device if device is not None else device_core()
    sampler = C.ResourceSampler(watch_exe=P.ARM07_ENGINE, interval_s=0.25,
                                device=device_record).start()
    handle = None
    stopped = False
    serving = None
    try:
        handle = C.launch_trial_lane(prepared['config_path'], prepared['launcher_set'],
                                     output_dir, stop_control, timeout_s=launcher_timeout_s)
        stop_control.check()
        C.wait_health(stop_control, timeout_s=launcher_timeout_s)
        state = json.loads(P.TRIAL_STATE.read_bytes())
        engine_pid = state.get('engine_pid')
        helper_pid = state.get('helper_pid')
        server_pid = state.get('server_pid')
        need(type(engine_pid) is int and type(helper_pid) is int and type(server_pid) is int,
             'REFUSE_IDENTITY', 'trial state lacks engine/helper/server identity')
        engine_identity = C.verify_process_identity(
            engine_pid, P.ARM07_ENGINE, P.ARM07_ENGINE_SHA,
            cmdline_contains=['--serve'])
        helper_identity = C.verify_process_identity(
            helper_pid, P.ARM07_HELPER, P.HELPER_SHA)
        server_interp = C.process_identity(server_pid)
        server_script = None
        for arg in server_interp['cmdline'][1:]:
            candidate = Path(arg)
            if candidate.name == 'server.py':
                server_script = candidate
                break
        need(server_script is not None and server_script.is_file()
             and not server_script.is_symlink(),
             'REFUSE_IDENTITY', 'live server process cmdline lacks a server script path')
        need(server_script.resolve() == P.SERVER_SCRIPT.resolve(),
             'REFUSE_IDENTITY',
             f'live server script {server_script} differs from pinned {P.SERVER_SCRIPT}')
        server_script_sha = C.sha_file(server_script)
        need(server_script_sha == P.SERVER_SHA, 'REFUSE_IDENTITY',
             f'live server script digest {server_script_sha} differs from pin')
        cmd = server_interp['cmdline']
        need('--config' in cmd and cmd.index('--config') + 1 < len(cmd)
             and Path(cmd[cmd.index('--config') + 1]).resolve()
             == Path(prepared['config_path']).resolve(),
             'REFUSE_IDENTITY', 'live server cmdline config differs')
        need('--engine' in cmd and cmd.index('--engine') + 1 < len(cmd)
             and cmd[cmd.index('--engine') + 1] == 'strata',
             'REFUSE_IDENTITY', 'live server cmdline engine differs')
        server_identity = {**server_interp, 'script_path': str(server_script),
                           'script_sha256': server_script_sha}
        env_engine = C.capture_effective_env(engine_pid)
        env_helper = C.capture_effective_env(helper_pid)
        for key in ('STRATA_ROCBLAS_VERBOSE', 'STRATA_PREFILL_ATOMICS', 'STRATA_ROCBLAS_TUNING',
                    'STRATA_SELECT_SIMT', 'STRATA_IQ_DEQUANT_GFX906_PAIRS'):
            need(env_engine.get(key) is None, 'REFUSE_RUNTIME_ENV',
                 f'arm07 engine child must have {key} unset')
        payload_raw = C.canonical_json(probe_payload())
        started = time.time()
        response = C.http_post_local(CHAT, payload_raw, timeout_s=probe_timeout_s)
        finished = time.time()
        body = response.get('json') if isinstance(response.get('json'), dict) else None
        choices = body.get('choices') if isinstance(body, dict) else None
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        message = choice.get('message') if isinstance(choice, dict) else None
        content = message.get('content') if isinstance(message, dict) else None
        finish_reason = choice.get('finish_reason') if isinstance(choice, dict) else None
        usage = body.get('usage') if isinstance(body, dict) else None
        ok = (response.get('http_status') == 200 and isinstance(body, dict)
              and body.get('model') == MODEL
              and finish_reason in ('stop', 'length')
              and isinstance(message, dict) and message.get('role') == 'assistant'
              and isinstance(content, str) and bool(content.strip())
              and isinstance(usage, dict))
        response_sha = C.sha_obj(body) if isinstance(body, dict) else None
        serving = {
            'schema': 'wave64-serving-evidence-v1',
            'status': 'pass' if ok else 'fail',
            'engine_sha256': engine_identity['exe_sha256'],
            'helper_sha256': helper_identity['exe_sha256'],
            'server_sha256': server_identity['script_sha256'],
            'http_status': response.get('http_status'),
            'response_sha256': response_sha,
            'model': MODEL,
            'request_payload_sha256': C.sha_bytes(payload_raw),
            'request_started_unix': started, 'request_finished_unix': finished,
            'response_model': body.get('model') if isinstance(body, dict) else None,
            'finish_reason': finish_reason, 'response_usage': usage,
            'response_content_sha256': C.sha_bytes(content.encode('utf-8'))
            if isinstance(content, str) else None,
            'error': response.get('error'),
            'config_sha256': C.sha_file(prepared['config_path']),
            'source_config_sha256': prepared['source_sha256'],
            'engine_pid': engine_pid, 'helper_pid': helper_pid, 'server_pid': server_pid,
            'live_processes': {'engine': engine_identity, 'helper': helper_identity,
                               'server': server_identity},
            'effective_engine_env': {k: env_engine.get(k) for k in sorted(env_engine)},
            'effective_helper_env': {k: env_helper.get(k) for k in sorted(env_helper)},
            'trial_state': state,
        }
        C.stop_trial_lane(handle, stop_control)
        stopped = True
    finally:
        if not stopped and handle is not None:
            try:
                C.stop_trial_lane(handle, stop_control)
            except Exception:
                pass
        sampling = sampler.stop()
    if serving is not None:
        serving['sampling'] = sampling
        C.validate_measurement_record(sampling)
    records = C.child_dir(output_dir, 'records')
    path = records / 'serving_evidence.json'
    C.write_json_owner(path, serving)
    need(ok, 'REFUSE_SERVING_PROBE',
         f'arm07 serving probe failed: HTTP {response.get("http_status")} {response.get("error")}')
    return serving, path


def write_gate_bundle(bundle_dir, run_id, caps_by_arm, device, parity, serving_evidence,
                      serving_path, exact_proof=None):
    C_H, E = P.load_harness()
    if exact_proof is None:
        exact_proof = exact_mode_proof()
    bundle_dir = C.ensure_output_root(bundle_dir)
    paths = {}
    dispatch_infos = {}
    case_refs = {}
    for arm in ('OFF', 'ON'):
        _copy_logs_to_bundle(bundle_dir, arm, caps_by_arm[arm])
        sub = 'control' if arm == 'OFF' else 'candidate'
        case_refs[arm] = C.validate_case_verdicts(
            bundle_dir / sub / 'case-verdicts.tsv', arm=arm)
        for capture_name in ('iq_parity', 'hip_q2_zero'):
            integrity = json.loads(
                (bundle_dir / sub / f'{capture_name}_collector_integrity.json').read_bytes())
            C.validate_measurement_record(integrity.get('sampling'))
        name = 'off_dispatch.json' if arm == 'OFF' else 'on_dispatch.json'
        dispatch = _arm_dispatch(arm, caps_by_arm[arm], device, bundle_dir, run_id,
                                 exact_proof=exact_proof)
        path = bundle_dir / name
        C.write_json_new(path, dispatch)
        paths[arm] = path
        dispatch_infos[arm] = dispatch
    parity_path = bundle_dir / 'parity.json'
    C.write_json_new(parity_path, parity)
    serving_bytes = (json.dumps(serving_evidence, sort_keys=True, indent=2, ensure_ascii=True,
                                allow_nan=False) + '\n').encode('ascii')
    serving_bundle_path = bundle_dir / 'serving_evidence.json'
    C.write_bytes_new(serving_bundle_path, serving_bytes)
    off_raw = (bundle_dir / 'off_dispatch.json').read_bytes()
    on_raw = (bundle_dir / 'on_dispatch.json').read_bytes()
    parity_raw = parity_path.read_bytes()
    verdict = {
        'schema': 'wave64-device-gate-verdict-v1',
        'status': 'pass' if (dispatch_infos['OFF']['status'] == 'pass'
                             and dispatch_infos['ON']['status'] == 'pass'
                             and parity.get('status') == 'pass'
                             and serving_evidence.get('status') == 'pass') else 'fail',
        'off_on_cases_complete': bool(dispatch_infos['OFF']['cases_complete']
                                      and dispatch_infos['ON']['cases_complete']),
        'off_binary_sha256': C_H.OFF_SHA, 'on_binary_sha256': C_H.ON_SHA,
        'off_dispatch_sha256': C.sha_bytes(off_raw),
        'on_dispatch_sha256': C.sha_bytes(on_raw),
        'parity_sha256': C.sha_bytes(parity_raw),
        'serving_evidence_sha256': C.sha_bytes(serving_bytes),
        'runtime': runtime_record(),
        'device': {k: device[k] for k in ('gfx', 'pinned', 'id', 'ordinals', 'visibility_env')},
        'exact_mode_proof': exact_proof.get('status'),
        'case_verdicts_sha256': {arm: case_refs[arm]['sha256'] for arm in ('OFF', 'ON')},
        'run_id': run_id,
        'serving_evidence_source_path': str(serving_path),
    }
    verdict_path = bundle_dir / 'verdict.json'
    C.write_json_new(verdict_path, verdict)
    need(verdict['status'] == 'pass', 'REFUSE_ARM07_GATE',
         'device gate verdict is fail; bundle preserved for review')
    try:
        validated = E.validate_arm07_bundle(bundle_dir, 'REFUSE_ARM07_GATE')
    except C_H.HarnessRefusal as exc:
        raise C.Refusal(str(exc)) from exc
    return {'bundle_dir': str(bundle_dir), 'verdict': verdict, 'validated_digests':
            validated['digests'], 'dispatch': dispatch_infos}


def run_live_gate(output_dir, run_id, stop_control, launcher_timeout_s=900,
                  probe_timeout_s=1800):
    P.verify_live_prerequisites()
    C.prod_idle_check()
    output_dir = C.ensure_output_root(output_dir)
    results_root, run_root = run_id_paths(run_id, output_dir)
    device = device_core()
    need(device.get('pinned') is True, 'REFUSE_PRESTART', 'gfx906 device not pinned')
    _ensure_results_run_root(run_root)
    C.child_dir(output_dir, 'control')
    C.child_dir(output_dir, 'candidate')
    window_started = time.time()
    window_sampler = C.ResourceSampler(interval_s=0.25, device=device).start()
    window_sampling = None
    executions = {}
    try:
        pipeline_check = pipeline_selfcheck(output_dir, stop_control)
        exact_proof = exact_mode_proof()
        need(exact_proof.get('status') == 'proved', 'REFUSE_ARM07_GATE',
             f'fixture exact-mode proof is unproven: {exact_proof}')
        caps_by_arm = {}
        for arm in ('OFF', 'ON'):
            stop_control.check()
            caps, clean = run_gate_captures(
                arm, run_root, stop_control, pipeline_check=pipeline_check,
                exact_proof=exact_proof, device_id=device['id'],
                device_record=device, fixture_completion_evidence=None)
            caps_by_arm[arm] = caps
            for name in caps:
                executions[f'{arm}:{name}'] = {
                    'arm': arm, 'capture': name,
                    'wall_time_seconds': caps[name]['integrity_record'].get('wall_time_seconds'),
                    'raw_sha256': caps[name]['raw_sha256'],
                    'status': caps[name]['status'],
                    'integrity': caps[name]['integrity'],
                    'sampling': caps[name]['sampling'],
                }
            _copy_logs_to_bundle(output_dir, arm, caps)
            if not clean:
                detail = {name: {'status': caps[name]['parsed'].get('status'),
                                 'probe_exit': caps[name]['probe_exit'],
                                 'timeout': caps[name]['timeout'],
                                 'reports': caps[name]['parsed'].get('reports')}
                          for name in caps}
                C.write_json_owner(output_dir / 'gate_capture_failure.json',
                                   {'schema': 'wave64-gate-capture-failure-v1', 'arm': arm,
                                    'run_id': run_id, 'detail': detail})
                raise GateFailure(
                    f'REFUSE_ARM07_GATE: {arm} arm capture did not pass: {detail}')
        parity, parity_path = _run_comparator(run_id, run_root, output_dir,
                                              caps_by_arm=caps_by_arm)
        need(parity.get('status') == 'pass', 'REFUSE_ARM07_GATE',
             f'comparator parity failed: exit={parity.get("comparator_exit")}')
        serving_evidence, serving_path = run_serving_probe(
            output_dir, stop_control, launcher_timeout_s=launcher_timeout_s,
            probe_timeout_s=probe_timeout_s, device=device)
        executions['serving_probe'] = {
            'wall_time_seconds': serving_evidence.get('sampling', {}).get('elapsed_seconds'),
            'sampling': serving_evidence.get('sampling'),
            'http_status': serving_evidence.get('http_status'),
            'status': serving_evidence.get('status'),
        }
        C.need(Path(output_dir / 'records/serving_evidence.json').is_file(),
               'REFUSE_OUTPUT', 'serving evidence record missing')
        window_sampling = window_sampler.stop()
        window_measurement = {
            'schema': 'wave64-window-measurements-v1', 'run_id': run_id,
            'collector_window': {
                'started_unix': window_started,
                'finished_unix': window_sampling['finished_unix'],
                'elapsed_seconds': window_sampling['elapsed_seconds']},
            'sampler': window_sampling,
            'executions': executions,
            'restore_timing': None,
            'restore_note': ('prod stop and restore are owned by the approved window owner; invoke '
                             'collector_main.py restore-verify after operator restore to record '
                             'restore timing and the whole stop-to-verified-restore window'),
        }
        C.validate_measurement_record(window_sampling)
        C.write_json_owner(
            C.child_dir(output_dir, 'records') / 'window_measurements.json',
            window_measurement)
        for arm in ('OFF', 'ON'):
            sub = 'control' if arm == 'OFF' else 'candidate'
            C.validate_case_verdicts(output_dir / sub / 'case-verdicts.tsv', arm=arm)
        return write_gate_bundle(output_dir, run_id, caps_by_arm, device, parity,
                                 serving_evidence, serving_path, exact_proof=exact_proof)
    finally:
        if window_sampling is None:
            window_sampling = window_sampler.stop()
            window_measurement = {
                'schema': 'wave64-window-measurements-v1', 'run_id': run_id,
                'collector_window': {
                    'started_unix': window_started,
                    'finished_unix': window_sampling['finished_unix'],
                    'elapsed_seconds': window_sampling['elapsed_seconds']},
                'sampler': window_sampling,
                'executions': executions,
                'restore_timing': None,
                'restore_note': ('prod stop and restore are owned by the approved window owner; '
                                 'invoke collector_main.py restore-verify after operator restore '
                                 'to record restore timing and the whole window'),
            }
            C.validate_measurement_record(window_sampling)
            C.write_json_owner(
                C.child_dir(output_dir, 'records') / 'window_measurements.json',
                window_measurement)


def prepare_offline_report(output_dir):
    output_dir = C.ensure_output_root(output_dir)
    C_H, E = P.load_harness()
    record, binding, source, raw, cfg = _verified_serving_source()
    snapshot = P.preflight_hash_snapshot()
    device = C.device_identity(visibility_env={'HIP_VISIBLE_DEVICES': '0',
                                               'CUDA_VISIBLE_DEVICES': '0'})
    report = {
        'schema': 'arm07-offline-preflight-v1',
        'mode': 'offline_preflight',
        'source_config': str(source),
        'source_config_sha256': C.sha_bytes(raw),
        'runtime': runtime_record(),
        'device': device,
        'pins': snapshot,
        'run_id_rule': RUN_ID_RE.pattern,
        'result_layout': str(P.R / 'results/<RUN_ID>/{control,candidate}'),
        'comparator': str(P.COMPARATOR),
        'comparator_sha256': P.COMPARATOR_SHA,
        'serving_probe_model': MODEL,
        'live_status': 'not_run',
    }
    records = C.child_dir(output_dir, 'records')
    C.write_json_owner(records / 'arm07_preflight.json', report)
    return report
