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
MARKER_RE = re.compile(r'^case (begin|end) (\S(?:.*\S)?)$')
ATTRIBUTION_METHOD = 'rocclr_native_serial_case_markers_v1'
CORRELATION_BASIS = (
    'ROCm 6.1.0 AMD native logger (AMD_LOG_LEVEL=4, AMD_LOG_MASK=65672) emits '
    '"ShaderName : %s" in rocvirtual.cpp:3016 (pinned libamdhip64 format 0x3ae26f, '
    'sole xref 0x357ace, logger call 0x357af3) and the corresponding type=2 '
    'Dispatch Header packet (format 0x3ae520; rocvirtual.cpp:898,932,934) from the '
    'same synchronous submit call path and PID/TID in deterministic serial order; '
    'the %s argument is the mangled kernel symbol from the COMGR mangled-name map '
    '(demangle slot 0x170 is never called in pinned libamdhip64). Each probe case is '
    'one checked serial submission bracketed by flushed stdout case begin/end markers; '
    'the raw observed symbol is preserved and mapped to the decoded route only through '
    'the explicit pinned emitted-symbol table verified against the embedded ELF symtab '
    'of the pinned binary; all runtime launches inside each marker interval are covered. '
    'No shared dispatch id is emitted by pinned libamdhip64; when a dispatch id is '
    'present on both lines equality is required and any mismatch fails closed. '
    'references: WAVE64_DEVICE_GATE_RUNBOOK.txt:20,39 and ROCm/clr '
    'rocclr/device/rocm/rocvirtual.cpp:889-924,898,3016')
CORRELATION_PROOF = {
    'schema': 'arm07-correlation-proof-v1',
    'basis': 'static analysis of pinned ELF bytes and disassembly; no live trace executed',
    'pinned_libamdhip64': {
        'path': '/opt/rocm-6.1.0/lib/libamdhip64.so.6.1.60100',
        'sha256': 'b1b098b501c38760b9b10255ab70ee1c86464e04a2efd85742996f1f649bfcd1',
        'bytes': 28039680,
    },
    'shader_name': {
        'format': 'ShaderName : %s',
        'format_addr': '0x3ae26f',
        'sole_xref_call': '0x357ace',
        'logger_call': '0x357af3',
        'function': '0x357630..0x3589c1',
        'source': 'rocclr/device/rocm/rocvirtual.cpp:3016',
        'argument': 'mangled kernel symbol from COMGR mangled-name map; no demangle call',
    },
    'dispatch_packet': {
        'format': 'HWq=.., Dispatch Header = .. (type=.., ...)',
        'format_addr': '0x3ae520',
        'source_lines': ['rocclr/device/rocm/rocvirtual.cpp:898',
                         'rocclr/device/rocm/rocvirtual.cpp:932',
                         'rocclr/device/rocm/rocvirtual.cpp:934'],
        'called_from_submit_path': ['0x3589e0 -> 0x357630 (ShaderName)',
                                    '0x3555f0 -> 0x35b1a0 (Dispatch Header)',
                                    '0x35c050 -> 0x35c0db -> 0x35b1a0 (Dispatch Header)'],
    },
    'demangle_evidence': {
        'comgr_table': '0x1ac5180',
        'demangle_slot': '0x170',
        'indirect_calls_through_slot': 0,
        'mangled_imports_called': ['0x178 populate_mangled_names at 0x32fee1/0x32ffa6',
                                   '0x180 get_mangled_name at 0x2a8200'],
    },
    'linkage': {
        'shared_dispatch_id_emitted': False,
        'scope': ('same synchronous submit call path and PID/TID, FIFO logger order; '
                  'one checked serial submission per probe case; all runtime launches '
                  'inside case marker intervals are covered'),
        'mismatch_policy': 'fail closed when shader and packet dispatch ids differ or only one is present',
    },
    'live_only': [
        'actual AMD_LOG_LEVEL=4 trace bytes from both pinned diagnostics on gfx906',
        'proof that live emitted symbol bytes match the pinned emitted-symbol table',
        'mapping of exactly one attributable dequant packet per case in the live capture',
    ],
}
_DEQUANT_SYMBOL_TO_ROUTE = {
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
_SUPPORT_SYMBOL_TO_ROUTE = {
    '_ZN6strata7kernels12_GLOBAL__N_120quantize_q8_1_kernelEPKfP10block_q8_1x':
        'quantize_q8_1_kernel',
}
for _t in (16, 17, 18, 21, 22, 29):
    for _n in (1, 2, 3, 4, 5, 6):
        _SUPPORT_SYMBOL_TO_ROUTE[
            f'_ZN6strata7kernels12_GLOBAL__N_117mmvq_multi_kernelILi{_t}ELi{_n}ELb0ELb1EEEvPKhmPK10block_q8_1Pfiii'
        ] = f'mmvq_multi_kernel<{_t},{_n},false,true>'
    _SUPPORT_SYMBOL_TO_ROUTE[
        f'_ZN6strata7kernels12_GLOBAL__N_117mmvq_multi_kernelILi{_t}ELi8ELb0ELb0EEEvPKhmPK10block_q8_1Pfiii'
    ] = f'mmvq_multi_kernel<{_t},8,false,false>'
_WAVE_TRAITS = (
    ('11SmallTraitsINS1_10IQ4NLBlockELi4EE', 'SmallTraits<IQ4NLBlock,4>'),
    ('11IQ4XSTraits', 'IQ4XSTraits'),
    ('9Q20Traits', 'Q20Traits'),
    ('9Q3KTraits', 'Q3KTraits'),
)
for _traits_mangled, _traits_route in _WAVE_TRAITS:
    for _n in (1, 2, 3, 4, 5, 6, 7, 8):
        _SUPPORT_SYMBOL_TO_ROUTE[
            f'_ZN6strata7kernels12_GLOBAL__N_123native_mmvq_wave_kernelINS1_{_traits_mangled}ELi{_n}ELi1ELb0EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfiiPKi'
        ] = f'native_mmvq_wave_kernel<{_traits_route},{_n},1,false>'
SYMBOL_TO_ROUTE = {**_DEQUANT_SYMBOL_TO_ROUTE, **_SUPPORT_SYMBOL_TO_ROUTE}
ROUTE_TO_EMITTED_SYMBOLS = {}
for _sym, _route in SYMBOL_TO_ROUTE.items():
    ROUTE_TO_EMITTED_SYMBOLS.setdefault(_route, set()).add(_sym)
ARM07_EMITTED_SYMBOLS = {
    'OFF': frozenset(_sym for _sym in SYMBOL_TO_ROUTE if 'pairs_kernel' not in _sym),
    'ON': frozenset(SYMBOL_TO_ROUTE),
}
HIP_Q2_EMITTED_SYMBOLS = {
    'OFF': frozenset({
        '_ZN6strata7kernels12_GLOBAL__N_119dequant_flat_kernelI6__halfEEviPKvPT_PKf'}),
    'ON': frozenset({
        '_ZN6strata7kernels12_GLOBAL__N_125dequant_flat_pairs_kernelI6__halfEEviPKvPT_PKf'}),
}
NON_DEQUANT_TOKENS = ('mmvq', 'quantize', 'copy', 'fill', 'clear', 'memset', 'blit',
                      'barrier', 'wait', 'signal', 'scratch', 'reduce', 'norm', 'rope',
                      'attention', 'attn', 'gemm', 'rocblas')


def decode_route(observed_symbol):
    if not isinstance(observed_symbol, str):
        return None
    return SYMBOL_TO_ROUTE.get(observed_symbol)


def classify_symbol(observed_symbol, decoded_route=None):
    route = decoded_route if decoded_route is not None else observed_symbol
    tokens = set(re.findall(r'[a-z]+', (route or '').lower()))
    if 'dequant' in tokens:
        basis = ('exact_symbol_to_route_table' if decoded_route is not None
                 else 'dequant_token_without_accepted_symbol_mapping')
        return 'dequant', basis
    for token in NON_DEQUANT_TOKENS:
        if token in tokens:
            return 'other_known', f'non_dequant_route_token:{token}'
    return 'unexplained', None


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


def parse_case_markers(rows, expected_ids):
    markers = []
    errors = []
    for row in rows:
        match = MARKER_RE.fullmatch(row['text'])
        if match:
            markers.append((match.group(1), match.group(2), row))
        elif row['text'].startswith('case '):
            errors.append(f'malformed_marker_line:{row["start"]}:{row["text"]}')
    expected_set = set(expected_ids)
    counts = {}
    for phase, cid, _row in markers:
        counts[(phase, cid)] = counts.get((phase, cid), 0) + 1
    for (phase, cid), count in sorted(counts.items()):
        if count > 1:
            errors.append(f'duplicate_marker:{phase}:{cid}')
    if not markers:
        errors.append('missing_all_case_markers')
    pairs = {}
    active = None
    expected_index = 0
    for phase, cid, row in markers:
        if cid not in expected_set:
            errors.append(f'unknown_marker:{phase}:{cid}')
            continue
        if phase == 'begin':
            if active is not None:
                errors.append(f'nested_marker:{cid}:inside:{active["id"]}')
                continue
            expected_id = (expected_ids[expected_index]
                           if expected_index < len(expected_ids) else None)
            if cid != expected_id:
                errors.append(f'reordered_or_mismatched_marker:begin:{cid}')
                continue
            active = {'id': cid, 'begin_row': row}
            continue
        if active is None:
            errors.append(f'unmatched_marker:end:{cid}')
            continue
        if cid != active['id']:
            errors.append(f'nested_or_mismatched_marker:end:{cid}:open:{active["id"]}')
            active = None
            continue
        expected_id = (expected_ids[expected_index]
                       if expected_index < len(expected_ids) else None)
        if cid != expected_id:
            errors.append(f'reordered_marker:end:{cid}')
            active = None
            continue
        pairs[cid] = {'id': cid, 'begin_row': active['begin_row'], 'end_row': row}
        active = None
        expected_index += 1
    if active is not None:
        errors.append(f'unclosed_marker:{active["id"]}')
    for cid in expected_ids[expected_index:]:
        errors.append(f'missing_marker:{cid}')
    if errors:
        return {}, sorted(set(errors)), markers
    return pairs, [], markers


def marker_interval(pair):
    begin = pair['begin_row']
    end = pair['end_row']
    return {
        'id': pair['id'],
        'marker_range': [begin['start'], end['end']],
        'marker_begin_range': [begin['start'], begin['end']],
        'marker_end_range': [end['start'], end['end']],
        'work_start': begin['end'],
        'work_end': end['start'],
    }


def parse_packets(rows):
    packets = []
    unattributed = []
    pairing_errors = []
    pending = {}
    for row in rows:
        prefix = _prefix(row['text'])
        message = prefix['message']
        shader = SHADER_RE.search(message)
        if shader:
            key = (prefix['pid'], prefix['tid'])
            detected = {
                'name': shader.group(1), 'row': row, 'pid': prefix['pid'],
                'tid': prefix['tid'], 'log_time_us': prefix['log_time_us'],
                'dispatch_id': _dispatch_id(message), 'shader_line': message,
                'ambiguous': False,
            }
            if prefix['pid'] is None or prefix['tid'] is None:
                detected['ambiguous'] = True
                pairing_errors.append({
                    'error': 'shader_name_without_log_prefix',
                    'byte_range': [row['start'], row['end']],
                    'observed_symbol': detected['name']})
            queue = pending.setdefault(key, [])
            queue.append(detected)
            if len(queue) > 1:
                for item in queue:
                    item['ambiguous'] = True
                pairing_errors.append({
                    'error': 'multiple_pending_shader_names',
                    'pid': prefix['pid'], 'tid': prefix['tid'],
                    'byte_ranges': [[item['row']['start'], item['row']['end']]
                                    for item in queue],
                    'observed_symbols': [item['name'] for item in queue]})
            continue
        if 'Dispatch Header =' not in message:
            continue
        packet = PACKET_RE.search(message)
        if not packet:
            entry = {
                'shader_name': None, 'observed_symbol': None, 'decoded_route': None,
                'start': row['start'], 'end': row['end'],
                'shader_start': None, 'shader_end': None, 'shader_line': None,
                'packet_line': row['text'], 'packet_start': row['start'],
                'packet_end': row['end'], 'type': None, 'grid': None,
                'workgroup': None, 'pid': prefix['pid'], 'tid': prefix['tid'],
                'log_time_us': prefix['log_time_us'],
                'dispatch_id': _dispatch_id(message), 'attributable': False,
                'link': 'unproven', 'link_reason': 'malformed_packet',
                'kernel_symbol': None, 'kernel_obj': None,
                'packet_kind': 'unexplained', 'identification_basis': None,
                'correlation_method': None, 'correlation_basis': None,
                'symbol_to_object_mapping': None,
            }
            pairing_errors.append({
                'error': 'malformed_dispatch_packet',
                'byte_range': [row['start'], row['end']],
                'pid': prefix['pid'], 'tid': prefix['tid']})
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
            entry.update({
                'observed_symbol': None, 'decoded_route': None,
                'shader_name': None, 'shader_line': None,
                'shader_start': None, 'shader_end': None,
                'start': row['start'], 'end': row['end'],
                'attributable': False, 'link': 'unproven',
                'link_reason': 'no_preceding_shader_name',
                'kernel_symbol': None, 'packet_kind': 'unexplained',
                'identification_basis': None,
                'correlation_method': None, 'correlation_basis': None,
                'symbol_to_object_mapping': None,
            })
            pairing_errors.append({
                'error': 'packet_without_preceding_shader_name',
                'byte_range': [row['start'], row['end']],
                'pid': prefix['pid'], 'tid': prefix['tid']})
            unattributed.append(entry)
            packets.append(entry)
            continue
        observed = shader_info['name']
        decoded = decode_route(observed)
        kind, ident_basis = classify_symbol(observed, decoded)
        shader_did = shader_info.get('dispatch_id')
        packet_did = entry.get('dispatch_id')
        if shader_did is None and packet_did is None:
            did_status = 'both_absent_serial_submit_context'
            did_match = True
        elif shader_did is not None and packet_did is not None and shader_did == packet_did:
            did_status = 'equal'
            did_match = True
        else:
            did_status = 'mismatch'
            did_match = False
            pairing_errors.append({
                'error': 'dispatch_id_mismatch',
                'byte_range': [shader_info['row']['start'], row['end']],
                'pid': prefix['pid'], 'tid': prefix['tid'],
                'shader_dispatch_id': shader_did,
                'packet_dispatch_id': packet_did})
        ambiguous = bool(shader_info.get('ambiguous'))
        if prefix['pid'] is None or prefix['tid'] is None:
            ambiguous = True
            pairing_errors.append({
                'error': 'packet_without_log_prefix',
                'byte_range': [row['start'], row['end']]})
        if ambiguous:
            attributable = False
            link = 'unproven'
            link_reason = 'ambiguous_or_unpaired_shader_name'
            correlation_method = None
        elif not did_match:
            attributable = False
            link = 'unproven'
            link_reason = 'dispatch_id_mismatch'
            correlation_method = None
        elif kind == 'dequant' and decoded is None:
            attributable = False
            link = 'unproven'
            link_reason = 'route_symbol_unaccepted'
            correlation_method = None
        elif decoded is None or kind == 'unexplained':
            attributable = False
            link = 'unproven'
            link_reason = 'route_symbol_unmapped'
            correlation_method = None
        else:
            attributable = True
            link = ATTRIBUTION_METHOD
            link_reason = None
            correlation_method = ATTRIBUTION_METHOD
        mapping = None
        if attributable:
            mapping = {
                'kernel_symbol': observed,
                'decoded_route': decoded,
                'kernel_obj': entry['kernel_obj'],
                'basis': ATTRIBUTION_METHOD,
                'symbol_basis': 'exact_pinned_binary_emitted_symbol_to_route',
                'reference': 'WAVE64_DEVICE_GATE_RUNBOOK.txt:20,39',
                'logger_emission_order': ('ShaderName : %s precedes the type=2 Dispatch '
                                          'Header packet in the same synchronous submit path '
                                          'and PID/TID in deterministic serial order'),
                'dispatch_id_linkage': {
                    'status': did_status,
                    'shader_dispatch_id': shader_did,
                    'packet_dispatch_id': packet_did,
                },
            }
        entry.update({
            'observed_symbol': observed,
            'decoded_route': decoded,
            'shader_name': observed,
            'shader_line': shader_info['shader_line'],
            'shader_pid': shader_info['pid'], 'shader_tid': shader_info['tid'],
            'shader_dispatch_id': shader_did,
            'shader_start': shader_info['row']['start'],
            'shader_end': shader_info['row']['end'],
            'start': shader_info['row']['start'], 'end': row['end'],
            'kernel_symbol': observed,
            'packet_kind': kind, 'identification_basis': ident_basis,
            'attributable': attributable, 'link': link, 'link_reason': link_reason,
            'correlation_method': correlation_method,
            'correlation_basis': CORRELATION_BASIS if attributable else None,
            'symbol_to_object_mapping': mapping,
        })
        if not attributable:
            unattributed.append(entry)
        packets.append(entry)
    for queue in pending.values():
        for shader_info in queue:
            pairing_errors.append({
                'error': 'unconsumed_shader_name',
                'pid': shader_info['pid'], 'tid': shader_info['tid'],
                'byte_range': [shader_info['row']['start'], shader_info['row']['end']],
                'observed_symbol': shader_info['name']})
    return packets, unattributed, pairing_errors


def packet_kind(packet):
    kind = packet.get('packet_kind')
    if kind in ('dequant', 'other_known', 'unexplained'):
        return kind
    decoded = packet.get('decoded_route')
    name = decoded or packet.get('observed_symbol') or packet.get('shader_name') or ''
    kind, _basis = classify_symbol(name, decoded)
    return kind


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
            and packet.get('decoded_route') == expected['route'])


def _pair_span(packet):
    starts = [packet['start']]
    ends = [packet['end']]
    if packet.get('shader_start') is not None:
        starts.append(packet['shader_start'])
        ends.append(packet['shader_end'])
    return min(starts), max(ends)


def interval_packets(packets, start, end):
    inside = []
    crossing = []
    for packet in packets:
        span_start, span_end = _pair_span(packet)
        if span_start >= start and span_end <= end:
            inside.append(packet)
        elif span_start < end and span_end > start:
            crossing.append(packet)
    return inside, crossing


def raw_packet_ref(capture_name, packet, marker=None):
    shader_start = packet.get('shader_start')
    packet_start = packet.get('packet_start', packet.get('start'))
    packet_end = packet.get('packet_end', packet.get('end'))
    byte_start = shader_start if shader_start is not None else packet_start
    normalized = None
    grid_raw = packet.get('grid')
    workgroup = packet.get('workgroup')
    if (isinstance(grid_raw, list) and isinstance(workgroup, list)
            and len(grid_raw) == 3 and len(workgroup) == 3
            and all(type(v) is int and v > 0 for v in grid_raw + workgroup)
            and all(g % w == 0 for g, w in zip(grid_raw, workgroup))):
        normalized = [g // w for g, w in zip(grid_raw, workgroup)]
    return {
        'capture': capture_name,
        'byte_range': [byte_start, packet_end],
        'shader_name': packet.get('shader_name'),
        'observed_symbol': packet.get('observed_symbol'),
        'decoded_route': packet.get('decoded_route'),
        'dispatch_packet': {
            'type': packet.get('type'), 'grid': grid_raw,
            'workgroup': workgroup, 'hwq': packet.get('hwq'),
            'dispatch_header': packet.get('dispatch_header'),
            'kernel_obj': packet.get('kernel_obj'),
            'kernarg_address': packet.get('kernarg_address'),
            'completion_signal': packet.get('completion_signal'),
            'private_seg_size': packet.get('private_seg_size'),
            'group_seg_size': packet.get('group_seg_size'),
        },
        'packet_line': packet.get('packet_line'),
        'shader_line': packet.get('shader_line'),
        'pid': packet.get('pid'), 'tid': packet.get('tid'),
        'hwq': packet.get('hwq'),
        'kernel_obj': packet.get('kernel_obj'),
        'kernarg_address': packet.get('kernarg_address'),
        'completion_signal': packet.get('completion_signal'),
        'dispatch_id': packet.get('dispatch_id'),
        'shader_dispatch_id': packet.get('shader_dispatch_id'),
        'link': packet.get('link'), 'link_reason': packet.get('link_reason'),
        'packet_kind': packet.get('packet_kind'),
        'identification_basis': packet.get('identification_basis'),
        'correlation_method': packet.get('correlation_method'),
        'correlation_basis': packet.get('correlation_basis'),
        'symbol_to_object_mapping': packet.get('symbol_to_object_mapping'),
        'shader_line_range': ([shader_start, packet.get('shader_end')]
                              if shader_start is not None else None),
        'packet_line_range': ([packet_start, packet_end]
                              if packet_start is not None and packet_end is not None else None),
        'normalized_grid': normalized,
        'raw_grid': grid_raw,
        'raw_workgroup': workgroup,
        'marker_id': marker.get('id') if marker else None,
        'marker_range': marker.get('marker_range') if marker else None,
        'marker_begin_range': marker.get('marker_begin_range') if marker else None,
        'marker_end_range': marker.get('marker_end_range') if marker else None,
    }


def _tool(name):
    path = shutil.which(name)
    return Path(path) if path else None


def _exact_proof_arm(arm, path, expected_sha):
    rec = {'schema': 'arm07-exact-mode-proof-arm-v1', 'arm': arm,
           'binary_path': str(path), 'binary_sha256': expected_sha,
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


def _embedded_elf_symbols(path):
    data = Path(path).read_bytes()
    symbols = set()
    elf_count = 0
    pos = 0
    while True:
        pos = data.find(b'\x7fELF', pos)
        if pos < 0:
            break
        found = pos
        pos += 4
        if found + 64 > len(data):
            continue
        if data[found + 4] != 2 or data[found + 5] != 1:
            continue
        e_type = int.from_bytes(data[found + 16:found + 18], 'little')
        e_machine = int.from_bytes(data[found + 18:found + 20], 'little')
        if e_type != 3 or e_machine != 224:
            continue
        shoff = int.from_bytes(data[found + 0x28:found + 0x30], 'little')
        shentsize = int.from_bytes(data[found + 0x3a:found + 0x3c], 'little')
        shnum = int.from_bytes(data[found + 0x3c:found + 0x3e], 'little')
        shstrndx = int.from_bytes(data[found + 0x3e:found + 0x40], 'little')
        if (shentsize != 64 or shnum == 0 or shstrndx >= shnum
                or shoff + shnum * shentsize > len(data) - found):
            continue
        secs = []
        for index in range(shnum):
            base = found + shoff + index * shentsize
            secs.append({
                'type': int.from_bytes(data[base + 4:base + 8], 'little'),
                'offset': int.from_bytes(data[base + 24:base + 32], 'little'),
                'size': int.from_bytes(data[base + 32:base + 40], 'little'),
                'link': int.from_bytes(data[base + 40:base + 44], 'little'),
                'entsize': int.from_bytes(data[base + 56:base + 64], 'little'),
            })
        parsed = False
        for section in secs:
            if section['type'] not in (2, 11):
                continue
            link = section['link']
            if link >= len(secs):
                continue
            str_off = secs[link]['offset']
            str_size = secs[link]['size']
            if found + str_off + str_size > len(data):
                continue
            str_base = found + str_off
            str_end = str_base + str_size
            ent = section['entsize'] or 24
            start = found + section['offset']
            end = start + section['size']
            if start + ent > end or end > len(data):
                continue
            parsed = True
            pos_entry = start
            while pos_entry + ent <= end:
                name_idx = int.from_bytes(data[pos_entry:pos_entry + 4], 'little')
                if name_idx:
                    s0 = str_base + name_idx
                    if s0 < str_end:
                        s1 = data.find(b'\x00', s0, str_end)
                        if s1 > s0:
                            symbols.add(data[s0:s1].decode('ascii', errors='replace'))
                pos_entry += ent
        if parsed:
            elf_count += 1
    return symbols, elf_count


def _symbol_coverage_proof(path, expected_sha, required, label):
    rec = {'binary_path': str(path), 'binary_sha256': expected_sha,
           'status': 'unproven', 'reason': None}
    try:
        P.verify_file(path, expected_sha, label)
    except P.Refusal as exc:
        rec['reason'] = f'pin_check_failed:{exc}'
        return rec
    try:
        symbols, elf_count = _embedded_elf_symbols(path)
    except OSError as exc:
        rec['reason'] = f'symbol_table_read_failed:{exc}'
        return rec
    required = sorted(required)
    missing = [sym for sym in required if sym not in symbols]
    missing_kd = [sym for sym in required if f'{sym}.kd' not in symbols]
    rec.update({
        'embedded_et_dyn_elf_count': elf_count,
        'symbol_count_in_binary': len(symbols),
        'required_symbol_count': len(required),
        'required_symbols_sha256': C.sha_bytes('\n'.join(required).encode('ascii')),
        'missing_symbols': missing[:20],
        'missing_kd_descriptors': missing_kd[:20],
        'missing_symbol_count': len(missing),
        'missing_kd_count': len(missing_kd),
    })
    if elf_count < 1:
        rec['reason'] = 'no_embedded_et_dyn_elf_parsed'
    elif missing:
        rec['reason'] = 'accepted_emitted_symbol_missing_from_embedded_symtab'
    elif missing_kd:
        rec['reason'] = 'emitted_symbol_kernel_descriptor_missing_from_embedded_symtab'
    else:
        rec['status'] = 'proved'
        rec['basis'] = ('embedded ET_DYN ELF symtab of the pinned binary contains every '
                        'required emitted mangled kernel symbol and its matching .kd descriptor')
    return rec


def _emitted_symbol_proof_arm(arm, path, expected_sha):
    iq = _symbol_coverage_proof(path, expected_sha, ARM07_EMITTED_SYMBOLS[arm],
                                f'{arm} iq_parity')
    hip_path = P.OFF_HIP_Q2 if arm == 'OFF' else P.ON_HIP_Q2
    hip_sha = P.OFF_HIP_Q2_SHA if arm == 'OFF' else P.ON_HIP_Q2_SHA
    hip = _symbol_coverage_proof(hip_path, hip_sha, HIP_Q2_EMITTED_SYMBOLS[arm],
                                 f'{arm} hip_q2_zero')
    rec = {'schema': 'arm07-emitted-symbol-proof-arm-v1', 'arm': arm}
    rec.update(iq)
    rec['scope'] = ('all reachable probe launches: dequant, quantize_q8_1_kernel, '
                    'mmvq_multi_kernel (types 16/17/18/21/22/29, ncols 1..6 and 8), '
                    'native_mmvq_wave_kernel (traits IQ4NL/IQ4XS/Q20/Q3K, ncols 1..8)')
    rec['hip_q2_zero'] = dict(
        hip, schema='arm07-emitted-symbol-proof-binary-v1',
        scope='hip_q2_zero dequant_flat kernel and .kd descriptor')
    if iq['status'] == 'proved' and hip['status'] == 'proved':
        rec['status'] = 'proved'
        rec['reason'] = None
    else:
        rec['status'] = 'unproven'
        rec['reason'] = iq['reason'] or hip['reason']
    return rec


def emitted_symbol_proof():
    arms = {}
    for arm, path, expected in (('OFF', P.OFF_IQ, P.OFF_IQ_SHA),
                                ('ON', P.ON_IQ, P.ON_IQ_SHA)):
        arms[arm] = _emitted_symbol_proof_arm(arm, path, expected)
    status = 'proved' if all(item['status'] == 'proved' for item in arms.values()) else 'unproven'
    return {'schema': 'arm07-emitted-symbol-proof-v1', 'status': status, 'arms': arms,
            'correlation_proof': CORRELATION_PROOF}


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


def _fixture_completion_status(entry, marker):
    marker_ok = bool(marker is not None and entry['ok']
                     and entry['row']['start'] >= marker['work_start']
                     and entry['row']['end'] <= marker['work_end'])
    ref = {
        'source': 'checked_probe_result_and_case_markers',
        'checked_path': 'checked_cuda_api_launch_sync_readback',
        'probe_result_ok': bool(entry['ok']),
        'marker_id': marker['id'] if marker else None,
        'marker_range': marker['marker_range'] if marker else None,
        'result_range': [entry['row']['start'], entry['row']['end']],
        'marker_result_interval_matches': marker_ok,
    }
    return ('ok' if marker_ok else 'unknown'), ref


def evaluate_case(entry, packets, arm, expected, capture_name, kind, marker=None,
                  device_id=None, exact_proof=None, fixture_completion_evidence=None):
    start = marker['work_start'] if marker else 0
    end = marker['work_end'] if marker else entry['row']['start']
    inside, crossing = interval_packets(packets, start, end)
    dequant_all = [p for p in inside if packet_kind(p) == 'dequant']
    dequant = [p for p in dequant_all if p.get('attributable') is True]
    unproven = [p for p in dequant_all if p.get('attributable') is not True]
    unproven_inside = [p for p in inside if p.get('attributable') is not True]
    unexplained = [p for p in inside if packet_kind(p) == 'unexplained']
    other = [p for p in inside if packet_kind(p) == 'other_known']
    failures = []
    inconclusive = []
    if marker is None:
        inconclusive.append('marker_interval_missing_for_case')
    if crossing:
        inconclusive.append('dispatch_crosses_case_boundary')
    if unexplained:
        inconclusive.append('unexplained_packets')
    if unproven or unproven_inside:
        inconclusive.append('dispatch_identity_unproven')
    chosen = dequant[0] if len(dequant) == 1 else None
    if len(dequant) == 0:
        if other and not dequant_all and not crossing and not unproven_inside and not unexplained:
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
    if kind == 'fixture':
        comp_status, comp_ref = _fixture_completion_status(entry, marker)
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
    normalized = None
    if chosen is not None:
        raw_grid = chosen.get('grid')
        workgroup = chosen.get('workgroup')
        if (isinstance(raw_grid, list) and isinstance(workgroup, list)
                and len(raw_grid) == 3 and len(workgroup) == 3
                and all(type(v) is int and v > 0 for v in raw_grid + workgroup)
                and all(g % w == 0 for g, w in zip(raw_grid, workgroup))):
            normalized = [g // w for g, w in zip(raw_grid, workgroup)]
    row = {
        'case_id': entry['key'],
        'route': chosen.get('decoded_route') or chosen.get('shader_name') if chosen else None,
        'block': chosen['workgroup'] if chosen else None,
        'grid': normalized,
        'status': status, 'completion': 'ok' if entry['ok'] else 'fail',
        'dequant_dispatches': len(dequant),
        'launch_status': launch_status, 'sync_status': sync_status,
        'readback_status': readback_status,
        'marker_id': marker['id'] if marker else None,
        'marker_range': marker['marker_range'] if marker else None,
        'marker_begin_range': marker['marker_begin_range'] if marker else None,
        'marker_end_range': marker['marker_end_range'] if marker else None,
        'result_range': [entry['row']['start'], entry['row']['end']],
    }
    row.update(_identity_fields(chosen, device_id))
    if chosen is not None:
        row.update({
            'shader_name': chosen.get('shader_name'),
            'observed_symbol': chosen.get('observed_symbol'),
            'decoded_route': chosen.get('decoded_route'),
            'correlation_method': chosen.get('correlation_method'),
            'correlation_basis': chosen.get('correlation_basis'),
            'identification_basis': chosen.get('identification_basis'),
            'packet_kind': chosen.get('packet_kind'),
            'shader_line_range': ([chosen.get('shader_start'), chosen.get('shader_end')]
                                  if chosen.get('shader_start') is not None else None),
            'packet_line_range': [chosen.get('packet_start'), chosen.get('packet_end')],
            'raw_grid': chosen.get('grid'), 'raw_workgroup': chosen.get('workgroup'),
            'normalized_grid': normalized,
            'hwq': chosen.get('hwq'),
            'kernarg_address': chosen.get('kernarg_address'),
            'completion_signal': chosen.get('completion_signal'),
        })
    else:
        row.update({'shader_name': None, 'observed_symbol': None, 'decoded_route': None,
                    'correlation_method': None, 'correlation_basis': None,
                    'identification_basis': None, 'packet_kind': None,
                    'shader_line_range': None, 'packet_line_range': None,
                    'raw_grid': None, 'raw_workgroup': None, 'normalized_grid': None,
                    'hwq': None, 'kernarg_address': None, 'completion_signal': None})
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
        row['raw'] = raw_packet_ref(capture_name, chosen, marker)
    else:
        row['raw'] = None
    return row, {'case_id': entry['key'], 'status': status, 'problems': problems,
                 'dequant_packets': len(dequant), 'unproven_dequant_packets':
                 [p.get('observed_symbol') or p.get('shader_name') for p in unproven],
                 'other_packets': len(other),
                 'unexplained_packets':
                 [p.get('observed_symbol') or p.get('shader_name') for p in unexplained],
                 'marker_id': marker['id'] if marker else None,
                 'marker_range': marker['marker_range'] if marker else None,
                 'result_range': [entry['row']['start'], entry['row']['end']],
                 'observed_symbol': chosen.get('observed_symbol') if chosen else None,
                 'decoded_route': chosen.get('decoded_route') if chosen else None,
                 'correlation_method': chosen.get('correlation_method') if chosen else None,
                 'correlation_basis': chosen.get('correlation_basis') if chosen else None,
                 'interval': [start, end]}


def _combine_status(failures, inconclusive):
    if failures:
        return 'fail'
    if inconclusive:
        return 'inconclusive'
    return 'pass'


def _case_key(marker_id, expected_synth):
    return marker_id if marker_id in expected_synth else f'fixture:{marker_id}'


def _packet_placement(packets, intervals):
    crossing = []
    outside = []
    for packet in packets:
        span_start, span_end = _pair_span(packet)
        if any(span_start >= iv['work_start'] and span_end <= iv['work_end']
               for iv in intervals):
            continue
        if any(span_start < iv['marker_range'][1] and span_end > iv['marker_range'][0]
               for iv in intervals):
            crossing.append(packet)
        else:
            outside.append(packet)
    return crossing, outside


def _outside_record(packet, basis):
    return {
        'observed_symbol': packet.get('observed_symbol'),
        'decoded_route': packet.get('decoded_route'),
        'shader_name': packet.get('shader_name'),
        'packet_kind': packet_kind(packet),
        'attributable': packet.get('attributable'),
        'link': packet.get('link'), 'link_reason': packet.get('link_reason'),
        'pid': packet.get('pid'), 'tid': packet.get('tid'),
        'hwq': packet.get('hwq'), 'kernel_obj': packet.get('kernel_obj'),
        'kernarg_address': packet.get('kernarg_address'),
        'completion_signal': packet.get('completion_signal'),
        'byte_range': [packet.get('start'), packet.get('end')],
        'basis': basis,
    }


def _classify_outside(outside):
    excluded = []
    bad = []
    for packet in outside:
        kind = packet_kind(packet)
        if (packet.get('attributable') is True
                and packet.get('decoded_route') is not None
                and kind == 'other_known'):
            excluded.append(_outside_record(
                packet,
                'outside_all_case_marker_intervals; exact_symbol_to_route_mapping '
                'positively identifies non-dequant kernel; excluded from case attribution'))
        else:
            bad.append(_outside_record(
                packet, f'outside_all_case_marker_intervals; not positively identified '
                        f'non-dequant ({kind})'))
    return excluded, bad


def _markers_aligned(entries_by_key, pairs, marker_ids, expected_synth):
    errors = []
    for marker_id in marker_ids:
        key = _case_key(marker_id, expected_synth)
        matches = entries_by_key.get(key, [])
        if len(matches) != 1:
            errors.append(f'missing_or_duplicate_result_for_marker:{key}')
            continue
        entry = matches[0]
        pair = pairs.get(marker_id)
        if pair is None:
            errors.append(f'missing_marker_for_result:{key}')
            continue
        work_start = pair['begin_row']['end']
        work_end = pair['end_row']['start']
        if not (entry['row']['start'] >= work_start and entry['row']['end'] <= work_end):
            errors.append(f'result_outside_marker_interval:{key}')
    return errors


def evaluate_iq_capture(raw, arm, probe_exit=None, timeout=None, signal=None,
                        device_id=None, exact_proof=None,
                        fixture_completion_evidence=None, capture_integrity=None):
    C_H, E = P.load_harness()
    rows = line_rows(raw)
    packets, unattributed, pairing_errors = parse_packets(rows)
    entries = result_entries(rows)
    expected_synth, _, expected_fixture = expected_cases(arm)
    expected_order = [f'fixture:{name}' for name in E.FIXTURE_NAMES] + list(E.CASE_IDS)
    found_order = [entry['key'] for entry in entries]
    ordering_ok = found_order == expected_order
    marker_ids = list(E.FIXTURE_NAMES) + list(E.CASE_IDS)
    pairs, marker_errors, markers = parse_case_markers(rows, marker_ids)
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
    for err in marker_errors:
        inconclusive.append(f'marker_error:{err}')
    entries_by_key = {}
    for entry in entries:
        entries_by_key.setdefault(entry['key'], []).append(entry)
    alignment_errors = []
    if not marker_errors:
        alignment_errors = _markers_aligned(entries_by_key, pairs, marker_ids,
                                            expected_synth)
        for err in alignment_errors:
            inconclusive.append(f'marker_error:{err}')
    if marker_errors or alignment_errors:
        inconclusive.append('case_marker_contract_invalid')
        status = _combine_status(failures, inconclusive)
        return {
            'capture': 'iq_parity', 'arm': arm, 'ordering_ok': ordering_ok,
            'eof_complete': bool(integrity.get('eof_complete')),
            'ordering_verified': bool(integrity.get('ordering_verified')),
            'status': status, 'problems': failures + inconclusive,
            'cases': [], 'fixtures': [], 'reports': [],
            'summary_lines': summary_lines, 'errors': errors,
            'unattributed_packets':
            [p.get('observed_symbol') or p.get('shader_name') for p in unattributed],
            'entry_order': found_order,
            'marker_errors': marker_errors,
            'alignment_errors': alignment_errors,
            'pairing_errors': pairing_errors,
            'excluded_outside_packets': [],
            'crossing_packets': [],
        }
    intervals = []
    for marker_id in marker_ids:
        interval = marker_interval(pairs[marker_id])
        interval['result_key'] = _case_key(marker_id, expected_synth)
        intervals.append(interval)
    crossing, outside = _packet_placement(packets, intervals)
    excluded_outside, outside_bad = _classify_outside(outside)
    if crossing:
        inconclusive.append('dispatch_crosses_case_boundary')
    if outside_bad:
        inconclusive.append('dequant_or_unexplained_packet_outside_case_intervals')
        for item in outside_bad:
            inconclusive.append(
                f'outside_interval_packet:{item["packet_kind"]}:'
                f'{item["observed_symbol"] or item["shader_name"]}')
    if pairing_errors:
        inconclusive.append('unattributed_or_unproven_packets')
        for err in pairing_errors:
            inconclusive.append(f'correlation_pairing_error:{err["error"]}')
    elif unattributed:
        inconclusive.append('unattributed_or_unproven_packets')
    cases = []
    fixtures = []
    reports = []
    for interval in intervals:
        key = interval['result_key']
        entry = entries_by_key[key][0]
        entry['interval_start'] = interval['work_start']
        entry['interval_end'] = interval['work_end']
        if entry['kind'] == 'fixture':
            row, report = evaluate_case(
                entry, packets, arm, expected_fixture, 'iq_parity', 'fixture',
                marker=interval, device_id=device_id, exact_proof=exact_proof)
            fixtures.append(row)
        else:
            expected = expected_synth[entry['key']]
            row, report = evaluate_case(
                entry, packets, arm, expected, 'iq_parity', 'synthetic',
                marker=interval, device_id=device_id, exact_proof=exact_proof)
            cases.append(row)
        reports.append(report)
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
        'status': status, 'problems': failures + inconclusive,
        'cases': cases, 'fixtures': fixtures, 'reports': reports,
        'summary_lines': summary_lines, 'errors': errors,
        'unattributed_packets':
        [p.get('observed_symbol') or p.get('shader_name') for p in unattributed],
        'entry_order': found_order,
        'marker_errors': marker_errors,
        'alignment_errors': alignment_errors,
        'pairing_errors': pairing_errors,
        'excluded_outside_packets': excluded_outside,
        'crossing_packets': [_outside_record(p, 'crosses_case_marker_boundary')
                             for p in crossing],
    }


def evaluate_q2zero_capture(raw, arm, probe_exit=None, timeout=None, signal=None,
                            device_id=None, capture_integrity=None):
    rows = line_rows(raw)
    packets, unattributed, pairing_errors = parse_packets(rows)
    entries = [entry for entry in result_entries(rows) if entry['kind'] == 'q2_zero']
    expected = expected_cases(arm)[1]
    integrity = capture_integrity or {}
    pairs, marker_errors, _markers = parse_case_markers(rows, ['hip_q2_zero'])
    process_failures = []
    if timeout:
        process_failures.append('probe_timed_out')
    if signal is not None:
        process_failures.append(f'probe_signal:{signal}')
    if probe_exit not in (None, 0):
        process_failures.append(f'probe_exit:{probe_exit}')
    problems = list(process_failures)
    for err in marker_errors:
        problems.append(f'marker_error:{err}')
    if len(entries) != 1 or marker_errors:
        if len(entries) != 1:
            problems.append('missing_or_duplicate_result')
        if not marker_errors and entries:
            pair = pairs.get('hip_q2_zero')
            entry = entries[0]
            if (pair is None or not (entry['row']['start'] >= pair['begin_row']['end']
                                     and entry['row']['end'] <= pair['end_row']['start'])):
                problems.append('result_outside_marker_interval:hip_q2_zero')
        if marker_errors:
            problems.append('case_marker_contract_invalid')
        return {'capture': 'hip_q2_zero', 'arm': arm,
                'status': 'fail' if process_failures else 'inconclusive',
                'ordering_ok': False, 'eof_complete': bool(integrity.get('eof_complete')),
                'ordering_verified': bool(integrity.get('ordering_verified')),
                'row': None, 'report': {'problems': problems},
                'marker_errors': marker_errors, 'pairing_errors': pairing_errors,
                'excluded_outside_packets': [], 'crossing_packets': []}
    entry = entries[0]
    pair = pairs['hip_q2_zero']
    if (entry['row']['start'] < pair['begin_row']['end']
            or entry['row']['end'] > pair['end_row']['start']):
        return {'capture': 'hip_q2_zero', 'arm': arm,
                'status': 'fail' if process_failures else 'inconclusive',
                'ordering_ok': False, 'eof_complete': bool(integrity.get('eof_complete')),
                'ordering_verified': bool(integrity.get('ordering_verified')),
                'row': None,
                'report': {'problems': problems + ['result_outside_marker_interval:hip_q2_zero',
                                                   'case_marker_contract_invalid']},
                'marker_errors': [], 'pairing_errors': pairing_errors,
                'excluded_outside_packets': [], 'crossing_packets': []}
    interval = marker_interval(pair)
    entry['interval_start'] = interval['work_start']
    entry['interval_end'] = interval['work_end']
    crossing, outside = _packet_placement(packets, [interval])
    excluded_outside, outside_bad = _classify_outside(outside)
    row, report = evaluate_case(entry, packets, arm, expected, 'hip_q2_zero', 'hip_q2_zero',
                                marker=interval, device_id=device_id)
    if entry['values'] != 1024 or entry['failures'] != 0:
        row['status'] = 'fail'
        report['problems'].append('values_or_failures_differ')
    if crossing:
        report['problems'].append('dispatch_crosses_case_boundary')
    if outside_bad:
        report['problems'].append('dequant_or_unexplained_packet_outside_case_intervals')
        for item in outside_bad:
            report['problems'].append(
                f'outside_interval_packet:{item["packet_kind"]}:'
                f'{item["observed_symbol"] or item["shader_name"]}')
    if pairing_errors:
        report['problems'].append('unattributed_or_unproven_packets')
        for err in pairing_errors:
            report['problems'].append(f'correlation_pairing_error:{err["error"]}')
    elif unattributed:
        report['problems'].append('unattributed_or_unproven_packets')
    if process_failures:
        report['problems'].extend(process_failures)
        row['status'] = 'fail'
    if capture_integrity is not None:
        if not integrity.get('eof_complete'):
            report['problems'].append('capture_eof_incomplete')
        if not integrity.get('ordering_verified'):
            report['problems'].append('capture_ordering_unverified')
    blocking = (crossing or outside_bad or pairing_errors or unattributed
                or (capture_integrity is not None
                    and not (integrity.get('eof_complete')
                             and integrity.get('ordering_verified'))))
    if blocking and row['status'] == 'pass':
        row['status'] = 'inconclusive'
    if row['status'] != 'fail' and (crossing or outside_bad or pairing_errors):
        row['status'] = 'inconclusive' if row['status'] == 'pass' else row['status']
    status = row['status']
    return {'capture': 'hip_q2_zero', 'arm': arm,
            'ordering_ok': row['raw'] is not None,
            'eof_complete': bool(integrity.get('eof_complete')),
            'ordering_verified': bool(integrity.get('ordering_verified')),
            'status': status, 'problems': report['problems'],
            'row': row, 'report': report,
            'marker_errors': marker_errors, 'pairing_errors': pairing_errors,
            'excluded_outside_packets': excluded_outside,
            'crossing_packets': [_outside_record(p, 'crosses_case_marker_boundary')
                                 for p in crossing]}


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


def _arm_dispatch(arm, caps, device, bundle_dir, run_id, exact_proof=None,
                  emitted_proof=None):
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
    emitted_arm = (emitted_proof or {}).get('arms', {}).get(arm, {})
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
    exact_ok = ((exact_proof or {}).get('status') == 'proved'
                and exact_arm.get('status') == 'proved')
    emitted_ok = ((emitted_proof or {}).get('status') == 'proved'
                  and emitted_arm.get('status') == 'proved')
    dispatch = {
        'schema': 'wave64-device-gate-dispatch-v1', 'arm': arm,
        'binary_sha256': binary,
        'status': 'pass' if (capture_clean and iq['status'] == 'pass' and q2['status'] == 'pass'
                             and exact_ok and emitted_ok) else 'fail',
        'cases_complete': cases_complete,
        'runtime': runtime_record(),
        'device': {k: device[k] for k in ('gfx', 'pinned', 'id', 'ordinals', 'visibility_env')},
        'raw_captures': raw_refs,
        'cases': iq['cases'],
        'hip_q2_zero': q2['row'],
        'fixtures': iq['fixtures'],
        'exact_mode_proof': exact_arm,
        'emitted_symbol_proof': emitted_arm,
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
                      serving_path, exact_proof=None, emitted_proof=None):
    C_H, E = P.load_harness()
    if exact_proof is None:
        exact_proof = exact_mode_proof()
    if emitted_proof is None:
        emitted_proof = emitted_symbol_proof()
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
                                 exact_proof=exact_proof, emitted_proof=emitted_proof)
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
                             and exact_proof.get('status') == 'proved'
                             and emitted_proof.get('status') == 'proved'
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
        'emitted_symbol_proof': emitted_proof.get('status'),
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
        emitted_proof = emitted_symbol_proof()
        need(emitted_proof.get('status') == 'proved', 'REFUSE_ARM07_GATE',
             f'emitted symbol proof is unproven: {emitted_proof}')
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
                                 serving_evidence, serving_path, exact_proof=exact_proof,
                                 emitted_proof=emitted_proof)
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
        'emitted_symbol_proof': emitted_symbol_proof(),
        'live_status': 'not_run',
    }
    records = C.child_dir(output_dir, 'records')
    C.write_json_owner(records / 'arm07_preflight.json', report)
    return report
