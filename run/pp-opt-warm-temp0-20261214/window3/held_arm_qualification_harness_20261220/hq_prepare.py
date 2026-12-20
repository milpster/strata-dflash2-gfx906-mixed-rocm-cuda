"""Offline preparation of qualification arm authorization and restore-approval templates."""
import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import sys
import time

sys.dont_write_bytecode = True

import hq_common as C


def write_new(path, raw, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def json_raw(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')


def production_facts(args):
    if args.production_json:
        raw = Path(args.production_json).read_bytes()
        data = json.loads(raw)
    else:
        data = {}
    keys = ('generation', 'supervisor_pid', 'supervisor_start_ticks')
    if any(getattr(args, key) is not None for key in keys):
        data = {k: getattr(args, k) for k in keys}
    C.need(isinstance(data, dict) and set(data) == set(keys), 'REFUSE_PREPARE_INPUT',
           'production facts must contain exactly generation, supervisor_pid, supervisor_start_ticks')
    C.need(type(data['generation']) is int and type(data['supervisor_pid']) is int
           and isinstance(data['supervisor_start_ticks'], str) and data['supervisor_start_ticks'].isdigit(),
           'REFUSE_PREPARE_INPUT', 'production facts have invalid types')
    return data


def build_authorization(args):
    numbers = C.selected_arm_numbers(args.arms)
    qual_window = Path(args.qualification_window).resolve()
    graded_window = Path(args.graded_window).resolve()
    for label, value in (('qualification window id', args.qualification_window_id),
                         ('graded window id', args.graded_window_id)):
        C.need(re.fullmatch(r'[0-9a-f]{32}', value) is not None, 'REFUSE_PREPARE_INPUT',
               f'{label} must be 32 lowercase hex characters')
    C.need(args.qualification_window_id != args.graded_window_id, 'REFUSE_PREPARE_INPUT',
           'qualification and graded window IDs must differ')
    C.need(qual_window != graded_window, 'REFUSE_PREPARE_INPUT',
           'qualification and graded output paths must differ')
    C.need(args.qualification_opens < args.qualification_closes, 'REFUSE_PREPARE_INPUT',
           'qualification interval is empty')
    C.need(args.qualification_closes <= args.expires_unix, 'REFUSE_PREPARE_INPUT',
           'authorization expiry precedes qualification close')
    owner_uid = os.geteuid() if args.owner_uid is None else args.owner_uid
    pins = C.compute_pins(numbers, args.host, args.qualification_window_id, qual_window,
                          args.graded_window_id, graded_window, owner_uid=owner_uid)
    arms = {}
    for number in numbers:
        name = C.ARM_NAMES[number]
        record = C.record_for(number)
        path, _ = C.qual_config_for(number)
        arms[name] = {
            'release': True,
            'engine_sha256': record['engine']['sha256'],
            'bindings_sha256': C.admission.bindings_pin(name),
            'qualification_config_sha256': C.sha_file(path),
            'qualification_opens': args.qualification_opens,
            'qualification_closes': args.qualification_closes,
        }
    return {
        'schema': 'held-arm-qualification-authorization-v1',
        'host': args.host,
        'owner_uid': owner_uid,
        'arm_order': numbers,
        'window': str(graded_window),
        'window_id': args.graded_window_id,
        'qualification_window': str(qual_window),
        'qualification_window_id': args.qualification_window_id,
        'expires_unix': args.expires_unix,
        'pins': pins,
        'arms': arms,
        'release': False,
    }


def verify_qualification_admitted(args, auth, numbers, now):
    code = 'REFUSE_GRADED_RESTORE_EARLY'
    qual_out = Path(args.qualification_window).resolve()
    graded_out = Path(args.graded_window).resolve()
    result_path = qual_out / 'qualification-window-result.json'
    try:
        result, _ = C.read_owner_json(result_path)
    except C.HarnessRefusal as exc:
        raise C.HarnessRefusal(f'{code}: qualification window result missing or invalid: {exc}') from exc
    C.need(isinstance(result, dict) and result.get('errors') == []
           and result.get('restore_verified') is True,
           code, 'qualification window has errors or no verified restore')
    arms = result.get('arms')
    C.need(isinstance(arms, list) and all(number in arms for number in numbers),
           code, 'qualification window result does not cover every authorized arm')
    envelopes = {}
    for number in numbers:
        name = C.ARM_NAMES[number]
        receipt_path = graded_out / 'qualification' / f'{name}.identity.json'
        try:
            envelope, _ = C.read_owner_json(receipt_path, 131072)
        except C.HarnessRefusal as exc:
            raise C.HarnessRefusal(f'{code}: arm {name} qualification receipt missing or invalid: {exc}') from exc
        C.need(isinstance(envelope, dict) and set(envelope) == {'receipt', 'hmac_sha256'},
               code, f'arm {name} receipt envelope shape is invalid')
        entry = auth['arms'].get(name) or {}
        try:
            C.admission.check_receipt(envelope['receipt'], name, graded_out, auth['pins'],
                                      entry.get('qualification_opens'),
                                      entry.get('qualification_closes'), now)
        except C.admission.Refusal as exc:
            raise C.HarnessRefusal(f'{code}: arm {name} qualification receipt not admitted: {exc}') from exc
        envelopes[name] = envelope
    return envelopes


def sign_approval(record, secret):
    C.verify_key_commitment(secret)
    body = (json.dumps(record, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')
    proof = hmac.digest(bytes.fromhex(secret), C.window_runner.APPROVAL_DOMAIN + body, 'sha256').hex()
    return {'approval': record, 'hmac_sha256': proof}


def plan(args):
    try:
        auth = build_authorization(args)
        production = production_facts(args)
    except Exception as exc:
        return 2, f'Preparation refused: {exc}'
    lines = [
        'OFFLINE PREPARATION ONLY — no live inspection, writes outside output directory, or execution',
        f'Host: {auth["host"]}; owner UID: {os.geteuid()}',
        f'Qualification window: {auth["qualification_window_id"]} -> {auth["qualification_window"]}',
        f'Graded window: {auth["window_id"]} -> {auth["window"]}',
        f'Qualification interval: {args.qualification_opens} <= receipt time <= {args.qualification_closes}',
        f'Authorization expiry: {args.expires_unix}',
        'Arms: ' + ', '.join(sorted(auth['arms'])),
        'Pins:',
    ]
    for key in C.admission.PINS:
        lines.append(f'  {key}: {auth["pins"][key]}')
    lines += [
        f'Qualification restore template production: {production}',
        f'Output directory: {Path(args.out_dir).resolve()}',
    ]
    if args.check_key:
        try:
            C.verify_key_commitment(C.load_operator_key())
            lines.append('Operator key commitment: verified (key not printed)')
        except Exception as exc:
            return 2, f'Preparation refused: {exc}'
    else:
        lines.append('Operator key commitment: not checked (use --check-key or signing)')
    return 0, '\n'.join(lines)


def run(args):
    C.verify_frozen_packages()
    auth = build_authorization(args)
    production = production_facts(args)
    C.need(re.fullmatch(r'[0-9a-f]{32}', args.qualification_window_id) is not None, 'REFUSE_PREPARE_INPUT',
           'bad qualification window id')
    template_qual = C.restore_template(args.qualification_window_id, Path(args.qualification_window).resolve(),
                                       args.host, production, args.expires_unix, owner_uid=os.geteuid() if args.owner_uid is None else args.owner_uid)
    template_graded = C.restore_template(args.graded_window_id, Path(args.graded_window).resolve(),
                                         args.host, production, args.expires_unix, owner_uid=os.geteuid() if args.owner_uid is None else args.owner_uid)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir).resolve()
    files = {
        'arm-authorization.json': json_raw(auth),
        'qualification-restore-approval.template.json': json_raw(template_qual),
        'graded-restore-approval.template.json': json_raw(template_graded),
    }
    sign_qual = args.sign_restores or args.sign_qualification_restore
    sign_graded = args.sign_restores or args.sign_graded_restore
    if sign_graded:
        graded_envelopes = verify_qualification_admitted(args, auth, C.selected_arm_numbers(args.arms),
                                                         int(time.time()))
    if sign_qual or sign_graded:
        secret = C.load_operator_key(env_name='STRATA_WINDOW_APPROVAL_KEY_HEX')
        C.verify_key_commitment(secret)
        if sign_graded:
            try:
                for envelope in graded_envelopes.values():
                    C.admission.signature_ok(envelope, secret)
            except C.admission.Refusal as exc:
                raise C.HarnessRefusal(f'REFUSE_GRADED_RESTORE_EARLY: qualification receipt signature invalid: {exc}') from exc
        if sign_qual:
            files['qualification-restore-approval.json'] = C.canonical(sign_approval(template_qual, secret))
        if sign_graded:
            files['graded-restore-approval.json'] = C.canonical(sign_approval(template_graded, secret))
        del secret
    report = {
        'schema': 'held-arm-qualification-preparation-v1',
        'pins': auth['pins'],
        'authorization_sha256': hashlib.sha256(files['arm-authorization.json']).hexdigest(),
        'files': {name: {'sha256': C.sha_bytes(raw), 'bytes': len(raw)} for name, raw in files.items()},
        'signed_restore_approvals': bool(sign_qual or sign_graded),
        'signed_qualification_restore': bool(sign_qual),
        'signed_graded_restore': bool(sign_graded),
        'offline_only': True,
    }
    files['prepare-report.json'] = json_raw(report)
    for name, raw in files.items():
        write_new(out_dir / name, raw)
    return 0


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', default='all')
    parser.add_argument('--host', default=os.uname().nodename)
    parser.add_argument('--owner-uid', type=int)
    parser.add_argument('--qualification-window', default=str(C.DEFAULT_QUAL_WINDOW))
    parser.add_argument('--qualification-window-id', default=C.DEFAULT_QUAL_ID)
    parser.add_argument('--graded-window', default=str(C.DEFAULT_GRADED_WINDOW))
    parser.add_argument('--graded-window-id', default=C.DEFAULT_GRADED_ID)
    parser.add_argument('--qualification-opens', type=int, required=True)
    parser.add_argument('--qualification-closes', type=int, required=True)
    parser.add_argument('--expires-unix', type=int, required=True)
    parser.add_argument('--generation', type=int)
    parser.add_argument('--supervisor-pid', type=int)
    parser.add_argument('--supervisor-start-ticks')
    parser.add_argument('--production-json')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--check-key', action='store_true')
    parser.add_argument('--sign-restores', action='store_true')
    parser.add_argument('--sign-qualification-restore', action='store_true')
    parser.add_argument('--sign-graded-restore', action='store_true')
    parser.add_argument('--print-plan', action='store_true')
    parser.add_argument('--execute', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if not args.execute or args.print_plan:
        code, text = plan(args)
        print(text)
        return code
    try:
        return run(args)
    except Exception as exc:
        print(f'Preparation refused: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
