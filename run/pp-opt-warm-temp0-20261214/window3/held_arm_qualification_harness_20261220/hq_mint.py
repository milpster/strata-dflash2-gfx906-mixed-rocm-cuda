"""Offline-controlled minting of qualification receipt envelopes after human evidence review.

Verifies frozen bindings, authorization, review attestation, semantic evidence and the operator
key commitment before writing any signed receipt. Refuses on any missing or unreviewed evidence.
"""
import argparse
import hmac
import json
import os
from pathlib import Path
import stat
import sys
import time

sys.dont_write_bytecode = True

import hq_common as C
import hq_evidence as E
import hq_qualify as Q

admission = C.admission
wr = C.window_runner


def need_m(ok, code, detail):
    if not ok:
        raise C.HarnessRefusal(f'{code}: {detail}')


def read_record_file(path, code, limit=4 * 1024 * 1024):
    path = Path(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            need_m(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o022,
                   code, f'not an owner-controlled regular file: {path}')
            raw = stream.read(limit + 1)
    except OSError as exc:
        raise C.HarnessRefusal(f'{code}: cannot read {path}: {exc}') from exc
    need_m(len(raw) <= limit, code, f'file too large: {path}')
    return raw


def find_observation(qual_out, number):
    name = C.ARM_NAMES[number]
    matches = []
    for entry in sorted(Path(qual_out).iterdir()):
        try:
            info = entry.lstat()
        except OSError:
            continue
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
            continue
        if not entry.name.endswith('-' + name):
            continue
        record = entry / 'records/qualification-observation.json'
        if record.is_file() and not record.is_symlink():
            matches.append(record)
    need_m(len(matches) == 1, 'REFUSE_OBSERVATION',
           f'expected exactly one qualification observation for {name}, found {len(matches)}')
    return matches[0]


def load_observation(path, number):
    code = 'REFUSE_OBSERVATION'
    raw = read_record_file(path, code)
    try:
        obs = json.loads(raw)
    except ValueError as exc:
        raise C.HarnessRefusal(f'{code}: invalid observation JSON {path}: {exc}') from exc
    need_m(isinstance(obs, dict) and obs.get('number') == number and obs.get('arm') == C.ARM_NAMES[number],
           code, f'observation names another arm: {path}')
    return obs, raw


def check_review(review_path, number, observation_sha):
    code = 'REFUSE_REVIEW_MISSING'
    try:
        review, _ = C.read_owner_json(review_path, 131072)
    except C.HarnessRefusal as exc:
        raise C.HarnessRefusal(f'{code}: {exc}') from exc
    need_m(isinstance(review, dict) and review.get('schema') == 'held-arm-qualification-review-v1'
           and isinstance(review.get('reviewer'), str) and review['reviewer'].strip(),
           code, 'review attestation schema or reviewer missing')
    rows = review.get('reviewed_observations')
    need_m(isinstance(rows, dict), code, 'review attestation has no reviewed observations map')
    name = C.ARM_NAMES[number]
    allowed = set(C.ARM_NAMES.values())
    need_m(all(key in allowed for key in rows), code,
           'review attestation names an unknown or non-arm observation')
    need_m(rows.get(name) == observation_sha, code,
           f'arm {name} observation is missing from the review attestation or digest differs')


def check_observation_interval(obs, entry, now):
    code = 'REFUSE_QUALIFICATION_STALE'
    started, finished = obs.get('started'), obs.get('finished')
    opens, closes = entry.get('qualification_opens'), entry.get('qualification_closes')
    need_m(type(started) is int and type(finished) is int and type(opens) is int and type(closes) is int,
           code, 'observation or authorization interval is not integral')
    need_m(opens <= started < finished <= now <= closes, code,
           'observation interval is outside the authorized qualification interval')
    drain = obs.get('drain') or {}
    quiet_from, quiet_until = drain.get('quiet_from'), drain.get('quiet_until')
    need_m(type(quiet_from) is int and type(quiet_until) is int
           and finished <= quiet_from <= quiet_until <= now
           and quiet_until - quiet_from >= admission.MIN_QUIET, code,
           'drain interval is incomplete or short')


def build_receipt(number, obs, checked, auth, graded_out, entry, now):
    name = C.ARM_NAMES[number]
    record = C.record_for(number)
    receipt = {
        'live_evidence': True,
        'release': False,
        'arm': name,
        'role': 'qualification',
        'created_for_role': 'qualification',
        'bindings_sha256': admission.bindings_pin(name),
        'window': str(graded_out),
        'pins': auth['pins'],
        'started': obs['started'],
        'finished': obs['finished'],
        'generation': 1,
        'hashes': {'config': admission.ROLE_CONFIG_SHA[(name, 'qualification')],
                   'engine': admission.ENGINE[name][0],
                   'helper': admission.HELPER_SHA,
                   'server': admission.SERVER_SHA},
        'processes': checked['processes'],
        'logs': checked['logs'],
        'receipt_path': record['roles']['qualification']['planned_outputs']['receipt'],
        'proof': checked['proof'],
        'drain': checked['drain'],
    }
    if number in admission.ENGAGEMENT_ARMS:
        witness = checked.get('witness')
        need_m(isinstance(witness, dict), 'REFUSE_ENGAGEMENT_WITNESS',
               f'arm {number} has no reviewed engagement witness')
        receipt[admission.ENGAGEMENT_FIELD] = witness
    try:
        admission.check_receipt(receipt, name, graded_out, auth['pins'],
                                entry['qualification_opens'], entry['qualification_closes'], now)
    except admission.Refusal as exc:
        raise C.HarnessRefusal(f'REFUSE_MINT_RECEIPT: {exc}') from exc
    return receipt


def prepare_graded_output(graded_out, execute):
    if wr.absent(graded_out):
        if not execute:
            return graded_out / 'qualification', False
        graded_out.mkdir(mode=0o700)
        os.chmod(graded_out, 0o700)
    else:
        need_m(wr.fresh_out(graded_out), 'REFUSE_MINT_OUTPUT',
               f'graded output is not absent or a valid receipt-seeded window directory: {graded_out}')
        info = graded_out.lstat()
        need_m(stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)
               and stat.S_IMODE(info.st_mode) == 0o700,
               'REFUSE_MINT_OUTPUT', 'graded output must be a real 0700 directory')
    qualification = graded_out / 'qualification'
    if qualification.is_dir() and not qualification.is_symlink():
        info = qualification.lstat()
        need_m(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700,
               'REFUSE_MINT_OUTPUT', 'qualification directory must be real and 0700')
    else:
        if not execute:
            return qualification, False
        qualification.mkdir(mode=0o700)
        os.chmod(qualification, 0o700)
    return qualification, True


def write_envelope(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def write_envelope_atomic(target, raw):
    target = Path(target)
    temp = target.parent / f'.{target.name}.tmp-{os.getpid()}'
    need_m(wr.absent(temp) and wr.absent(target), 'REFUSE_MINT_OUTPUT',
           f'receipt target or temp already exists: {target}')
    write_envelope(temp, raw)
    try:
        os.link(temp, target)
    finally:
        try:
            temp.unlink()
        except OSError:
            pass


def prepare_mint(number, auth, qual_out, graded_out, review_path, key, secret, commitment, now):
    name = C.ARM_NAMES[number]
    entry = auth['arms'].get(name)
    need_m(isinstance(entry, dict) and entry.get('release') is True,
           'REFUSE_RELEASE_NOT_AUTHORIZED', f'authorization does not release {name}')
    obs_path = find_observation(qual_out, number)
    obs, obs_raw = load_observation(obs_path, number)
    check_review(review_path, number, C.sha_bytes(obs_raw))
    checked = E.verify_observation(obs, qual_out, number)
    need_m(checked.get('number') == number and checked.get('arm') == name,
           'REFUSE_OBSERVATION', 'verified observation names another arm')
    need_m(checked.get('identity_sha256'), 'REFUSE_OBSERVATION', 'verified identity digest missing')
    check_observation_interval(obs, entry, now)
    receipt = build_receipt(number, obs, checked, auth, graded_out, entry, now)
    sig = hmac.digest(key, admission.QUALIFICATION_DOMAIN + admission.canonical(receipt), 'sha256').hex()
    envelope = {'receipt': receipt, 'hmac_sha256': sig}
    raw = C.canonical(envelope)
    try:
        admission.check_authorization(auth, name, graded_out, now)
        admission.signature_ok(envelope, secret, str(commitment) if commitment else None)
        admission.check_receipt(receipt, name, graded_out, auth['pins'],
                                entry['qualification_opens'], entry['qualification_closes'], now)
    except admission.Refusal as exc:
        raise C.HarnessRefusal(f'REFUSE_MINT_RECEIPT: {exc}') from exc
    return {'number': number, 'name': name, 'receipt': receipt, 'envelope': envelope, 'raw': raw,
            'obs_raw': obs_raw,
            'target': graded_out / 'qualification' / f'{name}.identity.json'}


def commit_mint(prepared, auth, secret, commitment, now, state):
    target = prepared['target']
    need_m(wr.absent(target), 'REFUSE_MINT_OUTPUT', f'receipt already exists: {target}')
    write_envelope_atomic(target, prepared['raw'])
    state['written'].append(target)
    try:
        admission.admit(prepared['name'], target.parents[1], auth, secret, now,
                        commitment_path=str(commitment) if commitment else None)
    except admission.Refusal as exc:
        try:
            target.unlink()
        except OSError:
            pass
        state['written'].remove(target)
        raise C.HarnessRefusal(f'REFUSE_MINT_RECEIPT: {exc}') from exc
    need_m(wr.fresh_out(target.parents[1]), 'REFUSE_MINT_OUTPUT',
           'graded output is no longer in the accepted receipt-seeded shape')
    return {'arm': prepared['name'], 'receipt_sha256': C.sha_bytes(prepared['raw']),
            'bytes': len(prepared['raw']),
            'observation_sha256': C.sha_bytes(prepared['obs_raw']),
            'target': str(target)}


def cleanup_graded_output(state):
    if state['written']:
        return
    for path in reversed(state['created']):
        try:
            path.rmdir()
        except OSError:
            pass


def run(args):
    C.verify_frozen_packages()
    qual_out = Path(args.qualification_out).resolve()
    graded_out = Path(args.graded_out).resolve()
    now = args.now if args.now is not None else int(time.time())
    auth = Q.read_authorization(args.arm_authorization)
    order = auth.get('arm_order')
    need_m(isinstance(order, list) and order and len(set(order)) == len(order)
           and all(item in C.ROLES for item in order),
           'REFUSE_RELEASE_NOT_AUTHORIZED', 'authorization arm order is invalid')
    Q.check_authorization(auth, os.uname().nodename, qual_out, graded_out, order, now)
    selected = list(order) if args.arms in (None, '', 'all') else C.selected_arm_numbers(args.arms)
    need_m(all(number in order for number in selected), 'REFUSE_RELEASE_NOT_AUTHORIZED',
           'requested arm is not authorized')
    commitment_path = Path(args.commitment).resolve() if args.commitment else None
    default_commitment = C.COMMITMENT.resolve()
    if commitment_path is not None and commitment_path != default_commitment:
        need_m(args.test_only_commitment, 'REFUSE_QUALIFICATION_UNSIGNED',
               '--commitment override is restricted to explicit --test-only-commitment test runs')
    secret = C.load_operator_key(key_file=Path(args.key_file))
    C.verify_key_commitment(secret, commitment_path)
    key = bytes.fromhex(secret)
    prepared = [prepare_mint(number, auth, qual_out, graded_out, args.review_attestation,
                             key, secret, commitment_path, now) for number in selected]
    if not args.execute:
        prepare_graded_output(graded_out, False)
        for item in prepared:
            print(f"{item['name']} receipt_sha256={C.sha_bytes(item['raw'])} "
                  f"bytes={len(item['raw'])} target={item['target']}")
        print('MINT PLAN ONLY — no files written')
        return 0
    state = {'written': [], 'created': []}
    existed_root = graded_out.exists()
    existed_qual = (graded_out / 'qualification').exists()
    try:
        prepare_graded_output(graded_out, True)
        if not existed_root:
            state['created'].append(graded_out)
            state['created'].append(graded_out / 'qualification')
        elif not existed_qual:
            state['created'].append(graded_out / 'qualification')
        results = [commit_mint(item, auth, secret, commitment_path, now, state) for item in prepared]
    except Exception:
        cleanup_graded_output(state)
        raise
    for row in results:
        print(f"{row['arm']} receipt_sha256={row['receipt_sha256']} bytes={row['bytes']} target={row['target']}")
    print('MINT EXECUTED')
    return 0


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', default='all')
    parser.add_argument('--qualification-out', default=str(C.DEFAULT_QUAL_WINDOW))
    parser.add_argument('--graded-out', default=str(C.DEFAULT_GRADED_WINDOW))
    parser.add_argument('--arm-authorization', type=Path, required=True)
    parser.add_argument('--review-attestation', type=Path, required=True)
    parser.add_argument('--key-file', default=str(C.KEY_FILE))
    parser.add_argument('--commitment', type=Path, default=None)
    parser.add_argument('--test-only-commitment', action='store_true')
    parser.add_argument('--now', type=int)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--execute', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    try:
        if args.plan or not args.execute:
            args.execute = False
            return run(args)
        return run(args)
    except Exception as exc:
        print(f'Minting refused: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
