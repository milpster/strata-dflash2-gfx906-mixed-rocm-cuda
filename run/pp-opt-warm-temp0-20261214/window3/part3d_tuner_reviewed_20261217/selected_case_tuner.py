"""Window-only selected GEMM parity; no serving, launch of an engine, or table writes."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
WINDOW = HERE.parent
ROOT = WINDOW.parents[2]
TABLE = ROOT / 'tuning/gfx906-down-dense-v1.txt'
EVIDENCE = WINDOW / 'part3d_tuned_evidence_draft_20261217/part3d_evidence.py'
EVIDENCE_SHA = '5070fddd549d5ed47ea0b1f534b44e232b3c6ab3cfa252eda16d7896c27f162e'
ENGINE = WINDOW / 'candidate-pin-part3d-23c03e0ea4/rpcw-hip/strata'
ENGINE_SHA = 'ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891'
TUNER = HERE / 'selected_case_rocblas'
TUNER_SHA = '958a7927095b0068187f206a1cfa7d0d0d1f410201fbba4d256a88c90409188e'
LD_PATH = '/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib'
ROCBLAS = Path('/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1')
ROCBLAS_SHA = '2689620a99fa1ceafe7e5acbeb9e628ba6e366f64b71210a45e56143b84c9aab'
HIP = Path('/opt/rocm-6.1.0/lib/libamdhip64.so.6.1.60100')
HIP_SHA = 'b1b098b501c38760b9b10255ab70ee1c86464e04a2efd85742996f1f649bfcd1'
ATOMICS = 'STRATA_PREFILL_ATOMICS'
APPROVAL = 'PART3D_STANDALONE_WINDOW'
PROFILE_LINE = 'profile rocblas=4.1.0.cefa4a9b-dirty arch=gfx906 atomics=not_allowed'
SHA = re.compile('[0-9a-f]{64}')
RESULT = re.compile(r'relative_l2=(\S+) max_abs=(\S+) max_abs_limit=(\S+) finite=([01]) '
                    r'reference_padding_writes=(\d+) selected_padding_writes=(\d+)')


class Refused(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise Refused(code)


def pinned(path, digest, code):
    try:
        require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), code)
        raw = path.read_bytes()
        require(SHA.fullmatch(digest) and hashlib.sha256(raw).hexdigest() == digest, code)
        return raw
    except (OSError, RuntimeError) as error:
        raise Refused(code) from error


def table_evidence():
    raw = pinned(EVIDENCE, EVIDENCE_SHA, 'EVIDENCE_READER_PIN_MISMATCH')
    proof = ModuleType('pinned_part3d_evidence')
    exec(compile(raw, str(EVIDENCE), 'exec'), vars(proof))
    return proof


@dataclass(frozen=True)
class Case:
    T: int
    N: int
    K: int
    ldy: int
    bucket: int
    solution: int

    def dims(self):
        return self.T, self.N, self.K, self.ldy


def select_case(t, n, k, ldy):
    proof = table_evidence()
    try:
        buckets, rows, tuned = proof.read_table(TABLE)
        require((rows, tuned) == (115, 94), 'TABLE_PIN_MISMATCH')
    except (OSError, proof.EvidenceError) as error:
        raise Refused('TABLE_PIN_MISMATCH') from error
    require(all(type(x) is int and 0 < x <= 2147483647 for x in (t, n, k, ldy)), 'INVALID_OBSERVED_SHAPE')
    if (n, k, ldy) != proof.DOWN:
        raw = pinned(TABLE, proof.TABLE_SHA, 'TABLE_PIN_MISMATCH')
        shape = [b'f16o', *(str(x).encode() for x in (n, k, ldy))]
        require(any(line.split()[:4] == shape for line in raw.splitlines()[1:]), 'UNKNOWN_OBSERVED_SHAPE')
        raise Refused('NOT_DOWN_PROJECTION_SHAPE')
    bucket, solution = proof.nearest(buckets, t)
    require(solution is not None, 'NEAREST_ROW_IS_UNTUNED')
    return Case(t, n, k, ldy, bucket, solution)


def cases_from_engagement(path, digest):
    """Read externally reviewed probe evidence in the pinned reader's finish() format."""
    raw = pinned(path, digest, 'ENGAGEMENT_PIN_MISMATCH')
    try:
        record = json.loads(raw)
        proof = table_evidence()
        engine = record['engine']
        require(engine['exe'] == str(ENGINE) and engine['sha256'] == ENGINE_SHA
                and all(type(engine[k]) is int and engine[k] > 0 for k in ('pid', 'stat_start_ticks'))
                and record['table_sha256'] == proof.TABLE_SHA
                and record['arch'] == proof.ARCH and record['rocblas_version'] == proof.VERSION
                and record['atomics'] == 'not_allowed' and record['fallbacks'] == 0
                and type(record['tuned_launches']) is int and record['tuned_launches'] > 0
                and record['shutdown_summaries'] and SHA.fullmatch(record['log_sha256']),
                'ENGAGEMENT_NOT_QUALIFIED')
        n, k, ldy = record['shape_N_K_ldy']
        selected = []
        for pick in record['down_picks']:
            case = select_case(pick['T'], n, k, ldy)
            require((pick['bucket'], pick['solution']) == (case.bucket, case.solution), 'OBSERVED_SOLUTION_MISMATCH')
            if case not in selected:
                selected.append(case)
        require(selected, 'ENGAGEMENT_NOT_QUALIFIED')
        return selected
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, Refused):
            raise
        raise Refused('ENGAGEMENT_NOT_QUALIFIED') from error


def runtime_env(env):
    require(env.get(APPROVAL) == 'APPROVED', 'WINDOW_NOT_APPROVED')
    require(env.get(ATOMICS) == 'not_allowed', 'ATOMICS_NOT_NOT_ALLOWED')
    require(env.get('LD_LIBRARY_PATH') == LD_PATH and env.get('HSA_OVERRIDE_GFX_VERSION') == '9.0.6'
            and not any(env.get(key) for key in ('LD_PRELOAD', 'LD_AUDIT')), 'ROCBLAS_PROFILE_MISMATCH')
    pinned(ROCBLAS, ROCBLAS_SHA, 'ROCBLAS_PROFILE_MISMATCH')
    pinned(HIP, HIP_SHA, 'ROCBLAS_PROFILE_MISMATCH')
    return {key: env[key] for key in (APPROVAL, ATOMICS, 'LD_LIBRARY_PATH', 'HSA_OVERRIDE_GFX_VERSION')}


def verify_result(case, result):
    if result.returncode != 0:
        for code in ('ROCBLAS_PROFILE_MISMATCH', 'ATOMICS_NOT_NOT_ALLOWED', 'GEMM_PARITY_MISMATCH',
                     'UNTUNED_REFERENCE_REFUSED', 'SELECTED_SOLUTION_REFUSED'):
            if code in result.stderr.splitlines():
                raise Refused(code)
        raise Refused('TUNER_EXECUTION_FAILED')
    require(not result.stderr.strip(), 'UNEXPECTED_TUNER_STDERR')
    lines = result.stdout.splitlines()
    require(bool(lines) and lines[0] == PROFILE_LINE, 'ROCBLAS_PROFILE_MISMATCH')
    t, n, k, ldy = case.dims()
    prefix = f'selected T={t} N={n} K={k} ldy={ldy} ldc={2 * ldy} solution={case.solution} '
    require(len(lines) == 2 and lines[1].startswith(prefix), 'SELECTED_EXECUTION_NOT_PROVEN')
    match = RESULT.fullmatch(lines[1][len(prefix):])
    require(match is not None, 'SELECTED_EXECUTION_NOT_PROVEN')
    try:
        rel, absolute, limit = map(float, match.groups()[:3])
        finite, ref_padding, selected_padding = map(int, match.groups()[3:])
    except ValueError as error:
        raise Refused('GEMM_PARITY_MISMATCH') from error
    require(all(math.isfinite(x) for x in (rel, absolute, limit)) and 0 <= rel <= 2e-3
            and 0 <= absolute <= limit and limit > 0 and finite == 1
            and ref_padding == selected_padding == 0, 'GEMM_PARITY_MISMATCH')


def run(engagement, engagement_sha, binary_sha, receipt, env):
    runtime = runtime_env(env)
    cases = cases_from_engagement(engagement, engagement_sha)
    require(binary_sha == TUNER_SHA, 'TUNER_PIN_MISMATCH')
    pinned(TUNER, binary_sha, 'TUNER_PIN_MISMATCH')
    require(os.access(TUNER, os.X_OK), 'TUNER_PIN_MISMATCH')
    require(receipt.is_absolute() and receipt.parent.is_dir()
            and receipt.parent.resolve() == receipt.parent, 'INVALID_RECEIPT_PATH')
    try:
        output = receipt.open('x', encoding='utf-8')
    except FileExistsError as error:
        raise Refused('RECEIPT_ALREADY_EXISTS') from error
    record = {'status': 'rejected', 'engagement': {'path': str(engagement), 'sha256': engagement_sha},
              'tuner': {'path': str(TUNER), 'sha256': binary_sha},
              'rocblas': {'path': str(ROCBLAS), 'sha256': ROCBLAS_SHA},
              'hip': {'path': str(HIP), 'sha256': HIP_SHA}, 'environment': runtime, 'cases': []}
    with output:
        try:
            for case in cases:
                argv = [str(TUNER), '--selected-case', ','.join(map(str, case.dims())), str(case.solution)]
                evidence = {'selection': asdict(case), 'argv': argv}
                record['cases'].append(evidence)
                result = subprocess.run(argv, env=runtime, capture_output=True, text=True, check=False)
                evidence.update(exit_status=result.returncode, stdout=result.stdout, stderr=result.stderr)
                verify_result(case, result)
            record['status'] = 'passed'
        except (OSError, Refused) as error:
            record['refusal'] = str(error)
            raise
        finally:
            output.write(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + '\n')
            output.flush()
            os.fsync(output.fileno())
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--engagement', required=True, type=Path)
    cli.add_argument('--engagement-sha256', required=True)
    cli.add_argument('--binary-sha256', required=True)
    cli.add_argument('--receipt', required=True, type=Path)
    args = cli.parse_args()
    try:
        result = run(args.engagement, args.engagement_sha256, args.binary_sha256, args.receipt, os.environ)
    except (OSError, Refused) as error:
        print(error, file=sys.stderr)
        return 2
    print(f"Parity passed for {len(result['cases'])} observed case(s): {args.receipt}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
