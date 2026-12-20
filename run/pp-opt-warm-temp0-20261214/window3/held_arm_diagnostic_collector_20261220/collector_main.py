"""Command line entry point for the held-arm diagnostic collector."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True

import collector_arm06 as A6
import collector_arm07 as A7
import collector_common as C
import collector_pins as P

EXIT_PASS = 0
EXIT_REFUSED = 2
EXIT_STOPPED = 3
EXIT_FAILED = 4


def _write_status(output_dir, record):
    if output_dir is None:
        return None
    records = C.child_dir(C.ensure_output_root(output_dir), 'records')
    path = records / 'collector_run_status.json'
    C.write_json_owner(path, record)
    return str(path)


def _offline_plan(output_dir):
    output_dir = C.ensure_output_root(output_dir)
    snapshot = P.preflight_hash_snapshot()
    device = C.device_identity()
    probe_tokens = A6.probe_token_count()
    report = {
        'schema': 'held-arm-collector-plan-v1',
        'mode': 'offline_plan_no_live_action',
        'recorded_unix': int(time.time()),
        'host': os.uname().nodename,
        'owner_uid': os.geteuid(),
        'pins': snapshot,
        'device': device,
        'probe_tokens': probe_tokens,
        'arm06': {
            'status': 'not_run',
            'command': 'PYTHONDONTWRITEBYTECODE=1 python3 -B collector_main.py arm06-diagnostic --out <OUT>',
            'strict_result_without_observer': 'coverage_unobservable (fail closed)',
            'observer_requirement': 'reviewed complete per-dispatch observer artifact is not present on disk',
        },
        'arm07': {
            'status': 'not_run',
            'command': 'PYTHONDONTWRITEBYTECODE=1 python3 -B collector_main.py arm07-gate --out <BUNDLE> --run-id <FRESH_RUN_ID>',
            'run_id_pattern': A7.RUN_ID_RE.pattern,
            'result_layout': str(P.R / 'results/<RUN_ID>/{control,candidate}'),
        },
        'stop_controls': {
            'signal': 'SIGINT or SIGTERM',
            'stop_file': 'pass --stop-file PATH; presence stops before any launch boundary',
        },
        'restore_verification': (
            'PYTHONDONTWRITEBYTECODE=1 python3 -B collector_main.py restore-verify '
            '--out <OUT> [--stop-started-unix EPOCH] [--window-started-unix EPOCH]'),
    }
    path = C.child_dir(output_dir, 'records') / 'collector_plan.json'
    C.write_json_owner(path, report)
    return report, path


def _build_parser():
    parser = argparse.ArgumentParser(prog='collector_main.py')
    sub = parser.add_subparsers(dest='command', required=True)
    plan = sub.add_parser('plan')
    plan.add_argument('--out', required=True)
    a6off = sub.add_parser('arm06-offline-report')
    a6off.add_argument('--out', required=True)
    a6live = sub.add_parser('arm06-diagnostic')
    a6live.add_argument('--out', required=True)
    a6live.add_argument('--stop-file', default=None)
    a6live.add_argument('--reviewed-observer', default=None)
    a6live.add_argument('--launcher-timeout', type=int, default=900)
    a6live.add_argument('--probe-timeout', type=int, default=1800)
    a7off = sub.add_parser('arm07-offline-preflight')
    a7off.add_argument('--out', required=True)
    a7gate = sub.add_parser('arm07-gate')
    a7gate.add_argument('--out', required=True)
    a7gate.add_argument('--run-id', required=True)
    a7gate.add_argument('--stop-file', default=None)
    a7gate.add_argument('--launcher-timeout', type=int, default=900)
    a7gate.add_argument('--probe-timeout', type=int, default=1800)
    rest = sub.add_parser('restore-verify')
    rest.add_argument('--out', required=True)
    rest.add_argument('--model', default=A7.MODEL)
    rest.add_argument('--url', default='http://127.0.0.1:8009/v1/chat/completions')
    rest.add_argument('--timeout', type=int, default=180)
    rest.add_argument('--stop-started-unix', type=float, default=None)
    rest.add_argument('--window-started-unix', type=float, default=None)
    return parser


def run(argv=None):
    args = _build_parser().parse_args(argv)
    started = time.time()
    status = {'schema': 'held-arm-collector-run-status-v1', 'command': args.command,
              'started_unix': started, 'argv': list(argv) if argv is not None else sys.argv[1:]}
    output_dir = args.out
    try:
        if args.command == 'plan':
            report, path = _offline_plan(output_dir)
            status.update({'result': 'ok', 'exit': EXIT_PASS, 'plan_path': str(path),
                           'live_status': 'not_run'})
        elif args.command == 'arm06-offline-report':
            report, coverage = A6.prepare_offline_report(output_dir)
            status.update({'result': 'coverage_unobservable', 'exit': EXIT_FAILED,
                           'coverage_status': coverage, 'live_status': 'not_run'})
        elif args.command == 'arm07-offline-preflight':
            report = A7.prepare_offline_report(output_dir)
            status.update({'result': 'ok', 'exit': EXIT_PASS, 'live_status': 'not_run'})
        elif args.command == 'arm06-diagnostic':
            stop_file = Path(args.stop_file) if args.stop_file else Path(output_dir) / 'STOP'
            stop_control = C.StopControl(stop_file)
            stop_control.check()
            result = A6.run_live_probe(output_dir, stop_control,
                                       reviewed_observer=args.reviewed_observer,
                                       launcher_timeout_s=args.launcher_timeout,
                                       probe_timeout_s=args.probe_timeout)
            status.update({'result': result.get('status', 'pass'), 'exit': EXIT_PASS,
                           'live_status': 'ran', 'summary': result})
        elif args.command == 'arm07-gate':
            stop_file = Path(args.stop_file) if args.stop_file else Path(output_dir) / 'STOP'
            stop_control = C.StopControl(stop_file)
            stop_control.check()
            result = A7.run_live_gate(output_dir, args.run_id, stop_control,
                                      launcher_timeout_s=args.launcher_timeout,
                                      probe_timeout_s=args.probe_timeout)
            status.update({'result': 'pass', 'exit': EXIT_PASS, 'live_status': 'ran',
                           'bundle_dir': result['bundle_dir'],
                           'validated_digests': result['validated_digests']})
        elif args.command == 'restore-verify':
            timing, verification = C.record_restore_verification(
                output_dir, model=args.model, url=args.url, timeout_s=args.timeout,
                stop_started_unix=args.stop_started_unix,
                window_started_unix=args.window_started_unix)
            status.update({'result': 'ok', 'exit': EXIT_PASS, 'live_status': 'ran',
                           'restore_timing': timing,
                           'verification_path': timing['verification_path'],
                           'verification_sha256': timing['verification_sha256'],
                           'response_sha256': verification.get('response_sha256')})
        else:
            raise C.Refusal(f'REFUSE_USAGE: unknown command {args.command}')
    except C.StopRequested as exc:
        status.update({'result': 'stopped', 'exit': EXIT_STOPPED, 'detail': str(exc)})
    except A6.CoverageUnobservable as exc:
        status.update({'result': 'coverage_unobservable', 'exit': EXIT_FAILED, 'detail': str(exc)})
    except A7.GateFailure as exc:
        status.update({'result': 'gate_failed', 'exit': EXIT_FAILED, 'detail': str(exc)})
    except C.Refusal as exc:
        status.update({'result': 'refused', 'exit': EXIT_REFUSED, 'detail': str(exc)})
    except Exception as exc:
        status.update({'result': 'error', 'exit': EXIT_REFUSED,
                       'detail': f'{type(exc).__name__}: {exc}'})
    status['finished_unix'] = time.time()
    try:
        status_path = _write_status(output_dir, status)
        if status_path:
            status['status_path'] = status_path
    except Exception as exc:
        status['status_write_error'] = str(exc)
    print(json.dumps(status, sort_keys=True, indent=2))
    return status.get('exit', EXIT_REFUSED)


if __name__ == '__main__':
    raise SystemExit(run())
