"""Leg-only adapter to the exact archived fastest speed runner; no lifecycle calls."""
import json
import time
from pathlib import Path

LEG_NAMES = ('warmup', 'warm_repeat_1', 'warm_repeat_2', 'warm_repeat_3', 'warm_repeat_4')
ARCHIVED_ARGS = ('--drafting', 'on', '--lost-reruns', '0', '--variants', 'fastest_looped_speed', 'run')


def write_json(path, value):
    tmp = path.with_name(path.name + '.new')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2)
        f.write('\n')
    tmp.replace(path)


def claim_leg(name, attempted, body):
    if name not in LEG_NAMES or name in attempted:
        raise RuntimeError('REFUSE_LEG_REPEAT: at most one POST per named warm leg')
    if type(body.get('temperature')) is not float or body['temperature'] != 1.0:
        raise RuntimeError('REFUSE_LEG_TEMPERATURE: warm speed request must be T=1.0')
    attempted.add(name)


def drive_legs(archive, output, before_leg, grade_one, attempted, select, health):
    rows = []
    try:
        for index, name in enumerate(LEG_NAMES):
            before_leg()
            select(name)
            archive.LEG_NAMES = (name,)
            batch = archive.run_legs(output, archive.FASTEST_ARM if index == 0 else None)
            if len(batch) != 1 or batch[0].get('leg') != name or name not in attempted:
                raise RuntimeError('REFUSE_LEG_RECORD: expected one corresponding named attempt and record')
            grade_one(name)
            rows.extend(batch)
            if index + 1 < len(LEG_NAMES):
                ok, why = health(180)
                if not ok:
                    raise RuntimeError(f'health lost between legs: {why}')
                time.sleep(10)
    finally:
        archive.LEG_NAMES = LEG_NAMES
    if tuple(row['leg'] for row in rows) != LEG_NAMES or attempted != set(LEG_NAMES):
        raise RuntimeError('REFUSE_LEG_SET: all five warm legs required in order')
    return rows


def bind(archived, arm, output, identity, check, wire, health):
    """Send exactly one already-booted arm's five archived legs, never reboot or retry."""
    r = archived
    if (r.LEG_NAMES != LEG_NAMES or r.FASTEST_ARM != ARCHIVED_ARGS[5]
            or r.BOUNDARY_CAPTURE or r.STEP2_SEQUENCE):
        raise RuntimeError('archived leg operation does not match the pinned speed regime')
    r.newest_server_log = lambda: Path(identity['state']['engine_log'])
    r.wait_health = health
    before_pin = r.pin_scan(output / 'logs/engine.log', variant=r.FASTEST_ARM)
    startup_problems, startup = r.fastest_arm_startup_gates(output, identity['started_lines'])
    startup_problems += r.draft_on_arg_gates(identity['started_lines'], r.FASTEST_ARM)
    identity.update(pin_scan=before_pin, speed_startup_gates=startup,
                    startup_problems=startup_problems, child_env_capture_ok=True)
    write_json(output / 'records/boot_identity.json', identity)
    if startup_problems or before_pin['pin_failed'] or before_pin['refusal_lines']:
        raise RuntimeError(f'archived startup gates refused: {startup_problems or before_pin}')
    pid = identity['state']['engine_pid']
    start = str(identity['state']['engine_start'])
    current = None
    attempted = set()
    deadline_error = None
    dispatch_error = None
    eos, gates, waived, bad = {}, {}, [], []

    def bound_pid():
        try:
            check(pid, start)
        except Exception:
            return None
        return pid

    def before_leg():
        nonlocal deadline_error
        try:
            check(pid, start, entering=True)
        except Exception as exc:
            deadline_error = exc
            raise
        return False

    def post(body):
        nonlocal dispatch_error
        try:
            # The archived function already started MemSampler. Return a failed response
            # rather than throw across it so its sampler is stopped and evidence is written.
            check(pid, start, entering=True)
        except Exception as exc:
            return None, '', str(exc), 0
        try:
            claim_leg(current, attempted, body)
        except RuntimeError as exc:
            dispatch_error = str(exc)
            return None, '', dispatch_error, 0
        result = wire(body)
        if result[0] is None and str(result[2]).startswith('REFUSE_'):
            dispatch_error = result[2]
        return result

    def grade_one(name, enforce=True):
        path = output / f'records/leg_{name}.json'
        row = json.loads(path.read_text())
        evidence = gates[name] = r.leg_evidence(row, output)
        eos[name] = r.early_natural_eos_proof(row, output)
        failed = {key for key, ok in evidence.items() if not ok}
        if eos[name]['ok'] and failed and failed <= set(r.DRAFT_POSITIVE_GATES):
            waived.append(name)
            failed.clear()
        bad.extend(f'{name}:{key}' for key in sorted(failed))
        if not eos[name]['ok']:
            bad.append(f'{name}:natural_eos_not_proven')
        peaks = row.get('mem_peaks') or {}
        if (peaks.get('error') or peaks.get('mem_peak_rss_reset_ok') is not True
                or any(peaks.get(key) is None for key in r.MEM_PEAK_KEYS)
                or not peaks.get('max_vram_mib')
                or (peaks.get('bound') or {}).get('pid') != pid
                or str((peaks.get('bound') or {}).get('stat_start_ticks')) != start):
            bad.append(f'{name}:incomplete_request_bound_memory_peaks')
        if bad and enforce:
            raise RuntimeError(f'archived leg evidence refused: {bad}')

    def set_current(name):
        nonlocal current
        current = name

    # The archival recorder's scratch cleanup is not part of this window. Preserve evidence.
    r.cleanup_sess = lambda _: None
    r.engine_pid, r.stop_requested, r.post_chat_body = bound_pid, before_leg, post
    try:
        rows = drive_legs(r, output, before_leg, grade_one, attempted, set_current, health)
        verdict = r.judge(rows, output)
        if not verdict['one_engine_process_all_legs']['pass'] or verdict['evidence_missing_legs']:
            bad.append('missing legs or engine changed')
        peak_by_leg = {row['leg']: row['mem_peaks'] for row in rows}
        for row in verdict['repeat_leg_grading']['legs']:
            row['mem_peaks'] = peak_by_leg.get(row['leg'])
        best = verdict['repeat_leg_grading']['best_new_leg']
        if best:
            best['mem_peaks'] = peak_by_leg[best['leg']]
    except Exception as exc:
        if dispatch_error:
            raise RuntimeError(dispatch_error) from exc
        raise
    finally:
        # Grade only measured rows, even if the archived recorder raised after writing one.
        for name in LEG_NAMES:
            if name not in gates and (output / f'records/leg_{name}.json').exists():
                grade_one(name, enforce=False)
        after_pin = r.pin_scan(output / 'logs/engine.log', variant=r.FASTEST_ARM)
        write_json(output / 'records/pin_scan_after.json', after_pin)
        pin_variant = r.FASTEST_ARM if arm.env.get('STRATA_PREFILL_ATOMICS') is None else None
        pin_gates = r.pin_evidence_gates(before_pin, after_pin, variant=pin_variant, identity=identity)
        bad.extend(f'pin:{key}' for key, ok in pin_gates.items() if not ok)
        write_json(output / 'records/evidence.json', {
            'leg_gates': gates, 'early_natural_eos': eos, 'pin_gates': pin_gates,
            'draft_gates_waived_for_early_eos': waived, 'bad': bad,
            'limitations': r.EVIDENCE_LIMITATIONS, 'deadline_or_cancel': str(deadline_error or ''),
        })
    write_json(output / 'ladder_verdict.json', {
        'verdict': verdict, 'early_natural_eos': eos, 'draft_gates_waived_for_early_eos': waived,
        'aggregate_rate_memory_by_leg': peak_by_leg, 'bad': bad,
    })
    if bad:
        raise RuntimeError(f'arm evidence refused: {bad}')
