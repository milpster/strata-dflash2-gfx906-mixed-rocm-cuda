#!/usr/bin/env python3
"""diag_verdict.py - the diagnostic window's counter, built on the CORRECTED key.

Source of the key: bench/fault-va/out/residual-separating-2026-11-28/mclk-reslice-2026-11-28.md sec 6
(the proposal that replaces runbook-2026-11-28.md:155-156). That note refuted the old whole-leg
"STARVED" key: it fires on the healthy prefill, it fires on card3 by construction, and its FED
alternative can never be earned on card3. This script implements the proposal verbatim:

  A.1 Decode window = leg window minus the cold-read span. decode_start = leg_start + walls[0]
      - gen_ms/1000 (the continuation's generation belongs to decode). The read->generation gap
      (decode_start .. leg_start+walls[0]) is reported separately, never merged.
  A.2 Per card, for the DECODE slice AND the same boot's PREFILL slice: sclk level shares,
      mclk level shares, gpu_busy mean, power1 mean, n. Never a whole-leg share.
  A.3 Decode-specific idleness only when BOTH hold:
      (i)  sclk<=1 share rises >= 15 pp vs the prefill slice (each slice >= 7 samples at 1 Hz);
      (ii) it rises on BOTH cards in the same direction, OR on the larger-duty card with the
           other card's change >= 0.
      and mclk0 rises >= 10 pp on the same card. A falling mclk0 with a rising sclk<=1 is
      CLOCK-OSCILLATION, not idleness.
  A.4 Verdicts: STARVED only under A.3. FED only when sclk<=1 FALLS >= 10 pp on both cards and
      mclk0 <= the prefill slice on both. Otherwise NOT SEPARATED (shares and contrast printed).

Gates: a cold-read rate under 200 tok/s withholds the classification (SIGNATURE-BROKEN); a decode
slice under 7 samples per card withholds it (COVERAGE-LOW); a slice of 7-59 samples is classified
AND carries a caveat stating the per-sample weight. The old 60-sample whole-leg withhold is NOT the
rule: a 58k/512-gen decode slice is 24-51 samples by construction, so withholding there hid the
window's clock records instead of protecting them. The series are always printed.

Inputs (all produced by this window's own scripts):
  --samples JSONL from sep_clk_sampler.py (1 Hz, card2 + card3)
  --window  JSON from diag_leg.sh: {"start_unix","end_unix","record"}
  --record  the ab9_driver.py leg record; judge lines via bench/ab-v0210/rpcprof/records.py
            (the ledger's own parser, so TG is the ledger's number)
"""
import argparse
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path('/mnt/srcds/Strata')
sys.path.insert(0, str(ROOT / 'bench/ab-v0210/rpcprof'))
import records  # noqa: E402

LOW_LEVEL = 1
MCLK_LOW = 0
IDLE_RISE_PP = 15.0
MCLK_RISE_PP = 10.0
FED_FALL_PP = 10.0
MIN_SLICE = 7
MIN_DECODE = 60
PREFILL_FLOOR = 200.0
TG_CLEAR = 29.0
TG_BAND = (21.0, 26.0)


def level_of(active):
    """'0: 700Mhz' -> (0, 700); None when the driver reported no active level."""
    if not isinstance(active, str) or ':' not in active:
        return None
    head, _, tail = active.partition(':')
    try:
        mhz = int(tail.strip().lower().replace('mhz', '').strip())
    except ValueError:
        mhz = None
    try:
        return int(head.strip()), mhz
    except ValueError:
        return None


def level_count(raw, key='pp_dpm_sclk'):
    """Number of levels listed in the raw pp_dpm_* blob (stable within a boot)."""
    n = len([l for l in (raw or '').splitlines() if l.strip()])
    return n or None


def slice_stats(samples, card):
    sclk, mclk, powers, busy, raw_sclk = [], [], [], [], None
    for s in samples:
        d = s.get(card) or {}
        if raw_sclk is None and d.get('pp_dpm_sclk'):
            raw_sclk = d['pp_dpm_sclk']
        lv = level_of(d.get('pp_dpm_sclk_active'))
        if lv and lv[0] is not None:
            sclk.append(lv[0])
        m = level_of(d.get('pp_dpm_mclk_active'))
        if m and m[0] is not None:
            mclk.append(m[0])
        try:
            powers.append(float(d.get('hwmon:power1_input')) / 1e6)
        except (TypeError, ValueError):
            pass
        try:
            busy.append(float(d.get('gpu_busy_percent')))
        except (TypeError, ValueError):
            pass
    n_levels = level_count(raw_sclk)
    top = (n_levels - 1) if n_levels else (max(sclk) if sclk else None)

    def share(vals, pred):
        return round(sum(1 for v in vals if pred(v)) / len(vals), 3) if vals else None

    return {
        'n': len(samples),
        'n_sclk': len(sclk),
        'sclk_levels': n_levels,
        'sclk_low_share': share(sclk, lambda v: v <= LOW_LEVEL),
        'sclk_top_share': share(sclk, lambda v: top is not None and v >= top),
        'sclk_hist': {str(l): sclk.count(l) for l in sorted(set(sclk))},
        'sclk_median': statistics.median(sclk) if sclk else None,
        'mclk_low_share': share(mclk, lambda v: v <= MCLK_LOW),
        'mclk_hist': {str(l): mclk.count(l) for l in sorted(set(mclk))},
        'power_w_mean': round(statistics.mean(powers), 1) if powers else None,
        'power_w_max': round(max(powers), 1) if powers else None,
        'gpu_busy_mean': round(statistics.mean(busy), 1) if busy else None,
    }


def pp(a, b):
    """percentage-point change b - a, in pp; None when either is missing."""
    if a is None or b is None:
        return None
    return round((b - a) * 100.0, 1)


def judge(rec):
    metrics = records.leg_metrics(rec)
    rows = [r for group in metrics.values() for r in group]
    if not rows:
        return None, None, None
    cold = [r for r in rows if r['reused'] == 0]
    primary = cold[0] if cold else rows[0]
    cont = max((r['gen_tps'] for r in rows if r['reused'] > 0), default=None)
    return primary, primary['gen_tps'], primary['read_tps'], cont


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', required=True)
    ap.add_argument('--window', required=True)
    ap.add_argument('--record', required=True)
    ap.add_argument('--label', default='?')
    ap.add_argument('--json-out')
    a = ap.parse_args()

    window = json.loads(pathlib.Path(a.window).read_text())
    leg_start, leg_end = float(window['start_unix']), float(window['end_unix'])
    rec = json.loads(pathlib.Path(a.record).read_text())
    primary, tg, prefill, cont = judge(rec)
    walls = rec.get('walls') or []
    gen_ms = (primary or {}).get('gen_ms')
    if walls and gen_ms is not None:
        decode_start = leg_start + float(walls[0]) - float(gen_ms) / 1000.0
    elif walls:
        decode_start = leg_start + float(walls[0])
    else:
        decode_start = leg_start

    samples = []
    for line in pathlib.Path(a.samples).read_text().splitlines():
        try:
            s = json.loads(line)
        except json.JSONDecodeError:
            continue
        if 'unix_s' in s:
            samples.append(s)

    pre = [s for s in samples if leg_start <= float(s['unix_s']) < decode_start]
    gap = [s for s in samples
           if decode_start <= float(s['unix_s']) < (leg_start + float(walls[0]) if walls else leg_start)]
    dec = [s for s in samples if decode_start <= float(s['unix_s']) <= leg_end]

    st_pre = {c: slice_stats(pre, c) for c in ('card2', 'card3')}
    st_dec = {c: slice_stats(dec, c) for c in ('card2', 'card3')}

    out = {
        'label': a.label,
        'record': a.record,
        'decode_start_unix': round(decode_start, 1),
        'leg_start_unix': leg_start,
        'leg_end_unix': leg_end,
        'read_to_gen_gap_s': round((leg_start + float(walls[0]) - decode_start), 1) if walls else None,
        'n_prefill': len(pre), 'n_gap': len(gap), 'n_decode': len(dec),
        'tg_gen_tps': tg, 'prefill_read_tps': prefill, 'continuation_gen_tps': cont,
        'cold_request': primary, 'leg_wall_s': rec.get('wall_s'),
        'engine_sha256': rec.get('engine_sha256'),
        'mem': rec.get('mem'),
        'prefill_slice': st_pre, 'decode_slice': st_dec,
    }

    lines = [f"=== {a.label} ==="]
    lines.append(f"leg {leg_start:.0f}..{leg_end:.0f} decode_start {decode_start:.0f} "
                 f"(read->gen gap {out['read_to_gen_gap_s']} s)")
    lines.append(f"slices: prefill {len(pre)} samples | gap {len(gap)} | decode {len(dec)}")
    lines.append(f"cold judge row: {json.dumps(primary)}")
    lines.append(f"TG (cold gen) {tg} | prefill read {prefill} | continuation {cont} "
                 f"| wall {rec.get('wall_s')} s")

    # A.2 block
    for card in ('card2', 'card3'):
        p, d = st_pre[card], st_dec[card]
        lines.append(f"{card}: PRE n={p['n']} low {p['sclk_low_share']} top {p['sclk_top_share']} "
                     f"mclk0 {p['mclk_low_share']} busy {p['gpu_busy_mean']} power {p['power_w_mean']} "
                     f"| DEC n={d['n']} low {d['sclk_low_share']} top {d['sclk_top_share']} "
                     f"mclk0 {d['mclk_low_share']} busy {d['gpu_busy_mean']} power {d['power_w_mean']} "
                     f"| dlow {pp(p['sclk_low_share'], d['sclk_low_share'])} pp "
                     f"dmclk0 {pp(p['mclk_low_share'], d['mclk_low_share'])} pp")

    # gates. The corrected key (mclk-reslice sec 6, A.2) requires >= 7 samples per slice, NOT the
    # old 60-sample whole-leg rule: the decode slice of a 58k/512-gen leg is 24-51 samples by
    # construction, and withholding there is exactly how the old window lost its clock records.
    # A thin slice is reported as a caveat on the classification, never as a reason to hide it.
    thin = len(dec) < MIN_DECODE or any(st_dec[c]['n'] < MIN_DECODE for c in st_dec)
    coverage_ok = len(dec) >= MIN_SLICE and all(st_dec[c]['n'] >= MIN_SLICE for c in st_dec)
    out['coverage_ok'] = coverage_ok
    out['thin_decode_slice'] = thin
    caveat = (f" [caveat: decode slice {len(dec)} < {MIN_DECODE} samples; one sample = "
              f"{100.0 / max(len(dec), 1):.1f} pp]") if thin else ''
    if prefill is not None and prefill < PREFILL_FLOOR:
        code = 'SIGNATURE-BROKEN'
        why = f"cold-read {prefill} tok/s < {PREFILL_FLOOR}; the TG-only signature is broken"
    elif not coverage_ok:
        code = 'COVERAGE-LOW'
        why = f"decode slice {len(dec)} samples < {MIN_SLICE} per card; classification withheld"
    elif tg is None:
        code = 'NO-JUDGE-LINE'
        why = 'no judge line in the leg record'
    elif tg >= TG_CLEAR:
        code = 'FAST-BAND'
        why = f'TG {tg} >= {TG_CLEAR}: the residual is absent in this boot'
    else:
        # A.3 / A.4
        rises = {c: pp(st_pre[c]['sclk_low_share'], st_dec[c]['sclk_low_share']) for c in st_dec}
        mclk_rises = {c: pp(st_pre[c]['mclk_low_share'], st_dec[c]['mclk_low_share']) for c in st_dec}
        pre_ok = {c: st_pre[c]['n_sclk'] >= MIN_SLICE for c in st_dec}
        dec_ok = {c: st_dec[c]['n_sclk'] >= MIN_SLICE for c in st_dec}
        busy = {c: (st_dec[c]['gpu_busy_mean'] or 0) for c in st_dec}
        bigger = max(busy, key=busy.get)
        other = 'card3' if bigger == 'card2' else 'card2'
        both_same_dir = all(v is not None and v >= IDLE_RISE_PP for v in rises.values())
        one_card_rule = (rises[bigger] is not None and rises[bigger] >= IDLE_RISE_PP
                         and rises[other] is not None and rises[other] >= 0)
        same_card_mclk = (
            (mclk_rises[bigger] is not None and mclk_rises[bigger] >= MCLK_RISE_PP)
            or (both_same_dir and any(v is not None and v >= MCLK_RISE_PP
                                      for v in mclk_rises.values())))
        slices_ok = all(pre_ok[c] and dec_ok[c] for c in st_dec)
        oscillation = any((rises[c] is not None and rises[c] >= IDLE_RISE_PP
                           and mclk_rises[c] is not None and mclk_rises[c] < 0) for c in st_dec)
        idle = slices_ok and (both_same_dir or one_card_rule) and same_card_mclk

        fed = all((rises[c] is not None and rises[c] <= -FED_FALL_PP) for c in st_dec) and all(
            st_dec[c]['mclk_low_share'] is not None and st_pre[c]['mclk_low_share'] is not None
            and st_dec[c]['mclk_low_share'] <= st_pre[c]['mclk_low_share'] for c in st_dec)

        if idle:
            code = 'STARVED'
            why = (f'A.3 holds: decode sclk<=1 rises {rises} pp vs prefill (bar {IDLE_RISE_PP}), '
                   f'mclk0 {mclk_rises} pp (bar {MCLK_RISE_PP}), slices {len(pre)}/{len(dec)}')
        elif fed:
            code = 'FED'
            why = (f'A.4 FED: decode sclk<=1 falls >= {FED_FALL_PP} pp on both cards (contra-positives '
                   f'of {rises}) and mclk0 <= prefill on both')
        elif oscillation:
            # sec 6 A.3: a rising sclk<=1 with a falling mclk0 is CLOCK OSCILLATION, "not idleness".
            # The proposal's own stated return for this window is NOT SEPARATED on all arms, so the
            # oscillation is carried as the reason, not as a third positive class.
            code = 'NOT SEPARATED'
            why = (f'clock oscillation, not idleness (A.3): rising sclk<=1 with falling mclk0 - '
                   f'dlow {rises} pp / dmclk0 {mclk_rises} pp')
        else:
            in_band = TG_BAND[0] <= tg < TG_BAND[1]
            code = 'NOT SEPARATED'
            why = (f'{"" if in_band else "TG outside 21-26; "}A.3(ii) fails or slices thin: '
                   f'dlow {rises} pp, dmclk0 {mclk_rises} pp, slices {len(pre)}/{len(dec)}')
    out['verdict'] = code
    out['reason'] = why
    lines.append(f"VERDICT: {code} - {why}{caveat}")
    if a.json_out:
        pathlib.Path(a.json_out).write_text(json.dumps(out, indent=1) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
