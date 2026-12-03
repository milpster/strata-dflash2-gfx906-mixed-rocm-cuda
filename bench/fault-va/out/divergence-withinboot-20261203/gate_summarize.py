#!/usr/bin/env python3
"""gate_summarize.py - the gate table for the B0/F1/F2 window, from the six leg records.

The reading rule is the oracle's (oracle-review-window-result-2026-12-03.md section 5), quoted
so the verdict cannot drift from it:
  "F1 passes the gate only if gen_tps >= B0 + 2.0% **and** sha == B0's; F2 cannot pass it and
   is the cost bound."

What it prints
  1. one row per leg: gen_tps, ttft, sha, and the four memory fields beside the rate;
  2. per arm, the two legs' sha equality - request 0 (the cold prefill, the comparable request)
     and request 1 (the warm send: the within-arm warm-warm byte equality the oracle predicts);
  3. the gate verdict against B0, and F2's cost as the bound.

It re-reads nothing from the engine and starts nothing: gate_leg_metrics.py does the reading
from each leg's record and its own log slice, and this file only aggregates.

usage: gate_summarize.py --record A.json --record B.json ... [--gate-pct 2.0] [--json]
Arm labels are the records' own "arm" values, "<ARM>-L<k>" (B0-L1, B0-L2, F1-L1, ...).
Exit 0 when the table is complete, 3 when a leg is missing a required field (the verdict is
then printed as INCOMPLETE, never guessed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_leg_metrics import leg_metrics  # noqa: E402


def arm_of(label: str) -> str:
    """B0-L1 -> B0. A label without -L<k> is its own arm (a single-leg arm is still readable)."""
    head, sep, tail = label.rpartition("-L")
    return head if sep and tail.isdigit() else label


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def pct(a, b):
    """a relative to b, in percent."""
    if a is None or not b:
        return None
    return 100.0 * (a - b) / b


def fmt(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def fmt_delta(v, nd=2):
    """A relative change always carries its sign: '-1.22%' and '+3.03%' read unambiguously."""
    return "-" if v is None else f"{v:+.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="append", required=True,
                    help="a leg record; repeat once per leg (six for the gate window)")
    ap.add_argument("--gate-pct", type=float, default=2.0,
                    help="the speed clause: gen_tps >= B0 * (1 + gate_pct/100). Default 2.0.")
    ap.add_argument("--baseline-arm", default="B0")
    ap.add_argument("--candidate-arm", default="F1")
    ap.add_argument("--bound-arm", default="F2")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    legs = [leg_metrics(p) for p in a.record]
    for leg in legs:
        # the label is what the record says (B0-L1 in the gate window); a record that carries
        # only an arm name (the historical castagna legs) keeps that name plus its own leg, so
        # two rows are never printed identically.
        raw = leg["arm"] or "?"
        leg["arm_label"] = raw if arm_of(raw) != raw else f"{raw}/{leg['leg'] or '?'}"
        leg["arm"] = arm_of(raw)

    arms: dict = {}
    for leg in legs:
        arms.setdefault(leg["arm"], []).append(leg)
    for arm in arms:
        arms[arm].sort(key=lambda x: x["leg"])

    complete = all(not leg["missing"] for leg in legs)
    base = arms.get(a.baseline_arm, [])
    base_tps = mean([x["gen_tps"] for x in base])
    base_shas = {x["req0_sha256"] for x in base}

    # --- the table -----------------------------------------------------------------------
    print("## per-leg numbers (request 0 = the leg's cold prefill, the comparable request)")
    hdr = (f"{'leg':10} {'gen_tps':>8} {'ttft_s':>9} {'sha256':16} {'rss_MiB':>8} "
           f"{'avail_MiB':>10} {'swap_MiB':>9} {'vram_MiB (per card)':>24}")
    print(hdr)
    print("-" * len(hdr))
    for leg in sorted(legs, key=lambda x: (x["arm"], x["leg"] or "")):
        mem = leg["mem"]
        vram = " ".join(f"{k}={v}" for k, v in sorted((mem.get("max_vram_mib") or {}).items()))
        print(f"{leg['arm_label']:10} {fmt(leg['gen_tps']):>8} {fmt(leg['ttft_s'], 1):>9} "
              f"{(leg['sha256'] or '-')[:16]:16} {str(mem['max_rss_mib']):>8} "
              f"{str(mem['min_avail_mib']):>10} {str(mem['max_swap_used_mib']):>9} {vram:>24}")
        if leg["missing"]:
            print(f"           MISSING: {', '.join(leg['missing'])}")

    # --- per-arm repeat equality ---------------------------------------------------------
    print("\n## within-arm repeat equality (two legs per arm; reproducibility is a measurement)")
    eq = {}
    for arm in sorted(arms):
        ls = arms[arm]
        cold = [x["req0_sha256"] for x in ls]
        warm = [x["req1_sha256"] for x in ls]
        cold_eq = len(set(cold)) == 1 and None not in cold and len(cold) > 1
        warm_eq = len(set(warm)) == 1 and None not in warm and len(warm) > 1
        eq[arm] = {"cold_equal": cold_eq, "warm_equal": warm_eq, "legs": len(ls)}
        print(f"{arm:4} legs {len(ls)}: request-0 sha {'EQUAL' if cold_eq else 'DIFFERS'} "
              f"({' == '.join(s[:12] for s in cold)}) | request-1 (warm-warm) sha "
              f"{'EQUAL' if warm_eq else 'DIFFERS'} ({' == '.join(s[:12] for s in warm)})")

    # --- the gate ------------------------------------------------------------------------
    print(f"\n## gate (speed clause gen_tps >= {a.baseline_arm} + {a.gate_pct:.1f}%, sha clause == {a.baseline_arm})")
    verdict = {}
    for arm in sorted(arms):
        tps = mean([x["gen_tps"] for x in arms[arm]])
        d = pct(tps, base_tps)
        sha_ok = all(x["req0_sha256"] in base_shas for x in arms[arm]) if base_shas else False
        print(f"{arm:4} gen_tps mean {fmt(tps)} ({fmt_delta(d)}% vs {a.baseline_arm} {fmt(base_tps)}) "
              f"sha {'== ' + a.baseline_arm if sha_ok else '!= ' + a.baseline_arm}")
        verdict[arm] = {"gen_tps_mean": tps, "delta_pct": d, "sha_equal_to_baseline": sha_ok}

    cand = verdict.get(a.candidate_arm)
    bound = verdict.get(a.bound_arm)
    incomplete = True
    if not complete:
        print("\nVERDICT: INCOMPLETE - a leg is missing a required field; no gate claim is made")
        ok = False
    elif cand is None:
        print(f"\nVERDICT: INCOMPLETE - no {a.candidate_arm} leg")
        ok = False
    elif base is None or len(base) < 1:
        print(f"\nVERDICT: INCOMPLETE - no {a.baseline_arm} leg to compare against")
        ok = False
    else:
        incomplete = False
        speed_ok = cand["delta_pct"] is not None and cand["delta_pct"] >= a.gate_pct
        sha_ok = cand["sha_equal_to_baseline"]
        passed = bool(speed_ok and sha_ok)
        print(f"\n{a.candidate_arm}: speed clause {'PASS' if speed_ok else 'FAIL'} "
              f"({fmt_delta(cand['delta_pct'])}% vs the {a.gate_pct:.1f}% bar), "
              f"sha clause {'PASS' if sha_ok else 'FAIL'}")
        print(f"VERDICT: {a.candidate_arm} {'PASSES' if passed else 'DOES NOT PASS'} the gate")
        if bound is not None:
            print(f"{a.bound_arm} (the cost bound; cannot pass by construction): gen_tps {fmt(bound['gen_tps_mean'])} "
                  f"({fmt_delta(bound['delta_pct'])}% vs {a.baseline_arm}), sha {'==' if bound['sha_equal_to_baseline'] else '!='} "
                  f"{a.baseline_arm}")
        # The oracle's branch, stated so the report does not have to interpret it:
        if not sha_ok:
            print(f"note: {a.candidate_arm} is NOT sha-equal to {a.baseline_arm}: per the oracle the "
                  f"swap/placement separation is unresolved and the double-cold measurement becomes the next step")
        elif passed:
            print(f"note: {a.candidate_arm} is sha-equal and reproducible and clears the speed bar: "
                  f"it is the promotion candidate; the operator decides whether the gate applies to a correctness fix")
        else:
            print(f"note: {a.candidate_arm} is sha-equal and reproducible but slower: the delta is the "
                  f"price of reproducibility; the operator decides")
        ok = passed
        verdict["passed"] = passed

    if a.json:
        print("\n" + json.dumps({"legs": legs, "arms": eq, "verdict": verdict}, indent=1, default=str))
    # 0 only when a verdict was actually reached: an incomplete table is a non-zero exit, so a
    # caller cannot mistake "no gate claim" for "gate evaluated".
    return 3 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
