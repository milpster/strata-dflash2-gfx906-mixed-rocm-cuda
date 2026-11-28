#!/usr/bin/env python3
"""sep_verdict.py - read one clock-sampler series + one leg record, print the window's verdict keys.

Inputs (all produced by the window's own scripts):
  --samples  JSONL from sep_clk_sampler.py (1 Hz, card2 + card3)
  --window   JSON from sep_trial_leg.sh: {"start_unix","end_unix","record"}
  --record   the ab9_driver.py leg record (arm-<leg>.json); judge lines are parsed with
             bench/ab-v0210/rpcprof/records.py:leg_metrics - the same parser the sha-guarded
             ledger uses, so "TG" here is the ledger's own number and not a second definition.
  --label    the boot key, printed and written into the JSON summary.

The verdict ladder serves the refocused window (operator ruling 2026-11-28: the GPU-reset
hypothesis is dismissed as a routine hardware hiccup and is NOT tested here). The live
candidates are #2 host-feed starvation and #3 the HSA_USERPTR_FOR_PAGED_MEM / W-env inversion
(bench/fault-va/out/residual-cause-analysis-2026-11-28.md sec 3.2, 3.3):

  TG >= 29 tok/s                          -> FAST-BAND (the residual is absent in this boot)
  TG 21-26 and a card spends >= 20 % of   -> STARVED (candidate 2 supported: host feed/handoff)
   the leg window at sclk level 0-1, or
   its active level changes >= 6/ min
  TG 21-26 and a card spends >= 60 % of   -> FED (candidate 2 excluded: the cards were driven;
   the window at its top sclk level with      candidate 3 is the head of the queue)
   <= 5 % at level 0-1

Anything else prints AMBIGUOUS and the raw series, never a guess. The prefill gate runs first:
a cold-read rate under 200 tok/s means the "TG-only loss, prefill flat" signature is broken and
the leg cannot attribute anything (report it as SIGNATURE-BROKEN, not as a TG number).

Read-only: opens files, writes only --json-out (and stdout).
"""
import argparse
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "ab-v0210" / "rpcprof"))
import records  # noqa: E402  (leg_metrics: the ledger's own judge-line parser)

TG_BAND = (21.0, 26.0)      # the post-reset band the oracle records (19.4-25.6 rounds to 21-26)
TG_CLEAR = 29.0             # the ledger median band (29.x) the oracle names as the pass bar
PREFILL_FLOOR = 200.0       # tok/s; every flat-era row is 233-280
LOW_LEVEL = 1               # sclk levels 0-1 = the deep-idle/boost alternation witness
LOW_SHARE_STARVED = 0.20
TOPSHARE_FED = 0.60
LOW_SHARE_FED_MAX = 0.05
ALT_PER_MIN = 6.0


def level_of(active):
    """'0: 700Mhz' -> (0, 700). None when the driver reported no active level."""
    if not isinstance(active, str) or ":" not in active:
        return None
    head, _, tail = active.partition(":")
    try:
        mhz = int(tail.strip().lower().replace("mhz", "").strip())
    except ValueError:
        mhz = None
    try:
        return int(head.strip()), mhz
    except ValueError:
        return None


def card_stats(samples, card):
    levels, powers, busy, links, mclk = [], [], [], [], []
    for s in samples:
        d = s.get(card) or {}
        lv = level_of(d.get("pp_dpm_sclk_active"))
        if lv and lv[0] is not None:
            levels.append(lv[0])
            # the level count is stable within a boot; read it from the same sample's list
            count = len([l for l in (d.get("pp_dpm_sclk") or "").splitlines() if l.strip()])
            levels_count = count or None
        else:
            levels_count = None
        try:
            powers.append(float(d.get("hwmon:power1_input")) / 1e6)
        except (TypeError, ValueError):
            pass
        try:
            busy.append(float(d.get("gpu_busy_percent")))
        except (TypeError, ValueError):
            pass
        links.append(d.get("current_link_width"))
        m = level_of(d.get("pp_dpm_mclk_active"))
        if m and m[0] is not None:
            mclk.append(m[0])
    if not levels:
        return {"n": len(samples), "sclk": False}
    top = (levels_count or max(levels) + 1) - 1
    changes = sum(1 for a, b in zip(levels, levels[1:]) if a != b)
    span_min = max(len(levels) / 60.0, 1e-9)
    return {
        "n": len(levels),
        "sclk": True,
        "sclk_levels": top + 1,
        "sclk_low_share": round(sum(1 for l in levels if l <= LOW_LEVEL) / len(levels), 3),
        "sclk_top_share": round(sum(1 for l in levels if l >= top) / len(levels), 3),
        "sclk_median_level": statistics.median(levels),
        "sclk_changes": changes,
        "sclk_changes_per_min": round(changes / span_min, 1),
        "sclk_hist": {str(l): levels.count(l) for l in sorted(set(levels))},
        "mclk_low_share": (round(sum(1 for l in mclk if l <= LOW_LEVEL) / len(mclk), 3)
                           if mclk else None),
        "power_w_mean": round(statistics.mean(powers), 1) if powers else None,
        "power_w_max": round(max(powers), 1) if powers else None,
        "gpu_busy_mean": round(statistics.mean(busy), 1) if busy else None,
        "link_width": sorted({str(x) for x in links}),
    }


def judge_numbers(rec):
    """(cold row, TG, prefill). TG is the COLD request's gen tok/s - the figure ledger rows
    such as W5-B-dec quote (a 515-gen decode after the 58k cold read), not the cached
    continuation's, which re-reads 5 tokens and decodes faster."""
    metrics = records.leg_metrics(rec)
    rows = [r for group in metrics.values() for r in group]
    if not rows:
        return None, None, None, None
    cold = [r for r in rows if r["reused"] == 0]
    primary = cold[0] if cold else rows[0]
    cont = max((r["gen_tps"] for r in rows if r["reused"] > 0), default=None)
    return primary, primary["gen_tps"], primary["read_tps"], cont


def verdict(tg, st):
    lows = [st[c]["sclk_low_share"] for c in ("card2", "card3") if st[c]["sclk"]]
    tops = [st[c]["sclk_top_share"] for c in ("card2", "card3") if st[c]["sclk"]]
    alts = [st[c]["sclk_changes_per_min"] for c in ("card2", "card3") if st[c]["sclk"]]
    if not lows:
        return "NO-CLOCK-DATA", "the sampler saw no pp_dpm_sclk; the leg decides nothing"
    worst_low, best_top, alt = max(lows), max(tops), max(alts)
    if tg is None:
        return "NO-JUDGE-LINE", "no judge line in the leg's elog slice; leg void"
    if tg >= TG_CLEAR:
        return "FAST-BAND", (f"TG >= 29 (worst low-level share {worst_low:.0%}): the residual is "
                             "absent in this boot; neither candidate 2 nor 3 is operating")
    if TG_BAND[0] <= tg < TG_BAND[1]:
        if worst_low >= LOW_SHARE_STARVED or alt >= ALT_PER_MIN:
            return "STARVED", (f"TG {tg} in the band and a card spends {worst_low:.0%} of the "
                               f"window at sclk level 0-1 ({alt:.1f} level changes/min): host-feed "
                               "starvation (candidate 2) supported")
        if best_top >= TOPSHARE_FED and worst_low <= LOW_SHARE_FED_MAX:
            return "FED", (f"TG {tg} in the band with a card at its top level "
                           f"{best_top:.0%} of the window and {worst_low:.0%} at 0-1: "
                           "candidate 2 excluded; candidate 3 is the head of the queue")
        return "AMBIGUOUS", (f"TG {tg} in the band, low-share {worst_low:.0%}, top-share "
                             f"{best_top:.0%}, {alt:.1f} changes/min: read the series")
    return "OUT-OF-BAND", f"TG {tg} outside 21-26 and below 29; record it, do not classify"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--window", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--label", default="?")
    ap.add_argument("--json-out")
    a = ap.parse_args()

    window = json.loads(pathlib.Path(a.window).read_text())
    start, end = float(window["start_unix"]), float(window["end_unix"])
    samples = []
    for line in pathlib.Path(a.samples).read_text().splitlines():
        try:
            s = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "unix_s" in s:
            samples.append(s)
    inside = [s for s in samples if start <= float(s["unix_s"]) <= end]
    pre = [s for s in samples if float(s["unix_s"]) < start]
    st = {c: card_stats(inside, c) for c in ("card2", "card3")}
    st_pre = {c: card_stats(pre, c) for c in ("card2", "card3")}

    rec = json.loads(pathlib.Path(a.record).read_text())
    primary, tg, prefill, cont = judge_numbers(rec)
    coverage_ok = len(inside) >= 60 and all(st[c]["n"] >= 60 for c in st)

    if prefill is not None and prefill < PREFILL_FLOOR:
        code, why = "SIGNATURE-BROKEN", (f"cold-read {prefill} tok/s < {PREFILL_FLOOR}: the "
                                         "TG-only-loss signature is broken; do not read TG")
    else:
        code, why = verdict(tg, st)
    if not coverage_ok:
        code, why = "COVERAGE-LOW", (f"{len(inside)} samples in the window (need >= 60 per card): "
                                     f"verdict withheld; raw series kept ({code} otherwise)")

    out = {"label": a.label, "verdict": code, "reason": why, "leg_window": window,
           "samples_in_window": len(inside), "samples_whole_file": len(samples),
           "tg_gen_tps": tg, "prefill_read_tps": prefill,
           "continuation_gen_tps": cont,
           "cold_request": primary, "leg_wall_s": rec.get("wall_s"),
           "mem": rec.get("mem"), "identity": {"engine_sha256": rec.get("engine_sha256"),
                                               "prompt_sha256": rec.get("prompt_sha256")},
           "cards_in_window": st, "cards_pre_leg": st_pre}
    print(f"=== {a.label}: {code} ===")
    print(why)
    print(f"cold judge row: {json.dumps(primary)}")
    print(f"TG (cold-request gen tok/s) {tg} | prefill read {prefill} | continuation {cont} "
          f"| wall {rec.get('wall_s')} s | samples in window {len(inside)}")
    for card in ("card2", "card3"):
        s = st[card]
        if not s["sclk"]:
            print(f"{card}: no sclk data ({s})")
            continue
        print(f"{card}: low_share {s['sclk_low_share']:.0%} top_share {s['sclk_top_share']:.0%} "
              f"hist {s['sclk_hist']} changes {s['sclk_changes']} "
              f"({s['sclk_changes_per_min']}/min) mclk_low {s['mclk_low_share']} "
              f"power mean {s['power_w_mean']} W max {s['power_w_max']} W "
              f"busy {s['gpu_busy_mean']} width {s['link_width']}")
    if a.json_out:
        pathlib.Path(a.json_out).write_text(json.dumps(out, indent=1))
        print(f"wrote {a.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
