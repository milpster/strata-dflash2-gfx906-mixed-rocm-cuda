#!/usr/bin/env python3
"""Offline F/S/G analysis for the untimed warm-repeat boundary capture.

F = first-logits rows (STRATA_DUMP_FIRST_LOGITS prefix .0/.1/.2)
S = second-token fixture records (STRATA_DF_TARGET_LOGITS append-only bin)
G = engine-log hash lines (strata prefill: GDN_HASH -- one line per prefill pass, grouped per leg engine log and
aligned line-for-line (line counts + hash-count sequences) before any comparison; strata serve: STATE_HASH at=mount|end)

A greedy near-tie mirrors tools/dflash_logit_explain.py: both picks are the two
leading tokens in both rows and the pair gap is <= 0.05 logits in each row, and
each pick is the argmax of its own row. Exit 0 = analysis ran; 2 = malformed or
incomplete artifacts; 3 = missing artifacts. A mismatch is data, never an error.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

LEG_NAMES = ("warmup", "warm_repeat_1", "warm_repeat_2")
PAIRS = ((1, 2), (0, 1), (0, 2))
PRIMARY = "warm_repeat_1_vs_warm_repeat_2"
PROBE_DEFAULT = 154734
NEAR_TIE_GAP = 0.05
GDN_RE = re.compile(r"strata prefill: GDN_HASH (.*)$")
STATE_GDN_RE = re.compile(r"strata serve: STATE_HASH_GDN (.*)$")
STATE_RE = re.compile(r"strata serve: STATE_HASH at=(\S+) L=(-?\d+) (.*)$")
KV_RE = re.compile(r"([a-z_]+)=([0-9a-fx,]+)")
TABLE = (
    (1, "F differ", "divergence before/inside window 1", "demonstrated"),
    (2, "F match, S differ (not near-tie)", "divergence after the first accepted token", "demonstrated"),
    (3, "F match, S differ near-tie, G differ", "tie-flip with real upstream divergence", "demonstrated"),
    (4, "F match, S differ near-tie, G match", "tie-flip without demonstrated upstream divergence", "unproven"),
    (5, "F match, S match, G differ", "prompt-state divergence at prompt exit; GDN-state latent", "only-implied"),
    (6, "F match, S match, G match", "no-reproduction", "demonstrated"),
)


def pair_name(i: int, j: int) -> str:
    return f"{LEG_NAMES[i]}_vs_{LEG_NAMES[j]}"


def read_records(path: Path) -> list:
    out = []
    with path.open("rb") as f:
        while True:
            raw = f.read(48)
            if not raw:
                break
            if len(raw) != 48:
                raise ValueError("truncated fixture header")
            vocab, at, p, row, output_index, pick = struct.unpack("<6q", raw)
            if not 1 <= vocab <= 1000000:
                raise ValueError("invalid fixture vocab")
            data = f.read(vocab * 4)
            if len(data) != vocab * 4:
                raise ValueError("truncated fixture logits")
            out.append(dict(ordinal=len(out),
                            header=dict(vocab=int(vocab), at=int(at), p=int(p), row=int(row),
                                        output_index=int(output_index), pick=int(pick)),
                            logits=np.frombuffer(data, "<f4")))
    return out


def read_row(path: Path):
    data = path.read_bytes()
    if len(data) % 4:
        raise ValueError(f"{path}: size not a float32 row")
    return np.frombuffer(data, "<f4")


def compare_rows(a, b) -> dict:
    same = len(a) == len(b)
    out = dict(shapes_match=bool(same),
               bitwise_equal=bool(same and a.tobytes() == b.tobytes()))
    if same and len(a):
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        out["max_abs_diff"] = float(diff.max())
        out["argmax_diff_index"] = int(diff.argmax())
    else:
        out["max_abs_diff"] = None
        out["argmax_diff_index"] = None
    return out


def top2_report(logits) -> dict:
    if int(logits.size) < 2:
        return dict(top2=[], gap=None)
    order = np.argsort(-logits, kind="stable")[:2]
    return dict(top2=[dict(index=int(i), value=float(logits[i])) for i in order],
                gap=float(float(logits[order[0]]) - float(logits[order[1]])))


def near_tie_report(a, b, pick_a: int, pick_b: int):
    n = min(len(a), len(b))
    if not (0 <= pick_a < n and 0 <= pick_b < n):
        return None
    order_a = np.argsort(-a, kind="stable")
    order_b = np.argsort(-b, kind="stable")
    gap_a = abs(float(a[pick_a]) - float(a[pick_b]))
    gap_b = abs(float(b[pick_a]) - float(b[pick_b]))
    pair = {pick_a, pick_b}
    tie = (pick_a != pick_b and pair == set(order_a[:2].tolist()) == set(order_b[:2].tolist())
           and max(gap_a, gap_b) <= NEAR_TIE_GAP)
    argmax_ok = pick_a == int(order_a[0]) and pick_b == int(order_b[0])
    return dict(pick_a=pick_a, pick_b=pick_b, target_top2=order_a[:2].tolist(),
                candidate_top2=order_b[:2].tolist(), target_pair_gap=gap_a,
                candidate_pair_gap=gap_b, differing_picks_top2_of_both=bool(tie),
                picks_match_argmax=bool(argmax_ok), documented_near_tie=bool(tie and argmax_ok))


def split_bin(path: Path, recs: list, outdir: Path) -> list:
    outdir.mkdir(parents=True, exist_ok=True)
    files = []
    for r in recs:
        h = r["header"]
        p = outdir / f"{path.stem}.record{r['ordinal']}.bin"
        with p.open("wb") as f:
            f.write(struct.pack("<6q", h["vocab"], h["at"], h["p"], h["row"],
                                h["output_index"], h["pick"]))
            f.write(r["logits"].astype("<f4").tobytes())
        files.append(str(p))
    return files


def parse_engine_logs(paths: list) -> dict:
    gdn, state, state_gdn = [], [], []
    for path in paths:
        text = path.read_bytes().replace(b"\x00", b"").decode("utf-8", "replace")
        for line in text.splitlines():
            m = GDN_RE.search(line)
            if m:
                gdn.append(dict(log=str(path), hashes=m.group(1).split()))
                continue
            m = STATE_GDN_RE.search(line)
            if m:
                state_gdn.append(dict(log=str(path), hashes=m.group(1).split()))
                continue
            m = STATE_RE.search(line)
            if m:
                state.append(dict(log=str(path), at=m.group(1), L=int(m.group(2)),
                                  fields=dict(KV_RE.findall(m.group(3)))))
    return dict(gdn_prefill=gdn, state=state, state_gdn=state_gdn)


def pairwise_flags(items: list) -> dict:
    out = {}
    for i, j in PAIRS:
        if len(items) > j:
            out[pair_name(i, j)] = bool(items[i] == items[j])
    return out


def pairwise_gdn(a: list, b: list) -> dict:
    n = min(len(a), len(b))
    res = dict(line_counts=[len(a), len(b)], ordinals_compared=n, matching_ordinals=0,
               first_diverging_ordinal=None, first_diverging_hash_index=None, per_ordinal=[])
    for k in range(n):
        ha, hb = a[k], b[k]
        if ha == hb:
            res["per_ordinal"].append(dict(ordinal=k, match=True))
            continue
        idx = next((i for i in range(min(len(ha), len(hb))) if ha[i] != hb[i]), None)
        res["per_ordinal"].append(dict(ordinal=k, match=False, first_diff_hash_index=idx,
                                       hash_counts=[len(ha), len(hb)],
                                       layer0=[ha[0] if ha else None, hb[0] if hb else None],
                                       at_first_diff=[ha[idx] if idx is not None and idx < len(ha) else None,
                                                      hb[idx] if idx is not None and idx < len(hb) else None]))
        if res["first_diverging_ordinal"] is None:
            res["first_diverging_ordinal"] = k
            res["first_diverging_hash_index"] = idx
    res["matching_ordinals"] = sum(1 for e in res["per_ordinal"] if e["match"])
    res["all_match"] = bool(a) and bool(b) and len(a) == len(b) and res["matching_ordinals"] == len(a)
    return res


def analyze_hashes(parsed: dict, leg_order: list) -> dict:
    ends = [dict(L=s["L"], fields=s["fields"]) for s in parsed["state"] if s["at"] == "end"]
    mounts = [dict(L=s["L"], fields=s["fields"]) for s in parsed["state"] if s["at"] == "mount"]
    per_leg = {}
    for s in parsed["gdn_prefill"]:
        per_leg.setdefault(s["log"], []).append(s["hashes"])
    legs = [per_leg.get(str(p), []) for p in leg_order]
    leg_counts = {str(p): len(per_leg.get(str(p), [])) for p in leg_order}
    seqs = [[len(h) for h in x] for x in legs]
    all_present = bool(legs) and all(legs)
    same_counts = all_present and len({len(x) for x in legs}) == 1
    seq_equal = same_counts and all(s == seqs[0] for s in seqs)
    aligned = same_counts and seq_equal
    gdn_pairwise = {}
    for i, j in PAIRS:
        if len(legs) > j and legs[i] and legs[j]:
            gdn_pairwise[pair_name(i, j)] = pairwise_gdn(legs[i], legs[j])
    kinds = dict(
        gdn_prefill={k: v["all_match"] for k, v in gdn_pairwise.items()},
        state_hash_end=pairwise_flags(ends),
        state_hash_mount=pairwise_flags(mounts),
    )
    counts = dict(gdn_prefill_lines=len(parsed["gdn_prefill"]),
                  gdn_prefill_lines_per_leg=leg_counts,
                  state_hash_end_lines=len(ends), state_hash_mount_lines=len(mounts),
                  state_hash_gdn_lines=len(parsed["state_gdn"]))
    present = {k: v for k, v in kinds.items() if v}
    g_match = all(all(v.values()) for v in present.values()) if present else None
    if not aligned:
        g_match = None
    differ_kinds = [k for k, v in present.items() if not all(v.values())]
    return dict(counts=counts, kinds=kinds, g_match=g_match, differ_kinds=differ_kinds,
                available=bool(present),
                gdn_alignment=dict(line_counts_per_leg=leg_counts,
                                   hash_count_sequences_equal=seq_equal, aligned=aligned,
                                   hash_count_sequence=seqs[0] if seqs else []),
                gdn_pairwise=gdn_pairwise)


def parse_spec_trace(path: Path) -> list:
    requests, cur = [], None
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "#":
            cur = dict(marker=line, rounds=[])
            requests.append(cur)
        elif fields[0] == "R":
            if cur is None:
                cur = dict(marker=None, rounds=[])
                requests.append(cur)
            try:
                cur["rounds"].append(dict(p=int(fields[1]), T=int(fields[2]), a=int(fields[3])))
            except (IndexError, ValueError):
                pass
    return requests


def validate_probe(requests: list, recs: list, probe: int) -> dict:
    per_request = []
    for i, req in enumerate(requests):
        wins = [r for r in req["rounds"] if r["p"] <= probe <= r["p"] + r["a"]]
        per_request.append(dict(request=i, leg=LEG_NAMES[i] if i < 3 else None,
                                rounds=len(req["rounds"]),
                                committed_window_containing_probe=bool(wins),
                                windows=wins))
    per_record = []
    for r in recs:
        h = r["header"]
        req = requests[r["ordinal"]] if r["ordinal"] < len(requests) else None
        confirmed = None
        if req is not None:
            confirmed = any(rd["p"] == h["p"] and rd["a"] >= h["row"] for rd in req["rounds"])
        per_record.append(dict(ordinal=r["ordinal"], leg=LEG_NAMES[r["ordinal"]],
                               p=h["p"], row=h["row"], at=h["at"],
                               output_index=h["output_index"], pick=h["pick"],
                               output_index_is_1=bool(h["output_index"] == 1),
                               probe_inside_record_window=bool(h["p"] <= probe <= h["p"] + h["row"]),
                               spec_trace_window_confirmed=confirmed))
    return dict(probe=probe, per_request=per_request, per_record=per_record)


def select_row(f_match, s_match, near_tie, g_match) -> int:
    if f_match is None or s_match is None or g_match is None:
        return -1
    if not f_match:
        return 1
    if not s_match:
        if near_tie and g_match:
            return 4
        if near_tie:
            return 3
        return 2
    if not g_match:
        return 5
    return 6


def g_sublabels(kinds: dict) -> list:
    labels = []
    if any(not v.get(PRIMARY, True) for k, v in kinds.items() if k.startswith("gdn")):
        labels.append("GDN-state latent")
    if any(not v.get(PRIMARY, True) for k, v in kinds.items() if k.startswith("state")):
        labels.append("prompt-state divergence at prompt exit")
    return labels


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attempt-dir", type=Path)
    ap.add_argument("--logits-bin", type=Path)
    ap.add_argument("--first-logits-prefix", type=Path)
    ap.add_argument("--engine-log", type=Path, action="append")
    ap.add_argument("--spec-trace", type=Path)
    ap.add_argument("--split-dir", type=Path)
    ap.add_argument("--probe", type=int, default=PROBE_DEFAULT)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    d = a.attempt_dir
    if d is None and not (a.logits_bin and a.first_logits_prefix and a.engine_log):
        print("error: --attempt-dir, or --logits-bin with --first-logits-prefix and --engine-log",
              file=sys.stderr)
        return 3

    logits_bin = a.logits_bin or d / "records" / "second-token-logits.bin"
    fl_prefix = a.first_logits_prefix or d / "records" / "first-logits"
    spec_trace = a.spec_trace if a.spec_trace is not None else d / "records" / "spec-trace.txt"
    if a.engine_log:
        engine_logs = a.engine_log
    else:
        single = d / "logs" / "engine.log"
        if single.exists():
            engine_logs = [single]
        else:
            engine_logs = [d / "records" / f"leg_{n}.engine-log.txt" for n in LEG_NAMES]
            engine_logs = [p for p in engine_logs if p.exists()]

    issues = []
    missing = [str(p) for p in engine_logs if not p.exists()] + (
        [] if logits_bin.exists() else [str(logits_bin)])
    fl_paths = {i: Path(f"{fl_prefix}.{i}") for i in range(3)}
    for i in (1, 2):
        if not fl_paths[i].exists():
            missing.append(str(fl_paths[i]))
    if missing:
        print("error: missing artifacts: " + ", ".join(missing), file=sys.stderr)
        return 3
    if not fl_paths[0].exists():
        issues.append(f"first-logits .0 missing: {fl_paths[0]}")
    if not engine_logs:
        print("error: no engine log found", file=sys.stderr)
        return 3

    try:
        recs = read_records(logits_bin)
    except (ValueError, OSError) as exc:
        print(f"error: malformed logits bin {logits_bin}: {exc}", file=sys.stderr)
        return 2
    if len(recs) != 3:
        issues.append(f"record_count {len(recs)} is not exactly 3")
    try:
        rows = {i: read_row(fl_paths[i]) for i in range(3) if fl_paths[i].exists()}
    except (ValueError, OSError) as exc:
        print(f"error: malformed first-logits: {exc}", file=sys.stderr)
        return 2

    split_dir = a.split_dir or logits_bin.parent / f"{logits_bin.stem}.split"
    split_files = split_bin(logits_bin, recs, split_dir)

    f_cmp = {}
    for i, j in PAIRS:
        if i in rows and j in rows:
            c = compare_rows(rows[i], rows[j])
            c["argmax"] = {LEG_NAMES[i]: int(np.argmax(rows[i])),
                           LEG_NAMES[j]: int(np.argmax(rows[j]))}
            f_cmp[pair_name(i, j)] = c
    g_rows = {r["ordinal"]: r for r in recs}
    s_cmp, s_near = {}, {}
    for i, j in PAIRS:
        if i in g_rows and j in g_rows:
            a_rec, b_rec = g_rows[i], g_rows[j]
            ha, hb = a_rec["header"], b_rec["header"]
            c = compare_rows(a_rec["logits"], b_rec["logits"])
            c["headers_match"] = all(ha[k] == hb[k] for k in ("at", "p", "row", "output_index"))
            c["header_equal_fields"] = {k: bool(ha[k] == hb[k])
                                        for k in ("at", "p", "row", "output_index")}
            c["picks"] = {LEG_NAMES[i]: ha["pick"], LEG_NAMES[j]: hb["pick"]}
            s_cmp[pair_name(i, j)] = c
            s_near[pair_name(i, j)] = near_tie_report(a_rec["logits"], b_rec["logits"],
                                                       ha["pick"], hb["pick"])
    per_record = {LEG_NAMES[r["ordinal"]]:
                  dict(header=r["header"], top2=top2_report(r["logits"])) for r in recs}

    hashes = parse_engine_logs(engine_logs)
    g = analyze_hashes(hashes, [str(p) for p in engine_logs])
    if not g["available"]:
        issues.append("no GDN_HASH or STATE_HASH lines found in the engine logs")

    spec = None
    if Path(spec_trace).exists():
        spec = validate_probe(parse_spec_trace(Path(spec_trace)), recs, a.probe)
    else:
        issues.append(f"spec-trace missing: {spec_trace}")

    f_match = f_cmp.get(PRIMARY, {}).get("bitwise_equal")
    s_match = s_cmp.get(PRIMARY, {}).get("bitwise_equal")
    near_tie = bool((s_near.get(PRIMARY) or {}).get("documented_near_tie"))
    g_match = g["g_match"]
    row_id = select_row(f_match, s_match, near_tie, g_match)
    if row_id == -1:
        issues.append("primary pair unavailable: verdict row not computable")

    report = dict(
        inputs=dict(logits_bin=str(logits_bin), first_logit_prefix=str(fl_prefix),
                    first_logit_files={str(v): (str(v) if v.exists() else None)
                                       for v in fl_paths.values()},
                    engine_logs=[str(p) for p in engine_logs],
                    spec_trace=str(spec_trace), probe=a.probe),
        record_count=len(recs),
        split_record_files=split_files,
        F=f_cmp, S=s_cmp, S_near_tie=s_near, S_per_record=per_record,
        G=g, spec_trace=spec,
        verdict=dict(primary_pair=PRIMARY,
                     F=("match" if f_match else "differ") if f_match is not None else "unavailable",
                     S=("match" if s_match else "differ") if s_match is not None else "unavailable",
                     S_near_tie=near_tie,
                     G=("match" if g_match else "differ") if g_match is not None else "unavailable",
                     G_differ_kinds=g["differ_kinds"],
                     G_sublabels=g_sublabels(g["kinds"]) if g_match is False else [],
                     selected_row=row_id,
                     table=[dict(row=r, condition=c, interpretation=i, status=s,
                                 observed=(r == row_id)) for r, c, i, s in TABLE]),
        issues=issues,
    )
    text = json.dumps(report, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    else:
        print(text)

    print("", file=sys.stderr)
    print(f"record_count={len(recs)}  (exactly 3 expected)", file=sys.stderr)
    print(f"F {PRIMARY}: bitwise={f_match}", file=sys.stderr)
    print(f"S {PRIMARY}: bitwise={s_match} headers_match="
          f"{s_cmp.get(PRIMARY, {}).get('headers_match')} near_tie={near_tie}", file=sys.stderr)
    print(f"G: match={g_match} counts={g['counts']} differ_kinds={g['differ_kinds']}",
          file=sys.stderr)
    print("row condition                            interpretation                                      status       observed",
          file=sys.stderr)
    for r, c, i, s in TABLE:
        print(f"{r}   {c:<34} {i:<55} {s:<12} {'OBSERVED' if r == row_id else ''}",
              file=sys.stderr)
    if issues:
        print("issues: " + "; ".join(issues), file=sys.stderr)

    if len(recs) != 3 or row_id == -1 or not g["available"]:
        return 2
    if spec is not None and any(not r.get("output_index_is_1") for r in spec["per_record"]):
        print("warning: a fixture record has output_index != 1; window-position alignment unconfirmed",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
