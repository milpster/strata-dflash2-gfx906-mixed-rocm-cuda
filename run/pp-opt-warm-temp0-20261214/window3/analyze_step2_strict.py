#!/usr/bin/env python3
"""Step-2 strict per-arm offline analyzer (opt-in; never reached by the runner).

Reads one boundary-capture attempt dir and produces the per-arm verdict plus
the GDN alignment table (stage, logical chunk, logical pass, written base rows,
extra-range written, zero-state non-informative rows) and the chunk-1 claim
comparison for layers 0..2.  No cross-variant comparison.  Fail closed:
missing or unreadable evidence yields invalid, never a guessed label.

Seam for the runner (the runner is owned by another lane; this file imports
nothing from it):  adjudicate(outcome) -> str, one of
  mismatch | identical | ambiguous | invalid | unknown
("cut" is runner-reserved: this analyzer detects a cut and reports it, but the
callback returns invalid with reason walk_incomplete, fail closed).
Evidence: outcome["step2_out"] path, else <dir>/records/step2_adjudication.json.

Exit codes (mirror the pinned reader): 0 analysis ran (a mismatch is data),
2 malformed or incomplete evidence, 3 missing artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import analyze_boundary_capture as reader

READER_SHA256 = "ff5b16b3aa2eff8abd445512f6dd1bb1bfdc2aa591fbeff467e0b9bc01e7b8f4"
ZERO_STATE = "8383"
STAGE_BY_COUNT = {34: 0, 14: 1}
ANCHOR_WRITTEN_BASE = 23
ANCHOR_UNWRITTEN_TAIL = 11
ANCHOR_TOTAL_ROWS = 34
LINES_PER_CHUNK = 4
SERVE_DONE_RE = re.compile(r"strata serve: prompt \d+ tokens = ")
CLAIM_RE = re.compile(
    r"^strata claim-trace: layer=(\d+) tok=(\d+) pairs=(\d+) rows=(\d+) sel=(\d+) cand=\[(.*)\]\s*$")
CLAIM_CAND_RE = re.compile(r"^(\d+)/c\d+/r[01]/h[01]/s[01]/x[01]$")
CHUNK1_LAYERS = (0, 1, 2)
REQUIRED_REL = (
    "records/second-token-logits.bin",
    "records/first-logits.0",
    "records/first-logits.1",
    "records/first-logits.2",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def leg_paths(d: Path) -> dict:
    return {n: d / "records" / f"leg_{n}.engine-log.txt" for n in reader.LEG_NAMES}


def read_text(path: Path) -> str:
    return path.read_bytes().replace(b"\x00", b"").decode("utf-8", "replace")


def parse_leg_leg(path: Path) -> dict:
    lines, claims, malformed_claims, done = [], [], 0, False
    for raw in read_text(path).splitlines():
        m = reader.GDN_RE.search(raw)
        if m:
            lines.append(m.group(1).split())
            continue
        if SERVE_DONE_RE.search(raw):
            done = True
            continue
        c = CLAIM_RE.match(raw)
        if c:
            cands = [x.strip() for x in c.group(6).split(",")]
            bad = [x for x in cands if not CLAIM_CAND_RE.match(x)]
            if bad:
                malformed_claims += 1
            claims.append(dict(layer=int(c.group(1)), tok=int(c.group(2)),
                               pairs=int(c.group(3)), rows=int(c.group(4)),
                               sel=int(c.group(5)),
                               cand_raw=c.group(6), cand=sorted(cands),
                               cand_malformed=len(bad)))
    return dict(gdn_lines=lines, claims=claims, claims_malformed=malformed_claims,
                serve_done=done)


def alignment_table(leg_lines: list) -> list:
    rows = []
    anchor_seen = False
    for i, hs in enumerate(leg_lines):
        n = len(hs)
        stage = STAGE_BY_COUNT.get(n)
        zero_rows = sum(1 for h in hs if h == ZERO_STATE)
        written_base = written_extra = None
        anchor = None
        if stage == 0 and not anchor_seen:
            anchor_seen = True
            head_ok = all(h != ZERO_STATE for h in hs[:ANCHOR_WRITTEN_BASE])
            tail_ok = (n >= ANCHOR_TOTAL_ROWS
                       and all(h == ZERO_STATE for h in hs[ANCHOR_TOTAL_ROWS - ANCHOR_UNWRITTEN_TAIL:]))
            if n == ANCHOR_TOTAL_ROWS and head_ok and tail_ok:
                written_base, written_extra = ANCHOR_WRITTEN_BASE, 0
                anchor = "validated"
            else:
                anchor = "failed"
        rows.append(dict(ordinal=i, stage=stage,
                         chunk=(i // LINES_PER_CHUNK) + 1 if stage is not None else None,
                         pass_in_chunk=(i % LINES_PER_CHUNK) + 1 if stage is not None else None,
                         hash_count=n, written_base_rows=written_base,
                         written_extra_rows=written_extra, zero_state_rows=zero_rows,
                         first_stage0_anchor=anchor,
                         zero_state_note="rows with hash 8383: zero-state CANDIDATES, "
                                         "non-informative, not asserted unwritten"))
    return rows


def align_gdn(per_leg: dict) -> dict:
    counts = {leg: len(v) for leg, v in per_leg.items()}
    seqs = {leg: [len(h) for h in v] for leg, v in per_leg.items()}
    first = reader.LEG_NAMES[0]
    ok = bool(counts) and len(set(counts.values())) == 1 and all(
        s == seqs[first] for s in seqs.values())
    bad = [c for s in seqs.values() for c in s if c not in STAGE_BY_COUNT]
    if bad:
        ok = False
    reasons = []
    if len(set(counts.values())) > 1:
        reasons.append(f"gdn_line_counts_differ:{counts}")
    elif not all(s == seqs[first] for s in seqs.values()):
        reasons.append("gdn_hash_count_sequence_differs")
    if bad:
        reasons.append(f"gdn_hash_count_not_34_or_14:{sorted(set(bad))}")
    return dict(aligned=bool(ok), line_counts=counts, reasons=reasons)


def g_pairwise(per_leg: dict) -> dict:
    # Decision D1: a G difference made only of one-sided 8383 pairs is not
    # informative and must not drive an arm to mismatch.  Such pairs are
    # recorded on their own (a written row can collide into 8383, rule 786)
    # and only keep the arm from being declared identical.
    out = {}
    for i, j in reader.PAIRS:
        a, b = per_leg[reader.LEG_NAMES[i]], per_leg[reader.LEG_NAMES[j]]
        mismatches = []
        collisions = []
        zero_pairs = 0
        legacy_equal = a == b
        for ordinal, (la, lb) in enumerate(zip(a, b)):
            for k, (ha, hb) in enumerate(zip(la, lb)):
                if ha == hb:
                    if ha == ZERO_STATE:
                        zero_pairs += 1
                    continue
                place = dict(ordinal=ordinal, row=k, a=ha, b=hb,
                             stage=STAGE_BY_COUNT.get(len(la)),
                             chunk=ordinal // LINES_PER_CHUNK + 1,
                             pass_in_chunk=ordinal % LINES_PER_CHUNK + 1)
                if ha == ZERO_STATE or hb == ZERO_STATE:
                    collisions.append({**place, "zero_state_collision_possible": True})
                    continue
                mismatches.append({**place, "zero_state_collision_possible": False})
        out[reader.pair_name(i, j)] = dict(
            bitwise_equal_lines=legacy_equal,
            informative_mismatch_count=len(mismatches),
            zero_state_noninformative_pairs=zero_pairs,
            zero_state_collision_flagged=len(collisions),
            zero_state_collision_pairs=collisions,
            first_collision=collisions[0] if collisions else None,
            first_mismatch=mismatches[0] if mismatches else None)
    return out


def claims_first(per_leg_claims: dict) -> dict:
    out = {}
    for leg, cl in per_leg_claims.items():
        first = {}
        for c in cl:
            first.setdefault(c["layer"], c)
        out[leg] = first
    return out


def claim_field_diff(ca: dict, cb: dict) -> list:
    diffs = []
    for f in ("tok", "pairs", "rows", "sel"):
        if ca[f] != cb[f]:
            diffs.append(dict(field=f, a=ca[f], b=cb[f]))
    if ca["cand"] != cb["cand"]:
        ea = {x.split("/")[0]: x for x in ca["cand"]}
        eb = {x.split("/")[0]: x for x in cb["cand"]}
        only_a = sorted(set(ea) - set(eb), key=int)
        only_b = sorted(set(eb) - set(ea), key=int)
        changed = [(k, ea[k], eb[k]) for k in sorted(set(ea) & set(eb), key=int) if ea[k] != eb[k]]
        diffs.append(dict(field="cand",
                          only_in_a=only_a[:8], only_in_b=only_b[:8],
                          changed=[dict(expert=k, a=va, b=vb) for k, va, vb in changed[:8]],
                          changed_count=len(changed)))
    return diffs


def chunk1_claims(per_leg_claims: dict) -> dict:
    first = claims_first(per_leg_claims)
    out = dict(leg_first_layer_counts={leg: len(v) for leg, v in first.items()},
               pairs={})
    for i, j in reader.PAIRS:
        la, lb = reader.LEG_NAMES[i], reader.LEG_NAMES[j]
        entry = {}
        for layer in CHUNK1_LAYERS:
            ca, cb = first[la].get(layer), first[lb].get(layer)
            if ca is None or cb is None:
                entry[f"layer{layer}"] = dict(status="absent_one_leg",
                                              present_in_a=ca is not None,
                                              present_in_b=cb is not None)
                continue
            d = claim_field_diff(ca, cb)
            entry[f"layer{layer}"] = dict(status="identical" if not d else "differs",
                                          diffs=d)
        out["pairs"][reader.pair_name(i, j)] = entry
    return out


def analyze_arm(d: Path) -> dict:
    report = {"attempt_dir": str(d), "class": None, "reasons": [], "cut": False,
              "reader_reference": {"selected_row": None}}
    if sha256_file(HERE / "analyze_boundary_capture.py") != READER_SHA256:
        report["class"] = "invalid"
        report["reasons"].append("pinned_reader_sha_mismatch")
        report["exit_code"] = 2
        return report
    missing = [str(d / r) for r in REQUIRED_REL if not (d / r).exists()]
    lp = leg_paths(d)
    missing += [str(p) for p in lp.values() if not p.exists()]
    if missing:
        report["class"] = "invalid"
        report["reasons"].append("missing_artifact:" + ",".join(missing))
        report["exit_code"] = 3
        return report
    try:
        recs = reader.read_records(d / "records" / "second-token-logits.bin")
    except (ValueError, OSError) as exc:
        report["class"] = "invalid"
        report["reasons"].append(f"malformed_bin:{exc}")
        report["exit_code"] = 2
        return report
    if len(recs) != 3:
        report["class"] = "invalid"
        report["reasons"].append(f"record_count_not_3:{len(recs)}")
        report["exit_code"] = 2
        return report
    try:
        rows = {i: reader.read_row(d / f"records/first-logits.{i}") for i in range(3)}
    except (ValueError, OSError) as exc:
        report["class"] = "invalid"
        report["reasons"].append(f"malformed_first_logits:{exc}")
        report["exit_code"] = 2
        return report
    legs = {n: parse_leg_leg(lp[n]) for n in reader.LEG_NAMES}
    for n in reader.LEG_NAMES:
        if not legs[n]["serve_done"]:
            report["cut"] = True
            report["class"] = "invalid"
            report["reasons"].append(f"walk_incomplete:{n}")
            report["exit_code"] = 2
            return report

    f_cmp = {}
    for i, j in reader.PAIRS:
        f_cmp[reader.pair_name(i, j)] = reader.compare_rows(rows[i], rows[j])
    f_match = f_cmp[reader.PRIMARY]["bitwise_equal"]

    s_cmp, s_near = {}, {}
    for i, j in reader.PAIRS:
        a, b = recs[i], recs[j]
        s_cmp[reader.pair_name(i, j)] = reader.compare_rows(a["logits"], b["logits"])
        s_near[reader.pair_name(i, j)] = reader.near_tie_report(
            a["logits"], b["logits"], a["header"]["pick"], b["header"]["pick"])
    s_match = s_cmp[reader.PRIMARY]["bitwise_equal"]
    near_tie = bool((s_near.get(reader.PRIMARY) or {}).get("documented_near_tie"))

    per_leg_gdn = {n: legs[n]["gdn_lines"] for n in reader.LEG_NAMES}
    align = align_gdn(per_leg_gdn)
    report["gdn_alignment"] = align
    report["alignment_table"] = {n: alignment_table(v) for n, v in per_leg_gdn.items()}
    if not align["aligned"]:
        report["class"] = "invalid"
        report["reasons"].append("alignment_gate:" + ";".join(align["reasons"]))
        report["exit_code"] = 2
        return report
    if any(not any(r["stage"] == 0 for r in report["alignment_table"][n])
           for n in reader.LEG_NAMES):
        report["class"] = "invalid"
        report["reasons"].append("no_stage0_lines_in_leg")
        report["exit_code"] = 2
        return report
    anchors = {n: next((r["first_stage0_anchor"] for r in report["alignment_table"][n]
                        if r["stage"] == 0), None) for n in reader.LEG_NAMES}
    report["first_stage0_anchor_per_leg"] = anchors

    gp = g_pairwise(per_leg_gdn)
    report["gdn_pairwise_informative"] = gp
    # Row selection uses the reader's whole-line G equality, exactly as the
    # pinned reader does, so any G difference lands on row 5.  Decision D1
    # only decides whether that difference is informative: a one-sided 8383
    # pair is recorded as a collision, never as an informative mismatch, and
    # the arm then reads ambiguous rather than mismatch.
    primary_g = gp[reader.PRIMARY]
    g_match = bool(primary_g["bitwise_equal_lines"])
    report["g_match_informative_primary"] = primary_g["informative_mismatch_count"] == 0
    report["g_match_whole_lines_all_pairs"] = all(v["bitwise_equal_lines"] for v in gp.values())

    total_claims = sum(len(legs[n]["claims"]) for n in reader.LEG_NAMES)
    report["claims"] = dict(
        status="absent" if total_claims == 0 else "present",
        per_leg_count={n: len(legs[n]["claims"]) for n in reader.LEG_NAMES},
        malformed_claim_lines={n: legs[n]["claims_malformed"] for n in reader.LEG_NAMES},
        chunk1=chunk1_claims({n: legs[n]["claims"] for n in reader.LEG_NAMES})
        if total_claims else None)
    report["claims"]["note"] = ("chunk-1 attribution by FIRST log occurrence per layer "
                                "(stage-0 thread ordering); tok cross-check recorded; "
                                "claims never influence the class")
    if total_claims:
        first = claims_first({n: legs[n]["claims"] for n in reader.LEG_NAMES})
        report["claims"]["tok_cross_check"] = {
            n: {str(l): first[n][l]["tok"] for l in CHUNK1_LAYERS if l in first[n]}
            for n in reader.LEG_NAMES}

    row = reader.select_row(f_match, s_match, near_tie, g_match)
    report["verdict"] = dict(primary_pair=reader.PRIMARY, F=f_match, S=s_match,
                             S_near_tie=near_tie, G_informative_match=g_match,
                             selected_row=row)
    if row == 6:
        cls = "identical"
    elif row in (1, 2, 3):
        cls = "mismatch"
    elif row in (4, 5):
        cls = "ambiguous"
    else:
        report["class"] = "invalid"
        report["reasons"].append("verdict_uncomputable")
        report["exit_code"] = 2
        return report
    report["class"] = cls
    report["exit_code"] = 0
    report["reader_reference"]["selected_row"] = row
    return report


def adjudicate(outcome: dict) -> str:
    try:
        d = Path(str(outcome.get("dir", "")))
        if not d.is_dir():
            cls = "invalid"
            res = {"class": "invalid", "reasons": ["missing_attempt_dir"]}
        else:
            res = analyze_arm(d)
            cls = res["class"]
        if cls == "cut":
            cls = "invalid"
            res.setdefault("reasons", []).append("cut_downgraded_to_invalid")
        if cls not in ("mismatch", "identical", "ambiguous", "invalid", "unknown"):
            res.setdefault("reasons", []).append("unsupported_class_downgraded")
            res["class"] = cls = "unknown"
        ev = outcome.get("step2_out")
        out = Path(ev) if ev else (d / "records" / "step2_adjudication.json" if d.is_dir() else None)
        if out is not None:
            payload = dict(variant=outcome.get("variant"),
                           analyzer_sha256=sha256_file(Path(__file__).resolve()),
                           reader_sha256=READER_SHA256,
                           verdict=res)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=1))
        return cls
    except Exception as exc:
        try:
            ev = outcome.get("step2_out")
            if ev:
                Path(ev).parent.mkdir(parents=True, exist_ok=True)
                Path(ev).write_text(json.dumps({"class": "unknown", "reasons": [repr(exc)]}, indent=1))
        except Exception:
            pass
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--attempt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = analyze_arm(a.attempt_dir)
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    print(text)
    if res["class"] in ("mismatch", "identical", "ambiguous"):
        return 0
    return res.get("exit_code", 2)


if __name__ == "__main__":
    sys.exit(main())
