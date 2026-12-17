#!/usr/bin/env python3
"""Quality gate check on `python tools/quant_quality.py compare REF.tsv RUN.tsv` output read from stdin: exits 0 only when all four bars pass, non-zero otherwise. The four limits are the operator's recorded decision of 2026-11-22, copied verbatim from run/qgate-0218port.sh line 6; they were not chosen by an agent.

Usage: python tools/quant_quality.py compare REF.tsv RUN.tsv | python tools/quant_quality_gate_check.py
Bars: perplexity delta <= 0.5%, KL mean <= 0.02, KL p99 <= 1.0, top-1 agreement >= 99%.

Strict mode (opt-in, a different command shape):
    python tools/quant_quality_gate_check.py --strict-json STRICT.json [--expect-ids-sha256 SHA] [--expect-sha256 SHA]...
        Reads the strict document tools/quant_quality.py compare --strict-coverage wrote.  The four bars are measured on
        that document's unrounded numbers (no table rounding) and compared inclusively.  The offline strict coverage is
        never a clearance: the integrated campaign stays fail-closed unavailable, and the exit code stays non-zero,
        unless the document itself carries matched engine and helper pins, helper-on usage for every leg, and effective
        pass evidence - which the offline path does not produce and does not claim.  A document missing the strict
        coverage fields refuses before any number is read.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys

DPPL_MAX_PCT = 0.5
KL_MEAN_MAX = 0.02
KL_P99_MAX = 1.0
TOP1_MIN_PCT = 99.0


def overall_rows(text):
    rows = []
    for line in text.splitlines():
        fields = line.split()
        at = next((i for i, tok in enumerate(fields) if i > 0 and tok == "all"), None)
        if at is None or len(fields) - at - 1 < 6:
            continue
        rows.append((" ".join(fields[:at]), fields[at + 1:at + 7]))
    return rows


def reference_name(text):
    for line in text.splitlines():
        if line.startswith("reference:"):
            return line.split(":", 1)[1].strip()
    return ""


def to_float(field, percent):
    if percent:
        if not field.endswith("%"):
            raise ValueError("no percent sign")
        field = field[:-1]
    value = float(field)
    if not math.isfinite(value):
        raise ValueError("not a finite number")
    return value


def negative(value):
    return value < 0.0 or (value == 0.0 and math.copysign(1.0, value) < 0.0)


# ---------------------------------------------------------------------------------- strict mode (opt-in)
BAR_SPECS = (("perplexity delta", "<=", "0.5%"), ("KL mean", "<=", "0.02"),
             ("KL p99", "<=", "1.0"), ("top-1 agreement", ">=", "99.0%"))
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class StrictRefusal(Exception):
    """The strict document cannot be used as evidence: refuse before reading any number."""


def _finite(value, what):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise StrictRefusal(f"{what} is missing or not a number ({value!r})")
    value = float(value)
    if not math.isfinite(value):
        raise StrictRefusal(f"{what} is not a finite number ({value!r})")
    return value


def load_strict(path):
    try:
        raw = open(path, "rb").read()
    except OSError as e:
        raise StrictRefusal(f"{path}: cannot be read ({e})")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise StrictRefusal(f"{path}: not readable JSON ({e})")
    if not isinstance(doc, dict):
        raise StrictRefusal(f"{path}: not a JSON object")
    return doc, hashlib.sha256(raw).hexdigest()


def strict_coverage_check(doc, expect_ids_sha256=None, expect_sha256=None):
    """The coverage the document claims, re-checked: it must say strict was on, name both arms distinctly, carry each
    arm's bytes and .seg.json sha256, and claim exact keys for both."""
    sc = doc.get("strict_coverage")
    if not isinstance(sc, dict):
        raise StrictRefusal("strict_coverage block missing: this is not a --strict-coverage document, so no offline "
                            "coverage is proven and nothing is scored")
    if sc.get("enabled") is not True:
        raise StrictRefusal("strict_coverage.enabled is not true")
    ids = sc.get("ids")
    if not isinstance(ids, dict) or not isinstance(ids.get("sha256"), str) or not HEX64.match(ids["sha256"]):
        raise StrictRefusal("strict_coverage.ids.sha256 missing or not 64 hex characters")
    if expect_ids_sha256 and ids["sha256"] != expect_ids_sha256.strip().lower():
        raise StrictRefusal(f"ids sha256 is {ids['sha256']}, the expected one is {expect_ids_sha256.strip().lower()}")
    segs = sc.get("segments")
    if not isinstance(segs, list) or not segs:
        raise StrictRefusal("strict_coverage.segments missing or empty")
    for s in segs:
        if not isinstance(s, dict) or not isinstance(s.get("name"), str) or not s["name"]:
            raise StrictRefusal("strict_coverage.segments carries an entry without a name")
        if not isinstance(s.get("expected_keys"), int) or s["expected_keys"] < 1:
            raise StrictRefusal(f"segment '{s['name']}': expected_keys missing or not a positive integer")
    arms = sc.get("arms")
    if not isinstance(arms, list) or len(arms) != 2:
        raise StrictRefusal(f"strict_coverage.arms has {len(arms) if isinstance(arms, list) else 'no'} entries, need "
                            f"exactly 2 (reference, run)")
    roles = [a.get("role") if isinstance(a, dict) else None for a in arms]
    if roles != ["reference", "run"]:
        raise StrictRefusal(f"strict_coverage.arms roles are {roles}, need ['reference', 'run'] in that order")
    for arm in arms:
        if not isinstance(arm.get("path"), str) or not arm["path"]:
            raise StrictRefusal(f"{arm['role']}: no path")
        if not isinstance(arm.get("sha256"), str) or not HEX64.match(arm["sha256"]):
            raise StrictRefusal(f"{arm['role']}: sha256 missing or not 64 hex characters")
        if arm.get("keys") != "exact":
            raise StrictRefusal(f"{arm['role']}: keys is {arm.get('keys')!r}, need 'exact': the keys were not verified")
        if not isinstance(arm.get("rows"), int) or arm["rows"] < 1:
            raise StrictRefusal(f"{arm['role']}: rows missing or not a positive integer")
        if list(arm.get("segments") or []) != [s["name"] for s in segs]:
            raise StrictRefusal(f"{arm['role']}: segment list {arm.get('segments')} is not the ids file's "
                                f"{[s['name'] for s in segs]}")
    if os.path.realpath(arms[0]["path"]) == os.path.realpath(arms[1]["path"]):
        raise StrictRefusal(f"both arms name the same file ({arms[0]['path']})")
    if arms[0]["sha256"] == arms[1]["sha256"] and arms[0]["rows"] != arms[1]["rows"]:
        raise StrictRefusal("both arms carry the same sha256 but different row counts: the document is inconsistent")
    want = sum(s["expected_keys"] for s in segs)
    for arm in arms:
        if arm["rows"] != want:
            raise StrictRefusal(f"{arm['role']}: {arm['rows']} rows but the ids file needs {want} keys")
    if expect_sha256:
        if len(expect_sha256) != 2:
            raise StrictRefusal(f"{len(expect_sha256)} --expect-sha256 value(s) for 2 arms: give one per arm, "
                                f"reference first")
        for arm, w in zip(arms, expect_sha256):
            w = w.strip().lower()
            if not HEX64.match(w):
                raise StrictRefusal(f"--expect-sha256 {w!r} is not 64 hex characters")
            if arm["sha256"] != w:
                raise StrictRefusal(f"{arm['role']} sha256 is {arm['sha256']}, the expected one is {w}")
    return sc


def strict_values(doc):
    """The four numbers, from the document's unrounded values - never from the printed table."""
    sc = doc.get("values")
    if not isinstance(sc, dict):
        raise StrictRefusal("values block missing")
    overall = sc.get("all")
    if not isinstance(overall, dict):
        raise StrictRefusal("values.all missing")
    v = {"ppl": _finite(overall.get("ppl"), "values.all.ppl"),
         "ppl_ref": _finite(overall.get("ppl_ref"), "values.all.ppl_ref"),
         "kl": _finite(overall.get("kl"), "values.all.kl"),
         "kl_p99": _finite(overall.get("kl_p99"), "values.all.kl_p99"),
         "top1": _finite(overall.get("top1"), "values.all.top1")}
    if v["ppl_ref"] <= 0.0:
        raise StrictRefusal(f"values.all.ppl_ref is {v['ppl_ref']!r}: a perplexity cannot be <= 0")
    if v["ppl"] <= 0.0:
        raise StrictRefusal(f"values.all.ppl is {v['ppl']!r}: a perplexity cannot be <= 0")
    if not 0.0 <= v["top1"] <= 1.0:
        raise StrictRefusal(f"values.all.top1 is {v['top1']!r}: a share must be in [0, 1]")
    if v["kl"] < 0.0 or v["kl_p99"] < 0.0:
        raise StrictRefusal("a KL divergence is negative: input corrupt or the tool misbehaved")
    segs = sc.get("all", {}).get("positions")
    if not isinstance(segs, int) or segs < 1:
        raise StrictRefusal("values.all.positions missing or not a positive integer")
    v["positions"] = segs
    return v


def integrated_check(doc):
    """The integrated campaign verdict.  The offline strict path writes state 'unavailable', so it never clears; a
    document may only say 'available' when it carries matched engine and helper pins, helper-on usage for every leg,
    and effective pass evidence.  Anything else is fail closed."""
    inte = doc.get("integrated")
    if not isinstance(inte, dict):
        return "unavailable", ["no integrated block: this document proves offline coverage only"]
    if inte.get("state") != "available":
        missing = inte.get("missing")
        why = [str(x) for x in missing] if isinstance(missing, list) and missing else []
        return "unavailable", why or ["integrated block does not say state 'available'"]
    problems = []
    pins = inte.get("pins")
    if not isinstance(pins, dict):
        problems.append("integrated.pins missing")
    else:
        for kind in ("engine", "helper"):
            pair = pins.get(kind)
            if not isinstance(pair, dict):
                problems.append(f"integrated.pins.{kind} missing")
                continue
            ref, run = pair.get("reference"), pair.get("run")
            for role, pin in (("reference", ref), ("run", run)):
                if not isinstance(pin, str) or not HEX64.match(pin):
                    problems.append(f"integrated.pins.{kind}.{role} is not a 64-hex pin")
        if isinstance(pins.get("engine"), dict) and isinstance(pins.get("helper"), dict):
            if not (HEX64.match(str(pins["engine"].get("reference"))) and HEX64.match(str(pins["engine"].get("run")))
                    and HEX64.match(str(pins["helper"].get("reference"))) and HEX64.match(str(pins["helper"].get("run")))):
                problems.append("a pin is not 64 hex characters")
            elif pins.get("matched") is not True:
                problems.append("integrated.pins.matched is not true: the pins are not shown to be matched")
    legs = inte.get("legs")
    if not isinstance(legs, list) or not legs:
        problems.append("integrated.legs missing or empty: no helper usage is shown")
    else:
        for i, leg in enumerate(legs):
            if not isinstance(leg, dict):
                problems.append(f"integrated.legs[{i}] is not an object")
                continue
            if not isinstance(leg.get("name"), str) or not leg["name"]:
                problems.append(f"integrated.legs[{i}] has no name")
            if leg.get("helper") is not True:
                problems.append(f"integrated.legs[{i}]: helper is {leg.get('helper')!r}, not true")
            if not isinstance(leg.get("effective_pass"), bool) or leg.get("effective_pass") is not True:
                problems.append(f"integrated.legs[{i}]: no effective pass evidence")
    return ("available" if not problems else "unavailable"), problems


def strict_report(doc, expect_ids_sha256=None, expect_sha256=None):
    """All four bars plus the integrated verdict.  Returns (ok, lines)."""
    sc = strict_coverage_check(doc, expect_ids_sha256, expect_sha256)
    vals = strict_values(doc)
    state, problems = integrated_check(doc)
    dppl = (vals["ppl"] - vals["ppl_ref"]) / vals["ppl_ref"] * 100.0
    measured = (("perplexity delta", dppl, DPPL_MAX_PCT, "<="),
                ("KL mean", vals["kl"], KL_MEAN_MAX, "<="),
                ("KL p99", vals["kl_p99"], KL_P99_MAX, "<="),
                ("top-1 agreement", 100.0 * vals["top1"], TOP1_MIN_PCT, ">="))
    lines, ok = [], True
    lines.append("strict coverage: ids sha256 %s, %d segments, %d keys per arm, both arms exact"
                 % (sc["ids"]["sha256"], len(sc["segments"]), vals["positions"]))
    for (name, op, limit), (_, value, bound, _) in zip(BAR_SPECS, measured):
        # inclusive, on the unrounded number: a value that only rounds into the bar fails
        good = value <= bound if op == "<=" else value >= bound
        ok = ok and good
        lines.append("%-17s limit %s %-6s measured %+12.6f  %s" % (name, op, limit, value, "PASS" if good else "FAIL"))
    if state != "available":
        ok = False
        lines.append("integrated campaign: UNAVAILABLE (fail-closed) - " + "; ".join(problems))
        lines.append("strict coverage alone is not a helper-on clearance: no matched pins, no helper usage, no "
                     "effective pass evidence")
    else:
        lines.append("integrated campaign: available - matched pins, helper usage and effective pass evidence present")
    lines.append("QUALITY GATE " + ("PASS" if ok else "FAIL"))
    return ok, lines


def strict_main(argv):
    ap = argparse.ArgumentParser(description="Strict quality gate on a tools/quant_quality.py compare "
                                             "--strict-coverage document.")
    ap.add_argument("--strict-json", required=True)
    ap.add_argument("--expect-ids-sha256")
    ap.add_argument("--expect-sha256", action="append")
    a = ap.parse_args(argv)
    try:
        doc, doc_sha = load_strict(a.strict_json)
        ok, lines = strict_report(doc, a.expect_ids_sha256, a.expect_sha256)
    except StrictRefusal as e:
        print("QUALITY GATE FAIL (strict document refused: %s)" % e)
        return 2
    for line in lines:
        print(line)
    print("strict document sha256 " + doc_sha)
    return 0 if ok else 1


def main():
    if len(sys.argv) > 1:
        return strict_main(sys.argv[1:])
    text = sys.stdin.read()
    rows = overall_rows(text)
    row = rows[0] if len(rows) == 1 else None
    ref_path = reference_name(text)
    ref_name = os.path.basename(ref_path) if ref_path else ""
    run_name = row[0] if row is not None else ""
    why = ""
    if row is None:
        why = "found %d overall 'all' rows in compare output, need exactly 1" % len(rows)
    elif not ref_name:
        why = "reference line missing or names nothing"
    elif ref_name == run_name or ref_name[:40] == run_name:
        why = "reference names the run itself (%s): a file compared with itself" % run_name
    values = {}
    for key, idx, percent in (("top1", 1, True), ("kl", 2, False), ("p99", 3, False),
                              ("ppl", 4, False), ("ppl_ref", 5, False)):
        try:
            if row is None:
                raise ValueError(why)
            values[key] = to_float(row[1][idx], percent)
        except (ValueError, IndexError):
            values[key] = None
    dppl = None
    if values["ppl"] is not None and values["ppl_ref"]:
        dppl = (values["ppl"] - values["ppl_ref"]) / values["ppl_ref"] * 100.0

    bars = (
        ("perplexity delta", "<=", "0.5%", dppl, DPPL_MAX_PCT, "PPL or PPL ref missing or unparsable"),
        ("KL mean", "<=", "0.02", values["kl"], KL_MEAN_MAX, "KL field missing or unparsable"),
        ("KL p99", "<=", "1.0", values["p99"], KL_P99_MAX, "KL p99 field missing or unparsable"),
        ("top-1 agreement", ">=", "99.0%", values["top1"], TOP1_MIN_PCT, "top-1 field missing or unparsable"),
    )
    ok = True
    for name, op, limit, value, bound, reason in bars:
        bad = why
        if not bad and name in ("KL mean", "KL p99") and value is not None and negative(value):
            bad = "negative value %+0.4f cannot occur for this metric: input corrupt or the tool misbehaved" % value
        if value is None or bad:
            ok = False
            print("%-17s limit %s %-6s measured unreadable    FAIL (%s)" % (name, op, limit, bad or reason))
            continue
        good = value <= bound if op == "<=" else value >= bound
        ok = ok and good
        print("%-17s limit %s %-6s measured %+10.4f  %s" % (name, op, limit, value, "PASS" if good else "FAIL"))
    print("QUALITY GATE " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
