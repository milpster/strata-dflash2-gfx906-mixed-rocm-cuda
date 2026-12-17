#!/usr/bin/env python3
"""Quality gate check on `python tools/quant_quality.py compare REF.tsv RUN.tsv` output read from stdin: exits 0 only when all four bars pass, non-zero otherwise. The four limits are the operator's recorded decision of 2026-11-22, copied verbatim from run/qgate-0218port.sh line 6; they were not chosen by an agent.

Usage: python tools/quant_quality.py compare REF.tsv RUN.tsv | python tools/quant_quality_gate_check.py
Bars: perplexity delta <= 0.5%, KL mean <= 0.02, KL p99 <= 1.0, top-1 agreement >= 99%.
"""
import math
import os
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


def main():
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
