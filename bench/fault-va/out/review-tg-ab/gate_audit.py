#!/usr/bin/env python3
"""Audit helper for the 2026-11-29 quality-gate window: does the scored token in every TSV row equal
the ids file's next token (i.e. is the TSV a function of this input), and what does the file's
numeric precision actually resolve?"""
import json, hashlib, sys

ROOT = "/mnt/srcds/Strata"
RUNS = ROOT + "/bench/fault-va/out/quality-gates-20261129"
REF = ROOT + "/bench/ab-v0210/quality/out/BISECT-v0236.tsv"
st = json.load(open(ROOT + "/data/quant_quality/v1/set.ids.json"))

def rows_of(path):
    lines = open(path).read().splitlines()
    segs = json.load(open(path + ".seg.json"))["segments"]
    return lines, segs

def check_ids(path):
    lines, segs = rows_of(path)
    tot = bad = 0
    for s in segs:
        ids = [x for x in st["segments"] if x["name"] == s["name"]][0]["ids"]
        rows = lines[s["first_line"]:s["end_line"]]
        b = 0
        for j, row in enumerate(rows):
            tg = int(row.split("\t")[1])
            if j + 1 < len(ids) and tg != ids[j + 1]:
                b += 1
        print("  %-13s rows %4d ids %4d mismatch %d" % (s["name"], len(rows), len(ids), b))
        tot += len(rows); bad += b
    print("  total %d rows, %d mismatch" % (tot, bad))

if __name__ == "__main__":
    for p in [RUNS + "/P0.tsv", RUNS + "/P1.tsv", RUNS + "/P2.tsv", REF]:
        print(p.replace(ROOT + "/", ""), hashlib.sha256(open(p, "rb").read()).hexdigest()[:16])
        check_ids(p)
