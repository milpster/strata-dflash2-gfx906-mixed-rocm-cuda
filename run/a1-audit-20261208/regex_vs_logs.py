#!/usr/bin/env python3
"""Audit 2026-12-08: test the shipped supervisor regexes against real log lines."""
import re, sys
from pathlib import Path

ROOT = Path("/mnt/srcds/Strata")
OLD_GEN = re.compile(r"^\[strata\] .+: [0-9,]+ of (?:budget|max) ")
NEW_GEN = re.compile(
    r"^\[strata\] (?:[^\n]+: [0-9,]+ of (?:budget|max) "
    r"|thinking limited to [0-9,]+ of max_tokens [0-9,]+ so the answer has room"
    r"|thinking capped at [0-9,]+ of max_tokens [0-9,]+ to leave room for the answer"
    r" \(budget [0-9,]+\))")
DONE = re.compile(r"^\[strata\] done: ")
REQ_DONE = re.compile(r"strata serve: prompt [0-9,]+ tokens")
READ_TICK = re.compile(r"reading the prompt: ([0-9,]+ of [0-9,]+) tokens")

def lines(p):
    return Path(p).read_bytes().replace(b"\0", b"").decode("utf-8", "replace").splitlines()

def show(path, label):
    L = lines(path)
    print(f"--- {label}: {path} ({len(L)} lines)")
    real = {
        "DONE":      next((l for l in L if l.startswith("[strata] done: ")), None),
        "READ_TICK": next((l for l in L if "reading the prompt:" in l), None),
        "CAPPED":    next((l for l in L if "thinking capped at" in l), None),
        "LIMITED":   next((l for l in L if "thinking limited to" in l), None),
        "PHASE_TICK":next((l for l in L if re.search(r"^\[strata\] [a-z ]+: [0-9,]+ of (budget|max) ", l)), None),
    }
    for k, v in real.items():
        if v is None:
            print(f"  {k:10s} NONE")
            continue
        print(f"  {k:10s} {v[:150]}")
        print(f"  {'':10s} DONE={bool(DONE.search(v))} NEW_GEN={bool(NEW_GEN.search(v))} "
              f"OLD_GEN={bool(OLD_GEN.search(v))} READ_TICK={bool(READ_TICK.search(v))} "
              f"REQ_DONE={bool(REQ_DONE.search(v))}")

engine = ROOT/"logs/engine-prod-champion-20261129.log"
gen1 = ROOT/"logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261208-193720-409516.log"
gen2 = ROOT/"logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261208-194950-690315.log"
show(gen1, "KILLED GENERATION (gen 1, 19:37-19:49)")
show(gen2, "LIVE GENERATION (gen 2)")
show(engine, "ENGINE STDERR (champion)")

# Sweep: how many lines of each log each pattern matches, and any line NEW patterns
# match that are NOT the expected emitter.
for p, label in ((gen1, "gen1"), (gen2, "gen2"), (engine, "engine")):
    L = lines(p)
    print(f"--- sweep {label}: DONE={sum(bool(DONE.search(l)) for l in L)} "
          f"NEW_GEN={sum(bool(NEW_GEN.search(l)) for l in L)} "
          f"OLD_GEN={sum(bool(OLD_GEN.search(l)) for l in L)} "
          f"REQ_DONE={sum(bool(REQ_DONE.search(l)) for l in L)}")
    odd = [l for l in L if NEW_GEN.search(l) and not
           (re.search(r"^\[strata\] [a-z ]+: [0-9,]+ of (budget|max) ", l)
            or l.startswith("[strata] thinking limited to ")
            or l.startswith("[strata] thinking capped at "))]
    print(f"    NEW_GEN matches outside the three emitters: {len(odd)}")
    for l in odd[:5]:
        print("      " + l[:150])
