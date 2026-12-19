#!/usr/bin/env python3
# compare-ws2-port-ab.py - the WS2 PORT A/B analysis: cold passes (0 reused) from each leg's
# own elog byte ranges, DFlash2 acceptance per request, per-shape CHAMP-A vs PORT-B deltas
# judged against the WS0 variance floor, the plan's promote rule (decode AND prompt >=
# baseline within variance), cross-arm reply shas, and the memory block beside every speed
# number (the standing rule).
#
# Usage: python compare-ws2-port-ab.py [WINDOW_DIR]
#   default WINDOW_DIR = bench/ab-v0210/rpcprof/out/ws2-port-ab (the run-ws2-port-ab-window.sh dir)
#   the WS0 window also parses (CHAMP-A/CHAMP-B, identical arms) - the parse test path.
import json, re, pathlib, sys
# R3: skip legs the gate invalidated (sibling .INVALID); reuse the existing selector.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "fault-va"))
from leg_records import is_invalidated  # noqa: E402

RPC = pathlib.Path("/mnt/srcds/Strata/bench/ab-v0210/rpcprof")
W = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else RPC / "out/ws2-port-ab"

# THE GATES (the WS0 baseline window, journal/ws0-baseline-2026-12-05.md): the identical-arm
# variance floor. The plan's promote rule: decode AND prompt both >= baseline within variance.
FLOOR_PP, FLOOR_TG = 1.1, 0.6

leg_re = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+), (\d+) checkpoints")
acc_re = re.compile(r"drafts accepted (\d+) of (\d+)")

legs = []
for p in sorted(W.glob("*.json")):
    if is_invalidated(str(p)):
        continue
    try:
        d = json.loads(p.read_text())
    except Exception:
        continue
    if all(k in d for k in ("arm", "requests", "leg")):
        legs.append(d)
print(f"window: {W}")
print(f"leg records: {len(legs)}  (arms: {sorted(set(d['arm'] for d in legs))})")
if not legs:
    sys.exit("no leg records - run the window first")

rows = {}
for d in sorted(legs, key=lambda x: (x["leg"], x["arm"])):
    elog = pathlib.Path(d["elog"]).read_bytes().replace(b"\x00", b"")
    key = (d["leg"], d["arm"])
    for r in d["requests"]:
        seg = elog[r["elog_start"]:r["elog_end"]].decode("utf-8", "replace")
        for ln in seg.splitlines():
            m = leg_re.search(ln)
            if not m:
                continue
            acc = int(m.group(9))
            accn = int(m.group(10))
            rows.setdefault(key, []).append({
                "req": r["index"], "reused": int(m.group(2)), "read": int(m.group(3)),
                "ntok": int(m.group(1)), "pp": float(m.group(5)),
                "ngen": int(m.group(6)), "tg": float(m.group(8)),
                "acc": acc, "accn": accn,
            })

def fmt(x): return f"{x:.1f}"

print("\n=== THE COLD PASSES (0 reused) + cached pairs, per leg (accept = drafts accepted) ===")
table = {}
for (leg, arm) in sorted(rows):
    passes = rows[(leg, arm)]
    cold = [p for p in passes if p["reused"] == 0]
    cached = [p for p in passes if p["reused"] > 0]
    print(f"\n{leg} {arm}:")
    for p in cold:
        ar = f" {p['acc']}/{p['accn']}" if p["accn"] else ""
        print(f"  COLD  req{p['req']}: {p['ntok']} tok, PP {fmt(p['pp'])} t/s, {p['ngen']} gen, TG {fmt(p['tg'])} t/s{ar}")
    for p in cached:
        ar = f" {p['acc']}/{p['accn']}" if p["accn"] else ""
        print(f"  cached req{p['req']}: {p['reused']} reused + {p['read']} read, PP {fmt(p['pp'])} t/s, "
              f"{p['ngen']} gen, TG {fmt(p['tg'])} t/s{ar}")
    if cold:
        table.setdefault(leg, {})[arm] = cold[0]

ARMS = sorted(set(a for t in table.values() for a in t))
if len(ARMS) != 2:
    sys.exit(f"expected exactly 2 arms in the cold table, got {ARMS}")
A, B = ARMS[0], ARMS[1]

print(f"\n=== THE A/B TABLE (cold pass; {A} vs {B}; gates: dPP >= -{FLOOR_PP}%, dTG >= -{FLOOR_TG}%) ===")
print(f"{'shape':8s} {'A PP':>8s} {'B PP':>8s} {'dPP%':>7s} {'A TG':>7s} {'B TG':>7s} {'dTG%':>7s} "
      f"{'A acc':>9s} {'B acc':>9s} {'PP':>3s} {'TG':>3s}")
all_pass = True
for leg in sorted(table):
    if A not in table[leg] or B not in table[leg]:
        print(f"{leg:8s}  (incomplete: arms present {sorted(table[leg])})")
        continue
    a, b = table[leg][A], table[leg][B]
    dpp = (b["pp"] / a["pp"] - 1) * 100 if a["pp"] else 0.0
    dtg = (b["tg"] / a["tg"] - 1) * 100 if a["tg"] else 0.0
    # THE PROMOTE RULE (the plan): decode AND prompt both >= baseline within variance:
    # B must not be more than the floor BELOW A on either axis.
    gpp = "OK" if dpp >= -FLOOR_PP else "FAIL"
    gtg = "OK" if dtg >= -FLOOR_TG else "FAIL"
    if gpp != "OK" or gtg != "OK":
        all_pass = False
    aa = f"{a['acc']}/{a['accn']}" if a["accn"] else "-"
    ba = f"{b['acc']}/{b['accn']}" if b["accn"] else "-"
    print(f"{leg:8s} {a['pp']:8.1f} {b['pp']:8.1f} {dpp:+6.2f}% {a['tg']:7.1f} {b['tg']:7.1f} {dtg:+6.2f}% "
          f"{aa:>9s} {ba:>9s} {gpp:>3s} {gtg:>3s}")

# DFlash2 acceptance sanity: no collapsed drafter on either arm (>= 20% accepted, and the
# line present at all - a missing line means the drafter never engaged).
print("\n=== THE DFLASH2 ACCEPTANCE CHECK (a collapsed/absent drafter fails the boot) ===")
acc_fail = False
for (leg, arm) in sorted(rows):
    for p in rows[(leg, arm)]:
        rate = p["acc"] / p["accn"] * 100 if p["accn"] else None
        if rate is None:
            print(f"  {leg} {arm} req{p['req']}: NO acceptance line - the drafter did not engage")
            acc_fail = True
        elif rate < 20.0:
            print(f"  {leg} {arm} req{p['req']}: acceptance {p['acc']}/{p['accn']} = {rate:.1f}% - COLLAPSED")
            acc_fail = True
if not acc_fail:
    rates = [p["acc"] / p["accn"] * 100 for v in rows.values() for p in v if p["accn"]]
    print(f"  all passes carry a live drafter; acceptance band {min(rates):.1f}%-{max(rates):.1f}% "
          f"(the champion's WS0 band was 65-76%)")

# Cross-arm reply shas: identical arms matched 6/6 in WS0 (the determinism floor). For the
# port A/B a MATCH is bitwise-evidence on that path; a MISMATCH is expected to be covered by
# the quality gate (item 6), so it is REPORTED, not gated, here.
print("\n=== CROSS-ARM REPLY SHAS ===")
shas = {}
for d in legs:
    for r in d["requests"]:
        shas.setdefault((d["leg"], r["index"]), {})[d["arm"]] = r["response_sha256"][:16]
match = mismatch = 0
for k in sorted(shas):
    v = shas[k]
    if len(v) == 2:
        if len(set(v.values())) == 1:
            match += 1
            print(f"  {k[0]:8s} req{k[1]}: MATCH   {v[A]}")
        else:
            mismatch += 1
            print(f"  {k[0]:8s} req{k[1]}: MISMATCH A={v[A]} B={v[B]} (port diverged - the quality gate arbitrates)")
print(f"  totals: {match} match / {mismatch} mismatch")

# Memory beside speed (the standing rule): the per-leg mem blocks.
print("\n=== MEMORY PER LEG (max_rss / min_avail / swap MiB + per-card VRAM MiB) ===")
for d in sorted(legs, key=lambda x: (x["leg"], x["arm"])):
    m = d.get("mem") or {}
    vram = m.get("max_vram_mib") or {}
    vs = " ".join(f"{k}={v}" for k, v in sorted(vram.items()))
    print(f"  {d['leg']:8s} {d['arm']:8s}: rss {m.get('max_rss_mib','-')} avail {m.get('min_avail_mib','-')} "
          f"swap {m.get('max_swap_used_mib','-')} | {vs}")

print("\n=== VERDICT ===")
if len(ARMS) == 2 and not all_pass:
    print(f"  SPEED GATE: FAIL - at least one shape is below the floor on PP or TG (see the table)")
elif len(ARMS) == 2:
    print(f"  SPEED GATE: PASS - every shape within the floor on both axes (dPP >= -{FLOOR_PP}%, dTG >= -{FLOOR_TG}%)")
if acc_fail:
    print("  DFLASH2 ACCEPTANCE: FAIL - see above")
else:
    print("  DFLASH2 ACCEPTANCE: PASS")
print("  NOTE: this verdict is the SPEED+DRAFTER slice only. The full promote decision also needs")
print("  the quality KL gate (quant_quality.py REF+RUN) and the operator's word - the agent promotes nothing.")
