#!/usr/bin/env python3
"""records.py — consolidated leg-metrics ledger + best-ever comparison.

Scans ab9_driver json legs under out/ dirs, extracts judge metrics from each
leg's elog byte range, and emits one consolidated table. With --update it
also maintains records.json (best-ever per leg+metric with full provenance)
and flags NEW RECORD / REGRESSION vs it. Deterministic prompts mean legs are
comparable across arms/windows ONLY when their sha256 matches — mismatches
are surfaced, never silently compared.

PER-PASS RULE (2026-12-05, harness defect 1 of the s1-vs-s3 ruling). A leg's
elog byte window can hold more than one serve pass. The FIRST pass is the COLD
pass: its judge line reads "0 reused", because the leg booted on a fresh cache
and had to read the whole prompt. Every later pass is WARM. This file used to
take max() of tok/s over every pass in the window, which paired S1's WARM
tg200k pass (42.0 tok/s) against S3's COLD one (42.6) and manufactured a
"+1.43 %" cell that neither arm's same-phase pass supported. It now reports one
row per pass, names the phase on every row, and compares like phase with like:
the cold-pass block at the end is the only place two arms sit side by side.

Usage:
  records.py [dirs ...]                  # per-pass table + cold-pass A/B
  records.py --update [dirs ...]         # also refresh records.json + verdicts
  records.py --assert-passes [dirs ...]  # gate: every leg's window must hold
                                         # exactly the passes its request loop
                                         # implies; exit 1 (VOID) on mismatch

Comparability note: boot-order/disk-tier state is a known confound (the 80k
leg measured 56–244 tps across boots of identical config). The table keeps
per-arm rows so readers see the spread, not just the best.

Known issue (2026-12-06, G3 phase-1 verdict): M2-OFF/R2-ON legs (the
"nohelper" arms) drift at temperature 0 — the 2026-12-05 live phase measured
3/8 unique completion shas on STRATA_PREFILL_CPU_SHARE=auto, 1/8 with
CONTROL_ATOMICS=1, and 0/8 deterministic (cs0). Helper-ON legs are clean: the
2026-12-06 phase-1 A/A window re-measured 13/13 byte-identical
(P(0.625^13) = 0.22% — the drift is confined to the M2-off path). So a sha
mismatch on a helper-off leg is the KNOWN M2-off drift, not a harness defect:
annotate it as such and never hold a helper-off leg to a helper-on sha
expectation.
"""
import json
import re
import sys
from pathlib import Path

RPC = Path(__file__).resolve().parent
OUT_ROOT = RPC / "out"
RECORDS = RPC / "records.json"

JUDGE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of (\d+))? read in "
    r"(\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)"
)

# A prefill leg sends ONE request, but the engine replays the finished
# conversation once inside that same request (measured 2026-12-05: pp8k-A req0
# wall 51.9 s = pass0 38.0 s + 6.9 s read/gen + pass1 0.3 s + 5.8 s, both passes
# inside req0's byte range). So its window carries one more pass than it has
# requests. Every tg leg carries exactly one pass per request. Both land on 2
# for the s1s3 window's shapes; the arithmetic is derived from the loop, never
# hardcoded to 2, so a shape with a different request count still checks out.
PREFILL_ENGINE_REPLAYS = 1


def read_window(rec: dict):
    """The leg's elog byte slice, NULs stripped, decoded. None if unreadable."""
    elog = Path(rec["elog"])
    if not elog.exists():
        return None
    with elog.open("rb") as f:
        f.seek(rec["elog_start"])
        blob = f.read(rec["elog_end"] - rec["elog_start"])
    return blob.replace(b"\0", b"").decode("utf-8", "replace")


def leg_passes(rec: dict) -> list:
    """Every serve pass in the leg's elog byte window, in log order, phase-labelled.

    A pass is one judge line. The COLD pass is the first one and it must read
    "0 reused": the leg booted on a fresh cache, so it had to read the whole
    prompt. Everything after it is WARM. If the first pass is NOT 0-reused the
    leg was not cold and its first row says so (phase "NOT-COLD") instead of
    quietly labelling a warm read as cold.

    "offset" is the character offset of the judge line inside the decoded,
    NUL-stripped window — enough to point a reader at the line in the elog.
    """
    blob = read_window(rec)
    if blob is None:
        return []
    passes = []
    for i, m in enumerate(JUDGE.finditer(blob)):
        g = m.groups()
        reused = int(g[1])
        if i == 0:
            phase = "cold" if reused == 0 else "NOT-COLD"
        else:
            phase = "warm"
        passes.append({
            "index": i, "offset": m.start(),
            "prompt_tok": int(g[0]), "reused": reused, "read": int(g[2]),
            "read_ms": int(g[4]), "read_tps": float(g[5]),
            "gen_tok": int(g[6]), "gen_ms": int(g[7]), "gen_tps": float(g[8]),
            "phase": phase, "cold": phase == "cold",
        })
    return passes


def leg_metrics(rec: dict) -> dict:
    """Judge rows from the leg's elog window, grouped by generation count.

    KEPT FOR CALLERS, NOT FOR SCORING (port_ab_legs.py imports it and reads
    judge[0] / judge[1] positionally). Output shape is unchanged from before the
    per-pass rewrite: {f"{gen_tok}gen": [row, ...]}, rows in log order with the
    original seven fields and no phase label.

    It deliberately does NOT choose a phase. Anything that picks a number to
    report must use leg_passes()/cold_of(), which label cold vs warm, so a warm
    pass can never be silently paired with a cold one.
    """
    out = {}
    for p in leg_passes(rec):
        row = {
            "prompt_tok": p["prompt_tok"], "reused": p["reused"], "read": p["read"],
            "read_ms": p["read_ms"], "read_tps": p["read_tps"],
            "gen_tok": p["gen_tok"], "gen_ms": p["gen_ms"], "gen_tps": p["gen_tps"],
        }
        out.setdefault(f"{p['gen_tok']}gen", []).append(row)
    return out


def cold_of(leg: dict):
    """The leg's cold pass, or None when the first pass was not a cold read."""
    for p in leg["passes"]:
        if p["cold"]:
            return p
    return None


def load_legs(dirs):
    """Legs from each path. A directory contributes its *.json legs; a FILE path
    contributes just that leg, so the window can gate ONE leg the instant it is
    written instead of re-reading the whole arm."""
    legs = []
    for d in dirs:
        if d.is_file():
            candidates = [d]
        elif d.is_dir():
            # flat records/*.json (legacy) plus per-run records/<RUN_ID>/*.json
            candidates = sorted(d.glob("*.json")) + sorted(d.glob("*/*.json"))
        else:
            continue
        for jf in candidates:
            name = jf.name
            if name.startswith("conf-"):
                continue
            # a leg the gate invalidated must never be consumed (sibling .INVALID exists)
            if (jf.parent / (jf.name + ".INVALID")).exists():
                continue
            try:
                rec = json.loads(jf.read_text())
            except (json.JSONDecodeError, OSError):
                continue  # in-flight window writing a partial line
            if "leg" not in rec or "wall_s" not in rec:
                continue
            legs.append({
                "dir": d.name if d.is_dir() else d.parent.name,
                "arm": rec.get("arm", "?"), "leg": rec["leg"],
                "kind": rec.get("kind", "?"), "rec": rec,
                "walls": rec.get("walls", []), "wall_s": rec["wall_s"],
                "sha": rec.get("sha256", "?")[:12],
                "passes": leg_passes(rec),
                "mem": rec.get("mem") or {},
            })
    return legs


def expected_passes(rec: dict, override=None):
    """How many serve passes this leg's own request loop accounts for.

    Derived, not assumed: one pass per request, plus the engine's in-request
    replay on a prefill leg. --expect-passes overrides it for a shape whose
    loop differs (a future kind that replays twice, say).
    """
    if override is not None:
        return override
    n = len(rec.get("requests") or [])
    return n + (PREFILL_ENGINE_REPLAYS if rec.get("kind") == "prefill" else 0)


# A pass that extends an earlier pass's prompt (the conversation the leg
# itself produced) exceeds it only by the reply's chat-template framing:
# measured 15-18 tokens across every recorded leg with a replay pass
# (80340-80066-256=18, 1107-577-512=18, 342-292-34=16). 64 keeps headroom
# and stays orders below any real prefix mismatch (thousands of tokens).
REPLAY_SLACK_TOKENS = 64


def foreign_passes(passes: list) -> list:
    """Passes whose prompt prefix is not this leg's own traffic.

    A pass belongs to this leg if its prompt_tok duplicates another pass's
    (the same request re-read: a warm repeat, or the server-side retry of a
    poisoned tail) or extends it by no more than that pass's generated reply
    plus REPLAY_SLACK_TOKENS (the prefill replay of the finished
    conversation). A pass matching NEITHER rule carries a prefix this leg
    never sent - traffic from another client that landed inside the leg's
    byte window. Only those passes earn the "foreign" label.

    The FIRST pass anchors the leg's own prefix: the harness opens the byte
    window when it sends its request, so the earliest pass is the leg's cold
    read, and a lone 2-pass window (warm repeat of one prompt) must not flag
    the cold pass for having no earlier pass to match. When the order or the
    size of the window makes a pass ambiguous, the NEUTRAL label wins - the
    split exists to stop calling legitimate retry/replay traffic foreign,
    and the leg is VOID (exit 1) under either label anyway.
    """
    if len(passes) < 2:
        return []
    foreign = []
    for p in passes:
        if p is passes[0]:
            continue  # the first pass anchors the leg's own prefix (see below)
        own = False
        for q in passes:
            if q is p:
                continue
            if p["prompt_tok"] == q["prompt_tok"]:
                own = True  # same request re-read (retry of the leg's own prompt)
                break
            if (q["prompt_tok"] < p["prompt_tok"]
                    <= q["prompt_tok"] + q["gen_tok"] + REPLAY_SLACK_TOKENS):
                own = True  # replay of a conversation this leg itself produced
                break
        if not own:
            foreign.append(p)
    return foreign


def pass_mismatch(rec: dict, passes: list) -> str:
    """Short label for a window whose pass count the loop does not account for.

    The self-cancel #879 brief (2026-12-06, R3) split the semantics:
      "unexpected extra passes" is the NEUTRAL label for ANY leg whose window
        carries more passes than the protocol expects - it includes the
        legitimate server-side retry + replay of a poisoned tail (the
        cs0-fixed-run2 shape: every extra pass re-reads the leg's OWN prompt).
      "foreign pass" is reserved for a pass whose prompt matches no prefix
        of this leg at all (foreign_passes).
      "missing pass(es)" names a short window; it is never "foreign".
    """
    want, got = expected_passes(rec), len(passes)
    if got > want:
        fr = foreign_passes(passes)
        if fr:
            return ("foreign pass in pass "
                    + "+".join(str(p["index"]) for p in fr)
                    + " (prompt " + "/".join(str(p["prompt_tok"]) for p in fr)
                    + " matches no prefix this leg sent)")
        return f"unexpected extra passes ({got - want:+d})"
    return f"missing pass(es) ({got - want:+d})"


def print_table(legs):
    print(f"{'leg':<11}{'pass':<5}{'arm':<7}{'prompt_tok':>11}{'reused':>9}"
          f"{'rd_tps':>9}{'gen_tps':>9}{'wall_s':>8}  {'sha':<13} dir")
    for lg in sorted(legs, key=lambda x: (x["leg"], x["arm"], 0)):
        if not lg["passes"]:
            print(f"{lg['leg']:<11}{'-':<5}{lg['arm']:<7}{'':>11}{'':>9}"
                  f"{'':>9}{'':>9}{lg['wall_s']:>8.1f}  {lg['sha']:<13} {lg['dir']}"
                  f"   (no judge line in the elog window)")
            continue
        for p in lg["passes"]:
            print(f"{lg['leg']:<11}{p['index']:<5}{lg['arm']:<7}"
                  f"{p['prompt_tok']:>11}{p['reused']:>9}"
                  f"{p['read_tps']:>9.1f}{p['gen_tps']:>9.1f}"
                  f"{lg['wall_s']:>8.1f}  {lg['sha']:<13} {lg['dir']}")


def print_cold_ab(legs):
    """The only place two arms are compared: cold pass against cold pass.

    Two arms that did not both produce a cold pass are not compared at all.
    A warm pass is never paired with a cold one — that pairing is the defect
    this block exists to make impossible.
    """
    by_leg = {}
    for lg in legs:
        by_leg.setdefault(lg["leg"], []).append(lg)
    rows = []
    for leg, group in sorted(by_leg.items()):
        group = sorted(group, key=lambda x: x["arm"])
        if len(group) != 2:
            continue
        a, b = group
        ca, cb = cold_of(a), cold_of(b)
        if ca is None or cb is None:
            bad = [x["arm"] for x, c in ((a, ca), (b, cb)) if c is None]
            rows.append(f"{leg:<11}  NOT COMPARED: no cold pass for {', '.join(bad)}")
            continue
        # A leg that fails the pass-count check carries passes the loop does not
        # account for - labelled by kind (#879 brief R3): the neutral "unexpected
        # extra passes" (a server-side retry + replay has this shape), "foreign
        # pass" only for a prefix mismatch, "missing pass(es)" for a short window.
        # Its cold passes may still be real, but the leg is VOID, so the row is
        # shown for the record and marked - a reader must not take a delta off a
        # leg the gate voided.
        void = [x for x in (a, b)
                if expected_passes(x["rec"]) != len(x["passes"])]
        drd = (cb["read_tps"] - ca["read_tps"]) / ca["read_tps"] * 100
        dgn = (cb["gen_tps"] - ca["gen_tps"]) / ca["gen_tps"] * 100
        reasons = "; ".join(sorted({pass_mismatch(x["rec"], x["passes"]) for x in void}))
        mark = (f"   [VOID: {reasons} in {', '.join(x['arm'] for x in void)} - not a cell]"
                if void else "")
        rows.append(f"{leg:<11}  cold {a['arm']}: {ca['read_tps']:7.1f} rd / {ca['gen_tps']:6.1f} gen"
                    f"   cold {b['arm']}: {cb['read_tps']:7.1f} rd / {cb['gen_tps']:6.1f} gen"
                    f"   d({b['arm']}-{a['arm']}) {drd:+6.2f} % rd {dgn:+6.2f} % gen{mark}")
    if rows:
        print("\n--- cold-pass A/B (same phase only; warm passes are never paired):")
        for r in rows:
            print(" ", r)


def assert_passes(legs, override=None) -> int:
    """Pass-count gate: exactly the passes the request loop accounts for.

    A third pass in a two-request leg is VOID - but WHICH label it gets was
    imprecise before the self-cancel #879 brief (2026-12-06, R3):
      "unexpected extra passes" is the NEUTRAL label for any leg whose window
        carries more passes than the protocol expects. A server-side retry +
        replay of a poisoned non-finite tail (the #879 record: pass0 poisoned
        -> pass1 re-read -> pass2 replay; cs0-fixed-run2, "+1 pass") has this
        shape and is NOT foreign traffic.
      "foreign pass" is reserved for a pass whose prompt matches no prefix
        this leg sent - a request this harness did not send arriving on the
        port inside the leg's byte window (2026-12-05 tg200k-B: prompt
        202807 = 202272 reused + 535 read, 180 generated, origin unknown).
    Both stay VOID: the extra passes are named and the exit code is 1, which
    stops the window instead of scoring it. The fix is labeling precision,
    not a loosening.
    """
    bad = 0
    print(f"{'leg':<11}{'arm':<7}{'expected':>9}{'observed':>9}  verdict")
    for lg in sorted(legs, key=lambda x: (x["leg"], x["arm"])):
        want = expected_passes(lg["rec"], override)
        got = len(lg["passes"])
        if want == got:
            print(f"{lg['leg']:<11}{lg['arm']:<7}{want:>9}{got:>9}  ok")
            continue
        bad += 1
        if got > want and not foreign_passes(lg["passes"]):
            detail = (f"{got - want:+d} unexpected extra pass(es) the driver's loop "
                      f"does not account for (neutral label: may be a legitimate "
                      f"server-side retry + replay of a poisoned tail)")
        elif got > want:
            detail = pass_mismatch(lg["rec"], lg["passes"])
        else:
            detail = f"{got - want:+d} pass(es) the driver's loop expected but did not see"
        print(f"{lg['leg']:<11}{lg['arm']:<7}{want:>9}{got:>9}  VOID: {detail}")
        for p in lg["passes"]:
            print(f"      pass {p['index']} ({p['phase']}): prompt {p['prompt_tok']} tokens"
                  f" = {p['reused']} reused + {p['read']} read, {p['gen_tok']} generated"
                  f" ({p['gen_tps']:.1f} tok/s) at window offset {p['offset']}")
    return 1 if bad else 0


def main():
    argv = sys.argv[1:]
    update = "--update" in argv
    gate = "--assert-passes" in argv
    override = None
    for i, a in enumerate(argv):
        if a == "--expect-passes" and i + 1 < len(argv):
            override = int(argv[i + 1])
    skip = {"--update", "--assert-passes", "--expect-passes"}
    args = []
    for i, a in enumerate(argv):
        if a in skip:
            continue
        if i > 0 and argv[i - 1] == "--expect-passes":
            continue
        if not a.startswith("-"):
            args.append(a)
    dirs = [Path(a) for a in args] or sorted(p for p in OUT_ROOT.iterdir() if p.is_dir())
    legs = load_legs(dirs)

    if gate:
        if not legs:
            print(f"REFUSING: --assert-passes loaded no leg record from {[str(d) for d in dirs]}", file=sys.stderr)
            raise SystemExit(2)
        raise SystemExit(assert_passes(legs, override))

    print_table(legs)
    print_cold_ab(legs)

    if not update:
        return
    old = json.loads(RECORDS.read_text()) if RECORDS.exists() else {}
    records = dict(old)
    verdicts = []
    for lg in sorted(legs, key=lambda x: (x["leg"], x["wall_s"])):
        cold = cold_of(lg)
        mem = lg["mem"]
        rss = mem.get("max_rss_mib")
        avl = mem.get("min_avail_mib")
        # Leg-level metrics are phase-free and keep their existing keys.
        # Pass metrics come from the COLD pass only and live in a "cold:" key
        # namespace, so a legacy max()-across-passes holding is never compared
        # against a same-phase number: they are different measurements.
        pairs = [("wall_s", lg["wall_s"], "min", "lower", ""),
                 ("max_rss_mib", rss, "min", "lower", ""),
                 ("min_avail_mib", avl, "max", "higher", "")]
        if cold is not None:
            pairs += [("read_tps", cold["read_tps"], "max", "higher", "cold:"),
                      ("gen_tps", cold["gen_tps"], "max", "higher", "cold:")]
        for field, val, agg, better, ns in pairs:
            if val is None:
                continue
            key = f"{lg['leg']}[{lg['sha']}]:{ns}{field}"
            cur = records.get(key)
            if not cur:
                records[key] = {"value": val, "arm": lg["arm"], "dir": lg["dir"], "sha": lg["sha"]}
                verdicts.append(f"FIRST {key} = {val:.1f} ({lg['arm']}/{lg['dir']})")
            else:
                is_better = val < cur["value"] - max(0.03 * cur["value"], 0.5) if better == "lower" \
                    else val > cur["value"] + max(0.03 * cur["value"], 0.5)
                if is_better:
                    verdicts.append(f"NEW RECORD {key}: {cur['value']:.1f} ({cur['arm']}/{cur['dir']}) -> {val:.1f} ({lg['arm']}/{lg['dir']})")
                    records[key] = {"value": val, "arm": lg["arm"], "dir": lg["dir"], "sha": lg["sha"]}
                elif better == "lower" and val > cur["value"] * 1.15:
                    verdicts.append(f"REGRESSION {key}: best {cur['value']:.1f} ({cur['arm']}/{cur['dir']}), this {val:.1f} ({lg['arm']})")

    RECORDS.write_text(json.dumps(records, indent=1, sort_keys=True))
    print("\n--- verdicts (3% guard band, sha-guarded, pass metrics on the COLD pass):")
    for v in verdicts or ["(none this run — holdings unchanged)"]:
        print(" ", v)


if __name__ == "__main__":
    main()
