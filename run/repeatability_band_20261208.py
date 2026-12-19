import json, glob, os, re, sys
# repeatability_band_20261208.py - per-leg speed extract from the
# repeatability-20261208 records (pp80k corpus, cold passes): gen tok/s,
# PP tok/s, ms/window, acceptance; then the SINGLE-BOOT drift band (champ
# p1-p6, one boot) and the binary interleave (champ p7-p9 vs prev p7-p9)
# scored against that band.
#
# PER-PASS RULE (2026-12-08, oracle-audited). A leg's elog byte window can hold
# judge completions from OTHER clients: this window's pp80k legs carry a
# foreign 65k-230k-token pass ahead of their own 80066-token pass, and the old
# code took the FIRST re.search match over the whole slice - so gen tok/s,
# ms/window and acceptance came from the foreign pass (the phase-1 band table
# was this artifact: p1 read 26.7 tok/s / 82.10 ms/window instead of its own
# 29.3 / 99.75). The slice is now split per pass, every judge completion in it
# is classified by PROMPT IDENTITY, and only the LEG'S OWN cold pass is
# reported. Foreign passes are counted, and their prompt sizes printed, so a
# reader can see what landed in the window. Semantics follow
# bench/ab-v0210/rpcprof/records.py leg_passes(), whose per-pass rule retired
# the same max()-across-passes defect on 2026-12-05.
# The default stays the 2026-12-08 repeatability records; RBASE points the same
# analyzer at another window's records dir (e.g. the pristine-first-request
# window: RBASE=.../out/pristine-20261208/records).
BASE = os.environ.get("RBASE", "/mnt/srcds/Strata/bench/fault-va/out/repeatability-20261208/records")

# The judge line, shared with records.py when that module is importable, so
# the two analyzers cannot drift apart on the log format.
_JUDGE_FALLBACK = (
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of (\d+))? read in "
    r"(\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)"
)
_RPC_RECORDS = "/mnt/srcds/Strata/bench/ab-v0210/rpcprof/records.py"


def judge_regex():
    if os.path.exists(_RPC_RECORDS):
        try:
            sys.path.insert(0, os.path.dirname(_RPC_RECORDS))
            import records
            return records.JUDGE
        except Exception as exc:  # pragma: no cover - keeps the analyzer standalone
            print("note: records.py not importable (%s); using the built-in judge regex" % exc,
                  file=sys.stderr)
    return re.compile(_JUDGE_FALLBACK)


JUDGE = judge_regex()
DECODE = re.compile(r"(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window")
DRAFTS = re.compile(r"drafts accepted (\d+) of (\d+)")

# A pass belongs to this leg when it re-reads or replays a prompt this leg
# sent. The prompt token counts on the wire are the corpora the driver fires:
# pp80k.ctx442851.bin reads as 80066 tokens, pp2k.ctx11064.bin as 2057 (cold)
# and 2107 (warm repeat of the same conversation). Anything else in the window
# is foreign traffic - a request this harness did not send.
OWN_PROMPT_TOKENS = {"prefill": (80066,), "warm": (2057, 2107)}

# An in-request replay extends the finished conversation by the reply plus its
# chat-template framing; records.py measured 15-18 tokens and keeps 64 for
# headroom. Same bound here, for the same reason.
REPLAY_SLACK_TOKENS = 64


def parse_passes(d):
    """Every serve pass in the leg's elog slice, in log order, with its own
    ms/window and acceptance.

    One pass = one judge line. The engine prints the pass's 'decode timing'
    line (windows, tokens/window, ms/window) immediately before its judge line,
    so a pass's ms/window is the last such line between the previous judge line
    and this one - never the first one in the slice, which is what let a
    foreign pass supply the number.
    """
    with open(d["elog"], "rb") as fh:
        fh.seek(d["elog_start"])
        raw = fh.read(d["elog_end"] - d["elog_start"])
    txt = raw.replace(bytes([0]), b"").decode("utf-8", "replace")
    passes, prev_end = [], 0
    for i, m in enumerate(JUDGE.finditer(txt)):
        g = m.groups()
        dec = DECODE.findall(txt[prev_end:m.start()])
        line_end = txt.find("\n", m.end())
        dft = DRAFTS.search(txt[m.start():line_end if line_end >= 0 else len(txt)])
        dg = dec[-1] if dec else None
        passes.append(dict(
            index=i, offset=m.start(), prompt_tok=int(g[0]), reused=int(g[1]),
            read=int(g[2]), read_ms=int(g[4]), read_tps=float(g[5]),
            gen_tok=int(g[6]), gen_ms=int(g[7]), gen_tps=float(g[8]),
            windows=int(dg[0]) if dg else 0,
            tok_per_window=float(dg[2]) if dg else 0.0,
            ms_win=float(dg[3]) if dg else 0.0,
            acc="%s/%s" % dft.groups() if dft else "?"))
        prev_end = m.end()
    return passes


def classify(passes, kind):
    """(own, foreign) split by prompt identity, following records.py's rule.

    Own: the leg's own prompt (OWN_PROMPT_TOKENS for this kind), plus any pass
    that REUSES a prefix of an own pass and extends it by no more than that
    pass's reply plus REPLAY_SLACK_TOKENS - the engine's in-request replay of
    the finished conversation. A pass with reused == 0 is a cold full read of
    some prompt: it can never be a replay of an own pass, and that clause is
    what stops the 80297-token foreign pass in p5's window (its size sits
    inside 80066+reply+slack) from being counted as the leg's own.
    """
    own_set = OWN_PROMPT_TOKENS.get(kind, ())
    own = {p["index"] for p in passes if p["prompt_tok"] in own_set}
    changed = True
    while changed:
        changed = False
        for p in passes:
            if p["index"] in own or p["reused"] <= 0:
                continue
            for q in passes:
                if q["index"] not in own:
                    continue
                if q["prompt_tok"] < p["prompt_tok"] <= q["prompt_tok"] + q["gen_tok"] + REPLAY_SLACK_TOKENS:
                    own.add(p["index"]); changed = True
                    break
    return ([p for p in passes if p["index"] in own],
            [p for p in passes if p["index"] not in own])


def leg_pass(own):
    """The leg's own COLD pass: the first own pass that read its prompt whole.

    Never falls back to a foreign pass - a window with no own cold pass returns
    None and the row says so.
    """
    for p in own:
        if p["reused"] == 0:
            return p
    return None


def judge_passes_sanity(name, leg):
    """The ms/window must belong to this pass's own generation: the pass's
    window count times its tokens/window has to land on its generated token
    count. A mismatch means the timing line got associated with the wrong
    pass, and the band number would be wrong - say so instead of printing it."""
    if not leg["windows"]:
        return "no decode-timing line for the leg's own pass (ms/window reported 0.00)"
    if abs(leg["windows"] * leg["tok_per_window"] - leg["gen_tok"]) > 1.0:
        return ("ms/window does not fit the leg's own pass: %d windows x %.2f tok/window"
                " != %d generated" % (leg["windows"], leg["tok_per_window"], leg["gen_tok"]))
    return None


rows = {}
# A record whose <record>.INVALID sibling exists was invalidated by the leg gate; skip it
# rather than reporting a contaminated pass. Also read the per-run records/<RUN_ID>/ layout.
_files = sorted(glob.glob(BASE + "/cmp-*-pp80k.json")) + \
         sorted(glob.glob(BASE + "/*/cmp-*-pp80k.json"))
for f in _files:
    if os.path.exists(f + ".INVALID"):
        print("SKIP INVALID %s" % os.path.basename(f), file=sys.stderr)
        continue
    d = json.load(open(f))
    name = os.path.basename(f).replace(".json", "")
    passes = parse_passes(d)
    own, foreign = classify(passes, d.get("kind"))
    leg = leg_pass(own)
    if leg is None:
        print("WARNING %s: no own cold pass in the elog window (own prompts %s);"
              " refusing to report a foreign pass" % (name, OWN_PROMPT_TOKENS.get(d.get("kind"))),
              file=sys.stderr)
        warn = "no own cold pass"
        gen_tps = 0.0; rd_tps = 0.0; ms_win = 0.0; acc = "?"
    else:
        warn = judge_passes_sanity(name, leg)
        gen_tps = leg["gen_tps"]; rd_tps = leg["read_tps"]
        ms_win = leg["ms_win"]; acc = leg["acc"]
    if warn:
        print("WARNING %s: %s" % (name, warn), file=sys.stderr)
    rows[name] = dict(
        wall=d.get("wall_s", 0.0), gen_tps=gen_tps,
        rd_tps=rd_tps, ms_win=ms_win, acc=acc,
        foreign=len(foreign),
        foreign_tok=[p["prompt_tok"] for p in foreign],
        passes=len(passes),
        sha=str(d.get("sha256"))[:12], swap=d.get("mem", {}).get("max_swap_used_mib"))
    print("%-28s wall %7.1f s  gen %5.1f tok/s  PP %6.1f tok/s  ms/win %6.2f  acc %8s  foreign %d%s  sha %s  swap %s" % (
        name, rows[name]["wall"], rows[name]["gen_tps"], rows[name]["rd_tps"],
        rows[name]["ms_win"], rows[name]["acc"], rows[name]["foreign"],
        " [%s]" % ",".join(str(t) for t in rows[name]["foreign_tok"]) if foreign else "",
        rows[name]["sha"], rows[name]["swap"]))

def stats(tag, keys):
    v = [rows[k] for k in keys if k in rows]
    for f in ("gen_tps", "ms_win", "wall"):
        x = [r[f] for r in v if r[f]]
        if not x:
            continue
        m = sum(x) / len(x)
        print("%s %s: n=%d  min %.2f  max %.2f  mean %.2f  SPREAD %.1f%%" % (
            tag, f, len(x), min(x), max(x), m, (max(x) - min(x)) / m * 100))

k1 = ["cmp-champ-p%d-pp80k" % i for i in range(1, 7)]
k2c = ["cmp-champ-p%d-pp80k" % i for i in range(7, 10)]
k2p = ["cmp-prev-p%d-pp80k" % i for i in range(7, 10)]
print("\n== PHASE 1 single-boot drift band (champ, cold, one boot) ==")
stats("champ-boot", k1)
print("\n== PHASE 2 binary interleave (cold cycles) ==")
stats("champ-x ", k2c)
stats("prev-x  ", k2p)
d = [(rows[a]["gen_tps"], rows[b]["gen_tps"]) for a, b in zip(k2c, k2p) if a in rows and b in rows]
if d:
    print("binary delta (champ vs prev, per round):", ", ".join(
        "%+.1f%%" % ((c - p) / p * 100) for c, p in d))
    print("DECISION RULE: if |binary delta| < phase-1 SPREAD, the binaries are indistinguishable (at par).")
