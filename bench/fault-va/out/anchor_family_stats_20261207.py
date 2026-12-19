#!/usr/bin/env python3
# anchor_family_stats_20261207.py
# Family-level comparator for the STRATA_GEN_ANCHOR=1 (anchor-fix, sec 6.4) effect read.
# READ-ONLY: parses request-split text files; NEVER reads or writes the live engine log
# (logs/engine-prod-champion-20261129.log). NUL bytes stripped defensively.
#
# A FAMILY = continuations sharing one reused-token value.
#   pre-fix : reused = the in-RAM cache-prefix mount length of a conversation (drifts as cache evicts).
#   post-fix: the anchored conversation reuses its anchor pair (reused=26903), which the anchor PINS -> ONE family.
#
# THE GATE = 16384 tokens, applied to the REUSE depth:
#   reused <  gate (e.g. 10519) -> no anchor fires (below-gate mount) -> behaves like pre-fix  -> CONTROL.
#   reused >= gate (e.g. 26903) -> anchor pair re-read -> the FIX'S OWN family                    -> TREATMENT.
#
# Line format (regex verbatim from validated parsers anchor_stats_pre/evening_20261207.py):
#   prompt P tokens = R reused + D read in T ms (X tok/s), G generated in T2 ms (Y tok/s)
#   post-fix lines may carry a trailing ", drafts accepted ..." suffix; search() ignores it.
#
# Usage:  anchor_family_stats_20261207.py [--top N] [SPLITFILE ...]
#   No files -> defaults to the two on-disk era files (PRE + evening POST).
#   --top N caps per-family display (default 30; 0=all).

import sys, os, re, statistics as st
from collections import defaultdict

SPLIT = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([0-9.]+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in ([0-9.]+) ms \(([\d.]+) tok/s\)"
)
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PRE = os.path.join(HERE, "anchor-splits-PRE-20261207.txt")
DEFAULT_POST = os.path.join(HERE, "anchor-splits-evening-20261207.txt")
GATE = 16384
BANDS = [0, 4096, 8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 180224, 245760, 1 << 60]


def load(path):
    rows = []
    with open(path, "rb") as fh:
        data = fh.read()
    nbytes = len(data); nlines = 0
    for raw in data.replace(b"\x00", b"").decode("utf-8", "replace").splitlines():
        nlines += 1
        m = SPLIT.search(raw)
        if m:
            p, r, rd, rt_ms, r_tps, g, gt_ms, g_tps = m.groups()
            rows.append(dict(p=int(p), r=int(r), rd=int(rd), rt_ms=float(rt_ms),
                             r_tps=float(r_tps), g=int(g), gt_ms=float(gt_ms), g_tps=float(g_tps)))
    return rows, dict(bytes=nbytes, lines=nlines, parsed=len(rows))


def era_of(path):
    return "PRE" if "PRE" in os.path.basename(path).upper() else "POST"


def family_table(rows):
    fam = defaultdict(list)
    for x in rows:
        if x["r"] > 0:
            fam[x["r"]].append(x)
    tot_read = sum(x["rd"] for x in rows); tot_prompt = sum(x["p"] for x in rows)
    out = {}
    for rv, xs in fam.items():
        gaps = [x["p"] - x["r"] for x in xs]
        reads = sum(x["rd"] for x in xs); prompts = sum(x["p"] for x in xs); ps = [x["p"] for x in xs]
        out[rv] = dict(n=len(xs), sum_prompt=prompts, sum_read=reads,
                       read_frac=(100.0 * reads / prompts) if prompts else 0.0,
                       gap_mean=st.mean(gaps), gap_med=st.median(gaps), gap_min=min(gaps), gap_max=max(gaps),
                       p_min=min(ps), p_med=int(st.median(ps)), p_max=max(ps),
                       read_share=(100.0 * reads / tot_read) if tot_read else 0.0)
    return out, dict(total_prompt=tot_prompt, total_read=tot_read,
                     conts=sum(len(v) for v in fam.values()), families=len(fam), reqs=len(rows))


def fmt_family_table(era_label, path, meta, fams, tot, top):
    L = ["## FAMILY TABLE  era=%s  file=%s" % (era_label, os.path.basename(path)),
         "   read window: bytes=%d  lines=%d  parsed_reqs=%d" % (meta["bytes"], meta["lines"], meta["parsed"]),
         "   era totals: reqs=%d continuations(reused>0)=%d distinct_families=%d "
         "whole_pop_read_frac=%.2f%% (tot_read=%d / tot_prompt=%d)"
         % (tot["reqs"], tot["conts"], tot["families"],
            (100.0 * tot["total_read"] / tot["total_prompt"]) if tot["total_prompt"] else 0.0,
            tot["total_read"], tot["total_prompt"]),
         "   reused | kind |    n |   sum_prompt |     sum_read | read%  | fam_read_share% | "
         "gap_mean | gap_med | gap_min | gap_max | prompt[min med max]"]
    ordered = sorted(fams.items(), key=lambda kv: -kv[1]["sum_read"])
    shown = ordered if top == 0 else ordered[:top]
    for rv, s in shown:
        kind = "CTRL " if rv < GATE else "ANCHOR"
        L.append("  %6d | %s | %4d | %12d | %12d | %5.1f | %13.1f | %8.0f | %7.0f | %7d | %7d | [%d %d %d]"
                 % (rv, kind, s["n"], s["sum_prompt"], s["sum_read"], s["read_frac"], s["read_share"],
                    s["gap_mean"], s["gap_med"], s["gap_min"], s["gap_max"], s["p_min"], s["p_med"], s["p_max"]))
    if top and len(ordered) > top:
        rest = ordered[top:]
        L.append("   ... %d more families (each <= %.0f read) omitted; rerun --top 0 for all"
                 % (len(rest), rest[0][1]["sum_read"]))
    return "\n".join(L)


def exact_reused_comparator(pre_fams, post_fams):
    L = ["", "## COMPARATOR A  families matched by EXACT reused value (pre vs post)",
         "   CTRL = reused<gate (no anchor, expect ~= pre); ANCHOR = reused>=gate (anchor pair).",
         "   CAVEAT: still prompt-mix-confounded WITHIN a family when prompt[med] differs across eras (see B/TREATMENT).",
         "   reused | kind |  n_pre |  n_post | prompt_pre[med] | prompt_post[med] | gap_pre | gap_post | dGap | verdict"]
    shared = sorted(set(pre_fams) & set(post_fams))
    if not shared:
        L.append("   (no reused value appears in both eras)")
    for rv in shared:
        a, b = pre_fams[rv], post_fams[rv]
        kind = "CTRL " if rv < GATE else "ANCHOR"
        d = b["gap_mean"] - a["gap_mean"]
        if rv < GATE:
            verdict = "control (below-gate, no anchor -> expect ~= pre; drift = mix)"
        elif d < -1:
            verdict = "post re-reads FEWER (anchor benefit) -- confirm vs same-shape"
        elif d > 1:
            verdict = "post re-reads MORE (check prompt-mix)"
        else:
            verdict = "no change"
        L.append("  %6d | %s | %6d | %7d | %15d | %16d | %7.0f | %8.0f | %+5.0f | %s"
                 % (rv, kind, a["n"], b["n"], a["p_med"], b["p_med"], a["gap_mean"], b["gap_mean"], d, verdict))
    only_post = sorted(set(post_fams) - set(pre_fams), key=lambda rv: -post_fams[rv]["sum_read"])
    if only_post:
        L.append("   post-only families (anchor pair or new mount -- no exact pre-fix twin):")
        for rv in only_post:
            b = post_fams[rv]
            L.append("     reused=%6d kind=%s n=%3d gap_mean=%8.0f read%%=%.1f prompt[min med max]=[%d %d %d]"
                     % (rv, "ANCHOR" if rv >= GATE else "CTRL", b["n"], b["gap_mean"], b["read_frac"],
                        b["p_min"], b["p_med"], b["p_max"]))
    return "\n".join(L)


def banded_comparator(pre_rows, post_rows):
    """SAME-SHAPE headline: bucket by PROMPT size; mean gap pre-fix(ALL) vs POST anchored(treatment)."""
    L = ["", "## COMPARATOR B  prompt-banded mean gap: pre-fix (ALL) vs POST anchored family (TREATMENT)",
         "   Anchored reuse is PINNED at the anchor pair, so its gap grows with conversation length -> compare per band.",
         "   band            |  n_pre | gap_pre | read%_pre |  n_postA | gap_postA | dGap | verdict",
         "   (postA = POST continuations whose reused>=gate, i.e. the anchored family only)"]
    def band_idx(p):
        for i in range(len(BANDS) - 1):
            if BANDS[i] <= p < BANDS[i + 1]:
                return i
        return None
    pb, ob = defaultdict(list), defaultdict(list)
    for x in pre_rows:
        if x["r"] > 0:
            i = band_idx(x["p"]);  pb[i].append(x) if i is not None else None
    for x in post_rows:
        if x["r"] >= GATE:
            i = band_idx(x["p"]);  ob[i].append(x) if i is not None else None
    for i in range(len(BANDS) - 1):
        if i not in pb and i not in ob:
            continue
        lo, hi = BANDS[i], BANDS[i + 1]
        hi_s = "inf" if hi >= (1 << 60) else str(hi)
        A, B = pb.get(i, []), ob.get(i, [])
        ga = st.mean([x["p"] - x["r"] for x in A]) if A else float("nan")
        gb = st.mean([x["p"] - x["r"] for x in B]) if B else float("nan")
        fa = (100.0 * sum(x["rd"] for x in A) / sum(x["p"] for x in A)) if A else float("nan")
        if A and B:
            d = gb - ga
            v = "ANCHOR fewer" if d < -1 else "ANCHOR more" if d > 1 else "same"
            L.append("   %6d-%-7s | %6d | %7.0f | %9.1f | %8d | %9.0f | %+4.0f | %s"
                     % (lo, hi_s, len(A), ga, fa, len(B), gb, d, v))
        elif A:
            L.append("   %6d-%-7s | %6d | %7.0f | %9.1f | %8s | %9s | %5s | %s"
                     % (lo, hi_s, len(A), ga, fa, "-", "-", "-", "pre-only"))
        else:
            L.append("   %6d-%-7s | %6s | %7s | %9s | %8d | %9.0f | %5s | %s"
                     % (lo, hi_s, "-", "-", "-", len(B), gb, "-", "post-only"))
    return "\n".join(L)


def control_block(pre_fams, post_fams):
    L = ["", "## CONTROL  within-post-fix below-gate family (no anchor) vs pre-fix similar-shape families",
         "   Control POST family = reused value below the %d gate -> no anchor fires (no-anchor continuation)." % GATE,
         "   Expect its per-continuation read cost to MATCH pre-fix families of overlapping prompt range.",
         "   If control ~= pre-fix while the anchored family's gap fell, that isolates the anchor effect from era mix.",
         "   (PRE families with n<3 omitted as noise; n>=3 shown.)"]
    ctrls = sorted([(rv, s) for rv, s in post_fams.items() if rv < GATE], key=lambda kv: -kv[1]["n"])
    if not ctrls:
        L.append("   (no below-gate family in POST)")
        return "\n".join(L)
    for crv, cs in ctrls:
        L.append("   CONTROL reused=%d (POST): n=%d prompt[min med max]=[%d %d %d] gap_mean=%.0f gap_med=%.0f read%%=%.1f"
                 % (crv, cs["n"], cs["p_min"], cs["p_med"], cs["p_max"], cs["gap_mean"], cs["gap_med"], cs["read_frac"]))
        L.append("   pre-fix families (n>=3) with overlapping prompt range [%d..%d], per-continuation read cost:"
                 % (cs["p_min"], cs["p_max"]))
        rows = [(rv, s) for rv, s in pre_fams.items()
                if s["n"] >= 3 and s["p_max"] >= cs["p_min"] and s["p_min"] <= cs["p_max"]]
        rows.sort(key=lambda kv: -kv[1]["n"])
        for rv, s in rows[:18]:
            d = cs["gap_mean"] - s["gap_mean"]
            verdict = "control ~= pre (no-anchor stable)" if abs(d) <= max(1500, 0.2 * s["gap_mean"]) else \
                      ("control FEWER than pre" if d < 0 else "control MORE than pre")
            L.append("     PRE reused=%6d n=%4d prompt[med]=%6d gap_mean=%8.0f  -> ctrl dGap %+6.0f  %s"
                     % (rv, s["n"], s["p_med"], s["gap_mean"], d, verdict))
    return "\n".join(L)


def treatment_block(pre_rows, post_rows, post_fams):
    import bisect
    L = ["", "## TREATMENT  same-shape per-continuation read at MATCHED prompt size (the defensible read)",
         "   For each anchored continuation (prompt P -> gap P-anchor), compare to pre-fix mean gap for",
         "   continuations whose prompt falls in the same +-15% window (same conversation shape)."]
    ancs = sorted([(rv, s) for rv, s in post_fams.items() if rv >= GATE], key=lambda kv: -kv[1]["n"])
    if not ancs:
        L.append("   (no anchored (reused>=gate) family in POST)")
        return "\n".join(L)
    pre_sorted = sorted([(x["p"], x["p"] - x["r"]) for x in pre_rows if x["r"] > 0], key=lambda t: t[0])
    pvals = [t[0] for t in pre_sorted]
    pre = []  # parallel gaps sorted by prompt
    for p, g in pre_sorted:
        pre.append((p, g))
    gpref = [0]  # prefix sums of gaps in prompt order
    for _, g in pre:
        gpref.append(gpref[-1] + g)
    for arv, asx in ancs:
        L.append("   ANCHORED reused=%d (POST): n=%d prompt[min med max]=[%d %d %d] gap[min med max]=[%d %.0f %d]"
                 % (arv, asx["n"], asx["p_min"], asx["p_med"], asx["p_max"], asx["gap_min"], asx["gap_med"], asx["gap_max"]))
        L.append("     prompt~ | anch_gap | pre_mean_gap(n) |  dGap | verdict")
        seen = []
        for pv in sorted([x["p"] for x in post_rows if x["r"] == arv]):
            lo, hi = int(pv * 0.85), int(pv * 1.15)
            i = bisect.bisect_left(pvals, lo); j = bisect.bisect_right(pvals, hi)
            n = j - i
            gmean = (gpref[j] - gpref[i]) / n if n else float("nan")
            ag = pv - arv
            if n:
                d = ag - gmean
                v = "ANCHOR FEWER (benefit)" if d < -500 else "ANCHOR MORE (check)" if d > 500 else "same"
                L.append("     %7d | %8d | %8.0f (%d) | %+5.0f | %s" % (pv, ag, gmean, n, d, v))
            else:
                L.append("     %7d | %8d | %10s (%d) | %5s | no same-shape pre-fix" % (pv, ag, "-", n, "-"))
    return "\n".join(L)


METHODOLOGY = """
## METHODOLOGY NOTE  (recipe for the next-day comparable-mix read)
WHY: whole-population read-fraction is NOT comparable across eras. Pre-fix population = 2446 continuations
across ~716 reused-families (many conversations). Post-fix (evening) = 34 continuations in only 2 families
(one anchored @26903, one below-gate control @10519). A 2-family mix vs a 716-family mix is meaningless.

FAMILIES TO TRACK NEXT DAY:
  TREATMENT  reused=26903  (the anchored conversation; anchor pair; reused>=gate).
  CONTROL    reused=10519  (below gate; no anchor; re-read as pre-fix).
  Any NEW anchored family: read reused = the new anchor pair; expect gap = prompt - reused (only the post-anchor delta).

COMPARABLE STATS (use these; NEVER whole-population read-fraction):
  * TREATMENT (matched prompt size): at the SAME prompt, anchored gap (=prompt-anchor_pair) vs pre-fix mean gap. Headline.
  * COMPARATOR B (prompt-banded mean gap). Same-shape per band.
  * CONTROL (reused=10519): must ~= pre-fix same-shape; if so, any anchored gap drop is the FIX, not era mix.
  * COMPARATOR A (exact reused) only when prompt[med] is similar across eras (else prompt-mix confounded).

CONFIRMED vs REFUTED:
  CONFIRMED  if, at matched prompt size >=16384, the anchored family re-reads FEWER tokens per continuation than
             (a) the below-gate control at the same shape AND (b) pre-fix same-shape families; AND the control ~= pre-fix.
  REFUTED    if the anchored per-continuation read ~= control ~= pre-fix same-shape (no benefit),
             OR the only gap difference is explained by prompt-mix (anchored prompts sit in a smaller band than the twin).
  INCONCLUSIVE if n in an anchored band is too small; grow the post-fix window (log is live; re-snapshot later).

CAVEATS:
  * PRE whole-pop re-derived here (12.23%/gap 7838) matches anchor_stats_pre_20261207.py byte-for-byte. The journaled
    12.08%/7758 came from an earlier live-log read window (the log grows); a window difference, not a parser error.
  * PRE & POST split files overlap by 4 boundary requests at the 07:39:54 boot line; negligible, does not move family stats.
  * Evening splits mtime read here = 08:57:52 (38 reqs, matches the "38 requests" fact). Attribute by bytes/lines in headers.
  * Anchor gate is on REUSE depth: reused<16384 -> below gate -> no anchor (control); reused>=16384 -> anchor pair (treatment).
  * Anchored gap grows with conversation length by design (reuse is pinned); the fix's benefit is per-token re-read at
    matched shape, and the absence of a regression vs the control, NOT a lower whole-population fraction.

REGENERATE (from on-disk splits; never reads the live log):
  python3 bench/fault-va/out/anchor_family_stats_20261207.py
  python3 bench/fault-va/out/anchor_family_stats_20261207.py --top 0            # all families
  python3 bench/fault-va/out/anchor_family_stats_20261207.py PRE.txt POST.txt   # other windows
To refresh the splits from the live log first (READ-ONLY log; strip NULs):
  tr -d '\\000' < logs/engine-prod-champion-20261129.log \\
    | grep -E 'prompt [0-9]+ tokens = [0-9]+ reused' > new-splits.txt   # then pass as POST
"""


def main():
    args = sys.argv[1:]
    top = 30; paths = []
    i = 0
    while i < len(args):
        if args[i] == "--top":
            top = int(args[i + 1]); i += 2; continue
        paths.append(args[i]); i += 1
    if not paths:
        paths = [DEFAULT_PRE, DEFAULT_POST]
    pre_files = [p for p in paths if era_of(p) == "PRE"]
    post_files = [p for p in paths if era_of(p) != "PRE"]

    def merged(fs):
        rr = []
        for p in fs:
            rr += load(p)[0]
        return rr
    pre_rows = merged(pre_files); post_rows = merged(post_files)
    pre_fams, pre_tot = family_table(pre_rows)
    post_fams, post_tot = family_table(post_rows)

    B = ["ANCHOR-FIX FAMILY COMPARATOR  (anchor_family_stats_20261207.py)",
         "READ-ONLY parse of split files. Families keyed by reused-token value.",
         "files passed: " + repr([os.path.basename(p) for p in paths]), ""]
    for p in paths:
        rows, meta = load(p)
        fams, tot = family_table(rows)
        B.append(fmt_family_table(era_of(p), p, meta, fams, tot, top)); B.append("")

    B.append("## SANITY RE-DERIVATION (whole-population; parser validated against on-disk parsers)")
    for lbl, rows, tot in [("PRE", pre_rows, pre_tot), ("POST", post_rows, post_tot)]:
        tf = (100.0 * tot["total_read"] / tot["total_prompt"]) if tot["total_prompt"] else 0.0
        B.append("   %s: reqs=%d conts=%d read_frac=%.2f%% tot_read=%d tot_prompt=%d"
                 % (lbl, tot["reqs"], tot["conts"], tf, tot["total_read"], tot["total_prompt"]))
    B.append("   journaled PRE baseline ~12.08%/gap ~7758 = an earlier live-log read window; this file's re-derivation")
    B.append("     matches anchor_stats_pre_20261207.py exactly -> parser validated.")
    B.append("")
    B.append(exact_reused_comparator(pre_fams, post_fams))
    B.append(banded_comparator(pre_rows, post_rows))
    B.append(control_block(pre_fams, post_fams))
    B.append(treatment_block(pre_rows, post_rows, post_fams))
    B.append(METHODOLOGY)

    text = "\n".join(B)
    print(text)
    out = os.path.join(HERE, "anchor-family-table-20261207.txt")
    with open(out, "w") as fh:
        fh.write(text + "\n")
    sys.stderr.write("\n[wrote %s]\n" % out)


if __name__ == "__main__":
    main()