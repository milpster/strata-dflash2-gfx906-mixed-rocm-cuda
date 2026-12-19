import hashlib, json, re, sys
from pathlib import Path

ARM = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/control_arm_three_warm_legs_fresh_boot_20261216")
LEGS = ("warmup", "warm_repeat_1", "warm_repeat_2")
LINE_RE = re.compile(r"^strata claim-trace: layer=(\d+) tok=(\d+) pairs=(\d+) rows=(\d+) sel=(\d+) cand=\[([^\]]*)\]$")
CAND_RE = re.compile(r"^(\d+)/c(\d+)/r([01])/h([01])/s([01])/x([01])$")

def parse_leg(name):
    text = (ARM / "records" / f"leg_{name}.engine-log.txt").read_text(errors="replace")
    rows = []
    bad = []
    for ln in text.splitlines():
        if "claim-trace" not in ln:
            continue
        m = LINE_RE.match(ln.strip())
        if not m:
            bad.append(ln[:160])
            continue
        layer, tok, pairs, nrows, sel, cand = m.groups()
        entries = {}
        for tok_c in cand.split(","):
            cm = CAND_RE.match(tok_c.strip())
            if not cm:
                bad.append("cand:" + tok_c[:80])
                continue
            idx, c, r, h, s, x = cm.groups()
            entries[int(idx)] = {"c": int(c), "r": r, "h": h, "s": s, "x": x}
        rows.append({"layer": int(layer), "tok": int(tok), "pairs": int(pairs),
                     "rows": int(nrows), "sel": int(sel), "cand": entries,
                     "raw_cand": cand})
    return rows, bad

data = {}
bad = {}
for leg in LEGS:
    data[leg], bad[leg] = parse_leg(leg)

res = {"claim_trace_line_counts": {l: len(data[l]) for l in LEGS},
       "claim_trace_malformed": {l: len(bad[l]) for l in LEGS},
       "malformed_samples": {l: bad[l][:3] for l in LEGS}}

# group by (layer, tok) -> the chunk/pass identity of the line
def key(rows):
    return {(r["layer"], r["tok"]): r for r in rows}

kmaps = {l: key(data[l]) for l in LEGS}
common = set(kmaps["warmup"]) 
for l in LEGS:
    common &= set(kmaps[l])
res["common_layer_tok_entries"] = len(common)
res["entry_count_by_leg"] = {l: len(kmaps[l]) for l in LEGS}

# routing-count identical layers, then compare rows/sel and r/h/s/x
identical_routing = 0
diffs = []
field_diff_counts = {"rows": 0, "sel": 0, "r": 0, "h": 0, "s": 0, "x": 0, "c": 0, "cand_set": 0}
for k in sorted(common):
    a, b, c = (kmaps[l][k] for l in LEGS)
    if a["pairs"] != b["pairs"] or b["pairs"] != c["pairs"]:
        continue
    identical_routing += 1
    entry = {"layer": k[0], "tok": k[1], "pairs": a["pairs"], "fields": {}}
    for f in ("rows", "sel"):
        vals = (a[f], b[f], c[f])
        if len(set(vals)) > 1:
            field_diff_counts[f] += 1
            entry["fields"][f] = vals
    idx_all = set(a["cand"]) | set(b["cand"]) | set(c["cand"])
    if set(a["cand"]) != set(b["cand"]) or set(b["cand"]) != set(c["cand"]):
        field_diff_counts["cand_set"] += 1
        entry["fields"]["cand_set"] = [sorted(a["cand"]), sorted(b["cand"]), sorted(c["cand"])]
    for idx in sorted(idx_all):
        ea, eb, ec = a["cand"].get(idx), b["cand"].get(idx), c["cand"].get(idx)
        if ea is None or eb is None or ec is None:
            continue
        for f in ("c", "r", "h", "s", "x"):
            vals = (ea[f], eb[f], ec[f])
            if len(set(vals)) > 1:
                field_diff_counts[f] += 1
                entry["fields"].setdefault(f, []).append({"expert": idx, "legs": vals})
    if entry["fields"]:
        diffs.append(entry)

res["layers_with_identical_routing_count"] = identical_routing
res["field_difference_counts"] = field_diff_counts
res["differing_entries_count"] = len(diffs)
res["differing_entries_first10"] = diffs[:10]

# whole-line raw comparison, layer+tok aligned
raw_same = 0
raw_diff = []
for k in sorted(common):
    a, b, c = (kmaps[l][k] for l in LEGS)
    if a["raw_cand"] == b["raw_cand"] == c["raw_cand"]:
        raw_same += 1
    else:
        raw_diff.append({"layer": k[0], "tok": k[1]})

res["claim_trace_cand_identical_entries"] = raw_same
res["claim_trace_cand_differing_entries"] = len(raw_diff)
res["claim_trace_cand_differing_first10"] = raw_diff[:10]

# non-finite / latch scan across every log artifact
scan_terms = ["non-finite", "nonfinite", "nan_flush", "nf_hit", "nf_prompt_windows",
              "short_read_off_once", "NaN", "-nan", "nbFinite", "not finite"]
per_leg = {}
for leg in LEGS:
    text = (ARM / "records" / f"leg_{leg}.engine-log.txt").read_text(errors="replace")
    hits = {}
    for t in scan_terms:
        n = text.count(t)
        if n:
            hits[t] = n
    per_leg[leg] = hits
res["non_finite_scan_per_leg"] = per_leg
res["non_finite_any_leg"] = any(bool(v) for v in per_leg.values())

# boot + server logs too
extra = {}
for p in [ARM / "logs/engine.log", ARM / "logs/boot-window.log"]:
    if p.exists():
        t = p.read_text(errors="replace")
        extra[p.name] = {k: t.count(k) for k in scan_terms if t.count(k)}
res["non_finite_scan_boot_logs"] = extra

# first-token logits
first = {}
for i, leg in enumerate(LEGS):
    p = ARM / "records" / f"first-logits.{i}"
    first[leg] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
res["first_token_logits"] = first
res["first_token_logits_all_identical"] = len({v["sha256"] for v in first.values()}) == 1

# pairwise byte comparison detail for first logits
import itertools
pair = {}
raws = {l: (ARM / "records" / f"first-logits.{i}").read_bytes() for i, l in enumerate(LEGS)}
for x, y in itertools.combinations(LEGS, 2):
    ra, rb = raws[x], raws[y]
    same = ra == rb
    ndiff = None
    firstdiff = None
    if not same and len(ra) == len(rb):
        ndiff = 0
        for j in range(len(ra)):
            if ra[j] != rb[j]:
                ndiff += 1
                if firstdiff is None:
                    firstdiff = j
    pair[f"{x}_vs_{y}"] = {"byte_identical": same, "bytes_differing": ndiff,
                            "first_differing_byte": firstdiff, "len": [len(ra), len(rb)]}
res["first_token_logits_pairwise"] = pair

# token ids pairwise
ids = {}
for leg in LEGS:
    t = (ARM / "records" / f"leg_{leg}.token-ids.txt").read_text()
    ids[leg] = [int(x) for x in t.split(",") if x]
res["token_ids"] = {l: {"count": len(ids[l]),
                        "sha256": hashlib.sha256(",".join(map(str, ids[l])).encode()).hexdigest()} for l in LEGS}
res["token_ids_all_identical"] = len({tuple(ids[l]) for l in LEGS}) == 1
res["token_ids_prefix_pairs"] = {
    f"{x}_vs_{y}": {"first_difference": next((i for i, (p, q) in enumerate(zip(ids[x], ids[y])) if p != q), None)}
    for x, y in itertools.combinations(LEGS, 2)}

print(json.dumps(res, indent=1))
(ARM / "records" / "findings_analysis.json").write_text(json.dumps(res, indent=1))
