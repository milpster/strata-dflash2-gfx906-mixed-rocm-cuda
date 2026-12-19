import hashlib, itertools, json
from pathlib import Path

ARM = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/reference_arm_config_on_fresh_boot_20261216")
LEGS = ("warmup", "warm_repeat_1", "warm_repeat_2")
LINE_RE = __import__("re").compile(
    r"^strata claim-trace: layer=(\d+) tok=(\d+) pairs=(\d+) rows=(\d+) sel=(\d+) cand=\[([^\]]*)\]$")
SCAN_TERMS = ["non-finite", "nonfinite", "nan_flush", "nf_hit", "nf_prompt_windows",
              "short_read_off_once", "NaN", "-nan", "nbFinite", "not finite"]

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

res = {}

ids = {}
for leg in LEGS:
    t = (ARM / "records" / f"leg_{leg}.token-ids.txt").read_text()
    ids[leg] = [int(x) for x in t.split(",") if x]
res["token_ids"] = {l: {"count": len(ids[l]),
                        "sha256": hashlib.sha256(",".join(map(str, ids[l])).encode()).hexdigest()}
                    for l in LEGS}
res["token_ids_all_identical"] = len({tuple(ids[l]) for l in LEGS}) == 1
res["token_ids_pairwise"] = {}
for x, y in itertools.combinations(LEGS, 2):
    a, b = ids[x], ids[y]
    first = next((i for i, (p, q) in enumerate(zip(a, b)) if p != q), None)
    entry = {"len": [len(a), len(b)], "byte_identical": a == b,
             "first_differing_position": first,
             "token_at_position": None}
    if first is not None:
        entry["token_at_position"] = {x: a[first] if first < len(a) else None,
                                      y: b[first] if first < len(b) else None}
    res["token_ids_pairwise"][f"{x}_vs_{y}"] = entry

first_logits = {}
raws = {}
for i, leg in enumerate(LEGS):
    p = ARM / "records" / f"first-logits.{i}"
    raws[leg] = p.read_bytes()
    first_logits[leg] = {"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)}
res["first_token_logits"] = first_logits
res["first_token_logits_all_identical"] = len({v["sha256"] for v in first_logits.values()}) == 1
res["first_token_logits_pairwise"] = {}
for x, y in itertools.combinations(LEGS, 2):
    ra, rb = raws[x], raws[y]
    entry = {"bytes": [len(ra), len(rb)], "sha256": [sha(ARM / "records" / f"first-logits.{LEGS.index(x)}"),
                                                     sha(ARM / "records" / f"first-logits.{LEGS.index(y)}")],
             "byte_identical": ra == rb, "bytes_differing": None, "first_differing_byte": None}
    if ra != rb and len(ra) == len(rb):
        nd = 0
        fd = None
        for j in range(len(ra)):
            if ra[j] != rb[j]:
                nd += 1
                if fd is None:
                    fd = j
        entry["bytes_differing"] = nd
        entry["first_differing_byte"] = fd
    res["first_token_logits_pairwise"][f"{x}_vs_{y}"] = entry

def trace_lines(leg):
    text = (ARM / "records" / f"leg_{leg}.engine-log.txt").read_text(errors="replace")
    return [ln.strip() for ln in text.splitlines() if "strata claim-trace:" in ln]

ordinal = {leg: trace_lines(leg) for leg in LEGS}
res["claim_trace_line_counts"] = {l: len(ordinal[l]) for l in LEGS}
res["claim_trace_counting_method"] = (
    "by ORDINAL: line i of leg A against line i of leg B, for every line of the leg with the "
    "fewest lines; the composite (layer,tok) key is reported separately as coverage and is NOT "
    "used for the comparison, because it collapses repeats within a leg")
malformed = {}
for leg in LEGS:
    malformed[leg] = [ln for ln in ordinal[leg] if not LINE_RE.match(ln)]
res["claim_trace_malformed"] = {l: len(malformed[l]) for l in LEGS}
res["claim_trace_malformed_samples"] = {l: malformed[l][:3] for l in LEGS}

n = min(len(ordinal[l]) for l in LEGS)
res["claim_trace_ordinal_coverage"] = n
per_pos = {}
diffs = []
for i in range(n):
    vals = tuple(ordinal[leg][i] for leg in LEGS)
    if len(set(vals)) == 1:
        continue
    diffs.append({"ordinal": i, "lines": dict(zip(LEGS, vals))})
    per_pos[i] = vals
res["claim_trace_ordinal_identical"] = n - len(diffs)
res["claim_trace_ordinal_differing"] = len(diffs)
res["claim_trace_ordinal_first_differences"] = diffs[:10]
res["claim_trace_all_lines_identical"] = len(diffs) == 0 and len({len(ordinal[l]) for l in LEGS}) == 1
res["claim_trace_sha_per_leg"] = {l: hashlib.sha256("\n".join(ordinal[l]).encode()).hexdigest() for l in LEGS}

cov = {}
for leg in LEGS:
    keys = []
    for ln in ordinal[leg]:
        m = LINE_RE.match(ln)
        if m:
            keys.append((int(m.group(1)), int(m.group(2))))
    cov[leg] = {"lines": len(ordinal[leg]), "distinct_layer_tok": len(set(keys)),
                "layers": sorted({k[0] for k in keys}),
                "tok_values": sorted({k[1] for k in keys})}
res["claim_trace_coverage_by_composite_key"] = cov

nonfinite = {}
for leg in LEGS:
    text = (ARM / "records" / f"leg_{leg}.engine-log.txt").read_text(errors="replace")
    nonfinite[leg] = {t: text.count(t) for t in SCAN_TERMS if text.count(t)}
extra = {}
for name in ("engine.log", "boot-window.log", "boot-normal.log"):
    p = ARM / "logs" / name
    if p.exists():
        t = p.read_bytes().replace(b"\x00", b"").decode(errors="replace")
        extra[name] = {k: t.count(k) for k in SCAN_TERMS if t.count(k)}
res["non_finite_scan_terms"] = SCAN_TERMS
res["non_finite_scan_per_leg"] = nonfinite
res["non_finite_scan_boot_logs"] = extra
res["non_finite_hit_total"] = sum(sum(v.values()) for v in nonfinite.values()) + \
    sum(sum(v.values()) for v in extra.values())
res["non_finite_any"] = res["non_finite_hit_total"] > 0

legs = {}
for leg in LEGS:
    j = json.loads((ARM / "records" / f"leg_{leg}.json").read_text())
    legs[leg] = {"prompt_tokens": j.get("prompt_tokens"), "cached_tokens": j.get("cached_tokens"),
                 "completion_tokens": j.get("completion_tokens"),
                 "finish_reason": j.get("finish_reason"),
                 "valid": j.get("valid"), "same_process": j.get("same_process"),
                 "seconds": j.get("seconds"),
                 "payload_sha256": j.get("payload_sha256"),
                 "token_count": j.get("token_count"),
                 "token_ids_sha256": j.get("token_ids_sha256"),
                 "retry_markers": j.get("retry_markers"),
                 "done_line_count": j.get("done_line_count"),
                 "prompt_lines": j.get("prompt_lines"),
                 "usage": j.get("usage"),
                 "engine_pid": j.get("engine_pid"),
                 "start_ticks": (j.get("proc_before") or {}).get("stat_start_ticks"),
                 "host_before": (j.get("mem") or {}).get("host_before")}
res["legs"] = legs

res["validity"] = {
    "three_leg_records": len(legs) == 3,
    "all_valid": all(v["valid"] for v in legs.values()),
    "all_same_process": len({(v["engine_pid"], v["start_ticks"]) for v in legs.values()}) == 1,
    "prompt_154734": all(v["prompt_tokens"] == 154734 for v in legs.values()),
    "cached_zero": all((v["cached_tokens"] or 0) == 0 for v in legs.values()),
}
(ARM / "records" / "findings_analysis.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
