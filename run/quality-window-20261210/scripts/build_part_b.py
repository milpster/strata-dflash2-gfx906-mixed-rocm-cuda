#!/usr/bin/env python3
"""Build the frozen Part B list: official LiveCodeBench v6 items joined to her published run."""
import collections, hashlib, json, re, subprocess, sys, datetime, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
HER = ROOT / "her-eval" / "livecodebench_v6_T1.jsonl"
OFFICIAL = ROOT / "datasets" / "lcb_test6.jsonl"
OUT = ROOT / "items-part-b-ordered.json"
HER_SHA = "d0fdef6dd176f26900218bce6bfe005cad585e58177139a3c6ea7e0036d0176c"
STOP = set("""the a an of to in is are and or for with that you your from as by on not be will it at
if all each have has can into using given integer array string return input output example problem code
python such also only need this""".split())

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def tokens(text):
    return {w for w in re.findall(r"[a-z0-9_]{4,}", text.lower()) if w not in STOP}

her_lines = [json.loads(l) for l in open(HER) if l.strip()]
her_summary = [r for r in her_lines if "i" not in r][0]
her_items = sorted((r for r in her_lines if "i" in r), key=lambda r: r["i"])
official = [json.loads(l) for l in open(OFFICIAL)]

assert len(her_items) == 175, len(her_items)
assert len(official) == 175, len(official)
assert sha256(HER) == HER_SHA

docs = [tokens(r["question_title"] + " " + r["question_content"]) for r in official]
comps = [tokens(r["text"]) for r in her_items]
df = collections.Counter(t for d in docs for t in d)
rare = [[t for t in d if df[t] == 1] for d in docs]
hits = [sum(1 for t in rare[i] if t in comps[i]) for i in range(175)]
offsets = [sum(1 for t in rare[i] if t in comps[(i + 7) % 175]) for i in range(175)]

def confidence(n):
    if n >= 3:
        return "confirmed", "positional join, 3 or more distinctive problem tokens present in her completion"
    if n >= 1:
        return "strong", "positional join, 1 to 2 distinctive problem tokens present in her completion"
    return "positional", "positional join only: dataset file order, no distinctive token overlap"

entries = []
for i, item in enumerate(her_items):
    prob = official[i]
    conf, method = confidence(hits[i])
    entries.append({
        "index": item["i"],
        "her_index": item["i"],
        "her_passed": item["passed"],
        "her_tokens": item["tokens"],
        "her_think_tokens": item["think_tokens"],
        "her_finish": item["finish"],
        "question_id": prob["question_id"],
        "question_title": prob["question_title"],
        "platform": prob["platform"],
        "difficulty": prob["difficulty"],
        "contest_id": prob["contest_id"],
        "official_row": i,
        "match": {"method": method, "confidence": conf, "distinctive_token_hits": hits[i]},
    })

ordered = [e for e in entries if not e["her_passed"]] + [e for e in entries if e["her_passed"]]
for pos, e in enumerate(ordered):
    e["frozen_position"] = pos

commit = subprocess.run(["git", "-C", str(ROOT / "src" / "LiveCodeBench"), "rev-parse", "HEAD"],
                        capture_output=True, text=True).stdout.strip()
counts = collections.Counter(e["match"]["confidence"] for e in entries)

doc = {
    "part": "B",
    "benchmark": "LiveCodeBench v6",
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "generator": "scripts/build_part_b.py",
    "source_her_list": {
        "path": str(HER),
        "url": "https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/resolve/9e1acb67fc6909cb568a539173da19e24df133e8/eval_flash_full/livecodebench_v6_T1.jsonl",
        "sha256": HER_SHA,
        "sha256_verified": True,
        "records": 176,
        "item_records": 175,
        "summary_record": {k: her_summary[k] for k in ("suite", "arm", "n", "passed", "pass_rate", "avg_tokens", "cap_hits")},
    },
    "source_official": {
        "path": str(OFFICIAL),
        "sha256": sha256(OFFICIAL),
        "rows": 175,
        "livecodebench_repo": "https://github.com/LiveCodeBench/LiveCodeBench.git",
        "livecodebench_commit": commit,
        "note": "dataset fetched by the grading lane; this file's sha256 was computed here and is the value to freeze",
    },
    "ordering_rule": "her one-pass failures first in her file order, then the remainder in her file order (plan section 8.4 recommended order)",
    "ordering_rule_alternative": "ascending question_id, used only if her per-item data is unavailable",
    "join_method": "positional file-order join: her item i to official row i, corroborated by distinctive-token overlap; official row 0 is 9x9 Sum, the problem her item 0 solves",
    "join_control": {"distinctive_hits_at_correct_index": sum(1 for h in hits if h >= 1), "distinctive_hits_at_offset_7": sum(1 for h in offsets if h >= 1)},
    "item_count": len(ordered),
    "matched": sum(1 for e in entries if e["match"]["confidence"] != "unmatched"),
    "unmatched": 0,
    "ambiguous": [],
    "confidence_counts": dict(counts),
    "freeze_still_needs": [
        "engine and helper shas of both arms",
        "the request block as actually sent",
        "prompt rendering rule and extraction rule",
        "grader command lines and sandbox limits",
        "a hash of plan section 8.3 and 8.4",
    ],
    "items": ordered,
}
OUT.write_text(json.dumps(doc, indent=1) + "\n")
print("wrote", OUT, OUT.stat().st_size, "bytes")
print("order head", [(e["index"], e["question_id"]) for e in ordered[:3]])
print("order tail", [(e["index"], e["question_id"]) for e in ordered[-3:]])
print("failures_first", sum(1 for e in ordered[:len(entries)] if not e["her_passed"]))
print("confidence", dict(counts), "control", doc["join_control"])
