#!/usr/bin/env python3
"""Full-length temp-0 greedy probe for the 2026-11-29 divergence item.

Derived from bench/fault-va/out/quality-gates-20261129/sha_leg.py (same ask() logic, same fixed
prompt set): adds --max-tokens so the divergence can be tested beyond the 32-token truncation,
--only to select prompts, and prints the split-point analysis inline.

Usage: probe_full.py --arm NAME --out DIR [--repeats N] [--max-tokens N] [--only a,b]
"""
import argparse, hashlib, json, pathlib, urllib.request

PROMPTS = [
    ("echo", "Reply with exactly this sentence and nothing else: the pinned experts are the same experts."),
    ("arith", "2+2="),
    ("code", "def add(a, b):\n    return"),
    ("prose", "In one short sentence, state what a page cache is."),
]

def ask(url, prompt, max_tokens):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "enable_thinking": False, "reasoning_effort": "low", "stream": False}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    m = resp["choices"][0]["message"]
    content = m.get("content") or ""
    thinking = m.get("reasoning_content") or ""
    text = content if content.strip() else thinking
    return text, thinking, hashlib.sha256(text.encode()).hexdigest()

def split_analysis(texts):
    ref = texts[0]
    out = []
    for i, t in enumerate(texts[1:], 1):
        if t == ref: continue
        n = 0
        while n < min(len(ref), len(t)) and ref[n] == t[n]: n += 1
        out.append({"run": i, "split_at": n, "ref_ctx": ref[max(0,n-25):n+35], "var_ctx": t[max(0,n-25):n+35]})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8009/v1/chat/completions")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = set(x for x in a.only.split(",") if x)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, prompt in PROMPTS:
        if only and name not in only: continue
        runs = []
        for i in range(a.repeats):
            text, thinking, sha = ask(a.url, prompt, a.max_tokens)
            runs.append({"i": i, "sha256": sha, "chars": len(text), "text": text, "thinking_chars": len(thinking)})
        variants = sorted(set(r["sha256"] for r in runs))
        rows.append({"name": name, "prompt": prompt, "max_tokens": a.max_tokens,
                     "n_variants": len(variants), "runs": runs, "splits": split_analysis([r["text"] for r in runs])})
        print("%-7s variants=%d shas=%s chars=%s" % (name, len(variants),
              [v[:12] for v in variants], [r["chars"] for r in runs]))
        for s in rows[-1]["splits"]:
            print("    run %d splits at %d: ref ...%r var ...%r" % (s["run"], s["split_at"], s["ref_ctx"][:45], s["var_ctx"][:45]))
    path = out / ("probe-full-%s-mt%d.json" % (a.arm, a.max_tokens))
    path.write_text(json.dumps({"arm": a.arm, "url": a.url, "rows": rows}, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
