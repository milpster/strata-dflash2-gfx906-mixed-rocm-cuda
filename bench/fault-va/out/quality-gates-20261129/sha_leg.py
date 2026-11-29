#!/usr/bin/env python3
"""Temp-0 greedy SHA leg for the 2026-11-29 quality gates.

One fixed prompt set, temperature 0, fixed max_tokens, against whichever arm's engine is on the
port. Hashes the reply TEXT (never the raw JSON: timing fields differ every run). Reused shape
from bench/fault-va/out/coldfill-2026-11-29/probe_text.py, extended to a small prompt set so a
divergence can be counted rather than only noticed.

Usage: sha_leg.py --url http://127.0.0.1:8009/v1/chat/completions --arm P1 --out <dir>
"""
import argparse
import hashlib
import json
import pathlib
import urllib.request

# A short fixed set: one instruction-following prompt, one arithmetic prompt (the promotion's own
# 2+2 probe), one exact-echo prompt, one short completion prompt. Cheap and repeatable.
PROMPTS = [
    ("echo", "Reply with exactly this sentence and nothing else: the pinned experts are the same experts."),
    ("arith", "2+2="),
    ("code", "def add(a, b):\n    return"),
    ("prose", "In one short sentence, state what a page cache is."),
]


def ask(url, prompt, max_tokens=32):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "enable_thinking": False, "reasoning_effort": "low", "stream": False}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.load(r)
    m = resp["choices"][0]["message"]
    content = m.get("content") or ""
    thinking = m.get("reasoning_content") or ""
    # Hash the reply TEXT with the same fallback the promotion probe used: some prompts come back
    # with an empty `content` and the answer in `reasoning_content` (enable_thinking False does not
    # guarantee an empty reasoning field on this server). Hashing only `content` produced four
    # empty-string shas on the first P0 attempt - a probe defect, not a divergence.
    text = content if content.strip() else thinking
    return text, thinking, hashlib.sha256(text.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8009/v1/chat/completions")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, prompt in PROMPTS:
        runs = []
        for i in range(a.repeats):
            text, thinking, sha = ask(a.url, prompt)
            runs.append({"i": i, "sha256": sha, "chars": len(text), "text": text,
                         "thinking_chars": len(thinking)})
        rows.append({"name": name, "prompt": prompt, "runs": runs,
                     "self_identical": len({r["sha256"] for r in runs}) == 1})
    path = out / ("sha-%s.json" % a.arm)
    path.write_text(json.dumps({"arm": a.arm, "url": a.url, "rows": rows}, indent=1))
    for r in rows:
        print("%-7s self_identical=%s sha=%s chars=%s" % (
            r["name"], r["self_identical"], r["runs"][0]["sha256"][:16],
            [x["chars"] for x in r["runs"]]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
