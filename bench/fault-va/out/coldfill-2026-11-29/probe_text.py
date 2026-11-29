#!/usr/bin/env python3
"""probe_text.py - inside one boot: the same greedy request twice, and whether the text reproduces.

Why: the window's correctness check is "diff every reply against C0's". That check is only
meaningful if the engine reproduces its own greedy decode. This probe measures that baseline on
the boot under test, after the measured leg, with a short fixed prompt (cheap, no pool pressure).
"""
import argparse
import hashlib
import json
import urllib.request

PROMPT = ("Reply with exactly this sentence and nothing else: "
          "the pinned experts are the same experts.")


def ask(url, timeout=300):
    body = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 32,
            "temperature": 0, "enable_thinking": False, "reasoning_effort": "low",
            "stream": False}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.load(r)
    m = resp["choices"][0]["message"]
    text = m.get("content") or m.get("reasoning_content") or ""
    return text, hashlib.sha256(text.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8009/v1/chat/completions")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = []
    for i in range(2):
        text, sha = ask(a.url)
        runs.append({"index": i, "chars": len(text), "sha256": sha, "text": text})
    same = runs[0]["sha256"] == runs[1]["sha256"]
    out = {"prompt": PROMPT, "identical": same, "runs": runs}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"identical": same, "sha": runs[0]["sha256"][:16],
                      "chars": [r["chars"] for r in runs]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
