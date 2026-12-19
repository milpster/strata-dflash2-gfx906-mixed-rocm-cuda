#!/usr/bin/env python3
"""Live reuse pair: ONE long prompt, sent twice, to prove the second call reuses the prefix.

The HTTP client and the word list are imported from conv_cache_diet_soak.py (that file is
not modified).  A thin tap records the raw JSON of each response so usage.prompt_tokens_details
can be read without adding a second client.

Usage:
  python3 live_reuse_pair.py [--bytes 240000] [--elog <engine stderr log>]
"""
import argparse, io, json, os, random, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conv_cache_diet_soak as soak


def build_prompt(n_bytes, seed=20261209):
    """Deterministic repeat/shuffle of the soak tool's WORDS, padded to exactly n_bytes."""
    rng = random.Random(seed)
    parts, total, cycle = [], 0, 0
    while total < n_bytes:
        words = list(soak.WORDS)
        rng.shuffle(words)
        line = " ".join(words) + "\n"
        parts.append(line)
        total += len(line.encode())
        cycle += 1
    text = "".join(parts)[:n_bytes]
    text = text.encode()[:n_bytes].decode("utf-8", errors="ignore")
    return text + "." * (n_bytes - len(text.encode())), cycle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bytes", type=int, default=240000, help="prompt byte budget (~74k tokens)")
    ap.add_argument("--elog", default="/mnt/srcds/Strata/logs/engine-prod-champion-20261129.log")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=2400.0)
    a = ap.parse_args()

    prompt, cycles = build_prompt(a.bytes)
    print(f"prompt bytes={len(prompt.encode())} shuffle_cycles={cycles} chars={len(prompt)}")

    last = {}
    orig = urllib.request.urlopen

    def tap(*args, **kwargs):
        resp = orig(*args, **kwargs)
        with resp:
            data = resp.read()
        last["resp"] = json.loads(data)
        return io.BytesIO(data)

    urllib.request.urlopen = tap
    try:
        offset = os.path.getsize(a.elog) if os.path.exists(a.elog) else 0
        results = []
        for i in (1, 2):
            last.clear()
            wall, text, ct, pt = soak.post(soak.URL, prompt, a.max_tokens, timeout=a.timeout)
            usage = (last.get("resp") or {}).get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            results.append({"call": i, "wall_s": round(wall, 3), "prompt_tokens": pt,
                            "completion_tokens": ct, "cached_tokens": cached, "text": text})
            print(f"call{i}: wall={wall:.3f}s prompt_tokens={pt} completion_tokens={ct} "
                  f"cached_tokens={cached}")
            print(f"call{i}: answer={text!r}")
        print(f"answers_equal={results[0]['text'] == results[1]['text']}")
        if results[0]["prompt_tokens"] and results[1]["wall_s"] > 0:
            print(f"speedup_call2_vs_call1={results[0]['wall_s'] / results[1]['wall_s']:.2f}x")
        with open(a.elog, "r", errors="ignore") as f:
            f.seek(offset)
            tail = f.read()
        print("--- engine log since request offset ---")
        for line in tail.splitlines():
            if "prompt " in line and "reused" in line:
                print("REUSE: " + line)
            if "reading the prompt again" in line:
                print("REREAD: " + line)
        return 0
    finally:
        urllib.request.urlopen = orig


if __name__ == "__main__":
    sys.exit(main())
