#!/usr/bin/env python3
"""G4 byte-identity twin request (the plan's default-path requirement).

Sends the SAME small request twice to the engine serving :8009 - temperature 0 (the engine's
greedy default: serve/server.py says temperature=0 is not forwarded and greedy is the default),
thinking off, plain request, no hold, no early-end, plain close (no STOP line) - and records each
completion's text and sha256 plus the serving engine's sha256. It is the same script on either
engine: run it now against the candidate, and again in a prod-down moment against the champion
binary; the two JSON files are the byte-identity pair.

  python3 det_twin.py --out <file.json>
"""
import argparse
import hashlib
import json
import pathlib
import time
import urllib.request

URL = "http://127.0.0.1:8009/v1/chat/completions"
PROMPT = ("List the three states of a cache line in a write-back cache and one sentence on when "
          "each is entered.")
BODY = {
    "model": "swift-1.5-ud-iq3xxs-managed",
    "messages": [{"role": "user", "content": PROMPT}],
    "max_tokens": 64,
    "temperature": 0,
    "reasoning_effort": "none",
    "chat_template_kwargs": {"enable_thinking": False},
    "stream": False,
}


def engine_sha() -> str:
    import glob
    import os
    for p in ("run/prod-swift15-f16kv-mixed-supervisor.json",):
        try:
            j = json.loads(pathlib.Path(p).read_text())
            pid = j.get("engine_pid")
            if pid and os.path.exists(f"/proc/{pid}/exe"):
                return hashlib.sha256(open(f"/proc/{pid}/exe", "rb").read()).hexdigest()
        except Exception:
            pass
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sha = engine_sha()
    rows = []
    for i in range(2):
        req = urllib.request.Request(URL, data=json.dumps(BODY).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.loads(r.read().decode())
        wall = time.time() - t0
        c = d["choices"][0]["message"].get("content") or ""
        rows.append({"index": i, "wall_s": round(wall, 3), "chars": len(c),
                     "sha256": hashlib.sha256(c.encode()).hexdigest(), "text": c})
        print(f"twin {i}: {len(c)} chars sha256 {rows[-1]['sha256']} wall {wall:.2f}s", flush=True)
    out = {"prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(), "prompt": PROMPT,
           "settings": {k: v for k, v in BODY.items() if k != "messages"},
           "engine_sha256": sha, "requests": rows,
           "identical": len({r["sha256"] for r in rows}) == 1}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print("identical:", out["identical"], "engine", sha[:16])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
