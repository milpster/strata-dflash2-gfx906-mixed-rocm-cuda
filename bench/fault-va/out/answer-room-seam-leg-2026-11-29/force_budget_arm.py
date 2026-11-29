#!/usr/bin/env python3
"""Forced-budget answer_room arm: the R2 prompt and engine, with the reasoning budget cut low
enough that the thinking budget is reached deterministically (the R2 replay's thinking ended at
277 < 512, so its continuation never fired). Same prompt file, same engine, thinking ON.

Records the wall, the reply, and the engine/server log offsets so the prompt summary lines
(reused = RESUME, read = prompt_read) can be attributed to this arm only.
"""
import argparse, json, os, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8009/v1/chat/completions")
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--budget", type=int, default=96)
ap.add_argument("--max-tokens", type=int, default=1024)
ap.add_argument("--out", required=True)
ap.add_argument("--elog", required=True)
ap.add_argument("--slog", required=True)
a = ap.parse_args()

prompt = open(a.prompt_file, "rb").read().decode("utf-8", "replace")
body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens,
        "temperature": 0, "reasoning_budget_tokens": a.budget, "stream": False}
e0, s0 = os.path.getsize(a.elog), os.path.getsize(a.slog)
t0 = time.time()
req = urllib.request.Request(a.url, data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=3600) as r:
        raw = r.read().decode("utf-8", "replace")
    rc, err = 0, None
except Exception as exc:                      # a failed arm is recorded, not hidden
    raw, rc, err = "", 1, f"{type(exc).__name__}: {exc}"
wall = time.time() - t0
msg = {}
if raw:
    try:
        j = json.loads(raw)
        msg = j["choices"][0].get("message", {})
        usage = j.get("usage", {})
    except Exception:
        msg, usage = {}, {}
else:
    usage = {}
rec = {"arm": "SEAM-force-budget", "budget": a.budget, "max_tokens": a.max_tokens,
       "wall_s": round(wall, 3), "exit_code": rc, "error": err, "usage": usage if raw else {},
       "content_chars": len(msg.get("content") or ""),
       "reasoning_chars": len(msg.get("reasoning_content") or ""),
       "content": msg.get("content"), "reasoning_head": (msg.get("reasoning_content") or "")[:400],
       "elog_start": e0, "elog_end": os.path.getsize(a.elog),
       "slog_start": s0, "slog_end": os.path.getsize(a.slog)}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(rec, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in rec.items() if k not in ("content", "reasoning_head")}, indent=1))
