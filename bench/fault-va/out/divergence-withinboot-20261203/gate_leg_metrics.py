#!/usr/bin/env python3
"""gate_leg_metrics.py - ONE gate leg's numbers, from the artifacts the leg already wrote.

Reads the leg record ab9_driver.py wrote (<records>/<arm>-<leg>.json) and the leg's own slice of
the engine log (record["requests"][k]["elog_start"/"elog_end"], raw byte offsets), and prints
the per-leg line the gate table is built from:

  gen_tps, ttft, completion sha, max_rss_mib, min_avail_mib, max_swap_used_mib, per-card
  max_vram_mib - the rate never apart from its memory (operator rule).

WHERE EACH NUMBER COMES FROM (nothing is re-measured here; no boot, no GPU, no :8009)
  gen_tps   request 0's own summary line, the engine's stderr at generate.cpp:24306:
            "strata serve: prompt N tokens = R reused + X read in T ms (P tok/s), G generated
             in M ms (Q tok/s), drafts accepted ..." -> Q. Request 0 is the leg's cold prefill
            and the only comparable request: request 1 is a warm send that reuses the prompt
            (measured A1-r1: req0 33.0 tok/s, req1 33.9 tok/s), and the castagna gate table was
            read the same way ("request-0 generation tps from the per-leg engine logs, the
            honest comparable").
  ttft      request 0's time to first token, in seconds: the engine's prompt-read ms
            (T in the same line) + the time of the first generated token (M / G). It is an
            ESTIMATE of the same quantity a client sees, derived only from the engine's own
            numbers, and is labelled as such; the driver does not time the first token.
  sha256    the record's own digest of the completion (request 1's digest is recorded too: the
            warm-warm pair is what the within-arm reproducibility read compares).
  memory    record["mem"] straight from MemSampler (ab9_driver.py:257-293, 407-415): max_rss_mib
            (VmHWM, reset via clear_refs), min_avail_mib (MemAvailable low-water), max_swap_used_mib
            (SwapCached+SwapFree delta), max_vram_mib per card (amdgpu sysfs / nvidia-smi).

usage: gate_leg_metrics.py --record <leg>.json [--json]
Exit 0 when every required field is present; 3 when a field is missing (a partial leg is
reported, never silently filled).
"""
from __future__ import annotations

import argparse
import json
import re
import sys

# The engine's per-request summary (generate.cpp:24306). Group order: total, reused, read,
# read_ms, read_tps, gen, gen_ms, gen_tps.
PROMPT_RE = re.compile(
    r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\)")


def window(raw: bytes, start, end) -> str:
    """One request's slice of the RAW log, then the nulls stripped.

    elog_start/elog_end are os.stat().st_size values (ab9_driver.py:153-154, 365-376), i.e. raw
    byte offsets, so the slice comes first and the nulls after: stripping first would shift every
    later offset (analyze_withinboot.py:121-132 makes the same point).
    """
    if start is None or end is None:
        return raw.replace(b"\0", b"").decode("utf-8", "replace")
    start = max(0, min(int(start), len(raw)))
    end = max(start, min(int(end), len(raw)))
    return raw[start:end].replace(b"\0", b"").decode("utf-8", "replace")


def first_summary(text: str) -> dict | None:
    m = PROMPT_RE.search(text)
    if not m:
        return None
    total, reused, read, read_ms, read_tps, gen, gen_ms, gen_tps = m.groups()
    return {
        "prompt_tokens": int(total), "reused": int(reused), "read": int(read),
        "read_ms": float(read_ms), "read_tps": float(read_tps),
        "generated": int(gen), "gen_ms": float(gen_ms), "gen_tps": float(gen_tps),
    }


def leg_metrics(record_path: str) -> dict:
    with open(record_path, encoding="utf-8") as f:
        rec = json.load(f)
    reqs = rec.get("requests") or []
    if not reqs:
        raise SystemExit(f"REFUSING: {record_path} has no requests[]")
    req0 = reqs[0]
    raw = b""
    if rec.get("elog"):
        try:
            with open(rec["elog"], "rb") as f:
                raw = f.read()
        except OSError:
            raw = b""
    text0 = window(raw, req0.get("elog_start"), req0.get("elog_end"))
    s = first_summary(text0)
    mem = rec.get("mem") or {}

    out = {
        "record": record_path,
        "arm": rec.get("arm"),
        "leg": rec.get("leg"),
        "kind": rec.get("kind"),
        "ctx": rec.get("ctx"),
        "max_tokens": rec.get("max_tokens"),
        "ts": rec.get("ts"),
        "sha256": rec.get("sha256"),
        "req0_sha256": req0.get("response_sha256"),
        "req1_sha256": reqs[1].get("response_sha256") if len(reqs) > 1 else None,
        "req0_wall_s": req0.get("wall_s"),
        "requests": len(reqs),
        "engine_sha256": rec.get("engine_sha256"),
        "engine_exe": rec.get("engine_exe"),
        "gen_tps": None, "ttft_s": None, "gen_tokens": None, "read_tps": None,
        "mem": {
            "max_rss_mib": mem.get("max_rss_mib"),
            "min_avail_mib": mem.get("min_avail_mib"),
            "max_swap_used_mib": mem.get("max_swap_used_mib"),
            "max_vram_mib": mem.get("max_vram_mib"),
        },
    }
    if s:
        out.update(gen_tps=s["gen_tps"], gen_tokens=s["generated"], read_tps=s["read_tps"],
                   prompt_tokens=s["prompt_tokens"], reused=s["reused"], read=s["read"])
        # time to first token = the prompt read + the first generated token's share of the decode.
        # An estimate, named as one: the driver times walls, not the first token.
        out["ttft_s"] = round(s["read_ms"] / 1000.0 + (s["gen_ms"] / s["generated"] / 1000.0
                                                       if s["generated"] > 0 else 0.0), 3)
        out["ttft_from"] = "estimate: read_ms + gen_ms/generated (engine summary, request 0)"
    missing = [k for k in ("gen_tps", "sha256") if out.get(k) in (None, "")]
    for k, v in out["mem"].items():
        if v is None:
            missing.append("mem." + k)
    out["missing"] = missing
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True, help="the leg record ab9_driver.py wrote")
    ap.add_argument("--json", action="store_true", help="print the metrics as one JSON object")
    a = ap.parse_args()
    m = leg_metrics(a.record)
    if a.json:
        print(json.dumps(m, indent=1))
    else:
        mem = m["mem"]
        vram = ", ".join(f"{k} {v}" for k, v in sorted((mem.get("max_vram_mib") or {}).items()))
        print(f"{m['arm']}-{m['leg']}: gen_tps {m['gen_tps']} ttft_s {m['ttft_s']} "
              f"sha {m['sha256']} | rss {mem['max_rss_mib']} MiB min_avail {mem['min_avail_mib']} MiB "
              f"swap_used {mem['max_swap_used_mib']} MiB vram [{vram}]"
              + (f"  MISSING: {m['missing']}" if m["missing"] else ""))
    return 3 if m["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
