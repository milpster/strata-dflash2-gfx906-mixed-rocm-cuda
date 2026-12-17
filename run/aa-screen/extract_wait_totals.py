#!/usr/bin/env python3
"""Per-boot wait totals for the A/A screen.

engine: sum wait_us/apply_us/helper_us over the 'rpcprofile: span' lines (STRATA_ENGINE_SPANS)
helper: sum queue_us/lock_us over the 'rpcprofile: serve' lines in the request's hlog slice,
        split into tier=p (prompt, the 144k read) and tier=w
"""
import json
import re

ROOT = "/mnt/srcds/Strata"
KV = re.compile(r"(\w+)=(-?\d+)")


def kv(line):
    return {k: int(v) for k, v in KV.findall(line)}


rows = []
for i in (1, 2, 3):
    rec = json.load(open("%s/bench/fault-va/out/aa-screen/records/%d/A-dec144k.json" % (ROOT, i)))
    elog = rec["elog"]
    judge = [ln for ln in open(elog, errors="replace") if "strata serve: prompt" in ln]
    spans = [kv(ln) for ln in open(elog, errors="replace") if "rpcprofile: span" in ln]
    hpath = rec["hlog"]
    with open(hpath, "rb") as f:
        f.seek(rec["hlog_start"])
        blob = f.read(rec["hlog_end"] - rec["hlog_start"]).decode("utf-8", "replace")
    serve = [kv(ln) for ln in blob.splitlines() if "rpcprofile: serve" in ln]
    claims = [s for s in spans if s.get("claim") == 1]
    p = [s for s in serve if "tier=p" in "" or True]
    tier_p = [kv(ln) for ln in blob.splitlines() if "rpcprofile: serve tier=p" in ln]
    tier_w = [kv(ln) for ln in blob.splitlines() if "rpcprofile: serve tier=w" in ln]
    total = lambda rows, k: sum(r.get(k, 0) for r in rows) / 1e6
    rows.append({
        "boot": i,
        "judge": judge[0].strip() if judge else "MISSING",
        "n_judge": len(judge),
        "reused": int(re.search(r"= (\d+) reused", judge[0]).group(1)) if judge else None,
        "read_ms": int(re.search(r"read in (\d+) ms", judge[0]).group(1)) if judge else None,
        "read_tps": float(re.search(r"\(([\d.]+) tok/s\)", judge[0]).group(1)) if judge else None,
        "span_lines": len(spans),
        "claims": len(claims),
        "engine_wait_s": round(total(claims, "wait_us"), 4),
        "engine_apply_s": round(total(claims, "apply_us"), 4),
        "engine_helper_s": round(total(claims, "helper_us"), 4),
        "helper_p_lines": len(tier_p),
        "helper_lock_s": round(total(tier_p, "lock_us"), 4),
        "helper_queue_s": round(total(tier_p, "queue_us"), 4),
        "helper_w_lines": len(tier_w),
        "helper_w_lock_s": round(total(tier_w, "lock_us"), 4),
    })

for r in rows:
    print(json.dumps(r))

def spread(vals):
    lo, hi, mean = min(vals), max(vals), sum(vals) / len(vals)
    return {"min": round(lo, 4), "max": round(hi, 4), "mean": round(mean, 4),
            "abs_s": round(hi - lo, 4),
            "pct_of_mean": round(100 * (hi - lo) / mean, 2) if mean else None}

for key in ("engine_wait_s", "helper_lock_s", "helper_queue_s", "engine_helper_s"):
    all3 = [r[key] for r in rows]
    last2 = all3[1:]
    print(key, "all3", spread(all3), "boots2-3", spread(last2))
