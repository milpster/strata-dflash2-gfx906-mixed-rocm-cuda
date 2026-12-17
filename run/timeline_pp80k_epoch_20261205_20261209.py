#!/usr/bin/env python3
"""Timeline of every pp80k-corpus leg on disk (prompt_sha e0f53e97...).
Reads only records JSONs + the elog slice each record points at. Read-only."""
import json, glob, os, re, datetime, sys

ROOT = "/mnt/srcds/Strata"
PROMPT = "e0f53e971c3d10e2"
rows = []
seen = set()
for path in glob.glob(os.path.join(ROOT, "bench/**/*.json"), recursive=True):
    if "/corpus/" in path or "/bootcfg/" in path or "/boots/" in path:
        continue
    try:
        if os.path.getsize(path) > 8_000_000:
            continue
        d = json.load(open(path))
    except Exception:
        continue
    if not isinstance(d, dict):
        continue
    ps = d.get("prompt_sha256") or ""
    if not ps.startswith(PROMPT):
        continue
    reqs = d.get("requests") or [{}]
    r0 = reqs[0] if isinstance(reqs, list) and reqs else {}
    sha = d.get("sha256") or r0.get("response_sha256") or ""
    ts = d.get("ts")
    when = (datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
            if isinstance(ts, (int, float)) else "?")
    elog = d.get("elog") or ""
    e0 = r0.get("elog_start", d.get("elog_start"))
    e1 = r0.get("elog_end", d.get("elog_end"))
    tpw = acc = hrows = cap = ""
    if elog and os.path.exists(elog) and isinstance(e0, int) and isinstance(e1, int):
        try:
            with open(elog, "rb") as f:
                f.seek(max(0, e0)); blob = f.read(max(0, e1 - e0)).replace(b"\0", b"").decode("utf-8", "replace")
            tw = re.findall(r"(\d+\.\d+) tokens/window", blob)
            ac = re.findall(r"drafts accepted (\d+) of (\d+)", blob)
            if tw: tpw = tw[-1]
            if ac: acc = "%s/%s" % ac[-1]
        except Exception as e:
            tpw = "elog-err"
    # helper fill from the sibling helper log when present
    hlog = d.get("hlog")
    if hlog and os.path.exists(hlog):
        try:
            hb = open(hlog, "rb").read().replace(b"\0", b"").decode("utf-8", "replace")
            m = re.findall(r"fill-mib cap (\d+)", hb);  cap = m[0] if m else ""
            m = re.findall(r"filled (\d+) slots", hb);  hrows = m[0] if m else ""
        except Exception:
            pass
    key = (when, sha[:8], d.get("engine_sha256","")[:8])
    if key in seen: continue
    seen.add(key)
    rows.append(dict(when=when, sha=sha[:8], engine=(d.get("engine_sha256") or "")[:8],
                     tpw=tpw, acc=acc, hrows=hrows, cap=cap,
                     tps=(str(round(256/(d["wall_s"]*0+d["wall_s"]),1)) if d.get("wall_s") else ""),
                     kind=d.get("kind",""), arm=d.get("arm",""), leg=d.get("leg",""),
                     path=path.replace(ROOT+"/","")))

rows.sort(key=lambda r: r["when"])
print("%-19s %-9s %-10s %-6s %-9s %-5s %-5s %-9s %s" % ("when(local)","resp_sha","engine","tpw","acc","hfill","cap","tps_src","path"))
for r in rows:
    print("%-19s %-9s %-10s %-6s %-9s %-5s %-5s %-9s %s" % (
        r["when"], r["sha"], r["engine"], r["tpw"], r["acc"], r["hrows"], r["cap"],
        r["kind"] or r["arm"], r["path"]))
print("\n#legs:", len(rows))
