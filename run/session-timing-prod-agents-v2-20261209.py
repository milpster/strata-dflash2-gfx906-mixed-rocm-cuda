import sqlite3, json, os, datetime, time

DB = os.path.expanduser("~/.local/share/opencode2/opencode.db")
con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
con.row_factory = sqlite3.Row

def cols(t): return [r["name"] for r in con.execute("PRAGMA table_info(%s)" % t)]
sm, sp = cols("session_message"), cols("session_part")
print("session_message cols:", sm)
print("session_part cols:", sp)

r = con.execute("SELECT * FROM session_message ORDER BY time_created DESC LIMIT 1").fetchone()
d = json.loads(r["data"])
print()
print("newest session_message row keys:", sorted(d.keys()))
print("role/provider/model/variant:", d.get("role"), d.get("providerID"), d.get("modelID"), d.get("variant"))
print("time:", json.dumps(d.get("time"))[:120])
print("created local:", datetime.datetime.fromtimestamp((d.get("time") or {}).get("created",0)/1000).strftime("%m-%d %H:%M"))

r = con.execute("SELECT * FROM session_part ORDER BY time_created DESC LIMIT 1").fetchone()
d2 = json.loads(r["data"])
print()
print("newest session_part row keys:", sorted(d2.keys()))
print("part type:", d2.get("type"))
if d2.get("time"): print("part time keys:", sorted((d2.get("time") or {}).keys()))

# ---- today's llamacpp census ----
start_ms = 1796598000000  # 2026-12-07 00:00 local
print()
print("== today's assistant messages by provider/model (v2 tables) ==")
for row in con.execute(
    "SELECT json_extract(data,'$.providerID') p, json_extract(data,'$.modelID') m, count(*) c "
    "FROM session_message WHERE time_created >= ? AND json_extract(data,'$.role')='assistant' "
    "GROUP BY p, m ORDER BY c DESC LIMIT 15", (start_ms,)):
    print("  ", row["p"], row["m"], ":", row["c"])

print()
print("== today's llamacpp messages by model ==")
for row in con.execute(
    "SELECT json_extract(data,'$.modelID') m, count(*) c, min(json_extract(data,'$.time.created')) mn, max(json_extract(data,'$.time.created')) mx "
    "FROM session_message WHERE time_created >= ? AND json_extract(data,'$.providerID')='llamacpp' AND json_extract(data,'$.role')='assistant' "
    "GROUP BY m ORDER BY c DESC", (start_ms,)):
    print("  ", row["m"], "msgs:", row["c"],
          "| first:", datetime.datetime.fromtimestamp(row["mn"]/1000).strftime("%H:%M"),
          "last:", datetime.datetime.fromtimestamp(row["mx"]/1000).strftime("%H:%M"))

# ---- step reconstruction on today's llamacpp assistant messages ----
print()
print("== timing analysis ==")
msgs = con.execute(
    "SELECT id, session_id, data FROM session_message WHERE time_created >= ? "
    "AND json_extract(data,'$.providerID')='llamacpp' AND json_extract(data,'$.role')='assistant'",
    (start_ms,)).fetchall()
print("llamacpp assistant messages today:", len(msgs))
if not msgs:
    print("no data - stop here")
    raise SystemExit

ids = [m["id"] for m in msgs]
parts_by_msg = {i: [] for i in ids}
q = "SELECT message_id, id, data FROM session_part WHERE message_id IN (%s)" % ",".join("?"*min(500,len(ids)))
def chunks(lst, n):
    for i in range(0, len(lst), n): yield lst[i:i+n]
for ch in chunks(ids, 500):
    q = "SELECT message_id, id, data FROM session_part WHERE message_id IN (%s)" % ",".join("?"*len(ch))
    for row in con.execute(q, ch):
        parts_by_msg[row["message_id"]].append((row["id"], json.loads(row["data"])))

def pct(arr, p):
    if not arr: return None
    s = sorted(arr); return s[min(len(s)-1, int(p*len(s)))]

all_steps = []
err_count = 0
for m in msgs:
    d = json.loads(m["data"])
    created = (d.get("time") or {}).get("created")
    streams, tools, finishes = [], [], []
    for pid, pd in parts_by_msg[m["id"]]:
        t = pd.get("type")
        if t in ("reasoning", "text"):
            tm = pd.get("time") or {}
            if tm.get("start") and tm.get("end"):
                streams.append((pid, t, tm["start"], tm["end"], len(pd.get("text") or "")))
        elif t == "tool":
            ste = (pd.get("state") or {}).get("time") or {}
            if ste.get("end"): tools.append((ste["end"], pid))
        elif t == "step-finish": finishes.append((pid, pd.get("tokens") or {}))
        elif t == "error": err_count += 1
    streams.sort(key=lambda x: x[0]); tools.sort(); finishes.sort(key=lambda x: x[0])
    step_starts = []
    prev_end = None; ti = 0; last_tool_end = 0
    for si, s in enumerate(streams):
        while ti < len(tools) and tools[ti][0] <= s[2]:
            last_tool_end = max(last_tool_end, tools[ti][0]); ti += 1
        if prev_end is None or last_tool_end > prev_end:
            step_starts.append((si, created if prev_end is None else last_tool_end))
        prev_end = s[3]
    for bi, (si, tstart) in enumerate(step_starts):
        ei = step_starts[bi+1][0] if bi+1 < len(step_starts) else len(streams)
        ss = [s for s in streams[si:ei] if (s[3]-s[2]) <= 600000]
        if not ss: continue
        infill = max(0, ss[0][2] - tstart)
        if infill > 300000: continue
        think = sum(s[3]-s[2] for s in ss if s[1]=="reasoning")
        out = sum(s[3]-s[2] for s in ss if s[1]=="text")
        rch = sum(s[4] for s in ss if s[1]=="reasoning")
        och = sum(s[4] for s in ss if s[1]=="text")
        last_sid = ss[-1][0]
        toks = None
        for fid, tk in finishes:
            if fid > last_sid: toks = tk; break
        all_steps.append({
            "session": (m["session_id"] or "?")[-8:], "model": d.get("modelID"), "variant": d.get("variant"),
            "infill": infill/1000, "think": think/1000, "out": out/1000, "rch": rch, "och": och,
            "tok_in": (toks or {}).get("input"), "tok_out": (toks or {}).get("output"),
            "cr": ((toks or {}).get("cache") or {}).get("read"), "cw": ((toks or {}).get("cache") or {}).get("write"),
        })

print("steps reconstructed (post-hygiene):", len(all_steps), "| error parts today:", err_count)
sessions = {}
for st in all_steps: sessions.setdefault(st["session"], []).append(st)
print()
hdr = "%-10s %-18s %-4s %-8s %-9s %-8s %-8s %-8s %-9s %-10s %-6s %-9s %s" % ("session","model","var","n","infill_s","think_s","out_s","rch","och","out_ch/s","p90","ctx_tok","c_rd%")
print(hdr)
overall = {"infill":[], "think":[], "out":[], "rch":[], "och":[], "spd":[], "ctx":[], "cr":[]}
for sess, sts in sessions.items():
    infill=[s["infill"] for s in sts]; think=[s["think"] for s in sts if s["think"]>0]
    out=[s["out"] for s in sts if s["out"]>0]; rch=[s["rch"] for s in sts]; och=[s["och"] for s in sts]
    spd=[s["och"]/s["out"] for s in sts if s["out"]>0 and s["och"]>0]
    ctx=[(s["tok_in"] or 0)+(s["cr"] or 0)+(s["cw"] or 0) for s in sts if s["tok_in"] is not None]
    cr=[(s["cr"] or 0)/c for s,c in zip(sts,ctx) if c and s["tok_in"] is not None]
    for k,v in [("infill",infill),("think",think),("out",out),("rch",rch),("och",och),("spd",spd),("ctx",ctx),("cr",cr)]: overall[k]+=v
    print("%-10s %-18s %-4s %-8d %-9.1f %-8.1f %-8.1f %-8d %-9d %-10.0f %-6.0f %-9d %s" % (
        sess, sts[0]["model"], sts[0]["variant"] or "-", len(sts),
        pct(infill,.5) or 0, pct(think,.5) or 0, pct(out,.5) or 0,
        int(pct(rch,.5) or 0), int(pct(och,.5) or 0),
        pct(spd,.5) or 0, pct(spd,.9) or 0,
        int(pct(ctx,.5) or 0) if ctx else -1,
        round(100*pct(cr,.5),0) if cr else "-"))
print()
if all_steps:
    print("OVERALL n=%d  infill p50/p90 %.1f/%.1f s  think p50 %.1f s  out p50 %.1f s  out_ch/s p50/p90 %.0f/%.0f" % (
        len(all_steps), pct(overall["infill"],.5), pct(overall["infill"],.9),
        pct(overall["think"],.5) or 0, pct(overall["out"],.5) or 0,
        pct(overall["spd"],.5) or 0, pct(overall["spd"],.9) or 0))
    print("thinking amount p50/p90 chars: %d / %d" % (int(pct(overall["rch"],.5) or 0), int(pct(overall["rch"],.9) or 0)))
    print("context p50 %d tok, cache-read share p50 %s%%" % (int(pct(overall["ctx"],.5) or 0), round(100*pct(overall["cr"],.5),1) if overall["cr"] else "-"))
