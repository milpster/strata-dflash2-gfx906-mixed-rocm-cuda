import sqlite3, json, os, datetime

DB = os.path.expanduser("~/.local/share/opencode2/opencode.db")
con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
con.row_factory = sqlite3.Row
start_ms = 1796598000000  # 2026-12-07 00:00 local

r = con.execute("SELECT data FROM session_message WHERE time_created >= ? AND type='assistant' ORDER BY time_created DESC LIMIT 1", (start_ms,)).fetchone()
d = json.loads(r["data"])
print("assistant msg keys:", sorted(d.keys()))
print("time:", json.dumps(d.get("time")))
for k in ("tokens", "cost", "finish"):
    if d.get(k) is not None: print(k + ":", json.dumps(d.get(k))[:220])
print()

msgs = con.execute("SELECT id, session_id, time_created, data FROM session_message WHERE time_created >= ? AND type='assistant'", (start_ms,)).fetchall()
rows = []
for m in msgs:
    d = json.loads(m["data"])
    mdl = d.get("model") or {}
    rows.append((m, d, mdl))
llm = [x for x in rows if x[2].get("providerID") == "llamacpp"]
print("assistant messages today: total %d, llamacpp/prod: %d" % (len(rows), len(llm)))
by_sess = {}
for m, d, mdl in llm:
    by_sess.setdefault(m["session_id"], []).append((m, d, mdl))
print("prod-riding sessions today:", len(by_sess))
for sid, lst in by_sess.items():
    ag = lst[0][1].get("agent")
    print("  ", sid[-8:], "agent:", ag, "model:", lst[0][2].get("id"), "variant:", lst[0][2].get("variant"), "msgs:", len(lst),
          "| first:", datetime.datetime.fromtimestamp(min(m["time_created"] for m,_,_ in lst)/1000).strftime("%H:%M"),
          "last:", datetime.datetime.fromtimestamp(max(m["time_created"] for m,_,_ in lst)/1000).strftime("%H:%M"))

def pct(a, p):
    if not a: return None
    s = sorted(a); return s[min(len(s)-1, int(p*len(s)))]

print()
print("== per-message timing (prod sessions) ==")
allm = []
for sid, lst in by_sess.items():
    ids = [m["id"] for m, _, _ in lst]
    pmap = {i: [] for i in ids}
    def chunks(l, n):
        for i in range(0, len(l), n): yield l[i:i+n]
    for ch in chunks(ids, 500):
        q = "SELECT message_id, type, data FROM session_part WHERE message_id IN (%s)" % ",".join("?"*len(ch))
        for row in con.execute(q, ch):
            pmap[row["message_id"]].append((row["type"], json.loads(row["data"])))
    sess_rows = []
    for m, d, mdl in lst:
        t = d.get("time") or {}
        created, ft, done = t.get("created"), t.get("firstToken"), t.get("completed")
        if not (created and ft and done): continue
        think = 0; rch = 0; och = 0; ntool = 0; tok = d.get("tokens") or {}
        for typ, pd in pmap[m["id"]]:
            if typ == "reasoning":
                pt = pd.get("time") or {}
                if pt.get("created") and pt.get("completed"):
                    think += pt["completed"] - pt["created"]
                rch += len(pd.get("text") or "")
            elif typ == "text":
                och += len(pd.get("text") or "")
            elif typ == "tool":
                ntool += 1
        sess_rows.append({
            "infill": (ft-created)/1000, "think": think/1000, "gen": (done-ft)/1000,
            "wall": (done-created)/1000, "rch": rch, "och": och, "ntool": ntool,
            "tok_in": tok.get("input"), "tok_out": tok.get("output"),
            "cache": (tok.get("cache") or {}),
        })
    allm += sess_rows
    infill=[r["infill"] for r in sess_rows]; think=[r["think"] for r in sess_rows if r["think"]>0]
    gen=[r["gen"] for r in sess_rows]; wall=[r["wall"] for r in sess_rows]
    rch=[r["rch"] for r in sess_rows]; och=[r["och"] for r in sess_rows]
    rspd=[r["rch"]/r["think"] for r in sess_rows if r["think"]>0 and r["rch"]>0]
    ntool=[r["ntool"] for r in sess_rows]
    print("%-10s n=%-5d infill p50/p90 %5.1f/%5.1f s | think p50 %5.1f s | gen p50 %5.1f s | wall p50 %5.1f s | rch p50 %6d | och p50 %5d | think ch/s p50 %4.0f | tools p50 %d" % (
        sid[-8:], len(sess_rows), pct(infill,.5), pct(infill,.9), pct(think,.5) or 0,
        pct(gen,.5) or 0, pct(wall,.5) or 0, int(pct(rch,.5) or 0), int(pct(och,.5) or 0),
        pct(rspd,.5) or 0, pct(ntool,.5) or 0))
    if sess_rows and sess_rows[0]["tok_in"] is not None:
        ti=[r["tok_in"] for r in sess_rows if r["tok_in"] is not None]
        cr=[(r["cache"].get("read") or 0) for r in sess_rows]
        cw=[(r["cache"].get("write") or 0) for r in sess_rows]
        ctx=[(a or 0)+b+c for a,b,c in zip(ti,cr,cw) if a is not None]
        crs=[b/ct for b,ct in zip(cr,ctx) if ct]
        print("            tokens: in p50 %d, cache-read-share p50 %s%%" % (int(pct(ti,.5) or 0), round(100*pct(crs,.5),0) if crs else "-"))

print()
if allm:
    infill=[r["infill"] for r in allm]; think=[r["think"] for r in allm if r["think"]>0]
    gen=[r["gen"] for r in allm]; wall=[r["wall"] for r in allm]
    rch=[r["rch"] for r in allm]; och=[r["och"] for r in allm]
    rspd=[r["rch"]/r["think"] for r in allm if r["think"]>0 and r["rch"]>0]
    print("OVERALL n=%d" % len(allm))
    print("infill  p50/p90/p10: %.1f / %.1f / %.1f s" % (pct(infill,.5), pct(infill,.9), pct(infill,.1)))
    print("think   p50/p90: %.1f / %.1f s   (chars p50/p90: %d / %d)" % (pct(think,.5), pct(think,.9), pct(rch,.5), pct(rch,.9)))
    print("gen     p50/p90: %.1f / %.1f s" % (pct(gen,.5), pct(gen,.9)))
    print("wall    p50/p90: %.1f / %.1f s" % (pct(wall,.5), pct(wall,.9)))
    print("thinking speed p50/p90: %.0f / %.0f chars/s" % (pct(rspd,.5), pct(rspd,.9)))
    n0out = sum(1 for r in allm if r["och"] == 0)
    print("messages with zero text output (tool-only turns): %d of %d" % (n0out, len(allm)))
