import sqlite3, json, os, time, datetime

DB = os.path.expanduser("~/.local/share/opencode2/opencode.db")
today_local = datetime.datetime(2026, 12, 9, 0, 0, 0)
start_ms = int(time.mktime(today_local.timetuple()) * 1000)

con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
con.row_factory = sqlite3.Row

msgs = con.execute(
    "SELECT id, data FROM message WHERE json_extract(data,'$.time.created') >= ? "
    "AND json_extract(data,'$.providerID') = 'llamacpp' "
    "AND json_extract(data,'$.role') = 'assistant'", (start_ms,)).fetchall()
print("llamacpp assistant messages today:", len(msgs))

msginfo = {}
ids = []
for m in msgs:
    d = json.loads(m["data"])
    msginfo[m["id"]] = d
    ids.append(m["id"])

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

parts_by_msg = {i: [] for i in ids}
q = "SELECT message_id, id, data FROM part WHERE message_id IN (%s)" % ",".join("?"*500)
for ch in chunks(ids, 500):
    for row in con.execute(q, ch):
        parts_by_msg[row["message_id"]].append((row["id"], json.loads(row["data"])))

def pct(arr, p):
    if not arr: return None
    s = sorted(arr)
    return s[min(len(s)-1, int(p*len(s)))]

# step reconstruction per the skill
all_steps = []
err_count = 0
for mid in ids:
    d = msginfo[mid]
    created = d.get("time", {}).get("created")
    plist = parts_by_msg[mid]
    streams, tools, finishes = [], [], []
    for pid, pd in plist:
        t = pd.get("type")
        if t in ("reasoning", "text"):
            tm = pd.get("time") or {}
            if tm.get("start") and tm.get("end"):
                streams.append((pid, t, tm["start"], tm["end"], len(pd.get("text") or "")))
        elif t == "tool":
            ste = (pd.get("state") or {}).get("time") or {}
            if ste.get("end"):
                tools.append((ste["end"], pid))
        elif t == "step-finish":
            finishes.append((pid, pd.get("tokens") or {}))
        elif t == "error":
            err_count += 1
    streams.sort(key=lambda x: x[0])
    tools.sort()
    finishes.sort(key=lambda x: x[0])
    steps = []
    cur = None
    prev_end = None
    ti = 0
    last_tool_end = 0
    for s in streams:
        while ti < len(tools) and tools[ti][0] <= s[2]:
            last_tool_end = max(last_tool_end, tools[ti][0])
            ti += 1
        if cur is None or (prev_end is not None and last_tool_end > prev_end):
            if cur: steps.append(cur)
            cur = {"first": s[2], "last_stream_id": s[0], "streams": []}
        cur["streams"].append(s)
        cur["last_stream_id"] = max(cur["last_stream_id"], s[0])
        prev_end = s[3]
    if cur: steps.append(cur)
    # hygiene: drop stalled single streams > 10 min; then idle steps
    for idx, st in enumerate(steps):
        st["streams"] = [s for s in st["streams"] if (s[3]-s[2]) <= 600000]
        if not st["streams"]:
            continue
        turn_start = created if idx == 0 else st.get("turn_start_hint", None)
        if idx == 0:
            st["infill"] = max(0, st["first"] - created)
        else:
            st["infill"] = max(0, st["first"] - st["prev_tool_end"]) if "prev_tool_end" in st else None
        # recompute turn start for later steps: last tool end before first stream
        # captured during the walk; do it properly below
        think = sum(s[3]-s[2] for s in st["streams"] if s[1] == "reasoning")
        out   = sum(s[3]-s[2] for s in st["streams"] if s[1] == "text")
        rchars = sum(s[4] for s in st["streams"] if s[1] == "reasoning")
        ochars = sum(s[4] for s in st["streams"] if s[1] == "text")
        # finish attribution: first finish whose id sorts after last stream id
        toks = None
        for fid, tk in finishes:
            if fid > st["last_stream_id"]:
                toks = tk
                break
        all_steps.append({
            "session": (d.get("sessionID") or "?")[:12],
            "model": d.get("modelID"), "variant": d.get("variant"),
            "infill": st["infill"], "think": think, "out": out,
            "rchars": rchars, "ochars": ochars,
            "tok_in": toks.get("input") if toks else None,
            "tok_out": toks.get("output") if toks else None,
            "cache_read": toks.get("cache", {}).get("read") if toks else None,
            "cache_write": toks.get("cache", {}).get("write") if toks else None,
        })

# second pass fix for later-step turn start: reconstruct differently
# (simpler + correct: turn start = created for step 0; for step k>0 the last
# tool end before its first stream). Redo cleanly:
all_steps = []
err_count = 0
for mid in ids:
    d = msginfo[mid]
    created = d.get("time", {}).get("created")
    streams, tools, finishes = [], [], []
    for pid, pd in parts_by_msg[mid]:
        t = pd.get("type")
        if t in ("reasoning", "text"):
            tm = pd.get("time") or {}
            if tm.get("start") and tm.get("end"):
                streams.append((pid, t, tm["start"], tm["end"], len(pd.get("text") or "")))
        elif t == "tool":
            ste = (pd.get("state") or {}).get("time") or {}
            if ste.get("end"):
                tools.append((ste["end"], pid))
        elif t == "step-finish":
            finishes.append((pid, pd.get("tokens") or {}))
        elif t == "error":
            err_count += 1
    streams.sort(key=lambda x: x[0])
    tools.sort()
    finishes.sort(key=lambda x: x[0])
    # group streams into steps: a tool end after the previous stream's end bridges
    boundaries = []  # (first_stream_idx, turn_start)
    step_of_stream = []
    prev_end = None
    cur_start = created
    ti = 0
    last_tool_end = 0
    step_starts = []
    for si, s in enumerate(streams):
        while ti < len(tools) and tools[ti][0] <= s[2]:
            last_tool_end = max(last_tool_end, tools[ti][0])
            ti += 1
        if prev_end is None or last_tool_end > prev_end:
            step_starts.append((si, last_tool_end if prev_end is not None else created))
        prev_end = s[3]
    # step ranges
    step_ranges = []
    for bi, (si, tstart) in enumerate(step_starts):
        end_si = step_starts[bi+1][0] if bi+1 < len(step_starts) else len(streams)
        step_ranges.append((si, end_si, tstart))
    for si, ei, tstart in step_ranges:
        ss = streams[si:ei]
        ss = [s for s in ss if (s[3]-s[2]) <= 600000]  # stall filter
        if not ss:
            continue
        first_start = ss[0][2]
        infill = max(0, first_start - tstart)
        if infill > 300000:  # idle/resume filter
            continue
        think = sum(s[3]-s[2] for s in ss if s[1] == "reasoning")
        out = sum(s[3]-s[2] for s in ss if s[1] == "text")
        rchars = sum(s[4] for s in ss if s[1] == "reasoning")
        ochars = sum(s[4] for s in ss if s[1] == "text")
        last_sid = ss[-1][0]
        toks = None
        for fid, tk in finishes:
            if fid > last_sid:
                toks = tk
                break
        all_steps.append({
            "session": (d.get("sessionID") or "?")[:12],
            "model": d.get("modelID"), "variant": d.get("variant"),
            "infill": infill, "think": think, "out": out,
            "rchars": rchars, "ochars": ochars,
            "tok_in": (toks or {}).get("input"),
            "tok_out": (toks or {}).get("output"),
            "cache_read": ((toks or {}).get("cache") or {}).get("read"),
            "cache_write": ((toks or {}).get("cache") or {}).get("write"),
        })

print("steps reconstructed (post-hygiene):", len(all_steps), "error parts:", err_count)
sessions = {}
for st in all_steps:
    sessions.setdefault(st["session"], []).append(st)

def ms(x): return None if x is None else round(x/1000, 1)

print()
print("sess        model                 var    n   med_infill_s med_think_s med_out_s med_rch med_och out_ch_s_p50 p90  med_ctx_tok cache_rd%")
overall = {"infill": [], "think": [], "out": [], "rchars": [], "ochars": [], "spd": [], "ctx": [], "cr": []}
for sess, sts in sessions.items():
    infill = [s["infill"]/1000 for s in sts]
    think = [s["think"]/1000 for s in sts if s["think"] > 0]
    out = [s["out"]/1000 for s in sts if s["out"] > 0]
    rch = [s["rchars"] for s in sts]
    och = [s["ochars"] for s in sts]
    spd = [s["ochars"]/(s["out"]/1000) for s in sts if s["out"] > 0 and s["ochars"] > 0]
    ctx = [(s["tok_in"] or 0)+(s["cache_read"] or 0)+(s["cache_write"] or 0) for s in sts if s["tok_in"] is not None]
    cr = [ (s["cache_read"] or 0)/c for s, c in zip(sts, ctx) if c and s["tok_in"] is not None]
    overall["infill"] += infill; overall["think"] += think; overall["out"] += out
    overall["rchars"] += rch; overall["ochars"] += och; overall["spd"] += spd
    overall["ctx"] += ctx; overall["cr"] += cr
    m = sts[0]["model"]; v = sts[0]["variant"] or "-"
    print("%-12s %-20s %-6s %-4d %-13s %-11s %-9s %-7d %-7d %-12s %-5s %-11s %s" % (
        sess, m, v, len(sts),
        round(pct(infill,.5),1), round(pct(think,.5),1), round(pct(out,.5),1),
        int(pct(rch,.5) or 0), int(pct(och,.5) or 0),
        round(pct(spd,.5),0) if spd else "-", round(pct(spd,.9),0) if spd else "-",
        int(pct(ctx,.5) or 0) if ctx else "-", round(100*pct(cr,.5),0) if cr else "-"))

print()
print("OVERALL: n=%d  infill p50/p90 %.1f/%.1f s  think p50 %.1f s  out p50 %.1f s  out_ch/s p50/p90 %.0f/%.0f" % (
    len(all_steps), pct(overall["infill"],.5), pct(overall["infill"],.9),
    pct(overall["think"],.5) or 0, pct(overall["out"],.5) or 0,
    pct(overall["spd"],.5) or 0, pct(overall["spd"],.9) or 0))
print("thinking amount p50/p90 chars: %s / %s" % (int(pct(overall["rchars"],.5) or 0), int(pct(overall["rchars"],.9) or 0)))
print("context p50: %s tok, cache-read share p50: %s%%" % (
    int(pct(overall["ctx"],.5) or 0), round(100*pct(overall["cr"],.5),1) if overall["cr"] else "-"))
