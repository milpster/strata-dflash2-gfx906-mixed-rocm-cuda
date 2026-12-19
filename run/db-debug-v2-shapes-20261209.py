import sqlite3, json, os, datetime

DB = os.path.expanduser("~/.local/share/opencode2/opencode.db")
con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
con.row_factory = sqlite3.Row
start_ms = 1796598000000

print("== session_message.type census (today) ==")
for r in con.execute("SELECT type, count(*) c FROM session_message WHERE time_created >= ? GROUP BY type ORDER BY c DESC", (start_ms,)):
    print("  ", r["type"], ":", r["c"])

print()
print("== data.model shapes (today, 3 rows) ==")
for r in con.execute("SELECT data FROM session_message WHERE time_created >= ? LIMIT 3", (start_ms,)):
    d = json.loads(r["data"])
    print("  model:", json.dumps(d.get("model"))[:200])
    print("  agent:", d.get("agent"), "| time keys:", sorted((d.get("time") or {}).keys()))

print()
print("== one part of each type from today ==")
for typ in ("reasoning", "text", "step-start", "step-finish", "tool", "error", "patch"):
    r = con.execute("SELECT message_id, data FROM session_part WHERE time_created >= ? AND type = ? LIMIT 1", (start_ms, typ)).fetchone()
    if not r:
        print("  ", typ, ": none today"); continue
    d = json.loads(r["data"])
    safe = {k: (v if not isinstance(v, str) or len(v) < 90 else v[:90] + "...") for k, v in d.items()}
    print("  ", typ, "-> msg", r["message_id"][:14])
    print("      keys:", sorted(d.keys()))
    print("      time:", json.dumps(d.get("time"))[:160])
    if typ in ("text", "reasoning"):
        print("      text len:", len(d.get("text") or ""))
    if typ == "step-finish":
        print("      tokens:", json.dumps(d.get("tokens"))[:200])

print()
print("== parts per message today (census) ==")
for r in con.execute("SELECT type, count(*) c FROM session_part WHERE time_created >= ? GROUP BY type ORDER BY c DESC", (start_ms,)):
    print("  ", r["type"], ":", r["c"])
