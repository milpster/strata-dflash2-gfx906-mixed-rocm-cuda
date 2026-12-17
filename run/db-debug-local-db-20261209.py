import sqlite3, json, os, datetime, time

for DB in [os.path.expanduser("~/.local/share/opencode/opencode-local.db"),
           os.path.expanduser("~/.local/share/opencode/opencode.db")]:
    print("===== DB:", DB, "size:", os.path.getsize(DB)//1024, "KiB =====")
    con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    n = con.execute("SELECT count(*) FROM message").fetchone()[0]
    print("total messages:", n)
    rows = con.execute("SELECT id, data FROM message ORDER BY json_extract(data,'$.time.created') DESC LIMIT 8").fetchall()
    for r in rows:
        d = json.loads(r["data"])
        t = (d.get("time") or {}).get("created")
        print(" ", r["id"][:16], d.get("role"), d.get("providerID"), d.get("modelID"), "| created:", t,
              "| local:", datetime.datetime.fromtimestamp(t/1000).strftime("%Y-%m-%d %H:%M") if t else "-")
    # today census
    start_ms = int(time.mktime(datetime.date.today().timetuple()) * 1000)
    print("today starts at (local):", start_ms, datetime.datetime.fromtimestamp(start_ms/1000))
    rows = con.execute(
        "SELECT json_extract(data,'$.modelID') as model, count(*) c, max(json_extract(data,'$.time.created')) mx "
        "FROM message WHERE json_extract(data,'$.time.created') >= ? AND json_extract(data,'$.providerID')='llamacpp' "
        "GROUP BY model ORDER BY c DESC", (start_ms,)).fetchall()
    for r in rows:
        print("  llamacpp today:", r["model"], "messages:", r["c"], "last:", r["mx"])
    # also non-llamacpp today, to know what else ran
    rows = con.execute(
        "SELECT json_extract(data,'$.providerID') as prov, json_extract(data,'$.modelID') as model, count(*) c "
        "FROM message WHERE json_extract(data,'$.time.created') >= ? AND json_extract(data,'$.role')='assistant' "
        "GROUP BY prov, model ORDER BY c DESC LIMIT 12", (start_ms,)).fetchall()
    for r in rows:
        print("  today assistant msgs:", r["prov"], r["model"], ":", r["c"])
    con.close()
    print()
print("local now:", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z (UTC%z)"))
