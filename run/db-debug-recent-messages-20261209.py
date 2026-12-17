import sqlite3, json, os

DB = os.path.expanduser("~/.local/share/opencode2/opencode.db")
con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
con.row_factory = sqlite3.Row

rows = con.execute("SELECT id, data FROM message ORDER BY json_extract(data,'$.time.created') DESC LIMIT 25").fetchall()
for r in rows:
    d = json.loads(r["data"])
    t = (d.get("time") or {}).get("created")
    print(r["id"][:14], d.get("role"), "|", d.get("providerID"), "|", d.get("modelID"), "|", d.get("variant"), "|", t)
