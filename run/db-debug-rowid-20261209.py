import sqlite3, json, os, datetime

DB = os.path.expanduser("~/.local/share/opencode2/opencode.db")
con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
con.row_factory = sqlite3.Row

print("== message table columns ==")
for r in con.execute("PRAGMA table_info(message)"): print(" ", r["name"], r["type"])

print()
print("== newest 8 messages by rowid DESC ==")
for r in con.execute("SELECT rowid, id, data FROM message ORDER BY rowid DESC LIMIT 8"):
    d = json.loads(r["data"])
    t = (d.get("time") or {}).get("created")
    print(" rowid", r["rowid"], r["id"][:16], d.get("role"), d.get("providerID"), d.get("modelID"),
          "| created:", t, "| local:", datetime.datetime.fromtimestamp(t/1000).strftime("%m-%d %H:%M") if t else "NULL")

print()
print("== part table columns ==")
for r in con.execute("PRAGMA table_info(part)"): print(" ", r["name"], r["type"])

print()
print("== newest 8 parts by rowid DESC ==")
for r in con.execute("SELECT rowid, id, message_id, data FROM part ORDER BY rowid DESC LIMIT 8"):
    d = json.loads(r["data"])
    print(" rowid", r["rowid"], r["id"][:16], "->", r["message_id"][:16], "| type:", d.get("type"))

print()
print("== sessions table? ==")
tabs = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
print("tables:", tabs)
