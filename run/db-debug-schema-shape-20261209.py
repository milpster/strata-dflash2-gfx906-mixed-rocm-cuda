import sqlite3, json, os

DB = os.path.expanduser("~/.local/share/opencode2/opencode.db")
con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
con.row_factory = sqlite3.Row

print("== newest 12 messages by id DESC ==")
rows = con.execute("SELECT id, data FROM message ORDER BY id DESC LIMIT 12").fetchall()
for r in rows:
    d = json.loads(r["data"])
    print(r["id"][:16], "| keys:", sorted(d.keys())[:10])
    print("   role/provider/model/variant:", d.get("role"), d.get("providerID"), d.get("modelID"), d.get("variant"))
    t = d.get("time")
    print("   time field:", json.dumps(t)[:160] if t else None)

print()
print("== newest message: full data head ==")
newest = con.execute("SELECT data FROM message ORDER BY id DESC LIMIT 1").fetchone()
print(json.dumps(json.loads(newest["data"]), indent=1)[:900])

print()
print("== total messages, and llamacpp+swift messages by id DESC (no time filter) ==")
print("count:", con.execute("SELECT count(*) FROM message").fetchone()[0])
rows = con.execute(
    "SELECT id, data FROM message WHERE json_extract(data,'$.providerID')='llamacpp' ORDER BY id DESC LIMIT 15").fetchall()
for r in rows:
    d = json.loads(r["data"])
    t = (d.get("time") or {})
    print(r["id"][:16], d.get("modelID"), "| created:", t.get("created"), "| keys:", sorted((t or {}).keys()) if t else "-")
