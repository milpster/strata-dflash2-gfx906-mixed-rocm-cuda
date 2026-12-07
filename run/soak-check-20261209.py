import sqlite3, os, datetime
con = sqlite3.connect("file:" + os.path.expanduser("~/.local/share/opencode2/opencode.db") + "?mode=ro", uri=True)
r = con.execute("SELECT max(time_created) mx, count(*) c FROM session_message WHERE session_id LIKE '%YFp6Vshc'").fetchone()
print("soak session messages:", r[1], "| last activity:", datetime.datetime.fromtimestamp(r[0]/1000).strftime("%H:%M:%S"))
r2 = con.execute("SELECT max(time_created) FROM session_message").fetchone()
print("any session last message:", datetime.datetime.fromtimestamp(r2[0]/1000).strftime("%H:%M:%S"))
print("now:", datetime.datetime.now().strftime("%H:%M:%S"))
