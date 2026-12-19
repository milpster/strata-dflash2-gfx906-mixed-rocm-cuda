import json, sys

for p in sys.argv[1:]:
    d = json.load(open(p))
    lo, hi = d.get("server_log_offsets") or [0, 0]
    path = d.get("server_log_path")
    try:
        with open(path, "rb") as f:
            f.seek(lo)
            text = f.read(hi - lo).decode(errors="replace")
    except OSError as e:
        print(p, "UNREADABLE", e)
        continue
    print("===", p)
    print("log:", path, "slice:", lo, hi)
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("GEN ") or "GEN " in s and "temperature" in s:
            print("GENLINE:", s[:300])
