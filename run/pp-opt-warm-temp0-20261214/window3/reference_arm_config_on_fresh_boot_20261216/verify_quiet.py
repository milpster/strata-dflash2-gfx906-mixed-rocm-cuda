import json, subprocess, sys, urllib.request
from pathlib import Path

def listing():
    out = subprocess.run(["ps", "-eo", "pid,ppid,etime,args"], capture_output=True, text=True).stdout
    hits = []
    for ln in out.splitlines()[1:]:
        parts = ln.split(None, 3)
        if len(parts) < 4:
            continue
        pid, ppid, etime, args = parts
        if "pgrep" in args or "ps -eo" in args:
            continue
        if ("strata --serve" in args or "strata-expert-helper" in args
                or "serve/server.py" in args or "pair_supervisor.py" in args):
            hits.append({"pid": pid, "ppid": ppid, "etime": etime, "args": args[:160]})
    return hits

hits = listing()
port = subprocess.run(["bash", "-c", "ss -H -ltn 'sport = :8009' | wc -l"], capture_output=True, text=True).stdout.strip()
port2 = subprocess.run(["bash", "-c", "ss -H -ltn 'sport = :8019' | wc -l"], capture_output=True, text=True).stdout.strip()
socks = {}
for name in ("prod-iq3xxs-ud-mixed.sock", "prod-iq3xxs-ud-mixed2.sock",
             "prod-swift15-f16kv-mixed.sock", "prod-swift15-f16kv-mixed2.sock",
             "trial-spill40.sock", "trial-spill40-2.sock"):
    socks[name] = Path("/mnt/srcds/Strata/run", name).exists()
health_refused = None
try:
    urllib.request.urlopen("http://127.0.0.1:8009/health", timeout=5)
    health_refused = False
except Exception:
    health_refused = True
res = {"strata_processes": hits, "count": len(hits), "port8009_listeners": int(port),
       "port8019_listeners": int(port2), "sockets": socks, "health_refusing": health_refused}
print(json.dumps(res, indent=1))
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
ok = (len(hits) == 0 and int(port) == 0 and int(port2) == 0
      and not any(socks.values()) and health_refused)
sys.exit(0 if ok else 1)
