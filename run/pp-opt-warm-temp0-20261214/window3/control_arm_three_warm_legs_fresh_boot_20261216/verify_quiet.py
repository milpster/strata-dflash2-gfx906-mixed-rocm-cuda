import json, subprocess, sys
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
socks = {p.name: p.exists() for p in [Path("/mnt/srcds/Strata/run/prod-iq3xxs-ud-mixed.sock"),
                                      Path("/mnt/srcds/Strata/run/prod-iq3xxs-ud-mixed2.sock")]}
res = {"strata_processes": hits, "count": len(hits), "port8009_listeners": int(port), "sockets": socks}
print(json.dumps(res, indent=1))
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
sys.exit(0 if len(hits) == 0 and int(port) == 0 else 1)
