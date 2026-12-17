import hashlib
import json
import socket
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214")
import run_warm_temp0 as r

OUT = r.OUT
records = [json.loads((OUT / f"records/leg_{n}.json").read_text()) for n in r.LEG_NAMES]
verdict = r.judge(records)
(OUT / "verdict.json").write_text(json.dumps(verdict, indent=1))
print("warm_gate_repeat1_vs_repeat2:", json.dumps(verdict["warm_gate_repeat1_vs_repeat2"]))
print("warmup_vs_repeat1:", json.dumps(verdict["warmup_vs_repeat1"]))
print("vs_frozen_699:", json.dumps(verdict["vs_frozen_699"]))

r1 = records[1]
r2 = records[2]
for name, rec in zip(r.LEG_NAMES, records):
    print(f"LEG {name}: ids={rec['token_count']} sha={rec['token_ids_sha256']} "
          f"prompt_tok_s={round(rec['prompt_tokens'] / rec['seconds'], 1)} "
          f"decode_tok_s={round(rec['completion_tokens'] / max(rec['seconds'] - rec['prompt_tokens'] / 300.0, 1), 1)} "
          f"mem_hwm={rec['mem']['after'].get('VmHWM')} avail={rec['mem']['host_after']['MemAvailable_mib']}MiB "
          f"swap={rec['mem']['host_after']['SwapUsed_mib']}MiB")

probes = []
for i in range(5):
    ok, why = r.wait_health(300)
    st, body = r.http_get(r.HEALTH)
    probes.append({"i": i, "ok": ok, "status": st, "loaded": body.get("loaded") if isinstance(body, dict) else None,
                   "at": time.strftime("%H:%M:%S")})
    print(f"probe {i + 1}/5 status={st} loaded={probes[-1]['loaded']}")
    if i < 4:
        time.sleep(30)
socks = {}
for s_ in ("prod-iq3xxs-ud-mixed.sock", "prod-iq3xxs-ud-mixed2.sock"):
    p = Path("/mnt/srcds/Strata/run") / s_
    conn = False
    if p.exists():
        try:
            c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            c.settimeout(3)
            c.connect(str(p))
            c.close()
            conn = True
        except OSError:
            conn = False
    socks[s_] = {"exists": p.exists(), "accepts": conn}
pid = r.engine_pid(r.PROD_ENGINE)
info = r.proc_sha_and_ticks(pid) if pid else None
res = {"health_probes": probes, "engine": info,
       "engine_sha_ok": bool(info and info["sha256"] == r.PROD_ENGINE_SHA),
       "helper_sockets": socks}
(OUT / "records/restore.json").write_text(json.dumps(res, indent=1))
print("restore:", json.dumps({"engine_sha_ok": res["engine_sha_ok"], "socks": socks,
      "probes_ok": all(p["ok"] for p in probes), "engine_sha": info["sha256"][:12] if info else None}))
