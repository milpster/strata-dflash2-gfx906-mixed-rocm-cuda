import json, sys, time
from pathlib import Path

ARM = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/reference_arm_config_on_fresh_boot_20261216")
label = sys.argv[1]

def rd(p):
    return Path(p).read_text().strip()

def meminfo():
    d = {}
    for ln in rd("/proc/meminfo").splitlines():
        k, v = ln.split(":", 1)
        d[k] = int(v.split()[0])
    return d

m = meminfo()
load = rd("/proc/loadavg")
snap = {
    "label": label,
    "at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "epoch": time.time(),
    "loadavg": load,
    "MemAvailable_mib": round(m["MemAvailable"] / 1024),
    "MemTotal_mib": round(m["MemTotal"] / 1024),
    "SwapTotal_mib": round(m["SwapTotal"] / 1024),
    "SwapFree_mib": round(m["SwapFree"] / 1024),
    "SwapUsed_mib": round((m["SwapTotal"] - m["SwapFree"]) / 1024),
    "swap_in_use": (m["SwapTotal"] - m["SwapFree"]) > 0,
    "Cached_mib": round(m["Cached"] / 1024),
    "note": "recorded only; no gate, no refusal, swap residue ignored per standing operator directive",
}
(ARM / "records").mkdir(parents=True, exist_ok=True)
(ARM / "records" / f"machine_snapshot_{label}.json").write_text(json.dumps(snap, indent=1))
print(json.dumps(snap, indent=1))
