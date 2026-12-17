import json, copy
from pathlib import Path
ROOT = Path("/mnt/srcds/Strata")
base = json.loads((ROOT / "prod-config-20261209-convfix-k1.json").read_text())
out = ROOT / "run" / "pp-tg"
out.mkdir(parents=True, exist_ok=True)

def build(arm, elide):
    cfg = copy.deepcopy(base)
    cfg["exe"] = "/mnt/srcds/Strata/run/candidate-pin-pp-elide/rpcw-hip/strata"
    cfg["log"] = f"/mnt/srcds/Strata/run/pp-tg/arm-{arm}-engine.log"
    args = list(cfg["args"])
    def setarg(name, value):
        i = args.index(name)
        args[i + 1] = value
    setarg("--conversation-cache-dir", f"/mnt/srcds/Strata/run/pp-tg/cache-{arm}")
    setarg("--conversation-cache-disk-mib", "4096")
    cfg["args"] = args
    env = dict(cfg.get("env") or {})
    env.pop("STRATA_DF_PARITY", None)
    env["STRATA_DF_ELIDE"] = elide
    cfg["env"] = env
    assert "STRATA_DF_PARITY" not in cfg["env"]
    p = out / f"config-{arm}.json"
    p.write_text(json.dumps(cfg, indent=1) + "\n")
    return p

pa = build("A", "0")
pb = build("B", "1")

# round-trip diff against prod config
def flat(d, pre=""):
    r = {}
    for k, v in d.items():
        if isinstance(v, dict):
            r.update(flat(v, pre + k + "."))
        elif isinstance(v, list):
            r[pre + k] = json.dumps(v)
        else:
            r[pre + k] = v
    return r
fb = flat(base)
for p in (pa, pb):
    fc = flat(json.loads(p.read_text()))
    diffs = {k: (fb.get(k, "<absent>"), fc.get(k, "<absent>")) for k in set(fb) | set(fc) if fb.get(k) != fc.get(k)}
    print(p.name, "diff count", len(diffs))
    for k, (o, n) in sorted(diffs.items()):
        print(" ", k, "|", o, "->", n)
