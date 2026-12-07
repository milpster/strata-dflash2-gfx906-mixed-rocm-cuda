import json
for arm in ("lent1", "lent2"):
    p = "/mnt/srcds/Strata/bench/fault-va/out/speed-window-20261208/records/speed-%s-speed-%s-pp80k.json" % (arm, arm)
    d = json.load(open(p))
    elog, s, e = d["elog"], d["elog_start"], d["elog_end"]
    data = open(elog, "rb").read()[s:e]
    data = data.replace(bytes([0]), b"").decode("utf-8", "replace")
    lines = [l for l in data.split(chr(10)) if "tokens = " in l and "prompt" in l]
    print("== %s pp80k (wall %.1f s) ==" % (arm, d["wall_s"]))
    for l in lines:
        print("   ", l[:150])
