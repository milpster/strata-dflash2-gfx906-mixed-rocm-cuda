import json, re
from pathlib import Path
R = Path("/mnt/srcds/Strata")
for arm, logname in (("A","prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261210-002230-2675851.log"),
                     ("B","prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261210-002954-3006737.log")):
    rec = json.loads((R/"bench/fault-va/out/pp-tg/records"/arm/f"{arm}-dec144k.json").read_text())
    data = (R/"logs"/logname).read_bytes()
    for r in rec["requests"]:
        seg = data[r["elog_start"]:r["elog_end"]].decode("utf-8","replace")
        print(f"=== arm {arm} request {r['index']} wall {r['wall_s']} ===")
        for line in seg.splitlines():
            if re.search(r"judge|tokens/s|tok/s|read |generate|prompt|decode|elide", line, re.I):
                print(line)
