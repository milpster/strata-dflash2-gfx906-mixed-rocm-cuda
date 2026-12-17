#!/usr/bin/env python3
# analyze_passes.py - reconstruct the true engine-pass structure per leg (the tail-N display
# hid the cold passes; the reuse lines need attribution: within-request continuation vs
# cross-leg prefix reuse).
import json, re, pathlib
W = pathlib.Path("/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/ws0-baseline-20261205")
elog = pathlib.Path(W / "logs/CHAMP-A-engine.log").read_bytes().replace(b"\x00", b"")
line_re = re.compile(rb"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)")
# byte offset of each line
offsets = []
pos = 0
for raw in elog.split(b"\n"):
    m = line_re.search(raw)
    if m:
        offsets.append((pos, m))
    pos += len(raw) + 1
print(f"total prompt lines in elog: {len(offsets)}")
# leg jsons
legs = []
for p in sorted(W.glob("*.json")):
    try: d = json.loads(p.read_text())
    except Exception: continue
    if "arm" in d and "requests" in d and "leg" in d: legs.append(d)
for d in sorted(legs, key=lambda x: x.get("ts", 0)):
    print(f"\n=== leg {d['leg']} ({d['arm']}) wall {d['wall_s']}s ===")
    for r in d["requests"]:
        print(f"  req{r['index']} [{r['elog_start']}:{r['elog_end']}] wall {r['wall_s']}s sha {r['response_sha256'][:12]}")
        for off, m in offsets:
            if r["elog_start"] <= off < r["elog_end"]:
                g = m.groups()
                print(f"    @{off}: {g[0].decode()}tok = {g[1].decode()} reused + {g[2].decode()} read in {g[3].decode()}ms ({g[4].decode()} t/s), {g[5].decode()} gen in {g[6].decode()}ms ({g[7].decode()} t/s)")
