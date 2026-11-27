#!/usr/bin/env python3
"""Window 16 span cross-check: parse the 'rpcprofile: span' lines (STRATA_ENGINE_SPANS=1) of one elog.

Structure of a read's spans (verified against the file, see the note):
  - the read is closed by its judge line ('strata serve: prompt N tokens = R reused + M read in X ms');
  - the 30/18 layer split means the two stage halves log separately: gpu=0 carries layers 0..29,
    gpu=1 carries layers 30..47 (es_gpu = cudaGetDevice() at the walk, prefill.cpp:3515);
  - each half is walked once per chunk, so consecutive same-gpu spans group into 'passes'
    (one pass = one chunk) of 30 (gpu 0) and 18 (gpu 1) lines.

Fields come from prefill.cpp:6906-6927; the definitions are documented at prefill.cpp:3288-3327.
Usage: python3 bench/fault-va/out/span_crosscheck.py [elog] [--json out.json]
"""
import json
import re
import sys

_args = sys.argv[1:]
JSON_OUT = None
if "--json" in _args:
    _i = _args.index("--json")
    JSON_OUT = _args[_i + 1]
    del _args[_i:_i + 2]
ELOG = (_args[0] if _args else
        "bench/fault-va/out/diag/logs/ptrguard-W8-A-pp-r0-20261127-215118.engine.log")

SPAN = re.compile(r"rpcprofile: span (.*)$")
JUDGE = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\)")

TOP = ["attn_us", "router_us", "claim_us", "expert_us", "wait_us", "apply_us", "post_us", "rest_us"]
SUB = ["gate_us", "ids_us", "barrier_us", "group_us", "sel_us"]   # these sum to router_us


def num(s):
    try:
        return int(s)
    except ValueError:
        return float(s)


reads, cur = [], []
for ln, line in enumerate(open(ELOG, errors="replace"), 1):
    m = SPAN.search(line)
    if m:
        d = {}
        for tok in m.group(1).split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                d[k] = v if k in ("attn",) else num(v)
        d["_line"] = ln
        cur.append(d)
        continue
    j = JUDGE.search(line)
    if j:
        reads.append(dict(judge=dict(tokens=int(j.group(1)), reused=int(j.group(2)), read=int(j.group(3)),
                                     wall_ms=int(j.group(4)), tps=float(j.group(5)), line=ln), spans=cur))
        cur = []


def agg(spans):
    o = {"n": len(spans), "layer_us": sum(s["layer_us"] for s in spans)}
    for p in TOP + SUB:
        o[p] = sum(s.get(p, 0) for s in spans)
    return o


def share(a, b):
    return 100.0 * a / b if b else 0.0


print(f"elog: {ELOG}")
print(f"reads: {len(reads)}  spans: {sum(len(r['spans']) for r in reads)}")
out = {"elog": ELOG, "reads": []}
for i, r in enumerate(reads, 1):
    j = r["judge"]
    print(f"\n=== read {i}: {j['read']} read of {j['tokens']} tok, {j['reused']} reused, "
          f"{j['wall_ms']} ms, {j['tps']} tok/s (judge line {j['line']}); spans lines "
          f"{r['spans'][0]['_line']}-{r['spans'][-1]['_line']}")
    rec = {"read": i, "judge": j, "halves": {}}
    for gpu, width in ((0, 30), (1, 18)):
        arr = [s for s in r["spans"] if s["gpu"] == gpu]
        assert len(arr) % width == 0, (gpu, len(arr))
        total = agg(arr)
        print(f"  {'CUDA%d' % gpu} (layers {arr[0]['layer']}..{arr[-1]['layer']}, {len(arr)} spans = "
              f"{len(arr)//width} passes x {width} layers): layer_us = {total['layer_us']/1e6:.3f} s")
        for k in TOP:
            print(f"    {k[:-3]:<10} {total[k]/1e6:10.3f} s  {share(total[k], total['layer_us']):6.2f} %")
        passes = [agg(arr[k:k + width]) for k in range(0, len(arr), width)]
        print("    passes layer_us (s): " + " ".join(f"{p['layer_us']/1e6:.2f}" for p in passes)
              + "  expert (s): " + " ".join(f"{p['expert_us']/1e6:.2f}" for p in passes)
              + "  router (s): " + " ".join(f"{p['router_us']/1e6:.2f}" for p in passes))
        rec["halves"][str(gpu)] = dict(total=total, passes=passes,
                                       layers=sorted({s["layer"] for s in arr}),
                                       claim=sorted({s["claim"] for s in arr}))
    tot = agg(r["spans"])
    print(f"  BOTH halves: layer_us = {tot['layer_us']/1e6:.3f} s (halves overlap in the pipeline; "
          f"read wall is {j['wall_ms']/1000:.3f} s)")
    for k in TOP:
        print(f"    {k[:-3]:<10} {tot[k]/1e6:10.3f} s  {share(tot[k], tot['layer_us']):6.2f} %")
    rec["both"] = tot
    # top layers by expert_us
    per_layer = {}
    for s in r["spans"]:
        a = per_layer.setdefault(s["layer"], {"layer": s["layer"], "n": 0, "layer_us": 0, "expert_us": 0,
                                              "post_us": 0, "router_us": 0, "gpu": s["gpu"]})
        a["n"] += 1
        for k in ("layer_us", "expert_us", "post_us", "router_us"):
            a[k] += s[k]
    ranked = sorted(per_layer.values(), key=lambda a: -(a["expert_us"]))
    print("  top-5 layers by expert_us over the whole read:")
    for a in ranked[:5]:
        print(f"    L{a['layer']:<3} gpu{a['gpu']} expert {a['expert_us']/1e6:6.3f} s "
              f"= {share(a['expert_us'], tot['expert_us']):5.2f} % of read's expert_us, "
              f"{share(a['expert_us'], a['layer_us']):6.2f} % of its own layer_us ({a['layer_us']/1e6:.3f} s)")
    rec["per_layer"] = per_layer
    out["reads"].append(rec)

if JSON_OUT:
    with open(JSON_OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\njson: {JSON_OUT}")
