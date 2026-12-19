#!/usr/bin/env python3
"""Negative proof for the new conflict assertion: take the REAL ctest view of build-906,
re-inject the pre-fix B1 shape (ENVIRONMENT CUDA_VISIBLE_DEVICES=-1 + a set: op), and
confirm the guard's conflict detection reports it.  CPU-only, no test binary is run."""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("g", "tools/check_gpu_test_loader_env.py")
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)

data = g.ctest_json("build-906")

def conflicts_of(data):
    out = {}
    for t in data["tests"]:
        own, touched = g.own_visibility(t), g.modified_visibility(t)
        both = {v: (own[v], touched[v]) for v in own if v in touched}
        if both:
            out[t["name"]] = both
    return out

print("AS REGISTERED NOW  -> conflicts:", conflicts_of(data) or "none")

target = next(t for t in data["tests"] if t["name"] == "split_lend_complement_test")
print("  its ENVIRONMENT             :", g.prop(target, "ENVIRONMENT"))
print("  its ENVIRONMENT_MODIFICATION:", g.prop(target, "ENVIRONMENT_MODIFICATION"))

# re-inject the pre-fix shape (this is exactly what d8c4832ef8 produced)
for p in target["properties"]:
    if p["name"] == "ENVIRONMENT_MODIFICATION":
        p["value"] = list(p["value"]) + ["HIP_VISIBLE_DEVICES=set:0,1",
                                        "CUDA_VISIBLE_DEVICES=set:0,1"]
print("WITH B1 RE-INJECTED -> conflicts:", conflicts_of(data) or "none")
