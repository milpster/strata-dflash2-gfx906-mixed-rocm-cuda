import json, sys
path = sys.argv[1]
problems = [json.loads(l) for l in open(path)]
by_id = {p["task_id"]: p for p in problems}
ids = sorted(by_id)
good = ids[:5]
bad = ids[5]
with open("/mnt/srcds/Strata/run/quality-window-20261210/datasets/he_samples_check.jsonl", "w") as f:
    for tid in good:
        f.write(json.dumps({"task_id": tid, "completion": by_id[tid]["canonical_solution"]}) + "\n")
    f.write(json.dumps({"task_id": bad, "completion": "    return None\n"}) + "\n")
print("wrote 6 samples; good:", good, "wrong:", bad)
