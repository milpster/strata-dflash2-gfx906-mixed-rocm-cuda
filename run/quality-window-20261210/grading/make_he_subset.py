import json
src = "/mnt/srcds/Strata/run/quality-window-20261210/datasets/HumanEvalPlus-v0.1.10.jsonl"
keep = {"HumanEval/0","HumanEval/1","HumanEval/10","HumanEval/100","HumanEval/101","HumanEval/102"}
out = "/mnt/srcds/Strata/run/quality-window-20261210/datasets/HumanEvalPlus-subset6.jsonl"
with open(out, "w") as f:
    for l in open(src):
        if json.loads(l)["task_id"] in keep:
            f.write(l)
print("wrote", out, sum(1 for _ in open(out)))
