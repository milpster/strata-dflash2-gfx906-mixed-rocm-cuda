import json, os, sys
os.environ.setdefault("HF_HOME", "/mnt/srcds/Strata/run/quality-window-20261210/datasets/hf_home")
os.environ.setdefault("HF_DATASETS_CACHE", "/mnt/srcds/Strata/run/quality-window-20261210/datasets/hf_home/datasets")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
from datasets import load_dataset
ds = load_dataset("livecodebench/code_generation_lite", split="test", version_tag="v6", trust_remote_code=True)
print("rows", len(ds), "cols", ds.column_names)
out = "/mnt/srcds/Strata/run/quality-window-20261210/datasets/livecodebench_v6_test.jsonl"
with open(out, "w") as f:
    for row in ds:
        f.write(json.dumps(row, default=str) + "\n")
print("wrote", out)
