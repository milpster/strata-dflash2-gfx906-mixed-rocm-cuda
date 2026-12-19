import os, sys
os.environ["HUMANEVAL_OVERRIDE_PATH"] = "/mnt/srcds/Strata/run/quality-window-20261210/datasets/HumanEvalPlus-v0.1.10.jsonl"
from evalplus.data.humaneval import get_human_eval_plus_hash, get_human_eval_plus, HUMANEVAL_PLUS_VERSION
h = get_human_eval_plus_hash()
problems = get_human_eval_plus()
print("HUMANEVAL_PLUS_VERSION", HUMANEVAL_PLUS_VERSION)
print("dataset_hash", h)
print("expected    fe585eb4df8c88d844eeb463ea4d0302")
print("match", h == "fe585eb4df8c88d844eeb463ea4d0302")
print("problems", len(problems))
