import os, hashlib, json
os.environ["XDG_CACHE_HOME"] = "/mnt/srcds/Strata/run/quality-window-20261210/cache"
from evalplus.data import get_human_eval_plus
from evalplus.data.humaneval import get_human_eval_plus_hash, HUMANEVAL_PLUS_VERSION
from evalplus.data.utils import CACHE_DIR
problems = get_human_eval_plus()
h = get_human_eval_plus_hash()
print("HUMANEVAL_PLUS_VERSION", HUMANEVAL_PLUS_VERSION)
print("CACHE_DIR", CACHE_DIR)
print("rows", len(problems))
print("computed_dataset_hash", h)
print("expected             fe585eb4df8c88d844eeb463ea4d0302")
print("verdict", "MATCH" if h == "fe585eb4df8c88d844eeb463ea4d0302" else "MISMATCH")
cachefile = CACHE_DIR + "/HumanEvalPlus-" + HUMANEVAL_PLUS_VERSION + ".jsonl"
print("cache_file", cachefile)
print("cache_sha256", hashlib.sha256(open(cachefile,"rb").read()).hexdigest() if os.path.exists(cachefile) else "absent")
print("local_file_sha256", hashlib.sha256(open("/mnt/srcds/Strata/run/quality-window-20261210/datasets/HumanEvalPlus-v0.1.10.jsonl","rb").read()).hexdigest())
