import base64, json, pickle, sys, time, zlib
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics

DATA = "/mnt/srcds/Strata/run/quality-window-20261210/datasets/lcb_test6.jsonl"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5

rows = [json.loads(l) for l in open(DATA)]
rows = rows[:N]

def evalsample(r):
    pub = json.loads(r["public_test_cases"])
    try:
        priv = json.loads(r["private_test_cases"])
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(r["private_test_cases"].encode()))))
    tests = pub + priv
    return {"input_output": json.dumps({
        "inputs": [t["input"] for t in tests],
        "outputs": [t["output"] for t in tests],
        "fn_name": json.loads(r["metadata"]).get("func_name"),
    })}

samples = [evalsample(r) for r in rows]
correct = {}
correct["abc387_b"] = """import sys
X = int(sys.stdin.read().split()[0])
total = 0
for i in range(1, 10):
    for j in range(1, 10):
        if i * j != X:
            total += i * j
print(total)
"""
wrong = "print(0)\n"
gens = [[correct.get(r["question_id"], wrong)] for r in rows]
wrong_ids = [r["question_id"] for r in rows if r["question_id"] not in correct]
for r in rows:
    print("item", r["question_id"], r["question_title"], "expected_pass", r["question_id"] in correct)

t0 = time.time()
metrics, results, meta = codegen_metrics(samples, gens, k_list=[1], num_process_evaluate=1, timeout=6, debug=False)
dt = time.time() - t0
print("WALL_SECONDS %.2f" % dt)
print("pass@1", metrics.get("pass@1"))
print("per_item", {r["question_id"]: results[i][0] for i, r in enumerate(rows)})
print("wrong_ids", wrong_ids)
