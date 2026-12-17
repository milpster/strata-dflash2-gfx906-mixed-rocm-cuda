import base64, json, pickle, sys, time, zlib
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics

DATA = "/mnt/srcds/Strata/run/quality-window-20261210/datasets/lcb_test6.jsonl"
rows = [json.loads(l) for l in open(DATA)][:5]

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
correct = {"abc387_b": "import sys\nX = int(sys.stdin.read().split()[0])\nprint(sum(i*j for i in range(1,10) for j in range(1,10) if i*j != X))\n"}
runs_wrong = "import sys\ndata = sys.stdin.read()\nprint(len(data) % 7)\n"
gens = [[correct.get(r["question_id"], runs_wrong)] for r in rows]

t0 = time.time()
metrics, results, meta = codegen_metrics(samples, gens, k_list=[1], num_process_evaluate=1, timeout=6, debug=False)
dt = time.time() - t0
detail = {k: v for k, v in metrics["detail"]["pass@1"].items()}
print("WALL_SECONDS %.2f" % dt)
print("seconds_per_item %.3f" % (dt / len(rows)))
for i, r in enumerate(rows):
    print("item", r["question_id"], "kind", "correct" if r["question_id"] in correct else "runs_but_wrong", "pass", detail.get(i))
print("pass_at_1", metrics["pass@1"])
print("projection_60_items_seconds %.1f" % (dt / len(rows) * 60))
