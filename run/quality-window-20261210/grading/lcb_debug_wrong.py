import base64, json, pickle, zlib
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics

rows = [json.loads(l) for l in open("/mnt/srcds/Strata/run/quality-window-20261210/datasets/lcb_test6.jsonl")][:2]

def ev(r):
    pub = json.loads(r["public_test_cases"])
    try:
        priv = json.loads(r["private_test_cases"])
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(r["private_test_cases"].encode()))))
    t = pub + priv
    return {"input_output": json.dumps({"inputs": [x["input"] for x in t], "outputs": [x["output"] for x in t], "fn_name": json.loads(r["metadata"]).get("func_name")})}

wrong = "import sys\nprint(len(sys.stdin.read()) % 7)\n"
m, res, meta = codegen_metrics([ev(x) for x in rows], [[wrong], [wrong]], k_list=[1], num_process_evaluate=1, timeout=6, debug=False)
print("metrics", m)
print("res", json.dumps(res))
print("meta", json.dumps(meta)[:400])
