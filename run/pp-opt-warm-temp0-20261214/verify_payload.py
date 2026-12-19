import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path("/mnt/srcds/Strata")
spec = importlib.util.spec_from_file_location(
    "phw", ROOT / "run/pp-opt-isolated-20261212/phase0_window.py")
phw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phw)

docs = phw.build_documents(seed=20261208, doc_tokens=160000, small_doc_tokens=80000)
print("sha_a", docs["sha_a"])
run_json = json.loads((ROOT / "run/pp-opt-isolated-20261212/runs/"
                       "part3b_b_scan_policy_off_2_retry/records/run.json").read_text())
print("frozen doc_sha", run_json["doc_sha"]["sha_a"])

msgs = [{"role": "user", "content": docs["doc_a"] + phw.Q_A1}]
payload_sha = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
print("payload_sha", payload_sha)

leg = json.loads((ROOT / "run/pp-opt-isolated-20261212/runs/"
                  "part3b_b_scan_policy_off_2_retry/records/A1/leg.json").read_text())
print("frozen payload_sha", leg["payload_sha256"])
print("match_doc", docs["sha_a"] == run_json["doc_sha"]["sha_a"])
print("match_payload", payload_sha == leg["payload_sha256"])
print("Q_A1_tail", repr(phw.Q_A1[:60]))
