import json
import time
from pathlib import Path

import sys
sys.path.insert(0, "/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window2")
import run_warm_temp0_window2 as r

OUT = r.OUT
w1 = json.loads(Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/verdict.json").read_text())
w2_warmup = json.loads((OUT / "records/leg_warmup.json").read_text())
w2_r1 = json.loads((OUT / "records/leg_warm_repeat_1.json").read_text())

summary = {
    "window": 2,
    "purpose": "rule-55 diagnostic: DFlash drafter args dropped (--dflash/--dflash-block/--suffix-draft), --spec 5 kept (IQ pack requires spec>=2)",
    "engine_sha256": r.ENGINE_SHA,
    "payload_sha256": w2_warmup["payload_sha256"],
    "legs": {
        "warmup": {"token_count": w2_warmup["token_count"], "token_ids_sha256": w2_warmup["token_ids_sha256"],
                   "reused_lines": w2_warmup["prompt_lines"], "seconds": w2_warmup["seconds"],
                   "http_status": w2_warmup["http_status"], "drafts": "MTP fallback: 4 of 22 accepted (engine log)"},
        "warm_repeat_1": {"http_status": w2_r1["http_status"], "error": w2_r1["http_error"],
                          "server_log": w2_r1["server_log_path"], "note": "engine silent 300 s during prefill chunk 13; server watchdog ended engine; leg invalid for parity"},
        "warm_repeat_2": "not attempted (health guard stop)"},
    "outcome": "INCONCLUSIVE for the rule-55 gate: window aborted by engine hang before two repeats existed",
    "window1_verdict": w1["warm_gate_repeat1_vs_repeat2"],
}
(OUT / "verdict.json").write_text(json.dumps(summary, indent=1))
print("window2 verdict written")
print("w1 gate:", json.dumps(w1["warm_gate_repeat1_vs_repeat2"]["first_difference"]))
print("w2 warmup ids:", w2_warmup["token_count"], w2_warmup["token_ids_sha256"][:16])
print("w2 r1:", w2_r1["http_status"], w2_r1["http_error"][:100])

ok, why = r.wait_health(60)
st, body = r.http_get(r.HEALTH)
pid = r.engine_pid(r.PROD_ENGINE)
info = r.proc_sha_and_ticks(pid) if pid else None
print("prod_now:", ok, st, "loaded=", body.get("loaded") if isinstance(body, dict) else None,
      "engine_sha_ok=", bool(info and info["sha256"] == r.PROD_ENGINE_SHA))
