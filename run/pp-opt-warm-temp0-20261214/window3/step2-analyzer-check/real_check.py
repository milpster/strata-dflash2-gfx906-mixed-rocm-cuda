from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

W = Path("/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3")
spec = importlib.util.spec_from_file_location("rc_runner", W / "run_warm_temp0_ladder.boundary_candidate.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod.subprocess.run.__module__ == "subprocess"
real_sha = mod.STEP2_READER_SHA256

adir = W / "step2-analyzer-check" / "attempt_copy"
res = mod.step2_classify(adir)
print("POSITIVE", json.dumps(res, indent=1))

mod.STEP2_READER_SHA256 = "0" * 64
res_sha = mod.step2_classify(adir)
mod.STEP2_READER_SHA256 = real_sha
print("NEG_SHA", json.dumps(res_sha, indent=1))

rep = adir / "records/step2_analysis/report.json"
res_ok = mod.step2_classify(adir)
rep.unlink()
mod.subprocess = types.SimpleNamespace(
    run=lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="", stderr=""))
res_gone = mod.step2_classify(adir)
print("NEG_GONE", json.dumps(res_gone, indent=1))
sys.exit(0 if (res["class"] in ("mismatch", "identical", "ambiguous")
               and res_sha["class"] == "invalid"
               and res_ok["class"] == res["class"]
               and res_gone["class"] == "invalid") else 1)
